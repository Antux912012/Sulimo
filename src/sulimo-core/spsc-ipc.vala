namespace Sulimo {
    /**
     * Lock-Free SPSC Shared Memory Ring Buffer Channel using SulimoSpscHeader
     * with C11 acquire/release atomics and optional eventfd wakeup.
     */
    public class SpscChannel : GLib.Object {
        private string _shm_name;
        private int _shm_fd = -1;
        private void* _mapped = null;
        private size_t _mapped_size = 0;
        private int _event_fd = -1;
        private bool _is_owner = false;
        private uint32 _capacity = 0;
        private uint32 _slot_size = 0;

        public string shm_name {
            get { return _shm_name; }
        }

        public int event_fd {
            get { return _event_fd; }
        }

        public bool is_open {
            get { return _mapped != null; }
        }

        private SpscHeader* header_ptr () {
            return (SpscHeader*) _mapped;
        }

        private uint8* slots_ptr () {
            return (uint8*) _mapped + sizeof (SpscHeader);
        }

        /**
         * Creates a new SPSC shared memory region in /dev/shm.
         */
        public SpscChannel.create (
            string shm_name,
            uint32 capacity,
            uint32 slot_size,
            int32 worker_pid = 0
        ) throws GLib.Error {
            if (capacity == 0 || slot_size < 4) {
                throw new GLib.IOError.INVALID_ARGUMENT ("Invalid SPSC capacity or slot_size");
            }
            if ((size_t) capacity > (size_t.MAX - sizeof (SpscHeader)) / (size_t) slot_size) {
                throw new GLib.IOError.INVALID_ARGUMENT ("SPSC ring size overflow");
            }
            string raw_name = shm_name.has_prefix ("/") ? shm_name.substring (1) : shm_name;
            string? snap_inst = GLib.Environment.get_variable ("SNAP_INSTANCE_NAME");
            if (snap_inst == null || snap_inst.length == 0) {
                snap_inst = GLib.Environment.get_variable ("SNAP_NAME");
            }
            if (snap_inst != null && snap_inst.length > 0 && !raw_name.has_prefix ("snap.")) {
                _shm_name = "/snap." + snap_inst + "." + raw_name;
            } else {
                _shm_name = "/" + raw_name;
            }
            _is_owner = true;

            _shm_fd = StorageC.shm_create_excl (_shm_name, 0600);
            if (_shm_fd == -17 /* -EEXIST */) {
                /* Clean up stale /dev/shm segment and retry once */
                StorageC.shm_unlink (_shm_name);
                _shm_fd = StorageC.shm_create_excl (_shm_name, 0600);
            }
            if (_shm_fd < 0) {
                throw new GLib.IOError.FAILED ("shm_open('%s') failed: err=%d", _shm_name, _shm_fd);
            }

            size_t total = sizeof (SpscHeader) + ((size_t) capacity * (size_t) slot_size);
            if (StorageC.ftruncate (_shm_fd, (uint64) total) != 0) {
                close ();
                throw new GLib.IOError.FAILED ("ftruncate(%zu) failed on '%s'", total, _shm_name);
            }

            int err = 0;
            _mapped = StorageC.mmap_file (_shm_fd, 0, total, true, out err);
            if (_mapped == null) {
                close ();
                throw new GLib.IOError.FAILED ("mmap_file failed on '%s': errno=%d", _shm_name, err);
            }
            _mapped_size = total;
            _capacity = capacity;
            _slot_size = slot_size;

            SpscHeader* hdr = header_ptr ();
            GLib.Memory.set (hdr, 0, sizeof (SpscHeader));
            hdr->magic = SPSC_MAGIC;
            hdr->abi_version = ABI_VERSION;
            hdr->capacity = capacity;
            hdr->slot_size = slot_size;
            hdr->worker_pid = worker_pid;
            StorageC.atomic_store_u32_release (&hdr->status_flags, SpscStatus.INIT);
            StorageC.atomic_store_u64_release (&hdr->heartbeat_ns, StorageC.monotonic_ns ());
            StorageC.atomic_store_u64_release (&hdr->write_idx, 0);
            StorageC.atomic_store_u64_release (&hdr->read_idx, 0);

            _event_fd = StorageC.eventfd_create (0);
        }

        /**
         * Opens an existing SPSC shared memory region in /dev/shm.
         */
        public SpscChannel.open_existing (string shm_name) throws GLib.Error {
            _shm_name = shm_name.has_prefix ("/") ? shm_name : "/" + shm_name;
            _is_owner = false;

            /* O_RDWR = 02 */
            _shm_fd = StorageC.shm_open (_shm_name, 02, 0600);
            if (_shm_fd < 0) {
                throw new GLib.IOError.FAILED ("shm_open('%s') failed: err=%d", _shm_name, _shm_fd);
            }

            uint64 fsize = StorageC.file_size (_shm_fd);
            if (fsize < sizeof (SpscHeader)) {
                close ();
                throw new GLib.IOError.FAILED ("SPSC shm '%s' smaller than header", _shm_name);
            }

            int err = 0;
            _mapped = StorageC.mmap_file (_shm_fd, 0, (size_t) fsize, true, out err);
            if (_mapped == null) {
                close ();
                throw new GLib.IOError.FAILED ("mmap_file failed on '%s': errno=%d", _shm_name, err);
            }
            _mapped_size = (size_t) fsize;

            SpscHeader* hdr = header_ptr ();
            if (hdr->magic != SPSC_MAGIC || hdr->abi_version != ABI_VERSION) {
                close ();
                throw new GLib.IOError.FAILED ("SPSC ABI/magic mismatch on '%s'", _shm_name);
            }
            if (hdr->capacity == 0 || hdr->slot_size < 4 ||
                (size_t) hdr->capacity > (size_t.MAX - sizeof (SpscHeader)) / (size_t) hdr->slot_size) {
                close ();
                throw new GLib.IOError.FAILED ("SPSC geometry invalid on '%s'", _shm_name);
            }
            size_t expected = sizeof (SpscHeader) + ((size_t) hdr->capacity * (size_t) hdr->slot_size);
            if (expected > _mapped_size) {
                close ();
                throw new GLib.IOError.FAILED ("SPSC geometry exceeds mapped size on '%s'", _shm_name);
            }
            _capacity = hdr->capacity;
            _slot_size = hdr->slot_size;
        }

        ~SpscChannel () {
            close ();
        }

        public bool try_push (uint8[] payload) {
            if (_mapped == null || _capacity == 0 || _slot_size < 4) {
                return false;
            }
            if ((uint64) payload.length > (uint64) (_slot_size - 4)) {
                return false;
            }
            SpscHeader* hdr = header_ptr ();

            uint64 w = StorageC.atomic_load_u64_acquire (&hdr->write_idx);
            uint64 r = StorageC.atomic_load_u64_acquire (&hdr->read_idx);
            if ((w - r) >= _capacity) {
                return false; /* Ring full */
            }

            uint32 idx = (uint32) (w % _capacity);
            uint8* dst = slots_ptr () + ((size_t) idx * (size_t) _slot_size);
            uint32 plen = (uint32) payload.length;
            GLib.Memory.copy (dst, &plen, 4);
            if (plen > 0) {
                GLib.Memory.copy (dst + 4, payload, plen);
            }

            StorageC.atomic_store_u64_release (&hdr->write_idx, w + 1);
            if (_event_fd >= 0) {
                StorageC.eventfd_notify (_event_fd);
            }
            return true;
        }

        public bool try_pop (uint8[] out_buf, out size_t bytes_read) {
            bytes_read = 0;
            if (_mapped == null || _capacity == 0 || _slot_size < 4) {
                return false;
            }
            SpscHeader* hdr = header_ptr ();

            uint64 r = StorageC.atomic_load_u64_acquire (&hdr->read_idx);
            uint64 w = StorageC.atomic_load_u64_acquire (&hdr->write_idx);
            if (r == w) {
                return false; /* Ring empty */
            }

            uint32 idx = (uint32) (r % _capacity);
            uint8* src = slots_ptr () + ((size_t) idx * (size_t) _slot_size);
            uint32 plen = 0;
            GLib.Memory.copy (&plen, src, 4);
            if (plen > (_slot_size - 4) || (size_t) plen > out_buf.length) {
                return false;
            }

            if (plen > 0) {
                GLib.Memory.copy (out_buf, src + 4, plen);
            }
            bytes_read = plen;

            uint64 next_r = r + 1;
            StorageC.atomic_store_u64_release (&hdr->read_idx, next_r);
            if (_event_fd >= 0 && next_r == StorageC.atomic_load_u64_acquire (&hdr->write_idx)) {
                StorageC.eventfd_drain (_event_fd);
            }
            return true;
        }

        public void touch_heartbeat () {
            if (_mapped != null) {
                StorageC.atomic_store_u64_release (&header_ptr ()->heartbeat_ns, StorageC.monotonic_ns ());
            }
        }

        public uint64 get_heartbeat_ns () {
            if (_mapped == null) {
                return 0;
            }
            return StorageC.atomic_load_u64_acquire (&header_ptr ()->heartbeat_ns);
        }

        public void set_status (uint32 flags) {
            if (_mapped != null) {
                StorageC.atomic_store_u32_release (&header_ptr ()->status_flags, flags);
            }
        }

        public uint32 get_status () {
            if (_mapped == null) {
                return SpscStatus.ERROR;
            }
            return StorageC.atomic_load_u32_acquire (&header_ptr ()->status_flags);
        }

        public void set_worker_pid (int32 pid) {
            if (_mapped != null) {
                header_ptr ()->worker_pid = pid;
            }
        }

        public int32 get_worker_pid () {
            return (_mapped != null) ? header_ptr ()->worker_pid : 0;
        }

        public void unlink_shm () {
            if (_shm_name != "") {
                StorageC.shm_unlink (_shm_name);
            }
        }

        public void close () {
            if (_mapped != null) {
                StorageC.munmap (_mapped, _mapped_size);
                _mapped = null;
                _mapped_size = 0;
            }
            if (_shm_fd >= 0) {
                StorageC.close (_shm_fd);
                _shm_fd = -1;
            }
            if (_event_fd >= 0) {
                StorageC.close (_event_fd);
                _event_fd = -1;
            }
            if (_is_owner) {
                unlink_shm ();
                _is_owner = false;
            }
        }
    }

    /**
     * Monitors a worker process via pidfd_open in GLib.Unix.FDSource
     * and enforces a 10-second heartbeat_ns timeout. On hang or crash,
     * sends SIGKILL and shm_unlinks /dev/shm.
     */
    public class WorkerWatchdog : GLib.Object {
        public const uint64 HEARTBEAT_TIMEOUT_NS = 10000000000ULL; /* 10 seconds */

        private SpscChannel _channel;
        private int _worker_pid = 0;
        private int _pidfd = -1;
        private GLib.Source? _pidfd_source = null;
        private GLib.Source? _timer_source = null;
        private bool _active = false;

        public signal void worker_failed (string reason);
        public signal void worker_exited_cleanly ();

        public bool is_active {
            get { return _active; }
        }

        public WorkerWatchdog (SpscChannel channel, int worker_pid) {
            _channel = channel;
            _worker_pid = worker_pid;
        }

        ~WorkerWatchdog () {
            stop ();
        }

        public bool start (GLib.MainContext? ctx = null) {
            if (_active || _worker_pid <= 0) {
                return false;
            }
            GLib.MainContext target_ctx = (ctx != null) ? ctx : GLib.MainContext.default ();

            _pidfd = StorageC.pidfd_open (_worker_pid);
            if (_pidfd >= 0) {
                _pidfd_source = StorageC.fd_source_attach (
                    target_ctx,
                    _pidfd,
                    GLib.IOCondition.IN,
                    (fd, cond) => {
                        on_pidfd_ready ();
                        return GLib.Source.REMOVE;
                    }
                );
            }

            var t_src = new GLib.TimeoutSource (1000);
            t_src.set_callback (() => {
                return on_heartbeat_tick ();
            });
            t_src.attach (target_ctx);
            _timer_source = t_src;
            _active = true;
            return true;
        }

        public void stop () {
            _active = false;
            if (_pidfd_source != null) {
                _pidfd_source.destroy ();
                _pidfd_source = null;
            }
            if (_timer_source != null) {
                _timer_source.destroy ();
                _timer_source = null;
            }
            if (_pidfd >= 0) {
                StorageC.close (_pidfd);
                _pidfd = -1;
            }
        }

        private void on_pidfd_ready () {
            if (!_active) {
                return;
            }
            int st = 0;
            StorageC.waitpid_nohang (_worker_pid, out st);
            uint32 status = _channel.get_status ();
            stop ();

            if ((status & SpscStatus.SHUTDOWN) != 0) {
                _channel.unlink_shm ();
                worker_exited_cleanly ();
            } else {
                _channel.unlink_shm ();
                worker_failed ("Worker PID %d exited unexpectedly (status=0x%x)".printf (_worker_pid, status));
            }
        }

        private bool on_heartbeat_tick () {
            if (!_active) {
                return GLib.Source.REMOVE;
            }
            int st = 0;
            int reaped = StorageC.waitpid_nohang (_worker_pid, out st);
            uint32 status = _channel.get_status ();
            if ((status & SpscStatus.SHUTDOWN) != 0) {
                stop ();
                _channel.unlink_shm ();
                worker_exited_cleanly ();
                return GLib.Source.REMOVE;
            }
            if (reaped > 0) {
                stop ();
                _channel.unlink_shm ();
                worker_failed ("Worker PID %d exited unexpectedly (status=0x%x)".printf (_worker_pid, status));
                return GLib.Source.REMOVE;
            }

            uint64 now_ns = StorageC.monotonic_ns ();
            uint64 hb_ns = _channel.get_heartbeat_ns ();
            if (hb_ns > 0 && now_ns > hb_ns && (now_ns - hb_ns) > HEARTBEAT_TIMEOUT_NS) {
                StorageC.kill_sigkill (_worker_pid);
                StorageC.waitpid_nohang (_worker_pid, out st);
                _channel.unlink_shm ();
                stop ();
                worker_failed ("Worker PID %d heartbeat timeout (>10s); sent SIGKILL".printf (_worker_pid));
                return GLib.Source.REMOVE;
            }

            return GLib.Source.CONTINUE;
        }
    }
}
