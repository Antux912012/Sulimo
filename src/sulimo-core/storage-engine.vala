namespace Sulimo {
    public class LayerSpan : GLib.Object {
        public int layer_idx;
        public uint64 file_offset;
        public uint64 total_bytes;
        public bool is_pinned;
        public MemoryArena? pinned_arena;

        public LayerSpan (int idx) {
            this.layer_idx = idx;
            this.file_offset = uint64.MAX;
            this.total_bytes = 0;
            this.is_pinned = false;
            this.pinned_arena = null;
        }
    }

    /**
     * Hybrid Partial-Layer Pinning + 3-layer io_uring/O_DIRECT ring buffer +
     * MoE Sparse Expert Fetch + NVMe Thermal Guard.
     */
    public class StorageEngine : GLib.Object {
        public const int RING_SLOTS = 3;
        public const int32 THERMAL_THRESHOLD_MC = 72000; /* 72.0 C */

        private HwProfile _profile;
        private GgufReader? _gguf = null;
        private StorageC.IoRing? _ring = null;
        private GLib.Mutex _ring_mutex = GLib.Mutex ();
        private int _direct_fd = -1;
        private int _buffered_fd = -1;
        private uint32 _dio_align = 4096;

        private GLib.GenericArray<LayerSpan> _layers;
        private MemoryArena?[] _ring_arenas = new MemoryArena?[RING_SLOTS];
        private int[] _ring_layer_idx = new int[RING_SLOTS];
        private bool[] _ring_inflight = new bool[RING_SLOTS];
        private int _ring_cursor = 0;

        public uint32 pinned_layers { get; private set; default = 0; }
        public uint32 total_layers { get; private set; default = 0; }
        public uint64 ddr_budget_bytes { get; private set; default = 0; }
        public bool using_uring_fallback {
            get { return _ring == null || _ring.is_fallback (); }
        }

        public StorageEngine (HwProfile profile) {
            _profile = profile;
            _dio_align = (profile.dio_align_bytes > 0) ? profile.dio_align_bytes : 4096U;
            _layers = new GLib.GenericArray<LayerSpan> ();
            for (int i = 0; i < RING_SLOTS; i++) {
                _ring_layer_idx[i] = -1;
                _ring_inflight[i] = false;
            }
        }

        ~StorageEngine () {
            unload ();
        }

        public static uint64 compute_ddr_budget_bytes (uint64 override_budget = 0) {
            if (override_budget > 0) {
                return override_budget;
            }
            uint64 avail = StorageC.get_avail_ram_bytes ();
            uint64 reserve = 512ULL * 1024ULL * 1024ULL; /* 512 MB OS reserve */
            if (avail <= reserve) {
                return avail / 2;
            }
            uint64 usable = avail - reserve;
            return (usable * 3) / 4; /* 75% of usable RAM */
        }

        public void open_model (GgufReader gguf, uint64 budget_override = 0) throws GLib.Error {
            unload ();
            _gguf = gguf;
            total_layers = gguf.layer_count;
            ddr_budget_bytes = compute_ddr_budget_bytes (budget_override);

            _direct_fd = StorageC.open_direct (gguf.file_path, 0 /* O_RDONLY */, 0);
            if (_direct_fd < 0) {
                throw new GLib.IOError.FAILED (
                    "Failed to open model file '%s' (err=%d)",
                    gguf.file_path,
                    _direct_fd
                );
            }
            _buffered_fd = StorageC.open_buffered (gguf.file_path, 0 /* O_RDONLY */, 0);

            _ring = new StorageC.IoRing (32);

            for (uint32 l = 0; l < total_layers; l++) {
                _layers.add (new LayerSpan ((int) l));
            }

            /* Group tensor spans per layer */
            for (uint32 i = 0; i < gguf.tensor_count; i++) {
                unowned GgufTensorEntry? entry = gguf.get_tensor (i);
                if (entry == null) {
                    continue;
                }
                int lidx = entry.desc.layer_idx;
                if (lidx < 0 || (uint32) lidx >= total_layers) {
                    continue;
                }
                var span = _layers.get ((uint) lidx);
                if (entry.desc.offset < span.file_offset) {
                    span.file_offset = entry.desc.offset;
                }
                uint64 end = entry.desc.offset + entry.desc.size_bytes;
                if (span.file_offset != uint64.MAX) {
                    uint64 cur_end = span.file_offset + span.total_bytes;
                    if (end > cur_end) {
                        span.total_bytes = end - span.file_offset;
                    }
                }
            }

            /* Hybrid Partial-Layer Pinning: pin first K layers within DDR4 budget */
            uint64 used_budget = 0;
            uint32 pinned = 0;
            size_t max_unpinned_size = 0;

            for (uint32 l = 0; l < total_layers; l++) {
                var span = _layers.get (l);
                if (span.total_bytes == 0 || span.file_offset == uint64.MAX) {
                    continue;
                }

                if (used_budget + span.total_bytes <= ddr_budget_bytes && pinned == l) {
                    var arena = new MemoryArena ((size_t) span.total_bytes, true);
                    ssize_t n = read_aligned_or_buffered (
                        arena.data,
                        (size_t) span.total_bytes,
                        span.file_offset,
                        false
                    );
                    if (n < 0 || (uint64) n != span.total_bytes) {
                        arena.unload ();
                        throw new GLib.IOError.FAILED ("Short read pinning layer %u", l);
                    }
                    span.pinned_arena = arena;
                    span.is_pinned = true;
                    used_budget += span.total_bytes;
                    pinned++;
                } else {
                    if ((size_t) span.total_bytes > max_unpinned_size) {
                        max_unpinned_size = (size_t) span.total_bytes;
                    }
                }
            }
            pinned_layers = pinned;

            /* Allocate 3-layer ring buffer staging arenas for streamed N - K layers */
            if (max_unpinned_size > 0) {
                size_t aligned_slot = align_up (max_unpinned_size + (2 * _dio_align), _dio_align);
                for (int s = 0; s < RING_SLOTS; s++) {
                    _ring_arenas[s] = new MemoryArena (aligned_slot, false);
                    _ring_layer_idx[s] = -1;
                    _ring_inflight[s] = false;
                }
            }
        }

        public void* get_pinned_layer_ptr (int layer_idx, out uint64 span_file_offset) {
            span_file_offset = 0;
            if (layer_idx < 0 || (uint32) layer_idx >= total_layers) {
                return null;
            }
            var span = _layers.get ((uint) layer_idx);
            if (span.is_pinned && span.pinned_arena != null) {
                span_file_offset = span.file_offset;
                return span.pinned_arena.data;
            }
            return null;
        }

        public uint64 get_layer_file_offset (int layer_idx) {
            if (layer_idx < 0 || (uint32) layer_idx >= total_layers) {
                return 0;
            }
            return _layers.get ((uint) layer_idx).file_offset;
        }

        public bool prefetch_layer (int layer_idx) {
            if (layer_idx < 0 || (uint32) layer_idx >= total_layers) {
                return false;
            }
            var span = _layers.get ((uint) layer_idx);
            if (span.is_pinned || span.total_bytes == 0) {
                return true;
            }

            _ring_mutex.lock ();
            try {
                if (_ring == null || _direct_fd < 0) {
                    return false;
                }

                int slot = _ring_cursor;
                _ring_cursor = (_ring_cursor + 1) % RING_SLOTS;

                if (_ring_arenas[slot] == null) {
                    return false;
                }

                /* Drain if slot is still in-flight before reusing its buffer */
                while (_ring_inflight[slot]) {
                    uint64 udata = 0;
                    int32 res = 0;
                    if (_ring.wait_cqe (out udata, out res) < 0) {
                        _ring_inflight[slot] = false;
                        break;
                    }
                    if (udata < RING_SLOTS) {
                        _ring_inflight[(int) udata] = false;
                        if (res < 0) {
                            _ring_layer_idx[(int) udata] = -1;
                        }
                    }
                }

                uint64 aligned_off = (span.file_offset / _dio_align) * _dio_align;
                uint64 head_pad = span.file_offset - aligned_off;
                size_t read_len = align_up ((size_t) (head_pad + span.total_bytes), _dio_align);

                if (read_len > _ring_arenas[slot].size) {
                    return false;
                }

                _ring_layer_idx[slot] = -1;
                int rc = _ring.submit_read (
                    _direct_fd,
                    _ring_arenas[slot].data,
                    read_len,
                    aligned_off,
                    (uint64) slot
                );
                if (rc == 0) {
                    _ring_layer_idx[slot] = layer_idx;
                    _ring_inflight[slot] = true;
                    return true;
                }
                return false;
            } finally {
                _ring_mutex.unlock ();
            }
        }

        public void* acquire_layer (int layer_idx, out size_t out_bytes) throws GLib.Error {
            out_bytes = 0;
            if (layer_idx < 0 || (uint32) layer_idx >= total_layers) {
                throw new GLib.IOError.INVALID_ARGUMENT ("Invalid layer_idx %d", layer_idx);
            }

            var span = _layers.get ((uint) layer_idx);
            out_bytes = (size_t) span.total_bytes;

            if (span.is_pinned && span.pinned_arena != null) {
                return span.pinned_arena.data;
            }

            if (span.total_bytes == 0 || _direct_fd < 0) {
                return null;
            }

            check_thermal_guard ();

            _ring_mutex.lock ();
            try {
                /* Check if already prefetched in 3-layer ring */
                for (int s = 0; s < RING_SLOTS; s++) {
                    if (_ring_layer_idx[s] == layer_idx && _ring_arenas[s] != null) {
                        while (_ring_inflight[s] && _ring != null) {
                            uint64 udata = 0;
                            int32 res = 0;
                            int w = _ring.wait_cqe (out udata, out res);
                            if (w < 0) {
                                _ring_inflight[s] = false;
                                _ring_layer_idx[s] = -1;
                                throw new GLib.IOError.FAILED (
                                    "io_uring wait_cqe failed for layer %d (err=%d)",
                                    layer_idx,
                                    w
                                );
                            }
                            if (udata < RING_SLOTS) {
                                _ring_inflight[(int) udata] = false;
                                if (res < 0) {
                                    _ring_layer_idx[(int) udata] = -1;
                                    if ((int) udata == s) {
                                        throw new GLib.IOError.FAILED (
                                            "Async read failed for layer %d (res=%d)",
                                            layer_idx,
                                            res
                                        );
                                    }
                                }
                            }
                            if ((int) udata == s) {
                                break;
                            }
                        }
                        uint64 aligned_off = (span.file_offset / _dio_align) * _dio_align;
                        uint64 head_pad = span.file_offset - aligned_off;
                        return (void*) ((uint8*) _ring_arenas[s].data + head_pad);
                    }
                }

                /* Synchronous fallback read into current ring slot using O_DIRECT-aligned offset/length */
                int slot = _ring_cursor;
                _ring_cursor = (_ring_cursor + 1) % RING_SLOTS;
                if (_ring_arenas[slot] == null) {
                    throw new GLib.IOError.FAILED ("Ring arena not initialized");
                }

                while (_ring_inflight[slot] && _ring != null) {
                    uint64 udata = 0;
                    int32 res = 0;
                    if (_ring.wait_cqe (out udata, out res) < 0) {
                        _ring_inflight[slot] = false;
                        break;
                    }
                    if (udata < RING_SLOTS) {
                        _ring_inflight[(int) udata] = false;
                        if (res < 0) {
                            _ring_layer_idx[(int) udata] = -1;
                        }
                    }
                }

                uint64 aligned_off = (span.file_offset / _dio_align) * _dio_align;
                uint64 head_pad = span.file_offset - aligned_off;
                size_t read_len = align_up ((size_t) (head_pad + span.total_bytes), _dio_align);
                if (read_len <= _ring_arenas[slot].size) {
                    ssize_t n = StorageC.pread_exact (
                        _direct_fd,
                        _ring_arenas[slot].data,
                        read_len,
                        aligned_off
                    );
                    if (n >= (ssize_t) (head_pad + span.total_bytes)) {
                        _ring_layer_idx[slot] = layer_idx;
                        _ring_inflight[slot] = false;
                        return (void*) ((uint8*) _ring_arenas[slot].data + head_pad);
                    }
                }

                if (_buffered_fd >= 0) {
                    ssize_t bn = StorageC.pread_exact (
                        _buffered_fd,
                        _ring_arenas[slot].data,
                        (size_t) span.total_bytes,
                        span.file_offset
                    );
                    if (bn >= 0 && (uint64) bn == span.total_bytes) {
                        _ring_layer_idx[slot] = -1;
                        _ring_inflight[slot] = false;
                        return _ring_arenas[slot].data;
                    }
                }

                throw new GLib.IOError.FAILED ("Failed reading layer %d", layer_idx);
            } finally {
                _ring_mutex.unlock ();
            }
        }

        /**
         * MoE Sparse Expert Fetch: loads only the selected router expert tensors
         * for the given layer, skipping inactive experts.
         */
        public size_t fetch_moe_experts (
            int layer_idx,
            int32[] active_experts,
            void* out_buf,
            size_t out_cap
        ) throws GLib.Error {
            if (_gguf == null || _direct_fd < 0 || out_buf == null) {
                return 0;
            }

            check_thermal_guard ();

            size_t written = 0;
            uint8* dst = (uint8*) out_buf;

            _ring_mutex.lock ();
            try {
                for (uint32 i = 0; i < _gguf.tensor_count; i++) {
                    unowned GgufTensorEntry? entry = _gguf.get_tensor (i);
                    if (entry == null) {
                        continue;
                    }
                    if (entry.desc.layer_idx != layer_idx) {
                        continue;
                    }
                    if ((entry.desc.flags & TensorFlags.MOE_EXPERT) == 0) {
                        continue;
                    }

                    bool selected = false;
                    for (int e = 0; e < active_experts.length; e++) {
                        if (entry.desc.expert_idx == active_experts[e]) {
                            selected = true;
                            break;
                        }
                    }
                    if (!selected) {
                        continue;
                    }

                    if (written + entry.desc.size_bytes > out_cap) {
                        throw new GLib.IOError.NO_SPACE ("MoE staging buffer too small");
                    }

                    ssize_t n = read_aligned_or_buffered (
                        dst + written,
                        (size_t) entry.desc.size_bytes,
                        entry.desc.offset,
                        true
                    );
                    if (n < 0 || (uint64) n != entry.desc.size_bytes) {
                        throw new GLib.IOError.FAILED ("Short read fetching MoE expert %d", entry.desc.expert_idx);
                    }
                    written += (size_t) entry.desc.size_bytes;
                }
                return written;
            } finally {
                _ring_mutex.unlock ();
            }
        }

        /**
         * NVMe Thermal Guard: inserts adaptive 2-5 ms micro-pauses if NVMe > 72 C.
         */
        public double check_thermal_guard () {
            int32 temp_mc = StorageC.read_nvme_temp_mc ();
            if (temp_mc < 0) {
                return -1.0;
            }
            if (temp_mc > THERMAL_THRESHOLD_MC) {
                int32 excess = temp_mc - THERMAL_THRESHOLD_MC;
                /* Scale linearly from 2000 us (72 C) to 5000 us (>= 85 C) */
                ulong pause_us = 2000 + (ulong) ((excess * 3000L) / 13000L);
                if (pause_us > 5000) {
                    pause_us = 5000;
                }
                GLib.Thread.usleep (pause_us);
            }
            return (double) temp_mc / 1000.0;
        }

        public void unload () {
            for (uint i = 0; i < _layers.length; i++) {
                var span = _layers.get (i);
                if (span.pinned_arena != null) {
                    span.pinned_arena.unload ();
                    span.pinned_arena = null;
                }
            }
            _layers.remove_range (0, _layers.length);

            _ring_mutex.lock ();
            for (int s = 0; s < RING_SLOTS; s++) {
                if (_ring_arenas[s] != null) {
                    _ring_arenas[s].unload ();
                    _ring_arenas[s] = null;
                }
                _ring_layer_idx[s] = -1;
                _ring_inflight[s] = false;
            }
            _ring = null;
            _ring_mutex.unlock ();

            if (_direct_fd >= 0) {
                StorageC.close (_direct_fd);
                _direct_fd = -1;
            }
            if (_buffered_fd >= 0) {
                StorageC.close (_buffered_fd);
                _buffered_fd = -1;
            }
            _gguf = null;
            pinned_layers = 0;
            total_layers = 0;
        }

        private ssize_t read_aligned_or_buffered (
            void* dst,
            size_t len,
            uint64 offset,
            bool use_ring
        ) {
            if (len == 0) {
                return 0;
            }

            size_t align = (_dio_align > 0) ? (size_t) _dio_align : 4096;
            bool off_aligned = (offset % align) == 0;
            bool len_aligned = (len % align) == 0;
            bool ptr_aligned = (((size_t) dst) % align) == 0;

            if (_direct_fd >= 0 && off_aligned && len_aligned && ptr_aligned) {
                ssize_t n = (use_ring && _ring != null)
                    ? (ssize_t) _ring.read (_direct_fd, dst, len, offset)
                    : StorageC.pread_exact (_direct_fd, dst, len, offset);
                if (n >= 0 && (size_t) n == len) {
                    return n;
                }
            }

            if (_direct_fd >= 0) {
                uint64 aligned_off = (offset / align) * align;
                uint64 head_pad = offset - aligned_off;
                size_t read_len = align_up ((size_t) head_pad + len, _dio_align);
                void* bounce = StorageC.alloc_aligned (align, read_len);
                if (bounce != null) {
                    ssize_t n = (use_ring && _ring != null)
                        ? (ssize_t) _ring.read (_direct_fd, bounce, read_len, aligned_off)
                        : StorageC.pread_exact (_direct_fd, bounce, read_len, aligned_off);
                    if (n >= (ssize_t) (head_pad + len)) {
                        GLib.Memory.copy (dst, (uint8*) bounce + head_pad, len);
                        StorageC.free_aligned (bounce);
                        return (ssize_t) len;
                    }
                    StorageC.free_aligned (bounce);
                }
            }

            if (_buffered_fd >= 0) {
                return StorageC.pread_exact (_buffered_fd, dst, len, offset);
            }
            return -1;
        }

        private static size_t align_up (size_t val, uint32 align) {
            size_t a = (align > 0) ? (size_t) align : 4096;
            size_t rem = val % a;
            return (rem == 0) ? val : val + (a - rem);
        }
    }
}
