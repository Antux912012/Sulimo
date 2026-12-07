namespace Sulimo {
    public delegate void ComputeTaskFunc (uint32 index);
    public delegate void IoTaskFunc ();

    private class IoWorkItem : GLib.Object {
        public IoTaskFunc? fn;
        public IoWorkItem (owned IoTaskFunc fn) {
            this.fn = (owned) fn;
        }
    }

    /**
     * Asymmetric P-Core / E-Core thread pool:
     * - Compute threads pinned to p_core_mask, capped by recommended_compute_threads
     *   to avoid DDR4 SODIMM memory-controller saturation.
     * - I/O threads pinned to e_core_mask.
     */
    public class ComputePool : GLib.Object {
        private HwProfile _profile;
        private uint32 _compute_thread_count = 1;
        private uint32 _io_thread_count = 1;

        private GLib.Thread<void*>[] _compute_threads;
        private GLib.Thread<void*>[] _io_threads;

        private GLib.Mutex _call_mutex = GLib.Mutex ();
        private GLib.Mutex _compute_mutex = GLib.Mutex ();
        private GLib.Cond _compute_cond = GLib.Cond ();
        private GLib.Cond _compute_done_cond = GLib.Cond ();
        private bool _shutdown = false;

        private unowned ComputeTaskFunc? _active_fn = null;
        private uint32 _active_total = 0;
        private uint32 _active_next = 0;
        private uint32 _active_completed = 0;
        private uint32 _active_chunk = 1;
        private uint32 _active_workers = 0;
        private uint64 _generation = 0;

        private GLib.AsyncQueue<IoWorkItem> _io_queue = new GLib.AsyncQueue<IoWorkItem> ();

        public uint32 compute_threads {
            get { return _compute_thread_count; }
        }

        public uint32 io_threads {
            get { return _io_thread_count; }
        }

        public ComputePool (HwProfile profile) {
            _profile = profile;

            uint32 rec = (profile.recommended_compute_threads > 0)
                ? profile.recommended_compute_threads
                : 2U;
            uint32 p_cap = (profile.p_core_count > 0) ? profile.p_core_count : rec;
            _compute_thread_count = uint32.min (rec, p_cap);
            if (_compute_thread_count == 0) {
                _compute_thread_count = 1;
            }

            _io_thread_count = (profile.e_core_count > 0)
                ? uint32.min (profile.e_core_count, 2U)
                : 1U;

            _compute_threads = new GLib.Thread<void*>[_compute_thread_count];
            for (uint32 i = 0; i < _compute_thread_count; i++) {
                uint32 tid = i;
                _compute_threads[i] = new GLib.Thread<void*> ("sulimo-comp", () => {
                    return compute_worker_loop (tid);
                });
            }

            _io_threads = new GLib.Thread<void*>[_io_thread_count];
            for (uint32 i = 0; i < _io_thread_count; i++) {
                uint32 tid = i;
                _io_threads[i] = new GLib.Thread<void*> ("sulimo-io", () => {
                    return io_worker_loop (tid);
                });
            }
        }

        ~ComputePool () {
            shutdown ();
        }

        public void parallel_for (uint32 count, ComputeTaskFunc fn) {
            if (count == 0) {
                return;
            }

            _call_mutex.lock ();
            try {
                if (count == 1 || _compute_thread_count <= 1) {
                    if (!_shutdown) {
                        for (uint32 i = 0; i < count; i++) {
                            fn (i);
                        }
                    }
                    return;
                }

                _compute_mutex.lock ();
                if (_shutdown) {
                    _compute_mutex.unlock ();
                    return;
                }
                _active_fn = fn;
                _active_total = count;
                _active_next = 0;
                _active_completed = 0;
                uint32 target_chunks = _compute_thread_count * 4U;
                _active_chunk = uint32.max (1U, uint32.min (64U, count / target_chunks));
                _generation++;
                _compute_cond.broadcast ();

                while ((_active_completed < _active_total && !_shutdown) || _active_workers > 0) {
                    _compute_done_cond.wait (_compute_mutex);
                }
                _active_fn = null;
                _compute_mutex.unlock ();
            } finally {
                _call_mutex.unlock ();
            }
        }

        public void submit_io (owned IoTaskFunc fn) {
            if (_shutdown) {
                return;
            }
            _io_queue.push (new IoWorkItem ((owned) fn));
        }

        public void shutdown () {
            _compute_mutex.lock ();
            if (_shutdown) {
                _compute_mutex.unlock ();
                return;
            }
            _shutdown = true;
            _compute_cond.broadcast ();
            _compute_done_cond.broadcast ();
            while (_active_workers > 0) {
                _compute_done_cond.wait (_compute_mutex);
            }
            _compute_mutex.unlock ();

            for (uint32 i = 0; i < _io_thread_count; i++) {
                _io_queue.push (new IoWorkItem (() => {}));
            }

            for (int i = 0; i < _compute_threads.length; i++) {
                if (_compute_threads[i] != null) {
                    _compute_threads[i].join ();
                    _compute_threads[i] = null;
                }
            }
            for (int i = 0; i < _io_threads.length; i++) {
                if (_io_threads[i] != null) {
                    _io_threads[i].join ();
                    _io_threads[i] = null;
                }
            }
        }

        private void* compute_worker_loop (uint32 worker_id) {
            pin_to_mask (_profile.p_core_mask);

            uint64 seen_gen = 0;
            while (true) {
                _compute_mutex.lock ();
                while (!_shutdown && _generation == seen_gen) {
                    _compute_cond.wait (_compute_mutex);
                }
                if (_shutdown) {
                    _compute_mutex.unlock ();
                    break;
                }
                seen_gen = _generation;

                while (!_shutdown) {
                    uint32 start = _active_next;
                    if (start >= _active_total) {
                        break;
                    }
                    uint32 end = uint32.min (start + _active_chunk, _active_total);
                    _active_next = end;
                    unowned ComputeTaskFunc? fn = _active_fn;
                    _active_workers++;
                    _compute_mutex.unlock ();

                    if (fn != null) {
                        for (uint32 idx = start; idx < end; idx++) {
                            fn (idx);
                        }
                    }

                    _compute_mutex.lock ();
                    _active_workers--;
                    _active_completed += (end - start);
                    if ((_active_completed >= _active_total || _shutdown) && _active_workers == 0) {
                        _compute_done_cond.broadcast ();
                    }
                }
                _compute_mutex.unlock ();
            }
            return null;
        }

        private void* io_worker_loop (uint32 worker_id) {
            if (_profile.e_core_count > 0) {
                pin_to_mask (_profile.e_core_mask);
            } else {
                pin_to_mask (_profile.p_core_mask);
            }

            while (!_shutdown) {
                var item = _io_queue.pop ();
                if (_shutdown) {
                    break;
                }
                if (item != null && item.fn != null) {
                    item.fn ();
                }
            }
            return null;
        }

        private static void pin_to_mask (uint64* mask) {
            uint64[] arr = new uint64[16];
            bool any = false;
            for (int i = 0; i < 16; i++) {
                arr[i] = mask[i];
                if (arr[i] != 0) {
                    any = true;
                }
            }
            if (any) {
                Sulimo.pin_thread_mask (arr);
            }
        }
    }
}
