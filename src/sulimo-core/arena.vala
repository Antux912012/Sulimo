namespace Sulimo {
    /**
     * Zero-fragmentation memory arena using mmap (> 1 MB) with optional mlock
     * and deterministic munmap on unload() or object destruction.
     */
    public class MemoryArena : GLib.Object {
        public const size_t MMAP_THRESHOLD_BYTES = 1048576; /* 1 MB */

        private void* _data = null;
        private size_t _size = 0;
        private bool _is_mmap = false;
        private bool _is_locked = false;

        public void* data {
            get { return _data; }
        }

        public size_t size {
            get { return _size; }
        }

        public bool is_locked {
            get { return _is_locked; }
        }

        public bool is_loaded {
            get { return _data != null; }
        }

        public MemoryArena (size_t capacity_bytes, bool mlock_pages = false) throws GLib.Error {
            if (capacity_bytes == 0) {
                throw new GLib.IOError.INVALID_ARGUMENT ("MemoryArena capacity must be > 0");
            }

            if (capacity_bytes > MMAP_THRESHOLD_BYTES || mlock_pages) {
                int err = 0;
                void* ptr = StorageC.mmap_anon (capacity_bytes, true, out err);
                if (ptr == null) {
                    throw new GLib.IOError.FAILED (
                        "mmap_anon(%zu) failed: errno=%d",
                        capacity_bytes,
                        err
                    );
                }
                _data = ptr;
                _size = capacity_bytes;
                _is_mmap = true;
            } else {
                _data = GLib.malloc0 (capacity_bytes);
                _size = capacity_bytes;
                _is_mmap = false;
            }

            if (mlock_pages) {
                lock_pages ();
            }
        }

        ~MemoryArena () {
            unload ();
        }

        public bool lock_pages () {
            if (_data == null || _size == 0 || _is_locked) {
                return _is_locked;
            }
            if (StorageC.mlock (_data, _size) == 0) {
                _is_locked = true;
            }
            return _is_locked;
        }

        public bool unlock_pages () {
            if (_data == null || !_is_locked) {
                return true;
            }
            if (StorageC.munlock (_data, _size) == 0) {
                _is_locked = false;
                return true;
            }
            return false;
        }

        public void advise_dontneed () {
            if (_data != null && _size > 0 && _is_mmap) {
                StorageC.madvise_dontneed (_data, _size);
            }
        }

        public void unload () {
            if (_data == null) {
                return;
            }
            if (_is_locked) {
                StorageC.munlock (_data, _size);
                _is_locked = false;
            }
            if (_is_mmap) {
                StorageC.munmap (_data, _size);
            } else {
                GLib.free (_data);
            }
            _data = null;
            _size = 0;
            _is_mmap = false;
        }

        public static double get_process_rss_mb () {
            uint64 rss = StorageC.get_rss_bytes ();
            return (double) rss / (1024.0 * 1024.0);
        }
    }
}
