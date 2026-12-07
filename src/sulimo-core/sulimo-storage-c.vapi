[CCode (cprefix = "sulimo_c_", lower_case_cprefix = "sulimo_c_", cheader_filename = "sulimo_storage_c.h")]
namespace Sulimo.StorageC {
    [CCode (cname = "SulimoIoRing", free_function = "sulimo_c_uring_destroy", has_type_id = false)]
    [Compact]
    public class IoRing {
        [CCode (cname = "sulimo_c_uring_create")]
        public IoRing (uint32 entries);

        [CCode (cname = "sulimo_c_uring_is_fallback")]
        public bool is_fallback ();

        [CCode (cname = "sulimo_c_uring_read")]
        public int read (int fd, void* buf, size_t len, uint64 offset);

        [CCode (cname = "sulimo_c_uring_submit_read")]
        public int submit_read (int fd, void* buf, size_t len, uint64 offset, uint64 user_data);

        [CCode (cname = "sulimo_c_uring_wait_cqe")]
        public int wait_cqe (out uint64 out_user_data, out int32 out_res);
    }

    /* Memory & Arena */
    public static void* alloc_aligned (size_t align, size_t size);
    public static void free_aligned (void* ptr);
    public static void* mmap_anon (size_t size, bool huge_hint, out int out_errno);
    public static void* mmap_file (int fd, uint64 offset, size_t size, bool writable, out int out_errno);
    public static int munmap (void* addr, size_t size);
    public static int mlock ([CCode (type = "const void*")] void* addr, size_t size);
    public static int munlock ([CCode (type = "const void*")] void* addr, size_t size);
    public static int madvise_dontneed (void* addr, size_t size);
    public static int madvise_sequential (void* addr, size_t size);
    public static uint64 get_rss_bytes ();
    public static uint64 get_avail_ram_bytes ();

    /* Filesystem & Direct I/O */
    public static int open_direct (string path, int flags, uint32 mode);
    public static int open_buffered (string path, int flags, uint32 mode);
    public static int close (int fd);
    public static uint64 file_size (int fd);
    public static Sulimo.FsType statfs_type (string path);
    public static uint32 statx_dio_align (int fd, string? path);
    public static int fallocate_contiguous (int fd, uint64 offset, uint64 len);
    public static int fiemap_extent_count (int fd, uint64 offset, uint64 len, out uint32 out_extents);
    public static int ficlonerange (int src_fd, uint64 src_off, int dst_fd, uint64 dst_off, uint64 len);
    public static int set_btrfs_nocow (int fd);
    public static ssize_t pread_exact (int fd, void* buf, size_t len, uint64 offset);
    public static ssize_t pwrite_exact (int fd, [CCode (type = "const void*")] void* buf, size_t len, uint64 offset);

    /* NVMe Thermal Guard */
    public static int32 read_nvme_temp_mc ();

    /* SPSC Shared Memory & Watchdog */
    public static int shm_open (string name, int oflag, uint32 mode);
    public static int shm_create_excl (string name, uint32 mode);
    public static int shm_unlink (string name);
    public static int ftruncate (int fd, uint64 size);
    public static uint64 atomic_load_u64_acquire ([CCode (type = "const uint64_t*")] uint64* ptr);
    public static void atomic_store_u64_release (uint64* ptr, uint64 val);
    public static uint32 atomic_load_u32_acquire ([CCode (type = "const uint32_t*")] uint32* ptr);
    public static void atomic_store_u32_release (uint32* ptr, uint32 val);
    public static uint64 monotonic_ns ();
    public static int eventfd_create (uint32 initval);
    public static int eventfd_notify (int efd);
    public static int eventfd_drain (int efd);
    public static int pidfd_open (int pid);
    public static int kill_sigkill (int pid);
    public static int waitpid_nohang (int pid, out int status_out);

    [CCode (cname = "SulimoFdReadyFunc", has_target = true)]
    public delegate bool FdReadyFunc (int fd, GLib.IOCondition cond);

    public static GLib.Source? fd_source_attach (
        GLib.MainContext? ctx,
        int fd,
        GLib.IOCondition condition,
        owned FdReadyFunc cb
    );

    [CCode (cheader_filename = "glib-unix.h", cname = "g_unix_fd_source_new")]
    public static GLib.Source unix_fd_source_new (int fd, GLib.IOCondition condition);
}
