# Sulimo Engine Architecture & ABI

## 1. Layered Design

Sulimo separates low-level C11 compute/syscall primitives from Vala/GObject orchestration via a single header contract:

1. **`libsulimo-kernels.a` (`src/sulimo-kernels/`)**
   - **`sulimo-abi.h` & `sulimo-kernels.vapi`**: Defines `SulimoHwProfile` (320B), `SulimoTensorDesc` (96B), `SulimoVkMatmulPush` (32B), `SulimoVkNormPush` (32B), `SulimoVkRopePush` (32B), `SulimoVkAttnPush` (48B), `SulimoSamplerParams` (48B), `SulimoPerfStats` (56B), and cache-line padded `SulimoSpscHeader` (192B).
   - **`sulimo_hal.c`**: Zero-root hardware probe. Parses `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus` for Alder Lake+ P/E masks, parses `/sys/firmware/dmi/entries/17-*` for DDR4 UDIMM/SODIMM topology, and falls back to `sulimo_dram_probe_15ms()` (multi-threaded 128 MB AVX2 read) when DMI is `0400` root-only.
   - **`sulimo_kernels_cpu.c`**: Runtime `CPUID`+`XGETBV` dispatch between `avx2,fma` and `avx2,fma,avxvnni` targets. Implements 4-row micro-tiled `Q4_K` and `AVX-VNNI` GEMV, `Q8_0` GEMV, `RMSNorm`, `RoPE`, `SiLU*Mul`, `Softmax`, and `imatrix` row quantizers.
   - **`sulimo_sampler.c`**: Reuses a `_Thread_local` candidate scratch buffer, performs $O(\text{recent})$ repetition penalty deduplication, 64-bit grammar bitmasking, AVX2 softmax, and Hoare partial quickselect for Top-K.

2. **`libsulimo-core.a` (`src/sulimo-core/`)**
   - **`arena.vala`**: `Sulimo.MemoryArena` backed by anonymous `mmap`/`munmap` (`> 1 MB`) with `mlock` support and `/proc/self/statm` RSS tracking.
   - **`gguf-reader.vala`**: Bounds- and overflow-checked GGUF v2/v3 parser supporting all standard GGML types (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`), `sulimo.anti4k_pad_bytes`, bounded array skipping (`MAX_ARRAY_DEPTH = 16`), and tokenizer/chat-template metadata extraction.
   - **`storage-engine.vala` & `sulimo_storage_c.c`**: Hybrid Partial-Layer Pinning (`mlock` for layers fitting the DDR4 budget, 3-layer ring buffer streaming for remaining layers via raw `<linux/io_uring.h>` syscalls with automatic `seccomp` fallback to `preadv2` + `POSIX_FADV_DONTNEED`), MoE sparse expert fetch, and NVMe `hwmon` thermal throttling above `72°C`.
   - **`prefix-kv-cache.vala`**: Radix-tree prefix KV-cache (`Q8_0`/`Q4_0`) with token-level rollback, slot reclamation, and `SKVC v2` disk persistence (`fallocate` on EXT4, `FS_NOCOW_FL` on BTRFS, `FICLONERANGE` branch cloning).
   - **`compute-pool.vala`**: P-core/E-core pinned worker pool with serialized `parallel_for()`, chunked task claiming, and safe `shutdown()` barrier.
   - **`spsc-ipc.vala`**: Lock-free SPSC shared memory ring (`O_EXCL` creation, `eventfd` wakeup, `pidfd_open` monitoring, 10s heartbeat watchdog, and `waitpid(WNOHANG)` zombie reaping).

3. **`libsulimo-vk.a` (`src/sulimo-vk/`)**
   - **`sulimo_vk.c`**: Loads `libvulkan.so.1` via `dlopen()` only when `igpu_vulkan_eligible` is true. Maps `HOST_VISIBLE | DEVICE_LOCAL` buffers directly on Intel UMA, uses `HOST_CACHED` staging for CPU readback, and supports batched command-buffer submission (`sulimo_vk_begin_batch` / `sulimo_vk_end_batch_and_wait`).
   - **`shaders/*.comp`**: Compute shaders for `matmul_q4_k`, `matmul_q8_0`, `rmsnorm`, `rope`, and `flash_attn_decode` aligned to `sulimo-abi.h` push constants.
