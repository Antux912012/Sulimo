# Sulimo

**Sulimo** is a local LLM inference engine and model-optimization toolkit written in **Pure Vala** and **C11**, engineered natively for **GNU/Linux** on **Intel Core 4th–12th+ Gen** processors (`Haswell` through `Alder Lake` / `Raptor Lake`), **DDR4 UDIMM/SODIMM** memory topologies, and **EXT4 / BTRFS** storage.

Sulimo serves as the default, zero-overhead in-process engine inside **[Valinor](https://github.com/Antux912012/Valinor)** (its companion GTK4/Libadwaita desktop application) and also provides the standalone `sulimo-opt` CLI for hardware probing, GGUF repacking, imatrix quantization, and kernel micro-benchmarking.

---

## Key Capabilities

| Layer | Component | What It Does |
| :--- | :--- | :--- |
| **ABI Contract** | [`sulimo-abi.h`](src/sulimo-kernels/sulimo-abi.h) | Single Source of Truth C11 ABI (`0x00010000`) with `_Static_assert` layout verification and Vala bindings ([`sulimo-kernels.vapi`](src/sulimo-kernels/sulimo-kernels.vapi)). |
| **Zero-Root HAL** | [`sulimo_hal.c`](src/sulimo-kernels/sulimo_hal.c) | Detects Intel generation, `AVX2`/`FMA3`/`BMI2`/`AVX_VNNI`/`F16C` via `CPUID`+`XGETBV`, P/E-core `cpu_set_t` masks, SMBIOS Type 17 (with multi-threaded 128 MB >LLC **15 ms DRAM Bandwidth Probe** fallback), `statfs`, `statx(STATX_DIOALIGN)`, `io_uring` `seccomp` probe, NVMe `hwmon`, and Intel RAPL. |
| **CPU SIMD Kernels** | [`sulimo_kernels_cpu.c`](src/sulimo-kernels/sulimo_kernels_cpu.c) | Runtime-dispatched `Q4_K` Anti-4K-Aliasing (64-byte stride padding + L1d 32 KB tile blocking + `_MM_HINT_NTA`), 4-row micro-tiled `AVX-VNNI` (`_mm256_dpbusd_avx_epi32`), `Q8_0` GEMV, `RMSNorm`, `RoPE`, `SiLU*Mul`, `Softmax`, and `imatrix` quantization. |
| **C11 SIMD Sampler** | [`sulimo_sampler.c`](src/sulimo-kernels/sulimo_sampler.c) | `_Thread_local` scratch-buffer sampling with $O(\text{recent})$ repetition penalty, 64-bit grammar bitmask, AVX2 softmax, Hoare quickselect Top-K, Top-P, Min-P, and `xorshift64*`. |
| **Memory & Storage** | [`src/sulimo-core/`](src/sulimo-core/) | Zero-fragmentation `mmap` Arena (`> 1 MB`), bounds/overflow-validated GGUF v2/v3 reader (`GgufReader`) with `BpeTokenizer`, **Hybrid Partial-Layer Pinning** (`mlock` + raw `io_uring` / `preadv2` fallback), **MoE Sparse Expert Fetch**, **NVMe Thermal Guard** (`> 72°C`), and **Radix Prefix KV-Cache** (`SKVC v2`) with token-level rollback. |
| **Lazy Vulkan ANV** | [`src/sulimo-vk/`](src/sulimo-vk/) | On-demand `dlopen("libvulkan.so.1")` gated on Intel Gen 11–12 (`VK_KHR_shader_integer_dot_product` + `VK_KHR_16bit_storage`), direct UMA mapping, `HOST_CACHED` readback staging, command-buffer batching, and GLSL `.comp` compute shaders. |
| **SPSC Watchdog IPC** | [`spsc-ipc.vala`](src/sulimo-core/spsc-ipc.vala) | Lock-free `_Atomic` SPSC shared memory ring buffer (`shm_open` `O_EXCL` + `eventfd` + `pidfd_open` + 10-second heartbeat watchdog + zombie reaping). |

---

## Hardware & Filesystem Matrix

| Tier | Intel Generations | CPU & Memory Strategy | iGPU Strategy |
| :--- | :--- | :--- | :--- |
| **Legacy Tier** | 4th–7th Gen (`Haswell`–`Kaby Lake`) | AVX2/FMA3 `Nibble-Split` with 64B Anti-4K-Aliasing padding, 32 KB L1d tiling, `_MM_HINT_NTA`, Bandwidth-Capped Threading | Vulkan `dlopen` disabled (`igpu_vulkan_eligible = false`) |
| **Modern Tier** | 8th–12th+ Gen (`Coffee Lake`–`Alder Lake`) | AVX2 / `AVX-VNNI`, **Asymmetric Core Split** (compute pinned to P-cores, `io_uring`/telemetry on E-cores) | Lazy Mesa `ANV` Vulkan 1.3 with `WC` buffers |

- **EXT4**: `fallocate()` contiguous extents and `FS_IOC_FIEMAP`.
- **BTRFS**: `FICLONERANGE` zero-copy reflinks in `sulimo-opt repack` and `FS_NOCOW_FL` / `FS_NOCOMP_FL` for KV-cache persistence.

---

## Building & Testing

### Dependencies
- `gcc` (C11), `valac` (`>= 0.56`), `meson` (`>= 0.62`), `ninja`
- `glib-2.0 >= 2.80`, `gobject-2.0 >= 2.80`, `gio-2.0 >= 2.80`, `gio-unix-2.0 >= 2.80`
- `gtk4 >= 4.18`, `libadwaita-1 >= 1.8` (optional if building with `-Denable_valinor=false`)
- `libvulkan-dev` / `vulkan-headers` (compile-time header only; `libvulkan.so.1` is loaded via `dlopen()` at runtime)

### Build Commands

```bash
meson setup build --buildtype=release
ninja -C build
meson test -C build -v
```

To build only the Sulimo engine libraries and `sulimo-opt` CLI (for example, as a Meson subproject):

```bash
meson setup build-engine --buildtype=release -Denable_valinor=false -Denable_tests=false
ninja -C build-engine
```

### Test Suite (`6/6` Passing)
- `abi-c11-layout` — Verifies `_Static_assert` sizes and offsets in `sulimo-abi.h`.
- `abi-vala-vapi` — Verifies Vala VAPI bindings match C11 ABI structs.
- `kernels-hal-simd-sampler` — Validates HAL probe, Q4_K/AVX-VNNI/Q8_0 accuracy (`< 1e-3`), RMSNorm, RoPE, SiLU, Softmax, imatrix quantization, and 152k-vocab sampling.
- `gguf-fuzz-bounds-overflow` — 11 fuzz cases (truncated headers, integer overflows, nested array recursion depth, malformed tensor dims).
- `ipc-spsc-watchdog-faults` — SPSC ring wrap-around, `SIGKILL` `pidfd_open` recovery + zombie reaping, and `SIGSTOP` 10s watchdog kill + `/dev/shm` cleanup.
- `storage-arena-kv-repack` — 100x8 MB `MemoryArena` RSS leak check, `PrefixKvCache` rollback/persistence, `repack` roundtrip, `Q6_K` preservation, and `quantize` roundtrip.

---

## `sulimo-opt` CLI Usage

```bash
# Zero-root hardware, DDR4 topology, and storage report
sulimo-opt --sysinfo .

# Repack a GGUF model with 64-byte Anti-4K-Aliasing padding (and BTRFS reflinks / EXT4 fallocate)
sulimo-opt repack --target haswell-avx2 input.gguf output.sulimo.gguf

# Quantize with importance matrix calibration
sulimo-opt quantize --imatrix calib.dat --type Q4_K_M input.gguf output.q4km.gguf

# Run CPU kernel & 152k sampler micro-benchmarks
sulimo-opt bench
```

---

## Documentation

- [Architecture & ABI Specification](docs/ARCHITECTURE.md)
- [Storage, `sulimo-opt` & Packaging Guide](docs/STORAGE_AND_CLI.md)
- [Supported Model Formats](docs/models.md)

## License

MIT / GPL-3.0-or-later — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

<p align="center">
  <a href="https://lounge.ai/@antux912012"><img src="https://lounge.ai/api/badge/antux912012" alt="Antonio De Gaetano on AI Lounge" height="28"></a>
</p>
