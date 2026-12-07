# Storage Tuning, `sulimo-opt` & Packaging

## 1. `sulimo-opt` Command Reference

### `--sysinfo [path]`
Runs the zero-root HAL probe on `path` (default `.`) and prints:
- Intel microarchitecture & `CPUID`/`XGETBV` SIMD flags
- P-Core / E-Core `cpu_set_t` masks and `recommended_compute_threads`
- DDR4 topology (`UDIMM`/`SODIMM`, Single/Dual) and bandwidth (SMBIOS Type 17 or 15 ms probe)
- Filesystem type (`EXT4`/`BTRFS`), `STATX_DIOALIGN`, `io_uring` availability, `FIEMAP`, `FICLONERANGE`
- NVMe `hwmon` temperature, Intel RAPL power, and Vulkan ANV eligibility

### `repack --target haswell-avx2|alder-vnni <input.gguf> <output.sulimo.gguf>`
- Validates the input GGUF with `Sulimo.GgufReader`.
- Preserves `Q6_K` and all non-`Q4_K` tensors byte-for-byte.
- Pads `Q4_K` rows by `SULIMO_ANTI_4K_PAD_BYTES` (`64` bytes) and records `sulimo.anti4k_pad_bytes` in GGUF metadata.
- Aligns tensor data offsets to `STATX_DIOALIGN` (`4096` bytes).
- Uses `fallocate()` on EXT4 for contiguous extents and `FICLONERANGE` on BTRFS for aligned unchanged spans.

### `quantize --imatrix <calib.dat> --type Q4_K_M|Q8_0 <input.gguf> <output.gguf>`
- Quantizes 2D+ weight tensors using C11 `sulimo_quantize_q4_k_row` / `sulimo_quantize_q8_0_row_imatrix`.
- Preserves input GGUF metadata KVs and skips 1D norm tensors (`ne[1] == 1`).

### `bench`
Runs micro-benchmarks for `Q4_K` Anti-4K GEMV, `AVX-VNNI` Q4_K GEMV, `Q8_0` GEMV, and 152k-vocab `sulimo_sample_logits`.

---

## 2. Packaging

- **Debian (`.deb`)**: `./packaging/build_deb.sh` (or inside `localhost/debian-vala-builder:latest` with `--network=none`) produces `sulimo-valinor_0.0.1_amd64.deb`.
- **Snapcraft (`.snap`)**: `snap/snapcraft.yaml` builds `sulimo-valinor_0.0.1_amd64.snap` (`core26`, `strict` confinement, `gnome` extension) via `snapcraft pack --destructive-mode`.
- **Flatpak**: `packaging/flatpak/io.github.antux912012.Valinor.yml` targets `org.gnome.Platform` `'50'` with `org.freedesktop.Sdk.Extension.vala`.
