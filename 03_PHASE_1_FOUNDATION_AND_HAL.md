# Phase 1: Foundation, Single-Source ABI, Intel/DDR4 HAL & FS Inspector

## Obiettivo della Fase
Creare lo scheletro monorepo (`sulimo-valinor`) in **puro Vala + C11 + GTK4**, definire il contratto **`sulimo-abi.h`** (con generazione `.vapi` via `vapigen` in Meson) e implementare l'**Hardware, DDR4 & Storage Abstraction Layer (HAL)** user-space (zero-root) per Intel 4th–12th Gen, **DDR4 UDIMM/SODIMM** e filesystem **EXT4/BTRFS**.

## Agenti Coinvolti
- `ARCH-VALA` (Struttura progetto, `sulimo-abi.h`, `vapigen` Meson pipeline, ispettore EXT4/BTRFS/`statx`)
- `SIMD-KERNEL` (Rilevamento `CPUID`, Asymmetric Core Split P-Core/E-Core, SMBIOS Type 17 + DRAM 15 ms probe)

## Deliverable Specifici (Task List per Antigravity)
1. **Struttura Directory & ABI Contract (`sulimo-abi.h`)**:
   ```text
   sulimo-valinor/
   ├── meson.build
   ├── meson_options.txt
   ├── data/
   │   ├── style-nord.css
   │   └── io.github.antux912012.Valinor.desktop.in
   ├── src/
   │   ├── sulimo-kernels/    # sulimo-abi.h (Single Source of Truth) + C11 kernels + VAPI gen
   │   ├── sulimo-core/       # Motore di inferenza & StorageEngine in Vala
   │   ├── sulimo-vk/         # Backend Vulkan ANV (dlopen lazy) + Shader GLSL
   │   ├── sulimo-opt/        # CLI tool per repacking GGUF & tuning EXT4/BTRFS
   │   └── valinor-app/       # Applicazione Vala + GTK4 / Libadwaita
   └── tests/
   ```
   - Tutte le struct condivise (HAL, Tensor Descriptor, Push Constants, SPSC Ring Header) definite in `sulimo-abi.h` con `_Static_assert`.
2. **Implementazione `Sulimo.HardwareProfile` & `Sulimo.MemoryTopology` (Zero-Root)**:
   - Rilevamento microarchitettura Intel (`Haswell` 4th Gen fino ad `Alder Lake` 12th Gen) e flag SIMD (`avx2`, `fma`, `bmi2`, `avx_vnni`).
   - **Asymmetric Core Split (12th Gen)**: Creazione di due maschere `cpu_set_t` distinte: `p_core_mask` (per il calcolo SIMD) ed `e_core_mask` (per I/O `io_uring` e telemetria).
   - **Probe DDR4 UDIMM vs SODIMM**: Parsing di `/sys/firmware/dmi/entries/17-*`; se i permessi kernel (`0400`) negano l'accesso senza `root`, esecuzione automatica di un **micro-benchmark DRAM user-space di 15 ms** (`AVX2 stream` su 64 MB) per misurare la banda effettiva (UDIMM Dual vs SODIMM Single-Channel) e calcolare il *Bandwidth-Capped Thread Count*.
   - Rilevamento sensori Intel RAPL (con fallback graceful se `0400`) e temperature NVMe (`/sys/class/nvme/nvme*/hwmon*/temp*_input`).
3. **Implementazione `Sulimo.StorageInspector` (EXT4, BTRFS & `seccomp` Probe)**:
   - Query `statfs()` (`EXT4_SUPER_MAGIC` / `BTRFS_SUPER_MAGIC`) + **`statx(..., STATX_DIOALIGN)`** per allineamento `O_DIRECT`.
   - Test di disponibilità `io_uring_setup()` (per rilevare eventuali restrizioni `seccomp` in container/Flatpak e attivare il fallback `preadv2`).
   - Verifica supporto `FICLONERANGE` (BTRFS reflink) e `FS_IOC_FIEMAP` (extent map).

## Criteri di Accettazione (Definition of Done)
- `meson setup build && ninja -C build` compila senza warning con `-Wall -Wextra` e supera il test di verifica ABI `_Static_assert`.
- `./build/src/sulimo-opt/sulimo-opt --sysinfo` funziona da utente normale (senza `sudo`) e stampa CPU, maschere P-Core/E-Core, banda DDR4 rilevata (DMI o benchmark 15 ms), supporto `io_uring`/`STATX_DIOALIGN` e filesystem (EXT4/BTRFS).
