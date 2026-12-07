# Project Sulimo & Valinor — Master Architecture (v2.2 Final Audit-Approved)

## 1. Visione e Filosofia Architetturale: Pure Native Zero-Overhead
**Project Sulimo** è un motore di inferenza locale ad alte prestazioni scritto esclusivamente in **Vala** e **C11** (con GObject zero-overhead e Single-Source-of-Truth ABI `sulimo-abi.h`), progettato nativamente per sistemi **GNU/Linux** su architetture **Intel Core 4th–7th Gen (Haswell/Broadwell/Skylake/Kaby Lake)** e **8th–12th Gen (Coffee Lake/Ice Lake/Tiger Lake/Alder Lake)**, con profilazione fisica dedicata per memorie **DDR4 Desktop (UDIMM)** e **DDR4 Laptop (SODIMM)**.

Intorno a Sulimo ruota **Valinor**, un'applicazione desktop nativa (**Vala + C + GTK4 / Libadwaita**, tema Nord) progettata con la stessa filosofia *minimal-footprint* di Sulimo: **nessun runtime pesante obbligatorio**, avvio istantaneo (< 150 ms) e consumo base di RAM inferiore a 35 MB. Valinor orchestra nativamente Sulimo (inclusa la modalità *Sulimo Air-Stream* ispirata ad AirLLM con *Hybrid Partial-Layer Pinning*, *MoE Sparse Expert Fetch* e i profili *Colibrì-Micro* per CPU legacy) e funge da hub leggero per backend esterni (`llama.cpp`, `DS4`, `Colibrì`, `AirLLM`, `Unsloth AI`) tramite IPC lock-free supervisionato.

---

## 2. Stack Tecnologico e Hardware Target
### 2.1 Profili Hardware Intel & Topologia DDR4
| Profilo | Generazioni Intel | Set Istruzioni CPU | Topologia DDR4 & iGPU | Strategia Sulimo & Valinor |
| :--- | :--- | :--- | :--- | :--- |
| **Legacy Tier** | 4th–7th Gen (Haswell–Kaby Lake) | AVX2, FMA3, BMI2 | DDR3L/DDR4 UDIMM o SODIMM (1Rx16/2Rx8); Intel HD/Iris Gen 7.5–9.5 (no FP16/DP4a hw) | Kernel CPU AVX2 **Nibble-Pre-Splitting** con **4K-Aliasing Anti-Stride Padding (64B)**, Tile-Blocking L1d (32 KB), `_MM_HINT_NTA`, `dlopen` Vulkan disabilitato |
| **Modern Tier** | 8th–12th Gen (Coffee Lake–Alder Lake) | AVX2, VNNI (10th–12th), Hybrid P/E cores (12th) | DDR4 UDIMM/SODIMM (Single/Dual Channel) / DDR5; Intel UHD / Iris Xe Gen 11–12 (`ANV` Vulkan 1.3) | Compute shader SPIR-V `VK_KHR_shader_integer_dot_product` (buffer `WC`), **Asymmetric Core Split** (P-Core calcolo / E-Core I/O) + Bandwidth-Capped Threading |

### 2.2 Architettura a Strati (Pure Vala + C11 Stack)
1. **Valinor UI Layer (Vala + GTK4 + Libadwaita)**:
   - UI reattiva a 60fps con **Lazy Initialization assoluta** (nessuna libreria grafica/GPU caricata finché non si avvia l'inferenza).
   - Telemetria hardware user-space senza privilegi root (SMBIOS Type 17 con fallback micro-benchmark DRAM 15 ms, Intel RAPL con fallback frequenza/temp `hwmon`, NVMe `hwmon`).
2. **Valinor Backend & Lock-Free IPC Layer (`Valinor.Provider`)**:
   - **In-Process Direct Binding**: Per `Sulimo` (CPU, Vulkan, Air-Stream, Colibrì-Mode) chiamate dirette C/Vala a latenza zero.
   - **Lock-Free SPSC Shared Memory IPC + Watchdog**: Per worker esterni (`llama.cpp`, `AirLLM`, `DS4`, `Unsloth`), ring buffer atomico C11 (`shm_open` + `eventfd` + `pidfd_open` + **Watchdog Heartbeat 10s** anti-GIL-hang).
3. **Sulimo Core Runtime (`libsulimo.so` + `libsulimo-kernels.a`)**:
   - **ABI Single Source of Truth (`sulimo-abi.h`)**: Struct C11 condivise con `_Static_assert` e generazione automatica `.vapi` via `vapigen`.
   - **HAL & DDR4 Topology Inspector**: Rilevamento `CPUID`, topologia P-Core/E-Core, **SMBIOS Type 17** + **15 ms DRAM Bandwidth Probe** user-space, `statfs` (`EXT4`/`BTRFS`), `statx(STATX_DIOALIGN)` e **GGUF Header Bounds Validator**.
   - **Custom `mmap` Arena & Hybrid Storage Engine (`Sulimo.StorageEngine`)**:
     - Allocatore `mmap`/`munmap` custom (> 1 MB) per azzerare la frammentazione `glibc` su DDR4 da 8–16 GB.
     - **Hybrid Partial-Layer Pinning**: Pinning in RAM dei layer che rientrano nel budget memoria e streaming `io_uring` + `O_DIRECT` (con fallback `preadv2` `RWF_HIPRI` + `POSIX_FADV_DONTNEED` su `seccomp`/BTRFS) solo per i layer eccedenti + **MoE Sparse Expert Fetch**.
     - Ottimizzazioni **EXT4** (`fallocate`, `FS_IOC_FIEMAP`) e **BTRFS** (`FICLONERANGE` reflink, `FS_NOCOW_FL`, `FS_NOCOMP_FL`).
   - **Compute Backends & C11 Sampler**:
     - *CPU Backend (`sulimo-cpu`)*: Micro-kernel C11 AVX2 (nibble-split anti-4K-aliasing, L1d 32 KB blocking, `_MM_HINT_NTA`) e AVX-VNNI con thread pool ibrido (`_mm_pause()` spin-wait + `futex`) e **Bandwidth-Capped Threading**.
     - *C11 SIMD Sampler & Rollback Prefix KV-Tree*: Softmax vettorizzato, Partial-Sort Top-K/Min-P, bitmask grammar a 64-bit e **Token-Level Prefix KV Rollback** su RAM/disco (`NOCOW`/`fallocate`).
     - *Vulkan Backend (`sulimo-vk`)*: Caricato via `dlopen("libvulkan.so.1")` solo su iGPU idonee (Gen 11–12), buffer `WC` per evitare LLC Snoop Storm tra CPU e Iris Xe.
