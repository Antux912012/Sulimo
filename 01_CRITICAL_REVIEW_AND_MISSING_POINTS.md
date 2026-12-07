# Deep Audit Board Review (v2.2 — 8-Architect Panel)

Revisione completa condotta da **Colibrì**, **Codex**, **PiAgent**, **AirLLM**, **OpenClaude**, **Antigravity EGM Lead**, **Intel Core Micro-Architect (4th–7th Gen)** e **Intel Client/Xe Architect (8th–12th Gen)**.

---

## 1. Valutazione di Fattibilità & Governance Architetturale
- **Verdetto**: **Approvato per esecuzione multi-agente deterministica (EGM)**.
- **Pure Vala + C11 + GTK4**: Nessuna dipendenza Python/Electron nel runtime core. Vala gestisce UI e orchestrazione GObject (< 35 MB RAM, cold-start < 150 ms); C11 (`libsulimo-kernels.a`) gestisce SIMD, `io_uring`, `statx`, SPSC atomico e Vulkan.

---

## 2. Red-Team Findings & Soluzioni Integrate (v2.1 + v2.2)

### 2.1 Intel Core Legacy (4th–7th Gen: Haswell, Broadwell, Skylake, Kaby Lake)
- **Blind Spot**: Su Intel 4th–7th Gen, se gli array `low_nibbles[]` e `high_nibbles[]` sono separati da un offset multiplo di **4096 byte**, scatta la **4K Aliasing Penalty** (fino a 7 cicli di stallo per load nella pipeline out-of-order). Inoltre, senza tiling sui **32 KB di L1d**, il vettore di attivazioni `x_quant` viene evinto continuamente in L2.
- **Fix Integrati**:
  1. **4K-Aliasing Anti-Stride Padding (64B)**: `sulimo-opt repack` inserisce un offset sfalsato di **64 byte (1 cache line)** tra i blocchi nibble alti e bassi affinché gli indirizzi virtuali modulo 4096 non coincidano mai.
  2. **L1d 32 KB Tile-Blocking**: I micro-kernel C11 elaborano blocchi calibrati per mantenere `x_quant` residente al 100% nei 32 KB della cache L1 Data.
  3. **DDR4 UDIMM vs SODIMM & `_MM_HINT_NTA`**: Bandwidth-Capped Threading per non saturare l'IMC su SODIMM Single-Channel/1Rx16 + prefetch non-temporale sui pesi per preservare L3.

### 2.2 Intel Client/Xe Modern (8th–12th Gen: Coffee Lake, Ice Lake, Tiger Lake, Alder Lake)
- **Blind Spot**: Su 11th/12th Gen, Iris Xe e P-Core condividono la **Last Level Cache (L3)**; il polling CPU sui buffer condivisi genera **LLC Snoop Storm**. Inoltre, su 12th Gen (Alder Lake), far girare i thread I/O e telemetria sui P-Core ruba cicli e budget TDP al calcolo.
- **Fix Integrati**:
  1. **Asymmetric Core Split (12th Gen)**: Thread matematici pinnati sui **P-Core** (`core_type == CORE`), mentre thread I/O `io_uring` e telemetria RAPL/HUD sono ancorati agli **E-Core** (`core_type == ATOM`).
  2. **Vulkan Write-Combining (`WC`) Buffers**: I pesi caricati per Vulkan usano memoria `DEVICE_LOCAL` non-cached lato CPU durante l'inferenza per azzerare il traffico di snoop sulla cache L3.

### 2.3 Security, Hardened Kernels & Grace Degradation (`OpenClaude` Review)
- **Blind Spot**: Su kernel Linux hardened, `/sys/firmware/dmi/entries/17-*` e `/sys/class/powercap/intel-rapl` hanno permessi `0400` (solo root), e `seccomp` (Flatpak/container) può bloccare `io_uring_setup()`. Inoltre, un file GGUF corrotto può causare letture out-of-bounds.
- **Fix Integrati**:
  1. **Zero-Root Fallback & 15 ms DRAM Bandwidth Probe**: Se SMBIOS Type 17 non è leggibile senza `root`, Sulimo esegue un micro-benchmark user-space di 15 ms (`AVX2 stream` su 64 MB) per classificare automaticamente la banda DRAM (UDIMM Dual vs SODIMM Single).
  2. **Syscall Fallback Chain**: Se `io_uring_setup()` restituisce `EPERM`/`ENOSYS`, fallback trasparente a `preadv2()` + `POSIX_FADV_DONTNEED`.
  3. **GGUF Header Bounds Validator**: Verifica rigorosa `offset + tensor_bytes <= file_size` e controllo overflow intero prima di ogni `mmap` o lettura DMA.

### 2.4 ABI Determinism per Agenti EGM (`Antigravity` Review)
- **Blind Spot**: Rischio di deriva ABI tra struct C11 (`.h`), binding Vala (`.vapi`) e `push_constant` negli shader GLSL/SPIR-V durante lo sviluppo multi-agente.
- **Fix Integrati**:
  1. **Single Source of Truth (`sulimo-abi.h`)**: Tutte le struct di confine C/Vala/GLSL sono definite in `src/sulimo-kernels/sulimo-abi.h` con `_Static_assert` su dimensioni e offset, generando automaticamente il `.vapi` via `vapigen` in Meson.

### 2.5 Hybrid Layer Pinning, MoE Sparse Fetch, Rollback KV & Watchdog (`AirLLM`, `Colibrì`, `Codex`, `PiAgent`)
- **Hybrid Partial-Layer Pinning (`AirLLM`)**: Se su 16 GB di RAM un modello occupa 11 GB, Sulimo pinna in RAM (`mlock`) i primi 20 layer e usa `io_uring` solo per gli ultimi 12 layer, raddoppiando i tok/s rispetto allo streaming totale.
- **MoE Sparse Expert Fetch (`Colibrì`)**: Per modelli Mixture-of-Experts (es. Qwen-MoE), carica dal disco/RAM solo i 2 expert selezionati dal router per ogni token (-70% traffico DDR4).
- **Token-Level Prefix KV Rollback (`Codex`)**: Invalidazione parziale del Radix Tree KV-Cache fino al punto esatto di modifica del prompt/codice senza ricalcolare l'intero prefisso.
- **SPSC Watchdog Heartbeat (`PiAgent`)**: Oltre a `pidfd_open()`, un contatore atomico di heartbeat nel ring buffer rileva worker Python bloccati (GIL/driver hang > 10s) terminandoli e pulendo `/dev/shm`.

---

## 3. Ottimizzazioni Specifiche per Linux Filesystem (**EXT4** & **BTRFS**)
1. **EXT4 (`EXT4_SUPER_MAGIC`)**: `fallocate()` per extent contigui fino a 128 MB + `FS_IOC_FIEMAP`.
2. **BTRFS (`BTRFS_SUPER_MAGIC`)**: `FICLONERANGE` (*reflink*) in `sulimo-opt repack`, `FS_NOCOW_FL` per buffer KV-Cache e `FS_NOCOMP_FL` per evitare compressione `zstd` inutile su pesi quantizzati.
3. **Allineamento & Thermal Guard**: `statx(..., STATX_DIOALIGN)` per `O_DIRECT` + monitoraggio temperatura NVMe (`hwmon` > 72°C) per proteggere le DDR4 SODIMM adiacenti.
