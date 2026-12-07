# Phase 4: Valinor Pure Vala/GTK4 App & Watchdog-Supervised SPSC IPC

## Obiettivo della Fase
Costruire **Valinor** in puro **Vala + C + GTK4/Libadwaita** con avvio istantaneo (< 150 ms) e consumo RAM minimo, orchestrando nativamente Sulimo (CPU, Vulkan, Hybrid Pin+Stream, MoE Sparse, Colibrì-Mode) e i backend esterni (`llama.cpp`, `DS4`, `Colibrì`, `AirLLM`, `Unsloth AI`) tramite IPC atomico **Lock-Free SPSC + Watchdog Heartbeat**.

## Agenti Coinvolti
- `UI-VALINOR` (Interfaccia Vala + GTK4/Libadwaita, tema Nord, telemetria live DDR4/NVMe/RAPL)
- `ARCH-VALA` (Plugin manager, Ring Buffer SPSC `shm_open` + `eventfd` + `pidfd_open` + Watchdog 10s)

## Deliverable Specifici (Task List per Antigravity)
1. **Interfaccia Unificata `Valinor.Provider` (Pure Vala/C)**:
   - **In-Process Providers (Latenza Zero)**:
     - `SulimoCpuProvider` (AVX2 Anti-4K Nibble-Split / AVX-VNNI + DDR4 Bandwidth Cap)
     - `SulimoVulkanProvider` (Mesa ANV Iris Xe, caricamento `dlopen` lazy)
     - `SulimoHybridStreamProvider` (Hybrid Partial-Layer Pinning + `io_uring`/`O_DIRECT` + MoE Sparse Fetch)
   - **External Isolated Providers (Lock-Free SPSC, `pidfd` & Watchdog)**:
     - Adapter per `llama.cpp`, `Colibrì`, `AirLLM`, `DS4`, `Unsloth AI` basati su **Ring Buffer SPSC lock-free** (atomiche C11 `_Atomic uint64_t` definite in `sulimo-abi.h`) in `shm_open` + `eventfd`.
     - **Doppia Supervisione Kernel + Watchdog**: `pidfd_open()` nel `GMainLoop` per rilevare crash immediati + **Watchdog Heartbeat (10s)** sul contatore atomico del ring buffer per terminare (`SIGKILL`) worker Python bloccati sul GIL/driver e pulire `/dev/shm`.
2. **UX & Design Valinor (Nord Theme, Zero Bloat)**:
   - **Avvio Istantaneo**: La finestra `AdwApplicationWindow` appare immediatamente (< 150 ms); probe hardware/DDR4 e scansione modelli girano in background su `GLib.Task`.
   - **Hardware, DDR4 & Storage HUD Bar**: Pillole live con Backend attivo (es. `Hybrid Pin 20/32L` o `MoE 2/8 Exp`), Topologia DRAM (`DDR4 UDIMM Dual` / `DDR4 SODIMM Single`), Filesystem (`EXT4` / `BTRFS`), Temp NVMe / Watt RAPL, RAM usata e `tok/s` + `TTFT`.
   - **One-Click Model Optimizer & Prefix Cache Manager**: Azione integrata nella scheda modello per lanciare `sulimo-opt repack` e gestire i prefissi KV con rollback.
3. **Gestione Risorse & Auto-Unload**:
   - Rilascio deterministico (`munmap` arena / chiusura ring buffer / `dlclose` Vulkan) al cambio backend o dopo timeout di inattività.

## Criteri di Accettazione (Definition of Done)
- Tempo di avvio cold-start di Valinor < 150 ms e RAM residente a riposo < 35 MB.
- Test di fault-injection (`kill -9` e `kill -STOP` per simulare hang del worker esterno): nessun freeze UI, intervento automatico del Watchdog e zero segmenti orfani in `/dev/shm`.
