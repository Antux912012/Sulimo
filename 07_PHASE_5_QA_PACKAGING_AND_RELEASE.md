# Phase 5: DDR4/Filesystem/ABI Benchmarking, Hardening & Packaging

## Obiettivo della Fase
Validare prestazioni, stabilità della memoria, resilienza IPC (`SIGKILL` e `SIGSTOP` hang), integrità ABI e comportamento su **DDR4 (UDIMM vs SODIMM)** e filesystem **EXT4 / BTRFS** attraverso l'intero spettro hardware target (Intel 4th–7th Gen e 8th–12th Gen) e preparare i pacchetti GNU/Linux.

## Agenti Coinvolti
- `QA-BENCH` (Suite benchmark DDR4/EXT4/BTRFS, stress test termici NVMe/SODIMM, fuzzing GGUF e fault-injection IPC)
- `ARCH-VALA` (Packaging Flatpak / `.deb`)

## Deliverable Specifici (Task List per Antigravity)
1. **Matrice di Test Hardware, DDR4 & Filesystem**:
   - **Benchmark DDR4 UDIMM vs SODIMM**: Misurazione tok/s e Watt RAPL con e senza *Bandwidth-Capped Threading* e verifica del fallback user-space 15 ms senza `root`.
   - **Benchmark Filesystem & Hybrid Streaming**: Test su immagini loop **EXT4** e **BTRFS** (con e senza `compress=zstd`) misurando *Hybrid Partial-Layer Pinning*, `io_uring + O_DIRECT` (`STATX_DIOALIGN`), `FIEMAP`, `FICLONERANGE` e `FS_NOCOW_FL`.
   - **Stress Test Termico, Fuzzing & Memory**: Simulazione vincoli RAM (`systemd-run -p MemoryMax=4G`), fuzzing su header GGUF corrotti, e verifica zero leak con AddressSanitizer (`-Db_sanitize=address`) su 100 cicli load/unload.
   - **Test di Resilienza IPC**: `SIGKILL` (crash) e `SIGSTOP` (simulazione GIL/driver hang > 10s) sui worker esterni per verificare `pidfd_open`, Watchdog e pulizia `/dev/shm`.
2. **Power & Thermal Governance (Laptop Mode)**:
   - Integrazione D-Bus con `UPower`: adattamento automatico su batteria e rispetto dinamico dei limiti termici Intel RAPL e NVMe `hwmon`.
3. **Distribuzione GNU/Linux**:
   - Pacchetto `.deb` nativo (dipendenze minime: `libgtk-4-1`, `libadwaita-1-0`, `liburing2`) con dispatch runtime multi-architettura (`Haswell AVX2` + `Alder Lake VNNI`).
   - Manifest **Flatpak** (`io.github.antux912012.Valinor.yml`) con permessi `/dev/dri`, fallback automatico `preadv2` sotto `seccomp` e accesso diretto ai percorsi modelli.

## Criteri di Accettazione (Definition of Done)
- Zero leak rilevati da ASan, zero segfault su GGUF malformati e zero segmenti `/dev/shm` orfani dopo crash/hang test.
- Report comparativo completo (`Sulimo CPU DDR4-Tuned` vs `Sulimo Vulkan ANV` vs `Sulimo Hybrid-Stream` vs `llama.cpp`) incluso nella release v1.0.
