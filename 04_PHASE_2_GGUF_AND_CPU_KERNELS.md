# Phase 2: Hybrid Pin+Stream Arena, Anti-4K-Aliasing DDR4 Kernels & C11 Sampler

## Obiettivo della Fase
Implementare l'allocatore `mmap` anti-frammentazione, il validatore GGUF sicuro, il caricatore **Hybrid Partial-Layer Pinning** su **EXT4/BTRFS** (con supporto **MoE Sparse Expert Fetch** e **NVMe Thermal Guard**) insieme ai micro-kernel C11 ottimizzati per **DDR4 UDIMM/SODIMM** (con **4K-Aliasing Anti-Stride Padding** e **L1d 32 KB Tiling**) e al **Sampler C11 SIMD**.

## Agenti Coinvolti
- `ARCH-VALA` (`Sulimo.Arena`, GGUF Bounds Validator, `Sulimo.StorageEngine` Hybrid Pin+Stream/MoE, Rollback Prefix KV-Cache)
- `SIMD-KERNEL` (Kernel GEMV/GEMM anti-4K-aliasing, L1d 32 KB blocking, `_MM_HINT_NTA`, `Sulimo.ComputePool` Asymmetric, Sampler C11)
- `QA-BENCH` (Test accuratezza, fuzzing GGUF e throughput SSD/DRAM)

## Deliverable Specifici (Task List per Antigravity)
1. **Custom `mmap` Arena & Hybrid Storage Engine (`Sulimo.MemoryArena`)**:
   - **Zero-Fragmentation Arena**: Allocazioni > 1 MB tramite `mmap(MAP_ANONYMOUS | MAP_PRIVATE)` con `munmap()` immediato all'unload.
   - **GGUF Header Bounds Validator**: Controllo rigoroso `offset + size <= file_size` e anti-integer-overflow su tutti i tensori prima del mapping.
   - **Hybrid Partial-Layer Pinning (`Air-Stream` evoluto)**: Calcola quanta RAM DDR4 libera è disponibile; pinna in RAM (`mlock` / `FIEMAP` prefetch) tutti i primi $K$ layer che rientrano nel budget memoria, e usa il **Ring Buffer a 3 Layer (`io_uring` + `O_DIRECT` / fallback `preadv2` `RWF_HIPRI` + `POSIX_FADV_DONTNEED`)** solo per i restanti $N - K$ layer.
   - **MoE Sparse Expert Fetch**: Per modelli Mixture-of-Experts, legge dal disco/RAM solo i tensori degli expert selezionati dal router per il token corrente.
   - **NVMe Thermal Guard (`hwmon`)**: Se la temperatura NVMe supera i 72°C, inserisce micro-pause adattive (2–5 ms) tra i layer per prevenire l'heat-soak sulle DDR4 SODIMM adiacenti.
   - **Token-Level Rollback Prefix KV-Cache**: Radix Tree KV-Cache (`Q8_0`/`Q4_0`) con invalidazione granulare per singolo token modificato e persistenza su file `fallocate` (EXT4) o `FS_NOCOW_FL` (BTRFS).
2. **Micro-Kernel C11 (`libsulimo-kernels`) Calibrati su Intel Legacy/Modern & DDR4**:
   - **Anti-4K-Aliasing & L1d 32 KB Tiling (4th–7th Gen)**: Padding sfalsato di 64 byte tra nibble alti e bassi per evitare la *4K Aliasing Penalty* su Haswell/Skylake, mantenendo il vettore attivazioni nei **32 KB della cache L1d** e usando `_MM_HINT_NTA` sui pesi.
   - **AVX-VNNI Path (10th–12th Gen)**: Dot-product INT8 con `_mm256_dpbusd_avx_epi32`.
   - Supporto nativo per `Q4_K_M`, `Q5_K_M`, `Q8_0`, `IQ4_XS`.
3. **Asymmetric & Bandwidth-Capped Compute Pool (`Sulimo.ComputePool`)**:
   - Thread di calcolo ancorati a `p_core_mask` (limitati dal *DDR4 Thread Cap* su SODIMM Single-Channel); thread I/O `io_uring` ancorato a `e_core_mask` su 12th Gen.
   - Spin-wait ibrido con `_mm_pause()` (200 µs prima di `futex`).
4. **C11 SIMD Sampler & Grammar Bitmask (`sulimo_sample_logits`)**:
   - Softmax AVX2, Partial Quickselect Top-K, Top-P, Min-P, Repetition Penalty e bitmask grammar a 64-bit (`uint64_t[]`) in C11 puro.

## Criteri di Accettazione (Definition of Done)
- Caricamento di un modello GGUF da 3B in < 100 ms, fuzzing test con GGUF troncati/corrotti superato senza segfault, e rilascio al 100% della memoria RSS dopo `unload_model()`.
- Sampling su vocabolario 152k token (Qwen 2.5) completato in < 0.8 ms per token.
- Test `GLib.Test` superati con errore relativo < `1e-3` rispetto al reference FP32.
