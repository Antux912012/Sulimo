# Elrond-mini-test-llm (`LFM2.5-2.6B`) Specialist Plan & Pipeline

**Target Artifact:** `Elrond-mini-test-llm.Q4_K_M.sulimo.gguf`  
**Base Model:** `LiquidAI/LFM2.5-2.6B` (hybrid Conv + Attention architecture)  
**Target Specializations (11 Domains):**
1. **R** (`tidyverse`, `data.table`, statistical modeling)
2. **Python** (typed Python 3.12+, scientific stack, testing)
3. **HTML** (semantic HTML5, accessibility/ARIA)
4. **CSS** (Grid/Flexbox, custom properties, responsive/dark mode)
5. **Markdown** (GFM tables, LaTeX math, callouts)
6. **Scientific Writing & Article Publishing** (IMRaD structure, BibTeX/CSL citations, methods/results reporting)
7. **TypeScript (TS)** (strict types, generics, discriminated unions)
8. **Quarto (`.qmd`)** (YAML frontmatter, executable chunks, cross-references)
9. **R Markdown (`.Rmd`)** (`knitr` chunks, inline R, parameterized reports)
10. **Jupyter Notebooks (`.ipynb`)** (valid `nbformat` v4.5 JSON)
11. **RTF (`{\rtf1...}`)** (valid RTF 1.x control words, font tables, balanced groups)

---

## Stage 1 — Specialist SFT Dataset & Calibration Corpus
Generate `elrond_mini_sft.jsonl` (chat-formatted instruction/response pairs) and `calib_elrond_mini.txt` (`imatrix` calibration corpus):

```bash
python3 scripts/elrond_mini_dataset.py --out-dir ./data/elrond_mini
```

- **SFT JSONL:** Each line contains `{"domain": "<name>", "messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`.
- **Calibration Corpus:** Dense, domain-representative tokens covering `{\rtf1`, `nbformat`, Quarto/Rmd YAML & chunk fences, BibTeX `@article`, TypeScript generics, CSS rules, and R/Python syntax so quantization preserves structural delimiters.

---

## Stage 2 — QLoRA SFT (`r=32, alpha=64`) + Dual-Path Abliteration
1. **QLoRA Fine-Tuning & Merge:**
   ```bash
   python3 scripts/train_elrond_mini_lora.py \
     --model LiquidAI/LFM2.5-2.6B \
     --dataset ./data/elrond_mini/elrond_mini_sft.jsonl \
     --output ./build/elrond-mini-merged \
     --r 32 --alpha 64 --epochs 3
   ```
   Uses Unsloth (when available) or `peft` + `trl` (`SFTTrainer`) in 4-bit NF4 QLoRA, targeting both attention (`q_proj`, `k_proj`, `v_proj`, `out_proj`/`o_proj`) and hybrid conv/MLP (`in_proj`, `w1`, `w2`, `w3`, `gate_proj`, `up_proj`, `down_proj`) projections, then merges into BF16/FP16.

2. **Dual-Path Refusal Abliteration:**
   Pass `--abliterate` to `train_elrond_mini_lora.py` or run directly:
   ```bash
   python3 scripts/abliterate_lfm2_5.py \
     --model ./build/elrond-mini-merged \
     --output ./build/elrond-mini-fp16 \
     --alpha 0.9 --dtype bfloat16
   ```
   Orthogonalizes both `self_attn.out_proj` (`o_proj`) and `conv.out_proj` (`operator.out_proj`) against the extracted refusal direction across middle-to-late layers (`25%..85%`).

---

## Stage 3 — GGUF Conversion, Domain `imatrix`, and `Q4_K_M` Quantization
1. **HF -> FP16 GGUF:**
   ```bash
   python3 convert_hf_to_gguf.py ./build/elrond-mini-fp16 \
     --outfile ./build/elrond-mini-f16.gguf --outtype f16
   ```
2. **Domain-Calibrated Importance Matrix (`imatrix`):**
   ```bash
   llama-imatrix -m ./build/elrond-mini-f16.gguf \
     -f ./data/elrond_mini/calib_elrond_mini.txt \
     -o ./build/elrond-mini.imatrix -ngl 99 --chunks 64
   ```
3. **Quantize to `Q4_K_M`:**
   ```bash
   sulimo-opt quantize --type Q4_K_M \
     --imatrix ./build/elrond-mini.imatrix \
     ./build/elrond-mini-f16.gguf \
     ./build/elrond-mini.Q4_K_M.gguf
   ```

---

## Stage 4 — Sulimo Hardware-Aligned Repack (`haswell-avx2`)
Repack for 64-byte Anti-4K-Aliasing cache-line offsets and 4096-byte `O_DIRECT` page alignment:

```bash
./scripts/build_elrond_gguf.sh \
  --input ./build/elrond-mini.Q4_K_M.gguf \
  --output ./Elrond-mini-test-llm.Q4_K_M.sulimo.gguf \
  --target haswell-avx2
```
*(Equivalent to `sulimo-opt repack --target haswell-avx2 ./build/elrond-mini.Q4_K_M.gguf ./Elrond-mini-test-llm.Q4_K_M.sulimo.gguf`.)*
