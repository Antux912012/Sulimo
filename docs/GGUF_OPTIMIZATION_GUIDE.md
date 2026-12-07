# Sulimo GGUF Optimization Guidelines (`Elrond-test-llm` Reference)

This guide defines the mandatory rules for preparing, abliterating, quantizing, and repacking **GGUF** models so **Sulimo** (`libsulimo-kernels`, `libsulimo-core`, `libsulimo-vk`) and **Valinor** achieve maximum `tok/s` and zero-fault `O_DIRECT` / `io_uring` streaming on Intel Core 4th–12th+ Gen hardware and DDR4 UDIMM/SODIMM memory.

---

## 1. Core Optimization Rules for Sulimo GGUFs

| Rule | Target | Why It Matters in Sulimo |
| :--- | :--- | :--- |
| **1. 64-Byte Anti-4K-Aliasing Row Padding** | `Q4_K` tensors (`sulimo-opt repack --target haswell-avx2`) | On Intel 4th–7th Gen (`Haswell`–`Kaby Lake`), nibble arrays separated by multiples of `4096` bytes trigger a 7-cycle/load **4K Aliasing Penalty**. `sulimo-opt repack` appends `SULIMO_ANTI_4K_PAD_BYTES` (`64` bytes) per row and writes `sulimo.anti4k_pad_bytes = 64` into GGUF metadata. |
| **2. `STATX_DIOALIGN` (`4096 B`) Tensor Alignment** | All tensor data offsets | `Sulimo.StorageEngine` streams unpinned layers via `io_uring` + `O_DIRECT` (or `preadv2` fallback). Setting `general.alignment = 4096` ensures zero unaligned bounce-buffer copies on `EXT4` and `BTRFS`. |
| **3. Preserve `Q6_K` & 1D Norms** | `v_proj`, `down_proj`, `output.weight`, `*_norm.weight` | Quantizing `v_proj`/`output.weight` below `Q6_K` or quantizing 1D RMSNorm/Conv weights severely degrades reasoning and perplexity. `sulimo-opt repack` preserves `Q6_K` (`raw_ggml_type = 14`) byte-for-byte, and `sulimo-opt quantize` skips 1D tensors (`ne[1] == 1`). |
| **4. Importance Matrix (`--imatrix`) Calibration** | `Q4_K_M` / `Q8_0` quantization | `sulimo_quantize_q4_k_row` uses weighted least-squares `imatrix` scaling so critical outlier channels retain FP16-level accuracy on compact (`1.5B–8B`) models. |
| **5. MoE Sparse Naming & Layer Grouping** | Mixture-of-Experts (`LFM2.5-8B-A1B`, `Qwen-MoE`) | Keep standard per-layer tensor prefixes (`blk.<L>.*`) and expert tensor naming (`ffn_*_exps`) intact so `StorageEngine.fetch_moe_experts()` loads only the router-selected experts per token (`~1.5B` active out of `8.3B` total on `LFM2.5-8B-A1B`). |
| **6. Filesystem-Specific Layout** | `EXT4` vs `BTRFS` | On `EXT4`, `sulimo-opt repack` pre-allocates contiguous physical extents via `fallocate()`. On `BTRFS`, it uses `FICLONERANGE` reflinks for aligned spans without setting `FS_NOCOW_FL` on the repack target. |

---

## 2. Why `LFM2.5-8B-A1B` Is Ideal for Sulimo

- **Hybrid Sparse MoE (`8.3B` total / `1.5B` active)**: Dramatically cuts DDR4 memory-bandwidth pressure compared to dense 8B models—critical on **DDR4 SODIMM Single-Channel** laptops (`~14–22 GB/s`).
- **Compact Footprint**: `Q4_K_M` is ~5.0 GB, fitting cleanly in **Hybrid Partial-Layer Pinning** on 8 GB–16 GB RAM hosts.
- **128k Context**: Pairs with Sulimo's `Q8_0` Radix `PrefixKvCache` (`SKVC v2`) for token-level rollback.

---

## 3. Abliteration ("Uncensoring") Guidelines for `LFM2.5-8B-A1B`

> **Important:** Refusal abliteration **must** be performed on **unquantized FP16/BF16 Safetensors weights** *before* GGUF conversion and `sulimo-opt` repacking. You cannot cleanly orthogonalize 4-bit block-quantized GGUF weights in-place.

### Hybrid `lfm2moe` Architecture Requirement
Unlike standard Llama/Qwen models, `LiquidAI/LFM2.5-8B-A1B` uses a hybrid **Convolutional + Attention + MoE** (`lfm2moe`) architecture. Standard single-path abliteration scripts miss the convolutional residual writers.

To abliterate `LFM2.5-8B-A1B` without collapsing reasoning or tool-calling:
1. **Extract the Refusal Direction $\hat{r}$**:
   - Run contrastive harmful vs. harmless prompt sets through the FP16/BF16 model.
   - Capture final-token residual stream activations at middle decoder layers (e.g., layers `35%–70%` of `num_hidden_layers`).
   - Compute $\hat{r} = \frac{\mu_{\text{harmful}} - \mu_{\text{harmless}}}{\|\mu_{\text{harmful}} - \mu_{\text{harmless}}\|_2}$.
2. **Dual-Path Weight Orthogonalization**:
   - Project out $\hat{r}$ from **both** residual-writing paths:
     - Attention output projection: `self_attn.out_proj` (or `o_proj`)
     - Short-conv output projection: `conv.out_proj`
     - *(Optional, gentle)* MoE/MLP output projections (`down_proj` / `w2`) only on the highest-scoring refusal layers to preserve `<think>` reasoning and tool-calling KL divergence.
   - Formula for weight matrix $W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}}$:
     $$W' = W - \alpha \, (\hat{r} \hat{r}^T W), \quad \alpha \in [0.8, 1.0]$$
3. **Convert & Optimize for Sulimo**:
   - Convert the abliterated HF directory to FP16 GGUF (`convert_hf_to_gguf.py` from `llama.cpp`).
   - Quantize to `Q4_K_M` with `--imatrix` (`sulimo-opt quantize --imatrix calib.dat --type Q4_K_M`).
   - Repack with Sulimo's 64-byte Anti-4K-Aliasing & `4096`-byte `O_DIRECT` alignment (`sulimo-opt repack --target haswell-avx2`).

*(Alternatively, if no GPU is available for FP16 abliteration, you can start from an existing community-abliterated `LFM2.5-8B-A1B` checkpoint/GGUF such as `mradermacher/LFM2.5-8B-A1B-heretic-i1-GGUF` or `saidutta69/LFM2.5-8B-A1B-heretic` and apply `sulimo-opt repack`.)*

---

## 4. End-to-End `Elrond-test-llm` Pipeline

See [`scripts/abliterate_lfm2_5.py`](../scripts/abliterate_lfm2_5.py) and [`scripts/build_elrond_gguf.sh`](../scripts/build_elrond_gguf.sh) for the complete automated workflow:

```bash
# 1. (On GPU host) Abliterate LiquidAI/LFM2.5-8B-A1B -> ./elrond-fp16/
python3 scripts/abliterate_lfm2_5.py \
  --model LiquidAI/LFM2.5-8B-A1B \
  --output ./elrond-fp16

# 2. Quantize & Repack for Sulimo (Anti-4K-Aliasing + 4K O_DIRECT alignment)
./scripts/build_elrond_gguf.sh \
  --input ./elrond-q4_k_m.gguf \
  --output ./Elrond-test-llm.Q4_K_M.sulimo.gguf \
  --target haswell-avx2
```
