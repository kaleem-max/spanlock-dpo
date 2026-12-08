# Engineering Notes

Short design notes covering three parts of `spanlock-dpo`: multi-anchor delta-W souping, source-first constraint repair, and ROCm `gfx942` + `llama.cpp` HIP quantization flags.

---

## 1. Exact Full-Rank Multi-Anchor Delta-W Souping

Suppose a post-training run starts from base model weights $W_0$ and applies $K$ sequential rank-$r$ LoRA stages (for example, SFT followed by two on-policy RPO-DPO rounds with $r = 32$):

$$\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k, \qquad k \in \{1, \dots, K\}$$

Each candidate checkpoint (anchor $m$) along the training graph is defined by a lineage row $L_{m, \cdot} \in \mathbb{R}^K$:

$$W^{(m)} = W_0 + \sum_{k=1}^{K} L_{m,k} \Delta W_k$$

For a linear 3-stage lineage (`base`, `SFT`, `SFT+DPO1`, `SFT+DPO1+DPO2`), $L$ is lower-triangular:

```text
anchor 0 (base):        [0, 0, 0]
anchor 1 (SFT):         [1, 0, 0]
anchor 2 (SFT+DPO1):    [1, 1, 0]
anchor 3 (SFT+DPO1+2):  [1, 1, 1]
```

Given simplex blend weights $w = (w_0, \dots, w_{M-1})$ with $w_m \ge 0$ and $\sum_m w_m = 1$, the convex model soup is:

$$W_{\text{soup}} = \sum_{m=0}^{M-1} w_m W^{(m)} = W_0 + \sum_{k=1}^{K} \left(\sum_{m=0}^{M-1} w_m L_{m,k}\right) \Delta W_k = W_0 + \sum_{k=1}^{K} s_k \Delta W_k$$

where the effective per-adapter scale vector is simply $s = w^\top L$.

Why not compress $\sum_k s_k \Delta W_k$ back into a single rank-32 LoRA? Because the subspaces of $\Delta W_1, \dots, \Delta W_K$ are not aligned, their weighted sum has rank up to $\min(d_{\text{out}}, d_{\text{in}}, r K)$ (up to 96 for three rank-32 adapters). Truncated SVD back to rank 32 drops non-trivial singular values that encode orthogonal constraint-preservation and fluency edits. Accumulating $W_0 + \sum_k s_k \Delta W_k$ directly in FP32 and casting once to BF16/FP16 (`spanlock/soup.py`) preserves the full rank and matches dense multi-checkpoint averaging to floating-point precision (`atol <= 1e-6` in FP32) without ever materializing $M$ separate dense copies of a 14B model in RAM.

---

## 2. Why Source-First Repair Avoids Copy-Attention Collapse

In constrained editing, a natural two-pass fallback is to feed `(source_text, failed_draft, error_message)` back to the model and ask it to fix the mistakes. In practice, on 4B-14B models, placing `failed_draft` inside the prompt context causes two issues:

1. **Copy-attention collapse**: Self-attention attends strongly to the near-complete candidate already in context, reproducing 80%+ of the flawed wording, awkward syntax, or repetition loops instead of cleanly rewriting around the constraint.
2. **Prompt token inflation**: Including both `source_text` and `failed_draft` roughly doubles input length during repair retries, slowing rollout filtering and hitting short context limits sooner.

`spanlock/repair.py` removes `failed_draft` from the repair prompt entirely. It runs `spanlock.verifier.verify_edit(source_text, failed_draft)` deterministically to extract exact structured diffs (missing `[[A01]]` locks, single-bracket `[A01]` mangling, missing currencies such as `£0.03`, swapped ordinals such as `5th`, unbalanced quotes, or 3-gram loops) and sends only:

- `source_text`
- a compact bullet checklist of the exact invariants that were violated.

This keeps the repair prompt close to the single-pass token budget and forces the model to attend back to `source_text` rather than echoing a broken draft.

---

## 3. ROCm `gfx942` Runtime Flags and `llama.cpp` HIP Quantization

### PyTorch & vLLM on AMD Instinct MI300X (`gfx942`)

- **Native BF16 without `bitsandbytes`**: With 192 GB HBM3 on a single MI300X, `Qwen3-4B` and `Qwen3-14B` fit comfortably in native BF16 LoRA (`use_4bit: false`) with zero NF4 dequantization overhead and zero multi-GPU DDP synchronization. `pyproject.toml` isolates `rocm` extras without `bitsandbytes` and points `uv` at the official PyTorch ROCm wheel index.
- **Composable Kernel FlashAttention via SDPA**: `Dockerfile.rocm` and `spanlock/train.py` set `ROCM_FA_IMPL=ck` and `HIP_FORCE_DEV_KERNARG=1` alongside `attn_implementation="sdpa"`. Before launching a paid or grant MI300X job, run `python scripts/rocm_preflight.py --strict-rocm` to verify HIP visibility, `ROCM_FA_IMPL=ck`, SDPA support, and BF16 vs FP32 matmul parity (use `--cpu-fallback` on CPU-only laptops and CI).
- **vLLM rollout benchmarking (`scripts/vllm_rocm_bench.py`)**: On-policy DPO rollout generation is often slower than gradient updates. `scripts/vllm_rocm_bench.py` spawns isolated subprocesses with `VLLM_ROCM_USE_AITER=0` and `VLLM_ROCM_USE_AITER=1` so throughput gains from ROCm AITER kernels are measured cleanly without process-level env caching.
- **Zero-inversion DPO pair mining (`spanlock/pair_miner.py`)**: Scalar reward scorers occasionally assign higher fluency scores to rollouts that silently dropped an inline `[[A01]]` lock or altered a currency value. `spanlock/pair_miner.py` enforces a strict zero-inversion gate before writing TRL `{prompt, chosen, rejected, meta}` pairs: `chosen` must always pass `spanlock.verifier`, passing-vs-passing negatives require `score_margin >= min_margin` (default `0.15`), and verifier-failing negatives are tagged with their exact failure codes in `meta.rejected_failures`.

### Domain-Calibrated Imatrix GGUF + Q8_0 KLD Audit

Naive 4-bit quantization (`Q4_K_M` without an importance matrix) disproportionately harms rare structural tokens such as `[[A01]]` brackets, non-USD currency glyphs (`£`, `€`), and decimal precision when deploying merged checkpoints onto 8 GB CPU laptops.

`scripts/quantize_imatrix_hip.sh` automates the full check on both ROCm HIP and CUDA:

```bash
cmake -S llama.cpp -B llama.cpp/build-hip \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx942 \
  -DCMAKE_C_COMPILER="$(hipconfig -l)/clang" \
  -DCMAKE_CXX_COMPILER="$(hipconfig -l)/clang"
```

1. Convert merged weights to `F16` GGUF and create a `Q8_0` reference quant.
2. Dump full-vocabulary baseline logits via `llama-perplexity --kl-divergence-base`.
3. Compute `imatrix.dat` with `llama-imatrix` on domain-matched technical/citation calibration text (not generic WikiText alone).
4. Quantize `Q4_K_M`, `Q5_K_M`, and `Q6_K` using `--imatrix`, run `--kl-divergence` against the `Q8_0` logits, and emit `quant_summary.csv`.
