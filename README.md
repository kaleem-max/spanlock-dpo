# spanlock-dpo

[![CI](https://github.com/kaleem-max/spanlock-dpo/actions/workflows/ci.yml/badge.svg)](https://github.com/kaleem-max/spanlock-dpo/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`spanlock-dpo` is a compact post-training and verification harness for fine-tuning 4B-14B open-weight models (`Qwen3-4B`, `Qwen3-14B`) on structured technical, academic, and ESL editing tasks across ROCm and CUDA. Standard SFT and DPO loops frequently drop inline citation markers (`[[A01]]`), silently mutate currencies, units, or ordinals (`5th` -> `fifth`), and degrade further under uncalibrated 4-bit GGUF quantization. This repository pairs a zero-dependency deterministic verifier and source-first repair builder with hardware-adaptive BF16 LoRA SFT / RPO-DPO configs, exact full-rank delta-W model souping, and domain-calibrated `llama.cpp` imatrix quantization scripts.

## Pipeline

```text
+----------------+    +----------------+    +----------------------+
| Source + Locks | -> | BF16 LoRA SFT  | -> | Rollouts + Verifier  |
|  ([[A01]], $)  |    | (r=32, a=64)   |    | (locks/nums/hygiene) |
+----------------+    +----------------+    +----------+-----------+
                                                       |
+----------------+    +----------------+               v
| Imatrix GGUF   | <- | Exact dW Soup  | <- +----------------------+
| (KLD vs Q8_0)  |    | (s = w^T @ L)  |    | RPO-DPO + Source-1st |
+----------------+    +----------------+    | Repair Loop          |
                                            +----------------------+
```

## Key Design Choices

- **Deterministic constraint verification (`spanlock/verifier.py`)**: Zero external dependencies. Checks exact multiset retention of inline `[[A01]]` span locks (plus single-bracket `[A01]` mangling), currencies (`$4.50`, `£0.03`, `€120`), percentages, parenthetical ranges (`(3-63)`), Arabic ordinals (`5th` vs. `fifth`), apostrophe-safe quote balance, delta-only hygiene regressions (`--`, `"all of the"`, new 3-gram loops), length bounds, and full/tail token edit distance.
- **Zero-inversion DPO pair mining (`spanlock/pair_miner.py`)**: Filters rollout pools into TRL `DPOTrainer` pairs (`{prompt, chosen, rejected, meta}`) where `chosen` must pass every deterministic gate even if a broken candidate scored higher under a scalar reward model, separating passing margin pairs (`min_margin=0.15`) from verifier-tagged constraint-contrast pairs.
- **Source-first repair without draft echo (`spanlock/repair.py`)**: Passing a failed draft verbatim back into a repair prompt causes copy-attention collapse (models repeat 80%+ of the broken phrasing and double prompt tokens). Instead, we diff `source_text` against `failed_draft` deterministically and pass only `source_text` plus a short defect checklist.
- **Exact full-rank delta-W souping (`spanlock/soup.py`)**: Sequential rank-32 adapters (`SFT -> DPO1 -> DPO2`) span distinct subspaces whose sum has rank up to `32*k`. Rather than truncating back to rank 32, we compute closed-form convex delta scales `s = w^T @ L` and accumulate dense deltas in FP32 before casting back to FP16/BF16.
- **Native BF16 on high-VRAM GPUs vs. NF4 on 16 GB cards (`spanlock/train.py`, `configs/`)**: On 2x16 GB T4 nodes, 4-bit NF4 dequantization and PCIe DDP synchronization bottleneck on-policy DPO. Single-GPU 80-192 GB configs (`configs/a100_modal_bf16.yaml`, `configs/h100_spot_bf16.yaml`, `configs/mi300x_bf16.yaml`) run native BF16 LoRA (`use_4bit: false`, no `bitsandbytes` on ROCm, `ROCM_FA_IMPL=ck`, SDPA) while keeping a fixed global batch size of 16 across profiles.

## Measured Local Baseline

Exact metrics recorded by `python -m spanlock.bench_verifier --input data/eval_sample_120.jsonl --output results/local_verifier_baseline.json --check` on a 12-core AMD64 CPU (Python 3.12.16, 8 GB RAM, 20 timing repeats across 240 pairs = 4,800 evaluations):

| Metric | Measured Value |
| --- | --- |
| Clean reference pass rate | 120 / 120 (100.0%) |
| Corrupted negative catch rate | 120 / 120 (100.0%) |
| Mean / p50 latency | 1.51 ms / 1.43 ms per doc |
| p95 / p99 latency | 2.62 ms / 3.15 ms per doc |
| CPU throughput | 661.8 docs/sec |

Per-category clean reference statistics on `data/eval_sample_120.jsonl`:

| Category | Rows | Clean Pass | Mean Word Edit Dist | Mean Tail Edit Dist | Mean Length Ratio |
| --- | --- | --- | --- | --- | --- |
| `dense_citation_vault` | 30 | 30 / 30 | 0.1795 | 0.1808 | 0.9800 |
| `esl_grammar_polish` | 30 | 30 / 30 | 0.2295 | 0.2407 | 1.0518 |
| `technical_precision_edit` | 30 | 30 / 30 | 0.4249 | 0.3855 | 0.8075 |
| `notes_to_prose` | 30 | 30 / 30 | 0.7455 | 0.7486 | 1.0973 |

Pair-mining self-test baseline (`results/local_pair_mining_baseline.json`): `240` TRL pairs emitted across `120` prompts (`120` margin pairs + `120` constraint-contrast pairs), `0` verifier inversions, `100.0%` verified `chosen`, and `30` scalar-score inversions corrected.

## Target Hardware Matrix

GPU training throughput and post-quantization KLD numbers will be added as hardware runs complete; cells not yet measured on accelerator hardware are explicitly marked `pending`.

| Profile | Config | Precision / Quant | Max Seq | Global Batch | Step Throughput | Q4_K_M KLD vs Q8_0 |
| --- | --- | --- | --- | --- | --- | --- |
| 2x T4 (16 GB each) | `configs/t4x2_qlora.yaml` | FP16 + 4-bit NF4 | 1280 | 16 (1x8x2) | pending | pending |
| 1x A100-80GB (Modal) | `configs/a100_modal_bf16.yaml` | Native BF16 LoRA | 2048 | 16 (2x8x1) | pending | pending |
| 1x H100-80GB (Spot) | `configs/h100_spot_bf16.yaml` | Native BF16 LoRA | 2048 | 16 (4x4x1) | pending | pending |
| 1x MI300X (192 GB HBM3) | `configs/mi300x_bf16.yaml` | Native BF16 LoRA (ROCm) | 2048 | 16 (4x4x1) | pending | pending |

## Quickstart

```bash
# 1. Local CPU setup, lint, unit tests, verifier & pair-miner baselines, and pre-flight check
uv venv --python 3.12 && uv pip install -e ".[dev]"
ruff check . && pytest -v
python -m spanlock.bench_verifier --input data/eval_sample_120.jsonl --check
python -m spanlock.pair_miner --input data/eval_sample_120.jsonl --self-test
python scripts/rocm_preflight.py --cpu-fallback

# 2. Validate MI300X config, dataset constraints, and execution plan without a GPU
python -m spanlock.train --config configs/mi300x_bf16.yaml --mode dpo --dry-run

# 3. Serverless A100-80GB run on Modal
modal run scripts/modal_train.py --config configs/a100_modal_bf16.yaml --mode dpo --dry-run

# 4. ROCm container build & strict MI300X pre-flight check (gfx942)
docker build -f Dockerfile.rocm -t spanlock-rocm .
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host spanlock-rocm python scripts/rocm_preflight.py --strict-rocm
```

Project summary page: [kaleem-max.github.io/spanlock-dpo](https://kaleem-max.github.io/spanlock-dpo/). Additional technical write-up on delta-W souping, source-first repair, and ROCm/HIP quantization flags lives in [docs/notes.md](docs/notes.md).

## Data & Scope Note

`data/eval_sample_120.jsonl` is a synthetic 120-row fixture (30 rows per editing category) included so anyone can reproduce the verifier, repair diff builder, dry-run training plan, and test suite locally on CPU. Larger domain training corpora and full model checkpoints are excluded from git due to size and dataset licensing constraints.
