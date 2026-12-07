"""Rollout throughput benchmark comparing VLLM_ROCM_USE_AITER=1 vs 0 on ROCm.

On-policy DPO rollout generation dominates wall-clock cost on 4B-14B models.
This script times batched generation across the eval fixture prompts under both
AITER states (or validates arguments cleanly under --dry-run on CPU hosts).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def load_prompts(path: str | Path, limit: int) -> list[str]:
    prompts: list[str] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            prompts.append(
                "Edit for clarity while keeping every [[ID]] lock and number exact:\n"
                + row["source_text"]
            )
            if len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"No prompts loaded from {path}")
    return prompts


def _run_single_pass(
    model: str,
    prompts: list[str],
    max_tokens: int,
    temperature: float,
    aiter_flag: int,
) -> dict[str, Any]:
    """Run one batched vLLM rollout pass inside the current process."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    llm = LLM(model=model, dtype="bfloat16", tensor_parallel_size=1)

    # Short warmup before timing full batch.
    llm.generate(prompts[: min(4, len(prompts))], sampling)

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    elapsed = time.perf_counter() - t0

    total_out_tokens = sum(len(out.outputs[0].token_ids) for out in outputs if out.outputs)
    return {
        "vllm_rocm_use_aiter": aiter_flag,
        "num_prompts": len(prompts),
        "total_output_tokens": total_out_tokens,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(total_out_tokens / max(elapsed, 1e-6), 2),
        "prompts_per_sec": round(len(prompts) / max(elapsed, 1e-6), 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM ROCm rollout throughput for VLLM_ROCM_USE_AITER=1 vs 0."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="Model name or local path.")
    parser.add_argument(
        "--prompts",
        default="data/eval_sample_120.jsonl",
        help="JSONL fixture providing source passages.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Prompt count per pass.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Rollout temperature.")
    parser.add_argument("--output", default=None, help="Optional JSON output file.")
    parser.add_argument(
        "--single-aiter",
        type=int,
        choices=[0, 1],
        default=None,
        help="Internal worker mode: run only one AITER setting in this process.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompts and print benchmark plan without invoking vLLM.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompts = load_prompts(args.prompts, limit=args.batch_size)

    if args.dry_run:
        plan = {
            "status": "dry_run_ok",
            "model": args.model,
            "prompts_loaded": len(prompts),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "variants": [
                {"VLLM_ROCM_USE_AITER": 0},
                {"VLLM_ROCM_USE_AITER": 1},
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.single_aiter is not None:
        res = _run_single_pass(
            args.model, prompts, args.max_tokens, args.temperature, args.single_aiter
        )
        print(json.dumps(res))
        return 0

    # Spawn isolated subprocesses so VLLM_ROCM_USE_AITER is read cleanly at import time.
    results: list[dict[str, Any]] = []
    for flag in (0, 1):
        env = os.environ.copy()
        env["VLLM_ROCM_USE_AITER"] = str(flag)
        cmd = [
            sys.executable,
            __file__,
            "--model",
            args.model,
            "--prompts",
            args.prompts,
            "--batch-size",
            str(args.batch_size),
            "--max-tokens",
            str(args.max_tokens),
            "--temperature",
            str(args.temperature),
            "--single-aiter",
            str(flag),
        ]
        out = subprocess.check_output(cmd, env=env, text=True)
        results.append(json.loads(out.strip().splitlines()[-1]))

    base_tps = results[0]["tokens_per_sec"]
    aiter_tps = results[1]["tokens_per_sec"]
    summary = {
        "model": args.model,
        "runs": results,
        "aiter_speedup_ratio": round(aiter_tps / base_tps, 3) if base_tps > 0 else None,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
