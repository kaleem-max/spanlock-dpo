"""Hardware-adaptive BF16 LoRA SFT and RPO-DPO training entrypoint.

Supports --dry-run on CPU-only machines without PyTorch installed so configs,
effective batch math, and dataset constraint checks can be validated in CI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from spanlock.config import TrainConfig, load_config
from spanlock.env_report import collect_env_report
from spanlock.verifier import verify_edit

SYSTEM_PROMPT = (
    "Edit the passage for clarity, grammar, and conciseness. Keep every [[ID]] "
    "span lock, number, currency, percentage, and Arabic ordinal exact."
)


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")
    rows: list[dict[str, Any]] = []
    with data_path.open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if "source_text" not in row or "reference_edit" not in row:
                raise ValueError(f"Line {line_no} missing source_text or reference_edit.")
            rows.append(row)
    if not rows:
        raise ValueError(f"Dataset file is empty: {data_path}")
    return rows


def verify_dataset_references(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every reference_edit in the dataset passes deterministic span/numeric checks."""
    passed = 0
    failed_ids: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        res = verify_edit(
            row["source_text"],
            row["reference_edit"],
            category=row.get("category"),
        )
        if res.passed:
            passed += 1
        else:
            failed_ids.append({"id": row.get("id", idx), "failures": list(res.failures)})
    return {
        "total_rows": len(rows),
        "references_passed": passed,
        "references_failed": len(failed_ids),
        "failed_examples": failed_ids[:10],
    }


def resolve_hardware_plan(cfg: TrainConfig, env: dict[str, Any]) -> dict[str, Any]:
    """Resolve BF16 LoRA vs. 4-bit QLoRA and attention backend from detected hardware.

    Single GPUs with >= 48 GB VRAM (MI300X, A100-80GB, H100-80GB) run native BF16
    LoRA without bitsandbytes. Smaller 16-24 GB GPUs fall back to 4-bit NF4 QLoRA.
    """
    detected_backend = env["accelerator_backend"]
    devices = env.get("devices") or []
    vram_gb = devices[0]["vram_gb"] if devices else None

    use_4bit = cfg.use_4bit
    precision = cfg.precision
    attn_impl = cfg.attn_implementation
    rocm_fa_impl = cfg.rocm_fa_impl

    if detected_backend == "rocm":
        use_4bit = False
        precision = "bf16"
        attn_impl = "sdpa"
        rocm_fa_impl = rocm_fa_impl or "ck"
    elif detected_backend == "cuda" and vram_gb is not None:
        if vram_gb >= 48.0:
            use_4bit = False
            precision = "bf16"
        else:
            use_4bit = True

    optimizer = "paged_adamw_8bit" if use_4bit else "adamw_torch_fused"
    return {
        "detected_backend": detected_backend,
        "detected_gpu_count": env.get("gpu_count", 0),
        "detected_vram_gb": vram_gb,
        "planned_backend": cfg.backend if detected_backend == "cpu" else detected_backend,
        "precision": precision,
        "use_4bit": use_4bit,
        "attn_implementation": attn_impl,
        "rocm_fa_impl": rocm_fa_impl,
        "optimizer": optimizer,
        "effective_batch_size": cfg.effective_batch_size,
        "micro_batch_size": cfg.micro_batch_size,
        "grad_accum": cfg.grad_accum,
        "num_devices": cfg.num_devices,
        "max_seq_len": cfg.max_seq_len,
        "mode": cfg.mode,
        "active_lr": cfg.active_lr,
        "rpo_alpha": cfg.rpo_alpha if cfg.mode == "dpo" else None,
        "beta": cfg.beta if cfg.mode == "dpo" else None,
        "lora": {
            "r": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "target_modules": cfg.lora_target_modules,
        },
        "save_steps": cfg.save_steps,
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "atomic_checkpoint": cfg.atomic_checkpoint,
    }


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    ckpts = sorted(
        (p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def _build_training_records(rows: list[dict[str, Any]], mode: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for row in rows:
        prompt = f"{SYSTEM_PROMPT}\n\nSource:\n{row['source_text']}"
        chosen = row["reference_edit"]
        if mode == "sft":
            records.append({"prompt": prompt, "completion": chosen})
        else:
            # Use explicit rejected_edit when supplied; otherwise construct a
            # constraint-violating negative (dropped lock or truncated tail).
            rejected = row.get("rejected_edit")
            if not rejected:
                words = chosen.split()
                rejected = " ".join(words[: max(3, len(words) // 2)])
            records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return records


def run_training(
    cfg: TrainConfig,
    *,
    dry_run: bool = False,
    max_steps: int = -1,
    on_checkpoint_save: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute dry-run validation or live BF16 LoRA SFT / RPO-DPO training."""
    env = collect_env_report()
    plan = resolve_hardware_plan(cfg, env)
    rows = load_jsonl_rows(cfg.dataset_path)
    dataset_check = verify_dataset_references(rows)

    summary: dict[str, Any] = {
        "status": "dry_run_ok" if dry_run else "initialized",
        "config_name": cfg.name,
        "hardware_profile": cfg.hardware_profile,
        "model_name": cfg.model_name,
        "dataset_path": cfg.dataset_path,
        "output_dir": cfg.output_dir,
        "plan": plan,
        "dataset_verification": dataset_check,
    }

    if dataset_check["references_failed"] > 0:
        summary["status"] = "dataset_verification_failed"
        raise ValueError(
            f"{dataset_check['references_failed']} dataset reference(s) failed verifier checks."
        )

    if dry_run:
        return summary

    # Lazy ML stack imports keep CPU-only dry-runs and CI fast.
    if plan["planned_backend"] == "rocm":
        os.environ.setdefault("ROCM_FA_IMPL", plan["rocm_fa_impl"] or "ck")
        os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")

    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainerCallback,
    )
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if plan["precision"] == "bf16" else torch.float16
    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": plan["attn_implementation"],
    }

    if plan["use_4bit"]:
        from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **model_kwargs)
    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    records = _build_training_records(rows, cfg.mode)
    train_ds = Dataset.from_list(records)

    callbacks: list[Any] = []
    if on_checkpoint_save is not None:

        class _CheckpointHook(TrainerCallback):
            def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                on_checkpoint_save()
                return control

        callbacks.append(_CheckpointHook())

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = (
        _find_latest_checkpoint(out_dir) if cfg.resume_from_checkpoint == "auto" else None
    )

    common_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": cfg.micro_batch_size,
        "gradient_accumulation_steps": cfg.grad_accum,
        "learning_rate": cfg.active_lr,
        "bf16": plan["precision"] == "bf16",
        "fp16": plan["precision"] == "fp16",
        "optim": plan["optimizer"],
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "logging_steps": 5,
        "seed": cfg.seed,
        "report_to": "none",
        "gradient_checkpointing": True,
    }
    if max_steps > 0:
        common_kwargs["max_steps"] = max_steps

    if cfg.mode == "sft":
        train_args = SFTConfig(max_length=cfg.max_seq_len, **common_kwargs)
        trainer = SFTTrainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=callbacks,
        )
    else:
        train_args = DPOConfig(
            max_length=cfg.max_seq_len,
            beta=cfg.beta,
            rpo_alpha=cfg.rpo_alpha,
            **common_kwargs,
        )
        trainer = DPOTrainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=callbacks,
        )

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(out_dir / "final_adapter"))
    if on_checkpoint_save is not None:
        on_checkpoint_save()

    summary["status"] = "completed"
    summary["global_step"] = int(train_result.global_step)
    summary["train_loss"] = float(train_result.training_loss)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spanlock.train",
        description="Run BF16 LoRA SFT or RPO-DPO post-training (or validate with --dry-run).",
    )
    parser.add_argument("--config", required=True, help="Path to hardware YAML config.")
    parser.add_argument("--mode", choices=["sft", "dpo"], default=None, help="Override mode.")
    parser.add_argument("--model", default=None, help="Override base model identifier.")
    parser.add_argument("--dataset", default=None, help="Override JSONL dataset path.")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step cap for runs.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, verify dataset references, and print execution plan JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.mode is not None:
        cfg.mode = args.mode
    if args.model is not None:
        cfg.model_name = args.model
    if args.dataset is not None:
        cfg.dataset_path = args.dataset
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    cfg.validate()

    result = run_training(cfg, dry_run=args.dry_run, max_steps=args.max_steps)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
