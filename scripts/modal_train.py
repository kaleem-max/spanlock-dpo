"""Serverless Modal runner for single-GPU A100-80GB BF16 LoRA SFT / RPO-DPO.

Usage:
    modal run scripts/modal_train.py --config configs/a100_modal_bf16.yaml --mode dpo --dry-run
    modal run scripts/modal_train.py --config configs/a100_modal_bf16.yaml --mode dpo
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import modal

app = modal.App("spanlock-dpo")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6",
        "transformers>=4.51",
        "peft>=0.15",
        "trl>=0.16",
        "accelerate>=1.5",
        "datasets>=3.4",
        "huggingface-hub>=0.30",
        "pyyaml>=6.0",
        "numpy>=1.26",
    )
    .env(
        {
            "SAFETENSORS_FAST_GPU": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir("spanlock", "/root/spanlock")
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("data", "/root/data")
)

ckpt_volume = modal.Volume.from_name("spanlock-ckpts", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-secret")


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=14400,
    scaledown_window=2,
    retries=modal.Retries(max_retries=3, initial_delay=5.0),
    volumes={"/checkpoints": ckpt_volume},
    secrets=[hf_secret],
)
def train_remote(
    config_path: str = "configs/a100_modal_bf16.yaml",
    mode: str | None = None,
    model_name: str | None = None,
    max_steps: int = -1,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run spanlock.train inside the Modal container and commit checkpoints to Volume."""
    root = Path("/root")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from spanlock.config import load_config
    from spanlock.train import run_training

    cfg = load_config(root / config_path)
    if mode is not None:
        cfg.mode = mode
    if model_name is not None:
        cfg.model_name = model_name
    cfg.dataset_path = str(root / cfg.dataset_path)
    cfg.validate()

    def _commit_volume() -> None:
        ckpt_volume.commit()

    result = run_training(
        cfg,
        dry_run=dry_run,
        max_steps=max_steps,
        on_checkpoint_save=_commit_volume,
    )
    ckpt_volume.commit()
    return result


@app.local_entrypoint()
def main(
    config: str = "configs/a100_modal_bf16.yaml",
    mode: str = "dpo",
    model: str = "",
    max_steps: int = -1,
    dry_run: bool = False,
) -> None:
    result = train_remote.remote(
        config_path=config,
        mode=mode,
        model_name=model or None,
        max_steps=max_steps,
        dry_run=dry_run,
    )
    print(json.dumps(result, indent=2))
