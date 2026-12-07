"""YAML configuration schema and strict validation for spanlock training runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_MODES = frozenset({"sft", "dpo"})
VALID_PRECISIONS = frozenset({"bf16", "fp16"})
VALID_BACKENDS = frozenset({"rocm", "cuda"})
VALID_ATTN_IMPLS = frozenset({"sdpa", "flash_attention_2", "eager"})
VALID_RESUME_MODES = frozenset({"auto", "none"})


@dataclass
class TrainConfig:
    """Validated post-training configuration shared across ROCm and CUDA profiles."""

    name: str
    hardware_profile: str
    backend: str
    model_name: str
    mode: str
    precision: str
    use_4bit: bool
    attn_implementation: str
    max_seq_len: int
    micro_batch_size: int
    grad_accum: int
    num_devices: int
    sft_lr: float
    dpo_lr: float
    rpo_alpha: float
    beta: float = 0.1
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    rocm_fa_impl: str | None = None
    alt_models: list[str] = field(default_factory=list)
    save_steps: int = 50
    resume_from_checkpoint: str = "auto"
    atomic_checkpoint: bool = True
    checkpoint_targets: list[str] = field(default_factory=lambda: ["local"])
    dataset_path: str = "data/eval_sample_120.jsonl"
    output_dir: str = "outputs/run"
    edit_intensity_min: float = 0.12
    edit_intensity_max: float = 0.24
    seed: int = 42

    def __post_init__(self) -> None:
        self.validate()

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum * self.num_devices

    @property
    def active_lr(self) -> float:
        return self.dpo_lr if self.mode == "dpo" else self.sft_lr

    def validate(self) -> None:
        if not self.name or not self.model_name:
            raise ValueError("name and model_name must be non-empty strings.")
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}; got {self.mode!r}.")
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"precision must be one of {sorted(VALID_PRECISIONS)}; got {self.precision!r}."
            )
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(VALID_BACKENDS)}; got {self.backend!r}."
            )
        if self.attn_implementation not in VALID_ATTN_IMPLS:
            raise ValueError(
                f"attn_implementation must be one of {sorted(VALID_ATTN_IMPLS)}; "
                f"got {self.attn_implementation!r}."
            )
        if self.backend == "rocm" and self.use_4bit:
            raise ValueError("ROCm profiles require native BF16/FP16 LoRA (use_4bit=false).")
        if self.sft_lr <= 0.0 or self.dpo_lr <= 0.0:
            raise ValueError("sft_lr and dpo_lr must be strictly positive.")
        if self.rpo_alpha < 0.0 or self.beta <= 0.0:
            raise ValueError("rpo_alpha must be >= 0 and beta must be > 0.")
        if self.max_seq_len < 256:
            raise ValueError(f"max_seq_len must be >= 256; got {self.max_seq_len}.")
        if self.micro_batch_size < 1 or self.grad_accum < 1 or self.num_devices < 1:
            raise ValueError("micro_batch_size, grad_accum, and num_devices must be >= 1.")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError("lora_r and lora_alpha must be >= 1.")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0.0, 1.0).")
        if not self.lora_target_modules:
            raise ValueError("lora_target_modules must be non-empty.")
        if self.save_steps < 1:
            raise ValueError("save_steps must be >= 1.")
        if self.resume_from_checkpoint not in VALID_RESUME_MODES:
            raise ValueError(
                f"resume_from_checkpoint must be in {sorted(VALID_RESUME_MODES)}; "
                f"got {self.resume_from_checkpoint!r}."
            )
        if not (0.0 <= self.edit_intensity_min < self.edit_intensity_max <= 1.0):
            raise ValueError(
                "edit_intensity bounds must satisfy 0.0 <= min < max <= 1.0; "
                f"got ({self.edit_intensity_min}, {self.edit_intensity_max})."
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_batch_size"] = self.effective_batch_size
        data["active_lr"] = self.active_lr
        return data


def load_config(path: str | Path) -> TrainConfig:
    """Load and validate a TrainConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config YAML must deserialize to a mapping: {cfg_path}")
    return TrainConfig(**raw)
