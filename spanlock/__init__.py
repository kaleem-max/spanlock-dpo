"""spanlock: constraint-preserving post-training utilities for 4B-14B LLMs."""

from spanlock.config import TrainConfig, load_config
from spanlock.repair import build_source_first_repair_messages, extract_defect_checklist
from spanlock.soup import (
    blend_state_dicts_numpy,
    compute_effective_delta_scales,
    verify_blend_parity,
)
from spanlock.verifier import VerificationResult, verify_edit

__all__ = [
    "TrainConfig",
    "VerificationResult",
    "blend_state_dicts_numpy",
    "build_source_first_repair_messages",
    "compute_effective_delta_scales",
    "extract_defect_checklist",
    "load_config",
    "verify_blend_parity",
    "verify_edit",
]
