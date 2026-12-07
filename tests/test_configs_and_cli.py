"""End-to-end validation for configs, 120-row eval fixture, and CLI entrypoints."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from spanlock.config import TrainConfig, load_config
from spanlock.verifier import verify_edit

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILES = [
    "configs/mi300x_bf16.yaml",
    "configs/a100_modal_bf16.yaml",
    "configs/h100_spot_bf16.yaml",
    "configs/t4x2_qlora.yaml",
]


@pytest.mark.parametrize("rel_path", CONFIG_FILES)
def test_all_hardware_configs_load_and_preserve_global_batch_16(rel_path: str) -> None:
    cfg = load_config(REPO_ROOT / rel_path)
    assert isinstance(cfg, TrainConfig)
    assert cfg.effective_batch_size == 16
    assert cfg.lora_r == 32
    assert cfg.lora_alpha == 64
    assert cfg.sft_lr == pytest.approx(3.0e-6)
    assert cfg.dpo_lr == pytest.approx(8.0e-6)
    assert cfg.rpo_alpha == pytest.approx(0.35)


def test_mi300x_and_t4_specific_hardware_settings() -> None:
    mi300x = load_config(REPO_ROOT / "configs/mi300x_bf16.yaml")
    assert mi300x.backend == "rocm"
    assert mi300x.precision == "bf16"
    assert mi300x.use_4bit is False
    assert mi300x.rocm_fa_impl == "ck"
    assert mi300x.attn_implementation == "sdpa"
    assert mi300x.max_seq_len == 2048

    t4x2 = load_config(REPO_ROOT / "configs/t4x2_qlora.yaml")
    assert t4x2.backend == "cuda"
    assert t4x2.precision == "fp16"
    assert t4x2.use_4bit is True
    assert t4x2.num_devices == 2
    assert t4x2.max_seq_len == 1280


def test_invalid_config_values_raise_value_error() -> None:
    mi300x = load_config(REPO_ROOT / "configs/mi300x_bf16.yaml")
    bad = mi300x.to_dict()
    bad.pop("effective_batch_size")
    bad.pop("active_lr")
    bad["use_4bit"] = True  # ROCm forbids 4-bit bitsandbytes.
    with pytest.raises(ValueError, match="ROCm"):
        TrainConfig(**bad)


def test_eval_sample_120_has_balanced_categories_and_passes_verifier() -> None:
    fixture = REPO_ROOT / "data/eval_sample_120.jsonl"
    rows = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 120

    cat_counts = Counter(row["category"] for row in rows)
    assert cat_counts == {
        "dense_citation_vault": 30,
        "esl_grammar_polish": 30,
        "technical_precision_edit": 30,
        "notes_to_prose": 30,
    }

    for row in rows:
        res = verify_edit(row["source_text"], row["reference_edit"], category=row["category"])
        assert res.passed is True, f"{row['id']} failed: {res.failures} {res.details}"
        if row["category"] == "dense_citation_vault":
            assert 0.12 <= res.word_edit_dist <= 0.24, (
                f"{row['id']} word_edit_dist={res.word_edit_dist} outside [0.12, 0.24]"
            )


def test_env_report_cli_returns_valid_json() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "spanlock.env_report"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["accelerator_backend"] in {"cpu", "cuda", "rocm"}
    assert isinstance(payload["cpu_cores_logical"], int)
    assert payload["cpu_cores_logical"] >= 1


def test_train_dry_run_cli_returns_valid_plan() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spanlock.train",
            "--config",
            "configs/mi300x_bf16.yaml",
            "--mode",
            "dpo",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "dry_run_ok"
    assert payload["plan"]["effective_batch_size"] == 16
    assert payload["plan"]["precision"] == "bf16"
    assert payload["plan"]["use_4bit"] is False
    assert payload["dataset_verification"]["total_rows"] == 120
    assert payload["dataset_verification"]["references_passed"] == 120


def test_bench_verifier_cli_check_passes() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spanlock.bench_verifier",
            "--input",
            "data/eval_sample_120.jsonl",
            "--repeats",
            "2",
            "--check",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["clean_passed"] == 120
    assert payload["corrupted_caught"] == 120
    assert payload["throughput_docs_per_sec"] > 0.0


def test_vllm_rocm_bench_dry_run_cli() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/vllm_rocm_bench.py",
            "--prompts",
            "data/eval_sample_120.jsonl",
            "--batch-size",
            "16",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "dry_run_ok"
    assert payload["prompts_loaded"] == 16
