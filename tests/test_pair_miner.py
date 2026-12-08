"""Unit tests for spanlock.pair_miner and scripts/rocm_preflight.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from spanlock.pair_miner import Candidate, mine_dataset, mine_pairs_for_record
from spanlock.verifier import verify_edit

REPO_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_RECORD = {
    "id": "dcv_test",
    "category": "dense_citation_vault",
    "source_text": (
        "Across 14 transit lines [[A01]], a (£0.03) adjustment lowered crowding by "
        "12.4% in the 5th quarter [[A02]], while routes (3-63) held above 11 minutes."
    ),
}
CLEAN_HIGH = (
    "Across 14 transit lines [[A01]], raising fares by (£0.03) cut crowding by "
    "12.4% during the 5th quarter [[A02]], though routes (3-63) stayed above 11 minutes."
)
CLEAN_LOW = (
    "Across 14 transit lines [[A01]], a (£0.03) adjustment lowered crowding by "
    "12.4% in the 5th quarter [[A02]], while routes (3-63) held above 11 minutes."
)
BROKEN_DROP_LOCK = CLEAN_HIGH.replace("[[A01]]", "")
BROKEN_CURRENCY_ORDINAL = CLEAN_HIGH.replace("(£0.03)", "a small fee").replace("5th", "fifth")


def test_zero_inversion_skips_when_all_candidates_fail_verifier() -> None:
    cands = [
        Candidate(text=BROKEN_DROP_LOCK, score=0.99),
        Candidate(text=BROKEN_CURRENCY_ORDINAL, score=0.40),
    ]
    pairs, status = mine_pairs_for_record(SAMPLE_RECORD, cands, min_margin=0.15)
    assert pairs == []
    assert status == "skipped_no_valid"

    emitted, summary = mine_dataset([(SAMPLE_RECORD, cands)], min_margin=0.15)
    assert emitted == []
    assert summary.total_prompts == 1
    assert summary.pairs_emitted == 0
    assert summary.skipped_no_valid == 1
    assert summary.inversions == 0


def test_zero_inversion_never_promotes_higher_scoring_failing_candidate() -> None:
    cands = [
        Candidate(text=BROKEN_DROP_LOCK, score=0.96),
        Candidate(text=CLEAN_HIGH, score=0.80),
    ]
    pairs, status = mine_pairs_for_record(SAMPLE_RECORD, cands, min_margin=0.15)
    assert status == "ok"
    assert len(pairs) == 1

    pair = pairs[0]
    assert pair.chosen == CLEAN_HIGH
    assert pair.rejected == BROKEN_DROP_LOCK
    assert verify_edit(SAMPLE_RECORD["source_text"], pair.chosen).passed is True
    assert verify_edit(SAMPLE_RECORD["source_text"], pair.rejected).passed is False
    assert pair.meta["pair_type"] == "constraint_contrast"
    assert pair.meta["scalar_inversion_corrected"] is True
    assert "missing_span_lock" in pair.meta["rejected_failures"]


def test_margin_enforcement_rejects_below_threshold_and_accepts_above() -> None:
    narrow = [
        Candidate(text=CLEAN_HIGH, score=0.84),
        Candidate(text=CLEAN_LOW, score=0.75),
    ]
    pairs_narrow, status_narrow = mine_pairs_for_record(SAMPLE_RECORD, narrow, min_margin=0.15)
    assert pairs_narrow == []
    assert status_narrow == "skipped_margin"

    wide = [
        Candidate(text=CLEAN_HIGH, score=0.90),
        Candidate(text=CLEAN_LOW, score=0.70),
    ]
    pairs_wide, status_wide = mine_pairs_for_record(SAMPLE_RECORD, wide, min_margin=0.15)
    assert status_wide == "ok"
    assert len(pairs_wide) == 1
    assert pairs_wide[0].chosen == CLEAN_HIGH
    assert pairs_wide[0].rejected == CLEAN_LOW
    assert pairs_wide[0].meta["pair_type"] == "margin"
    assert pairs_wide[0].meta["score_margin"] == pytest.approx(0.20)
    assert pairs_wide[0].meta["rejected_failures"] == []


def test_constraint_contrast_tags_exact_verifier_failure_codes() -> None:
    cands = [
        Candidate(text=CLEAN_HIGH, score=0.88),
        Candidate(text=BROKEN_CURRENCY_ORDINAL, score=0.55),
    ]
    pairs, status = mine_pairs_for_record(SAMPLE_RECORD, cands, min_margin=0.15)
    assert status == "ok"
    assert len(pairs) == 1
    failures = pairs[0].meta["rejected_failures"]
    assert "currency_drift" in failures
    assert "ordinal_word_swap" in failures
    assert pairs[0].meta["scalar_inversion_corrected"] is False


def test_mine_dataset_emits_both_negative_classes_with_zero_inversions() -> None:
    cands = [
        Candidate(text=CLEAN_HIGH, score=0.92),
        Candidate(text=CLEAN_LOW, score=0.68),
        Candidate(text=BROKEN_DROP_LOCK, score=0.95),
    ]
    pairs, summary = mine_dataset(
        [(SAMPLE_RECORD, cands)],
        min_margin=0.15,
        max_pairs_per_prompt=2,
    )
    assert len(pairs) == 2
    assert {p.meta["pair_type"] for p in pairs} == {"margin", "constraint_contrast"}
    assert summary.total_prompts == 1
    assert summary.pairs_emitted == 2
    assert summary.margin_pairs == 1
    assert summary.contrast_pairs == 1
    assert summary.skipped_no_valid == 0
    assert summary.skipped_margin == 0
    assert summary.inversions == 0
    assert summary.chosen_verified_rate == 1.0


def test_pair_miner_cli_self_test_exits_zero_with_zero_inversions() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spanlock.pair_miner",
            "--input",
            "data/eval_sample_120.jsonl",
            "--self-test",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    summary = payload["summary"]
    assert summary["total_prompts"] == 120
    assert summary["pairs_emitted"] == 240
    assert summary["margin_pairs"] == 120
    assert summary["contrast_pairs"] == 120
    assert summary["inversions"] == 0
    assert summary["chosen_verified_rate"] == 1.0
    assert payload["scalar_inversions_corrected"] == 30


def test_rocm_preflight_cpu_fallback_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/rocm_preflight.py", "--cpu-fallback"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["accelerator_backend"] in {"cpu", "cuda", "rocm"}
    assert "ROCM_FA_IMPL" in payload["env_flags"]
    assert "HIP_FORCE_DEV_KERNARG" in payload["env_flags"]
    assert "HF_XET_HIGH_PERFORMANCE" in payload["env_flags"]
    parity = payload["bf16_parity"]
    assert parity["parity_ok"] is True
    assert parity["all_finite"] is True
    assert 0.0 < parity["max_abs_err"] < 0.25

    if payload["accelerator_backend"] != "rocm":
        strict = subprocess.run(
            [sys.executable, "scripts/rocm_preflight.py", "--strict-rocm"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert strict.returncode == 1
        strict_payload = json.loads(strict.stdout)
        assert strict_payload["status"] == "failed"
