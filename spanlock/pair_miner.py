"""Deterministic zero-inversion DPO pair miner backed by spanlock.verifier.

Mines TRL-compatible {prompt, chosen, rejected, meta} preference pairs from
candidate rollout pools while guaranteeing two invariants:

1. Zero verifier inversions: chosen must always pass spanlock.verifier even if
   a broken candidate received a higher scalar reward score.
2. Explicit negative taxonomy: separates verifier-passing lower-scoring margin
   pairs from verifier-failing constraint-contrast pairs tagged with exact
   failure codes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spanlock.verifier import (
    NUMERIC_TOKEN_RE,
    ORDINAL_WORDS,
    SPAN_LOCK_RE,
    VerificationResult,
    verify_edit,
)

DEFAULT_DPO_PROMPT_HEADER = (
    "Edit the passage for clarity, grammar, and conciseness. Keep every [[ID]] "
    "span lock, number, currency, percentage, and Arabic ordinal exact."
)


@dataclass(frozen=True)
class Candidate:
    """Single rollout candidate paired with an external scalar quality score."""

    text: str
    score: float


@dataclass(frozen=True)
class MinedPair:
    """TRL DPOTrainer-compatible preference pair with audit metadata."""

    prompt: str
    chosen: str
    rejected: str
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "meta": self.meta,
        }


@dataclass(frozen=True)
class MiningSummary:
    """Aggregate accounting for a pair-mining pass."""

    total_prompts: int
    pairs_emitted: int
    margin_pairs: int
    contrast_pairs: int
    skipped_no_valid: int
    skipped_margin: int
    inversions: int
    chosen_verified_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_candidate(item: Candidate | Mapping[str, Any]) -> Candidate:
    if isinstance(item, Candidate):
        return item
    return Candidate(text=str(item["text"]), score=float(item["score"]))


def _format_prompt(source_text: str) -> str:
    return f"{DEFAULT_DPO_PROMPT_HEADER}\n\nSource:\n{source_text}"


def _verify_for_record(record: Mapping[str, Any], text: str) -> VerificationResult:
    constraints = record.get("constraints") or {}
    return verify_edit(
        record["source_text"],
        text,
        category=record.get("category"),
        min_length_ratio=constraints.get("min_length_ratio"),
        max_length_ratio=constraints.get("max_length_ratio"),
        min_edit_dist=constraints.get("min_edit_dist"),
        max_edit_dist=constraints.get("max_edit_dist"),
    )


def mine_pairs_for_record(
    record: Mapping[str, Any],
    candidates: Sequence[Candidate | Mapping[str, Any]],
    *,
    min_margin: float = 0.15,
    max_pairs_per_prompt: int = 1,
    prefer_contrast: bool = False,
) -> tuple[list[MinedPair], str]:
    """Mine zero-inversion preference pairs for one source record.

    Returns (pairs, status) where status is one of:
    - "ok": at least one verified pair emitted
    - "skipped_no_valid": zero candidates passed deterministic verifier gates
    - "skipped_margin": passing candidates existed but no negative met min_margin
      and no constraint-failing negative was present
    """
    if min_margin < 0.0:
        raise ValueError(f"min_margin must be >= 0.0; got {min_margin}.")
    if max_pairs_per_prompt < 1:
        raise ValueError(f"max_pairs_per_prompt must be >= 1; got {max_pairs_per_prompt}.")

    evaluated: list[tuple[int, Candidate, VerificationResult]] = []
    for idx, raw in enumerate(candidates):
        cand = _coerce_candidate(raw)
        res = _verify_for_record(record, cand.text)
        evaluated.append((idx, cand, res))

    passing = [item for item in evaluated if item[2].passed]
    failing = [item for item in evaluated if not item[2].passed]

    if not passing:
        return [], "skipped_no_valid"

    # Pick highest-scoring passing candidate deterministically.
    passing.sort(key=lambda item: (-item[1].score, item[0]))
    chosen_idx, chosen_cand, chosen_res = passing[0]
    prompt = _format_prompt(record["source_text"])
    rec_id = record.get("id", "unknown")
    category = record.get("category", "uncategorized")

    # (a) Margin negative: highest-scoring passing candidate at least min_margin below chosen.
    margin_neg = None
    for idx, cand, res in passing[1:]:
        if cand.text == chosen_cand.text:
            continue
        if (chosen_cand.score - cand.score) >= min_margin - 1e-12:
            margin_neg = (idx, cand, res)
            break

    # (b) Constraint-contrast negative: verifier-failing candidate (prefer highest-scoring
    # failing rollout so DPO focuses directly on hard constraint failures).
    contrast_neg = None
    if failing:
        failing.sort(key=lambda item: (-item[1].score, item[0]))
        for idx, cand, res in failing:
            if cand.text != chosen_cand.text:
                contrast_neg = (idx, cand, res)
                break

    emitted: list[MinedPair] = []

    def _make_margin_pair() -> MinedPair:
        assert margin_neg is not None
        _, rej_cand, rej_res = margin_neg
        return MinedPair(
            prompt=prompt,
            chosen=chosen_cand.text,
            rejected=rej_cand.text,
            meta={
                "id": rec_id,
                "category": category,
                "pair_type": "margin",
                "chosen_score": round(chosen_cand.score, 6),
                "rejected_score": round(rej_cand.score, 6),
                "score_margin": round(chosen_cand.score - rej_cand.score, 6),
                "chosen_word_edit_dist": chosen_res.word_edit_dist,
                "rejected_word_edit_dist": rej_res.word_edit_dist,
                "rejected_failures": [],
                "scalar_inversion_corrected": False,
            },
        )

    def _make_contrast_pair() -> MinedPair:
        assert contrast_neg is not None
        _, rej_cand, rej_res = contrast_neg
        return MinedPair(
            prompt=prompt,
            chosen=chosen_cand.text,
            rejected=rej_cand.text,
            meta={
                "id": rec_id,
                "category": category,
                "pair_type": "constraint_contrast",
                "chosen_score": round(chosen_cand.score, 6),
                "rejected_score": round(rej_cand.score, 6),
                "score_margin": round(chosen_cand.score - rej_cand.score, 6),
                "chosen_word_edit_dist": chosen_res.word_edit_dist,
                "rejected_word_edit_dist": rej_res.word_edit_dist,
                "rejected_failures": list(rej_res.failures),
                "scalar_inversion_corrected": rej_cand.score > chosen_cand.score,
            },
        )

    order = ("contrast", "margin") if prefer_contrast else ("margin", "contrast")
    for kind in order:
        if len(emitted) >= max_pairs_per_prompt:
            break
        if kind == "margin" and margin_neg is not None:
            emitted.append(_make_margin_pair())
        elif kind == "contrast" and contrast_neg is not None:
            emitted.append(_make_contrast_pair())

    if not emitted:
        return [], "skipped_margin"
    return emitted, "ok"


def mine_dataset(
    records_with_candidates: Sequence[
        tuple[Mapping[str, Any], Sequence[Candidate | Mapping[str, Any]]]
    ],
    *,
    min_margin: float = 0.15,
    max_pairs_per_prompt: int = 1,
    prefer_contrast: bool = False,
) -> tuple[list[MinedPair], MiningSummary]:
    """Mine pairs across a batch of records and audit the zero-inversion invariant."""
    all_pairs: list[MinedPair] = []
    margin_pairs = 0
    contrast_pairs = 0
    skipped_no_valid = 0
    skipped_margin = 0
    inversions = 0
    chosen_verified = 0

    for record, cands in records_with_candidates:
        pairs, status = mine_pairs_for_record(
            record,
            cands,
            min_margin=min_margin,
            max_pairs_per_prompt=max_pairs_per_prompt,
            prefer_contrast=prefer_contrast,
        )
        if status == "skipped_no_valid":
            skipped_no_valid += 1
            continue
        if status == "skipped_margin":
            skipped_margin += 1
            continue

        for pair in pairs:
            # Independent re-verification of chosen to assert zero inversions.
            check = _verify_for_record(record, pair.chosen)
            if check.passed:
                chosen_verified += 1
            else:
                inversions += 1
            if pair.meta["pair_type"] == "margin":
                margin_pairs += 1
                if pair.meta["score_margin"] < min_margin - 1e-12:
                    inversions += 1
            else:
                contrast_pairs += 1
            all_pairs.append(pair)

    total_emitted = len(all_pairs)
    verified_rate = round(chosen_verified / total_emitted, 6) if total_emitted else 1.0
    summary = MiningSummary(
        total_prompts=len(records_with_candidates),
        pairs_emitted=total_emitted,
        margin_pairs=margin_pairs,
        contrast_pairs=contrast_pairs,
        skipped_no_valid=skipped_no_valid,
        skipped_margin=skipped_margin,
        inversions=inversions,
        chosen_verified_rate=verified_rate,
    )
    return all_pairs, summary


def write_pairs_jsonl(pairs: Sequence[MinedPair], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")


def _corrupt_for_self_test(source_text: str, reference_edit: str, idx: int) -> str:
    """Deterministically inject a real verifier failure for self-test pools."""
    locks = list(SPAN_LOCK_RE.finditer(reference_edit))
    if locks:
        first = locks[0]
        mode = idx % 3
        if mode == 0:
            return (reference_edit[: first.start()] + reference_edit[first.end() :]).replace(
                "  ", " "
            ).strip()
        if mode == 1:
            tok = first.group(0)
            return reference_edit[: first.end()] + " " + tok + reference_edit[first.end() :]
        mangled = f"[{first.group(1)}]"
        return reference_edit[: first.start()] + mangled + reference_edit[first.end() :]

    slot = idx % 5
    if slot == 0:
        for match in NUMERIC_TOKEN_RE.finditer(reference_edit):
            start, end = match.span()
            if match.lastgroup == "currency":
                tok = match.group(0)
                prefix = tok[:2] if tok.startswith("-") else tok[:1]
                return reference_edit[:start] + prefix + "999.99" + reference_edit[end:]
            if match.lastgroup == "percent":
                return reference_edit[:start] + "99.9%" + reference_edit[end:]
            if match.lastgroup == "number":
                return reference_edit[:start] + "99999" + reference_edit[end:]
    if slot == 1:
        for ord_tok, word_form in ORDINAL_WORDS.items():
            if f" {ord_tok} " in f" {reference_edit} ":
                return reference_edit.replace(ord_tok, word_form, 1)
    if slot == 2:
        return reference_edit + ' "unclosed remark'
    if slot == 3:
        return f"In all of the records, {reference_edit}"

    words = reference_edit.split()
    return " ".join(words[: max(2, len(words) // 3)])


def _build_self_test_pool(
    rows: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[Candidate]]]:
    """Synthesize deterministic 3-candidate pools from the eval fixture.

    Every 4th row gives the broken rollout a higher scalar score than the clean
    reference to stress-test scalar-score inversion resistance.
    """
    pool: list[tuple[dict[str, Any], list[Candidate]]] = []
    for idx, row in enumerate(rows):
        src = row["source_text"]
        ref = row["reference_edit"]
        corrupted = _corrupt_for_self_test(src, ref, idx)
        bad_score = 0.96 if (idx % 4 == 0) else 0.52
        cands = [
            Candidate(text=ref, score=0.90),
            Candidate(text=src, score=0.65),
            Candidate(text=corrupted, score=bad_score),
        ]
        pool.append((row, cands))
    return pool


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spanlock.pair_miner",
        description="Mine zero-inversion TRL DPO preference pairs using spanlock.verifier.",
    )
    parser.add_argument(
        "--input",
        default="data/eval_sample_120.jsonl",
        help="Path to JSONL fixture or rollout pool.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON summary report.",
    )
    parser.add_argument(
        "--pairs-out",
        default=None,
        help="Optional path to export mined TRL DPO JSONL pairs.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.15,
        help="Minimum score margin for verifier-passing margin pairs.",
    )
    parser.add_argument(
        "--max-pairs-per-prompt",
        type=int,
        default=2,
        help="Maximum pairs to emit per prompt (up to 1 margin + 1 contrast).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Synthesize deterministic pools from the eval fixture and assert zero inversions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    in_path = Path(args.input)
    rows = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Input dataset is empty: {in_path}")

    if args.self_test:
        batch = _build_self_test_pool(rows)
    else:
        batch = [(row, row.get("candidates", [])) for row in rows]

    pairs, summary = mine_dataset(
        batch,
        min_margin=args.min_margin,
        max_pairs_per_prompt=args.max_pairs_per_prompt,
    )

    if args.pairs_out:
        write_pairs_jsonl(pairs, args.pairs_out)

    try:
        rel_input = in_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_input = in_path.name

    scalar_inversions_corrected = sum(
        1 for p in pairs if p.meta.get("scalar_inversion_corrected")
    )
    report: dict[str, Any] = {
        "dataset": rel_input,
        "min_margin": args.min_margin,
        "max_pairs_per_prompt": args.max_pairs_per_prompt,
        "summary": summary.to_dict(),
        "scalar_inversions_corrected": scalar_inversions_corrected,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))

    if args.self_test:
        if (
            summary.inversions != 0
            or summary.chosen_verified_rate != 1.0
            or summary.pairs_emitted == 0
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
