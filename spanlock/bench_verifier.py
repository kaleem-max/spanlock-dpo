"""Local deterministic verifier benchmark runner.

Evaluates every clean reference edit in the eval fixture along with an equal
number of deterministically corrupted negative counterparts, recording exact
pass/catch rates and measured CPU latency/throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from spanlock.verifier import (
    NUMERIC_TOKEN_RE,
    ORDINAL_WORDS,
    SPAN_LOCK_RE,
    verify_edit,
)


def _corrupt_reference(source_text: str, reference_edit: str, idx: int) -> tuple[str, str]:
    """Deterministically inject one concrete failure mode into reference_edit."""
    locks = list(SPAN_LOCK_RE.finditer(reference_edit))
    if locks:
        mode = idx % 6
        first = locks[0]
        if mode == 0:
            corrupted = reference_edit[: first.start()] + reference_edit[first.end() :]
            return re.sub(r"  +", " ", corrupted).strip(), "drop_span_lock"
        if mode == 1:
            token = first.group(0)
            corrupted = (
                reference_edit[: first.end()] + " " + token + reference_edit[first.end() :]
            )
            return corrupted, "duplicate_span_lock"
        if mode == 2:
            mangled = f"[{first.group(1)}]"
            corrupted = reference_edit[: first.start()] + mangled + reference_edit[first.end() :]
            return corrupted, "mangle_span_lock"

    # Non-lock corruptions rotated across numeric, currency, ordinal, and hygiene defects.
    lock_spans = [m.span() for m in locks]

    def _inside_lock(pos: int) -> bool:
        return any(lo <= pos < hi for lo, hi in lock_spans)

    slot = idx % 8
    if slot == 0:
        # Target a currency token first when present; fall back to any numeric token.
        currency_match = None
        first_numeric = None
        for match in NUMERIC_TOKEN_RE.finditer(reference_edit):
            if _inside_lock(match.start()):
                continue
            if match.lastgroup == "currency" and currency_match is None:
                currency_match = match
            elif match.lastgroup in {"percent", "number"} and first_numeric is None:
                first_numeric = match
        if currency_match is not None:
            start, end = currency_match.span()
            tok = currency_match.group(0)
            prefix = tok[:2] if tok.startswith("-") else tok[:1]
            return (
                reference_edit[:start] + prefix + "999.99" + reference_edit[end:],
                "mutate_currency",
            )
        if first_numeric is not None:
            start, end = first_numeric.span()
            rep = "99.9%" if first_numeric.lastgroup == "percent" else "99999"
            return reference_edit[:start] + rep + reference_edit[end:], "mutate_numeric"

    if slot == 1:
        for match in NUMERIC_TOKEN_RE.finditer(reference_edit):
            if _inside_lock(match.start()):
                continue
            if match.lastgroup in {"percent", "number"}:
                start, end = match.span()
                rep = "99.9%" if match.lastgroup == "percent" else "99999"
                return reference_edit[:start] + rep + reference_edit[end:], "mutate_numeric"

    if slot == 2:
        for ord_tok, word_form in ORDINAL_WORDS.items():
            pat = re.compile(rf"\b{re.escape(ord_tok)}\b", re.IGNORECASE)
            if pat.search(reference_edit):
                return pat.sub(word_form, reference_edit, count=1), "ordinal_word_swap"

    if slot == 3:
        return reference_edit + ' "unclosed remark', "unbalanced_quote"

    if slot == 4:
        parts = reference_edit.split(" ", 3)
        if len(parts) >= 4:
            return f"{parts[0]} {parts[1]} -- {parts[2]} {parts[3]}", "new_double_hyphen"
        return f"{reference_edit} -- note", "new_double_hyphen"

    if slot == 5:
        return f"In all of the records, {reference_edit}", "new_all_of_the"

    if slot == 6:
        return (
            f"{reference_edit} under these conditions under these conditions "
            "under these conditions."
        ), "trigram_loop"

    # Length collapse fallback (slot == 6 or when targeted token absent).
    words = reference_edit.split()
    truncated = " ".join(words[: max(2, int(len(words) * 0.45))])
    if len(truncated.split()) >= len(source_text.split()) * 0.7:
        truncated = " ".join(words[: max(1, len(words) // 3)])
    return truncated, "length_collapse"


def run_benchmark(input_path: str | Path, *, repeats: int = 20) -> dict[str, Any]:
    """Run deterministic correctness check and CPU throughput benchmark."""
    path = Path(input_path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))

    if not rows:
        raise ValueError(f"No rows found in {path}")

    clean_pairs: list[tuple[str, str, str | None]] = []
    corrupt_pairs: list[tuple[str, str, str | None, str]] = []
    for idx, row in enumerate(rows):
        src = row["source_text"]
        ref = row["reference_edit"]
        cat = row.get("category")
        clean_pairs.append((src, ref, cat))
        bad_text, bad_kind = _corrupt_reference(src, ref, idx)
        corrupt_pairs.append((src, bad_text, cat, bad_kind))

    # Accuracy pass on clean and corrupted suites.
    clean_passed = 0
    clean_failures: list[dict[str, Any]] = []
    cat_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "passed": 0, "word_dists": [], "tail_dists": [], "len_ratios": []}
    )

    for row, (src, ref, cat) in zip(rows, clean_pairs, strict=True):
        res = verify_edit(src, ref, category=cat)
        cat_key = cat or "uncategorized"
        st = cat_stats[cat_key]
        st["count"] += 1
        st["word_dists"].append(res.word_edit_dist)
        st["tail_dists"].append(res.tail_edit_dist)
        st["len_ratios"].append(res.length_ratio)
        if res.passed:
            clean_passed += 1
            st["passed"] += 1
        else:
            clean_failures.append({"id": row.get("id"), "failures": list(res.failures)})

    corrupted_caught = 0
    missed_corruptions: list[dict[str, Any]] = []
    corruption_counts: Counter[str] = Counter()
    corruption_caught_counts: Counter[str] = Counter()

    for row, (src, bad_text, cat, bad_kind) in zip(rows, corrupt_pairs, strict=True):
        res = verify_edit(src, bad_text, category=cat)
        corruption_counts[bad_kind] += 1
        if not res.passed:
            corrupted_caught += 1
            corruption_caught_counts[bad_kind] += 1
        else:
            missed_corruptions.append({"id": row.get("id"), "kind": bad_kind})

    # Warmup pass before timing.
    eval_workload = [(s, c, cat) for s, c, cat in clean_pairs] + [
        (s, c, cat) for s, c, cat, _ in corrupt_pairs
    ]
    for s, c, cat in eval_workload[:20]:
        verify_edit(s, c, category=cat)

    # Timed benchmark across repeats.
    latencies_ms: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(max(1, repeats)):
        for s, c, cat in eval_workload:
            t0 = time.perf_counter()
            verify_edit(s, c, category=cat)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_total_start

    latencies_ms.sort()
    n_lat = len(latencies_ms)
    p50_ms = latencies_ms[int(0.50 * (n_lat - 1))]
    p95_ms = latencies_ms[int(0.95 * (n_lat - 1))]
    p99_ms = latencies_ms[int(0.99 * (n_lat - 1))]
    mean_ms = statistics.fmean(latencies_ms)
    throughput = n_lat / total_sec if total_sec > 0 else 0.0

    per_category_summary: dict[str, dict[str, Any]] = {}
    for cat_key, st in sorted(cat_stats.items()):
        per_category_summary[cat_key] = {
            "count": st["count"],
            "clean_passed": st["passed"],
            "mean_word_edit_dist": round(statistics.fmean(st["word_dists"]), 4),
            "mean_tail_edit_dist": round(statistics.fmean(st["tail_dists"]), 4),
            "mean_length_ratio": round(statistics.fmean(st["len_ratios"]), 4),
        }

    corruption_breakdown = {
        kind: {
            "total": corruption_counts[kind],
            "caught": corruption_caught_counts[kind],
        }
        for kind in sorted(corruption_counts)
    }

    # Always store POSIX relative path when input is inside workspace.
    try:
        rel_input = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_input = path.name

    return {
        "dataset": rel_input,
        "total_clean_cases": len(clean_pairs),
        "clean_passed": clean_passed,
        "clean_pass_rate": round(clean_passed / len(clean_pairs), 6),
        "total_corrupted_cases": len(corrupt_pairs),
        "corrupted_caught": corrupted_caught,
        "corruption_catch_rate": round(corrupted_caught / len(corrupt_pairs), 6),
        "clean_failures": clean_failures,
        "missed_corruptions": missed_corruptions,
        "per_category_summary": per_category_summary,
        "corruption_breakdown": corruption_breakdown,
        "benchmark_repeats": max(1, repeats),
        "total_evaluations": n_lat,
        "latency_ms": {
            "mean": round(mean_ms, 4),
            "p50": round(p50_ms, 4),
            "p95": round(p95_ms, 4),
            "p99": round(p99_ms, 4),
        },
        "throughput_docs_per_sec": round(throughput, 1),
        "runtime_env": {
            "python": platform.python_version(),
            "os": platform.system(),
            "machine": platform.machine(),
            "cpu_cores_logical": os.cpu_count() or 1,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spanlock.bench_verifier",
        description="Benchmark deterministic spanlock verifier on clean and corrupted pairs.",
    )
    parser.add_argument(
        "--input",
        default="data/eval_sample_120.jsonl",
        help="Path to JSONL evaluation fixture.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Number of timing passes over the 240-pair workload.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if clean pass rate or corruption catch rate is below 100%%.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_benchmark(args.input, repeats=args.repeats)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))

    if args.check:
        if (
            report["clean_passed"] != report["total_clean_cases"]
            or report["corrupted_caught"] != report["total_corrupted_cases"]
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
