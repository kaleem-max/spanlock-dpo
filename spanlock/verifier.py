"""Deterministic span-lock, numeric invariant, and copy-edit hygiene verifier.

Zero external dependencies so verification can run inside DPO reward scoring,
rejection sampling, repair loops, and CI without loading a tokenizer or GPU stack.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

# Inline span locks such as [[A01]], [[C12]], [[REF_3]].
SPAN_LOCK_RE = re.compile(r"\[\[([A-Za-z][A-Za-z0-9_-]{1,15})\]\]")
# Single-bracket lock corruption such as [A01] not enclosed by double brackets.
MANGLED_LOCK_RE = re.compile(r"(?<!\[)\[([A-Za-z]\d{2,4})\](?!\])")

# Prioritized numeric tokenizer run after masking span locks so lock IDs
# never pollute numeric multisets. Commas are only matched inside digit groups
# so trailing punctuation (e.g. "$4,800, catching") is never captured.
NUMERIC_TOKEN_RE = re.compile(
    r"(?P<currency>(?:(?<!\w)-)?[$£€¥]\s?\d+(?:,\d{3})*(?:\.\d+)?(?:[kKmMbB](?=\b))?)"
    r"|(?P<percent>(?:(?<!\w)-)?\d+(?:,\d{3})*(?:\.\d+)?%)"
    r"|(?P<ordinal>\b\d+(?:st|nd|rd|th)\b)"
    r"|(?P<number>(?:(?<!\w)-)?\b\d+(?:,\d{3})*(?::\d{2})?(?:\.\d+)?(?:\s*-\s*\d+(?:,\d{3})*(?:\.\d+)?)?\b)",
    re.IGNORECASE,
)

ALL_OF_THE_RE = re.compile(r"\ball\s+of\s+the\b", re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"\[\[[^\]]+\]\]|\S+")
TRIGRAM_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

# Common Arabic-ordinal to spelled-out word swaps seen in LLM copy-editing.
ORDINAL_WORDS: dict[str, str] = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "6th": "sixth",
    "7th": "seventh",
    "8th": "eighth",
    "9th": "ninth",
    "10th": "tenth",
    "11th": "eleventh",
    "12th": "twelfth",
    "13th": "thirteenth",
    "14th": "fourteenth",
    "15th": "fifteenth",
    "16th": "sixteenth",
    "17th": "seventeenth",
    "18th": "eighteenth",
    "19th": "nineteenth",
    "20th": "twentieth",
    "21st": "twenty-first",
    "22nd": "twenty-second",
    "23rd": "twenty-third",
    "30th": "thirtieth",
    "40th": "fortieth",
    "50th": "fiftieth",
    "100th": "hundredth",
}

# Default word-count length ratio bounds per editing category.
CATEGORY_LENGTH_BOUNDS: dict[str, tuple[float, float]] = {
    "default": (0.72, 1.38),
    "dense_citation_vault": (0.75, 1.30),
    "esl_grammar_polish": (0.78, 1.30),
    "technical_precision_edit": (0.72, 1.25),
    "notes_to_prose": (0.90, 1.95),
    "clean_restraint": (0.95, 1.05),
}


@dataclass(frozen=True)
class VerificationResult:
    """Structured outcome of deterministic constraint checks on an edit pair."""

    passed: bool
    failures: tuple[str, ...]
    word_edit_dist: float
    tail_edit_dist: float
    length_ratio: float
    details: dict[str, Any]


def _mask_locks(text: str) -> str:
    masked = SPAN_LOCK_RE.sub(" ", text)
    return MANGLED_LOCK_RE.sub(" ", masked)


def extract_span_locks(text: str) -> Counter[str]:
    """Return multiset of raw inner lock IDs from [[ID]] tokens."""
    return Counter(SPAN_LOCK_RE.findall(text))


def extract_mangled_locks(text: str) -> Counter[str]:
    """Return multiset of single-bracket lock-like tokens such as [A01]."""
    return Counter(MANGLED_LOCK_RE.findall(text))


def extract_numeric_invariants(text: str) -> dict[str, Counter[str]]:
    """Extract normalized multisets of currencies, percentages, ordinals, and numbers."""
    masked = _mask_locks(text)
    buckets: dict[str, Counter[str]] = {
        "currency": Counter(),
        "percent": Counter(),
        "ordinal": Counter(),
        "number": Counter(),
    }
    for match in NUMERIC_TOKEN_RE.finditer(masked):
        kind = match.lastgroup
        if kind is None:
            continue
        raw = match.group(kind)
        if kind == "currency":
            # Normalize accidental space after currency symbol (e.g. "$ 4.50" -> "$4.50").
            norm = re.sub(r"\s+", "", raw)
        elif kind == "ordinal":
            norm = raw.lower()
        elif kind == "number":
            norm = re.sub(r"\s*-\s*", "-", raw)
        else:
            norm = raw
        buckets[kind][norm] += 1
    return buckets


def _has_unbalanced_double_quotes(text: str) -> bool:
    """Check straight and curly double quotes without touching apostrophes."""
    if text.count('"') % 2 != 0:
        return True
    return text.count("\u201c") != text.count("\u201d")


def _extract_trigrams(text: str) -> Counter[tuple[str, str, str]]:
    tokens = TRIGRAM_WORD_RE.findall(_mask_locks(text).lower())
    if len(tokens) < 3:
        return Counter()
    return Counter(zip(tokens, tokens[1:], tokens[2:], strict=False))


def _word_tokens(text: str) -> list[str]:
    return WORD_TOKEN_RE.findall(text)


def normalized_token_edit_distance(source_tokens: list[str], candidate_tokens: list[str]) -> float:
    """Exact token Levenshtein distance normalized by max sequence length.

    Trims shared prefix and suffix first so small copy-edits run in microseconds.
    """
    if not source_tokens and not candidate_tokens:
        return 0.0
    denom = max(len(source_tokens), len(candidate_tokens))
    if not source_tokens or not candidate_tokens:
        return 1.0

    start = 0
    limit = min(len(source_tokens), len(candidate_tokens))
    while start < limit and source_tokens[start] == candidate_tokens[start]:
        start += 1

    end_src = len(source_tokens)
    end_cand = len(candidate_tokens)
    while (
        end_src > start
        and end_cand > start
        and source_tokens[end_src - 1] == candidate_tokens[end_cand - 1]
    ):
        end_src -= 1
        end_cand -= 1

    a = source_tokens[start:end_src]
    b = candidate_tokens[start:end_cand]
    if not a:
        return len(b) / denom
    if not b:
        return len(a) / denom

    # Keep inner row over the shorter sequence to minimize memory allocations.
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        curr = [i]
        for j, tok_b in enumerate(b, start=1):
            sub_cost = prev[j - 1] + (0 if tok_a == tok_b else 1)
            ins_cost = curr[j - 1] + 1
            del_cost = prev[j] + 1
            curr.append(min(sub_cost, ins_cost, del_cost))
        prev = curr
    return prev[-1] / denom


def _count_word_occurrences(text: str, word: str) -> int:
    return len(re.findall(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE))


def verify_edit(
    source_text: str,
    candidate_text: str,
    *,
    category: str | None = None,
    min_length_ratio: float | None = None,
    max_length_ratio: float | None = None,
    min_edit_dist: float | None = None,
    max_edit_dist: float | None = None,
) -> VerificationResult:
    """Verify that candidate_text preserves source locks, numbers, and hygiene invariants.

    Hygiene rules use delta checks against source_text so pre-existing artifacts
    in the input do not trigger false failures unless the edit makes them worse.
    """
    failures: list[str] = []
    details: dict[str, Any] = {}

    src_stripped = source_text.strip()
    cand_stripped = candidate_text.strip()
    if not src_stripped or not cand_stripped:
        if not src_stripped:
            failures.append("empty_source")
        if not cand_stripped:
            failures.append("empty_candidate")
        word_dist = 0.0 if (not src_stripped and not cand_stripped) else 1.0
        return VerificationResult(
            passed=False,
            failures=tuple(failures),
            word_edit_dist=word_dist,
            tail_edit_dist=word_dist,
            length_ratio=0.0,
            details=details,
        )

    # 1. Span lock checks ([[A01]] multiset + single-bracket mangling).
    src_locks = extract_span_locks(source_text)
    cand_locks = extract_span_locks(candidate_text)
    missing_locks: list[str] = []
    duplicated_locks: list[str] = []
    unexpected_locks: list[str] = []

    for lock_id, src_count in sorted(src_locks.items()):
        cand_count = cand_locks.get(lock_id, 0)
        if cand_count < src_count:
            missing_locks.extend([f"[[{lock_id}]]"] * (src_count - cand_count))
        elif cand_count > src_count:
            duplicated_locks.append(f"[[{lock_id}]] ({src_count}->{cand_count})")

    for lock_id, cand_count in sorted(cand_locks.items()):
        if lock_id not in src_locks and cand_count > 0:
            unexpected_locks.extend([f"[[{lock_id}]]"] * cand_count)

    if missing_locks:
        failures.append("missing_span_lock")
        details["missing_locks"] = missing_locks
    if duplicated_locks:
        failures.append("duplicated_span_lock")
        details["duplicated_locks"] = duplicated_locks
    if unexpected_locks:
        failures.append("unexpected_span_lock")
        details["unexpected_locks"] = unexpected_locks

    src_mangled = extract_mangled_locks(source_text)
    cand_mangled = extract_mangled_locks(candidate_text)
    new_mangled: list[str] = []
    for lock_id, cand_count in sorted(cand_mangled.items()):
        if cand_count > src_mangled.get(lock_id, 0):
            new_mangled.append(f"[{lock_id}]")
    if new_mangled:
        failures.append("mangled_span_lock")
        details["mangled_locks"] = new_mangled

    # 2. Numerical invariants: currencies, percentages, ordinals, and plain numbers.
    src_nums = extract_numeric_invariants(source_text)
    cand_nums = extract_numeric_invariants(candidate_text)

    missing_currencies = sorted((src_nums["currency"] - cand_nums["currency"]).elements())
    extra_currencies = sorted((cand_nums["currency"] - src_nums["currency"]).elements())
    if missing_currencies or extra_currencies:
        failures.append("currency_drift")
        details["missing_currencies"] = missing_currencies
        details["extra_currencies"] = extra_currencies

    missing_percents = sorted((src_nums["percent"] - cand_nums["percent"]).elements())
    extra_percents = sorted((cand_nums["percent"] - src_nums["percent"]).elements())
    missing_plain = sorted((src_nums["number"] - cand_nums["number"]).elements())
    extra_plain = sorted((cand_nums["number"] - src_nums["number"]).elements())
    if missing_percents or extra_percents or missing_plain or extra_plain:
        failures.append("numeric_drift")
        details["missing_numbers"] = missing_percents + missing_plain
        details["extra_numbers"] = extra_percents + extra_plain

    missing_ordinals = sorted((src_nums["ordinal"] - cand_nums["ordinal"]).elements())
    extra_ordinals = sorted((cand_nums["ordinal"] - src_nums["ordinal"]).elements())
    if missing_ordinals or extra_ordinals:
        swapped: list[str] = []
        for ord_tok in missing_ordinals:
            word_form = ORDINAL_WORDS.get(ord_tok)
            if word_form and _count_word_occurrences(candidate_text, word_form) > (
                _count_word_occurrences(source_text, word_form)
            ):
                swapped.append(f"{ord_tok}->{word_form}")
        if swapped:
            failures.append("ordinal_word_swap")
            details["ordinal_word_swaps"] = swapped
        else:
            failures.append("ordinal_drift")
        details["missing_ordinals"] = missing_ordinals
        details["extra_ordinals"] = extra_ordinals

    # 3. Copy-edit hygiene deltas against source.
    if candidate_text.count("--") > source_text.count("--"):
        failures.append("new_double_hyphen")
        details["double_hyphen_delta"] = candidate_text.count("--") - source_text.count("--")

    src_aot = len(ALL_OF_THE_RE.findall(source_text))
    cand_aot = len(ALL_OF_THE_RE.findall(candidate_text))
    if cand_aot > src_aot:
        failures.append("new_all_of_the")
        details["all_of_the_delta"] = cand_aot - src_aot

    if _has_unbalanced_double_quotes(candidate_text) and not _has_unbalanced_double_quotes(
        source_text
    ):
        failures.append("unbalanced_double_quotes")

    src_3g = _extract_trigrams(source_text)
    cand_3g = _extract_trigrams(candidate_text)
    repeated_trigrams = [
        " ".join(gram)
        for gram, count in sorted(cand_3g.items())
        if count >= 3 and count > src_3g.get(gram, 0)
    ]
    if repeated_trigrams:
        failures.append("trigram_repetition_loop")
        details["repeated_trigrams"] = repeated_trigrams

    # 4. Length ratio and token-level edit distance (full + tail half).
    src_tokens = _word_tokens(source_text)
    cand_tokens = _word_tokens(candidate_text)
    length_ratio = len(cand_tokens) / max(len(src_tokens), 1)

    default_min, default_max = CATEGORY_LENGTH_BOUNDS.get(
        category or "default", CATEGORY_LENGTH_BOUNDS["default"]
    )
    lo_ratio = default_min if min_length_ratio is None else min_length_ratio
    hi_ratio = default_max if max_length_ratio is None else max_length_ratio

    if length_ratio < lo_ratio:
        failures.append("length_collapse")
        details["length_bounds"] = (lo_ratio, hi_ratio)
    elif length_ratio > hi_ratio:
        failures.append("length_bloat")
        details["length_bounds"] = (lo_ratio, hi_ratio)

    word_dist = normalized_token_edit_distance(src_tokens, cand_tokens)
    tail_src = src_tokens[len(src_tokens) // 2 :]
    tail_cand = cand_tokens[len(cand_tokens) // 2 :]
    tail_dist = normalized_token_edit_distance(tail_src, tail_cand)

    if min_edit_dist is not None and word_dist < min_edit_dist:
        failures.append("edit_dist_too_low")
    if max_edit_dist is not None and word_dist > max_edit_dist:
        failures.append("edit_dist_too_high")

    return VerificationResult(
        passed=len(failures) == 0,
        failures=tuple(failures),
        word_edit_dist=round(word_dist, 6),
        tail_edit_dist=round(tail_dist, 6),
        length_ratio=round(length_ratio, 6),
        details=details,
    )
