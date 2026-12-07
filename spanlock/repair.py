"""Source-first constraint repair prompt builder.

Passing a failed draft verbatim into a second-pass repair prompt triggers
copy-attention collapse: the model echoes 80%+ of the flawed wording instead of
re-editing cleanly from source constraints. This module diffs source_text
against failed_draft deterministically and passes only source_text plus a
compact defect checklist.
"""

from __future__ import annotations

from collections.abc import Sequence

from spanlock.verifier import verify_edit

DEFAULT_REPAIR_SYSTEM_PROMPT = (
    "You are a precise technical copy-editor. Edit the source passage cleanly "
    "while obeying every constraint in the repair checklist. Return only the "
    "revised passage."
)


def extract_defect_checklist(
    source_text: str,
    failed_draft: str,
    gate_failures: Sequence[str] | None = None,
    *,
    category: str | None = None,
) -> list[str]:
    """Build a concise, deterministic defect checklist without echoing draft prose."""
    result = verify_edit(source_text, failed_draft, category=category)
    active_failures = set(result.failures)
    if gate_failures:
        active_failures.update(gate_failures)

    details = result.details
    checklist: list[str] = []

    if "missing_span_lock" in active_failures:
        missing = details.get("missing_locks", [])
        if missing:
            checklist.append(
                f"Restore missing span lock(s) verbatim: {', '.join(missing)}."
            )
        else:
            checklist.append("Preserve every [[ID]] span lock from the source.")

    if "duplicated_span_lock" in active_failures:
        dups = details.get("duplicated_locks", [])
        if dups:
            checklist.append(
                f"Match exact source count for duplicated lock(s): {', '.join(dups)}."
            )
        else:
            checklist.append("Do not duplicate any [[ID]] span lock.")

    if "unexpected_span_lock" in active_failures:
        extra = details.get("unexpected_locks", [])
        if extra:
            checklist.append(f"Remove lock(s) absent from source: {', '.join(extra)}.")

    if "mangled_span_lock" in active_failures:
        mangled = details.get("mangled_locks", [])
        if mangled:
            fixed = [f"{tok} -> [{tok}]" for tok in mangled]
            checklist.append(f"Keep double brackets on lock token(s): {', '.join(fixed)}.")
        else:
            checklist.append("Keep double brackets [[ID]] intact; do not drop brackets.")

    if "currency_drift" in active_failures:
        missing_cur = details.get("missing_currencies", [])
        if missing_cur:
            checklist.append(
                f"Keep exact currency value(s) from source: {', '.join(missing_cur)}."
            )
        else:
            checklist.append("Preserve all currency symbols and amounts from source.")

    if "numeric_drift" in active_failures:
        missing_num = details.get("missing_numbers", [])
        if missing_num:
            checklist.append(
                f"Preserve exact numeric token(s) from source: {', '.join(missing_num)}."
            )
        else:
            checklist.append("Preserve all numbers, decimals, ranges, and percentages.")

    if "ordinal_word_swap" in active_failures or "ordinal_drift" in active_failures:
        missing_ord = details.get("missing_ordinals", [])
        if missing_ord:
            checklist.append(
                f"Keep Arabic ordinal token(s) unchanged (do not spell out): "
                f"{', '.join(missing_ord)}."
            )
        else:
            checklist.append("Keep Arabic ordinals (e.g., 5th) unchanged.")

    if "new_double_hyphen" in active_failures:
        checklist.append("Do not introduce ASCII double-hyphens (--).")

    if "new_all_of_the" in active_failures:
        checklist.append('Avoid adding redundant "all of the" phrasing.')

    if "unbalanced_double_quotes" in active_failures:
        checklist.append("Ensure all double quotation marks are properly paired.")

    if "trigram_repetition_loop" in active_failures:
        checklist.append("Eliminate repeated 3-word phrasing loops.")

    if "length_collapse" in active_failures:
        checklist.append("Do not truncate content; keep length aligned with the source.")

    if "length_bloat" in active_failures:
        checklist.append("Tighten phrasing; avoid unnecessary expansion beyond source length.")

    if "edit_dist_too_low" in active_failures:
        checklist.append("Revise phrasing beyond verbatim copying while keeping facts intact.")

    if "edit_dist_too_high" in active_failures:
        checklist.append("Stay closer to the source structure and lexical anchors.")

    if "empty_candidate" in active_failures:
        checklist.append("Return a complete edited passage rather than an empty output.")

    return checklist


def build_source_first_repair_messages(
    source_text: str,
    failed_draft: str,
    gate_failures: Sequence[str] | None = None,
    *,
    category: str | None = None,
    system_prompt: str = DEFAULT_REPAIR_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Construct chat repair messages using source_text + defect checklist only.

    The raw failed_draft text is never placed in either message body.
    """
    checklist = extract_defect_checklist(
        source_text, failed_draft, gate_failures=gate_failures, category=category
    )
    if checklist:
        bullet_block = "\n".join(f"- {item}" for item in checklist)
    else:
        bullet_block = "- Preserve all inline [[ID]] span locks, numbers, and quote balance."

    user_content = (
        "Revise the source passage below. Follow every item in the repair checklist:\n"
        f"{bullet_block}\n\n"
        f"Source passage:\n{source_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
