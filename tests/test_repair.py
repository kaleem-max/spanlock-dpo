"""Unit tests for spanlock.repair (Source-First constraint repair builder)."""

from __future__ import annotations

from spanlock.repair import build_source_first_repair_messages, extract_defect_checklist

SOURCE = (
    "Across 14 municipal transit lines [[A01]], a (£0.03) fare adjustment reduced "
    "crowding by 12.4% in the 5th quarter [[A02]]."
)
FAILED_DRAFT = (
    "UNIQUE_BROKEN_DRAFT_PHRASE_XYZ across 14 transit routes, raising fares cut "
    "crowding by 12% in the fifth quarter [A02] -- \"dangling quote."
)


def test_defect_checklist_reports_exact_missing_locks_and_numbers() -> None:
    checklist = extract_defect_checklist(SOURCE, FAILED_DRAFT)
    joined = "\n".join(checklist)

    assert "[[A01]]" in joined
    assert "[[A02]]" in joined
    assert "[A02]" in joined
    assert "£0.03" in joined
    assert "12.4%" in joined
    assert "5th" in joined
    assert "--" in joined
    assert "quotation marks" in joined


def test_source_first_repair_messages_strictly_exclude_raw_draft_prose() -> None:
    messages = build_source_first_repair_messages(
        SOURCE,
        FAILED_DRAFT,
        gate_failures=["edit_dist_too_high"],
    )
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    sys_body = messages[0]["content"]
    user_body = messages[1]["content"]

    # Source text and structured diffs must be present in the user message.
    assert SOURCE in user_body
    assert "[[A01]]" in user_body
    assert "£0.03" in user_body
    assert "12.4%" in user_body
    assert "Stay closer to the source structure" in user_body

    # Raw failed_draft prose must never leak into either message body.
    assert "UNIQUE_BROKEN_DRAFT_PHRASE_XYZ" not in sys_body
    assert "UNIQUE_BROKEN_DRAFT_PHRASE_XYZ" not in user_body
    assert "dangling quote" not in sys_body
    assert "dangling quote" not in user_body
    assert FAILED_DRAFT not in user_body


def test_repair_handles_duplicated_lock_and_trigram_loop_without_echo() -> None:
    draft = (
        "Across 14 municipal transit lines [[A01]] [[A01]], a (£0.03) fare adjustment "
        "cut crowding by 12.4% in the 5th quarter [[A02]] "
        "broken_echo_loop broken_echo_loop broken_echo_loop."
    )
    messages = build_source_first_repair_messages(SOURCE, draft)
    user_body = messages[1]["content"]

    assert "[[A01]] (1->2)" in user_body
    assert "3-word phrasing loops" in user_body
    assert "broken_echo_loop" not in user_body
