"""Unit tests for spanlock.verifier."""

from __future__ import annotations

import pytest

from spanlock.verifier import verify_edit

BASE_SRC = (
    "Across 14 transit lines [[A01]], a (£0.03) adjustment lowered crowding by "
    "12.4% in the 5th quarter [[A02]], while routes (3-63) held above 11 minutes."
)
BASE_CLEAN = (
    "Across 14 transit lines [[A01]], raising fares by (£0.03) cut crowding by "
    "12.4% during the 5th quarter [[A02]], though routes (3-63) stayed above 11 minutes."
)


def test_clean_edit_passes_with_expected_edit_band() -> None:
    res = verify_edit(
        BASE_SRC,
        BASE_CLEAN,
        category="dense_citation_vault",
        min_edit_dist=0.10,
        max_edit_dist=0.35,
    )
    assert res.passed is True
    assert res.failures == ()
    assert 0.10 <= res.word_edit_dist <= 0.35
    assert 0.0 < res.tail_edit_dist <= 0.50
    assert 0.90 <= res.length_ratio <= 1.15


def test_missing_span_lock_fails() -> None:
    bad = BASE_CLEAN.replace("[[A01]]", "")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "missing_span_lock" in res.failures
    assert res.details["missing_locks"] == ["[[A01]]"]


def test_duplicated_span_lock_fails() -> None:
    bad = BASE_CLEAN.replace("[[A01]]", "[[A01]] [[A01]]")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "duplicated_span_lock" in res.failures
    assert res.details["duplicated_locks"] == ["[[A01]] (1->2)"]


def test_mangled_single_bracket_lock_fails() -> None:
    bad = BASE_CLEAN.replace("[[A01]]", "[A01]")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "missing_span_lock" in res.failures
    assert "mangled_span_lock" in res.failures
    assert res.details["mangled_locks"] == ["[A01]"]


def test_dropped_decimal_and_percentage_fails() -> None:
    bad = BASE_CLEAN.replace("12.4%", "12%")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "numeric_drift" in res.failures
    assert "12.4%" in res.details["missing_numbers"]
    assert "12%" in res.details["extra_numbers"]


def test_dropped_parenthetical_currency_fails() -> None:
    bad = BASE_CLEAN.replace("(£0.03)", "a small fee")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "currency_drift" in res.failures
    assert res.details["missing_currencies"] == ["£0.03"]


def test_dropped_parenthetical_range_fails() -> None:
    bad = BASE_CLEAN.replace("(3-63)", "(3-64)")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "numeric_drift" in res.failures
    assert "3-63" in res.details["missing_numbers"]
    assert "3-64" in res.details["extra_numbers"]


def test_ordinal_to_word_swap_fails() -> None:
    bad = BASE_CLEAN.replace("5th", "fifth")
    res = verify_edit(BASE_SRC, bad)
    assert res.passed is False
    assert "ordinal_word_swap" in res.failures
    assert res.details["ordinal_word_swaps"] == ["5th->fifth"]
    assert res.details["missing_ordinals"] == ["5th"]


def test_apostrophe_contractions_inside_balanced_quotes_pass() -> None:
    src = (
        "The operator noted that \"we don't change the author's 150 ms timeout "
        "unless jitter passes 4.2%.\""
    )
    cand = (
        "As the operator stated, \"we don't change the author's 150 ms timeout "
        "unless jitter exceeds 4.2%.\""
    )
    res = verify_edit(src, cand)
    assert res.passed is True
    assert res.failures == ()


def test_unclosed_double_quote_fails() -> None:
    src = 'The manual states that "we keep cooling water at 16 °C across 48 slots."'
    cand = 'The manual states that "we keep cooling water at 16 °C across 48 slots.'
    res = verify_edit(src, cand)
    assert res.passed is False
    assert res.failures == ("unbalanced_double_quotes",)


def test_double_hyphen_delta_rule_rejects_new_and_allows_preexisting() -> None:
    src_clean = "Cooling fans hold inlet velocity at 3.2 m/s across 4 racks."
    cand_bad = "Cooling fans -- hold inlet velocity at 3.2 m/s across 4 racks."
    bad_res = verify_edit(src_clean, cand_bad)
    assert bad_res.passed is False
    assert bad_res.failures == ("new_double_hyphen",)

    src_with_dash = "Cooling fans -- upgraded last spring -- hold 3.2 m/s across 4 racks."
    cand_kept = "Cooling fans -- upgraded last spring -- maintain 3.2 m/s across 4 racks."
    ok_res = verify_edit(src_with_dash, cand_kept)
    assert ok_res.passed is True
    assert ok_res.failures == ()


def test_new_all_of_the_redundancy_fails() -> None:
    src = "All 12 sensors reported drift below 0.5 ppm during the 24 hour run."
    cand = "All of the 12 sensors reported drift under 0.5 ppm during the 24 hour run."
    res = verify_edit(src, cand)
    assert res.passed is False
    assert res.failures == ("new_all_of_the",)
    assert res.details["all_of_the_delta"] == 1


def test_trigram_repetition_loop_fails() -> None:
    src = "Batching 4 KB writes into 16 MB blocks lowers cloud PUT fees by $19.50."
    cand = (
        "Batching 4 KB writes into 16 MB blocks lowers cloud PUT fees by $19.50 "
        "in the tier in the tier in the tier."
    )
    res = verify_edit(src, cand, max_length_ratio=2.0)
    assert res.passed is False
    assert "trigram_repetition_loop" in res.failures
    assert "in the tier" in res.details["repeated_trigrams"]


def test_length_collapse_fails() -> None:
    src = (
        "In order to prevent thermal runaway across dense compute trays, chilled water "
        "is maintained at 16 °C while keeping return headers below 24 °C."
    )
    cand = "Water stays at 16 °C and 24 °C."
    res = verify_edit(src, cand)
    assert res.passed is False
    assert "length_collapse" in res.failures
    assert res.length_ratio < 0.72


@pytest.mark.parametrize(
    ("src", "cand", "expected_failures"),
    [
        ("", "", ("empty_source", "empty_candidate")),
        ("Non-empty source 42.", "", ("empty_candidate",)),
        ("   ", "Non-empty edit 42.", ("empty_source",)),
    ],
)
def test_empty_string_boundaries(
    src: str, cand: str, expected_failures: tuple[str, ...]
) -> None:
    res = verify_edit(src, cand)
    assert res.passed is False
    assert res.failures == expected_failures
    assert res.length_ratio == 0.0


def test_currency_with_trailing_comma_and_signed_percent_match() -> None:
    src = "Retrofit cost $4,800 and reduced archive size (-63.0%) across 12 nodes."
    cand = "Installed for $4,800, the retrofit shrank archive size by -63.0% across 12 nodes."
    res = verify_edit(src, cand)
    assert res.passed is True
    assert res.failures == ()

