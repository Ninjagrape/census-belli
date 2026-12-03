"""Refit 15 disclosure text: new sentences present once, ordering kept, no duplicates."""

from pipeline.reporters.disclosures import (
    _DERIVED_SUM_RULE,
    INTERVAL_METHOD_NOTE,
    STATIC_DISCLOSURES,
    merge_disclosures,
)

NEW_DISCLOSURE_MARKERS = (
    "hard censoring at the floor",
    "Ajnadayn (634)",
    "force-ratio coefficient is lower",
    "Imputed troop numbers differ",
)


def _count_containing(needle: str) -> int:
    return sum(needle in text for text in STATIC_DISCLOSURES)


def test_each_new_disclosure_appears_exactly_once() -> None:
    for marker in NEW_DISCLOSURE_MARKERS:
        assert _count_containing(marker) == 1, marker


def test_interval_method_note_remains_last() -> None:
    assert STATIC_DISCLOSURES[-1] == INTERVAL_METHOD_NOTE


def test_derived_sum_rule_states_face_value_assumption() -> None:
    assert "taken at face value" in _DERIVED_SUM_RULE


def test_no_em_or_en_dashes_in_static_disclosures() -> None:
    for text in STATIC_DISCLOSURES:
        assert "—" not in text
        assert "–" not in text


def test_merge_disclosures_keeps_length_without_duplicates() -> None:
    merged = merge_disclosures(STATIC_DISCLOSURES)
    assert len(merged) == len(STATIC_DISCLOSURES)
