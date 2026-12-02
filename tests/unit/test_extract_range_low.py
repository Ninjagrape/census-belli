"""A range written with its unit once ("14-15,000") reads as 14,000 to 15,000.

The low end used to parse on its own, so Globe Tavern's "14-15,000" stored a
low of 14 that the plausibility floor then dropped, leaving a lone ceiling.
"""

from __future__ import annotations

import pytest

from pipeline.extractors.textnorm import parse_quantities


def _ends(text: str) -> list[float]:
    return [q.value for q in parse_quantities(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("14–15,000", [14_000.0, 15_000.0]),
        ("14-15,000 men", [14_000.0, 15_000.0]),
        ("150–160 thousand", [150_000.0, 160_000.0]),
        ("2.6–2.9 million", [2_600_000.0, 2_900_000.0]),
        ("between 10 and 20 thousand", [10_000.0, 20_000.0]),
        # "10-11 legions" is a count of formations; only the bracketed range is read as men.
        ("10–11 legions (30–50,000)", [10.0, 11.0, 30_000.0, 50_000.0]),
    ],
)
def test_bare_low_end_takes_the_high_ends_unit(text: str, expected: list[float]) -> None:
    assert _ends(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A real zero stays zero, and a low end that would overshoot is left alone.
        ("0–16,000", [0.0, 16_000.0]),
        ("800–1,200", [800.0, 1_200.0]),
        ("1,000–2,000", [1_000.0, 2_000.0]),
        ("20–25", [20.0, 25.0]),
    ],
)
def test_ranges_that_are_already_right_are_unchanged(text: str, expected: list[float]) -> None:
    assert _ends(text) == expected


def test_the_two_ends_keep_their_bound_flags() -> None:
    low, high = parse_quantities("14–15,000")
    assert low.is_lower_bound and not low.is_upper_bound
    assert high.is_upper_bound and not high.is_lower_bound


def test_the_ten_fold_guard_refuses_a_low_end_far_below_the_high_end() -> None:
    # 5 thousand is 5,000 against 400,000: not the same order of magnitude, so
    # the writer meant five, not five thousand.
    assert _ends("5–400,000") == [5.0, 400_000.0]


def test_casualty_range_gets_the_same_repair() -> None:
    # "20-25,000 captured" in a casualty field.
    values = [q.value for q in parse_quantities("20–25,000 captured")]
    assert values == [20_000.0, 25_000.0]


def test_infobox_casualty_range_is_repaired() -> None:
    from pipeline.extractors.infobox import parse_infobox

    wikitext = (
        "{{Infobox military conflict\n| conflict=B\n"
        "| combatant1={{flagcountry|France}}\n| combatant2={{flagcountry|Spain}}\n"
        "| strength1=30,000 men\n| strength2=20,000 men\n"
        "| casualties1=20–25,000 captured\n| casualties2=1,000\n}}\n"
    )
    extraction = parse_infobox(wikitext, source_title="Fixture")
    assert extraction is not None
    values = sorted(r.reported_value for r in extraction.sides[0].casualty_reports)
    assert values == [20_000.0, 25_000.0]
