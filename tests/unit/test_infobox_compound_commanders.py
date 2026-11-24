"""Dated and compound commander stubs become one mention per person.

Cases come from corpus3 (Znaim, High Bridge); the rest pin the cases that must
not change.
"""

from __future__ import annotations

from pipeline.extractors.infobox import _commander_mentions
from pipeline.extractors.links import commander_wikilinks
from pipeline.extractors.records import CommanderMention, Provenance
from pipeline.extractors.textnorm import strip_markup


def _mentions(raw: str, first_order: int = 0) -> list[CommanderMention]:
    """Run the commander parser on raw wikitext the way the infobox does."""
    provenance = Provenance(
        source_type="wikipedia_infobox",
        extraction_method="infobox_parser",
        source_ref="t",
        source_title="t",
    )
    return _commander_mentions(
        strip_markup(raw), "Side", provenance, first_order, commander_wikilinks(raw)
    )


def test_znaim_stub_splits_into_three_people() -> None:
    """Marmont, Napoleon and Masséna each get a mention and one link."""
    got = _mentions(
        "[[Auguste de Marmont]] on the 10th, joined by [[Napoleon I]] "
        "and [[André Masséna]] on the 11th",
        first_order=2,
    )
    assert [(m.name, m.link_titles, m.infobox_order) for m in got] == [
        ("Auguste de Marmont", ("Auguste de Marmont",), 2),
        ("Napoleon I", ("Napoleon I",), 3),
        ("André Masséna", ("André Masséna",), 4),
    ]


def test_high_bridge_date_prefix_is_stripped() -> None:
    """A leading "April 6:" never reaches the name."""
    got = _mentions("[[Theodore Read]]")
    assert got[0].name == "Theodore Read"
    for raw, name in [
        ("April 6: [[Thomas L. Rosser]]", "Thomas L. Rosser"),
        ("April 7: [[William Mahone]]", "William Mahone"),
        ("6 April: [[Andrew A. Humphreys]]", "Andrew A. Humphreys"),
        ("6-7 April: Andrew Smith", "Andrew Smith"),
        ("On April 6, [[Theodore Read]]", "Theodore Read"),
    ]:
        [m] = _mentions(raw)
        assert (m.name, bool(m.link_titles)) == (name, "[[" in raw)


def test_date_prefix_without_link_is_stripped() -> None:
    """The strip does not depend on a link being present."""
    assert [m.name for m in _mentions("Apr. 6th: John Doe")] == ["John Doe"]


def test_two_links_joined_by_and_split() -> None:
    """ "A and B" with two distinct links is two people."""
    got = _mentions("[[Ulysses S. Grant]] and [[George Meade]]")
    assert [(m.name, m.link_titles) for m in got] == [
        ("Ulysses S. Grant", ("Ulysses S. Grant",)),
        ("George Meade", ("George Meade",)),
    ]


def test_one_link_and_his_son_is_unchanged() -> None:
    """A single link means no split, whatever the joining phrase."""
    [m] = _mentions("[[Philip II of Macedon]] and his son Alexander")
    assert m.name == "Philip II of Macedon and his son Alexander"


def test_two_links_to_same_title_are_unchanged() -> None:
    """One person linked twice is one person."""
    [m] = _mentions("[[John Smith (general)|John Smith]] and [[John Smith (general)|Smith]]")
    assert len(m.link_titles) <= 1  # never two mentions for one title
    assert " and " in m.name


def test_ordinary_name_with_month_is_unchanged() -> None:
    """A month inside a name, not followed by a colon, stays."""
    [m] = _mentions("Marshal May of Orleans")
    assert m.name == "Marshal May of Orleans"
