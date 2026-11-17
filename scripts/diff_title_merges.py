"""Show which commander mention groups change when LEADING_TITLES changes.

``pipeline.resolvers.names.LEADING_TITLES`` decides which words are stripped
from the front of a name to make an extra matching key, so "Marquis La Romana"
and "Pedro Caro" can join. Adding or removing a title therefore silently
merges or splits people in the resolve stage. Run this and review the output
whenever LEADING_TITLES changes, before the change reaches a resolve run.

Each side is grouped with :func:`pipeline.resolvers.mentions.group_mentions`
once under the current titles and once under the modified titles. Groups that
differ are printed with a direction label: ``MERGED ONLY UNDER MODIFIED`` for
people the change joins, ``MERGED ONLY UNDER CURRENT`` for people the change
splits apart. Only groups naming more than one surface form are printed.

Read-only. Reads ``commanders_raw.jsonl`` and the ``battles.jsonl`` beside it;
writes nothing and touches no database.

Usage::

    PYTHONPATH=<worktree root> python scripts/diff_title_merges.py \\
        --commanders data/corpus3/processed/commanders_raw.jsonl \\
        --remove-titles marquess,marquis
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import pipeline.extractors  # noqa: F401  (loads the packages in an order that avoids a circular import)
from pipeline.resolvers import names
from pipeline.resolvers.mentions import group_mentions, load_mentions
from pipeline.resolvers.records import Mention

_CURRENT_LABEL: Final = "MERGED ONLY UNDER CURRENT"
_MODIFIED_LABEL: Final = "MERGED ONLY UNDER MODIFIED"


def _split_titles(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated title list, lowercased and stripped."""
    if not raw:
        return ()
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def _modified_titles(
    current: tuple[str, ...], add: tuple[str, ...], remove: tuple[str, ...]
) -> tuple[str, ...]:
    """Build the modified title set, longest first as name_keys requires.

    Raises:
        ValueError: When a title to remove is not currently a leading title.
    """
    missing = [title for title in remove if title not in current]
    if missing:
        raise ValueError(f"not in LEADING_TITLES: {', '.join(missing)}")
    kept = [title for title in current if title not in remove]
    kept.extend(title for title in add if title not in kept)
    return tuple(sorted(kept, key=len, reverse=True))


def _groups_under(titles: tuple[str, ...], mentions: list[Mention]) -> list[frozenset[str]]:
    """Return the surface-name sets of every group under one title set.

    The title set is patched onto the names module for the duration of the
    call and restored afterwards, so both runs see the same module otherwise.
    """
    original = names.LEADING_TITLES
    names.LEADING_TITLES = titles
    try:
        groups = group_mentions(mentions)
    finally:
        names.LEADING_TITLES = original
    return [frozenset(m.name for m in group.mentions) for group in groups]


def _years_and_sides(
    mentions: Iterable[Mention], names_in_group: frozenset[str]
) -> dict[str, dict[str, set[str]]]:
    """Collect battle years and side labels for each surface name in a group."""
    detail: dict[str, dict[str, set[str]]] = {
        name: {"years": set(), "sides": set()} for name in names_in_group
    }
    for mention in mentions:
        if mention.name not in detail:
            continue
        year = mention.context.year if mention.context is not None else None
        detail[mention.name]["years"].add("undated" if year is None else str(year))
        detail[mention.name]["sides"].add(mention.side_label or "?")
    return detail


def _print_group(label: str, group: frozenset[str], mentions: list[Mention]) -> None:
    """Print one merged group with each member's battle years and sides."""
    print(f"{label}: {len(group)} names")
    detail = _years_and_sides(mentions, group)
    for name in sorted(group):
        years = ", ".join(sorted(detail[name]["years"]))
        sides = " | ".join(sorted(detail[name]["sides"]))
        print(f"  {name!r}  years: {years}  sides: {sides}")
    print()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--commanders", type=Path, required=True, help="Path to commanders_raw.jsonl."
    )
    parser.add_argument("--add-titles", default="", help="Comma-separated titles to add.")
    parser.add_argument("--remove-titles", default="", help="Comma-separated titles to remove.")
    args = parser.parse_args(argv)
    if not args.add_titles and not args.remove_titles:
        parser.error("give --add-titles and/or --remove-titles")
    return args


def main(argv: list[str] | None = None) -> int:
    """Print the mention groups that differ between the two title sets.

    Args:
        argv: Command-line arguments, or None to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    commanders: Path = args.commanders
    battles = commanders.parent / "battles.jsonl"
    if not commanders.is_file() or not battles.is_file():
        print(f"missing input: {commanders} or {battles}", file=sys.stderr)
        return 2

    current = names.LEADING_TITLES
    try:
        modified = _modified_titles(
            current, _split_titles(args.add_titles), _split_titles(args.remove_titles)
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    mentions = load_mentions(commanders, battles)
    under_current = set(_groups_under(current, mentions))
    under_modified = set(_groups_under(modified, mentions))

    only_modified = sorted(
        (g for g in under_modified - under_current if len(g) > 1), key=lambda g: sorted(g)
    )
    only_current = sorted(
        (g for g in under_current - under_modified if len(g) > 1), key=lambda g: sorted(g)
    )

    print(
        f"mentions: {len(mentions)}  "
        f"current titles: {len(current)}  "
        f"modified titles: {len(modified)}"
    )
    print(f"added: {args.add_titles or '-'}  removed: {args.remove_titles or '-'}")
    print(f"{_CURRENT_LABEL}: {len(only_current)} group(s)")
    print(f"{_MODIFIED_LABEL}: {len(only_modified)} group(s)")
    print()
    for group in only_modified:
        _print_group(_MODIFIED_LABEL, group, mentions)
    for group in only_current:
        _print_group(_CURRENT_LABEL, group, mentions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
