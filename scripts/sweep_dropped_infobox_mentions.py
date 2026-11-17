"""Count commander mentions the resolve stage dropped, by infobox position.

Resolve persists every mention it did not turn into a ``battle_commanders``
row in ``missing_data_log``: ``commander_non_person`` for names the non-person
filter refused and ``commander_general_id`` for the rest (unresolved or
unplaced). A dropped first-listed commander (``infobox_order`` 0) is the worst
case, since "sole listed commander" silently becomes "sole resolved
commander". The database does not keep ``infobox_order``, the link titles or
the refusal reason, so they are joined back from ``commanders_raw.jsonl`` and
``resolution_log.jsonl`` in the processed directory.

Read-only: SELECT statements and file reads only. Nothing is written and no
stage is run.

Usage::

    python -m scripts.sweep_dropped_infobox_mentions --db general_war_corpus3 \\
        --processed data/corpus3/processed [--limit 60]

``DATABASE_URL`` is taken from the environment (on Windows, the user
environment in the registry as a fallback); ``--db`` replaces only the
database name. The URL is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import create_engine, text

import pipeline.extractors  # noqa: F401  (loads the packages in an order that avoids a circular import)
from pipeline.resolvers.names import fold, non_person_reason
from pipeline.resolvers.store import NON_PERSON_FIELD, UNRESOLVED_FIELD

logger = structlog.get_logger()

DEFAULT_LIMIT = 60
NOTE_SEPARATOR = ": "
# Leading titles the name filter pipeline learned to strip with this change.
_NEWLY_STRIPPED_TITLES = ("marquess ", "marquis ")

_DROPS = text(
    """
    SELECT m.field_name, m.notes, b.name AS battle_name, b.source_slug, s.side_label
    FROM missing_data_log m
    JOIN battles b ON b.battle_id = m.battle_id
    LEFT JOIN battle_sides s ON s.side_id = m.side_id
    WHERE m.field_name IN (:non_person, :unresolved) AND m.was_imputed = FALSE
    """
)


def database_url(db_name: str) -> str:
    """Build the connection URL for ``db_name`` from ``DATABASE_URL``.

    Args:
        db_name: Database to connect to instead of the one in the URL.

    Returns:
        The URL with only its database name replaced.

    Raises:
        SystemExit: When ``DATABASE_URL`` is set nowhere.
    """
    url = os.environ.get("DATABASE_URL")
    if not url and sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            url = str(winreg.QueryValueEx(key, "DATABASE_URL")[0])
    if not url:
        raise SystemExit("DATABASE_URL is not set")
    head, _, tail = url.rpartition("/")
    query = f"?{tail.split('?', 1)[1]}" if "?" in tail else ""
    return f"{head}/{db_name}{query}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file, skipping blank lines.

    Args:
        path: The file; a missing file reads as empty.

    Returns:
        One dict per line.
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_raw(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index commander rows by (battle name, side label, folded name).

    Args:
        rows: Rows of ``commanders_raw.jsonl``.

    Returns:
        The first row per key.
    """
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("battle_name", "")), str(row.get("side_label", "")), fold(row["name"]))
        index.setdefault(key, row)
    return index


def index_reasons(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Map every surface form in the resolution log to its (method, reasoning).

    Args:
        rows: Rows of ``resolution_log.jsonl``.

    Returns:
        The refusal method and reasoning by folded surface form. A name split
        into several groups keeps its last non-linked entry.
    """
    reasons: dict[str, tuple[str, str]] = {}
    for row in rows:
        if row.get("status") == "linked":
            continue
        for form in row.get("surface_forms") or [row.get("display_name", "")]:
            reasons[fold(str(form))] = (str(row.get("method", "")), str(row.get("reasoning", "")))
    return reasons


def build_rows(
    drops: list[dict[str, Any]],
    raw: dict[tuple[str, str, str], dict[str, Any]],
    reasons: dict[str, tuple[str, str]],
) -> list[dict[str, Any]]:
    """Join each stored drop to its extract row and resolve reason.

    Args:
        drops: Rows of the ``missing_data_log`` query.
        raw: From :func:`index_raw`.
        reasons: From :func:`index_reasons`.

    Returns:
        One dict per drop with ``infobox_order``, ``method``, ``reason``,
        ``has_link`` and the re-applied name filter verdict.
    """
    rows: list[dict[str, Any]] = []
    for drop in drops:
        name = str(drop["notes"]).split(NOTE_SEPARATOR, 1)[-1]
        side = drop["side_label"] or ""
        source = raw.get((drop["battle_name"], side, fold(name)))
        method, reasoning = reasons.get(fold(name), ("", ""))
        if drop["field_name"] == NON_PERSON_FIELD and not method:
            method = "non_person"
        rows.append(
            {
                "battle": drop["battle_name"],
                "side": side,
                "name": name,
                "field": drop["field_name"],
                "infobox_order": None if source is None else source.get("infobox_order"),
                "has_link": bool(source and source.get("link_titles")),
                "method": method or "unknown",
                "reason": reasoning,
                "name_filter_now": non_person_reason(name),
                "gains_title_key": fold(name).startswith(_NEWLY_STRIPPED_TITLES),
            }
        )
    return rows


def _first_words(reason: str) -> str:
    """Shorten a reasoning string to its kind, for grouping."""
    if "non-human Wikidata item" in reason:
        return "non-human Wikidata item"
    if "lifespan guard" in reason:
        return "lifespan guard"
    return reason.split(";", 1)[0][:60] or "(none logged)"


def report(rows: list[dict[str, Any]], limit: int) -> None:
    """Print the counts tables and the ``infobox_order`` 0 drops.

    Args:
        rows: From :func:`build_rows`.
        limit: Most infobox_order 0 rows to list.
    """
    by_order = Counter(str(r["infobox_order"]) for r in rows)
    print(f"drops total: {len(rows)}")
    print("\nby infobox_order (None = no matching commanders_raw row)")
    for order, n in sorted(by_order.items(), key=lambda kv: (kv[0] == "None", kv[0])):
        print(f"  {order:>5}  {n}")
    print("\nby drop method and reason")
    for (method, why), n in sorted(
        Counter((r["method"], _first_words(r["reason"])) for r in rows).items(),
        key=lambda kv: -kv[1],
    ):
        print(f"  {n:>4}  {method:<16} {why}")
    print("\nby field")
    for field, n in Counter(r["field"] for r in rows).most_common():
        print(f"  {n:>4}  {field}")
    non_person = [r for r in rows if r["field"] == NON_PERSON_FIELD]
    print(
        f"\nnon_person drops carrying a link title in extract: "
        f"{sum(r['has_link'] for r in non_person)} of {len(non_person)}"
    )
    print(
        "non_person drops the name filter still refuses: "
        f"{sum(r['name_filter_now'] is not None for r in non_person)}; "
        "title mentions that gain a territorial key (marquess/marquis): "
        f"{sum(r['gains_title_key'] for r in non_person)}"
    )
    first = sorted(
        (r for r in rows if r["infobox_order"] == 0), key=lambda r: (r["battle"], r["side"])
    )
    print(f"\ninfobox_order 0 drops: {len(first)} (showing {min(limit, len(first))})")
    for r in first[:limit]:
        print(
            f"  {r['battle']} | {r['side']} | {r['name']} | {r['method']} | "
            f"{_first_words(r['reason'])}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the sweep.

    Args:
        argv: Command-line arguments, for tests.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--db", default="general_war_corpus3")
    parser.add_argument("--processed", type=Path, default=Path("data/corpus3/processed"))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args(argv)

    engine = create_engine(database_url(args.db))
    with engine.connect() as conn:
        drops = [
            dict(r._mapping)
            for r in conn.execute(
                _DROPS, {"non_person": NON_PERSON_FIELD, "unresolved": UNRESOLVED_FIELD}
            )
        ]
    raw = index_raw(read_jsonl(args.processed / "commanders_raw.jsonl"))
    reasons = index_reasons(read_jsonl(args.processed / "resolution_log.jsonl"))
    report(build_rows(drops, raw, reasons), args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
