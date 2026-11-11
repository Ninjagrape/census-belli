"""Merge wars and campaigns whose names differ only by case, dash or Unicode form.

Dry run by default. Pass ``--apply`` to write. Each merge runs in one transaction.
Only ``battles`` references ``wars`` and ``campaigns``, so those are the only rows
repointed before the duplicates are deleted.

Usage:
    python scripts/merge_duplicate_wars.py --db-name general_war_corpus3
    python scripts/merge_duplicate_wars.py --db-name general_war_corpus3 --apply
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine, make_url

from pipeline.extractors.wars import war_name_key

_ENV_NAME: str = "DATABASE_URL"
_REGISTRY_KEY: str = "Environment"


@dataclass(frozen=True)
class WarMerge:
    """Duplicate war ids to fold into one canonical war."""

    canonical_id: int
    canonical_name: str
    duplicate_ids: tuple[int, ...]


@dataclass(frozen=True)
class CampaignPlan:
    """Campaign changes implied by a war merge.

    ``repoint`` maps each duplicate campaign to the survivor whose battles take
    over. ``delete_ids`` are the duplicates that go. ``move_ids`` are surviving
    campaigns that sit under a duplicate war and must move to the canonical war.
    """

    repoint: tuple[tuple[int, int], ...]
    delete_ids: tuple[int, ...]
    move_ids: tuple[int, ...]


def plan_merges(wars: list[tuple[int, str]]) -> list[WarMerge]:
    """Group wars by name key and plan one merge per group of duplicates.

    Args:
        wars: ``(war_id, name)`` pairs for every war in the database.

    Returns:
        One ``WarMerge`` per key shared by two or more wars, ordered by canonical id.
        The canonical war is the lowest id in its group.
    """
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for war_id, name in wars:
        groups[war_name_key(name)].append((war_id, name))

    merges = []
    for members in groups.values():
        if len(members) < 2:
            continue
        ordered = sorted(members)
        (canonical_id, canonical_name), *rest = ordered
        merges.append(
            WarMerge(
                canonical_id=canonical_id,
                canonical_name=canonical_name,
                duplicate_ids=tuple(war_id for war_id, _ in rest),
            )
        )
    return sorted(merges, key=lambda merge: merge.canonical_id)


def plan_campaign_moves(campaigns: list[tuple[int, int, str]], merge: WarMerge) -> CampaignPlan:
    """Decide which campaigns of a merge survive, which are deleted and where battles go.

    Args:
        campaigns: ``(campaign_id, war_id, name)`` for every campaign under the merged wars.
        merge: The war merge being planned.

    Returns:
        The campaign repoints, deletions and moves for this merge.
    """
    dup_wars = set(merge.duplicate_ids)
    in_group = dup_wars | {merge.canonical_id}
    groups: dict[str, list[int]] = defaultdict(list)
    war_of: dict[int, int] = {}
    for campaign_id, war_id, name in campaigns:
        if war_id not in in_group:
            continue
        groups[war_name_key(name)].append(campaign_id)
        war_of[campaign_id] = war_id

    repoint: list[tuple[int, int]] = []
    delete_ids: list[int] = []
    move_ids: list[int] = []
    for members in groups.values():
        survivor, *duplicates = sorted(members)
        repoint.extend((dup, survivor) for dup in duplicates)
        delete_ids.extend(duplicates)
        if war_of[survivor] in dup_wars:
            move_ids.append(survivor)
    return CampaignPlan(
        repoint=tuple(repoint),
        delete_ids=tuple(sorted(delete_ids)),
        move_ids=tuple(sorted(move_ids)),
    )


def _db_url_from_registry() -> str | None:
    """Read DATABASE_URL from the user's environment in the Windows registry."""
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REGISTRY_KEY) as key:
            value, _ = winreg.QueryValueEx(key, _ENV_NAME)
    except OSError:
        return None
    return str(value)


def _resolve_url(db_name: str) -> URL:
    """Return the database URL with its database name replaced, without printing it."""
    raw = os.environ.get(_ENV_NAME) or _db_url_from_registry()
    if not raw:
        raise SystemExit(f"{_ENV_NAME} is not set in the environment or user registry")
    return make_url(raw).set(database=db_name)


def _load_wars(conn: Any) -> list[tuple[int, str]]:
    rows = conn.execute(text("SELECT war_id, name FROM wars ORDER BY war_id")).fetchall()
    return [(int(war_id), str(name)) for war_id, name in rows]


def _load_campaigns(conn: Any, war_ids: list[int]) -> list[tuple[int, int, str]]:
    if not war_ids:
        return []
    rows = conn.execute(
        text(
            "SELECT campaign_id, war_id, name FROM campaigns "
            "WHERE war_id = ANY(:war_ids) ORDER BY campaign_id"
        ),
        {"war_ids": war_ids},
    ).fetchall()
    return [(int(cid), int(wid), str(name)) for cid, wid, name in rows]


def _count(conn: Any, sql: str, params: dict[str, Any]) -> int:
    return int(conn.execute(text(sql), params).scalar_one())


def _count_campaign_battles(conn: Any, plan: CampaignPlan) -> int:
    dup_campaigns = [dup for dup, _ in plan.repoint]
    if not dup_campaigns:
        return 0
    return _count(
        conn,
        "SELECT COUNT(*) FROM battles WHERE campaign_id = ANY(:ids)",
        {"ids": dup_campaigns},
    )


def _describe(conn: Any, merge: WarMerge, plan: CampaignPlan) -> dict[str, int]:
    """Count the rows a merge would change, reading only."""
    dups = list(merge.duplicate_ids)
    return {
        "battles_war_repoint": _count(
            conn, "SELECT COUNT(*) FROM battles WHERE war_id = ANY(:dups)", {"dups": dups}
        ),
        "battles_campaign_repoint": _count_campaign_battles(conn, plan),
        "campaigns_deleted": len(plan.delete_ids),
        "campaigns_moved": len(plan.move_ids),
        "wars_deleted": len(dups),
    }


def _apply_merge(conn: Any, merge: WarMerge, plan: CampaignPlan) -> None:
    """Write one merge inside the caller's transaction, in dependency order."""
    dups = list(merge.duplicate_ids)
    for dup_campaign, survivor in plan.repoint:
        conn.execute(
            text("UPDATE battles SET campaign_id = :survivor WHERE campaign_id = :dup"),
            {"survivor": survivor, "dup": dup_campaign},
        )
    if plan.delete_ids:
        conn.execute(
            text("DELETE FROM campaigns WHERE campaign_id = ANY(:ids)"),
            {"ids": list(plan.delete_ids)},
        )
    if plan.move_ids:
        conn.execute(
            text("UPDATE campaigns SET war_id = :canon WHERE campaign_id = ANY(:ids)"),
            {"canon": merge.canonical_id, "ids": list(plan.move_ids)},
        )
    conn.execute(
        text("UPDATE battles SET war_id = :canon WHERE war_id = ANY(:dups)"),
        {"canon": merge.canonical_id, "dups": dups},
    )
    conn.execute(text("DELETE FROM wars WHERE war_id = ANY(:dups)"), {"dups": dups})


def _print_merge(merge: WarMerge, plan: CampaignPlan, counts: dict[str, int]) -> None:
    print(
        f"canonical {merge.canonical_id} {merge.canonical_name!r} <- "
        f"duplicates {list(merge.duplicate_ids)}"
    )
    print(
        f"  campaigns: repoint battles {len(plan.repoint)} duplicate(s), "
        f"delete {len(plan.delete_ids)}, move {len(plan.move_ids)}"
    )
    for label, value in counts.items():
        print(f"  {label}: {value}")


def run(db_name: str, apply: bool) -> int:
    """Plan the merges, print them, and write them when ``apply`` is set.

    Args:
        db_name: Database name to substitute into the configured URL.
        apply: Whether to write. False is a dry run.

    Returns:
        Process exit code.
    """
    engine: Engine = create_engine(_resolve_url(db_name))
    with engine.connect() as conn:
        wars = _load_wars(conn)
        merges = plan_merges(wars)
        print(f"database {db_name}: {len(wars)} wars, {len(merges)} duplicate group(s)")
        plans = []
        for merge in merges:
            campaigns = _load_campaigns(conn, [merge.canonical_id, *merge.duplicate_ids])
            plan = plan_campaign_moves(campaigns, merge)
            counts = _describe(conn, merge, plan)
            _print_merge(merge, plan, counts)
            plans.append((merge, plan))

    if not apply:
        print("dry run: nothing written, pass --apply to write")
        return 0
    if not plans:
        print("nothing to merge")
        return 0

    with engine.begin() as conn:
        for merge, plan in plans:
            _apply_merge(conn, merge, plan)
    print(f"applied {len(plans)} merge(s)")
    return 0


def main() -> int:
    """Parse arguments and run the merge."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db-name", required=True, help="database name to connect to")
    parser.add_argument("--apply", action="store_true", help="write the merges (default: dry run)")
    args = parser.parse_args()
    return run(args.db_name, args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
