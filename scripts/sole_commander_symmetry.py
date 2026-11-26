"""Outcome-symmetry check for the sole-commander question (handover-log 44, A3).

If the answer "superior_not_directing" is likelier on defeats than on wins, the
superior cut sheds losses and keeps wins and biases the ranking. This reports
the rate of that verdict on winning and losing routed sides per era, and exits
1 when any era with enough sides, or the whole set, has a gap above the limit.

Usage:
    python scripts/sole_commander_symmetry.py --db-name general_war_corpus3
    python scripts/sole_commander_symmetry.py --gold tests/fixtures/gold/sole_commander \\
        --responses data/corpus3/llm_responses/<dir> --request-map map.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url

from pipeline.classifiers.load import _side_outcome_label
from pipeline.classifiers.missingness_llm import era_label
from pipeline.classifiers.sole_commander import guarded_verdict

GAP_LIMIT_POINTS: Final[float] = 10.0
MIN_ERA_SIDES: Final[int] = 20
OVERALL: Final[str] = "overall"
_SUPERIOR: Final[str] = "superior_not_directing"
_CLASSIFY_SPEC: Final[Path] = Path(__file__).resolve().parents[1] / "agents" / "classify.yaml"
_ENV_NAME: Final[str] = "DATABASE_URL"
_DEFAULT_DB: Final[str] = "general_war_corpus3"

_HAS_COLUMN_SQL = text(
    "SELECT 1 FROM information_schema.columns "
    "WHERE table_name = 'battle_commanders' AND column_name = 'sole_commander_verdict'"
)
_DB_VERDICT_SQL = text(
    """
    SELECT b.year_astronomical, bs.outcome::text, bc.sole_commander_verdict
    FROM battle_commanders bc
    JOIN battle_sides bs ON bs.side_id = bc.side_id
    JOIN battles b ON b.battle_id = bc.battle_id
    WHERE bc.sole_commander_verdict IS NOT NULL
    """
)


@dataclass(frozen=True)
class RoutedSide:
    """One routed sole-commander side: its era, outcome label and verdict."""

    era: str
    result: str | None  # 'winner', 'loser' or None (excluded)
    superior: bool


@dataclass(frozen=True)
class EraGap:
    """Superior-verdict rates on wins and losses for one era (or overall)."""

    era: str
    n_sides: int
    n_wins: int
    n_losses: int
    win_rate: float | None
    loss_rate: float | None
    gap_points: float | None

    @property
    def breaches(self) -> bool:
        """Whether the gap exceeds the limit and the group is big enough to count."""
        enough = self.era == OVERALL or self.n_sides >= MIN_ERA_SIDES
        return enough and self.gap_points is not None and abs(self.gap_points) > GAP_LIMIT_POINTS


def _rate(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _gap(era: str, sides: Sequence[RoutedSide]) -> EraGap:
    wins = [s.superior for s in sides if s.result == "winner"]
    losses = [s.superior for s in sides if s.result == "loser"]
    win_rate, loss_rate = _rate(wins), _rate(losses)
    gap = None if win_rate is None or loss_rate is None else (loss_rate - win_rate) * 100.0
    return EraGap(era, len(sides), len(wins), len(losses), win_rate, loss_rate, gap)


def compute_gaps(sides: Iterable[RoutedSide]) -> list[EraGap]:
    """Per-era and overall gaps, eras first (sorted), overall last.

    Args:
        sides: Routed sides.

    Returns:
        One :class:`EraGap` per era seen plus the overall row. The gap is the
        loss rate minus the win rate of ``superior_not_directing``, in points.
    """
    all_sides = list(sides)
    by_era: dict[str, list[RoutedSide]] = defaultdict(list)
    for side in all_sides:
        by_era[side.era].append(side)
    return [*(_gap(era, by_era[era]) for era in sorted(by_era)), _gap(OVERALL, all_sides)]


def breaches(gaps: Iterable[EraGap]) -> list[EraGap]:
    """The gaps that fail the check."""
    return [g for g in gaps if g.breaches]


def _fmt(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def format_report(gaps: Sequence[EraGap]) -> str:
    """Render the table plus the list of breaches."""
    head = f"{'era':<28}{'sides':>6}{'wins':>6}{'losses':>7}{'win%':>8}{'loss%':>8}{'gap pts':>9}"
    lines = [head]
    for g in gaps:
        gap = "n/a" if g.gap_points is None else f"{g.gap_points:+.1f}"
        lines.append(
            f"{g.era:<28}{g.n_sides:>6}{g.n_wins:>6}{g.n_losses:>7}"
            f"{_fmt(g.win_rate):>8}{_fmt(g.loss_rate):>8}{gap:>9}"
        )
    bad = breaches(gaps)
    if bad:
        names = ", ".join(f"{g.era} ({g.gap_points:+.1f})" for g in bad)
        lines.append(f"FAIL: |gap| > {GAP_LIMIT_POINTS:g} points in: {names}")
    else:
        lines.append(f"OK: no era with >= {MIN_ERA_SIDES} sides, nor overall, exceeds the limit")
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _min_confidence() -> float:
    spec = yaml.safe_load(_CLASSIFY_SPEC.read_text(encoding="utf-8"))
    return float(spec["params"]["sole_commander_min_confidence"])


def load_gold_sides(
    gold_dir: Path, responses_dir: Path, request_map: Path, min_confidence: float
) -> list[RoutedSide]:
    """Build routed sides from gold candidates, outcomes and recorded responses.

    Args:
        gold_dir: Holds ``candidates.jsonl`` and ``outcomes.jsonl``.
        responses_dir: ``*.jsonl`` response files (``request_hash`` and ``data``).
        request_map: JSON ``{"requests": {hash: {"case_id": ...}}}``.
        min_confidence: The production precision-guard threshold.

    Returns:
        One side per case that has a usable answer.
    """
    cases = {r["case_id"]: r for r in _read_jsonl(gold_dir / "candidates.jsonl")}
    outcomes = {r["case_id"]: r.get("outcome") for r in _read_jsonl(gold_dir / "outcomes.jsonl")}
    requests: Mapping[str, Mapping[str, Any]] = json.loads(request_map.read_text(encoding="utf-8"))[
        "requests"
    ]
    sides: list[RoutedSide] = []
    for path in sorted(responses_dir.glob("*.jsonl")):
        for row in _read_jsonl(path):
            meta = requests.get(row.get("request_hash", ""))
            if meta is None or meta["case_id"] not in cases:
                continue
            verdict, _ = guarded_verdict(row.get("data"), min_confidence=min_confidence)
            if verdict is None:
                continue
            case_id = meta["case_id"]
            sides.append(
                RoutedSide(
                    era_label(cases[case_id].get("year")),
                    _side_outcome_label(outcomes.get(case_id)),
                    verdict == _SUPERIOR,
                )
            )
    return sides


def _db_url(db_name: str) -> URL:
    raw = os.environ.get(_ENV_NAME)
    if not raw:
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                raw = str(winreg.QueryValueEx(key, _ENV_NAME)[0])
        except (ImportError, OSError):
            raw = None
    if not raw:
        raise SystemExit(f"{_ENV_NAME} is not set in the environment or user registry")
    return make_url(raw).set(database=db_name)


def load_db_sides(db_name: str) -> list[RoutedSide] | None:
    """Read routed sides from the database (read-only).

    Args:
        db_name: Database name substituted into ``DATABASE_URL``.

    Returns:
        The sides, or None when the verdict column does not exist yet.
    """
    engine = create_engine(_db_url(db_name))
    try:
        with engine.connect() as conn:
            if conn.execute(_HAS_COLUMN_SQL).first() is None:
                return None
            rows = conn.execute(_DB_VERDICT_SQL).fetchall()
    finally:
        engine.dispose()
    return [
        RoutedSide(era_label(year), _side_outcome_label(outcome), verdict == _SUPERIOR)
        for year, outcome, verdict in rows
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check; exit code 1 when a gap breaches the limit."""
    parser = argparse.ArgumentParser(description="Sole-commander outcome-symmetry check.")
    parser.add_argument("--gold", type=Path, help="gold directory (selects gold mode)")
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--request-map", type=Path)
    parser.add_argument("--db", action="store_true", help="read the database (the default)")
    parser.add_argument("--db-name", default=_DEFAULT_DB)
    args = parser.parse_args(argv)

    if args.gold is not None:
        if args.responses is None or args.request_map is None:
            parser.error("--gold needs --responses and --request-map")
        sides: list[RoutedSide] | None = load_gold_sides(
            args.gold, args.responses, args.request_map, _min_confidence()
        )
    else:
        sides = load_db_sides(args.db_name)
        if sides is None:
            print("sole_commander_verdict column does not exist yet (migration not applied)")
            return 0
    if not sides:
        print("no routed sides")
        return 0
    gaps = compute_gaps(sides)
    print(format_report(gaps))
    return 1 if breaches(gaps) else 0


if __name__ == "__main__":
    sys.exit(main())
