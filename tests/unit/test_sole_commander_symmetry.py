"""The sole-commander outcome-symmetry check: gap logic and exit code."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.sole_commander_symmetry import (
    OVERALL,
    RoutedSide,
    breaches,
    compute_gaps,
    main,
)


def _sides(era: str, result: str, n: int, n_superior: int) -> list[RoutedSide]:
    return [RoutedSide(era, result, i < n_superior) for i in range(n)]


def test_gap_is_loss_rate_minus_win_rate_in_points() -> None:
    sides = _sides("e", "winner", 10, 1) + _sides("e", "loser", 10, 4)
    sides.append(RoutedSide("e", None, True))
    gaps = {g.era: g for g in compute_gaps(sides)}
    assert gaps["e"].n_sides == 21
    assert (gaps["e"].n_wins, gaps["e"].n_losses) == (10, 10)
    assert gaps["e"].gap_points == pytest.approx(30.0)
    assert OVERALL in gaps


def test_small_era_breach_is_ignored_but_overall_still_counts() -> None:
    sides = _sides("small", "winner", 3, 0) + _sides("small", "loser", 3, 3)
    assert [g.era for g in breaches(compute_gaps(sides))] == [OVERALL]


def test_era_with_enough_sides_breaches_and_symmetric_passes() -> None:
    big = _sides("big", "winner", 10, 5) + _sides("big", "loser", 10, 5)
    assert breaches(compute_gaps(big)) == []
    skew = _sides("big", "winner", 10, 0) + _sides("big", "loser", 10, 2)
    assert {g.era for g in breaches(compute_gaps(skew))} == {"big", OVERALL}


def test_missing_wins_or_losses_gives_no_gap() -> None:
    gaps = compute_gaps(_sides("e", "winner", 5, 5))
    assert all(g.gap_points is None for g in gaps)
    assert breaches(gaps) == []


def _write_gold(root: Path, superior_on_losses: bool) -> list[str]:
    gold, resp = root / "gold", root / "resp"
    gold.mkdir(parents=True)
    resp.mkdir()
    cases, outcomes, requests, answers = [], [], {}, []
    for i in range(4):
        cid = f"c{i}"
        win = i < 2
        cases.append({"case_id": cid, "year": 1800})
        outcomes.append({"case_id": cid, "outcome": "victory" if win else "defeat"})
        requests[f"h{i}"] = {"case_id": cid}
        role = "superior_not_directing" if (not win and superior_on_losses) else "directed"
        answers.append(
            {
                "request_hash": f"h{i}",
                "data": {"tactical_role": role, "evidence": "quote", "confidence": 0.9},
            }
        )
    (gold / "candidates.jsonl").write_text("\n".join(map(json.dumps, cases)), encoding="utf-8")
    (gold / "outcomes.jsonl").write_text("\n".join(map(json.dumps, outcomes)), encoding="utf-8")
    (resp / "r.jsonl").write_text("\n".join(map(json.dumps, answers)), encoding="utf-8")
    map_path = root / "map.json"
    map_path.write_text(json.dumps({"requests": requests}), encoding="utf-8")
    return ["--gold", str(gold), "--responses", str(resp), "--request-map", str(map_path)]


def test_gold_mode_exits_one_on_an_asymmetric_overall_gap(tmp_path: Path) -> None:
    assert main(_write_gold(tmp_path, True)) == 1


def test_gold_mode_exits_zero_when_symmetric(tmp_path: Path) -> None:
    assert main(_write_gold(tmp_path, False)) == 0
