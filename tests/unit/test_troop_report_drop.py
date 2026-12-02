"""The ``troop_report_drop`` override kind: validation and how extract applies it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline.extractors import BattleExtraction, BattleFacts, MissingField, SideExtraction
from pipeline.extractors.override_apply import apply_extract_overrides
from pipeline.extractors.records import Provenance, TroopReport
from pipeline.overrides import (
    KINDS_BY_STAGE,
    OverrideError,
    OverrideReport,
    load_overrides,
    target_key,
)

SOURCE = "Wikipedia, 'Battle of Caesarea' (654) infobox strength; no citation for the figure"
PROVENANCE = Provenance(source_type="wikipedia_infobox", extraction_method="infobox_parser")


def _entry(n: int, report: str, side: str = "Byzantine Empire", **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"ov-{n:04d}",
        "kind": "troop_report_drop",
        "target": {"battle": "caesarea", "side": side, "report": report},
        "source": SOURCE,
        "note": "Unsourced ceiling.",
        "reviewed": {"by": "lee", "on": "2026-11-29"},
    }
    entry.update(extra)
    return entry


def _write(tmp_path: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / "overrides.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "entries": list(entries)}), encoding="utf-8")
    return path


def _row(
    value: float,
    context: str,
    *,
    branch: str = "total",
    upper: bool = False,
    section: str = "infobox:strength1",
) -> TroopReport:
    return TroopReport(
        side_label="Byzantine Empire",
        reported_value=value,
        provenance=PROVENANCE,
        branch=branch,
        is_upper_bound=upper,
        extracted_context=context,
        page_or_section=section,
    )


def _battle(*rows: TroopReport, other_side_rows: tuple[TroopReport, ...] = ()) -> BattleExtraction:
    return BattleExtraction(
        slug="caesarea",
        name="Battle of Caesarea",
        facts=BattleFacts(name="Battle of Caesarea"),
        sides=[
            SideExtraction(label="Byzantine Empire", troop_reports=list(rows)),
            SideExtraction(label="Umayyad Caliphate", troop_reports=list(other_side_rows)),
        ],
    )


def _apply(tmp_path: Path, battle: BattleExtraction, *entries: dict[str, Any]) -> dict[str, Any]:
    overrides = load_overrides(_write(tmp_path, *entries))
    report = OverrideReport("extract", overrides)
    apply_extract_overrides([battle], overrides.for_stage("extract"), report)
    report.write(tmp_path)
    return json.loads((tmp_path / "overrides_extract.json").read_text(encoding="utf-8"))


# Validation -----------------------------------------------------------------------


def test_kind_is_an_extract_kind() -> None:
    assert "troop_report_drop" in KINDS_BY_STAGE["extract"]


def test_a_value_free_entry_validates(tmp_path: Path) -> None:
    overrides = load_overrides(_write(tmp_path, _entry(1, "Fewer than 100,000")), required=True)
    (entry,) = overrides.of_kind("troop_report_drop")
    assert entry.stage == "extract"
    assert entry.value is None and entry.scope is None
    assert dict(entry.target) == {
        "battle": "caesarea",
        "side": "Byzantine Empire",
        "report": "Fewer than 100,000",
    }


@pytest.mark.parametrize("extra", [{"value": {"point": 5}}, {"scope": "engaged"}])
def test_value_and_scope_are_rejected(tmp_path: Path, extra: dict[str, Any]) -> None:
    with pytest.raises(OverrideError, match="ov-0001"):
        load_overrides(_write(tmp_path, _entry(1, "Fewer than 100,000", **extra)))


def test_a_target_without_report_is_rejected(tmp_path: Path) -> None:
    bad = _entry(1, "x")
    del bad["target"]["report"]
    with pytest.raises(OverrideError, match="target keys"):
        load_overrides(_write(tmp_path, bad))


def test_two_drops_on_one_side_have_distinct_target_keys(tmp_path: Path) -> None:
    overrides = load_overrides(
        _write(tmp_path, _entry(1, "Fewer than 100,000"), _entry(2, "More than 36,000"))
    )
    keys = {target_key(e) for e in overrides.of_kind("troop_report_drop")}
    assert len(keys) == 2


def test_the_same_drop_twice_is_a_duplicate_target(tmp_path: Path) -> None:
    with pytest.raises(OverrideError):
        load_overrides(
            _write(tmp_path, _entry(1, "Fewer than 100,000"), _entry(2, "fewer than 100,000"))
        )


# Applying -------------------------------------------------------------------------


def test_it_removes_exactly_one_row_and_leaves_the_rest(tmp_path: Path) -> None:
    keep = _row(30_000.0, "30,000 men")
    battle = _battle(keep, _row(100_000.0, "Fewer than 100,000", upper=True))
    payload = _apply(tmp_path, battle, _entry(1, "FEWER than 100,000"))
    assert [r.reported_value for r in battle.sides[0].troop_reports] == [30_000.0]
    assert any("ov-0001 dropped troop report" in n for n in battle.notes)
    assert "ov-0001" in json.dumps(payload)
    assert not battle.missing


def test_zero_matches_is_unmatched(tmp_path: Path) -> None:
    battle = _battle(_row(30_000.0, "30,000 men"))
    payload = _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert len(battle.sides[0].troop_reports) == 1
    assert "matched 0 troop rows" in json.dumps(payload)


def test_two_matches_is_unmatched_and_removes_nothing(tmp_path: Path) -> None:
    battle = _battle(
        _row(100_000.0, "Fewer than 100,000", upper=True),
        _row(100_000.0, "Fewer than 100,000", upper=True, section="infobox:strength2"),
    )
    payload = _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert len(battle.sides[0].troop_reports) == 2
    assert "matched 2 troop rows" in json.dumps(payload)


def test_lycus_cavalry_branch_row_can_be_dropped(tmp_path: Path) -> None:
    battle = _battle(_row(14_000.0, "Up to 14,000 cavalry", branch="cavalry", upper=True))
    _apply(tmp_path, battle, _entry(1, "Up to 14,000 cavalry"))
    assert battle.sides[0].troop_reports == []


def test_a_component_of_a_derived_total_cannot_be_dropped(tmp_path: Path) -> None:
    components = [
        _row(20_000.0, "20,000 infantry", branch="infantry"),
        _row(3_000.0, "3,000 cavalry", branch="cavalry"),
        _row(
            23_000.0,
            "derived: closed sum of 2 whole-side figures: 20,000 infantry; 3,000 cavalry",
            section="infobox:derived_total",
        ),
    ]
    battle = _battle(*components)
    payload = _apply(tmp_path, battle, _entry(1, "20,000 infantry"))
    assert len(battle.sides[0].troop_reports) == 3
    assert "component of the side's derived total" in json.dumps(payload)


def test_a_derived_row_itself_is_never_matched(tmp_path: Path) -> None:
    derived_context = "derived: closed sum of 2 whole-side figures: 20,000 infantry; 3,000 cavalry"
    battle = _battle(
        _row(20_000.0, "20,000 infantry", branch="infantry"),
        _row(23_000.0, derived_context, section="infobox:derived_total"),
    )
    payload = _apply(tmp_path, battle, _entry(1, derived_context))
    assert "matched 0 troop rows" in json.dumps(payload)


def test_a_drop_on_another_side_does_not_touch_this_one(tmp_path: Path) -> None:
    battle = _battle(
        _row(30_000.0, "30,000 men"),
        other_side_rows=(_row(100_000.0, "Fewer than 100,000", upper=True),),
    )
    payload = _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert "matched 0 troop rows" in json.dumps(payload)
    assert len(battle.sides[1].troop_reports) == 1


def test_the_troop_gap_returns_when_the_side_has_no_rows_left(tmp_path: Path) -> None:
    battle = _battle(_row(100_000.0, "Fewer than 100,000", upper=True))
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert battle.sides[0].troop_reports == []
    assert MissingField(field_name="troop_total", side_label="Byzantine Empire") in battle.missing


def test_the_gap_returns_when_only_an_equipment_row_is_left(tmp_path: Path) -> None:
    battle = _battle(
        _row(100_000.0, "Fewer than 100,000", upper=True),
        _row(40.0, "40 guns", branch="artillery"),
    )
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert len(battle.sides[0].troop_reports) == 1
    assert MissingField(field_name="troop_total", side_label="Byzantine Empire") in battle.missing


def test_the_gap_returns_when_only_a_tiny_row_is_left(tmp_path: Path) -> None:
    battle = _battle(
        _row(100_000.0, "Fewer than 100,000", upper=True), _row(30.0, "30 men", branch="infantry")
    )
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert MissingField(field_name="troop_total", side_label="Byzantine Empire") in battle.missing


def test_the_gap_stays_cleared_when_a_total_or_a_lone_arm_is_left(tmp_path: Path) -> None:
    for kept in (_row(30_000.0, "30,000 men"), _row(9_000.0, "9,000 cavalry", branch="cavalry")):
        battle = _battle(_row(100_000.0, "Fewer than 100,000", upper=True), kept)
        _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
        assert not battle.missing, kept.extracted_context


def test_the_gap_returns_when_an_arm_is_left_beside_an_other_row(tmp_path: Path) -> None:
    # Reconcile does not promote an arm that shares a side with an ``other`` row.
    battle = _battle(
        _row(100_000.0, "Fewer than 100,000", upper=True),
        _row(9_000.0, "9,000 cavalry", branch="cavalry"),
        _row(5_000.0, "5,000 allies", branch="other"),
    )
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert MissingField(field_name="troop_total", side_label="Byzantine Empire") in battle.missing


def test_the_gap_is_not_duplicated(tmp_path: Path) -> None:
    battle = _battle(_row(100_000.0, "Fewer than 100,000", upper=True))
    battle.missing.append(MissingField(field_name="troop_total", side_label="byzantine empire"))
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"))
    assert len([m for m in battle.missing if m.field_name == "troop_total"]) == 1


def test_two_drops_on_one_side_both_apply(tmp_path: Path) -> None:
    battle = _battle(
        _row(100_000.0, "Fewer than 100,000", upper=True),
        _row(36_000.0, "More than 36,000"),
        _row(30_000.0, "30,000 men"),
    )
    _apply(tmp_path, battle, _entry(1, "Fewer than 100,000"), _entry(2, "More than 36,000"))
    assert [r.reported_value for r in battle.sides[0].troop_reports] == [30_000.0]


def test_a_drop_is_applied_before_a_troop_strength_override(tmp_path: Path) -> None:
    strength = {
        "id": "ov-0002",
        "kind": "troop_strength",
        "target": {"battle": "caesarea", "side": "Byzantine Empire"},
        "value": {"point": 50_000},
        "scope": "engaged",
        "source": "Treadgold, Byzantium and Its Army",
        "note": "",
        "reviewed": {"by": "lee", "on": "2026-11-29"},
    }
    battle = _battle(_row(100_000.0, "Fewer than 100,000", upper=True))
    # The strength entry comes first in the file, yet the drop must not see its row.
    _apply(tmp_path, battle, strength, _entry(1, "Fewer than 100,000"))
    rows = battle.sides[0].troop_reports
    assert [r.reported_value for r in rows] == [50_000.0]
    assert not battle.missing
