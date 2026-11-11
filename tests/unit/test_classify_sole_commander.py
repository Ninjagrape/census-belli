"""The sole-commander question (handover-log 44): request, answer mapping, validator, override."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import yaml

from pipeline.classifiers.overrides import ManualSide, match_attribution
from pipeline.classifiers.records import ClassifyCounts, CommanderRow, RoleDecision, SideGroup
from pipeline.classifiers.requests import build_sole_commander_request
from pipeline.classifiers.roles import classify_side_roles, validate_side
from pipeline.classifiers.sole_commander import (
    SOLE_COMMANDER_RESPONSE_SCHEMA,
    apply_sole_commander_answer,
)
from pipeline.llm.base import request_hash
from pipeline.overrides import OverrideEntry, OverrideError, load_overrides
from pipeline.stages import classify as classify_stage

ROOT = Path(__file__).resolve().parents[2]
SPEC: dict[str, Any] = yaml.safe_load((ROOT / "agents" / "classify.yaml").read_text("utf-8"))


def _commander(bc_id: int = 1, name: str = "Gen. Adam Pell") -> CommanderRow:
    return CommanderRow(bc_id=bc_id, battle_id=1, side_id=1, general_id=bc_id * 10, name=name)


def _side(*commanders: CommanderRow) -> SideGroup:
    return SideGroup(
        battle_id=1,
        side_id=1,
        side_label="Union",
        battle_name="Skirmish at Harlow's Mill",
        year_astronomical=1863,
        commanders=commanders or (_commander(),),
    )


def _rule_single() -> list[RoleDecision]:
    return classify_side_roles(_side())


def _answer(role: str, *, evidence: str = "Dunn's brigade attacked", conf: float = 0.85) -> dict:
    return {
        "tactical_role": role,
        "field_commander_named_in_text": "Ezra Dunn" if role == "superior_not_directing" else None,
        "evidence": evidence,
        "confidence": conf,
    }


# ─── request ─────────────────────────────────────────────────────────────────


def test_request_uses_sole_commander_prompt_and_schema() -> None:
    request = build_sole_commander_request(_side(), "Pell ordered Dunn forward.", SPEC)

    assert request.system == SPEC["sole_commander_prompt"]["system"]
    assert "Gen. Adam Pell" in request.user
    assert "Pell ordered Dunn forward." in request.user
    assert request.json_schema is SOLE_COMMANDER_RESPONSE_SCHEMA
    assert request.schema_name == "sole_commander"
    assert request.max_tokens == SPEC["params"]["sole_commander_max_tokens"]


def test_request_schema_enumerates_the_three_verdicts() -> None:
    props = SOLE_COMMANDER_RESPONSE_SCHEMA["properties"]
    assert props["tactical_role"]["enum"] == ["directed", "superior_not_directing", "unclear"]
    assert props["field_commander_named_in_text"]["type"] == ["string", "null"]


def test_request_hash_is_stable_and_excerpt_sensitive() -> None:
    first = build_sole_commander_request(_side(), "text", SPEC)
    again = build_sole_commander_request(_side(), "text", SPEC)
    other = build_sole_commander_request(_side(), "different", SPEC)
    key = ("anthropic", "claude-sonnet-5-5")
    assert request_hash(first, *key) == request_hash(again, *key)
    assert request_hash(first, *key) != request_hash(other, *key)


def test_request_rejects_multi_commander_side() -> None:
    with pytest.raises(ValueError, match="one-commander"):
        build_sole_commander_request(_side(_commander(1, "A B"), _commander(2, "C D")), "", SPEC)


def test_request_requires_prompt_in_spec() -> None:
    with pytest.raises(ValueError, match="sole_commander_prompt"):
        build_sole_commander_request(_side(), "", {})


def test_spec_params_carry_the_new_keys() -> None:
    assert SPEC["params"]["superior_weight"] == 0.25
    assert SPEC["params"]["sole_commander_min_confidence"] == 0.6


# ─── answer mapping ──────────────────────────────────────────────────────────


def test_directed_keeps_rule_single() -> None:
    out = apply_sole_commander_answer(_rule_single(), _answer("directed"))
    (d,) = out.decisions
    assert (d.command_role, d.hierarchy_rank, d.attribution_weight) == ("field_commander", 0, 1.0)
    assert d.attribution_method == "rule_single"
    assert d.sole_commander_verdict == "directed"
    assert out.answered and not out.downgraded


def test_unclear_keeps_rule_single_method() -> None:
    (d,) = apply_sole_commander_answer(_rule_single(), _answer("unclear")).decisions
    assert d.attribution_method == "rule_single"
    assert d.attribution_weight == 1.0
    assert d.sole_commander_verdict == "unclear"


def test_superior_becomes_partial_theatre_commander() -> None:
    out = apply_sole_commander_answer(_rule_single(), _answer("superior_not_directing"))
    (d,) = out.decisions
    assert d.command_role == "theatre_commander"
    assert d.hierarchy_rank == 0
    assert d.attribution_weight == 0.25
    assert d.attribution_method == "superior_partial"
    assert d.sole_commander_verdict == "superior_not_directing"
    assert "Ezra Dunn" in d.reason
    assert validate_side(out.decisions) is None


def test_superior_weight_is_a_parameter() -> None:
    out = apply_sole_commander_answer(
        _rule_single(), _answer("superior_not_directing"), superior_weight=0.4
    )
    assert out.decisions[0].attribution_weight == 0.4


def test_no_answer_leaves_rule_single_without_verdict() -> None:
    out = apply_sole_commander_answer(_rule_single(), None)
    assert not out.answered
    assert out.decisions[0].attribution_method == "rule_single"
    assert out.decisions[0].sole_commander_verdict is None


@pytest.mark.parametrize(
    "data",
    [{"tactical_role": "maybe", "evidence": "", "confidence": 0.9}, {"evidence": "x"}, {}],
)
def test_bad_enum_or_missing_role_is_unanswered(data: dict[str, Any]) -> None:
    out = apply_sole_commander_answer(_rule_single(), data)
    assert not out.answered
    assert out.decisions[0].sole_commander_verdict is None
    assert out.decisions[0].attribution_weight == 1.0


def test_non_mapping_answer_is_unanswered() -> None:
    out = apply_sole_commander_answer(_rule_single(), ["directed"])  # type: ignore[arg-type]
    assert not out.answered


def test_guard_downgrades_empty_evidence() -> None:
    out = apply_sole_commander_answer(
        _rule_single(), _answer("superior_not_directing", evidence="  ")
    )
    (d,) = out.decisions
    assert out.downgraded and out.answered
    assert d.sole_commander_verdict == "unclear"
    assert d.attribution_method == "rule_single" and d.attribution_weight == 1.0


def test_guard_downgrades_low_confidence_and_bad_confidence() -> None:
    low = apply_sole_commander_answer(_rule_single(), _answer("superior_not_directing", conf=0.59))
    assert low.downgraded
    bad = _answer("superior_not_directing")
    bad["confidence"] = "high"
    assert apply_sole_commander_answer(_rule_single(), bad).downgraded
    at_threshold = apply_sole_commander_answer(
        _rule_single(), _answer("superior_not_directing", conf=0.6)
    )
    assert not at_threshold.downgraded
    assert at_threshold.decisions[0].attribution_method == "superior_partial"


def test_guard_does_not_touch_directed_low_confidence() -> None:
    out = apply_sole_commander_answer(_rule_single(), _answer("directed", conf=0.1))
    assert not out.downgraded
    assert out.decisions[0].sole_commander_verdict == "directed"


def test_invalid_weight_and_decision_count_raise() -> None:
    with pytest.raises(ValueError, match="superior_weight"):
        apply_sole_commander_answer(_rule_single(), None, superior_weight=1.0)
    with pytest.raises(ValueError, match="exactly one"):
        apply_sole_commander_answer([], None)


def test_decision_rejects_unknown_verdict() -> None:
    with pytest.raises(ValueError, match="sole_commander_verdict"):
        RoleDecision(
            bc_id=1,
            command_role="field_commander",
            hierarchy_rank=0,
            attribution_weight=1.0,
            attribution_method="rule_single",
            confidence=0.9,
            needs_review=False,
            sole_commander_verdict="maybe",
        )


# ─── validate_side ───────────────────────────────────────────────────────────


def _d(bc_id: int, weight: float, method: str, *, rank: int = 0) -> RoleDecision:
    return RoleDecision(
        bc_id=bc_id,
        command_role="theatre_commander" if method == "superior_partial" else "field_commander",
        hierarchy_rank=rank,
        attribution_weight=weight,
        attribution_method=method,
        confidence=0.5,
        needs_review=False,
    )


def test_validate_side_accepts_superior_partial_below_one() -> None:
    assert validate_side([_d(1, 0.25, "superior_partial")]) is None
    assert validate_side([_d(1, 0.0001, "superior_partial")]) is None


def test_validate_side_rejects_superior_partial_at_one() -> None:
    assert validate_side([_d(1, 1.0, "superior_partial")]) is not None


def test_validate_side_still_rejects_other_side_below_one() -> None:
    assert "sum" in (validate_side([_d(1, 0.25, "rule_single")]) or "")
    two = [_d(1, 0.25, "llm"), _d(2, 0.25, "llm", rank=1)]
    assert "sum" in (validate_side(two) or "")


def test_validate_side_superior_partial_beside_another_positive_row_needs_sum_one() -> None:
    rows = [_d(1, 0.25, "superior_partial"), _d(2, 0.25, "llm", rank=1)]
    assert "sum" in (validate_side(rows) or "")


# ─── stage wiring ────────────────────────────────────────────────────────────


class _Offline:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def complete(self, request: Any) -> None:
        self.requests.append(request)


def _run_stage_step(
    monkeypatch: pytest.MonkeyPatch, cached: dict[str, Any] | None
) -> tuple[dict[int, list[RoleDecision]], ClassifyCounts, _Offline]:
    monkeypatch.setattr(classify_stage, "find_completed_call", lambda _conn, _digest: cached)
    side = _side()
    decisions = {side.side_id: classify_side_roles(side)}
    pairs = classify_stage._build_request_pairs(
        classify_stage._sole_commander_sides([side], decisions),
        {},
        Path("."),
        SPEC,
        6000,
        None,
        build_sole_commander_request,
    )
    counts = ClassifyCounts()
    offline = _Offline()
    classify_stage._resolve_sole_commander(
        pairs,
        decisions,
        object(),
        llm_mode="offline",
        provider="anthropic",
        model="claude-sonnet-5-5",
        service=classify_stage.LazyService(None),
        counts=counts,
        dry_run=False,
        offline=offline,  # type: ignore[arg-type]
        superior_weight=0.25,
        min_confidence=0.6,
    )
    return decisions, counts, offline


def test_stage_cache_miss_exports_request_and_counts_unanswered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, counts, offline = _run_stage_step(monkeypatch, None)
    assert len(offline.requests) == 1
    assert counts.sole_commander_unanswered == 1
    assert decisions[1][0].attribution_method == "rule_single"
    assert decisions[1][0].sole_commander_verdict is None


@pytest.mark.parametrize(
    ("answer", "counter"),
    [
        (_answer("directed"), "sole_commander_directed"),
        (_answer("unclear"), "sole_commander_unclear"),
        (_answer("superior_not_directing"), "sole_commander_superior"),
    ],
)
def test_stage_cache_hit_applies_and_counts(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any], counter: str
) -> None:
    decisions, counts, offline = _run_stage_step(monkeypatch, answer)
    assert not offline.requests
    assert getattr(counts, counter) == 1
    assert decisions[1][0].sole_commander_verdict == answer["tactical_role"]


def test_stage_counts_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    _decisions, counts, _ = _run_stage_step(
        monkeypatch, _answer("superior_not_directing", evidence="")
    )
    assert counts.sole_commander_downgraded == 1
    assert counts.sole_commander_unclear == 1
    assert counts.sole_commander_superior == 0


def test_superior_partial_is_not_tallied_as_default_split() -> None:
    (d,) = apply_sole_commander_answer(_rule_single(), _answer("superior_not_directing")).decisions
    counts = ClassifyCounts()
    classify_stage._tally_role_method(d, counts)
    assert counts.default_split == 0 and counts.single_commander == 0


def test_counter_names_are_reported() -> None:
    names = ClassifyCounts().as_dict()
    for suffix in ("directed", "unclear", "superior", "unanswered", "downgraded"):
        assert names[f"sole_commander_{suffix}"] == 0


# ─── overrides ───────────────────────────────────────────────────────────────


def _entry(value: list[dict[str, Any]]) -> OverrideEntry:
    return OverrideEntry(
        id="ov-0701",
        kind="attribution",
        stage="classify",
        target=MappingProxyType({"battle": "skirmish", "side": "Union"}),
        value=value,
        source="Wikipedia",
        note="",
        reviewed_by="lee",
        reviewed_on="2026-11-11",
    )


def _item(verdict: str | None, weight: float) -> dict[str, Any]:
    return {
        "general": "Gen. Adam Pell",
        "role": "theatre_commander",
        "rank": 0,
        "weight": weight,
        "reports_to": None,
        "sole_commander_verdict": verdict,
    }


def test_override_forces_superior_verdict() -> None:
    match = match_attribution(
        _entry([_item("superior_not_directing", 0.25)]), [_side()], {1: "skirmish"}
    )
    assert isinstance(match, ManualSide)
    (d,) = match.decisions
    assert d.attribution_method == "superior_partial"
    assert d.sole_commander_verdict == "superior_not_directing"
    assert d.attribution_weight == 0.25


def test_override_without_verdict_still_requires_sum_one() -> None:
    match = match_attribution(_entry([_item(None, 0.25)]), [_side()], {1: "skirmish"})
    assert isinstance(match, str) and "sum" in match


def test_override_directed_verdict_keeps_manual_method() -> None:
    match = match_attribution(_entry([_item("directed", 1.0)]), [_side()], {1: "skirmish"})
    assert isinstance(match, ManualSide)
    assert match.decisions[0].attribution_method == "manual"
    assert match.decisions[0].sole_commander_verdict == "directed"


def _load(tmp_path: Path, item_extra: str, second_item: bool = False) -> Any:
    extra_item = (
        "      - {general: Q2, role: subordinate, rank: 1, weight: 0.5, reports_to: Q1}\n"
        if second_item
        else ""
    )
    path = tmp_path / "overrides.yaml"
    path.write_text(
        "version: 1\nentries:\n"
        "  - id: ov-0001\n    kind: attribution\n"
        "    target: {battle: skirmish, side: Union}\n"
        "    value:\n"
        f"      - {{general: Q1, role: theatre_commander, rank: 0, weight: 0.25{item_extra}}}\n"
        f"{extra_item}"
        '    source: "s"\n    note: "n"\n    reviewed: {by: lee, "on": 2026-11-11}\n',
        encoding="utf-8",
    )
    return load_overrides(path, required=True)


def test_loader_accepts_verdict_and_normalises_absent_key(tmp_path: Path) -> None:
    got = _load(tmp_path, ", sole_commander_verdict: superior_not_directing")
    assert got.for_stage("classify")[0].value[0]["sole_commander_verdict"] == (
        "superior_not_directing"
    )
    plain = _load(tmp_path, "")
    assert plain.for_stage("classify")[0].value[0]["sole_commander_verdict"] is None


def test_loader_rejects_bad_verdict_and_multi_commander_verdict(tmp_path: Path) -> None:
    with pytest.raises(OverrideError, match="verdict"):
        _load(tmp_path, ", sole_commander_verdict: maybe")
    with pytest.raises(OverrideError, match="one-commander"):
        _load(tmp_path, ", sole_commander_verdict: directed", second_item=True)


# ─── migration ───────────────────────────────────────────────────────────────


def test_migration_file_is_importable_and_chained() -> None:
    path = next((ROOT / "alembic" / "versions").glob("*f2a3b4c5d6e7*.py"))
    spec = importlib.util.spec_from_file_location("mig_sole_commander", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.revision == "f2a3b4c5d6e7"
    assert module.down_revision == "e1f2a3b4c5d6"
    assert callable(module.upgrade) and callable(module.downgrade)


def test_schema_declares_the_column_with_its_check() -> None:
    schema = (ROOT / "config" / "schema.sql").read_text("utf-8")
    assert "sole_commander_verdict TEXT" in schema
    assert "'directed', 'unclear', 'superior_not_directing'" in schema
