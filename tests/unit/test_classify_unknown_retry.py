"""The all-unknown retry: a second, targeted command-role request (nudge appended)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline.classifiers.records import ClassifyCounts, CommanderRow, RoleDecision, SideGroup
from pipeline.classifiers.requests import build_retry_request, build_role_request
from pipeline.classifiers.roles import apply_llm_classification, is_all_unknown_llm_answer
from pipeline.llm.base import request_hash
from pipeline.stages import classify as classify_stage

ROOT = Path(__file__).resolve().parents[2]
SPEC: dict[str, Any] = yaml.safe_load((ROOT / "agents" / "classify.yaml").read_text("utf-8"))
KEY = ("anthropic", "claude-sonnet-5-5")
# Pinned from the main prompt as of this change: if it moves, ~1,600 cached
# answers are re-keyed, which is exactly what this feature must not do.
FIRST_REQUEST_HASH = "2c0000b51d73af10f59dc110f88a8fbc678654caf05b2a08ef75de91a597a650"


def _side() -> SideGroup:
    commanders = tuple(
        CommanderRow(bc_id=i, battle_id=1, side_id=1, general_id=i * 10, name=name)
        for i, name in ((1, "Ada Pell"), (2, "Bram Dunn"))
    )
    return SideGroup(
        battle_id=1,
        side_id=1,
        side_label="Union",
        battle_name="Skirmish at Harlow Mill",
        year_astronomical=1863,
        commanders=commanders,
    )


def _item(name: str, role: str, weight: float, rank: int = 0) -> dict[str, Any]:
    return {
        "name": name,
        "command_role": role,
        "hierarchy_rank": rank,
        "reports_to": None,
        "attribution_weight": weight,
        "confidence": 0.7,
        "reasoning": "x",
    }


def _answer(*items: dict[str, Any]) -> dict[str, Any]:
    return {"classifications": list(items), "needs_review": False, "review_reason": None}


ALL_UNKNOWN = _answer(_item("Ada Pell", "unknown", 0.5), _item("Bram Dunn", "unknown", 0.5))
GOOD = _answer(
    _item("Ada Pell", "field_commander", 0.8), _item("Bram Dunn", "subordinate", 0.2, rank=1)
)
# Two rank-0 rows, one a subordinate: fails validate_side.
INVALID = _answer(
    _item("Ada Pell", "field_commander", 0.5), _item("Bram Dunn", "subordinate", 0.5, rank=0)
)


class _Offline:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def complete(self, request: Any) -> None:
        self.requests.append(request)


def _retry(
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any],
    retry: dict[str, Any] | None,
    defender_flags: dict[int, bool] | None = None,
) -> tuple[list[RoleDecision], ClassifyCounts, _Offline]:
    side = _side()
    request = build_role_request(side, "Pell and Dunn fought.", SPEC)
    retry_hash = request_hash(build_retry_request(request, SPEC), *KEY)

    def fake_find(_conn: Any, digest: str) -> dict[str, Any] | None:
        return retry if digest == retry_hash else None

    monkeypatch.setattr(classify_stage, "find_completed_call", fake_find)
    resolved = {side.side_id: apply_llm_classification(side, first)}
    counts = ClassifyCounts()
    offline = _Offline()
    classify_stage._retry_unknown_sides(
        [(side, request)],
        resolved,
        object(),
        SPEC,
        llm_mode="offline",
        provider=KEY[0],
        model=KEY[1],
        service=classify_stage.LazyService(None),
        counts=counts,
        offline=offline,  # type: ignore[arg-type]
        defender_flags=defender_flags,
        min_confidence=float(SPEC["params"]["sole_commander_min_confidence"]),
    )
    return resolved[side.side_id], counts, offline


def test_first_request_is_unchanged() -> None:
    request = build_role_request(_side(), "Pell and Dunn fought.", SPEC)
    assert SPEC["command_role_retry_nudge"].strip() not in request.user
    assert request_hash(request, *KEY) == FIRST_REQUEST_HASH


def test_retry_user_message_is_first_message_plus_nudge() -> None:
    request = build_role_request(_side(), "text", SPEC)
    retry = build_retry_request(request, SPEC)
    assert retry.user.startswith(request.user)
    assert retry.user.endswith(SPEC["command_role_retry_nudge"].strip())
    assert (retry.system, retry.json_schema, retry.schema_name) == (
        request.system,
        request.json_schema,
        request.schema_name,
    )
    assert (retry.max_tokens, retry.temperature) == (request.max_tokens, request.temperature)
    assert retry.metadata["retry"] and "retry" not in request.metadata
    assert request_hash(retry, *KEY) != request_hash(request, *KEY)


def test_retry_requires_nudge_in_spec() -> None:
    with pytest.raises(ValueError, match="command_role_retry_nudge"):
        build_retry_request(build_role_request(_side(), "t", SPEC), {})


def test_deferred_retry_keeps_first_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    decisions, counts, offline = _retry(monkeypatch, ALL_UNKNOWN, None)
    assert len(offline.requests) == 1
    assert offline.requests[0].user.endswith(SPEC["command_role_retry_nudge"].strip())
    assert all(d.command_role == "unknown" and d.attribution_method == "llm" for d in decisions)
    assert counts.unknown_sides_retried == 1
    assert counts.unknown_retry_accepted == counts.unknown_retry_rejected == 0
    assert counts.llm_calls == 1


def test_accepted_retry_replaces_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    decisions, counts, offline = _retry(monkeypatch, ALL_UNKNOWN, GOOD)
    assert not offline.requests
    assert [d.command_role for d in decisions] == ["field_commander", "subordinate"]
    assert all(d.attribution_method == "llm" and d.reason.startswith("retry: ") for d in decisions)
    assert (counts.unknown_retry_accepted, counts.unknown_retry_rejected) == (1, 0)


def test_all_unknown_retry_keeps_first_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    decisions, counts, _ = _retry(monkeypatch, ALL_UNKNOWN, ALL_UNKNOWN)
    assert all(d.command_role == "unknown" and not d.reason.startswith("retry") for d in decisions)
    assert (counts.unknown_retry_accepted, counts.unknown_retry_rejected) == (0, 1)


def test_invalid_retry_keeps_first_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    decisions, counts, _ = _retry(monkeypatch, ALL_UNKNOWN, INVALID)
    assert all(d.command_role == "unknown" and d.attribution_method == "llm" for d in decisions)
    assert (counts.unknown_retry_accepted, counts.unknown_retry_rejected) == (0, 1)


def _low_confidence(answer: dict[str, Any], defender: bool | None = None) -> dict[str, Any]:
    items = [{**item, "confidence": 0.4} for item in answer["classifications"]]
    extra = {} if defender is None else {"is_defender": defender}
    return {**answer, "classifications": items, **extra}


def test_low_confidence_retry_keeps_first_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    flags: dict[int, bool] = {}
    decisions, counts, _ = _retry(monkeypatch, ALL_UNKNOWN, _low_confidence(GOOD, True), flags)
    assert all(d.command_role == "unknown" and not d.reason.startswith("retry") for d in decisions)
    assert (counts.unknown_retry_accepted, counts.unknown_retry_rejected) == (0, 1)
    assert flags == {}


def test_confident_retry_sets_defender_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    flags: dict[int, bool] = {}
    _retry(monkeypatch, ALL_UNKNOWN, {**GOOD, "is_defender": True}, flags)
    assert flags == {1: True}


def test_mixed_side_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    _, counts, offline = _retry(monkeypatch, GOOD, GOOD)
    assert counts.unknown_sides_retried == 0 and not offline.requests


def _unknown(bc_id: int, weight: float, reason: str) -> RoleDecision:
    return RoleDecision(
        bc_id=bc_id,
        command_role="unknown",
        hierarchy_rank=1 if weight == 0 else 0,
        attribution_weight=weight,
        attribution_method="llm",
        confidence=0.9,
        needs_review=False,
        reason=reason,
    )


def test_not_a_person_rows_are_ignored_when_detecting_all_unknown() -> None:
    formation = _unknown(1, 0.0, "not_a_person")
    person = _unknown(2, 1.0, "no evidence")
    assert not is_all_unknown_llm_answer([formation])
    assert is_all_unknown_llm_answer([formation, person])


def test_rejected_default_split_answer_is_not_a_candidate() -> None:
    fallback = [
        RoleDecision(
            bc_id=1,
            command_role="unknown",
            hierarchy_rank=0,
            attribution_weight=1.0,
            attribution_method="default_split",
            confidence=0.3,
            needs_review=True,
        )
    ]
    assert not is_all_unknown_llm_answer(fallback)


def test_counter_names_are_reported() -> None:
    names = ClassifyCounts().as_dict()
    for key in ("unknown_sides_retried", "unknown_retry_accepted", "unknown_retry_rejected"):
        assert names[key] == 0


# Sides already stored as llm: the deterministic rule skips them, so the retry
# must reach them through the cache-only first lookup.
def _stored_side() -> SideGroup:
    side = _side()
    return SideGroup(
        battle_id=side.battle_id,
        side_id=side.side_id,
        side_label=side.side_label,
        battle_name=side.battle_name,
        year_astronomical=side.year_astronomical,
        commanders=tuple(
            CommanderRow(
                bc_id=c.bc_id,
                battle_id=c.battle_id,
                side_id=c.side_id,
                general_id=c.general_id,
                name=c.name,
                attribution_method="llm",
            )
            for c in side.commanders
        ),
    )


def _stored_retry(
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any] | None,
    retry: dict[str, Any] | None,
) -> tuple[dict[int, list[RoleDecision]], int, ClassifyCounts, _Offline, list[str]]:
    side = _stored_side()
    request = build_role_request(side, "Pell and Dunn fought.", SPEC)
    first_hash = request_hash(request, *KEY)
    retry_hash = request_hash(build_retry_request(request, SPEC), *KEY)
    looked_up: list[str] = []

    def fake_find(_conn: Any, digest: str) -> dict[str, Any] | None:
        looked_up.append(digest)
        return {first_hash: first, retry_hash: retry}.get(digest)

    monkeypatch.setattr(classify_stage, "find_completed_call", fake_find)
    counts = ClassifyCounts()
    offline = _Offline()
    accepted, missing = classify_stage._retry_stored_llm_sides(
        [(side, request)],
        object(),
        SPEC,
        llm_mode="offline",
        provider=KEY[0],
        model=KEY[1],
        service=classify_stage.LazyService(None),
        counts=counts,
        offline=offline,
        defender_flags=None,
        min_confidence=float(SPEC["params"]["sole_commander_min_confidence"]),
    )
    return accepted, missing, counts, offline, [d for d in looked_up if d == first_hash]


def test_stored_side_is_returned_separately_from_pending() -> None:
    fresh = _side()
    decisions, pending, stored = classify_stage._deterministic_roles([fresh, _stored_side()])
    assert [s.side_id for s in stored] == [1]
    # Same side_id in both only because the fixture reuses it; the stored one writes nothing.
    assert len(decisions) == 1 and [s.side_id for s in pending] == [1]


def test_stored_all_unknown_side_with_accepted_retry_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accepted, missing, counts, offline, _ = _stored_retry(monkeypatch, ALL_UNKNOWN, GOOD)
    assert [d.command_role for d in accepted[1]] == ["field_commander", "subordinate"]
    assert all(d.reason.startswith("retry: ") for d in accepted[1])
    assert (counts.unknown_sides_retried, counts.unknown_retry_accepted) == (1, 1)
    assert missing == 0 and not offline.requests


def test_stored_side_retry_cache_miss_is_deferred_not_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accepted, _, counts, offline, _ = _stored_retry(monkeypatch, ALL_UNKNOWN, None)
    assert accepted == {}
    assert len(offline.requests) == 1
    assert offline.requests[0].user.endswith(SPEC["command_role_retry_nudge"].strip())
    assert counts.unknown_sides_retried == 1 and counts.unknown_retry_accepted == 0


def test_stored_side_with_resolved_answer_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    accepted, _, counts, offline, _ = _stored_retry(monkeypatch, GOOD, GOOD)
    assert accepted == {} and not offline.requests
    assert counts.unknown_sides_retried == 0


def test_stored_side_without_cached_first_answer_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accepted, missing, counts, offline, looked_up = _stored_retry(monkeypatch, None, GOOD)
    assert accepted == {} and missing == 1
    # The first request is never exported, only looked up.
    assert not offline.requests and len(looked_up) == 1
    assert counts.unknown_sides_retried == 0
