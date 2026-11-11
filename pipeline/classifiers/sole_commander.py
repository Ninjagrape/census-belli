"""
The sole-commander question (handover-log 44): did the one listed commander
direct this side's forces, or was he a superior above an unnamed field commander?

:func:`pipeline.classifiers.roles.classify_side_roles` gives a side's only
listed commander ``rule_single`` (weight 1.0) without reading the article. For
those sides the stage asks ``sole_commander_prompt`` one narrow question and
:func:`apply_sole_commander_answer` maps the answer onto the decision:

- ``directed``: unchanged, verdict recorded.
- ``unclear``: unchanged (method stays ``rule_single``, amendment A2), verdict recorded.
- ``superior_not_directing``: ``theatre_commander``, rank 0, weight
  ``superior_weight``, method ``superior_partial`` (A7).
- No usable answer: unchanged, verdict None.

A false cut is worse than a missed one, so a ``superior_not_directing`` answer
with no quoted evidence or with confidence under ``min_confidence`` is treated
as ``unclear`` and counted as a downgrade.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Final

import structlog

from pipeline.classifiers.records import RoleDecision

__all__ = [
    "SOLE_COMMANDER_RESPONSE_SCHEMA",
    "SUPERIOR_PARTIAL_METHOD",
    "SoleCommanderOutcome",
    "apply_sole_commander_answer",
    "guarded_verdict",
]

logger = structlog.get_logger()

SUPERIOR_PARTIAL_METHOD: Final[str] = "superior_partial"

_TACTICAL_ROLES: Final[tuple[str, ...]] = ("directed", "superior_not_directing", "unclear")

SOLE_COMMANDER_RESPONSE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "tactical_role": {"type": "string", "enum": list(_TACTICAL_ROLES)},
        "field_commander_named_in_text": {"type": ["string", "null"]},
        "evidence": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["tactical_role", "field_commander_named_in_text", "evidence", "confidence"],
    "additionalProperties": False,
}

_DEFAULT_SUPERIOR_WEIGHT: Final[float] = 0.25
_DEFAULT_MIN_CONFIDENCE: Final[float] = 0.6


@dataclass(frozen=True)
class SoleCommanderOutcome:
    """The decision for a sole-commander side after its answer, and how it was reached.

    Attributes:
        decisions: The side's decisions (one row).
        answered: False when the answer was missing or invalid, leaving the
            rule_single decision with no verdict.
        downgraded: True when a ``superior_not_directing`` answer failed the
            precision guard and was treated as ``unclear``.
    """

    decisions: list[RoleDecision]
    answered: bool
    downgraded: bool = False


def _parse_confidence(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    return float(raw)


def guarded_verdict(
    data: dict[str, Any] | None, *, min_confidence: float = _DEFAULT_MIN_CONFIDENCE
) -> tuple[str | None, bool]:
    """The verdict of one answer after the precision guard.

    Args:
        data: The parsed answer, or None.
        min_confidence: ``params.sole_commander_min_confidence``.

    Returns:
        ``(verdict, downgraded)``. The verdict is None for a missing or
        malformed answer. A ``superior_not_directing`` answer with no evidence
        or confidence under ``min_confidence`` becomes ``unclear`` with
        ``downgraded`` True.
    """
    if data is None:
        return None, False
    verdict = data.get("tactical_role") if isinstance(data, dict) else None
    if verdict not in _TACTICAL_ROLES:
        return None, False
    if verdict == "superior_not_directing":
        evidence = str(data.get("evidence") or "").strip()
        confidence = _parse_confidence(data.get("confidence"))
        if not evidence or confidence is None or confidence < min_confidence:
            return "unclear", True
    return str(verdict), False


def apply_sole_commander_answer(
    decisions: list[RoleDecision],
    data: dict[str, Any] | None,
    *,
    superior_weight: float = _DEFAULT_SUPERIOR_WEIGHT,
    min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
) -> SoleCommanderOutcome:
    """Apply one sole-commander answer to a side's ``rule_single`` decision.

    Args:
        decisions: The side's single ``rule_single`` decision.
        data: The parsed answer, or None when there is none (cache miss, failed call).
        superior_weight: ``params.superior_weight``, in [0, 1).
        min_confidence: ``params.sole_commander_min_confidence``.

    Returns:
        The outcome. A malformed answer (not a mapping, an unknown
        ``tactical_role``) is logged and treated as no answer.

    Raises:
        ValueError: If ``decisions`` is not exactly one decision, or
            ``superior_weight`` is outside [0, 1).
    """
    if len(decisions) != 1:
        raise ValueError(f"sole-commander answer needs exactly one decision, got {len(decisions)}")
    if not 0.0 <= superior_weight < 1.0:
        raise ValueError(f"superior_weight must be in [0, 1), got {superior_weight}")
    if data is None:
        return SoleCommanderOutcome(decisions, answered=False)

    decision = decisions[0]
    verdict, downgraded = guarded_verdict(data, min_confidence=min_confidence)
    if verdict is None or data is None:
        logger.warning("classify_sole_commander_answer_rejected", bc_id=decision.bc_id)
        return SoleCommanderOutcome(decisions, answered=False)

    evidence = str(data.get("evidence") or "").strip()
    if verdict != "superior_not_directing":
        return SoleCommanderOutcome(
            [replace(decision, sole_commander_verdict=verdict)],
            answered=True,
            downgraded=downgraded,
        )

    named = str(data.get("field_commander_named_in_text") or "").strip()
    reason = f"sole listed commander judged a superior not directing the action: {evidence}"
    if named:
        reason += f" (field commander named in text: {named})"
    return SoleCommanderOutcome(
        [
            replace(
                decision,
                command_role="theatre_commander",
                hierarchy_rank=0,
                attribution_weight=superior_weight,
                attribution_method=SUPERIOR_PARTIAL_METHOD,
                reason=reason,
                sole_commander_verdict="superior_not_directing",
            )
        ],
        answered=True,
    )
