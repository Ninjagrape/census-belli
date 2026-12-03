"""The derived-sum rule: closed lists become points or ranges, partial lists floors.

Cases follow the corpus3 sides named in docs/handover-log/44-drafts/derived_sum_design.md
(Burgos, Fuentes, Marathon, Carthage MO, Tarbes, Breda, Genoa, Wandiwash,
Zaragoza), written as small infobox strength fields. Also pins R1 (a range's
own other end is not the larger figure that orphans a bracketed row), R6 (a
modern marker on every component, or no modern label) and R7 (every derived
row survives the plausibility filters).
"""

from __future__ import annotations

import math

import pytest

from pipeline.extractors.infobox import _complete_total, parse_infobox
from pipeline.extractors.records import Provenance, TroopReport
from pipeline.extractors.textnorm import is_non_combatant_figure, parse_quantities
from pipeline.reconcilers.claims import classify_regime, merge_range_pairs
from pipeline.reconcilers.plausibility import (
    drop_orphan_parenthetical_rows,
    filter_troop_reports,
)
from pipeline.reconcilers.records import ReconcileCounts, Report, SourceKey

DERIVED = "infobox:derived_total"
CLOSED = "derived: closed sum of"
PARTIAL = "derived: partial sum of"


def _side(text: str) -> list[TroopReport]:
    wikitext = (
        "{{Infobox military conflict\n| conflict=B\n"
        "| combatant1={{flagcountry|France}}\n| combatant2={{flagcountry|Spain}}\n"
        f"| strength1={text}\n| strength2=1,000\n}}}}\n"
    )
    extraction = parse_infobox(wikitext, source_title="Fixture")
    assert extraction is not None
    return extraction.sides[0].troop_reports


def _derived(text: str) -> list[TroopReport]:
    return [r for r in _side(text) if r.page_or_section == DERIVED]


def _point(text: str) -> TroopReport:
    (row,) = _derived(text)
    assert not row.is_lower_bound and not row.is_upper_bound
    assert row.extracted_context.startswith(CLOSED)
    return row


def _floor(text: str) -> TroopReport:
    (row,) = _derived(text)
    assert row.is_lower_bound and not row.is_upper_bound
    assert row.extracted_context.startswith(PARTIAL)
    return row


# Closed lists ---------------------------------------------------------------------


def test_burgos_closed_arm_list_is_a_point() -> None:
    row = _point("20,000 infantry<br>3,500 cavalry<br>1,000 gunners")
    assert row.reported_value == 24_500.0
    assert row.branch == "total"


def test_closed_contingents_with_distinct_labels_are_a_point() -> None:
    assert _point("8,000 Spaniards<br>3,000 Dutch<br>2,000 Swiss").reported_value == 13_000.0


def test_tarbes_bracketed_committed_figure_is_excluded() -> None:
    row = _point("30,000 French<br>19,000 Spanish (20,000 committed)")
    assert row.reported_value == 49_000.0


def test_zaragoza_civilians_are_excluded() -> None:
    row = _point("8,000 Spaniards<br>5,000 civilians<br>3,000 Dutch")
    assert row.reported_value == 11_000.0


def test_carthage_unarmed_are_excluded() -> None:
    row = _point("2,000 unarmed<br>4,000 Carthaginians<br>1,000 Libyans")
    assert row.reported_value == 5_000.0


def test_marathon_style_crews_and_reserves_never_enter_the_sum() -> None:
    row = _point("100,000 sailors<br>20,000 unengaged<br>10,000 infantry<br>200 cavalry")
    assert row.reported_value == 10_200.0


def test_fuentes_closed_list_with_a_range_gives_one_shared_context_pair() -> None:
    rows = _derived("29,850 to 33,000 infantry<br>5,000 cavalry")
    low, high = sorted(rows, key=lambda r: r.reported_value)
    assert (low.reported_value, high.reported_value) == (34_850.0, 38_000.0)
    assert low.is_lower_bound and high.is_upper_bound
    assert low.extracted_context == high.extracted_context
    assert low.extracted_context.startswith(CLOSED)
    assert low.scope == high.scope and low.branch == high.branch == "total"


def test_fuentes_pair_merges_into_one_range_observation() -> None:
    rows = _derived("29,850 to 33,000 infantry<br>5,000 cavalry")
    reports = [_report(i, r) for i, r in enumerate(rows, start=1)]
    merged, n_pairs, _ = merge_range_pairs(reports)
    assert n_pairs == 1 and len(merged) == 1
    (row,) = merged
    assert math.isclose(row.reported_value, math.sqrt(34_850.0 * 38_000.0))
    assert row.range_var > 0.0


# Partial lists --------------------------------------------------------------------


def test_breda_repeated_arm_is_a_floor_counting_the_larger_figure_once() -> None:
    row = _floor("1,000 infantry<br>800 infantry<br>370 cavalry")
    assert row.reported_value == 1_370.0


def test_genoa_repeated_label_is_a_floor_counting_the_larger_figure_once() -> None:
    row = _floor("6,000 garrison<br>10,000 garrison<br>3,000 Genoese")
    assert row.reported_value == 13_000.0


def test_wandiwash_both_partitions_is_a_floor_of_the_larger_one() -> None:
    row = _floor("5,000 infantry<br>2,000 cavalry<br>3,000 French<br>1,000 Mysoreans")
    assert row.reported_value == 7_000.0


def test_a_component_that_is_itself_a_floor_makes_the_sum_a_floor() -> None:
    row = _floor("15,000 Spaniards<br>5,000+ allies<br>3,000 Dutch")
    assert row.reported_value == 23_000.0


def test_component_contexts_are_carried_in_the_derived_context() -> None:
    row = _floor("1,000 infantry<br>800 infantry<br>370 cavalry")
    assert "1,000 infantry" in row.extracted_context
    assert "370 cavalry" in row.extracted_context


# Lone survivor --------------------------------------------------------------------

_PROVENANCE = Provenance(source_type="wikipedia_infobox", extraction_method="infobox_parser")


def _raw(value: float, branch: str, context: str) -> TroopReport:
    return TroopReport(
        side_label="Athens",
        reported_value=value,
        provenance=_PROVENANCE,
        branch=branch,
        scope="engaged",
        extracted_context=context,
        page_or_section="infobox:strength1",
    )


def test_marathon_infantry_is_left_to_reconcile_when_naval_and_unengaged_are_excluded() -> None:
    reports = [
        _raw(10_000.0, "infantry", "10,000 infantry"),
        _raw(100_000.0, "naval", "100,000 sailors"),
        _raw(20_000.0, "other", "20,000 unengaged"),
    ]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Athens",
        _PROVENANCE,
        may_derive=True,
        non_combatant={1: "naval", 2: "reserve"},
        labels={0: "infantry", 1: "sailors", 2: "unengaged"},
    )
    # An arm survivor stays a branch row: reconcile promotes it with the
    # lone-branch offset, which a total written here would skip.
    assert [r.branch for r in reports] == ["infantry", "naval", "other"]
    assert len(reports) == 3


def test_carthage_mo_armed_contingent_is_promoted_to_the_total() -> None:
    reports = [
        _raw(4_000.0, "other", "4,000 Carthaginians"),
        _raw(2_000.0, "other", "2,000 unarmed"),
    ]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Carthage",
        _PROVENANCE,
        may_derive=True,
        non_combatant={1: "non_combatant"},
        labels={0: "carthaginians", 1: "unarmed"},
    )
    assert [(r.reported_value, r.branch) for r in reports] == [
        (4_000.0, "total"),
        (2_000.0, "other"),
    ]


def test_a_lone_arm_with_nothing_excluded_is_not_promoted() -> None:
    reports = [_raw(10_000.0, "infantry", "10,000 infantry"), _raw(300.0, "cavalry", "300 cavalry")]
    _complete_total(
        reports,
        set(),
        {1},
        set(),
        "Athens",
        _PROVENANCE,
        may_derive=True,
        non_combatant={},
        labels={},
    )
    assert [r.branch for r in reports] == ["infantry", "cavalry"]


def test_nothing_is_derived_when_every_component_is_excluded() -> None:
    reports = [_raw(2_000.0, "other", "2,000 unarmed"), _raw(500.0, "naval", "500 oarsmen")]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Carthage",
        _PROVENANCE,
        may_derive=True,
        non_combatant={0: "non_combatant", 1: "naval"},
        labels={},
    )
    assert len(reports) == 2


# R6: regime of the derived row ----------------------------------------------------


def _regimes(text: str) -> set[str]:
    return {classify_regime(r.extracted_context, value=r.reported_value) for r in _derived(text)}


def test_every_component_modern_makes_the_sum_modern() -> None:
    text = "6,000 Spaniards (modern estimate)<br>4,000 Dutch (modern estimate)"
    assert _regimes(text) == {"modern_scholarly"}


def test_one_modern_component_does_not_make_the_sum_modern() -> None:
    text = "6,000 Spaniards (modern estimate)<br>4,000 Dutch"
    assert _regimes(text) == {"unlabelled"}


def test_components_sharing_a_non_modern_regime_pass_it_on() -> None:
    text = "6,000 Spaniards (Roman sources)<br>4,000 Dutch (Roman sources)"
    assert _regimes(text) == {"ancient_claim"}


def test_components_with_different_regimes_leave_the_sum_unlabelled() -> None:
    text = "6,000 Spaniards (Roman sources)<br>4,000 Dutch (modern estimate)"
    assert _regimes(text) == {"unlabelled"}


def test_range_pair_rows_share_one_regime() -> None:
    text = "6,000 to 7,000 Spaniards (modern estimate)<br>4,000 Dutch (modern estimate)"
    assert _regimes(text) == {"modern_scholarly"}


# R7: every derived row survives the plausibility filters --------------------------


def _report(report_id: int, row: TroopReport, *, side_id: int = 1) -> Report:
    return Report(
        report_id=report_id,
        side_id=side_id,
        battle_id=1,
        source_id=1,
        source_key=SourceKey("wikipedia_infobox", "https://example/b"),
        source_type="wikipedia_infobox",
        quantity="troops",
        branch=row.branch,
        reported_value=row.reported_value,
        scope=row.scope,
        is_estimate=row.is_estimate,
        is_upper_bound=row.is_upper_bound,
        is_lower_bound=row.is_lower_bound,
        extracted_context=row.extracted_context,
        lineage_id=report_id,
    )


def _survives(text: str) -> tuple[list[TroopReport], list[Report]]:
    rows = _derived(text)
    assert rows
    reports = [_report(i, r) for i, r in enumerate(rows, start=1)]
    kept = filter_troop_reports(reports, ReconcileCounts(), min_plausible_troops=100.0)
    return rows, kept


def test_every_derived_point_range_and_floor_survives_filter_troop_reports() -> None:
    texts = [
        "20,000 infantry<br>3,500 cavalry<br>1,000 gunners",
        "30,000 French<br>19,000 Spanish (20,000 committed)",
        "29,850 to 33,000 infantry<br>5,000 cavalry",
        "10,000 to 12,000 Spaniards<br>3,000 to 4,000 Dutch<br>2,000 Swiss",
        "1,000 infantry<br>800 infantry<br>370 cavalry",
        "6,000 garrison<br>10,000 garrison<br>3,000 Genoese",
        "5,000 infantry<br>2,000 cavalry<br>3,000 French<br>1,000 Mysoreans",
        "15,000 Spaniards<br>5,000+ allies<br>3,000 Dutch",
        "6,000 Spaniards (modern estimate)<br>4,000 Dutch (modern estimate)",
    ]
    for text in texts:
        rows, kept = _survives(text)
        assert len(kept) == len(rows), text


def test_a_derived_context_carrying_bracketed_figures_is_not_an_orphan() -> None:
    # "(20,000 committed)" sits in brackets inside the derived context; the
    # figures outside the brackets stop the row reading as an orphan.
    rows, kept = _survives("30,000 French<br>19,000 Spanish (20,000 committed)")
    assert [r.reported_value for r in kept] == [r.reported_value for r in rows] == [49_000.0]


# R1: the other end of a range is not the larger figure that orphans a bracket -----


def test_tapae_bracketed_range_keeps_both_ends_and_merges() -> None:
    context = "Roman: (20,000-30,000)"
    low = _report(1, _raw(20_000.0, "total", context))
    high = _report(2, _raw(30_000.0, "total", context))
    low = _replace(low, is_lower_bound=True, is_estimate=True)
    high = _replace(high, is_upper_bound=True, is_estimate=True)
    counts = ReconcileCounts()
    kept = drop_orphan_parenthetical_rows([low, high], counts)
    assert [r.report_id for r in kept] == [1, 2]
    assert counts.excluded_parenthetical_subfigure == 0
    merged, n_pairs, _ = merge_range_pairs(kept)
    assert n_pairs == 1 and len(merged) == 1


def test_a_bracketed_figure_beside_a_larger_figure_elsewhere_is_still_dropped() -> None:
    sub = _report(1, _raw(3_000.0, "total", "(3,000 crossed)"))
    whole = _report(2, _raw(23_000.0, "total", "23,000 troops"))
    counts = ReconcileCounts()
    kept = drop_orphan_parenthetical_rows([sub, whole], counts)
    assert [r.report_id for r in kept] == [2]
    assert counts.excluded_parenthetical_subfigure == 1


def _replace(report: Report, **changes: object) -> Report:
    from dataclasses import replace

    return replace(report, **changes)


# BMR review: skipped unsafe figures, bare reserves, lone arms --------------------


def test_a_skipped_labelled_figure_makes_a_closed_list_a_floor() -> None:
    # "II Corps: 15,000 infantry" is skipped as unsafe to sum, yet may be part of
    # the side, so the two contingents it sits beside are not the whole force.
    floor = _floor("II Corps: 15,000 infantry<br>8,000 Spaniards<br>3,000 Dutch")
    assert floor.reported_value == 11_000


def test_an_equipment_figure_skipped_as_unsafe_keeps_the_list_closed() -> None:
    assert _point("8,000 Spaniards<br>3,000 Dutch<br>120 horses").reported_value == 11_000


def test_a_skipped_unsafe_figure_blocks_the_lone_survivor_promotion() -> None:
    reports = [
        _raw(15_000.0, "infantry", "II Corps: 15,000 infantry"),
        _raw(2_000.0, "cavalry", "2,000 cavalry"),
        _raw(50_000.0, "other", "50,000 oarsmen"),
    ]
    _complete_total(
        reports,
        set(),
        {0},
        set(),
        "Athens",
        _PROVENANCE,
        may_derive=True,
        non_combatant={2: "naval"},
        labels={},
    )
    assert [r.branch for r in reports] == ["infantry", "cavalry", "other"]


def test_an_explicitly_unengaged_figure_is_excluded_and_the_list_stays_closed() -> None:
    assert (
        _point("8,000 Spaniards<br>3,000 Dutch<br>4,000 held in reserve").reported_value == 11_000
    )


def test_a_bare_reserve_figure_is_left_out_and_makes_a_floor() -> None:
    floor = _floor("8,000 Spaniards<br>3,000 Dutch<br>4,000 cavalry reserve")
    assert floor.reported_value == 11_000


def test_a_bare_reserve_figure_blocks_the_lone_survivor_promotion() -> None:
    reports = [
        _raw(4_000.0, "other", "4,000 Carthaginians"),
        _raw(2_000.0, "other", "2,000 reserves"),
        _raw(500.0, "naval", "500 oarsmen"),
    ]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Carthage",
        _PROVENANCE,
        may_derive=True,
        non_combatant={1: "reserve_ambiguous", 2: "naval"},
        labels={},
    )
    assert [r.branch for r in reports] == ["other", "other", "naval"]


def test_bare_reserve_is_distinct_from_explicit_non_engagement() -> None:
    from pipeline.extractors.textnorm import is_non_combatant_figure, parse_quantities

    def reason(text: str) -> str | None:
        (quantity, *_) = parse_quantities(text)
        return is_non_combatant_figure(quantity)

    assert reason("4,000 held in reserve") == "reserve"
    assert reason("4,000 not engaged") == "reserve"
    assert reason("4,000 cavalry reserves") == "reserve_ambiguous"
    assert reason("100,000 oarsmen (reserve)") == "naval"


def test_a_lone_arm_survivor_is_left_as_a_branch_row_for_reconcile() -> None:
    reports = [
        _raw(10_000.0, "infantry", "10,000 infantry"),
        _raw(100_000.0, "naval", "100,000 sailors"),
        _raw(20_000.0, "naval", "20,000 unengaged"),
    ]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Athens",
        _PROVENANCE,
        may_derive=True,
        non_combatant={1: "naval", 2: "reserve"},
        labels={},
    )
    assert [r.branch for r in reports] == ["infantry", "naval", "naval"]


def test_a_lone_arm_survivor_loads_with_the_lone_branch_offset() -> None:
    from pipeline.reconcilers.load import DEFAULT_MIN_PLAUSIBLE_TROOPS, _build_troop_reports

    reports = [
        _raw(10_000.0, "infantry", "10,000 infantry"),
        _raw(100_000.0, "naval", "100,000 sailors"),
    ]
    _complete_total(
        reports,
        set(),
        set(),
        set(),
        "Athens",
        _PROVENANCE,
        may_derive=True,
        non_combatant={1: "naval"},
        labels={},
    )
    rows = [
        (i, 7, 3, 9, "wikipedia_infobox", "https://example/x", r.branch, r.reported_value,
         "unknown", True, False, False, "", 1864, "field")
        for i, r in enumerate(reports, start=1)
    ]  # fmt: skip

    class _Conn:
        def execute(self, _statement: object) -> _Conn:
            return self

        def fetchall(self) -> list[tuple[object, ...]]:
            return rows

    loaded = _build_troop_reports(
        _Conn(),  # type: ignore[arg-type]
        ReconcileCounts(),
        min_plausible_troops=DEFAULT_MIN_PLAUSIBLE_TROOPS,
    )
    assert [(r.branch, r.reported_value, r.lone_branch) for r in loaded] == [
        ("total", 10_000.0, True)
    ]


def test_the_derived_sum_tally_counts_each_outcome() -> None:
    from pipeline.extractors.derived_sum import _TALLY, reset_tally

    reset_tally()
    _point("8,000 Spaniards<br>3,000 Dutch")
    _floor("II Corps: 15,000 infantry<br>8,000 Spaniards<br>3,000 Dutch")
    _floor("8,000 Spaniards<br>3,000 Dutch<br>4,000 cavalry reserve")
    assert dict(_TALLY) == {
        "closed_points": 1,
        "partial_floors": 2,
        "floors_from_unsafe_skip": 1,
        "floors_from_reserve": 1,
    }
    reset_tally()


def test_log_tally_emits_one_summary_event_with_every_key() -> None:
    import structlog.testing

    from pipeline.extractors.derived_sum import log_tally, record, reset_tally

    reset_tally()
    record("promotions")
    with structlog.testing.capture_logs() as logs:
        log_tally()
    reset_tally()
    (event,) = logs
    assert event["event"] == "extract_derived_sum_summary"
    assert event["promotions"] == 1
    assert set(event) - {"event", "log_level"} == {
        "closed_points",
        "closed_range_pairs",
        "partial_floors",
        "promotions",
        "promotions_with_formations",
        "arm_survivors_left_to_reconcile",
        "arm_repeat_floors",
        "qualified_repeat_sums",
        "cross_partition_sums",
        "reserve_dominant_no_derived",
        "floors_from_reserve",
        "floors_from_unsafe_skip",
        "floors_from_formations",
        "floors_from_ceiling",
    }


def _totals(text: str) -> list[TroopReport]:
    return [r for r in _side(text) if r.branch == "total"]


# Extractor fixes after refit 15 ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("6 Legions (30,000 approx)", 30_000.0),
        ("(approximately 35,000)", 35_000.0),
        ("Düring's force (1,500)", 1_500.0),
        ("(~300 soldiers)", 300.0),
        ("5 companies (approx. 200 men)", 200.0),
    ],
)
def test_a_bracketed_only_figure_is_the_sides_total(text: str, value: float) -> None:
    assert [r.reported_value for r in _totals(text)] == [value]


def test_a_bracketed_range_is_the_sides_total_pair() -> None:
    rows = _totals("(possibly 20,000-30,000)")
    assert sorted(r.reported_value for r in rows) == [20_000.0, 30_000.0]
    assert len({r.extracted_context for r in rows}) == 1


def test_tapae_style_range_after_a_smaller_unit_count_stays() -> None:
    rows = _totals("1-2 legions (approximately 5,000-10,000 Men)")
    assert 5_000.0 in {r.reported_value for r in rows}


def test_a_bracketed_figure_below_an_earlier_larger_one_is_still_excluded() -> None:
    quantities = parse_quantities("49,000 (20,000 committed)")
    assert is_non_combatant_figure(quantities[0], []) is None
    assert is_non_combatant_figure(quantities[1], quantities[:1]) == "parenthetical_alternative"
    assert [r.reported_value for r in _totals("49,000 (20,000 committed)")] == [49_000.0]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("5,000 men (unengaged)", "reserve"),
        ("5,000 men (reserves)", "reserve_ambiguous"),
        ("5,000 men (held in reserve)", "reserve"),
        ("5,000 men (not engaged)", "reserve"),
        ("1,000 cavalry (reserve cavalry charged)", "reserve_ambiguous"),
    ],
)
def test_trailing_bracketed_wording_is_read(text: str, reason: str) -> None:
    (quantity,) = parse_quantities(text)
    assert is_non_combatant_figure(quantity) == reason


def test_trailing_unengaged_keeps_the_sum_closed_and_reserve_makes_it_a_floor() -> None:
    row = _point("4,000 infantry<br>1,000 artillerymen<br>2,000 cavalry (unengaged)")
    assert row.reported_value == 5_000.0
    floor = _floor("4,000 infantry<br>1,000 artillerymen<br>2,000 cavalry (reserves)")
    assert floor.reported_value == 5_000.0


def test_genoa_1747_two_garrison_figures_give_a_floor_of_the_larger() -> None:
    assert _floor("10,000 garrison<br>6,000 garrison").reported_value == 10_000.0


def test_giarabub_formation_counts_are_not_a_closed_headcount() -> None:
    rows = _derived("2 mechanised cavalry squadrons<br>1 augmented infantry battalion")
    assert not [r for r in rows if r.extracted_context.startswith(CLOSED)]


def test_poljana_soldiers_and_civilians_is_kept_but_civilians_alone_is_not() -> None:
    assert [r.reported_value for r in _totals("30,000 Axis soldiers and civilians")] == [30_000.0]
    (quantity,) = parse_quantities("10,000 civilians")
    assert is_non_combatant_figure(quantity) is not None


def test_donaldsonville_bracketed_year_is_not_a_total() -> None:
    assert _totals("USS Winona (1861)") == []


# Review fixes: bracketed alternatives, formations, repeated arms, reserves ---------


def test_kufra_second_bracketed_contingent_is_summed() -> None:
    row = _point("1 FFF Battalion (350 men)<br>1 LRDG (76 men)")
    assert row.reported_value == 426.0


def test_italy_askari_and_auto_saharan_companies_sum_to_430() -> None:
    row = _point("2 Italian Askari Company (310 men)<br>1 Auto-Saharan Company (120 men)")
    assert row.reported_value == 430.0


def test_a_bracketed_figure_on_a_line_of_its_own_name_is_a_second_contingent() -> None:
    assert _point("8,000 French<br>Spanish (5,000)").reported_value == 13_000.0


def test_a_bracketed_range_after_a_headcount_is_not_split() -> None:
    quantities = parse_quantities("49,000 French (20,000-60,000)")
    reasons = {q.value: is_non_combatant_figure(q, quantities) for q in quantities}
    assert reasons == {
        20_000.0: "parenthetical_alternative",
        60_000.0: "parenthetical_alternative",
        49_000.0: None,
    }
    totals = _totals("49,000 French (20,000-60,000)")
    assert [r.reported_value for r in totals] == [49_000.0]


def test_tarbes_committed_figure_is_dropped_whatever_its_size() -> None:
    row = _point("15,000 French<br>19,000 Spanish (20,000 committed)")
    assert row.reported_value == 34_000.0
    assert _point("30,000 French<br>19,000 Spanish (12,000 committed)").reported_value == 49_000.0


def test_swiss_bracketed_figure_with_allies_is_an_alternative() -> None:
    quantities = parse_quantities("3,000 Swiss (8,000 with allies)")
    assert is_non_combatant_figure(quantities[1], quantities) == "parenthetical_alternative"
    assert [r.reported_value for r in _totals("3,000 Swiss (8,000 with allies)")] == [3_000.0]


def test_alternative_exclusion_is_logged_with_comparator_and_line() -> None:
    import structlog.testing

    with structlog.testing.capture_logs() as logs:
        _side("15,000 French<br>19,000 Spanish (20,000 committed)")
    (event,) = [e for e in logs if e["event"] == "infobox_parenthetical_alternative_excluded"]
    assert (event["excluded"], event["comparator"]) == (20_000.0, 19_000.0)
    assert event["side"] == "France" and event["battle"] == "Fixture"
    assert "20,000 committed" in event["line"]


def test_a_labelled_survivor_beside_an_unmeasured_formation_is_a_floor() -> None:
    from pipeline.extractors.derived_sum import _TALLY, reset_tally

    reset_tally()
    row = _floor("2 divisions (~15,000)<br>1 brigade")
    assert row.reported_value == 15_000.0
    assert _TALLY["promotions_with_formations"] == 0
    assert _TALLY["floors_from_formations"] == 1
    reset_tally()


def test_a_bare_unlabelled_survivor_beside_a_formation_keeps_its_point() -> None:
    assert [r.reported_value for r in _totals("14,000<br>1 brigade")] == [14_000.0]


def test_repeated_arm_gives_a_floor_and_is_tallied_and_logged() -> None:
    import structlog.testing

    from pipeline.extractors.derived_sum import _TALLY, reset_tally

    reset_tally()
    with structlog.testing.capture_logs() as logs:
        row = _floor("3,000 cavalry<br>2,000 cavalry")
    assert row.reported_value == 3_000.0
    assert _TALLY["arm_repeat_floors"] == 1
    (event,) = [e for e in logs if e["event"] == "derived_sum_arm_repeat_floor"]
    assert event["side"] == "France" and event["battle"] == "Fixture"
    reset_tally()


def test_croix_dorade_reserves_larger_than_the_rest_give_no_derived_row() -> None:
    from pipeline.extractors.derived_sum import _TALLY, reset_tally

    reset_tally()
    assert _derived("230 infantry<br>1,600-2,000 cavalry (reserves)") == []
    assert _TALLY["reserve_dominant_no_derived"] == 1
    reset_tally()
    # Smaller reserves still make a floor of the rest.
    assert (
        _floor("8,000 infantry<br>1,000 artillerymen<br>500 cavalry (reserves)").reported_value
        == 9_000.0
    )
    reset_tally()


def test_tarbes_page_structure_bracket_on_its_own_line_is_dropped() -> None:
    row = _point("45,000 infantry<br>4,000 cavalry<br>40 guns<br>(20,000 committed)")
    assert row.reported_value == 49_000.0
    assert [r.reported_value for r in _totals("(possibly 20,000-30,000)")] == [20_000.0, 30_000.0]


def test_a_range_formation_count_restated_by_a_bracketed_range_stays_a_range() -> None:
    rows = _totals("1-2 legions (approximately 5,000-10,000 Men)")
    assert sorted(r.reported_value for r in rows) == [5_000.0, 10_000.0]


def test_ship_counts_beside_a_labelled_survivor_do_not_block_its_promotion() -> None:
    rows = _totals("Maltese: ~10,000<br>British: 16 ships<br>Portuguese: 5 ships")
    assert [r.reported_value for r in rows] == [10_000.0]


# Qualified repeats and cross-partition sums ---------------------------------------


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        # Distinct peoples of one arm sum.
        ("9,600 Numidian cavalry<br>1,600 Gallic and Germanic cavalry", 11_200.0),
        # Every component qualified: arms and contingents sum together.
        (
            "1,900 European infantry<br>2,100 Indian sepoys<br>80 European cavalry"
            "<br>250 Indian cavalry<br>26 guns",
            4_330.0,
        ),
        (
            "2,250 European infantry<br>1,300 Indian sepoys<br>300 European cavalry"
            "<br>3,000 Maratha infantry<br>16 guns",
            6_850.0,
        ),
        # Unchanged: an unqualified repeat or partition keeps the old choice.
        (
            "12,000+ infantry<br>1,500+ cavalry<br>3,000 Numidian cavalry<br>7,500 Iberians",
            15_000.0,
        ),
        ("600 infantry, ~44 cannons (Sept. 19)<br>2,000 infantry (Sept. 20)", 2_000.0),
        (
            "3,200 infantry<br>800 cavalry<br>8,000 infantry<br>19 warships and 15 smaller vessels",
            8_800.0,
        ),
        ("c. 30,000 infantry<br>c. 1,000 cavalry<br>10,000 Capadocian infantry", 31_000.0),
        ("200 line infantry<br>50 dragoons<br>100 grenadiers", 250.0),
        (
            "33,000 infantry<br>30 tanks<br>1,000 artillery pieces<br>43,000 infantry<br>90 tanks",
            43_000.0,
        ),
    ],
)
def test_qualified_repeat_and_cross_partition_rule(field: str, expected: float) -> None:
    assert _floor(field).reported_value == expected


def test_operation_badr_real_egypt_field_gives_one_lower_bound_total() -> None:
    field = (
        "'''6 October:'''<ref name=x>Shazly</ref>{{unbulletedlist\n| 32,000 infantry}}"
        "<hr>'''7 October:'''<ref>Shazly, pp. 231, 233</ref>{{unbulletedlist\n| 200 tanks}}"
        "<hr>'''8 October:'''<ref name=Shazly236>Shazly, p. 236</ref>{{unbulletedlist\n"
        "| 5 divisions\n| 90,000 infantry\n| 980 tanks}}"
    )
    assert _floor(field).reported_value == 90_000.0


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("8,000 cavalry according to Livy<br>10,000 cavalry according to Polybius", 10_000.0),
        ("5,000 cavalry initially<br>3,000 cavalry later", 5_000.0),
        ("4,000 cavalry at Zama<br>6,000 cavalry at Utica", 6_000.0),
        (
            "1,900 European infantry<br>2,100 Indians<br>250 Indian cavalry",
            2_150.0,
        ),
        ("4,000 allied cavalry<br>10,000 Roman and allied cavalry", 10_000.0),
    ],
)
def test_double_counts_are_refused(field: str, expected: float) -> None:
    assert _floor(field).reported_value == expected


def test_qualified_sums_are_tallied_and_logged() -> None:
    import structlog.testing

    from pipeline.extractors.derived_sum import _TALLY, reset_tally

    reset_tally()
    with structlog.testing.capture_logs() as logs:
        _floor("9,600 Numidian cavalry<br>1,600 Gallic and Germanic cavalry")
    assert _TALLY["qualified_repeat_sums"] == 1
    assert _TALLY["arm_repeat_floors"] == 0 and _TALLY["cross_partition_sums"] == 0
    assert [e for e in logs if e["event"] == "derived_sum_qualified_repeat_sum"]
    reset_tally()
    with structlog.testing.capture_logs() as logs:
        _floor("1,900 European infantry<br>2,100 Indian sepoys")
    assert _TALLY["cross_partition_sums"] == 1
    assert [e for e in logs if e["event"] == "derived_sum_cross_partition_sum"]
    reset_tally()


def test_a_repeat_with_the_same_qualifier_or_none_keeps_the_largest() -> None:
    assert _floor("3,000 Numidian cavalry<br>2,000 Numidian cavalry").reported_value == 3_000.0
    assert _floor("3,000 cavalry<br>2,000 Numidian cavalry").reported_value == 3_000.0


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("numidian cavalry", "numidian"),
        ("gallic germanic cavalry", "gallic germanic"),
        ("indian sepoys", "indian"),
        ("line infantry", ""),
        ("grenadiers", ""),
        ("infantry sept", ""),
        ("modern estimate infantry", ""),
        ("iberians", "iberians"),
        ("allies", "allies"),
        ("cavalry according to livy", ""),
        ("cavalry at zama", ""),
        ("cavalry initially", ""),
        ("roman allied cavalry", "roman allied"),
    ],
)
def test_qualifier_of(label: str, expected: str) -> None:
    from pipeline.extractors.derived_sum import qualifier_of

    assert qualifier_of(label) == expected


def test_carthaginians_beside_their_cavalry_are_not_summed() -> None:
    # The larger partition (40,000) is one figure, so no derived row; 44,000 is the bug.
    field = "40,000 Carthaginians<br>4,000 Carthaginian cavalry"
    assert [r.reported_value for r in _derived(field)] == []


def test_qualifier_stems_fold_plurals_and_detect_nesting() -> None:
    from pipeline.extractors.derived_sum import qualifier_stems

    assert qualifier_stems("carthaginians") == qualifier_stems("carthaginian cavalry")
    assert qualifier_stems("indians") == qualifier_stems("indian sepoys")
    assert qualifier_stems("allies") == qualifier_stems("allied cavalry")
    assert qualifier_stems("allied cavalry") <= qualifier_stems("roman allied cavalry")
