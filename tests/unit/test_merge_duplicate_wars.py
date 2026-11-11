"""Unit tests for planning duplicate war merges, no database."""

from __future__ import annotations

from scripts.merge_duplicate_wars import WarMerge, plan_campaign_moves, plan_merges

CORPUS3_WARS = [
    (15, "Axis–Soviet War"),
    (27, "Arab–Byzantine wars"),
    (28, "Arab–Byzantine Wars"),
    (35, "Caesar's civil war"),
    (44, "Axis-Soviet War"),
    (47, "Japanese invasions of Korea (1592–1598)"),
    (50, "Caesar's Civil War"),
    (67, "Japanese invasions of Korea (1592-1598)"),
    (91, "Byzantine-Arab Wars"),
    (109, "Byzantine–Arab Wars"),
]


def _by_canonical(merges: list[WarMerge]) -> dict[int, tuple[int, ...]]:
    return {merge.canonical_id: merge.duplicate_ids for merge in merges}


def test_plan_merges_groups_corpus3_duplicates_under_lowest_id() -> None:
    merges = plan_merges(CORPUS3_WARS)
    assert _by_canonical(merges) == {
        15: (44,),
        27: (28, 91, 109),
        35: (50,),
        47: (67,),
    }


def test_plan_merges_keeps_canonical_name_of_lowest_id() -> None:
    merges = {merge.canonical_id: merge for merge in plan_merges(CORPUS3_WARS)}
    assert merges[27].canonical_name == "Arab–Byzantine wars"
    assert merges[35].canonical_name == "Caesar's civil war"


def test_plan_merges_canonical_is_lowest_even_when_listed_last() -> None:
    merges = plan_merges([(9, "Napoleonic wars"), (2, "napoleonic wars")])
    assert merges == [
        WarMerge(canonical_id=2, canonical_name="napoleonic wars", duplicate_ids=(9,))
    ]


def test_plan_merges_ignores_singletons() -> None:
    assert plan_merges([(1, "Napoleonic Wars"), (2, "French Revolutionary Wars")]) == []


def test_plan_merges_empty_input_is_empty() -> None:
    assert plan_merges([]) == []


def test_plan_campaign_moves_repoints_duplicate_under_canonical_war() -> None:
    merge = WarMerge(canonical_id=35, canonical_name="Caesar's civil war", duplicate_ids=(50,))
    campaigns = [(1, 35, "Gallic campaign"), (2, 50, "gallic Campaign")]
    plan = plan_campaign_moves(campaigns, merge)
    assert plan.repoint == ((2, 1),)
    assert plan.delete_ids == (2,)
    assert plan.move_ids == ()


def test_plan_campaign_moves_moves_survivor_from_duplicate_war() -> None:
    merge = WarMerge(canonical_id=15, canonical_name="Axis–Soviet War", duplicate_ids=(44,))
    campaigns = [(7, 44, "Operation Barbarossa")]
    plan = plan_campaign_moves(campaigns, merge)
    assert plan.repoint == ()
    assert plan.delete_ids == ()
    assert plan.move_ids == (7,)


def test_plan_campaign_moves_keeps_lowest_campaign_across_wars() -> None:
    merge = WarMerge(canonical_id=15, canonical_name="Axis–Soviet War", duplicate_ids=(44,))
    campaigns = [(3, 44, "Eastern Front"), (8, 15, "Eastern Front")]
    plan = plan_campaign_moves(campaigns, merge)
    assert plan.repoint == ((8, 3),)
    assert plan.delete_ids == (8,)
    assert plan.move_ids == (3,)
