"""Thin-record and model-dependent-rank flags, their exports and the comparator rank file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from pipeline.modelers.outputs import JOINT_RANKS_NAME, joint_rank_columns, write_columns_csv
from pipeline.reporters.exports import build_payload, read_csv_rows, write_rankings_csv
from pipeline.reporters.load import load_joint_ranks
from pipeline.reporters.markdown import render_markdown
from pipeline.reporters.records import GeneralEstimate, JointRanks
from pipeline.reporters.tables import RankedGeneral
from pipeline.reporters.view import ReportView
from tests.unit.reporters_helpers import estimate, params, view


def _generals() -> list[GeneralEstimate]:
    # Stored order 1..4; general 3 has a thin record and sits inside the top 3.
    return [
        estimate(1, "Solid", rank=1, n_battles=9),
        estimate(2, "Kray", rank=2, n_battles=3),
        estimate(3, "Sayf al-Dawla", rank=3, n_battles=6),
        estimate(4, "Outside", rank=4, n_battles=4),
    ]


def _view(joint_ranks: Mapping[int, JointRanks] | None = None) -> ReportView:
    return view(
        _generals(),
        report_params=params(flag_top_n=3, thin_record_battles=6, rank_gap_places=50),
        joint_ranks=joint_ranks,
    )


def _by_id(v: ReportView) -> dict[int, RankedGeneral]:
    return {g.estimate.general_id: g for g in v.headline}


# ─── thin record ─────────────────────────────────────────────────────────────


def test_thin_record_covers_only_the_leading_rows_below_the_battle_floor() -> None:
    g = _by_id(_view())

    assert g[2].thin_record is True
    assert g[1].thin_record is False
    # six battles is not fewer than six
    assert g[3].thin_record is False
    # thin but outside the top 3 by headline rank
    assert g[4].thin_record is False


def test_thin_record_disclosure_quotes_the_count() -> None:
    text = " ".join(_view().disclosures)

    assert "1 of the top 3 generals have a thin record (fewer than 6 credited battles)" in text


def test_flag_defaults_are_six_battles_and_top_fifty() -> None:
    p = params()

    assert (p.thin_record_battles, p.flag_top_n, p.rank_gap_places) == (6, 50, 50)


@pytest.mark.parametrize(
    "bad", [{"thin_record_battles": 0}, {"flag_top_n": 0}, {"rank_gap_places": 0}]
)
def test_flag_parameters_below_one_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        params(**bad)


# ─── model-dependent rank ────────────────────────────────────────────────────

RANKS = {
    1: JointRanks(1, 2),
    2: JointRanks(10, 60),
    3: JointRanks(49, 113),
    4: JointRanks(1, 200),
}


def test_rank_gap_flags_only_differences_above_the_threshold() -> None:
    g = _by_id(_view(joint_ranks=RANKS))

    assert g[3].model_dependent_rank is True
    assert g[2].model_dependent_rank is False  # a gap of exactly 50 is not flagged
    assert g[1].model_dependent_rank is False
    # a huge gap, but outside the top 3 by headline rank
    assert g[4].model_dependent_rank is False


def test_model_dependent_disclosure_counts_flagged_generals() -> None:
    text = " ".join(_view(joint_ranks=RANKS).disclosures)

    assert "Of the top 3 generals, 1 general ranks more than 50 places apart" in text
    assert "unavailable" not in text


def test_missing_comparator_file_leaves_no_flag_and_says_so() -> None:
    v = _view(joint_ranks=None)

    assert all(g.model_dependent_rank is None for g in v.headline)
    assert any("model-dependent rank check is unavailable" in d for d in v.disclosures)
    assert any("thin record" in d for d in v.disclosures)


# ─── renderers and exports ───────────────────────────────────────────────────


def test_markdown_table_shows_both_flags() -> None:
    md = render_markdown(_view(joint_ranks=RANKS), [])

    assert "| Flags |" in md
    assert "thin record (3 battles)" in md
    assert "model-dependent rank (pooled 49, joint 113)" in md


def test_csv_and_json_carry_the_flags(tmp_path: Path) -> None:
    v = _view(joint_ranks=RANKS)

    write_rankings_csv(tmp_path / "r.csv", v)
    rows = {r["general_id"]: r for r in read_csv_rows(tmp_path / "r.csv")}
    payload = build_payload(v)
    generals = {g["general_id"]: g for g in payload["generals"]}

    assert rows["2"]["thin_record"] == "true"
    assert rows["3"]["model_dependent_rank"] == "true"
    assert (rows["3"]["pooled_rank"], rows["3"]["joint_rank"]) == ("49", "113")
    assert rows["4"]["model_dependent_rank"] == "false"
    assert generals[2]["thin_record"] is True
    assert generals[3]["joint_rank"] == 113
    assert payload["thin_record_battles"] == 6


def test_csv_leaves_model_flag_empty_without_comparator(tmp_path: Path) -> None:
    write_rankings_csv(tmp_path / "r.csv", _view())

    row = read_csv_rows(tmp_path / "r.csv")[0]
    assert (row["model_dependent_rank"], row["pooled_rank"], row["joint_rank"]) == ("", "", "")


# ─── persistence and loading of the comparator ranks ─────────────────────────


def test_joint_rank_columns_use_the_circularity_rank_rules() -> None:
    ids = np.array([5, 3, 9, 1])
    main = np.array([1.0, 3.0, 2.0, 3.0])
    joint = np.array([4.0, 4.0, 1.0, 0.0])

    cols = joint_rank_columns(ids, main, joint)

    assert cols["general_id"] == [5, 3, 9, 1]
    # ties on score go to the smaller general id
    assert cols["pooled_rank"].tolist() == [4, 2, 3, 1]
    assert cols["joint_rank"].tolist() == [2, 1, 3, 4]


def test_written_ranks_load_back(tmp_path: Path) -> None:
    ids = np.array([7, 8])
    run = tmp_path / "run12"
    write_columns_csv(
        run / JOINT_RANKS_NAME, joint_rank_columns(ids, np.array([2.0, 1.0]), np.array([1.0, 2.0]))
    )

    loaded = load_joint_ranks(tmp_path, 12)

    assert loaded == {7: JointRanks(1, 2), 8: JointRanks(2, 1)}


def test_loading_a_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_joint_ranks(tmp_path, 99) is None


def test_loading_a_file_without_usable_rows_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "run1" / JOINT_RANKS_NAME
    path.parent.mkdir()
    path.write_text("general_id,pooled_rank,joint_rank\nx,,\n", encoding="utf-8")

    assert load_joint_ranks(tmp_path, 1) is None
