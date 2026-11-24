"""Parameters of the report stage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from pipeline.paths import data_path

__all__ = [
    "FLAG_TOP_N",
    "RANK_GAP_PLACES",
    "STORED_CI_LEVEL",
    "THIN_RECORD_BATTLES",
    "ReportParams",
]

# general_skill_estimates stores the 95% interval only, so no other level can
# be reported without recomputing it, which this stage must not do.
STORED_CI_LEVEL: Final[float] = 0.95
MAX_FLOAT_PRECISION: Final[int] = 12
# Defaults for the two reader-facing flags; agents/report.yaml may override them.
THIN_RECORD_BATTLES: Final[int] = 6
FLAG_TOP_N: Final[int] = 50
RANK_GAP_PLACES: Final[int] = 50


@dataclass(frozen=True)
class ReportParams:
    """The ``params`` block of ``agents/report.yaml``.

    Attributes:
        output_root: Directory the stage writes into.
        diagnostics_root: Root of the model stage's ``run{N}`` directories.
        evaluation_root: Root of the evaluate stage's ``run{N}`` directories.
        evaluate_spec_path: The evaluate spec, read for each gate's severity.
        report_path: Where the manifest is written (read by the spec's gates).
        require_passing_diagnostics: Whether a failed blocking model gate
            marks the outputs provisional.
        top_n: Rows of the headline table in the static report.
        ci_level: Credible level shown; must equal the stored 95%.
        min_battles: Fewest credited battles for a headline rank.
        thin_record_battles: A flagged-set general with fewer credited battles
            than this carries the thin-record flag.
        flag_top_n: How many leading headline generals the thin-record flag
            and its disclosure cover.
        rank_gap_places: A general whose pooled and joint-comparator ranks
            differ by more than this many places carries the model-dependent
            rank flag.
        show_rank_overlap: Whether adjacent-rank overlap is flagged.
        overlap_threshold: Overlap share of the narrower interval above which
            adjacent ranks are flagged.
        explorer_max_generals: Cap on generals in the JSON export and explorer.
        export_float_precision: Decimal places of floats in the CSV.
        raw: The mapping as given.
    """

    output_root: str
    diagnostics_root: str
    evaluation_root: str
    evaluate_spec_path: str
    report_path: str
    require_passing_diagnostics: bool
    top_n: int
    ci_level: float
    min_battles: int
    thin_record_battles: int
    flag_top_n: int
    rank_gap_places: int
    show_rank_overlap: bool
    overlap_threshold: float
    explorer_max_generals: int
    export_float_precision: int
    raw: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, params: Mapping[str, Any]) -> ReportParams:
        """Read and validate the spec's ``params``.

        Args:
            params: ``agents/report.yaml``'s ``params``.

        Returns:
            The parameters, with the spec's defaults for absent keys.

        Raises:
            ValueError: If ``ci_level`` is not the stored 0.95, a count is below
                its minimum, the threshold is outside [0, 1], the run selection
                is not ``latest`` or embedding is switched off.
        """
        output_root = str(params.get("output_root", data_path("processed", "report").as_posix()))
        out = cls(
            output_root=output_root,
            diagnostics_root=str(
                params.get(
                    "diagnostics_root", data_path("processed", "model_diagnostics").as_posix()
                )
            ),
            evaluation_root=str(
                params.get("evaluation_root", data_path("processed", "evaluation").as_posix())
            ),
            evaluate_spec_path=str(params.get("evaluate_spec_path", "agents/evaluate.yaml")),
            report_path=str(params.get("report_path", f"{output_root}/manifest.json")),
            require_passing_diagnostics=bool(params.get("require_passing_diagnostics", True)),
            top_n=int(params.get("top_n", 100)),
            ci_level=float(params.get("ci_level", STORED_CI_LEVEL)),
            min_battles=int(params.get("min_battles", 3)),
            thin_record_battles=int(params.get("thin_record_battles", THIN_RECORD_BATTLES)),
            flag_top_n=int(params.get("flag_top_n", FLAG_TOP_N)),
            rank_gap_places=int(params.get("rank_gap_places", RANK_GAP_PLACES)),
            show_rank_overlap=bool(params.get("show_rank_overlap", True)),
            overlap_threshold=float(params.get("overlap_threshold", 0.5)),
            explorer_max_generals=int(params.get("explorer_max_generals", 1000)),
            export_float_precision=int(params.get("export_float_precision", 4)),
            raw=dict(params),
        )
        out._validate(params)
        return out

    def _validate(self, params: Mapping[str, Any]) -> None:
        if str(params.get("run_selection", "latest")) != "latest":
            raise ValueError("run_selection must be 'latest'")
        if not params.get("explorer_embed_data", True):
            raise ValueError("explorer_embed_data must be true: the explorer is one offline file")
        if self.ci_level != STORED_CI_LEVEL:
            raise ValueError(
                f"ci_level must be {STORED_CI_LEVEL}, got {self.ci_level}: the stored "
                "skill interval is 95% and this stage does not recompute it"
            )
        for name, value in (
            ("top_n", self.top_n),
            ("min_battles", self.min_battles),
            ("thin_record_battles", self.thin_record_battles),
            ("flag_top_n", self.flag_top_n),
            ("rank_gap_places", self.rank_gap_places),
            ("explorer_max_generals", self.explorer_max_generals),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not 0.0 <= self.overlap_threshold <= 1.0:
            raise ValueError(f"overlap_threshold must be in [0, 1], got {self.overlap_threshold}")
        if not 0 <= self.export_float_precision <= MAX_FLOAT_PRECISION:
            raise ValueError(
                f"export_float_precision must be in [0, {MAX_FLOAT_PRECISION}], "
                f"got {self.export_float_precision}"
            )
