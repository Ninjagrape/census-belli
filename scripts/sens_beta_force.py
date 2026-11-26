"""Pooled beta_force for the observed_only sensitivity fits of the published run.

Runs only the baseline, noise floor, ``observed_only`` and its companion
``observed_only_imputed_subset`` refits of the evaluate stage, skipping the
hours-long cross-validation. It reuses the stage's own preparation, so the
design, imputed rounds and seeds match a full evaluate run. Read-only on the
database; the only file written is the JSON output.

Usage (DATABASE_URL and GENERAL_WAR_DATA_ROOT set by the caller)::

    python scripts/sens_beta_force.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import structlog

from pipeline.config import load_agent_spec
from pipeline.db import get_connection
from pipeline.evaluators.sensitivity import IMPUTED_SUBSET_NAME, run_sensitivity
from pipeline.evaluators.variants import parse_variants
from pipeline.paths import data_path
from pipeline.stages.base import StageContext
from pipeline.stages.evaluate import build_sensitivity_inputs, prepare_evaluation

logger = structlog.get_logger()

VARIANT_NAME = "observed_only"
TABLE_FIELDS = ("n_battles", "mean", "sd", "mc_se", "fmi")


def observed_only_variants(raw: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Keep only the ``observed_only`` entry of the spec's variants.

    Args:
        raw: The spec's ``sensitivity_variants``.

    Returns:
        The single matching entry.

    Raises:
        ValueError: If the spec has no ``observed_only`` variant.
    """
    kept = [v for v in raw if v.get("name") == VARIANT_NAME]
    if not kept:
        raise ValueError(f"no variant named {VARIANT_NAME!r} in sensitivity_variants")
    return kept


def build_table(summary: Mapping[str, Any], baseline_n_battles: int) -> list[dict[str, Any]]:
    """Flatten the beta_force records of a sensitivity summary into table rows.

    Args:
        summary: ``SensitivityResult.summary()``.
        baseline_n_battles: Battles in the baseline design (also the noise floor's).

    Returns:
        One row per fit (``fit`` plus ``TABLE_FIELDS``); a fit without a
        beta_force record has None values.
    """
    by_name = {v["name"]: v for v in summary["variants"]}
    companion = summary.get(IMPUTED_SUBSET_NAME)
    entries: list[tuple[str, Mapping[str, Any] | None, Any]] = [
        ("baseline", summary["baseline"].get("beta_force"), baseline_n_battles),
        ("noise_floor", (summary.get("noise_floor") or {}).get("beta_force"), baseline_n_battles),
    ]
    for name, record in (
        (VARIANT_NAME, by_name.get(VARIANT_NAME)),
        (IMPUTED_SUBSET_NAME, companion),
    ):
        entries.append(
            (
                name,
                None if record is None else record.get("beta_force"),
                None if record is None else (record.get("counts") or {}).get("n_battles"),
            )
        )
    rows: list[dict[str, Any]] = []
    for fit, bf, n_battles in entries:
        row: dict[str, Any] = {"fit": fit, "n_battles": n_battles}
        row.update({k: (bf or {}).get(k) for k in TABLE_FIELDS if k != "n_battles"})
        rows.append(row)
    return rows


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render table rows as aligned text.

    Args:
        rows: Output of ``build_table``.

    Returns:
        A multi-line string.
    """

    def cell(value: Any) -> str:
        if value is None:
            return "-"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    header = ["fit", *TABLE_FIELDS]
    body = [[cell(r.get(k)) for k in header] for r in rows]
    widths = [max(len(h), *(len(line[i]) for line in body)) for i, h in enumerate(header)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) for line in body]
    return "\n".join(lines)


def run(out: Path | None) -> int:
    """Fit the observed_only sensitivity set for the published run and write the JSON.

    Args:
        out: Output path; None for ``<data root>/evaluate/sens_beta_force_<run>.json``.

    Returns:
        Process exit code.
    """
    spec = load_agent_spec("evaluate")
    spec_params = dict(spec.get("params") or {})
    spec_params["sensitivity_variants"] = observed_only_variants(
        spec_params.get("sensitivity_variants") or []
    )
    with get_connection() as conn:
        params, mp, prep = prepare_evaluation(conn, spec_params, StageContext())
        if prep is None:
            logger.error("sens_beta_force_no_prepared_run")
            return 1
        inputs = build_sensitivity_inputs(conn, prep, mp, params)
        result = run_sensitivity(inputs, parse_variants(params.sensitivity_variants))
    run_id = prep.published.run_id
    summary = result.summary()
    path = out or data_path("evaluate", f"sens_beta_force_{run_id}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info("sens_beta_force_written", path=str(path), model_run_id=run_id)
    print(format_table(build_table(summary, prep.design.n_battles)))  # noqa: T201
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON output path (default: <data root>/evaluate/sens_beta_force_<run>.json)",
    )
    return run(parser.parse_args(argv).out)


if __name__ == "__main__":
    sys.exit(main())
