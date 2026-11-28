"""The static report, ``report.md``, rendered with ``string.Template``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from string import Template
from typing import Final

from pipeline.reporters.records import EvaluationInfo
from pipeline.reporters.tables import RankedGeneral
from pipeline.reporters.view import ReportView
from pipeline.reporters.within_war import WithinWarRow

__all__ = ["render_markdown"]

UNDER_LIST_LIMIT: Final[int] = 200
WITHIN_WAR_TABLES: Final[int] = 10
WITHIN_WAR_ROWS: Final[int] = 10
WEIGHTED_NOTE: Final[str] = (
    "Expected WAR is the density-weighted total: each battle's expected WAR is multiplied by "
    "a weight that falls as the number of included battles around its year rises, so a "
    "crowded period does not turn volume into rank. WAR per battle (in rankings.csv) is the "
    "unweighted mean, so it times credited battles is not the total."
)
NA: Final[str] = "n/a"
NL: Final[str] = chr(10)
CREDITED_NOTE: Final[str] = (
    "Credited battles counts the battles in which the general has any positive share of "
    "credit. Effective battles (in rankings.csv) is the sum of those shares, so it can be lower."
)
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|~])")

_PAGE = Template(
    """# General WAR rankings, model run ${run_id}
${banner}
Generals are ranked by density-weighted expected total WAR (wins above replacement), in the \
order the model stage stored. This report reads those numbers and recomputes none of them; \
only the rank overlap flag is derived here, from the stored WAR intervals. Skill and WAR \
intervals are the stored ${level} credible intervals; the WAR sd is Rubin-pooled.

## Headline ranking

${headline_intro}

${headline_table}

${headline_note}

## Within-war ranks

${within_war}

## Generals without a rank

${under_intro}

${under_table}

## Evaluation

${evaluation}

## Figures

${figures}

## Data coverage and caveats

${coverage}

## Disclosures

${disclosures}
"""
)


def _esc(value: str) -> str:
    """Escape a name for a Markdown table cell and for inline HTML."""
    plain = " ".join(value.split())
    plain = plain.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MD_SPECIAL.sub(r"\\\1", plain)


def _num(value: float | None, digits: int = 2) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def _ci(lo: float, hi: float) -> str:
    return f"[{lo:.2f}, {hi:.2f}]"


def _war_interval(g: RankedGeneral) -> str:
    if g.war_lo is None or g.war_hi is None:
        return NA
    text = _ci(g.war_lo, g.war_hi)
    return f"{text} (approx.)" if g.war_interval_approx else text


def _banner(view: ReportView) -> str:
    if not view.provisional:
        return ""
    items = "\n".join(f"- {_esc(r)}" for r in view.reasons)
    return (
        "\n> **PROVISIONAL. Do not publish this ranking.** It was produced, but these checks "
        f"did not pass:\n>\n{_quote(items)}\n"
    )


def _quote(block: str) -> str:
    return "\n".join(f"> {line}" for line in block.splitlines())


def _overlap_cell(value: bool | None) -> str:
    return NA if value is None else ("yes" if value else "no")


def _flags_cell(g: RankedGeneral) -> str:
    """The thin-record and model-dependent-rank flags, or none when nothing is raised."""
    flags: list[str] = []
    if g.thin_record:
        flags.append(f"thin record ({g.estimate.n_battles} battles)")
    if g.model_dependent_rank and g.joint_ranks is not None:
        flags.append(
            f"model-dependent rank (pooled {g.joint_ranks.pooled_rank}, "
            f"joint {g.joint_ranks.joint_rank})"
        )
    return "; ".join(flags) if flags else "none"


def _headline_table(view: ReportView, top: Sequence[RankedGeneral], show_overlap: bool) -> str:
    head = (
        "| Rank | General | Stored rank (all generals) | Credited battles | Effective battles "
        "| Expected WAR | WAR sd | WAR (95% interval) "
        "| P(above next ranked) | Skill (95% CI) | Rank in primary war | Rank in component "
        "| Flags |"
    )
    rule = "|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---|"
    if show_overlap:
        head, rule = head + " Overlaps next listed general |", rule + "---|"
    lines = [head, rule]
    for g in top:
        e = g.estimate
        cells = [
            NA if g.headline_rank is None else str(g.headline_rank),
            _esc(e.name),
            NA if g.rank is None else str(g.rank),
            str(e.n_battles),
            _num(g.rubin.effective_battles),
            _num(e.total_war),
            _num(e.war_sd),
            _war_interval(g),
            _num(g.p_above_next, 3),
            f"{e.skill_mean:.2f} {_ci(e.skill_ci_lo, e.skill_ci_hi)}",
            _primary_cell(view, e.general_id),
            _component_cell(view, e.general_id),
            _flags_cell(g),
        ]
        if show_overlap:
            cells.append(_overlap_cell(g.overlaps_next))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _primary_cell(view: ReportView, general_id: int) -> str:
    primary = None if view.within_war is None else view.within_war.primary.get(general_id)
    return NA if primary is None else _esc(primary.label)


def _component_cell(view: ReportView, general_id: int) -> str:
    rank = view.component_rank.get(general_id)
    return NA if rank is None else f"{rank[0]} of {rank[1]}"


def _rank_interval(r: WithinWarRow) -> str:
    if r.rank_lo is None or r.rank_hi is None:
        return NA
    return f"[{r.rank_lo:.0f}, {r.rank_hi:.0f}]"


def _within_war_section(view: ReportView) -> str:
    """The largest wars' leading rows, with the rank interval and what it means."""
    tables = view.within_war
    if tables is None or not tables.wars:
        return "No within-war ranks are available for this run."
    p = view.params
    intro = (
        "A general's within-war WAR is the sum of expected WAR times the density weight over "
        "their battles in that war; the rank is among generals with at least "
        f"{p.min_battles} credited battles in it (1 is best), on posterior means. The interval "
        "is the 5th to 95th percentile of the general's rank within the war across the pooled "
        "posterior draws. Within one war the weight is nearly constant, so this is still close "
        "to a volume rank. Battles with no recorded war are not ranked."
    )
    largest = sorted(tables.wars.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:WITHIN_WAR_TABLES]
    blocks = [intro]
    for _, rows in largest:
        lines = [
            f"### {_esc(rows[0].war_name)} ({len(rows)} ranked)",
            "",
            "| Rank | General | Credited battles | Within-war WAR | Rank interval (5th-95th) |",
            "|---:|---|---:|---:|---|",
        ]
        lines += [
            f"| {r.rank} | {_esc(r.name)} | {r.n_battles} | {_num(r.total)} | {_rank_interval(r)} |"
            for r in rows[:WITHIN_WAR_ROWS]
        ]
        blocks.append("\n".join(lines))
    if len(tables.wars) > WITHIN_WAR_TABLES:
        blocks.append(
            f"The {WITHIN_WAR_TABLES} largest of {len(tables.wars)} wars are listed; "
            "rankings.json and the explorer hold all of them."
        )
    return (NL * 2).join(blocks)


def _under_table(under: Sequence[RankedGeneral]) -> str:
    lines = ["| General | Credited battles | Skill (95% CI) |", "|---|---:|---|"]
    for g in under[:UNDER_LIST_LIMIT]:
        e = g.estimate
        lines.append(
            f"| {_esc(e.name)} | {e.n_battles} | "
            f"{e.skill_mean:.2f} {_ci(e.skill_ci_lo, e.skill_ci_hi)} |"
        )
    if len(under) > UNDER_LIST_LIMIT:
        lines.append(
            f"\nThe first {UNDER_LIST_LIMIT} of {len(under)} are listed; see rankings.csv."
        )
    return "\n".join(lines)


def _evaluation_section(view: ReportView) -> str:
    ev = view.evaluation
    if ev is None:
        return f"Not available: {_esc(view.evaluation_reason or 'no evaluation report was read')}."
    lines: list[str] = []
    if ev.cv_accuracy is not None:
        n = f" over {ev.cv_n} held-out battles" if ev.cv_n else ""
        lines.append(
            f"Held-out accuracy {_num(ev.cv_accuracy, 3)}, Brier score {_num(ev.cv_brier, 3)}{n}."
        )
    lines.append(_gate_table(ev))
    lines.append(_variant_table(ev))
    return "\n\n".join(x for x in lines if x)


def _gate_table(ev: EvaluationInfo) -> str:
    if not ev.gates:
        return ""
    rows = [
        f"| {_esc(str(g.get('name', '')))} | {'pass' if g.get('passed') else 'FAIL'} | "
        f"{_esc(str(g.get('message', '')))} |"
        for g in ev.gates
    ]
    return "\n".join(["| Evaluation gate | Result | Detail |", "|---|---|---|", *rows])


def _variant_table(ev: EvaluationInfo) -> str:
    if not ev.variants:
        return ""
    rows = [
        f"| {_esc(v.name)} | {_esc(v.status)} | {_num(v.spearman_rho, 3)} | "
        f"{NA if v.top_overlap is None else v.top_overlap} |"
        for v in ev.variants
    ]
    head = ["| Sensitivity variant | Status | Spearman rho vs baseline | Top-set overlap |"]
    return "\n".join([*head, "|---|---|---:|---:|", *rows])


def _figure_lines(figure_names: Sequence[str]) -> str:
    if not figure_names:
        return "No figures are available."
    return "\n\n".join(f"![{name.removesuffix('.png')}](figures/{name})" for name in figure_names)


def _coverage_section(view: ReportView, coverage_figures: Sequence[str]) -> str:
    parts = []
    if view.coverage_disclosures:
        parts.append(NL.join(f"- {_esc(d)}" for d in view.coverage_disclosures))
    if coverage_figures:
        parts.append(_figure_lines(coverage_figures))
        if any("timeline" in n for n in coverage_figures):
            parts.append(
                "Timeline bars are coloured by the era of each bin's midpoint, so a bin that "
                "straddles an era cut takes the era that holds most of it."
            )
    return (NL * 2).join(parts) if parts else "No coverage data is available."


def render_markdown(
    view: ReportView, figure_names: Sequence[str], coverage_figures: Sequence[str] = ()
) -> str:
    """Render ``report.md``.

    Args:
        view: The report view.
        figure_names: File names under ``figures/`` to embed, forward-slash
            relative, own figures first.
        coverage_figures: The coverage PNGs, embedded under "Data coverage and
            caveats" beside the coverage sentences.

    Returns:
        The Markdown text.
    """
    p = view.params
    top = view.top
    intro = (
        f"Top {len(top)} of {len(view.headline)} generals with at least {p.min_battles} "
        "credited battles."
    )
    if p.show_rank_overlap:
        intro += (
            " The last column flags whether a general's WAR interval overlaps the next listed "
            f"general's by more than {p.overlap_threshold:.0%} of the narrower interval. n/a "
            "means there is no next listed general or an interval is missing. "
            "P(above next ranked) compares each general with the next listed row; the "
            "disclosures say how it was computed."
        )
        if view.uses_normal_approx:
            intro += (
                " This run stored no WAR credible interval, so intervals marked approx. are "
                f"total WAR plus or minus {view.z:.2f} times the stored WAR sd, a normal "
                "approximation and not a credible interval."
            )
    under_intro = (
        f"{len(view.under_determined)} generals have fewer than {p.min_battles} credited "
        "battles. Their skill is too weakly determined to rank, so they are listed without one."
    )
    return _PAGE.substitute(
        run_id=view.model_run_id,
        banner=_banner(view),
        level=f"{p.ci_level:.0%}",
        headline_intro=intro,
        headline_table=_headline_table(view, top, p.show_rank_overlap),
        headline_note=f"{WEIGHTED_NOTE}{NL * 2}{CREDITED_NOTE}",
        within_war=_within_war_section(view),
        under_intro=under_intro,
        under_table=_under_table(view.under_determined),
        evaluation=_evaluation_section(view),
        figures=_figure_lines(figure_names),
        coverage=_coverage_section(view, coverage_figures),
        # Evaluate's disclosures are file input, so they are escaped like names.
        # Coverage sentences are already printed under "Data coverage and caveats"; the
        # combined list stays whole in rankings.json and the explorer.
        disclosures="\n".join(
            f"- {_esc(d)}" for d in view.disclosures if d not in view.coverage_disclosures
        ),
    )
