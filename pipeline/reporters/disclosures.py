"""The caveats every output carries, merged with evaluate's and the run's own."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, Final

import structlog

from pipeline.reporters.coverage import (
    ANCIENT,
    CENTURY,
    REPORT_ERAS,
    CoverageStats,
    FameBin,
)

logger = structlog.get_logger()

__all__ = [
    "INTERVAL_METHOD_NOTE",
    "OVERLAP_METHOD_NOTE",
    "STATIC_DISCLOSURES",
    "coverage_disclosures",
    "flag_disclosures",
    "interval_method_note",
    "merge_disclosures",
    "p_above_next_note",
    "run_disclosures",
]

INTERVAL_METHOD_NOTE: Final[str] = (
    "WAR intervals are the model's stored 95% credible intervals on total WAR, from the pooled "
    "posterior draws widened for imputation uncertainty. Rank overlap flags compare each "
    "general's interval only with the next listed general's."
)

OVERLAP_METHOD_NOTE: Final[str] = (
    "Rank overlap flags compare each general's interval, total WAR plus or minus z times the "
    "stored Rubin-pooled WAR sd, only with the next listed general's. This run stored no WAR "
    "credible interval, so this is a normal approximation that ignores skew in the WAR "
    "posterior and the correlation between generals' WAR (shared replacement level, shared "
    "battles). It is a rough guide, not a probability that the order is right."
)

STATIC_DISCLOSURES: Final[tuple[str, ...]] = (
    "Cross-era comparison rests on the shared skill prior. Generals who never faced a common "
    "opponent chain are linked only through that prior, so their relative order is weakly "
    "identified.",
    "Technology is not modelled. A commander from a period with a large technological edge "
    "is compared on the same scale as one without it.",
    "Naval and aerial battles share one population and one force slope with land battles.",
    "Total WAR is density-weighted: it sums each battle's expected WAR times a weight that "
    "shrinks as the number of included battles in the surrounding years grows, so a crowded "
    "period such as the American Civil War does not turn volume into rank. Within one war the "
    "weight is nearly constant, so the within-war rank is still close to a volume rank. WAR per "
    "battle is the unweighted mean beside it, so it times credited battles is not total WAR.",
    "Within-war ranks are on posterior means, with a 5th to 95th percentile rank interval from "
    "the pooled draws; only generals with at least the minimum number of credited battles in a "
    "war are ranked in it, and battles with no recorded war are not ranked. The cross-war "
    "comparison rests on prior-centred components, so the primary-war rank is the honest "
    "within-era statement and the global rank is not identified across eras.",
    "Attribution weights are fixed data from the classify stage. Where several commanders "
    "share a side the default split is equal, and the model does not learn who actually "
    "commanded.",
    "WAR is shared side performance, not individual battlefield credit: a side's expected "
    "surplus over a replacement-level commander is split by attribution weight, so a "
    "subordinate inherits the result of the leader above them. Effective battles are shown "
    "beside rank for that reason; the skill interval width shows how much a general's own "
    "record pins down their skill.",
    "WAR is expected WAR, not a count of results. Each credited battle gives a general the "
    "model's expected score for their side minus that of a replacement-level commander in the "
    "same battle, with the same troops, opponent and posture, and the expected score uses the "
    "general's skill as estimated from their whole record. A general rated above replacement "
    "therefore gains WAR from every credited battle, including battles they lost, and one rated "
    "below loses WAR even in victories. The evaluate stage's realised_war sensitivity run "
    "credits the actual result instead.",
    "Expected score is P(win) plus half of P(indecisive) under the model. It is shown as "
    "expected score, never as a win probability.",
    "Two high-ranked generals rest largely on a single narrative tradition. About three fifths "
    "of Khalid ibn al-Walid's credited WAR comes from the Ridda wars and the 633 Iraq campaign, "
    "known mainly through Sayf ibn Umar's account as transmitted by al-Tabari, written "
    "generations later and often judged embellished. Marcellus's record is five battles, all "
    "known from Livy and Plutarch, with about two thirds of his WAR from three engagements at "
    "Nola, and Clastidium, Numistro and Venusia are absent from the corpus. Their placements "
    "reflect how much one surviving tradition credits them, so read them with wide uncertainty.",
    "Troop figures for the Union side at Yellow Bayou (1864) are a floor: the sources count only "
    "its cavalry, so the side is understated.",
    "The Pompeian side at Ruspina (46 BC) is set to a range of 10,500 to 42,500: the low end "
    "counts only the cavalry, and the high end adds the light infantry reported in Bellum "
    "Africum, an ancient and probably inflated figure. The model places the side at about "
    "20,600.",
    "The Transjordanian side at Jerusalem (1948) is set to 3,500 to 5,000, counting the Arab "
    "Legion and Palestinian militia in the city fighting. The Egyptian units at Ramat Rachel "
    "are treated as outside the battle, and the infobox figure of 6,000 Jordanians is uncited.",
    "Antony's side at Alexandria (30 BC) is a floor of 28,000, which is probably the nominal "
    "strength of his legions. His cavalry and fleet defected during the battle, so the force "
    "that fought may have been smaller than the floor, and the 6,000 Egyptian troops in some "
    "accounts have no traceable source.",
    "Chaeronea (338 BC): the stored casualty figure for the Athenian-Theban side (490) "
    "understates its losses; Diodorus 16.86 gives more than 1,000 Athenians killed and 2,000 "
    "captured, and the Thebans also lost heavily, so the figure is a lower bound of unknown "
    "size. Casualties do not enter the model or the ranking.",
    "Fourteen troop figures stated as minimums ('at least', 'more than') and eleven floors that "
    "are either derived from incomplete arm lists or set by review each get their own excess "
    "above the floor. The data say almost nothing about either excess (posterior contraction "
    "0.20 or less), so how far those sides sit above their floor is a prior choice. In an "
    "earlier fit, hard censoring at the floor instead left the top 50 unchanged and moved no "
    "top-10 general by more than a tenth of their WAR sd.",
    "Where an infobox lists every component of an army, the sum is treated as a point estimate "
    "(47 sides), so the infobox is taken as complete. Where the list is incomplete, or its "
    "contingents may overlap, the sum is used only as a floor.",
    "One reconciled side, the Byzantine army at Ajnadayn (634), has an interval that lies "
    "between its two source figures (10,000 and c. 20,000) without covering either.",
    "The force-ratio coefficient is 0.73, lower than the 0.77 in fits before sides known only "
    "by a floor were imputed from the floor itself rather than from outcome-informed priors. "
    "Some credit for winning therefore moves from army size to commander skill. Compared with "
    "the previous fit, the top 50 contains the same generals, none of them moves more than "
    "three places, and none moves by more than 0.13 of their WAR sd.",
    "Imputed troop numbers differ from observed ones within several eras, which is expected "
    "when small, obscure battles are both smaller and less documented.",
    INTERVAL_METHOD_NOTE,
)


def interval_method_note(*, uses_normal_approx: bool) -> str:
    """The sentence describing how WAR intervals were obtained.

    Args:
        uses_normal_approx: Whether any listed interval is the fallback
            normal approximation.

    Returns:
        The disclosure text.
    """
    return OVERLAP_METHOD_NOTE if uses_normal_approx else INTERVAL_METHOD_NOTE


_P_NEXT_TAIL: Final[str] = (
    " It uses the unwidened mixture of pooled posterior draws, while the WAR interval is "
    "widened by Rubin's total variance T, so it is slightly overconfident relative to that "
    "interval (a small effect)."
)


def p_above_next_note(source: str) -> str:
    """The sentence saying what P(above next ranked) is in this report.

    Args:
        source: ``war`` or ``skill`` (recomputed over the headline ordering from
            the pooled draws), ``skill_unavailable`` (recomputed on WAR because
            the run ranks by skill but the draws file holds none) or ``stored``
            (no draws file, so the model stage's column is shown).

    Returns:
        The disclosure text.
    """
    if source == "stored":
        return (
            "P(above next ranked) is the model stage's stored value: the share of pooled "
            "posterior draws in which a general's WAR exceeds that of the general ranked "
            "immediately below in the full ranking. This run has no pooled draws file, so it "
            "could not be recomputed, and where a general below min_battles sits between two "
            "listed generals it refers to that hidden general, not the next listed row."
            + _P_NEXT_TAIL
        )
    basis = "skill" if source == "skill" else "WAR"
    note = (
        f"P(above next ranked) is recomputed from the pooled draws over the headline "
        f"ordering: the share of draws in which a general's {basis} exceeds that of the next "
        "listed general, so it accounts for the correlation between them."
    )
    if source == "skill_unavailable":
        note += (
            " The run ranks by skill but its draws file holds no skill draws, so the "
            "comparison is on total WAR and may disagree with the skill-based order."
        )
    return note + _P_NEXT_TAIL


_SPACES = re.compile(r"\s+")


def _key(sentence: str) -> str:
    return _SPACES.sub(" ", sentence).strip().casefold()


def merge_disclosures(*groups: Iterable[str]) -> tuple[str, ...]:
    """Concatenate disclosure groups, dropping repeats and blanks.

    Repeats are matched ignoring case and whitespace. The first occurrence
    keeps its position, so the report's own list leads.

    Args:
        *groups: Disclosure lists in priority order.

    Returns:
        The merged disclosures.
    """
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for sentence in group:
            key = _key(sentence)
            if key and key not in seen:
                seen.add(key)
                out.append(sentence.strip())
    return tuple(out)


def _count(counts: Mapping[str, Any], key: str) -> int | None:
    value = counts.get(key)
    return int(value) if isinstance(value, int | float) else None


def run_disclosures(
    counts: Mapping[str, Any],
    *,
    min_battles: int,
    n_under_determined: int,
    n_ranks_in_gaps: int = 0,
) -> tuple[str, ...]:
    """Disclosures that quote this run's own counts.

    Args:
        counts: ``model_runs.diagnostics.counts`` of the reported run.
        min_battles: The headline threshold.
        n_under_determined: Generals listed without a rank.
        n_ranks_in_gaps: Generals below ``min_battles`` whose stored rank lies
            inside the headline's rank range.

    Returns:
        Sentences for the counts that are present.
    """
    out: list[str] = []
    scope, used = _count(counts, "battles_in_scope"), _count(counts, "battles_included")
    if scope is not None and used is not None:
        parts = [
            f"{n} with {label}"
            for key, label in (
                ("battles_no_creditable_side", "no creditable side"),
                ("battles_no_outcome", "no recorded outcome"),
            )
            if (n := _count(counts, key))
        ]
        detail = f" ({', '.join(parts)})" if parts else ""
        out.append(
            f"The model credits {used} of {scope} in-scope battles; {scope - used} "
            f"{_verb(scope - used, 'is', 'are')} "
            f"excluded{detail}. Generals are ranked only on the battles that are credited."
        )
    multi, split = (
        _count(counts, "sides_multi_commander_all"),
        _count(counts, "sides_default_split_all"),
    )
    if multi:
        out.append(
            f"{split or 0} of {multi} multi-commander sides use the default equal split of credit."
        )
    out.append(
        f"Generals with fewer than {min_battles} credited battles are listed separately "
        f"without a rank ({n_under_determined} in this run)."
    )
    if n_ranks_in_gaps:
        out.append(
            "Rank counts headline generals from 1; the stored position among all credited "
            f"generals is shown separately. {_plural(n_ranks_in_gaps, 'general')} with fewer "
            f"than {min_battles} credited battles {_verb(n_ranks_in_gaps, 'holds', 'hold')} "
            "stored positions within the headline "
            "range and are listed without a rank."
        )
    return tuple(out)


_MAX_SPANS: Final[int] = 8


def flag_disclosures(
    *,
    n_thin: int,
    flag_top_n: int,
    thin_record_battles: int,
    n_model_dependent: int | None,
    rank_gap_places: int,
) -> tuple[str, ...]:
    """Sentences for the thin-record and model-dependent-rank flags.

    Args:
        n_thin: Top-``flag_top_n`` generals with a thin record.
        flag_top_n: Size of the leading set the thin-record flag covers.
        thin_record_battles: Credited battles below which a record is thin.
        n_model_dependent: Top-``flag_top_n`` generals whose pooled and joint ranks differ by more
            than ``rank_gap_places``; None when the comparator ranks were
            unavailable.
        rank_gap_places: The rank gap threshold.

    Returns:
        Two sentences, the second saying so when the check was unavailable.
    """
    thin = (
        f"{n_thin} of the top {flag_top_n} generals have a thin record (fewer than "
        f"{thin_record_battles} credited battles), so their rank rests on little evidence and "
        "is flagged in the headline table and the exports."
    )
    if n_model_dependent is None:
        model = (
            "The model-dependent rank check is unavailable for this run: the joint "
            "latent-troops comparator left no per-general ranks, so no general is flagged."
        )
    else:
        model = (
            f"Of the top {flag_top_n} generals, {_plural(n_model_dependent, 'general')} "
            f"{_verb(n_model_dependent, 'ranks', 'rank')} more than {rank_gap_places} places "
            "apart in the imputed-data fit and the joint latent-troops comparator fit, and "
            f"{_verb(n_model_dependent, 'is', 'are')} flagged as model-dependent."
        )
    return (thin, model)


def _plural(n: int, noun: str) -> str:
    """``1 answer``, ``2 answers``."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _verb(n: int, singular: str, plural: str) -> str:
    """Pick the verb form that agrees with a count: ``1 side rests``, ``2 sides rest``."""
    return singular if n == 1 else plural


def _bc(year: int) -> int:
    """Years before the common era as a reader counts them (astronomical 0 is 1 BC)."""
    return 1 - year


def _span(first: int, last: int) -> str:
    """An inclusive span of astronomical years, with BC and AD only where they are needed.

    Args:
        first: First astronomical year.
        last: Last astronomical year, not before ``first``.

    Returns:
        ``1 BC to AD 1799`` when the span crosses zero, ``401 to 102 BC`` when it is
        entirely BC, ``1300 to 1499`` when entirely AD. A single year stands alone.
    """
    if last <= 0:
        if first == last:
            return f"{_bc(first)} BC"
        return f"{_bc(first)} to {_bc(last)} BC"
    if first <= 0:
        return f"{_bc(first)} BC to AD {last}"
    return str(first) if first == last else f"{first} to {last}"


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%"


def _rule_single(c: CoverageStats) -> str | None:
    if c.rule_single_sides is None or not c.credited_sides:
        return None
    return (
        f"{c.rule_single_sides} of {c.credited_sides} credited sides use the rule_single "
        "attribution: only one commander is named in the infobox, so that commander is "
        "credited with the whole side (weight 1.0) without any check of the article text. "
        "A commander who was in fact absent from the field would be credited anyway."
    )


def _sole_commander(c: CoverageStats) -> str | None:
    """Verdict counts per era and the superior-only generals (handover-log 44)."""
    if not c.sole_commander_eras:
        return None
    by_era = "; ".join(
        f"{e.era}: {e.directed} directed, {e.unclear} unclear, "
        f"{e.superior_partial} superior_partial"
        + (f", {e.unjudged} not yet judged" if e.unjudged else "")
        for e in c.sole_commander_eras
    )
    text = (
        "Credited sole-commander sides by the classify verdict on whether the listed commander "
        f"directed the fight, by era: {by_era}. A superior_partial side credits the superior "
        "with a fixed fraction of the side and leaves the rest to an unnamed subordinate."
    )
    if c.superior_only_generals is not None:
        text += (
            f" {c.superior_only_generals} generals are credited only through superior_partial "
            "sides; they stay in the replacement population with near-prior skills."
        )
    text += (
        " Setting that fraction to zero (the superior_zero variant) changes the battle set "
        "and the replacement population, because a battle against another latent side then "
        "drops out and such a superior may leave the credited generals. The verdict is read "
        "from article text that reflects the outcome, so superiors may shed defeats more "
        "often than victories; a cross-validated comparison with the baseline is optimistic."
    )
    return text


def _components(c: CoverageStats) -> str | None:
    if c.n_components is None:
        return None
    text = f"The comparison graph has {_plural(c.n_components, 'connected component')}."
    if c.top_outside_largest is not None and c.top_component_known:
        text += (
            f" {c.top_outside_largest} of the {c.top_component_known} leading generals sit "
            "outside the largest one. Generals in different components never faced a common "
            "opponent chain, so their relative order rests on the shared skill prior alone."
        )
    return text


def _passage_pass(c: CoverageStats) -> str | None:
    if c.extract_answers is None:
        return None
    if c.extract_answers == 0:
        return (
            "No answers from the extract stage's article-passage pass are stored, so troop "
            "scope and prose evidence come from infoboxes only."
        )
    return (
        f"{_plural(c.extract_answers, 'answer')} from the extract stage's article-passage "
        f"pass {'is' if c.extract_answers == 1 else 'are'} stored. "
        "How many passage requests are still unanswered is not recorded in the database, "
        "so it is not stated here; troop scope and prose evidence are missing for those."
    )


def _corpus_shape(c: CoverageStats) -> list[str]:
    out: list[str] = []
    if c.corpus_battles and c.first_century is not None and c.last_century is not None:
        first = c.first_year if c.first_year is not None else c.first_century
        last = c.last_year if c.last_year is not None else c.last_century + CENTURY - 1
        text = f"The {c.corpus_battles} credited battles span {_span(first, last)}."
        if c.empty_spans:
            shown = [_span(a, b) for a, b in c.empty_spans[:_MAX_SPANS]]
            more = len(c.empty_spans) - len(shown)
            tail = f" and {_plural(more, 'more span')}" if more > 0 else ""
            text += (
                f" No credited battle falls in {', '.join(shown)}{tail}, so no general from "
                "those periods can be ranked."
            )
        out.append(text)
    if c.headline_by_era and c.n_headline:
        lead, *rest = c.headline_by_era
        listed = ", ".join(
            [
                f"{lead.n} fought their first credited battle in the {lead.era} era "
                f"({_era_range(lead.era)})",
                *(f"{e.n} in the {e.era} era ({_era_range(e.era)})" for e in rest),
            ]
        )
        undated = c.n_headline - sum(e.n for e in c.headline_by_era)
        if undated > 0:
            listed += f", and {undated} {_verb(undated, 'has', 'have')} no dated credited battle"
        out.append(
            f"Of the {c.n_headline} headline generals, {listed}. Which periods the corpus "
            "covers shapes who can reach the headline."
        )
    fame = _fame_sentence(c.fame_bins)
    if fame:
        out.append(fame)
    return out


def _era_range(label: str) -> str:
    """The years an era covers, for the sentence that quotes its count."""
    cuts = [start for start, _ in REPORT_ERAS]
    names = [name for _, name in REPORT_ERAS]
    if label == ANCIENT:
        return f"before {cuts[0]}"
    i = names.index(label)
    return f"{cuts[i]} onwards" if i == len(cuts) - 1 else f"{cuts[i]} to {cuts[i + 1] - 1}"


def _pool(bins: dict[str, FameBin], labels: tuple[str, ...]) -> tuple[int, int] | None:
    found = [bins[k] for k in labels if k in bins]
    return (sum(b.n_credited for b in found), sum(b.n_wins for b in found)) if found else None


def _fame_sentence(fame_bins: tuple[FameBin, ...]) -> str | None:
    bins = {b.label: b for b in fame_bins}
    high, low = _pool(bins, ("5-9", "10+")), _pool(bins, ("1", "2"))
    if not high or not low or not high[0] or not low[0]:
        return None
    return (
        f"Generals who led a side in 5 or more credited battles won "
        f"{_pct(high[1], high[0])} of those {high[0]} battles, against "
        f"{_pct(low[1], low[0])} of {low[0]} for generals with 1 or 2. "
        "Commanders who win appear in more articles, so a high battle count is partly "
        "fame, and volume-weighted WAR rewards it."
    )


# How the impute run used a bound-only side's stated figure, by impute bound mode.
_BOUND_TAIL_OFF = " like a side with no report, without using the bound."
_BOUND_TAILS = {
    "exgaussian": (
        ", with the bound-only total following reconcile's soft-bound model (the stated "
        "figure is a noisy report plus a one-sided excess)."
    ),
    "censored": (
        ", with the bound-only total following a censored-normal likelihood (the stated "
        "figure is a noisy report that can only fall on one side of the latent total, as in "
        "reconcile's censored model), a sensitivity variant of the soft bound."
    ),
}


def _troops(c: CoverageStats) -> str | None:
    if not c.troop_eras:
        return None
    multi = sum(e.multi_source for e in c.troop_eras)
    single = sum(e.single_report for e in c.troop_eras)
    imputed = sum(e.imputed for e in c.troop_eras)
    other = sum(e.other for e in c.troop_eras)
    bound = sum(e.bound_only for e in c.troop_eras)
    total = multi + single + imputed + other + bound
    if not total:
        return None
    by_era = "; ".join(f"{e.era} {e.weak} of {e.total}" for e in c.troop_eras if e.total)
    bound_text = (
        f" {_plural(bound, 'side')} {_verb(bound, 'has', 'have')} only an upper or lower bound "
        "('up to' or 'at least'); the model treats "
        f"{_verb(bound, 'it', 'them')} as missing and imputes {_verb(bound, 'it', 'them')}"
        f"{_BOUND_TAILS.get(c.bound_impute_mode or '', _BOUND_TAIL_OFF)}"
        if bound
        else ""
    )
    other_text = (
        f" {_plural(other, 'side')} {_verb(other, 'carries', 'carry')} a total from another "
        f"reconcile method and {_verb(other, 'is', 'are')} counted in neither group."
        if other
        else ""
    )
    weak_kinds = "single report, bound only or imputed" if bound else "single report or imputed"
    return (
        f"Of {total} sides in credited battles, {multi} "
        f"{_verb(multi, 'has', 'have')} a troop total reconciled from two "
        f"or more independent sources, {single} {_verb(single, 'rests', 'rest')} on a single "
        f"report, and {imputed} {_verb(imputed, 'has', 'have')} no reported total and "
        f"{_verb(imputed, 'is', 'are')} imputed.{bound_text}{other_text} Sides without a "
        f"multi-source total ({weak_kinds}) by era: {by_era}."
        f"{_DERIVED_SUM_RULE}{_dropped_text(c.dropped_troop_reports)}"
    )


# How a side with a component list and no stated total gets its figure.
_DERIVED_SUM_RULE = (
    " Where an infobox lists arms or contingents but no total, the extract stage sums them: "
    "a list that names every part once counts as the whole force (a range when some parts "
    "are ranges), and a partial list counts as a lower bound. A complete list is taken at "
    "face value, so the infobox is assumed not to omit a contingent."
)


def _dropped_text(dropped: int | None) -> str:
    """The sentence naming figures removed by hand, empty when there are none."""
    if not dropped:
        return ""
    return (
        f" {_plural(dropped, 'unsourced infobox figure')} {_verb(dropped, 'was', 'were')} "
        "dropped by hand; a side left with no troop figure is imputed."
    )


def _casualties(c: CoverageStats) -> str | None:
    n = c.casualty_excess_sides
    if not n:
        return None
    return (
        f"Casualties exceed the troop total on {_plural(n, 'side')} in credited battles; the "
        "casualty figure usually counts civilians or prisoners or covers a wider scope than "
        "the troop figure, so those casualty estimates should not be read as battle losses. "
        "Casualties do not enter the model or the ranking."
    )


def _rank_numbering(c: CoverageStats, min_battles: int) -> str | None:
    if not c.n_headline or not c.n_generals_total:
        return None
    return (
        f"Rank in this report counts the {c.n_headline} generals with at least {min_battles} "
        f"credited battles from 1 to {c.n_headline}. The stored rank, a position among all "
        f"{c.n_generals_total} credited generals, is shown in its own column and differs "
        "where generals below the threshold sit between listed ones."
    )


def coverage_disclosures(stats: CoverageStats, *, min_battles: int) -> tuple[str, ...]:
    """Sentences quoting the data-coverage numbers of the reported run.

    A sentence whose numbers are undetermined is left out and logged.

    Args:
        stats: The numbers from :func:`pipeline.reporters.coverage.load_coverage`.
        min_battles: The headline threshold.

    Returns:
        The sentences, in report order.
    """
    candidates = (
        ("rule_single", [_rule_single(stats)]),
        ("sole_commander", [_sole_commander(stats)]),
        ("components", [_components(stats)]),
        ("passage_pass", [_passage_pass(stats)]),
        ("corpus_shape", _corpus_shape(stats)),
        ("troop_provenance", [_troops(stats)]),
        ("casualty_excess", [_casualties(stats)]),
        ("rank_numbering", [_rank_numbering(stats, min_battles)]),
    )
    out: list[str] = []
    for item, sentences in candidates:
        kept = [s for s in sentences if s]
        if not kept:
            logger.warning("report_disclosure_omitted", item=item)
        out.extend(kept)
    return tuple(out)
