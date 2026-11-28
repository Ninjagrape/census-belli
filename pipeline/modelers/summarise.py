"""Reducing each round's posterior and pooling the reductions.

A round's full draws (thousands, times sides) are too large to hold for twenty
rounds, so each round is thinned to ``keep`` evenly spaced draws, WAR is
computed once on those, and only the per-general and per-entry reductions
survive (design section 7, R3, R6). Pooling then uses :mod:`pipeline.modelers.pool`.

The decomposition the report gate checks,
``total_war == sum(war_contribution * aggregation_weight)``, holds by
construction here because both are means over the same pooled draws of
quantities that are linear in each other (the weights are fixed constants);
:func:`assert_decomposition` verifies it in code before anything is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pipeline.modelers.aggregation import (
    AggregationConfig,
    entry_weights,
    general_war_pairs,
)
from pipeline.modelers.components import components
from pipeline.modelers.model import PosteriorDraws
from pipeline.modelers.pool import mixture, rank_descending, rubin, widen_interval
from pipeline.modelers.records import ModelDesign
from pipeline.modelers.war import centre_skills, compute_war

__all__ = [
    "DECOMPOSITION_TOLERANCE",
    "PooledFit",
    "RoundReduction",
    "WithinWar",
    "adjacent_order_probability",
    "assert_decomposition",
    "pool_reductions",
    "reduce_draws",
    "resolve_weights",
    "summarise_single",
    "thin_draws",
]

DECOMPOSITION_TOLERANCE = 1e-6
_CI95 = 0.95
_CI90 = 0.90


@dataclass(frozen=True)
class RoundReduction:
    """What survives of one fit after WAR is computed.

    Attributes:
        skills_c: Per-draw-centred skills ``(K, G)``.
        total_xwar: Total expected WAR per general per draw ``(K, G)``.
        beta_force: ``(K,)``.
        sigma_skill: ``(K,)``.
        entry_xwar: Posterior-mean xWAR per commander entry ``(E,)``.
        entry_realised: Posterior-mean realised WAR per entry ``(E,)``.
        e_model: Posterior-mean expected score per side ``(S,)``.
        e_rep: Posterior-mean replacement expected score per side ``(S,)``.
        x_diff: ``x_A - x_B`` per battle ``(B,)`` (posterior mean for the
            joint fit, the round's value otherwise).
        total_realised: Posterior-mean realised WAR per general ``(G,)``.
        term_draws: Thinned draws of the optional terms, by name
            (``beta_def``, ``mu_unknown``, ``mu_unattributed``,
            ``mu_subordinate``, ``beta_water_air``, ``delta_water_air``); a term the fit lacks
            is absent.
        entry_weight: Aggregation weight per commander entry ``(E,)``.
        mean_named_skill: Mean of the raw (uncentred) skill over generals.
        pair_totals: Weighted xWAR per (general, war) pair per draw ``(K, P)``,
            pairs as in :func:`pipeline.modelers.aggregation.general_war_pairs`.
    """

    skills_c: np.ndarray
    total_xwar: np.ndarray
    beta_force: np.ndarray
    sigma_skill: np.ndarray
    entry_xwar: np.ndarray
    entry_realised: np.ndarray
    e_model: np.ndarray
    e_rep: np.ndarray
    x_diff: np.ndarray
    total_realised: np.ndarray
    term_draws: dict[str, np.ndarray] = field(default_factory=dict)
    entry_weight: np.ndarray | None = None
    pair_totals: np.ndarray | None = None
    mean_named_skill: float | None = None


@dataclass(frozen=True)
class WithinWar:
    """Weighted totals per (general, war) pair.

    Ranks are not stored: the report ranks the ``min_battles`` subset itself
    from these draws.

    Attributes:
        pair_general: General index per pair ``(P,)``.
        pair_war: War id per pair; ``NO_WAR`` (-1) for battles with no war.
        mean: Pooled mean weighted total per pair.
        draws: Pooled draws ``(N, P)``.
    """

    pair_general: np.ndarray
    pair_war: np.ndarray
    mean: np.ndarray
    draws: np.ndarray


@dataclass(frozen=True)
class PooledFit:
    """Per-general posterior summaries of a pooled (or single) fit.

    ``*_fmi`` are zero for a single fit. ``sd`` is ``sqrt(T)`` for a pooled
    fit and the ordinary posterior sd for a single one. ``war_draws`` is the
    ``(N, G)`` total-WAR draw matrix behind ``war_ci_*`` and
    ``p_above_next_rank``; row ``n`` is one posterior draw for every general,
    which the pairwise probability depends on. ``p_above_next_rank`` is NaN
    for the last-ranked general.

    ``mean_named_skill`` is the unweighted mean of raw (uncentred) skill over
    all generals in the design, every general carrying equal weight, averaged
    over rounds. ``mu_*_rel`` is ``mu_*`` minus that per-draw mean; it is the
    identified contrast to use for refit drift checks.
    """

    skill_mean: np.ndarray
    skill_median: np.ndarray
    skill_sd: np.ndarray
    ci95_lo: np.ndarray
    ci95_hi: np.ndarray
    ci90_lo: np.ndarray
    ci90_hi: np.ndarray
    skill_within: np.ndarray
    skill_between: np.ndarray
    skill_fmi: np.ndarray
    war_mean: np.ndarray
    war_sd: np.ndarray
    war_fmi: np.ndarray
    war_ci_lo: np.ndarray
    war_ci_hi: np.ndarray
    p_above_next_rank: np.ndarray
    war_draws: np.ndarray
    realised_mean: np.ndarray
    entry_xwar: np.ndarray
    entry_realised: np.ndarray
    e_model: np.ndarray
    e_rep: np.ndarray
    x_diff: np.ndarray
    skill_draws: np.ndarray
    beta_force_mean: float
    beta_force_sd: float
    beta_force_fmi: float
    score: np.ndarray
    rank: np.ndarray
    # Rubin-pooled summaries of the optional terms: name -> mean, sd_sqrt_T,
    # fmi, plus corr_beta_def_mu_unknown over the pooled draws.
    term_summaries: dict[str, dict[str, float]] = field(default_factory=dict)
    entry_weight: np.ndarray | None = None
    within_war: WithinWar | None = None
    mean_named_skill: float | None = None
    # Between-round variance B of the per-round beta_force means and the round
    # count m; the circularity check needs B / m, the Monte Carlo error of
    # the pooled mean. Zero and 1 for a single fit.
    beta_force_between: float = 0.0
    n_rounds: int = 1


def thin_draws(draws: PosteriorDraws, keep: int) -> PosteriorDraws:
    """Keep ``keep`` evenly spaced draws.

    Args:
        draws: Flattened draws.
        keep: How many to keep; at most the number available.

    Returns:
        The thinned draws.
    """
    n = draws.n_draws
    picks = np.linspace(0, n - 1, min(keep, n)).round().astype(int)
    return PosteriorDraws(
        skills=draws.skills[picks],
        side_scores=draws.side_scores[picks],
        beta_force=draws.beta_force[picks],
        beta_def=draws.beta_def[picks],
        c1=draws.c1[picks],
        c2=draws.c2[picks],
        sigma_skill=draws.sigma_skill[picks],
        x_diff=None if draws.x_diff is None else draws.x_diff[picks],
        beta_force_group=(
            None if draws.beta_force_group is None else draws.beta_force_group[picks]
        ),
        delta_water_air=None if draws.delta_water_air is None else draws.delta_water_air[picks],
        mu_unknown=None if draws.mu_unknown is None else draws.mu_unknown[picks],
        mu_subordinate=(None if draws.mu_subordinate is None else draws.mu_subordinate[picks]),
        mu_unattributed=(None if draws.mu_unattributed is None else draws.mu_unattributed[picks]),
    )


def reduce_draws(
    design: ModelDesign,
    draws: PosteriorDraws,
    x_diff: np.ndarray | None,
    replacement_percentile: float,
    aggregation: AggregationConfig,
    *,
    entry_weight: np.ndarray | None = None,
) -> RoundReduction:
    """Compute WAR on already-thinned draws and keep only the reductions.

    Args:
        design: The design.
        draws: Thinned draws of one fit.
        x_diff: The round's fixed ``x_A - x_B``, or None for the joint fit
            (whose draws carry their own).
        replacement_percentile: Replacement-level percentile.
        aggregation: How entries are weighted into totals; the weights are
            measured from ``design``.
        entry_weight: Per-entry weights to use instead (a refit variant passes
            the baseline's, keyed by battle).

    Returns:
        The reductions.

    Raises:
        ValueError: If neither ``x_diff`` nor the draws provide one.
    """
    effective = draws.x_diff if x_diff is None else x_diff
    if effective is None:
        raise ValueError("a joint-latent fit's draws must carry x_diff")
    weights = resolve_weights(design, aggregation, entry_weight)
    war = compute_war(
        design,
        draws.skills,
        draws.side_scores,
        effective,
        draws.force_slopes(design),
        draws.beta_def,
        draws.c1,
        draws.c2,
        replacement_percentile,
        weights,
    )
    mean_x = effective if effective.ndim == 1 else effective.mean(axis=0)
    term_draws: dict[str, np.ndarray] = {
        # Report-only cutpoint terms; the gap is what the prior's upper tail drives.
        "c1": draws.c1,
        "c2": draws.c2,
        "gap": draws.c2 - draws.c1,
    }
    if design.defender_term_used:
        term_draws["beta_def"] = draws.beta_def
    if draws.mu_unknown is not None:
        term_draws["mu_unknown"] = draws.mu_unknown
    if draws.mu_unattributed is not None:
        term_draws["mu_unattributed"] = draws.mu_unattributed
    if draws.mu_subordinate is not None:
        term_draws["mu_subordinate"] = draws.mu_subordinate
    general_mean_skill = draws.skills.mean(axis=1)
    for name in ("mu_unknown", "mu_unattributed", "mu_subordinate"):
        if name in term_draws:
            term_draws[f"{name}_rel"] = term_draws[name] - general_mean_skill
    if draws.delta_water_air is not None and draws.beta_force_group is not None:
        term_draws["delta_water_air"] = draws.delta_water_air
        term_draws["beta_water_air"] = draws.beta_force_group[:, 1]
    return RoundReduction(
        skills_c=centre_skills(draws.skills),
        total_xwar=war.total_xwar,
        beta_force=draws.beta_force,
        sigma_skill=draws.sigma_skill,
        entry_xwar=war.xwar_entry.mean(axis=0),
        entry_realised=war.realised_entry.mean(axis=0),
        e_model=war.e_model.mean(axis=0),
        e_rep=war.e_rep.mean(axis=0),
        x_diff=np.asarray(mean_x, dtype=float),
        total_realised=war.total_realised.mean(axis=0),
        term_draws=term_draws,
        entry_weight=weights,
        pair_totals=_pair_totals(design, war.xwar_entry, weights),
        mean_named_skill=float(draws.skills.mean()),
    )


def resolve_weights(
    design: ModelDesign, aggregation: AggregationConfig, entry_weight: np.ndarray | None
) -> np.ndarray:
    """The per-entry aggregation weights: the override, else measured from the design.

    Args:
        design: The design.
        aggregation: The aggregation config.
        entry_weight: An explicit override, or None.

    Returns:
        ``(n_entries,)`` weights.
    """
    if entry_weight is not None:
        return entry_weight
    comp = components(design).component_id if aggregation.scope == "component" else None
    return entry_weights(design, aggregation, component_id=comp)


def _pair_totals(design: ModelDesign, xwar_entry: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted xWAR per (general, war) pair per draw, ``(K, P)``."""
    pair_general, _, entry_pair = general_war_pairs(design)
    out = np.zeros((pair_general.shape[0], xwar_entry.shape[0]))
    np.add.at(out, entry_pair, (xwar_entry * weights[None, :]).T)
    return np.asarray(out.T)


def _term_summaries(reductions: Sequence[RoundReduction]) -> dict[str, dict[str, float]]:
    """Rubin-pool each optional term, and the defender/unknown-side correlation."""
    names = set.intersection(*(set(r.term_draws) for r in reductions)) if reductions else set()
    out: dict[str, dict[str, float]] = {}
    for name in sorted(names):
        result = rubin([r.term_draws[name][:, None] for r in reductions])
        mixed = mixture([r.term_draws[name][:, None] for r in reductions])
        lo, hi = widen_interval(mixed, result.total, _CI95)
        lo90, hi90 = widen_interval(mixed, result.total, _CI90)
        out[name] = {
            "mean": float(result.mean[0]),
            "sd_sqrt_T": float(result.sd[0]),
            "fmi": float(result.fmi[0]),
            "q025": float(lo[0]),
            "q975": float(hi[0]),
            "q05": float(lo90[0]),
            "q95": float(hi90[0]),
        }
    if "c1" in names:
        # c1 trades off against the slope (a steeper slope stretches eta) and
        # against the skill scale, so these say how separately it is identified.
        # Thinned to the same K per round as the term draws, so rows align.
        pooled_c1 = mixture([r.term_draws["c1"][:, None] for r in reductions])[:, 0]
        for key, attr in (
            ("corr_with_sigma_skill", "sigma_skill"),
            ("corr_with_beta_force", "beta_force"),
        ):
            other = mixture([getattr(r, attr)[:, None] for r in reductions])[:, 0]
            corr = np.corrcoef(pooled_c1, other)[0, 1] if pooled_c1.size > 1 else np.nan
            out["c1"][key] = float(corr)
    if {"beta_def", "mu_unknown"} <= names:
        # A defender edge and an unknown-side level can absorb the same shift,
        # so their correlation says how separately the data identifies them.
        pooled_def = mixture([r.term_draws["beta_def"][:, None] for r in reductions])[:, 0]
        pooled_mu = mixture([r.term_draws["mu_unknown"][:, None] for r in reductions])[:, 0]
        corr = np.corrcoef(pooled_def, pooled_mu)[0, 1] if pooled_def.size > 1 else np.nan
        out["beta_def"]["corr_with_mu_unknown"] = float(corr)
    if {"beta_def", "mu_subordinate"} <= names:
        # Same diagnostic as above for the subordinate level; mu_subordinate
        # rising towards the named skills is the sign w_sup is set too low.
        pooled_def = mixture([r.term_draws["beta_def"][:, None] for r in reductions])[:, 0]
        pooled_sub = mixture([r.term_draws["mu_subordinate"][:, None] for r in reductions])[:, 0]
        corr = np.corrcoef(pooled_def, pooled_sub)[0, 1] if pooled_def.size > 1 else np.nan
        out["beta_def"]["corr_with_mu_subordinate"] = float(corr)
    if {"beta_def", "mu_unattributed"} <= names:
        pooled_def = mixture([r.term_draws["beta_def"][:, None] for r in reductions])[:, 0]
        pooled_una = mixture([r.term_draws["mu_unattributed"][:, None] for r in reductions])[:, 0]
        corr = np.corrcoef(pooled_def, pooled_una)[0, 1] if pooled_def.size > 1 else np.nan
        out["beta_def"]["corr_with_mu_unattributed"] = float(corr)
    return out


def _mean_named_skill(reductions: Sequence[RoundReduction]) -> float | None:
    """Mean over rounds of each round's mean raw named-general skill."""
    values = [r.mean_named_skill for r in reductions if r.mean_named_skill is not None]
    return float(np.mean(values)) if values else None


def _mean_of(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Elementwise mean over rounds (every round contributes equally)."""
    return np.asarray(np.mean(np.stack(arrays), axis=0))


def _score(rank_by: str, skill_mean: np.ndarray, war_mean: np.ndarray) -> np.ndarray:
    return skill_mean if rank_by == "skill_mean" else war_mean


def adjacent_order_probability(war_draws: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """P(WAR_i > WAR_j) per general, j the general ranked immediately below.

    The comparison is made draw by draw, so correlation between generals
    (shared replacement level, shared battles) is respected; the draws must
    therefore be aligned, row ``n`` being one posterior draw for everyone.

    Args:
        war_draws: Total WAR draws ``(N, G)``.
        rank: Stored rank per general ``(G,)``, 1 is best.

    Returns:
        ``(G,)`` probabilities, NaN for the last-ranked general.
    """
    n_generals = war_draws.shape[1]
    out = np.full(n_generals, np.nan)
    order = np.argsort(rank, kind="stable")
    for upper, lower in zip(order[:-1], order[1:], strict=True):
        out[upper] = float(np.mean(war_draws[:, upper] > war_draws[:, lower]))
    return out


def pool_reductions(
    design: ModelDesign, reductions: Sequence[RoundReduction], rank_by: str
) -> PooledFit:
    """Pool rounds: mixture draws, Rubin variance, widened intervals, ranks.

    Args:
        design: The design.
        reductions: One per imputed round.
        rank_by: ``total_war`` or ``skill_mean``.

    Returns:
        The pooled summaries.
    """
    skills_by_round = [r.skills_c for r in reductions]
    war_by_round = [r.total_xwar for r in reductions]
    beta_by_round = [r.beta_force[:, None] for r in reductions]
    pooled = mixture(skills_by_round)
    skill_rubin = rubin(skills_by_round)
    war_rubin = rubin(war_by_round)
    beta_rubin = rubin(beta_by_round)
    lo95, hi95 = widen_interval(pooled, skill_rubin.total, _CI95)
    lo90, hi90 = widen_interval(pooled, skill_rubin.total, _CI90)
    skill_mean = pooled.mean(axis=0)
    war_mean = war_rubin.mean
    score = _score(rank_by, skill_mean, war_mean)
    rank = rank_descending(design.general_ids, score)
    # Same evenly spaced picks as the skill mixture, so row n is one draw for all.
    war_pooled = mixture(war_by_round)
    war_lo, war_hi = widen_interval(war_pooled, war_rubin.total, _CI95)
    return PooledFit(
        skill_mean=skill_mean,
        skill_median=np.median(pooled, axis=0),
        skill_sd=skill_rubin.sd,
        ci95_lo=lo95,
        ci95_hi=hi95,
        ci90_lo=lo90,
        ci90_hi=hi90,
        skill_within=skill_rubin.within,
        skill_between=skill_rubin.between,
        skill_fmi=skill_rubin.fmi,
        war_mean=war_mean,
        war_sd=war_rubin.sd,
        war_fmi=war_rubin.fmi,
        war_ci_lo=war_lo,
        war_ci_hi=war_hi,
        p_above_next_rank=adjacent_order_probability(war_pooled, rank),
        war_draws=war_pooled,
        realised_mean=_mean_of([r.total_realised for r in reductions]),
        entry_xwar=_mean_of([r.entry_xwar for r in reductions]),
        entry_realised=_mean_of([r.entry_realised for r in reductions]),
        e_model=_mean_of([r.e_model for r in reductions]),
        e_rep=_mean_of([r.e_rep for r in reductions]),
        x_diff=np.median(np.stack([r.x_diff for r in reductions]), axis=0),
        skill_draws=pooled,
        beta_force_mean=float(beta_rubin.mean[0]),
        beta_force_sd=float(beta_rubin.sd[0]),
        beta_force_fmi=float(beta_rubin.fmi[0]),
        beta_force_between=float(beta_rubin.between[0]),
        n_rounds=len(reductions),
        score=score,
        rank=rank,
        term_summaries=_term_summaries(reductions),
        entry_weight=reductions[0].entry_weight,
        within_war=_pooled_within_war(design, reductions),
        mean_named_skill=_mean_named_skill(reductions),
    )


def _within_war(design: ModelDesign, mean: np.ndarray, draws: np.ndarray) -> WithinWar:
    """The per-pair means and draws with their general and war labels."""
    pair_general, pair_war, _ = general_war_pairs(design)
    return WithinWar(pair_general, pair_war, mean, draws)


def _pooled_within_war(
    design: ModelDesign, reductions: Sequence[RoundReduction]
) -> WithinWar | None:
    """Pool the per-pair weighted totals with the mixture; None if any round lacks them."""
    by_round = [r.pair_totals for r in reductions if r.pair_totals is not None]
    if not by_round or len(by_round) != len(reductions):
        return None
    return _within_war(design, rubin(by_round).mean, mixture(by_round))


def summarise_single(design: ModelDesign, reduction: RoundReduction, rank_by: str) -> PooledFit:
    """The same summaries for a single fit (the joint latent comparator).

    Args:
        design: The design.
        reduction: The fit's reduction.
        rank_by: ``total_war`` or ``skill_mean``.

    Returns:
        Summaries with plain posterior sds, zero FMI and ordinary quantile
        intervals.
    """
    skills = reduction.skills_c
    war = reduction.total_xwar
    q = np.percentile(skills, [2.5, 97.5, 5.0, 95.0], axis=0)
    skill_mean = skills.mean(axis=0)
    war_mean = war.mean(axis=0)
    score = _score(rank_by, skill_mean, war_mean)
    zeros = np.zeros_like(skill_mean)
    rank = rank_descending(design.general_ids, score)
    war_q = np.percentile(war, [2.5, 97.5], axis=0)
    return PooledFit(
        skill_mean=skill_mean,
        skill_median=np.median(skills, axis=0),
        skill_sd=skills.std(axis=0, ddof=1),
        ci95_lo=q[0],
        ci95_hi=q[1],
        ci90_lo=q[2],
        ci90_hi=q[3],
        skill_within=skills.var(axis=0, ddof=1),
        skill_between=zeros,
        skill_fmi=zeros,
        war_mean=war_mean,
        war_sd=war.std(axis=0, ddof=1),
        war_fmi=zeros,
        war_ci_lo=war_q[0],
        war_ci_hi=war_q[1],
        p_above_next_rank=adjacent_order_probability(war, rank),
        war_draws=war,
        realised_mean=reduction.total_realised,
        entry_xwar=reduction.entry_xwar,
        entry_realised=reduction.entry_realised,
        e_model=reduction.e_model,
        e_rep=reduction.e_rep,
        x_diff=reduction.x_diff,
        skill_draws=skills,
        beta_force_mean=float(reduction.beta_force.mean()),
        beta_force_sd=float(reduction.beta_force.std(ddof=1)),
        beta_force_fmi=0.0,
        score=score,
        rank=rank,
        term_summaries=_term_summaries([reduction]),
        mean_named_skill=_mean_named_skill([reduction]),
        entry_weight=reduction.entry_weight,
        within_war=(
            None
            if reduction.pair_totals is None
            else _within_war(design, reduction.pair_totals.mean(axis=0), reduction.pair_totals)
        ),
    )


def assert_decomposition(design: ModelDesign, fit: PooledFit) -> float:
    """Check that each general's total WAR equals the weighted sum of their entries.

    Args:
        design: The design.
        fit: The pooled summaries.

    Returns:
        The largest absolute discrepancy.

    Raises:
        RuntimeError: If it exceeds :data:`DECOMPOSITION_TOLERANCE`; the
            report gate ``war_decomposition_reconciles`` would fail on the
            written rows.
    """
    sums = np.zeros(design.n_generals)
    weight = 1.0 if fit.entry_weight is None else fit.entry_weight
    np.add.at(sums, design.cmd_general, fit.entry_xwar * weight)
    worst = float(np.max(np.abs(sums - fit.war_mean))) if sums.size else 0.0
    if worst > DECOMPOSITION_TOLERANCE:
        raise RuntimeError(
            f"total_war differs from the weighted sum of war_contribution by {worst:.3g}: "
            "the per-entry and per-general means are not over the same draws"
        )
    return worst
