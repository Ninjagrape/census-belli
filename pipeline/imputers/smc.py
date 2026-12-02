"""Outcome-model-compatible imputation by rejection (SMC-FCS, one pass).

The default imputation model uses the outcome as a covariate (``beta_out``).
Its imputed log force ratio given the outcome is then a constant shift whatever
the two commanders' skills, but the outcome model is ``eta = S_A - S_B +
beta_force x_diff + beta_def d_diff``: a favourite's win needs little troop
advantage and an upset a lot. The downstream fit sees a diluted conditional
force effect. Substantive-model-compatible imputation (Bartlett, Seaman, White
and Carpenter 2015) draws each battle's troops from

    p(y | covariates, reconcile likelihood) * P(outcome | y, theta)

with theta the outcome model's parameters. Proposals come from the covariate
model's own conditional draw (prior times reconcile likelihood); the target
divides by the proposal, leaving the outcome probability, which is at most one,
so accepting with that probability is exact rejection sampling (envelope 1).

The outcome model's parameters for round ``j`` are one posterior draw of a fit
made before drawing (:mod:`pipeline.imputers.smc_theta`). Everything here maps
that fit onto the impute design by ``side_id`` and ``battle_id``, never by
array position: the two designs order their sides differently.

Acceptance uses exactly the model's likelihood: ``eta`` from
:func:`pipeline.modelers.ordinal.linear_predictor` with the battle's own force
slope (water and air battles differ), interval probability over
``k_lo..k_hi`` floored at ``PROB_FLOOR``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from scipy.linalg import solve_triangular

from pipeline.imputers.bounds import condition_on_bounds, excess_inverse_means
from pipeline.imputers.conditional import (
    SMC_ACCEPT_STREAM,
    SMC_THETA_STREAM,
    PosteriorSamples,
    RoundContext,
    bound_z,
    select_theta_indices,
)
from pipeline.imputers.design import BattleBlock, ImputeDesign
from pipeline.modelers.design import outcome_digest, structural_hash
from pipeline.modelers.ordinal import PROB_FLOOR, interval_probability, linear_predictor
from pipeline.modelers.records import ModelDesign

if TYPE_CHECKING:  # pragma: no cover - for type checking only
    from pipeline.modelers.model import PosteriorDraws

__all__ = [
    "DEFAULT_BATCH",
    "DEFAULT_MAX_TRIES",
    "OutcomeDraws",
    "SmcBattle",
    "SmcPlan",
    "SmcStats",
    "acceptance_probability",
    "build_smc_plan",
    "draw_accepted",
    "marginal_proposer",
]

logger = structlog.get_logger()

DEFAULT_MAX_TRIES = 2000
# Proposals drawn per vectorised step. Candidates are exchangeable, so taking
# the first accepted one of a batch is the same as drawing them one at a time.
DEFAULT_BATCH = 64


@dataclass
class SmcStats:
    """Acceptance counters over every battle of every round.

    Attributes:
        battle_rounds: Battle-round draws made.
        tries: Proposals drawn in total.
        cap_hits: Battle-rounds that reached the try cap (SIR fallback).
        cap_hit_battles: Cap hits per battle id.
        cap_entropies: Weight entropy (nats) of each fallback.
    """

    battle_rounds: int = 0
    tries: int = 0
    cap_hits: int = 0
    cap_hit_battles: dict[int, int] = field(default_factory=dict)
    cap_entropies: list[float] = field(default_factory=list)

    @classmethod
    def empty(cls) -> SmcStats:
        """A fresh, all-zero counter."""
        return cls()

    @property
    def cap_hit_rate(self) -> float:
        """Share of battle-round draws that hit the cap."""
        return self.cap_hits / self.battle_rounds if self.battle_rounds else 0.0

    def summary(self, n_battles: int) -> dict[str, Any]:
        """A JSON-serialisable summary for diagnostics and the gate report.

        Args:
            n_battles: Battles in the plan, the denominator of the battle rate.

        Returns:
            Counts and rates.
        """
        return {
            "battle_rounds": self.battle_rounds,
            "mean_tries": self.tries / self.battle_rounds if self.battle_rounds else 0.0,
            "cap_hit_count": self.cap_hits,
            "cap_hit_rate": self.cap_hit_rate,
            "cap_hit_battles": len(self.cap_hit_battles),
            "cap_hit_battle_rate": len(self.cap_hit_battles) / n_battles if n_battles else 0.0,
            "cap_hit_battle_ids": sorted(self.cap_hit_battles),
            "mean_cap_weight_entropy": (
                float(np.mean(self.cap_entropies)) if self.cap_entropies else None
            ),
        }


@dataclass(frozen=True)
class OutcomeDraws:
    """The outcome model's posterior draws, in the model design's own indexing.

    Attributes:
        design: The design the fit used.
        side_scores: ``(T, n_sides)`` from :func:`assemble_side_scores`.
        force: Force slope, ``(T,)`` or ``(T, n_battles)`` (water/air differ).
        beta_def: ``(T,)``.
        c1: ``(T,)``.
        c2: ``(T,)``.
        sort_key: ``(T,)`` the draws are stratified on, the land force slope.
    """

    design: ModelDesign
    side_scores: np.ndarray
    force: np.ndarray
    beta_def: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    sort_key: np.ndarray

    @classmethod
    def from_draws(cls, design: ModelDesign, draws: PosteriorDraws) -> OutcomeDraws:
        """Collect what acceptance reads from a fit's flattened draws.

        Args:
            design: The design the fit used.
            draws: Its flattened draws.

        Returns:
            The container.
        """
        return cls(
            design=design,
            side_scores=draws.side_scores,
            force=np.asarray(draws.force_slopes(design)),
            beta_def=draws.beta_def,
            c1=draws.c1,
            c2=draws.c2,
            sort_key=draws.beta_force,
        )

    @property
    def n_draws(self) -> int:
        """Number of posterior draws."""
        return int(self.side_scores.shape[0])

    def force_for(self, t: int, battle: int) -> float:
        """The force slope battle ``battle`` uses in draw ``t``."""
        row = self.force[t]
        return float(row if row.ndim == 0 else row[battle])


@dataclass(frozen=True)
class SmcBattle:
    """One battle that is both in the impute design and the model design.

    Attributes:
        battle_id: The battle.
        block: Index into ``ImputeDesign.battles``.
        model_battle: Index into the model design's battles.
        side_a: Model side index of A.
        side_b: Model side index of B.
        members_a: Positions, within the impute block's rows, of A's member
            sides (several for a merged camp).
        members_b: The same for B.
        k_lo: Lowest outcome level compatible with the record (A's view).
        k_hi: Highest.
        defender_diff: ``d_A - d_B``.
    """

    battle_id: int
    block: int
    model_battle: int
    side_a: int
    side_b: int
    members_a: np.ndarray
    members_b: np.ndarray
    k_lo: int
    k_hi: int
    defender_diff: float


def acceptance_probability(
    battle: SmcBattle, y: np.ndarray, outcome: OutcomeDraws, t: int
) -> np.ndarray:
    """``P(k_lo..k_hi | eta(y), c1, c2)`` for each candidate, floored like the model.

    Args:
        battle: The battle.
        y: ``(m, n)`` candidate log troops for the battle's impute sides, the
            MNAR delta already applied.
        outcome: The outcome model's draws.
        t: The posterior draw to use.

    Returns:
        ``(m,)`` probabilities in ``[PROB_FLOOR, 1]``.
    """
    x_a = np.logaddexp.reduce(y[:, battle.members_a], axis=1)
    x_b = np.logaddexp.reduce(y[:, battle.members_b], axis=1)
    eta = linear_predictor(
        np.array([battle.side_a]),
        np.array([battle.side_b]),
        outcome.side_scores[t],
        x_a - x_b,
        np.array([battle.defender_diff]),
        outcome.force_for(t, battle.model_battle),
        float(outcome.beta_def[t]),
    )
    m = len(y)
    prob = interval_probability(
        eta,
        np.full(m, battle.k_lo, dtype=np.int64),
        np.full(m, battle.k_hi, dtype=np.int64),
        float(outcome.c1[t]),
        float(outcome.c2[t]),
    )
    return np.asarray(np.maximum(prob, PROB_FLOOR))


def _weight_entropy(weights: np.ndarray) -> float:
    """Shannon entropy (nats) of normalised weights."""
    positive = weights[weights > 0]
    return float(-(positive * np.log(positive)).sum())


# Draws ``m`` candidate side vectors (MNAR delta included), shape ``(m, n)``.
Proposer = Callable[[int], np.ndarray]


def accept_from(
    battle: SmcBattle,
    propose: Proposer,
    rng: np.random.Generator,
    outcome: OutcomeDraws,
    t: int,
    stats: SmcStats,
    *,
    max_tries: int = DEFAULT_MAX_TRIES,
    batch: int = DEFAULT_BATCH,
) -> np.ndarray:
    """Rejection-sample one battle's side vector from a proposal, with a SIR fallback.

    Candidates are accepted with ``P(outcome | eta(candidate), theta_t)``. At the
    cap the result is one candidate chosen by sampling importance resampling over
    all those tried, weighted by their acceptance probability.

    Args:
        battle: The battle.
        propose: Draws ``m`` candidates as an ``(m, n)`` array; it may use ``rng``.
        rng: The acceptance generator.
        outcome: The outcome model's draws.
        t: The posterior draw this round uses.
        stats: Counters to update.
        max_tries: Proposal cap.
        batch: Proposals per vectorised step.

    Returns:
        The accepted vector, shape ``(n,)``.
    """
    tried: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    used = 0
    stats.battle_rounds += 1
    while used < max_tries:
        m = min(batch, max_tries - used)
        candidates = propose(m)
        p = acceptance_probability(battle, candidates, outcome, t)
        accepted = np.flatnonzero(rng.uniform(size=m) < p)
        if accepted.size:
            first = int(accepted[0])
            stats.tries += used + first + 1
            return np.asarray(candidates[first])
        tried.append(candidates)
        probs.append(p)
        used += m
    stats.tries += used
    stats.cap_hits += 1
    stats.cap_hit_battles[battle.battle_id] = stats.cap_hit_battles.get(battle.battle_id, 0) + 1
    weights = np.concatenate(probs)
    weights = weights / weights.sum()
    entropy = _weight_entropy(weights)
    stats.cap_entropies.append(entropy)
    logger.warning(
        "impute_smc_cap_hit",
        battle_id=battle.battle_id,
        tries=used,
        weight_entropy=round(entropy, 4),
        effective_n=round(float(1.0 / np.sum(weights**2)), 2),
    )
    pick = int(rng.choice(len(weights), p=weights))
    return np.asarray(np.concatenate(tried)[pick])


def draw_accepted(
    battle: SmcBattle,
    mean: np.ndarray,
    chol: np.ndarray,
    shift: np.ndarray,
    rng: np.random.Generator,
    outcome: OutcomeDraws,
    t: int,
    stats: SmcStats,
    *,
    max_tries: int = DEFAULT_MAX_TRIES,
    batch: int = DEFAULT_BATCH,
) -> np.ndarray:
    """Draw one battle's side vector from a fixed Gaussian proposal, outcome-conditioned.

    The proposal is one conditional Gaussian (fixed ``mean`` and precision factor)
    plus the MNAR delta, which goes in before acceptance so the outcome sees the
    shifted sides. The rounds themselves use :func:`marginal_proposer`; this
    fixed-parameter form is the exactness reference for the acceptance step.

    Args:
        battle: The battle.
        mean: Conditional posterior mean of its impute sides.
        chol: Cholesky factor of the conditional precision (see
            :func:`pipeline.imputers.conditional.battle_posterior`).
        shift: MNAR delta per impute side of the battle.
        rng: The acceptance generator.
        outcome: The outcome model's draws.
        t: The posterior draw this round uses.
        stats: Counters to update.
        max_tries: Proposal cap.
        batch: Proposals per vectorised step.

    Returns:
        The accepted vector, shape ``(n,)``, delta included.
    """
    n = len(mean)

    def propose(m: int) -> np.ndarray:
        noise = solve_triangular(chol.T, rng.standard_normal((n, m)), lower=False)
        return np.asarray((mean[:, None] + noise).T + shift[None, :])

    return accept_from(battle, propose, rng, outcome, t, stats, max_tries=max_tries, batch=batch)


@dataclass(frozen=True)
class _RandomStatic:
    """One random-effect block's per-battle indices, fixed across rounds."""

    seen_index: np.ndarray
    unseen: np.ndarray
    unseen_slot: np.ndarray
    n_unseen: int


@dataclass(frozen=True)
class _BattleStatic:
    """Everything of a battle's proposal that does not change from round to round."""

    rows: np.ndarray
    era: np.ndarray
    categorical: tuple[tuple[str, np.ndarray], ...]
    polity: _RandomStatic
    commander: _RandomStatic
    obs_local: np.ndarray
    obs_grid: tuple[np.ndarray, np.ndarray]


def _random_static(index: np.ndarray, full_index: np.ndarray, rows: np.ndarray) -> _RandomStatic:
    """Which sides of a battle have an unseen level, and which unseen level each shares."""
    idx = index[rows]
    unseen = idx < 0
    levels, slot = np.unique(full_index[rows][unseen], return_inverse=True)
    unseen_slot = np.zeros(len(rows), dtype=np.int64)
    unseen_slot[unseen] = slot
    return _RandomStatic(np.maximum(idx, 0), unseen, unseen_slot, int(len(levels)))


def _battle_static(design: ImputeDesign, block: BattleBlock) -> _BattleStatic:
    """Index one battle's sides into the posterior arrays, once."""
    rows = block.rows
    obs = block.obs_local
    return _BattleStatic(
        rows=rows,
        era=design.era_index[rows],
        categorical=tuple(
            (name, cat.index[rows])
            for name, cat in (
                ("beta_out", design.outcome),
                ("beta_type", design.battle_type),
                ("beta_def", design.defender),
            )
        ),
        polity=_random_static(design.polity.index, design.polity.full_index, rows),
        commander=_random_static(design.commander.index, design.commander.full_index, rows),
        obs_local=obs,
        obs_grid=(obs[:, None], obs[None, :]),
    )


def _random_effects(
    samples: np.ndarray | None,
    tau: np.ndarray | None,
    static: _RandomStatic,
    f: np.ndarray,
    rng: np.random.Generator,
    *,
    integrate_unseen: bool = False,
) -> np.ndarray | float:
    """Per-candidate random effect of each side: the draw's effect, or a fresh prior draw.

    A level the covariate fit never saw has no posterior; each candidate draws it
    from ``N(0, tau_f^2)``, shared by the battle's sides with that level. With
    ``integrate_unseen`` the effect is left at zero instead and the caller adds
    ``tau_f^2`` to the battle's prior covariance (a bound battle).
    """
    if samples is None or tau is None:
        return 0.0
    effect = samples[f[:, None], static.seen_index[None, :]]
    if integrate_unseen:
        return np.asarray(np.where(static.unseen[None, :], 0.0, effect))
    if static.n_unseen:
        fresh = tau[f][:, None] * rng.standard_normal((len(f), static.n_unseen))
        effect = np.where(static.unseen[None, :], fresh[:, static.unseen_slot], effect)
    return np.asarray(effect)


def marginal_proposer(
    static: _BattleStatic,
    block: BattleBlock,
    post: PosteriorSamples,
    ctx: RoundContext,
    shift: np.ndarray,
    rng: np.random.Generator,
) -> Proposer:
    """Candidates from the battle's covariate-model marginal, outcome-blind.

    This is the distribution the outcome-model fit used as its ``x_diff`` prior
    (moment-matched over :func:`pipeline.imputers.conditional.covariate_draws`):
    parameters averaged over the covariate posterior, not fixed at one draw. Each
    candidate takes a fresh posterior draw index ``f`` (all fixed effects and the
    seen levels' random effects from that draw), fresh effects for unseen polity
    and commander levels from ``tau_p[f]`` and ``tau_c[f]``, then the conditional
    Gaussian of the battle effect, residual and reconcile likelihood given those,
    with the round's reconcile ``theta_shift``.

    Why not the round's own draw: its unseen-level effects are fixed before any
    acceptance, so only the residual (about 20% of the force-difference variance
    when random-effect variance dominates sigma) would be proposed. Acceptance
    would then act on 20% of the prior the outcome model assumed, and the rest,
    outcome-free, would never be pulled by the outcome. That halved the rounds'
    mean force difference given the outcome (pooled beta_force 0.54 against theta 0.78).

    Decision: unseen levels are drawn independently per battle and per candidate,
    as the theta fit's independent-battle prior treats them. One unseen commander in
    several missing battles therefore no longer shares one draw within a round.

    Args:
        static: The battle's round-invariant indices.
        block: The battle's impute block (likelihood).
        post: The covariate model's pooled posterior.
        ctx: The round's context, for its reconcile shift of the means and theta.
        shift: MNAR delta of the battle's sides.
        rng: The acceptance generator (every random number the proposal uses).

    Returns:
        A function drawing ``m`` candidates, shape ``(m, n)``, delta included.
    """
    n = len(static.rows)
    n_total = len(post.tau_b)
    eye = np.eye(n)[None]
    m_lik = block.m_lik
    if block.shift_loading is not None and ctx.theta_shift is not None:
        m_lik = m_lik + block.shift_loading @ ctx.theta_shift
    era_shift = None if ctx.era_shift is None else ctx.era_shift[static.rows]
    categorical = {
        "beta_out": post.beta_out,
        "beta_type": post.beta_type,
        "beta_def": post.beta_def,
    }
    # A bound battle integrates its unseen effects and conditions on its bounds
    # (see pipeline.imputers.bounds); every other battle takes the plain path, with
    # its random-number use unchanged.
    bound_rows = block.bounds
    round_bound = ctx.bound
    bounded = bound_rows is not None and round_bound is not None
    if bound_rows is not None and round_bound is not None:
        bound_z_row = bound_z(block, ctx.theta_shift)
        inv_nu = excess_inverse_means(bound_rows, round_bound.nu)
    same_polity = _same_unseen(static.polity)
    same_commander = _same_unseen(static.commander)

    def propose(m: int) -> np.ndarray:
        f = rng.integers(0, n_total, size=m)
        mu = post.a_era[f[:, None], static.era[None, :]]
        for name, index in static.categorical:
            samples = categorical[name]
            if samples is not None:
                mu = mu + samples[f[:, None], index[None, :]]
        mu = mu + _random_effects(
            post.v_polity, post.tau_p, static.polity, f, rng, integrate_unseen=bounded
        )
        mu = mu + _random_effects(
            post.c_cmd, post.tau_c, static.commander, f, rng, integrate_unseen=bounded
        )
        if era_shift is not None:
            mu = mu + era_shift[None, :]
        sigma_sq = (post.sigma[f] ** 2)[:, None, None]
        tau_sq = (post.tau_b[f] ** 2)[:, None, None]
        if bounded:
            cov = sigma_sq * eye + tau_sq + _unseen_variance(post.tau_p, f, same_polity)
            cov = cov + _unseen_variance(post.tau_c, f, same_commander)
            prior_precision = np.linalg.inv(cov)
        else:
            # Sherman-Morrison inverse of sigma^2 I + tau^2 J, as battle_posterior has it.
            prior_precision = (eye - tau_sq / (sigma_sq + n * tau_sq)) / sigma_sq
        precision = prior_precision
        rhs = np.einsum("mij,mj->mi", prior_precision, mu)
        if len(static.obs_local):
            precision = prior_precision.copy()
            precision[:, static.obs_grid[0], static.obs_grid[1]] += block.precision
            rhs[:, static.obs_local] += block.precision @ m_lik
        mean = np.linalg.solve(precision, rhs[..., None])[..., 0]
        if bound_rows is not None and round_bound is not None:
            mean, precision, _, counts = condition_on_bounds(
                mean, precision, bound_rows, bound_z_row, inv_nu, rng
            )
            if round_bound.diagnostics is not None:
                round_bound.diagnostics.record_sampler(tuple(bound_rows.side_ids), counts)
        chol = np.linalg.cholesky(precision)
        z = rng.standard_normal((m, n, 1))
        noise = np.linalg.solve(chol.transpose(0, 2, 1), z)[..., 0]
        return np.asarray(mean + noise + shift[None, :])

    return propose


def _same_unseen(static: _RandomStatic) -> np.ndarray:
    """``(n, n)`` indicator: both sides carry the same level the covariate fit never saw."""
    unseen = static.unseen
    same = static.unseen_slot[:, None] == static.unseen_slot[None, :]
    return np.asarray(same & unseen[:, None] & unseen[None, :], dtype=float)


def _unseen_variance(tau: np.ndarray | None, f: np.ndarray, same: np.ndarray) -> np.ndarray | float:
    """Per-candidate covariance an unseen block adds: ``tau_f^2`` on sides sharing a level."""
    if tau is None:
        return 0.0
    return np.asarray((tau[f] ** 2)[:, None, None] * same[None])


@dataclass(frozen=True)
class SmcPlan:
    """Everything the rounds need to condition on the outcome model.

    Attributes:
        battles: Battles drawn by rejection (in both designs).
        outcome: The outcome model's draws.
        theta_index: Per round, the outcome-model draw it uses.
        design_hash: The model design's structural hash, stored with the rounds.
        outcome_digest: Digest of the model design's outcome bounds and force
            groups, stored with the rounds (the model stage warns on mismatch).
        params_digest: Digest of the model parameters (priors, sampler) the
            outcome-model fit used, or None; stored likewise.
        priors_digest: Digest of the priors alone (no sampler), or None.
        max_tries: Proposal cap per battle per round.
        batch: Proposals per vectorised step.
    """

    battles: tuple[SmcBattle, ...]
    outcome: OutcomeDraws
    theta_index: tuple[int, ...]
    design_hash: str
    outcome_digest: str = ""
    params_digest: str | None = None
    priors_digest: str | None = None
    max_tries: int = DEFAULT_MAX_TRIES
    batch: int = DEFAULT_BATCH
    _static: dict[int, _BattleStatic] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def new_stats(self) -> SmcStats:
        """A fresh counter for one run of rounds."""
        return SmcStats.empty()

    def covered_rows(self, design: ImputeDesign) -> np.ndarray:
        """Boolean per impute side: whether its battle is drawn by rejection."""
        covered = np.zeros(design.n_sides, dtype=bool)
        for battle in self.battles:
            covered[design.battles[battle.block].rows] = True
        return covered

    def redraw_round(
        self,
        design: ImputeDesign,
        post: PosteriorSamples,
        values: np.ndarray,
        ctx: RoundContext,
        j: int,
        seed: int,
        shift: np.ndarray,
        stats: SmcStats,
    ) -> None:
        """Replace one round's plan battles by their accepted vectors, in place.

        Candidates come from each battle's covariate marginal
        (:func:`marginal_proposer`), not from the round's own posterior draw, so
        they match the prior the outcome-model fit used. The acceptance generator
        is its own stream, ``[seed, j, SMC_ACCEPT_STREAM]``, and supplies every
        number the proposals use, so the covariate draws every other battle keeps
        are unchanged.

        Args:
            design: The impute design.
            post: The covariate model's pooled posterior.
            values: The round's plain draw, ``(n_sides,)``; modified in place.
            ctx: The round's conditioning parameters (reconcile shift only).
            j: Round index.
            seed: Base seed.
            shift: MNAR delta per impute side (zero where it does not apply).
            stats: Counters to update.
        """
        rng = np.random.default_rng([seed, j, SMC_ACCEPT_STREAM])
        t = self.theta_index[j]
        for battle in self.battles:
            block = design.battles[battle.block]
            static = self._static.get(battle.block)
            if static is None:
                static = self._static[battle.block] = _battle_static(design, block)
            propose = marginal_proposer(static, block, post, ctx, shift[block.rows], rng)
            values[block.rows] = accept_from(
                battle,
                propose,
                rng,
                self.outcome,
                t,
                stats,
                max_tries=self.max_tries,
                batch=self.batch,
            )


def build_smc_plan(
    design: ImputeDesign,
    model_design: ModelDesign,
    outcome: OutcomeDraws,
    *,
    n_rounds: int,
    seed: int,
    max_tries: int = DEFAULT_MAX_TRIES,
    batch: int = DEFAULT_BATCH,
    params_digest: str | None = None,
    priors_digest: str | None = None,
) -> SmcPlan:
    """Join the impute design to the model design by battle and side id.

    Battles the model design excludes are simply absent from the plan and keep
    the plain covariate draw.

    Args:
        design: The impute design.
        model_design: The design the outcome model was fitted on.
        outcome: Its draws.
        n_rounds: Rounds to draw.
        seed: Base seed; the outcome-model draw per round is a stratified
            choice on its own stream (``SMC_THETA_STREAM``).
        max_tries: Proposal cap.
        batch: Proposals per step.
        params_digest: :func:`pipeline.modelers.config.model_params_digest` of
            the outcome-model fit, stored with the plan.
        priors_digest: :func:`pipeline.modelers.config.model_priors_digest`, stored likewise.

    Returns:
        The plan.

    Raises:
        ValueError: If a model-design battle is not in the impute design, or
            is but one of its sides is not in that battle's block (the inputs
            disagree). A battle left out would silently keep the plain draw.
    """
    block_of_battle = {int(b.battle_id): i for i, b in enumerate(design.battles)}
    absent = [int(b) for b in model_design.battle_ids if int(b) not in block_of_battle]
    if absent:
        raise ValueError(
            f"{len(absent)} model-design battles are not in the impute design "
            f"(first ids {absent[:5]}): the two were built from different data"
        )
    row_of_side = {int(s): i for i, s in enumerate(design.side_ids)}
    battles: list[SmcBattle] = []
    for mb in range(model_design.n_battles):
        battle_id = int(model_design.battle_ids[mb])
        block_index = block_of_battle[battle_id]
        rows = design.battles[block_index].rows
        pos_of_row = {int(r): i for i, r in enumerate(rows)}
        camps: list[np.ndarray] = []
        side_index = (int(model_design.side_a[mb]), int(model_design.side_b[mb]))
        for s in side_index:
            try:
                camps.append(
                    np.array(
                        [pos_of_row[row_of_side[int(m)]] for m in model_design.side_members[s]],
                        dtype=np.int64,
                    )
                )
            except KeyError as exc:
                raise ValueError(
                    f"battle {battle_id}: model side {model_design.side_ids[s]} has a member "
                    f"({exc.args[0]}) that is not a side of that battle in the impute design"
                ) from exc
        battles.append(
            SmcBattle(
                battle_id=battle_id,
                block=block_index,
                model_battle=mb,
                side_a=side_index[0],
                side_b=side_index[1],
                members_a=camps[0],
                members_b=camps[1],
                k_lo=int(model_design.k_lo[mb]),
                k_hi=int(model_design.k_hi[mb]),
                defender_diff=float(model_design.defender_diff[mb]),
            )
        )
    theta_index = select_theta_indices(outcome.sort_key[:, None], n_rounds, seed, SMC_THETA_STREAM)
    logger.info(
        "impute_smc_plan",
        battles_in_plan=len(battles),
        battles_in_model_design=model_design.n_battles,
        outcome_draws=outcome.n_draws,
    )
    return SmcPlan(
        battles=tuple(battles),
        outcome=outcome,
        theta_index=tuple(theta_index),
        design_hash=structural_hash(model_design),
        outcome_digest=outcome_digest(model_design),
        params_digest=params_digest,
        priors_digest=priors_digest,
        max_tries=max_tries,
        batch=batch,
    )


def side_vectors_to_model(
    model_design: ModelDesign, row_of_side: Mapping[int, int], values: np.ndarray
) -> np.ndarray:
    """Map impute-side log troops onto the model design's sides, camps by log-sum-exp.

    Args:
        model_design: The model design.
        row_of_side: ``side_id -> column`` of ``values``.
        values: ``(S, n_impute_sides)`` log troops.

    Returns:
        ``(S, n_model_sides)``.

    Raises:
        ValueError: If a model side has a member the impute design does not have.
    """
    out = np.empty((values.shape[0], model_design.n_sides))
    for i, members in enumerate(model_design.side_members):
        missing = [m for m in members if int(m) not in row_of_side]
        if missing:
            raise ValueError(
                f"model side {model_design.side_ids[i]}: members {missing} not imputed"
            )
        cols = [row_of_side[int(m)] for m in members]
        out[:, i] = (
            values[:, cols[0]] if len(cols) == 1 else np.logaddexp.reduce(values[:, cols], axis=1)
        )
    return out
