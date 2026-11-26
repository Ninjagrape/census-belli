"""Synthetic corpus for the outcome-conditioned (SMC-FCS) imputation tests.

Nothing here is a test. Troops follow the impute model's own linear-Gaussian
structure (one era, a battle effect and a side residual), a reconcile-style
likelihood is attached to the sides that stay observed, and outcomes come from
the Bradley-Terry ordinal logit of :mod:`pipeline.modelers.model` with known
parameters: ``beta_force`` (a separate slope for naval battles), ``beta_def``,
skills, an anonymous latent side, and a few three-sided battles whose sides merge
into two camps. About 35% of the sides in two-sided battles lose their likelihood
(MAR: independent of everything). The simulation reads outcomes off the model
design itself, so it cannot disagree with the model on how camps, latent sides
or the defender term enter.

All randomness goes through an explicit ``numpy.random.Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from pipeline.imputers.conditional import PosteriorSamples
from pipeline.imputers.design import ImputeDesign, build_design
from pipeline.imputers.priors import load_priors
from pipeline.imputers.records import BattleLikelihood, SideRow
from pipeline.imputers.smc import OutcomeDraws, side_vectors_to_model
from pipeline.modelers.design import build_design as build_model_design
from pipeline.modelers.model import assemble_side_scores, joint_x_diff_prior
from pipeline.modelers.ordinal import (
    category_probs,
    interval_probability,
    linear_predictor,
    log_likelihood,
)
from pipeline.modelers.records import CommanderInput, DesignParams, ModelDesign, SideInput

LEVEL_NAMES = ("decisive_defeat", "defeat", "indecisive", "victory", "decisive_victory")
PRIORS = load_priors("config/imputation_priors.yaml")
YEAR = 1805
LEVEL_MEAN = 10.0
TAU_B = 0.7
SIGMA = 0.5
MEASUREMENT_SD = 0.3
DESIGN_PARAMS = DesignParams(
    min_defender_battles=10,
    min_battles_per_force_group=10,
    defender_term=True,
    water_air_group=True,
)


@dataclass(frozen=True)
class TrueParams:
    """The parameters outcomes were drawn from."""

    sigma_skill: float = 0.9
    beta_force: float = 1.0
    delta_water_air: float = 0.4
    beta_def: float = 0.5
    c1: float = 0.4
    c2: float = 1.5
    mu_unknown: float = -0.3


@dataclass(frozen=True)
class SmcWorld:
    """One simulated corpus and its truth.

    Attributes:
        model_design: The analysis design (with the simulated outcomes).
        side_rows: Impute-side rows, one per side.
        likelihoods: Reconcile-style likelihoods of the observed sides.
        true_y: True log troops per side id.
        truth: The generating parameters.
        scores: True side scores ``S`` per model side, ``(n_sides,)``.
        n_missing: Sides with no likelihood.
        side_inputs: The model stage's side rows, with the simulated outcomes.
    """

    model_design: ModelDesign
    side_rows: list[SideRow]
    likelihoods: list[BattleLikelihood]
    true_y: dict[int, float]
    truth: TrueParams
    scores: np.ndarray
    n_missing: int
    side_inputs: list[SideInput]

    def impute_design(self, mode: str) -> ImputeDesign:
        """The impute design for ``covariate`` or ``substantive`` conditioning."""
        return build_design(self.side_rows, self.likelihoods, PRIORS, mode)

    def force_per_battle(self, beta_force: float) -> np.ndarray:
        """The slope each model battle uses when the land slope is ``beta_force``."""
        return beta_force + self.truth.delta_water_air * self.model_design.force_group

    def outcome_draws(self, *, beta_force: float | None = None) -> OutcomeDraws:
        """A one-draw 'posterior' on the truth, optionally with the land slope forced."""
        slope = self.truth.beta_force if beta_force is None else beta_force
        return OutcomeDraws(
            design=self.model_design,
            side_scores=self.scores[None, :],
            force=self.force_per_battle(slope)[None, :],
            beta_def=np.array([self.truth.beta_def]),
            c1=np.array([self.truth.c1]),
            c2=np.array([self.truth.c2]),
            sort_key=np.array([slope]),
        )

    def covariate_posterior(self, design: ImputeDesign) -> PosteriorSamples:
        """A one-draw posterior of the impute model at the truth.

        In covariate mode ``beta_out`` is the best the model could learn: the
        zero-sum-centred mean of true log troops by outcome level. Substantive
        mode has none.
        """
        beta_out = None
        if design.outcome_active:
            y = np.array([self.true_y[int(s)] for s in design.side_ids])
            level_mean = np.array(
                [y[design.outcome.index == k].mean() for k in range(len(design.outcome.levels))]
            )
            beta_out = (level_mean - level_mean.mean())[None, :]
        return PosteriorSamples(
            a_era=np.full((1, len(design.eras)), LEVEL_MEAN),
            beta_out=beta_out,
            beta_type=None,
            beta_def=None,
            v_polity=None,
            c_cmd=None,
            tau_p=None,
            tau_c=None,
            tau_b=np.array([TAU_B]),
            sigma=np.array([SIGMA]),
            n_chains=1,
            n_draws=1,
        )

    def pooled_force_slope(self, values: np.ndarray) -> np.ndarray:
        """Per-round ML land slope given the true skills, defender term and cutpoints.

        Isolates the imputation's effect on the force coefficient: everything
        but ``beta_force`` is known, so any shortfall is the imputed ratios.

        Args:
            values: ``(n_rounds, n_impute_sides)`` imputed log troops, columns
                ordered like ``side_rows``.

        Returns:
            ``(n_rounds,)`` slopes.
        """
        design = self.model_design
        row_of_side = {row.side_id: i for i, row in enumerate(self.side_rows)}
        x = side_vectors_to_model(design, row_of_side, values)
        x_diff = x[:, design.side_a] - x[:, design.side_b]
        return np.array([self._fit_slope(row) for row in x_diff])

    def true_x_slope(self) -> float:
        """The ML land slope on the true log troops (the target the imputation aims at)."""
        values = np.array([[self.true_y[row.side_id] for row in self.side_rows]])
        return float(self.pooled_force_slope(values)[0])

    def marginal_force_slope(
        self, x_mu: np.ndarray, x_sd: np.ndarray, *, n_nodes: int = 40
    ) -> float:
        """ML land slope with ``x_diff ~ N(x_mu, x_sd)`` integrated out per battle.

        Skills, the defender term and cutpoints are the truth, as in
        :meth:`pooled_force_slope`; only the prior on the unobserved force
        difference varies. That is what a theta fit's x prior changes, so the
        slope this returns is what that fit would settle on given perfect
        everything else (Gauss-Hermite, deterministic).

        Args:
            x_mu: Prior mean of ``x_A - x_B`` per model battle.
            x_sd: Prior sd per model battle.
            n_nodes: Quadrature nodes.

        Returns:
            The maximum-marginal-likelihood land slope.
        """
        design, truth = self.model_design, self.truth
        nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
        weights = weights / np.sqrt(np.pi)
        x = x_mu[:, None] + np.sqrt(2.0) * x_sd[:, None] * nodes[None, :]
        offset = (
            self.scores[design.side_a]
            - self.scores[design.side_b]
            + truth.beta_def * design.defender_diff
        )
        k_lo = np.repeat(design.k_lo, n_nodes)
        k_hi = np.repeat(design.k_hi, n_nodes)

        def negative_loglik(beta: float) -> float:
            eta = offset[:, None] + self.force_per_battle(beta)[:, None] * x
            p = interval_probability(eta.ravel(), k_lo, k_hi, truth.c1, truth.c2)
            lik = (p.reshape(x.shape) * weights[None, :]).sum(axis=1)
            return float(-np.log(np.maximum(lik, 1e-300)).sum())

        return float(minimize_scalar(negative_loglik, bounds=(-1.0, 4.0), method="bounded").x)

    def plain_joint_prior(self, sigma_w: float) -> tuple[np.ndarray, np.ndarray]:
        """The model stage's circularity-comparator prior on ``x_diff`` (``sigma_w`` as given).

        Built by :func:`pipeline.modelers.model.joint_x_diff_prior` from the
        sides that kept a measurement, so a one-measured battle gets mean 0
        whatever its measured side says.
        """
        design = self.model_design
        measured = {s.side_id: s.log_troops for s in self.side_inputs if s.log_troops is not None}
        obs_mean = np.full(design.n_sides, np.nan)
        for i, members in enumerate(design.side_members):
            if all(int(m) in measured for m in members):
                obs_mean[i] = np.logaddexp.reduce([measured[int(m)] for m in members])
        obs_sd = np.where(np.isfinite(obs_mean), MEASUREMENT_SD, np.nan)
        return joint_x_diff_prior(design, obs_mean, obs_sd, sigma_w)

    def _fit_slope(self, x_diff: np.ndarray) -> float:
        design, truth = self.model_design, self.truth
        offset = (
            self.scores[design.side_a]
            - self.scores[design.side_b]
            + truth.beta_def * design.defender_diff
        )

        def negative_loglik(beta: float) -> float:
            eta = offset + self.force_per_battle(beta) * x_diff
            return -log_likelihood(eta, design.k_lo, design.k_hi, truth.c1, truth.c2)

        return float(minimize_scalar(negative_loglik, bounds=(-1.0, 4.0), method="bounded").x)


def _commander(general: int) -> tuple[CommanderInput, ...]:
    return (CommanderInput(general, 1.0, "rule_single"),)


def simulate_world(
    seed: int,
    *,
    n_battles: int = 600,
    p_missing: float = 0.35,
    truth: TrueParams | None = None,
) -> SmcWorld:
    """Simulate a corpus.

    Args:
        seed: Generator seed.
        n_battles: Battles to simulate; about 4% are three-sided (two camps),
            6% naval, and about 8% of sides have no recorded commander.
        p_missing: Probability a side of a two-sided battle has no likelihood.
        truth: Generating parameters; the defaults when None.

    Returns:
        The world.
    """
    truth = truth or TrueParams()
    rng = np.random.default_rng(seed)
    n_generals = 30
    skill = truth.sigma_skill * rng.standard_normal(n_generals)

    # Phase 0: structure and troops, with provisional outcomes the design accepts.
    plans: list[tuple[list[int], int]] = []  # (side ids, size of camp A)
    sides0: list[SideInput] = []
    true_y: dict[int, float] = {}
    measured: dict[int, float] = {}
    next_side = 1
    for battle_id in range(1, n_battles + 1):
        three = rng.random() < 0.04
        n_a, n_b = (2, 1) if three else (1, 1)
        generals = [int(g) for g in rng.choice(n_generals, size=n_a + n_b, replace=False)]
        # An unrecorded commander (a latent side) only on a one-member side with a named opponent.
        unknown = [False] * (n_a + n_b)
        if not three and rng.random() < 0.16:
            unknown[int(rng.integers(2))] = True
        naval = rng.random() < 0.06
        a_defends = rng.random() < 0.5
        u_b = TAU_B * rng.standard_normal()
        ids = list(range(next_side, next_side + n_a + n_b))
        next_side += n_a + n_b
        for i, sid in enumerate(ids):
            true_y[sid] = LEVEL_MEAN + u_b + SIGMA * rng.standard_normal()
            keep = three or rng.random() >= p_missing
            if keep:
                measured[sid] = true_y[sid] + MEASUREMENT_SD * rng.standard_normal()
            camp_a = i < n_a
            sides0.append(
                SideInput(
                    side_id=sid,
                    battle_id=battle_id,
                    year=YEAR,
                    outcome="victory" if camp_a else "defeat",
                    is_defender=(a_defends if camp_a else not a_defends),
                    commanders=() if unknown[i] else _commander(generals[i]),
                    battle_type="naval" if naval else "field",
                    log_troops=measured.get(sid),
                )
            )
        plans.append((ids, n_a))
    design0 = build_model_design(sides0, DESIGN_PARAMS)
    if design0.n_battles != n_battles:
        raise AssertionError("simulation produced a battle the design excludes")

    # Phase 1: outcomes from the design's own arrays.
    skills = np.array([skill[int(g)] for g in design0.general_ids])
    z_side = rng.standard_normal(design0.latent_sides.size)
    scores = assemble_side_scores(
        design0,
        skills[None, :],
        np.array([truth.sigma_skill]),
        z_side[None, :] if z_side.size else None,
        np.array([truth.mu_unknown]) if design0.side_unknown_share.any() else None,
        None,
    )[0]
    force = truth.beta_force + truth.delta_water_air * design0.force_group
    x_true = side_vectors_to_model(
        design0,
        {s.side_id: i for i, s in enumerate(sides0)},
        np.array([[true_y[s.side_id] for s in sides0]]),
    )[0]
    eta = linear_predictor(
        design0.side_a,
        design0.side_b,
        scores,
        x_true[design0.side_a] - x_true[design0.side_b],
        design0.defender_diff,
        force,
        truth.beta_def,
    )
    probs = category_probs(eta, truth.c1, truth.c2)
    levels = np.empty(design0.n_battles, dtype=int)
    for b in range(design0.n_battles):
        p = probs[b].copy()
        if plans[b][1] == 2:
            # A merged camp needs a clean win or loss; indecisive would exclude the battle.
            p[2] = 0.0
        levels[b] = rng.choice(5, p=p / p.sum())

    sides1: list[SideInput] = []
    for s in sides0:
        ids, n_a = plans[s.battle_id - 1]
        level = int(levels[s.battle_id - 1])
        if ids.index(s.side_id) >= n_a:
            level = 4 - level
        sides1.append(
            SideInput(
                side_id=s.side_id,
                battle_id=s.battle_id,
                year=s.year,
                outcome=LEVEL_NAMES[level],
                is_defender=s.is_defender,
                commanders=s.commanders,
                battle_type=s.battle_type,
                log_troops=s.log_troops,
            )
        )
    design1 = build_model_design(sides1, DESIGN_PARAMS)
    if not (
        np.array_equal(design1.battle_ids, design0.battle_ids)
        and np.array_equal(design1.general_ids, design0.general_ids)
        and np.array_equal(design1.side_ids, design0.side_ids)
    ):
        raise AssertionError("the outcome pass changed the design's structure")

    rows = [
        SideRow(
            side_id=s.side_id,
            battle_id=s.battle_id,
            year=YEAR,
            outcome=s.outcome,
            battle_type=s.battle_type,
            is_defender=s.is_defender,
            polity_key="unknown",
            commander_key="unknown",
        )
        for s in sides1
    ]
    liks = [
        BattleLikelihood(
            battle_id=battle_id,
            side_ids=tuple(ids),
            m_lik=np.array([measured[i] for i in ids]),
            precision=np.eye(len(ids)) / MEASUREMENT_SD**2,
            method="reconcile",
        )
        for battle_id, ids in _observed_by_battle(sides1, measured).items()
    ]
    return SmcWorld(
        model_design=design1,
        side_rows=rows,
        likelihoods=liks,
        true_y=true_y,
        truth=truth,
        scores=scores,
        n_missing=len(sides1) - len(measured),
        side_inputs=sides1,
    )


def _observed_by_battle(sides: list[SideInput], measured: dict[int, float]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for s in sides:
        if s.side_id in measured:
            out.setdefault(s.battle_id, []).append(s.side_id)
    return out
