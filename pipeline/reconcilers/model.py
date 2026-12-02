"""The hierarchical source-disagreement model.

The only module in this package that touches pymc, and it imports it **inside**
the functions rather than at module scope. ``pipeline/orchestrator.py`` imports
every stage module and calls ``check_conforms`` on it before running anything,
so a top-level ``import pymc`` would add about ten seconds to every pipeline
run that merely mentions reconcile, and would make the module unimportable
anywhere pymc is absent. The loader and the design matrix stay importable
either way, which is what lets most of this stage be unit-tested without the
statistical stack.

## The model

For observation ``i`` on the log scale::

    eta_i  = mu_side[s_i] + beta_source[j_i] + keep_i * g_regime[r_i]
             + delta_level[k_i] + a_era * era_i * unlabelled_i * keep_i
             - d_lone_branch[k_i] * lone_i
    beta_j = b_type[t_j] + u_j

``mu_side`` is the quantity published. Everything else exists to explain why a
particular source's number differs from it.

``lone_i`` flags a troop row the loader promoted from a lone single-arm figure
(only "3,500 infantry") to the side's total because the side had no total report,
for the branches in ``params.lone_branch_offset_branches`` (infantry and irregular by
default; a promoted cavalry-only figure is mostly a whole cavalry force, so it enters
as an ordinary total and is not flagged, handover-log §43 section 10).
Such a figure under-counts the force (on corpus3 sides that have both, median
ln(total / branch) is 1.08: cavalry 2.39, irregular 0.62, infantry 0.24). With cavalry
excluded (handover-log §43 section 10), the prior mean is centred between the infantry
and irregular medians, not fitted to the 1.08 aggregate. The flagged figure's reported
log value is modelled as the side's true log total minus an offset
``d_lone_branch[k] ~ TruncatedNormal(log 1.5, 0.6, lower=0)``, one per promoted side
``k`` (dims ``lone_side``; all flagged rows of a side share its ``d_k``). The variable
exists only when some row is flagged, so a fit with no promotion is unchanged.

It is prior-only per side, deliberately not one shared scalar. A flagged row alone on
its side is exactly confounded with ``mu_side``, so each ``d_k`` is identified by
nothing but its own prior and its posterior stays there, widening that side's interval
by the prior spread. A single scalar shared across sides was tried first: the data
identified it through the battle effect ``b`` shared with the opponent (synthetic fit:
posterior 1.095 +- 0.10 against a prior of 0.405 +- 0.6), which pulled every promoted
side toward its opponent's size and so partly assumed the force ratio the model is
there to measure. The offset's job is to move a promoted side's published estimate
``exp(mu_side)`` above the raw figure by about the prior shift, with the spread the
prior carries. It enters ``eta`` wherever ``delta_level`` does (the fit, the neutral
fit, the prior predictive and summarise's rebuild), and the corpus-average offset
``offset_bar`` carries the row average of ``d_k * lone_i``, so ``corpus_level`` stays the
data-identified average of ``eta``.

## The troop side prior (P1, from 2026-10-23)

Casualties draw ``mu_side = m0 + s0 * z_side`` with a Student-t ``z_side``, as
before. Troops use a prior built from the battle and its period::

    mu_side[s] = m0 + e[era_bin(s)] + b[battle(s)] + s_d * zd[s]
    e  ~ ZeroSumNormal(sigma_e) over era_bin, sampled in rotated coordinates (below)
    b  = s_b * zb, zb ~ StudentT(nu=4, 0, 1)  per battle  s_b ~ HalfNormal(1)
    zd ~ Normal(0, 1)                per side         s_d ~ HalfNormal(0.5)

The old prior drew a battle's two sides independently from one corpus mean, while
the reported log sizes of the two sides correlate at 0.80 (ICC) and the means
differ by period. Independence implied a variance of the reported log ratio of
about 2.9 against the 0.60 observed, which is why the posterior predictive check
failed everywhere (``docs/handover-log/32-troop-redesign-review-2026-10-23.md``).
The era bins are fixed by the battle's astronomical year (``design.ERA_BIN_LABELS``);
``e`` is zero-sum so ``m0`` keeps its meaning. A side whose battle is undated takes
a sixth index that maps to a zero era effect: it is not a member of the zero-sum
vector, because no date is no evidence that its period is average. ``b`` is shared
by the two sides of a battle and cancels in their log ratio; ``s_d`` is what is left
of the ratio's variance once the noise is removed, and a collapse of ``s_d`` is a
gate. Troops also use a Normal likelihood, ``sigma_type_*`` priors with log-sd 0.2 and
no ``sigma_round`` or ``sigma_estimate`` term at all (they let noise leak around its
prior, 0.67 under a Normal fit).

``b`` and ``zd`` are non-centred. Both centred forms were tried in the 2026-10-28
pass and made sampling worse: a centred ``b`` gave 2081 divergences on the main
recovery corpus, and a centred ``e`` gave convergence failures on ``tau_e``/``e`` in
test_reconcile_recovery and test_reconcile_contamination at target_accept 0.97-0.99.
The non-centred ``b`` stays the default and target_accept stays 0.99.
``battle_effect_centred`` (default false) opts into the centred form, ``b ~ StudentT(nu, 0, s_b)``
sampled directly. It is an exact reparameterisation, the joint prior of ``(s_b, b)`` is the same.
It exists because on corpus3 the non-centred ``s_b`` mixes slowly (ESS 90-184 per 8000 draws,
corr(s_b, rms zb) about -0.87, a funnel) while the battle effects are data-dominated (2026-11-07);
it stays off by default because the 2081 divergences above came from a sparser corpus.
``e`` is now sampled in rotated coordinates instead, see "The period mean and its rotation" below.
``side_prior_independent`` drops ``b`` and widens ``s_d`` to
``sqrt(battle_effect_prior_sd^2 + side_deviation_prior_sd^2)``, an ablation for
comparing P1 against independent sides.

## The level anchor (an explicit assumption)

**An unlabelled troop row whose battle is dated 1800 or later is read at face
value: ``g_unlabelled`` and ``a_era`` contribute exactly zero to it.** Unlabelled
rows before 1800 and undated rows keep both, and every labelled regime is
unchanged. 96% of rows are unlabelled and only 10 ``modern_scholarly`` rows pin the
level, so published head counts moved by 1.1 to 1.4x with the prior on
``g_unlabelled``. Modern figures are counted, not rhetorical, so this assumption
replaces the role of those 10 anchor rows for the modern level.
:func:`level_anchor_mask` is the row mask; the rotation below averages only the
offsets actually applied. Casualties have no such mask.

## Identifiability, and the rule behind it

**Every reference-coded block in the linear predictor is collinear with the
intercept whenever its reference level has no observations. Pinning a reference
level identifies nothing if that level is not in the data.**

That rule is the whole of this section, and it was learned the hard way: the
first version of this model pinned the anchor regime to zero, and on a corpus
where no report carries the anchor -- which is about 98% of real reports, see
``docs/handover-log.md`` §19.2 -- the unlabelled offset became the intercept under
another name. The two were confounded to corr -0.993 and ``m0`` sampled at
ess 5.3. Both priors were proper, so the run completed and reported a number;
it was a prior compromise, reproducible by algebra with no likelihood term.

Four devices, each doing a different job:

1. ``b_type`` is a ``ZeroSumNormal``: the source-type means sum to exactly
   zero, so no constant can slide between them and the corpus level. This is a
   hard constraint, a deterministic transform onto the sum-zero subspace, not
   a penalty.
2. ``u_source`` is zero-sum **within each source type**, not across all keys.
   Zero-sum across keys leaves the type-level mean of the deviations free, and
   that mean is the same parameter as ``b_type``: with one key in a type the
   two are exactly confounded. A type holding a single key therefore gets no
   free deviation at all, which is the correct answer and says so.

   The exception (pilot review S4) is a type holding **both** own-effect and
   pooled keys (a "mixed" type). There the own-effect keys' deviations
   (``u_source`` and ``z_sigma`` alike) are plain ``Normal(0, 1)`` draws scaled
   by their tau, so
   ``b_type`` against the own keys' mean deviation is settled by the deviation
   prior (partial pooling), not by the pooled keys: after S3 the pooled keys
   are those that rarely co-report, so they pin ``b_type`` only weakly. The sum
   of the effective type biases is then not exactly zero in a mixed type, and
   the absolute level depends softly on ``tau_u``'s prior. Exposure on the
   current corpus is zero (no type has own-effect keys at all). A type whose
   keys all have their own effect keeps the ``ZeroSumNormal``; it is the only
   thing identifying ``b_type`` there.
3. **The rotation.** The observation-weighted mean of the reference-coded
   blocks is what the data identify, so it is what gets sampled: ``corpus_level``
   rather than ``m0``, with ``m0`` derived. The ridge then lies along a
   coordinate axis where a diagonal mass matrix can scale it. This is a change
   of coordinates, not of model: posterior means are unchanged and ESS rises
   by more than an order of magnitude.
4. **The anchor survives the rotation.** ``g_regime`` for the anchor regime is
   still exactly zero, so an estimate still means "what a modern scholarly
   reconstruction would say" rather than "the average of this corpus".

**What the rotation does not fix, and cannot.** In an all-unlabelled corpus
nothing informs the split of the corpus level into ``m0`` and the unlabelled
offset. The rotation lets the sampler report that honestly instead of crawling
a ridge; it does not make ``m0`` recoverable. A recovery test must therefore
assert on ``m0 + g_bar``, which the data identify, not on ``m0``, which they do
not. The inflation adjustment on such a corpus is **entirely prior**, and
``g_bar`` is written to the diagnostics so the adjustment is recoverable and
reversible downstream.

## Source effects are nested in battles on the real corpus

``u_source`` and ``sigma_source`` are one pair per source key, which identifies
them only when keys are crossed with sides. On the real corpus every key is one
battle's Wikipedia infobox (0 of 148 span two battles), so a per-key bias is the
battle level under another name. It absorbed the between-side spread (tau_u 0.87,
``s0`` collapsing to 0.10) and, because the published estimate leaves the source
term out, every side came back at about 35,000 on a clean convergence. A key
therefore carries its own ``u_source`` and its own noise deviation only if
``Design.source_has_own_effect`` says it **co-reports**: another source key
reports the same side in at least ``min_battles_per_source_effect`` battles
(pilot review S3). Spanning that many battles is not enough, because a key
alone on its sides has its bias as the side level under another name however
many battles it covers. Every other key is pooled: its bias is its
source type's ``b_type`` and its noise is its type's ``sqrt(sigma_sq_type)``.
When no source type has a key that can carry a deviation there is no
``u_source``, ``tau_u``, ``z_sigma`` or ``tau_sigma`` at all. The recovery tests
that pass with cross-classified sources therefore keep passing, and the nested
case has its own.

**tau_u and tau_sigma need data to be hyperparameters** (pilot review N1). A
scale learned from two or three deviations is the prior in a different guise,
and it samples as a funnel. They are ``HalfNormal`` only when at least
``min_keys_for_hierarchical_deviation`` (spec param, default 5) keys carry a
deviation; below that they are constants at ``source_deviation_prior_sd`` and
``sigma_deviation_prior_sd``, so the deviations are plain draws from a fixed
prior. The count is of the keys that actually get a deviation, which excludes
the lone key of a type that has no pooled keys, since that key is ``b_type``.

## The observation-noise prior (troops, from 2026-10-22; log-sd 0.2 from 2026-10-23)

The per-row noise sd was identified only by the 31 multi-report sides of the
real corpus (selected for disagreement: pooled within-side sd 1.16) and then
applied to 309 singletons against one Student-t side prior. That gave sigma
about 0.51 with nu about 3.4, a shrinkage factor of 0.58 to 0.63 and a singleton
slope of 0.61 (``docs/handover-log/31-troop-numbers-diagnosis-2026-10-22.md``).
Troops therefore take an informative prior on each source type's noise sd::

    sigma_modern[type]  ~ LogNormal(log(m_modern), noise_modern_log_sd)   # 0.22, 0.2
    sigma_ancient[type] ~ LogNormal(log(noise_ancient_median), noise_ancient_log_sd)  # 0.40, 0.2

``m_modern`` is the gold set's ``faithful_sd`` from ``config/inflation_priors.yaml``
unless ``noise_modern_median`` overrides it (the 0.35 sensitivity). A row uses
the ancient scale when its battle is before the noise cutoff year (default the
stage's ``ancient_cutoff_year``, 500; ``design.ancient_rows``); an undated row
uses the modern one. The per-key deviation ``exp(tau_sigma * z_sigma)`` multiplies
both. Troops have no ``sigma_estimate`` or ``sigma_round`` (P1); the Student-t
``nu``, when that family is chosen, is floored at 3. ``sigma_sq_type`` is kept as the modern scale
squared so the diagnostics that read it work for either prior; the ancient
scale is ``sigma_type_ancient``. Casualties, and
``observation_noise_prior: inverse_gamma``, keep the older prior below.

## Observation scale, casualty ratios and one-sided bounds

``sigma_sq_type`` (casualties, and the legacy troop prior) is ``InverseGamma(3, 4/3)``.
The first version was IG(2, 1),
whose infinite variance sits on a parameter that sets every interval width.
Alpha 3 fixes that, but IG(3, 2) keeping the *mean* at 1 was a much stronger
prior than that suggests (mode 0.5, a thin right tail) and visibly shrank
two-report sides. IG(3, 4/3) instead keeps the old *mode*
(``beta / (alpha + 1) = 1/3``), so the bulk of the prior is where it was, and
has finite variance.

``delta_level`` for casualties is a corpus constant, so a killed report implies
the same killed-to-total ratio at Cannae as at the Somme. Each (side, non-total
level) pair that occurs therefore gets a non-centred offset
``r = sigma_ratio * z_ratio`` with ``z_ratio ~ N(0, 1)`` and
``sigma_ratio ~ HalfNormal(casualty_ratio_dispersion_sd)``, default 0.5, added to
``eta``. It moves the component's level for that side, which a per-row variance
(the first version) could only blur. A side with a single component report has
that offset confounded with its own noise; the prior is what keeps it honest.
Troops are unchanged.

``bound_likelihood`` chooses how a lone bound is modelled. ``exgaussian`` (the
default) reads a bound as a noisy report plus a one-sided excess: "up to X" is
``log y ~ ExGaussian(eta, sd, nu)`` and "at least X" is
``-log y ~ ExGaussian(-eta, sd, nu)``, with ``nu`` the mean excess in log units and
``HalfNormal(bound_excess_prior_sd)``, one per direction and shared across sides
and sources (``lambda_upper`` and ``lambda_lower`` in the trace; their
posterior and contraction are in the run diagnostics). Its noise is Gaussian,
not Student-t, so a mis-extracted bound is absorbed less robustly than a
mis-extracted point; its ``sd`` is scaled to the point rows' variance so a bound
is not treated as a more precise report than a point from the same source.
``censored`` treats "up to X" as ``latent <= X`` through ``pm.Censored``, which
says nothing about how far below X the truth lies and, on a bound-heavy corpus,
lets the level drift (the recovery ablation measures it). Ranges are merged
points before this point and are unaffected, and exactly-zero casualty rows
stay censored in both settings.

## The period mean and its rotation (N3)

``e`` is a period mean added to the side level, with a ``ZeroSumNormal(sigma_e)`` prior
(``sigma_e = era_effect_prior_sd``, a constant). On a dated unlabelled row in bin k the
likelihood sees only ``u_k = e_k + g_unlabelled * pre_k + a_era * c_k`` (plus ``m0``),
where ``pre = (1, 1, 1, 0, 0)`` marks the bins before the level anchor and ``c_k`` is
the value ``design.era`` takes there. Two of ``e``'s four zero-sum directions are
therefore the same parameters as ``g_unlabelled`` and ``a_era``. Nothing in the
likelihood separates "armies of this period were smaller" from "this period's unmarked
figures are deflated"; only the fitted priors on ``g_unlabelled`` and ``a_era`` and the
labelled and undated rows do. The meaning is unchanged: ``e`` keeps its zero-sum prior,
``g_unlabelled`` and ``a_era`` keep theirs.

The sampler cannot know that. With ``tau_e`` free (``era_effect: legacy``) the
duplicated directions are a long ridge plus a ``tau_e`` funnel: on the 1653-battle
corpus3 the max rhat was 2.54 and ESS about 5, with chains in different modes. So
``era_effect: rotated`` (the default) samples the identified quantity instead::

    u_c  free zero-sum vector over the five bins, no prior of its own (a flat density on 4
         coordinates through an orthonormal zero-sum basis; a CustomDist with logp 0 so the
         prior predictive check can still draw from it)
    h_k  = g_unlabelled * pre_k + a_era * c_k,   hbar = mean_k(h_k)
    e    = u_c + hbar - h                         (zero-sum, stored as ``e``)
    prior: pm.Potential ``e_prior`` = ZeroSumNormal(sigma_e) logp at e

``(u_c, g_unlabelled, a_era) -> (e, g_unlabelled, a_era)`` is a shear with unit
Jacobian, so the Potential is the whole prior and the posterior is that of the
legacy model with ``tau_e`` fixed at ``sigma_e``. The rotation is for geometry, not
meaning. For it to work ``offset_bar`` carries ``hbar`` and no ``g_unlabelled`` weight,
so ``m0 + hbar = corpus_level - (labelled offsets + delta_level)`` is free of
``g_unlabelled`` and ``a_era``. At fixed ``corpus_level`` and ``u_c`` every dated
unlabelled row's ``eta`` is then exactly constant in them (``eta = m0 + hbar + u_k + ...``);
only labelled and undated rows move. ``era_effect: none`` drops ``e`` altogether, for
sensitivity runs only.

## Centred battle effect and marginalised side deviation (2026-11-06)

**A.** ``zb`` is centred within each era bin over dated battles, so ``b`` is a deviation from
its period's mean and ``e`` carries the whole period mean. Before, the bin mean of the
non-centred Student-t ``zb`` duplicated ``e_k`` (a prior-only ridge). Undated battles stay
uncentred. This is a stated prior change, not a re-expression.

**B.** For a troop side with exactly one row, that row a point row, under the Normal
likelihood (:func:`_marginal_side_mask`), ``d = s_d * zd`` is integrated out: the row's
variance is ``var + s_d^2`` and ``eta`` is built without ``d``. ``zd`` of such a side has no
likelihood term, so ``mu_side`` is drawn from the exact conditional
``d | theta, y ~ N(k r, k v)`` with ``r = log y - eta``, ``v = var`` and
``k = s_d^2 / (s_d^2 + v)``.
The joint posterior over ``(theta, mu_side)`` is unchanged. ``model.row_eta`` and ``row_sd``
stay conditional on ``d`` (``mu_side`` plus the row offsets, ``sqrt(var)``), which is what
summarise's ``_row_eta_and_var`` rebuilds. Bound, multi-row and casualty sides keep explicit
``zd``. Because ``mu_side`` then reads the observed values, the prior predictive check rebuilds
its prior from ``m0``, ``e``, ``b``, ``s_d`` and ``zd``.

## The inflation prior

The non-anchor regimes' ``g_r`` take priors fitted to
``tests/fixtures/gold/reconcile/``, whose distribution is a **two-component
mixture**: a single Gaussian fits neither mode, because Cannae is accepted at
face value while Nicaea runs 10-20x, and those are different generative
stories rather than two tails of one.

The mixture enters as its implied mean and standard deviation rather than as a
``pm.Mixture``. A mixture prior on a scalar that also sits inside a hierarchy
invites label switching and multimodal geometry for no gain: where the data
exist they dominate it, and where they do not the first two moments are the
whole of what the prior contributes.

## The neutral fit

``build_model(..., neutral=True)`` is the same model with two priors changed,
and is fit for troops only. The unlabelled offset is almost all prior, so in a
force ratio it cancels only when both sides share a regime mix; Gaugamela, with
a labelled Persian claim against an unlabelled Macedonian figure, is tilted by
the whole of ``_UNLABELLED_WEIGHT``. In the neutral fit the unlabelled regime
takes the faithful-component prior (an unmarked figure is read as an ordinary
modern count) and ``a_era`` takes ``N(0, _NEUTRAL_ERA_SD)``. It is a prior
rather than a pin at zero, so data that do identify an unlabelled-versus-anchor
gap can still move it. Labelled regimes keep their fitted priors, and every
identifiability device above is untouched. Neutral estimates are for ratios
only, never for display as troop counts.

## Non-centred throughout

Most group-level offsets in this corpus are weakly identified: a source seen
once, a regime with five cases. Centred parameterisations funnel badly under
weak identification, and non-centred costs nothing when the data are
informative.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import structlog
import yaml

from pipeline.reconcilers.design import (
    _ERA_BIN_EDGES,
    ERA_BIN_LABELS,
    MODERN_FROM_YEAR,
    Design,
)

if TYPE_CHECKING:  # pragma: no cover - for type checking only
    import arviz as az
    import pymc as pm

__all__ = [
    "PINNED_BIAS_SOURCE_TYPE",
    "DEFAULT_PRIORS_PATH",
    "InflationPrior",
    "ModelPriors",
    "SamplerSettings",
    "build_model",
    "level_anchor_mask",
    "load_inflation_prior",
    "noise_prior_medians",
    "sample",
]

logger = structlog.get_logger()

DEFAULT_PRIORS_PATH: Final[Path] = Path("config/inflation_priors.yaml")

# Used when no fitted file exists. Deliberately wide, and deliberately not the
# spec's original 0.3: a prior centred on 1.35x inflation cannot represent any
# documented case, and for an ancient battle with no independent anchor the
# prior is the estimate. Running without the fitted file is a fallback and the
# loader says so at warning level.
# Hand-entered figures (troop_strength overrides) supersede every other total on
# their side, so this type never co-reports and its bias is not identified.
# Pinned to exactly zero rather than left to the prior; keeps the modern noise.
PINNED_BIAS_SOURCE_TYPE: Final[str] = "manual_entry"
_FALLBACK_MU: Final[float] = 1.15
_FALLBACK_SD: Final[float] = 0.90

# The rhetorical weight for a regime the gold set did not cover, which in
# practice means `unlabelled`. It is a judgement call, not a measurement: the
# gold set labels every case by construction, so it contains no unlabelled
# rows to fit against. At 0.5 it implies a median inflation of about 2.5x
# applied to every unmarked figure in the corpus. It is the single most
# consequential constant in this stage; see docs/handover-log.md §19.9.
_UNLABELLED_WEIGHT: Final[float] = 0.5

# The prior on `level` after the rotation. Wider than the spec's
# side_prior_mu_sd, deliberately: before the rotation that prior supplied
# roughly half the identification of the unlabelled offset, and
# "armies are about 10,000 strong" is a spec constant rather than a measured
# quantity. It should not be quietly doing half the debiasing of the corpus.
_LEVEL_PRIOR_SD: Final[float] = 2.0

# a_era's prior in the neutral fit. Tight on purpose: the era term is the
# other route by which an unmarked ancient figure gets deflated, and the
# neutral fit exists to switch that route off for ratios.
_NEUTRAL_ERA_SD: Final[float] = 0.25

_TROOPS: Final[str] = "troops"
_UNLABELLED: Final[str] = "unlabelled"
_ERA_EFFECT_MODES: Final[tuple[str, ...]] = ("rotated", "legacy", "none")

# Unlabelled troop rows from this astronomical year on are read at face value;
# see "The level anchor" in the module docstring.
ANCHOR_FROM_YEAR: Final[int] = MODERN_FROM_YEAR


@dataclass(frozen=True)
class InflationPrior:
    """The fitted claim-regime inflation prior.

    Attributes:
        anchor_regime: The regime pinned to exactly zero bias.
        faithful_mu: Mean of the low-inflation component.
        faithful_sd: Standard deviation of the low-inflation component.
        rhetorical_mu: Mean of the high-inflation component.
        rhetorical_sd: Standard deviation of the high-inflation component.
        regime_weights: Per-regime probability of the rhetorical component.
        era_mu: Prior mean on the ancient-minus-later contrast. Measured from
            the gold set, not derived from the mixture gap: those are different
            quantities and the mixture gap has the opposite sign.
        era_sd: Prior standard deviation on that contrast.
        provenance: The fitted file's provenance block, carried into the run's
            diagnostics so an estimate is traceable to the gold set behind it.
    """

    anchor_regime: str = "modern_scholarly"
    faithful_mu: float = 0.0
    faithful_sd: float = 0.25
    rhetorical_mu: float = _FALLBACK_MU
    rhetorical_sd: float = _FALLBACK_SD
    regime_weights: dict[str, float] = field(default_factory=dict)
    era_mu: float = 0.0
    era_sd: float = 0.5
    provenance: dict[str, Any] = field(default_factory=dict)

    def moments_for(self, regime: str) -> tuple[float, float]:
        """Mean and standard deviation of the prior on one regime's bias.

        The mixture's first two moments at that regime's fitted weight. The
        anchor is handled by the caller, not here.

        Args:
            regime: A member of
                :data:`pipeline.reconcilers.records.CLAIM_REGIMES`.

        Returns:
            ``(mu, sd)`` for the normal standing in for the mixture.
        """
        weight = self.regime_weights.get(regime, _UNLABELLED_WEIGHT)

        mu = (1.0 - weight) * self.faithful_mu + weight * self.rhetorical_mu
        # Law of total variance: within-component plus between-component.
        within = (1.0 - weight) * self.faithful_sd**2 + weight * self.rhetorical_sd**2
        between = (1.0 - weight) * (self.faithful_mu - mu) ** 2 + weight * (
            self.rhetorical_mu - mu
        ) ** 2
        return mu, float(np.sqrt(within + between))


@dataclass(frozen=True)
class ModelPriors:
    """Scale parameters for the hierarchy, read from the agent spec."""

    side_prior_mu: float = 9.2
    side_prior_mu_sd: float = 1.0
    side_prior_sd_scale: float = 1.5
    side_prior_nu: float = 4.0
    bias_prior_sd: float = 1.0
    source_deviation_prior_sd: float = 0.5
    sigma_deviation_prior_sd: float = 0.3
    scope_offset_prior_sd: float = 0.4
    casualty_type_offset_prior_sd: float = 0.7
    scope_unknown_dispersion_sd: float = 0.4
    estimate_dispersion_sd: float = 0.1
    roundness_dispersion_sd: float = 0.1
    precision_prior_alpha: float = 3.0
    precision_prior_beta: float = 4.0 / 3.0
    min_keys_for_hierarchical_deviation: int = 5
    casualty_ratio_dispersion_sd: float = 0.5
    bound_likelihood: str = "exgaussian"
    bound_excess_prior_sd: float = 0.5
    bound_excess_by_kind: bool = False
    likelihood_family: str = "student_t"
    contamination_pi_alpha: float = 1.0
    contamination_pi_beta: float = 9.0
    contamination_sd: float = 2.0
    observation_noise_prior: str = "informative"
    noise_modern_median: float | None = None
    noise_modern_log_sd: float = 0.3
    noise_ancient_median: float = 0.40
    noise_ancient_log_sd: float = 0.35
    student_t_nu_floor: float = 3.0
    era_effect_prior_sd: float = 1.0
    era_effect: str = "rotated"
    battle_effect_prior_sd: float = 1.0
    side_deviation_prior_sd: float = 0.5
    side_prior_independent: bool = False
    battle_effect_centred: bool = False
    lone_branch_offset_prior_mu: float = 0.405465  # log(1.5)
    lone_branch_offset_prior_sd: float = 0.6

    @property
    def informative_noise(self) -> bool:
        """Whether the per-source-type noise scale takes the informative LogNormal."""
        return self.observation_noise_prior == "informative"

    @classmethod
    def from_params(cls, params: dict[str, Any], *, quantity: str) -> ModelPriors:
        """Read the scales from an agent spec's params block.

        Args:
            params: The spec's ``params`` mapping.
            quantity: ``"troops"`` or ``"casualties"``; selects the
                side-strength prior, since casualty counts sit an order of
                magnitude below troop totals.

        Returns:
            The priors.
        """
        prefix = "" if quantity == _TROOPS else "casualty_"
        is_troops = quantity == _TROOPS
        default_mu = 9.2 if is_troops else 7.0
        modern_median = params.get("noise_modern_median")
        return cls(
            side_prior_mu=float(params.get(f"{prefix}side_prior_mu", default_mu)),
            side_prior_mu_sd=float(params.get(f"{prefix}side_prior_mu_sd", 1.0)),
            side_prior_sd_scale=float(params.get(f"{prefix}side_prior_sd_scale", 1.5)),
            side_prior_nu=float(params.get("side_prior_nu", 4.0)),
            bias_prior_sd=float(params.get("bias_prior_sd", 1.0)),
            source_deviation_prior_sd=float(params.get("source_deviation_prior_sd", 0.5)),
            sigma_deviation_prior_sd=float(params.get("sigma_deviation_prior_sd", 0.3)),
            scope_offset_prior_sd=float(params.get("scope_offset_prior_sd", 0.4)),
            casualty_type_offset_prior_sd=float(params.get("casualty_type_offset_prior_sd", 0.7)),
            scope_unknown_dispersion_sd=float(params.get("scope_unknown_dispersion_sd", 0.4)),
            # Casualties keep their original 0.3: the 0.1 prior was set from the
            # troop diagnosis and nothing here has measured casualty rows.
            estimate_dispersion_sd=float(
                params.get(f"{prefix}estimate_dispersion_sd", 0.1 if is_troops else 0.3)
            ),
            roundness_dispersion_sd=float(
                params.get(f"{prefix}roundness_dispersion_sd", 0.1 if is_troops else 0.3)
            ),
            precision_prior_alpha=float(params.get("precision_prior_alpha", 3.0)),
            precision_prior_beta=float(params.get("precision_prior_beta", 4.0 / 3.0)),
            min_keys_for_hierarchical_deviation=int(
                params.get("min_keys_for_hierarchical_deviation", 5)
            ),
            casualty_ratio_dispersion_sd=float(params.get("casualty_ratio_dispersion_sd", 0.5)),
            bound_likelihood=str(params.get("bound_likelihood", "exgaussian")),
            bound_excess_prior_sd=float(params.get("bound_excess_prior_sd", 0.5)),
            bound_excess_by_kind=bool(params.get("bound_excess_by_kind", False)),
            # Casualties keep their own family: the P1 redesign is troops only, and
            # the spec's likelihood_family now says "normal" for troops.
            likelihood_family=str(params.get(f"{prefix}likelihood_family", "student_t")),
            contamination_pi_alpha=float(params.get("contamination_pi_alpha", 1.0)),
            contamination_pi_beta=float(params.get("contamination_pi_beta", 9.0)),
            contamination_sd=float(params.get("contamination_sd", 2.0)),
            observation_noise_prior=_noise_prior_name(params.get("observation_noise_prior")),
            noise_modern_median=None if modern_median is None else float(modern_median),
            noise_modern_log_sd=float(params.get("noise_modern_log_sd", 0.3)),
            noise_ancient_median=float(params.get("noise_ancient_median", 0.40)),
            noise_ancient_log_sd=float(params.get("noise_ancient_log_sd", 0.35)),
            # Casualties keep the floor of 2 they had before P1 raised it for troops.
            student_t_nu_floor=float(
                params.get(f"{prefix}student_t_nu_floor", 3.0 if is_troops else 2.0)
            ),
            era_effect_prior_sd=float(params.get("era_effect_prior_sd", 1.0)),
            era_effect=_era_effect_name(params.get("era_effect")),
            battle_effect_prior_sd=float(params.get("battle_effect_prior_sd", 1.0)),
            side_deviation_prior_sd=float(params.get("side_deviation_prior_sd", 0.5)),
            side_prior_independent=bool(params.get("side_prior_independent", False)),
            battle_effect_centred=_parse_bool(
                params.get("battle_effect_centred", False), "battle_effect_centred"
            ),
            lone_branch_offset_prior_mu=float(params.get("lone_branch_offset_prior_mu", 0.405465)),
            lone_branch_offset_prior_sd=float(params.get("lone_branch_offset_prior_sd", 0.6)),
        )


def _noise_prior_name(value: Any) -> str:
    """Validate the ``observation_noise_prior`` spec param.

    Args:
        value: The raw param, or None for the default.

    Returns:
        ``"informative"`` or ``"inverse_gamma"``.

    Raises:
        ValueError: For any other value, so a typo cannot silently select the
            legacy prior.
    """
    name = "informative" if value is None else str(value)
    if name not in ("informative", "inverse_gamma"):
        raise ValueError(
            f"observation_noise_prior must be 'informative' or 'inverse_gamma', got {name!r}"
        )
    return name


def _era_effect_name(value: Any) -> str:
    """Validate the ``era_effect`` spec param.

    Args:
        value: The raw param, or None for the default.

    Returns:
        ``"rotated"``, ``"legacy"`` or ``"none"``.

    Raises:
        ValueError: For any other value, so a typo cannot silently select a mode.
    """
    name = "rotated" if value is None else str(value)
    if name not in _ERA_EFFECT_MODES:
        raise ValueError(f"era_effect must be one of {_ERA_EFFECT_MODES}, got {name!r}")
    return name


@dataclass(frozen=True)
class SamplerSettings:
    """How to run NUTS."""

    draws: int = 2000
    tune: int = 1000
    chains: int = 4
    cores: int = 1
    target_accept: float = 0.9
    random_seed: int = 20260923
    nuts_sampler: str = "nutpie"
    low_rank_mass_matrix: bool = False

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> SamplerSettings:
        """Read sampler settings from an agent spec's params block.

        Args:
            params: The spec's ``params`` mapping.

        Returns:
            The settings.
        """
        return cls(
            draws=int(params.get("mcmc_samples", 2000)),
            tune=int(params.get("mcmc_tune", 1000)),
            chains=int(params.get("mcmc_chains", 4)),
            # More than one core respawns the interpreter under pytest on
            # Windows, which turns a test run into a fork bomb.
            cores=int(params.get("mcmc_cores", 1)),
            target_accept=float(params.get("mcmc_target_accept", 0.9)),
            random_seed=int(params.get("random_seed", 20260923)),
            nuts_sampler=str(params.get("nuts_sampler", "nutpie")),
            low_rank_mass_matrix=_parse_bool(
                params.get("mcmc_low_rank_mass_matrix", False), "mcmc_low_rank_mass_matrix"
            ),
        )


_TRUE_STRINGS = frozenset({"true", "yes", "1", "on"})
_FALSE_STRINGS = frozenset({"false", "no", "0", "off", ""})


def _parse_bool(value: Any, name: str) -> bool:
    """Read a real bool from a param that may arrive as a string.

    ``bool("false")`` is True, so strings are matched explicitly.

    Raises:
        ValueError: If a string is not a recognised boolean spelling.
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return bool(value)


def load_inflation_prior(path: Path = DEFAULT_PRIORS_PATH) -> InflationPrior:
    """Read the fitted inflation prior, falling back to a wide default.

    Args:
        path: The fitted YAML, normally written by
            ``scripts/fit_inflation_prior.py``.

    Returns:
        The prior. When the file is absent a wide fallback is returned and the
        absence is logged at warning level, because an unfitted prior is a
        materially weaker claim and must not pass unremarked.
    """
    if not path.exists():
        logger.warning(
            "reconcile_inflation_prior_missing",
            path=str(path),
            hint="run python -m scripts.fit_inflation_prior",
            fallback_mu=_FALLBACK_MU,
        )
        return InflationPrior()

    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mixture = loaded.get("mixture") or {}
    regimes = loaded.get("regimes") or {}
    era = loaded.get("era") or {}
    prior = InflationPrior(
        anchor_regime=str(loaded.get("anchor_regime", "modern_scholarly")),
        faithful_mu=float(mixture.get("faithful_mu", 0.0)),
        faithful_sd=float(mixture.get("faithful_sd", 0.25)),
        rhetorical_mu=float(mixture.get("rhetorical_mu", _FALLBACK_MU)),
        rhetorical_sd=float(mixture.get("rhetorical_sd", _FALLBACK_SD)),
        regime_weights={
            str(name): float((info or {}).get("weight_rhetorical", _UNLABELLED_WEIGHT))
            for name, info in regimes.items()
        },
        era_mu=float(era.get("mu", 0.0)),
        era_sd=float(era.get("sd", 0.5)),
        provenance=dict(loaded.get("provenance") or {}),
    )
    logger.info(
        "reconcile_inflation_prior_loaded",
        path=str(path),
        anchor=prior.anchor_regime,
        regimes=sorted(prior.regime_weights),
        era_mu=prior.era_mu,
        digest=prior.provenance.get("gold_set_digest"),
    )
    return prior


def build_model(
    design: Design,
    *,
    priors: ModelPriors,
    inflation: InflationPrior,
    neutral: bool = False,
    ancient_cutoff_year: int | None = None,
) -> pm.Model:
    """Build the hierarchical source-disagreement model for one quantity.

    Args:
        design: The aligned arrays from
            :func:`pipeline.reconcilers.design.build_design`.
        priors: Hierarchy scales from the agent spec.
        inflation: The fitted claim-regime inflation prior.
        neutral: Build the regime-neutral variant used for force ratios; see
            "The neutral fit" in the module docstring. Troops only.
        ancient_cutoff_year: The stage's era-flag cutoff. Only the rotated troop
            era effect reads it, to check it equals the first era bin edge; None
            skips that check (the within-bin constancy check still runs).

    Returns:
        An unsampled :class:`pymc.Model`.

    Raises:
        ImportError: If pymc is not installed. Raised here rather than at
            import time, so the rest of the package stays usable without it.
        ValueError: If the likelihood family is not recognised, the anchor
            regime is not one the design knows about, or ``neutral`` is
            requested for a quantity other than troops, ``priors.era_effect`` is
            not a known mode, or the rotated era effect cannot be built (see
            :func:`_unlabelled_era_levels`).
    """
    import pymc as pm  # noqa: PLC0415 - deliberately deferred; see module docstring
    import pytensor.tensor as pt  # noqa: PLC0415

    if inflation.anchor_regime not in design.regimes:
        # design.py forces the reference regime into the vocabulary, so this can
        # only fire when the YAML names a different anchor. Left unchecked it
        # would create a phantom parameter with no observations sampling its
        # prior, on a differently scaled corpus, silently.
        raise ValueError(
            f"Anchor regime {inflation.anchor_regime!r} is not in the design's regimes "
            f"{design.regimes}. config/inflation_priors.yaml and "
            "pipeline.reconcilers.records.CLAIM_REGIMES have diverged."
        )

    if neutral and design.quantity != _TROOPS:
        raise ValueError("The neutral fit exists for troops only; casualties get none.")

    coords = design.coords()
    free_regimes = [r for r in design.regimes if r != inflation.anchor_regime]
    coords["regime_free"] = free_regimes
    if _ratio_level_mask(design).any():
        coords["ratio_pair"] = _ratio_pairs(design)[1]
    source_type_of_key = _source_type_of_key(design)

    # The observation-weighted share of each reference-coded level. These are
    # the directions the data identify; see device 3 in the module docstring.
    # Weighted by the rows that carry the regime offset: a row under the level
    # anchor carries none, so counting it would put the unlabelled offset into the
    # corpus level that no row actually has.
    anchor = level_anchor_mask(design)
    w_regime = (
        np.bincount(design.regime_index, weights=1.0 - anchor, minlength=len(design.regimes))
        / design.n_obs
    )
    w_level = np.bincount(design.level_index, minlength=len(design.levels)) / design.n_obs

    rotated_era = design.quantity == _TROOPS and _era_effect_name(priors.era_effect) == "rotated"
    unlabelled_ix = design.regimes.index(_UNLABELLED) if _UNLABELLED in design.regimes else None
    era_levels = pre_anchor = None
    if rotated_era:
        era_levels, pre_anchor = _unlabelled_era_levels(design, ancient_cutoff_year)
        # Rows of the unlabelled regime take g_unlabelled through u_c, not through
        # offset_bar: see "The period mean and its rotation" in the module docstring.
        if unlabelled_ix is not None:
            w_regime = w_regime.copy()
            w_regime[unlabelled_ix] = 0.0

    with pm.Model(coords=coords) as model:
        # ── claim regime: the inflation term, anchor pinned to zero ──────────
        g_regime = _regime_bias(pm, pt, design, inflation, free_regimes, neutral=neutral)
        g_regime = pm.Deterministic("g_regime", g_regime, dims="regime")

        # ── scope or casualty-type offsets ───────────────────────────────────
        delta_level = pm.Deterministic(
            "delta_level", _level_offsets(pm, pt, design, priors), dims="level"
        )

        # ── lone-branch offset: promoted single-arm figures under-count the total ──
        # Only when a row is flagged, so a fit with no promotion is unchanged.
        d_lone: Any = None
        if design.has_lone_branch:
            d_lone = pm.TruncatedNormal(
                "d_lone_branch",
                mu=priors.lone_branch_offset_prior_mu,
                sigma=priors.lone_branch_offset_prior_sd,
                lower=0.0,
                dims="lone_side",
            )

        # ── era fallback, on unlabelled rows only ────────────────────────────
        # Gated, because an ancient chronicle row already carries g_chronicle,
        # which was fitted on cases that were themselves mostly pre-modern:
        # applying the era term to it as well deflates the same rows twice.
        # The prior is measured from the gold set's own years. The mixture-gap
        # value used before was a different quantity with the opposite sign.
        # Declared before the rotation because the rotated era effect needs it.
        a_era = pm.Normal(
            "a_era",
            mu=0.0 if neutral else inflation.era_mu,
            sigma=_NEUTRAL_ERA_SD if neutral else inflation.era_sd,
        )
        era_column = _data(pm, "data_era", design.era * _unlabelled_mask(design) * (1.0 - anchor))

        # ── the rotation ─────────────────────────────────────────────────────
        # Sample the corpus-average log level, which the data identify, and
        # derive m0 from it. Without this, a reference level with no rows makes
        # its block's offset the intercept under another name.
        offset_bar_expr = pt.dot(w_regime, g_regime) + pt.dot(w_level, delta_level)
        era_h = None
        if era_levels is not None and pre_anchor is not None:
            g_unlabelled = g_regime[unlabelled_ix] if unlabelled_ix is not None else 0.0
            era_h = g_unlabelled * pre_anchor + a_era * era_levels
            offset_bar_expr = offset_bar_expr + era_h.mean()
        if d_lone is not None:
            rows_per_lone_side = np.bincount(
                design.lone_branch_offset_index,
                weights=design.lone_branch_rows,
                minlength=design.lone_branch_side_positions.size,
            )
            offset_bar_expr = offset_bar_expr - pt.dot(d_lone, rows_per_lone_side / design.n_obs)
        offset_bar = pm.Deterministic("offset_bar", offset_bar_expr)
        level = pm.Normal("corpus_level", mu=priors.side_prior_mu, sigma=_LEVEL_PRIOR_SD)
        m0 = pm.Deterministic("m0", level - offset_bar)

        marginal_side = _marginal_side_mask(design, priors)
        has_marginal = bool(marginal_side.any())
        if design.quantity == _TROOPS:
            side_loc, s_d_scale, zd = _troop_side_prior(
                pm, pt, design, priors, m0, era_h=era_h, marginal_side=marginal_side
            )
            if not has_marginal:
                side_loc = pm.Deterministic("mu_side", side_loc, dims="side")
        else:
            s0 = pm.HalfNormal("s0", sigma=priors.side_prior_sd_scale)
            # Heavy-tailed, with nu fixed from the spec. A Normal side prior against
            # a Student-t likelihood makes the model explain a genuinely large side
            # as outlying reports around a typical one (Kursk's 2.5M read as noise).
            # Non-centred: mu_side = m0 + s0 * z_side is unchanged.
            z_side = pm.StudentT("z_side", nu=priors.side_prior_nu, mu=0.0, sigma=1.0, dims="side")
            side_loc = pm.Deterministic("mu_side", m0 + s0 * z_side, dims="side")

        # ── source bias: type mean plus within-type deviation ────────────────
        # Only keys spanning enough battles get a deviation (see the nesting
        # section of the module docstring). With none, there is no u_source and
        # no tau_u: a zero-size or all-zero deviation would leave tau_u
        # sampling its prior and report clean convergence on nothing.
        b_type = _source_type_biases(pm, pt, design, priors)
        beta = b_type[source_type_of_key]
        deviation_groups = _deviation_groups(design, source_type_of_key)
        n_deviating_keys = sum(group.keys.size for group in deviation_groups)
        # Below the floor the scale would be learned from a handful of
        # deviations and is the prior under another name; fix it instead.
        hierarchical_deviation = n_deviating_keys >= priors.min_keys_for_hierarchical_deviation
        if deviation_groups:
            tau_u: Any = (
                pm.HalfNormal("tau_u", sigma=priors.source_deviation_prior_sd)
                if hierarchical_deviation
                else priors.source_deviation_prior_sd
            )
            z_source = _within_type_deviations(pm, pt, design, deviation_groups)
            u_source = pm.Deterministic("u_source", tau_u * z_source, dims="source_key")
            beta = beta + u_source
        beta_source = pm.Deterministic("beta_source", beta, dims="source_key")

        # A repeated claim counts once because build_design collapses each
        # lineage to one row; there is no lineage term. See collapse_lineages.

        # ── observation scale ────────────────────────────────────────────────
        # Troops take an informative LogNormal on the noise sd of each source
        # type, one for modern rows and one for rows before the noise cutoff
        # year. See "The observation-noise prior" in the module docstring.
        # Casualties, and troops under observation_noise_prior=inverse_gamma
        # (the behaviour before 2026-10-22), keep the inverse-gamma on the variance.
        informative = priors.informative_noise and design.quantity == _TROOPS
        has_ancient = informative and bool(design.ancient_rows.any())
        sigma_type_scale_ancient: Any = None
        if informative:
            modern_median = (
                inflation.faithful_sd
                if priors.noise_modern_median is None
                else priors.noise_modern_median
            )
            sigma_type_modern = pm.LogNormal(
                "sigma_type_modern",
                mu=float(np.log(modern_median)),
                sigma=priors.noise_modern_log_sd,
                dims="source_type",
            )
            # Same name and meaning as the inverse-gamma path's variable (the
            # modern-row type scale squared), so summaries read either.
            sigma_sq_type = pm.Deterministic(
                "sigma_sq_type", sigma_type_modern**2, dims="source_type"
            )
            sigma_type_scale = sigma_type_modern[source_type_of_key]
            if has_ancient:
                sigma_type_ancient = pm.LogNormal(
                    "sigma_type_ancient",
                    mu=float(np.log(priors.noise_ancient_median)),
                    sigma=priors.noise_ancient_log_sd,
                    dims="source_type",
                )
                sigma_type_scale_ancient = sigma_type_ancient[source_type_of_key]
        else:
            sigma_sq_type = pm.InverseGamma(
                "sigma_sq_type",
                alpha=priors.precision_prior_alpha,
                beta=priors.precision_prior_beta,
                dims="source_type",
            )
            sigma_type_scale = pm.math.sqrt(sigma_sq_type[source_type_of_key])
        if deviation_groups:
            tau_sigma: Any = (
                pm.HalfNormal("tau_sigma", sigma=priors.sigma_deviation_prior_sd)
                if hierarchical_deviation
                else priors.sigma_deviation_prior_sd
            )
            # Zero-sum within a type of own-effect keys only, for the same reason
            # as u_source: a free mean of z_sigma within such a type is the same
            # parameter as that type's sigma_sq_type. Measured on the recovery
            # corpus as tau_sigma at ess 201 and rhat 1.02, the last thing
            # failing the convergence gate.
            z_sigma = pm.Deterministic(
                "z_sigma",
                _within_type_deviations(pm, pt, design, deviation_groups, prefix="z_sigma"),
                dims="source_key",
            )
            deviation = pm.math.exp(tau_sigma * z_sigma)
            sigma_type_scale = sigma_type_scale * deviation
            if sigma_type_scale_ancient is not None:
                sigma_type_scale_ancient = sigma_type_scale_ancient * deviation
        # A pooled key's noise is its type's scale: one sigma per source type.
        sigma_source = pm.Deterministic("sigma_source", sigma_type_scale, dims="source_key")
        sigma_source_ancient: Any = None
        if sigma_type_scale_ancient is not None:
            sigma_source_ancient = pm.Deterministic(
                "sigma_source_ancient", sigma_type_scale_ancient, dims="source_key"
            )

        # Troops have neither term (P1): they let the noise escape its prior.
        is_troops = design.quantity == _TROOPS
        sigma_estimate: Any = None
        sigma_round: Any = None
        if not is_troops:
            sigma_estimate = pm.HalfNormal("sigma_estimate", sigma=priors.estimate_dispersion_sd)
            sigma_round = pm.HalfNormal("sigma_round", sigma=priors.roundness_dispersion_sd)

        # Every per-observation array enters as pm.Data, never as a numpy
        # constant. PyTensor's numba backend compiles constants into the
        # generated code as literals, and nutpie's compile then grows faster
        # than linearly in the corpus: 43s at 160 observations, 334s at 320,
        # and 11 GB without finishing at 670. As inputs, the compiled function
        # is the same size whatever the corpus. The model is unchanged.
        source_ix = _data(pm, "data_source_index", design.source_index)
        row_g = g_regime[_data(pm, "data_regime_index", design.regime_index)]
        if anchor.any():
            row_g = row_g * _data(pm, "data_regime_keep", 1.0 - anchor)
        eta = (
            side_loc[_data(pm, "data_side_index", design.side_index)]
            + beta_source[source_ix]
            + row_g
            + delta_level[_data(pm, "data_level_index", design.level_index)]
            + a_era * era_column
        )
        if d_lone is not None:
            eta = eta - d_lone[
                _data(pm, "data_lone_branch_index", design.lone_branch_offset_index)
            ] * _data(pm, "data_lone_branch", design.lone_branch_rows)
        ratio_mask = _ratio_level_mask(design)
        if ratio_mask.any():
            # delta_level is one corpus-wide constant per component, so the
            # killed-to-total ratio would be identical at Cannae and the Somme.
            # Each (side, non-total level) pair that occurs gets its own
            # offset r ~ N(0, sigma_ratio), non-centred, so the ratio varies
            # by battle and moves a level instead of only widening an interval.
            pair_of_row, _ = _ratio_pairs(design)
            sigma_ratio = pm.HalfNormal("sigma_ratio", sigma=priors.casualty_ratio_dispersion_sd)
            z_ratio = pm.Normal("z_ratio", 0.0, 1.0, dims="ratio_pair")
            eta = eta + (sigma_ratio * z_ratio)[_data(pm, "data_ratio_pair", pair_of_row)] * _data(
                pm, "data_ratio_mask", ratio_mask
            )

        # Monotone, interpretable inflation of the observation scale. These
        # terms stand for extra dispersion from a latent mixture: an unreadable
        # scope, a hedged figure, a number rounded to a convention. Added in
        # variance rather than in scale because that is the algebra for
        # independent error components.
        sigma_row = sigma_source[source_ix]
        if sigma_source_ancient is not None:
            is_ancient = _data(pm, "data_noise_ancient", design.ancient_rows)
            sigma_row = sigma_row + is_ancient * (sigma_source_ancient[source_ix] - sigma_row)
        # A stated range is one point row whose width is the extra spread.
        var = sigma_row**2 + _data(pm, "data_range_var", design.range_var)
        if not is_troops:
            var = (
                var
                + sigma_estimate**2
                * _data(pm, "data_is_estimate", design.is_estimate.astype(float))
                + sigma_round**2 * _data(pm, "data_roundness", design.roundness)
            )
        unknown_mask = _unknown_level_mask(design)
        if unknown_mask.any():
            sigma_unknown = pm.HalfNormal("sigma_unknown", sigma=priors.scope_unknown_dispersion_sd)
            var = var + sigma_unknown**2 * _data(pm, "data_unknown_mask", unknown_mask)
        log_y = _data(pm, "data_log_y", design.log_y)
        if has_marginal:
            # B: the side deviation d = s_d * zd of a single-point-row side is integrated out
            # of the likelihood (row variance gains s_d^2) and mu_side is drawn from the
            # exact conditional d | theta, y; see "Centred battle effect and marginalised side
            # deviation" (part B) in the module docstring.
            marg = marginal_side.astype(float)
            rs = _data(pm, "data_row_of_side", _row_of_side(design, marginal_side))
            v_s = var[rs]
            gain = s_d_scale**2 / (s_d_scale**2 + v_s)
            d_marg = (gain * (log_y[rs] - eta[rs]) + pt.sqrt(gain * v_s) * zd) * _data(
                pm, "data_side_marginal", marg
            )
            mu_side = pm.Deterministic("mu_side", side_loc + d_marg, dims="side")
            marginal_row = _data(pm, "data_marginal_row", marg[design.side_index])
            sd = pm.math.sqrt(var + s_d_scale**2 * marginal_row)
            # Conditional on d, as when d was explicit: summarise rebuilds the same pair.
            row_eta = eta + (mu_side - side_loc)[design.side_index]
            row_sd = pm.math.sqrt(var)
        else:
            sd = pm.math.sqrt(var)
            row_eta = eta
            row_sd = sd

        _attach_likelihood(pm, pt, design, eta, sd, log_y, priors)
        # Not registered as variables (n_obs-long deterministics would be
        # sampled and diagnosed for nothing); kept so a test can compile the
        # model's own per-row location and scale against summarise's rebuild.
        model.row_eta = row_eta
        model.row_sd = row_sd

    logger.info(
        "reconcile_model_built",
        quantity=design.quantity,
        n_obs=design.n_obs,
        n_sides=design.n_sides,
        n_sources=design.n_sources,
        n_source_keys_own_effect=design.n_source_keys_own_effect,
        n_source_keys_pooled=design.n_source_keys_pooled,
        likelihood=priors.likelihood_family,
        bound_likelihood=priors.bound_likelihood,
        hierarchical_deviation=hierarchical_deviation,
        anchor_regime=inflation.anchor_regime,
        free_regimes=free_regimes,
        era_mu=inflation.era_mu,
        neutral=neutral,
    )
    return model


def _troop_side_prior(
    pm_module: Any,
    pt_module: Any,
    design: Design,
    priors: ModelPriors,
    m0: Any,
    era_h: Any = None,
    marginal_side: np.ndarray | None = None,
) -> tuple[Any, Any, Any]:
    """The P1 side prior: era mean, shared battle effect and side deviation.

    ``mu_side = m0 + e[era_bin] + b[battle] + s_d * zd``, with ``b = s_b * zb`` non-centred by
    default; centring it made sampling worse on a sparse corpus (module docstring). With
    ``priors.battle_effect_centred`` (opt-in, for data-dominated corpora where the funnel
    slows ``s_b``) the free variable is ``b_raw ~ StudentT(nu, 0, s_b)`` and there is no
    ``zb``; the prior of ``(s_b, b)`` is identical. ``e`` depends on
    ``priors.era_effect``: ``legacy`` is ``tau_e * z_era`` with ``tau_e`` free,
    ``rotated`` is the sheared parameterisation of :func:`_rotated_era_effect`, and
    ``none`` drops it. An undated side maps to a sixth, appended zero rather than to a
    member of the zero-sum vector; see the module docstring.

    With ``priors.side_prior_independent`` the battle effect is dropped and the
    side deviation takes the combined scale, so total side variance stays
    comparable: ``mu_side = m0 + e[era_bin] + s_d * zd``.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        design: The design, for the per-side battle and era-bin indices.
        priors: Hierarchy scales.
        m0: The derived corpus level.
        era_h: ``g_unlabelled * pre + a_era * c`` over the five bins, required for
            ``rotated`` and ignored otherwise.
        marginal_side: Boolean mask over sides whose deviation is marginalised out of the
            likelihood (:func:`_marginal_side_mask`); their ``zd`` is dropped from the
            returned location. None or all-false keeps every ``zd`` explicit.

    Returns:
        ``(location, s_d, zd)``: the side location over ``side`` (not yet registered as
        ``mu_side``, since :func:`build_model` adds the marginal-side conditional draw),
        the side-deviation scale and the ``zd`` variable.
    """
    mode = _era_effect_name(priors.era_effect)
    era_of_side = _data(pm_module, "data_side_era_bin", design.era_bin_of_side)
    era_term: Any = 0.0
    if mode != "none":
        if mode == "legacy":
            tau_e = pm_module.HalfNormal("tau_e", sigma=priors.era_effect_prior_sd)
            z_era = pm_module.ZeroSumNormal("z_era", sigma=1.0, dims="era_bin")
            era_effect = pm_module.Deterministic("e", tau_e * z_era, dims="era_bin")
        else:
            era_effect = _rotated_era_effect(pm_module, pt_module, priors, era_h)
        era_with_undated = pt_module.concatenate([era_effect, pt_module.zeros(1)])
        era_term = era_with_undated[era_of_side]

    deviation_sd = priors.side_deviation_prior_sd
    if priors.side_prior_independent:
        deviation_sd = float(
            np.hypot(priors.battle_effect_prior_sd, priors.side_deviation_prior_sd)
        )
    s_d = pm_module.HalfNormal("s_d", sigma=deviation_sd)
    zd = pm_module.Normal("zd", mu=0.0, sigma=1.0, dims="side")
    if marginal_side is not None and marginal_side.any():
        explicit_zd = zd * _data(pm_module, "data_side_explicit_d", 1.0 - marginal_side)
    else:
        explicit_zd = zd
    location = m0 + era_term + s_d * explicit_zd

    if not priors.side_prior_independent:
        s_b = pm_module.HalfNormal("s_b", sigma=priors.battle_effect_prior_sd)
        # Non-centred on purpose: centring the Student-t battle effect gave 2081
        # divergences (rhat 1.57) on the main recovery corpus at target_accept 0.9,
        # against 82 with it non-centred.
        if priors.battle_effect_centred:
            raw = pm_module.StudentT(
                "b_raw", nu=priors.side_prior_nu, mu=0.0, sigma=s_b, dims="battle"
            )
            scaled = _centre_in_bins(pm_module, pt_module, design, mode, raw)
        else:
            zb = pm_module.StudentT("zb", nu=priors.side_prior_nu, mu=0.0, sigma=1.0, dims="battle")
            scaled = s_b * _centre_in_bins(pm_module, pt_module, design, mode, zb)
        battle_effect = pm_module.Deterministic("b", scaled, dims="battle")
        battle_of_side = _data(pm_module, "data_side_battle", design.battle_of_side)
        location = location + battle_effect[battle_of_side]

    return location, s_d, zd


def _centre_in_bins(pm_module: Any, pt_module: Any, design: Design, mode: str, x: Any) -> Any:
    """Subtract each era bin's mean over dated battles from ``x`` (A); a no-op without ``e``.

    A: ``b`` is a deviation from its period's mean over dated battles; ``e`` carries the
    whole period mean. Without this the bin mean of ``b`` duplicates ``e_k``.
    """
    if mode == "none":
        return x
    onehot, mean_w = _battle_bin_projector(design)
    bar = pt_module.dot(x, _data(pm_module, "data_battle_bin_mean", mean_w))
    return x - pt_module.dot(_data(pm_module, "data_battle_bin_onehot", onehot), bar)


def _battle_bin_projector(design: Design) -> tuple[np.ndarray, np.ndarray]:
    """One-hot and mean-weight matrices of battles by era bin, for centring ``zb`` (A).

    Args:
        design: The troop design.

    Returns:
        ``(onehot, mean_w)``, each ``(n_battles, n_bins)``. ``onehot`` marks a dated
        battle's bin (an undated battle's row is all zero); ``mean_w`` is ``onehot``
        divided by the bin's battle count, so ``zb @ mean_w`` is the per-bin mean.
    """
    n_bins = len(ERA_BIN_LABELS)
    bin_of_battle = np.full(design.n_battles, n_bins)
    bin_of_battle[design.battle_of_side] = design.era_bin_of_side
    onehot = np.zeros((design.n_battles, n_bins))
    dated = np.flatnonzero(bin_of_battle < n_bins)
    onehot[dated, bin_of_battle[dated]] = 1.0
    counts = onehot.sum(axis=0)
    return onehot, onehot / np.where(counts > 0, counts, 1.0)


def _marginal_side_mask(design: Design, priors: ModelPriors) -> np.ndarray:
    """Sides whose deviation ``d`` is integrated out of the likelihood (B).

    A side qualifies when it has exactly one row and that row is a point row (not a bound
    or censored one), the quantity is troops and the likelihood is Normal: then ``zd`` has
    no likelihood term of its own and the marginal is closed form. Everything else keeps
    an explicit ``zd``.

    Args:
        design: The design.
        priors: Supplies ``likelihood_family``.

    Returns:
        Boolean array over sides.
    """
    mask = np.zeros(design.n_sides, dtype=bool)
    if design.quantity != _TROOPS or priors.likelihood_family != "normal":
        return mask
    rows_per_side = np.bincount(design.side_index, minlength=design.n_sides)
    point_per_side = np.bincount(design.side_index[design.point_rows], minlength=design.n_sides)
    mask[(rows_per_side == 1) & (point_per_side == 1)] = True
    return mask


def _row_of_side(design: Design, mask: np.ndarray) -> np.ndarray:
    """Per side, the index of its row where ``mask`` is set, else 0 (a masked-out dummy)."""
    rows = np.zeros(design.n_sides, dtype=int)
    rows[design.side_index] = np.arange(design.n_obs)
    return np.where(mask, rows, 0)


def _zero_sum_basis(n: int) -> np.ndarray:
    """Orthonormal basis of the zero-sum subspace of R^n (Helmert), shape ``(n, n - 1)``.

    Orthonormal so the free coordinates keep unit scale for the mass matrix.
    """
    basis = np.zeros((n, n - 1))
    for k in range(1, n):
        basis[:k, k - 1] = 1.0
        basis[k, k - 1] = -float(k)
        basis[:, k - 1] /= np.sqrt(k * (k + 1.0))
    return basis


def _rotated_era_effect(pm_module: Any, pt_module: Any, priors: ModelPriors, era_h: Any) -> Any:
    """The era effect ``e`` in rotated coordinates; see the module docstring.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        priors: Supplies ``era_effect_prior_sd``, the constant ``sigma_e``.
        era_h: ``g_unlabelled * pre + a_era * c`` over the five bins.

    Returns:
        The ``e`` deterministic (zero-sum over ``era_bin``). Its prior is the
        ``e_prior`` potential, a ZeroSumNormal logp at ``e``; the shear from
        ``(u_c, g, a)`` to ``(e, g, a)`` has unit Jacobian, so none is added.
    """
    n_bins = len(ERA_BIN_LABELS)
    basis = _zero_sum_basis(n_bins)
    sigma_e = float(priors.era_effect_prior_sd)

    def random_u(
        h: np.ndarray,
        _carrier: np.ndarray,
        rng: np.random.Generator | None = None,
        size: Any = None,
    ) -> np.ndarray:
        # Flat has no sampler, which would make the prior predictive check fail. The
        # prior-implied draw is e ~ ZeroSumNormal(sigma_e) mapped back through
        # u = e + h - hbar; the density stays flat (the Potential is the prior).
        generator = rng if rng is not None else np.random.default_rng()
        batch = np.broadcast_shapes(h.shape[:-1], () if size is None else tuple(size))
        z = generator.normal(0.0, sigma_e, size=(*batch, n_bins))
        e = z - z.mean(axis=-1, keepdims=True)
        u = e + h - h.mean(axis=-1, keepdims=True)
        return np.asarray(u @ basis)

    u_free = pm_module.CustomDist(
        "u_c_free",
        era_h,
        # Carries the support length: the signature cannot infer m from h alone.
        pt_module.zeros(n_bins - 1),
        logp=lambda value, h, _carrier: pt_module.zeros_like(value).sum(axis=-1),
        random=random_u,
        support_point=lambda rv, size, h, _carrier: pt_module.zeros((n_bins - 1,)),
        signature="(n),(m)->(m)",
        shape=(n_bins - 1,),
    )
    u_c = pm_module.Deterministic("u_c", pt_module.dot(basis, u_free), dims="era_bin")
    era_effect = pm_module.Deterministic("e", u_c + era_h.mean() - era_h, dims="era_bin")
    pm_module.Potential(
        "e_prior",
        pm_module.logp(
            pm_module.ZeroSumNormal.dist(sigma=priors.era_effect_prior_sd, shape=n_bins),
            era_effect,
        ),
    )
    return era_effect


def _unlabelled_era_levels(
    design: Design, ancient_cutoff_year: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Per era bin, the value of ``design.era`` on unlabelled rows and the anchor gate.

    On a dated unlabelled row the era column is constant within its era bin, because
    the flag is ``year < cutoff`` and the cutoff is the first bin edge; the rotated era
    effect needs that constant, ``c_k``, to cancel ``a_era``'s part of ``u_k``. It is
    read from the design, never hard-coded. A bin with no such rows takes the value
    the flag would give, ``flag_k - mean``, with ``mean`` recovered from the bins that
    do have rows (0 if none, as in ``build_design``). That value only enters
    ``hbar`` and the labelled-only sides of that bin, i.e. the prior on ``m0``
    given ``(g, a_era)``, not any unlabelled row's ``eta``, so it is a convention.
    Anchored bins (1800 on) take 0: the column is zeroed there.

    Args:
        design: The troop design.
        ancient_cutoff_year: The stage's cutoff, or None to skip that check.

    Returns:
        ``(c, pre)``, each shape ``(n_bins,)``; ``pre_k`` is 1 for the bins before
        the level anchor (where ``g_unlabelled`` is applied), else 0.

    Raises:
        ValueError: If the cutoff differs from the first bin edge, if the era column
            is not constant within a bin on those rows, or if it is not the cutoff
            flag minus one constant across the bins.
    """
    first_edge = _ERA_BIN_EDGES[0]
    if ancient_cutoff_year is not None and ancient_cutoff_year != first_edge:
        raise ValueError(
            f"era_effect 'rotated' needs ancient_cutoff_year == the first era bin edge "
            f"({first_edge}), got {ancient_cutoff_year}; the era flag would not be "
            "constant within an era bin. Use era_effect: legacy or none."
        )
    n_bins = len(ERA_BIN_LABELS)
    upper = np.array([*_ERA_BIN_EDGES, np.inf])
    pre = (upper <= MODERN_FROM_YEAR).astype(float)
    flag = np.zeros(n_bins)
    flag[0] = 1.0
    bin_of_row = design.era_bin_of_side[design.side_index]
    applied = (_unlabelled_mask(design) > 0) & (level_anchor_mask(design) == 0)
    levels = np.full(n_bins, np.nan)
    for k in range(n_bins):
        values = design.era[applied & (bin_of_row == k)]
        if values.size == 0:
            continue
        if pre[k] == 0.0:
            raise ValueError(
                f"unlabelled rows in era bin {ERA_BIN_LABELS[k]!r} are not level-anchored, "
                "so the rotated era effect cannot be built"
            )
        if float(np.ptp(values)) > 1e-9:
            raise ValueError(
                f"design.era is not constant within era bin {ERA_BIN_LABELS[k]!r} on "
                "dated unlabelled rows; the rotated era effect needs one value per bin"
            )
        levels[k] = float(values[0])
    seen = ~np.isnan(levels)
    shifts = flag[seen] - levels[seen]
    if shifts.size and float(np.ptp(shifts)) > 1e-9:
        raise ValueError("design.era is not the cutoff flag minus one constant across era bins")
    mean = float(shifts[0]) if shifts.size else 0.0
    filled = np.where(pre > 0, flag - mean, 0.0)
    return np.where(seen, levels, filled), pre


def noise_prior_medians(priors: ModelPriors, inflation: InflationPrior) -> tuple[float, float]:
    """Prior medians of the modern and ancient noise sd.

    Args:
        priors: Hierarchy scales; ``noise_modern_median`` overrides the gold set's.
        inflation: Supplies ``faithful_sd`` when no modern median is set.

    Returns:
        ``(modern, ancient)``.
    """
    modern = (
        inflation.faithful_sd if priors.noise_modern_median is None else priors.noise_modern_median
    )
    return float(modern), float(priors.noise_ancient_median)


def level_anchor_mask(design: Design) -> np.ndarray:
    """Flag the troop rows read at face value: unlabelled and dated 1800 or later.

    On these rows the regime offset ``g_unlabelled`` and the era term ``a_era``
    contribute exactly zero. See "The level anchor" in the module docstring.

    Args:
        design: The design; casualties get no anchor.

    Returns:
        A float array, 1.0 on an anchored row. An undated row is never anchored.
    """
    if design.quantity != _TROOPS:
        return np.zeros(design.n_obs, dtype=float)
    year = design.year_of_row
    dated_modern = np.zeros(design.n_obs, dtype=bool)
    np.greater_equal(year, ANCHOR_FROM_YEAR, out=dated_modern, where=~np.isnan(year))
    mask: np.ndarray = (dated_modern & (_unlabelled_mask(design) > 0)).astype(float)
    return mask


def _data(pm_module: Any, name: str, values: np.ndarray) -> Any:
    """Register a per-observation array as model data rather than a constant.

    Args:
        pm_module: The imported pymc module.
        name: The data container's name; prefixed ``data_`` so it can never
            collide with a dimension or a likelihood term.
        values: The array.

    Returns:
        The ``pm.Data`` container, usable wherever the array was.
    """
    return pm_module.Data(name, values)


def _source_type_of_key(design: Design) -> np.ndarray:
    """Map each source key onto its source-type index.

    Args:
        design: The design, whose ``source_keys`` carry their own type.

    Returns:
        An integer array of length ``n_sources``.
    """
    lookup = {name: i for i, name in enumerate(design.source_types)}
    return np.array([lookup[key.source_type] for key in design.source_keys], dtype=int)


def _source_type_biases(pm_module: Any, pt_module: Any, design: Design, priors: ModelPriors) -> Any:
    """The per-source-type bias vector, with the pinned type held at exactly zero.

    Without the pinned type this is the plain zero-sum ``b_type``. With it, the
    free zero-sum vector runs over the other types (``b_type_free``) and a fixed
    zero is spliced in at the pinned type's position, as the undated era bin is.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        design: The design, whose ``source_types`` fix the order.
        priors: Hierarchy scales.

    Returns:
        A vector over the ``source_type`` dimension, named ``b_type``.
    """
    if PINNED_BIAS_SOURCE_TYPE not in design.source_types:
        return pm_module.ZeroSumNormal("b_type", sigma=priors.bias_prior_sd, dims="source_type")
    position = design.source_types.index(PINNED_BIAS_SOURCE_TYPE)
    free_types = [t for t in design.source_types if t != PINNED_BIAS_SOURCE_TYPE]
    if not free_types:
        return pm_module.Deterministic("b_type", pt_module.zeros(1), dims="source_type")
    free = pm_module.ZeroSumNormal(
        "b_type_free",
        sigma=priors.bias_prior_sd,
        shape=len(free_types),
    )
    full = pt_module.concatenate([free[:position], pt_module.zeros(1), free[position:]])
    return pm_module.Deterministic("b_type", full, dims="source_type")


class DeviationGroup(NamedTuple):
    """One source type's keys that carry a within-type deviation.

    Attributes:
        type_name: The source type.
        keys: Indices of the type's own-effect keys.
        zero_sum: Whether their deviations are constrained to sum to zero. Only
            when the type has no pooled key: a pooled key identifies ``b_type``,
            and a zero-sum on the others would pin it to their mean.
    """

    type_name: str
    keys: np.ndarray
    zero_sum: bool


def _deviation_groups(design: Design, source_type_of_key: np.ndarray) -> list[DeviationGroup]:
    """The source-type groups that can carry a within-type deviation.

    A type whose keys all have their own effect needs two of them, with a
    zero-sum: one key's deviation is its type's mean, which ``b_type`` already
    carries. A type that also holds pooled keys needs only one, with no
    zero-sum. There ``b_type`` against the own keys' mean deviation is settled
    by the deviation prior (partial pooling), not by the pooled keys, which
    after S3 rarely co-report and so pin it only weakly; the type biases then
    no longer sum exactly to zero and the absolute level depends softly on
    ``tau_u``'s prior. Exposure on the current corpus is zero.

    Args:
        design: The design, whose ``source_has_own_effect`` selects the keys.
        source_type_of_key: Each key's source-type index.

    Returns:
        One :class:`DeviationGroup` per qualifying type. Empty when none
        qualifies, in which case the model builds no deviation terms at all.
    """
    groups: list[DeviationGroup] = []
    for type_index, type_name in enumerate(design.source_types):
        if type_name == PINNED_BIAS_SOURCE_TYPE:
            continue
        in_type = source_type_of_key == type_index
        own = np.flatnonzero(in_type & design.source_has_own_effect)
        if own.size == 0:
            continue
        has_pooled = bool((in_type & ~design.source_has_own_effect).any())
        if has_pooled:
            groups.append(DeviationGroup(type_name, own, zero_sum=False))
        elif own.size >= 2:
            groups.append(DeviationGroup(type_name, own, zero_sum=True))
    return groups


def _within_type_deviations(
    pm_module: Any,
    pt_module: Any,
    design: Design,
    groups: list[DeviationGroup],
    *,
    prefix: str = "z_source",
) -> Any:
    """Per-source deviations, zero-sum within a type only where that is safe.

    Zero-sum across all keys leaves the type-level mean of the deviations free,
    and that mean is the same parameter as ``b_type``. With a single key in a
    type the two are exactly confounded; with several the ridge is softer but
    still costs most of the effective sample size on ``tau_u``. A type whose
    keys all carry a deviation is therefore zero-sum within the type, and one
    holding a single such key gets none. In a type that also holds pooled keys
    those identify ``b_type``, so the deviations are plain standard normals
    there; see device 2 in the module docstring.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        design: The design.
        groups: From :func:`_deviation_groups`.
        prefix: Name stem for the per-type variables, so the bias deviations and
            the noise-scale deviations stay distinct.

    Returns:
        A pytensor vector over the ``source_key`` dimension, exactly zero for
        every key outside ``groups``.
    """
    z = pt_module.zeros(len(design.source_keys))
    for group in groups:
        name = f"{prefix}_{group.type_name}"
        draw = (
            pm_module.ZeroSumNormal(name, sigma=1.0, shape=group.keys.size)
            if group.zero_sum
            else pm_module.Normal(name, mu=0.0, sigma=1.0, shape=group.keys.size)
        )
        z = pt_module.set_subtensor(z[group.keys], draw)
    return z


def _regime_bias(
    pm_module: Any,
    pt_module: Any,
    design: Design,
    inflation: InflationPrior,
    free_regimes: list[str],
    *,
    neutral: bool = False,
) -> Any:
    """Build the claim-regime bias vector, with the anchor pinned to zero.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        design: The design, for the regime labels.
        inflation: The fitted prior.
        free_regimes: The regimes that are not the anchor.
        neutral: Give the unlabelled regime the faithful-component prior
            instead of its mixture-weighted one.

    Returns:
        A pytensor vector over the ``regime`` dimension.
    """
    full = pt_module.zeros(len(design.regimes))
    if not free_regimes:
        return full

    def moments(regime: str) -> tuple[float, float]:
        if neutral and regime == _UNLABELLED:
            return inflation.faithful_mu, inflation.faithful_sd
        return inflation.moments_for(regime)

    mus = np.array([moments(r)[0] for r in free_regimes])
    sds = np.array([moments(r)[1] for r in free_regimes])
    free = pm_module.Normal("g_free", mu=mus, sigma=sds, dims="regime_free")

    positions = np.array([design.regimes.index(r) for r in free_regimes], dtype=int)
    return pt_module.set_subtensor(full[positions], free)


def _level_offsets(pm_module: Any, pt_module: Any, design: Design, priors: ModelPriors) -> Any:
    """Build the scope or casualty-type offsets against a pinned reference.

    For troops the offsets are **cumulative** non-negative increments, which is
    what actually encodes the containment hierarchy (engaged within available
    within a theatre roster). Independent half-normals would only bound each
    level above the reference and would happily put ``theatre_strength`` below
    ``available``. ``unknown`` is the exception: it is a latent mixture over
    the real scopes, so it takes a free offset weakly centred on the reference,
    and its extra variance is added separately.

    For casualties the components are *subsets* of a total, so their offsets
    are non-positive and independent rather than nested: killed is not nested
    inside wounded.

    Args:
        pm_module: The imported pymc module.
        pt_module: The imported pytensor.tensor module.
        design: The design, for the level labels.
        priors: Hierarchy scales.

    Returns:
        A pytensor vector over the ``level`` dimension, with index 0 zero.
    """
    is_troops = design.quantity == _TROOPS
    parts: list[Any] = [pt_module.constant(0.0)]
    running: Any = pt_module.constant(0.0)

    for level in design.levels[1:]:
        if is_troops and level == "unknown":
            parts.append(pm_module.Normal("delta_unknown", mu=0.0, sigma=0.3))
        elif is_troops:
            # Cumulative: each ordered scope sits at or above the one before.
            running = running + pm_module.HalfNormal(
                f"d_{level}", sigma=priors.scope_offset_prior_sd
            )
            parts.append(running)
        else:
            parts.append(
                -pm_module.HalfNormal(f"d_{level}", sigma=priors.casualty_type_offset_prior_sd)
            )

    return pt_module.stack(parts)


def _unknown_level_mask(design: Design) -> np.ndarray:
    """Flag the rows whose level is the residual 'unknown' scope.

    Args:
        design: The design.

    Returns:
        A float array, 1.0 where the row's level is ``"unknown"``.
    """
    if "unknown" not in design.levels:
        return np.zeros(design.n_obs, dtype=float)
    index = design.levels.index("unknown")
    mask: np.ndarray = (design.level_index == index).astype(float)
    return mask


def _ratio_level_mask(design: Design) -> np.ndarray:
    """Flag the casualty rows whose type is a component rather than the total.

    Args:
        design: The design.

    Returns:
        A float array, 1.0 where a casualty row's level is not the reference
        (``total``) level; all zeros for troops.
    """
    if design.quantity == _TROOPS:
        return np.zeros(design.n_obs, dtype=float)
    mask: np.ndarray = (design.level_index != 0).astype(float)
    return mask


def _ratio_pairs(design: Design) -> tuple[np.ndarray, list[str]]:
    """The (side, component level) pairs that carry a casualty ratio offset.

    Args:
        design: The design.

    Returns:
        ``(pair_of_row, labels)``: for each row the index of its pair (0 for a
        row that is not a ratio row, which the ratio mask zeroes out), and the
        ``"{side_id}:{level}"`` label of each pair. Only pairs that occur get
        an offset, so a side with no component-level report carries none.
    """
    mask = _ratio_level_mask(design) > 0
    pair_of_row = np.zeros(design.n_obs, dtype=int)
    index: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    for row in np.flatnonzero(mask):
        key = (int(design.side_index[row]), int(design.level_index[row]))
        if key not in index:
            index[key] = len(labels)
            labels.append(f"{design.side_ids[key[0]]}:{design.levels[key[1]]}")
        pair_of_row[row] = index[key]
    return pair_of_row, labels


def _unlabelled_mask(design: Design) -> np.ndarray:
    """Flag the rows whose claim regime could not be read.

    Args:
        design: The design.

    Returns:
        A float array, 1.0 where the row's regime is ``"unlabelled"``.
    """
    if "unlabelled" not in design.regimes:
        return np.zeros(design.n_obs, dtype=float)
    index = design.regimes.index("unlabelled")
    mask: np.ndarray = (design.regime_index == index).astype(float)
    return mask


def _attach_likelihood(
    pm_module: Any,
    pt_module: Any,
    design: Design,
    eta: Any,
    sd: Any,
    log_y: Any,
    priors: ModelPriors,
) -> None:
    """Attach the point and censored likelihood terms.

    The censoring direction is inverted relative to the flag names, and that
    inversion happens once, in :mod:`pipeline.reconcilers.design`. Here the
    partitions are taken at face value: ``censor_lower_at`` means the latent
    value lies below the observation, which ``pm.Censored`` expresses as
    ``lower``.

    Args:
        pm_module: The imported pymc module.
        design: The design.
        eta: The linear predictor.
        sd: The per-observation scale.
        log_y: The observed log values, as model data.
        pt_module: The imported pytensor.tensor module.
        priors: The hierarchy scales; ``likelihood_family`` is ``"contaminated"``
            (a two-component Normal mixture on point rows, so a scope or
            extraction error goes to a wide component instead of inflating
            sigma), ``"student_t"`` or ``"normal"``. Censored and bound rows are
            Normal in the contaminated family. ``bound_likelihood`` is
            ``"censored"`` or ``"exgaussian"``; the latter replaces the two
            ``pm.Censored`` terms with a one-sided excess, Gaussian whatever the
            family.

    Raises:
        ValueError: If the family or the bound likelihood is not recognised.
    """
    family = priors.likelihood_family
    if family not in ("contaminated", "student_t", "normal"):
        raise ValueError(
            f"Unknown likelihood_family {family!r}; expected contaminated, student_t or normal"
        )
    if priors.bound_likelihood not in ("censored", "exgaussian"):
        raise ValueError(
            f"Unknown bound_likelihood {priors.bound_likelihood!r}; expected censored or exgaussian"
        )

    nu: Any = None
    if family == "student_t":
        # Concentrated on small values on purpose. PyMC's Gamma takes a rate,
        # so Gamma(2, 0.1) would have mean 20, where StudentT is visually
        # Normal -- the robustness the family is here for would be asserted and
        # not delivered. Gamma(2, 0.5) has mean 4, so nu sits near 7 with the
        # floor at 3 and the tails stay genuinely heavy. The troop floor is 3
        # (student_t_nu_floor), not 2: at 2 the variance is infinite and the
        # sampler used it to absorb disagreement as noise, which inflated every
        # singleton's scale (nu 3.4 with sigma 0.51 on the corpus). Registered as
        # a Deterministic so it reaches the trace and the convergence diagnostics.
        nu = pm_module.Deterministic(
            "nu", pm_module.Gamma("nu_raw", alpha=2.0, beta=0.5) + priors.student_t_nu_floor
        )

    def dist(rows: Any) -> Any:
        if family != "student_t":
            return pm_module.Normal.dist(mu=eta[rows], sigma=sd[rows])
        return pm_module.StudentT.dist(nu=nu, mu=eta[rows], sigma=sd[rows])

    def rows_data(name: str, rows: np.ndarray) -> Any:
        # The row partitions are per-observation arrays too; see build_model.
        return pm_module.Data(f"data_rows_{name}", rows)

    pi: Any = None
    if family == "contaminated" and (
        design.point_rows.size or priors.bound_likelihood == "exgaussian"
    ):
        pi = pm_module.Beta(
            "pi_contam", alpha=priors.contamination_pi_alpha, beta=priors.contamination_pi_beta
        )

    if design.point_rows.size:
        rows = rows_data("point", design.point_rows)
        if family == "contaminated":
            wide_sd = pt_module.sqrt(sd[rows] ** 2 + priors.contamination_sd**2)
            pm_module.Mixture(
                "obs_point",
                w=pt_module.stack([1.0 - pi, pi]),
                comp_dists=[
                    pm_module.Normal.dist(mu=eta[rows], sigma=sd[rows]),
                    pm_module.Normal.dist(mu=eta[rows], sigma=wide_sd),
                ],
                observed=log_y[rows],
            )
        elif family == "normal":
            pm_module.Normal("obs_point", mu=eta[rows], sigma=sd[rows], observed=log_y[rows])
        else:
            pm_module.StudentT(
                "obs_point", nu=nu, mu=eta[rows], sigma=sd[rows], observed=log_y[rows]
            )

    if priors.bound_likelihood == "exgaussian":
        # Point rows get heavy tails (student_t) or a wide component
        # (contaminated); the ExGaussian's noise is Gaussian. Match the
        # variance so a bound row is not given a tighter noise scale than a
        # point row from the same source. The tails still differ (see
        # _attach_exgaussian_bounds).
        if family == "student_t":
            bound_sd = sd * pt_module.sqrt(nu / (nu - 2.0))
        elif family == "contaminated":
            bound_sd = pt_module.sqrt(sd**2 + pi * priors.contamination_sd**2)
        else:
            bound_sd = sd
        _attach_exgaussian_bounds(pm_module, design, eta, bound_sd, log_y, priors, rows_data)
    else:
        if design.censor_lower_at.size:
            rows = rows_data("censor_lower", design.censor_lower_at)
            pm_module.Censored(
                "obs_censor_lower",
                dist(rows),
                lower=log_y[rows],
                upper=np.inf,
                observed=log_y[rows],
            )

        if design.censor_upper_at.size:
            rows = rows_data("censor_upper", design.censor_upper_at)
            pm_module.Censored(
                "obs_censor_upper",
                dist(rows),
                lower=-np.inf,
                upper=log_y[rows],
                observed=log_y[rows],
            )

    if design.zero_rows.size:
        # "One casualty or fewer". Kept rather than dropped, because zero
        # casualties is a fact, and censored rather than log1p-shifted, because
        # log1p would move the scale of every other observation.
        rows = rows_data("zero", design.zero_rows)
        pm_module.Censored(
            "obs_zero",
            dist(rows),
            lower=log_y[rows],
            upper=np.inf,
            observed=log_y[rows],
        )


def _attach_exgaussian_bounds(
    pm_module: Any,
    design: Design,
    eta: Any,
    sd: Any,
    log_y: Any,
    priors: ModelPriors,
    rows_data: Any,
) -> None:
    """Model a lone bound as a noisy report plus a one-sided excess.

    Pure censoring says the truth lies on one side of the figure and nothing
    about how far, so with many bound reports it lets the latent level drift
    away from them. Here "up to X" is ``log y = eta + noise + excess`` and "at
    least X" is ``log y = eta - excess + noise`` with ``excess`` exponential, which
    puts the truth a typical distance from the stated figure. The second case is
    fitted as ``-log y ~ ExGaussian(-eta, sd, nu)``.

    Two limits worth knowing. The ExGaussian's noise has Gaussian tails, not the
    Student-t tails of point rows, so a mis-extracted bound (a figure that is
    not a bound at all) is less robustly absorbed than a mis-extracted point;
    the caller inflates ``sd`` to the point rows' variance so the scale at
    least matches. And there is one excess rate per direction (per bound kind
    for "at least X" when ``bound_excess_by_kind``), shared by every side and
    source: "up to X" is assumed to overshoot by the same typical amount in a
    Roman and a modern report.

    Args:
        pm_module: The imported pymc module.
        design: The design; ``censor_lower_at`` holds the "up to X" rows and
            ``censor_upper_at`` the "at least X" rows (see the module
            docstring of :mod:`pipeline.reconcilers.design`).
        eta: The linear predictor.
        sd: The per-observation scale, already matched to the point rows'
            noise variance.
        log_y: The observed log values, as model data.
        priors: Supplies ``bound_excess_prior_sd``.
        rows_data: Registers a row partition as model data.
    """
    if design.censor_lower_at.size:
        rows = rows_data("censor_lower", design.censor_lower_at)
        lambda_upper = pm_module.HalfNormal("lambda_upper", sigma=priors.bound_excess_prior_sd)
        pm_module.ExGaussian(
            "obs_bound_upper",
            mu=eta[rows],
            sigma=sd[rows],
            nu=lambda_upper,
            observed=log_y[rows],
        )

    if design.censor_upper_at.size:
        rows = rows_data("censor_upper", design.censor_upper_at)
        if priors.bound_excess_by_kind:
            # One excess per kind that has a lower-bound row (a stated floor and a
            # derived partial sum are different statements); a kind with no row
            # gets no parameter. lambda_upper stays one: it has a handful of rows.
            kinds = design.lower_bound_kinds
            lambda_lower = pm_module.HalfNormal(
                "lambda_lower", sigma=priors.bound_excess_prior_sd, dims="bound_kind"
            )
            nu_lower = lambda_lower[design.bound_kind_index(design.censor_upper_at, kinds)]
        else:
            lambda_lower = pm_module.HalfNormal("lambda_lower", sigma=priors.bound_excess_prior_sd)
            nu_lower = lambda_lower
        pm_module.ExGaussian(
            "obs_bound_lower",
            mu=-eta[rows],
            sigma=sd[rows],
            nu=nu_lower,
            observed=-log_y[rows],
        )


def build_sample_kwargs(settings: SamplerSettings) -> dict[str, Any]:
    """Build the keyword arguments for ``pm.sample``.

    Args:
        settings: Sampler settings.

    Returns:
        The kwargs. ``nuts_sampler_kwargs`` is present only for nutpie (it
        carries ``save_warmup=False``, plus low-rank adaptation when enabled).
    """
    kwargs: dict[str, Any] = {
        "draws": settings.draws,
        "tune": settings.tune,
        "chains": settings.chains,
        "cores": settings.cores,
        "target_accept": settings.target_accept,
        "random_seed": settings.random_seed,
        "progressbar": False,
    }
    if settings.nuts_sampler and settings.nuts_sampler != "pymc":
        kwargs["nuts_sampler"] = settings.nuts_sampler
        if settings.nuts_sampler == "nutpie":
            # pm.sample does not forward save_warmup on the nutpie path and nutpie
            # defaults to True; nothing reads warmup_posterior, it only costs RAM.
            kwargs["nuts_sampler_kwargs"] = {"save_warmup": False}
    else:
        # nutpie ignores idata_kwargs and warns; only pass it where it applies.
        # The pointwise log-likelihood is n_obs by n_draws and nothing reads it.
        kwargs["idata_kwargs"] = {"log_likelihood": False}
    if settings.low_rank_mass_matrix:
        if settings.nuts_sampler == "nutpie":
            # nutpie >= 0.16 spells the old low_rank_modified_mass_matrix flag
            # adaptation="low_rank"; PyMC forwards nuts_sampler_kwargs to nutpie.sample.
            kwargs["nuts_sampler_kwargs"] = {
                **kwargs["nuts_sampler_kwargs"],
                "adaptation": "low_rank",
            }
        else:
            logger.warning(
                "reconcile_low_rank_ignored",
                nuts_sampler=settings.nuts_sampler,
                hint="low-rank mass matrix adaptation needs nuts_sampler=nutpie",
            )
    return kwargs


def sample(
    model: pm.Model, settings: SamplerSettings, *, compile_key: Hashable | None = None
) -> az.InferenceData:
    """Sample a built model.

    Args:
        model: The model from :func:`build_model`.
        settings: Sampler settings.
        compile_key: When set and the sampler is nutpie, reuse a compiled model
            of the same structure and swap in this model's ``pm.Data`` (see
            :mod:`pipeline.reconcilers.compiled_sampler`); draws are identical
            to the ``pm.sample`` path. None compiles afresh.

    Returns:
        The posterior, as ArviZ InferenceData.

    Raises:
        ImportError: If pymc is not installed.
    """
    import pymc as pm  # noqa: PLC0415 - deliberately deferred; see module docstring

    kwargs = build_sample_kwargs(settings)
    if compile_key is not None and kwargs.get("nuts_sampler") == "nutpie":
        from pipeline.reconcilers.compiled_sampler import sample_compiled  # noqa: PLC0415

        try:
            return sample_compiled(model, settings, kwargs, compile_key)
        except ImportError:
            pass  # nutpie missing: take the pm.sample path and its warning fallback below

    with model:
        try:
            idata = pm.sample(**kwargs)
        except (ImportError, ValueError, RuntimeError) as exc:
            # nutpie is the default because PyTensor without a C compiler falls
            # back to Python ops, which is far too slow for this model. If it
            # is unavailable, say so loudly and carry on rather than failing
            # the whole stage over a sampler choice.
            if "nuts_sampler" not in kwargs:
                raise
            logger.warning(
                "reconcile_nuts_sampler_unavailable",
                requested=settings.nuts_sampler,
                error=str(exc),
                error_type=type(exc).__name__,
                hint="falling back to the default PyMC sampler; expect this to be slow",
            )
            kwargs.pop("nuts_sampler")
            kwargs["idata_kwargs"] = {"log_likelihood": False}
            idata = pm.sample(**kwargs)

    return idata
