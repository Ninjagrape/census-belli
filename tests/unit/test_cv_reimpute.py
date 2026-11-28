"""Per-fold re-imputation for cross-validation on substantive rounds (H2): synthetic, no DB.

The outcome-model fit is replaced by a deterministic stub that reads only
weighted outcomes, so these tests pin the plumbing the guarantee rests on: the
held-out fold enters theta_f with weight 0, is left out of the acceptance plan,
and keeps the outcome-blind covariate draw.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import structlog
import structlog.testing

from pipeline.evaluators import cv as cv_module
from pipeline.evaluators.config import EvaluateParams
from pipeline.evaluators.cv import check_cv_leak, run_cross_validation
from pipeline.evaluators.folds import assign_folds
from pipeline.evaluators.reimpute import (
    FOLD_SEED_STRIDE,
    FoldReimputer,
    ReimputationError,
    ThetaFit,
    fold_seed,
    load_fold_reimputer,
)
from pipeline.evaluators.report import _cv_section
from pipeline.imputers.conditional import RoundSet, covariate_draws
from pipeline.imputers.outputs import write_rounds
from pipeline.imputers.refit_inputs import (
    REFIT_INPUTS_NAME,
    RefitInputs,
    load_refit_inputs,
    save_refit_inputs,
)
from pipeline.imputers.smc_theta import moment_match_x_diff
from pipeline.modelers.config import ModelParams, load_model_params, model_priors_digest
from pipeline.modelers.design import build_design as build_model_design
from pipeline.modelers.design import structural_hash
from pipeline.modelers.load import ImputedRound, fill_camp_log_troops, read_rounds
from pipeline.modelers.model import build_measurement_model
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import ModelDesign
from pipeline.stages.evaluate import cv_design
from tests.model.smc_sim import DESIGN_PARAMS, SmcWorld, simulate_world
from tests.unit.evaluators_helpers import FakeFitter, FakeJointFitter
from tests.unit.evaluators_helpers import _measured as fake_measured

N_BATTLES = 40
N_FOLDS = 4
N_ROUNDS = 3
SEED = 11


class _RecordingFitter:
    """A theta fit that depends only on the weighted outcomes it is given."""

    def __init__(self, world: SmcWorld) -> None:
        self.world = world
        self.weights: list[np.ndarray] = []

    def __call__(
        self,
        model_design: ModelDesign,
        x_mu: np.ndarray,
        x_sd: np.ndarray,
        weight: np.ndarray,
        mp: ModelParams,
        seed: int,
        label: str,
    ) -> ThetaFit:
        self.weights.append(weight.copy())
        # Weighted mean outcome level moves the slope, so an outcome that
        # reached the fit with non-zero weight would change every round.
        level = float(np.sum(weight * model_design.k_lo) / np.sum(weight))
        slope = 0.6 + 0.1 * level
        outcome = self.world.outcome_draws(beta_force=slope)
        return ThetaFit(outcome, slope, {"max_rhat": 1.0})


def _inputs(world: SmcWorld) -> RefitInputs:
    design = world.impute_design("substantive")
    post = world.covariate_posterior(design)
    cov = covariate_draws(design, post, n_draws=50, seed=SEED)
    x_mu, x_sd = moment_match_x_diff(world.model_design, design, cov)
    return RefitInputs(
        impute_design=design,
        post=post,
        shared=None,
        model_design=world.model_design,
        x_mu=x_mu,
        x_sd=x_sd,
        design_hash=structural_hash(world.model_design),
        seed=SEED,
        mnar_delta=0.0,
        max_tries=500,
        batch=32,
    )


def _with_outcomes(design: ModelDesign, battles: np.ndarray, level: int) -> ModelDesign:
    k_lo, k_hi = design.k_lo.copy(), design.k_hi.copy()
    k_lo[battles], k_hi[battles] = level, level
    return replace(design, k_lo=k_lo, k_hi=k_hi)


def _reimputer(world: SmcWorld, inputs: RefitInputs | None = None) -> tuple[Any, _RecordingFitter]:
    fitter = _RecordingFitter(world)
    reimputer = FoldReimputer(
        inputs or _inputs(world), world.model_design, load_model_params({}), N_ROUNDS, fitter
    )
    return reimputer, fitter


def _folds(world: SmcWorld) -> np.ndarray:
    return assign_folds(world.model_design.n_battles, N_FOLDS, 5)


@pytest.fixture(scope="module")
def world() -> SmcWorld:
    return simulate_world(7, n_battles=N_BATTLES)


# --- the held-out outcome cannot reach theta_f or the fold's rounds ---


def test_held_out_outcome_cannot_change_the_fold_rounds_or_theta(world: SmcWorld) -> None:
    folds = _folds(world)
    held = np.flatnonzero(folds == 0)
    base, base_fit = _reimputer(world)
    flipped_design = _with_outcomes(world.model_design, held, 0)
    assert not np.array_equal(flipped_design.k_lo, world.model_design.k_lo)
    flipped_inputs = replace(_inputs(world), model_design=flipped_design)
    other = FoldReimputer(
        flipped_inputs, flipped_design, load_model_params({}), N_ROUNDS, _RecordingFitter(world)
    )

    a, b = base(folds, 0), other(folds, 0)

    for x_a, x_b in zip(a.x_diffs, b.x_diffs, strict=True):
        np.testing.assert_array_equal(x_a, x_b)
    assert a.stats["theta_beta_force_mean"] == b.stats["theta_beta_force_mean"]
    np.testing.assert_array_equal(base_fit.weights[0][held], 0.0)


def test_a_training_outcome_does_change_the_rounds(world: SmcWorld) -> None:
    # Sensitivity of the check above: the same edit on a training battle is felt.
    folds = _folds(world)
    train = np.flatnonzero(folds != 0)[:12]
    base, _ = _reimputer(world)
    edited_design = _with_outcomes(world.model_design, train, 4)
    edited = FoldReimputer(
        replace(_inputs(world), model_design=edited_design),
        edited_design,
        load_model_params({}),
        N_ROUNDS,
        _RecordingFitter(world),
    )
    a, b = base(folds, 0), edited(folds, 0)
    assert not np.allclose(np.concatenate(a.x_diffs), np.concatenate(b.x_diffs))


def test_held_out_battles_keep_the_plain_covariate_draw(world: SmcWorld) -> None:
    folds = _folds(world)
    held = np.flatnonzero(folds == 1)
    reimputer, _ = _reimputer(world)
    inputs = _inputs(world)
    from pipeline.imputers.conditional import draw_rounds

    plain = draw_rounds(
        inputs.impute_design,
        inputs.post,
        n_rounds=N_ROUNDS,
        seed=reimputer.seed_for(1),
        mnar_delta=0.0,
    )
    from pipeline.evaluators.target import round_x_diffs

    side_ids = [int(s) for s in inputs.impute_design.side_ids]
    plain_rounds = [
        ImputedRound(j, 0, "x", dict(zip(side_ids, plain.values[j].tolist(), strict=True)))
        for j in range(N_ROUNDS)
    ]
    expected = round_x_diffs(world.model_design, plain_rounds)
    got = reimputer(folds, 1).x_diffs
    for x_got, x_plain in zip(got, expected, strict=True):
        np.testing.assert_array_equal(x_got[held], x_plain[held])


def test_the_theta_graph_ignores_a_zero_weight_battles_outcome(world: SmcWorld) -> None:
    design = world.model_design
    weight = np.ones(design.n_battles)
    weight[:5] = 0.0
    edited = _with_outcomes(design, np.arange(5), 0)
    mu, sd = np.zeros(design.n_battles), np.ones(design.n_battles)

    def logp(d: ModelDesign) -> float:
        model = build_measurement_model(d, mu, sd, ModelPriors(), loglik_weight=weight)
        return float(model.compile_logp()(model.initial_point()))

    assert logp(design) == pytest.approx(logp(edited))


# --- seeds ---


def test_fold_seeds_are_distinct(world: SmcWorld) -> None:
    seeds = [fold_seed(SEED, f) for f in range(N_FOLDS)]
    assert len(set(seeds)) == N_FOLDS and SEED not in seeds
    assert seeds[1] - seeds[0] == FOLD_SEED_STRIDE
    reimputer, _ = _reimputer(world)
    folds = _folds(world)
    first, second = reimputer(folds, 0), reimputer(folds, 1)
    assert not np.allclose(first.x_diffs[0], second.x_diffs[0])
    # Reproducible for the same fold.
    np.testing.assert_array_equal(reimputer(folds, 0).x_diffs[0], first.x_diffs[0])


def test_fold_statistics_are_reported(world: SmcWorld) -> None:
    reimputer, _ = _reimputer(world)
    stats = reimputer(_folds(world), 2).stats
    assert stats["theta_beta_force_mean"] > 0
    assert 0.0 <= stats["cap_hit_rate"] <= 1.0
    assert stats["theta_fit_seconds"] >= 0 and stats["n_training_battles"] > 0


# --- cross-validation wiring ---


def _stub_fits(monkeypatch: pytest.MonkeyPatch) -> list[list[np.ndarray]]:
    seen: list[list[np.ndarray]] = []

    def fake_fit_pooled(design: Any, x_diffs: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(list(x_diffs))
        raise RuntimeError("stub: stop before sampling")

    def fake_fit_joint(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("stub joint")

    monkeypatch.setattr(cv_module, "fit_pooled", fake_fit_pooled)
    monkeypatch.setattr(cv_module, "fit_joint", fake_fit_joint)
    return seen


def _cv_params(tmp_path: Path) -> EvaluateParams:
    return EvaluateParams.from_mapping(
        {
            "held_out_folds": N_FOLDS,
            "cv_rounds": N_ROUNDS,
            "output_root": str(tmp_path),
            "report_path": str(tmp_path / "r.json"),
        }
    )


def _measured(world: SmcWorld) -> tuple[np.ndarray, np.ndarray]:
    n = world.model_design.n_sides
    return np.full(n, np.nan), np.ones(n)


def test_covariate_mode_trains_every_fold_on_the_shared_rounds(
    world: SmcWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _stub_fits(monkeypatch)
    shared = [np.full(world.model_design.n_battles, float(i)) for i in range(5)]
    result = run_cross_validation(
        world.model_design,
        shared,
        load_model_params({}),
        _cv_params(tmp_path),
        _measured(world),
    )
    assert len(seen) == N_FOLDS
    for fold_x in seen:
        assert len(fold_x) == N_ROUNDS
        for got, want in zip(fold_x, shared[:N_ROUNDS], strict=True):
            assert got is want
    assert result.leak_affected is False
    assert all(f.reimpute is None for f in result.folds)


def test_each_fold_trains_on_its_own_rounds_and_is_not_leak_affected(
    world: SmcWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _stub_fits(monkeypatch)
    shared = [np.zeros(world.model_design.n_battles)] * 5
    reimputer, _ = _reimputer(world)
    rounds = [ImputedRound(0, 1, "neutral", {1: 9.0}, outcome_conditioning="substantive")]
    leak = check_cv_leak(rounds, allow=False, reimputing=True)
    result = run_cross_validation(
        world.model_design,
        shared,
        load_model_params({}),
        _cv_params(tmp_path),
        _measured(world),
        leak_affected=leak,
        reimputer=reimputer,
    )
    assert leak is False and result.leak_affected is False
    assert len(seen) == N_FOLDS
    assert all(not np.allclose(x, 0.0) for fold_x in seen for x in fold_x)
    assert not np.allclose(seen[0][0], seen[1][0])
    assert all(
        f.reimpute is not None and "theta_beta_force_mean" in f.reimpute for f in result.folds
    )


def test_the_leak_guard_still_refuses_shared_substantive_rounds() -> None:
    rounds = [ImputedRound(0, 1, "neutral", {1: 9.0}, outcome_conditioning="substantive")]
    with pytest.raises(ValueError, match="allow_cv_leak_substantive"):
        check_cv_leak(rounds, allow=False)
    assert check_cv_leak(rounds, allow=True) is True


def test_a_theta_fit_that_does_not_converge_fails_its_fold_loudly(
    world: SmcWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _stub_fits(monkeypatch)

    def failing(*args: Any, **kwargs: Any) -> ThetaFit:
        raise ReimputationError("cv_fold_0_theta: the outcome-model fit did not converge")

    reimputer = FoldReimputer(
        _inputs(world), world.model_design, load_model_params({}), N_ROUNDS, failing
    )
    result = run_cross_validation(
        world.model_design,
        [np.zeros(world.model_design.n_battles)] * 5,
        load_model_params({}),
        _cv_params(tmp_path),
        _measured(world),
        reimputer=reimputer,
    )
    assert seen == []  # never fell back to fitting on the shared rounds
    assert all(not f.converged for f in result.folds)
    assert all(f.error and "did not converge" in f.error for f in result.folds)


# --- persisted inputs ---


def _substantive_round(name: str | None, sha: str | None) -> ImputedRound:
    return ImputedRound(
        0,
        1,
        "neutral",
        {1: 9.0},
        outcome_conditioning="substantive",
        refit_file=name,
        refit_sha256=sha,
    )


def test_covariate_rounds_need_no_reimputer(world: SmcWorld) -> None:
    rounds = [ImputedRound(0, 1, "neutral", {1: 9.0})]
    assert load_fold_reimputer(rounds, world.model_design, load_model_params({}), 3) is None


def test_missing_refit_inputs_raise_clearly(world: SmcWorld, tmp_path: Path) -> None:
    mp = load_model_params({})
    with pytest.raises(ValueError, match="re-run impute|Re-run impute"):
        load_fold_reimputer(
            [_substantive_round(None, None)], world.model_design, mp, 3, root=tmp_path
        )
    with pytest.raises(FileNotFoundError, match=REFIT_INPUTS_NAME):
        load_fold_reimputer(
            [_substantive_round(REFIT_INPUTS_NAME, "ab" * 32)],
            world.model_design,
            mp,
            3,
            root=tmp_path,
        )
    with pytest.raises(ValueError, match="disagree"):
        load_fold_reimputer(
            [_substantive_round("a.pkl", "1"), _substantive_round("b.pkl", "2")],
            world.model_design,
            mp,
            3,
            root=tmp_path,
        )


def test_a_tampered_or_stale_file_is_refused_before_it_is_read(
    world: SmcWorld, tmp_path: Path
) -> None:
    path = tmp_path / REFIT_INPUTS_NAME
    sha = save_refit_inputs(path, _inputs(world))
    assert load_refit_inputs(path, sha).seed == SEED
    with pytest.raises(ValueError, match="does not match"):
        load_refit_inputs(path, "0" * 64)


def test_a_different_design_is_refused(world: SmcWorld, tmp_path: Path) -> None:
    sha = save_refit_inputs(tmp_path / REFIT_INPUTS_NAME, _inputs(world))
    other = simulate_world(8, n_battles=N_BATTLES + 6).model_design
    with pytest.raises(ReimputationError, match="differ"):
        load_fold_reimputer(
            [_substantive_round(REFIT_INPUTS_NAME, sha)],
            other,
            load_model_params({}),
            3,
            root=tmp_path,
        )


def test_loader_builds_a_reimputer_from_what_impute_wrote(world: SmcWorld, tmp_path: Path) -> None:
    inputs = _inputs(world)
    sha = save_refit_inputs(tmp_path / "neutral" / REFIT_INPUTS_NAME, inputs)
    impute = inputs.impute_design
    rounds = RoundSet(
        values=np.full((2, impute.n_sides), 9.0), is_imputed=~impute.is_observed, draw_index=(0, 0)
    )
    write_rounds(
        tmp_path,
        scale="neutral",
        rounds=rounds,
        design=impute,
        run_id=5,
        seed=SEED,
        reconcile_run_id=2,
        config_digest="x",
        smc_design_hash=inputs.design_hash,
        smc_priors_digest="priors-digest",
        refit_file=REFIT_INPUTS_NAME,
        refit_sha256=sha,
    )
    manifest = json.loads((tmp_path / "neutral" / "round_0" / "manifest.json").read_text())
    assert manifest["refit_file"] == REFIT_INPUTS_NAME and manifest["refit_sha256"] == sha

    read = read_rounds(tmp_path, "neutral")
    assert {r.priors_digest for r in read} == {"priors-digest"}
    reimputer = load_fold_reimputer(
        read, world.model_design, load_model_params({}), 3, root=tmp_path / "neutral"
    )
    assert isinstance(reimputer, FoldReimputer)


# --- the evaluate design must not carry held-out outcomes through camp credit (M-A) ---


def _camp_world() -> SmcWorld:
    for seed in range(7, 40):
        candidate = simulate_world(seed, n_battles=80)
        if any(len(m) > 1 for m in candidate.model_design.side_members):
            return candidate
    raise AssertionError("no simulated world has a merged camp")


def _camp_designs(world: SmcWorld) -> tuple[ModelDesign, ModelDesign, ModelDesign]:
    """``(persisted, evaluate_a, evaluate_b)``: a camp member unmeasured, filled three ways."""
    members = {int(ms[0]) for ms in world.model_design.side_members if len(ms) > 1}
    sides = [replace(s, log_troops=None) if s.side_id in members else s for s in world.side_inputs]

    def filled(value: float) -> ModelDesign:
        rounds = [ImputedRound(0, 1, "neutral", {m: value for m in members})]
        return build_model_design(fill_camp_log_troops(sides, rounds), DESIGN_PARAMS)

    # Covariate-mean fill (the persisted design) versus fills from substantive rounds.
    return filled(10.0), filled(8.0), filled(12.0)


def _cv_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    world: SmcWorld,
    persisted: ModelDesign,
    evaluate_design: ModelDesign,
    *,
    through_stage: bool,
) -> Any:
    monkeypatch.setattr(cv_module, "fit_pooled", FakeFitter())
    monkeypatch.setattr(cv_module, "fit_joint", FakeJointFitter())
    inputs = replace(_inputs(world), model_design=persisted, design_hash=structural_hash(persisted))
    reimputer = FoldReimputer(
        inputs, evaluate_design, load_model_params({}), N_ROUNDS, _RecordingFitter(world)
    )
    design = cv_design(evaluate_design, reimputer) if through_stage else evaluate_design
    return run_cross_validation(
        design,
        [np.zeros(design.n_battles)] * N_ROUNDS,
        load_model_params({"pooling": {"draws_kept_per_round": 10}}),
        _cv_params(tmp_path),
        fake_measured(design),
        reimputer=reimputer,
    )


def test_shared_round_camp_fills_would_leak_but_the_stage_design_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _camp_world()
    persisted, design_a, design_b = _camp_designs(world)
    assert structural_hash(design_a) == structural_hash(design_b) == structural_hash(persisted)
    assert not np.allclose(design_a.cmd_weight, design_b.cmd_weight)  # the fill moves credit

    # Sensitivity: handed the shared-round design directly, predictions follow its fill.
    raw_a = _cv_run(monkeypatch, tmp_path, world, persisted, design_a, through_stage=False)
    raw_b = _cv_run(monkeypatch, tmp_path, world, persisted, design_b, through_stage=False)
    assert not np.allclose(raw_a.probs, raw_b.probs)

    # Through the evaluate stage's design path, the fill cannot reach any fold's predictions.
    safe_a = _cv_run(monkeypatch, tmp_path, world, persisted, design_a, through_stage=True)
    safe_b = _cv_run(monkeypatch, tmp_path, world, persisted, design_b, through_stage=True)
    np.testing.assert_array_equal(safe_a.probs, safe_b.probs)
    assert cv_design(design_a, None) is design_a  # covariate mode is unchanged


# --- held-out prior under re-imputation (M-B) ---


def test_both_heldout_priors_are_reported_under_reimputation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: SmcWorld
) -> None:
    design = world.model_design
    result = _cv_run(monkeypatch, tmp_path, world, design, design, through_stage=True)
    assert result.impute_prior is not None
    assert result.impute_prior.heldout_prior == "impute"
    assert result.impute_prior.predicted.all()
    np.testing.assert_allclose(result.impute_prior.probs.sum(axis=1), 1.0)
    assert not np.allclose(result.probs, result.impute_prior.probs)
    # The gate-facing top-level scores stay the plain-prior ones.
    assert result.metrics["binary"] != result.impute_prior.metrics["binary"]
    section = _cv_section(result)
    assert section["imputed"]["heldout_prior"] == "plain"
    assert section["imputed_impute_prior"]["heldout_prior"] == "impute"
    assert section["joint"]["heldout_prior"] == "joint_latent"


def test_covariate_mode_has_no_impute_prior_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: SmcWorld
) -> None:
    monkeypatch.setattr(cv_module, "fit_pooled", FakeFitter())
    monkeypatch.setattr(cv_module, "fit_joint", FakeJointFitter())
    design = world.model_design
    result = run_cross_validation(
        design,
        [np.zeros(design.n_battles)] * N_ROUNDS,
        load_model_params({"pooling": {"draws_kept_per_round": 10}}),
        _cv_params(tmp_path),
        fake_measured(design),
    )
    assert result.impute_prior is None
    assert "imputed_impute_prior" not in _cv_section(result)


# --- priors digest (L-C) ---


def test_priors_digest_ignores_the_sampler_and_follows_the_priors() -> None:
    base = load_model_params({})
    sampler_only = load_model_params({"sampler": {"draws": 123}})
    assert model_priors_digest(base) == model_priors_digest(sampler_only)
    other = replace(
        base, priors=replace(base.priors, skill_prior_sd=base.priors.skill_prior_sd + 1)
    )
    assert model_priors_digest(other) != model_priors_digest(base)


def test_a_priors_mismatch_with_the_rounds_is_warned_not_refused(world: SmcWorld) -> None:
    mp = load_model_params({})
    fitter = _RecordingFitter(world)
    with structlog.testing.capture_logs() as logs:
        FoldReimputer(_inputs(world), world.model_design, mp, N_ROUNDS, fitter, "other")
    assert [e["event"] for e in logs] == ["evaluate_cv_theta_priors_mismatch"]
    with structlog.testing.capture_logs() as logs:
        FoldReimputer(
            _inputs(world), world.model_design, mp, N_ROUNDS, fitter, model_priors_digest(mp)
        )
    assert logs == []


# --- per-fold scores ---


def _hand_design(k: list[int]) -> SimpleNamespace:
    levels = np.asarray(k, dtype=int)
    return SimpleNamespace(n_battles=len(k), k_lo=levels, k_hi=levels.copy())


def _one_hot(levels: list[int]) -> np.ndarray:
    return np.eye(5)[np.asarray(levels, dtype=int)]


def test_per_fold_scores_match_a_hand_computed_two_fold_case() -> None:
    # Fold 0: truths 4,0,4 predicted 4,4,0 -> 1 of 3 correct, Brier (0+1+1)/3.
    # Fold 1: truths 4,0,0 predicted exactly -> all correct, Brier 0.
    design = _hand_design([4, 0, 4, 4, 0, 0])
    folds = np.array([0, 0, 0, 1, 1, 1])
    probs = _one_hot([4, 4, 0, 4, 0, 0])
    arm = cv_module._score_arm(design, [], probs, np.full(6, np.nan), 5, folds)

    per_fold = arm.metrics["per_fold"]
    assert [f["fold"] for f in per_fold] == [0, 1]
    assert per_fold[0]["n_predicted"] == 3
    assert per_fold[0]["accuracy"] == pytest.approx(1 / 3)
    assert per_fold[0]["brier"] == pytest.approx(2 / 3)
    assert per_fold[1]["accuracy"] == pytest.approx(1.0)
    assert per_fold[1]["brier"] == pytest.approx(0.0)
    assert sum(f["n_predicted"] for f in per_fold) == arm.metrics["n_predicted"]
    assert arm.metrics["binary"]["accuracy"] == pytest.approx(4 / 6)


def test_a_failed_fold_has_no_predictions_and_none_scores() -> None:
    design = _hand_design([4, 0, 4, 4, 0, 0])
    folds = np.array([0, 0, 0, 1, 1, 1])
    probs = _one_hot([4, 4, 0, 4, 0, 0])
    probs[3:] = np.nan
    arm = cv_module._score_arm(design, [], probs, np.full(6, np.nan), 5, folds)

    failed = arm.metrics["per_fold"][1]
    assert failed == {"fold": 1, "n_predicted": 0, "accuracy": None, "brier": None}
    assert arm.metrics["per_fold"][0]["n_predicted"] == 3
    assert sum(f["n_predicted"] for f in arm.metrics["per_fold"]) == arm.metrics["n_predicted"]
    json.dumps(arm.metrics["per_fold"])
