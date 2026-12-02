# Bound-only sides in impute: design and BMR review (2026-11-29)

Status: designed, BMR **GO WITH CHANGES**, not implemented. Implement on Sonnet in a
`git worktree add` tree (touches reconcile export and impute), then BMR on the diff,
then refit from reconcile.

## Facts (re-derived 2026-11-28, read-only, reconcile run 294 / impute run 295)

- Reconcile's design (`load_reports(exclude_campaigns=True)` + `build_design(quantity="troops")`)
  reproduces run 294's counts. 93 bound-only sides in 76 battles: 87 "at least" floors,
  6 "up to" ceilings, none two-sided. All regime unlabelled, scope engaged. Report's 89
  counts sides in credited battles.
- DB flags are not inverted; design.py flips only the pm.Censored argument names
  (`censor_lower_at` <- is_upper_bound = "up to"; `censor_upper_at` <- is_lower_bound = "at least").
  An earlier 91/18 count read raw troop_reports: 43 of 136 flagged rows are loader-excluded
  (arm-level infantry/cavalry figures, three rows < 100).
- Run 294 bound likelihood is exgaussian (`agents/reconcile.yaml:279`, model.py
  `_attach_exgaussian_bounds` ~1893): "up to X": log X = eta + n + e; "at least X":
  log X = eta - e + n; e ~ Exponential with MEAN nu (PyMC ExGaussian `nu`): 0.26 "up to",
  0.07 "at least". `likelihood_family: normal`, so bound_sd = row sd.
- Impute ignores bounds: imputers/likelihood.py:385 keeps lik_has_point sides only.
- Run 295: 46.6% of floor draws below log X - g, 52.5% of ceiling draws above. Recalibrated
  by BMR: with s_r ~0.3-0.5 and nu 0.07, reconcile's own model puts ~40-45% of a floor
  side's mass below X, so the wrong-side share is not a violation rate. The signal is the
  flag-free one: 36% of floor draws below reconcile's mu_side q05 (32% of ceiling draws
  above q95), 5% expected.
- 75 of the 93 sides also carry loader-excluded arm-level point rows (possible extra floors;
  out of scope, log the count as a baseline).

## Design (as corrected by BMR)

Impute uses reconcile's exgaussian measurement model. Exact draw by data augmentation:
given the excess vector e, each bound row is a Gaussian pseudo-observation of y_s at
z + d*e (z = log X - c_r, d = +1 "at least", -1 "up to") with sd s_r. The exact conditional
of e = (e1..ek) for the k bound sides of a battle is a k-variate normal, mean D(m - z) - V*(1/nu),
covariance V + S, truncated to the positive orthant (rejection from the untruncated MVN,
k <= 2-3, logged fallback count); k = 1 is a truncnorm. Sequential conditioning is NOT exact
(it drops p(X2 | e1, X1) / p(X2 | X1)). Then draw the battle from the usual conditional
Gaussian. Unseen polity/commander effects of bound battles are integrated into the battle
Gaussian (add tau_u^2 to the shared prior covariance) before the e-step; prior-mixed u
piles floor draws at the floor. SMC (smc.py) is rejection with envelope 1 on P(outcome | y),
so putting the bound into the proposal leaves acceptance unchanged; the e-step is vectorised
per candidate (each candidate has its own f). Documented approximation: the covariate
posterior is fitted without bound rows.

## Required changes (BMR numbering)

1. Bound-row export in pipeline/reconcilers/likelihood_export.py:187-217 using
   `_row_eta_and_var` (summarise.py:713) on `design.censor_lower_at` / `censor_upper_at`
   (covers level_anchor_mask for rows >= 1800, lone-branch and ratio offsets, range_var).
   Per row: side position, log X, direction, c mean, c loadings (`regress_loadings`), s_r
   matched to bound_sd. Raise unless family is `normal`.
2. Direction mapped once in that export (`censor_lower_at` -> "up to", d = -1;
   `censor_upper_at` -> "at least", d = +1), comment citing design.py:16-17, 180-184.
3. npz keys in pipeline/reconcilers/neutral.py:338-353, :435-481: `bnd_side_pos`, `bnd_log_x`,
   `bnd_dir`, `bnd_c_mean`, `bnd_c_loadings`, `bnd_sd`, `bnd_nu_upper_draws`,
   `bnd_nu_lower_draws` (thinned, row-aligned with `draws`; nu is the MEAN), `bnd_version`.
   Validate in imputers/likelihood.py:190-257; absent keys = logged fallback.
4. imputers/likelihood.py:383-419: carry bound rows per battle in a separate structure (a
   battle with only bound/missing sides must still get its bound), out of lik_mean/precision/obs_local.
5. imputers/design.py:79-97, :290-320: bound fields on BattleBlock, kept out of the covariate
   MvNormal fit (design.py:308-319).
6. imputers/conditional.py:322-393 (`battle_posterior`, `conditional_draw`): integrate unseen
   effects, marginal of bound sides, truncated-MVN e, pseudo-obs, usual draw. `covariate_draws`
   (:477-519) must use this path so the theta fit's x_diff prior (smc_theta.py:101-122, :154)
   matches the proposals.
7. imputers/smc.py:442-523 (`marginal_proposer`): same step, vectorised over m candidates.
8. MNAR delta (conditional.py:562-576, :519; smc.py:521): exclude bound sides from the delta
   (recommended) or apply it pre-conditioning; document in agents/impute.yaml.
9. Config `bound_likelihood_in_impute: exgaussian | censored | off` (default exgaussian;
   `censored` = sensitivity variant, truncated normal on y with the same c and s);
   impute.py:238-245; relabel `sides_missing_bound_only` in `_count_missing_by_cause`
   (impute.py:257-285) as bound-conditioned.
10. Report-only diagnostics per round and direction: wrong-side share vs model-implied
    P(e < n), median e, truncated-MVN fallback count, share outside reconcile q05/q95;
    `gate_report.smc.bound_sides`; arm-row count 75/93.
11. disclosures.py:475: "bound-only totals follow reconcile's soft-bound model".

## Refit acceptance (from reconcile)

- Reconcile converges, counts reproduce (93: 87 / 6), npz `bnd_*` direction matches partitions.
- Impute loads keys with no fallback warning; bound rows used for all 93 sides.
- Primary: floor draws below reconcile q05 36% -> <= 15%; ceiling draws above q95 32% -> <= 15%.
- Wrong-side share per direction within +-5 points of the model-implied expectation.
- SMC acceptance and cap hits on bound battles no worse than run 295; Gibbs fallback only in
  mixed-tilt battles (report the battle count, not candidates).
- "at least" median_excess ~0.05-0.07 is expected: floor draws sitting near the floor are the
  model at nu 0.07, not a pile-up defect.
- Model gates unchanged; pooled beta_force and FMI within MC noise of 337; top 50 moves
  <= 0.02 war_sd (larger = defect to investigate). The excess draw shifts the RNG stream for every
  later battle, so all 337 comparisons are judged against an MC noise band (cf. run 379 vs 337:
  max |dWAR| 0.018 war_sd, beta_force 0.001). Censored-normal variant run once, top-50 delta reported.
- Arm-row baseline (75/93) from a DB query; impute reports it as null.
- This refit also carries ov-0754/0755 (Hibal 0.10 at Buzakha and Ghamra, classify-stage): exclude
  Tulayha, Uyayna and Hibal from the top-50 movement check.

## Implementation review (2026-11-29)

Built on Sonnet in worktree `../census-belli-boundimpute` (branch `wip/bound-impute`).
BMR on the diff: PASS WITH NOTES. All 10 deviations ruled correct or acceptable (exact
exponential-envelope rejection when every tilt b = -Q*mean > 0, then untruncated rejection, then
Gibbs; per-row excess; mean D(m-z) - (DCD)/nu with C = HVH' + S; z = log X - c with negated
loadings; point-row sides keep only the point likelihood; censored = 1/nu = 0, the censored-normal
likelihood). MEDIUM: Gibbs fallback counted per candidate and logged per propose call; LOWs:
impute.yaml wording, unconditional disclosure wording. Fixes sent to Sonnet.
- BMR on the diff; historiography-reviewer on whether the 93 sides' "at least" figures are
  round floors or partial counts (nu 0.07 makes a floor act almost like a point report).

## Unit tests required

1. Export direction ("at least" -> d +1, "up to" -> d -1).
2. Export offsets: `bnd_c_mean` = `_row_eta_and_var` eta - mu_side at posterior mean, incl.
   a >= 1800 unlabelled row with g and a_era zero.
3. nu as a mean: synthetic nu 0.5, vague prior, tiny s -> mean e ~ 0.5, not ~2.
4. One-sided exactness vs numerically integrated N(m, v) x ExGaussian (KS, both directions).
5. Direction pin: prior far on the wrong side; "at least" draws mostly above z - nu, "up to" below z + nu.
6. Two bound sides: matches brute-force importance sampling; fails for naive sequential.
7. Unseen effect integrated: unseen commander, large tau_c, draws not piled at the floor.
8. `marginal_proposer` with bound rows equals `conditional_draw` when acceptance = 1.
9. Old npz without `bnd_*`: warning and bit-identical draws (same seed).
10. MNAR delta does not shift a bound side (or per the decision in change 8).
11. `covariate_draws` includes the bound: x_diff mean for a floor battle moves floor-ward.
