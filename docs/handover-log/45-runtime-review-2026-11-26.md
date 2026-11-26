# §45 Runtime review, 2026-11-26

Read-only review of every stage for wall-time cost, run while refit 12 was in
resolve. Five Sonnet reviewers (reconcile, model, evaluate, impute, data
stages), findings checked by the lead against the installed PyMC source and one
synthetic timing. Nothing was changed. Estimates marked "est." come from code
reading or synthetic benchmarks, not the real corpus; time one real model round
before relying on them.

## 1. The `cores` setting does nothing (corrects handover A1)

Every sampler goes through `pm.sample(nuts_sampler="nutpie")`
(`pipeline/reconcilers/model.py:2010`; the model stage reaches it via
`pipeline/modelers/fitting.py:73`, impute and evaluate likewise). In PyMC 5.28.5
the nutpie branch (`pymc/sampling/mcmc.py:371-385`) does not forward `cores` to
`nutpie.sample`, and nutpie defaults to `cores = min(chains, cpu_count)`. The 4
chains already run in parallel on 4 threads.

Measured (synthetic, 2,850 generals x 1,500 battles, 4 chains): cores=1 20.9 s
then 15.5 s, cores=4 15.7 s then 15.5 s. The earlier "1.65x" bench was numba
warm-up on the first run.

So the uncommitted `cores: 4` edits in `config/model_default.yaml`,
`agents/reconcile.yaml` and `agents/impute.yaml` are no-ops with misleading
comments: revert them or reword them. To control nutpie threads, pass
`nuts_sampler_kwargs={"cores": N}`.

The real cause of the long runs: every stage runs its fits one after another,
each on 4 of the machine's 28 logical cores.

## 2. Where the time goes (refits 10-11, `stage_complete` durations)

| Stage | Duration | Structure |
|---|---|---|
| evaluate | 15,355-16,750 s (4.3-4.7 h) | about 96 sequential fits: CV 5 folds x (1 theta + 3 rounds + 1 joint) = 25; sensitivity about 71 (baseline 5, noise floor 5, 11 refit variants x 5, observed_only 1, imputed subset 5). Post-hoc variants, PPC, figures under 30 s total |
| reconcile | 12,735-12,987 s (3.5-3.6 h) | 3 independent fits in sequence: published 5,521 s, neutral 5,552 s, casualties ~1,905 s |
| model | 11,324-13,954 s (3.1-3.9 h) | 40 independent rounds in sequence, 223-382 s each, plus one joint fit ~280 s |
| impute | 2,489-2,629 s (~43 min, pre-SMC) | SMC-FCS (commit bac137f): 2 NUTS fits (covariate model, outcome model) plus 40 NumPy rounds; est. similar to before |
| resolve | 955-1,769 s | about 10 min is Wikidata SPARQL prefetch, re-fetched every run |
| extract | 404-505 s | |
| classify | 33-118 s | |
| report | 8.6 s | |

Quality gates and the orchestrator add no measurable time.

## 3. Bit-identical changes (no BMR needed), ranked

Seeds in every stage derive from fold, variant or round index, not run order
(`cv.py:219`, `fit.py:123`, `sensitivity.py:148`, `stages/model.py` seed
`random_seed + rnd.index`), so the units can run in parallel without changing
draws.

1. **Process pool in evaluate** (`cv.py:461`, `sensitivity.py:729`). Units:
   each CV fold (theta fit + rounds + predict), each joint fold, baseline,
   noise floor, each variant; observed_only companion after observed_only.
   5-6 spawn workers (6 x 4 threads = 24). Enabler: `SensitivityInputs` holds
   lambdas over `conn` (`stages/evaluate.py:304-306`), which do not pickle;
   resolve those loaders in the main process first, and check `FoldReimputer`
   pickles (or load `refit_inputs.pkl` per worker). Est. saving 3-3.5 h
   (critical path is the longest variant, ~1,200 s).
2. **Process pool over model rounds** (`stages/model.py` `_fit_rounds`). Main
   process keeps the DB (`_begin`, `complete_run`, writes); workers get design,
   `x_diff`, params and seed, and return only `RoundReduction` and the small
   summary dicts, not the idata. Keep the run_id-to-round mapping deterministic.
   The joint comparator fit can overlap the pool. Est. 1.5-2 GB per worker.
   Est. saving about 2.5 h.
3. **Run the 3 reconcile fits concurrently** (`stages/reconcile.py:768-786`).
   Fit and summarise are pure; serialise DB writes in the parent in the
   original order. The neutral fit needs only the published fit's design and
   priors, not its DB write. Est. saving about 2 h.
4. **Compile once, swap data.** Each `pm.sample` call recompiles with
   `nutpie.compile_pymc_model` (synthetic compile 18 s, real est. 20-40 s). The
   model stage already holds per-round data in `pm.Data`, so call
   `nutpie.compile_pymc_model` once per design and `compiled.with_data(x_diff=...)`
   per round or fold (0.2 ms in the bench, sampled correctly); the retry only
   changes target_accept and seed. Fold theta fits differ only in
   `loglik_weight`; make it `pm.Data` to share one compile. This means calling
   `nutpie.sample` directly and building the idata in `reconcilers/model.py:sample`.
   Est. 15-25 min serial; one compile per worker under the pools.
5. **`save_warmup=False`.** `pm.sample` keeps `warmup_posterior` (about +50%
   idata memory); nothing reads it. Saves seconds per fit and RAM, which makes
   the pools safer.
6. **Duplicate diagnostics.** `modelers/pool.py:182-213` (`round_convergence`)
   computes rhat and bulk ESS on `skill_centred` and `z_skill` in the gated pass
   and again in the reference pass (measured 20 s per pass on one
   4 x 3000 x 2850 array); reuse the gated results, about 40 s per round, about
   25 min per model stage. Reconcile runs quantile MCSE 3 times in
   `_side_quantile_mcse` and twice more in `widening_margins`
   (`reconcilers/summarise.py:1394-1396`, `:336-338`); reuse the lo/hi results.
   Reconcile `az.rhat`/`az.ess` cover every variable including large
   Deterministics (`summarise.py:1197-1199`); restrict to what the gates read.
7. **Cache Wikidata SPARQL on disk** (`resolvers/candidates.py:1031-1100`,
   `stages/resolve.py:934-960`), keyed on query template + name, like
   `wikilink_qids.json`; also the by-qid and kind fetches. Add a refresh flag and
   TTL. Names with candidates were identical across refits (2,661 and 504), so
   output is unchanged while Wikidata is. Saves 10-25 min and avoids the
   502/429 backoff seen in refit 12b.
8. **Small items.** Thin to 500 draws before `extract_draws`
   (`modelers/model.py:481-527`); skip WAR reductions in CV fits
   (`evaluators/fit.py:128,141`; CV reads only `rnd.draws`); cache the
   neutral loader per g_unlabelled variant; executemany in reconcile
   `store.py:369-371, 536-537, 569-571`; batch the LLM cache lookup with
   `input_hash = ANY(:hashes)` (`llm/service.py:190-196`). Minutes in total.

Est. total effect of 1-7: a refit from about 12.5 h to about 5 h, same draws.

## 4. Changes that alter draws (need BMR)

- Model draws 3000 -> 2000 (only 500 kept per round, `min_ess_bulk` 800): about
  22% of model sampling.
- Evaluate tune 1500 -> 1000 and/or eval draws 1500 -> 1000: ESS 715-760
  against a floor of 400; a miss triggers a full retry (`fitting.py:64`).
- Reconcile tune 4000 / draws 8000 / target_accept 0.99, and low-rank
  adaptation: set for ESS reasons (§38-§40); only with BMR and ESS-vs-draws data.
- Reuse model rounds as the sensitivity baseline: needs a new per-round
  artefact and breaks the paired seeds (3000 vs 1500 draws). Low priority.

## 5. Other findings

- **Extract batch never answered.** `extract_20261030T044059Z.jsonl` (45,250
  passage requests) has been reused, unanswered, since 2026-10-30; cache keys
  are stable (`llm/base.py:189-217`, metadata excluded), `cache_hits` 0 in 11a
  and 12a. Each refit re-walks it (5-8 min) and extract skips its gates on the
  awaiting-LLM path. User decision: answer it once with `/process-llm-batch`, or
  turn the passage LLM pass off. Both change extract output.
- **GPU:** no use. nutpie's numba backend is CPU-only, JAX has no CUDA on
  native Windows (WSL only), and the models are small enough that CPU
  parallelism is the lever.
- **g++ missing:** irrelevant to sampling (numba). It only touches
  `pm.sample_prior_predictive` in reconcile's prior check (`prior_check.py:106`,
  3 calls, 500 draws), probably minutes; time it before acting.
- **Interpreter:** PyMC runs from the Python 3.14 user site-packages, not a
  project venv. Pool workers must start the same interpreter.
- No `sample_posterior_predictive`, `compute_log_likelihood`,
  `pytensor.function` or `.eval()` on large traces anywhere; WAR, PPC and
  scoring are vectorised; model-stage DB writes already use executemany.

## 6. Suggested order

1. After refit 12: items 1-5 as one design (spawn-safe worker pool, DB in the
   parent, compile-once sampler seam). Sonnet builds (touches reconcile and
   model code), BMR gate; check draws are bit-identical against a cores-1
   serial run on a scratch DB.
2. Before that, time one real model round for compile share and per-worker RAM.
3. Then items 6-7, then section 4 with BMR.
