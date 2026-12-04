# Handover (index)

The state of the project and where everything else lives. `CLAUDE.md` is the
design; this is the state. **Read this file only**, then open the one section
file the task needs (map below). Do not read every file.

Keep it short. Update §1, §7 and §10 here when the state changes. Put a
decision or footgun in the matching section file, and only if a future session
would otherwise get it wrong. Session narratives go in
`docs/handover-log/` (one file per section; index `docs/handover-log/README.md`).
Code comments cite "handover §9.3" (a file in `docs/handover/`) and
"handover-log §16" (a file in `docs/handover-log/`).

Last updated: 2026-12-03 (see §000 "2026-12-03").

## 000. 2026-10-29/30: corpus3 seed, overrides ov-0101..0104, crawl

- **2026-12-04 evening (resume here). Refit 17 DONE, model 557 is the new draft, BMR PASS WITH DISCLOSURES; disclosures, README and report updated, UNCOMMITTED.** Runs: reconcile 514 (reports_honoured 1/20, Ajnadayn side 137, accepted), impute 515, joint 556, pooled 557 (40 rounds, rhat 1.0067, ESS 1113, 0 div, beta_force 0.732); classify no deferrals; warnings distributional_check and top_generals_cross_component 23/50 as before; report re-run after the disclosure edit (log `_d_`). lambda_lower[derived_partial] 0.568 -> 0.367 (contraction 0.197), bound_derived_partial 11, bound_stated 14, closed points 47; extract tally identical to refit 16. missing_data_log side-level duplicates 0 (13 literal groups, all per-mention commander rows). Band 557 vs 469: 50/50, median 0.0198, max 0.130 (Davout), rank move 3; vs 513: median 0.0133, max 0.087, rank move 4 (Bulow, ranks 45-49); BMR: noise, no overridden battle is theirs. Disclosures: Fourteen/eleven floors sentence, 47 closed-list points, Ruspina about 20,600, force 0.73 with no move above three places or 0.13 sd, Jerusalem 1948 and Alexandria 30 BC sentences. README to run 557 (held-out 68%, Souham replaces Totila at 20; "noise floor keeps 19 of top 20" not re-checked). Unit 3,408 pass, ruff clean. Backup `..._20261204_post_refit17`. Low notes: Alexandria Antony interval low 16,236 under the soft 28,000 floor; Lake George France 1,542 just above ov-0765. **Next:** user commits; then release work (README status/limitations, handover §1/§7/§10 stale, CI, gold sets) or the 45,250-passage prose LLM pass.
- **2026-12-04 later. Overrides ov-0771..0775 added (lee approved 2026-12-04), refit 17 run.** Web-checked historiography (Sonnet, WebSearch/WebFetch, mostly Wikipedia and Parks Canada, no scholarly counts): Jerusalem 1948 Transjordan 3,500-5,000 (Egyptians at Ramat Rachel out of scope, 6,000 uncited), Alexandria 30 BC Antony floor 28,000 (6,000 Egyptians unsupported; Plutarch/Dio not read), Beausejour France 400-500 and Britain 2,270-2,670, Ligonier France 440-590; Lake George France already ov-0765. User chose ranges for the garrisons, which takes them out of the derived_partial pool. Backup `..._20261204_pre_refit17`. Scripts c3run.py, q.py, band.py copied to session scratchpad `272179183735/scratchpad/`. Leg a log `data/corpus3/logs/corpus3_refit17_a_20261204.log`.
- **2026-12-04. Refit 16 RAN (from extract on ceda1ee); BMR PASS WITH DISCLOSURES; not yet published (disclosures + README not updated).** Worktrees armrepeat/floorov and their wip/* branches removed; dangling model_runs 4, 101, 163, 425 deleted (user approved, after backup). Unit suite 3,408 pass (full). Backups `..._20261203_pre_refit16`, `..._20261204_post_classify16`, `..._20261204_post_refit16`. Runner copied to session scratchpad `420991255210/scratchpad/c3run.py` (same as 2026-11-15 description); band script `band.py` there.
  - Logs `data/corpus3/logs/corpus3_refit16_{a,b,c,d}_2026120{3,4}.log`. Reconcile 470 halted on reports_honoured 1/20 (Ajnadayn Byzantine side 137 again; user accepted again 2026-12-04) and leg continued. Classify deferred 20 missingness requests (answered Sonnet, all mar, imported); re-run clean (all_commanders_classified 545 warning, same as refits 14/15). Impute 471, joint 512, pooled model 513 (40 rounds, rhat 1.0082, ESS 1111, 0 div), evaluate and report pass; distributional_check and top_generals_cross_component (23/50) warnings as in refit 15.
  - Extract tally: closed 49, ranges 11, partial floors 27, arm_repeat_floors 8, qualified_repeat_sums 3, cross_partition_sums 8. New summed floors: Alexandria 30 BC Antony 34,000 (28,000 legionaries + 6,000 Egyptian), Fort Beausejour France 462 / Britain 2,270, Fort Ligonier France 590, Jerusalem Transjordan 8,500, Lake George France 1,420. No changed floor above a point report (Gefrees floors pre-existing, superseded by modern rows). Overrides land in range: Ruspina Pompeians 20,613, Wandiwash British 4,899, French 5,220; Upper Baetis Carthage 33,782 (floor 24,000).
  - **lambda_lower[derived_partial] 0.407 -> 0.568 (contraction 0.20 -> 0.146)**, stated 0.130. BMR: driven by the new small fort-garrison floors far below the size prior; every lone floor rises 10-40% (Mount Hermon Syria 661 -> 921). bound_derived_partial 14 -> 15 (4 out to overrides, 4 new forts/Alexandria, Upper Baetis override floor classed derived_partial).
  - missing_data_log: 0 duplicate side-level rows after impute; the literal (side_id, field_name) query returns 17 groups, all per-mention commander rows (one pass, distinct notes) or NULL-side battle-level rows: not accumulation.
  - **Impute-inclusive band** (variant DB, reconcile 426, impute 513 seed 20261203 / model 555 vs 469): overlap 50/50, median |dWAR| 0.0174 war_sd, max 0.101, max rank move 3, beta_force 0.7290 vs 0.7401. **513 vs 469: 50/50, median 0.0169, max 0.077, 25 up/25 down, rank move 3, beta_force 0.7583** (inside the band; beta_force +0.029 judged a real but harmless data effect by BMR).
  - Historiography (Sonnet, no web check, unverified): sums right for Beausejour, Ligonier, Lake George; leans wrong for Jerusalem (Egyptians not at Jerusalem; Arab Legion about 4-5k) and Alexandria 30 BC (28,000 nominal); fort garrisons are near-complete counts, estimates 40-75% above floor.
  - BMR disclosure sentences (to add to `STATIC_DISCLOSURES`; Ruspina range sentence already in ceda1ee): derived-floor excess is a prior choice (contraction 0.15), contingent sums are floors, closed lists are points (N from 470), Ruspina about 20,600 in 10,500-42,500, Ajnadayn interval covers neither report, force coefficient 0.76 (0.73 previously) with top 50 unchanged and no move above three places.
  - **User decision (2026-12-04): do not publish 513; overrides first, then refit 17.** Next: web-checked historiography pass (Sonnet, WebSearch/WebFetch) on Jerusalem 1948 Transjordan and Alexandria 30 BC Antony, plus the fort garrisons (Beausejour x2, Ligonier) and Lake George; draft overrides ov-0771+ for user sign-off; add them; refit 17 from extract (backup first). Garrison-floor inflation (lambda_lower derived_partial 0.568) is not yet decided: overrides as points for the forts would remove them from the derived_partial pool. Then BMR, band.py vs 469 and 513, disclosures (BMR sentences above, update numbers), README.
- **2026-12-03. Refit 16 prep finished, committed ceda1ee; corpus3 DB read only, integration suites run on scratch `general_war`.** Since the 2026-12-02 bullet below:
  - **Overrides** ov-0767..0770 are added (Ruspina, Wandiwash x2, Upper Baetis; reviewed lee 2026-12-03). `disclosures.py` now has separate Yellow Bayou and Ruspina entries (Ruspina is a 10,500-42,500 range); `tests/unit/test_reporters_coverage.py` was updated to match.
  - **Ajnadayn:** `textnorm._DASH_RANGE_RE` now takes an approximation marker on the high end, so "10,000 – c. 20,000" is one range. It also changes First Newtonia ("c. 4,000 to c. 4,500") to one range when extract re-runs.
  - **missing_data_log accumulated one row per full run** (6,874 rows, 571 duplicate groups, up to 11 copies). Extract deleted only `was_imputed = FALSE` rows; impute's side-wide UPDATE marked every copy imputed; classify classifies only new rows. As a result, `_LOAD_MNAR` (any mnar row) flagged 7 sides MNAR whose current class is mar: Ager Falernus, Capua (Hannibal), Bagradas, Lycus, Corfinium, Miletus, Tapae III (Trajan). **No published number changed**: `mnar_delta` is 0.0 (BMR), so refit 15 needs no re-run and no disclosure. Fixes:
    - extract clears all of a battle's log rows;
    - `_LOAD_MNAR` takes the latest row per side, and logs a warning on duplicates or an unclassified latest row;
    - impute appends its `imputed_scale=` note (it used to prepend it, which broke reconcile's `notes LIKE 'reconcile: %'` matching), with `CAST(:note AS TEXT)` (Postgres IndeterminateDatatype otherwise);
    - reconcile's own clear drops its `was_imputed` filter;
    - `_COUNT_FOREIGN_MISSING` is removed.
    BMR: PASS WITH CHANGES, all applied. Do not count missing or imputed rows from the corpus3 DB until refit 16 re-runs from extract; the next full run should give 0 rows for `SELECT side_id, field_name, COUNT(*) FROM missing_data_log GROUP BY 1,2 HAVING COUNT(*) > 1` (check it). Re-run extract, classify and impute before any MNAR sensitivity grid.
  - **Dangling runs:** `model_runs` 4, 101, 163 and 425 have `completed_at` NULL and nothing references them. They are harmless; delete them only on user say-so.
  - **Pre-existing test fix:** `test_impute.py` `missing_by_cause` lacked the `bound_conditioned` key added in refit 15.
  - **Verified:** unit suite 3,401 pass before the missing-log fix, and the targeted unit run after it (2,096) passes. Integration on `general_war`: extract 27, extract_split 6, reconcile 34, classify and resolve 108 pass; impute 19 pass (18 plus the stale-key test, re-run after the fix). Ruff errors are only in the archived `docs/handover-log/37-scripts/`.
  - **Next:** user commits; remove worktrees `../census-belli-armrepeat` and `../census-belli-floorov` (ask); impute-inclusive top-50 band; refit 16 from extract (backup first, recreate c3run.py from the 2026-11-15 description), with the acceptance additions in `44-drafts/derived_sum_design.md` "Refit 16 prep" plus the duplicate-row check above.
- **2026-12-02 evening. Refit 16 prep: code built and ported to main, UNCOMMITTED; nothing run on a DB.** On main: qualifier rule in `pipeline/extractors/derived_sum.py` (distinct ethnic/contingent qualifiers sum; plain beside qualified keeps max; fully qualified lists sum across arms and contingents) and `troop_strength` `{floor: N}` (overrides.py, override_apply.py, load.py class it `derived_partial`, records.py `override_floor` count), tests, I001 fix. BMR: rule FAIL then fixed as proposed (not re-reviewed), floor PASS WITH NOTES (fixed). Main: unit 3394 pass, ruff and mypy clean. Design, values, BMR findings and acceptance additions: `44-drafts/derived_sum_design.md` section "Refit 16 prep". **Awaiting user:** sign-off on ov-0767..0770 (draft in session scratchpad `055e6702-.../scratchpad/refit16_overrides_draft.yaml`, summarised in that design section) and the Ruspina disclosure rewrite; then add them and fix `disclosures.py:88-90`. Worktrees `../census-belli-armrepeat` (wip/armrepeat) and `../census-belli-floorov` (wip/floorov) hold the same diffs; remove after commit. **Next:** commit (user), then the queued items (Ajnadayn Rashidun range misparse, duplicate Lycus missing_data_log rows, dangling impute run 425, impute-inclusive top-50 band = two impute seeds on one reconcile run), then refit 16 from extract (backup first; recreate c3run.py from the 2026-11-15 description in §000). Progress view: top 20 stable since run 337; refit 16 can be the release candidate unless the user runs the 45,250-passage prose LLM pass; non-refit release work: README project status and limitations (still October), handover §1/§7/§10 stale, CI unchecked, gold sets unreviewed. Footgun: harness `isolation: "worktree"` refuses on this machine (c: vs C: path case); create sibling worktrees with `git worktree add` instead.

- **2026-12-02 (resume here). Derived-sum design built, reviewed, ported to main (uncommitted); refit 15 running.** Built on Sonnet in worktrees (extractor, bound kind); all worktrees and wip/* branches removed 2026-12-02 (user approved). Main: unit 3308 pass, ruff/mypy clean. New: `pipeline/extractors/derived_sum.py` (closed list -> point or LB/UB pair, else floor; unsafe skip, bare "reserve", ceiling component -> floor; lone contingent promoted, lone arm left to reconcile's lone_branch; extract log event `extract_derived_sum_summary`), range-low fix (textnorm `_share_range_scale`), override kind `troop_report_drop` (matches any non-derived row, re-adds the troop gap when no estimate remains), Tapae R1 (plausibility), `lambda_lower` per bound kind (stated / derived_partial, `bound_excess_by_kind: true`), npz `bnd_version` 2 (impute reads v1 and v2), per-kind diagnostics. **ov-0761..0766 in config/overrides.yaml (lee, 2026-11-29).** BMR on the diff: PASS WITH NOTES, H1/H2/M1/M2 fixed (section "BMR code review (2026-12-02)" in `44-drafts/derived_sum_design.md`, with acceptance additions). Backup `..._20261202_pre_refit15.dump`. Refit 15 leg 1 (extract,resolve,reconcile,classify, --continue-past-deferred) log `data/corpus3/logs/corpus3_refit15a_20261202.log`; then check extract acceptance and deferred resolve/classify requests before impute..report. c3run.py copied to this session's scratchpad `47d2d565-.../scratchpad/c3run.py`. **Leg 1 ran (reconcile 424; classify's 6 deferred answered and imported; backup `..._20261202_post_classify15.dump`) but refit 15 is VOID: extractor regression.** The `parenthetical_alternative` exclusion dropped 13 sides' only (bracketed) figure (Arar, Insubria, Sarmizegetusa, Boxtel, Mount Hermon x3, Tapae, ...), Genoa repeated label emits nothing, trailing "(unengaged)/(reserves)" not read, Giarabub unit counts summed as men, Poljana "soldiers and civilians" excluded (diagnosis scripts `scratchpad/refit15/`). Otherwise passing: bound-only 93 -> 22, lambda_lower stated 0.154 (contraction 0.55), derived_partial 0.335 (0.24), no ceilings, reconcile rhat 1.0011 ESS 4904. User chose stop/fix/rerun: leg 2 killed during impute (partial impute run row may exist); fixes on Sonnet in worktree `../census-belli-extractfix` (wip/extract-fix, baseline staged), then BMR on that diff, port, unit suite, rerun refit 15 from extract. **Done: fixes ported (BMR round 1 FAIL -> fixed: same-line rule A, Kufra 426/430; worktree removed), main unit 3340 pass. Rerun leg 1 log `corpus3_refit15r_a_20261202`: extract 97/97 overrides, tally closed 49 / ranges 11 / floors 23 / arm_repeat_floors 11; reconcile run 426 HALTED on blocking gate reports_honoured: Ajnadayn 634 Byzantine (10,000 + "c. 20,000", unchanged rows) interval sits between its two reports because infobox noise sd fell 22% (ancient 0.395 -> 0.308) after the restored bracketed rows; not MC noise. User accepted as a known marginal violation (2026-12-02) and continued.** No posterior is stored for reconcile, so row intervals cannot be measured after the fact (option: log per-row quantiles). lambda_lower derived_partial 0.407, contraction 0.20 (at the prior-dominated bar: disclose); stated 0.146. Ajnadayn Rashidun "10,000 – c. 20,000" parses as other 10,000 + total 20,000 (pre-existing range misparse, separate fix). Classify (log `refit15r_b`) clean, nothing deferred; backup `..._20261202_post_classify15r.dump`. **Leg 2 done (log `corpus3_refit15r_c_20261202.log`): impute 427, model 469 (40 rounds, rhat 1.0067, min ESS 1152, 0 div), evaluate 5/5, report 511 headline; backup `..._20261202_post_refit15.dump`.** Dangling impute run 425 (killed, completed_at NULL). Acceptance (scratchpad refit15/g1..g6): bound diag pooled 6.30% outside, wrong-side +2.96 pt PASS; per kind stated +7.98 pt (13 sides, about one side), derived_partial -1.69; Kufra 426/430, Croix, gaps, Hannibal (rank 5, 6.312 vs 6.051) PASS; beta_force 0.7290 (379 0.7707, 423 0.7364), FMI 0.395; top-50 50/50 overlap, max move 4 ranks, median drift 0.033 war_sd (36/50 up) fails the §6 band literally; closed_points 49 vs 45; distributional_check fails as in every impute run since refit 12. **BMR (Opus, 2026-12-02): PASS WITH DISCLOSURES, conditional on the censored variant** (no top-10 general moving more than its war_sd). Drift is input-driven (lower infobox noise sd lowers winners' relative force, beta_force -0.007 shifts credit to skill); the §6 band was model-only, needs an impute-inclusive band (two impute seeds on one reconcile run). Disclosure sentences are in the design doc's "Refit 15 acceptance" section. **Historiography: arm_repeat_floor rule undercounts distinct contingents** (Ruspina Pompeians 9,600 vs 11,200; Wandiwash British 2,150 vs 4,330; Wandiwash French 3,300 vs about 6,850; Upper Baetis Carthage 15,000 vs about 24,000); right where repeats are phases or alternatives (Shepherdstown, Badr, Alexandria, Lutetia); unsure on Krasny Bor, Nicopolis 48 BC, Vila Velha. User chose (2026-12-02) to publish 469 and queue overrides plus a rule fix (contingent qualifiers sum, dates/ranges/"modern" stay alternatives) for refit 16. Croix d'Orade's "reserves" cavalry is inside its stated total, so the no-row outcome is harmless. **Censored variant done, BMR condition met: model 469 cleared to publish.** Variant impute 470 / model 512: top-50 overlap 50/50, median |dWAR| 0.0166 war_sd (27 up, 23 down), no top-10 general moves more than 0.06 of its war_sd (largest Hannibal -0.117 WAR, -0.058 sd), Davout the only top-50 mover above 0.1 sd (-0.104); Hannibal rank 5 (423 6.051, 469 6.312, 512 6.194), Pyrrhus rank 2826 (-0.251 vs -0.254); beta_force 0.7311 vs 0.7290, FMI 0.3746. Censored bounds push imputed excess far higher (median 0.781 vs 0.100 pooled) with nearly no ranking effect, so the floor-excess prior is not driving the ranking. Comparison in scratchpad `variant/`. Variant ran on DB `general_war_corpus3_variant`, root `data/corpus3_variant`, runner scratchpad `c3run_variant.py`, log `data/corpus3_variant/logs/variant_censored_20261202.log`, `--stages impute,model --set bound_likelihood_in_impute=censored`; its npz copy of run 426 had its `database` field restamped to the variant name (the fingerprint guard), same draws. User keeps the variant DB and root until refit 16. **Published state:** BMR disclosure sentences added to `STATIC_DISCLOSURES` plus a face-value clause on `_DERIVED_SUM_RULE` (test `tests/unit/test_reporters_disclosures_refit15.py`), unit suite 3345 pass, report re-run on 469 (log `corpus3_refit15r_d`), README findings moved to run 469. **Next (refit 16):** arm_repeat rule fix (contingent qualifiers sum; dates, ranges, "modern" stay alternatives) plus the 4 proposed overrides (Ruspina Pompeians low 11,200; Wandiwash British 4,330 and French about 6,850, check the Maratha branch; Upper Baetis Carthage about 24,000), all unreviewed, figures in the design doc's "Refit 15 acceptance" section; the static Ruspina disclosure ("infantry at Ruspina") must be rechecked against them. Also queued: Ajnadayn Rashidun range misparse, duplicate Lycus missing_data_log rows, dangling impute run 425, an impute-inclusive top-50 band (two impute seeds on one reconcile run) to replace the §6 band.

- **2026-11-29 afternoon (resume here). Refit 14 RAN, NOT ACCEPTED: pooled model 423 (reconcile 380, impute 381, rounds 382-421, joint 422; log `corpus3_refit14_20261129`, 3.9 h, backup `..._20261129_pre_refit14.dump`). On main, uncommitted, unit 3203 pass, ruff/mypy clean: drawcut merged (draws 2500, eval_tune 1000, eval_draws kept 1500 per user); bound-only impute term (BMR PASS WITH NOTES, fixes applied; new `pipeline/imputers/bounds.py`, design + review in `44-drafts/bound_impute_design.md`); ov-0754/0755 (Hibal 0.10 at Buzakha/Ghamra; general_merge impossible, needs a Q-id survivor; draft `44-drafts/refit14_overrides_draft.yaml`). Worktrees `../census-belli-drawcut` and `../census-belli-boundimpute` still exist (contents ported to main).**
  - Acceptance (Sonnet, scripts in session scratchpad `731d8171-.../scratchpad/refit14/`): bound term PASS (floor draws below reconcile q05 36% -> 5.8%, ceilings above q95 32% -> 5.8%, wrong-side shares within 1.1 pt of model-implied, 93 sides conditioned, Gibbs 3 battles, no fallback warnings); gates pass, PPC category now passes; rounds min ESS 1306, rhat 1.0047, 0 div; eval min ESS 678, held-out 0.6799 (337: 0.6863), Brier 0.2022; top 20 same, top 50 overlap 50. **FAIL vs criteria: beta_force 0.7364 (337: 0.7717), FMI 0.371 (0.483), top-50 max |dWAR| 0.219 war_sd (target 0.02).** Decomposition (`refit14/decomp/`): reconcile 380 draws bit-identical to 294; ~75% of the beta_force drop is the 73 bound battles (winner troop advantage 0.35 -> 0.14 log, outnumbered wins 21 -> 29), rest impute noise; FMI drop is lower B (p ~0.08). Ferdinand = ov-0750, Khalid = ov-0754/0755 + noise, Leo Phokas = Germanikeia.
  - **BMR: ACCEPT AFTER VARIANT, no defect** (all 94 bound rows spot-checked end to end, `bmr2/`): 295 imputed bound-only losers from prior + outcome tilt (bound-battle slope 1.354 vs corpus 1.01, circular); floors undo it. True noise band incl. re-impute ~0.019, so -0.035 is ~1.8 sd. Acceptance bands in the design doc were model-only (MEDIUM: revise). Disclosure needed: beta falls because outcome-tilted imputations are replaced by floors. Censored-normal variant required before publishing (on an isolated DB copy: report and impute read the newest run / overwrite `data/corpus3/imputed/neutral`).
  - **Historiography (`hist14/`): 73 of the 87 floors are extractor-derived "sum of N component figures" (infobox.py:572), not source floors; 72 tight, 9 mis-scoped (Marathon incl. >100k oarsmen, Gefrees campaign totals, ...), 6 conventional/ancient; ceilings: Caesarea 654 invalid, Petersburg wrong scope, Lycus cavalry-only. Derived-sum rule inconsistent (max within branch at Breda, sum at Gefrees).**
  - **User decisions (2026-11-29): do NOT publish 423; fix data, then refit 15 from extract. ov-0756..0760 approved** (draft `44-drafts/refit14b_overrides_draft.yaml`; Sonnet verifying the troop_strength applier supersedes arm rows and the derived floor before adding them). Opus designing the derived-sum rule + bound-exclusion mechanism into `44-drafts/derived_sum_design.md` (then BMR, Sonnet build, refit 15, censored variant on DB copy).
  - **ov-0756..0760 now in config/overrides.yaml** (verified: reconcile's drop_superseded_by_override drops all other troop rows on those sides). **Design done: `44-drafts/derived_sum_design.md`** (derived-sum rule: drop non-combatant/reserve/naval components, closed lists -> point/range, else floor; bound-only sides 93 -> ~26; new override kind `troop_report_drop`, ov-0761..0763 Caesarea/Germanikeia/Lycus drafted in the doc; lambda_lower split stated vs derived; range-low parse bug textnorm.py:906-907, 12 rows). User decisions: Lycus drop, both-partition sums stay floors, historiography drafting troop_strength for Chinsurah/Lake George/Alexandria/Genoa (ov-0764+, appended to `refit14b_overrides_draft.yaml`). **BMR on the design: GO WITH CHANGES** (section "BMR review (2026-11-29)" at the end of the doc: R1 Tapae dropped by drop_orphan_parenthetical_rows plausibility.py:274-286, R2 troop_report_drop must match any non-derived branch (Lycus is `cavalry`), R3 per-kind `bnd_nu_lower_draws` export shape, R4 impute v1/v2 npz + per-kind nu, R5-R7 MEDIUM; acceptance amendments). ov-0764..0766 drafted (Chinsurah EIC 1,200-1,450, Lake George French 1,420-1,500, Alexandria Roman 4,000-8,800); Genoa not drafted (no double count). **User approved ov-0761..0766 (2026-11-29), not yet in config** (ov-0761..0763 need the new kind; ov-0763 per R2). Chinsurah's Dutch rows sit on the EIC side and no Dutch side exists: separate fix, not in refit 15. Next: Sonnet build in a `git worktree add` tree, BMR on the diff, user signs ov-0761+, backup, refit 15 from extract, censored variant on DB copy.
  - Footgun: impute overwrites `data/corpus3/imputed/neutral/round_*`, so an older impute run's per-round sides can't be compared after a re-impute (295's are gone). Backups: `..._20261129_post_refit14.dump`.
- **2026-11-29 update: draw-cut A/B PASSED (run 379), bound-impute design reviewed (GO WITH CHANGES, `44-drafts/bound_impute_design.md`); see the bullets below.**
- **2026-11-28 evening (resume here). Post-refit-13 work committed (a280509). On main, uncommitted: CI fix, README to run 337, ov-0750, Chaeronea disclosure, report dedupe (unit 3176 pass, ruff/mypy clean). Draw-cut A/B running from worktree `../census-belli-drawcut` (branch `wip/drawcut`, uncommitted there, unit 3178 pass).**
  - **CI fix:** `test_a_failing_round_writes_no_estimates_and_the_pooled_row_says_so` assumed a failed run skips the joint fit; since 606cd90 the joint runs alongside the rounds, so a failed run writes a completed, unused joint row with no estimates (pooled `joint_run_id` None). Test now expects joint == 2, run rows +3; passes on the test DB.
  - **User decisions:** README to run 337 + Chaeronea caveat (both), ov-0750 approved at 0.55/0.45, draw-cut A/B approved.
  - Done on main: README (run 337 numbers and top 20 from report_run337; observed-only slope 0.89 = run 337's 0.886; 503 overrides); ov-0750 in config/overrides.yaml with the draft's contradictory note rewritten (takes effect at the next classify); STATIC_DISCLOSURES gains Chaeronea (stored est_casualties 490, side 541); report.md no longer prints coverage bullets twice (markdown.py filters `view.coverage_disclosures` out of the Disclosures list; rankings.json and the explorer keep the combined list), casualty bullet reworded "Casualties exceed the troop total on N sides" so it does not read as the multi-source "27". New test `test_coverage_sentences_are_printed_once`.
  - **Draw-cut A/B:** worktree has model draws 2500 (comment fixed), `eval_tune` key (evaluators/config.py, None inherits model tune) at 1000, eval_draws 1250, tests. Run: backup `..._20261128_pre_drawcut_ab.dump`, then model,evaluate on impute run 295 via a c3run copy (`c3run_wt.py`) pointing REPO at the worktree and GENERAL_WAR_DATA_ROOT at main's absolute `data/corpus3`; log `data/corpus3/logs/corpus3_drawcut_ab_20261128.log`. **A/B DONE, all criteria PASS (Sonnet, read-only; scripts `scratchpad/drawcut/ab.py`, `ev.py`): pooled run 379 (joint 378) vs 337:** 0 retries; min round ESS 1176 (337: 1506), max rhat 1.0067, 0 div; beta_force 0.7707 vs 0.7717, FMI 0.469 vs 0.483; top 20 order identical, top 50 overlap 50, max |dWAR| 0.018 war_sd, war_sd ratio median 0.997; eval 0 retries, min eval-fit ESS 501.6 (337: 612; write floor 400, criterion 500, thin margin); held-out acc 0.6863 both, Brier 0.203107 vs 0.203112. Model stage 2446 s (337: 2260 s, but B shared CPU with two unit suites); evaluate 36,647 s includes a 9 h 12 min machine sleep (log gap 13:26-22:39 UTC), so no speed figure. Per-run eval reports in `data/corpus3/processed/evaluation/run<id>/`. **Latest pooled run is now 379** (equivalent ranking); `data/corpus3/processed/evaluation_report.json` points at 379. Awaiting user: merge `wip/drawcut` into main (and decide whether eval_draws 1250 keeps enough ESS margin or goes to 1500 with eval_tune 1000).
  - **Bound-only flag split re-derived (Sonnet, read-only; scripts/CSVs in session scratchpad `0b2da978-.../scratchpad/boundonly/` p1-p4.py):** reconcile's own design reproduces run 294's counts. 93 bound-only sides (76 battles): 87 floors ("at least"), 6 ceilings ("up to"), none two-sided. DB flags are NOT inverted (design.py flips only the pm.Censored argument names). The earlier 91/18 came from raw troop_reports: 43 of 136 flagged rows are loader-excluded (arm-level infantry/cavalry figures, 3 rows < 100); the 9 "floor > ceiling" sides were infantry floors beside cavalry ceilings. Run 294's bound likelihood is exgaussian (mean excess 0.07 "at least", 0.26 "up to"); bounds on the neutral latent are log X - g_unlabelled (0.199). Impute ignores bounds (imputers/likelihood.py:385 keeps lik_has_point only). Run 295: floors 46.6% of draws below, ceilings 52.5% above; 36% of floor draws below reconcile's mu_side q05. 75 of the 93 sides also carry loader-excluded arm-level point rows (possible extra floors, separate design).
  - **Bound term: designed, BMR GO WITH CHANGES, not implemented. Full design, 11 required changes with file:line, refit acceptance and 11 required unit tests: `docs/handover-log/44-drafts/bound_impute_design.md` (brief the implementer from it).** Exgaussian data augmentation matching reconcile; BMR corrections: joint truncated-MVN excess draw (sequential is not exact), nu is the exponential's MEAN, integrate unseen polity/commander effects before the e-step, `covariate_draws` must include the bound, exclude bound sides from the MNAR delta. The 46.6% "below floor" is near what reconcile's own soft bound implies; the real signal is 36% below reconcile's q05. Next: implement on Sonnet in a `git worktree add` tree, BMR on the diff, refit from reconcile; historiography-reviewer on whether the 93 floors are round floors or partial counts.
  - **Hibal:** general 219 "Hibal ibn Khuwailid" (Zhu Qissa, Abraq) and 716 "Hibal" (Buzakha, Ghamra), no Q-ids, all Ridda 632 against Tulayha: very likely one man (al-Tabari has him killed at Dhu al-Qassah, so the Buzakha/Ghamra listings may follow the infobox only). Merged he has 4 battles and becomes a low headline general. Awaiting user: historiography-reviewer draft of a merge override?

- **2026-11-28 afternoon (resume here). Refit 13 committed (aaed70f). Post-refit work done on main's working tree, UNCOMMITTED, no refit run.** Built by workers in `git worktree add` trees (removed), applied to main. Integration not run (needs DB).
  - (1) **Cutpoint logging (BMR design GO WITH CHANGES, code PASS WITH NOTES, fixes applied):** `_fit_summary` adds `cutpoints` {c1, c2, gap: mean, sd, q05, q50, q95} from the round's thinned draws (rounds_summary.json, diagnostics.rounds[], joint row); `reduce_round` adds c1/c2/gap to term_draws; `_term_summaries` gains q05/q95 (widen_interval, _CI90) for every term and `c1.corr_with_sigma_skill` / `corr_with_beta_force`; pooled diagnostics `cutpoints` with `gap_prior` {q50, q95} and `gap_q95_ratio` (gap, not c2, against the prior; near 1 = upper tail unidentified). `prior_only_groups` renamed `prior_tail_groups`. All report-only.
  - (6) **PPC category check folded** min(k, 4-k) on observed and simulated (decisive/ordinary/indecisive); 5-level `oriented` and `side_a_win_share` kept in details as reference; message says decisive is untested when no exact-outcome battle is decisive. BMR: no side_a-share gate (posterior is invariant to swapping sides). Expect the PPC to pass on refit 14 where it failed on orientation before; put "PPC PASS" back on acceptance lists.
  - **Candidate 3:** circularity `beta_force_gap_mc_units` = gap / sqrt(B/m + mcse_joint^2), mcse from az.mcse on the joint fit's THINNED draws (the gate's mean is the thinned mean; BMR MEDIUM caught the full-trace version). Report-only; run 337's gap would be ~0.3 units.
  - (2) **§45 item 7 Wikidata cache:** `pipeline/resolvers/wikidata_cache.py`, file `<processed_root>/resolve/wikidata_cache.json` (namespaces label/search/kinds/qid, per key, version 1, atomic write); params `wikidata_cache_enabled` (true), `_ttl_days` (90), `_refresh` (false) in agents/resolve.yaml. Failed batches are not cached, empty answers are. Not bit-identical to an uncached run when a batch would truncate (only misses are batched). First refit after this fills the cache (no saving that run). Also stops the Hans Schäfer re-defer footgun while entries are fresh.
  - **Candidate 4:** CV arm metrics gain `per_fold` [{fold, n_predicted, accuracy, brier}], None for a failed fold.
  - **Candidate 8:** static disclosure on Khalid (about 59% of WAR from Ridda 632 + Iraq 633, Sayf ibn Umar via al-Tabari) and Marcellus (5 battles, all Livy/Plutarch, 65.5% from three Nola rows; Clastidium, Numistro, Venusia absent), verified on run 337 (`q337.py` in session scratchpad).
  - (4) **ov-0750 Warburg revised in the draft** (`44-drafts/refit12_overrides_draft.yaml`) to Ferdinand 0.55 / Granby 0.45 after Fortescue vol. 2 pp. 507-512 (flank plan Spörcken and the Hereditary Prince, Ferdinand's army late, Granby charged on Ferdinand's order). Savory not online. **Awaiting user sign-off** before it goes into config/overrides.yaml.
  - (3) **§45 section 4 draw cuts, BMR GO WITH CHANGES, NOT applied (user to decide):** model draws 3000 -> 2500 (not 2000: run 293's ESS ratio projects 839 at 2000, too close to the 800 floor); new `eval_tune` key (evaluators/config.py:170 inherits model tune) at 1000; eval_draws 1500 -> 1250 (not 1000). Verify as a separate A/B: rerun model..evaluate on impute run 295 and compare with run 337 (0 retries, every round ESS >= 1000, rhat < 1.01, 0 div; pooled beta_force |delta| <= 0.01, FMI within 0.05; top 50 |delta total_war| <= 0.1 war_sd, war_sd ratio median 0.97-1.03, overlap >= 49, top 20 identical bar adjacent swaps with p_above_next_rank < 0.7; eval 0 retries, min ESS >= 500, held-out acc within 0.005, Brier within 0.002). LOW: stale "1500 + 1500 per chain" comment at config/model_default.yaml:107.
  - (5) **Bound-only censoring diagnostic (read-only, run 295/294/337; scripts `boundonly/part1.py`, `part2.py` in session scratchpad):** pooled share of imputed values below the floor 0.452, median shortfall 0.38 log; flag-free cross-check: 35% of imputed values below reconcile's own mu_side q05 (0.05 expected). Top-50 impact max 0.015 war_sd. BMR rule fires on the first criterion (p > 0.10 with shortfall > 0.1), so a one-sided censored term in impute is warranted for correctness, though the ranking barely moves. **Before designing it:** the worker counted 91 floors / 18 ceilings (16 two-sided, 9 with floor > ceiling) against the expected 89 / 4, and six ceiling shortfalls up to 6.7 log; suspect the inverted-flag footgun (reconcilers/model.py ~1757). Re-derive the flag split first, then design with BMR (touches impute: Sonnet).
  - **Still open:** README update to run 337 + Chaeronea casualty sentence (user's answer came through as a placeholder, ask again); possible duplicate Hibal (general 219 vs 716); report.md double coverage bullets and two "27 sides" bullets.

- **2026-11-28 (resume here). Refit 13 ACCEPTED: pooled model run 337 (impute run 295, joint 336, rounds 296-335, reconcile 294) is the current ranking, replacing run 293.** Uncommitted on main: refit 13 prep (entry below), ov-0751..0753 in config/overrides.yaml (user approved as drafted, reviewed by lee 2026-11-28; no Al-Nu'man entry, user's call), "prior-only" reworded to "upper tail from the prior" in checks.py, agents/model.yaml, a config/model_default.yaml comment and one unit test (8 outcome_level tests pass, 265 override tests pass). Report outputs snapshotted to `data/corpus3/processed/report_run337/`. README still describes run 293 (draft).
  - Run: backup `..._20261128_pre_refit13.dump`; extract..classify log `corpus3_refit13a` (extract 590 s, 45,250 passage requests left deferred as decided; resolve deferred 1, Friedrich Bergmann at Cześniki, answered UNCERTAIN by Haiku, imported); then only resolve,classify re-run (log `refit13b`), since reconcile reads nothing resolve writes (agents/reconcile.yaml inputs), saving ~2 h. ov-0752 applied, 0 unmatched. decisive_* sides: 0 (victory 1494, defeat 1500, indecisive 238, pyrrhic 4, NULL 69). Backup `..._20261128_post_classify13.dump`. Impute..report log `refit13c`: impute 2,222 s, model 2,260 s, evaluate 3,484 s, report 9 s.
  - Numbers vs 293: fitted 1,523, censored 0; outcome_level_support PASS (decisive 0, ordinary 1,409, indecisive 114); max rhat 1.0057, min ESS 1,506, 0 div, 0 retried; pooled beta_force 0.772 sd 0.138 FMI 0.483 (293: 0.785, 0.382); joint 0.777; circularity gap 0.005, overlap 48; impute theta beta_force 0.768, sigma_skill 1.516 (joint 1.544), beta_def -0.389; held-out 0.686 / Brier 0.2031. Top 20 identical, only Ney/Yi swap 12/13; top 50 no entries/exits, no move > 3. Hibal 2822 -> 2719.
  - **BMR: PASS WITH NOTES.** (M) PPC category failure is orientation, not fit: side_a wins ~2.7x as often as it loses; likelihood antisymmetric (model.py:348,357) but frequencies counted from side_a's view (checks.py:626-629). Drop "PPC PASS" from acceptance lists until the check is orientation-invariant (winner's view, or pool win/loss). (M) FMI rise is B noise (U unchanged 0.0098; B 0.0059 -> 0.0089, F(39,39) p ~0.2); raise m only if FMI > ~0.6. (L) c1/c2 are logged nowhere: add c1/c2 mean/q05/q95 per round to rounds_summary.json and pool them **before refit 14**; c2 is inside round_convergence (pool.py:196-226). (L) rename details key `prior_only_groups` (e.g. `prior_tail_groups`).
  - **Historiography: publishable**, no new override. LOW: Chaeronea casualties 490 have no caveat in report.md (the drafted sentence in `44-drafts/refit13_overrides_draft.yaml` lines 6-9 was never placed; add as a disclosure or README note); possible duplicate Hibal (general 219 vs 716 "Hibal", no Q-ids, manual review); report.md prints coverage bullets twice and two adjacent "27 sides" bullets count different things; 324 sides lack exactly one rank-0 (co-command; a one-root audit must allow it). Lübeck/Brownsville/Palavea share shifts read as imputation noise (inferred, not traced).
  - **Next:** user commits refit 13; decide README update to run 337 (+ Chaeronea sentence). Then, as ordered: c1/c2 logging (before refit 14), §45 item 7 Wikidata cache, §45 section 4 draw cuts (BMR), ov-0750 Warburg (needs Savory/Fortescue), candidates 3/4/8, bound-only censoring diagnostic, orientation-invariant PPC check.
  - Gotchas: `scripts.llm_offline split --skip-answered` run without c3run.py checks the default `general_war` DB, not corpus3 (harmless for split; import must go through `c3run.py mod`). c3run.py is in session scratchpad `568cea18-.../scratchpad/c3run.py`.

- **2026-11-27 evening (resume here). Refit 13 prep in flight; 293 published as a README draft.**
  - User decisions: publish 293 as a draft first (README "Findings so far" and status rewritten for run 293, uncommitted; report outputs snapshotted to `data/corpus3/processed/report_run293/`), then fix and refit. Casualties: report flag for all sides with est_casualties > est_troops_total (27 sides, e.g. Fahl 792, Yarmouk, Jinju; no casualty override kind exists and casualties feed no model stage, only classify's missingness context). Extract batch: leave deferred. Also wanted after refit 13: §45 item 7 (Wikidata cache), §45 section 4 (draw cuts, BMR), ov-0750 Warburg. Candidates 3/4/5/7/8: user asked for a recommendation.
  - In flight: historiography-reviewer drafting ov-0751..0753 (Abraq outcome to victory/defeat, Abraq side 118 attribution for Hibal, Chaeronea side 541 polity) into `docs/handover-log/44-drafts/refit13_overrides_draft.yaml`; Sonnet in worktree `../census-belli-r13report` (branch `wip/r13-report`): casualty flag; Sonnet in `../census-belli-r13gates` (`wip/r13-gates`): model gate `outcome_level_support` (fails when a grade group decisive/ordinary/indecisive has 0 < share < 1% of fitted battles; zero passes as prior-only c2) and impute theta beta_force/sigma_skill/beta_def into gate_report.smc; Sonnet read-only: CV fold 1 high-leverage battles.
  - **Fold 1 leverage (Sonnet, read-only, done):** folds reproduce (305/305/305/304/304, seed 20261014; Abraq is in fold 4). Fold 1's held-out set has the most strongly outnumbered wins: 8 with |x_diff| > 1.5 (others 1-4), sum |x| over outnumbered wins 59.6 (others 41-45), observed-only outnumbered-win share 0.39 (others 0.31-0.33), most indecisive (31). Top cases: Burgos 1812, Kaskar 634 (imputed), Jinju 1592, Drøbak 1940 (imp), Montcornet 1940 (imp), Valencia 1808, Buzakha 632; 10 of the top 15 observed. Training without them raises beta_force, so 0.944 is composition, CV-only, not a defect. Not quantified (no pointwise loglik stored, no refit). BMR MEDIUM closed as explained.
  - **Overrides drafted** (`44-drafts/refit13_overrides_draft.yaml`, awaiting user sign-off): ov-0751 Abraq victory/defeat; ov-0752 Abraq side 118 Hibal 0.10 rank 1 (Tabari has him killed at Dhu al-Qassah; cannot omit, matcher needs the stored set), Awf / al-Harith / al-Hutay'ah 0.30 each (low confidence on split); ov-0753 Chaeronea 541 polity "Allied Greek city-states" (Thermopylae convention). Open: Tabari has Al-Nu'man ibn Muqrin (side 117, 0.15) staying at Dhu al-Qassah. Diodorus 16.86 not re-read.
  - **wip/r13-gates done** (Sonnet; unit 3144 pass, ruff/mypy clean; integration not run): `checks.outcome_level_support` counts exact-grade battles only (censored grade-disagreement battles in the denominator, in no group), severity error (status.py treats every error gate as blocking, so no BLOCKING_MODEL_GATES change needed); `gates.outcome_level_min_share: 0.01`; impute `diagnostics["smc"]["theta"]` = {n_draws (thinned), defender_term_used, beta_force/sigma_skill/beta_def mean+sd}, full-corpus fit only. Reviewed by Opus: logic correct; run 293 would have failed it (decisive 1 of 1523). Not merged yet.
  - **wip/r13-report done** (Sonnet; unit 3140 pass): disclosure item `casualty_excess` in coverage.py / disclosures.py / coverage_check.py (recounted by disclosures_match_db), sides in credited battles, omitted at 0. Per-side flags impossible: no report output carries per-side casualties. SQL checked live by Opus (read-only, run 293): 3,049 sides, 27 flagged.
  - **Both branches applied to main's working tree (uncommitted), worktrees and branches removed.** Combined on main: unit 3146 pass (Haiku, 13 min), ruff clean on changed files, mypy clean (177 files). Integration not run (needs DB).
  - **Next:** user signs off ov-0751..0753 (+ yes/no on an Al-Nu'man ibn Muqrin entry for side 117), then copy them into config/overrides.yaml (worker), backup (`c3run.py backup pre_refit13`), run extract..classify with `--continue-past-deferred` (answer any classify deferral with /process-llm-batch), count decisive_* sides (expect 0), then impute..report, check against the BMR acceptance list below, then historiography-reviewer and BMR on the result.
  - **BMR on refit 13: GO, no required changes.** Correction to the design note below: c2 is NOT prior-only after ov-0751; the ~1,500 exact ordinary battles bound it from below (P = expit(c2-eta) - expit(c1-eta)), only the upper tail is prior (log_gap ~ N(0.405, 1), model.py:354, proper). Same geometry as the three_level_outcome variant. Keep c2 in round_convergence (pool.py:194). Expected WAR, accuracy and Brier ignore c2 (ordinal.py:73). LOW: reword "prior-only" in checks.py:328-331, :363 and agents/model.yaml to "upper tail from the prior" (not done). Process: refit from extract can create new decisive grades and the gate only fires after the fit, so count decisive_* on battle_sides after classify, before impute. Run 293 convergence (all variables incl. c2): 40 rounds, 0 retried, max rhat 1.0046, min ESS 1,259, 0 divergences.
  - **Refit 13 acceptance (BMR):** fitted battles 1,523 and censored count unchanged; outcome_level_support PASS with decisive 0; every round rhat < 1.02, ESS > 800, div < 10; c2 median at or above 293's; pooled beta_force 0.785 +- 0.02 (defect if > 0.03); joint 0.775 +- 0.02; circularity PASS, gap < 0.03; impute theta beta_force within 0.05 of pooled, theta sigma_skill near the model's; held-out acc 0.683 (defect if drop > 0.01), Brier 0.2027 (defect if rise > 0.005); PPC category PASS; top 20 same membership, moves <= 2, WAR within 1 war_sd, except generals at Abraq or Chaeronea (Philip II, Alexander).
  - Design note: with Abraq recoded, no fitted battle is decisive, so c2 is prior-only; expected WAR depends only on c1. BMR to confirm before the refit.
  - Refit 13 runs from extract (outcome and side_polity overrides are extract-stage), `--continue-past-deferred`, via c3run.py (copied to this session's scratchpad). Worktree `../census-belli-speed` removed (identical to main bar line endings); branch `wip/parallel-fits` kept.

- **2026-11-27 (resume here). Refit 12d ACCEPTED: model run 293 (impute run 251) is the current ranking, replacing run 206.** Code at commit 606cd90 (SMC proposal fix + §45 batches 1-2). Rerun impute..report, log `corpus3_refit12d_20261127.log`; backup `..._20261127_post_refit12_discarded.dump`. Times: impute 2,361 s, model 2,618 s, evaluate 3,132 s, report 9 s (impute..report 2 h 15 min, was ~6.6 h in refit 12).
  - Numbers: pooled beta_force 0.785 (rounds 0.64-0.94, fmi 0.38), joint 0.775, circularity PASS (gap 0.011, Spearman 0.990, overlap 49), observed_only 0.879, observed_only_imputed_subset 0.914, cap hits 12/60,920 all battle 60, CV leak_affected false, held-out acc 0.683 / Brier 0.2027 (206: 0.673 / 0.203). Top 20: Napoleon, Khalid, Caesar, Wellington, Hannibal, Alexander, Frederick II, Soult, Massena, Suchet, Forrest, Yi Sun-sin, Ney, Marcellus, Belisarius, Murat, Bernadotte, Davout, Kleber, Totila.
  - BMR PASS WITH NOTES: the "CV fold theta spread < 0.1" item was miscalibrated (expected range ~0.15 given shared training data; observed 0.68-0.94, fold 1 at 0.944 is CV-only, not a blocker). distributional_check failure is not new (refits 7-12). Full-corpus impute theta beta_force is not recorded anywhere, so "within 0.05 of theta" is unconfirmed (very likely, refit 12 theta 0.781). PPC and 23-of-50 cross-component warnings persist, keep disclosures.
  - Historiography: publishable with fixes, top 50 stable vs 206 (no entries/exits; Yi 14 to 12 from ov-0749, Abu Ubaidah 61 to 53 from ov-0748, others are redraw noise). Fixes none of which moves the top 20 more than a rank or two: battle 60 Abraq is the only decisive_* outcome in the corpus (sides 117/118 should be victory/defeat per the collapse rule, handover-log 23; this also stops c2 being pinned on one battle); Abraq Hibal ibn Khuwailid weight 0.70 contested (al-Tabari has him dead earlier); Fahl side 792 est_casualties 31,009 exceeds its troops 16,075 (NULL or cap); Chaeronea side 541 label "Athens" should be the Athens-Thebes alliance and casualties 492 should be ~2,000 killed (Diodorus 16.86). Disclose: Khalid's Iraq 633 battles rest on Saif ibn Umar via Akram; Marcellus thin record (Numistro and Venusia missing).
  - **Next (ask the user):** apply the fixes as overrides ov-0751.. and refit from classify (or extract for Chaeronea label), or publish 293 as is; add a structural gate failing on any outcome level below ~1% of sides; log impute theta beta_force/sigma_skill/beta_def into gate_report.smc (BMR LOW); investigate fold 1 high-leverage battles (BMR MEDIUM); still open: extract batch decision, candidates 3/4/5/7/8, ov-0750 Warburg, §45 item 7 (Wikidata cache) and §45 section 4. Remove worktree `../census-belli-speed` (content on main).

- **2026-11-26 (resume here; handover-log §44 section 18.9). Refit 11 DONE and reviewed: run 206 is the current ranking, BMR PASS WITH NOTES, historiography publishable with fixes. Nothing running.**
  - Refit 11 prep + the stored-side retry fix (classify.py `_load_stored_first_answers`, `_retry_stored_llm_sides`; unit 3045 pass, ruff and mypy clean) uncommitted on main. Worktrees, `wip/*` and `backup/pre-squash-*` branches removed (content on main).
  - Run 206: convergence clean, held-out 0.673 (noise per BMR), report 11/11, 511 headline. Top 50 vs run 145: overlap 49 (Longstreet in at 49, Kilpatrick out to 52), top 15 identical. Retry: 112 all-unknown sides retried, 0 accepted (81 still unknown, 31 below the 0.6 bar); user kept the strict rule.
  - Warnings: circularity gap 0.102 > 0.069 (BMR: per-step changes are noise, persistent ~0.08 is attenuation from impute uncongeniality, benign direction; keep the warning), 23 of top 50 outside main component, PPC defeat/victory.
  - Backups: `..._20261124_pre_refit11.dump`, `..._20261125_post_reconcile11.dump`, `..._20261125_post_classify11.dump`. Logs `corpus3_refit11{a..f}`.
  - **Next (refit 12 prep, pick with the user; list in §44 18.9):** log beta_force for observed-only fits, manual overrides (Venta del Pozo, Philippi, Nordwind, unattributed Chaeronea/Sacheon/Fahl/Warburg), model_dependent_rank threshold, the 31 near-miss retries, bound-only censoring diagnostic, per-fold evaluate metrics.
  - Footgun: resolve can re-defer an answered request when a live Wikidata candidate text changes between runs (Hans Schäfer); answer and import again.
  - **Refit 12 prep started (same day, uncommitted on main):** (1) evaluate records beta_force (mean, sd, fmi, between, n_rounds, mc_se) for baseline, noise floor, every variant and the observed_only companion (`sensitivity.py`), plus `scripts/sens_beta_force.py` (only those 4 fits, read-only DB; evaluate.py gained `build_sensitivity_inputs` / `prepare_evaluation`). Unit 3054 pass. (2) ov-0741..0749 applied (Venta del Pozo, Philippi, Nordwind x3, Chaeronea x2, Fahl even split, Sacheon 1592), reviewed by lee; ov-0750 Warburg held in `docs/handover-log/44-drafts/refit12_overrides_draft.yaml` until Savory/Fortescue is read.
  - **Run 206 beta_force (5 rounds, `data/corpus3/evaluate/sens_beta_force_206.json`):** baseline 1,522 battles 0.621 (mc_se 0.068), noise floor 0.667 (0.033), observed_only 964 battles 0.873, observed_only_imputed_subset same 964 battles 0.873 (0.044). On both-measured battles imputation does not move beta; the drop to ~0.65 comes from the 558 battles with an imputed side (attenuation there, or selection: measured battles may differ). Supports candidate (2), log-ratio term in impute; decide with BMR.
  - **Candidate (2) SMC impute (§44 18.10-18.12):** designed (Opus), BMR GO with changes, built by Sonnet in worktree `../census-belli-smc` branch `wip/smc-impute` (uncommitted, default `outcome_conditioning: covariate`), BMR code review PASS WITH NOTES. Synthetic known-theta: covariate 0.680, substantive 0.938, truth-x 0.953. Corpus3 missingness by outcome is balanced (defeat 0.339, victory 0.335); 494 battles have no measured side. Fix rounds 1-2 and per-fold CV re-imputation done, BMR PASS WITH NOTES twice, unit 3108 pass in the worktree. Merged to main (default now `outcome_conditioning: substantive`, `THETA_STREAM = 2_000_004` replaces the stream that collided with round 1; unit 3109 pass, ruff and mypy clean, slow recovery test pass). Next: refit 12 FROM EXTRACT (ov-0745 is an extract-stage side_polity override; the rest are classify), checked against the BMR acceptance list (§44 18.12). Evaluate refuses substantive rounds without `refit_inputs.pkl`, so impute must run in the same refit. Not run on any DB yet. Read the circularity gate the new way (18.12).
  - **Runtime work (§45):** `cores` is a no-op (PyMC does not forward it to nutpie, which already runs min(chains, cpu) threads; verified in installed source). Batch 1, parallel worker pools for reconcile (2), model rounds (3), evaluate (3) (`pipeline/parallel.py`), Sonnet review no CRITICAL/HIGH, unit 3122: squash-merged into main's working tree, UNCOMMITTED, during refit 12 resolve (user approved), so refit 12 reconcile/model/evaluate run on it. Batch 2 in worktree `../census-belli-speed` (branch `wip/parallel-fits`, uncommitted on top of commit "wip: parallel fits"): cores back to 1, save_warmup False via nuts_sampler_kwargs, diagnostics reuse, compile-once nutpie seam `pipeline/reconcilers/compiled_sampler.py` (bit-identical tests incl. joint, loglik_weight swap, latent/defender/force groups; review SAFE WITH FIXES, fixes applied), CV skips WAR, executemany, neutral loader memo; unit 3129 before hardening. **Do not merge batch 2 while refit 12 runs:** the orchestrator process already holds batch-1 reconcile modules, and new stage modules would mix with them (e.g. `compile_key` arg). Merge after refit 12. Not done: §45 item 7 (Wikidata cache, not strictly identical), section 4 (needs BMR), extract batch decision (user).
  - **Refit 12 RAN, NOT ACCEPTED (impute run 208, model run 250, logs `corpus3_refit12{a,b,c}`).** Times: resolve 50 min (Wikidata backoff), reconcile 7,180 s (was 12,987, parallel), classify 2 deferred (Nordwind missingness, answered Sonnet, imported), impute 10,997 s (was ~2,600: new bottleneck), model 4,861 s (was 11,324), evaluate 7,919 s (was 16,750), report 13 s. Numbers: pooled beta_force 0.542 (rounds 0.36-0.64), joint 0.789, observed_only 0.879, observed_only_imputed_subset 0.830 (206: 0.873), baseline 0.522; CV fold theta 0.675-0.945 (spread > 0.1); circularity gap 0.248; all 17 SMC cap hits on battle 60 (uniform weights, nothing accepted); held-out acc 0.687 / Brier 0.203 (206: 0.673 / 0.203). Pooled BELOW both theta and observed_only: suspected defect in the real-corpus SMC path (side mapping or sign suspect). BMR diagnosing with read-only DB. Top 15 still Napoleon, Khalid, Caesar, Wellington, Hannibal. `all_commanders_classified` 550 (refit 11 568, pre-existing).
  - **Refit 12 started 2026-11-26 from extract** (backup `..._20261126_pre_refit12.dump`, log `corpus3_refit12a_20261126.log`, one chain extract..report; stops on LLM deferral).
  - **Runtime review (Sonnet, refit 11 logs):** reconcile = 3 sequential independent fits (published 5,521 s, neutral 5,552 s, casualties ~1,905 s); model rounds 223-382 s (~40% load/sleep variance); evaluate = 28 sequential fits (CV 5 pooled 680-800 s + 5 joint ~280 s; sensitivity 14 fits 470-1,220 s, ~2 h 50 min). No multiprocessing anywhere; machine has 28 logical cores; every sampler has `cores: 1`, so nutpie likely runs the 4 chains in sequence. Safe, ranked: (A1) `cores: 4` in model_default.yaml and agents reconcile/impute/model/evaluate (maybe ~12 h -> ~5 h; verify bit-identical draws and RAM, reconcile traces ~3 GB); (A2) run the 3 reconcile fits concurrently; (A3) process pool over CV folds, sensitivity variants and model rounds (DB only in the main process, spawn-safe); (A4) skip stages whose input hash is unchanged; (A5) high-performance power mode. Needs BMR: (B1) model draws 3000 -> 2000 (~22% of model); (B2) reuse model rounds for sens_baseline. Do not change config mid-refit: stages read it at start. **A1 benchmarked (Haiku, synthetic, no DB; pymc 5.28.5, nutpie 0.16.11):** 4 chains, 15 s fit: cores=1 14.84 s, cores=4 9.00 s (1.65x, overhead-dominated; longer fits should gain more), draws bit-identical. **A1 is WRONG (full review, handover-log §45):** `pm.sample` never forwards `cores` to nutpie, which already runs 4 chains on 4 threads; re-measured 15.7 s vs 15.5 s, the 1.65x was numba warm-up. The uncommitted `cores: 4` edits are no-ops (revert or reword). Real lever: process pools over evaluate fits, model rounds and the 3 reconcile fits, plus compile-once `with_data`; est. ~12.5 h -> ~5 h, bit-identical. g++ is irrelevant to sampling (numba); GPU no use.
  - Three unrelated scripts (`arsht_reference.py`, `fit_inflation_prior.py`, `sole_commander_symmetry.py`) were reformatted by a worker's `ruff format`; user to decide whether to revert.

- **2026-11-24 (resume here; handover-log §44 section 18.8). Refit 11 prep DONE, uncommitted on main; nothing running.**
  - Built: xWAR disclosure, circularity limit with B/m, Ledlie junk-label fallback, compound infobox stub splitting (Znaim, High Bridge), corrected bound-only disclosure, report flags thin_record / model_dependent_rank (+ `joint_comparator_ranks.csv` from the model stage), classify all-unknown retry with outcome-blind nudge. BMR: GO with changes, M1-M3 applied. Final unit suite 3040 pass, ruff and mypy clean. Integration not run (needs the live DB).
  - **Circularity warning is real** (BMR, reversing 18.7): gap 0.080 is about 5 MCSE, systematic attenuation, benign direction. Keep the warning.
  - **Refit 12 candidate:** impute ignores bounds on 93 bound-only sides (89 floors). Diagnostic first (share of imputed draws below the floor), then maybe a censored term. Duplicate imputed troop_total rows untraced.
  - Hand-made worktrees `.claude/worktrees/w-{xwar-note,circ-limit,ledlie,stub-split,breda-miss,top50-flags,unknown-retry}` (branches `wip/*`, changes staged in them, not committed) can be removed once main is committed. Agent `isolation: "worktree"` fails on this machine (drive-letter case); make worktrees with `git worktree add`.
  - **Next:** (1) User commits. (2) Back up corpus3, then refit 11 **from extract** (item 4 changes extract): `extract,resolve,reconcile,classify,impute,model,evaluate,report --continue-past-deferred` via `c3run.py` (previous session scratchpad `1d6dc72b-.../scratchpad/c3run.py`; copy it). Expect classify to defer the ~68 retries plus the new Znaim side: `/process-llm-batch` (Sonnet), import, re-run classify onward. (3) After classify: retry counts and the won/lost 2x2 from the `classify_retry_accepted` log lines (no DB marker; §44 18.8 item 6b); after resolve: Ledlie name, Znaim stub general 2473 gone, no non-human split mentions. (4) Gates, BMR, historiography on refit 11.

- **2026-11-21 late (resume here; handover-log §44 section 18.6). Refit 10 IN PROGRESS.**
  - main 1d6f766 + docs (not pushed). F2 points 1-3 merged (wip/f2-split; BMR GO with changes, HIGH fixed: R1 in `design.py` now treats all-`unknown` LLM sides as unattributed). ov-0738..0740 added (Clark, Yi Gwang-ak, John son of Nicetas, all `commander_link none`). n_imputations 40 (agents/impute.yaml + ImputeParams default); decision: m = 40 satisfies the FMI gate, do not raise m again for it. Unit 2989 pass.
  - `ecc:aside` still listed in the skill list, and the plugins set off in project `.claude/settings.json` still load, so that file does not seem to take effect; the 355 skillOverrides were not added.
  - Backup `data/backups/general_war_corpus3_20261121_pre_refit10.dump`. Resolve (log `corpus3_refit10a`): overrides 374 entries, 0 unmatched; guard rejected 48 distinct candidates, every correct one still linked by infobox wikilink; 3 deferred (Wood NEW_ENTITY, Zevgos Q12875216, William Fraser UNCERTAIN), answered by Haiku, imported.
  - Resolve done (log `corpus3_refit10b`); reconcile died when the laptop lid closed (SetThreadExecutionState does not stop lid-close sleep; the pytensor `DimShuffle ... scalar_op` traceback in the log is a benign fusion warning, also in refit 9). Reconcile done (log `corpus3_refit10c`, 3 h 32 min, gates pass, warning troop_span 2 as refit 9); classify deferred 24 (only 3 answers rejected, "no rank 0", vs 120 in refit 9), answered by Sonnet, imported. Backup `general_war_corpus3_20261122_post_reconcile10.dump`. Log `corpus3_refit10d`: classify pass (warning all_commanders_classified 568, was 610; default_split now 3 sides / 6 rows, was 120 / 499; llm 1,579 sides), impute pass (43 min, m = 40, warning distributional_check), model pass (3 h 53 min, pooled run 145, 2,848 generals). Model warnings: **fmi_top_generals now passes**; PPC category (defeat, victory); **circularity beta_force gap 0.080 > limit 0.071 (refit 9: 0.060 / 0.066), BMR to look at**; 23 of top 50 outside the main component. Backup `general_war_corpus3_20261122_post_model10.dump`. Top 50 run 145 vs run 100 (general_skill_estimates.rank by total_war, n_battles >= 3): overlap 48/50; out Longstreet 46 -> 51, Narses 50 -> 52; in Kilpatrick 52 -> 48, Sayf al-Dawla 51 -> 49; other moves <= 3 places. Alexander 7 -> 6 (now credited at Granicus), Parmenion 399 -> 269, Kutuzov 446 -> 429, Alexander I 542 -> 463. Run 100 has no battle_war_details at Granicus/Austerlitz for them because those sides were default_split (unattributed); expected. Evaluate was killed by a laptop shutdown, re-run as log `corpus3_refit10e_20261123.log`: **refit 10 DONE, rc 0**, evaluate 5/5 (4 h 16 min; held-out 0.687, calibration 0.202, cv 5/5, stability min top-20 overlap 15 observed_only, named checks 2/2), report 11/11 (511 headline). Reviewers on refit 10 (details §44 section 18.7): **BMR PASS WITH NOTES**, circularity warning is a threshold artefact (pooled beta drop 0.017 is about one MCSE; the limit uses only the joint sd). **Historiography: publishable with fixes.** **Next (refit 11 prep, pick with the user):** (1) Disclose plainly in report.md that WAR is expected WAR, so a lost battle can add credit (Burnside +0.30 at Fredericksburg, skill 1.09 above Grant 0.86); the xWAR definition itself is decided (handover-log 23), so do not re-open it unless the user asks. (2) Circularity limit to `factor * sqrt(joint_sd^2 + B/m)` (checks.py:91-178). (3) Ledlie "James pp": Wikidata label; fix in `pipeline/resolvers/wikilinks.py` ~492 (fall back to article title when label shares no surname token). (4) Unsplit infobox stubs: Znaim "Auguste de Marmont on the 10th, joined by ..." (general 2473, rule_single 1.0), High Bridge "April 6: Theodore Read". (5) Breda: missingness log marks troop_total missing on a reconciled side; skip sides with a reconciled estimate. (6) Smaller: flag top-50 generals with < 6 battles (Kray 3), flag joint-vs-pooled rank gaps > 50 (Sayf al-Dawla 49 vs 113), PPC/calibration by favourite side (todo 08 plan D), classify nudge for all-unknown sides (Chaeronea, Sacheon), splits at Philippi / Venta del Pozo / Nordwind, Kursk typed field.
  - Odd, pre-existing: James H. Ledlie resolves by infobox wikilink to canonical name "James pp"; check.

- **2026-11-21 (resume here; handover-log §44 section 18). Refit 10 prep: resolve guard merged, F2 diagnosed, nothing running.**
  - main f5b3cc0 (not pushed). Resolve token guard for fuzzy links below 90 merged (§44 18.2, 18.5); BMR GO with changes; unit 2970 pass. On corpus3 it rejects all 22 floor links, Wood and Zevgos (the latter two go to LLM disambiguation).
  - Drafts ov-0722..0736: all 15 confirmed MISLINK against the local articles; notes rewritten (3ca4cd0). **Dropped** (guard covers them, tests pin them). Extra floor mislinks (Norates, Kapitz, Dorokhov, Piron, Sharba x2, Wood) are covered by the guard; Zikry UNSURE.
  - **F2 root cause:** all 120 `default_split` sides are rejected LLM answers, not missing ones: 116 because `validate_side` refuses co-equal rank-0 `unknown` with method `llm`, 3 no rank 0, 1 duplicate names (Granicus: two Amyntas, two Philip, so Alexander's 0.48 was discarded). Design in §44 18.3; point 4 resolved: war rows are already `campaign` (excluded) except the Battle of the Atlantic, draft ov-0737 retypes it.
  - BMR MEDIUM: run 76's per-round imputation is overwritten; run 78 variance is diffuse (top 100 battles hold 22%), so n_imputations 40 is the lever (§44 18.4).
  - Project `.claude/settings.json` (untracked, user's choice): agent-skills, understand-anything, claude-code-setup and ARS plugins off for this project; `skillOverrides` test entry `ecc:aside` off. ecc stays enabled for its GateGuard hooks. If `aside` is gone from /skills in a new session, add the other 355 ecc skills.
  - **Next:** (1) Done: ov-0737 applied (Atlantic -> campaign); ov-0722..0736 dropped, the guard covers them (decision delegated by user 2026-11-21). (2) Sonnet: F2 points 1-3 in a worktree, BMR review. (3) Overrides for Clarkson, Yi Gwang-ak, John son of Nicetas. (4) Refit 10 from resolve (2 new resolve LLM requests, classify mostly cached); decide n_imputations 40.

- **2026-11-17 (resume here; handover-log §44 section 17). Refit 9 DONE and reviewed: model run 100 is the current internal ranking, not publishable.**
  - main 10000f5 + this handover commit (not pushed). `impute,model,evaluate,report` finished (log `corpus3_refit9h_20261116.log`, 4/4 stages pass, model 1 h 55 min). Model run 100, 2,821 generals, 514 headline. Warnings only: distributional_check, PPC category (same 11 strata as refit 8), 23 of top 50 outside the main component (was 25). Backup `data/backups/general_war_corpus3_20261117_post_refit9.dump`.
  - Top 50 vs refit 8: overlap 47/50. Movers are the refit 9 fixes (Wellington 25 -> 31 battles, Archduke John 1 -> 5, Broglie loses Sahay, Bernadotte merged); Eugène 55 -> 32 at constant n is legitimate (Archduke John now named as his opponent).
  - **BMR: GO with changes.** MEDIUM: beta_force FMI 0.34 -> 0.49, circularity gap 0.041 -> 0.060 (limit 0.066).
  - **historiography-reviewer: internal yes, publication no.** Refit 8 HIGHs all fixed. New HIGH F1: 22 resolve links at `corpus_fuzzy` score 85.5 / confidence 0.463 (the fuzzy floor), most wrong (Kent-Lemon -> Eichelberger, Omar Abrash -> Omar Bradley, V. S. Popov -> Markian Popov, ...). HIGH F2: `default_split` on large sides (Granicus gives Alexander 1/15). Drafts ov-0722..0736 in `docs/handover-log/44-drafts/refit9_overrides_draft.yaml`, **not applied, need sign-off**.
  - **Next (refit 10 prep, nothing started):** (1) User signs off ov-0722..0736 (the reviewer's "real identity" notes are from recall; check the articles). (2) Resolve guard design (Opus): reject `corpus_fuzzy` links near the 85.5 floor unless the surname matches; list all 22 floor links + the 6 unchecked (Norates, Kapitz, Zikry, Mustafa Sharba, Dorokhov, Piron) first. (3) F2 design: classify handling for sides with > 8 commanders. (4) BMR MEDIUM: list battles whose imputed log force ratio varies most across rounds, run 100 vs 76; consider n_imputations 40 if FMI stays > 0.4. (5) Then refit 10 from resolve. Smaller items (Walcheren as battle, Cádiz/Ariminum, Dunkirk 1940 NULL outcome, polity labels, High Bridge prefix) in §44 section 17.

- **2026-11-16 late (resume here; handover-log §44 section 16). Refit 9 IN PROGRESS, model stage running.**
  - main 3088b1a (not pushed): 2f3242c retargets ov-0102 Prince of Orange and Pirch to Q154287 / Q87952 and retires ov-0713 (its own note: delete once Schwarzenberg is linked; resolve now links him, Q163755). Override unit tests 261 pass; full unit suite not run.
  - Classify batch: 440 requests, 31 Sonnet chunks, all valid, imported into corpus3 (0 errors). Backup before classify: `data/backups/general_war_corpus3_20261116_post_reconcile9.dump`.
  - Classify (`corpus3_refit9g_20261116.log`, rc 0): every error gate passes, overrides 57 applied 0 unmatched; warning all_commanders_classified 610 (refit 8: 573). DB: llm 4,845 rows / 1,461 sides, rule_single 1,641, default_split 499 / 120 sides, manual 33, superior_partial 21. Sole-commander: directed 1,419, unclear 222, superior 19.
  - **Running:** `impute,model,evaluate,report --continue-past-deferred` (log `data/corpus3/logs/corpus3_refit9h_20261116.log`), started 2026-11-16 ~22:45 local, runner holds the machine awake; model took ~15 h last time. If the session ended, the run may have died with it: check the log tail for `pipeline_summary`; if absent and no python process runs, restore nothing, just re-run those four stages.
  - **Next:** (1) When the run ends, read its gates and the BMR watch list (`pooled_terms.mu_*_rel` in model diagnostics), compare top 50 with refit 8. (2) bayesian-model-reviewer (general-purpose Opus with `.claude/agents/bayesian-model-reviewer.md`) and historiography-reviewer, the latter with the items in §44 sections 15 and 16. (3) Stale ov-0713 copies live in worktrees `w-merge-satisfied`, `w-mu-diag`, `w-resolve-title`; fix only if reused.

- **2026-11-16 (resume here; handover-log §44 section 15). Refit 9 IN PROGRESS, resolve done and audited.**
  - main d97e221 (not pushed): moot general_merge overrides now count as `satisfied` (user decision; 217 of them), ov-0126 retargeted to side `United Kingdom`. Unit 2924, ruff, mypy clean; integration not run.
  - Resolve re-run (`data/corpus3/logs/corpus3_refit9d_20261116.log`): all gates pass, 0 deferred, overrides 154 applied + 217 satisfied + 0 unmatched. Audit done (§44 section 15): row drop is 70 subheading rows, sweep 103 drops (24 at order 0, all defensible), 18 Q-id changes all wikilink corrections, 4 probable duplicates all deliberate uncertain splits.
  - Backup after resolve: `data/backups/general_war_corpus3_20261116_post_resolve9.dump`.
  - `reconcile,classify --continue-past-deferred` done (log `corpus3_refit9e_20261116.log`, rc 3 = deferrals only). **Reconcile run 77**: every gate passes (max rhat 1.012, min ESS 615, noise 1.206, reports_honoured 0 misses); warning troop_span_warnings 2 (Ruspina Pompeians 1,600-9,600, the known floor case; Shepherdstown Confederates 600-2,000). Promoted lone-branch 82, of which 33 no offset. **Classify deferred 440 requests**: `data/corpus3/llm_requests/classify_20261116T111803Z.jsonl`, gates skipped. Runner `c3run.py` in the session scratchpad (recreate per session from the description in the 2026-11-15 late entry).
  - **Next:** (1) Ask usage %, then `/process-llm-batch` on the classify file (Sonnet), import with DATABASE_URL on corpus3, re-run `classify` and read its gates. (2) `impute,model,evaluate,report --continue-past-deferred`, machine held awake. (3) Gates, BMR watch list (`pooled_terms.mu_*_rel`), bayesian-model-reviewer and historiography-reviewer (items for it in §44 section 15).

- **2026-11-15 late (resume here; handover-log §44 section 14). Refit 9 IN PROGRESS, from extract.**
  - main 6faf472 (not pushed): ov-0716..0720 applied (0585983, 512 entries; ov-0721 Price NOT approved, draft only); merged wip/mu-diag (pooled_terms incl. `mu_*_rel`, `mean_named_skill`, `mu_convergence` in model diagnostics) and wip/resolve-title (marquess/marquis titles, `scripts/sweep_dropped_infobox_mentions.py`, `scripts/diff_title_merges.py`). BMR GO with changes on both; MEDIUMs applied. Unit suites pass on each branch (2911 / 2915); ruff clean on main; integration not run.
  - **Root cause found:** the corpus3 extract (2026-11-09, from w-c3seed) predates `link_titles`, so resolve's wikilink identity never fired. User chose refit 9 **from extract**. Re-extract now writes link_titles on 6,662 of 7,144 commander rows (was 0 of 7,214; row count drop not yet explained).
  - Backup `data/backups/general_war_corpus3_20261115_pre_refit9.dump` (5.3 MB, pg_restore -l OK); old processed files copied to `data/corpus3/processed_pre_refit9/` for the before/after resolve diff.
  - Extract defers 45,250 passages (accepted infobox-only, as refit 7) -> always run with `--continue-past-deferred`. 8 new extract_outcome requests answered (Sonnet) and imported into corpus3 (Breda -> Russian Empire, Kolberg -> Prussia: judgement calls).
  - Ran `extract,resolve --continue-past-deferred` (log `data/corpus3/logs/corpus3_refit9b_20261115.log`, rc 3 = deferrals only). Runner (session scratchpad `c3run.py`, recreate per session): builds the corpus3 URL from env/winreg without printing it, sets GENERAL_WAR_DATA_ROOT, holds SetThreadExecutionState awake; modes `backup <label>`, `pipe <log> <orchestrator args>`, `mod <module args>` (for scripts.llm_offline).
  - Resolve: wikilinks linked 6,207 of 6,536 linked mentions (differs_from_name_match 163, ignored_unresolved_title 227); 3,290 generals, 7,037 commanders, unresolved 95, sides_not_in_db 8. 2 deferred requests answered (Haiku) and imported (John Rodgers UNCERTAIN; Sasanian marzpan Q2744294); **resolve must be re-run once to pick them up and run its gates** (gates were skipped while deferred).
  - **BLOCKER before reconcile: overrides_applied 153 of 371 (was 367/367).** 216 unmatched are `general_merge` "no resolved group links to or is named X", probably because the wikilink pre-pass now links those mentions directly (so the merge is moot), but unverified. Plus ov-0126 (William of Orange, Quatre Bras, side `Seventh Coalition:`) unmatched again. List: `data/corpus3/processed/overrides_resolve.json` key `unmatched`.
  - **Next:** (1) Re-run `resolve --continue-past-deferred` (hits cache). (2) Audit the 218 unmatched overrides (Sonnet, read-only on corpus3): for each general_merge, does every alias mention now sit on the target Q-id? Classify moot / still needed (retarget) / now wrong; retarget ov-0126. Then (3) audit resolve before reconcile: sweep vs refit 8 (251 drops, 86 at order 0), link changes vs `processed_pre_refit9/resolution_log.jsonl`, overrides applied, probable_duplicate_generals; check that old commander_link overrides do not now fight correct wikilinks. (4) reconcile,classify,impute,model,evaluate,report (`--continue-past-deferred`; classify deferrals via `/process-llm-batch` Sonnet). (5) Gates, BMR watch list (now readable: `pooled_terms.mu_*_rel`), both reviewers.

- **2026-11-15 (resume here; handover-log §44 section 13). Refit 8 DONE.**
  - Refit 8 = reconcile run 53, model run 76, rc=0 (logs `data/corpus3/logs/corpus3_refit8c_20261114.log` resolve+reconcile, `corpus3_refit8d_20261114.log` classify..report). Every gate passes; warnings as refit 7 plus `all_commanders_classified` 573. Backup before it: `data/backups/general_war_corpus3_20261114_pre_refit8.dump`. ACW in top 50 17 -> 11; top 5 Napoleon, Khalid, Caesar, Hannibal, Wellington.
  - Fixed on the way: ov-0126 retargeted to side `Seventh Coalition:` (unmatched since refit 7, hidden by skipped resolve gates). 6 resolve + 28 classify deferred requests answered and imported into corpus3.
  - **BMR: GO with changes** (no blocker). MEDIUM: mu_* posteriors are not written to diagnostics, so mu_subordinate drift cannot be checked. **historiography: fit for internal ranking, not publication.** Top issue: resolve drops title-only infobox names (Wellington missing at Vitoria and Nivelle, Archduke John, Baird). Drafts ov-0716..0721 in `docs/handover-log/44-drafts/refit8_overrides_draft.yaml` await user sign-off.
  - The 15.5 h model stage was a host sleep (13 h 46 min gap in round 13); keep the machine awake for long runs.
  - Footgun: `scripts.llm_offline split --skip-answered` and the import read DATABASE_URL, so they hit the default `general_war` DB unless it points at corpus3. The `bayesian-model-reviewer` agent type may not be registered; run it as general-purpose (Opus) with `.claude/agents/bayesian-model-reviewer.md` as instructions.
  - **Next, in order:** (1) User signs off ov-0716..0721 (Zakharov pin, Bernadotte duplicate, Wellington at Vitoria/Nivelle, Talavera outcome, Price at Westport). (2) Sonnet: resolve title-mention linking (§44 section 12 finding 1; the reviewer's highest-value fix), plus a sweep for dropped infobox_order-0 mentions. (3) Sonnet: write mu_* term summaries and per-variable rhat to model diagnostics (BMR MEDIUM). (4) Then refit 9 from resolve. Later: sensitivity runs for Sayf ibn Umar battles (Khalid) and the Livian Nola cluster (Marcellus); data errors listed in §44 section 13; evidence substring check; prompt over-cut.

- **2026-11-14 (resume here; handover-log §44 section 12).**
  - main 5b50c05 + uncommitted: `config/overrides.yaml` (ov-0701/0702 replaced in place, ov-0710..0715 added, loads 507, override unit tests 256 pass), `docs/handover-log/44-*.md`, `44-drafts/` (audit, directed draft, Contades draft). Not pushed.
  - corpus3: backup `data/backups/general_war_corpus3_20261111_pre_0012.dump`; migrations 0011 **and** 0012 applied (0011 was missing too); sole-commander batch 1,759 requests answered and imported into llm_calls; classify re-run exit 0 (29 superior, 1 downgraded); **A3 `--db` exit 0** (+0.4 pts overall).
  - historiography audit of all 29: KEEP 20, FALSE CUT 4 (ov-0710..0713, approved), UNSURE 5 (cuts stand). ov-0701/0702 approved as superior verdicts; ov-0714/0715 unlink Contades (approved). The DB does not yet reflect these overrides.
  - Classify warning `all_commanders_classified` 564 > 200 (warning severity; likely pre-existing default splits, unchecked).
  - DB helper scripts (URL from env/winreg, redacted) lived in the session scratchpad only; recreate per session.
  - **Next, in order:** (1) Refit 8 from **resolve** (commander_link overrides changed): back up corpus3, then `python -m pipeline.orchestrator --stages resolve,reconcile,classify,impute,model,evaluate,report` with `GENERAL_WAR_DATA_ROOT=data/corpus3`, DB `general_war_corpus3`, one agent on the DB; resolve/classify should hit the llm_calls cache (if they defer, `/process-llm-batch`). (2) Read the gates (§44 section 11 BMR watch list: rhat of mu_unknown/mu_unattributed/mu_subordinate, `corr_with_mu_subordinate` vs beta_def, count of generals credited only via superior_partial; lone-branch sides drop about 30 vs refit 7). (3) bayesian-model-reviewer and historiography-reviewer on refit 8. (4) Later: resolve title-mention linking (§44 section 12 finding 1), evidence substring check, prompt over-cut one level down. Watch the intermittent reconcile same-seed test.

- **2026-11-11 late (resume here; handover-log §44 sections 10-11).**
  - main c0022ca+, not pushed. Merged: sole-commander prompt (034949d), gold set `tests/fixtures/gold/sole_commander/` (883c650, 51 sides, outcome-blind labels), §44 classify half + model half (842caef), reviewer fixes + `scripts/sole_commander_symmetry.py` (52f4253), Yellow Bayou / Ruspina floor caveat in `STATIC_DISCLOSURES` (791e72c), classify integration tests updated for the new request (3b6e244).
  - **Verified:** unit 2907, ruff, mypy 171 (on the fix branch; 2895 on 842caef). Integration full suite on `general_war_it_scratch` at 52f4253: 388 passed, 4 failed, 17 skipped (22 min). 3 classify failures = the new sole-commander request (intended; tests fixed, `test_classify.py` + `test_reconcile.py` 73/73 after). 1 reconcile failure `test_running_reconcile_twice_with_the_same_seed_writes_the_same_estimates` (about 1% drift) did not reproduce in 4 runs, cause unexplained; watch it. Full suite not re-run after 3b6e244.
  - BMR on the code: GO with changes, all fixed (§44 section 11). Gold eval: 50/51 acceptable, 1 cut (Blue Springs, text-right/history-wrong), recall 0/2; the prompt is very conservative. A3 gold check: no gap.
  - **User decisions:** keep the prompt; batch next session (usage was 50-80%); historiography-reviewer audits EVERY `superior_not_directing` verdict before refit 8; refit 8 waits for the batch (one refit from classify).
  - corpus3 has NOT had migration 0012 (`sole_commander_verdict`): apply `alembic upgrade head` on `general_war_corpus3` before classify (model/report loaders select the column and fail without it).
  - Awaiting sign-off: `docs/handover-log/44-drafts/ov0701_0702_superior.yaml` (Chester Station / Swift Creek as superior verdict overrides).
  - Cleanup: worktrees `agent-a304208d99626914f`, `agent-aa5852a29361f29bd`, `agent-a5e4b86c6eacf14c2`, `agent-a422a7ab021e2774f`, `agent-a702dec700126b5c1` merged, remove when convenient. Gold request/response files under `data/corpus3/llm_requests|llm_responses/gold_sole_commander_20261111*` (not imported into llm_calls; do not import).
  - **Next, in order:** (1) Ask usage %. Apply migration 0012 to corpus3 (backup first), run classify with `GENERAL_WAR_DATA_ROOT=data/corpus3` (offline: exports the sole-commander requests and stops), `/process-llm-batch` (Sonnet chunks), import, re-run classify. (2) `python scripts/sole_commander_symmetry.py` (`--db`) must exit 0; if the gap fires, apply verdicts per (general, war) per A3. (3) historiography-reviewer audits every superior verdict; false cuts get `sole_commander_verdict: directed` overrides (user signs off), plus ov-0701/0702 decision. (4) Refit 8 from classify, then both reviewers (BMR watch list in §44 section 11).

- **2026-11-11 second half (resume here; handover-log §44).**
  - main f7ead45, not pushed. Merged: 9bd3128 wars matched by `war_name_key` (case, dash, whitespace, alias "Byzantine–Arab" -> "Arab–Byzantine") + `scripts/merge_duplicate_wars.py`; f7ead45 cavalry-only lone-branch figures promoted with no offset (`lone_branch_offset_branches: [infantry, irregular]`, counter `promoted_lone_branch_no_offset`), BMR GO, its 5 minors fixed.
  - 98d595a: test-only fix, `test_method_none_writes_unit_aggregation_weights` now deletes the extra pooled run it commits (it made the gate runner and run-count assertions read the wrong run).
  - **Verified on main:** unit 2841, ruff, mypy 170 (at f7ead45). Integration, full suite on scratch DB `general_war_it_scratch`: 390 passed, 2 failed, 17 skipped (17 min); both failures were the test above; after the fix `test_model.py` 16/16, `test_report.py` 13/13, `test_war_aggregation_migration.py` 2/2, `test_reconcile_load.py` 20/20. Full suite not re-run after 98d595a.
  - Wars: **applied to corpus3** (user-approved): 113 -> 107 wars, 0 duplicate groups; survivors 27 (59 battles), 15 (12), 35 (15), 47 (35). No `wikidata_id` lost (nothing writes it).
  - rule_single W < 1: **user approved option A with amendments A1-A7, `w_sup` 0.25** (§44 sections 7-8). Not started: gold set, prompt, batch, code.
  - Cavalry mis-scoped sides: **ov-0705 (Vosges Roman side 25,000-30,000 engaged) and ov-0706 (Utica Caesarians 10,000 engaged) approved and in `config/overrides.yaml`** (loads 501). Yellow Bayou ("4,500 plus cavalry") and Ruspina (11,200 cavalry + "many infantrymen"): **user accepts the current figures as floors**, no code change; list both as floors in the published caveats.
  - Refit 8 watch: `promoted_lone_branch_sides` / `d_lone_branch.n_sides` drop by about 30 vs refit 7 (expected, cavalry).
  - Secrets: a verification helper once leaked the DB URL into two temp logs; both deleted. Agents running pytest must redact `Engine(...)` reprs in any log.
  - Cleanup: `agent-a3a0cbeee0f51c729` deleted. `agent-a512e2a4e3d0264a4` and `w-c3seed` untouched.
  - **Next, in order:** (1) Add Yellow Bayou and Ruspina floor caveats to the report disclosures (small, with refit 8). (2) §44: hand-label ~40-side gold set (§44 section 5), write the sole-commander classify prompt, ask usage %, batch; Sonnet implements per §44 sections 3, 6 and amendments, BMR gate; outcome-symmetry check on the batch. (3) Re-run the full integration suite on the scratch DB. (4) Refit 8 with `GENERAL_WAR_DATA_ROOT=data/corpus3`, then both reviewers.

- **2026-11-11 (first half; handover-log §43 sections 9-10).**
  - main cbb0a60, not pushed. DB access works (`DATABASE_URL` in Windows User env; agents swap DB name to `general_war_corpus3`).
  - Density measured on run 52: non-ACW p75 = 30.0 under `/(2w+1)`; user set `density_ref` 30.
  - User signed off and committed (35478b9): retypes ov-0620..0632 (Petersburg, Knoxville, Wilmington + 10 operation rows; Berlin, Gazala, Bulge, Kursk kept), ov-0700..0704 (Chester/Swift = `commander_link: none` on Beauregard). Overrides load 499. The review's "55 nested pairs" were not reproduced (6 by P361/partof); recall is low.
  - User decided: no lone-branch offset for cavalry-only sides (infantry keeps it); rule_single W < 1 goes to a design brief for BMR before any prompt/batch.
  - Density weighting implemented and merged (7f2f59a): BMR GO with changes, all fixed; unit 2812, ruff, mypy 170. Integration tests written, **not run**.
  - **Next, in order:** (1) Merge wars 27/28 (duplicate "Arab-Byzantine wars") as an override/data fix. (2) Sonnet implements the cavalry-only no-offset reconcile change, BMR gate. (3) Opus writes the rule_single W < 1 design brief, BMR reviews; then classify prompt + LLM batch (ask usage %). (4) Integration suite on a scratch DB (one at a time), incl. the new density tests. (5) Refit 8 with `GENERAL_WAR_DATA_ROOT=data/corpus3`, then both reviewers.
  - Cleanup: worktree `.claude/worktrees/agent-a3a0cbeee0f51c729` merged, remove when convenient.

- **2026-11-10 second half (resume here; handover-log §43).**
  - **DB access first:** `DATABASE_URL` is now in the Windows User env, but Postgres rejected its password; the user re-sets it with the working one. Agents read it via `os.environ` then `winreg` HKCU\Environment and swap the DB name to `general_war_corpus3`; they must not read `.claude/settings.local.json` (the classifier blocks it).
  - Density weighting design written and reviewed: `docs/handover-log/43-design-density-weighting.md`, BMR GO with changes; section 8 amendments are binding (post-hoc routing, every `reduce_draws` caller, `cmd_method`, report readers, primary war by weighted battles, within-war 90% rank intervals from draws, `scope: global|component`, `war_per_battle` stays unweighted). Not implemented.
  - Drafts awaiting sign-off: ov-0700..0704 in `docs/handover-log/43-drafts/` (Actium side 125 = Octavian's, 19,000; Chester Station/Swift Creek attribution entries **cannot apply** as drafted, options in §43 section 10; Capt. Cleaver unlink; Brice's 3,500). Lone-branch: 30 of 72 promoted sides are cavalry, most whole cavalry forces; proposal: no offset for cavalry-only.
  - rule_single: cutting a sole commander below 1 needs a model change (W < 1 on ordinary sides, remainder `mu_unattributed`); user + BMR decide before any prompt change or LLM batch (§43 section 10).
  - **Next, in order:** (1) With DB access: Haiku runs the density measurement (§43 section 9) and the Chester/Swift side check; Sonnet drafts the nested-pair and campaign retypes (brief in §43 section 10). (2) User signs off ov-0700..0704 (choose an option for Chester/Swift) and the retypes; decides the cavalry-only offset and rule_single W < 1 design. (3) Sonnet implements density weighting per §43 (worktree, tests), BMR gate on the code. (4) rule_single prompt + batch (ask usage %). (5) Integration suite on a scratch DB, then refit 8 with `GENERAL_WAR_DATA_ROOT=data/corpus3`.

- **2026-11-10 (resume here; handover-log §42).**
  - Both reviewers ran on refit 7 (reconcile 29, model 52): no inference blocker; estimates fit to write. All §41 fixes verified except Brice's Cross Roads value (lone-branch offset lifts an all-cavalry 3,500 to about 6,700).
  - **ACW bias diagnosed** (§42 section 4): not Confederate, not outnumbered-win credit; the model rates ACW generals lowest per battle. Rank comes from density x volume x rule_single credit x prior-centred components with one global replacement level (BMR M3). WW2 is low from credit splitting.
  - **Decision pending with the user** (§42 section 5): aggregation density weighting + rule_single cut (BMR C+D, ACW 17 -> 9 of top 50) vs size tiers + sub-action collapse in likelihood and sum (Hist E, 17 -> 12), plus within-component headline ranks. No implementation before the choice.
  - Data fixes found, no design choice needed (draft overrides/changes for the user): Actium side 125 archers-as-total; 55 nested parent/child battle pairs; about 20-25 campaign/operation rows; Chester Station and Swift Creek Beauregard credit; cavalry-only lone-branch offset; "Capt. Cleaver".
  - Done: records.py docstring nit (w-c3seed). Data-root code review: no CRITICAL/HIGH; follow-up fixes done in agent-a512e2a4e3d0264a4 (root-named extract hint, `report_under_root` rejects `..`/absolute, override-precedence comments, 4 new tests): unit 2569, ruff, mypy 162 clean. Ready to commit.
  - **Merged 2026-11-10 (main, not pushed):** 86b64be (w-c3seed work) and 17144d4 (data root) merged into main (31a2c67, 37e3796); no conflicts. w-c3seed's two new report gates converted to `report_under_root`; `.gitignore` ignores `data/corpus*/`. Corpus3 data moved to `data/corpus3/` (run corpus3 with `GENERAL_WAR_DATA_ROOT=data/corpus3`; the refit-7 log is `data/corpus3/logs/corpus3_refit7_20261109.log`). w-c3seed and agent-adf22892058598c5e worktrees removed, branch wip/corpus3-seed deleted (an empty `.claude/worktrees/w-c3seed` folder may remain, file lock). Kept: agent-a512e2a4e3d0264a4 worktree (merged; remove when convenient) and branch worktree-agent-adf22892058598c5e (ee1c9de, its content is in main via cherry-pick). Verified on main: unit 2773, ruff, mypy 168, overrides 481 unique; no integration run since the merge.
  - **ACW design DECIDED** (§42 section 6): density weighting of the WAR sum (d_ref 29, power 0.5, likelihood unweighted); classify-level rule_single fix with a 0.5 evaluate variant meanwhile; global plus within-war ranks; nested pairs keep sub-battles (parent retyped campaign).
  - **Next, in order:** (1) Draft the §42 data fixes as overrides/changes for sign-off: Actium side 125, 55 nested parent/child pairs, about 20-25 campaign rows, Chester Station/Swift Creek, cavalry-only lone-branch offset. (2) Design brief for density weighting + within-war ranks (bayesian-model-reviewer on the brief), Sonnet implements. (3) rule_single classify change and LLM batch (ask usage %). (4) Implement (bayesian-model-reviewer gate), integration suite on a scratch DB, then refit 8 from main with `GENERAL_WAR_DATA_ROOT=data/corpus3`.

- **2026-11-08 (resume here; handover-log §41).**
  - Both reviewers ran on run 5 / ranking run 28: no model blocker; keep n_imputations 20. Historiography found two reconcile blockers (100-troop floor drops real small sides; single-arm figures always dropped) and campaign double counting (§41 section 2).
  - User approved and added to main + w-c3seed: ov-0607 (Rovereto) and ov-0608..0616 (Mesilla unlink, Fort Sumter 85, five campaign retypes, Fredericksburg date, Fort Wagner field).
  - w-c3seed (uncommitted, all verified and reviewer-gated GO): disclosures cherry-picked from ee1c9de plus the agreement fix; override floor exemption; lone-branch promotion; per-side prior-only `d_lone_branch[k] ~ TN(log 1.5, 0.6, lower 0)` (the shared scalar was rejected: it learned from the opponent gap); reports_honoured B1 fix; overrides ov-0607..0616. Unit 2563, reconcile integration and model files pass (§41 section 3).
  - **Refit 7 DONE** 2026-11-10 04:24 (reconcile run 29, model run 52, evaluate 5/5, report gates pass; all reconcile gates green, reports_honoured 0 misses, 62 sides with prior-dominated `d_lone_branch`). Gates read; details and top 20 in §41 section 3b. Log `w-c3seed/data/logs/corpus3_refit7_20261109.log`. Pre-refit backup `data/backups/general_war_corpus3_20261109_pre_rerun7.dump`.
  - Data-root setting built in worktree agent-a512e2a4e3d0264a4 (off main), uncommitted, not code-reviewed (§41 section 5).
  - **Next, in order:** (1) Gates are read (§41 3b); run both reviewers, both briefed on the user's ACW-bias concern (§41 3c: 17 of top 50 are ACW, WW2 credit split, volume effect) (bayesian on reconcile+model, historiography on the ranking: Burnside/Beauregard/Forrest, campaign rows gone, Fort Sumter, Brice's Cross Roads). (2) Nit: records.py:465 docstring still says "shared offset". (3) Code-review the data root, merge wip/corpus3-seed and the data-root branch into main (agents/report.yaml conflict expected), move w-c3seed `data/` to `data/corpus3/`, then remove w-c3seed and agent-adf22892058598c5e with the user's OK. (4) Open items from §41 section 2 (rule_single audit and variant, PPC/accuracy gates, date-parser bug, campaign rows sweep).

- **2026-11-07 (resume here; handover-log §40).**
  - **Corpus3 reconcile run 5 converged** with opt-in `battle_effect_centred=true` (C): troops rhat 1.006, ESS 1517, 0 divergences; noise 1.134. Troop estimates written. One gate miss: reports_honoured, Rovereto 1796 Austrians (scope inversion). Draft ov-0607 awaits the user's sign-off (§40 section 5).
  - Missingness batch done: 2,495 + 66 classify answers and 1 resolve imported into corpus3.
  - **First corpus3 ranking produced** (provisional; every stage succeeded, warning-level checks failed; §40 section 5b). Outputs in w-c3seed `data/processed/report/`. Unreviewed.
  - `era_effect: none` sensitivity: noise and ratio results unchanged, era effect carries level placement (§40 section 5).
  - Report disclosures (plan C) built and reviewed in worktree `agent-adf22892058598c5e`; all report gates pass on a corpus2 copy.
  - Uncommitted: w-c3seed (reconcile work + tests), the agent worktree (report), main (`config/overrides.yaml` Dürenstein slug, footguns, docs). The user commits; suggested messages in the session's final reply.
  - **Next:** (1) bayesian-model-reviewer on reconcile run 5 and the model run, historiography-reviewer on the ranking (Burnside, Beauregard, Forrest). (2) User signs off ov-0607; then the refit: extract..report with all answers cached. (3) Data-root layout (proposal in the session reply, awaiting OK), then commit and remove w-c3seed.

- **2026-11-06 (resume here; handover-log §39).**
  - **main** is 519e60d plus uncommitted, verified fixes:
    - extract: the head noun decides equipment counts; tilde ranges are read as ranges.
    - resolve: a wikilink becomes a commander's identity only when it names the mention; link-to-item attachment, decoding and fetch-failure counting are fixed.
    - overrides: ov-0035, 0105 and 0108 retired; ov-0126 retargeted to `United Kingdom`; ov-0600..0606 added (471 entries).
    - Verified: unit 2612, ruff, mypy. Integration on scratch `general_war_endash_it`: full suite 374/0/0 before the fixes; extract/resolve/override subset 142/0/0 with them (before the tilde fix).
    - User commits; suggested messages in §39 section 1. main is ahead of origin, and the user pushes from GitHub Desktop.
  - **w-c3seed (wip/corpus3-seed, 2808819)** holds uncommitted reconcile work:
    - the Kalka override-supersede fix (reviewed);
    - opt-in nutpie low-rank adaptation;
    - tune 4000 / draws 8000;
    - ov-0600..0606 (474 entries);
    - the A+B reparameterisation: built, unit 2455, reviewer no BLOCKER/MAJOR (§39 sections 8-9). Model and recovery tests are not run yet.
  - **Reconcile run 4 FAILED ESS (160, after 6 h with low-rank)**; the user stopped it during the neutral fit. Cause, per the model reviewer: the per-era-bin battle-effect mean duplicates the era level, and `s_d` vs infobox noise trade off on single-row sides. That is model geometry, which no sampler setting fixes.
  - **Approved fix, now built:** (A) centre `zb` within era bin, a small stated prior change; (B) marginalise `d` exactly on single-row point sides. Design: `docs/handover-log/39-design-reconcile-A-B.md`.
    - The 3-seed check at 1000 tune shows ESS about 200-260 per 4000 draws, against about 10-40 before.
    - One seed had a frozen chain, from a step-size collapse in short tuning.
    - `s_b` is the weak spot.
  - **Noise gate (about 1.49-1.51 against 1.5):** the audit found it driven by contaminated multi-row sides. Overrides ov-0600..0606 approved (Yonan tilde range, Odesa totals, Dürenstein engaged, First Badajoz garrison); Ratisbon held; Ajnadayn none. They apply at **extract**, so corpus3 needs extract, resolve and classify re-run (cache-served) before the next reconcile: ask the user first.
  - **Next, in order:**
    1. Follow §39 section 9, steps 1-4:
       - add a frozen-chain diagnostic plus MINORs 1 and 4;
       - run a 3-seed scratch check at tune 4000 / draws 2000 on `general_war_c3_diag`;
       - option C (centred b) or low-rank only if `s_b` misses;
       - model/recovery tests one file at a time, plus `test_reconcile_p1_gates.py` on a scratch DB.
    2. With user OK: back up corpus3, then extract,resolve,classify,reconcile from w-c3seed (`--set seed_path=config/sources_seed_corpus3.yaml --continue-past-deferred`). Read the gates; run the reviewer and `era_effect: none`.
    3. Classify plus the 2,488 missingness requests (ask usage %).
    4. Then `GENERAL_WAR_DATA_ROOT` plus `data/corpus3/` (user OK'd the direction; show the layout before building), commit, and remove w-c3seed.
  - Footgun added: scripts import main's `pipeline` (editable install) unless `PYTHONPATH` is pinned (05-footguns.md).

- **2026-11-03 night (handover-log §38).** §37 steps 1-5 ran.
  - **main = 40172bf (not pushed):** everything is fast-forwarded into it
    (corpus3-seed, extract-endash, the overrides, the cloud extract/resolve
    fixes). Unit 2547, mypy 161 and ruff are clean. No integration test or
    corpus run on main yet.
  - **wip/corpus3-seed (w-c3seed) = 2808819,** without the cloud commits. Its
    integration suites passed (reconcile/prior_check 82, extract 51).
  - **Corpus3:** extract, resolve and classify re-ran and every override gate
    applied (467). The 26 retypes land at classify, so classify ran before
    reconcile (footgun added).
  - **Reconcile run 3 FAILED, but close.** noise 3.30 -> 1.514 (gate 1.5),
    within-battle 0.10 -> 0.76, rhat 1.58 -> 1.041, **troop ESS 130 < 400**
    (neutral fit 116). No troop estimates written; casualties written.
  - **Cause found:** ov-0103 Kalka (`troop_strength`) did not replace the
    infobox `modern_scholarly` row, so it is the worst side (span 1.5). That
    is a load-logic bug. Otherwise only 35 multi-row sides identify the
    noise.
  - **Next, in order (user-approved):**
    (a) Sonnet fixes the Kalka replacement bug in reconcile load, on
    wip/corpus3-seed, tests first, then bayesian-model-reviewer;
    (b) raise reconcile troop tune/draws for ESS;
    (c) back up, re-run reconcile on corpus3, then bayesian-model-reviewer
    and an `era_effect: none` run;
    (d) only if the noise gate still fails, source Odesa/Dürenstein/Badajoz/
    Ratisbon;
    (e) classify re-run plus the 2,488 missingness requests
    (`classify_20261103T100314Z.jsonl`); ask the user's usage % first.
  - **Before main runs extract or resolve:** see the cloud items in §38
    section 6 (retire ov-0035/0105/0108, confirm three retargets, real-article
    passage check, wikilink network fetches).
  - **Worktrees:** the user wants all four removed once corpus3 reconcile is
    done. w-c3seed's 6.2 GB data/ needs its own folder, not a merge into
    data/ (§38 section 7).

- **2026-11-03 evening (resume here; handover-log §37).** Step 1 is done. Its
  fixes are approved but not applied, and no DB writes were made.
  - **48 overrides approved by the user:** ov-0500..0524 campaign retypes
    (Kursk and Berlin stay battles, because campaign removes a battle from the
    WAR model), ov-0530..0549 troop scope and polity, ov-0550 Seelow
    `theatre_strength`, ov-0551/0552 Okinawa amphibious and dated. They are in
    `docs/handover-log/37-corpus3-contamination-overrides-approved-2026-11-03.yaml`,
    validated (467 entries load, every target matches exactly once). Not yet
    in `config/overrides.yaml`.
  - **Extract fix**, branch `wip/extract-endash` (worktree `w-endash`, from
    288eee5), uncommitted. It fixes the `{{endash}}` range glue (infobox path
    only), "with <Name>" as a detachment, and Tournai's flag `size=20px`.
    Unit 2424 passed and ruff is clean. Passage text is byte-identical across
    3304 articles, so the LLM cache stays valid. Only the 8 expected battles
    change.
  - **mypy fails on wip/corpus3-seed** at `pipeline/reconcilers/model.py:765`
    (float * None), from the era-fix commits. Fix it before the merge.
  - **Next, in order:**
    1. The user commits w-endash (message in §37) and merges it into
       wip/corpus3-seed; fix the mypy error.
    2. Paste the 48 entries into w-c3seed `config/overrides.yaml` and load-check
       them.
    3. Run the integration suite `-k "reconcile or prior_check"` (plus the
       extract tests) on a scratch DB.
    4. Back up corpus3, then re-run extract onward with `--set
       seed_path=config/sources_seed_corpus3.yaml` and
       `--continue-past-deferred`. LLM answers should all come from the cache,
       and Tournai's sides change, so classify may re-request its roles.
    5. Reconcile; all gates must pass. Then bayesian-model-reviewer (as a
       general-purpose Opus agent with the spec file) and an `era_effect:
       none` sensitivity run.
    6. Then §36 step 4 (missingness requests: ask the user's usage % first).
  - Cloud sessions need the branch pushed. The user pushes from GitHub Desktop,
    with the worktree added as a repository; the CLI credential manager does
    not work here.

Branch `wip/corpus3-seed` (worktree `.claude/worktrees/w-c3seed`, created
this session), 9f9862f: `scripts/campaign_seed.py` (+11 unit tests),
`config/sources_seed_corpus3.yaml`, ov-0101..0104 (96 entries load), crawl UA
now names the repo. Not merged.
- **User decisions 2026-10-29:** the literal P361 rule (1782 new, mostly whole
  wars: ACW 485, WWII 251) is too broad, but keep WWII, Peninsular and
  Napoleonic. Rule approved: **shared commander** (keep a candidate whose
  infobox names a wikilinked commander who is in 2+ kept battles; corpus2
  always kept). Result: 1441 new + 211 corpus2 URLs (237 battles) = 1652
  URLs. Drops: 36 no infobox, 71 no linked commander, 234 no shared
  commander. 706 of 1441 kept have no commander in corpus2. Infobox counts
  corpus2 -> corpus3: Montgomery 4->12, Zhukov 10->18, Rommel 9->13,
  Wellington 1->33, Napoleon 43->77, Khalid 14->34, Pyrrhus 3->7; commanders
  with 3+ battles 115->621. Regenerate with the script (`--pool` re-runs only
  the filter).
- **Overrides approved (user, 2026-10-29):** ov-0101 Beneventum Roman victory,
  ov-0102 Waterloo Blücher co-field (weight 0.25 kept), ov-0103 Kalka Rus'
  10k-30k, ov-0104 Torch Vichy 105,000. Yamama declined (no modern estimate).
  Twin check clean. For corpus3's first run only; corpus2 is not refitted.
  corpus2 has a sideless Beneventum shell row (battle_id 32).
- **Crawl: citations on** (user). Corpus3 runs in the w-c3seed worktree with
  its own `data/` (a real copy of `data/raw`: extract reads every file under
  the raw dir), DB `general_war_corpus3` (schema + alembic_version + llm_calls
  copied from corpus2, so corpus2's answers are cached). Log
  `data/logs/corpus3_crawl_20261030.log` (started 2026-10-30 00:20, PID
  55884; corpus2's llm_calls loaded with battle_id NULL, which is only
  metadata: 919 rows, input_hash sets equal). If it died, re-run the same
  command from the worktree; crawl_state.json resumes it. Backup
  `data/backups/general_war_corpus3_20261030_empty_with_cache.dump`.
- **Done 2026-10-30:** crawl 1652/1652 (gates pass; Vimeiro and Zornoza
  failed on wake from hibernation and came in on a re-run). Extract and
  resolve done, all LLM answers in the cache (outcome 260+58 Sonnet,
  resolve 401+92 Haiku; 45,250 passages deferred as agreed). Backups
  `..._post_crawl.dump` (before extract) and `..._post_resolve.dump`.
- **Two bugs found and fixed on the branch** (not merged):
  25d72ad extract joined Wikidata sitelinks to articles by hashing the raw
  URL, so every percent-encoded or http seed URL got a sideless Wikidata-only
  shell battle and the real row lost its Q-id (327 shells on corpus3, ~26 on
  corpus2, e.g. the Beneventum shell 32). Model never double-counted (shells
  have no sides). Fix restored the DB to post_crawl and re-ran: 1653 battles,
  1652 joined, duplicate pairs 393 -> 33. b20fb6f resolve logged unresolved
  mentions by battle name only, so battles sharing a name (Akroinon 732/740,
  Beneventum 212/214/275 BC) lost them from missing_data_log (46 mentions);
  commander links were always slug-first. Same commit: ov-0105..0108
  (user-approved) unlink "Ming"/"Ming:" (the dynasty) from four Imjin sieges.
- **Review overrides (user-approved 2026-10-30), 888c8be:** ov-0109..0141
  (historiography review: merges, namesake splits, Perryville/Polotsk/
  Rhegium/Dunkirk 1944-45 indecisive, Ammunition Hill), ov-0160..0270 (111
  more split merges), ov-0300..0474 (175 wrong Wikidata links, e.g. G. H.
  Thomas on an engraver). 419 entries; extract 46/46 and resolve 366/366
  applied. Resolve after: resolution 0.984, link rate 0.758,
  probable_duplicate_generals 8 (was 36). Backup `..._post_resolve2.dump`.
  **Follow-up (code):** 242 of ~5,700 linked rows disagreed with the
  infobox's own wikilink; resolve should use that wikilink as the identity
  signal so future corpora do not need these overrides.
- **2026-11-03 state (resume here; record in handover-log §36).** Branch
  `wip/corpus3-seed` (w-c3seed) is now 288eee5: 8f86dad ov-0102 Q-ids,
  6eb2e10 **rotated era effect** (`era_effect: rotated|legacy|none`, fixed
  sigma_e, per-bin unlabelled levels sampled as coordinates; user chose it over
  dropping e, which the model review rejected because it would shift pre-1800
  sizes toward modern levels), 8ae2b27 **campaign exclusion** (`exclude_campaigns`,
  campaign sides logged to missing_data_log), 288eee5 identified-level and
  test fixes. Not merged, not pushed. Verified: unit 2393; integration
  `-k "reconcile or prior_check"` 82 passed (at 6eb2e10, not yet re-run with
  8ae2b27); reconcile model files pass after 288eee5. **corpus2 copy**
  (`general_war_c2_erarot`, run 133): rhat 1.008, 0 div, wb gap 0.045,
  Spearman 1.000 and median |dlog| 0.002 vs run 132's reconcile, so the fix
  changes nothing on corpus2. **corpus3 reconcile run 2 FAILED** (log
  `data/logs/corpus3_reconcile2_20261102.log`, backup
  `..._20261102_pre_reconcile2.dump`, no troop estimates written; casualties
  converged): era block now fine, but the noise leaks (modern infobox sigma
  0.72 vs prior 0.22, noise ratio 3.3, s_d 0.24, within-battle slope 0.10).
  Cause, from a read-only audit (scratchpad `c3audit/audit_out.txt`): only
  66 of 2136 sides have 2+ rows and the noise is learned from them; the worst
  are contaminated: (1) WWII strategic operations not typed campaign (Battle
  of France 150k vs 3.3M, Dnieper, Caucasus, Odessa Offensive, Dukla Pass,
  Debrecen, Nikopol, Rzhev, Belgorod-Kharkov, Donbass, Smolensk op, Voronezh,
  Vyazemsky op, Oder-Neisse); (2) an extract bug that glues ranges ("c. 450500"
  Roan's Tan Yard, "550800" Glasgow; a template dash is dropped; ~82
  candidate rows); (3) sub-detachment or mixed-scope totals (Corbach "400 to 500
  with Luckner", Fort Frontenac 2635/135, First Siege of Chaves two sieges,
  Tournai "20px" side); (4) broken side labels (Croix d'Orade, Ammunition Hill).
  **User decision 2026-11-02: fix the data first, no model change yet.**
  Classify roles done (573 imported; 2 lines had corrupted hashes and re-defer).
  The older diagnosis follows.
- **2026-10-31 state.** Reconcile on corpus3 FAILED to converge
  (run 1: max_rhat 2.54, min ESS 4.8, 0 divergences, 2107 sides fail MCSE;
  log `data/logs/corpus3_reconcile1_20261030.log`), wrote no estimates. Trace
  (scratch `recon_diag/a1.log` in the session scratchpad): chains stuck in
  different modes (tau_e per-chain 0.97/0.74/0.87/1.75, m0 chain 4 at 9.26),
  i.e. multimodality, not slow mixing. Nine troop_span_guard sides are
  campaign-scale entries (Battle of France, Caucasus, Dnieper, Debrecen,
  Okinawa). A Sonnet diagnosis worker runs on scratch DB
  `general_war_corpus3_recon` (copy of corpus3 after resolve, created
  2026-10-31; drop when done) testing longer tuning / excluding campaigns.
  User chose: diagnose first, no code change before its report.
  **Diagnosis done (troops fit, scratch `recon_diag/fit.py`, logs a1-d1):**
  baseline rhat 2.54; campaigns excluded 2.14; tune 4000 2.03; campaigns
  excluded + era_effect_prior_sd 0.3 1.75 (one chain frozen); 0 divergences
  throughout. Only the global era block fails (e[era_bin], z_era, tau_e,
  a_era, g_unlabelled, g_regime, offset_bar, m0, corpus_level). **Cause:**
  the P1 side prior `_troop_side_prior` (model.py ~918) adds `e = tau_e *
  z_era`, which on unlabelled rows (96%) is not separable from `a_era*era`
  + g_unlabelled, exactly what the module docstring N3 (~line 215) says must
  not be added. Corpus2 was too small to expose it. **Proposed fix
  (untested, needs bayesian-model-reviewer):** keep one era channel, drop
  e[era] for troops when a_era is fitted (or fix a_era at 0 and keep e).
  Validate on corpus2 (rhat 1.004 baseline), then corpus3 with campaigns
  excluded (battle_type=campaign filter in load_reports, secondary).
- **Classify (partial).** `classify --continue-past-deferred` on corpus3
  wrote 3,840 requests (`data/llm_requests/classify_20261030T132012Z.jsonl`):
  1,355 command-role (do not depend on reconcile) and 2,485 missingness
  (their prompt includes whether reconcile gave the side a troop estimate,
  so answer them only AFTER reconcile converges and classify is re-run).
  Role-only file `classify_roles_20261030T132012Z.jsonl`, 91 chunks under
  `data/llm_requests/chunks/classify_roles_20261030T132012Z/`; responses in
  `data/llm_responses/classify_roles_20261030T132012Z/`: chunks 1-52 done,
  validated and imported (780 answers, 0 errors); 575 requests left
  (chunks 53-91, ~39 Sonnet chunks). Resume with `split --skip-answered` on
  the roles file, answer, validate, import. Many answers are needs_review (thin excerpts,
  equal-split "unknown" defaults); classify reviewer should check Chaeronea
  (Philip/Alexander got equal "unknown"), Napoleon-credited battles, Khalid.
  ov-0102 (Waterloo) now names Uxbridge and Bülow by Q-id (Q335133, Q63023)
  because the merges changed their linked names; uncommitted on the branch.
- Dropped 2026-10-30 (user: "drop if not needed"), dumps kept in
  `data/backups/*_20261030_before_drop.dump`: `general_war_corpus` (pilot),
  `general_war_wt_p1_corpus`, `general_war_wt_exp_corpus`.
- **Next (2026-11-03):** (a) draft fixes for the contamination above and show
  the user before building any: retype the strategic operations as campaign
  (battle_type override), a Sonnet fix for the extract dash-glue bug (then
  re-run extract onward, so ask first), troop-scope overrides for the
  mixed-scope sides; twin-check overrides. (b) integration suite on 8ae2b27.
  (c) re-run reconcile on corpus3 (backup first), then bayesian-model-reviewer
  (the agent type was not registered this session: run general-purpose Opus
  with `.claude/agents/bayesian-model-reviewer.md`), plus one `era_effect:
  none` sensitivity run. (d) classify `--continue-past-deferred`, answer the
  ~2,485 missingness requests (ask usage %), re-run classify,
  historiography-reviewer (leads in handover-log §36), then impute onward.
  Scratch DBs created this session: `general_war_c2_erarot`,
  `general_war_erarot_it`; worktrees `w-erarot`, `w-campx` (branches
  merged into wip/corpus3-seed by cherry-pick/ff); `general_war_corpus3_recon`
  from last session. Ask before dropping any.
- Earlier next list: historiography review of extract+resolve (running; leads: placeholder
  side labels "side 1"/"side 2", Jean Moreau/David Baird/Jan de Winter
  unlinked, Blücher on an Austria side, Perryville strategic coding, Rhegium,
  non-battles like Clydebank Blitz) -> user approves overrides -> re-run
  resolve if any -> reconcile -> classify (~190 Sonnet chunks: **ask the
  user's usage % first**) -> impute -> model -> evaluate -> report -> both
  reviewers -> compare with run 132 (top 20, Montgomery, Khalid, Pyrrhus,
  largest component, compression).

## 00. 2026-10-29: P1 fixes done, merged to main 490a5d1, corpus2 refit

**Merged to `main` 490a5d1 (not pushed)**: `wip/troop-p1` with 06cf2d0 (review
fixes), 8e75e0b (heavy-tail fixture at 0.99), 6e9ca4d (review follow-ups).
Verified on merged main: ruff, mypy (159 files) clean; one head d0e1f2a3b4c5;
non-model suite **2732 passed, 0 failed, 0 skipped**
(`data/logs/main_nonmodel_suite_20261029.log`). Model files at 8e75e0b/6e9ca4d:
p1_recovery 13, recovery 19 + 1 xfail, contamination 3, neutral 5 + 1 xfail,
impute_recovery 5.

Departures from the 2026-10-25 decisions, with evidence:
- **Centring (MAJOR 1) tried and reverted.** Centred `b` gave 2081 divergences
  on the main recovery corpus; centred `e` failed convergence on tau_e/e in
  recovery and contamination at 0.97-0.99. Non-centred stays; target_accept
  stays 0.99 (corpus at 0.9 had 0 divergences, but fixtures diverged at 0.97;
  the lead kept 0.99 to protect corpus2's 0-divergence write gate).
- **Cross-side learning (MAJOR 2): no cut.** Corpus copy, P1 vs
  `side_prior_independent`: unlabelled 0.00, staff_return 0.40, ancient_claim
  0.09 prior sd (threshold 0.5). Leak fixture: P1 cross-side pass-through
  0.44 vs prior-implied s_b^2/(s_b^2+s_d^2) 0.73 (xfail, measured);
  independent cross-side -0.11. Model reviewer: no BLOCKER/MAJOR; a cut would
  be worse. Re-raise only if a regime moves > 0.5 prior sd on corpus2.
- Casualties were sampled at nu floor 3 since P1; now back to 2, so casualty
  results move vs the last corpus2 run for that reason alone.
- TODO (reviewer, optional): scale-mixture battle effect to lower target_accept.

Corpus2 refit (backup `data/backups/general_war_corpus2_20261029_pre_p1_refit.dump`),
from `main` 490a5d1, `--continue-past-deferred`, logs `data/logs/refit20261029_*`:
extract (36/36 overrides, 237 battles, 422 sides), resolve (4 saved + 2 new
Haiku answers: Stalin at Berlin -> Q855, Wöhler -> Q64794; 50/50 links; warning
duplicate generals 6), reconcile (0 divergences, rhat 1.004, wb gap 0.045),
classify (25 saved + 2 new Sonnet answers: Gazala, Walaja), impute 110
(kept-pair 0.643), model 132 (0 div, rhat 1.003), evaluate 5/5 (held-out
0.780, Brier 0.164), report (93 headline). **Both reviewers: no blocker for an
internal reading; not publishable.** Compression fixed (reconcile wb 0.60 ->
0.63, impute 0.43 -> 0.64). Khalid #4 3.71 (small-sample, unbroken wins vs
one-off opponents); Pyrrhus #14 0.70, driven by Beneventum coded indecisive.
**Read handover-log §35**: record, and the open list (Beneventum outcome
override, Waterloo Blücher role, Yamama/Kalka figures, §30 subordinate MAJOR).
Next: those overrides (draft, user signs off), then corpus3 (decision 4).
Cleanup 2026-10-29: all `.claude/worktrees/*` removed (branches kept; only
`wip/noise-exp` is unmerged) and old session scratchpads deleted. The 26
scratch DBs (everything but `general_war` and `general_war_corpus2`) are
still there: the user asked to drop them, the permission classifier blocked
DROP DATABASE, so the user drops them or allows it.

## 0. In flight (2026-10-25): P1 validated on a corpus copy, NOT merged

**Read handover-log §34 first.** `wip/troop-p1` at 07f529c (P1 + troop-scope
+ 39 approved overrides + manual_entry bias pin). On a corpus copy, the base
(noise 0.22/0.40) passes every reconcile error gate. wb 0.63, implied
reliability 0.67, impute kept-pair 0.67 (corpus2 had 0.60 / 0.43). The ranking
barely moves between noise 0.22 and a free prior. Khalid #4 and Pyrrhus #14
are unchanged; their cause is the §29 ancient figures, which P1 does not
address.

**User decisions, 2026-10-25 (all as recommended):**
1. **P1 approved at noise 0.22 / 0.40** as the default. Disclose the
   sensitivity table (§34) with the ranking.
2. **All three model-review MAJORs are fixed before the corpus2 refit:**
   - (a) centred `e` (ZeroSumNormal sigma=tau_e) and a centred battle
     effect, with zd non-centred; re-measure divergences at target_accept 0.9;
   - (b) store the g_regime posteriors (mean, sd, prior sd) in diagnostics,
     then measure cross-side learning per regime against an independent-sides
     fit; cut in two stages if any regime moves by more than 0.5 prior sd from
     across sides; replace the Gaugamela `abs < 0.25` test with a direct leak
     test;
   - (c) tests/model/conftest.py draws `is_ancient` per battle.
3. **The five python-review MEDIUMs are fixed in the same pass,** before the
   merge. Restore the casualty `student_t_nu_floor` to 2 (casualty-prefixed),
   so casualties are unchanged.
4. **Corpus3 waits until after the corpus2 refit,** one corpus change at a
   time.

Order: fixes on `wip/troop-p1` (tests first) -> P1 model tests plus a re-run
of the base reconcile on `general_war_wt_p1_corpus` (expect wb about 0.63,
0 divergences) -> both reviewers -> full non-model suite -> merge to main
(no suite running on the main checkout) -> back up corpus2 -> refit corpus2
in stage order with `--continue-past-deferred` -> both reviewers -> report.

Classify on corpus2 will need the same 25 Sonnet answers; they're in
`.claude/worktrees/w-p1run/data/llm_responses/classify_20261024T142520Z/`.
Re-import them with `python -m scripts.llm_offline import --dir ...` against
corpus2. The 4 resolve answers are in `.../resolve_20261024T134330Z/`.

Scratch DBs, all from this session: `general_war_wt_p1`, `general_war_wt_scope`,
`general_war_wt_p1_corpus`, `general_war_wt_p1_s015`, `general_war_wt_p1_s030`
and `general_war_wt_p1_sfree`. Ask the user before dropping any of them.

Worktrees, also from this session: `w-p1`, `w-scope`, `w-p1run`, `w-s015`,
`w-s030` and `w-sfree`. Each has a data/raw junction; remove it with
`cmd /c rmdir` before `git worktree remove`.

The 2026-10-22/23 notes below are kept for the record.

## 0a. Earlier (2026-10-22): workstream A, troop numbers

Approved design and user decisions: `docs/handover/07-next-sessions-plan.md`
"A: approved design (2026-10-22)"; diagnosis: handover-log §31.
- **Merged to `main` (83cb0b7, not pushed):** extract keeps labelled modern
  estimates (supersede rule in reconcile load), scope wording (`population`
  scope, deployed/total/phase rules). Code + DB review, two fix rounds; suite
  2476 passed 0 skipped on the branch. Not yet run on `general_war_corpus2`.
- **`wip/troop-recon` (0c0cb98, worktree `w-recon`):** informative noise
  prior, recovery gates, reconcile exports per-side likelihood, impute uses it
  (no weak sides with a point report). Suite 2446 passed. **It fails every
  recovery gate on the corpus**, and so did all four noise variants in the
  experiment (worktree `w-exp`, branch `wip/noise-exp` = recon + main, DB
  `general_war_wt_exp_corpus`). Do not merge it as is.
- **2026-10-23 session: the user approved all four as recommended** (P1; new
  wb gate; historiography-drafted `troop_strength` overrides + span guard,
  drafts shown to the user first; explicit level anchor = unmarked post-1800
  figures at face value, g_unlabelled and a_era zero there) and Phase 2b
  ov-0055..0081, 0085, 0086 (0072..0074 retargeted to the Jena/Auerstedt
  children); ov-0082..0084, 0087, 0088 held. Plan:
  `C:\Users\LeeMo\.claude\plans\pasted-content-id-ce35-resume-the-synthetic-scone.md`.
  Branches: `wip/troop-p1` (worktree `w-p1`, recon + main, P1 model, DB
  `general_war_wt_p1`), `wip/troop-scope` (worktree `w-scope`, from p1, the
  override kind + span guard, DB `general_war_wt_scope`).
- **Corpus widening (user, 2026-10-23):** the corpus is Arsht's 22 generals'
  battles (`config/sources_seed_arsht.yaml`), so anyone outside that roster
  (Montgomery: only Alam el Halfa, 2nd Alamein, Bulge, Overlord) is missing
  most battles. Decision: **complete the campaigns** (every battle sharing a
  Wikidata `P361` parent with a corpus battle, frozen into a seed file), into
  a new `general_war_corpus3`, **after P1 is validated** on corpus2. Size
  measurement in progress (scratchpad `campaigns\`).
- `wip/troop-scope` done (1c5c213): `troop_strength` kind + span guard; suite
  2630 passed, 1 failed (hard-coded check count, fixed, file re-run green;
  full suite not re-run). Approved entries staged in
  `docs/handover-log/33-troop-strength-drafts-approved-2026-10-23.yaml`.
  Override rows share source type `manual_entry`: ask the model reviewer
  whether that type's bias term should be pinned.
- Decisions that were asked (kept for the record):
  1. Approve design P1: side prior with era means plus a shared battle effect
     (opposing armies' reported sizes correlate at 0.80), Normal likelihood,
     noise LogNormal(log 0.22, 0.2) / ancient (log 0.40, 0.2), no
     sigma_round/sigma_est for troops, mixed-predictive PPC. Ranked
     alternatives in §32.
  2. Accept that the wb >= 0.8 gate was wrong: a calibrated model shrinks
     reported force ratios by their reliability (~0.6; Kursk 2.45:1 to
     1.91:1). The gate becomes "wb consistent with model-implied reliability".
     This partly reverses the original goal (less compression), on purpose.
  3. Overrides for ~9 scope-conflated sides (Yom Kippur Egypt, Six-Day UAR,
     Lebanon 1982 Israel, Toulon royalists, Stalingrad x2, Smolensk x2; check
     Torch US, Hohenfriedberg), drafted by historiography-reviewer, plus a
     span guard (> log 1.0 warn, > 2.0 error).
  4. The level anchor (HIGH): g_unlabelled moves -0.13..-0.34 with era means,
     shifting published head counts 1.1-1.4x; tighter prior or explicit anchor.
  Then: implement P1 on a fresh branch from `wip/troop-recon` + main, the
  sensitivity runs (noise median 0.15/0.22/0.30/free), and only then the
  refit. Failing-first evidence was not collected for `wip/troop-recon`.
- **Merged to `main` (c6c530f): Jena-Auerstedt split** (`battle_split`
  override ov-0089, children `...#jena` and `...#auerstedt`; ov-0029/0030
  removed as moot; 53 entries). Code review plus fixes; two extract runs on a
  corpus copy identical. **Verified on merged `main` c6c530f, 2026-10-23:**
  non-model suite 2518 passed, 0 failed, 0 skipped
  (`data/logs/main_nonmodel_suite_20261023.log`); ruff, mypy (157 files)
  clean; one head d0e1f2a3b4c5. Model tests not run. Neither merged change has
  been run on `general_war_corpus2` yet (the refit waits for the redesign).
  The §29 drafts for Jena-Auerstedt (Schmettau, Hohenlohe, Kalckreuth) must
  target the child slugs.
- Backup before any of this: `data/backups/general_war_corpus2_20261022_pre_troopfix.dump`.
  Scratch DBs this session: `general_war_wt_{troop,troop_corpus,recon,
  recon_corpus,jena,jena_corpus,exp_corpus}`.
- Then: refit corpus2 from extract in order, both reviewers, report Khalid,
  Pyrrhus and force-ratio compression before (reconcile 0.60, impute 0.43).
- TODO to file: the generic "(<Adjective> sources)" ancient_claim rule would
  tag WWII "(German sources)"; no corpus hit today (only a naval row).

## 1. Current state

- **`main`** (74068f8, not pushed) holds every stage, Phase 1, and **Phase 2**:
  `config/overrides.yaml` (54 cited entries the user approved), the loader
  `pipeline/overrides.py`, the `overrides_applied` gate on extract, resolve and
  classify, and migration `d0e1f2a3b4c5` (`battle_type_source = 'manual'`).
  Each branch had code and DB review. Last verified on 2e31821 with the 54
  entries in place: non-model suite **2384 passed + 2 stale tests fixed**
  (`data/logs/main_nonmodel_suite_20261018a.log`; the two then passed in their
  file, the full suite was not re-run after), ruff and mypy clean, one Alembic
  head `d0e1f2a3b4c5`. 74068f8 adds only the unlabelled-entity fix (unit and
  resolve integration tests passed). Model test files not run this session.
- **Corpus** `general_war_corpus2` (236 battles, 420 sides), migrated to
  `d0e1f2a3b4c5`. Refit 2026-10-18: extract (23/23 overrides; its 14,705
  passage requests stay unanswered by the user's 2026-10-14 call, so its gates
  are always skipped), resolve (25/25, every gate passes, warning
  probable_duplicate_generals 6), reconcile run 84 (converged; same three
  warnings), classify (6/6, every gate passes; 18 batch answers imported).
  Impute run 85 failed ESS (302, tau_p ridge with the Soviet Union offset);
  `mcmc_samples` doubled to 4000 (user decision) and run 86 passes every gate
  (rhat 1.006, ESS 685). Model run 108 (rounds 87-106, rhat 1.003, ESS 2038),
  evaluate 5/5 gates (held-out 0.751, Brier 0.176), report written (89
  headline, 643 under-determined). Warnings: PPC category, FMI (Zhukov),
  circularity gap 0.224, 41 of top 50 outside the largest component. Both
  reviewers: no blocker, internal reading only (see §7).
- Backups: `data/backups/general_war_corpus2_20261018_pre_phase2.dump` (before
  this refit), `..._20261017_pre_phase1.dump`.

**Verify before trusting this file:**

```bash
export DATABASE_URL="postgresql+psycopg://general_war:general_war@127.0.0.1:5432/general_war"
ruff check pipeline/ tests/ scripts/ alembic/   # expect: All checks passed
python -m mypy pipeline/                         # expect: Success, 156 source files
python -m pytest tests/ -q -m "not live and not model"   # expect: 0 failed, 0 skipped (~2390)
PYTHONIOENCODING=utf-8 alembic heads             # expect: one head, d0e1f2a3b4c5
python -m pytest tests/model/<file>.py -m model  # one file per command; ~30 min in total
```

Without `DATABASE_URL` the integration tests skip rather than fail. **Any skip
under that marker means the database half is untested.** Live tests are gated
on `GENERAL_WAR_LIVE_CRAWL=1` / `GENERAL_WAR_LIVE_LLM=1`. The `asyncio_mode`
warning is expected (pytest-asyncio declared, not installed, on purpose).

## 6. What is missing

- The extraction gold set (`tests/fixtures/gold/` for `/extraction-eval`).
- Everything open in `docs/todo/` (index `TODO.md`).

## 7. Next steps, in order

The Phase 2 refit is done and reviewed (handover-log §29 historiography,
§30 Bayesian): no blocker, readable internally with caveats, **not
publishable**. **The plan is `docs/handover/07-next-sessions-plan.md`; read
it before starting.** Nothing in it has been started. In order:
1. **A. Troop numbers** (next session; its prompt is in the plan): keep
   labelled modern estimates in extract, read scope wording, then have the
   model reviewer diagnose reconcile's ratio compression and impute's
   weak-side rule before any change; Jena-Auerstedt is a user design call.
2. **B. Phase 2b overrides**: the user reads the 34 drafts (handover-log §29
   section 4; the plan has a review table with the calls to make); build in
   only what is signed off, after a twin check. Fold into A's refit.
3. **C. Report disclosures and a data-coverage figure set** (designed in the
   plan; report stage only, can run beside A).
4. **D.** The planned TODO fixes (polity map, era bin, resolver age window,
   PPC pooling, end-to-end test, named check), listed in the plan and filed in
   `docs/todo/`.

User decisions, 2026-10-18: keep the headline rule (`min_battles: 3`) and
disclose that WAR is side performance shared by weight; impute
`mcmc_samples` 4000; the 54 entries as drafted, with Borodino a French
pyrrhic win, per-battle Scipio links instead of the merge, Waterloo,
Austerlitz and Bautzen relabelled as coalitions, Kasserine attribution, and
Anderson linked (plus the Torch link added after review). The README now
carries the methodology and the provisional findings; keep it in step.
Open questions and the Phase 1 and 2 records: `07-record.md`,
`07-phase2-overrides-design.md`.

User decisions, 2026-10-17: build the overrides design **as written**; a
death-only or century-precision lifespan window stays generous and its
namesake cases (Philippikos Bardanes at Ajnadayn) go in the overrides file,
not a code change; **do not push** `main` until the refit is reviewed. This
session's worktrees, `wip/*` branches and scratch databases are removed;
older scratch databases from earlier sessions remain (`general_war_wt_{orch,
crawl,extract,resolve,classify,reconcile,model,infra}`, `general_war_p1`,
`_p23`, `_p4`, `_ci_repro`, `general_war_corpus`): ask before dropping.

Say explicitly what was and was not verified against a database.

## 10. Honest status

Built and verified against a real Postgres: every stage, through the CLI on the
real corpus, extract to report (2026-10-18 on `main` 5a0d27a, with the 54
Phase 2 overrides applied and every override gate passing), LLM batches
answered offline and served from the cache. Recovery suites pass on synthetic
data (not re-run this session).

Model run 108 is the first reviewed ranking. Both reviewers found no blocker
but it is **internal only**: ranks 1-15 rest on their own data; ranks 16-89
are mostly subordinates whose WAR is their leader's side performance; Khalid
(#4) and Pyrrhus (#14) rest on inflated ancient troop figures that extract
let survive; cross-era placement is assumed (41 of the top 50 outside the
largest component); report.md lacks the required disclosures. The corpus data
(troop figures, coverage) is the binding constraint; the headline rule stays by
the user's call and is disclosed. The 2026-10-14 and run-79 numbers must not
be cited.

Not proven: a publishable ranking from any corpus, any billed API call, CI on
the current `main` (`origin` exists; never checked), gate thresholds beyond
fixtures and this corpus. The gold sets are agent-built and unreviewed.

## Map: open only what the task needs

| Need | File (`docs/handover/`) |
|---|---|
| Env: Postgres, Python, `.env`, compiler | `02-environment.md` |
| Before writing code: `pipeline/llm`, gates, stage contract, schema changes | `03-read-before-writing-code.md` |
| Classes of past bugs (read before trusting a green suite) | `04-the-lesson.md` |
| Footguns (worktrees, DB use, Windows, hibernation, stage order) | `05-footguns.md` |
| Fixes A-E, Phase 1 record, review findings, open decisions | `07-record.md` |
| Phase 2 overrides design and build record | `07-phase2-overrides-design.md` |
| **Plan for the next sessions** (A troop numbers with its prompt, B Phase 2b review, C report disclosures and figures, D TODO fixes) | `07-next-sessions-plan.md` |
| Reviewer agents, slash commands, inspector | `08-project-tooling.md` |
| Standing design per stage: crawl, extract, resolve, LLM routing, Arsht set, reconcile, classify, impute, model, evaluate, report | `9.1-crawl.md` ... `9.11-report.md` |
