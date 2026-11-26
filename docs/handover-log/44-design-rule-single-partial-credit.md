# §44. Design: partial credit for sole-listed superiors (rule_single W < 1)

Status: **design brief, for bayesian-model-reviewer, then the user.** No
prompt change, LLM batch or code until both have signed off (§43 section 10).
Also in this section: the wars de-duplication (section 9).

## 1. Problem

`classify_side_roles` (pipeline/classifiers/roles.py ~420) gives a side's only
listed commander `field_commander`, weight 1.0, method `rule_single`, with no
evidence check. When the sole listed name is a department or theatre commander
above an unnamed field commander (Beauregard at Charleston and Bermuda Hundred
actions, Burnside at Fort Sanders), he takes the whole side's credit. §41/§42:
72-94% of Forrest/Beauregard/Burnside xWAR is rule_single; 74% of the ACW
top-50 xWAR is rule_single against 53% elsewhere; about 1,000+ rule_single
sides in corpus3. `rule_single_half` (a blanket x0.5 on the aggregation weight)
is a sensitivity variant, not a fix: it also halves Hannibal at Cannae.

Today a sole commander cannot be cut below 1: `validate_side` requires weights
summing to 1 and `_classify_side` (pipeline/modelers/design.py ~198)
renormalises every named side to 1. Only merged camps carry a named share
W < 1, the rest a latent component.

## 2. Options

| | What it does | Model change | Skill estimate | WAR |
|---|---|---|---|---|
| A (recommended) | Superior-only side: named weight `w_sup`, remainder `1 - w_sup` a latent share | yes, small (reuse the camp path) | outcome informs his skill with leverage `w_sup` | attenuated through the score, credited to him alone |
| B | Post-hoc only: aggregation weight x `w_sup` on those entries (like `rule_single_half`, but targeted) | none | full leverage: his skill absorbs an outcome he did not direct | scaled linearly |
| C | Superior-only side becomes unattributed (W = 0) | none (method maps to the existing unattributed kind) | no information | none |

C is A with `w_sup = 0`, so A's implementation covers C as a variant. B is
the cheapest but leaves the likelihood wrong: the battle still moves his skill
as if he commanded it, and that skill then feeds every other battle's WAR.
A puts the correction where the error is.

## 3. Design A

**3.1 Classify (data).** Route only sides that `classify_side_roles` would
mark `rule_single` to the classify LLM (Sonnet, `command_role_prompt`
extended, or a new `sole_commander_prompt` in agents/classify.yaml) with one
narrow question about the listed commander. JSON output:

```json
{"tactical_role": "directed" | "superior_not_directing" | "unclear",
 "field_commander_named_in_text": "<name or null>",
 "evidence": "<short quote from the article>",
 "confidence": 0.0}
```

Asymmetric burden: `superior_not_directing` needs explicit textual evidence
that someone else commanded on the field or that he was absent (department,
theatre or army-group commander, "under the overall command of"). An army
commander present on the field is `directed`. No evidence either way is
`unclear`.

Mapping to `battle_commanders`:
- `directed`: weight 1.0, method `rule_single` (unchanged).
- `unclear`: weight 1.0, method `rule_single_unclear` (so variants can target it).
- `superior_not_directing`: the existing superior `command_role` value (check
  the vocabulary in agents/classify.yaml), weight `w_sup`, method
  `superior_partial`.

`validate_side` gains one exemption: a side whose only positive-weight row has
method `superior_partial` may sum to `w_sup` (0 <= w_sup < 1). Every other side
keeps the sum-to-1 rule. Overrides (`config/overrides.yaml`) can set the
category by hand; ov-0701/0702 (Chester Station, Swift Creek, currently
`commander_link: none`) become `superior_partial` entries once this lands.

The weight stored is the classify default `w_sup`; the model reads it as data
(CLAUDE.md: weights are fixed data). Variants change it in the design, not in
the DB (3.3).

**3.2 Model design.** In `_classify_side`: if the side's positive-weight rows
are exactly one commander with method `superior_partial`, return
`_ResolvedSide(KIND_NAMED, ((gid, w_sup),), deviation=0,
latent share 1 - w_sup, methods=("superior_partial",))` instead of
renormalising. With `w_sup = 0` it returns the latent kind with share 1.
Everything downstream already handles a named side with a latent share,
because merged camps produce exactly this shape:

- model.py: `S = w_sup skill_g + (1 - w_sup)(mu_r + sigma_skill z_side)`,
  `z_side` one per such side (about +1,000 latent sides).
- war.py: `S_rep = S - w_sup skill_g + w_sup s_rep`, so the side value is the
  effect of `w_sup (skill_g - s_rep)` on the expected score; the commander's
  contribution is `w_i / W = 1` times that value. Credit is attenuated once,
  through the score; no second multiplication.
- Camps: a `superior_partial` member contributes `share * w_sup` named and
  `share * (1 - w_sup)` latent. `_merge_camp` today adds latent share only for
  wholly unknown/unattributed members, so it must also add a named member's
  own latent share times its camp share.
- Aggregation (§43): `a_e` multiplies the entry as before; `rule_single_scale`
  applies to `rule_single` only, not `superior_partial`.

**3.3 Config and variants.** `w_sup` lives in the model config (design params,
`config/model_default.yaml`) as well as classify, so refit variants can move
it without a re-classify: the design overrides the stored weight of
`superior_partial` rows with `design_params.superior_weight`. Default 0.25.
Variants: `superior_zero` (C, w = 0), `superior_half` (0.5),
`superior_unclear_too` (`rule_single_unclear` also gets `w_sup`).

**3.4 Report and gates.** Disclose counts by method (directed / unclear /
superior_partial) per era; new `ModelCounts.sides_superior_partial`; the
explorer shows the method on each entry. The coverage gate's credited-sides
recount (§40) must count a `superior_partial` side as credited.

## 4. Questions for the reviewer

1. Which latent mean for the remainder: `mu_unattributed` (shared with
   default-split sides, whose named-but-unweighted generals are a different
   population), `mu_unknown` (anonymous commanders: closest to an unnamed
   subordinate), or a new `mu_subordinate`? Recommendation: `mu_unknown`,
   with `mu_subordinate` only if the reviewer sees a reason not to share.
2. `w_sup = 0.25`: defensible default? A superior who planned the operation
   gets some credit; 0 and 0.5 bracket it as variants.
3. About 1,000 extra `z_side` parameters scaled by `0.75 sigma_skill`: any
   sampling concern (funnel, nutpie step size) beyond the camps' existing ones?
4. Is the asymmetric burden (default `directed` without evidence) the right
   prior, given §42 found the bias concentrated in ACW sub-actions? The
   alternative routes `unclear` to `w_sup` by default.
5. Selection: the classifier sees the article text, which reflects the
   outcome. Does that leak outcome into the weight more than the camp shares
   already do (design.py docstring rule 4 disclosure)?
6. Does B remain worth shipping as a sensitivity comparator?

## 5. Acceptance before the batch

- Gold set: hand-label about 40 rule_single sides (Beauregard Charleston and
  Bermuda Hundred actions, Burnside Fort Sanders, Forrest raids, Napoleon,
  Hannibal, Yi Sun-sin, WW2 sole-listed corps commanders) via
  `/extraction-eval`. Target: precision of `superior_not_directing` >= 0.9
  (a false cut is worse than a missed one).
- Then ask the user for usage % and run the batch (`/process-llm-batch`).

## 6. Code (Sonnet, worktree, after sign-off)

Files: pipeline/classifiers/roles.py (`validate_side` exemption, routing),
pipeline/classifiers/ (LLM request/response for the new question),
agents/classify.yaml (prompt), pipeline/modelers/design.py (`_classify_side`,
`_merge_camp`, `superior_weight`), pipeline/modelers/records.py (counts),
config, evaluators variants, report disclosure. Tests: a superior_partial side
gives W = w_sup and latent share 1 - w_sup; w = 0 gives a latent side; camp
member; WAR contributions of the side sum to the side value; `validate_side`
still rejects a non-superior side that sums below 1. BMR gate on the code.

## 7. Review: bayesian-model-reviewer, GO with changes (2026-11-11)

Verified against code: today every named side renormalises to 1
(design.py:205-213); xWAR is attenuated once (`rep_score = S - named + W s_rep`,
war.py:162-166; contributions `w_i/W` = 1, war.py:190); the latent term is as
described (model.py:248-264); `a_e` is per battle, unaffected. Realised WAR
does **not** sum to the side value: `realised_entry = w luck + (w/W) xwar`
(war.py:197-199), the existing camp convention. Ranking: A > C > B.

Findings (all accepted; binding amendments below):
1. MAJOR: sharing `mu_unknown` lets ~1,000 subordinate sides dominate a mean
   fitted on obscure, defeat-heavy anonymous sides (handover-log 30), moving
   every WAR against an anonymous opponent and the `corr_with_mu_unknown`
   diagnostic. Use a new `mu_subordinate`.
2. MAJOR: a new `rule_single_unclear` method string silently drops unclear
   sides from every exact `"rule_single"` match: aggregation.py:252-255,
   coverage.py:82-83, coverage_check.py:57, coverage_panels.py:40,
   disclosures.py:268-272, explorer colours. Breaks §41/§42 comparability.
3. MAJOR: outcome leakage. Narrative blame ("under Beauregard's overall
   command, X was routed") can make `superior_not_directing` likelier on
   defeats, so superiors shed losses and keep wins: inflating the very
   generals targeted. Stronger than the camp-share leak; CV of A vs baseline
   is optimistic.
4. MAJOR: the classify gate `attribution_weights_sum` (agents/classify.yaml
   ~315-325, |sum - 1| > 0.15, threshold < 50) would fire on ~1,000 sides.
5. MINOR: w = 0 path: `_classify_side` filters positive weights first, so a
   0-weight row becomes unknown before any method check; with w = 0 a battle
   against another latent side is excluded (design.py:417) and generals can
   leave `general_ids`: battle set and replacement population change.
6. MINOR: generals credited only via `superior_partial` stay in the
   replacement set (war.py:96) with near-prior skills, nudging p40: report
   the count.
7. MINOR: no generic "superior" role; enum has `theatre_commander`,
   `supreme_commander` (schema.sql:33-41).
8. MINOR: "weights sum to one" in design.py:25-31, model.py:13-14, war.py:9.

Answers: Q1 new `mu_subordinate` ~ N(0, `mu_unknown_sd`), a diagnostic too
(rises if `w_sup` is too low). Q2 0.25 defensible (inside the classify
few-shot calibration: Octavian 0.15, Batu 0.35, Eurybiades 0.4). Q3 no new
sampling concern (non-centred, one battle each); watch rhat of the mu_* and
their correlation with `beta_def`. Q4 keep the asymmetric burden. Q5 yes, it
leaks more (finding 3). Q6 drop B as a likelihood alternative; retarget
`rule_single_half` to the directed + unclear set as the post-hoc comparator; C
ships as `superior_zero`.

**Binding amendments** (supersede sections 3-6 where they conflict):
- A1. Remainder uses `mu_subordinate`: a third share field through
  `_ResolvedSide`, `_merge_camp`, `ModelDesign`, model.py, the side-score
  assembly and `extract_draws`, checks.py:404-412 prior predictive,
  `variants._CLOSE_FIELDS`, pool and summarise; one `z_side` per side scaled
  by the total latent share.
- A2. Directed and unclear sides both keep `attribution_method = rule_single`;
  the verdict is stored separately (new column `sole_commander_verdict` or
  equivalent, migration). If a method string is ever added, one
  `RULE_SINGLE_METHODS` constant used at every site in finding 2.
- A3. Outcome-symmetry check on the gold set and the full batch: rate of
  `superior_not_directing` on wins vs losses, per era. Gap > 10 points: apply
  the verdict per (general, war or department) to all his sole-listed sides
  instead of per battle. Add a sentence to the design.py rule 4 disclosure;
  state that CV of A vs baseline is optimistic.
- A4. Exempt `superior_partial` sides from `attribution_weights_sum`.
- A5. `_classify_side` detects `superior_partial` by method on all rows
  (including zero weight) before the positive-weight filter, applies
  `design_params.superior_weight`, deviation 0; w = 0 routes to
  `mu_subordinate`, not unknown. superior_* are refit variants. Disclose the
  battle-set change under w = 0.
- A6. Tests: xWAR contributions sum to `xwar_side`; realised sum to
  `W luck + xwar_side`; camp member latent share = share (1 - w_sup);
  `rule_single_half` still touches unclear sides.
- A7. `command_role = theatre_commander`, rank 0. Report the count of
  generals credited only through `superior_partial`. Update the three
  docstrings (finding 8).

## 8. Decisions (user, 2026-11-11)

- Option A with the binding amendments A1-A7 (section 7). `w_sup` default
  0.25; variants `superior_zero` (0), `superior_half` (0.5),
  `superior_unclear_too`.
- Next: hand-label a ~40-side gold set (section 5) via `/extraction-eval`,
  write the classify prompt, ask the user's usage % before the ~1,000-side
  batch; Sonnet implements per sections 3 and 6 as amended, BMR gate on the
  code.
- Wars `--apply` on corpus3 approved (section 9). The four mis-scoped
  cavalry sides (Yellow Bayou, Utica, Vosges, Ruspina) get drafted overrides
  for sign-off (`43-drafts/cavalry_misscoped_draft_ov0705.yaml`).

## 9. Wars de-duplication (2026-11-11)

Extract links wars by exact name, so case/dash variants became separate
`wars` rows. corpus3 has five groups: 27/28/91/109 (Arab–Byzantine wars, also
"Byzantine–Arab Wars"), 15/44 (Axis–Soviet War), 35/50 (Caesar's civil war),
47/67 (Japanese invasions of Korea). Only `battles.war_id` and
`campaigns.war_id` reference `wars`. A data-only merge would not survive a
re-run of extract (the exact lookup would recreate the variants), so the fix is
a `war_name_key` normaliser in pipeline/extractors/wars.py used by the war
lookup, plus `scripts/merge_duplicate_wars.py` (dry run by default) for the
existing rows. Must be applied before refit 8 (§43 section 9).

## 10. Gold set and prompt eval (2026-11-11, late)

- Prompt: `sole_commander_prompt` in agents/classify.yaml (034949d), fictional
  worked examples so no gold battle leaks in; outcome-neutral instruction.
- Gold set: `tests/fixtures/gold/sole_commander/` (883c650), 51 sides:
  Beauregard 7, Burnside 4, Forrest 6, Napoleon 5, Hannibal 4, WW2 5, other 8,
  plus 12 likely-superior picks (ACW department commanders, WW2 front/army-group
  commanders, sovereigns). No Yi Sun-sin sole-listed side exists in corpus3.
  Labels written blind to outcome (`outcomes.jsonl` kept separate):
  `label` = what the excerpt supports, `acceptable` = tolerable answers,
  `history` = best historical judgement. Text positives: 2 (Swift Creek,
  Konev at Seydlitz); history-only positives: 4 more (excerpts too thin).
- Eval (Sonnet llm-batch-workers, request file
  `data/corpus3/llm_requests/gold_sole_commander_20261111.jsonl`, not imported
  into llm_calls): 50/51 within `acceptable`, 43 exact. After the precision
  guard (confidence >= 0.6, evidence non-empty) one cut: Burnside at Blue Springs
  (0.65, "Carter approached Blue Springs in force"): right on the excerpt, wrong
  on history (he was on the field). Prairie D'Ane ("overall command of Price")
  answered superior at 0.55, blocked by the guard. Recall on text positives 0/2
  (both answered unclear). Precision >= 0.9 cannot be shown with one predicted
  cut. The prompt is very conservative.
- A3 symmetry on gold (`scripts/sole_commander_symmetry.py` gold mode): the one
  cut is on a win, none on losses; no gap signal (no power either).
- **User decision:** keep the prompt; run the ~1,000-side batch next session;
  historiography-reviewer audits EVERY superior_not_directing verdict before
  refit 8 (false cuts get a `directed` override via the new
  `sole_commander_verdict` attribution field); A3 check in `--db` mode must exit 0.

## 11. Code (2026-11-11, late)

- Classify half 6c2ec3e, model half 4a60851, merged 1238b29 / 842caef; reviewer
  fixes a654c09 (merge 52f4253). Migration 0012 adds
  `battle_commanders.sole_commander_verdict` (not yet applied to corpus3).
- bayesian-model-reviewer on the code: **GO with changes**, no blocker. MAJOR:
  no A3 tool (fixed: `scripts/sole_commander_symmetry.py`, `--db` default,
  exit 1 on |gap| > 10 pts in any era with >= 20 routed sides or overall).
  MINORs fixed: `_equal_side` leaves superior_partial rows alone; test that
  classify `superior_weight` == model `design.superior_weight`; weight-0
  superior override passes `validate_side`; `superior_unclear_too` also takes
  `manual` + unclear; camp xWAR property test; stale docstrings.
- Config key is `design.superior_weight` (not `design_params.`).
- Draft for sign-off: `docs/handover-log/44-drafts/ov0701_0702_superior.yaml`
  (Chester Station / Swift Creek as superior_not_directing instead of
  `commander_link: none`; needs the old entries removed and resolve re-run).
- Refit 8 watch: rhat of mu_unknown / mu_unattributed / mu_subordinate,
  `corr_with_mu_subordinate` vs beta_def; mu_subordinate drifting to the
  named-skill mean means w_sup is too low.
- **User decision:** no refit this session; refit 8 runs from classify after
  the batch and the audit, so it is one refit, not two.

## 12. Batch, A3 and audit on corpus3 (2026-11-14)

- Backup `data/backups/general_war_corpus3_20261111_pre_0012.dump` (4.26 MB,
  pg_restore -l OK). `alembic upgrade head` applied **two** migrations: 0011
  (`battle_war_details.aggregation_weight`, density weighting, was missing on
  corpus3) and 0012. Head f2a3b4c5d6e7.
- Classify offline exported 1,759 requests
  (`data/corpus3/llm_requests/classify_20261111T062951Z.jsonl`): 1,670
  sole_commander, 88 missingness, 1 command_role. 119 Sonnet chunks, all valid,
  1,759 imported, 0 errors. Workers that hit the 5-hour limit had already
  written their files.
- Answers: 1,425 directed, 215 unclear, 30 superior (29 at conf >= 0.6). The
  answer field is `tactical_role`. 29/30 evidence quotes are verbatim in the
  excerpt; Averasborough (Sherman) has "..." elisions (verdict still right).
- Classify re-run (log `data/corpus3/logs/corpus3_classify_sole_rerun_20261114.log`):
  exit 0; sole_commander directed 1,425, unclear 216, superior 29, downgraded 1
  (Blue Springs 0.55). `attribution_weights_sum` passes (A4). Warning
  `all_commanders_classified` 564 (> 200): command_role unknown, probably the
  471 default-split multi-commander sides; not checked against refit 7.
- **A3 `--db`: exit 0.** Overall win 1.3% vs loss 1.7% (+0.4 pts); early modern
  -12.5 pts but only 17 sides (< 20, ignored). Verdicts stay per battle.
- historiography-reviewer (Sonnet) audited all 29:
  `44-drafts/sole_commander_audit_20261114.md`. KEEP 20, FALSE CUT 4, UNSURE 5.
- **User sign-off (2026-11-14), now in config/overrides.yaml (507 entries):**
  ov-0710..0713 `sole_commander_verdict: directed` (Kloster Kampen: the listed
  Duke of Brunswick is the Erbprinz; Brownsville AR Marmaduke; Wauhatchie
  Jenkins; Wolkowisk Reynier, a stop-gap to delete once resolve links
  Schwarzenberg). ov-0701/0702 replaced in place: Beauregard
  superior_not_directing 0.25 at Chester Station and Swift Creek (Swift Creek
  note fixed: Bushrod Johnson and Hagood fought it). ov-0714/0715
  `commander_link: none`: Desgarceaux wrongly linked to Marshal Contades (action
  of 23 Apr 1794), Contades at Grünberg 1761. UNSURE cuts stand (Dodge at Rome
  Cross Roads, Crook at Amelia Springs, Dettingen, El Arish, Ashley's Mills).
- Because of the commander_link changes, refit 8 must start at **resolve**,
  not classify.
- Audit findings for later (not fixed):
  1. Resolve drops title/surname-only infobox names as `non_person`
     (Wellington, Noailles, Gramont, Richelieu, Schwarzenberg, Archduke John,
     Baird by a wrong-man lifespan guard), so "sole listed" is often "sole
     resolved" and 0.75 goes to `mu_subordinate` instead of a named general.
     19 sole-verdict sides have the survivor at infobox_order > 0; 8 directed
     ones (Beaumont, Epierre, Galveston, High Bridge, Hondschoote, Villinghausen,
     Pelium, San Sebastian) were not audited. Highest-value fix.
  2. Prompt over-cuts one level down (its brigade example licenses cutting a
     division or corps commander) and reads nominal "overall command" as
     direction.
  3. The prompt shows the canonical name, not the infobox mention (caused the
     Kloster Kampen misread).
  4. `pipeline/classifiers/sole_commander.py` checks only that evidence is
     non-empty; add a substring check per "..." segment.
  5. Recall is low (Chester Station answered unclear despite the Ransom
     sentence). False-cut rate 4/29 (14%), up to 9/29 if every UNSURE is wrong.
  6. Stoneman's 1863 Raid is a raid, a candidate for exclusion (ov-0613
     precedent); Kohima date is a parse default (1944-01-01); Wolkowisk date
     has month precision.

## 13. Refit 8 (2026-11-14, in progress)

- Backup `data/backups/general_war_corpus3_20261114_pre_refit8.dump`.
- Attempt a: resolve deferred 6 requests (`resolve_20261114T035608Z.jsonl`),
  answered by one Haiku worker, valid 6/6, imported 6. Spot-check: Georgy
  Zakharov (Battle of Moscow, Bryansk Front) linked to Q2041613, the 1908 air
  force general; the Bryansk Front commander is Georgy Fyodorovich Zakharov
  (1897-1957), not among the candidates. Needs a `commander_link` override
  (draft for sign-off). "Charles John" at Großbeeren (Bernadotte, Crown Prince
  of Sweden) came back NEW_ENTITY: check for a duplicate of his existing general.
- Footgun: `scripts.llm_offline split --skip-answered` checks the default
  `general_war` DB unless DATABASE_URL points at corpus3.
- Attempt b: resolve gate `overrides_applied` failed on ov-0126 (extract now
  labels the Quatre Bras coalition side `Seventh Coalition:`). The same entry
  was unmatched in refit 7, hidden because resolve gates were skipped while
  requests were deferred. Retargeted; meaning unchanged.
- Attempt c (`corpus3_refit8c_20261114.log`): resolve passes every gate,
  overrides 367/367, `probable_duplicate_generals` 8 (warning).
- Classify deferred 28 (24 missingness, 2 command_role: Namwon, Ulsan, both
  needs_review; 2 sole_commander: Sutherland's Station directed, Second Mesilla
  unclear), Sonnet, imported 28. Classify..report: `corpus3_refit8d_20261114.log`,
  rc=0, finished 2026-11-15 17:12.
- **Refit 8 = reconcile run 53, model run 76** (imputation 20 rounds, 1,522
  battles, 2,856 generals). max_rhat 1.0042, min ESS 1391, 0 divergences;
  evaluate 5/5 folds, ranking_stability passes; every report gate passes (489
  headline). Warnings: all_commanders_classified 573 (new vs refit 7, only the
  field_commanders_only variant reads it, overlap 20/20), distributional_check,
  PPC category, FMI (Yi Sun-sin 0.435), 25 of top 50 outside main component
  (29). The 15.5 h model stage is a 13 h 46 min host sleep in round 13, not
  sampling (rounds ~5 min).
- Watch list: beta_def -0.389 (refit 7 -0.383), corr with mu_unknown -0.030,
  with mu_subordinate 0.023; sides_superior_partial 24 (25 rows; one probably
  in an excluded battle), generals_superior_only 10; d_lone_branch n_sides
  62 -> 34; promoted_lone_branch 87, no offset 38. superior_zero/half/unclear_too
  top-20 overlap 19/19/18. ACW in top 50 17 -> 11; Beauregard 10 -> 18,
  Burnside 19 -> 42, Forrest 6 -> 10.
- **BMR (Opus, run as general-purpose with the spec; the agent type was not
  registered this session): GO with changes, no blocker.** MEDIUM: mu_*
  posteriors never written (`_defender_term_summary` writes only beta_def,
  stages/model.py:508; mu_unattributed not in term_draws, summarise.py:235-242),
  so mu_subordinate drift cannot be checked: write all term_summaries to
  diagnostics, add mu_* to the rhat `reference` (pool.py:158), record mean named
  skill. LOW: identify the general behind circularity top_rank_shift_max 49
  (run 75 vs 76; MEDIUM if top 20).
- **historiography-reviewer: fit for internal ranking, not publication.**
  Drafts `44-drafts/refit8_overrides_draft.yaml` ov-0716..0721 (not applied,
  need sign-off). HIGH: (1) Wellington missing at Vitoria and Nivelle
  (title-only "Marquess of Wellington" dropped as non_person; Hamilton got
  superior_partial at Nivelle), Talavera outcome NULL (ov-0718..0720); same drop
  hits Archduke John at Raab, Baird at Blaauwberg: the resolve title-mention fix
  is the top priority. (2) Khalid #2: ~20 of 32 rows are Sayf ibn Umar-tradition
  Iraq/Ridda battles; needs a source-reliability sensitivity run. (3) Marcellus
  #13 rests on three Livian Nola battles; sensitivity run. (4) Small samples:
  Totila, Souham, Kray, Pellew; Nivelle stores available not engaged strength.
  MEDIUM: probable false superior cuts Price at Westport (ov-0721), So
  Yoshitoshi at Busan, Crittenden at Murfreesboro, Okulicz-Kozaryn at Wilno;
  Beauregard over-credited at First Charleston Harbor / Second Fort Sumter
  (garrison commanders fought). Data errors: Victumulae side "Cenomani", Sahay
  credited to Belle-Isle (Broglie), Fort Pillow typed field, name "Louis Desaix,
  relieved by Laurent Gouvion Saint-Cyr", Dunkirk siege direction,
  Liebertwolkwitz label. Zakharov is correct in the DB (general 2899, Q846019
  via alias) despite the cached answer; ov-0716 pins it. Bernadotte duplicate
  general 1292 "Charles John" (Grossbeeren): ov-0717.

## 14. After refit 8 (2026-11-15)

- **User sign-off (2026-11-15): ov-0716..0720 applied** to config/overrides.yaml
  (512 entries, commit 0585983). **ov-0721 (Price directed at Westport) not
  approved**; it stays in the draft file only.
- Worktrees made by hand from main (agent `isolation: worktree` refused the
  tool's own worktrees with a "core.worktree redirect" error, and they branch
  from stale origin/main anyway): `w-resolve-title` (wip/resolve-title, resolve
  title-only mention fix + dropped-mention sweep) and `w-mu-diag` (wip/mu-diag,
  mu_* term summaries, per-variable rhat, mean named skill).
- **Root cause of the title drops: corpus3 has no wikilinks.**
  `data/corpus3/processed/commanders_raw.jsonl` (2026-11-09) has 0 of 7,214
  rows with `link_titles` (the key is absent, so the writer code predates
  6fe50e0; corpus3 extract ran from w-c3seed). Resolve's `WikilinkLinker`
  already makes a link-identified mention bypass the name filter, the SPARQL
  kind check and the lifespan guard, so it never fired on corpus3. The real
  drops are the SPARQL path ("non-human Wikidata item (noble title)") when no
  human candidate shares a name key. Baird (split_unmatched, matched to the
  2nd Baronet first, guard right) and Archduke John ("lifetime split of
  'John'") are not non_person cases; wikilinks fix both.
- Sweep (`scripts/sweep_dropped_infobox_mentions.py`, corpus3): 251 dropped
  mentions (139 non_person, 112 commander_general_id), 86 at infobox_order 0
  (Duke of York x3, Prince of Orange x2, Prince Ferdinand x3, Broglie x2,
  Noailles, Schwarzenberg x2, Archduke John x4, Wellington x3, Liechtenstein,
  Merveldt, Lasalle, ...; plus OKH/Stavka/formation rows correctly refused).
- Step 2 code change (cab0167): only "marquess"/"marquis" added to
  LEADING_TITLES. BMR merge diff on corpus3: exactly 4 new groups, all one
  person (Wellington, La Romana, Campoverde, Maillebois).
- **BMR (Opus, general-purpose with the spec): GO with changes on both.**
  mu-diag: Rubin pooling, quantiles, correlation and gate claim verified; raw
  uncentred skill is the right scale for mu_*. MEDIUM: raw mu_* intervals carry
  the prior-pinned common shift, so add `mu_*_rel` = mu - per-draw mean skill
  for drift checks. resolve-title: MEDIUM add a merge-diff check whenever
  LEADING_TITLES changes (`scripts/diff_title_merges.py`); follow-up to
  consider: keep the bare `X` key from `of X` out of corpus grouping (candidate
  search only). LOW: "Marqués" not covered; extract `_RANK_WORDS` now also
  ignores Marquis (test added).
- **User decision (2026-11-15): refit 9 starts at extract** so corpus3 gets
  link_titles. Expect resolve link changes against the ~170 old
  commander_link overrides (they still win) and LLM cache misses where group
  keys or display names change; audit resolve before reconcile.
- Refit 9 so far: backup `general_war_corpus3_20261115_pre_refit9.dump`;
  processed files kept in `data/corpus3/processed_pre_refit9/`. Extract: 45,250
  passages deferred (accepted), 8 outcome requests answered and imported;
  link_titles on 6,662 of 7,144 commander rows (was 0 of 7,214). Resolve
  (`corpus3_refit9b_20261115.log`): wikilinks linked 6,207, differs from name
  match 163; 2 deferred answered and imported. **overrides_applied 153 / 371**:
  216 general_merge unmatched ("no resolved group links to or is named X",
  probably moot under wikilink identity, unverified) and ov-0126. Audit before
  reconcile.

## 15. Refit 9, resolve audit (2026-11-16)

- **Override audit (Sonnet, re-checked by Opus):** all 217 unmatched
  general_merge entries are moot. Every one of their 330 battle-mentions from
  refit 8 now resolves straight to the merge target, 329 by
  `infobox_wikilink`. None to retarget, none in conflict, none missing.
  ov-0126 moot too (Quatre Bras side is now `United Kingdom`, wikilink
  `William II of the Netherlands` -> Q154287).
- **User decisions:** count moot merges as satisfied rather than retire them;
  keep ov-0126 as a pin, retargeted to `United Kingdom`.
- **Code (d97e221, merge of 52129ce):** `apply_merges` reports a merge
  `satisfied` when no group resolves to its source but some group is linked
  to its target Q-id; neither present stays `unmatched` (rot guard).
  `OverrideReport.satisfied`, `satisfied` key in `overrides_<stage>.json`, and
  `overrides_gate` accepts applied + satisfied. Unit 2924, ruff, mypy 171
  clean (worktree). Integration not run.
- **Resolve re-run** (`corpus3_refit9d_20261116.log`, rc 0, 0 deferred): every
  gate passes; overrides commander_link 146 + general_merge 8 applied, 217
  satisfied, 0 unmatched. 3,291 generals, 7,039 commanders, unresolved 93,
  sides_not_in_db 8, resolution rate 0.987, Wikidata link rate 0.796. Warning
  probable_duplicate_generals 4: Himilco, Philip (Granicus), Mago, John
  Rodgers, all deliberate uncertain splits.
- **Commander rows 7,214 -> 7,144:** all 70 lost rows are infobox subheadings
  that refit 8 parsed as names (OKH:, Stavka:, Army Group Centre:, First
  siege:, Ming:, ...) in 15 battles; no person lost. 38 more rows changed
  side label from a subheading to the real side (La Suffel, Lutetia,
  Okinawa, Quatre Bras, ...).
- **Dropped-mention sweep:** 103 drops (was 251), infobox_order 0: 24 (was
  86). Order 0 left: placeholders, deliberate override unlinks, lifespan
  guard (Yazdegerd III at the Bridge, a child; Wehla, McLellan, Moorman),
  Phoinix non-human.
- **Link diff refit 8 -> 9 (per battle-mention, 7,700 keys):** same 7,065;
  Q-id changed 18, all wikilink corrections (Vasilevsky's duplicate
  Q57089906 -> Q150894 on 7 battles, Leopold II at Chotusitz, Fabius Maximus
  at Arpi, Porus the Elder, Nicanor son of Parmenion, Tiberius Sempronius
  Longus consul 218 BC, ...); corpus-local -> Q-id 502; Q-id -> corpus-local
  8, all bad refit 8 fuzzy matches (Henry G. Leonard had been Nico van
  Straten); gained 103. The 163 `differs_from_name_match` are only counted
  by the code, not listed; this diff stands in for them.
- **For historiography (refit 9 pass):** commander_link overrides vs
  wikilinks: 57 agree, 2 differ (ov-0141 Porter, ov-0715 Contades, both
  deliberate unlinks), 67 unmappable from logs. Worth a look: ov-0124/0125
  Eyre Coote pair, ov-0341/0342 John Winslow, ov-0472 (rank wikilinked).
  Granicus Amyntas maps to two Q-ids (Q482105, Q482107).
- **Reconcile run 77** (`corpus3_refit9e_20261116.log`, 2 h 22 min): all
  gates pass, max rhat 1.012, min ESS 615, noise 1.206; warning
  troop_span_warnings 2 (Ruspina Pompeians, Shepherdstown Confederates).
  Classify deferred 440 requests (new group keys after re-resolve):
  `data/corpus3/llm_requests/classify_20261116T111803Z.jsonl`.

## 16. Refit 9, classify (2026-11-16, late)

- **Batch:** classify_20261116T111803Z, 440 requests in 31 Sonnet chunks,
  all schema-valid first time, imported into corpus3 (0 errors, 0 skipped).
  Spot-check (Waterloo UK, Austerlitz Russia, Arpi): answers follow the
  passage, no outside knowledge.
- **Classify first run failed the overrides gate:** ov-0102 named Prince of
  Orange and Pirch by old local names, now linked by wikilink as Q154287 and
  Q87952 (retargeted, same weights); ov-0713 (Wolkowisk, Reynier sole
  directed) retired as its note prescribed, since resolve now links
  Schwarzenberg (Q163755). Commit 2f3242c. Second run rc 0, all error gates
  pass, warning all_commanders_classified 610.
- **Footgun:** on a re-run served wholly from cache, classify's summary
  reports `llm_classified 0` and a lower `needs_review` although the DB keeps
  the LLM roles (4,845 rows `attribution_method = 'llm'`). Check the DB, not
  the counter.
- **For historiography (refit 9 pass), from the batch workers:**
  - Waterloo side `United Kingdom of Great Britain and Ireland` holds the
    Prussian commanders too (Blücher, Gneisenau, Zieten, Pirch, Bülow): the
    whole coalition under a UK label (ov-0102 covers the weights; the label
    is wrong for polity-level use).
  - Wrong-side commanders: Dunkirk UK side has French names; Genoa 1746
    lists Botta Adorno (Austrian) on the British side.
  - High Bridge commander name carries the subheading ("April 6: Theodore
    Read").
  - Kvam: Eichelberger listed but absent from the text, probably misresolved.
  - Granicus Macedon: two Amyntas and two Philip entries (ties to the
    Amyntas Q482105/Q482107 item in section 15).
  - Valencia: actual defence under José Caro, not listed.
  - Venta del Pozo: Cotton and Wellington co-rank 0 at 0.5 each.
  - Multi-phase sieges merged into one side with co-rank-0 commanders:
    Bergisel, Barcelona, Tomaszów Lubelski, Chaves (is_defender null),
    Ariminum and Cádiz (garrison and relief army mixed).
  - Dyrrhachium Caesarians: Aegus and Roscillus (defectors) near-zero weight.

## 17. Refit 9, model and review (2026-11-17)

- **Run:** `impute,model,evaluate,report --continue-past-deferred`
  (`corpus3_refit9h_20261116.log`), 4/4 pass, total 8 h (model 1 h 55 min,
  evaluate 5 h 23 min). Imputation run 78 (max rhat 1.0048), **model run
  100**: 20 rounds, 2,821 generals, max rhat 1.0051, 0 divergences;
  circularity beta_force gap 0.060 (limit 0.066), Spearman 0.992, top-50
  overlap 49; held-out accuracy 0.674, calibration 0.203, 5/5 folds;
  report 514 headline (refit 8: 489), every report gate passes. Warnings:
  distributional_check (4 eras), PPC category (defeat, victory), 23 of top
  50 outside the main component. Backup
  `general_war_corpus3_20261117_post_refit9.dump`.
- **Watch list (first run with mu_*_rel):** beta_def -0.413 [-0.663,
  -0.163] (refit 8 -0.389), |corr| with mu_* <= 0.013; mu_unknown_rel
  -0.644 [-1.58, 0.28], mu_subordinate_rel -0.281 [-1.52, 0.93],
  mu_unattributed_rel -0.024 [-0.74, 0.70]; mean_named_skill 0.0002, so
  rel and raw agree to ~0.003 (keep as tripwires); mu rhat <= 1.001.
  beta_water_air 0.765 -> 0.685.
- **Top 50 vs refit 8:** overlap 47/50 (Pellew newly Q-linked, same man).
  Wellington 5 -> 4 (25 -> 31 battles), Bernadotte 27 -> 18, Archduke John
  226 -> 42 (1 -> 5), Broglie 81 -> 48 (Sahay gone, 5 legitimate battles),
  Ferdinand of Brunswick 45 -> 33, Eugène 55 -> 32 at the same 15 battles.
  Out: Sayf al-Dawla 36 -> 51, Reynier 47 -> 60, Kilpatrick 49 -> 52.
- **BMR (Opus, general-purpose with the spec): GO with changes.** MEDIUM:
  beta_force FMI 0.341 -> 0.490, between-round sd 0.072 -> 0.097,
  circularity gap 0.041 -> 0.060 (91% of the limit); skill FMI unaffected
  (max 0.131). Likely reconcile run 77 troop CIs; next corpus change could
  trip the gate. Action: list battles with the most round-to-round variance
  in imputed log force ratio (run 100 vs 76); n_imputations 40 if FMI stays
  > 0.4. Eugène: weights unchanged; Archduke John now named in Caldiero,
  Piave, Sacile, Raab (was anonymous), so Eugène's replacement baseline
  dropped and his skill 0.02 -> 0.50 (sd 0.86). John and Eugène are
  co-determined (2-2 head to head, John anchored mainly by Ampfing). PPC
  category: the same 11 stratum exceedances as refit 8. Refit 8 LOW
  (top_rank_shift_max 49) resolved: now 9.
- **historiography-reviewer (Sonnet): internal yes, publication no.**
  Section 15/16 items: Coote and Winslow overrides agree with the wikilinks
  (now redundant, keep); ov-0472 still needed (infobox links ranks first).
  Granicus Amyntas x2 / Philip x2 are distinct people; the problem is the
  side's 15-way `default_split`. Waterloo: weights manual and right, polity
  label only matters for imputation; leave. Dunkirk 1940 (outcome NULL,
  excluded), Genoa 1746 (Botta Adorno polity), Dunkirk 1944 (Liška as
  Canada): label errors, low impact. High Bridge prefix cosmetic (parser
  fix: strip "Month day:"). Kvam: Kent-Lemon misresolved to Eichelberger.
  Sieges: Barcelona, Bergisel, Tomaszów, Ariminum judgement calls; Cádiz
  (La Peña over Graham) MEDIUM-LOW; Chaves is_defender NULL (no override
  kind); Valencia's José Caro absent from the source; Venta del Pozo 0.5
  each follows the article. Refit 8 HIGHs (Vitoria, Nivelle, Talavera,
  Raab, Blaauwberg) all fixed.
  - **HIGH F1, resolve fuzzy false links.** Checked by Opus: 55 linked
    rows by `corpus_fuzzy`/`fuzzy_contextual`; **22 sit at exactly score
    85.5, confidence 0.463** (the floor), e.g. Kent-Lemon -> Eichelberger,
    Omar Abrash -> Omar Bradley (both verified in resolution_log), Dick
    Hancock -> W. S. Hancock, V. S. Popov -> Markian Popov (field 0.7 on
    a win), Wecker -> van Straten, several Korean names merged (Kim Ŏkch'u
    and Kim Ŭngham -> "Kim Su"). A code guard is needed, not only
    overrides. Unchecked: Norates, Kapitz, Zikry, Mustafa Sharba, Dorokhov,
    Piron.
  - **HIGH F2, `default_split` on large sides:** 120 sides / 499 rows, 13
    sides with 11-20 commanders; Granicus gives Alexander 1/15.
  - MEDIUM: Cádiz and Ariminum mixed garrison/relief credit; Walcheren is a
    campaign counted as a battle (Bernadotte 0.45); Ferdinand of Brunswick
    `rule_single` 1.0 where subordinates may have led (unverified).
    Top-50 concerns: Bernadotte #18, Konishi #31 (rule_single wins over
    weak opponents), Soult #8, Warren #39.
  - Drafts **ov-0722..0736** (15 `commander_link` none for the F1
    mislinks) in `44-drafts/refit9_overrides_draft.yaml`. Not applied.
    The mislinks are certain; the identities in the notes are from the
    reviewer's recall.

## 18. Refit 10 prep (2026-11-21)

### 18.1 Drafts ov-0722..0736 checked against the local articles (Sonnet)

- All 15 are MISLINK; every target (battle key, side, mention) matches
  `commanders_raw.jsonl`. No article wikilinks any of these names to the
  person they were matched to (red links, plain text or interlanguage).
- Notes wrong or unsupported, to fix before applying: ov-0727 Rudofsky is
  the **German** officer commanding the Hostau veterinarians (listed in the
  first infobox column, so side `United States` is a parse artefact);
  ov-0728 Jones is **Maj. Gen., US 38th Infantry Division**; ov-0729 and
  ov-0735 drop the recalled alternative names; ov-0722, 0726, 0731 drop the
  unverified pipeline figures (0.05 unknown, field 0.7, id 1891).
- The 6 unchecked floor links: Norates, Kapitz, Dorokhov (Ivan Semyonovich,
  ru link), Piron (Piron de La Vienne), Mustafa Sharba (two battles) are
  MISLINK; Muhammad Zikry -> Fouad Abou Zikry UNSURE (surname and
  nationality fit, the article gives nothing more). Also William F. Wood ->
  W. F. Woodington (`fuzzy_contextual` 0.514, score 85.5) MISLINK: a Union
  colonel matched to a British sculptor.
- Same-battle double credit: Pae Sŏl and Pae Hŭngnip both sit on Q12597704
  at Chilcheollyang; Byeon Gi and Yi Il at Chungju follow the same pattern.

### 18.2 Resolve guard for fuzzy links near the floor (design, Opus)

**Evidence.** 55 rows are linked by `corpus_fuzzy` or `fuzzy_contextual`.
Score 85.5 is exactly WRatio's token-set path (100 x 0.95 x 0.9): one shared
token and nothing else. 25 rows sit there: 22 `corpus_fuzzy` (0.463) and 3
`fuzzy_contextual` (0.514). Of the 25, 21 are wrong, 1 is unsure (Zikry) and
2 are right (Schustekh -> Schustekh-Herve, Teimer -> Martin Rochus Teimer);
Soubise at 85.8 is right too. A surname-only rule is not enough: Popov
(V. S. vs Markian), Hancock (Dick vs W. S.), Won Gyun and Yi Il (Korean
family name first, hyphenated syllables split) all share the last token.

**Rule.** For a fuzzy link (both methods) whose raw score is below
`FUZZY_GUARD_SCORE_CEILING = 90.0`, accept only if the names are
token-compatible: for some pair (mention key, candidate or identity key),
every token of the mention key is matched by a distinct token of the
candidate key. A token matches if equal, or `fuzz.ratio >= 85`
(transliteration: Nikolai/Nikolay), or one side is a single letter equal to
the other's first letter (initials). The candidate may carry extra tokens
(fuller name, titles, particles). Keys come from `name_keys`, so leading
titles are already stripped; a rank token left over only makes the guard
stricter, which fails safe.

- `match_against_identities`: guard failure returns None (the caller keeps
  its previous decision, in practice `new_entity`).
- The `fuzzy_contextual` branch of the Wikidata matcher: guard failure
  returns `status="ambiguous"`, `method="llm_disambiguation"`, reasoning
  "fuzzy match X failed the token guard", the same path a below-threshold
  score takes. Expected new LLM requests on corpus3: 1 (Wood).
- Log `resolve_fuzzy_guard_rejected` (group, display name, candidate,
  score) and add `fuzzy_guard_rejected` to the resolve summary.
- The band stays below 90 on purpose. Above it the rule would cut correct
  links (Pyrrhus of Epiru -> Pyrrhus, "UK Oliver Leese", "April 7: Andrew A.
  Humphreys") until toponym and prefix handling exists. Known wrong above the
  band, for overrides or a later widening: Thomas S. Clark -> Thomas S.
  Clarkson (90.3), Yi Gwang-ak -> Yi Gwang (95), John son of Nicetas -> John
  (90, unverified).
- Expected on corpus3: the 21 mislinks and Wood rejected; Schustekh, Teimer,
  Soubise kept; Zikry rejected (a safe failure, he becomes a new entity).
- Tests: one per class above (Western surname match with a wrong given name,
  Korean shared family name, initials, hyphenated surname kept,
  transliteration kept, score >= 90 untouched), plus the resolution_log
  rows as a fixture.

**Overrides interaction (user decision).** With the guard, ov-0722..0736
are redundant. If applied as well, a `commander_link none` on a mention the
guard already left unlinked may report unmatched and trip the overrides
gate; check that before applying them.

### 18.3 F2, `default_split` on large sides (finding and design)

**Finding.** The 120 `default_split` sides are not sides the LLM could not
place. Every one had an LLM answer that `apply_llm_classification` rejected
(classify log `corpus3_refit9g`, event `classify_llm_answer_rejected`):

- 116: "N commanders share hierarchy rank 0 without being co-field
  commanders". In nearly all of them the model itself answered an equal
  `unknown` split at rank 0 (no role information), which `validate_side`
  allows only for `attribution_method = 'default_split'`. A few are real
  role answers: theatre x2 at rank 0 (2), field + theatre (1), field +
  supreme (1; Austerlitz Russia, Alexander I and Kutuzov at 0.25 each).
- 3: "no commander has hierarchy rank 0".
- 1: "unmatched commanders" (Granicus Macedon). Two Amyntas and two Philip
  rows, so name matching cannot tell them apart and the whole answer
  (Alexander 0.48, Parmenion 0.15, ...) was thrown away.

So Granicus giving Alexander 1/15 is a matching bug; size is secondary.
Sides above 8 commanders: 13 (Voronezh 20, Suez Israel 19, Granicus 15,
Austerlitz Russia 14, Slovenia 1945 14, 1948 war x2 13, Jinju Japan 13,
Barbarossa USSR 12, Atlantic UK 11, Yom Kippur Egypt 11, Barbarossa Germany
9). Most are wars or campaigns rather than battles.

**Design.**
1. Duplicate names: when several commanders on a side share a normalised
   name, match the response entries with that name in listing order (the
   prompt lists them in `side.commanders` order). Fixes Granicus.
2. `validate_side`: treat rank-0 `unknown` rows with method `llm` as
   co-equal, as for `default_split`, so the LLM's own weights, confidence
   and reasons are kept.
3. Mixed rank 0 (field + supreme or theatre, theatre x2): accept a rank-0
   set whose roles are all command-level (field, theatre, supreme) rather
   than reject it. 4 sides.
4. Large sides with no role information (all `unknown` after 1-3, more than
   8 commanders): **user decision**. (a) keep the equal split; (b) route
   the side to the unattributed component so no named commander gets credit
   for a war-level aggregate; (c) drop the war and campaign rows (1948 war,
   Barbarossa, Atlantic, Suez, Yom Kippur) through the battle_type
   override, then (a) for the rest. Recommendation: (c), since most of the 13
   are not battles; BMR to confirm before (b) is ever used.
5. Classify answers that become valid are served from the cache, so 1-3
   need no new LLM requests.

**Point 4 resolved (2026-11-21).** The 1948 war, Voronezh, Bagration,
Barbarossa, Suez and Yom Kippur rows are already typed `campaign`, which the
model excludes (`pipeline/modelers/design.py` rule 0), so their equal split
never reaches WAR. The only war-scale row left in the model is the Battle of
the Atlantic (typed naval): draft ov-0737 retypes it `campaign`. Poljana
(14) and Jinju Japan (13) are real battles and keep the equal split if they
are still all `unknown` after 1-3; Granicus and Austerlitz are fixed by 1-3.

### 18.4 BMR MEDIUM, imputation variance (Haiku)

- Run 76's per-round imputation was overwritten (only run 78 rounds are on
  disk), so a per-battle run 100 vs 76 comparison needs a re-impute of refit
  8 from `general_war_corpus3_20261115_pre_refit9.dump`.
- Run 78 rounds: 1,647 two-sided battles, 723 with an imputed side (525
  both). Across-round sd of the log force ratio: median 0.421, p90 1.056,
  max 1.640. The top 30 hold 7.9% of the variance, the top 100 22.1%: the
  spread is diffuse, with no handful of battles to fix. 29 of the top 30 are
  fully imputed; sd is higher after 1900 (median 0.64 vs 0.39-0.44). Troop
  report counts of the top 30 did not change between refit 8 and 9.
- Caveat: battle_id was mapped to names by line order of battles.jsonl
  (unproven, 7 side-count mismatches), so the names in that table may be
  wrong; ids and sds are right.
- Reading: the FMI rise is diffuse, so n_imputations 40 is the lever, not
  per-battle fixes. Decide at refit 10.

### 18.5 Guard code and review (2026-11-21)

- **Code:** wip/fuzzy-guard 60d7c05 + 07990a2, merged to main f5b3cc0.
  `FUZZY_GUARD_SCORE_CEILING = 90.0`, `tokens_compatible` in
  `pipeline/resolvers/matcher.py`; log `resolve_fuzzy_guard_rejected`.
  Unit 2970 pass, ruff and mypy clean on the changed files.
- **Deviations from 18.2:** token ratio 80, not 85 (Matvei/Matvey scores
  83.3 and an existing test needs it); particles (de, von, van, of, the, la,
  le, du, di, da) ignored on the mention side except as the first token (Le
  Duan); no `fuzzy_guard_rejected` summary counter, log only (BMR MEDIUM,
  accepted for now: add it when resolve's counters are next touched).
- **corpus3 replay (27 rows below 90):** rejected all 22 `corpus_fuzzy`
  (incl. Zikry), Wood, and Giannis Zevgos -> Yannis Zevgos (88.9, probably
  right; goes to LLM disambiguation, 2 new resolve requests with Wood); kept
  Schustekh, Teimer, Soubise. Pinned as literals in tests.
- **BMR: GO with changes.** Splitting is the safe direction (a false merge
  double-credits, e.g. Kim Su and Pae Hŭng-nip within one battle; a split
  adds a heavily shrunk 1-2 battle general, mu_unattributed unaffected).
  Done: leading-particle fix, pinned rows, boundary comment on the Clark
  ceiling test. Open: overrides interaction (18.2), summary counter, and
  overrides still needed above the band: Thomas S. Clark -> Clarkson, Yi
  Gwang-ak -> Yi Gwang, John son of Nicetas -> John (unverified).
- Footgun: `tests/unit/test_resolve.py` run alone fails collection on a
  circular import (names / extractors.links); same on main, the full suite is
  fine.

### 18.6 F2 code, overrides, n_imputations, refit 10 start (2026-11-21)

- **F2 points 1-3 (Sonnet, wip/f2-split f0a061f + 38c6c42, merged 1d6f766).**
  `apply_llm_classification` pairs entries for duplicated names with the
  commanders in listing order (Granicus); an extra duplicate entry is
  dropped, a missing one still rejects; `reports_to` naming a duplicated
  name resolves to None; paired duplicates that differ in role, rank or
  weight are flagged `needs_review`. `validate_side` accepts several rank-0
  rows when every one is field, theatre or supreme commander, or `unknown`
  with method `llm` or `default_split`; other roles and manual `unknown`
  still reject. Unit 2989 pass.
- **BMR: GO with changes.** HIGH (fixed in 38c6c42): the model's R1
  (`design.py`) made a side unattributed only when every row was
  `default_split`, so all-`unknown` LLM answers (the prompt's own "no
  information" answer) would have become named 1/n credit. New predicate
  `_is_unattributed`: two or more distinct credited generals and every
  positive-weight row `default_split` or `llm` + `unknown`; used by
  `_classify_side` and `_count_inputs` (so `sides_default_split_all` and the
  `max_default_split_share` gate count these sides too). Net effect: the
  ~110 all-unknown sides stay unattributed as before; the sides that change
  are Granicus, Austerlitz Russia and the few mixed command-role answers.
  Zero-weight rows are now ignored by R1. LOW items done (override-path
  tests); coverage.py `_FAME` left as is (counts general-battle rows, not
  sides, so several rank-0 generals are correct).
- **Overrides ov-0738..0740** (`commander_link none`, checked against the
  local articles): Thomas S. Clark at Ponchatoula (Col., 6th Michigan, not
  Clarkson Q7793719); Yi Gwang-ak at Jinju 1592 (article links ko:이광악,
  not Yi Gwang Q8053449); John son of Nicetas at Dara (not John the
  Sanguinary Q704662, active in Italy from 537). All three are above the
  guard band, so the overrides match linked mentions. Reviewed by
  claude-opus at the user's request.
- **n_imputations 40** (agents/impute.yaml and the ImputeParams default).
  The model.yaml FMI gate says to raise it to 40 when it fires (refit 9:
  0.49); m >= 100 x FMI gives about 49. BMR: no objection; raising m does
  not lower FMI, so the fmi_top_generals warning will likely fire again.
  **Decision: m = 40 satisfies that gate; do not raise m again for it.**
  Cost: the model fits once per round (refit 9: impute 43 min, model 1 h
  55 min, evaluate 5 h 23 min at m = 20), so expect roughly double.
- Backup `data/backups/general_war_corpus3_20261121_pre_refit10.dump`.
  Resolve started (log `data/corpus3/logs/corpus3_refit10a_20261121.log`).
- Footgun: the Agent tool's `isolation: worktree` refused (path-case check
  on `c:` vs `C:`); create the worktree by hand with `git worktree add`.
- **Refit 10 progress (2026-11-22).** Reconcile 3 h 32 min, pass. Classify
  pass: default_split 3 sides (refit 9: 120), only 3 LLM answers rejected
  ("no rank 0"). Impute 43 min at m = 40. Model pooled run 145, 3 h 53 min:
  fmi_top_generals passes; circularity beta_force gap 0.080 over the 0.071
  limit (refit 9: 0.060 / 0.066), the item for BMR. Evaluate killed by
  shutdown; re-run `evaluate,report`. Backups `..._post_reconcile10.dump`,
  `..._post_model10.dump`.

### 18.7 Refit 10 results and reviews (2026-11-23)

- Evaluate, report re-run (log `corpus3_refit10e_20261123.log`), rc 0.
  Evaluate 5/5 in 4 h 16 min: held-out 0.687, calibration 0.202, cv 5/5,
  stability min top-20 overlap 15 (observed_only, run 100: 14), named
  checks 2/2. Report 11/11, 511 headline, 2,932 credited sides.
- **BMR: PASS WITH NOTES, run 145 fit to publish.** Circularity
  (`pipeline/modelers/checks.py:91-178`, limit `0.5 * joint_sd`): joint
  beta 0.773 -> 0.775, pooled 0.712 -> 0.695; between-round sd 0.096, so
  MCSE 0.015 at m = 40 and the drop is noise, not F2. Direction is
  attenuation, not outcome leak. Recommended: limit
  `factor * sqrt(joint_sd^2 + B/m)`. `top_rank_shift_max` 9 -> 64 is Sayf
  al-Dawla entering the top 50 (pooled 49, joint 113; rests on imputed
  force ratios). PPC category and calibration offsets are the known
  side-A listing artefact (todo 08 plan D). R1 held: sides_unattributed
  73 -> 68, max_weight_deviation 0.
- **Historiography: publishable with fixes.** About 60 of 323
  multi-rank-0 sides sampled, splits defensible (Granicus, Austerlitz,
  Metaurus, Shiloh, Kulm, Leyte Gulf). Issues by impact: (1) xWAR
  credits defeats (Burnside +0.30 Fredericksburg, skill 1.09 > Grant
  0.86; Kilpatrick from Aiken, Lovejoy's Station); the xWAR choice is
  decided (handover-log 23), the gap is that report.md says it in one
  line only. (2) Small samples in the top 50 (Kray 3, Marcellus 5,
  Pellew 5). (3) Ledlie "James pp" is the literal Wikidata label of
  Q6135209; `pipeline/resolvers/wikilinks.py` ~492 uses the label.
  (4) Unsplit stubs: Znaim French side credited 1.0 to "Auguste de
  Marmont on the 10th, joined by Napoleon I and André Masséna on the
  11th" (general 2473); "April 6: Theodore Read". (5) Breda: allied side
  reconciled bound_only 1,795 yet missing_data_log marks troop_total
  missing. Qadisiyyah benign (placeholders 0.04). Lost information, no
  wrong credit: all-unknown sides at Chaeronea, Sacheon, Fahl, Warburg.
  Split doubts: Philippi (Antony 0.6 / Octavian 0.4), Venta del Pozo,
  Nordwind (Himmler 0.35); Kursk typed field.

### 18.8 Refit 11 prep (2026-11-23/24)

User picked items 1-5, 6a, 6b of the refit 11 list (6 rest deferred:
Philippi / Venta del Pozo / Nordwind splits, Kursk typed field, PPC by
favourite side). Built in hand-made worktrees `w-xwar-note`, `w-circ-limit`,
`w-ledlie`, `w-stub-split`, `w-breda-miss`, `w-top50-flags`,
`w-unknown-retry` (branches `wip/*`, nothing committed there; the Agent
tool's `isolation: "worktree"` refuses on this machine, drive-letter case
c:\ vs C:/), patches applied to main's working tree.

1. **xWAR disclosure** (`reporters/disclosures.py` STATIC_DISCLOSURES): own
   sentence after "WAR is shared side performance": expected WAR uses the
   general's whole-record skill, so an above-replacement general gains WAR
   from lost battles; realised_war sensitivity credits the result.
2. **Circularity limit** `0.5 * sqrt(joint_sd^2 + B/m)`, B = Rubin
   between-round variance of per-round beta_force means
   (`PooledFit.beta_force_between`, `n_rounds`). On refit 10 numbers the
   limit moves only 0.071 -> 0.0714, so the warning stays (user chose to
   implement as written). **BMR on review: the 18.7 "threshold artefact"
   verdict does not hold for the gap.** 0.080 is about 0.56 joint sd and 5
   MCSE: systematic attenuation (benign direction, not leak). Keep the
   warning; do not loosen the scale.
3. **Ledlie**: first attempt (fuzzy label vs title surname match) renamed 6
   of 2,639 corpus3 wikilink decisions, 5 wrongly (Charles III of Spain,
   Prince Heinrich of Prussia, Yun Doo-su, Matthias of Esztergom, Dov
   Joseph): rejected. Shipped `is_junk_label` in `resolvers/wikilinks.py`:
   a 1-2 letter lowercase token that is not a name particle -> use the
   article title. Hits only "James pp" on corpus3.
4. **Compound stubs** (`extractors/infobox.py` `_split_compound`): strip a
   leading date prefix ("April 6:"); split an item with >= 2 distinct link
   titles and a joining phrase into one mention per link. Real parser over
   all 1,651 corpus3 wikitexts: 3 sides change (Znaim French -> Marmont,
   Napoleon I, Masséna; High Bridge both sides lose date prefixes).
   `split_list_items` untouched (LLM cache). BMR L2: a "with [[unit]]" item
   would split off a non-person; after re-extract count new split mentions
   that resolve to a non-human Q-id, and confirm stub general 2473 loses
   its credit.
5. **Breda**: not a stale row. Impute writes a `troop_total` row
   (was_imputed, neutral log-ratio scale, not a troop count) for every
   bound-only side (93 on corpus3, 89 lower bounds) because impute treats
   them as missing and ignores the bound (handover-log 41: no likelihood in
   the export). Report sentence corrected to say so. **Refit 12 candidate
   (BMR: yes):** first measure the share of imputed draws below each floor;
   if material, a one-sided censored term in the impute model. Side issue
   untraced: duplicate imputed troop_total rows (108 rows on 93 bound-only
   sides; 3,989 over 1,256 sides overall; imputation_round NULL).
6a. **Report flags**: `thin_record` (top 50, < 6 battles) and
   `model_dependent_rank` (|pooled - joint| > 50, limited to the top 50 after
   BMR M3). Model stage now writes
   `model_diagnostics/run<N>/joint_comparator_ranks.csv`; run 145 lacks it,
   so the rank flag first shows on refit 11.
6b. **All-unknown retry** (`stages/classify.py` `_retry_unknown_sides`):
   sides whose accepted LLM answer is all-unknown get the same request plus
   `command_role_retry_nudge`; the main prompt and its hashes are unchanged.
   Accepted only if valid, not all-unknown and (BMR M2) every person row
   at confidence >= `sole_commander_min_confidence` (0.6). Reasoning gets a
   "retry: " prefix in memory only: battle_commanders has no reasoning
   column, so the record of which sides changed is the classify log line
   `classify_retry_accepted` (battle_id, side_id) plus the stage counts
   `unknown_sides_retried / unknown_retry_accepted / unknown_retry_rejected`.
   A report sentence on retries would need a column + migration; not done
   (lead call). BMR M1: nudge carries the sole-commander
   outcome-blind clause. **After refit 11 classify:** 2x2 of accepted
   retries, side won/lost vs max weight above/below the equal split.

BMR on the set: GO with changes; M1-M3 applied. L3 (expected-WAR sentence
omits the density weight) left: the "Total WAR is density-weighted"
disclosure already says it.

### 18.9 Refit 11 results and reviews (2026-11-24/26)

- Run from extract (logs `corpus3_refit11a..f`). Extract 505 s. Resolve
  deferred 3 (Hans Schäfer NEW_ENTITY, Mago Q5393550, Peter Mayr Q876067;
  Haiku); Schäfer re-deferred once because a live Wikidata occupation
  changed the request hash. Reconcile 3 h 36 min, pass. Classify deferred 7
  (Sonnet; Znaim Marmont 0.45 / Napoleon 0.3 supreme / Masséna 0.25, High
  Bridge Read 0.6 / Humphreys 0.4).
- Post-resolve checks pass: Ledlie general 2546 "James H. Ledlie"; stub 2473
  has no battle_commanders rows (orphan generals row remains); no split
  mention resolves to a non-human (BMR L2 closed).
- **Retry bug found and fixed:** the 6b retry never reached sides already
  stored as `llm` (`_deterministic_roles` skips them), so 0 retries ran.
  Fix in `stages/classify.py`: `_deterministic_roles` returns stored-llm
  sides; `_load_stored_first_answers` reads their cached first answer
  (cache-only, logs `classify_retry_first_answer_missing`);
  `_retry_stored_llm_sides` runs the unchanged `_retry_unknown_sides` and
  keeps only accepted sides. 5 unit tests. BMR: correct, same M2 rule, no
  leak, no double count.
- Retry outcome: 112 retried, **0 accepted** (81 still all-unknown, 31 below
  0.6). User kept the strict rule; the 2x2 is empty. sides_unattributed 68,
  as refit 10.
- Impute 44 min, model 3 h 9 min (pooled run 164 rounds, reported 206),
  evaluate 4 h 39 min, report 9 s; all pass. Held-out 0.673 (0.687),
  calibration 0.203, cv 5/5, stability pass, named checks 2/2, report 11/11,
  511 headline. thin_record: Marcellus, Pellew, Leo Phokas, Archduke John,
  Kray, Broglie. model_dependent_rank: none (max top-50 gap 43, Sayf
  al-Dawla 348 pooled 45 / joint 88).
- Top 50 vs run 145: overlap 49, Longstreet 51 -> 49, Kilpatrick 48 -> 52,
  top 15 identical, no top-50 move >= 8.
- **BMR: PASS WITH NOTES, run 206 fit to publish, no must-fix.** Circularity
  gap 0.102 (limit 0.069): joint beta flat 0.773 / 0.775 / 0.771, pooled
  0.712 / 0.695 / 0.668; paired step vs run 145 -0.027 (se 0.018), noise.
  The persistent ~0.08 is attenuation from impute uncongeniality (impute
  conditions troops on the side's outcome, not the log troop ratio);
  benign direction, no leak. Held-out drop is 19 of 1,408 battles, inside
  noise; Brier/log/RPS unchanged.
- **Historiography: publishable with fixes**, all 18.8 fixes confirmed, no
  infobox split regression. Open: Burnside xWAR (disclosed); Venta del Pozo
  Wellington/Cotton 0.5 each (wrong), Philippi Octavian 0.4 generous,
  Nordwind Himmler = Blaskowitz and French generals on the "USA" side;
  Chaeronea, Sacheon, Fahl, Warburg unattributed; Marcellus 13th on 5
  battles (3 Nola rows, Livy-only); Khalid 2nd rests on late Arabic sources.
- **Refit 12 candidates:** (1) log beta_force for `sens_observed_only` and
  `sens_observed_only_imputed_subset` (observed ~0.77 means the gap is
  imputation); (2) if so, a log-ratio term in impute or a disclosure;
  (3) show the circularity gap in MC-error units, keep the limit;
  (4) per-fold accuracy and Brier in evaluate; (5) the 31 near-miss
  retries; bound-only censoring diagnostic (18.8 item 5); (6) manual
  overrides for the splits and unattributed sides above, Nordwind polity
  label; (7) model_dependent_rank threshold lower or relative; (8)
  source-dependence caveat for Marcellus and Khalid.

### 18.10 Candidate (2): outcome-model-compatible imputation (design, Opus, 2026-11-26)

**Diagnosis.** Run 206 beta_force: observed_only 0.873 = observed_only_imputed_subset
0.873 on the 964 both-measured battles, joint latent 0.77, pooled 0.62-0.67. Imputation
does not move beta on measured battles; the loss is in the 558 battles with an imputed
side. Impute draws a missing side from `y_s = ... + beta_out[o_s] + ...`, so the imputed
log ratio given the outcome is a constant shift `beta_out[win] - beta_out[loss]` (the
marginal outcome-troops association) whatever the two commanders' skills. The outcome
model is `eta = S_A - S_B + beta_force x_diff + beta_def d_diff`. Under it, a favourite's
win needs little troop advantage and an upset needs a lot; impute gives both the same
shift. In imputed battles x_diff is conditionally independent of the skill gap given the
outcome, so the downstream fit sees a diluted conditional force effect (marginal
logistic slope, non-collapsible, smaller than the conditional one) and credits upsets
to skill. That is the uncongeniality BMR named in 18.9.

**Design: substantive-model-compatible imputation (SMC-FCS, Bartlett, Seaman, White
and Carpenter 2015), one pass, with the outcome model's parameters from the joint
latent fit.**

1. Covariate model: the current impute model with `beta_out` removed (config
   `outcome_conditioning: substantive`). Era, battle type, defender, polity, commander,
   `u_b`, `sigma` and the reconcile likelihood stay. The outcome then enters only once,
   through step 3; keeping `beta_out` as well would count it twice and inflate beta.
2. Outcome-model parameters: impute fits the joint latent comparator
   (`build_joint_latent_model`, same `ModelDesign`, same priors and sampler config as
   the model stage) before drawing. It needs only reconcile measurements and classify
   attribution, both upstream of impute, and it uses no imputed values, so it is not
   circular. Round j takes joint draw t_j (stratified, own seed stream like
   `select_theta_indices`): side scores via `assemble_side_scores` (skills, z_side,
   mu_unknown/unattributed/subordinate), `force_slopes`, `beta_def`, `c1`, `c2`.
3. Per round, per battle in the model design: draw the battle's side vector from the
   existing `conditional_draw` (prior x reconcile likelihood, theta_shift as now), map
   impute sides to model sides (`side_log_troops`, log-sum-exp for merged camps), form
   `x_diff`, compute `eta` with `linear_predictor` and accept with probability
   `P(k_lo..k_hi | eta, c1, c2)` (the interval probability, at most 1, so the envelope
   is exact). Repeat until accepted, cap 2,000 tries; on the cap, fall back to SIR over
   the tried candidates and log `impute_smc_cap_hit` with the battle id. The accepted
   vector is the round's value for every side of the battle, observed sides included
   (overimputation stays outcome-aware, as it is now through `beta_out`).
4. Battles outside the model design (excluded, no outcome) keep the plain covariate
   draw. The MNAR delta is applied after acceptance, as now (delta-adjustment
   convention).
5. Model stage unchanged. The circularity gate stays; its meaning becomes a
   consistency check (pooled should now sit near joint; pooled well above joint would
   mean the outcome is counted twice). Keep the limit.
6. The old path stays behind `outcome_conditioning: covariate` for an evaluate
   sensitivity variant and for the A/B below.

**Rejected:** an `outcome x skill-gap` interaction term in the Gaussian impute model
(ad hoc approximation of the same posterior, needs skills from a previous run, which is
circular); using the published pooled run's draws as theta (attenuated beta imputes
attenuated beta, a slow fixed point across refits); a disclosure only (the user asked
for the fix).

**Known limits.** One pass, not iterated: the covariate model is fitted on measured
sides only, which is valid if missingness is independent of the outcome given the
covariates. If losers' troops are missing more often, side-level covariates correlated
with outcome are slightly biased; within-battle ratio terms are largely protected. The
joint fit's own x prior is the plain `N(0, sqrt(2) sigma_w)`, a cruder troop model than
impute's; second order. Runtime adds one joint fit (one round fit is about 6 min on
corpus3) plus the rejection loop (expected few tries per battle).

**Acceptance (before the corpus run).**
- Synthetic test (checked in): simulate skills, troops with era/defender covariates,
  outcomes from the ordinal BT model with beta_force 1.0, delete 35% of sides MAR.
  Covariate mode must show attenuated pooled beta; substantive mode must recover beta
  within 2 MC se and match the joint fit. Plus an outcome-dependent missingness variant,
  reported, not gated.
- Unit: one-battle case, accepted draws match the analytic posterior by numeric
  integration (KS); `beta_out` absent from the graph in substantive mode; excluded
  battles take the covariate draw; seeds reproducible; theta stream separate from the
  conditional-draw stream; cap fallback logged.
- Pre-build data check (Haiku, read-only DB): missing-troop rate by outcome level on
  corpus3.
- Corpus run: impute, model, evaluate. Expect pooled beta near joint (gap well inside
  0.069), observed_only near 0.87, held-out not worse; report top-50 movers for a
  historiography pass.

**Questions for BMR.** (a) Is one pass with joint theta adequate, or is a second sweep
(refit the covariate model on completed data) needed? (b) Overimpute measured battles
through the outcome likelihood too, or leave both-measured battles on the covariate
draw (observed_only result says imputation is neutral there today)? (c) Rejection with
envelope 1 versus fixed-M SIR. (d) Should the model stage reuse impute's joint fit as
its comparator, or keep an independent refit? (e) Does Rubin pooling stay valid when
each round's imputation uses a different joint draw (between-round variance now
carries theta uncertainty, which is the intended behaviour)? (f) Interaction with the
reconcile shared-error shift and the MNAR delta.

### 18.11 BMR on 18.10: GO with changes; revised design (2026-11-26)

BMR (Opus, design only): diagnosis right, rejection step exact. Caution: joint 0.77 vs
observed_only 0.873 compares different battle populations. Decisions (Opus):

- **H1 theta from a cruder x prior: accepted.** The theta fit is the joint latent model
  with each battle's x_diff prior taken from impute itself, not `joint_x_diff_prior`.
  Order: fit the covariate model (no `beta_out`); draw S covariate-only side vectors
  per battle across its posterior (with `conditional_draw`, theta_shift as in rounds);
  map to model sides (`side_log_troops`, camps by log-sum-exp) and moment-match
  x_diff to `(mu_b, sd_b)` per battle (Monte Carlo, exact for camps); fit
  `_build(..., measurement=(mu_b, sd_b))` (new public builder, same priors and
  sampler as the model stage). With this, one pass is adequate (answers a).
- **H2 CV leak: accepted, per-fold re-imputation.** Each fold fits its own theta with
  `loglik_weight = train_weight`, redraws its rounds, and held-out x stays outcome-blind
  as now. Rounds are cheap; the cost is one theta fit per fold. Separate task after the
  impute build.
- **M1 design mismatch: accepted.** The theta design is built without rounds (camp
  weights from covariate-only means). Parameters map by general_id and side_id, never
  by index. The impute output stores a hash of the structural design (battle ids, side
  ids per battle, general ids, latent side ids); the model stage refuses rounds whose
  hash differs from its own design's.
- **M2 MNAR delta: accepted.** Shift MNAR sides' proposals before acceptance (NARFCS).
- **M3 tests: accepted, added to acceptance:** theta beta forced to 0.5 and 1.5
  (report how far pooled follows); synthetic with a wrong joint-style prior (sigma not
  1, nonzero conditional mean) where the impute-derived prior must still recover beta;
  A/B label swap invariance; synthetic camps, water/air and latent sides; recovery of
  sigma_skill and beta_def too; corpus gate cap-hit rate under 1% of battles; corpus
  check observed_only_imputed_subset near 0.87.
- Answers: (b) overimpute measured battles through the outcome likelihood too;
  (c) rejection, SIR only on cap hit, log per-battle weight entropy then; (d) model stage
  keeps its independent joint refit (the circularity comparator stays the plain
  `joint_x_diff_prior` fit, so the gate still compares against something impute did not
  feed); (e) Rubin stays valid, one well-spaced theta draw per round on its own stream;
  (f) theta_shift before acceptance as now; PROB_FLOOR clamp identical to the model.
- LOW, disclose: the published scale needs its own theta fit; evaluate variants
  (collapse_three_level, equal weights, prior overrides) reuse rounds made for the
  primary model.
- **Pre-build data check (Haiku, read-only, general_war_corpus3, measured = est_troops_total):**
  missing rate defeat 0.339 (508/1,499), victory 0.335 (500/1,493), indecisive 0.487
  (116/238). Battles: 984 with no side missing, 175 with one, 494 with two or more. In
  one-missing battles the missing side is the loser 84 times and the winner 79. So
  missingness does not depend on win/loss, and the one-pass complete-case covariate fit
  holds for that. Indecisive battles are less often measured, at battle level. Most
  imputed battles have no measured side at all, so their x_diff comes from the
  covariate prior alone; that is where the constant `beta_out` shift did most of the
  damage, and where SMC changes the most.

### 18.12 SMC impute built and reviewed (2026-11-26)

- Built by Sonnet in worktree `../census-belli-smc`, branch `wip/smc-impute` (git
  worktree add; uncommitted). New `pipeline/imputers/smc.py`, `smc_theta.py`,
  `tests/unit/test_impute_smc.py` (20), `tests/model/smc_sim.py`,
  `tests/model/test_impute_smc_recovery.py` (slow, 570 s). Edits to imputers
  conditional/design/model/priors/outputs, modelers model (`build_measurement_model`),
  design (`structural_hash`), load (`check_round_design`), stages impute/model,
  agents/impute.yaml, pyproject (slow marker). `outcome_conditioning` default
  `covariate`. Unit 3074 pass, ruff and mypy clean (worker report).
- Synthetic: known theta, 800 battles: true-x slope 0.953, covariate 0.680,
  substantive 0.938. Theta beta forced 0.5 / ~0.95 / 1.5 -> pooled 0.655 / 0.938 / 1.222,
  linear, missing-information fraction f ~ 0.57. Fitted (500 battles, 8 rounds, truth
  1.0): covariate 0.824, substantive 0.883, theta 0.922.
- **BMR code review: PASS WITH NOTES, no CRITICAL/HIGH.** Proposal, acceptance,
  batching, beta_out removal, MNAR single application, streams, hash refusal all
  confirmed. Numbers consistent with pooled = (1-f) b_obs + f theta.
- To fix before the corpus run: M1 fitted gate |pooled - theta| < 2 sqrt((1+1/m)B/m)
  instead of +-0.3; M2 wrong-joint-prior synthetic case (justifies H1); M3 MNAR delta
  into the theta-fit x prior; M4 evaluate refuses or flags CV on substantive rounds
  until per-fold theta lands; L5 outcome digest (k_lo/k_hi, force_group) warn on
  mismatch; L6 assert plan covers every model battle; L7 model-params digest in the
  manifest; L10 KS cases for interval outcomes and a camp; print the joint fit on the
  800-battle sim (fixed point predicted 0.86). L8 `_THETA_STREAM = 1` collision with
  round 1: fix in the commit that switches the default. L9 disclose one-pass limits.
- Then: per-fold theta re-imputation in evaluate (H2), corpus3 A/B.
- **Fix round (Sonnet, same worktree):** M1-M4, L5-L7, L10 done; unit 3087 pass (two
  existing tests updated for new report/prep keys); ruff clean, mypy clean on changed
  files (2 pre-existing errors in test_evaluators_stage.py). M2 result: true sigma 0.5,
  truth 1.0, impute-derived prior 0.958, plain `joint_x_diff_prior` (sigma_w 1) 0.534.
  **So the model stage's own joint comparator can itself be biased; on corpus3 read the
  circularity gate with that in mind (pooled may sit above joint).** Slow test passes
  with a thin margin (|pooled - theta| 0.039 vs 0.069, 8 rounds), may flake on another
  seed. Known-skill observed-data estimate on the 800-battle sim 0.912 (not a full
  joint fit; reviewer's 0.86 unconfirmed). M4 guard: `check_cv_leak` raises on
  substantive rounds unless `allow_cv_leak_substantive`.
- Per-fold theta re-imputation (H2) started (Sonnet, same worktree). One BMR pass to
  cover fix round and CV together.
- **Per-fold CV re-imputation (Sonnet):** `pipeline/evaluators/reimpute.py`,
  `pipeline/imputers/refit_inputs.py` (impute persists `data/imputed/{scale}/refit_inputs.pkl`,
  sha256 in each manifest; evaluate on substantive rounds needs a fresh impute). Per
  fold: theta_f with loglik weight 0 on held-out, held-out battles dropped from the SMC
  plan, seed impute_seed + 1_000_003 (fold + 1), `cv_rounds` (3). Param `cv_reimpute`
  default true. Unit 3102 pass. Extra evaluate cost about 5 theta fits (~30 min).
- **BMR on fix round + CV: PASS WITH NOTES.** M-A leak: evaluate builds its design with
  `fill_camp_log_troops` from substantive rounds (camp credit shares in 3+ side battles
  carry all outcomes, ~4% of battles); use `inputs.model_design`. M-B: held-out x uses the
  plain prior (miscalibrated per M2); report impute-derived too, gate stays on plain for
  comparability. L-C priors digest for fold theta; L-D score arms on the common set;
  recovery test must assert theta vs truth. M2 overstates corpus bias (skills fixed at
  truth) but shows direction. **Circularity gate reading after SMC:** (1) pooled vs
  impute theta (M1 formula, consistency); (2) pooled vs observed_only and
  observed_only_imputed_subset (~0.87, the independent check; pooled above both points
  to double counting); (3) joint fit only as a lower reference, plus impute's posterior
  sigma vs sigma_w 1.0 (rerun comparator with that sigma if well below 1).
- **BMR acceptance for the first corpus3 run:** impute theta converged, cap-hit < 1%,
  SIR entropies, theta beta_force/sigma_skill/beta_def, covariate sigma vs 1.0, refit
  pickle size and sha; model no hash refusal or digest warnings, per-round beta spread,
  B and f, pooled within 2 sqrt((1+1/m)B/m) of theta, observed_only within ~0.05 of
  0.873; evaluate every fold converged, fold theta beta spread < 0.1, leak_affected
  false, held-out log/RPS/Brier no worse than run 206 on the same battles and prior;
  top-50 movers vs 206 to historiography (upset-heavy generals whose WAR fell).
- Fix round 2 (M-A, M-B, L-C, L-D, theta-vs-truth assert) started (Sonnet).
- **Fix round 2 done (Sonnet):** M-A CV uses persisted `inputs.model_design` via
  `cv_design` (hash checked), test goes through the stage path; M-B report adds
  `cv.imputed_impute_prior` (gate stays on plain); L-C `model_priors_digest` in manifest,
  warning `evaluate_cv_theta_priors_mismatch`; L-D `cv.common` with n_common and per-arm
  n_scored; recovery test asserts theta within 0.15 of truth (slow test not rerun).
  Unit 3108 pass, ruff clean, mypy clean on changed source (2 pre-existing errors in
  test_evaluators_stage.py). Footgun: CV scores outcomes from the persisted impute
  design, so re-run impute after any classify or override change before evaluate (the
  model stage's outcome-digest warning catches it there, evaluate does not).
- **Ready for:** merge `wip/smc-impute` to main (uncommitted in the worktree), set
  `outcome_conditioning: substantive`, fix `_THETA_STREAM` (L8) in the same commit, then
  corpus3 impute -> model -> evaluate with the BMR acceptance list above. Not run on any
  DB; the slow recovery test last ran before fix round 2.
- **Merged to main (2026-11-26):** default `outcome_conditioning: substantive`;
  `_THETA_STREAM = 1` replaced by `THETA_STREAM = 2_000_004` (test asserts it differs
  from every round generator); `test_theta_selection_is_stratified...` tolerances
  loosened (mean 0.05 -> 0.15, std rel 0.1 -> 0.2) because it pinned old-stream values.
  Unit 3109 pass, ruff clean, mypy clean (175 files), slow recovery test pass (covariate
  0.824, substantive 0.883, theta 0.922, |pooled - theta| 0.039 < 0.069).

### 18.13 Refit 12 discarded: SMC proposal defect (2026-11-27)

- Refit 12 (impute 208, model 250): pooled beta_force 0.542, below main theta 0.781
  (sd 0.131; sigma_skill 1.51, beta_def -0.39, c1 0.26, c2 10.7) and observed_only
  0.879. BMR reproduced run 208 exactly from `refit_inputs.pkl` (rounds match sides.csv
  to 1.8e-15). Acceptance likelihood, side mapping, sign and theta layout are correct
  (offline exact Gibbs step gives the latent posterior; model x_diff equals acceptance
  x_diff to 4e-15).
- **Defect:** `smc.py` `redraw_round` proposes from `battle_posterior(block, ctx.means)`
  with `ctx.means` fixed per round, including fresh prior draws for unseen polity and
  commander levels (tau_c 0.71, tau_p 0.38); only the within-battle residual (sigma
  0.32, ~0.45 sd on x_diff) is proposed, while theta's prior is the full marginal
  (x_sd ~1.0). Acceptance acts on ~20% of x_diff variance. Mean x_diff | outcome, none
  measured: rounds +0.136 / -0.017 vs latent +0.316 / -0.269; logistic slope 0.11 vs 0.24.
  Same flaw in per-fold CV (`reimpute.py`). Synthetic tests had small random-effect
  variance, so they passed.
- **Fix (Sonnet, worktree `../census-belli-speed`):** each candidate drawn from the
  full per-battle marginal (fresh posterior draw index, fresh unseen-level effects,
  battle effect, residual, reconcile likelihood); unseen levels independent per battle
  (decision, matches theta's prior). Regression test with dominant random effects must
  fail on the old proposal.
- Battle 60 is the only decisive-grade (k=4) battle; all 1,030 victories are k=3, so
  c2 -> 10.7 and the 5-level likelihood is effectively 3-level. All cap hits are there.
  Data check for battle 60's grade (historiography).
- Impute 10,997 s: covariate NUTS ~10,580 s (was 2,629 s total in run 164). Prime
  suspect `mcmc_cores: 4` -> PyMC `threadpool_limits(4)` BLAS oversubscription on the
  batched MvNormal; batch 2 resets cores to 1.
- Refit 12 ranking must not be published; run 206 stays current. Rerun from impute
  after the fix and BMR.
- **Fix reviewed (BMR, 2026-11-27): GO for a rerun from impute.** Proposal now equals
  the theta x-prior marginal (`smc.py` `marginal_proposer` ~446-523); acceptance exact.
  Corpus replay on run 208 inputs: mean x_diff none-measured win/loss +0.320/-0.253
  (latent +0.316/-0.269; old +0.136/-0.017), one +0.363/-0.211, both +0.295/-0.280;
  logistic slope none 0.448 (latent 0.473, old 0.112); first-accept index 3.44, 9 cap
  hits of 60,920 (battle 60); 17.5 s for 40 rounds. `smc_covariate_draws` 200 -> 1000.
  **Decision:** posterior index f and unseen-level effects are drawn independently per
  battle and candidate, so an imputed dataset is not one joint posterior-predictive draw
  across battles; between-round spread slightly understated (sd of group mean 0.054 vs
  0.069 latent), Rubin B for beta_force effect negligible (MEDIUM, accepted).
  **Prediction for the rerun:** pooled beta_force ~0.75 (0.72-0.79), within ~0.05 of its
  own theta, below observed_only 0.879. Below 0.70 or > 0.08 under theta means another
  defect.
- Merged to main's working tree (uncommitted): batch 1 parallel fits, batch 2
  bit-identical speedups (cores back to 1, save_warmup False, diagnostics reuse,
  compile-once `pipeline/reconcilers/compiled_sampler.py`), and this fix.
