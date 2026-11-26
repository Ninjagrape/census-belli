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
