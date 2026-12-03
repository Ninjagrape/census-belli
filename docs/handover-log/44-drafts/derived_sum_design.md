# Derived sums, bound drops and range lows: design (2026-11-29, refit 15)

Status: designed, not implemented, **needs BMR** (changes what a troop figure means: see "Ranking
meaning"). Read-only evidence: session scratchpad `731d8171-.../scratchpad/arch/a1-a7.py`, hist14 dump.
ov-0756..0760 (Marathon, Gefrees x2, Third Petersburg, Breda) supersede every other row on their
sides (load.py:376-401) and are left out of everything below.

## Facts (corpus3, reconcile run 380)

- 94 bound rows export (88 "at least", 6 "up to"); 93 bound-only sides. 73 of 87 floors are
  `infobox:derived_total` rows (infobox.py:532-597). lambda_lower (excess MEAN) = 0.066, lambda_upper
  = 0.254. One lambda per direction is shared by every row (model.py:1892-1950), so the 73 tight
  sums set the excess of the 14 stated floors too ("More than 50,000" at Trasimene acts as a point).
- `_derived_total` rules today: arms partition takes the max per arm; contingents (`other`) are
  summed; the larger partition wins; ranges contribute their low end (the high row is skipped);
  `naval` is an arm (Marathon: +100,000 oarsmen); words like reserve/unengaged/unarmed/civilian/
  committed are not read (Carthage MO "2,000 unarmed", Tarbes "(20,000 committed)").
- Range-low bug: textnorm.py:906-907 parses `lo` and `hi` independently, so "14–15,000" stores 14.
  Corpus3 rows with lo < hi/100 from this: **7 troop rows** (Globe Tavern 14, Gosselies 37, Third
  Petersburg 40 and 18, Kalach 150, Alesia 30 legionaries, Barbarossa 2.6; plus "0–16,000", a real 0)
  and **5 casualty rows** (20–25,000 captured, 7–8,000, 10–13,000, 5–6,000, ~2–3,000). The troop
  lows < 100 are then dropped by the plausibility floor, leaving a lone ceiling: 3 of the 6
  "up to" sides (Globe Tavern, Gosselies, Petersburg) are this bug, not source ceilings.
- Third Battle of Tapae: LB 20,000 and UB 30,000 share a context yet export as a ceiling only. Not
  diagnosed; implementer checks why the pair did not merge (claims.py:443-497).

## 1. Derived-sum rule (extractor)

Components = the side's personnel figures from one infobox source, after these exclusions (each
logged with a reason; new helper `is_non_combatant_figure(quantity)` beside textnorm.py:1105):
naval branch and crew words (oarsmen, rowers, sailors, seamen, crew); reserve, unengaged, not
engaged; unarmed, civilians, non-combatants, camp followers; a parenthesised alternative figure
("(20,000 committed)"); population scope; equipment and tiny counts (unchanged). Reinforcements and
"under <Name>" forces stay in: they fought.

| Case after exclusion | Output |
|---|---|
| 0 components | nothing (side missing, as now) |
| 1 component, others excluded | promote it to `total`, a point (as `_complete_total` does for a lone line) |
| Closed: one partition only; arms each named once, or contingents with distinct labels; no component itself "+"/over/at least | **point** `total`, value = sum, `is_lower_bound=False` |
| Closed and some components are ranges | **range pair**: LB = sum of lows, UB = sum of highs (points count in both), one shared context so claims.py merges it with range_var |
| Not closed: both partitions present, an arm repeated (Breda, Alexandria), a contingent label repeated (Genoa "garrison" x2: campaign or alternative figures), or a "+" component | **floor** as now, but a repeated label or arm contributes its max once |

Scope = the components' common scope, else `unknown` (as now). `is_estimate` = any component's.
Context: `derived: closed sum of N whole-side figures: <component contexts joined by "; ">` or
`derived: partial sum ... lower bound`, so `classify_regime` sees any marker the components carry
("Modern estimates") and a modern closed sum can supersede (load.py `_sides_with_modern_estimate`).
Phase-labelled components stay unsafe (unchanged).

Corpus3 effect on the 73 derived bound-only sides (simulation a6.py; the 4 overridden sides excluded
leaves 69): **45 point, 11 range, 12 floor, 1 promoted** (Carthage MO -> 4,000 armed). Floors that
remain: Jerusalem, Ad Decimum, Chinsurah, Lake George, Nicopolis, Vila Velha GB, Wandiwash x2, Upper
Baetis, Alexandria (Roman), Genoa (16,000 -> 10,000), Panormus. Six derived rows on sides that also
hold another total change class the same way. Bound-only sides fall from 93 to about 26
(about 25 floors: 12 partial sums + 13 stated; 1-2 ceilings: Tapae, Lycus if kept).

## 2. Excluding one report: new extract override kind `troop_report_drop`

Chosen over a `drop_bounds` flag on `troop_strength` (that kind requires a replacement figure;
Caesarea and Germanikeia have none, the honest state is "missing, impute it") and over a reconcile
scope rule (these are invalid claims, not scope errors; Lycus is the only branch ceiling and cavalry
is policy-whole, load.py:102-106, so a generic rule touches 0 other rows today). Target
`{battle, side, report}` where `report` is the row's extracted context (casefolded, exact), so
target_key (overrides.py:600) stays unique per row. Applied at extract before `troop_strength`;
removes matching non-derived `total` rows only (dropping a component would leave a stale derived
sum: raise); 0 or 2+ matches is an unmatched-override error; if the side is left with no troop
rows, re-add the `troop_total` gap to `battle.missing` (inverse of override_apply.py:265-274); notes
record the drop. Rows vanish from `troop_reports`; the override file is the audit trail.

```yaml
  - id: ov-0761
    kind: troop_report_drop
    target: {battle: Battle_of_Caesarea_654-cf9a92d235, side: Byzantine Empire, report: "Fewer than 100,000"}
    source: "Wikipedia, 'Battle of Caesarea' (654) infobox strength; no citation for the figure"
    note: "Unsourced ceiling, exported as 'up to 100,000'. Drop; the side is imputed."
  - id: ov-0762
    kind: troop_report_drop
    target: {battle: Battle_of_Germanikeia_949-9de18ccbc9, side: Hamdanid Dynasty, report: "More than 36,000"}
    source: "Wikipedia, 'Battle of Germanikeia' infobox; editor's inference from a military manual"
    note: "Not a source floor. Drop; the side is imputed."
  - id: ov-0763   # OPEN: drop, or keep as a whole-cavalry ceiling per load.py policy
    kind: troop_report_drop
    target: {battle: Battle_of_the_Lycus_950-3814ab2220, side: Hamdanid Dynasty, report: "Up to 14,000 cavalry"}
    source: "Wikipedia, 'Battle of the Lycus' (950) infobox strength"
    note: "Cavalry-branch figure promoted as a ceiling on the total; the force also held infantry."
```

Class (b) left as floors by the rule; need `troop_strength` figures from the historiography
reviewer before drafting: Chinsurah (garrison and reinforcement contingents), Lake George (rule gives
floor 820; infobox lists 220 + 600 militia + 600 Indians = 1,420, candidate point), Alexandria Roman
(4,000 initial vs 8,000 later), Genoa (two garrison figures). Carthage MO is fixed by the rule.

## 3. Ancient floors (class a): split the excess by bound kind, not by regime

Location is already covered: unlabelled pre-1800 rows, bounds included, carry the era inflation
`a_era * era` in eta (summarise.py:731-737, the same algebra as the model), so a Trasimene floor is
read as inflated. What is wrong is the excess: with derived rows mostly gone, give each kind its own
`lambda_lower[kind]`, kind in {stated, derived_partial} (and `lambda_upper` stays one, 1-2 rows,
prior-dominated: report it). A regime-specific excess for ancient floors would rest on ~5 rows; not
worth a parameter. Kind comes from the context prefix `derived: partial` (no SQL change).

## 4. Required changes

1. textnorm.py:906-907: when `lo` has no thousands group or multiplier and `hi` has either, and
   lo*scale <= hi with lo*scale >= hi/10, scale lo by hi's multiplier or 1000**(comma groups in hi).
   "14–15,000" -> 14,000; "150–160 thousand" -> 150,000; "2.6–2.9 million"; "10–11 legions (30–50,000)"
   -> 30,000; "0–16,000" and "800–1,200" unchanged. Shared by casualties.
2. infobox.py:532-597 rewrite `_derived_total` per §1 (return a list: point, range pair or floor);
   :613-658 mark non-combatant components; :734-776 `_complete_total` promotes a lone survivor.
3. overrides.py:148-169 kind + target keys, :519-540 `_validate_troop_report_drop` (value-free entry,
   reject `value`/`scope`); override_apply.py:222-284 `_apply_troop_report_drop`, registered first.
4. records.Report `bound_kind` from context in load.py `_build_troop_reports` (~:589-700);
   design.py:525-592 `bound_kind_index` for censor rows; model.py:1892-1950 `lambda_lower` with
   dims `bound_kind` under new param `bound_excess_by_kind: true` (agents/reconcile.yaml:279).
5. likelihood_export.py:187-217 + neutral.py:338-353, 435-481: `bnd_kind`, `bnd_nu_lower_draws`
   shape (n_draws, n_kinds), `bnd_version` 2; imputers/likelihood.py:190-257 accept v1 (one kind) and
   v2; conditional.py:322-393 and smc.py:442-523 use per-row 1/nu in the e-step mean.
6. Reconcile diagnostics: counts per bound kind and per derived class; disclosures.py:475 names the
   derived-sum rule and the number of dropped reports.

## 5. Unit tests

1. Range lows: the six strings above, both quantities; casualty "20–25,000 captured".
2. Derived: Burgos (closed point 24,500); Fuentes (range 34,850-38,000, merges via claims);
   Marathon components (naval + unengaged excluded, infantry promoted); Carthage MO (4,000 point);
   Tarbes (committed excluded, point 49,000); Breda (repeated arm, floor 1,370); Genoa (repeated
   label, floor 10,000); Wandiwash (mixed, floor); Zaragoza civilians excluded.
3. Derived context carries a component's modern marker -> regime modern_scholarly.
4. troop_report_drop: validates; removes exactly one row; 0 or 2 matches raise as unmatched; refuses a
   component; re-adds the troop gap; target_key distinct for two drops on one side.
5. Model: two kinds give two lambda_lower; `bound_excess_by_kind: false` is bit-identical to today;
   export/impute round-trip v2 and v1 npz; impute e-step with two nus matches brute-force sampling.

## 6. Refit 15 acceptance (from extract; backup first; offline LLM cache must cover resolve/classify)

- Extract: derived classes within 2 of §1 (45/11/12/1); 0 troop rows with lo < hi/100 except the
  real 0; ov-0761..0763 all matched; Caesarea and Germanikeia in missing_data_log.
- Reconcile: ~26 bound-only sides, every change from 93 listed by cause; lambda_lower per kind
  reported (stated expected well above 0.07); gates, ESS, rhat as refit 14; Tapae explained.
- Impute: bound diagnostics as refit 14 (outside q05/q95 <= 15%, wrong-side within 5 pt per kind).
- Censored variant: pg_dump/restore to an isolated DB, c3run copy pointing at it and its own data
  root; impute `bound_likelihood_in_impute: censored` + model on the same reconcile run; report
  top-50 delta. Never on general_war_corpus3.
- beta_force, FMI vs 379: within 2 x the impute-inclusive band (sd ~0.019) passes; beyond it, the
  shift must trace to changed battles (below).
- Top 50: no fixed 0.02 threshold. Decompose each mover (refit14/decomp method): pass when each
  mover's |dWAR| above the run-379-vs-337 MC band traces mostly to battles changed by this refit
  (derived class, dropped or re-scoped bounds, range-low fix, ov-0750, ov-0754..0763) and the rest of
  the top 50 is diffuse (median |dWAR| within the band, no sign bias).

## Ranking meaning (BMR must gate)

(1) A closed infobox arm list becomes a point: the infobox is taken as complete for 56 sides.
(2) Stated floors get their own excess, so ~13 sides (5 ancient) move up from their floor.
(3) Dropped reports turn 2-3 sides into imputed sides. (4) The range fix changes Globe Tavern and
Gosselies from lone ceilings to ranges. All four move force-ratio inputs.

## BMR review (2026-11-29)

Verdict: **GO WITH CHANGES**. No CRITICAL finding. Evidence: session scratchpad `bmr3/b1-b5.py`
(read-only, corpus3, neutral npz run 380).

### Facts re-derived

- Run 380 export: lambda_lower mean 0.066, sd 0.057; lambda_upper mean 0.254, sd 0.201 (prior
  HalfNormal(0.5): mean 0.40, sd 0.30). Bound sd 0.266 (0.401 ancient).
- The 13 stated floors (Caesarea and Germanikeia aside): 12 of 13 are on bound-only sides; only
  Trench (side 2424, "over 12,000 men (Asad)") shares a side with a point. Every pre-1800 one has
  c = 0.198-0.205, so the era inflation already puts the side 25-30% **below** its floor: Trasimene
  Carthage 39,200 from "More than 50,000", Heraclea Roman 35,300 from "at least 42,400", Saint Cast
  7,600 from "over 10,000", Dadaejin 4,700 from "at least 7,000".
- **Tapae is diagnosed, a different bug.** Both rows exist (67139 LB 20,000, 67140 UB 30,000, same
  context, both is_estimate). `drop_orphan_parenthetical_rows` (plausibility.py:274-286) drops the
  20,000: it sits inside parentheses, nothing is outside, and the same side/source holds a larger
  figure, which is the range's own high end. Corpus3: 1 of 601 range pairs today.
- **Lycus row is branch `cavalry`** (report 65812). §2 matches "non-derived `total` rows only", so
  ov-0763 as drafted is an unmatched-override error.

### Rulings on the four meaning changes

1. **Closed arm list as point: safe.** At nu 0.066 the old floor already sat ~7% above the sum, so
   the location change is <= ~0.07 log on 56 sides; the meaning was already "complete". Overcounts
   (Marathon oarsmen type) are equally wrong as a floor or a point (a floor says "at least the
   overcount"); the defence is the exclusion list, not the bound type. Regime/scope/sd: an ordinary
   point row of its regime (mostly unlabelled, so pre-1800 gets g + a_era*era), common scope else
   unknown, point-row sd plus range_var. Summed range ends add linearly, so (log(UB/LB)/4)^2 over-
   states the sum's spread: conservative, accept. Points only from infoboxes with no stated total
   (infobox.py:520 docstring), so no same-source double count.
2. **Split nu: accept, but both kinds will be prior-dominated.** 12 of 13 stated rows and all ~12
   partial floors are bound-only, so nu_kind is identified only by deconvolving floors against the
   mu_side population prior: near-zero information per row. Expect nu_stated ~0.3-0.4 (prior) with
   contraction near 0, and derived_partial similar. Consequence: the 13 sides move to about their
   floor (from 25-30% below), driven by the prior. No leak: kinds are separate parameters; theta and
   a_era lose pull from those rows (looser nu), they do not gain it; impute's c loadings do not
   depend on nu. Sampling: same structure as lambda_upper on 6 rows, which mixed.
   Leverage: Trasimene (Hannibal's own side, up = his WAR down) and Heraclea (Pyrrhus's opponent,
   up = his WAR up) are top-50 generals, so the size of their move is a prior choice.
3. **2-3 imputed sides: accept.** They lose the bound term and take the MNAR delta like any gap.
4. **Lone ceilings to ranges: accept** (Globe Tavern ~11,700 -> ~14,500). With Caesarea and Lycus
   dropped, Petersburg overridden and Tapae fixed, **0 ceilings remain**: lambda_upper is not built,
   `excess_draws` returns NaN, impute's check at likelihood.py:524-536 passes (no rows). Test it.

### Required changes

R1 (HIGH) plausibility.py:274-286: exclude rows sharing the row's own extracted_context from
   `largest`; test Tapae's context keeps both ends and merges.
R2 (HIGH) §2 / override_apply `_apply_troop_report_drop`: match any non-derived row of any branch;
   raise only if the row is a component of a derived row on that side and source. Test on Lycus.
R3 (HIGH) likelihood_export.py:249-253: `excess_draws` does `.reshape(-1)`; a (draw, bound_kind)
   lambda_lower flattens silently to n_draws*n_kinds. Export `bnd_nu_lower_draws` (n_draws, n_kinds)
   plus per-row `bnd_kind`, and assert axis 0 == theta.shape[0].
R4 (HIGH) impute per-kind path: likelihood.py:279-283 raises on any version != current, so accept
   v1 and v2 explicitly; :373-397 shape validation; :524-536 finite/positive check per kind with
   rows; records.py:116-146 `BoundModel.pick` returns per-kind nu from **one** draw index (keep the
   joint draw); bounds.py:236-248 `excess_inverse_means` indexes by row kind, not direction
   (callers conditional.py:514, :676, smc.py:511); bounds.py:216 diagnostic per kind.
R5 (MEDIUM) summarise.py:1786-1815 `_bound_excess_stats`: per-kind mean/sd/contraction (np.std
   over a vector variable pools kinds today).
R6 (MEDIUM) §1 regime: label the derived sum modern_scholarly only if **every** component carries
   the marker (else the components' common regime, else unlabelled). "Any" lets one "(modern
   estimate)" component make the sum a zero-bias anchor and, via `drop_superseded_by_modern`, drop
   every other total on the side.
R7 (MEDIUM) Derived rows carry component figures in their context. Unit test: every derived point,
   range and floor row survives `filter_troop_reports` (orphan-parenthetical, parenthetical-sub-
   figure, non-personnel); acceptance counts loaded derived rows = extracted minus superseded.

### Acceptance (§6) amendments

- Replace "stated expected well above 0.07" (true by the prior) with: per-kind mean, sd and
  contraction reported; contraction < 0.2 stated as prior-dominated in the README/disclosure.
- The censored variant is 1/nu = 0, the upper end of the floor-excess prior; refit 14 (nu 0.066) is
  the lower end. Report the stated-floor battles' generals (Hannibal, Pyrrhus at minimum) in both
  deltas; no extra prior-sensitivity run needed unless a top-10 general moves by more than its
  war_sd between the two ends.
- Impute per-kind bound diagnostics on ~12 sides each are too noisy for +-5 pt (one side is ~8
  pt): apply the 15% and +-5 pt gates pooled over kinds, report per kind only.
- Tapae: ranged (LB and UB both loaded and merged), not "explained".
- Caesarea, Germanikeia, Lycus gaps in missing_data_log with a non-null missingness type after
  classify. Unit test that 0 ceilings builds no lambda_upper and impute raises nothing.

## BMR code review (2026-12-02)

Verdict on the combined diff (worktree `../census-belli-boundkind`, extractor + bound-kind workers):
**PASS WITH NOTES**. Statistical side clean (one joint draw across kinds and theta, R3 assert, no
parameter for an empty kind, 0 ceilings end to end, R4, R5). ov-0761..0766 validate.

- H1 derived_sum.py: unsafe (labelled/phase) figures skipped silently while the list can still close
  or promote. Fix: an unsafe skip makes the list not closed, no promotion.
- H2 textnorm.py `_RESERVE_RE`: bare "reserve(s)" is a formation name (Croix d'Orade cavalry reserves
  fought). Fix: explicit non-engagement wording excludes and keeps closed; bare reserve excludes but
  forces a floor.
- M1 infobox.py: promote only contingent survivors; arm survivors go to load.py `lone_branch`.
- M2 override_apply.py: re-add the troop gap when no total or promotable personnel row remains.
- LOW: extract logs counts per derived class, promotions, reserve floors, unsafe-skip floors; an
  unmerged closed-range half classes as derived_partial (count it); disclosure counts drops from the
  current overrides file; README needs the per-kind contraction sentence.
- Deviations accepted: is_estimate from any component (no troop effect); campaign components left in;
  lone "up to" component -> floor; range pair not droppable (loud error); logp equivalence test.

Acceptance additions: H1-affected closed points/promotions 0 after the fix; every reserve exclusion
listed, Croix d'Orade to historiography-reviewer; arm-survivor promotions reported with lone_branch;
derived_closed_range_rows - 2 x derived ranges merged ~ 0.

## Refit 15 first extract: regression and fixes (2026-12-02)

Leg 1 (reconcile 424) lost 13 sides' only figure: `parenthetical_alternative` excluded a lone
bracketed figure ("6 Legions (30,000 approx)", Tapae "(possibly 20,000-30,000)"). Also Genoa
repeated label emitted nothing, trailing "(unengaged)/(reserves)" unread, Giarabub unit counts summed
as men (3), Poljana "soldiers and civilians" excluded. Refit 15 voided (user), leg 2 killed (dangling
impute run 425, completed_at NULL, harmless). Fixes in worktree `../census-belli-extractfix`.
BMR round 1 on the fixes: FAIL. HIGH rule A compared against any earlier larger figure in the field
(Kufra "1 FFF Battalion (350 men)<br>1 LRDG (76 men)" -> 350, true 426): now same-line headcount
only, ranges one verdict. MEDIUM: formation-skipped survivor with label/arm -> floor; repeated-arm
floors accepted as an M1 amendment (Ruspina, Shepherdstown, Krasny Bor, Badr) and counted; bare
reserve larger than the rest -> no derived row (Croix d'Orade). LOW accepted: `bracketed_year`
(3 ship-year rows), unit-noun list. Acceptance additions: Kufra FF 426 / Italy 430; 0 cross-line
parenthetical exclusions (logged per exclusion); tally `arm_repeat_floors`,
`promotions_with_formations` (0); Croix no floor below its reserve figure; diff extract vs the
worker's comparison output and explain every changed side.

Rerun (2026-12-02): fixes ported after BMR round 1 (same-line rule A; formation-skipped labelled
survivor -> floor; dominant bare reserve -> no derived row; tally keys added). Reconcile run 426
failed the blocking gate `reports_honoured` on Ajnadayn 634 Byzantine (rows 10,000 and "c. 20,000",
unchanged): infobox noise sd fell (ancient 0.395 -> 0.308) with the restored bracketed rows, so the
two-row side's interval sits in the 0.69-log gap between its reports. Accepted by the user as a
known marginal violation; to disclose. lambda_lower: stated 0.146; derived_partial 0.407, contraction
0.20 (prior-dominated bar).

## Refit 15 acceptance and reviews (2026-12-02)

Runs: reconcile 426, impute 427, model 469. Acceptance numbers are in handover.md §000. BMR verdict: PASS WITH DISCLOSURES, conditional on the censored variant (no top-10 general moving more than its war_sd).

Amendments to §6:
- The top-50 band from 337 vs 379 measures model noise only (bit-identical x_diff). A refit cannot pass it. Replace with an impute-inclusive band from two impute seeds on one reconcile run.
- closed_points 49 vs 45 is explained by the regression fixes; record the per-side diff (new2 vs new3).

Disclosure sentences (BMR):
- Thirteen troop figures stated as minimums ('at least', 'more than') and about a dozen floors derived from incomplete arm lists each get their own excess above the floor. The data say almost nothing about either excess (posterior contraction 0.20 or less), so how far those sides sit above their floor is a prior choice. This touches Trasimene (Hannibal) and Heraclea (Pyrrhus).
- Where an infobox lists every component of an army, the sum is treated as a point estimate (49 sides), so the infobox is taken as complete.
- One reconciled side, the Byzantine army at Ajnadayn (634), has an interval that lies between its two source figures (10,000 and c. 20,000) without covering either.
- The force-ratio coefficient is lower than in earlier fits (0.73 against 0.77) because outcome-informed imputations on sides with only a floor were replaced by the floors themselves. Some credit for winning therefore moves from army size to commander skill, and most top-50 generals rise slightly (median change +0.01 WAR, none by more than 0.19 of their WAR sd).
- Imputed troop numbers differ from observed ones within several eras, which is expected when small, obscure battles are both smaller and less documented.

Historiography (arm_repeat_floor, queued for refit 16 by user choice): the rule keeps the largest repeated arm as a floor. It fits phases and alternative estimates (Shepherdstown, Operation Badr, Alexandria 47 BC, Lutetia) and undercounts distinct contingents: Ruspina Pompeians (9,600 Numidian + 1,600 Gallic/Germanic cavalry, floor should be 11,200), Wandiwash British (4,330 not 2,150), Wandiwash French (about 6,850 not 3,300; Maratha branch unclear), Upper Baetis Carthage (about 24,000 not 15,000). Unsure: Krasny Bor, Nicopolis 48 BC, Vila Velha. Proposed fix: repeats whose labels carry different ethnic or unit qualifiers sum; repeats differing by date, "modern" or as ranges stay alternatives. Croix d'Orade: the "reserves" cavalry sits inside the stated 1,830-2,350 total, so the no-derived-row outcome is harmless though the reserve reasoning does not fit this case.

Censored variant (impute 470, model 512 on DB copy general_war_corpus3_variant, same reconcile 426 draws): BMR condition met. Top-50 overlap 50/50, median |dWAR| 0.0166 war_sd, no top-10 general moves more than 0.06 of its war_sd. Hannibal rank 5 in 423, 469 and 512 (6.051, 6.312, 6.194); Pyrrhus about rank 2826 throughout. beta_force 0.7311 vs 0.7290. The censored likelihood raises the median imputed excess above the floor from 0.100 to 0.781 (log scale) with almost no ranking effect, so the exgaussian floor-excess prior is not what places the top 50. Model 469 is cleared for publication with the disclosures above.

## Refit 16 prep (2026-12-02, later session)

User decisions: a plain figure beside a qualified one keeps the larger (Upper Baetis, Nicopolis); a fully qualified list sums across arms and contingents; floors get a `troop_strength` `{floor: N}` form; Ruspina takes a range, not a floor.

Rule (derived_sum.py): the qualifier is the words before the first arm or personnel noun, minus unit, generic and date stop-lists (a label with no noun uses all its words). Qualifiers compare as stems ("ies"/"ied" -> "y", else one trailing "s"). Repeats of one arm sum only when every repeat is qualified, none is a range, and no two stem sets are equal or nested. Arms and contingents sum together only when every component is qualified, none share arm and stem, and no noun-less contingent shares a stem with an arm (a contingent naming an arm, "Indian sepoys", is allowed). Any sum stays a partial floor. New tally keys `qualified_repeat_sums`, `cross_partition_sums`. Unit values: Ruspina 11,200, Wandiwash British 4,330 and French 6,850; unchanged Upper Baetis 15,000, Shepherdstown 2,000, Alexandria 8,800, Nicopolis 31,000, Vila Velha 250, Krasny Bor 43,000, Badr (real field) 90,000.

Override floor: `{floor: N}` writes one lower-bound total row replacing the side's rows; load.py classes an override lone lower bound as `derived_partial`; counted separately as `override_floor` in reconcile counts.

BMR (Opus) on the first diff: rule FAIL (A1 plural stems, A2 leftover source/phase words, A3 nested qualifiers), floor PASS WITH NOTES (B1 a floor cannot represent Ruspina: the side would sit near 16k against about 42k; B2 derived_partial is right; B3 comment, B4 counter). All fixed as the reviewer proposed, with refusal tests; not re-reviewed by BMR.

Refit 16 acceptance additions (BMR): list every `derived_sum_qualified_repeat_sum` and `derived_sum_cross_partition_sum` event with its components for historiography-reviewer; flag any new or changed floor above the smallest point report on its side (double-count signature); explain every change in `bound_derived_partial`; report lambda_lower[derived_partial] in 469's reconcile and refit 16's, and the Ruspina Pompeian posterior median against the override range.

Overrides drafted, not added, awaiting user sign-off (draft in the session scratchpad `refit16_overrides_draft.yaml`, figures from a Sonnet historiography pass): ov-0767 Ruspina Pompeians 10,500-42,500 (Bellum Africum 19: 8,000 Numidian, 1,600 Gallic/German, 900 under Petreius, about 32,000 light infantry; the infobox 9,600 is probably 8,000 + 1,600); ov-0768 Wandiwash British 4,330-5,330 (FIBIS 1,250 Indian horse); ov-0769 Wandiwash French 3,850-6,850 (Marathas absent from the battle narrative); ov-0770 Upper Baetis Carthage floor 24,000 (Livy not read). Ruspina disclosure (disclosures.py:88-90) wrongly says "infantry"; proposed split: Yellow Bayou floor sentence, and a Ruspina range sentence.
