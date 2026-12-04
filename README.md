# General WAR

Ranking military commanders throughout history with a Bayesian Wins Above
Replacement model, and being honest about how much we do not know.

The idea comes from [Ethan Arsht's "Napoleon was the best general ever, and the
math proves it"](https://towardsdatascience.com/napoleon-was-the-best-general-ever-and-the-math-proves-it-86efed303eeb/),
which borrowed baseball's WAR framework for generals. This project keeps the
framework and rebuilds the data and the statistics underneath it.

> **Status: draft ranking.** All nine pipeline stages run end to end on a
> 1,652-battle corpus with 550 cited manual corrections applied. The current
> fit (model run 557, December 2026) converges, predicts held-out battles at
> 68% accuracy, and passed both a statistical review and a domain review. It
> rebuilt troop totals from infobox component lists and gave "at least"
> figures their own floor model, and it kept the top 20 of run 337 except that
> Souham replaces Totila at 20. The ranking
> is still marked a draft while the remaining caveats are open. Treat the
> numbers below as a draft. See [Findings so far](#findings-so-far)
> and [Known limitations](#known-limitations).

## What this adds to the original

Arsht's version scraped one Wikipedia infobox per battle, fitted an expected
outcome from the troop numbers in it, and credited each general with the
difference between what happened and what was expected, as a single number.
This project keeps that idea and changes almost everything underneath it:

| | Original approach | This project |
|---|---|---|
| **Troop numbers** | One infobox figure, taken as given | Every report from every source kept, then reconciled by a model that estimates each source's bias. Ancient inflation is a prior fitted to 45 cited cases, keyed on whether a figure is an ancient claim or a modern estimate rather than on the source document |
| **Force ratios** | Ratio of the two infobox figures | Computed on a regime-neutral scale, so a battle where one side's figure is a modern estimate and the other's an ancient claim is not tilted |
| **Missing data** | Rows dropped or filled with a sentinel | Every missing field logged and classified (MCAR/MAR/MNAR), then multiply imputed by a joint Bayesian model, with results pooled by Rubin's rules |
| **Who commanded** | Infobox commanders credited as listed | Command roles and hierarchy classified per battle; credit split by attribution weight, so Agrippa, not Octavian, gets Actium |
| **Who is who** | Names as written | Commanders linked to Wikidata identities, with a matcher built to prefer splitting two people over wrongly merging them, and a lifespan guard against namesakes |
| **Skill** | Sum of outcome surpluses | Hierarchical Bayesian Bradley-Terry model on graded outcomes, with skills shrunk towards a population and uncertainty carried through |
| **WAR** | Realised: outcome minus expectation | Expected WAR against a 40th-percentile replacement commander, so a lucky 3-0 record does not read as certain greatness |
| **Output** | A point score per general | A posterior per general with credible intervals; overlapping generals are reported as inseparable |
| **Corrections** | None | A cited, reviewed overrides file for the errors no rule can catch, re-applied on every run and guarded so a correction cannot silently stop applying |
| **Checking it** | Nothing beyond the fit | Quality gates between every stage, parameter-recovery tests on synthetic data, a check that imputation is not feeding the model its own outcomes, held-out prediction, sensitivity analysis, and independent domain and statistical reviews |

## What problem this is trying to solve

"Who was the greatest general?" is normally answered with a list and an
argument. Turning it into a measurement means answering some harder questions
first, and most of the work here is in those rather than in the model:

**A win is not a win.** Winning while outnumbered three to one is not the same
achievement as winning with three to one in your favour. WAR asks what a
*replacement-level* commander would have been expected to do with the same
army, against the same opponent, and credits the difference.

**The troop numbers are mostly wrong.** Ancient sources inflate, chroniclers
copy each other, and modern estimates disagree by factors of three. Rather than
picking one figure, every reported number is stored as its own row with its
source, and a source-disagreement model estimates each source's bias to produce
a best estimate with a credible interval.

**Missing data is not missing at random.** A battle with no recorded troop
numbers is usually a small or poorly documented one, and dropping those rows
would quietly bias the corpus towards famous battles. Every missing field is
logged and classified, then multiply imputed, and the model is fitted across
the imputed datasets and pooled.

**Who actually commanded?** Octavian was present at Actium; Agrippa ran the
battle. Crediting the nominal commander is the single largest source of error
in a naive version of this, so command role and hierarchy are classified per
battle, and each commander carries an attribution weight.

**The uncertainty is the result.** Every general gets a posterior, not a point
score. Where two commanders' intervals overlap, the honest answer is that the
data cannot separate them, and the output says so rather than ranking them
anyway.

## How it works

A nine-stage pipeline. Each stage has a spec in `agents/<stage>.yaml` declaring
its inputs, outputs, prompt and quality gates, and a runner in
`pipeline/stages/`. Stages are idempotent, so any one can be re-run, and
re-running a stage means re-running every stage after it.

| # | Stage | What it does | Status (December 2026, run 557) |
|---|-------|--------------|--------|
| 1 | `crawl` | Fetch Wikipedia battle lists and articles, Wikidata, DBpedia, citations | Built, run on the 1,652-battle corpus |
| 2 | `extract` | Parse infoboxes, map Wikidata and DBpedia, decide outcomes, apply cited corrections | Built, run; the LLM passage pass is deliberately left unanswered, so its gates are skipped |
| 3 | `resolve` | Link commanders to Wikidata identities, guard against namesakes | Built, run; gates pass, with a warning for 3 probable duplicate generals |
| 4 | `reconcile` | Source-disagreement model over troop and casualty reports | Built, run, converged; one accepted check failure (Ajnadayn, see below) |
| 5 | `classify` | Battle types, command roles, attribution weights, missingness types | Built, run; gates pass, with a warning for 545 unclassified commander rows |
| 6 | `impute` | Multiple imputation of troop strengths (40 rounds) | Built, run, converged; the per-era distribution check warns |
| 7 | `model` | Hierarchical Bayesian Bradley-Terry fit per round, pooled; WAR | Built, run, converged (1,523 of 1,652 battles) |
| 8 | `evaluate` | Held-out prediction, predictive checks, sensitivity analysis | Built, run, 5 of 5 gates pass |
| 9 | `report` | Rankings with credible intervals, interactive explorer | Built, run, every gate passes; a draft |

Between stages the orchestrator runs that stage's quality gates, real SQL
against the database or checks on the stage's own artefacts, and halts if an
error-severity gate fails.

## Methodology

This section describes what the pipeline does on the current corpus. The
standing design notes, with the reasoning behind each choice, are under
`docs/handover/9.*.md`.

### Corpus

The battle list is Ethan Arsht's reference set, crawled from English Wikipedia
with each battle's Wikidata and DBpedia records and its citation pages: 236
battles and 420 belligerent sides, ancient to modern. 26 battle rows are
duplicate shells with no sides and never reach the model; campaigns
(operations, wars, sieges over two years, and battles dated only to a decade
or century) are typed as such and excluded from the fit.

### Extraction

Infoboxes are parsed from wikitext (with an HTML fallback) into dates,
belligerents, commanders, strengths and casualties. Every strength and
casualty figure becomes its own report row with its source, its claim regime
(an ancient claim, a modern scholarly estimate, or unlabelled) and its scope.
BC dates are stored with astronomical year numbering so that intervals
subtract correctly across 1 BC / AD 1, and each date carries its precision.

Outcomes come from the infobox result line ("Union victory", "Roman pyrrhic
victory"), mapped onto the sides deterministically. Battles still without an
outcome get one targeted LLM request (Claude Sonnet) reading the article's
lead; the grade (decisive, plain, pyrrhic) never comes from the LLM.

All LLM work runs offline by default: a stage writes its uncached requests to
a batch file and stops, the batch is answered by Claude Code subagents
(Haiku for extraction and resolution, Sonnet for classification), every
answer is cached against a hash of its request, and the stage is re-run.
Extract's article-passage pass, about 14,700 requests, has deliberately not
been answered, so troop figures and their scope come from infoboxes only.

### Resolving who is who

Commander mentions are grouped by normalised name and matched against
Wikidata person candidates fetched over SPARQL: exact label or alias matches
first, then fuzzy matches above a threshold that must beat the runner-up by a
margin, then an LLM disambiguation for the groups still ambiguous. A lifespan
guard rejects any link where the battle falls outside the candidate's command
window (from age 15 to death, widened when Wikidata gives only a decade or
century), detaches mentions that fall outside it, and splits a name group
whose battles span more than one career. When the LLM is uncertain, the
mention becomes a separate corpus-local general rather than a guess. Links the
stage no longer makes are pruned, and the affected side's attribution is reset
so it is recomputed.

### Reconciling troop numbers

Reports are de-duplicated into lineages (copies add no information), then fit
by a source-disagreement model in PyMC: each side has a latent true strength,
each source type and claim regime a bias, with a Student-t likelihood for
point figures and dedicated likelihoods for "up to" and "at least" bounds.
Ancient inflation is a prior fitted to 45 cited cases (pooled about 3.2x).
Because asymmetric labelling would tilt force ratios, the force ratio the
model uses comes from a second, regime-neutral fit. Each side gets a best
estimate with a 95% interval; a side known from one report keeps an honestly
wide interval (roughly 0.24x to 4.3x).

### Classifying command and missingness

A side with one named commander gives that commander full credit. A side with
several is classified by an LLM reading the article (role, hierarchy rank,
who reports to whom, attribution weight), checked against rules: weights sum
to 1, one top rank or co-commanders, no reporting cycles. An answer that fails
the rules is rejected and the side falls back to an equal split. Battle types
(field, siege, naval, campaign) are set by rules. Every missing field is
classified as missing completely at random, at random, or not at random.

### Imputation

Troop strengths are imputed by one joint Bayesian model: log strength by era,
battle type, outcome, a polity random effect and a commander size effect, with
a per-battle effect. Observed sides enter as reconcile's posterior with
reconcile's prior divided out, so nothing is shrunk twice, and every side is
re-drawn in each round (overimputation) to avoid attenuating the force effect.
Reconcile's shared measurement error is carried into every round. Twenty
imputed datasets are written; missing-at-random is the primary assumption,
with a not-at-random shift in the sensitivity grid.

### The model and WAR

For each imputed dataset, a hierarchical ordinal Bradley-Terry model is fitted
in PyMC (sampled with nutpie): the graded outcome of a battle depends on the
difference in the two sides' attribution-weighted commander skill, the
log force ratio, and a defender term, through symmetric ordinal cutpoints so
that which side is listed first carries no information. Skills are drawn from
one shared population, sides with no creditable commander are latent, and
naval and aerial battles get a fixed offset. The twenty fits are pooled and
their uncertainty combined by Rubin's rules; every round must converge or
nothing is written.

WAR is expected WAR: in each battle, the side's expected score with its
commanders' fitted skill minus its expected score with a replacement-level
commander (the 40th percentile of the skill distribution, per posterior draw),
split among the side's commanders by attribution weight and summed over their
battles. Generals with at least three credited battles form the headline
ranking; the rest are listed without a rank.

### Manual corrections

Some errors are row-level and no rule can catch them: a namesake linked to the
wrong person, a coalition labelled by its first member, a battle whose result
the infobox leaves to the prose. These go in `config/overrides.yaml`, one
entry per correction, each with a citation and a reviewer. The stage that
owns each field re-applies its entries on every run, after its own logic, and
a gate fails the run if any entry stops matching its target. The current file
holds 503 entries, drafted by a domain-review agent and read and approved by
the project owner.

### Evaluation and review

Evaluate refits the model in five cross-validation folds and scores held-out
battles (accuracy against 0.5, Brier score), runs prior and posterior
predictive checks, compares the force effect against a joint latent-troops
model to measure circularity (imputation conditioned on outcomes), and refits
eleven sensitivity variants (equal attribution, observed-only, weak
hyperpriors, field commanders only, three-level outcomes and others) to see
whether the top of the ranking survives them. Before any ranking is read, two
independent reviews run: a historiography review of the data and a Bayesian
review of the inference.

## Findings so far

**Draft.** Model run 557, December 2026, on the 1,652-battle corpus with 550
corrections applied. The model credits 1,523 battles and 2,853 generals; 511
have three or more credited battles and form the headline ranking. Every
row's interval overlaps the next row's, so neighbouring positions are not
firmly ordered. The full ranking, the within-war ranks and every disclosure
are in the report the pipeline writes (`data/<corpus>/processed/report/`).

| # | General | Battles | WAR (95% interval) |
|---|---|---|---|
| 1 | Napoleon | 77 | 15.6 (11.0 to 20.1) |
| 2 | Khalid ibn al-Walid * | 33 | 11.2 (8.4 to 14.0) |
| 3 | Julius Caesar | 21 | 8.5 (5.3 to 11.3) |
| 4 | Duke of Wellington | 31 | 7.3 (3.7 to 10.7) |
| 5 | Hannibal | 26 | 6.3 (2.3 to 10.3) |
| 6 | Alexander the Great | 16 | 4.6 (2.6 to 6.5) |
| 7 | Frederick II of Prussia | 22 | 4.4 (0.6 to 7.9) |
| 8 | Jean-de-Dieu Soult | 30 | 4.0 (1.2 to 6.8) |
| 9 | André Masséna | 37 | 3.3 (1.0 to 5.7) |
| 10 | Louis-Gabriel Suchet | 18 | 3.0 (0.5 to 5.5) |
| 11 | Nathan Bedford Forrest | 18 | 2.8 (0.9 to 4.6) |
| 12 | Yi Sun-sin | 12 | 2.6 (0.9 to 4.5) |
| 13 | Michel Ney | 35 | 2.6 (0.5 to 4.8) |
| 14 | Marcus Claudius Marcellus ** | 5 | 2.5 (1.0 to 3.7) |
| 15 | Joachim Murat | 20 | 2.1 (0.7 to 3.5) |
| 16 | Belisarius | 12 | 2.1 (0.4 to 3.8) |
| 17 | Charles XIV John of Sweden | 14 | 2.0 (0.7 to 3.2) |
| 18 | Jean Baptiste Kléber | 12 | 1.9 (0.2 to 3.6) |
| 19 | Louis-Nicolas Davout | 18 | 1.9 (0.7 to 3.0) |
| 20 | Joseph Souham | 7 | 1.9 (0.7 to 2.9) |

\* His Iraq campaign of 633 rests largely on one late tradition (Sayf ibn
Umar), and his overall command at several Syrian battles is disputed in the
sources.

\*\* Thin record: five credited battles, and two of his known battles
(Numistro, Venusia) are missing from the corpus.

**What holds up.**
- The fit is sound: every imputation round converged, and the statistical
  review passed the sampler, pooling, imputation and WAR arithmetic, with
  notes.
- Held-out accuracy is 68% on 1,409 battles (against 50% for orientation-free
  prediction), with a Brier score of 0.20. The 75% of the earlier
  236-battle fit is not comparable: that corpus was much smaller and built
  around famous careers.
- The top of the ranking is stable: a refit under another seed keeps 19 of
  the top 20, and each of the 20 sensitivity variants keeps at least 14 of
  them (most keep 18 or 19; using only observed troop numbers keeps 14).
  Against run 337 the top 20 differs by one member (Souham replaces Totila;
  Ney and Yi Sun-sin, Belisarius and Murat, Davout and Charles XIV swap
  neighbouring places),
  and against the previous refit the top 50 gained and lost no one, with no
  general moving more than three places and none by more than 0.13 of
  their WAR sd.
- Sides with only an "at least" figure or a partial list of contingents are
  modelled as floors with an unknown excess above them. Refitting with hard
  censoring at the floor instead left the top 50 unchanged and moved no top-10
  general by more than a tenth of their WAR sd, so that modelling choice does
  not drive the ranking.
- Imputation of missing troop numbers conditions on outcomes in a way
  compatible with the outcome model, and the circularity check passes. The
  pooled force slope is 0.73, lower than run 337's 0.77 because floor-only
  sides are now imputed from their floors, which moves a little credit for
  winning from army size to commander skill.

**What to read with care.**
- **WAR is expected WAR and shared side performance.** A general rated above
  replacement gains WAR even from battles they lost, and subordinates inherit
  part of their leader's result, so the Napoleonic marshals partly reflect
  Napoleon's battles.
- **Cross-era placement is assumed, not measured.** 23 of the top 50 sit
  outside the largest connected group of battles and are placed relative to
  it by the shared skill prior alone.
- **Troop numbers.** Only 24 of 3,049 credited sides have a total reconciled
  from two or more independent sources; 943 are imputed. Where an infobox
  lists every contingent, the sum is taken as the whole force, so a list that
  omits a contingent understates that side. 32 sides report casualties above
  their troop total, usually because the casualty figure counts civilians or
  prisoners or covers a wider scope.
- **Ajnadayn (634).** The reconciled Byzantine total lies between its two
  source figures (10,000 and c. 20,000) without covering either, a known
  marginal failure of the reconcile check accepted for this refit.
- **Coverage.** No credited battle falls in 201 to 102 BC, 1 BC to AD 99, 200
  to 499, 1000 to 1199, 1300 to 1499 or the 1600s, and 189 of the 511 headline
  generals are Revolutionary or Napoleonic.
- **The article prose was not read.** Everything comes from infoboxes,
  structured data and targeted requests.

**Changes in this refit.** Five troop figures were set by overrides from a
web-checked review: Jerusalem 1948 (Transjordan 3,500 to 5,000), Alexandria 30
BC (Antony, a floor of 28,000), Fort Beausejour (France 400 to 500, Britain
2,270 to 2,670) and Fort Ligonier (France 440 to 590). This takes the small fort
garrisons out of the pooled floor excess, which falls from 0.57 to 0.37. Troop
totals are still built from infobox component lists where no total is stated: a
complete list gives the whole force (47 sides), a partial one or one whose
contingents may overlap a floor. Bracketed alternative figures, non-combatants
and ambiguous reserves are left out of the sums. Ruspina is now a range of
10,500 to 42,500, with the model placing the Pompeian side at about 20,600.

**Chaeronea casualties.** The stored casualty figure for the Athenian-Theban
side understates its losses. Diodorus (16.86) records more than 1,000
Athenians killed and 2,000 captured, with the Thebans also heavy, so the
stored figure is a lower bound of unknown size. Casualties do not enter the
model or the ranking.

## Getting started

Requires Python 3.11+ and PostgreSQL 15+.

```bash
git clone https://github.com/<owner>/census-belli.git
cd census-belli
pip install -e ".[dev]"
```

Configure the environment. Copy the example and fill it in:

```bash
cp .env.example .env
```

| Variable | Needed for | Notes |
|---|---|---|
| `DATABASE_URL` | everything | `postgresql+psycopg://user:password@localhost:5432/general_war` |
| `ANTHROPIC_API_KEY` | optional | Only for a stage set to `llm_mode: api`. The default, `offline`, needs no key: LLM requests go to a batch file answered by `/process-llm-batch` in Claude Code |
| `LOG_LEVEL` | optional | `DEBUG`, `INFO` (default), `WARNING`, `ERROR` |

`.env` is read on startup and never overrides a variable you have already
exported. Save it as **UTF-8**: a PowerShell redirect writes UTF-16, which
most tooling cannot read.

Create the database and apply the schema:

```bash
createdb general_war
python -m pipeline.db --apply-schema
alembic upgrade head
```

Then run the pipeline, or a range of it:

```bash
python -m pipeline.orchestrator --stages all
python -m pipeline.orchestrator --stages crawl,extract
python -m pipeline.orchestrator --stages model --config config/model_default.yaml
```

A stage that defers LLM requests stops the pipeline and names its batch file;
answer it with `/process-llm-batch <file>` in Claude Code and re-run the stage.
`--continue-past-deferred` runs later stages on deterministic data meanwhile.

A Docker Compose file is included for the database if you would rather not
install PostgreSQL locally. It has never been run, so treat it as a starting point.

## Development

```bash
export DATABASE_URL="postgresql+psycopg://general_war:general_war@127.0.0.1:5432/general_war"

ruff check pipeline/ tests/ scripts/ alembic/
python -m mypy pipeline/          # strict
python -m pytest tests/ -q -m "not live and not model"
pre-commit install
```

**Export `DATABASE_URL` before running the tests.** Without it the integration
tests skip rather than fail, and a green run with skips looks almost identical
to a green run without, which has twice hidden a real defect here. CI
provisions a PostgreSQL service and fails the build if anything skips. The
statistical recovery tests are marked `model` and run one file at a time
(about 30 minutes in total).

Some tests make real requests to Wikipedia and DBpedia. They are skipped unless
you ask for them, and they never run in CI:

```bash
GENERAL_WAR_LIVE_CRAWL=1 python -m pytest tests/integration/test_crawl_live.py -v
```

They are worth running. Every systematic bug found in this project so far was
found by pointing the code at something real, not by reading it and not by
adding fixtures, including one that had silently disabled an entire data
source across two stages, and one that labelled every naval battle a land
engagement while 73 unit tests passed.

## Inspecting pipeline data

A read-only Streamlit dashboard shows the data at each stage: table sizes, crawl and extract completeness, resolve outcomes, reconcile reports against estimates, classify attribution, imputation rounds, quality gates and a per-battle drill-down.

```bash
pip install -e ".[inspect]"
streamlit run scripts/inspector_app.py
```

The database URL defaults to `INSPECT_DATABASE_URL`, else `DATABASE_URL`, and can be changed in the sidebar. Every connection is opened with `default_transaction_read_only=on`, so the dashboard cannot write.

The report stage also writes `data/processed/report/explorer.html`, a
self-contained interactive explorer of the ranking, and `report.md` with
figures.

## Project status

Verified against a live PostgreSQL 15 and the real corpus (December 2026,
refit 17): every stage from crawl to report, through the command line, on
1,652 battles with all 550 manual corrections applied. Every error-severity
gate passes except one reconcile check at Ajnadayn, reviewed and accepted.
Offline LLM batches are answered and served from the cache. Both the
statistical and the domain review passed run 557 with disclosures, and those
disclosures are in the report. The unit suite (about 3,400 tests) passes and
the statistical recovery tests pass on synthetic data.

Not yet proven: a final ranking (the draft above stays a draft while the
caveats under Known limitations are open); any billed API call; quality-gate
thresholds beyond fixtures and this one corpus. The gold sets used to check
extraction, resolution and reconciliation were built by agents and are not
yet reviewed by a person.

## Known limitations

Recorded here because they bear on whether any eventual ranking should be
believed:

- **Corpus selection bias.** The battle list comes from English Wikipedia and
  one curated list, which cover European and American military history far
  better than anywhere else, and whole centuries are absent. A commander whose
  battles are not written up cannot rank, and the model cannot correct for it.
- **Fame bias.** The corpus is largely the career lists of famous generals,
  against opponents who mostly appear once, which flatters the famous.
- **Cross-era comparison rests on a shared prior.** Commanders from different
  eras never meet, so ranking Caesar against Napoleon depends on the assumption
  that skill is drawn from one population. Technology is not modelled.
- **Troop figures.** Most sides have a single source, so their totals rest on
  one infobox figure and an era-level bias prior; ancient figures are assumed
  inflated, and where that assumption is wrong for a given battle the model
  cannot tell. Reconciliation deliberately shrinks reported force ratios
  toward even in proportion to how reliable the reports are. Scope wording
  ("engaged", "total", "at least") is read where the infobox states it and
  defaulted where it does not.
- **WAR is shared side performance.** A subordinate on a successful side earns
  positive WAR without evidence of their own skill, so the headline below the
  top 15 measures who fought on winning sides as much as individual merit.
- **Attribution is a modelling choice, not a fact.** Who "really" commanded is
  contested for many battles. A side's lone infobox-named commander gets full
  credit even where the article shows they were absent (McClellan at Glendale).
  The sensitivity analysis shows how much the ranking depends on it.
- **The prose was not read.** The LLM pass over article text is unanswered,
  so everything comes from infoboxes, structured data and targeted requests.
- **Some commanders do not resolve, and some resolve to the wrong person.**
  The matcher works on labels and aliases with a lifespan guard; namesakes it
  misses are corrected one by one in the overrides file as reviews find them,
  so others surely remain.
- **Duplicate battles are detected, not merged.** Merging is irreversible and
  wrong more often than it looks, so suspected pairs are reported for review.

## Repository layout

```
agents/          One YAML spec per pipeline stage: prompts, params, quality gates
pipeline/        Stage runners, crawlers, extractors, resolvers, LLM client, DB layer
config/          schema.sql, model and imputation configuration, overrides.yaml
alembic/         Migrations; schema.sql is the baseline
tests/           unit/ needs nothing; integration/ needs PostgreSQL; model/ is slow
scripts/         Offline LLM batch tooling, the inspector, one-off analyses
data/            Crawl and pipeline output. Not committed.
docs/            Design notes, handover, task lists, session log
```

`CLAUDE.md` is the design document and the conventions. `handover.md` is a
short index to the current state of the work; its standing decisions and known
traps are one file per topic under `docs/handover/`, and it is the most useful
thing to read before changing anything. `TODO.md` indexes the task lists in
`docs/todo/`. `docs/handover-log/` is the full history, one file per session,
including every bug found so far and what it cost to find.

## Licence

GPL-3.0. See [LICENSE](LICENSE).

Battle and commander data is drawn from Wikipedia, Wikidata and DBpedia, which
carry their own licences (CC BY-SA and CC0 respectively).
