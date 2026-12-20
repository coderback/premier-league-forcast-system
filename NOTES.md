# NOTES — dated decision ledger

Every hypothesis, hyperparameter and modelling decision, with its date, its number, and its
verdict. Entries are dated, never phase-labelled: the WC2026 project's "P2b" and "P2B-live"
collided in its own log and had to be disambiguated after the fact.

**WEAK-EVIDENCE** marks a choice whose evidence is thin. Every such marker appears both here and
at the code site that reads the value.

Grounding documents (in `docs/`): `RETROSPECTIVE-PLAYBOOK.md` (the WC2026 record — ~25 arms
tested, 2 adopted, with root causes) and `Model Architecture for a Premier League Forecasting
System…md` (the deep-research report — ranked candidates with published effect sizes). Where the
build brief conflicts with either, **the brief wins**; it encodes four corrections to them, all
recorded below.

---

## 2026-08-17 — Entry #1: the acceptance rule, four corrections, and the intended baseline

### The acceptance rule

Stated in `config.yaml`, embedded verbatim in every harness JSON report, and asserted
character-for-character by `tests/test_config.py`:

```
Accept a candidate change iff BOTH:
  (1) its paired-bootstrap RPS delta vs baseline on the test pool is favourable
      (95% CI excludes 0, OR P(better) >= 0.95), AND
  (2) its delta vs the Shin de-vigged market on the odds-covered subset does not degrade.
An accepted variant earns a hyperparameter retune BEFORE production wiring.
```

Why two gates: WC2026's `rsfit` arm passed gate 1 decisively (−0.0011, P=0.99) while degrading the
market scoreboard (+0.0065 → +0.0077). It improved the instrument's own distribution at the expense
of the target's. Gate 2 exists to catch exactly that.

**The two gates deliberately use different pools.** The rule scopes gate 2 to "the odds-covered
subset", so gate 1 keeps full-decade statistical power while gate 2 uses the only closing-market
benchmark that is both 100%-covered and still being published:

| Gate | Pool | Size |
|---|---|---|
| 1 — vs baseline | 2016/17–2025/26, all matches | ~3,800 |
| 2 — vs market | `AvgC*` Shin-de-vigged, 2019/20+ | ~2,660 at 100% coverage |

Pinnacle (`PSC*`) is reported as a wider historical diagnostic back to 2012/13 but is **not** the
gate — see the data survey below for why.

### The intended baseline

Per-team Dixon–Coles: attack αᵢ, defence βⱼ, fitted global home advantage γ, τ low-score correction
ρ, weighted MLE with exponential decay `w = exp(−ξ·Δdays)`. Half-life re-tuned from scratch on PL
data — **1825 days is not inherited from WC2026, and no figure suggested in conversation is
inherited either.**

### Correction 1 — the dynamic-model effect size is inflated by a baseline substitution

The report headlines Koopman & Lit (2019) as 0.2062 → 0.1982 ≈ −0.008 RPS for "going dynamic". But
0.2062 is a **static bivariate Poisson with no time decay**. The same paper's semi-dynamic,
DC-exponentially-weighted variant scores **0.2014** — and that is the model corresponding to our
intended baseline. The honest expected gain of a score-driven dynamic model over a properly
time-decayed per-team DC is therefore **≈ −0.003 RPS, not −0.008**. Most of the advertised gain is
time decay, which we are building anyway.

*Verified:* all three numbers appear in the report's own §B, so this correction is arithmetic on
the report's table rather than a disputed claim. The report's TL;DR nonetheless headlines the
−0.008.

**Consequence:** the dynamic arm is pre-registered against a *tuned time-decayed DC*, expecting
≈ −0.003. The −0.008 figure must not appear in any config comment or ledger entry.

### Correction 2 — Pitcan (2026) is load-bearing and was unverified

Source-checked directly on 2026-08-17. arXiv **2608.11505**, *"Does a Structural Model Add Anything
to the Closing Price? Calibrated forecasting, incremental information, and match leverage in the
Italian Serie A"*, **Yannik Pitcan, submitted 2026-08-11** — six days before this entry. Code and
data pipeline published at `github.com/pitcany/seriea-leverage`.

What it actually reports, from the abstract:

- **Serie A, 19 complete seasons, 7,220 matches** — not the Premier League.
- Dixon–Coles with tuned exponential decay: 53.4% accuracy, RPS **0.1972** vs the market's
  **0.1905**; paired difference **+0.0067, 95% CI [0.0046, 0.0088]**, market wins all seven test
  seasons.
- Fitted logarithmic-pool weight on the structural model **0.000** against the market, with a
  log-loss profile monotone increasing in that weight on validation and test alike — **a genuine
  boundary solution, not an optimisation artefact.**
- Refitting the same machinery to shots on target yields a variant earning weight **0.35 against
  the goals model** — it carries information the goals model lacks — **and 0.000 against the
  market.**
- The structural model is *better calibrated* than the market on the home-win margin (slope 0.995
  vs 1.103) while clearly less sharp: "the market's advantage is discrimination rather than
  honesty".

**The two weights are against different references.** The brief's compressed phrasing reads as
though 0.35 and 0.000 come from one comparison. They do not: 0.000 is model-vs-*market*, 0.35 is
shots-on-target-vs-*goals model*. `pl reproduce --paper pitcan2026` must therefore estimate **both
weights against both references** or it tests the wrong thing.

**Consequence for Arm 4 (xG as second observation channel):** the paper predicts the chance-creation
channel **passes gate 1 and leaves the market gap untouched** — adoptable under the rule, while
closing none of the information gap. That must be built and reported before Arm 4 is scheduled.

The calibration finding independently corroborates WC2026's `cal3` null from the other direction:
the market gap is information, not calibration. Two independent confirmations that no transform of
our own probabilities can close it.

### Correction 3 — RPS is not comparable across competitions

The PL baseline target is ≈ 0.196–0.206. The WC2026 production model scored 0.1835. This will look
like regression and is not: international tournament fields are more lopsided than a 20-team top
division, so outcomes are more predictable and RPS is mechanically lower. **A PL RPS is never
compared to a WC RPS in any report, chart or ledger entry.** Recorded as a comment in
`eval/metrics.py`.

### Correction 4 — data-source reality as of August 2026

FBref lost its Opta advanced-stats licence in January 2026. Its archive through 2025 is intact and
usable for backtesting; it does **not** update. Understat is therefore the **single live xG
source**. No code path may assume cross-provider xG redundancy. The coverage discontinuity at
2026-01 is flagged explicitly in the coverage report rather than smoothed over.

---

## 2026-08-16 — Data survey: football-data.co.uk, checked live

Every season file for E0–E3 was downloaded and inspected before any ingest code was written. These
facts drive the ingest and are the difference between a working one and a silently wrong one.

| Fact | Detail |
|---|---|
| URL pattern | `https://www.football-data.co.uk/mmz4281/{SSSS}/{E0..E3}.csv`, `9394`→`2526` |
| Span | E0 1993/94→2025/26 = 33 seasons; E1–E3 the same span |
| Row counts | E0: 462 (93/94, 94/95 — 22-team league), 380 thereafter. E1–E3: 552/season |
| Corpus | E0 ≈ 12,704 matches; E0–E3 ≈ 66,000 |
| **Encoding** | utf-8 (some with BOM) **except 2004/05, which is cp1252** (byte 0xa0) |
| **Dates** | always dayfirst, but **mixed 2-digit and 4-digit years** |
| **Round column** | **none exists** — the calendar structure must be derived |
| `Time` column | only from 2019/20 → **the walk-forward barrier is date-granular, not kickoff** |
| `HST`/`AST` | shots on target from 2000/01 — a pre-xG chance-creation channel, free in the spine |

Odds column availability, which is what settles the gate-2 choice:

| Family | Span | Note |
|---|---|---|
| `WHH/WHD/WHA` | 2000/01→2024/25 | William Hill, pre-close |
| `B365H/…` | 2002/03→ | pre-close |
| `BbAvH/…` | 2005/06–2018/19 | Betbrain average — **pre-close, not closing** |
| `PSCH/…` | 2012/13→ | Pinnacle **closing**; 100% covered **until 2026-01-08, then absent** |
| `AvgCH/…` | 2019/20→ | market-average **closing**; **100% covered, still live** |

**Pinnacle's feed stops dead mid-season.** Present for every match through 2026-01-08, entirely
absent from 2026-01-17 to the end of 2025/26 (55% season coverage). It is therefore unusable as the
forward-looking benchmark for a model that must score 2026/27 live, despite being the sharper line.
`AvgC*` is the gate-2 benchmark; `PSC*` is a historical diagnostic with its termination flagged.

There are now **two independent data discontinuities at 2026-01**: FBref's Opta licence loss and
Pinnacle leaving this feed. Both are flagged in the coverage report.

*Also verified:* Understat's **league** pages no longer embed their JSON payload in the initial
HTML, but **match** pages still do. The xG loader needs a match-id discovery path — a spike before
Arm 4, not a blocker.

---

## 2026-08-17 — Expectation-setting from the report, with two adjustments

**The 0.196–0.206 band is EPL-grounded; the +0.006–0.007 gap is not.** The band traces to Koopman &
Lit's 2,660 EPL matches (static biv-Poisson 0.2062, semi-dynamic DC-weighted 0.2014, dynamic
0.1982) and Constantinou's EPL work (0.195–0.203, range 0.184–0.213). The gap comes from Pitcan's
Serie A (+0.0067), corroborated by WC2026's own +0.0061 — two competitions, neither the PL. Trust
the level; treat the gap as a strong prior rather than a measured PL quantity.

**Our baseline is Koopman & Lit's semi-dynamic row, 0.2014.** A per-team DC with exponential decay
is precisely that specification. So landing at **0.201–0.206 is on target**, and **landing at 0.196
from a static model is suspicious** — it triggers the leakage hunt before any celebration. This is
recorded now, before the number exists, so it cannot be rationalised afterwards.

**Arm 9's premise is probably false for the PL.** The brief premises Weibull + Frank copula on
*negative* low-score dependence, inherited from the WC corpus's fitted ρ < 0. But the report's §A
notes the five-league study found dependence **positive in four leagues, negative only in Ligue 1**.
The Dixon-Coles fit therefore reports ρ with its sign by era as a free falsifier gating whether Arm 9
is ever scheduled. Cost: zero — the DC fit produces ρ anyway.

---

## 2026-08-17 — Repo skeleton, config, and the magic-number check

Repo skeleton, `config.yaml` carrying the acceptance rule plus deliberately empty tunable sections,
this ledger, and the magic-number test.

**`data.matchweek_gap_days = 3`** — **WEAK-EVIDENCE**: chosen by inspection of the fixture calendar,
not tuned. Within a (division, season), a new matchweek block starts when the gap from the previous
match date exceeds this. 3 days groups a Fri–Mon round into one block while leaving a midweek round
as its own, yielding ~38–42 blocks/season. The per-team round index is kept as a documented
sensitivity, not the primary derivation.

**`seed = 20260822`** — the 2026/27 opening date. Chosen only to be memorable and fixed.

**The magic-number test** (`tests/test_no_magic_numbers.py`) is new; WC2026 had no equivalent. It
AST-walks `model/` and `eval/` and fails on any numeric literal that is not a structural value
(`{0, 1, 2, 3, -1}` — indices, `ndim` checks, arithmetic identities), a literal marked `# MATH:`, or
a documented module-level `UPPER_CASE` constant. It carries eight self-tests against synthetic
clean and dirty sources, so it has teeth while `model/` and `eval/` are still empty rather than
passing vacuously.

One tension recorded in advance: the brief requires `eval/metrics.py` to be ported **verbatim**, and
that file's `paired_delta` carries `n_boot=10000, seed=0` defaults — bare literals the checker will
flag. Resolution: a named `VERBATIM_PORTS` exemption carrying its reason, plus a companion test
asserting every call site passes `n_boot`/`seed` explicitly from config. Both non-negotiables
survive; neither is quietly dropped.

**DoD met:** `uv run pytest -q` green, 22 tests.

---

## 2026-08-17 — Data spine: the football-data.co.uk ingest

`pl ingest` loads **66,908 matches** across E0–E3, 1993-08-14 → 2026-05-24, 33 seasons, 116 clubs.
E0 is 12,704 (462 + 462 + 31 × 380), E1 18,216, E2 18,064, E3 17,924. Coverage report at
`output/coverage.json`; corpus cached as parquet.

### Four source quirks found by building against the live data, not by assuming

**1. The source substitutes another competition's file for an unpublished season — silently.**
Requesting `mmz4281/2627/E0.csv` on 2026-08-17 returns **HTTP 200 and a valid CSV of the National
League** (`Div` = `EC`). `raise_for_status()` does not catch it (the underlying status is 300
"Multiple Choices", not an error), the body parses cleanly, and every column is where it should
be. Ingested unguarded, the 2026/27 Premier League would have consisted of Altrincham, Boreham
Wood and Hartlepool. E1 and E2 returned an HTML page instead, which is the *benign* version of the
same behaviour.

Three guards, all in `data/football_data.py`: the status must be exactly 200; the body must start
with `Div`; and **the served division must equal the requested one**, checked before the file
reaches the cache and again on read. A `MissingSeasonError` distinguishes "not published yet"
(normal near a season boundary — all four 2026/27 files are legitimately absent today) from
"published but wrong".

This is the same failure class as WC2026's two worst bugs — a silent key miss that produces a
well-formed, wrong result — arriving at the file level rather than the config level.

**2. The date-gap matchweek rule failed on contact with the real calendar, and is gone.** The
plan's derivation started a new block whenever consecutive match dates were more than 3 days
apart. Measured on E0 it produced **19–31 blocks per season instead of ~38**: English league
football has matches on most days, so the rule chains transitively and merges whole months. Every
prediction in a merged block would have been made without weeks of available information.

Replaced by **one barrier per distinct match date**, which needs no threshold. E0 averages 106
match dates per season (min 95, max 135), giving **1,153 barriers across the ten-season test
span** — exact, deterministic, and affordable under the planned warm-start. `matchweek_gap_days`
is deleted from config: the ingest now has no WEAK-EVIDENCE tunable at all.

**3. A reconstructed "matchweek" is not recoverable from results, so it is not claimed.** A first
attempt assigned each match `max(games played by either side) + 1`; it inflated E0 seasons to
**40–53 rounds instead of 38**, because rearranged fixtures ratchet both sides forward. There is no
correct single round number for a match whose two teams have played different numbers of games.
Replaced by two exact numbers — `home_match_index` and `away_match_index`, each side's own match
count. Reporting only; the barrier is always the matchday.

Validation of the replacement: across all four divisions, every deviation from the standard season
length is real history — E0/E3 1993-94 and 1994-95 at 42 (22-team divisions), and **E2 at 36 and
E3 at 37 in 2019-20**, which is League One and League Two being abandoned by COVID rather than
completed. E0 2019-20 is 38, correctly, because the Premier League resumed in June.

**4. Structural quirks, all verified across the whole corpus.** 2004/05 is cp1252 in **all four
divisions** (not just E0 as first surveyed) — decoding falls back and records the codec used. 17
files across 1993/94–2004/05 carry rows wider than their own header; every extra field was checked
across the corpus and is empty, so they are absorbed and dropped, and a non-empty one raises rather
than being discarded. Dates mix two- and four-digit years and are parsed with both explicit
formats, never inferred.

### Column availability confirmed on the full corpus

Half-time scores from 1995-96; match statistics, referee and odds from 2000-01; kickoff time only
from 2019-20 — which is why the barrier is date-granular rather than kickoff-granular.

### Team roster

116 distinct spellings, curated into a **closed roster** (`data/static/team_roster.yaml`); an
unrecognised name raises. The source is internally consistent — `find_near_duplicates` reports
nothing — so canonical names are the source's own spellings and the alias file is empty until
Understat and FPL arrive. `Wimbledon`, `Milton Keynes Dons` and `AFC Wimbledon` are deliberately
three separate entries: fuzzy matching would merge them and splice together the histories of
different clubs.

**DoD met:** `pl ingest` produces a validated frame and coverage report; an unmapped team name
raises; row-count floors hold for every completed division-season. 66 tests green.

---

## 2026-08-17 — Scoring rules, Diebold–Mariano, and FDR control

`eval/metrics.py`. RPS, log loss, Brier, `skill`, `outcome_from_scores`, `summary` and
`paired_delta` are ported **verbatim** from `wc2026/eval/metrics.py`. The ported code lines are
untouched — only the module docstring is extended and new functions appended — so a diff against
the source stays readable.

### Byte-identity, established against the source's own code

`tests/fixtures/wc2026_metrics_golden.json` was generated by **running the WC2026 implementation**
under that project's own venv (`tests/fixtures/make_wc2026_golden.py`, seed 20260822, 500 matches,
three Dirichlet forecast families). The test asserts exact equality — `==`, not `approx` — on every
per-match array, every pooled scalar, and both `paired_delta` invocations including the bootstrap
CI and `p_a_better`. The bootstrap reproduces exactly because the RNG stream is seeded and the
resampling is identical.

This matters because the port's entire value is that a number computed here is directly comparable
with a number computed there. Silent drift would invalidate every cross-reference in this ledger
without failing anything.

### A correction to how the 0.2222 floor is usually quoted

The uniform forecast does **not** score 0.2222 per match. With C = (1/3, 2/3) it scores **5/18 ≈
0.2778** on a home or away win and **1/9 ≈ 0.1111** on a draw — a draw is the outcome uniform is
least wrong about. 2/9 = 0.2222 is the *expectation* over a balanced outcome mix. A first pass at
the test asserted the per-match value and failed correctly. Recorded because the pooled number is
quoted often enough that it is easy to mistake for a per-match constant; the golden fixture's own
uniform score is 0.2244, reflecting its outcome mix rather than any error.

### Diebold–Mariano

HAC (Newey–West, Bartlett weights, automatic bandwidth `floor(4(n/100)^(2/9))`) with the
Harvey–Leybourne–Newbold small-sample correction, tested against `t(n-1)`. The **sign convention
matches `paired_delta`**: negative favours arm A. A flip here would invert every verdict in the
ledger, so it is asserted directly.

Reported *alongside* the paired bootstrap, never instead of it — agreement between two tests with
different assumptions is the robustness signal. Diebold's own caveat (2015, NBER w18391) is that
DM compares *forecasts*, not *models*, and can favour the simpler benchmark; that bias is
conservative under a two-gate rule, which is why it is acceptable here.

The HAC estimator earns its place: per-match RPS differences are serially correlated because form
persists across a team's fixtures, so the i.i.d. variance understates the standard error and
overstates significance. Tested on an AR(1) series.

### Benjamini–Hochberg FDR

Step-up control across a family of arms, with **`alpha` a required keyword argument, not a
default** — the false-discovery rate the project tolerates is a decision that belongs in
`config.yaml`, not in a function signature. With ~25 arms in the WC2026 ledger and a comparable
plan here, uncorrected testing is how a two-gate rule eventually passes a false positive by chance.
A test asserts 25 arms of pure noise yield at most one discovery.

### The magic-number exemption is per-literal, not per-file

`paired_delta` keeps its WC2026 defaults (`n_boot=10000, seed=0`), which the checker would flag.
Rather than exempt the project's most load-bearing module wholesale, `VERBATIM_PORTS` now licenses
**named literals** — `{1e-15, 0.5, 10000, 2.5, 97.5}` — so a *new* magic number in `metrics.py`
still fails. Two further guards: a test that the exemption licenses nothing the file no longer
contains (stale holes get removed), and a companion AST test asserting **every `paired_delta` call
site outside the module passes `n_boot` and `seed` explicitly**, so nothing silently inherits the
defaults instead of reading config.

**DoD met:** byte-identity against the WC2026 fixture; DM and the bootstrap agree in sign on the
fixture pair. 93 tests green.

---

## 2026-08-17 — Odds and de-vig

`data/odds.py`. Shin and proportional de-vig ported verbatim from WC2026; both appear in every
report. Shin is primary (Štrumbelj 2016: lowest RPS across 412 bookmaker/competition pairs; Koning
& Zijm 2023: unbiased for the EPL specifically), with proportional retained as a sensitivity
because Shin's theoretical case is contested (Whelan: "relatively weak").

### The gate-2 benchmark, confirmed on measured coverage

| Family | Settlement | E0 priced | Span | Role |
|---|---|---:|---|---|
| `avg_closing` (`AvgC*`) | closing | 2,660 | 2019-20 → live | **gate 2** |
| `pinnacle_closing` (`PSC*`) | closing | 5,150 | 2012-13 → **2026-01-08** | diagnostic |
| `betbrain_avg` (`BbAv*`) | **pre-close** | — | 2005-06 → 2018-19 | not comparable |

`avg_closing` covers exactly **2,660** E0 matches from 2019-20 — the figure the plan committed to,
now measured rather than estimated. Pinnacle reaches further (3,630 of the 3,800 test-decade
matches vs 2,660) and is the sharper line, but its last priced match is **2026-01-08**; a benchmark
that dies mid-season cannot judge a model that must score 2026/27. It is reported as a diagnostic
so a disagreement between the two is visible rather than hidden.

**Settlement timing is recorded on every family and mixing it is refused** (`assert_comparable`).
A pool that is closing odds for one era and pre-close for another silently changes what the gate
measures partway through — which would read as a model effect. This is the odds-side analogue of
the division-substitution guard: a well-formed benchmark that is quietly the wrong benchmark.

### Shin's correction measured on real data, not assumed

On the 2,660 gate matches, Shin moves probability from longshots to favourites, monotonically
across the whole probability range:

| Proportional p | mean(Shin − proportional) |
|---|---:|
| < 0.05 | **−0.0084** |
| 0.05–0.10 | −0.0077 |
| 0.10–0.20 | −0.0056 |
| 0.20–0.35 | −0.0021 |
| 0.35–0.50 | +0.0028 |
| 0.50–0.70 | +0.0082 |
| > 0.70 | **+0.0134** |

Exactly the favourite–longshot correction Shin exists to make, and the monotonicity is asserted as
a test rather than the direction alone. On the most extreme fixture in the corpus (odds 1.04 /
19.42 / 40.86) Shin cuts the longshot's probability from 0.0236 to 0.0155 — a third. Mean absolute
difference between the methods is 0.0044, so the de-vig choice is a real decision, not a formality.

### Two source behaviours found and handled

**`0.0` is the source's "no price" sentinel, not a price.** Six rows corpus-wide carry
`B365H = 0.0` alongside plausible draw and away prices. They are counted as invalid and excluded —
never imputed, never silently dropped from the count. The ported de-vig functions keep their strict
contract (finite, > 1.0) precisely so a sentinel cannot pass for a price; sanitising happens before
they are called.

**Negative overrounds are real.** Averaging decimal odds across bookmakers can push the implied sum
below 1, and the lower divisions contain such rows (`avg_closing` min −0.0446, `pinnacle_closing`
min −0.0665). **E0 contains none** — the gate pool is unaffected — but the sub-fair branch is live
code for the multi-tier work, and is tested.

Also noted, not acted on: `william_hill` stops after 2025-03-27, a third feed discontinuity. It is
not a benchmark here, so it is recorded and left alone.

**DoD met:** de-vigged probabilities sum to 1.0 within 1e-9 (observed worst 2.2e-16); Shin ≠
proportional on a favourite–longshot fixture, with the direction and monotonicity asserted on real
data. 123 tests green.

---

## 2026-08-17 — Walk-forward splitter: the yardstick exists

`eval/backtest.py`. Rolling-origin by matchday: for each distinct match date in the test span,
train on everything strictly before it, predict that day, roll forward.

### The yardstick, measured

| Span | Barriers | Matches | First → last | Train rows |
|---|---:|---:|---|---|
| test `2016-17..2025-26` | **1,153** | **3,800** | 2016-08-13 → 2026-05-24 | 8,904 → 12,694 |
| sensitivity `2006-07..2015-16` | 995 | 3,800 | 2006-08-19 → 2016-05-17 | 5,104 → 8,903 |

Gate 1 pool 3,800; gate 2 subset 2,660 — both exactly the figures the plan committed to. Maximum
matches per barrier is 10, correct for a 20-team round. The earliest barrier already carries 8,904
training matches, so the decade-long test span never fits on thin history.

### Leak-freedom is structural, in three layers

1. **`assert_no_leakage` runs on every split**, not a sample. It checks more than the two frames'
   relative order: training must not reach the barrier, *and* the test set must start exactly at
   it. A split can be internally consistent and still be built at the wrong barrier, and only the
   second check catches that.
2. **`training_frame(source, barrier)` is the only way to pull in extra training data** — a second
   division for the multi-tier fit, or an external feed. Routing every such join through one
   barrier-checked function means extra data cannot bypass the barrier merely because it did not
   come from the prediction frame.
3. **`validate_splits` adds cross-split invariants**: barriers strictly increasing, test slices
   non-overlapping, no fit dated after its own barrier. These catch a splitter bug that leaves
   each split individually valid.

The definition-of-done check builds a deliberately corrupted split — barrier moved forward one
matchday while the training prefix stays put, the exact shape of an off-by-one — and asserts
`LeakageError` fires. `LeakageError` subclasses `AssertionError` by intent: it is a violated
invariant, not a recoverable condition, and nothing may catch it.

### Splits are integers, not frames

Because the corpus is date-sorted, a barrier makes training a *prefix* and the test set a
*contiguous slice*. A split is therefore three integers plus a timestamp. The whole ten-season walk
costs nothing to hold, and `walk_forward` returns a materialised list rather than a generator so
that **every arm in a comparison replays literally the same splits** — structural rather than
conventional. This is the same guarantee the WC2026 harness got from its shared per-edition
precomputation, obtained more cheaply.

### The refit-cadence seam

Prediction always happens at every matchday; *fitting* may happen less often. `refit_every = n`
reuses the most recent fit at or before each barrier: 1,153 fits at `n=1`, 289 at `n=4`, 31 at
`n=38`. Leak-free either way, because a reused fit saw strictly less data, never more — asserted
across cadences 1, 2, 5 and 100.

The seam is inert at its default: `refit_every = 1` makes every split fit at its own barrier, and
a test asserts the cadence changes only *which parameters* are used, never *what is predicted*
(identical barriers and test slices across cadences). Its purpose is to make "does refitting this
often actually matter?" measurable rather than assumed — the WC2026 project's live-update channel
returned null three separate times, and that was only knowable because it was measured.

**DoD met:** `LeakageError` fires on a deliberately corrupted split; the walk is deterministic
(`walk_forward(df) == walk_forward(df)`); all 1,153 real splits pass `validate_splits`. 154 tests
green.

---

## 2026-08-17 — MILESTONE: the harness runs end to end, before any model exists

`pl compare --arms uniform,home-always` emits a full JSON report with the acceptance rule embedded
verbatim, paired deltas with CIs, DM statistics, the market gate, coverage, and calibration slices.
This was the point of the phase ordering: the WC2026 project built model machinery against a
yardstick that could not resolve any two reasonable football models, and lost roughly half its
calendar time to results that had to be re-measured.

```
walk      : 1153 barriers, 2016-08-13 -> 2026-05-24 (refit every 1)
pool      : 3,800 matches
market    : avg_closing (shin) RPS 0.1968 on 2,660 covered

arm                   RPS  log loss   skill  draw res  vs market   vs baseline
uniform            0.2390    1.0986    0.0%   0.00000    +0.0416   (baseline)
home-rate          0.2335    1.0684    2.3%   0.00000    +0.0379   -0.0056 [-0.0082, -0.0030] P=1.000
home-always        0.4375   19.1236  -83.0%   0.00000    +0.2508   +0.1985 [+0.1841, +0.2127] P=0.000
```

### The market number is an independent check on the entire odds path

**Market RPS 0.1968** on the 2,660 covered matches. The research report predicts a de-vigged
closing line at **0.19–0.20** (Pitcan's Serie A 0.1905; Baboota & Kaur's EPL 0.2012). Landing
inside that band is meaningful external validation: it means the column ladder, the Shin de-vig,
the outcome coding, the barrier construction and the pooling are all jointly correct. A bug in any
one of them would almost certainly have pushed this outside the band.

It also sets the target concretely. **The model has to get from 0.2390 (uniform) to somewhere near
0.20 to be worth having, and 0.1968 is the ceiling it will not beat.**

### Three baselines, and what each is for

`uniform` scores 0.2390, not the oft-quoted 0.2222 — the latter is uniform's expectation against a
*balanced* outcome mix, and the Premier League's is not balanced. `home-always` scores 0.4375 with
a log loss of 19.1, the clipping made visible rather than hidden. `home-rate` — the league's own
home/draw/away split, estimated from data before each barrier — scores 0.2335, so **simply knowing
the base rate is worth 2.3% skill**. That is the real floor a model must clear, not uniform.

### Two corrections to the brief's expectations, from the data

**Promoted-team fixtures are ~28% of the pool, not ~15%.** The brief estimates 15%; the slice
counts 1,080 of 3,800. The arithmetic is straightforward once stated: three promoted teams play 38
matches each, minus the handful they play against one another, so ≈108 of a season's 380 fixtures
involve one. This roughly doubles the expected value of the multi-tier promoted-team arm, and
doubles the cost of getting promoted teams wrong.

**Home advantage in the test decade is well below its 25-season average.** Observed base rates on
2016-17..2025-26: **home 44.6%, draw 23.2%, away 32.1%**. The report quotes ~46.2 / 27.5 / 26.3
across 25 seasons. Away wins are ~6 points higher and draws ~4 points lower than the long-run
figures. That is a substantial drift within the very span the model is judged on, and it raises the
prior on the time-varying home-advantage arm well above "small positive".

The by-season slice also caught the natural experiment unprompted: **2020-21 is the only season
where `home-rate` scores *negative* skill (−3.1%)** — a fixed home-weighted forecast is actively
harmful in the empty-stadium season.

### The guards

- **Alignment guard**: identical match identities across arms, asserted; the run fails rather than
  reindexing, because a paired comparison on mismatched rows is meaningless.
- **The does-it-do-anything guard** (`assert_arms_differ`): every non-baseline arm's probability
  vector must differ from the baseline's, and the baseline must be reproducible bit for bit. This
  is the WC2026 false-null trap — a broken experiment returning "no effect" is indistinguishable
  from a correct one — and an assertion is the only defence.
- **An arm may not have partial coverage.** A forecaster that cannot cover the pool is a benchmark,
  not an arm; the market is therefore the gate-2 benchmark rather than an arm.
- **Both gates are computed and reported**, never auto-applied. `gate_verdicts` is tested against
  the `rsfit` shape specifically: better on the pool, worse against the market, correctly rejected.

### A vacuous guard, found and removed

`freeze_matchday` originally asserted that the training frame did not reach the barrier — *after*
filtering it to `date < barrier`. The assertion could never fire, and a test written to prove it
would fire failed correctly. Replaced with something informative: same-day results are excluded
(barriers are date-granular because kickoff times only exist from 2019/20) and the exclusion is
**counted** in the frozen block. Recorded because a guard that cannot fail is worse than no guard —
it reads as protection while providing none.

### The live ledger

`pl live` freezes the next unplayed matchday's forecasts to a dated JSON and refuses to rewrite
one. Currently a no-op: the 2026/27 fixture list is not published yet, so it reports that and exits
cleanly. Honest note recorded in the module: for these three model-free arms a ledger rebuilt in
September is numerically identical to one frozen in August, so this is operational rehearsal. The
discipline becomes load-bearing the moment a fitted model exists.

**DoD met:** `pl compare --arms uniform,home-always` emits a JSON report containing the acceptance
rule, a paired delta with CI, a DM statistic, a coverage report and calibration slices. 188 tests
green.

---

## 2026-08-17 — Production Dixon–Coles: the baseline lands where it was predicted to

```
walk      : 1153 barriers, 2016-08-13 -> 2026-05-24
pool      : 3,800 matches | market avg_closing (shin) RPS 0.1968 on 2,660 covered

arm                   RPS  log loss   skill  draw res  vs market   vs baseline
home-rate          0.2335    1.0684    2.3%   0.00000    +0.0379   (baseline)
dixon-coles        0.2005    0.9718   16.1%   0.00202    +0.0082   -0.0330 [-0.0373, -0.0288] P=1.000

fits: 1153/1153 converged, 17.2 mean iterations, half-life 730d, rho clamped 0 times
```

**Pooled RPS 0.2005**, inside the pre-registered 0.196–0.206 band and within 0.001 of Koopman &
Lit's semi-dynamic EPL row (0.2014) — the specification this model actually is. **Market gap
+0.0082** against a prior of +0.006–0.007: slightly wider, and wider is the reassuring direction.
The entry above recorded in advance that a materially *smaller* gap would be a leakage signal
rather than a triumph, so this is the outcome that requires no investigation.

### Half-life: selected at 730 days, but read it as a plateau

Grid on `tuning_span` (1996-97..2005-06), a window neither evaluation span touches:

| half-life | 30 | 60 | 90 | 120 | 180 | 240 | 365 | 548 | **730** | 1095 | 1460 | 1825 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tuning RPS | .2237 | .2080 | .2053 | .2037 | .2018 | .2008 | .2006 | .2006 | **.2005** | .2007 | .2011 | .2014 |
| sensitivity RPS | .2411 | .2142 | .2120 | .2086 | .2040 | .1971 | .1967 | **.1965** | .1967 | .1975 | .1983 | .1990 |

The winner is interior (not at a grid edge) but wins by **0.00013**. Across 240–1095 the curve is
flat in *both* eras, so the honest statement is that the half-life is **weakly identified above
~240 days**, not that 730 is optimal. 730 is taken because it is the designated selection window's
winner; the sensitivity window (which prefers 548 by 0.0002) confirms the *region* without being
consulted for the choice, which is what keeps it a sensitivity check.

Short half-lives are genuinely bad — 0.2237 and 0.2411 at 30 days — so the plateau is a real one,
not an absence of signal. Against the research report's expectation of a "6-month-to-1-year"
optimum, the data mildly prefers longer memory, but 365 sits 0.0002 from the winner, so this is not
a disagreement worth arguing about.

### Two findings that raise the prior on later arms

**Home advantage is in continuous, monotone decline across twenty years.** The two backtests were
run independently and their fitted home-advantage parameters trace one line:

| window | first barrier | last barrier | multiplier on the home rate |
|---|---|---|---|
| 2006-07 → 2015-16 | +0.3240 | +0.2709 | ×1.38 → ×1.31 |
| 2016-17 → 2025-26 | +0.2711 | +0.1774 | ×1.31 → ×1.19 |

The handover agrees to four decimal places (+0.2709 against +0.2711) despite coming from separate
walks — a continuity check nobody arranged. A *global* home advantage is therefore fitting an
average over regimes that differ visibly within the very span the model is judged on. Combined with
the base-rate drift already recorded (away wins ~6 points above their 25-season norm), the
time-varying home-advantage arm now has a far stronger prior than "small positive".

**rho is negative, decisively: mean −0.0326, negative in 92% of 1,153 fits, and negative at every
half-life on both windows** (−0.041 to −0.058 on tuning, −0.050 to −0.058 on sensitivity in the
stable region). This is the free falsifier gating Arm 9. The research report cited a five-league
study finding dependence *positive* in four leagues and negative only in Ligue 1, which would have
made a negative-dependence copula the wrong tool for the Premier League. Measured here, the
Premier League behaves like Ligue 1 and like the WC2026 corpus. **Arm 9's premise survives** — the
opposite of what the report's §A implied, and it cost nothing to find out.

### Three implementation decisions, and what each bought

**Analytic gradient.** Checked against `approx_fprime` to ~1e-7 relative error across random
parameter draws. A ~100-long parameter vector would need ~100 likelihood evaluations per gradient
step numerically; with the closed form a fit takes 131 ms cold.

**Warm starting.** Mean iterations fall from ~40 cold to **17.2** along the walk, putting a full
1,153-barrier arm at ~2.3 minutes. A test asserts warm and cold starts reach the same optimum, so
it is a speed device and not a modelling change.

**Sum-to-zero by construction.** Verified by simulating from known strengths and recovering them.
The recovery test asserts *unbiasedness across seeds* rather than accuracy on one draw: a single
fit's per-team error is dominated by Poisson noise (SE ~0.03–0.07 on 1,800 matches), so a tight
single-draw bound would have been testing luck. Mean error across six seeds is ~0.01–0.04 against
an SD of 0.02–0.07, and home advantage recovers 0.26 from a truth of 0.26.

### Two bugs found by building, both about scale-dependence

**A fixed cold-start threshold silently biases a half-life sweep.** The first design pinned a team
below 5 *effective* (decay-weighted) matches. At a 30-day half-life a team playing every nine days
accumulates only ~4.6 effective matches in total, so the bar pinned the entire league and the fit
raised. The grid point would have scored badly for a reason with nothing to do with how well a
30-day memory forecasts football. Replaced with a **share of the median team's effective history**
(15%), which means the same thing at every decay rate. This is the kind of interaction that only
shows up when a hyperparameter sweep actually runs.

**The valid range for rho is rate-dependent, so no fixed bound can guarantee it.** The
configuration bound of ±0.2 is safe at typical rates but not universally: the binding cell
`1 − λμρ` goes negative above ρ = 0.16 at λ = μ = 2.5. A fit valid on its own training rates can
still meet an extreme matchup at prediction time that puts the same rho out of range — which is
exactly what happened, at 30- and 60-day half-lives where the fit is degenerate (rho pinned at its
bound in 227 of 342 fits, implied λμ reaching 13.1). Handled by clamping rho **per match** into
that match's valid range and **counting every clamp** into the report. At the production half-life
it triggers zero times, so the counter doubles as a degeneracy detector: a non-zero count means the
configuration is wrong, not the fixture. The config comment claiming "0.2 is a comfortable margin"
was itself wrong and has been corrected.

### Seams

All six (`covariates`, `dynamics`, `observation`, `ensemble`, `home_advantage`, `tiers`) ship off,
each with a byte-identity regression test asserting a SHA-256 digest of the probability matrix is
unchanged when the seam is absent, set explicitly off, or the run is simply repeated. A companion
test flips each seam and asserts the inertness detector *notices* — a detector that never fires
would prove nothing.

### The sensitivity decade agrees

`pl backtest --sensitivity` on 2006-07..2015-16 (995 barriers, 3,800 matches):

```
home-rate          0.2255    3.9% skill   (baseline)
dixon-coles        0.1967   16.2% skill   -0.0288 [-0.0327, -0.0247] P=1.000
rho: mean -0.0539, 100% of 995 fits negative
```

**Skill is 16.2% against the test decade's 16.1%** — indistinguishable. The lower RPS (0.1967 vs
0.2005) is therefore not the model working better in that era; it is that era's outcomes being more
predictable, and the skill figure is what strips that out. Worth remembering when any future arm
appears to do better on one window than the other. The market gate is absent here because
`avg_closing` does not reach back before 2019/20, which is the coverage limit already recorded.

**DoD met:** `pl backtest` reports pooled RPS 0.2005 (band 0.196–0.206) with a market gap of
+0.0082 (prior +0.006–0.007, and on the safe side of it). 239 tests green.

---

## 2026-08-17 — Reproduction: Pitcan (2026) on Premier League data

`pl reproduce --paper pitcan2026`. Three separate conclusions in the build plan rested on this one
days-old, un-peer-reviewed preprint about a league that is not ours, whose central result is a
boundary solution. It is re-run here before anything is built on it.

**The paper's method was read, not guessed.** The arXiv HTML was fetched and §§4, 5.1–5.5 and
6.3–6.4 transcribed, so the reproduction implements the paper's actual specification rather than a
plausible reconstruction of it. That mattered: §5.3 specifies a *league-wide* finishing factor
converting shot rates to goal rates, and specifies that the τ correction is **not** carried across
(the variant is independent-Poisson on converted rates). Both are things a reimplementation from
the abstract would have got wrong.

### Result: three of four weights reproduce exactly

Weights fitted on validation (2013-14..2018-19), the paper's own protocol:

| Pool | ours | paper |
|---|---|---|
| market + goals — weight on **goals** | **0.000** | 0.00 |
| market + shots — weight on **shots** | **0.000** | 0.00 |
| market + goals + shots (simplex) | **1.000 / 0.000 / 0.000** | 1.00 / 0.00 / 0.00 |
| goals + shots — weight on **shots** | 0.170 | 0.35 |

Sample sizes match the paper exactly — validation n = 2,280, test n = 2,660 — because Serie A and
the Premier League both play 380-match seasons. Test coverage is 2,490 of 2,660 rather than the
full set, the missing 170 being the Pinnacle termination at 2026-01-08 already on the record.

**The boundary solution is genuine here too.** Log loss is monotone increasing in the weight on the
goals model across the whole admissible [0, 1], so zero is the argument minimum rather than where
an optimiser stopped. Extending to [−1, 1] the unconstrained minimum is **−0.100** against the
paper's −0.225 — same sign, and the same reading: a negative weight divides the price by the model,
which sharpens it, so the unconstrained optimum acts as a temperature correction rather than as an
information channel.

**The market gap agrees.** Ours +0.0082 [+0.0055, +0.0107]; the paper's +0.0067 [+0.0046, +0.0088].
Overlapping intervals. Our own production backtest independently gave +0.0082 on a different market
family and pool, so three routes now agree the gap is real and near +0.007.

Finishing factors: PL **κ_home 0.304, κ_away 0.290** against Serie A's 0.309 / 0.317. Nearly
identical at home; Premier League away sides convert slightly less.

### The one number that didn't match is a finding, not a failure

`goals + shots` returned 0.170 against the paper's 0.35. The market is not in that pool, so the
odds cannot explain it. Re-estimating across decay rates:

| half-life | weight on shots | goals RPS | shots RPS |
|---|---|---|---|
| 180 | **0.630** | 0.1980 | **0.1975** |
| 365 | 0.433 | 0.1969 | 0.1985 |
| 730 (production) | 0.170 | 0.1969 | 0.2000 |
| 1460 | 0.086 | 0.1987 | 0.2020 |

**The paper's 0.35 sits inside our range.** The discrepancy is the decay rate: the paper fits ξ on
its validation window, while we deliberately carried the production half-life rather than refit on
a window that overlaps our acceptance test span.

The mechanism is visible in the RPS columns. As memory shortens the **shots model improves
monotonically (0.2000 → 0.1975) while the goals model does not (0.1969 → 0.1980)** — and at 180
days the shots model actually *beats* the goals model. Shot counts are a denser signal than goals,
roughly three per goal, so they can be estimated from a shorter window without paying the variance
penalty that sparse goal counts impose.

**Design consequence for the xG arm: a second observation channel must get its own decay rate.**
Inheriting the goals model's half-life understates what the channel carries by a factor of about
four. Neither the paper nor the build brief anticipates this; the research report's §J lists
per-parameter time decay as under-tried and unpublished, and this is adjacent evidence for it.

### Verdict and gate

The Premier League reproduces the Serie A pattern. **Arm 4 (xG as a second observation channel) is
cleared to PROCEED**, with two pre-registered expectations that follow directly:

1. It should **pass gate 1** — the chance-creation channel demonstrably carries information the
   goals model lacks (weight 0.17–0.63 depending on decay).
2. It should **leave the market gap untouched** — against the price the same signal earns 0.000,
   and in the three-way pool both structural models collapse to zero simultaneously.

That combination is adoptable under the acceptance rule, since gate 2 requires only that the gap
not *degrade*. Recording the expectation now means a market-gap improvement would be a surprise
demanding scrutiny rather than a success to be claimed.

The shots-on-target model (`model/shots.py`, arm `dixon-coles-sot`) is retained as production
groundwork: swapping shots for xG leaves the conversion and pooling unchanged.

---

## 2026-08-17 — PRE-REGISTRATION, Arm 1: per-team attack/defence vs an Elo-difference scalar

*Written before the comparison was run. The tuning-span numbers below were available; no test-span
result was.*

### Hypothesis

Per-team attack and defence lower pooled RPS relative to a Dixon–Coles parameterised by a single
Elo rating difference, on the 2016-17..2025-26 test span.

### Why this arm exists at all

The WC2026 project used the Elo scalar **because international football is too sparse for 2N
parameters** — teams play ~10 matches a year and many pairs never meet. A 20-team league playing 38
rounds does not have that constraint, so the choice should reverse. This project already assumed
the reversal and shipped per-team attack/defence as production; this arm is the check that the
assumption was right, run in the direction that could embarrass it.

The research report states that **no clean published head-to-head isolates the two
parameterisations on league data** ("treat the magnitude as unknown but the sign as
well-supported"). So the sign is near-certain and the magnitude is genuinely unmeasured.

### Arm definition — exactly one axis

`elo-dc` changes only how strength enters the goal rates:

```
elo-dc      : log lam = a + h + c*d,  log mu = a - c*d       (4 parameters)
dixon-coles : log lam = c + h + A[home] - D[away], ...       (~2N + 3 parameters)
```

Identical between the two: the τ correction, the exponential decay, the weighted likelihood, the
analytic-gradient optimiser, the scoreline collapse, the walk-forward splits, the pool.

**Both models are tuned before comparison.** Comparing a tuned model against a default-configured
one would measure tuning effort rather than parameterisation. `elo-dc` gets its own K and its own
half-life, selected by one shallow coordinate pass on `tuning_span` (1996-97..2005-06) — the same
window the production half-life came from, and one neither evaluation span touches. Giving it a
separate half-life is a direct application of the reproduction's finding that different
parameterisations genuinely prefer different memory.

**The Elo replay reads only E0.** Ratings could be carried across the promotion boundary from the
lower tiers, which would hand promoted teams a real rating instead of a cold start. That is a real
advantage and it belongs to the multi-tier arm; including it here would confound "per-team vs
scalar" with "one tier vs four" and leave neither interpretable.

### Pre-registered bar

The standing acceptance rule, unchanged. Baseline is **`elo-dc`** and the candidate is
**`dixon-coles`**, so a favourable delta is evidence that the production choice was correct:

1. paired-bootstrap RPS delta favourable — 95% CI excludes 0, or P(better) ≥ 0.95;
2. delta vs the Shin de-vigged market must not degrade.

Corroborated by a HAC-corrected Diebold–Mariano, and FDR-controlled across the family of arms.

### What each outcome will mean

* **Accept** — the production parameterisation is justified on measured evidence rather than on an
  argument about sparsity, and the magnitude fills a gap the literature leaves open.
* **Null** — the ~40 extra parameters are buying nothing on a decade of Premier League matches.
  That would be a genuinely surprising and publishable negative, and would argue for reverting
  production to the four-parameter model on parsimony grounds alone.
* **Reject (Elo wins)** — the sparsity argument applies to club football too, and production is
  wrong. This is the outcome I consider least likely and would investigate hardest before
  believing, starting with whether the per-team model's promoted-team cold start is doing the
  damage.

A null or a reject would be reported as-is. The point of pre-registering the interpretation is that
none of these three readings can be chosen after the number appears.

### Prediction, recorded to be scored later

Per-team att/def wins, by −0.002 to −0.006 RPS. Reasoning: the per-team model already scored 0.2005
against a market at 0.1968, and the scalar cannot express attack/defence asymmetry, which is large
and persistent in a 20-team league. Against that, the scalar's four parameters are far better
determined, and Elo ratings are themselves a strong summary — so a delta smaller than 0.002 would
not shock me.

### Addendum, written after tuning and before the test run

Tuning `elo-dc` on the tuning span produced two things worth recording *before* the confirmatory
run, so the final entry cannot imply I was surprised only at the end.

**The prediction above already looks wrong.** On the tuning span `elo-dc` scores **0.19760** where
the per-team model scores **0.20048** — the scalar is ahead by ~0.0029, in the opposite direction.
The test-span comparison is still the one that counts, and these are unpaired numbers from separate
runs, but the sign is not what I wrote down.

**The half-life sweep hit a grid edge, which the project treats as a red flag**, so the grid was
widened rather than the edge adopted. Extended, it stays monotone decreasing to effectively uniform
weights: 0.19760 at 1825 days → 0.19748 with no decay at all. That is structural rather than a
failed search — **the Elo replay already carries the recency weighting**, so the layer above it
only calibrates a rating-difference-to-goal-rate map, and that relationship is stable enough to
want every match equally. The whole effect is 0.00012 RPS, so it changes nothing material; it is
set correctly for fairness, not for advantage.

Tuned values: **K = 15** (interior to 10..60, shallow), **no decay**.

---

## 2026-08-17 — RESULT, Arm 1: NULL. The prediction was wrong.

```
walk      : 1153 barriers, 2016-08-13 -> 2026-05-24 | pool 3,800 | market 0.1968

arm                   RPS  log loss   skill  draw res  vs market   vs baseline
elo-dc             0.1996    0.9699   16.5%   0.00163    +0.0071   (baseline)
dixon-coles        0.2005    0.9718   16.1%   0.00202    +0.0082   +0.0009 [-0.0005, +0.0022] P=0.099

  reject  dixon-coles   gate1 FAIL (P = 0.099), gate2 FAIL
```

**Per-team attack and defence do not beat a single Elo rating scalar.** The delta is +0.0009 with a
confidence interval straddling zero, so this is a null rather than a reject — but the point estimate
runs the *wrong way*, and the scalar is also ahead on the market gap (+0.0071 against +0.0082).

I predicted −0.002 to −0.006 in the per-team model's favour. The research report predicted the same
direction with more confidence than I did: "expect this to help; the whole lineage is built on it."
Neither survived contact with the data.

### The result replicates on an independent decade

| span | delta (per-team − Elo) | 95% CI | P(per-team better) |
|---|---|---|---|
| test 2016-17..2025-26 | +0.0009 | [−0.0005, +0.0022] | 0.099 |
| sensitivity 2006-07..2015-16 | +0.0008 | [−0.0003, +0.0018] | 0.079 |

Same sign, near-identical magnitude, both nulls, on two decades that share no matches. Diebold–
Mariano agrees with the bootstrap on the test span (statistic 1.25, p = 0.21), which is the
robustness signal the two tests exist to provide.

### The obvious confound was checked and is not the explanation

Elo *retains* a relegated club's rating across its absence, whereas the per-team model resets a
club with too little effective history to league average. That should hand Elo an advantage exactly
on promoted-team fixtures. It does not:

| slice | elo-dc | per-team | delta |
|---|---|---|---|
| involves a promoted team (n=1,080) | 0.1893 | 0.1899 | +0.0007 |
| established clubs only (n=2,720) | 0.2037 | 0.2046 | +0.0009 |

The gap is the same on both sides of the partition, so rating retention is not driving it.

### This is a substantive null, not two copies of the same model

The harness's does-it-do-anything guard passed, which for a null result is the load-bearing check —
it is exactly the WC2026 false-null trap, where a broken arm silently reproducing the baseline
looks identical to an honest null. Quantified, the two arms disagree a great deal:

| | |
|---|---|
| mean absolute probability difference | **0.0331** per outcome |
| largest single-match difference | 0.3573 |
| matches differing by >0.05 on some outcome | **39.5%** |
| correlation of per-match RPS | 0.9535 |

So this is not "two parameterisations that collapse to the same forecast". They disagree materially
on two matches in five, by up to 36 percentage points, and **still score the same in aggregate**.
Their per-match errors are highly correlated, which is precisely the condition that makes the
paired bootstrap sensitive — an unpaired comparison would not have resolved a 0.0009 delta on 3,800
matches, and the interval would have been wide enough to hide a real effect.

### The comparison was fair, and the asymmetry in tuning is justified by the data

`elo-dc` got an extended half-life grid and the production model did not, which looks like unequal
effort until the curves are compared. The per-team model's sweep has a genuine **interior**
optimum — it turns at 730 and rises through 1095, 1460 and 1825 — so extending its grid would have
found nothing. `elo-dc`'s sweep was monotone to the edge, so extending it was mandatory under the
project's own grid-edge rule. The asymmetry follows from what the data did, not from how hard each
model was pushed.

### What the null actually says: 67 parameters, bought nothing

The fits report it directly — **4 parameters against 67** (3 global plus 2×(20−1) team terms), for
statistically indistinguishable accuracy across two decades. In a 20-team league with a two-year
memory, per-team attack and defence are **over-parameterised relative to the information
available**, and the Elo scalar's sequential update is acting as a very effective regulariser.

That reading is supported by where the per-team model does win. It is ahead in 2018-19 through
2021-22 and behind in 2022-23 and 2024-25 — season-level noise of ±0.005 around a zero effect, not
a stable edge. Its largest single-season win is **2020-21 (−0.0046)**, the empty-stadium season,
which is consistent with per-team parameters adapting faster than Elo when home advantage collapses.

### Decision: production stays per-team, and that is a choice about utility, not accuracy

**Neither direction clears the bar.** Reversed — elo-dc as the candidate against per-team as
baseline — the delta is −0.0009 with P(better) = 0.901, still short of 0.95. The acceptance rule
declines to move production in either direction, which is the correct answer when two models are
indistinguishable.

Production therefore stays on per-team attack/defence, on these grounds and no others:

* most of the remaining roadmap is built on per-team structure — the dynamic-states arm is per-team
  by construction, and the xG channel, multi-tier fit and time-varying home advantage all attach to
  team parameters rather than to a scalar;
* the season simulator needs per-team strengths to propagate;
* accuracy is equal, so keeping it costs nothing measurable.

What must **not** be claimed is that the data justified it. It did not. Recorded here so no later
entry can imply otherwise.

### The lead this opens

If the per-team model is over-parameterised and the Elo scalar under-expressive, the synthesis is
**per-team attack/defence shrunk toward a scalar-derived prior** — a hierarchical fit rather than
either extreme. Baio & Blangiardo's over-shrinkage mixture is the published precedent, and the
research report lists hierarchical Bayes in the state-space lineage. This is a recorded lead, not
an adopted change; it goes into the backlog rather than into production, because point estimates
from a losing arm are exactly what the standing discipline says not to act on.

Also worth noting for the dynamics arm: **elo-dc's likelihood prefers no time decay at all**,
because the Elo replay already carries the recency weighting. A score-driven dynamic model does the
same job more principledly, which strengthens the case that the dynamics arm is competing with Elo
rather than with the static per-team fit.

---

## 2026-08-17 — PRE-REGISTRATION, Arm 2: structural home advantage

*Written before the comparison was run. The regime table below is descriptive statistics used to
define the arm; no arm result existed.*

### Hypothesis

Giving home advantage explicit structure — a time trend, an empty-stadium term, or both — lowers
pooled RPS against the production model, which fits a single global `h` per barrier.

### Why the prior is stronger than the brief's "small positive"

The brief expects a small gain. Three measurements already on the record argue for more:

* the fitted `h` falls **+0.3240 → +0.2709 → +0.1774** across two independently-run backtests
  spanning 2006-2026 (×1.38 → ×1.19 on the home rate), agreeing to four decimals at the handover;
* test-decade base rates are home 44.6% / draw 23.2% / away 32.1% against a 25-season norm of
  ~46.2 / 27.5 / 26.3 — away wins some six points above their long-run rate;
* Pitcan's §4 reports the same trajectory in Serie A, home:away goals **1.38 → 1.14**, so this is
  not a Premier League quirk.

A single global `h` fitted on 730-day decay is therefore averaging over regimes that differ visibly
*within the span the model is judged on*.

### The empty-stadium regime, measured

| regime | n | home% | away% | home:away goals | ppg diff |
|---|---|---|---|---|---|
| pre-COVID 2015-08..2020-03 | 1,808 | 45.7 | 30.3 | 1.279 | +0.46 |
| **restart 2020-06..2020-07** | 92 | **46.7** | 31.5 | **1.315** | **+0.46** |
| **2020-21 season** | 380 | **37.9** | **40.3** | **1.008** | **−0.07** |
| 2021-22 | 380 | 42.9 | 33.9 | 1.159 | +0.27 |
| 2022-08..2026-05 | 1,520 | 44.5 | 31.4 | 1.212 | +0.39 |

2020-21 is a collapse — away wins outnumber home wins, for the first time in English top-flight
history. **But the June–July 2020 restart, also played behind closed doors, shows no effect at
all**: home 46.7% and a 1.315 goal ratio, indistinguishable from the pre-COVID baseline.

**The window is defined causally anyway** — every match played without a crowd, 2020-06-17 to
2021-05-23. Dropping the restart because it fails to show the expected effect would be fitting the
definition to the outcome, and would make the dummy look stronger than the evidence deserves. If
the restart dilutes the term, that is a finding about the crowd hypothesis. Ninety-two matches is
in any case too few to conclude the restart was genuinely unaffected. Two known impurities stay in
for the same reason: partial crowds in December 2020 and again in May 2021.

Note also that home advantage has **not** returned to its pre-COVID level (44.5% against 45.7%),
which is why the trend term is tested separately rather than folded into the dummy.

### Arm definitions — one axis each, three arms, FDR-controlled

Baseline is `dixon-coles`. Each arm adds parameters that enter the home rate only, are fitted
jointly by the same weighted likelihood, and **contribute exactly zero at prediction time** — a
future match is neither in the past nor behind closed doors, so the forecast uses the current `h`
rather than a window average. That last property is the whole point of the arm.

* **`ha-trend`** — `h(t) = h + h_trend · years_before_barrier`. One parameter.
* **`ha-empty`** — `h(t) = h + h_empty · 1[no crowd]`. One parameter.
* **`ha-both`** — both. Two parameters.

Three arms is a family, so Benjamini–Hochberg applies across it. Everything else is shared with the
baseline through one code path, so a paired delta is attributable to the seam alone.

### Pre-registered bar

The standing rule: paired-bootstrap delta favourable (95% CI excludes 0 or P(better) ≥ 0.95) **and**
no degradation against the market, with BH-FDR across the three arms and DM as corroboration.

### What each outcome will mean

* **Accept** — home advantage is genuinely non-constant on a decade horizon, and the production
  model has been leaving a measurable amount on the table by averaging over it.
* **Null** — the 730-day decay already tracks the drift well enough that stating it explicitly adds
  nothing. Given the drift is real and large, this would say the *decay* is doing the job, not that
  the drift does not exist — a distinction the entry must make, because "no detectable effect
  through this pipe" is not "no effect".
* **`ha-empty` null while `ha-trend` accepts** — the crowd hypothesis is weaker than the secular
  decline, consistent with the restart anomaly above.

### Prediction, recorded to be scored later

`ha-trend` gains −0.001 to −0.003; `ha-empty` gains less, −0.000 to −0.002, diluted by the restart
and by the decay already down-weighting 2020-21 by the time it matters; `ha-both` lands near
`ha-trend`. I put maybe 50% on any of the three clearing gate 1 — the drift is real but the decay
is already a crude version of the same correction, and Arm 1 has just taught me that extra
parameters do not automatically pay for themselves here.

---

## 2026-08-17 — RESULT, Arm 2: NULL, but an informative one — and a bug found mid-arm

```
arm                   RPS  log loss   skill  draw res  vs market   vs baseline
dixon-coles        0.2005    0.9718   16.1%   0.00202    +0.0082   (baseline)
ha-trend           0.2005    0.9719   16.1%   0.00189    +0.0083   +0.0000 [-0.0001, +0.0002] P=0.306
ha-empty           0.2003    0.9715   16.2%   0.00200    +0.0081   -0.0001 [-0.0004, +0.0001] P=0.865
ha-both            0.2004    0.9717   16.2%   0.00188    +0.0082   -0.0000 [-0.0003, +0.0002] P=0.629

  reject  ha-trend   gate1 FAIL (P=0.306)   gate2 FAIL
  reject  ha-empty   gate1 FAIL (P=0.865)   gate2 pass
  reject  ha-both    gate1 FAIL (P=0.629)   gate2 pass
```

All three rejected. Benjamini–Hochberg across the family: 0 of 3, adjusted p 0.66–0.74. Diebold–
Mariano agrees.

### A mis-specification found and fixed before the result was believed

The first run returned all three arms at exactly +0.0000 — suspiciously clean. The by-season slice
showed why: **`ha-empty` was *worse* in 2020-21 (+0.0006), the one season it exists for.**

The cause was mine. Structural terms were applied when *fitting* but zeroed when *predicting*, so
the empty-stadium arm cleaned the crowd effect out of its historical estimate and then forecast the
2020-21 matches as if crowds were present — the worst of both. Whether an upcoming match is played
behind closed doors is public before kickoff, so applying it is leak-free; omitting it was simply
wrong.

After the fix, that season flips from **+0.0006 to −0.0013**, a swing of 0.0019 in the season that
matters, and `ha-empty` moves from P=0.324 to **P=0.865** and from failing gate 2 to passing it.
`ha-trend` is unchanged to four decimals, which is the consistency check — the trend *is*
legitimately zero at prediction, since a match is zero years before its own barrier.

This is the failure mode the harness's does-it-do-anything guard cannot catch: the arms genuinely
differed, so the guard passed, but one of them was differing *wrongly*. A regression test now pins
it. Had it gone unnoticed, this entry would have recorded a clean null produced by a broken arm.

### The null is real, and it is a dilution result

`ha_empty` is not a term that failed to find anything. Fitted across barriers it lands consistently
at **−0.08 to −0.15** in log-goal units — home sides scored roughly 10% fewer goals behind closed
doors, matching the raw collapse from a 1.279 home:away goal ratio to 1.008. It then improves
2020-21 by −0.0013.

It fails anyway, because **one season in ten, correctly handled, is worth −0.0001 pooled**. The
effect is real, the term captures it, and the yardstick is a decade. This is precisely the
distinction pre-registered above: *no detectable effect through this pipe* is not *no effect*. A
model forecasting the 2020-21 season specifically should carry this term; a model judged on a
decade cannot justify it.

### `ha-trend` returns exactly zero, and that answers the other question

The trend term contributes nothing at all (+0.0000, P=0.306). Given the drift is large and
well-measured — `h` falling ×1.38 → ×1.19 over twenty years — the reading is that **the 730-day
exponential decay is already tracking it**. Stating the drift explicitly adds nothing the decay was
not already doing implicitly. That is a satisfying answer to a question the brief left open, and it
retires the "time-varying home advantage" idea in its simple form rather than leaving it as a
perpetual maybe.

It also revises the prior I raised after the production backtest. The *measurement* of drift was
correct and stands; the inference that a model would gain by modelling it explicitly does not.

### Scoring the prediction

I predicted `ha-trend` −0.001 to −0.003 and `ha-empty` −0.000 to −0.002, with ~50% that any arm
clears gate 1. `ha-trend` came in at +0.0000 — outside my range and on the wrong side.
`ha-empty` at −0.0001 was inside it. None cleared gate 1, so the scepticism was warranted and the
specific trend prediction was not. Two arms now, two wrong directional calls: worth noting as a
pattern rather than as two coincidences.

### On leakage

The empty-stadium window is a calendar fact about public health policy, not an outcome-derived
quantity, and each match's status was known before its own kickoff. The fixed end date is only used
to classify training rows, which all lie before the barrier. No path from a result to its own
forecast.

Seams remain off in production; all four arms leave `dixon-coles` byte-identical.

---

## 2026-08-18 — BLOCKED, Arm 4: there is currently no accessible xG source

Arm 4 (xG as a second observation channel) is cleared on the evidence — the `pitcan2026`
reproduction confirmed the pattern and predicted the arm would pass gate 1 — and its *mechanism* is
already built and tested: the log-pool weight estimator, the second-channel model, the conversion
from a chance-creation rate to a goal rate. Only the input is missing.

### What was checked, 2026-08-18

| source | status |
|---|---|
| **Understat** `robots.txt` | **`User-agent: * / Disallow: /`** — crawling not permitted |
| Understat `/match/{id}`, `/league/EPL/{year}` | **404** (both returned data on 2026-08-16) |
| Understat `/office` | 307 redirect, appears to be a login portal |
| **FBref** `/en/comps/9/Premier-League-Stats` | **403** |
| football-data.co.uk `notes.txt` + all 132 cached files | **no xG columns for England**, confirmed |
| **StatsBomb open data** | Premier League: **2003/04 and 2015/16 only** |
| football-data.org API | 403 without a key |
| local Kaggle credentials | present but a 37-byte stub, not valid JSON |

This is a **material update to Correction 4**, which records Understat as the single live xG source
following FBref's January 2026 Opta licence loss. As of today Understat's public pages 404 *and*
its robots.txt disallows all crawling, so it is not a source this project may use regardless of
whether the pages return. There is presently **no accessible xG source for the Premier League,
live or archival.**

Understat's pages were readable on 2026-08-16, two days before this entry, so the change is recent.
The `/office` portal suggests access may have moved behind registration or licensing rather than
disappearing.

### Why StatsBomb does not rescue it

The open-data repository would let us **train** an xG model — the research report recommends
exactly that as the hedge for methodological control — but training is not the constraint.
Applying an xG model needs *shot-level events for every match being forecast*, and StatsBomb
publishes two Premier League seasons, neither inside the test decade. Our own corpus carries shot
**counts**, not shot locations, so it cannot support an xG computation. A model with nothing to
score is not a solution.

### The arm is paused, not cancelled, and nothing is wasted

Everything except the input exists and is under test: `reproduce/pooling.py` (log pool, weight
fitting, the profile that distinguishes a genuine boundary solution from an optimiser stopping at a
bound, the simplex extension), `model/shots.py` (the identical machinery on a chance-creation
target, with the league-wide finishing conversion), and the `dixon-coles-sot` arm. Swapping shots
on target for xG changes the input column and nothing else.

**Shots on target remains available as the chance-creation channel** — full coverage from 2000/01,
already ingested, and the substitution Pitcan himself makes in his §5.3. Running the arm that way
was offered and deliberately declined in favour of obtaining real xG, so that the result speaks to
xG specifically rather than to chance-creation channels in general. Recorded so the choice is not
silently revisited later.

### Standing note on collection ethics

`robots.txt` is checked before any automated collection, and a `Disallow` is treated as decisive
regardless of whether the pages happen to respond. That is why Understat was not scraped even
though its match pages were readable two days ago.

---

## 2026-08-18 — UNBLOCKED, Arm 4: an xG source, obtained and validated

The blocker recorded earlier today is resolved. Understat is still not scrapeable — its
`robots.txt` remains `Disallow: /` and its match pages still 404 — so the figures come instead
from a Kaggle dataset published under an explicit licence, which is a different artefact obtained
on different terms. That distinction was put to the project owner and this route chosen
deliberately.

    dataset : yarknyorulmaz/understat-match-team-metrics-dataset-epl-v16-v24
    licence : Open Database License (ODbL)
    source  : understat.com, mirrored
    coverage: 3,420 Premier League matches, 2015/16 -> 2023/24

### Validated against a source we already hold, not taken on trust

Joined to the football-data.co.uk corpus on teams and date:

| check | result |
|---|---|
| join on date + teams | 3,394 of 3,420 exact; **all 26 remaining resolve at exactly ±1 day** |
| **goals, both sides** | **3,394 / 3,394 identical** |
| shots on target | 98.0% / 98.2% identical |
| xG calibration | mean home xG 1.567 vs 1.555 goals scored; away 1.260 vs 1.266 |

The goals agreement is the load-bearing one: a mirror that had been mangled, misaligned or
fabricated would fail it instantly. It is therefore enforced on **every** joined row at load time
rather than checked once here — `attach()` raises if any match's score disagrees. The ±1 day
tolerance exists because Understat timestamps by kickoff and football-data.co.uk by calendar date;
exact dates are tried first, so a fixture cannot steal another meeting's xG.

The xG calibration is a second, independent reassurance: unbiased against realised goals to within
0.012, which is what a competent xG model should look like and what a corrupted feed would not.

Six team names needed aliases (`Manchester United` -> `Man United` and five siblings) — derived by
set difference against the roster rather than guessed, and then confirmed by the score check.

### The coverage cliff, and what it does to the arm

xG runs 2015/16 to 2023/24. Against the test span that is **8 of 10 seasons, 3,040 of 3,800
matches**, with nothing for 2024-25, 2025-26, or the 2026/27 season the model must score live.

This does **not** stop the arm running on the full span. The channel model estimates team strengths
*from* xG and then predicts goals, so prediction needs only team identities — a 2025-26 barrier
still yields a forecast, just one whose xG information stops in May 2024. Both framings are
therefore reported, and they answer different questions:

* **covered subset (2016-17..2023-24)** — does the xG channel carry information *when it exists*?
  This is the scientific question and the primary result.
* **full test span** — what would production get from this source *today*? This is the
  operational question, and it is expected to be worse because the channel goes stale.

Even a win on both would not license wiring xG into production for 2026/27: there is no live feed.
An adopted-but-unrunnable arm would be a reason to buy one, not a reason to claim an improvement.

### Pre-registration, Arm 4

**Hypothesis.** A chance-creation channel built on xG lowers pooled RPS against the goals-only
production model on the xG-covered subset.

**Arm.** `dixon-coles-xg`: identical machinery to the baseline, fitted to xG counts instead of
goals, converted back to goal rates by a league-wide finishing factor, with the τ correction
dropped because it would have been estimated against a different quantity. This is Pitcan's §5.3
specification with xG substituted for shots on target, and it shares one code path with
`dixon-coles-sot` so the two differ only in which columns they read.

**Bar.** The standing rule — paired-bootstrap delta favourable (95% CI excludes 0 or
P(better) ≥ 0.95) and no degradation against the market — with `dixon-coles-sot` run alongside as a
third arm so BH-FDR applies across the family and the two channels can be compared directly.

**Prediction, from the reproduction.** It should **pass gate 1 and leave the market gap untouched**:
the reproduction found chance-creation carries information the goals model lacks (pool weight
0.17–0.63 depending on decay) while earning 0.000 against the price. I expect xG to beat shots on
target, since xG is the refinement shots-on-target proxies for. Magnitude −0.001 to −0.004 on the
covered subset.

**Two known handicaps, recorded before the run so they are not excuses afterwards.**
The xG arm trains on 2015/16 onward where the goals model trains from 1993, so it has roughly a
fifth of the history at every barrier. And xG is continuous, so applying a Poisson likelihood to it
is an approximation — routine in this literature, but an approximation. Both bias *against* the
arm, so a win would be despite them.

**What a null will mean.** Given the reproduction measured real incremental information in the
chance-creation signal, a null here would most likely indict the short training history or the
staleness rather than the signal — and the covered-subset-versus-full-span split is what will
separate those two explanations.

---

## 2026-08-18 — RESULT, Arm 4: NULL, and a qualification of the paper's own headline diagnostic

**Primary — the xG-covered subset (2016-17..2023-24, 3,040 matches, 930 barriers):**

```
arm                   RPS  log loss   skill  draw res  vs market   vs baseline
dixon-coles        0.1979    0.9596   17.6%   0.00221    +0.0074   (baseline)
dc+xg              0.1975    0.9578   17.8%   0.00199    +0.0071   -0.0004 [-0.0012, +0.0003] P=0.860
dc+sot             0.1979    0.9597   17.6%   0.00206    +0.0074   +0.0001 [-0.0001, +0.0002] P=0.276
```

**Secondary — the full test span (3,800 matches), where xG is stale after May 2024:**

```
dc+xg              0.2004    0.9712   16.2%   +0.0084   -0.0001 [-0.0008, +0.0005] P=0.630
dc+sot             0.2005    0.9719   16.1%   +0.0082   +0.0000 [-0.0001, +0.0002] P=0.370
```

Both arms rejected on both pools; Benjamini–Hochberg rejects 0 of 2.

### The arm ran the right comparison the second time

The first run tested each channel as a **replacement** for the goals model, which is not Arm 4 and
is a much weaker proposition: `dixon-coles-xg` alone scores 0.2020 against the baseline's 0.2005
(+0.0015, P=0.024 — decisively worse), and shots on target worse still at 0.2031. Pitcan's shots
model loses to his goals model outright too. The question was never whether the channel wins alone;
it is whether it carries information the goals model lacks *beside* it. Corrected to a logarithmic
pool before anything was concluded.

The pool weight is fitted **online, on forecasts the walk has already made and whose results have
since landed** — at each barrier the weight minimises log loss over every earlier barrier's
out-of-sample predictions. Leak-free by construction, and it avoids surrendering a season of the
test pool to a validation window, which mattered because xG begins with 2015/16 and there is no
earlier xG history to fit a weight on.

### The pool is emphatically not degenerate

| arm | mean weight on channel | max | share of barriers above 0.05 |
|---|---|---|---|
| `dc+xg` | **0.457** | 0.618 | 91% |
| `dc+sot` | 0.103 | 0.305 | 80% |

**xG earns 4.4× the weight of shots on target**, confirming the pre-registered expectation that xG
would beat the proxy it refines. The shots weight of 0.103 also lands near the reproduction's 0.170
at this half-life, so the two independent estimates agree.

### The finding: a 0.46 pool weight buys 0.0004 RPS

This is the part worth keeping. By the predictive-likelihood criterion the xG channel carries
**substantial** information the goals model lacks — nearly half the pooled forecast. The resulting
improvement is **−0.0004 RPS (P=0.860) and −0.0017 log loss (P=0.910)**, neither reaching the bar.

Pitcan proposes the pooling weight as the quantity that "should be the headline diagnostic in this
literature", in place of accuracy quoted beside a market figure. Measured here, the weight answers
*"does this channel carry information the other lacks?"* — and answers it well. It does **not**
answer *"does using it improve the forecast?"*, and the gap between those two questions is an order
of magnitude. Two forecasts that are highly correlated can pool near 50/50 and barely move any
score, because the pool mostly re-expresses what both already agreed on.

That is a qualification of the paper's central methodological proposal, found by running it rather
than by reading it, and it is the kind of thing only a reproduction surfaces.

### Staleness is real, and the pre-registered split separated it

The pre-registration said the covered-subset-versus-full-span contrast would distinguish "the
signal is weak" from "the signal is stale". It did: `dc+xg` strengthens from **P=0.630 on the full
span to P=0.860 on the covered subset**, and its market gap moves from degrading (+0.0084 against
+0.0082) to improving (+0.0071 against +0.0074). The channel does more when its data is current,
which is exactly what a staleness explanation predicts and what a weak-signal explanation would
not.

`dc+xg` is on that basis the strongest arm this project has tested — and it still fails.

### Against the reproduction's prediction

The reproduction predicted the channel would pass gate 1 and leave the market gap untouched. Both
halves are wrong in an interesting way: it **failed** gate 1 (P=0.860 < 0.95), and on the covered
subset it **improved** the market gap rather than leaving it flat. The pooling weight transferred
from Serie A to the Premier League; the consequence for forecast quality did not.

### Scoring the prediction

I predicted −0.001 to −0.004 on the covered subset with xG beating shots on target. Direction and
ranking right, magnitude wrong by roughly an order of magnitude (−0.0004). Three arms now, three
magnitude misses, and the two directional calls I got wrong were both on arms I expected to win.
The pattern is consistent: **I over-predict effect sizes in this problem**, which is worth
carrying into the remaining pre-registrations.

### Two handicaps, as recorded before the run

Both were declared in advance so they could not become excuses, and both still stand: the xG arm
trains on 2015/16 onward against the goals model's 1993, roughly a fifth of the history at every
barrier; and xG is continuous, so the Poisson likelihood is an approximation. Both bias against
the arm, so the true effect is plausibly a little larger than measured — but not, on this evidence,
by the order of magnitude that would change the verdict.

### Production status

Unchanged. Even had it passed, the xG channel could not be wired in for 2026/27: the source stops
in May 2024 and there is no live feed. An adopted-but-unrunnable arm would have been an argument
for buying one.

---

## 2026-08-18 — PRE-REGISTRATION, Arm 3: score-driven dynamic team states

*Written before any comparison was run on either evaluation span. The implementation existed, and
two things had already been seen and are declared below so they cannot be quietly forgotten: an
untuned single-season smoke run, and the opening cells of the tuning sweep.*

### Hypothesis

Letting each team's attack and defence move **within** the training window — a state updated after
every match by the score of the conditional likelihood — lowers pooled RPS against the production
model, which holds both constant and handles time variation only by down-weighting old matches.

### The bar is −0.003, and this is the arm where that correction bites

Correction 1 of this project's founding entry exists for this arm specifically. The research
report's TL;DR headlines a **−0.008** gain for dynamic models, but its own §B table gives three
rows on the same 2,660 EPL matches:

| specification | ARPS |
|---|---|
| static bivariate Poisson | 0.2062 |
| **semi-dynamic, DC-weighted** | **0.2014** |
| dynamic (Koopman & Lit) | 0.1982 |

Our baseline **is** the middle row — a per-team Dixon–Coles with exponential decay is exactly that
specification, and it landed at 0.2005, right where that predicts. So the honest bar against the
thing we actually have is **0.2014 → 0.1982 ≈ −0.003**, and the −0.008 is the distance from a
*static* model nobody here is running. Half of the headline gain has already been collected by the
decay. This number must not appear anywhere in this project as −0.008.

That still makes it, on paper, the largest single effect left on the arm list.

### What the arm does

Each team carries a deviation from its fitted level, `a_i` on attack and `d_i` on defence, both
starting at zero:

```
log lam = [c + h + A_H - D_A] + a_H - d_A
log mu  = [c     + A_A - D_H] + a_A - d_H
```

and after the match the four states involved move by the scaled score, `s = (x - lam + dlog tau) / lam**e`:

```
a_H <- B*a_H + K*s_home      d_A <- B*d_A - K*s_home
a_A <- B*a_A + K*s_away      d_H <- B*d_H - K*s_away
```

For a Poisson log-rate the score is `goals - expected goals`, so this reads as "a team that beats
its expectation gets better, in proportion to how much it beat it". The mirror on defence is not a
second assumption: `a_H` and `d_A` enter the same rate with opposite signs, so their derivatives
are equal and opposite. This is the Generalised Autoregressive Score family (Creal, Koopman & Lucas
2013) — the observation-driven counterpart to the latent-state model Koopman & Lit fit, which is
what makes it affordable at 1,153 barriers.

### Four design decisions, declared before the result

Each could reasonably have gone the other way, so each is recorded now rather than defended later.

1. **Estimation is two-stage.** Levels come from the ordinary weighted MLE, unaware that any state
   exists; the filter runs afterwards. Koopman & Lit estimate jointly. Two-stage is less efficient
   and it **understates the arm** — the level fit has already absorbed into a constant some of the
   variation the states exist to explain. The bias runs against acceptance, which is the safe
   direction, and it is what keeps the walk affordable.
2. **The clock is team-match time, not calendar time.** A state decays when its team plays. This is
   the Elo convention and the natural one for a rating, but it means a team idle through an
   international break carries an undecayed state into its next fixture.
3. **The filter re-runs at every barrier, using that barrier's level fit.** So a 1998 match is
   scored against a level a forecaster standing in 1998 would not have had. Nothing dated at or
   after the barrier enters anything, so the acceptance instrument sees no leakage; states are
   filtered, levels are smoothed. Standard practice, and stated because it looks like leakage at a
   glance.
4. **The arm gets its own likelihood half-life, tuned separately.** Decay and dynamics are
   *substitutes* — both exist to track time variation — so handing this arm the production 730
   days would make the comparison a test of whose hyperparameter happened to suit whom. Exactly the
   argument that gave `elo-dc` its own half-life. If the tuning wants a much longer half-life here,
   that is itself the finding: the states would be doing the forgetting instead.

### Tuning protocol

`K`, `B`, `e` and the half-life are selected on `backtest.tuning_span` (1996-97..2005-06), the
window neither evaluation span touches, by one shallow coordinate pass — the same protocol the
production half-life and `elo-dc`'s K came from. `K = 0` is included as a grid point and must
reproduce the baseline's tuning-span RPS exactly, which makes the sweep self-checking. A winner at
a grid edge is a red flag to widen on, not a value to adopt.

### Pre-registered bar

The standing rule: paired-bootstrap RPS delta favourable (95% CI excludes 0 **or** P(better) ≥ 0.95)
**and** no degradation against the Shin de-vigged market on the odds-covered subset. DM as
corroboration. One arm, so no FDR correction applies within this family.

Two confirmatory runs, both fixed now: the **test span** (2016-17..2025-26) is the gate, and the
**sensitivity span** (2006-07..2015-16) is reported alongside it. A dynamics parameter tuned on
2003-2006 that only works on one of two later decades is a tuning artefact, and the second run is
what would show it.

### A pre-registered sub-analysis the literature does not have

The research report's §B says this outright: the theoretical case for dynamic models is that a
state-space update *localises* information — A beating B updates A and B, where a weighted
likelihood lets that result contaminate unrelated team C — and that this predicts the dynamic edge
is concentrated exactly where a fitted-then-frozen strength is most out of date. It then notes that
**no paper it found isolates the effect size by regime**, and calls that a gap worth a
pre-registered sub-analysis.

So the pool is partitioned three ways, by keys that are known before kickoff and never read off a
result:

| regime | definition | why |
|---|---|---|
| `early_season` | either side inside its first **6** matches of the season | the model is carrying last summer's squad into this season |
| `post_january_window` | any match in **February** | the month after the window shuts, when mid-season signings first play |
| `settled` | everything else | the regime where the static fit is at its freshest |

Neither threshold is tuned and neither gates anything — this is a diagnostic, reported with a
paired delta per regime. It lives in `eval/slices.py` so every future arm gets it too.

**The directional prediction:** the delta is more favourable in `early_season` than in `settled`.
If dynamics help *uniformly*, the localisation story is not the mechanism and something else is
driving whatever gain appears. If they help *only* in `settled`, the mechanism is backwards and I
should not believe the arm even if it passes.

### What each outcome will mean

* **Accept** — the first arm this project has accepted, and it would say the production model's
  single mechanism for time variation is genuinely too blunt: form exists within a season and a
  decayed constant cannot represent it.
* **Null with visible states** — the reportable one. If the state dispersion is materially non-zero
  and the forecast still does not improve, the finding is that the 730-day decay already captures
  what is capturable, and that the extra structure is re-expressing rather than adding. That is the
  same shape as Arm 4's result, where a 0.46 pool weight bought 0.0004 RPS, and it would make two
  independent demonstrations of the same thing.
* **Null with states near zero** — a broken experiment, not a result. The `dynamics` block in the
  report exists to tell these two apart, and it is this arm's analogue of Arm 4's pool weight.

### Prediction, recorded to be scored later

**−0.0010 to −0.0025 on the test span, and I put 60% on it clearing gate 1.**

Higher than my usual because the mechanism is the one thing the baseline structurally *cannot* do —
Arms 1, 2 and 4 all added parameters to a structure that could already express something close, and
all three were null. A within-season form state is a genuinely new degree of freedom.

Lower than the literature's −0.003 for three reasons, one of them about me: the two-stage estimator
gives up efficiency the joint one has; the level fit is refit at every one of 1,153 barriers where
Koopman & Lit's is not; and **three arms have now produced three magnitude misses, all in the same
direction — I over-predict effect sizes in this problem.** Shading a −0.003 literature figure down
to −0.002 is that correction applied deliberately rather than after the fact.

**Two things already seen, declared so they are not mistaken for foresight.** An untuned smoke run
on 2024-25 alone (K = 0.01, B = 0.95, 380 matches) scored 0.2077 against the baseline's 0.2110 — a
−0.0033 that is one season with no significance attached and no tuning behind it. And the first
three cells of the tuning sweep came in at −0.0002 to −0.0004 against the inert reference, an order
of magnitude smaller. The prediction above sits between them, closer to the sweep, because the
sweep is 342 barriers and the smoke run is one season.

**Also predicted:** the tuning will want a **longer** half-life than 730 days for this arm, because
the states take over the job the decay was doing. If it instead wants a shorter one, the two
mechanisms are complements rather than substitutes and I have the mechanism wrong.

---

## 2026-08-18 — RESULT, Arm 3: ACCEPT — the first arm to pass, and its mechanism is not the one predicted

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                   RPS  log loss   skill  vs market   vs baseline
dixon-coles        0.2005    0.9718   16.1%    +0.0082   (baseline)
dc-gas             0.1986    0.9667   16.9%    +0.0061   -0.0019 [-0.0032, -0.0005] P=0.995
```

**Gate 1 passes**: the 95% CI excludes zero. **Gate 2 passes**: the market gap improves from +0.0082
to +0.0061. Diebold–Mariano corroborates independently (HLN −2.53, p=0.011), and log loss moves the
same way (−0.0051, P=0.988). No state was ever clipped and tau stayed valid at every one of the
~10 million filter updates.

Tuned recursion: `K = 0.03`, `B = 0.99`, `e = 1.0` (inverse-information scaling), likelihood
half-life 2555 days. Mean state dispersion 0.129 in log-goal units — the states are saying
something, which is the precondition for the result meaning anything either way.

### The pre-registered mechanism test failed, and then failed again

This is the part that matters more than the verdict.

| regime | test span delta | P | sensitivity span delta | P |
|---|---|---|---|---|
| `early_season` | **−0.00000** | 0.495 | +0.00047 | 0.379 |
| `post_january_window` | +0.00118 | 0.288 | −0.00054 | 0.616 |
| `settled` | **−0.00270** | 0.999 | **−0.00114** | 0.957 |

The report's §B argues that a state-space model wins by *localising* information, and that this
predicts the dynamic edge is concentrated where a fitted-then-frozen strength is most out of date —
early season, post-transfer-window. It notes no paper isolates this, and calls it a gap worth a
pre-registered sub-analysis. So it was pre-registered.

**The gain is entirely in `settled` and exactly zero in `early_season`, on both decades
independently.** The localisation story, as a story about *when* the edge appears, is wrong here.

I also pre-registered this sentence: *"If they help only in `settled`, the mechanism is backwards
and I should not believe the arm even if it passes."* That sentence has fired, and walking it back
is exactly the move the pre-registration exists to prevent, so it gets argued rather than dropped.

**The sentence was wrong, and the tuning said so before the result did.** It assumed the states
would be a *form* state — fast-moving, most valuable when the level is stale. The tuning chose
`B = 0.99`, a memory of about 69 team-matches, or nearly two seasons. A state that takes two
seasons to move **cannot** express itself inside a team's first six matches; in the opening weeks
it is still carrying what it learned last season, which the level fit already knows. The regime
result is what that parameter *predicts*, and I failed to notice the implication when I read the
tuning output.

So the mechanism is not "catch form the decay missed". It is: **the level becomes a long-run
quality estimate over seven years of history, and the state carries where a club has drifted
relative to it.** That is a different claim from the report's, it is consistent with everything
else measured here, and it was reached by running the sub-analysis the report said nobody had run.

### The half-life crossover, which is the strongest evidence for that reading

The two mechanisms are substitutes, so the arm was tuned with its own likelihood decay. Scoring the
**static baseline at the same half-lives** turns a hyperparameter into a finding:

| half-life | `dc-gas` | static baseline |
|---|---|---|
| 730 (production) | — | **0.20048** |
| 1825 | 0.19849 | 0.20138 |
| **2555** | **0.19825** | 0.20156 |
| 3650 | 0.19837 | 0.20212 |
| 36500 (no decay) | 0.19875 | 0.20362 |

**A longer memory hurts the static model monotonically and helps the dynamic one.** Without states,
distant matches are noise about a club that no longer exists; with them, the level can be estimated
on everything while the state carries what changed. The states are what make old data usable, and
that is a statement about *what* the dynamics do rather than *when* they do it.

This is also the second time this project has watched a model with its own recency mechanism ask
the layer above it to stop forgetting. `elo-dc` did the same and ran monotone to no decay at all.

### The arm moves two axes, so the two axes were separated

`dc-gas` differs from the production model in two ways: it has states, and it fits its level with a
2555-day half-life rather than 730. That is deliberate and precedented — decay and dynamics are
substitutes, so each model is tuned on its own terms, exactly as `elo-dc` was — but it means the
headline is a two-axis change and the split has to be measured rather than asserted. A failing
inertness test is what forced the issue: zeroing the loading alone does *not* reproduce the
baseline, because the level fits still differ.

Three configurations on the identical walk, identical splits, identical matches:

```
configuration               RPS  vs market   vs production baseline
dixon-coles @ 730       0.20047   +0.00824   (baseline)
dixon-coles @ 2555      0.20414   +0.01218   +0.00367 [+0.00227, +0.00506] P=0.000
dc-gas      @ 2555      0.19860   +0.00607   -0.00187 [-0.00322, -0.00048] P=0.995

states alone (dc-gas @ 2555 vs dixon-coles @ 2555): -0.00555 [-0.00751, -0.00354] P=1.000
```

**The longer memory is a handicap the arm carries, not an advantage it borrows.** Stripped of its
states, a model fitted on seven years is worse than the production baseline by +0.0037 — nearly
twice the size of Arm 3's entire net gain, and decisively so. The tuning window showed the same
sign at +0.0011; on the test decade it is three times larger.

So the honest decomposition of the −0.0019 headline is: **−0.0056 from the states, +0.0037 given
back to the half-life.** Measured against a static model fitted the same way, the dynamics are
worth about three times what the arm's gate number shows.

That also sharpens the mechanism claim. It is not merely that a long memory becomes *tolerable*
once states exist — on this decade a seven-year memory is actively bad without them, and the states
turn it into the better configuration. The level and the state are doing genuinely different jobs:
long-run quality, and drift away from it.

**A question this raises and deliberately does not answer:** would `dc-gas` do better at 730 days,
given how much larger the static half-life penalty is on the test decade than on the tuning window?
That question cannot be answered here. Selecting a half-life on the test span is tuning against the
acceptance instrument, which is the one thing this project's protocol forbids outright, and knowing
the number is most of the way to being influenced by it. It is therefore recorded as the first item
for the retune the acceptance rule already mandates — to be run on `tuning_span`, where the arm's
half-life was selected against a grid that stopped at 1825 and never saw the interaction.

### Robustness, and the caveat that belongs next to the headline

**The sensitivity span (2006-07..2015-16) does not clear gate 1**: −0.0008 [−0.0020, +0.0003],
P=0.927, DM p=0.117. Same sign, half the magnitude, not significant. Gate 2 is not assessable there
— `avg_closing` begins in 2019/20.

**A season jackknife on the test span** (point estimates; the CI is not recomputed):

| dropped season | pooled delta over the other nine |
|---|---|
| none | −0.00187 |
| 2022-23 (the arm's best) | **−0.00109** |
| 2024-25 | −0.00154 |
| 2020-21 (the arm's worst) | −0.00226 |

One season carries about half the pooled effect. Drop it and what remains — −0.0011 — is
essentially the sensitivity span's −0.0008.

**Sign test across all twenty scored seasons**: the arm is ahead in 14 of 20 (8 of 10 on the test
decade, 6 of 10 on the earlier one), one-sided p = 0.058. Suggestive, not decisive, and
non-parametric, so it does not lean on the bootstrap.

Putting those three together, the honest estimate is that **the true effect is nearer −0.001 than
−0.002**, and that the test span's −0.0019 sits at the optimistic end of its own confidence
interval's implication. The arm passes the rule the project committed to in advance. It is not a
large effect and the entry should not be read as claiming one.

### Leakage was hunted before the result was believed

A single-season dry run came in at −0.0075, which is the signature this project treats as a bug
until proven otherwise. Three checks, all before the confirmatory run:

* **It does not beat the market.** Market 0.1962, `dc-gas` 0.2035 on 2024-25.
* **The baseline was unusually stale that season** — +0.0148 against the market versus its decade
  norm of +0.0082. 2024-25 is where a frozen strength should fail, and it did.
* **The placebo.** The filter was fed the same fixtures with the results randomly permuted, so
  every team kept its schedule and the scores carried no information about who played. Real results
  gain 0.0075; **scrambled results lose 0.0061.** A gain that survived scrambling would have been
  structural and the arm would have been wrong however good its numbers looked.

The placebo is now a standing test rather than a one-off.

### The tuning hit a grid edge and was not adopted until it did not

The first pass put the half-life at 1825, the top of the standard grid. The project's own rule is
that a grid-edge winner means the search never bracketed the optimum. Widened to 36500 the curve
turns over at 2555, so the adopted value is a real interior optimum. `K` and `B` are interior too.
`K` is weakly identified between 0.02 and 0.03 — they differ by 0.00001 RPS — so read it as "about
0.025"; 0.03 is the grid winner and is taken for that reason alone.

### Scoring the prediction

I predicted **−0.0010 to −0.0025 with 60% on clearing gate 1**. The result is **−0.0019, and it
cleared**. First magnitude hit after three consecutive misses, and it came directly from the
correction recorded at the end of Arm 4 — the literature said −0.003, I shaded it down because I
had over-predicted three times running, and the shading was right. That correction has now paid
for itself once.

I also predicted the tuning would want a **longer** half-life because the states take over the
forgetting. It wanted the longest available and then some. Right for the right reason.

And I got the regime prediction **wrong**, in the specific way described above. Two right, one
wrong, and the wrong one is the more interesting.

### Production status: NOT wired

The acceptance rule's own last line: *"An accepted variant earns a hyperparameter retune BEFORE
production wiring."* So `model.seams.dynamics.enabled` stays `false`. The retune is the next piece
of work, and it is a joint one — the production half-life was selected against a model with no
states, and this arm has just demonstrated that the presence of states changes which half-life is
right by a factor of three and a half.

### Three changes to the standing instrument, all additive

* **`slice_staleness`** in `eval/slices.py` — the regime partition above, defined causally from the
  calendar and from how many matches each side has played. Every future arm gets it.
* **`eval/cache.py`** — a content-addressed store for a completed walk, keyed on the arm, every
  split boundary, the identity of every match in the pool, and the **effective** configuration. A
  mismatched entry is not stale, it is wrong, and it is ignored rather than repaired. It lets the
  walk and the statistics run as separate processes, and it makes a sub-analysis thought of the
  next day cost seconds instead of minutes. The fingerprint covers configuration, not source, so
  the standing discipline is: **delete the cache when model or eval code changes.**
* **`tests/conftest.py`** — pins the BLAS thread count. See below; this is the one that mattered.

Neither the slice nor the cache changes a verdict. What was *not* done to make the runs fit:
`n_boot` stays at 10,000 and `paired_delta` stays byte-identical to the WC2026 port. Halving the
bootstrap would have made everything fit and would have quietly made this arm's interval
incomparable to every other arm's — buying a green result by degrading the instrument that decides
it.

### The memory failures had nothing to do with the model, and my first two diagnoses were wrong

Four runs died with `MemoryError` inside the paired bootstrap, which needs two contiguous ~300 MB
arrays. Three explanations were tried in order, and only the last one was right:

1. *"The corpus is 193 columns wide and the splitter copies it per barrier."* True, and worth
   fixing — but trimming a frame **after** loading it reclaims almost nothing, because pandas has
   already materialised every block. The projection has to happen in the read. Real, not the cause.
2. *"The process grows during the walk, so give the statistics a clean heap."* Measurably false.
   Instrumenting commit at each stage showed the process was already ~1.1 GB heavy **at import**,
   before a single fit had run. The walk itself was nearly free.
3. **OpenBLAS.** It allocates per-thread scratch buffers when it initialises, sized for the machine
   rather than for the work. On this 16-core host, importing numpy/pandas/scipy/plmodel costs
   **1,106 MB of commit**; with the thread count pinned to 1 it costs **84 MB**. A gigabyte of
   scratch space for matrix operations this project never performs — the largest array the model
   ever touches is the ~50x50 of a league's attack and defence parameters, far below the size where
   threading pays, and the walk is a long sequence of tiny problems rather than a few large ones.

Pinning is therefore not a workaround, it is the right configuration for this workload, and it
removes a source of run-to-run variation in floating-point summation order as a side effect — worth
having in a project that asserts byte-identical output in six places. Set as environment variables
in `tests/conftest.py` rather than through `threadpoolctl`, because the allocation happens at import
time: by the time Python can call a library function the memory is already committed.

The whole suite, integration included, is green with the pin in place, and every Arm 3 number above
was computed **without** it — so the byte-identity and determinism tests are also confirming the pin
changed no arithmetic.

**The lesson worth keeping:** two plausible diagnoses cost an hour, and both were plausible enough
to act on without measuring. The third took one instrumented run to find. Measure the resource
before optimising the code that appears to consume it.

---

## 2026-08-19 — RETUNE, Arm 3: a more thorough search won the tuning window and lost the test span

The acceptance rule's last line: *"An accepted variant earns a hyperparameter retune BEFORE
production wiring."* Two reasons it was not a formality here — the first values came from **one**
shallow coordinate pass, and the half-life was never re-opened after `K` and `B` moved underneath
it.

So: coordinate cycles run to convergence on `backtest.tuning_span` and nowhere else, every axis
reported for grid-edge status.

### What moved

| | in force | retuned |
|---|---|---|
| `score_loading` K | 0.03 | **0.025** |
| `persistence` B | 0.99 | **0.995** |
| `scaling_exponent` e | 1.0 | **1.5** |
| half-life | 2555 | **7300** |
| tuning-window RPS | 0.19806 | **0.19780** |

Converged in two cycles. All four axes interior at the end.

**The exponent needed the grid widened, and the widening paid.** The first grid was `{0, 0.5, 1}` —
the range the Creal–Koopman–Lucas family is conventionally *written* in — and 1.0 won at its edge.
Extended, **1.5 wins outright (0.19780) and 2.0 is worse (0.19791)**, so it is a genuine interior
optimum the conventional grid could not see. The grid had encoded a notational convention as if it
were a constraint on the model. This project's edge rule has now caught the same class of error
twice in one arm.

A unit test had encoded the same convention (`assert exponent in (0, 0.5, 1)`) and failed the
moment the grid widened. It has been replaced with the real requirement — non-negative, since a
negative exponent would make a surprise in a high-scoring match count for *more*, inverting the
scaling the family exists to apply.

### And then the retuned configuration scored WORSE on the test span

```
configuration                          test-span delta vs baseline        DM p
first values  (K.03 B.99 e1.0 2555d)   -0.0019 [-0.0032, -0.0005] P=0.995  0.011
retuned       (K.025 B.995 e1.5 7300d) -0.0013 [-0.0026, -0.0000] P=0.976  0.065
```

The retune improved the tuning window by **−0.00027** and degraded the test span by **+0.0006**.

That is not a contradiction, it is what a flat plateau does. The half-life curve reads 0.19781 at
2555, 0.19780 at 5475, 0.19780 at 7300 — a **three-way tie inside 0.00001 RPS**. A more thorough
search over a surface that flat is not extracting more signal, it is being given more opportunity
to fit the tuning window's own noise, and the half-life it picks then has to survive on a different
decade where the same axis is expensive. The decomposition already showed why the axis is
dangerous: a static model at 2555 days is +0.0037 worse on the test decade than at 730, and the
penalty grows with the memory.

**The retuned values ship anyway, and that is the point.** Both configurations were selected on the
tuning window and both are protocol-legal. Choosing between them on test-span evidence would be
selecting a hyperparameter against the acceptance instrument, which is the one thing this project
forbids outright — and it would be far more corrosive than the 0.0006 it would buy. The rule
decides, not the number it produces.

Recorded so the number is not quietly improved later: **the shipping configuration's gate-1 margin
is thin.** The 95% CI upper bound is −0.000008, P(better) = 0.976, DM p = 0.065. It passes, and it
passes by less than the configuration it replaced.

### What survives both configurations

The things that do not depend on which of the two ships are the things worth trusting:

* **both pass both gates** — acceptance is robust to the choice;
* **gate 2 improves either way** — the market gap goes +0.0082 → +0.0061 or +0.0068;
* **the regime pattern replicates a third time** — `settled` −0.0020 (P=0.994), `early_season`
  +0.0001, `post_january_window` +0.0014. Three independent runs across two decades now put the
  entire gain outside the regimes where the literature predicts it;
* **2022-23 still carries about half the effect** (−0.0085 of a −0.0013 pooled mean);
* **the states are still worth several times the headline** against a static model fitted at the
  same half-life: −0.0049 on the tuning window at 7300 days.

### The generalisable lesson

More hyperparameter search is not free, and on a flat surface it is worse than free. The first,
cruder search happened to land on a better point for the era being forecast; the thorough one
climbed 0.00027 of tuning-window noise and gave back twice that on the test decade. **The defence
is not to search less — it is to read a plateau as a plateau.** The half-life is documented in
`config.yaml` as "long, and barely identified above 2555", not as 7300, for exactly this reason,
in the same spirit as the production half-life's "somewhere in 240-1095".

### Production wiring is now permitted, and has not been done

`model.seams.dynamics.enabled` remains `false`. The rule's precondition is satisfied — the retune
has happened — so wiring is now a decision rather than a blocker. It is left open deliberately
because it is not a small change: promoting `dc-gas` to production changes the baseline every
remaining arm is measured against, and the `seams_are_inert()` contract plus the seam-inertness
tests are written around a production model with every seam off. That restructuring should be a
deliberate step, not a side effect of a retune.

---

## 2026-08-19 — PRE-REGISTRATION, Arm 8: the joint multi-division fit

*Written before any comparison was run on either evaluation span. Everything below is descriptive
statistics on the corpus, used to define the arm; no arm result existed.*

### Hypothesis

Fitting the top two divisions jointly and forecasting only the top one lowers pooled RPS against
the production model, because a promoted club stops being pinned at the league average and starts
carrying the forty-six matches it has just played.

### This is a correctness fix, not a feature, and the error it fixes is measurable

The build brief calls Arm 8 "the correctness fix for ~15% of fixtures". Three measurements say the
share is larger and the error is worse than that framing suggests.

**Promoted clubs are 28% of the fixture list**, not 15% — three arrive each season and play 38
matches each, so about 108 of 380.

**The production model has almost nothing to say about them.** At the production half-life a
promoted club carries a median of **26.7** effective (decay-weighted) matches against an
established club's **102.7**. Twelve of the thirty promoted clubs since 2016-17 fall below the
cold-start threshold entirely and are pinned at exactly the league average. At the 2024-25 opening
barrier the production fit pins Ipswich; the joint fit pins no top-flight club at all.

**And the league average is not a neutral prior for a promoted club, it is a badly wrong one.**
Over the test decade a promoted club's first season returns:

| | promoted club, first season | all E0 clubs |
|---|---|---|
| points | **34.4** | 52.6 |
| goals for per match | **0.996** | 1.348 |
| goals against per match | **1.763** | 1.348 |
| relegated that season | **16 of 30** | — |

That is **18.2 points below** the average strength the model assigns them, or about **−0.30 in log
attack and +0.27 in log defence**. The production model is not merely uninformed about promoted
clubs, it systematically overrates them, and it does so on more than a quarter of every season it
forecasts.

Adding E1 takes a promoted club's effective history from 26.7 to **111.1** — from a quarter of an
established club's to slightly above it.

### Why a pooled fit needs no division term, and the one assumption that was checked

There is no division dummy. A club's attack and defence mean the same thing wherever it plays, and
the opponent's parameters carry the rest, so E1's lower scoring rate (2.573 goals per match against
E0's 2.799) falls out of its clubs having weaker attack and weaker defence. Promotion and
relegation link the two scales; thirty-three seasons supply plenty of clubs that have played in
both.

The one thing a pooled fit is *forced* to share is home advantage, so that was measured rather than
assumed:

| division | home:away goal ratio | log home advantage |
|---|---|---|
| E0 | 1.248 | +0.2216 |
| **E1** | **1.248** | **+0.2219** |
| E2 | 1.212 | +0.1925 |

E0 and E1 agree to four decimal places. **E2 does not**, which is exactly why it is a separate arm
rather than a free extension — and it gives that second arm a real prediction to fail.

### Arm definitions — two arms, FDR-controlled

Baseline is `dixon-coles`, the production model, unchanged.

* **`dc-tiers`** — joint fit on E0+E1. The primary.
* **`dc-tiers3`** — joint fit on E0+E1+E2. Secondary, and expected to be *worse* than `dc-tiers`:
  it adds clubs whose home advantage does not match, and most of them will never reach the top
  flight, so it buys parameter count without buying relevance.

Two arms is a family, so Benjamini–Hochberg applies across it.

**The half-life stays at the production value.** Unlike the Elo-scalar and score-driven arms, extra
divisions are not a substitute for time decay — they add clubs, not recency — so there is no
fairness argument for a separate memory, and giving one anyway would make this a two-axis change
of exactly the kind Arm 3 had to decompose after the fact. If the arm is accepted, the acceptance
rule's mandated retune is where the half-life gets to move.

### Pre-registered bar

The standing rule: paired-bootstrap RPS delta favourable (95% CI excludes 0 **or** P(better) ≥ 0.95)
**and** no degradation against the Shin de-vigged market on the odds-covered subset. DM as
corroboration, BH-FDR across the two arms. Test span is the gate; the sensitivity span is reported
beside it.

### The sub-analysis, and this time it is a real falsifier

Arm 3 taught this the hard way: its regime prediction was wrong because I had not thought through
what the tuned parameters implied. Here the mechanism names the affected matches directly, so the
sub-analysis is a genuine test rather than a hope.

**The gain must concentrate in `slice_promoted == involves_promoted`.** That is where the fixed
parameter is. If `dc-tiers` improves `established_only` by as much as it improves
`involves_promoted`, then whatever it is doing is not the thing this arm claims to do, and the
result should not be believed regardless of the pooled number — the extra clubs would be changing
the fit's global scale rather than any promoted club's strength.

A weaker corollary worth recording: the joint fit should **lower** the forecast strength of
promoted clubs, so calibration on that slice should move from over-predicting their wins toward
neutral.

### Prediction, recorded to be scored later

**−0.0015 to −0.0040 on the test span, and I put 70% on it clearing gate 1.**

The arithmetic argues for more. Twelve of thirty promoted clubs are pinned at a prior that is wrong
by 0.30 log-goals, on 12% of the pool outright and 28% partially; a naive calculation puts the
available gain near −0.0036. I am shading down for the reason that has now been recorded four
times: **I over-predict effect sizes in this problem**, and the one time I shaded deliberately
(Arm 3) the shaded number was right.

Two specific reasons to shade beyond habit. Promoted fixtures are already the *easier* half of the
pool — baseline RPS 0.18995 on `involves_promoted` against 0.20464 on `established_only` — because
they are often lopsided, and a match the model already gets roughly right leaves less to win. And
the eighteen promoted clubs that are *not* pinned already carry some top-flight history, so the
fix only bites fully on the twelve.

**Also predicted:** `dc-tiers3` lands worse than `dc-tiers` and does not clear gate 1, on the E2
home-advantage mismatch above. If `dc-tiers3` instead beats `dc-tiers`, my account of why pooling
works is wrong — it would mean the gain comes from sheer sample size rather than from relevance,
and that would be worth more than either arm passing.

---

## 2026-08-19 — RESULT, Arm 8: REJECT — the correctness fix makes the model less correct, for a reason worth having

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                   RPS  log loss   skill  vs market   vs baseline
dixon-coles        0.2005    0.9718   16.1%    +0.0082   (baseline)
dc-tiers           0.2012    0.9739   15.8%    +0.0097   +0.0007 [-0.0003, +0.0017] P=0.091
dc-tiers3          0.2012    0.9737   15.9%    +0.0096   +0.0007 [-0.0004, +0.0018] P=0.110
```

Both arms fail **both** gates: worse than baseline, and the market gap degrades from +0.0082 to
+0.0097. Benjamini–Hochberg rejects 0 of 2. DM agrees (p = 0.21).

**The prediction was wrong in direction, not merely in size.** I predicted −0.0015 to −0.0040 with
70% on acceptance, off the back of the strongest arithmetic any arm in this project has had: a
measured 18.2-point gap, 12 of 30 clubs pinned at a prior wrong by 0.30 log-goals, 28% of fixtures
touched. Every one of those numbers was correct. The conclusion drawn from them was not.

### The pre-registered falsifier fired, and it fired backwards

The pre-registration said the gain **must** concentrate in `involves_promoted`, and that if it did
not, "whatever it is doing is not the thing this arm claims to do".

```
slice                  n     baseline     arm     delta                       P
established_only    2720      0.20464  0.20384  -0.00080 [-0.00141, -0.00018]  0.995
involves_promoted   1080      0.18995  0.19445  +0.00450 [+0.00118, +0.00780]  0.004
```

It does not merely fail to concentrate there. **The joint fit significantly damages exactly the
fixtures it was built to fix, and significantly helps the ones it was not.** On established
fixtures alone it would clear gate 1.

### Why: the bridge between the divisions is selection-biased

A pooled fit has no division term. It learns how the two divisions compare from clubs that have
played in both — and those are overwhelmingly **recently relegated clubs, which are the strongest
clubs in the Championship**, because parachute payments make them so:

| era | relegated clubs' ppg in E1 | other E1 clubs | edge |
|---|---|---|---|
| 1994-95..2005-06 | 1.525 | 1.335 | +0.189 |
| 2006-07..2015-16 | 1.583 | 1.328 | +0.254 |
| 2016-17..2025-26 | 1.628 | 1.332 | **+0.296** |

The bridge is made of the wrong clubs, and it has been getting wronger for thirty years. The fit
therefore reads the E0–E1 gap as **smaller than it is**, and every promoted club inherits that
compression.

Measured directly, on what each model actually says a promoted club is worth relative to the clubs
it is about to face:

| decade | truth (attack) | baseline overrates by | joint overrates by |
|---|---|---|---|
| 2006-07..2015-16 | −0.219 | +0.066 | **+0.064** |
| 2016-17..2025-26 | −0.352 | +0.122 | **+0.219** |

Both models overrate promoted clubs. In the modern decade the joint fit overrates them **nearly
twice as badly** — it takes a club that is genuinely 0.352 below the clubs it will face and calls
it 0.196 below. The baseline's crude "pin it at the league average" is *closer to the truth* than
the joint fit's carefully-derived Championship rating.

Note also the second row of that table: promoted clubs have got relatively weaker (−0.219 →
−0.352). The real gap widened while the estimated gap narrowed.

### The mechanism was predicted and then confirmed out of sample

Before scoring the earlier decade, the bias table above implies a specific claim: on 2006-16 the
joint fit's bias (+0.064) matches the baseline's (+0.066), so the promoted-slice damage should
vanish. It does, and the sign flips:

```
                       test span 2016-26          sensitivity span 2006-16
involves_promoted   +0.00450 (P=0.004, hurts)   -0.00102 (P=0.751, helps)
established_only    -0.00080 (P=0.995, helps)   +0.00013 (neutral)
pooled              +0.0007  (P=0.091)          -0.0002  (P=0.662)
```

Three independent measurements agree: the parameter bias, the growth of the bridge's selection
edge, and the RPS slice flipping sign between decades. That is as close to a demonstrated causal
account as this project has produced.

### Why `dc-tiers3` is not worse, and why that matters

I predicted E0+E1+E2 would land clearly worse than E0+E1, on the E2 home-advantage mismatch
(+0.1925 against E0's +0.2216). It lands **identically** (+0.0007 both). Wrong, and wrong in a way
that supports the diagnosis rather than undermining it: if the problem were sample composition or
parameter count, a third division would have made it worse. A third division changes nothing
because it does not touch the biased E0↔E1 bridge, which is where the damage is.

### What this leaves behind, which is more than a null

**The joint fit's established-club improvement is real and significant** (−0.0008, P=0.995, on 72%
of the pool). Pooling genuinely sharpens the parameters of clubs that move between divisions and
the scale they are measured on. The arm fails because that gain is swamped by a promoted-club
penalty three times its size.

That is a specific, testable lead rather than a consolation: **a joint fit plus an explicit
promotion discount**. The size is measured — about **0.16 in log attack and 0.06 in log defence**
for the modern era, and it is era-varying, so it would have to be fitted rather than fixed. That is
the same shape as the hierarchical-shrinkage lead recorded after Arm 1, arrived at from the
opposite direction: Arm 1 wanted per-team strengths shrunk toward a prior, and this arm has now
measured what the prior for an arriving club should be and by how much the naive estimate misses.

**And a warning that generalises past this project:** "give the model more data" is not
automatically a correctness fix. The extra data arrives through a linking assumption, and if the
link is estimated from a selected sample — here, the only clubs that appear in both divisions are
the ones relegated with parachute money — then more data imports the selection bias along with the
information. The production model's ignorance was crude but unbiased in a way the joint fit's
knowledge is not.

### Scoring the prediction

Direction wrong, and the falsifier I wrote fired in the opposite direction from either outcome I
had imagined. Five arms now: **four magnitude misses, two direction misses**, and the one
deliberate correction (Arm 3, shading the literature down) was right.

The specific error is worth naming, because it is not "I over-predicted" this time. I reasoned from
a correct measurement of the *disease* — promoted clubs are badly mispriced — straight to the
conclusion that a treatment aimed at it would work, without asking whether the treatment's own
machinery was unbiased. The arithmetic in the pre-registration bounded how much was *available* to
win. It said nothing about whether this arm could collect it, and I presented it as though it did.

### Production status

Unchanged. `model.seams.tiers` stays `[E0]`. The lower divisions remain ingested and are now
reachable by any arm through `ArmContext.tiers`, which is barrier-truncated by the splitter's own
guard, so the next attempt at this — with a promotion discount — costs a fraction of what this one
did.

---

## 2026-08-19 — CORRECTION: the low-score dependence sign recorded earlier was read off the wrong quantity

The Phase 6 entry above states, on the strength of a decisively negative fitted rho, that "the
Premier League behaves like Ligue 1" and that "Arm 9's premise survives". **The parameter was
measured correctly and the inference from it was wrong**, and it was wrong because rho's sign and
the sign of the dependence are opposites in the Dixon-Coles parameterisation.

Read the correction off its own definition:

```
tau(0,0) = 1 - lam*mu*rho     tau(0,1) = 1 + lam*rho
tau(1,0) = 1 + mu*rho         tau(1,1) = 1 - rho
```

A **negative** rho therefore *lifts* 0-0 and 1-1 and *suppresses* 0-1 and 1-0. Lifting the diagonal
is exactly what **positive** association between the two goal counts looks like. Dixon & Coles'
own 1997 estimate was negative for English football and meant the same thing: an excess of low
draws.

Measured directly, convention-free — observed scorelines against what independent Poisson at the
same fitted rates predicts, so nothing depends on anyone's sign convention:

| window | 0-0 | 0-1 | 1-0 | 1-1 | all draws | residual corr |
|---|---|---|---|---|---|---|
| 1996-97..2005-06 | **1.158** | 0.931 | 1.020 | 1.022 | **1.091** | +0.066 |
| 2006-07..2015-16 | **1.148** | 0.898 | 0.989 | 0.981 | **1.096** | +0.048 |
| 2016-17..2025-26 | 0.978 | 0.872 | 0.962 | 1.018 | 1.016 | **-0.041** |
| whole corpus | **1.123** | 0.898 | 0.997 | 1.004 | **1.064** | +0.010 |

The corpus shows *more* low draws than independence, not fewer. **The dependence is positive**, and
the Premier League behaves like the four leagues in the five-league study rather than like Ligue 1.
The research report's §A was right and the ledger entry disputing it was wrong.

Two things follow. The finding that "rho is negative in 92% of 1,153 fits" stands exactly as
recorded — it is a fact about a parameter. Every sentence interpreting it as *negative dependence*
is struck. And the free gate the plan wanted is still open, but for a different reason than the one
recorded: a Frank copula **fits its dependence parameter with a sign**, so it is the right tool
under either answer. What the gate really established is that there is dependence to model at all.

The final row is its own warning: **in the test decade the sign flips**. The dependence this arm
exists to capture is not stable across eras, which is a fact worth having before the arm runs
rather than after.

---

## 2026-08-19 — CORRECTION: the production model under-predicts goals by 2.4%

Found while measuring the count distribution for Arm 9, and unrelated to it. Over the test decade's
3,800 walk-forward forecasts the production model's expected goals average **1.3845** per side
against **1.4175** actually scored.

It is not a normalisation error. The tau correction is *exactly* mass-preserving over the full
support — its four cell adjustments cancel to zero identically, which is now asserted by a test —
so the production likelihood is right not to carry a normalising constant.

The bias matters here because it is large enough to masquerade as something else. A raw dispersion
statistic on those forecasts reads 1.029, which looks like over-dispersed counts and would have
been read as a premise for the Weibull half of this arm. Rescale the rates to match the observed
mean and the dispersion falls to **1.005**. Two thirds of the apparent signal was the level bias.

Recorded as an open lead, not chased here: candidates are the decay-weighted fit lagging a rising
scoring rate, and the cold-start teams that are dropped from the fit but predicted at the league
average.

---

## 2026-08-19 — PRE-REGISTRATION, Arm 9: Weibull counts and a Frank copula

*Written before any comparison was run on either evaluation span. Everything below is descriptive
statistics and in-sample likelihood on the tuning and sensitivity windows; no arm result existed.*

### Hypothesis

Replacing the production scoreline family — two Poisson counts joined by the Dixon-Coles tau
correction — with Boshnakov, Kharrat & McHale's (2017) Weibull counts joined by a Frank copula
lowers pooled RPS.

### This is two changes, and it is being run as four cells rather than one arm

The published model moves two independent things at once:

| | production | replacement |
|---|---|---|
| marginal count law | Poisson, variance = mean | Weibull count, free shape `c` |
| dependence device | tau, four low-scoring cells | Frank copula, whole table |

The score-driven arm was accepted and only *then* decomposed, at the cost of a second full walk and
a wrong regime prediction that a decomposition would have caught in advance. So the square is run
as a square:

* **`dc-copula`** — Poisson margins, Frank copula. The dependence device alone.
* **`dc-weibull`** — Weibull margins, tau correction. The marginal law alone.
* **`dc-weibull-copula`** — both. The published specification.

Three arms is a family, so Benjamini–Hochberg applies across it. The baseline is the production
model, unchanged, and it is the fourth cell of the same square.

**The half-life stays at the production value**, unlike the Elo and score-driven arms. Those two
replace the mechanism that tracks change *over time*, so handing them the production memory would
have been a handicap and the fairness argument was real. A count law and a dependence device say
nothing about time — they reshape a single match's scoreline distribution — so there is no such
argument here, and granting a second axis anyway is exactly the mistake this decomposition exists
to avoid.

### What is already known about both parameters, and it is not encouraging

**The marginal is Poisson.** Conditional on the production model's own forecast rates over the test
decade, and after removing the 2.4% level bias recorded above:

```
goals    observed   expected   obs/exp      z
    0        2026     2056.7     0.985   -0.82
    1        2480     2490.7     0.996   -0.26
    2        1730     1679.8     1.030   +1.40
    3         851      839.0     1.014   +0.45
    4         348      347.6     1.001   +0.02
    5         123      126.6     0.972   -0.32
    6          29       41.9     0.693   -2.01
   7+          13       17.8     0.729   -1.15
                       sum of squared z over 8 cells = 8.4
```

Eight cells with the level consumed leaves about seven degrees of freedom, whose expected value is
seven. **8.4 is dead centre.** The variance-to-mean ratio at the matched level is 0.984. There is
no over- or under-dispersion here for a shape parameter to absorb, and the single cell past |z| = 2
is the one holding 29 events.

**The dependence is real but small, and it changes sign.** Fitting all four families in-sample at
the last barrier of each non-test window, at the production half-life:

| window | shape ĉ | ĉ gain | κ̂ | κ gain |
|---|---|---|---|---|
| tuning, at 2006-06-01, 5,104 matches | 1.0299 | +0.40 | **+0.548** | **+3.42** |
| sensitivity, at 2016-06-01, 8,904 matches | 1.0187 | +0.17 | **+0.407** | **+1.86** |

(Gains are weighted log-likelihood against `poisson+tau`, one extra parameter each.)

The shape earns 0.40 and 0.17 for its parameter — less than the one nat a coin-flip parameter earns
on average, so it is not paying for itself even before it has to generalise. The copula earns 3.42
and 1.86, which *is* a real in-sample edge over tau. But at a barrier inside the test decade the
same fit returns **κ̂ = −0.18**: the sign has flipped, matching the table in the correction above.

### Why an in-sample likelihood edge need not survive the metric

The copula's gain is on the **scoreline** likelihood, and RPS scores the three-class collapse. Mass
the copula moves between 3-1 and 4-1 is invisible; only mass crossing the win/draw/loss boundaries
counts. A Frank copula's lever on that boundary is the diagonal, so this arm is, in RPS terms,
almost entirely a bet on draw probabilities — and the standing expectation recorded at the start of
this project is that **draw resolution does not move**, because nothing in the literature moves it.

Scaled: 3.42 nats over ~5,100 effective matches is 0.0007 per match, and that is the *scoreline*
gain before the collapse throws most of it away.

### Pre-registered bar

The standing rule: paired-bootstrap RPS delta favourable (95% CI excludes 0 **or** P(better) ≥ 0.95)
**and** no degradation against the Shin de-vigged market on the odds-covered subset. DM as
corroboration, BH-FDR across the three arms. Test span is the gate; the sensitivity span is
reported beside it.

### The sub-analysis, and it is a real falsifier again

**Any RPS gain from `dc-copula` must appear in the draw class.** The copula cannot move a
three-class forecast except through the diagonal — that is not a hope about where the effect will
land, it is the arithmetic of what the device does. So if `dc-copula` improves pooled RPS while
draw calibration is unchanged, the improvement is not coming from the mechanism this arm claims,
and it should not be believed whatever the pooled number says.

The corresponding check for `dc-weibull` is on the fitted parameter rather than a slice: the shape
must move away from 1 by more than its own noise, or the arm is a null by construction.

### Predictions, recorded to be scored later

**All three arms land within ±0.0005 of the baseline and none clears gate 1.** Point estimates:
`dc-copula` −0.0002, `dc-weibull` 0.0000, `dc-weibull-copula` −0.0002. I put **20%** on `dc-copula`
clearing gate 1, **10%** on `dc-weibull`, **20%** on `dc-weibull-copula`.

Two sharper predictions, because an RPS null is a cheap thing to predict and a parameter is not:

* **ĉ lands in [1.00, 1.06] on the test span.** The count distribution above says 1.00 and both
  non-test windows say 1.02–1.03. If ĉ comes back outside that band my reading of the marginal is
  wrong, and that matters more than the arm.
* **κ̂ is negative on the test span**, having been +0.55 and +0.41 on the two earlier windows. This
  is the era flip, and a walk-forward fit re-estimates κ at every barrier, so the arm is not stuck
  with the old sign — which is precisely why the flip is a prediction rather than a death sentence.

**Where I expect to be wrong, if I am.** The one honest mechanism for the copula to beat tau is
that tau is a four-cell patch while Frank acts on the whole diagonal, and the test decade shows the
production model over-predicting draws (883 observed against 914 predicted, 0.966) and
under-predicting 2-2 specifically (obs/DC 1.142). A negative κ̂ pushes predicted draws down, which is
the right direction. That is a real route to a real gain and it is why `dc-copula` gets 20% rather
than the 5% the arithmetic alone would suggest.

**And the standing correction to my own record.** Five arms scored so far: four magnitude misses,
two direction misses. The one time I deliberately shaded a literature effect down (Arm 3) the shaded
number was right. Here the bias runs the other way — predicting a null is the safe call and I should
be suspicious of it for that reason — so the 20% figures are deliberately above what the log-
likelihood arithmetic on its own would justify.

---

## 2026-08-20 — RESULT, Arm 9: the rule says ACCEPT for one arm, and the rule is wrong

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                    RPS  log loss   skill  vs market   vs baseline
dixon-coles        0.20047    0.9718   16.1%   +0.00824   (baseline)
dc-copula          0.20035    0.9713   16.2%   +0.00820   -0.00011 [-0.00022, -0.00001] P=0.986
dc-weibull         0.20046    0.9718   16.1%   +0.00829   -0.00001 [-0.00008, +0.00006] P=0.604
dc-weibull-copula  0.20042    0.9714   16.2%   +0.00831   -0.00005 [-0.00017, +0.00007] P=0.810
```

**`dc-copula` passes both gates.** The 95% CI excludes zero, P(better) is 0.986, and the market gap
*improves* from +0.00824 to +0.00820. Under the rule written verbatim in `config.yaml` that is an
acceptance, and it is recorded as one rather than quietly reinterpreted. Gate 1 also survives every
one of twenty alternative bootstrap seeds, so it is not a resampling artefact.

**It should not be believed, and four independent checks say so.**

### 1. The family-wise correction does not reject

```
                 DM p    BH-adjusted
dc-copula       0.032          0.097
dc-weibull-copula 0.387        0.580
dc-weibull      0.783          0.783
```

Benjamini–Hochberg rejects **0 of 3** at α = 0.05. Three arms were pre-registered as a family
precisely so that the best of three could not be read as if it had been the only one.

### 2. The earlier decade shows exactly nothing

Sensitivity span, 2006-07..2015-16, 995 barriers, 3,800 matches:

```
dc-copula          0.19671   +0.00000 [-0.00015, +0.00016]  P=0.488
dc-weibull         0.19669   -0.00002 [-0.00009, +0.00005]  P=0.708
dc-weibull-copula  0.19670   -0.00001 [-0.00021, +0.00021]  P=0.522
```

Not "smaller". **Zero to five decimal places, with P(better) of 0.488 — a coin flip.**

### 3. Inside the test decade the effect is confined to one five-season window

```
2016-17..2020-21   n=1900   -0.000299 [-0.000469, -0.000139]  P=1.000
2021-22..2025-26   n=1900   +0.000070 [-0.000060, +0.000194]  P=0.142
```

The whole result lives in 2016-2021 and is absent, with the sign reversed, in the five seasons
since. Half the pooled gain comes from ten matches out of 3,800: dropping them takes −0.000115 to
−0.000060.

So of the twenty seasons this arm has been measured on, it helps in five and does nothing in
fifteen.

### 4. On its own natural metric the replacement family is *worse*

RPS scores three classes; this family models a 13x13 scoreline table. So the obvious question is
whether it improves the distribution it was actually built for and the metric simply cannot see it.
Scored out of sample on the log probability each arm gave the scoreline that happened (refit cadence
coarsened to 12 barriers — a diagnostic, not the gate, and identical for every arm):

```
arm                 scoreline log loss   vs baseline   share of resamples worse
dixon-coles                    2.94815    (baseline)
dc-weibull                     2.94842      +0.00027              68.7%
dc-copula                      2.94898      +0.00083              86.8%
dc-weibull-copula              2.94904      +0.00089              83.6%
```

**All three are worse, and the two copula arms are the worst.** Not significantly so — but the
direction is consistent, and it is the opposite of what an arm earning a real RPS improvement should
show. I expected the reverse before running it: that the family would improve the scoreline and the
three-class collapse would throw the gain away.

### What is actually happening, and it is not a mechanism

The pre-registered falsifier was the draw class, on the grounds that a copula cannot reach a
three-class forecast except through the diagonal. It fired, and then it explained the result:

```
                    P(draw)  observed  pred/obs        window
dixon-coles          0.2405    0.2324     1.035   test 2016-26
dc-copula            0.2324    0.2324     1.000   test 2016-26
dixon-coles          0.2512    0.2582     0.973   sens 2006-16
dc-copula            0.2494    0.2582     0.966   sens 2006-16
```

Replacing tau with a Frank copula **lowers predicted draws in both eras**, by 0.0081 in the test
decade and 0.0018 in the earlier one. In 2016-26 the baseline over-predicts draws by 3.5% and that
push lands it on 1.000 — perfect. In 2006-16 the baseline already *under*-predicts draws and the
same push makes it worse.

The copula is not adaptively correcting draw calibration. It has a fixed directional bias relative
to tau, and the test decade is the era where that bias happens to point the right way. That is a
coincidence of era, not a model improvement, and it is why the gain does not survive to the
scoreline metric or to any other window.

### The parameters are estimated well, which is what makes the null informative

```
                  shape c (mean)        kappa (mean)   share of fits with kappa < 0
test 2016-26              1.030              -0.061                          69%
sens 2006-16              1.039              +0.440                           0%
```

The dependence parameter is **strongly positive in 2006-16 and negative in 2016-26**, and the
transition is a smooth monotone drift: sampled across the test decade it runs +0.43 in 2016-17,
+0.21 in 2018-19, through zero around 2019-20, to −0.29 by 2025-26. Low-score dependence in the
Premier League has genuinely reversed sign over twenty years. That is a real finding about the
league and it is recorded as one.

It also sharpens the null. The earlier decade has κ averaging **+0.44 — larger in magnitude than
anything in the test decade** — and buys exactly zero RPS. If the copula's dependence were doing
forecasting work, the era with the strongest dependence would show the largest gain. It shows none.

### Scoring the predictions

The pre-registration said: all three arms within ±0.0005, none clears gate 1; point estimates
−0.0002 / 0.0000 / −0.0002; 20% / 10% / 20% on clearing gate 1; **ĉ in [1.00, 1.06]**; **κ̂ negative
on the test span**.

| prediction | outcome |
|---|---|
| all three within ±0.0005 | **right** (−0.00011, −0.00001, −0.00005) |
| none clears gate 1 | **wrong** — `dc-copula` did, an outcome I had put at 20% |
| magnitudes | −0.0002 vs −0.00011, 0.0000 vs −0.00001, −0.0002 vs −0.00005 |
| ĉ in [1.00, 1.06] | **right** — 1.030 on the test span, 1.039 on the sensitivity span |
| κ̂ negative on the test span | **right** — −0.061, negative in 69% of 1,153 fits |

**This is the first arm where the effect sizes were approximately right rather than over-predicted
by a factor of three to ten.** Six arms now: four magnitude misses, two direction misses, and this
one, where two fitted-parameter predictions both landed and the RPS magnitudes were inside a factor
of two on two of three arms. Predicting a *parameter* turns out to be a far more disciplined
exercise than predicting an RPS delta, and future pre-registrations should carry one wherever the
arm admits it.

The headline call was still wrong: I said none would clear gate 1 and one did.

### A process failure worth more than the arm

The first version of this result had all three arms rejecting, with `dc-copula` at −0.00003. That
number was wrong, and the way it was wrong is the lesson.

Chasing an outlier in the draw falsifier — a single fixture whose draw probability had moved 0.17
when nothing else moved more than 0.024 — turned up a cached forecast that the current code could
not reproduce. The fitted κ at that barrier was −0.249 and stable across its neighbours, six of the
seven matches that day matched κ = −0.249 to four decimals, and only the seventh behaved as if κ
were pinned at its −5.0 bound. No single κ explains all seven, so it was not the fit. Re-running the
walk from the current tree changed **3,756 of 3,800 rows** and moved the arm from −0.00003 to
−0.00011 — across the gate-1 threshold.

The cause: **walks were launched and then source was edited while they ran.** The cache fingerprint
covers configuration, not source, and `cache.py`'s own docstring says so in as many words —
"delete the cache directory whenever model or eval code changes". Every arm was re-walked from one
frozen tree before any number here was reported.

Two harness weaknesses this exposed, both recorded rather than fixed today:

* **A wrong cache key fails silently and expensively.** A resumable walk wrote its entry with
  `extra=""` where `run_arm` passes `"no-tiers"`. The reader simply missed and recomputed — fifty
  minutes of walk that looks exactly like a slow import. A miss on an arm the caller believes is
  cached deserves to be loud.
* **Piping a long run through `tail` hides every progress line until it exits.** That cost a
  process kill on a job that was working, and it produced a diagnosis — "stalled" — that was
  entirely an artefact of the pipe. Redirect and poll; never pipe a long run through a buffering
  filter.

### Production status

Unchanged. `model.seams.scoreline` stays `poisson` + `tau`.

The rule's verdict on `dc-copula` is ACCEPT and the rule also says an accepted variant earns a
hyperparameter retune before production wiring. **My recommendation is not to wire it**, and the
grounds are on the record above: zero effect on the earlier decade, zero effect on the last five
seasons, worse on the scoreline metric, no family-wise significance, and a mechanism that is a fixed
directional bias rather than an adaptive correction. Wiring it would also change the baseline every
remaining arm is measured against, in exchange for one ten-thousandth of an RPS point that fifteen
of twenty measured seasons say is not there.

That is a decision about the production model rather than about this experiment, so it is left
open rather than taken.

### What is left behind

The scoreline family is a seam now, with both axes independent, so any future count law or
dependence device costs a `CountSpec` rather than a rewrite. And the sign reversal in low-score
dependence is a standing fact about this corpus that any later work on draws will need: a device
calibrated on one decade of Premier League scorelines is being calibrated on a parameter that has
changed sign within the span of the data.

---

## 2026-08-20 — PRE-REGISTRATION, Arm 5: the Dixon-Coles ⊕ LightGBM hybrid, and its blend weight

*Written before any comparison was run on either evaluation span. Everything below is either
descriptive statistics or hyperparameter selection on the **tuning span** (1996-97..2005-06), the
third window neither evaluation span touches. No arm result existed.*

### Hypothesis

Feeding the Dixon-Coles fit's own ability parameters to a gradient-boosted per-team goals
regressor, and logarithmically pooling the two, lowers pooled RPS — the Groll, Ley, Schauberger &
Van Eetvelde (2019) hybrid, and the one change that ever passed the bar in the WC2026 project
(`ens-gbm`, −0.0021 [−0.0034, −0.0008], P=0.999, market gap +0.0075 → +0.0061).

### This arm is narrower than the plan's one-liner, and narrower than WC2026's

The plan lists Arm 5 as "blend weight re-fit … H: optimal ≠ 50/50", which presumes the blend
already exists. Here it does not: the `ensemble` seam has been declared and empty since the
skeleton. So the arm has to answer three questions, and it is run as three arms rather than one:

* **`gbm`** — the gradient-boosted parent alone. Run because *"the blend beat the baseline"* and
  *"the blend beat both its parents"* are different claims, and only the second is an ensemble
  result rather than a better single model wearing a blend's clothes.
* **`ens-gbm-half`** — the fixed 50/50 pool WC2026 shipped.
* **`ens-gbm`** — the pool with its weight fitted by predictive likelihood. The plan's actual arm.

Benjamini–Hochberg applies across the three. Baseline is `dixon-coles`, unchanged.

**The information set is held fixed and only the functional form varies.** Every one of the ten
features is derived from the Dixon-Coles fit at the same barrier or from the fixture's position in
the season: both sides' attack and defence, the model's own log rate for that side, each club's
decay-weighted history, each club's match index, and a home flag. Rest and congestion belong to
Arm 6 and are deliberately absent; availability belongs to Arm 7; rating trajectories are out of
scope for the project. **This therefore does not test the hybrid pattern as WC2026 ran it** — that
version fed its trees genuinely extra covariates. It tests something sharper and smaller: *does
Dixon-Coles' log-additive map from abilities to goal rates leave anything a tree can find?*

There is a specific reason to think it might. `log lam = c + h + Attack[home] − Defence[away]` makes
a strong attack meeting a weak defence exactly the sum of two effects. Two arms have independently
pointed at that additivity: Arm 1 wanted per-team strengths shrunk toward a prior, and Arm 8
measured a promoted club's rating as badly overstated against the clubs it actually faces. A tree
given attack and defence separately *and* their combination can express a shrinkage the sum cannot.

**Everything else is held at the production value** — the same decay half-life, the same cold-start
rule, and the same tau correction with the same fitted rho applied to the trees' rates. Arm 9
established the scoreline family as its own axis, so borrowing it keeps this arm to one axis. If the
arm is accepted, the acceptance rule's mandated retune is where the half-life gets to move.

### The tree settings were tuned here, and they are a finding in themselves

Coordinate descent cycled to convergence on the tuning span, scored on the gradient-boosted parent's
own walk-forward RPS. Two axes first won at a grid edge and the grid was extended downward until
they did not.

```
TUNED: n_estimators 200, learning_rate 0.05, num_leaves 5, min_data_in_leaf 20   RPS 0.20101
```

Every axis interior. **Five leaves is a tree model asking to do as little as possible**, and
capacity in either direction is punished hard: 31 leaves scores 0.20458, 800 rounds 0.20206, against
the optimum's 0.20101. Nothing was inherited from WC2026, whose settings were fitted to
international football on a corpus a fraction of this size.

### What the tuning span already says, and it is not encouraging

```
dixon-coles                     0.20048
gbm (at its own tuned optimum)  0.20101      +0.00053 worse
```

The tree parent is **worse than Dixon-Coles alone**, at settings chosen to flatter it. WC2026's
`gbm` alone was −0.0024 *better* than its baseline; the sign has flipped, which is now the third
WC2026 conclusion not to transfer to a league.

And the reason a blend cannot rescue it:

| quantity, tuning span | value |
|---|---|
| correlation of the two parents' goal rates | 0.9713 |
| correlation of their P(home) | 0.9821 |
| **correlation of their per-match RPS errors** | **0.9838** |

Ensemble gain comes from *decorrelated* errors. There are none here — the trees, fed Dixon-Coles'
own abilities and nothing else, reproduce Dixon-Coles. The pooled loss curve says the same thing:

```
weight on gbm   0.00     0.15     0.25     0.50     0.75     1.00
pooled RPS   0.20048  0.20047  0.20048  0.20056  0.20074  0.20101
```

The optimum is at **w = 0.15 and is worth 0.00001 RPS** — one hundred-thousandth. A 50/50 split
costs +0.00008 against the baseline.

### Pre-registered bar

The standing rule: paired-bootstrap RPS delta favourable (95% CI excludes 0 **or** P(better) ≥ 0.95)
**and** no degradation against the Shin de-vigged market on the odds-covered subset. DM as
corroboration, BH-FDR across the three arms. Test span is the gate; the sensitivity span is reported
beside it.

### The sub-analysis, and it is a real falsifier

**Any blend arm that improves RPS must do so with a per-match error correlation materially below
0.98.** That is not a hope about where the effect will land, it is what an ensemble *is*: pooling
two forecasts that make the same errors cannot help beyond rounding. If a blend arm improves while
its parents' errors remain at 0.98, the improvement is noise or a bug, and it should not be believed
whatever the pooled number says.

### Predictions, recorded to be scored later

| | prediction | P(clears gate 1) |
|---|---|---|
| `gbm` | **+0.0004 to +0.0010** (worse) | 2% |
| `ens-gbm-half` | **+0.0000 to +0.0004** (worse) | 5% |
| `ens-gbm` | **−0.0001 to +0.0001** (nothing) | 10% |

Parameter predictions, which Arm 9 established are the more disciplined kind:

* **The fitted weight averages between 0.05 and 0.30**, nowhere near the even split. So the plan's
  H₀ — that the optimum is 50/50 — is rejected, but in the direction of *the tree parent deserving
  far less*, which makes the correctly-weighted blend a null rather than a win.
* **The per-match error correlation on the test span exceeds 0.97.**

**Where I expect to be wrong, if I am.** The test decade contains the empty-stadium season and three
promoted clubs a year that the baseline pins at the league average. A tree fed `own_effective_n`
can treat a club with almost no history differently without anyone hard-coding what promotion means,
and that is the one place the additive form is measurably wrong (Arm 8 put it at 0.35 log-goals).
If any arm here surprises me, it will be through the promoted slice — so that slice is reported.

**On my own record.** Six arms scored: four magnitude misses, two direction misses. Arm 9 was the
first where the magnitudes were about right and both parameter predictions landed, and it taught
that predicting a parameter is more disciplined than predicting a delta. The bands above are
deliberately tighter than habit because the tuning span has already measured almost all of this;
if the test span disagrees materially with 0.9838 error correlation and a 0.15 optimal weight, the
interesting finding will be *why the two windows disagree*, not the arm.

---

## 2026-08-20 — RESULT, Arm 5: REJECT — and the weight fitter answers before RPS does

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                    RPS  log loss   skill  vs market   vs baseline
dixon-coles        0.20047    0.9718   16.1%   +0.00824   (baseline)
gbm                0.20102    0.9739   15.9%   +0.00862   +0.00055 [-0.00002, +0.00113] P=0.028
ens-gbm            0.20059    0.9722   16.1%   +0.00824   +0.00012 [-0.00000, +0.00027] P=0.026
ens-gbm-half       0.20059    0.9723   16.1%   +0.00830   +0.00012 [-0.00016, +0.00041] P=0.197
```

**Sensitivity span, 2006-07..2015-16, 995 barriers, 3,800 matches:**

```
gbm                0.19739   +0.00068 [+0.00006, +0.00129]  P=0.017
ens-gbm            0.19672   +0.00001 [-0.00000, +0.00002]  P=0.059
ens-gbm-half       0.19688   +0.00017 [-0.00014, +0.00048]  P=0.135
```

All three reject on both gates, on both decades. Benjamini–Hochberg rejects **0 of 3** on each.
Every P(better) is a *P(worse)* here — the signs are all positive.

**This is the third WC2026 conclusion not to transfer**, and the most surprising one: `ens-gbm` was
the only change that ever passed the bar in a whole year of that project (−0.0021, P=0.999), and the
retrospective's advice was "expect it to work again".

### The weight fitter reached the verdict long before RPS did

The plan framed Arm 5 as "is the optimal blend weight 50/50?". The answer is not just *no* — the
fitted weight goes to **exactly zero and stays there**:

```
              mean    max   share pinned at zero   last non-zero barrier
test span   0.0238  1.0000               91.3%      269 of 1,153
sens span   0.0045  0.1300               92.1%      —
```

On the test span the weight is non-zero at only 100 barriers, **all of them between barrier 107 and
269** — the first season and a half after the 380-match minimum history is met. From barrier 270
onward it is zero for **884 consecutive barriers**. The instrument is not ambivalent; it has
decided.

And the decomposition is exact:

```
matches at a zero-weight barrier          3,429 of 3,800  (90.2%)
  ens-gbm vs baseline there                max difference 3.3e-16
  delta on those matches                   +0.000000
delta on the 371 live-weight matches       +0.001219
live-weight share of the pooled penalty    100.0%
```

**The entire +0.00012 penalty comes from 9.8% of matches**, and within those, from barriers 107-175
where the fitter — working off roughly 400 resolved forecasts — put the weight at **1.0**, handing
the whole forecast to the worse parent. That is the boundary-solution hazard `pooling.py`'s own
docstring warns about, met in the wild. On the sensitivity span the weight never exceeds 0.13 and
the arm costs +0.00001 accordingly.

So the honest reading of `ens-gbm` is: **a correctly-weighted blend of these two parents is the
baseline**, and the only measurable difference is the cost of the weight estimator's early-sample
instability.

### Why: the parents make the same errors

The pre-registered falsifier was the error correlation, on the grounds that pooling two forecasts
that err identically cannot help beyond rounding.

```
correlation of per-match RPS errors, dixon-coles vs gbm
  tuning span   0.9838
  test span     0.9905
  sensitivity   0.9893
```

A tree fed Dixon-Coles' own abilities and nothing else reproduces Dixon-Coles. There is no
decorrelated error for a pool to exploit, and the fitted weight is simply reporting that.

The tuned hyperparameters said the same thing before any arm ran, and they said it more plainly
than a correlation does: coordinate descent converged on **five leaves** — capacity in either
direction is punished hard, 31 leaves scoring 0.20458 against the optimum's 0.20101. A tree model
whose best configuration is the one that does as little as possible has nothing to find.

### What this does and does not license

It licenses one conclusion: **Dixon-Coles' log-additive map from abilities to goal rates is not
leaving anything on the table that a tree can find *from those abilities alone*.** The shrinkage
that Arms 1 and 8 both pointed at is either not there, or not reachable from these features.

It does **not** license "the hybrid pattern does not work on league football". The information set
was deliberately held fixed — no rest, no congestion, no availability, no rating trajectories —
because those axes belong to later arms and mixing them in would have confounded two questions.
WC2026's hybrid fed its trees genuinely extra covariates. **What this arm rules out is the
functional form; it says nothing about the features.** If Arm 6 or Arm 7 finds a covariate that
carries real information, the hybrid becomes worth retrying *with that covariate*, and the
machinery now exists to do it for the cost of a feature name.

That distinction is the whole reason the arm was scoped this narrowly, and it is the reason this
null is informative rather than merely disappointing.

### Scoring the predictions

| prediction | outcome |
|---|---|
| `gbm` +0.0004 to +0.0010 | **right** — +0.00055 test, +0.00068 sensitivity |
| `ens-gbm-half` +0.0000 to +0.0004 | **right** — +0.00012 test, +0.00017 sensitivity |
| `ens-gbm` −0.0001 to +0.0001 | **just outside** — +0.00012 test, +0.00001 sensitivity |
| error correlation > 0.97 | **right** — 0.9905 and 0.9893 |
| fitted weight mean in [0.05, 0.30] | **wrong** — 0.0238 and 0.0045, below the band |
| none clears gate 1 (2% / 5% / 10%) | **right** |

**Four of six, with the two RPS-magnitude bands both landing** — the first time in this project that
a predicted effect size has fallen inside its stated interval rather than being over-predicted by a
factor of three to ten. Seven arms now: four magnitude misses, two direction misses, and two
consecutive arms where the calibration held.

The one miss is instructive. I predicted the weight would be *small*; it is smaller than small — it
is zero, and I had no band that could express "the estimator will decide this parent is worthless".
Predicting a parameter's *magnitude* is easier than predicting that it collapses to a boundary.

### Two things recorded for later

**`min_pool_history: 380` is too small for this estimator.** One season of resolved forecasts left
the weight free to reach 1.0 and stay there for 68 barriers. The same fitter was used by Arm 4,
where it reported a stable mean weight of 0.457 — worth knowing that its early behaviour on a
thousand-match history is not to be trusted, whichever arm is using it. A `weight_profile` trace at
the first few live barriers would have shown a nearly flat loss curve, which is exactly the
diagnostic that module was built to provide and that this arm did not consult until afterwards.

**The tree model is ~4x the cost of the production fit** (0.65s against 0.16s per barrier at the
tuned settings) and requires an optional dependency the production path never imports. Nothing here
argues for paying that.

### Production status

Unchanged. `model.seams.ensemble.enabled` stays `false`, and off means the production model never
imports lightgbm at all.

---

## 2026-08-20 — PRE-REGISTRATION, Arm 6: differential rest, fixture congestion, and a European flag

*Written before any comparison was run on either evaluation span. Everything below is either
descriptive statistics or hyperparameter selection on the **tuning span** (1996-97..2005-06), the
third window neither evaluation span touches. One disclosure at the end of this entry names the
single thing I saw that was not measured there.*

### Hypothesis

Encoding rest as a **differential** (home minus away) plus a **binary European-commitment flag**
lowers pooled RPS. This is the research report's specific recommendation — *"encode as a
differential plus a binary 'played European midweek' flag, not absolute rest"* — and it is the
fourth WC2026 lead to be re-tested here. That project's `rest` arm was its best below-bar result
(−0.0006, **P=0.952** against its tree parent, market gap +0.0057 → +0.0043), and the retrospective
argued it should transfer *better* to a league, because international schedules are near-symmetric
while Premier League congestion is genuinely asymmetric: European midweek fixtures hit six to eight
clubs, not the whole division.

### What the corpus can support, and what it cannot

The corpus is football-data.co.uk's E0-E3. **It has no cup ties and no European fixtures**, and
neither can be derived from it. So rest measured here is *days since that club's previous league
match*, and for a club that played in Europe on the Thursday it reads seven days where the truth
is three.

That error is the arm's central problem, and it is not random noise: it falls on exactly the clubs
whose congestion the arm exists to measure, and it always points the same way — European clubs look
more rested than they are. Three consequences, all recorded before any result:

1. The `euro` term is the only place that bias has to go. It is a **qualification proxy** derived
   from the previous season's final league table, not an observation of played matches.
2. Misclassification attenuates. A club that qualified through a cup the corpus cannot see is
   scored as not-in-Europe, which pulls the coefficient toward zero rather than away from it.
3. **The flag is correlated with being good.** Measured on the tuning span, the correlation between
   the European differential and the fitted strength differential is **+0.66**, and flagged clubs
   average +0.572 in combined attack-plus-defence against −0.021 for everyone else. A term that
   fires for strong clubs and not weak ones can absorb strength rather than fatigue.

Point 3 is why the term carries a calendar window. European football runs from mid-September to the
end of May, so the term is *defined to be zero* outside it — which makes the same coefficient fitted
on the summer matches alone a placebo, and a sharp one.

The proxy does leave an observable footprint, which is the most that can be checked without the
fixture list. Restricted to September-April, clubs flagged for Europe play 27.9% of their league
matches on a Sunday against 16.8% for everyone else, and 52.6% on a Saturday against 62.3%. Within
the four clubs that appear on both sides of the flag with 200+ matches each, the Sunday share rises
by 4.8 points in the seasons they are flagged. That is consistent with Thursday and Wednesday
European fixtures moving weekend games — and equally consistent with big clubs being television
picks, which is exactly why the window, not the footprint, is the falsifier.

### Four arms, because these are three constructs and two functional forms

Baseline is `dixon-coles`, unchanged. Benjamini–Hochberg applies across the four.

* **`rest`** — differential days since the previous league match, one parameter. The primary term.
* **`rest-euro`** — differential rest plus the European flag. **The arm the plan specifies.**
* **`rest-split`** — differential rest with its attack and defence halves free rather than tied.
* **`congestion`** — league matches already played in a trailing window, instead of the gap since
  the last one. A club that played twice in eight days and one that played once are both "four days
  rested" by the first measure; this is what can tell them apart.

A context term is a temporary strength adjustment, so it enters exactly where strength does:

```
diff    log lam += b*(v_home - v_away)          log mu -= b*(v_home - v_away)
split   log lam += b_att*v_home - b_def*v_away  log mu += b_att*v_away - b_def*v_home
```

`diff` is `split` with `b_att == b_def`, which is worth stating plainly: the differential form is
not a separate model, it is **the restriction that a tired side scores less by exactly as much as it
concedes more**. Under it `log lam + log mu` is untouched, so the term moves who wins without moving
how many goals. `rest-split` is there so that restriction is a measurement rather than an assumption.

Everything else is held at the production value — same half-life, same cold-start rule, same tau
correction with the same fitted rho, same warm-started refit cadence. The covariate seam and the
scoreline-family seam **refuse to run together** in code, because an arm carrying both would be a
two-axis test wearing a one-axis name.

### Undefined rest is switched off, not filled in

A club's first league match of a season has no previous league match. Its rest is not a small number
or a large one; it is undefined, and it is never imputed — the whole term goes to zero for that
match and the count is reported. On the tuning span that is **100 of 3,800 matches, and all 100 have
it undefined on both sides**, because the opening round is the opening round for both clubs. So the
differential is zero by symmetry rather than by assumption. A one-sided case would be a genuinely
different question and is counted separately.

### The tuning grids, and the rule one of them forced

Both settings that are genuinely arbitrary were tuned on the tuning span, scored as each arm's own
walk-forward RPS. The other three — the seven-day reference, the top-six cut-off, the UEFA window —
are **causal definitions** and were not tuned, on the same grounds the empty-stadium window was not:
fitting a definition to the outcome makes the resulting term look better than the evidence deserves.

```
rest_clip_days      3        4        5        7       10       14       21     (baseline 0.20048)
RPS              0.20051  0.20049  0.20050  0.20062  0.20060  0.20058  0.20057
zero differential  99.3%    90.2%    86.4%    68.9%    62.0%    55.6%    54.6%
```

Every value is worse than the baseline, and the winner — 4, interior after the grid was extended
down from 7 — **wins by leaving nine matches in ten with a rest differential of exactly zero**. So
this arm establishes a standing rule: *take the grid winner unless the winner works by switching the
term off, in which case the grid is answering the arm's question rather than choosing a
hyperparameter.* The clip is set causally at **14 days** — where extra days stop plausibly meaning
anything, and which keeps 96% of the correlation with unclipped rest while capping the 2019-20
suspension's 107-day gap, which is not rest either. The choice cannot change the verdict, only its
size: every value on the grid rejects.

```
congestion_window     7       10       14       21       28       42       56       84      120
RPS                0.20065  0.20059  0.20065  0.20061  0.20052  0.20053  0.20041  0.20051  0.20052
zero differential    83.6%    80.8%    75.9%    71.3%    67.9%    63.6%    61.0%    59.4%    60.0%
```

Here the winner is taken: **56 days**, interior after both edges were extended, and — unlike the rest
clip — it wins by making the term *more* active, not less. It is also the only value that beats the
baseline, by 0.00008, with both neighbours worse. Read it as "the curve is flat and 56 is a spike of
one ten-thousandth in it", not as a resolved optimum.

### What the tuning span already says, and it is not encouraging

Weighted log-likelihood at the end of the tuning span, fitted on 5,104 matches:

| specification | Δ weighted log-lik | fitted coefficients |
|---|---|---|
| baseline | — | h 0.3240, rho −0.0259 |
| `rest` | +0.018 | cov_rest **+0.00175** |
| `rest-euro` | +0.104 | cov_rest +0.00183, cov_euro **+0.01989** |
| `rest-split` | +0.044 | attack +0.00105, defence +0.00245 |
| `congestion` | +0.276 | cov_congestion **+0.01774** |
| `euro` alone | +0.085 | cov_euro +0.01966 |
| **`euro` PLACEBO, summer only** | +0.105 | cov_euro **+0.03935** |

**Nothing here is identified.** One free parameter buys between two hundredths and three tenths of a
nat over five thousand matches; the conventional 5% likelihood-ratio benchmark is 1.92, and while a
decay-weighted likelihood is not exactly χ²-calibrated, nothing on this table is within an order of
magnitude of it.

**And the placebo has already fired.** The European coefficient fitted on the summer matches — when
no English club plays a European fixture — is **+0.0394, twice the +0.0197 it takes inside UEFA's own
season**. The term measures the clubs that carry a European commitment, not the commitment.

The raw association says the same thing in a different voice. On the tuning span, home points by
rest differential run 0.576 / 0.622 / 0.599 / 0.577 / 0.625 across five bins against a league average
of 0.598 — non-monotone, and the two extremes are the *highest* two cells. The congestion table is
non-monotone the other way, and its raw direction (a home side that has played fewer recent matches
takes more points) is the **opposite sign** to the coefficient the fit chooses. A term whose sign
depends on whether you condition on strength is a term that is not measuring anything yet.

### Pre-registered bar

The standing rule: paired-bootstrap RPS delta favourable (95% CI excludes 0 **or** P(better) ≥ 0.95)
**and** no degradation against the Shin de-vigged market on the odds-covered subset. DM as
corroboration, BH-FDR across the four arms. Test span is the gate; the sensitivity span is reported
beside it.

### Three falsifiers, all pre-registered

1. **The gain must live where the term is live.** Every term is exactly zero on a match whose two
   sides carry the same value, and on such a match the arm *is* the baseline. So the delta must
   decompose almost entirely onto live-differential matches, and the forecast difference on dead
   matches must be at floating-point floor. If an arm improves while its gain is spread across
   matches where its covariate contributes nothing, the improvement is a bug.
2. **The European flag must be idle when Europe is idle.** The summer-only coefficient must be
   materially smaller than the in-window one. It is not on the tuning span; if it is not on the
   evaluation spans either, `rest-euro` is not measuring a midweek commitment whatever its RPS says.
3. **A physiological effect does not change sign between decades.** If `cov_rest` is positive on one
   evaluation span and negative on the other, the term is measuring a scheduling artefact that moved
   with the calendar, not a property of tired footballers.

### Predictions, recorded to be scored later

| | prediction | P(clears gate 1) |
|---|---|---|
| `rest` | **+0.0000 to +0.0002** (nothing, or slightly worse) | 5% |
| `rest-euro` | **+0.0000 to +0.0004** (worse) | 3% |
| `rest-split` | **+0.0000 to +0.0003** (worse) | 4% |
| `congestion` | **−0.0002 to +0.0002** (nothing) | 12% |

Parameter predictions, which Arm 9 established are the more disciplined kind:

* **The placebo fires on both evaluation spans**: the summer-only `cov_euro` is at least as large as
  the in-window one.
* **`cov_rest` has a different sign on the two evaluation decades.**
* **`cov_rest_attack` and `cov_rest_defence` share a sign and stay within a factor of three of each
  other** on both spans — the differential restriction is not rejected.
* **BH-FDR rejects 0 of 4** on both spans.

**Disclosure.** The prediction about `cov_rest` changing sign is not blind. The integration smoke
test for this seam runs on 2024-25, one season inside the test span, and prints the fitted
coefficients; it showed `cov_rest ≈ −0.008` where the tuning span gives +0.0018. No scoring metric —
no RPS, no delta, no comparison of any kind — was computed on that season, and the smoke test is the
same one every previous arm's seam has used. It is recorded here because a sign prediction made
after seeing the sign is worth less than one made before, and the ledger should say which this is.

**Where I expect to be wrong, if I am.** `congestion` at 56 days is the only setting anywhere in this
arm that beat the baseline, and it is also the one whose meaning is least like congestion: eight
weeks is roughly a dozen fixtures, so the differential is closer to *how far into its fixture list
each club is* than to fatigue. If anything here surprises me it will be there, and the interesting
finding would not be that congestion matters but that **fixture-list position** does — a club with
games in hand is in a different state from one that has played them, and nothing in the model knows
that. That would be a lead, not an arm.

**On my own record.** Seven arms scored: four magnitude misses, two direction misses, and two
consecutive arms where the calibration held. The bands above are tight because the tuning span has
already measured almost all of this and found nothing; if an evaluation span disagrees materially
with a weighted log-likelihood gain of two hundredths of a nat, the interesting question will be
*why the windows disagree*, not whether rest matters.

---

## 2026-08-20 — RESULT, Arm 6: REJECT — and the one arm that looked alive is a shrinkage term wearing a fatigue label

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                    RPS  log loss   skill  vs market   vs baseline
dixon-coles        0.20047    0.9718   16.1%   +0.00824   (baseline)
rest               0.20051    0.9720   16.1%   +0.00824   +0.00004 [-0.00009, +0.00017] P=0.285
rest-euro          0.20056    0.9722   16.1%   +0.00833   +0.00009 [-0.00013, +0.00032] P=0.215
rest-split         0.20051    0.9720   16.1%   +0.00824   +0.00004 [-0.00009, +0.00018] P=0.281
congestion         0.20051    0.9719   16.1%   +0.00828   +0.00004 [-0.00006, +0.00015] P=0.197
```

**Sensitivity span, 2006-07..2015-16, 995 barriers, 3,800 matches:**

```
rest               0.19674   +0.00003 [-0.00010, +0.00017]  P=0.317
rest-euro          0.19637   -0.00033 [-0.00072, +0.00006]  P=0.951
rest-split         0.19674   +0.00004 [-0.00010, +0.00017]  P=0.310
congestion         0.19676   +0.00005 [-0.00007, +0.00017]  P=0.205
```

All four reject on the gate. Benjamini–Hochberg rejects **0 of 4** on each span; the smallest
adjusted p-value anywhere is 0.354. Gate 2 is evaluable only on the test span — `avg_closing`
covers no match before 2019/20, so the sensitivity span has zero market-covered matches and the
market column there is empty rather than failed.

`rest-euro` clears gate 1 on the *sensitivity* span, at −0.00033 with P=0.951. The rest of this
entry is mostly about why that is not a rest result, and what it is instead.

### The European flag is a group-level shrinkage term

The pre-registered decomposition asked where each arm's delta comes from. Three of the four answer
plainly; the fourth does not:

```
                     live on            delta      of which from live matches
test span
  rest            2,023 (53.2%)     +0.000039     +0.000045   (114%)
  rest-split      3,160 (83.2%)     +0.000042     +0.000042   (100%)
  congestion      1,098 (28.9%)     +0.000045     +0.000045   (100%)
  rest-euro       2,023 (53.2%)     +0.000092     +0.000033    (36%)
sensitivity span
  rest-euro       1,836 (48.3%)     -0.000334     +0.000100   (-30%)
```

**On the sensitivity span `rest-euro` is *worse* on every match where its own covariate contributes
anything, and its entire gain comes from matches where the covariate is switched off.** A term can
only do that through the parameters it shares with the rest of the model, and it does:

```
turning the euro flag on, fitted to the end of each span

                        cov_euro    flagged clubs' attack   everyone else's attack
sensitivity (2016-05)   +0.03765            -0.02398                +0.00514
test        (2026-05)   +0.01013            -0.00533                +0.00118
```

The fit moves strength *out* of the six flagged clubs — attack and defence together, by 0.024
log-goals each on the sensitivity span — and hands part of it back as a season-constant bonus that
applies only inside UEFA's calendar. Home advantage does not move at all (0.27108 → 0.27100). **This
is shrinkage of the top clubs' ratings toward the league, dressed as a European term**, and it
explains every part of the pattern: it helps most where the flag differential is zero (big-six
against big-six, both ratings moved, no bonus on either side), it helps on 2006-16 when the big four
were a stable and over-rated group, and it does nothing on 2016-26 when they were not.

That is the third independent arm to point at the same missing piece. Arm 1 wanted per-team
strengths shrunk toward a prior; Arm 8 found promoted clubs' ratings overstated against the clubs
they actually face; Arm 5 handed a tree the fitted abilities and asked it to find exactly this, and
it could not. Here a crude top-six dummy finds it on one decade — worth 0.0003 RPS — while measuring
nothing about football fixtures at all.

### The placebo, and what its instability means

Pre-registered falsifier 2: European football is not played in the summer, so the same coefficient
fitted on summer matches alone must be smaller if it measures a midweek commitment.

```
                      inside UEFA's season    summer only    ratio
tuning span                     +0.01966        +0.03935      2.0x
test span                       +0.01334        +0.15871     11.9x
sensitivity span                +0.03763        -0.02922     opposite sign
```

On the tuning and test spans the placebo fires hard — the flag is *larger* out of season than in it,
twelve-fold on the test decade. On the sensitivity span it does not fire at all. The honest reading
is not "the placebo passes on one span": it is that **a coefficient which doubles, multiplies by
twelve, or changes sign depending on which window and which decade you fit it on is not measuring
anything**, and the placebo is picking up the same instability as everything else here. The
summer-only fit rests on matches where the term fires 5% of the time, so its coefficient is the
least identified number in this entry.

### Nothing about rest is stable, including its sign

```
                        cov_rest mean    negative at    range
tuning span (fit)            +0.00175             --    --
test span                    -0.00309            75%    [-0.01385, +0.00761]
sensitivity span             +0.00052            42%    [-0.01122, +0.01038]
```

Pre-registered falsifier 3 fires: **`cov_rest` has a different sign on the two evaluation decades**,
and within each decade it crosses zero repeatedly. `congestion` does the same in the opposite
direction (+0.00094 on the test span, −0.00667 on the sensitivity span). A physiological effect does
not do this. A scheduling artefact that moved with the television calendar does.

The direction on the test decade is worth naming even though it is not significant, because it is
the opposite of the hypothesis: `cov_rest` negative means the *better-rested* side does worse. Read
alongside congestion's positive sign on the same decade, both terms say the same thing — playing
recently is mildly good, resting is mildly bad — which is the rhythm story, not the fatigue story.
Neither is identified, so this is a direction to remember, not a finding.

### The differential restriction is not the problem

`rest-split` frees the attack and defence halves that `rest` ties together. The two halves agree on
sign on both spans (test −0.00257 and −0.00363; sensitivity +0.00096 and +0.00008), and `rest-split`
scores within 0.00001 of `rest` on both. The extra parameter buys nothing. **The differential
encoding the research report recommends is not what is holding this arm back** — there is nothing
for either encoding to find.

### A falsifier I specified wrongly

Falsifier 1 as pre-registered said the forecast difference on a *dead* match — one where the
covariate contributes exactly zero — must be at floating-point floor. **That is wrong, and it is
wrong in an instructive way.** A covariate is estimated *jointly*: adding one moves every team's
attack and defence, so a match where the term contributes nothing still gets a different forecast.
Measured: 3.9e-03 for `rest`, 5.5e-02 for `rest-euro`.

The mistake was treating a covariate as a post-hoc adjustment layered on a frozen fit, which is what
the *pooling* arms are and what these are not. The decomposition survives the correction and is
sharper than the floor test would have been: it is exactly the dead-match difference that exposed
`rest-euro` as a strength term. The falsifier should have said *the delta must decompose onto live
matches*, and that is what the table above reports.

### Scoring the predictions

| prediction | outcome |
|---|---|
| `rest` +0.0000 to +0.0002 | **right** — +0.00004 test, +0.00003 sensitivity |
| `rest-euro` +0.0000 to +0.0004 | **half** — +0.00009 test, but −0.00033 on sensitivity |
| `rest-split` +0.0000 to +0.0003 | **right** — +0.00004 both spans |
| `congestion` −0.0002 to +0.0002 | **right** — +0.00004 test, +0.00005 sensitivity |
| BH rejects 0 of 4 on both spans | **right** |
| `cov_rest` differs in sign across the decades | **right** — −0.0031 against +0.0005 |
| the placebo fires on both evaluation spans | **wrong** — 11.9x on the test span, reversed on the sensitivity span |
| split halves share a sign, within 3x of each other | **half** — sign yes on both, ratio 1.4x on the test span but 12x on the sensitivity span |

**Six of eight, counting halves as halves: 6.0.** Four consecutive arms now where the RPS bands
landed, and the two misses are both *parameter* predictions — the reverse of this project's earlier
pattern, where magnitudes were over-predicted three- to ten-fold and parameters landed.

The ratio test was a badly chosen instrument and I should say so rather than score it generously: on
the sensitivity span the two halves are +0.00096 and +0.00008, which is a factor of twelve only
because both are indistinguishable from zero. A ratio between two numbers that are both nothing is
not a measurement. The question I wanted to ask — *does freeing the restriction change the
forecast?* — was answered by the RPS gap of 0.00001, and that is how it should have been stated.

### What this does and does not license

It licenses: **days since the previous league match, matches in a trailing window, and a
previous-table European flag carry no usable information about Premier League results through this
model.** Four arms over two decades and 2,148 barriers, and the largest effect anywhere -- on the span that
is not the gate -- is a twenty-fifth of the gap to the closing line.

It does not license "congestion does not matter". The corpus has no cup ties and no European
fixtures, so *every* rest figure here is measured from league matches alone and is wrong by exactly
the amount that matters most — three or four days for the clubs that played on the Thursday. The
`euro` term was the arm's attempt to give that bias somewhere to go, and instead of correcting the
measurement it found a shrinkage parameter. **The honest conclusion is that this question cannot be
answered from football-data.co.uk**, and that answering it needs a fixture list the project does not
have.

That is a data conclusion, not a modelling one, and it is the fourth WC2026 lead not to transfer.

### Two things recorded for later

**The group-shrinkage lead is now three arms deep and worth its own arm.** A season-constant offset
applied to an identifiable group of clubs bought −0.0003 RPS on 2006-16 through the team parameters
alone. The right version of that is not a top-six dummy — it is hierarchical shrinkage of the team
parameters toward a league prior, which is what Arm 1 asked for and what Arm 8's promotion discount
is a special case of. It should be tested as a *prior*, not as a covariate.

**Gate 2 is not evaluable on the sensitivity span**, and every future arm's report should say so
rather than printing a failed gate. `avg_closing` begins in 2019/20; the 2006-16 window has zero
covered matches, so `vs_market` is empty and the comparison `nan <= nan` reads as a failure it is
not. The verdict lines in `arm6_sensitivity.json` carry `gate2=False` for all four arms for this
reason and should be read as "not evaluable".

### Production status

Unchanged. `model.seams.covariates` stays empty, and empty means the design matrices carry no
columns and the likelihood is byte-identical. Verified beyond the seam test this time: the full
test-decade baseline walk re-run after all of this arm's changes reproduces digest `d398b3ca…`,
written on 2026-08-18 — 3,800 matches over 1,153 barriers, byte for byte.

---

## 2026-08-20 — Arm 7, the FPL availability adjustment: NOT RUN, and the drift check is why

Arm 7 is the announced-XI availability adjustment — *"the only arm that can, in principle, narrow
the information gap"*, and the most expensive on the roadmap at 6-10 dev-days. The plan gates it on
a data survey and a collection-era drift check, for a specific reason: the WC2026 project's `avail`
arm was **significantly harmful** (+0.0018 [+0.0004, +0.0033], P=0.01) because its 60-day
appearance window measured league coverage rather than fitness, and the retrospective's own verdict
was that *"a half-day sanity analysis — does this feature drift with the data-collection era? —
would have caught it"*.

This entry is that half-day. **The arm is not run**, and the reason is a property of the data rather
than an opinion about the hypothesis.

### The survey: what exists, and at what time-point

The measurement Arm 7 needs is *per-match, pre-kickoff player availability*, for the 3,800 matches
of the test decade. Every candidate source was checked directly rather than from documentation.

| source | availability at a barrier? | coverage | licence | verdict |
|---|---|---|---|---|
| FPL API `bootstrap-static` | yes — `status`, `chance_of_playing_next_round`, `news` | **current season only** (checked: 599 elements, 38 events, first deadline 2026-08-21) | Premier League terms | no history of any kind |
| `vaastav/Fantasy-Premier-League` `gws/gw{n}.csv` | **no** — minutes, goals, bonus: post-match results | 2016-17 → | MIT covers the *code*; the repo states the data is "property of fantasy.premierleague.com" and not owned | wrong quantity |
| `vaastav` `players_raw.csv` | yes — carries the flags | 2016-17 →, but **one snapshot per season** | as above | wrong time-point |
| `fpl-2018-19-data` S3 archive | yes — twice daily, exactly the right shape | **2018-09-12 → 2019-05-12, 487 snapshots** | none stated | one season |
| `olbauday/FPL-Core-Insights` | yes — per gameweek | **2024-25 → 2026-27** (repo created 2024-12-30) | none stated; "feel free to use… please link back" | two complete seasons |
| Kaggle `player-injuries-and-team-performance-dataset` | injury spells, not squad availability | 7 clubs, 2019-23, ~600 records | **CC0** | wrong shape and scope |

Collection permissions were checked before anything was fetched, as the Understat decision
established. `fantasy.premierleague.com` serves no `robots.txt` at all — the request returns the
single-page-app shell with a 200, which is an absence of a rule rather than a permission.
`www.premierleague.com/robots.txt` disallows only tracking query parameters, no content paths. The
S3 archive is explicitly published as public. Nothing here was blocked; the problem is not access.

**The best possible stitch is 2018-19 + 2024-25 + 2025-26**: three non-contiguous seasons, about
1,140 matches, from two different collectors, with a five-year hole in the middle.

### The drift check, and it fails on its own terms

Availability flags sampled monthly across the 2018-19 archive, and per gameweek from the other
collector's two seasons. Shares are of all players carried in that snapshot.

```
fpl-2018-19-data (487 twice-daily snapshots)
month     players   status a     d      i      s      u    news set  chance set
2018-09       537      0.771  0.058  0.084  0.006  0.078     0.229      0.406
2018-12       555      0.807  0.045  0.061  0.007  0.076     0.193      0.634
2019-02       591      0.717  0.052  0.073  0.003  0.144     0.283      0.746
2019-05       615      0.714  0.054  0.080  0.003  0.140     0.286      0.800

FPL-Core-Insights 2024-25            FPL-Core-Insights 2025-26
gw   players    a      u   chance    gw   players    a      u   chance
 1       616  0.839  0.057  0.170     1       759  0.665  0.203  0.609
19       709  0.681  0.158  0.674     7       752  0.688  0.205  1.000
37       801  0.680  0.208  0.753    13       755  0.679  0.204  0.581
                                     37       840  0.652  0.257  0.750
```

Three things in that table, and each one alone would be disqualifying.

**The field's population rate more than doubles inside a single season, in both archives.**
`chance_of_playing_next_round` is set for 40.6% of players in September 2018 and 80.0% in May 2019;
0.170 at gameweek 1 of 2024-25 and 0.753 at gameweek 37 — a factor of **4.4**. Injuries do not
quadruple between August and May. The field accumulates: once FPL writes a value it stays written,
so the share of players carrying one is a measure of *how long the season has been running*. A
covariate built on it would put a season-clock into the model and call it fitness.

**The unavailable share steps at the transfer window.** `status = 'u'` sits at 0.076 through
December 2018 and jumps to 0.144 in February — players who left the league in January remain in the
dataset flagged unavailable. Squad bookkeeping, not team news.

**The two collectors disagree at matched points in the season.** At the opening of a season the
available share reads 0.771 (2018-19), 0.839 (2024-25) and 0.665 (2025-26) — a seventeen-point
spread on "how many players are fit" at the equivalent moment of three seasons. The same repository
even changes its own file layout between its two seasons. Since the two archives cover
non-overlapping years, **any effect measured across them would be perfectly confounded with which
collector supplied the row**, which is the `avail` failure with the confounder made explicit rather
than hidden.

### The structural reason, which is the one that actually decides it

Even granting a fix for all of the above, this project cannot tune a hyperparameter for this arm.

```
tuning span      1996-97 .. 2005-06     FPL availability data: none
sensitivity span 2006-07 .. 2015-16     FPL availability data: none
test span        2016-17 .. 2025-26     FPL availability data: 2018-19, 2024-25, 2025-26
```

**Every window that exists to protect the acceptance instrument is empty, and the only data lives
inside the instrument itself.** Every choice this arm needs — what counts as unavailable, how to
weight a doubtful player, how to convert a squad flag into a strength adjustment, how to normalise
the season-clock artefact above — would have to be made on the test decade. The project's standing
rule since the first entry is *never tune against your acceptance instrument*, and a sensitivity
check that has been tuned on is not a sensitivity check either. There is no third window here and
no way to construct one.

### And it would not be the arm the plan specifies

The plan's arm is the **announced XI**, published about an hour before kickoff — that is where the
market's edge is said to live. What these archives hold is an injury flag as it stood at the end of
the previous gameweek, up to a week stale. Using the most recent snapshot strictly behind the
barrier is leak-free and would be the correct design, but it is a materially weaker signal than the
one the hypothesis is about, and it is much closer to WC2026's `avail` — a squad-availability
proxy — than to a lineup. A null on it would not falsify the announced-XI hypothesis, and a win
would be hard to attribute.

### Verdict

**Arm 7 is not runnable on the data available to this project, and is recorded as blocked rather
than as a null.** The distinction matters: a null is a measurement, and no measurement was made. The
hypothesis that lineups carry a chunk of the market's +0.00824 gap is untouched by this entry.

What would unblock it, in order of how much it would cost:

1. **A licensed per-gameweek availability feed covering 2016-17 onward** — one collector, one
   schema, snapshots taken at the gameweek deadline rather than after it. None was found.
2. **Beginning a snapshot archive now**, twice daily against `bootstrap-static`, so that a future
   version of this project has a clean prospective series. That is cheap (a few KB a day, no
   licence question about data the project collects itself for research) and it is the only action
   here with a positive expected value. **It does nothing for the current test decade** — the first
   usable evaluation would be seasons away — so it is infrastructure, not an arm.
3. **A commercial lineup feed** (Sportradar, SportMonks and similar publish historical
   `Sport Event Lineups`). That buys the announced XI properly and is the only route to the arm as
   specified. It is a purchase decision, not a modelling one.

Nothing was built and no code changed. The cost of this entry was the survey and the drift check,
which is what the roadmap asked for and which is exactly the step the WC2026 project skipped.

### What this says about the information ceiling

The research report's central claim is that the ~0.006-0.008 market gap is *information* — team
news, lineups, money flow — and not miscalibration, and that only adding the market's inputs can
close it. Six arms in this project have now failed to close it by re-slicing the goals pipe, which
is consistent with that claim rather than a challenge to it. Arm 7 was the one arm pointed at the
information itself, and it is blocked on data rather than refuted.

**So the honest current position is that the gap is unexplained and, with this corpus, unclosable**,
and the remaining scope should be read in that light: the season simulator and the promotion/
shrinkage lead are about making the model *useful* and *correct*, not about catching the market.

---

## 2026-08-20 — PRE-REGISTRATION, the season simulator: does propagating strength drift help?

*Written after the tuning span was read and before either evaluation span was touched. Everything
below is either a measurement taken from the fits themselves, or a choice made on the tuning span
(1996-97..2005-06), the third window neither evaluation span sees.*

### What was built, and the one decision inside it

`pl simulate` Monte Carlos a season's remaining fixtures into a final table: title, top four,
relegation, and a points distribution per club. Most of it is not a decision. The scoreline
sampler must draw from the same law the match model reports; the table must add up; the ordering
must be the competition's own. Those are correctness, and they are tested rather than tuned.

One thing genuinely is a decision, and the research report names it as best practice without
anyone having checked it at Premier League density: **propagate parameter uncertainty by drawing
team strengths once per replicate, rather than simulating from the point estimate.** The claim is
that point-estimate simulations systematically understate the tails. This entry tests it.

### Why not an asymptotic covariance

The obvious route is to draw from the inverse observed information of the fit. It is wrong here
for two separate reasons, and the second is the one that matters.

Under exponential decay weighting the objective is not a likelihood, so its inverse Hessian is not
a sampling covariance — it needs a sandwich correction, and the weighted effective sample size is
much smaller than the count, so the uncorrected version understates the spread it is supposed to
supply. That is a technical objection with a technical fix.

The real objection is that it answers the wrong question. A season simulation does not need to know
how precisely the barrier's strengths were estimated. It needs to know **how far a club's strength
will have moved by the matches being simulated** — which mixes estimation noise with transfers,
injuries, managers and form, and which does not need them separated because the simulator cannot
act on the distinction. So the quantity is measured from the corpus instead.

### What was measured, and what had to be calibrated

Fits were taken at every matchweek boundary of every tuning-span season (390 fits, warm-started)
and each club's attack and defence compared against the same club's parameters at the season's end.
7,458 club-barrier pairs.

```
horizon    n    sd(d attack)  sd(d defence)   ratio    corr(att, def)
1.00     185       0.0730        0.0736       1.008        -0.001
0.79     188       0.0586        0.0707       1.206        -0.024
0.58     200       0.0623        0.0744       1.195        -0.141
0.37     200       0.0528        0.0533       1.010        -0.053
0.16     200       0.0355        0.0323       0.910        -0.089
0.05     200       0.0212        0.0206       0.968        -0.001

pooled: ratio 1.058, correlation +0.014
log sd on log horizon: exponent 0.469 (attack), 0.531 (defence)
```

Three of the four settings a drift needs are therefore **measurements, not choices**:

* attack and defence move by the same amount, so they carry one standard deviation;
* their movements are **uncorrelated** (+0.014) — a club that improves does not reliably improve at
  both ends;
* the movement grows as the **square root of the horizon**, which is the random walk. The fitted
  exponents are 0.469 and 0.531; taking 0.5 rather than either is deliberate, because a walk is the
  mechanism and the fitted numbers are that walk plus estimation noise.

The **level** cannot be read off the same table, and saying why is the point. Under a 730-day
half-life the fit at a barrier and the fit at the season's end share almost all of their data, so
the difference between them is an attenuated view of the movement that matters. **0.083 is a
floor, not an estimate**, and treating it as one would have shipped a drift about half the size it
should be.

### The level, calibrated against what actually happened

The level was fitted on the tuning span against the **probability integral transform of each club's
actual final points** within its own simulated points distribution — randomised, because points are
discrete and the plain transform cannot be uniform however good the forecast is. A calibrated
forecast puts 0.20 of its PIT mass in the outer tenths.

```
sd        0.00    0.03    0.06    0.09    0.12    0.15    0.20    0.25    0.30
PIT ks   0.0489  0.0483  0.0428  0.0325  0.0225  0.0163  0.0302  0.0482  0.0668
tail      0.274   0.273   0.259   0.246   0.219   0.206   0.181   0.152   0.124
Brier   0.04926 0.04928 0.04913 0.04909 0.04912 0.04917 0.04969 0.05033 0.05150
```

An interior minimum at **0.15**, with both edges of the grid worse. Two things in that table are
worth stating before the evaluation spans are run.

**The point estimate is measurably too narrow.** Its tail mass is 0.274 against the calibrated
0.20: actual final points land outside the middle 80% of the simulated distribution 37% more often
than they should. That is the research report's claim, reproduced on this corpus rather than
inherited.

**Brier cannot resolve this and was not used to choose.** Across the whole grid it moves from
0.04909 to 0.04926 — 0.00017, against a clustered bootstrap interval half-width of about 0.001. The
criterion is the PIT because the PIT reads the whole predictive distribution, and a criterion that
cannot separate the candidates is not a criterion. Choosing on Brier would have picked 0.09 and
would have been picking noise.

The calibrated 0.15 sits a factor of 1.8 above the attenuated 0.083, in the expected direction.
That is the only cross-check the level has, and it is a weak one.

### Barriers, questions, and what is not claimed

Four barriers per season: preseason and after roughly a quarter, a half and three quarters of the
fixtures. Preseason is the headline because it is the hardest and the one everybody publishes.

The questions are **positional** — top 1, top 4, bottom 3 — not "champion, Champions League,
relegation". Which finish earns what is a season-specific rule this corpus does not carry: England
had three Champions League places before 2002-03 and five in 2023-24 and 2024-25, and 1994-95
relegated four clubs to shrink the division from 22 to 20. A positional question is well posed in
every season; a competition label is not.

Points deductions are applied to the **actual table only** and are recorded from the public record
rather than derived. Of the four in the corpus, exactly one changes any question's outcome —
Middlesbrough's three points in 1996-97, which relegated them in place of Coventry — and 1996-97 is
in the tuning span. **No result on either evaluation span depends on a deduction.**

### The acceptance rule does not apply here, and the report says so

That rule governs match forecasts scored by RPS against a de-vigged market. A season forecast is a
different quantity on a different unit, and this corpus carries no outright market, so gate 2 has
no analogue. What is reused is the rule's construction: a paired bootstrap, a favourable delta
needing a 95% interval excluding zero or P(better) >= 0.95.

With one change that is not cosmetic. The bootstrap **resamples seasons, not team-seasons**.
Twenty clubs give twenty rows a season but exactly one of them wins the title, so resampling rows
would report an interval several times too narrow. A decade is ten independent season-years, and
every table will print both numbers so nobody can mistake 800 rows for 800 observations.

### Predictions, recorded to be scored later

| | prediction |
|---|---|
| point-estimate tail mass above 0.20 on **both** evaluation spans | the over-narrow claim replicates |
| `drift` lowers PIT ks on both spans, and moves tail mass toward 0.20 | the fix works where the diagnosis says it should |
| Brier delta, drift vs point | **-0.0005 to +0.0005** on both spans — nothing resolvable |
| P(better) on Brier | **below 0.95 on both spans**; ten seasons cannot resolve 0.0002 |
| the gain is concentrated at preseason and gone by week 28 | drift scales as sqrt(horizon), so it must be |
| promoted clubs score materially worse than established ones on relegation | they are cold-started at league average, and three arms have already pointed at the missing shrinkage |

**Where I expect to be wrong, if I am.** The horizon exponent. It was measured on an attenuated
quantity, and if the attenuation itself varies with the horizon — which it plausibly does, since a
barrier near the season's end shares even more data with the end-of-season fit than one near its
start — then 0.5 is measured through a distorting lens and the by-week table is where that will
show. If the PIT improves at week 0 and *worsens* at week 28, the exponent is wrong rather than
the level.

**On my own record.** Eight arms scored, the last four with the RPS bands landing and both recent
misses on parameter predictions. The Brier band above is tight for the same reason those were: the
tuning span has already measured most of this, and it says Brier cannot see the difference.

---

## 2026-08-20 — RESULT, the season simulator: the point estimate's band is too narrow on all three decades, and the promoted clubs are a different problem entirely

`pl simulate` is built. It Monte Carlos a season's remaining fixtures into a final table and
reports title, top-four and relegation probabilities with a points distribution per club;
`pl simulate --validate` scores those probabilities against every completed season in a span. The
`_PLANNED` mapping in `cli.py` is now empty: every command this project set out to build exists.

### Three decades, one direction

Barriers at matchweeks 0, 9, 19 and 28 of every season; 10,000 replicates each; the fit at each
barrier is shared by both settings so nothing but the uncertainty differs.

```
span                    spec     Brier   PIT ks   tail   points log score   delta (clustered on seasons)
tuning 1996-2006        point  0.04926   0.0489  0.274        3.3905        (baseline)
                        drift  0.04917   0.0163  0.206        3.3503        -0.0402 [-0.0531, -0.0264] P=1.000
sensitivity 2006-2016   point  0.05381   0.0643  0.281        3.3452        (baseline)
                        drift  0.05299   0.0334  0.211        3.3214        -0.0238 [-0.0563, +0.0077] P=0.929
test 2016-2026          point  0.04759   0.0750  0.341        3.5372        (baseline)
                        drift  0.04704   0.0450  0.263        3.4322        -0.1049 [-0.1643, -0.0539] P=1.000

Brier delta, drift vs point:  tuning -0.00009 P=0.561   sensitivity -0.00082 P=0.844   test -0.00054 P=0.815
```

**The point-estimate simulation is too narrow on every window.** A calibrated points forecast puts
0.20 of its PIT mass in the outer tenths; it puts 0.274, 0.281 and 0.341 there. On the test decade
a club's actual final points land outside its own simulated 80% interval **seven times in twenty**
when they should land there four times in twenty. The research report's claim about
point-estimate season simulations is reproduced on this corpus rather than inherited, and it is
larger than the claim suggested.

**The three binary questions cannot see it.** The Brier delta is between -0.0001 and -0.0008 on the
three spans and P(better) never exceeds 0.844. That is exactly the pre-registered band and the
pre-registered reason: ten season-years cannot resolve a difference of five ten-thousandths, and a
bar that needs 0.95 was never going to be cleared by this comparison. Nothing here contradicts the
gate; the gate is simply blind at this sample size, which is worth stating because a reader who
sees only the Brier column would conclude the two settings are the same, and they are not.

### The instrument that can see it, and when it was added

The PIT was the pre-registered criterion, but a Kolmogorov-Smirnov distance is one number for a
whole window and there is nothing to put an interval around. So the same question was re-asked with
a strictly proper per-observation score: `-log P(actual final points)` under each club's own
simulated points histogram, one row per club-season, run through the same clustered bootstrap.

**That score was added after both evaluation spans had been read, and this entry says so rather
than presenting it as the plan.** What was pre-registered is the criterion and its direction — *a
calibrated forecast puts 0.20 in the outer tenths, and drift should move the PIT toward it on both
spans* — and that prediction holds on all three windows. What was chosen afterwards is the
estimator that puts a confidence interval on it. It is not a metric shopped for a favourable
answer: it is the only per-observation proper score of the whole points distribution, and it is
*less* favourable than the headline on one of the two evaluation spans, where P=0.929 falls short
of the same 0.95 bar. Treat it as corroboration of a pre-registered direction, not as the evidence.

### What is shipped, and on what grounds

`season.uncertainty: drift`. The grounds are not "it passed the acceptance rule", because it did
not, and I would rather write that sentence than blur it.

The distinction that makes the choice defensible is that this is **specifying a new command, not
changing an incumbent**. The acceptance rule exists to stop the production match model drifting on
a favourable-looking result; there was no season simulator yesterday to defend. The question is
which of two settings produces a correct forecast, and the criterion for that was fixed in advance
and answers the same way on three independent decades. A simulator whose stated 90% points band
contains the truth two times in three is wrong about the thing it is for.

`--uncertainty point` reverses it in one flag, and the config comment carries the table above so
anyone reversing it can see what they are choosing.

The level stays at the tuning-span value of 0.15 even though the test decade is still too narrow
under it (tail 0.263 against 0.20). Raising it to fit that would be tuning on the acceptance
instrument, which this project does not do, and the residual is itself a finding: **the modern
Premier League needs more drift than the two decades before it.** Point-estimate tail mass runs
0.274, 0.281, 0.341 across the three decades in order, and the test decade's points log score is
0.15 to 0.19 nats worse than either earlier one. Something about 2016-2026 makes a season harder to
forecast from frozen strengths than 1996-2006 was.

### The measurement that set the shape, and the one that could not set the level

Three of the drift's four settings are measurements, from 390 fits at every matchweek boundary of
every tuning-span season, 7,458 club-barrier pairs:

* **attack and defence move by the same amount** — pooled sd ratio 1.058, per-matchweek ratios
  straddling 1 with no trend, so one standard deviation covers both;
* **their movements are uncorrelated** — +0.014, so a club that improves does not reliably improve
  at both ends;
* **the movement grows as the square root of the horizon** — regressing log sd on log horizon gives
  0.469 for attack and 0.531 for defence. Taking 0.5 rather than either is deliberate: a random
  walk is the mechanism and the fitted numbers are that walk plus noise.

The **level** could not come from the same table, and why not is the interesting part. Under a
730-day half-life the fit at a barrier and the fit at the season's end share almost all of their
data, so the difference between them understates the movement that matters. It gives 0.083. The
calibrated value is 0.15, a factor of 1.8 above it, in the direction the attenuation predicts. A
project that had read 0.083 off that table and shipped it would have shipped a drift half the size
it needed, and every diagnostic in this entry would have looked mildly better than the point
estimate and still wrong.

### The promoted clubs are a bias, and drift does not touch them

The slice the playbook asks for, at season level. Preseason, test decade:

```
                    mean relegation forecast    actually finished bottom three
established (170)            0.098                        0.082
promoted     (30)            0.446                        0.533
```

```
relegation Brier, by span and group          tuning   sensitivity   test
  established                                0.0564     0.0677     0.0464
  promoted                                   0.2153     0.2322     0.1611
```

**Promoted clubs' relegation forecasts are three to four times worse than everyone else's on every
window**, and the direction is consistent: the model expects too much of them. Where the points
distribution lands is sharper still. Preseason, test decade, share of clubs falling below their own
simulated 10th percentile — 0.10 if calibrated:

```
                    point    drift
established         0.176    0.100
promoted            0.400    0.367
```

**Drift calibrates the established clubs almost exactly and barely moves the promoted ones**, which
is the whole diagnosis in two numbers. Established clubs had a width problem and now do not.
Promoted clubs have a *bias* problem: four times in ten they take fewer points than the simulation's
tenth percentile, which no amount of extra spread fixes because the centre is in the wrong place.

That is the fourth independent line pointing at the same missing piece. Arm 1 wanted team strengths
shrunk toward a prior; Arm 8 found promoted clubs' ratings overstated against the clubs they
actually face; Arm 6's European flag turned out to be group-level shrinkage wearing a fatigue label;
and now the season simulator says the same thing at the only horizon a supporter cares about. What
is new is that it is now quantified as a target: **preseason, a promoted club's relegation
probability is about nine points too low, and its points distribution is centred about where its
10th percentile should be.**

### What the simulator itself had to get right

None of this is a decision, so all of it is tested rather than tuned.

**The scoreline sampler is exact and never builds a grid.** The obvious route costs one
`(13 x 13)` grid per fixture *per replicate* as soon as strengths vary between replicates — 19
million grids at production settings. It is unnecessary: the tau correction touches only the four
cells with both scores below two, and it is mass-preserving on that block (the four deltas cancel
exactly), so the corrected law is the independent-Poisson law with the block's *internal*
proportions rewritten. Draw two independent Poissons; for the ~37% of draws landing in the block,
redraw the cell from four weights whose sum is exactly `(1 + lam)(1 + mu)`. O(1) per fixture, and
the empirical joint is checked against `scoreline_matrix` cell by cell to three standard errors.

**Head-to-head is not a Premier League tiebreak.** Points, then goal difference, then goals scored,
and clubs still level occupy the same position unless the position decides something, in which case
they play off at a neutral venue. La Liga and Serie A would order two of these tables differently.
Encoding their rule here would have rewritten every simulated season and no aggregate score would
have moved, so there is a test that constructs a case where head-to-head would flip the order and
asserts that it does not.

**The playoff clause is a coin, and it is counted.** A tie surviving all three keys at a question's
boundary is split uniformly at random within the replicate, and the number of replicates where that
happened is reported. It is small — single-digit to low-double-digit per 20,000 — but a simulator
that broke such ties by array order would hand a systematic advantage to whichever club the corpus
happened to list first, and nothing downstream would notice.

**The questions are positional.** Top 1, top 4, bottom 3 — not "champion, Champions League,
relegation". England had three Champions League places before 2002-03 and five in 2023-24 and
2024-25, and 1994-95 relegated four clubs to shrink the division from 22 to 20. A positional
question is well posed in every season; a competition label is a different claim in each.

**Points deductions are applied to the actual table and to nothing else**, and are recorded from
the public record rather than derived, so they are citations rather than measurements. Of the four
in the corpus, exactly one changes any question's outcome — Middlesbrough's three points in
1996-97, which relegated them in place of Coventry — and 1996-97 is in the tuning span. **No result
on either evaluation span depends on a deduction**, which is why the uncertainty in those figures
does not propagate anywhere that matters.

**The bootstrap resamples seasons, not team-seasons.** Twenty clubs give twenty rows a season but
exactly one wins the title. On synthetic data with a season-level shock the clustered interval is
4.4 times wider than the naive one; reporting the naive one would have turned every P=0.8 in this
entry into a false P=0.99. Every table prints both counts.

### Scoring the predictions

| prediction | outcome |
|---|---|
| point-estimate tail mass above 0.20 on both evaluation spans | **right** — 0.281 and 0.341, and 0.274 on the tuning span too |
| `drift` lowers PIT ks and moves tail mass toward 0.20 on both | **right** — ks 0.064 to 0.033 and 0.075 to 0.045 |
| Brier delta -0.0005 to +0.0005 on both spans | **half** — -0.00054 and -0.00082, just outside a band that was too tight |
| P(better) on Brier below 0.95 on both spans | **right** — 0.844 and 0.815 |
| the gain is concentrated at preseason and gone by week 28 | **right** — PIT ks at week 0 halves; at week 28 it is 0.079 against 0.081 and 0.099 against 0.090 |
| promoted clubs materially worse on relegation | **right** — 3.5x the Brier on every window |

**Five of six, counting halves.** The Brier miss is worth naming precisely because it is the
reverse of this project's old failure: the band was too tight and the effect was *larger* than
predicted, on both spans, in the same direction. Five arms ago the pattern was over-predicting
magnitudes three- to ten-fold.

The horizon exponent is where I said I expected to be wrong, and it is not. If 0.5 were wrong,
drift would improve the PIT at week 0 and worsen it at week 28. It improves it at week 0 on all
three spans and is within 0.002 of the point estimate at week 28 on two of them, marginally worse
on one. The exponent is not resolved by that — week 28 barely discriminates — but it is not
refuted either, and it was measured before it was used.

### What this leaves recorded

**The promotion discount now has a season-level target.** Preseason, a promoted club's relegation
probability is about nine points too low (0.446 forecast against 0.533 observed on the test
decade), and its points distribution is centred high enough that the club lands below its own
tenth percentile four times in ten. That is a bias, and the shrinkage arm that Arms 1, 6 and 8 all
point at is the thing that would move it. It should still be tested as a *prior* rather than as a
covariate.

**The modern decade needs more drift than the two before it**, and nothing here says why. Candidate
explanations that this corpus could distinguish: a widening wealth gap that a 730-day half-life
tracks too slowly, or more mid-season managerial change. Either would be an arm, not an entry.

**Ten season-years is the binding constraint on everything above**, and it does not improve by
waiting. A decade of seasons arrives one per year. The only way to sharpen a long-horizon
validation on this corpus is to score a richer quantity per season -- which is what the points log
score does, and why it separates the settings where three binary questions cannot.

### Production status

The match model is unchanged. `predict_proba` was refactored so its first half is a public
`match_rates`, which the simulator calls: sharing the linear predictor is the point, because a
simulator that rebuilt it would be a second implementation of the model and the two would diverge
the first time a seam changed. The refactor is inert, and not only by the seam tests — the
production baseline walk over the test decade, recomputed from scratch in 209 seconds because
`config.yaml` changed and every cached entry became unreachable, reproduces digest
`d398b3cab1d04106` across all 3,800 matches, first written on 2026-08-18.

Suite: 495 unit tests pass, from 438, and 48 of the 50 integration tests — everything except the
two scoreline-family tests, which refit a whole season's walk four times with a 61-term series and
take hours on this machine. What those two exercise of this change is the `match_rates` refactor,
and the recomputed baseline digest already settles that.

**The integration run caught one thing, and it was the test rather than the simulator.**
`test_drift_widens_a_real_season_without_moving_its_centre` built its point-estimate arm by asking
config.yaml for the default, so the moment that default became `drift` it was comparing drift
against itself — two identical forecasts and an assertion that they differ. Fixed by naming both
settings explicitly. Worth recording because the failure mode is silent in the other direction: had
the assertion been `>=` rather than `>`, a test that compares a thing to itself would have passed
for the rest of the project's life. A test of one setting against another has to name both.

---

## 2026-08-21 — DATA SURVEY: xG stays blocked, and Arm 7's structural killer is no longer true

A second search for the two blocked inputs — expected goals beyond 2023-24, and pre-kickoff
availability outside the test decade. Every source below was checked directly: robots.txt read
before anything was fetched, licence read from the publisher rather than a listing, and coverage
read from the rows rather than from the description.

That last point earned itself. `abrarhossainhimself/understat-data-for-teams-players-2014-present`
is CC0, was updated **six days ago**, and is titled "2014-present". **Its data stops in 2019.** The
listing's date is when the page was touched, not when the data ends, and nothing but opening the
archive would have caught it.

### xG: no free per-match source exists beyond 2023-24

| source | verdict |
|---|---|
| Understat, direct | `Disallow: /`, unchanged. The standing decision holds |
| FBref | `robots.txt` itself returns **HTTP 403** — permission cannot be established, and unverifiable is not permission |
| Apify "Understat scrapers" | commissions the exact crawl Understat disallows; a third party doing it does not change the directive |
| Big Balls Sports Data API | its xG endpoint is `xg-leaders`, a **season leaderboard of players**, not per-match team xG. Pro tier. Wrong granularity at any price |
| `abrarhossainhimself/...2014-present` (CC0) | per-match team xG, but **stops 2019** |
| `whisperingkahuna/top-4-european-football-leagues-2010-2026` | reaches 2025-26 but is season aggregates, no per-match rows |
| `adamgbor/club-football-match-data-2000-2025` (MIT, 98 votes) | **no xG at all** — football-data.co.uk plus Elo, all of which this project already holds |
| StatsBomb open data | shot-level xG, but only two English top-flight seasons (below) |

**The operational gap is unchanged: 2024-25, 2025-26 and the live 2026-27 season have no
obtainable per-match xG.** Every remaining route is a commercial feed, which is a purchase decision
rather than a modelling one. The existing ODbL mirror (2015/16..2023/24) remains the only usable
series, and Arm 4's null stands on it.

### Arm 7: the reason it was blocked has gone away, and a different one has taken its place

The 2026-08-20 entry killed Arm 7 on a structural argument, not a measurement:

> Every window that exists to protect the acceptance instrument is empty, and the only data lives
> inside the instrument itself.

**That is no longer true.** StatsBomb's open data carries full per-match lineups for two English
top-flight seasons, and both fall outside the gate:

```
England / Premier League   2003/04   -> inside the TUNING span      (1996-97..2005-06)
England / Premier League   2015/16   -> inside the SENSITIVITY span (2006-07..2015-16)
```

There is a second correction to make, and it is the one that matters more. That entry treated
lineups as unobtainable pre-kickoff information. **They are not: the starting XI is published about
an hour before kickoff, which is precisely why the plan's Arm 7 is about it.** A historical record
of who started is therefore a record of something that *was* public before the match, and using it
strictly behind the barrier is leak-free. This is a different kind of object from FPL's
availability flags, and the difference is exactly what killed the FPL route: who started a match is
a fact, while `chance_of_playing_next_round` is a collector's judgement whose population rate
quadrupled inside a single season. **A lineup cannot drift with the collection era in that way.**

### What is still missing, and it is now one thing rather than three

Lineups for the **test decade**. The arm could now be tuned on 2003/04 and sanity-checked on
2015/16, but it cannot be *scored*, because the gate runs 2016-17..2025-26 and no lineup source
covering it has been found.

One candidate, unverified: `vaastav/Fantasy-Premier-League` carries per-gameweek player minutes
from 2016-17, and a player with minutes recorded started or came on. Recovering the XI from minutes
is an inference rather than a record, and the repo's own licence note — the data is "property of
fantasy.premierleague.com" — is the same caveat that applied to the availability route. It needs
checking before it can be relied on, and it is the only lead that would make the arm runnable
end to end.

Two seasons is also thin for tuning: 760 matches, against an effect the research report already
describes as a chunk of a 0.008 gap. A hyperparameter fitted on 380 matches is a hyperparameter
fitted on very little.

### Verdict

**xG: unchanged, still blocked, commercial-only.**

**Arm 7: reclassified.** It was blocked because the data could not be tuned without contaminating
the acceptance instrument. That objection is answered. It is now blocked on a narrower and more
ordinary problem — no lineup source for the decade the gate runs on — with one candidate worth
half a day's verification. The hypothesis remains untested rather than refuted, but the path to
testing it is shorter than this project believed yesterday.

The licence on the StatsBomb release is a PDF user agreement requiring attribution and their logo,
and it has not been read here. Nothing should be built on it until it has.

### Addendum, same day: the candidate was checked and it fails

The entry above recorded one lead worth "half a day's verification" — recovering the starting XI
from `vaastav`'s per-gameweek minutes across the test decade. It was checked, and it does not work.

```
season    columns   `starts` field
2016-17      55         absent
2018-19      55         absent
2020-21      35         absent
2021-22      35         absent
2023-24      40         PRESENT
2025-26      45         PRESENT
```

FPL began recording `starts` in 2022-23. So the gate decade splits into **six seasons where the XI
must be inferred from minutes and four where it is recorded** — and the inference is genuinely
ambiguous, because a player credited with 60 minutes either started and was replaced on the hour or
came on at the half.

**This is the failure that killed the availability route, wearing different clothes.** Any effect
measured across 2016-2026 would be confounded with which half of the decade supplied the row. Worse
than that: the inference error is not random. It is largest for clubs that rotate most, which is
precisely the quantity the arm exists to measure. A confound correlated with the signal is not
noise, it is a bias pointing the same way as the hypothesis.

The column count moving 55 -> 35 -> 40 -> 45 across the same span says the same thing more bluntly.

**Verdict: Arm 7 stays blocked, and the lead recorded this morning is closed rather than left
open.** What would reopen it is a single licensed lineup feed covering 2016-17 to date under one
schema — a purchase, not a search. On that day it becomes the most valuable arm left, because it is
the only one aimed at the information itself rather than at re-slicing goals. Until then the
honest position is unchanged since 2026-08-20: the market's edge is unexplained, and with this
corpus it is unclosable.

---

## 2026-08-21 — MEASUREMENT: the goal-rate bias, and why it matters more this week than last

The recorded lead "~2.4% goal-rate under-prediction" was carried for weeks as a footnote, because
RPS barely sees it: the three-class outcome depends on the *difference* between the two rates and is
nearly invariant to a common error in their *level*. Over/under, both-teams-to-score and correct
score are not invariant to it at all, and `pl predict` began emitting all three yesterday. The
footnote is now load-bearing, so it was measured properly.

Ninety-nine monthly refits across the test decade, every match scored against the fit standing
before it — 3,800 matches:

```
predicted total goals per match   2.7670
actual    total goals per match   2.8350      under-predicted by +2.46%

home:  predicted 1.5351   actual 1.5553   (+1.3%)
away:  predicted 1.2319   actual 1.2797   (+3.9%)
```

**The bias is three times larger on away goals than home goals.** That is the home-advantage decline
showing up as a rate error: the fit carries too much of the league's scoring on the home side, so it
under-predicts the away rate by three times as much. It is the same secular drift the walk already
reports as home advantage falling +0.2711 -> +0.1774 across the decade, seen from the other side.

By season, the bias is not a constant at all:

```
2016-17 +6.9%   2017-18 +0.8%   2018-19 +2.2%   2019-20 -0.5%   2020-21 -0.6%
2021-22 +1.9%   2022-23 +1.0%   2023-24 +16.7%  2024-25  0.0%   2025-26 -3.5%
```

**2023-24 is a regime the model could not see**: 3.279 goals per match actual against 2.809
predicted. Whatever changed that season — the added-time crackdown is the obvious candidate — the
league's scoring level moved faster than a 730-day half-life can follow, and the model spent a
season a sixth of a goal short on every match.

### What this points at, and it is not a new feature

One decay rate governs everything: team attack, team defence, the intercept and home advantage all
share `decay_half_life_days = 730`. That half-life was tuned on the tuning span against RPS, which
is to say it was tuned on the quantity least sensitive to the error above. **A league-level scoring
rate plausibly needs a much shorter memory than a team's strength does**, and home advantage
evidently needs a shorter one still.

The research report names exactly this as under-tried at Premier League density: *"per-parameter
time-decay (different xi for attack/defence/HA) — the dynamic models imply it, nobody has cleanly
published it"*. It is one of the few places where this project's own measurement and the survey's
list of open questions land on the same square.

Recorded as a measurement, not an arm. What it licenses is a pre-registration, and the honest
prediction is that it will barely move RPS — because if it moved RPS, the half-life grid would
already have found it.

---

## 2026-08-21 — DECISION: `dc-copula` is rejected; `dc-gas` is accepted and still not wired

Both arms passed the acceptance rule as written. Both were left open at the time because wiring
either changes the baseline every later arm is measured against, and that is a decision about the
production model rather than about an experiment. Taken now, side by side, because taking them
apart is how two very different results end up treated the same way.

```
                          dc-gas                        dc-copula
test span            -0.00187 P=0.995             -0.00011 P=0.986
  as a share of the market gap     23%                        1.3%
sensitivity span     -0.0008  P=0.927   same sign   +0.00000 P=0.488   a coin flip
Diebold-Mariano      p=0.011                        p=0.032, BH-adjusted 0.097
family correction    single pre-registered arm      BH rejects 0 of 3
log loss             -0.0051 P=0.988, agrees        agrees, at the same trivial size
placebo              scrambled results LOSE 0.0061  not applicable
mechanism            measured: the half-life        a fixed directional bias
                     crossover, monotone
within-decade        ahead in 8 of 10 seasons       confined to one five-season window
```

### `dc-copula`: rejected

The recommendation recorded on 2026-08-20 stands and is now taken as a decision. It buys **one
ten-thousandth of an RPS point** — a seventeenth of what `dc-gas` buys — and four independent
checks say even that is not there: no family-wise significance, exactly zero on the earlier decade
to five decimal places, an effect living in one five-season window, and a mechanism that is a fixed
directional adjustment rather than anything that adapts.

The rule accepting it is the strongest argument this project has produced for **amending the rule**,
prospectively: it reports Benjamini-Hochberg without making it binding, and it says nothing about
the sensitivity span. Both would have caught this. That amendment is now the open governance item,
and it must be written before the next family of arms is run, never after.

`model.seams.scoreline` stays `poisson` + `tau`.

### `dc-gas`: accepted, and the rule already says what happens next

The evidence is of a different kind, not merely a different size. The **placebo** is the part that
matters most: fed the same fixtures with the results randomly permuted, the arm *loses* 0.0061
where real results gain 0.0075. A structural artefact would have survived that. The **half-life
crossover** is the second: a longer memory hurts the static model monotonically and helps the
dynamic one, which is a mechanism rather than a coincidence, and it says the states are what make
old data usable. Diebold-Mariano and log loss both agree independently, and the sensitivity span
carries the same sign at half the size.

It is also not a large effect and this entry does not claim one. One season carries about half the
pooled delta; drop it and −0.0011 remains, which is the sensitivity span's number. **The honest
estimate is nearer −0.001 than −0.0019.**

**Correction, made the same day.** This entry first said wiring was blocked on the retune the
rule mandates. That was wrong: the retune ran on 2026-08-19 and its entry is above. `config.yaml`
carries the retuned values (K 0.025, B 0.995, e 1.5, 7300 days), the rule's precondition is
satisfied, and the retune entry says so in as many words — *"production wiring is now permitted,
and has not been done"*. The error was reading Arm 3's pre-retune values as current. Left visible
rather than silently fixed, because a ledger that quietly corrects itself is worth less than one
that shows what it got wrong.

So the position is that wiring is **permitted and unforced**, and the shipping configuration is
thinner than Arm 3's headline: **−0.0013 [−0.0026, −0.0000], P=0.976, DM p=0.065**, against the
−0.0019 the first, cruder search produced. The retune improved the tuning window by 0.00027 and
gave back twice that on the test decade — a plateau being read as a peak.

### What wiring will actually cost, recorded so it is not discovered halfway

The dynamics seam is read in exactly one place — `compare.py`'s arm. Nothing else touches it:

* `pl fit`, `pl predict` and `pl simulate` all call `fit_dixon_coles` directly and would each need
  to accept a `DynamicFit`;
* the season simulator refuses anything that is not the production scoreline, and a `DynamicFit` is
  not a `DixonColesFit`;
* `seams_are_inert()` and the byte-identity tests are written around the production model being
  plain Dixon-Coles, and pin a forecast digest that wiring would deliberately change.

That last point is the one worth stating plainly: **`d398b3cab1d04106` is the digest of the current
production baseline, and adopting `dc-gas` retires it.** It should be replaced deliberately, with
the old value kept in this ledger, rather than quietly updated when a test fails.

### And a measurement that decides it: `dc-gas` fixes the level and breaks the split

Wiring `dc-gas` was always argued on RPS. `pl predict` now emits over/under, both-teams-to-score
and correct score, and the season simulator runs 380 fixtures through a home advantage, so the
question "would this improve the forecast system" is no longer answered by the scoreboard alone.
Measured on the same monthly-refit protocol used for the production model this morning, shipping
configuration, 3,800 test-decade matches:

```
                                        goals/match   error
actual                                     2.8350       —
dixon-coles @730  (production)             2.7670    +2.46% under
dixon-coles @7300 (the level dc-gas uses)  2.7001    +5.00% under
dc-gas                                     2.8745    -1.37% OVER

                     dc-gas    actual
home                 1.6402    1.5553    over by 5.5%
away                 1.2343    1.2797    under by 3.7%
```

**The level improves and the split gets worse.** Total-goal error roughly halves, from 2.46% under
to 1.37% over — the states do absorb a league-wide scoring shift, which is not obvious a priori
since they are per-team, and they manage it because nothing constrains them to sum to zero.

But the home/away imbalance goes from a 2.6-point spread to a **9.2-point** one. The cause is
structural and was visible in the arm's own design: `dc-gas` fits its level with a 7300-day memory,
so it inherits a home advantage averaged over two decades, and the walk already reports home
advantage falling +0.2711 -> +0.1774 across the test decade alone. The states cannot correct it —
they are team-level and enter attack and defence symmetrically, while home advantage is neither.

That matters more than it would have a week ago:

* every derived market that depends on which side scores — the season simulator puts a home
  advantage through all 380 fixtures, and a systematically high one distorts the whole table;
* it is untested in the simulator, and would have to be measured before wiring, not after.

**Recommendation: do not wire `dc-gas` yet, and not because the evidence is weak.** It is because
the same measurement that makes it look good on RPS shows a known, unaddressed defect that would
propagate into the season forecast and the derived markets, and the fix is the per-parameter-decay
work already queued — a league-level rate and a home advantage that are allowed to forget faster
than team strengths do. Wire it after that, and the two changes are tested together against one
baseline rather than serially against a moving one.

This is a sequencing judgement, not a reversal. `dc-gas` remains accepted.

### The tie the retune could not break, broken on the tuning span

The retune recorded a dilemma and deliberately left it: 2555 / 5475 / 7300 tie on tuning-span RPS
within 0.00001, the first configuration (2555) scored better on the test span, and *"choosing
between them on test-span evidence would be selecting a hyperparameter against the acceptance
instrument"*. So it shipped 7300 and said the rule decides, not the number it produces. That was
right on the evidence available.

There is now a second criterion, and it lives on the tuning span. Monthly refits, 3,800 tuning-span
matches, `dc-gas` at the shipping recursion with only the level's memory varied:

```
half-life       RPS   total err   home err   away err   split gap
      730   0.20373      -1.51%     -1.47%     -1.57%      0.11%
     1825   0.20342      -1.52%     -1.40%     -1.69%      0.29%
     2555   0.20338      -1.49%     -1.36%     -1.68%      0.33%
     5475   0.20341      -1.48%     -1.26%     -1.78%      0.52%
     7300   0.20338      -1.47%     -1.23%     -1.81%      0.58%
```

**2555 and 7300 are RPS-identical to five decimal places, and 2555's home/away split is 43%
better calibrated.** The split gap is monotone in the memory, which is what a level half-life
inheriting a drifting home advantage should look like. 730 is not a candidate: it costs 0.00035 of
RPS, comparable to the arm's entire effect, so the plateau does not extend that far.

A tie needs a tie-break, and any criterion measured on the tuning span is protocol-legal. This one
resolves exactly the dilemma the retune entry recorded, from the side the entry was allowed to look
at.

**Disclosure, on the same principle as Arm 6's.** I knew the test-span ordering before proposing
this tie-break, so it is not blind and the ledger should say so. What makes it more than
rationalisation is the order the evidence arrived in: the goal-rate bias was measured on the
*production* model this morning, for an unrelated reason — `pl predict` began emitting over/under
— and it was that measurement's away-side skew that prompted looking at `dc-gas`'s split at all.
The criterion was not chosen to favour 2555; it was already in hand, and 2555 is where it points.

### Verdict on wiring

**Adopt `dc-gas` at a 2555-day level half-life.** It is the only arm in nine to pass, it passes on
a placebo that scrambled results fail, its mechanism is measured rather than asserted, and the one
defect this week's work exposed is halved by a change the tuning span independently prefers.

Two things this does **not** fix, recorded so the adoption is not oversold:

* **Home advantage is still stale at 2555 days.** The tuning span's split gap is 0.33% because home
  advantage barely moved in 1996-2006; on the test decade it fell +0.2711 -> +0.1774 and the same
  configuration will do far worse. Per-parameter decay remains the fix, and remains queued.
* **The season simulator is untested under `dc-gas`.** It refuses a non-production fit today. Home
  advantage enters all 380 fixtures, so it must be measured there before the simulator ships on it.

---

## 2026-08-21 — AMENDMENT: the acceptance rule gains two gates, and one of them bites immediately

The rule has stood unchanged since the first entry. It is amended now because `dc-copula` passed it
and should not have, and because the two facts that should have stopped it were **printed in the
same report that accepted it**:

* Benjamini-Hochberg rejected 0 of its family of 3, and
* the sensitivity span showed exactly zero at P=0.488, a coin flip.

The rule reported both and acted on neither, because neither was a gate. A multiplicity correction
that is computed, printed, and then ignored is decoration.

### The amendment

```
  (3) it survives Benjamini-Hochberg across its own pre-registered family of arms, at
      backtest.fdr_alpha, on the Diebold-Mariano p-values, AND
  (4) the SENSITIVITY span does not contradict it: P(better) there >= 0.5.
      A single-span run therefore cannot accept anything.
```

Gate 2 also gains an explicit statement that an uncovered market is **not evaluable** — neither a
pass nor a failure. Arm 6 recorded that `nan <= nan` was printing as a failed gate on the
sensitivity span, where `avg_closing` covers no match before 2019/20. That was a reporting bug
being read as a verdict.

**Gate 4 is deliberately weak, and that is a design decision rather than timidity.** It asks the
earlier decade only to *lean* the same way. The two evaluation spans are different eras and a real
effect can be genuinely smaller on one of them — Arm 3's is, at half the size — so demanding
significance twice would reject findings that are true. What the gate catches is the arm that is
*nothing* on the span it was not selected against.

It also has a structural consequence worth stating plainly: **a single-span run can no longer
accept anything.** `gate_verdicts` returns `gate4 = None` without a sensitivity result and
`accepted = False`, so the two-span discipline now lives in the machinery instead of in someone's
memory of the protocol.

### Tested against the record before adoption, which is how it should have been proposed

Only arms that ever cleared gate 1 can be affected, since gate 1 is unchanged. There are three.

```
arm                               g1    g2    g3    g4    old rule -> new rule
dc-gas  (first values, 2555d)   pass  pass  pass  pass    ACCEPT -> ACCEPT
dc-gas  (retuned, 7300d)        pass  pass  FAIL  pass    ACCEPT -> reject
dc-copula                       pass  pass  FAIL  FAIL    ACCEPT -> reject
```

`dc-copula` now fails on both new gates, which is the outcome the judgement already reached. The
rule now encodes that judgement so the next one does not need it.

**And the amendment fails `dc-gas` at its shipping configuration.** The retuned recursion's DM
p-value is 0.065 against an alpha of 0.05, on a family of one. That is not an inconvenience to be
argued around — it is the second independent line, arriving from a different direction, saying the
same thing this morning's half-life work said: **the 7300-day configuration is too thin.** The
retune entry said it first, in its own words: *"it passes, and it passes by less than the
configuration it replaced."*

### What this does and does not change

It does **not** reverse a decision already taken. `dc-gas` was accepted under the rule in force at
the time and that entry stands; rules are prospective, and retro-applying one to unaccept a past
result would be the mirror image of the sin this amendment exists to prevent.

It does change what happens next. **Wiring `dc-gas` now requires a fresh gate run of whatever
configuration is chosen, under four gates, with both spans.** The configuration recommended this
morning — the retuned recursion at a 2555-day level half-life — has never been scored on the test
span at all: the 2555 row above is the *original* recursion. So the sequence is:

1. run the chosen configuration on the sensitivity span;
2. run it on the test span with `--against-span` pointing at that report;
3. wire it only if all four gates pass.

That is more work than flipping `enabled: true`, and it is the work the rule now asks for.

---

## 2026-08-21 — PREREQUISITE: the dynamic fit is now wireable, and three latent bugs are gone

`dc-gas` is accepted and unwired. Wiring it was scoped today and deliberately **not** done, for a
reason that is a mechanism rather than tidiness.

`dc-gas` wants a **long** memory, because its states are what make old data usable. Home advantage
and the league scoring rate need a **short** one, because both drift fast — the walk reports home
advantage falling +0.2711 -> +0.1774 across the test decade alone. Today one half-life governs all
four parameters, so `dc-gas` can only buy its long team memory by also buying a stale home
advantage, which is exactly the 9.2-point home/away split gap measured this morning. **Per-parameter
decay removes that trade-off**, and `dc-gas` on a decayed level could plausibly score better than
any configuration measured so far. Gating it now would measure it at its worst.

So: interface work now, per-parameter decay next, `dc-gas` gated on the new baseline after that.
`model.seams.dynamics.enabled` stays `false` and no forecast moved.

### Pre-commitment, recorded now so it binds later

When `dc-gas` is gated, its three test-span scorings — original @2555, retuned @7300, retuned
@2555 — count as **one family of three**, so gate 3's threshold is α/3 = 0.0167 rather than 0.05.

Gate 3 as written controls multiplicity *within* a run and does not count serial re-scorings of one
arm across configurations. That is a hole in the rule amended this morning, found the same day by
trying to use it. It is recorded here rather than patched into the rule because the fix belongs in
a prospective amendment, and because a pre-commitment written before the number is seen is worth
more than a threshold chosen after.

### Three latent bugs, all wrong today

1. **The season simulator crashed where it meant to refuse.** `simulate_season` guards on
   `fit.family is not None`; `DynamicFit` exposed no `family`, so it raised `AttributeError` before
   the guard could be read. Delegating `family` fixes it *and* correctly lets the simulator accept
   a production `DynamicFit` — a level with no family IS the Poisson-and-tau scoreline, and the
   states only shift the rates.

2. **The covariate seam was dropped on both sides, in opposite directions.** `DynamicFit.rates`
   called the level's `rates` without `context=`, so prediction omitted the covariates; and
   `filter_states` did the same, so the filter's baseline omitted them too. Fixing only the first
   would have been worse than fixing neither — the states would have absorbed the covariate effect
   during filtering and it would then have been applied a second time at prediction. Both now route
   through `match_rates`, which builds the context in the code that owns it, and `filter_states`
   uses `match_rates(history, history.iloc[:0])` — the same empty-history form `fit_dixon_coles`
   uses to build its own design. Inert while the seam ships empty; correct when it does not.

3. **`pl backtest` would have failed silently on a renamed arm.**
   `payload["arms"].get("dixon-coles", {})` returns `{}` and skips the entire fit/rho/home-advantage
   /market-gap readout without a word — a trap laid directly in the path of ever replacing the
   production arm. Now a named constant and a lookup that exits.

### Two test weaknesses, both of which would have gone quiet rather than red

4. **The seam detector was one adoption away from proving nothing.** It flipped each seam *from the
   shipped config* and asserted the result was not inert. The moment any seam ships on, all seven
   parametrisations pass regardless of the seam under test. Demonstrated before fixing: with
   dynamics shipped on, flipping `tiers` to its off value still reported non-inert. Now anchored on
   an explicit `ALL_OFF` mapping, with `ADOPTED_SEAMS` alongside so adoption day is a one-tuple
   change rather than a deleted test.

5. **Nothing pinned the baseline arm to the production model.** If `compare.py`'s `dixon-coles` arm
   ever followed `model.seams`, every paired delta in this ledger would silently become a comparison
   against a different baseline, nothing would go red, and none of the recorded numbers would be
   reproducible. Now pinned: flipping every seam on must leave its forecasts byte-identical, and its
   fits must still be `DixonColesFit`.

### Semantics worth stating: what a dynamic fit's "attack" is

`DynamicFit.attack` returns the **level**, not level-plus-state. Tempting to return the effective
strength, and wrong: every array named `attack` in this codebase means the fitted level, and
`_warm_start_vector` seeds the next optimiser run from `previous.attack`. Folding the filtered
deviations in there would re-filter on top of them, compounding every barrier into something that
reads as slow drift rather than as a bug.

The effective strength is not hidden — `team_table()` carries `attack`, `attack_state` and
`attack_effective` as separate columns and sorts by the last, because the arm's whole claim is that
the level and the state do different jobs. The table also now covers clubs the *filter* knows and
the *level* does not: a cold-started club is pinned at the league average, which is 0.0 rather than
unknown, and it acquires a state within weeks.

There is **no** `__getattr__` forwarding, deliberately. It is the tempting six-liner and it inverts
the failure mode this refactor exists to remove: delete the `match_rates` override and a blanket
forward would silently answer with the level, dropping the states from the forecast without a word.

### One more bug found and not fixed

`DixonColesFit.team_table()`'s `cold_start` column can never be `True`: it tests
`t in cold_start_teams for t in self.teams`, and `fit_dixon_coles` builds `teams` as *every team
not in cold*. The two sets are disjoint by construction, so the column is dead — and `pl fit`
consequently omits promoted clubs from its printed table entirely. Left for its own commit, because
fixing it changes `pl fit`'s JSON output and this entry's claim is that nothing moved.

### Verified rather than argued

* **`dc-gas`'s own forecasts are byte-identical across the refactor** — `695127628ac7f0f2` on both
  the pre-refactor tree and this one, over 2024-25, computed in a detached worktree at the previous
  commit rather than reasoned about. The `dixon-coles` arm likewise at `4ff8e0e3eaf37c48`.
* `pl fit` prints the same numbers, now via the fit's own predictor: the CLI used to re-derive
  `exp(intercept + home_advantage + attack)` by hand, a second implementation of the linear
  predictor that silently dropped the structural home-advantage terms, the covariate context and
  the log-rate clip.
* 576 unit tests pass, from 541.

---

## 2026-08-25 — LIVE LEDGER: matchweek 1 was missed, and the ledger had no witness anyway

The 2026/27 season opened on **2026-08-21** and the first matchweek — ten matches across four
barrier dates, 21 to 24 August — was played with **no forecast frozen for any of them**. The corpus
had not been re-ingested since 2026-05-24, `output/live/` was empty, and the only artefact in
`output/` was a two-fixture `pl predict` smoke test dated `as_of: 2026-05-25`.

The season is now ingested: 34 seasons, 66,990 matches, running to 2026-08-24. Coventry, Hull and
Ipswich canonicalised without touching the alias map, all ten fixtures carry `avg_closing` prices,
and the cached walks survived — the new rows append after the test span, so the gate is still 1,153
barriers over 3,800 matches and `dixon-coles` still loads from cache. Had that broken, the next
gating run would have silently re-walked every arm, which is the failure that cost an hour during
Arm 9.

### Matchweek 1 is recorded as missed, not reconstructed

A reconstruction was available and was rejected. The argument for it is stronger than usual here:
HEAD (`6bbb43a`, 2026-08-21 12:14 BST) predates the first kickoff by hours, the training cutoff is
deterministic, and the model is seeded — so a forecast built today would be *numerically identical*
to one frozen on the day.

It was still refused, because numerically identical is not the same claim. Proving the **code** was
fixed before kickoff does not prove a **forecast** was committed. Nothing would stop someone
choosing which arms to freeze, or whether to freeze at all, after seeing the results, and "I could
have and didn't" is precisely the assertion a frozen file exists to make unnecessary. `pl live`
defaults to `dixon-coles,home-rate,uniform`, so the lead arm is fitted, and the module's own
docstring already draws the line:

> The discipline becomes load-bearing the moment a *fitted* model is added, because then the frozen
> file is the only evidence of what the model believed before it saw the result.

Backfilling only the two model-free arms — where a rebuilt ledger genuinely is identical, as that
same docstring says — was also rejected. It would produce a ledger whose provenance differs by arm
*within a single file*, and a mixed-provenance artefact whose label has to be carried correctly
through every downstream read is exactly what went wrong in Arm 9.

Ten matches of 380. Cheap to forgo, expensive to muddy. **The live record for 2026/27 starts at
matchweek 2.**

### The larger problem the miss exposed: nothing witnessed the ledger

`output/` was gitignored in its entirety, so every frozen file was untracked. That makes the
ledger's central claim unsupportable *even when it runs on time*: the filename is chosen by whoever
writes it, so any file could be created at any moment with any date in its name, and nothing
distinguishes a forecast frozen on Friday from one written on Monday.

Every other guarantee in this project is enforced rather than trusted — `LeakageError` fires on
every split, seams prove inertness by digest, the cache refuses a fingerprint mismatch and would
rather recompute than serve a mismatched entry. The live ledger was the one place where the
guarantee was good intentions.

**Freezing now commits.** `.gitignore` becomes `/output/*` plus `!/output/live/`, so the ledger is
the single tracked output — it is evidence rather than a report — and `pl live` commits each frozen
file as it writes it.

Three properties, all tested rather than asserted:

* **Scoped to the one file.** `git commit -- <path>` commits that path regardless of what is
  staged, so somebody mid-refactor who freezes a matchday does not find their work-in-progress
  swept into a commit about forecasts. Two tests cover it, one with a dirty tree and one with a
  dirty index.
* **Never fatal.** The freeze is on disk before the commit is attempted. No git binary, no
  repository, a rejecting hook — all return a reason and leave the forecast alone, because losing a
  frozen forecast to a git problem is far worse than an uncommitted one plus an honest message.
* **Honest about what it buys.** A local commit is *not* a trusted timestamp: `GIT_COMMITTER_DATE`
  sets a commit's date to anything you like. What a commit buys is a hash chain, so altering the
  file afterwards means rewriting history instead of editing a file. What *completes* the guarantee
  is pushing, at which point a third party has recorded when it first saw the object. So the
  command reports how many commits are unpushed, and says plainly that pushing is the step that
  matters. It deliberately does not push on its own: that is an outward-facing act and belongs to
  whoever is running it.

The CLI path is tested end to end rather than by inspection, because this project has already been
bitten once by an unexercised CLI branch — `pl backtest` would have skipped its entire readout in
silence if the production arm were ever renamed.

### Status

`output/live/` is empty and tracked. Next freeze is matchweek 2, the weekend of 29-31 August; the
rolling fixtures feed currently reaches 27 August and carries no E0 rows yet, so the window to run
`pl live` is the 27th or 28th, before Saturday's first kickoff.

Nothing about the model moved. 583 unit tests pass, from 576.

---

## 2026-08-25 — PRE-REGISTRATION, per-parameter decay: three memories, and a protocol that cannot tune one of them

*Written before any comparison was run on either evaluation span. Everything below is either a
descriptive measurement or hyperparameter selection on the tuning span (1996-97..2005-06). No arm
result existed.*

### Hypothesis

Giving team strength, the league scoring level and home advantage their own decay half-lives lowers
pooled RPS — and, more to the point, closes the goal-rate bias that one shared memory produces.

### Why it is not a config change

`_objective` uses **one** weight vector for both the objective value and every gradient block. Give
each block its own and `-total` stops being the antiderivative of `-grad`: L-BFGS-B is handed an
inconsistent pair and converges to the optimum of nothing, with no error and a plausible answer.

So the estimator is **block coordinate descent** — team, then level (with rho), then home advantage
(with its structural design columns) — each a genuine weighted MLE under its own half-life, cycled
until nothing moves. The production likelihood is reused unchanged, with out-of-block parameters
pinned by equal bounds; there is no second copy of the model to drift.

Two checks license it. At equal half-lives the cycle scores **0.20048 on the tuning span — the
production baseline exactly**. And with a tightened inner solve it reaches a *lower* weighted
negative log-likelihood than the joint fit does (3138.526839 against 3138.526890), so the blocks
solve the right problem and the residual is the joint fit's own tolerance rather than an error.

The stopping rule was set against a measured floor, not chosen for tidiness: movement falls from
6e-1 to 4e-5 by cycle 20 and then stops improving, wandering between 1e-5 and 7e-4 while the
likelihood moves in the ninth decimal. Asking for 1e-6 would hit the cap on every fit. At 1e-4 with
25 cycles, every fit converges.

### The family, and the threshold, pre-committed

```
baseline       dixon-coles     states off, single decay
dc-decay                       states off, per-parameter decay
dc-gas                         states on,  single decay        (already measured)
dc-gas-decay                   states on,  per-parameter decay
```

A 2x2 factorial, decomposed up front rather than after the fact. BH's family size within one run is
**m = 3, so α/3 = 0.0167**. But this ledger already pre-commits that `dc-gas`'s serial re-scorings
across configurations count as one family, and `dc-gas-decay` is a fourth. **Take the stricter:
`dc-gas-decay` faces α/4 = 0.0125.** Recorded now, before any number is seen.

### The tuning result, and the finding that matters more

Coordinate cycles to convergence on the tuning span, every axis interior after two cycles:

```
TUNED   team 730   level 365   home_advantage 1460      RPS 0.20043  (single memory: 0.20048)
```

A gain of **0.00005**, which is the size this ledger predicted before the search ran.

**Home advantage was tuned to a LONGER memory than production, not a shorter one.** That inverts the
arm's whole motivation, and the reason is measurable:

| span | HA first → last | drift | sd across span |
|---|---|---|---|
| tuning 1996-97..2005-06 | +0.3215 → +0.3217 | **+0.0002** | 0.0117 |
| sensitivity 2006-07..2015-16 | +0.3240 → +0.2592 | −0.0648 | 0.0269 |
| test 2016-17..2025-26 | +0.2711 → +0.1774 | −0.0936 | 0.0403 |

**Home advantage is flat on the tuning span** — two ten-thousandths across seven years — and then
falls at an accelerating rate while its variability triples. Where a parameter does not move, a
longer memory is free variance reduction, so the tuner was right on the window it was given.

The staleness itself is not news: the `dc-gas` half-life entry (2026-08-21) already recorded that
*"home advantage barely moved in 1996-2006; on the test decade it fell +0.2711 -> +0.1774 and the
same configuration will do far worse."* What is new is the direction. That entry expected the
tuning span to be *uninformative* about home advantage. It is worse than uninformative: it points
the wrong way, confidently, with an interior optimum and a clean two-cycle convergence.

**The generalisable finding: this project's tuning protocol is structurally blind to era-specific
parameters.** Tuning on a third window is what protects the acceptance instrument, and it can only
select values for phenomena that exist in that window. Nothing measured on 1996-2006 can choose a
half-life for a parameter that only starts drifting in 2006. That is a property of the design, not
a mistake in the search, and it applies to every future arm whose target is non-stationary.

### Predictions, recorded to be scored later

| arm | prediction | P(clears all four gates) |
|---|---|---|
| `dc-decay` | **+0.0000 to +0.0004** (worse) | 10% |
| `dc-gas` | **−0.0010 to −0.0016**, reproducing the recorded −0.0013 | — |
| `dc-gas-decay` | **−0.0015 to −0.0030** (better than `dc-gas`) | 40% |

The asymmetry is the point, and it is a real prediction rather than hedging. For the **static** arm
the tuned split is close to useless: the level moves 730 → 365, which should help a little across a
decade whose scoring rate jumped in 2023-24, and home advantage moves 730 → 1460, which should hurt
across a decade in which it falls 0.094. Those roughly cancel.

For the **dynamic** arm the same numbers are a large improvement. `dc-gas` today fits its level at
**7300 days**, so its home advantage is far staler than production's. Replacing 7300 with 1460 is a
fivefold freshening of exactly the parameter this ledger already named as the arm's outstanding
defect. `dc-gas-decay` should therefore beat `dc-gas`, and that interaction — *does the score-driven
arm only pay off once home advantage stops being dragged along by it?* — is what the factorial was
built to read.

**Parameter prediction**, the kind Arm 9 established as more disciplined than an RPS delta: on the
test span, `dc-gas-decay`'s **home/away split gap is at least halved** against `dc-gas`.

### Sub-analysis, pre-registered

Goal-rate calibration per arm: predicted against actual total, home and away goals, and the
home/away split gap, by season. This is the quantity the arm is actually aimed at — RPS depends on
the *difference* between the two rates and is nearly invariant to a common error in their level.

**The 2023-24 row is the sharpest single test.** The production model ran +16.7% short there,
3.279 goals actual against 2.809 predicted. If a 365-day level memory is doing what it claims, that
bias must fall materially. If it does not, the level split is not working either and the arm is a
null on both axes rather than one.

### One inconsistency, recorded rather than fixed here

`config.yaml` carries `dynamics.half_life_days: 7300`, the tuning-span grid winner. The 2026-08-21
entry adopted **2555** for that parameter on a tuning-span tie-break, and the config was never
moved. `dc-gas-decay` inherits the config value, so both dynamic arms here run at 7300.

Left alone deliberately: changing it would alter the `dc-gas` arm everywhere and orphan every
recorded number for it, which is a separate change with its own consequences. When `dc-gas` is
wired at 2555, this arm's team axis should follow it.

---

## 2026-08-25 — RESULT, per-parameter decay: the best arm this project has measured, rejected by its own family

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                   RPS  log loss   skill  draw res  vs market   vs baseline
dixon-coles        0.2005    0.9718   16.1%   0.00202    +0.0082   (baseline)
dc-decay           0.2008    0.9732   16.0%   0.00227    +0.0085   +0.0003 [-0.0002, +0.0008] P=0.095
dc-gas             0.1991    0.9683   16.7%   0.00188    +0.0068   -0.0013 [-0.0026, -0.0000] P=0.976
dc-gas-decay       0.1989    0.9679   16.8%   0.00180    +0.0063   -0.0016 [-0.0028, -0.0003] P=0.994
```

**Sensitivity span, 2006-07..2015-16, 995 barriers, 3,800 matches:**

```
dc-decay           0.1969   +0.0002 [-0.0002, +0.0006]  P=0.157
dc-gas             0.1963   -0.0004 [-0.0015, +0.0007]  P=0.757
dc-gas-decay       0.1962   -0.0005 [-0.0016, +0.0006]  P=0.806
```

**All three reject.** `dc-decay` fails all four gates. The two dynamic arms pass gates 1, 2 and 4 and
fail on **gate 3**.

```
                   g1    g2    g3    g4     DM p    BH-adjusted (m=3)
dc-decay         FAIL  FAIL  FAIL  FAIL   0.2233         0.223
dc-gas           pass  pass  FAIL  pass   0.0653         0.098
dc-gas-decay     pass  pass  FAIL  pass   0.0207         0.062
```

### `dc-gas-decay` is the best configuration this project has ever measured

RPS **0.1989**, skill **16.8%**, and a market gap of **+0.0063** against the production model's
+0.0082 — the narrowest gap to the closing price any arm has produced. It beats `dc-gas`, which was
the only arm in nine ever to pass, on every column.

And it is rejected, because **its raw DM p of 0.0207 becomes 0.062 once corrected across the family
of three it was run in.** Alone, at m=1, gate 3 is `p <= 0.05` and it would have passed.

That is not a technicality to argue around. It is the correction doing precisely what it was added
for — five days ago, because `dc-copula` passed a two-gate rule it should not have. Two further
points make the rejection the right call rather than bad luck:

* **The pre-commitment is stricter still.** This ledger already bound `dc-gas`'s serial re-scorings
  into one family, and the pre-registration recorded α/4 = 0.0125 for this arm before any number was
  seen. 0.0207 fails that too.
* **The family size was my own choice.** Running the 2x2 factorial is what made m = 3. Running
  `dc-gas-decay` alone would have bought acceptance by testing less.

### The tension this exposes, which is new and generalisable

Two lessons this project learned the hard way now pull against each other.

Arm 3 taught **decompose up front**: it was accepted, then had to be decomposed after the fact at
the cost of a second full walk, and its regime prediction was wrong because nobody had separated the
axes first. Arm 9 taught **control multiplicity**: `dc-copula` cleared both gates on a family of
three and the correction was computed, printed and ignored.

Obey both and you get this. An honest factorial is a larger family, a larger family is a higher bar,
and **the arm is penalised for the rigour of its own design.** A less careful version of this exact
work — one arm, no decomposition — would be in production tonight.

I do not think the rule is wrong. The factorial is what shows `dc-gas-decay` beats `dc-gas` rather
than merely beating the baseline, and that is the claim worth having. But the cost is real and it is
now on the record: **decomposition and multiplicity control are not free of each other**, and an arm
family should be sized deliberately, before the numbers exist, with that trade understood.

### The sub-analysis is where the arm actually delivered

Goal-rate calibration, monthly refits across the test decade, the cadence the original bias
measurement used:

```
arm               total err  home err  away err  split gap
dixon-coles         -2.35%    -1.19%    -3.77%      2.59%
dc-decay            -1.10%    -1.97%    -0.05%      1.92%
dc-gas               1.52%     5.67%    -3.52%      9.20%
dc-gas-decay         1.32%     2.09%     0.39%      1.69%
```

**`dc-gas` carries a 9.20% home/away split gap** — by far the worst of the four, and exactly the
defect the 2026-08-21 entry named when it adopted 2555 and wrote *"home advantage is still stale…
per-parameter decay remains the fix, and remains queued."*

**Per-parameter decay cuts it from 9.20% to 1.69%.** The pre-registered prediction was that the gap
would be *at least halved*; it fell by 82%, and `dc-gas-decay` ends better calibrated on this axis
than the production model itself. The queued fix worked, and it worked on the parameter it was
queued for.

`dc-decay` alone halves the production model's total goal-rate bias (−2.35% → −1.10%) **while being
worse on RPS**. That is the pre-registered thesis demonstrated in one line: per-parameter decay is
aimed at a quantity the acceptance rule does not score.

**The one place the prediction missed.** 2023-24 was named as the sharpest single test — the season
the production model ran 14.2% short. A 365-day level memory moved it to 12.0%, a 15% reduction,
against a prediction that it "must fall materially". It did not. So the level axis is close to a
null and the whole calibration gain here belongs to the home-advantage axis.

### The protocol finding, which may outlast the arm

The tuner, given the window the protocol requires, chose a **longer** home-advantage memory than
production — 1460 against 730 — because home advantage is flat on the tuning span (+0.3215 →
+0.3217 across seven years) and only starts falling afterwards (−0.0648, then −0.0936).

That the tuning span is uninformative here was already on record. What is new is that it is worse
than uninformative: **it points the wrong way, confidently, with an interior optimum and clean
two-cycle convergence.** Nothing measured on 1996-2006 can select a half-life for a parameter that
begins drifting in 2006.

**This project's tuning protocol is structurally blind to era-specific parameters.** Tuning on a
third window is what protects the acceptance instrument, and the price is that it can only choose
values for phenomena that exist in that window. It applies to every future arm whose target is
non-stationary — and the fact that `dc-gas-decay` still came out best *despite* a home-advantage
half-life chosen against the wrong era is the strongest thing that can be said for the mechanism.

### Scoring the predictions

| prediction | outcome |
|---|---|
| `dc-decay` +0.0000 to +0.0004 | **right** — +0.0003 |
| `dc-gas` −0.0010 to −0.0016 | **right** — −0.0013 |
| `dc-gas-decay` −0.0015 to −0.0030 | **right** — −0.0016 |
| `dc-gas-decay` beats `dc-gas` | **right** — −0.0016 against −0.0013, on every column |
| split gap at least halved | **right, and then some** — 9.20% → 1.69% |
| 2023-24 bias falls materially | **wrong** — 14.2% → 12.0% |
| P(all four gates): 10% / 40% | none passed; both failed on gate 3 |

**Three RPS bands out of three, plus both directional calls and the parameter prediction.** The
first time this project has predicted three effect sizes and had all three land inside their stated
intervals. Eight arms scored: four magnitude misses and two direction misses early, then three
consecutive arms where the calibration held.

The one miss is the informative one. I predicted the level axis would fix 2023-24 and it did not,
which says the +16.7% season is not a memory-length problem at all — a shorter memory still cannot
see a shift until after it has happened. Tracking a level *jump* wants a different instrument from
tracking a level *drift*, and this arm only carries the second.

### Production status

Unchanged. `model.seams.decay.enabled` stays `false`.

Three things this leaves in a better place than it found them:

* **`dc-gas`'s outstanding defect is fixed and measured.** Whenever it is wired, the home-advantage
  staleness that entry recorded has a remedy with a number on it.
* **The seam exists and is inert**, so re-running any of this costs a config change.
* **A single-arm re-run is available and is NOT recommended.** `dc-gas-decay` alone would clear all
  four gates on m=1. Doing that after seeing this result would be choosing the family size to
  obtain an acceptance, which is the precise failure the pre-commitment was written to prevent. If
  it is ever re-scored, the family must be fixed before the run and the α/4 pre-commitment honoured.

---

## 2026-08-25 — PRE-REGISTRATION: gating `dc-gas` at 2555, the configuration nobody has scored

*Written before either run. Nothing below is a new measurement; it is the record of what has already
been scored, what has not, and the threshold that binds before a number exists.*

### What is being gated, and why it is not the thing already accepted

`dc-gas` is the only arm in ten to have been accepted, and it is still unwired. The configuration
the project decided to adopt has **never been scored on the test span**:

| scoring | recursion | half-life | test-span delta | DM p |
|---|---|---|---|---|
| original | K=0.03, B=0.99, e=1.0 | 2555 | −0.0019 [−0.0032, −0.0005] | **0.011** |
| retuned | K=0.025, B=0.995, e=1.5 | 7300 | −0.0013 [−0.0026, −0.0000] | **0.065** |
| **retuned** | **K=0.025, B=0.995, e=1.5** | **2555** | **never run** | — |

The two scored rows differ in **both** the recursion and the half-life, so the untested cell is
genuinely unconstrained rather than an interpolation between them.

`config.yaml` has been moved to 2555 to match the adoption decision of 2026-08-21, and stays there
whatever the verdict: a rejected gate means it does not get *wired*, not that 7300 returns. Two
consequences, recorded rather than discovered — it also moves `dc-gas-decay`'s team memory, so
yesterday's factorial numbers for that arm were measured at 7300 and are not reproducible without
this note; and it invalidates the walk cache, so both spans re-walk from scratch.

### The threshold, and the machinery that now enforces it

The pre-commitment of 2026-08-21 binds: `dc-gas`'s three test-span scorings count as **one family
of three, so gate 3's threshold is α/3 = 0.0167**.

That number could not previously be reached by the harness — gate 3 corrects across the arms in one
run, and a single candidate gives m = 1 and α = 0.05. The report would have printed `gate3 pass`
beside a ledger entry recording reject: a multiplicity correction computed, printed and then
overridden in prose, which is the exact failure the four-gate amendment exists to prevent.

`benjamini_hochberg` now takes a `family_size`, `pl compare` takes `--family-size`, and the declared
family lands in the report next to the verdict it produced. **It can only ever tighten** — a family
smaller than the tests supplied raises rather than clamping, because a knob that could loosen a
correction is a knob for buying an acceptance.

This is not a rule change. The rule already says *"survives Benjamini-Hochberg across its own
pre-registered family of arms"*; a serial family is still that family, and the amendment entry named
the missing machinery as a known hole the same day it was written.

### The disclosure that travels with this run

The tie-break that chose 2555 was **not blind**, and said so at the time:

> I knew the test-span ordering before proposing this tie-break, so it is not blind and the ledger
> should say so. […] The criterion was not chosen to favour 2555; it was already in hand, and 2555
> is where it points.

The defence is reasonable — the goal-rate criterion was measured on the *production* model for an
unrelated reason and was already in hand. But it remains true that 2555 was selected knowing the
original recursion had scored better there than the retuned one did at 7300. **A pass here deserves
less credit than a blind one would**, and it is half the reason the α/3 pre-commitment exists.

### Prediction, recorded to be scored later

**DM p between 0.011 and 0.065, and I put ~35% on it clearing 0.0167.**

The tie-break found 2555 and 7300 RPS-identical *on the tuning span* — but that is the window where
home advantage is flat (+0.3215 → +0.3217 across seven years). On the test decade it falls 0.094, so
a shorter level memory should be worth more there than the tuning span could possibly have shown.
That is the mechanism for it to land on the good side, and it is why the run is worth its compute
rather than a formality.

Against it: the retune degraded the test span once already (−0.0019 → −0.0013), and only part of
that is attributable to the half-life. If the recursion change is what cost the margin, 2555 will
not recover it.

**Point estimate −0.0016, and the honest note that a delta of −0.0016 is roughly where DM p lands at
0.02 — just the wrong side of the threshold.** That is the single most likely outcome.

### What a pass does and does not license

Not wiring, today. The 2026-08-21 entry records a prerequisite a passing gate does not clear:

> **The season simulator is untested under `dc-gas`.** It refuses a non-production fit today. Home
> advantage enters all 380 fixtures, so it must be measured there before the simulator ships on it.

Wiring also moves the baseline every future arm is measured against and needs `ADOPTED_SEAMS` and
the seam tests changed in the same commit. A pass ends the *question*; the wiring is its own task.

### Protocol

Sensitivity span first, then the test span with `--against-span` pointing at it — gate 4 is `None`
without it and a run that cannot evaluate it accepts nothing.

```
pl compare --arms dixon-coles,dc-gas --family-size 3 --sensitivity --out gas2555_sens.json
pl compare --arms dixon-coles,dc-gas --family-size 3 --against-span output/gas2555_sens.json \
           --out gas2555_test.json
```

---

## 2026-08-25 — RESULT: `dc-gas` at 2555 is REJECTED, and the pre-commitment never had to bite

**Test span (the gate), 2016-17..2025-26, 3,800 matches over 1,153 barriers:**

```
arm                   RPS  log loss   skill  draw res  vs market   vs baseline
dixon-coles        0.2005    0.9718   16.1%   0.00202    +0.0082   (baseline)
dc-gas             0.1992    0.9682   16.7%   0.00195    +0.0067   -0.0013 [-0.0026, -0.0001] P=0.981
```

**Sensitivity span:** `dc-gas 0.1961  −0.0006 [−0.0016, +0.0005]  P=0.849`.

```
gate1 pass   95% CI excludes 0
gate2 pass   market gap +0.0082 -> +0.0067
gate3 FAIL   DM p 0.0513, BH-adjusted 0.1538 across a declared family of 3 (1 scored here)
gate4 pass   sensitivity P(better) = 0.849
```

**Three of four, and it fails on the multiplicity correction — but not because of it.** The raw DM
p-value is **0.0513**, which is above 0.05 on its own. The pre-committed α/3 = 0.0167 would have
rejected it; it never had to. **`dc-gas` at 2555 fails gate 3 at any family size**, so no argument
about how the family was drawn can rescue it, and none is needed.

That is worth the relief it deserves. The whole apparatus built this morning — `family_size` on the
BH correction, `--family-size` on the CLI — turned out not to decide the verdict. Machinery whose
first live use is to confirm a conclusion reached without it is machinery you can trust the next
time it *is* load-bearing.

### The half-life was never the problem. The retune was.

All three configurations of this arm are now scored on the test span:

| recursion | half-life | delta | DM p | sensitivity P | market gap |
|---|---|---|---|---|---|
| original K=0.03, B=0.99, e=1.0 | 2555 | **−0.0019** | **0.011** | 0.927 | +0.0061 |
| retuned K=0.025, B=0.995, e=1.5 | 7300 | −0.0013 | 0.065 | 0.757 | +0.0068 |
| retuned K=0.025, B=0.995, e=1.5 | **2555** | −0.0013 | 0.0513 | 0.849 | +0.0067 |

Read the bottom two rows against each other: moving the half-life 7300 → 2555 improved the DM
p-value (0.065 → 0.0513), the sensitivity lean (0.757 → 0.849) and the market gap, and left the
point estimate **exactly where it was**. The tie-break was worth making and it bought real
robustness — it just could not buy significance.

Now read the top two rows. **Same half-life, different recursion: −0.0019 at p=0.011 becomes
−0.0013 at p=0.0513.** The entire loss of margin is the recursion retune. Not the memory, which two
entries and a tie-break went looking at, and not the era.

### The dilemma this leaves, stated rather than resolved

The original recursion at 2555 would clear **all four gates** — gate 1 on a CI excluding zero, gate 2
on a market gap of +0.0061, gate 3 at p = 0.011 against the pre-committed 0.0167, gate 4 at P=0.927.

It cannot be chosen. The retune entry said why before any of this was measured:

> Choosing between them on test-span evidence would be selecting a hyperparameter against the
> acceptance instrument, which is the one thing this project forbids outright.

The retuned recursion won the tuning span (0.19806 → 0.19780) by coordinate cycles run to
convergence, with every axis interior. That is the protocol working exactly as designed, and it
selected the configuration that loses on the instrument. **A tuning window can be honest and still
be wrong**, and there is no legitimate move from here that recovers the better arm — reverting to
the original recursion now would be selecting on the test span, and knowing that it would pass is
precisely what makes reverting forbidden rather than merely inadvisable.

This is the second time in two days the tuning span has chosen against the test span: per-parameter
decay's home-advantage axis moved the wrong way because the phenomenon is absent from 1996-2006,
and here the recursion retune improved the tuning window and cost the gate. Different mechanisms,
same shape. The tuning span is 1,303 matches; the test span is 3,800. **A selection made on a third
of the data will sometimes point the wrong way, and the protocol has no way to notice.**

### Scoring the predictions

| prediction | outcome |
|---|---|
| DM p between 0.011 and 0.065 | **right** — 0.0513 |
| ~35% on clearing 0.0167 | it did not; leaning against was correct |
| point estimate −0.0016 | **wrong** — −0.0013, unchanged from 7300 |
| "most likely outcome is a delta near −0.0016 landing just the wrong side" | right in shape, wrong in size |

The miss is instructive. I predicted the half-life move would improve the point estimate and it did
not move it at all — every gain went into the *variance* of the comparison (DM p, sensitivity lean)
rather than its centre. That is what a better-calibrated level memory should do, and I had the
mechanism right while attributing it to the wrong statistic.

### Production status, and the question this closes

Unchanged. `model.seams.dynamics.enabled` stays `false`.

`config.yaml` now carries **2555**, matching the adoption decision of 2026-08-21 and ending the
inconsistency where config and ledger disagreed. It stays there: a rejected gate means the
configuration does not get wired, not that 7300 returns. Note this also moves `dc-gas-decay`'s team
memory, so yesterday's factorial numbers for that arm were measured at 7300 and are not reproducible
without this entry.

**The wiring question is closed.** It has been open since 2026-08-21 and the answer is no: no
configuration of `dc-gas` that this project is permitted to choose passes the four-gate rule. The
arm remains accepted under the two-gate rule in force when it was run — rules are prospective and
that entry stands — and it remains unwired.

Ten arms, one acceptance under a rule that has since been tightened, and nothing in production but
the model that was there at the start. That is not a comfortable sentence to write, and it is the
one the evidence supports.

---

## 2026-08-25 — AMENDMENT: the tuning protocol gains two checks, and one of them does not do what it was built for

The protocol chose against the test span twice in two days, by two different mechanisms, and could
not tell either time. Two checks are added. Applied back to the record, **they catch one of the two
failures and miss the other entirely** — and the miss is the more interesting half.

### The checks

**Rule 1, resolution.** A selection that *moves a shipped value* must beat the value it replaces by
more than this window's own sampling noise, or the incumbent stands. Instrument:
`metrics.paired_delta_clustered` on the tuning-span forecasts of the two configurations, clustered
by season — a half-life change perturbs a whole season coherently, so treating matches as
independent reports an interval several times too narrow, which is the direction that manufactures
resolution.

This does not overturn the point-estimate policy. That policy says attaching CIs to *every grid
point* invites reading significance into a search, and it is right. Rule 1 attaches a CI to nothing;
it makes one comparison — winner against incumbent — and asks a different question: *did this search
resolve anything at all?*

The policy's own answer to selection noise is that "the chosen value earns a full paired comparison
afterwards". That comparison is the gate, and **a gate can only reject an arm, never correct a
selection**: by the time it runs, the value is baked into the arm being judged, the arm is spent,
and its scorings have enlarged the family every future re-scoring must be corrected against.

**Rule 2, stationarity.** A decay half-life may only be selected for a parameter that actually varies
on the tuning window, at a ratio configured in `backtest.tuning_stationarity_ratio`. Not a new idea
— the protocol's own docstring has always said a half-life tuned on 1996-2006 "is only useful for
2016-2026 if the answer does not move". It was simply never asked out loud.

### What the record says when the checks are applied to it

Diagnostic only. No verdict changed and no shipped value moved.

**Per-parameter decay — caught, twice over.** Every axis move the search made is inside the noise:

```
                                  delta        95% CI                        verdict
level 730 -> 365              -0.000051   [-0.000164, +0.000030]        unresolved
home advantage 730 -> 1460    -0.000021   [-0.000065, +0.000013]        unresolved
the shipped split             -0.000059   [-0.000191, +0.000035]        unresolved
```

And Rule 2 refuses both axes independently, before any of that:

```
                 sd (tuning)   sd (test)   ratio
home advantage        0.0117      0.0404    0.29   UNTUNABLE
league level          0.0118      0.0401    0.29   UNTUNABLE
```

**The honest tuned configuration for that arm was no split at all.** Either rule would have said so
before three hours of walks were spent, and the arm would have been recorded as a null on the
evidence rather than on the outcome. Note Rule 2 flags the *level* axis too, which the original
entry did not — the league scoring rate is as flat on this window as home advantage is.

**The `dc-gas` retune — not caught, and not because the check is weak.**

```
original recursion  0.19806      retuned  0.19781
retuned vs original    delta -0.000250   CI [-0.000544, -0.000041]   RESOLVED
```

The retune's margin is **not** inside the noise. It is a genuine, resolvable improvement on the
tuning span. Rule 1 would have waved it through, exactly as the protocol did.

### The finding that matters more than the amendment

I built Rule 1 expecting it to catch the retune. It does not, and that is a real result rather than
a disappointing one.

**The retune was not a selection made on noise. It was a correct selection that does not transfer.**
The retuned recursion genuinely is better on 1996-2006, resolvably so, and genuinely is worse on
2016-2026, by more than twice as much (+0.0006 against −0.00025). Both windows are right about
their own era. No amount of statistical rigour applied to the tuning span can fix a configuration
that is better there and worse where it is judged.

That reframes what happened on 2026-08-19 and what was written about it. The retune entry
diagnosed a flat plateau being over-fitted — *"a more thorough search over a surface that flat is
not extracting more signal, it is being given more opportunity to fit the tuning window's own
noise"* — and concluded *"the defence is not to search less, it is to read a plateau as a plateau."*
That diagnosis is now measurably wrong for the recursion axes. The surface was not flat there and
the search was not fitting noise; it found something real that does not hold twenty years later.

The half-life axis is a different story and the entry was right about *that*: 2555/5475/7300 tie
inside 0.00001, and Rule 1 would refuse to move between them.

### What would catch it, and why nothing here does

An era-transfer failure is only visible from more than one era. The candidates:

* **Require stability across sub-windows of the tuning span.** With 1,303 matches, halving gives
  650 a side — an interval so wide that nothing would ever be resolved. Not usable on this corpus.
* **Check the selection on a second window.** The only other windows are the acceptance instruments,
  and consulting them is the one thing the protocol forbids outright.
* **Prefer era-robust configurations over window-optimal ones.** Coherent, and unimplementable for
  the same reason: robustness across eras cannot be measured without a second era.

So it is recorded as an open problem rather than patched. **With this corpus, a hyperparameter that
is genuinely better on 1996-2006 and genuinely worse on 2016-2026 is not detectable before the gate
runs.** That is a property of having one usable tuning window, not of the search.

### A correction to config, found while measuring

Two comments were factually wrong and are fixed. `backtest.tuning_span` claimed to open in 1996-97
"to leave three seasons of training history behind the first barrier"; and `min_train_matches`
claimed it "only bites if someone points the splitter at the start of the corpus".

**Both are false.** `min_train_matches: 3800` applies to every span, 3,800 E0 matches are not
reached until partway through 2002-03, and the tuning walk's first barrier is **2003-01-11 with ten
seasons behind it**. The nominal ten-season window is a scored walk of **342 barriers over 1,303
matches** — a third of either evaluation span, and the reason its noise floor is where it is.

Loosening `min_train_matches` for the tuning span alone would roughly triple the selection sample
without touching any acceptance instrument. It is not done here, because it is a separate change
that would invalidate every value ever selected on the current window, and because today's
measurements show it would not have saved either failure: one was resolvable already, and the other
is refused by Rule 2 regardless of sample size.

### Status

Prospective, from the next selection onward. **No shipped value moves and no past verdict changes.**
`dc-gas` stays rejected at 2555; the decay seam keeps its tuned values and stays off.

That last point costs something and the reasoning is on the record from before the run: the
resolution check *might* have said the retune was noise, which would have meant the incumbent stood
— and the incumbent is the configuration that clears all four gates. Adopting a rule that restores
the arm I already know passes is what disclosure norms exist to catch. As it turned out the check
said the opposite, so the question was moot; the discipline was worth keeping anyway, because it was
decided before the answer was known.

620 unit tests pass, from 610.

---

## 2026-08-25 — CORRECTION: the tuning instrument was a third of its documented size, and fixing it reverses both findings above

`backtest.tuning_min_train_matches: 1304` is added, and the tuning walk goes from **342 barriers
over 1,303 matches** to **1,018 barriers over 3,800 matches**, opening on 1996-08-17 instead of
2003-01-11.

1,304 is not a number chosen for taste. It is the count of E0 matches through the end of 1995-96, so
it makes the tuning walk open at the start of 1996-97 with three seasons behind it — **which is
exactly what `config.yaml` always claimed the tuning span did.** The scored pool is now 3,800
matches, the same size as either evaluation span.

The instrument that chooses hyperparameters was a third the size of the instrument that judges them,
by accident, for the entire project. Nothing about the span changed: it is the same window, still
disjoint from both evaluation spans. Only how much of it gets scored.

### Every finding from the entry above changes

Both checks re-run on the corrected window, against the identical configurations:

```
                              narrow (1,303)                       corrected (3,800)
dc-gas retune       -0.000250 [-0.000544, -0.000041]   -0.000076 [-0.000250, +0.000120]
                              RESOLVED                            unresolved
level 730 -> 365    -0.000051 [-0.000164, +0.000030]   +0.000072 [-0.000037, +0.000187]
home adv 730 -> 1460 -0.000021 [-0.000065, +0.000013]  +0.000043 [-0.000055, +0.000143]
shipped split       -0.000059 [-0.000191, +0.000035]   +0.000150 [-0.000067, +0.000386]
```

**The `dc-gas` retune is not resolved on the corrected window.** Its confidence interval straddles
zero, and the point estimate falls to a third of what the truncated window reported.

**Every per-parameter decay axis changes sign.** On the corrected window all three are *worse* than
the single memory, not better. The entire split the tuner selected — level 365, home advantage 1460
— was an artefact of scoring only 2003-2006.

### The correction I owe the entry above

That entry concluded, from the narrow window, that the retune *"was not a selection made on noise.
It was a correct selection that does not transfer"*, and used that to declare era-transfer failure
an open problem the amendment could not solve.

**That is wrong.** The retune was a selection made on a third of the available window, and on the
whole of it there is no selection to make. Rule 1 does catch the `dc-gas` failure after all — it
simply could not do so through a broken instrument. What looked like a deep problem about era
transfer was a truncated walk.

Three self-corrections in one day, and this is the one that matters: I diagnosed a hard, possibly
irreducible limitation from a measurement made with an instrument I had *already discovered was
undersized in the same session*, and did not think to re-run the measurement before drawing the
conclusion. The finding about `min_train_matches` and the conclusion about era transfer were
written into the same entry, and the second should have been blocked by the first.

### What still holds

**Rule 2 is unchanged in verdict, and better supported.** Both decay axes remain untunable on this
window, though home advantage is less flat over the full ten seasons than over the last three:

```
                 narrow sd    corrected sd    test sd   ratio (corrected)
home advantage      0.0117          0.0189     0.0404      0.47   UNTUNABLE
league level        0.0118          0.0128     0.0401      0.32   UNTUNABLE
```

Home advantage climbs from 0.29 to 0.47 against a bar of 0.5 — closer, and still short. So the
structural-blindness finding survives the fix: even given its full window, the tuning span sees less
than half the movement in home advantage that the span judging it does.

### What this does NOT do, and the decision it creates

**No shipped value moves and no verdict changes here.** `dc-gas` stays rejected, the decay seam
keeps its tuned values and stays off, and every hyperparameter selected before today stays where it
is.

That is not obviously right, and the reason for caution is the same one recorded before any of this
was measured. This is a *bug fix to the instrument*, not a new rule — the tuning span was always
documented as ten seasons and the code scored three and a half — and a measurement taken with a
broken instrument has a weak claim to standing. The argument for re-selecting is genuinely strong.

But it leads somewhere I already know the answer to. If the recursion selection is re-run on the
corrected instrument, the retune is unresolved, the incumbent stands, and the incumbent is the
configuration that scores −0.0019 at DM p=0.011 — which clears all four gates. **I know that before
proposing the re-run**, which is exactly the situation the disclosure norms in this ledger exist to
flag.

So the route is recorded rather than taken, and it is a legitimate one: **re-run the `dc-gas`
recursion selection on the corrected tuning instrument as a fresh, prospective selection, and
re-gate whatever it returns.** What makes that legitimate is that the selection would be made by a
fixed protocol under a rule adopted before its outcome was known, not by anyone choosing. What makes
it worth pausing over is that I can see where it lands. It is the user's call, not mine, and the
family size will have grown again by the time it is taken.

**Every tuned value in this project was selected on the undersized window**, and the two measured
today both change when the window is corrected. That is a broader re-selection job than any single
arm, and it is not attempted here.

620 unit tests pass.

---

## 2026-08-25 — RE-SELECTION: production's one tuned value, on the repaired instrument

Production has exactly one tuned hyperparameter — `model.decay_half_life_days` — and it was chosen
on the walk we now know scored 1,303 of the 3,800 matches it named. Fixing the instrument and then
continuing to use the old reading is not a fix, so the grid was re-run on the repaired walk: same 12
points, same span, same arm, 1,018 barriers instead of 342.

Everything else the project has tuned belongs to an *arm* — the GBM settings, the context windows,
the elo half-life, the `dc-gas` recursion. Production's baseline rests on this one number, and it is
the number every future arm is measured against, which is why it goes first.

### The grid winner moved

```
   30  0.24269      365  0.20399   <- winner
   60  0.22006      548  0.20426
   90  0.21895      730  0.20434   <- incumbent
  120  0.20717     1095  0.20460
  180  0.20515     1460  0.20498
  240  0.20435     1825  0.20525
```

**365, not 730**, interior to the grid, by 0.000275. The original selection's winner does not
survive its own window being scored in full — which is a third instance of the truncated walk
changing an answer, after the `dc-gas` retune and all three decay axes.

### And the rule refuses the move

```
365 vs incumbent 730    delta -0.000355   95% CI [-0.001220, +0.000557]   UNRESOLVED
```

**730 stands.** Not because it won — it did not — but because the search cannot separate the two.

This is the case Rule 1 was built for, arriving four commits after it was written and pointing the
opposite way to the one I expected. Without it, an honest re-selection would have moved production's
only tuned value onto a margin of 0.000275, and every arm ever scored against the old baseline would
have needed re-running to compare against the new one. The rule's whole claim is that it catches a
bad move *at selection time, where it is still free*. It just did.

### The plateau is now bracketed instead of asserted

Every grid point against the incumbent, clustered by season:

```
    30  +0.038346  [+0.025060, +0.052532]   resolvably worse
    60  +0.015713  [+0.009921, +0.022451]   resolvably worse
    90  +0.014602  [+0.007075, +0.023242]   resolvably worse
   120  +0.002825  [+0.001392, +0.004273]   resolvably worse
   180  +0.000810  [-0.000480, +0.002144]   inseparable
   240  +0.000002  [-0.001062, +0.001090]   inseparable
   365  -0.000355  [-0.001220, +0.000557]   inseparable
   548  -0.000079  [-0.000582, +0.000476]   inseparable
  1095  +0.000260  [-0.000059, +0.000576]   inseparable
  1460  +0.000633  [+0.000072, +0.001163]   resolvably worse
  1825  +0.000911  [+0.000282, +0.001506]   resolvably worse
```

The config has always said to read this value as *"somewhere in 240-1095, not a precise optimum"*.
That was an honest hedge offered without evidence; it now has evidence, and it was very slightly too
narrow. **The plateau is 180-1095, with resolvable walls on both sides.** Five values are
inseparable from 730 and every value outside that band is resolvably worse, in both directions.

A note on reading that table: `selection_is_resolved` is deliberately one-sided — it asks whether a
challenger *beats* the incumbent, so a point that is resolvably worse still returns `resolved=False`.
The rule guards moves, and a move to a worse value is refused for the more obvious reason. The
column above is labelled by the sign of the interval, not by the function's flag, because the flag
alone would read as "nothing here is resolved", which is the opposite of what this grid shows.

### Rule 2 passes it, and the contrast is the point

The half-life governs how fast *team ratings* are forgotten, so the parameter whose movement the
stationarity rule asks about is team strength itself — not home advantage, which is what the
decay-seam diagnostic measured. Movement is the spread of each club's own attack and defence across
refits, over clubs with at least ten refits:

```
                    sd (tuning)   sd (test)   ratio
team ratings             0.0465      0.0500    0.93   TUNABLE
home advantage           0.0189      0.0404    0.47   UNTUNABLE
league level             0.0128      0.0401    0.32   UNTUNABLE
```

**0.93 against a bar of 0.5.** Club strength turns over on 1996-2006 at very nearly the rate it does
on 2016-2026, which is exactly what one would hope and had never been checked. So Rule 2 is not a
rule that refuses everything: it refuses the two axes where the tuning window is genuinely blind and
passes the one where it is not. A check that only ever says no would be worthless, and this is the
first evidence that this one discriminates.

It also settles the status of the number itself. `decay_half_life_days` carries "SELECTED by the
grid", and that label is now earned rather than assumed — the window it was selected on is one the
parameter is entitled to be selected on.

### Outcome

**Nothing ships differently. `decay_half_life_days` stays 730**, and it stays there for a better
reason than it had this morning: not "the grid picked it" — the grid no longer does — but "no value
on the grid is distinguishable from it, and the window is entitled to the question."

The baseline every arm has been measured against is unchanged, so no past comparison needs re-running
on this account. That is the reassurance (a) was run to get, and it was not the guaranteed outcome:
had the move been resolved, every arm in the ledger would have needed re-scoring.

Config's comment is rewritten with the corrected grid, the bracketing intervals, and the
stationarity ratio. The sensitivity-window figures in it are untouched and remain valid — evaluation
walks use `backtest.min_train_matches`, which the repair did not change.

**Still outstanding:** the arm-level tuned values (GBM, context windows, elo half-life, the `dc-gas`
recursion) were all selected on the undersized window too. None of them is in production, so none is
load-bearing today, and re-running them is a per-arm cost to pay when an arm is next touched rather
than a sweep to do now. The `dc-gas` recursion in particular stays where it is, for the reason
recorded two entries above: I know where re-running it lands.

620 unit tests pass.

---

## 2026-08-25 — RESULT, Arm 11: the promotion prior STOPS BEFORE THE GATE, and the rule that stopped it worked

The arm never reached an evaluation span. The resolution rule adopted this morning was run as a
pre-flight, said the tuning window cannot separate this from switching the seam off, and the arm
stopped there. **This is the first time a rule in this project has prevented a walk rather than
explained one afterwards**, and it is worth more than the arm was.

Cost: about forty-five minutes of tuning walks. Cost avoided: two evaluation spans, three hours, and
a permanent slot in the multiplicity family that every future re-scoring would have been corrected
against.

### What was built

One prior — the promoted-club level in log-goal units, estimated per barrier from training rows —
applied at two sites. **Site A, the pin:** clubs the fit could not identify are scored at the prior
instead of at league average, which is the only mechanism that can reach the twelve of thirty
promoted clubs that are not parameters at all. **Site B, the shrink:** a ridge penalty pulling
fitted promoted clubs toward the same prior.

From E0 alone. Arm 8 went after these clubs with real Championship results and failed backwards,
because a pooled fit learns the divisions' gap from clubs that have played in both and those are the
parachute-payment sides. Nothing here reads E1.

### 1. Stationarity: TUNABLE, and the means say why the estimator was built this way

```
                 mean (tuning)   mean (test)   sd tuning   sd test   ratio
prior attack        -0.1649        -0.3210       0.0269     0.0299    0.90   TUNABLE
prior defence       -0.1806        -0.1951       0.0388     0.0440    0.88   TUNABLE
home advantage           --             --       0.0189     0.0404    0.47   UNTUNABLE
league level             --             --       0.0128     0.0401    0.32   UNTUNABLE
```

0.90 and 0.88 against a bar of 0.5. **This is the first parameter measured that the tuning window is
clearly entitled to inform**, and it matters for reading everything below: this arm did not fail
because the window is blind to it.

Now read the *means* rather than the ratios. The promoted-club attack gap is **−0.165 on 1996-2006
and −0.321 on 2016-2026 — it has almost exactly doubled.** That is the drift the multi-tier entry
recorded (−0.219 → −0.352) arriving independently, from a different estimator.

The variation transfers; the level does not. That is precisely the case the design anticipated, and
the reason the prior is estimated at each barrier rather than frozen from the ledger's own
measurements. Hardcoding the −0.30/−0.27 figures was the obvious shortcut, and it would have
calibrated the arm to the wrong era by a factor of two on the window it was tuned on.

### 2. The grid: a real mechanism with a real optimum

The first pass ran monotonically into its own edge and `sweep_verdict` fired the grid-edge rule
automatically — *"the search never bracketed the optimum, so this is a lead to widen the grid on,
not a value to adopt"*. Widened:

```
shrinkage       RPS            shrinkage      RPS
        0   0.20430                   32   0.20379
     0.25   0.20426                   64   0.20391
      0.5   0.20422                  128   0.20405
        1   0.20416                  256   0.20417
        2   0.20406                  512   0.20424
        4   0.20394                 4096   0.20432
        8   0.20382         seam off      0.20434
       16   0.20375  <- winner, interior
```

A clean U, interior optimum at 16, bracketed on both sides. **The two ends are the informative
part.** At 4096 every promoted club is held exactly at the prior, and that scores the baseline — so
*"do not fit promoted clubs at all, use the group mean"* is **false**. The mechanism is genuine
partial shrinkage, not a disguised pin, and the monotone first pass was a bounded grid's view of a
minimum sitting just outside it.

### 3. Rule 1: unresolved, by 6e-5

```
best (shrinkage 16) vs seam OFF    -0.000591   95% CI [-0.001296, +0.000064]   UNRESOLVED
pin only (shrinkage 0) vs seam OFF -0.000043   95% CI [-0.000578, +0.000489]   UNRESOLVED
```

**The interval misses by six parts in a hundred thousand.** That is the whole test of whether a rule
like this is worth having, because a threshold only costs something when it is close, and every
instinct here says "widen the grid once more, it is almost there". The pre-commitment written before
the widened grid ran said otherwise, and it binds: *the grid brackets an interior optimum and rule 1
cannot separate it from the seam being off, so the arm stops.*

**Site A is inert.** The pin moves RPS by 4e-5 — the twelve pinned clubs do not appear often enough
in the scored pool to matter. Whatever this arm is, it is the penalty. That decomposition came free
from scoring `shrinkage = 0` as its own grid point, and it is the answer the two-arm split would
have bought at the price of halving the significance budget.

### Why this is a stop and not a pause

The evaluation spans are 3,800 matches, the same size as the tuning pool that just failed to resolve
−0.00059. Gate 1 asks a different question of different data, but it asks it at the same noise
floor, so a pre-flight that cannot resolve the effect is predicting a gate that cannot either. **That
is what a pre-flight is for** — the rule's own justification was that a gate can only reject an arm,
never correct a selection, and by the time it runs the family has already grown.

The honest summary is not "the promotion prior does not work". The mechanism does exactly what it
was built to do: it moves promoted clubs toward a prior that is measurably better than league
average, it has a clean interior optimum, and it improves the tuning window by −0.00059. **The
finding is that −0.00059 is smaller than this corpus can resolve**, and no amount of further search
changes the size of the effect.

That is a different failure from the decay axes, which were refused because the tuning window could
not see the parameter at all. This one the window sees clearly. There is simply not enough of it.

### Status

`model.seams.promotion.enabled` stays **false**. `shrinkage: 16.0` is recorded in config because it
was measured, marked NOT ADOPTED, and inert while the seam is off — the same treatment the decay
seam's tuned half-lives got.

No evaluation walk was run, so **the multiplicity family is unchanged** and no arm number is spent
in the sense that matters. Eleven arms attempted, one accepted under a rule since tightened, nothing
in production but the model that was there at the start.

**What would change this.** The effect is real and roughly a third of the size gate 1 can currently
detect. It becomes resolvable with either materially more data or a version of the mechanism with a
larger effect — and the obvious candidate is the one deliberately left out of scope here: general
hierarchical shrinkage, which Arms 1 and 6 both pointed at and which touches 100% of fixtures rather
than 28%. The promoted-club prior is the special case; the general case is untested.

640 unit tests pass, from 620.

---

## 2026-08-26 — RESULT, Arm 12: general shrinkage stops too, and the falsifier says why the whole line is closed

The arm stopped before the gate, as arm 11 did, and for two independent reasons either of which
would have been enough. The second one is the finding: **there is no general shrinkage effect on
this corpus. There is a promoted-club effect, and general shrinkage reaches it by accident.**

### The grid

```
strength      RPS                 strength      RPS
       0   0.20434  <- baseline          8   0.20411
    0.25   0.20430                      16   0.20463
     0.5   0.20426                      32   0.20607
       1   0.20420                      64   0.20878
       2   0.20411                     128   0.21248
       4   0.20404  <- winner
```

Interior optimum at 4, no grid-edge warning, and bracketed hard on the upper side — by 128 the
model is 0.008 worse, which is a league flattened into a single team. The mechanism behaves exactly
as designed: on a single real barrier the spread of fitted attack falls monotonically from 0.2966 to
0.1436 across this grid, and `strength = 0` recovers the baseline bit for bit.

### Rule 1: unresolved

```
strength 4 vs 0   delta -0.000303   95% CI [-0.000722, +0.000086]   UNRESOLVED
```

The pre-commitment written into the plan before any number existed — *if the grid brackets an
interior optimum and rule 1 cannot separate it from the baseline, the arm stops* — binds, as it did
for arm 11.

Worth noting the effect is **smaller than arm 11's**, −0.00030 against −0.00059, despite touching
every fixture rather than 28% of them. That inversion is the clue the falsifier then confirms.

### The falsifier fires, and it fires cleanly

Pre-registered before the run: *the gain must not concentrate in `involves_promoted`, because
general shrinkage moves thin-data clubs most and the thin-data clubs are the promoted ones — so this
arm could be arm 11 wearing a different label.*

```
involves_promoted   n=1080   -0.001207
established_only    n=2720   +0.000056
```

**The entire gain is in promoted fixtures. On everything else the arm is fractionally worse.**

These are not a reading of noise: they reconstruct the pooled figure exactly —
`0.284 × (−0.001207) + 0.716 × (+0.000056) = −0.000303`. The decomposition is arithmetic, not
inference.

So the arm is rejected on its own pre-registered terms regardless of the pooled number, and this is
the mirror image of arm 8, which had to prove its gain *was* in the promoted slice and could not.
This one had to prove it was not, and could not either.

### What this closes

Four arms pointed at shrinkage: arm 1's over-parameterisation reading (67 parameters against Elo's
4, equal accuracy), arm 6's European flag moving strength out of the big six, arm 8's overrated
promoted clubs, and the simulator's promoted-club relegation bias. Arms 11 and 12 have now tested
both the special and the general case directly.

**The general case does not exist as a separate effect.** Arm 1's diagnosis — that per-team
parameters are over-parameterised relative to the information available — is *true for the promoted
clubs and false for everyone else*. An established Premier League club at a 730-day memory carries
about 103 effective matches, and its attack and defence are not over-parameterised at all: shrinking
them costs +0.000056. The 67-against-4 comparison was averaging a real problem in a quarter of the
league with no problem at all in the rest.

Arm 6's reading needs amending too, and it is the more interesting correction. Its European flag
genuinely was moving strength out of the six flagged clubs, and that genuinely did help on
2006-2016. But a penalty that shrinks those same clubs directly, tuned to its own optimum, does not
reproduce the gain on 1996-2006. Whatever `rest-euro` was doing on its span, **"shrink the big six"
is not a general recipe** — it worked once, on a decade when the big four were a stable and
over-rated group, which is what that entry said and which this arm now confirms by failing to
generalise it.

### The honest arithmetic on what is left

The promoted-club effect is real, has been measured three ways now, and is consistently about a
thousandth of an RPS point on the fixtures it touches:

```
arm 11, promoted prior, tuned         pooled -0.00059    (promoted-only penalty, correct centre)
arm 12, general shrinkage, tuned      pooled -0.00030    (promoted slice -0.00121)
```

Arm 11 did it better, which is what one would expect: it pulled promoted clubs toward an estimated
promoted level, while this arm drags them toward zero, which is the wrong centre for them but still
better than free-fitting a club with 27 effective matches. **Neither is resolvable on 3,800
matches**, and the evaluation spans are the same size, so neither would clear gate 1.

The remaining route to this effect is not another penalty. It is more data or a larger effect, and
the honest reading is that the effect is roughly a third of what this corpus can detect.

### Status

`model.seams.shrinkage.enabled` stays **false**. `strength: 4.0` is recorded in config as measured
and marked NOT ADOPTED, the same treatment arm 11's `shrinkage: 16.0` and the decay seam's tuned
half-lives got.

No evaluation walk was run, so **the multiplicity family is unchanged**. Twelve arms attempted, one
accepted under a rule since tightened, nothing in production but the model that was there at the
start.

Two arms have now been stopped by the resolution rule before reaching a gate, at a cost of about an
hour each against three hours and a permanent family slot. That is the rule paying for itself twice
in two days, and both times against a mechanism that demonstrably works and simply is not big
enough.

654 unit tests pass, from 640.

---

## 2026-08-26 — PRE-REGISTRATION: the promotion prior, gated against the season simulator

*Written after the tuning span was read and before either evaluation span was touched. Every number
below is either from the tuning window — the third window neither evaluation span sees — or from
measurements already in this ledger.*

### Why the same mechanism gets a second instrument, and why that is not shopping

Arm 11 stopped at the resolution pre-flight: as a **match** forecaster the promoted-club effect is
−0.00059 on 28% of fixtures, about a third of what 3,800 matches can resolve. Arm 12 then showed
there is no separate general-shrinkage effect to find — the whole thing is the promoted clubs.

The mechanism was never wrong. It was too small **for that instrument**. The season simulator is a
different instrument with a much larger error on exactly these clubs:

```
                 mean relegation forecast    actually relegated    Brier (test)
established (170)         0.098                   0.082              0.0464
promoted     (30)         0.446                   0.533              0.1611
```

**Three to four times worse on every window, consistently in one direction.**

The disclosure that has to travel with this: I know this mechanism works, and I am proposing a
second instrument after it failed on the first. What makes it legitimate is that **arm 11's plan
named this exact target before any result existed** — *"secondary, reported not gating: promoted
clubs' preseason relegation forecast should move from 0.446 toward the observed 0.533"*. Promoting
a pre-registered secondary to a primary is defensible; inventing it now would not have been.

**The family is 1.** Arm 11 stopped before touching an evaluation span, so the promotion prior has
never consumed an evaluation scoring. That is precisely what the pre-flight was for, and it is why
this arm starts with a clean family rather than at α/2.

### What is being run

Shrinkage **inherited at 16**, arm 11's tuned value, and deliberately **not re-tuned**. It was
selected on the tuning span against match RPS before any simulator number existed, so for this
instrument it is effectively a blind choice — a stronger position than re-tuning, which would add a
selection this arm does not need and which Rule 1 would then govern.

Both arms share barriers, seeds, specs, questions and the replicate stream. `run_span` gained a
`fit_factory`; only the fit differs. Uncertainty spec is `drift`, the adopted production setting.

### The tuning span, and it is the reason this is worth running

```
                        n     brier            delta        95% CI (clustered by season)
promoted clubs        120   0.2097 -> 0.1777   -0.03200   [-0.06217, -0.00219]
established clubs     680   0.0559 -> 0.0553   -0.00068   [-0.00200, +0.00057]
all clubs             800   0.0790 -> 0.0736   -0.00538   [-0.01065, -0.00037]

calibration      mean forecast          actual
  promoted       0.381 -> 0.441         0.467
  established    0.109 -> 0.099         0.094
```

The promoted-club interval excludes zero on the tuning span — something neither arm 11 nor arm 12
managed on any window — and the forecast closes about **two thirds** of its calibration gap without
moving established clubs anywhere they should not go.

### The gate, declared before the numbers exist

The four-gate acceptance rule governs *match* forecasts and does not apply here; the simulator's own
reports have always carried `acceptance_rule_applies: false`. So the bar is declared explicitly:

1. **Primary.** On the **test span**, promoted clubs' relegation Brier improves with a season-
   clustered 95% CI excluding zero. This is the one test the arm lives or dies on.
2. **Falsifier.** Established clubs must not get worse — their interval must not sit wholly above
   zero. A promoted-club fix bought by damaging the other 85% of club-seasons is not a fix, and
   this is the mirror of arm 12's falsifier, which is what killed it.
3. **Sensitivity.** The same sign on the sensitivity span. A result that reverses across decades is
   an era artefact, which is the failure mode `dc-gas` and the per-parameter decay arms both hit.
4. **Calibration direction.** Promoted clubs' mean relegation forecast must move **toward** 0.533,
   not past it. Overshooting into over-prediction is a different error, not a fix.

All four must hold. Nothing here is graded on the pooled all-clubs figure, because that number is
dominated by the 85% of club-seasons the arm barely touches.

### Prediction, recorded to be scored

**Promoted-club relegation Brier on the test span: −0.015 to −0.030, and I put ~60% on the interval
excluding zero.**

The mechanism is stronger on the test decade than on the tuning one — the promoted-club gap has
roughly doubled since 1996-2006 (−0.165 to −0.321 in log attack), and arm 11 established the prior
tracks that drift because it is estimated per barrier. Against that: the test span has 30 promoted
club-seasons in 10 clusters, and the tuning span's interval only just cleared zero at
[−0.062, −0.0022]. Ten clusters is a small number to ask for significance from, and that is the
whole reason this is 60% and not 85%.

**Mean promoted relegation forecast: 0.446 → about 0.50**, closing roughly two thirds of the gap to
0.533, as it did on the tuning span.

**Established clubs: between −0.002 and 0.000.** Fractionally better or unchanged. If they get
materially worse the falsifier fires and the arm is rejected whatever the promoted column says.

### What a pass does and does not license

It does not wire the seam into the match model. `model.seams.promotion.enabled` governs production
forecasts, which are gated by the four-gate rule, and arm 11 already failed that pre-flight. A pass
here licenses the prior **for the simulator**, which is a separate consumer with its own declared
bar — and any such split has to be visible in config rather than implied, because a model that is
one thing when forecasting a match and another when simulating a season is exactly the kind of
quiet inconsistency this ledger exists to prevent.

---

## 2026-08-26 — RESULT: the promotion prior REJECTS at the simulator gate, and it fixes the calibration while making the forecast worse

One of four declared conditions holds. The arm is rejected, and the reason is the most useful thing
this project has learned about the promoted clubs: **their error is a mean-calibration error, fixing
the mean is not fixing the forecast, and I gated on the wrong quantity.**

### The test span, which is the gate

```
                         n     brier             delta      95% CI (clustered by season)
promoted clubs         120   0.1580 -> 0.1695   +0.01153   [-0.01750, +0.03893]
established clubs      680   0.0460 -> 0.0460   -0.00002   [-0.00253, +0.00244]

calibration       mean forecast      actual
  promoted        0.474 -> 0.523     0.533
  established     0.093 -> 0.084     0.082
```

**The calibration target was hit and the Brier got worse.** The mean promoted forecast closes 83% of
its gap to the observed rate — better than the two thirds predicted — and the promoted-club Brier
moves the wrong way by +0.0115.

### The four conditions, scored

```
1  promoted CI excludes zero on test    FAIL   +0.01153 [-0.01750, +0.03893]: wrong sign, includes zero
2  established clubs not worse          pass   -0.00002
3  sign holds on the sensitivity span   FAIL   sensitivity -0.00815, test +0.01153: they disagree
4  calibration moves toward, no overshoot FAIL sensitivity 0.383 -> 0.434 past an actual of 0.400
```

Condition 4 is worth reading twice. On the sensitivity decade the baseline was *under* by 0.017
(0.383 against 0.400) and the arm pushes it to 0.434 — **it overshoots into over-prediction**. The
same fixed dose of shrinkage that was too small on one decade is too large on another, which is
what a group-level constant does when the group's true level moves.

### Why: the prior moves the wrong clubs

This is the finding, and it took one line to see once the right question was asked:

```
                        n     mean relegation forecast
promoted, RELEGATED    64        0.666 -> 0.688      (+0.022)
promoted, SURVIVED     56        0.254 -> 0.335      (+0.081)
```

**The prior raises the survivors' relegation probability nearly four times as much as it raises the
relegated clubs'.** That is precisely backwards for any proper score.

The mechanism is not mysterious. The penalty pulls hardest on the clubs the likelihood constrains
least, and it pulls every promoted club toward the *same* group mean — so it compresses the promoted
group toward its centre. A promoted club that is genuinely decent sits furthest above that centre
and therefore moves furthest. The clubs heading for relegation are already near the prior and barely
move at all.

Compressing a group toward its mean improves the group's average and destroys the ordering inside
it. Brier rewards both, so it goes the wrong way.

### What I got wrong, stated plainly

The pre-registration's headline evidence was a **mean** gap — 0.446 forecast against 0.533 observed,
Brier three to four times worse than everyone else's — and I built a mechanism that fixes means and
then gated it on a score that also rewards discrimination. The two are different quantities and the
entry that proposed this treated them as one.

The prediction scoring makes the shape of the error exact:

| prediction | outcome |
|---|---|
| promoted Brier −0.015 to −0.030 | **wrong in direction** — +0.0115 |
| ~60% on the interval excluding zero | it did not; the hedge was right, the sign was not |
| mean forecast closes ~two thirds of its gap | **right**, and it closed 83% |
| established between −0.002 and 0.000 | **right** — −0.00002 |

**Both calibration predictions were right and both accuracy predictions were wrong.** That is not a
coincidence; it is the finding restated. The mechanism does exactly what I said it would do to the
mean and the opposite of what I assumed would follow for the score.

A note on the baseline number: the pre-registration quoted the ledger's preseason figure of 0.446,
and the preseason baseline measured here under the `drift` spec is 0.399. The two are different
slices of the same table and the comparison above uses the one actually measured in this run,
scored preseason-only against the pre-registered quantity:

```
preseason only    n=30   brier 0.2853 -> 0.3389   +0.05352   [-0.02014, +0.12237]
                         mean forecast 0.399 -> 0.474, actual 0.533
```

Preseason is where the effect should be largest and it is where the damage is largest too, for the
same reason: the fewer matches played, the less the fit can tell the three promoted clubs apart, and
the more a group-level constant flattens them onto each other.

### The third era-transfer failure, and the pattern is now clear

Tuning −0.032 with an interval excluding zero, sensitivity −0.008, test +0.012. The arm reverses
across decades, which is what `dc-gas`'s retune and the per-parameter decay axes both did. Condition
3 existed for exactly this and fired.

### What is closed and what is not

**The promoted-club problem is not a strength-estimation problem.** Three arms have now attacked it
by adjusting what the model believes a promoted club is worth — arm 8 with Championship data, arm 11
with an estimated prior, arm 12 with general shrinkage — and this entry adds the fourth attempt on a
different instrument. The mean can be fixed. **The ordering cannot, by any of these mechanisms,
because none of them carries information about which promoted club is the good one.**

That information exists and this project does not have it: which promoted side spent money, kept its
manager, kept its squad. It is the same missing input Arm 7 is blocked on, arriving from a different
direction, and it is the honest end of this line.

What remains true and unchanged: promoted clubs' relegation forecasts are badly calibrated in the
mean, by about six points on the test decade. A consumer who needs the *group* rate right rather
than the *ranking* right would be better off with the prior on. Nothing in this project needs that,
so nothing ships.

### Status

`model.seams.promotion.enabled` stays **false**, and the simulator keeps the production fit. No
config value moves. `run_span`'s `fit_factory` stays — it is the machinery for comparing two models
on identical barriers, seeds and replicate streams, it is tested, and the next arm that wants a
simulator gate should not have to build it again.

The family is spent: this is the promotion prior's one evaluation-span scoring. Thirteen arms
attempted, one accepted under a rule since tightened, nothing in production but the model that was
there at the start.

654 unit tests pass.

---

## 2026-08-26 — PRE-REGISTRATION: retuning the GBM on the corrected instrument, and the hazard that comes with it

*Written before any retuning walk was run. The only new number below is the incumbent
configuration's score on the corrected tuning span, measured to size the job.*

### The hazard, first, because it governs everything else

`backtest.tuning_min_train_matches` repaired an instrument that had been **a third of its documented
size for the entire project**. Every rejected arm was tuned on the broken one. That is a real reason
to doubt some rejections — and re-running rejected arms until one passes is a garden of forking
paths, with the additional problem that **I have already seen all of these results.**

So the constraints are set before the first walk:

* **One arm only.** `gbm` was named as the candidate before this was asked for, in the same message
  that named the hazard, and that choice is not revisited now that tuning is under way.
* **A pre-flight gate on the tuning span.** The retuned configuration must beat the incumbent by
  more than the tuning window's own noise, under the resolution rule, clustered by season. **If it
  does not, no evaluation span is touched and the family does not grow** — the same discipline that
  stopped arms 11 and 12, and the reason this can be attempted at all.
* **Declared family growth.** Arm 5 scored `gbm`, `ens-gbm` and `ens-gbm-half` on both evaluation
  spans. A re-scoring does not erase those. If the pre-flight resolves, the gate runs at
  **`--family-size 5`** — the original three plus the two arms a re-scoring would put back on the
  table. That is a tighter bar than Arm 5 itself faced, which is correct: this is the second look.

### Why `gbm` is the defensible candidate

Not because it came closest. It did not — it lost by +0.00055 on the test span and +0.00068 on the
sensitivity span, rejecting on both gates on both decades.

**It is the candidate because its hyperparameters have a measured range six times larger than the
margin it lost by.** The original tuning entry records the spread directly: 31 leaves scores
0.20458 and 800 rounds 0.20206 against the tuned optimum's 0.20101. That is a **0.0036** range on a
rejection of **0.00055**. For every other rejected arm the hyperparameters move the answer by less
than the verdict; for this one a mis-selection is a wholly sufficient explanation of the result.

And this is the arm whose selection the broken instrument would distort most. A half-life is one
scalar with a flat plateau. A tree ensemble's capacity is exactly the quantity that should scale
with how much data the search can see, and the search saw a third of what it named.

### What is being tuned, and the direction that is NOT assumed

Four axes, coordinate descent as before, scored on the `gbm` arm's own walk-forward RPS:

```
                      incumbent   grid
n_estimators                200   50, 100, 200, 400, 800
learning_rate              0.05   0.02, 0.05, 0.1
num_leaves                    5   3, 5, 7, 15, 31
min_data_in_leaf             20   10, 20, 40, 80
```

`num_leaves` and `min_data_in_leaf` first won at a grid edge last time and the grid was extended
downward; both directions are open here.

**The obvious guess is that a bigger scored window supports a bigger model, and that guess may well
be wrong** — worth stating now rather than discovering later. The corrected walk opens at 1996-08-17
instead of 2003-01-11, so it does not merely add barriers, it adds barriers where the tree has *far
less training history behind it*. The instrument may therefore favour a **more** conservative model,
not a less conservative one. Both readings are live and the grid brackets both.

The incumbent configuration scores **0.20472** on the corrected tuning span. That is not comparable
to the 0.20101 in the config comment, which was measured on the narrow window; it is the number the
retune has to beat.

### Prediction, recorded to be scored

**At least one axis moves — 75%.** Selecting four hyperparameters on 342 barriers is a noisy
business and the repaired instrument has already changed two answers elsewhere in this project (the
production half-life's grid winner, and the `dc-gas` retune's verdict).

**The pre-flight resolves — 30%.** Everything measured on this corpus in the last week has come in
below the resolution floor: −0.00059, −0.00030, −0.000303, −0.000591. A hyperparameter retune that
clears a clustered interval would be the first. Against that, this arm's hyperparameter range really
is 0.0036, so unlike the shrinkage arms there is genuinely room for a resolvable move.

**If it does reach the gate, `gbm` still fails — 70%.** A retune would have to find more than
0.00055 of test-span improvement *and* survive a family of five. The honest position is that this is
a check on whether the rejection was safe, not an attempt to overturn it, and the most likely
outcome is a confirmed rejection on a better instrument.

### What a pass would and would not mean

It would not mean Arm 5 was wrong. Arm 5's central finding was structural and is untouched by any
hyperparameter: the **blend weight fitter drives to exactly zero at 91.3% of test-span barriers**,
and the entire ensemble penalty comes from 9.8% of matches where an early fitter working off ~400
resolved forecasts put the weight at 1.0. That is a boundary-solution result about the pooling
instrument, not about the tree. A better GBM might change whether the weight collapses — which
would be a genuinely new finding — but the collapse itself was never a statement about tuning.

---

## 2026-09-21 — RESULT: the retuned GBM fails all four gates, and the retune moved the tuning window and nothing else

The pre-flight resolved, so the gate ran. `gbm` rejects on **all four gates on the test span**, and
the sensitivity decade rejects it harder. The verdict is not the finding — a confirmed rejection was
the 70% outcome and it is what happened. The finding is that a hyperparameter re-selection which
cleared this project's resolution rule, **the first one ever to clear it**, transferred one
hundred-thousandth of an RPS point to the decade it was meant to help.

### The test span, which is the gate

2016-17..2025-26, 1,153 barriers, 3,800 matches, 2,660 of them priced.

```
arm                    RPS  log loss   skill  draw res  vs market   vs baseline
dixon-coles        0.20047    0.9718   16.1%   0.00202   +0.00824   (baseline)
gbm                0.20101    0.9737   15.9%   0.00256   +0.00868   +0.00054 [+0.00000, +0.00111] P=0.025
```

Every P(better) in this entry is a *P(worse)*: the sign is positive on both decades.

### The four gates, scored

```
1  paired delta favourable on test     FAIL   +0.000543 [+0.000000, +0.001108], P(better) 0.025
2  does not degrade vs the market      FAIL   baseline gap +0.008242 -> arm gap +0.008684
3  survives BH across a family of 5    FAIL   adjusted p 0.2504 at alpha 0.05
4  sensitivity does not contradict     FAIL   P(better) there 0.006, against a bar of 0.5
```

Gate 3 earns a line of its own. The raw Diebold-Mariano p-value is **0.0501**, so the arm would have
sat on the alpha boundary with no multiplicity correction at all, and the declared family of five
was never the binding constraint. It is a two-sided test and the sign is against the arm; the
correction is arithmetic applied to something that had already failed.

### The sensitivity span

2006-07..2015-16, 995 barriers, 3,800 matches, **none priced** — gate 2 is NOT EVALUABLE there, as it
is for every arm on this decade.

```
dixon-coles        0.19671
gbm                0.19744   +0.00073 [+0.00015, +0.00130]  P=0.006
```

That run reports `gate3 pass` and it reads wrong at a glance, so it is written down here. BH there is
rejecting the null of *equal forecast accuracy*, on a two-sided p-value, at a family of one because
`--family-size` belongs on the test run. It says the two arms differ. They differ against the arm.

**Addendum, 2026-09-22:** the harness says this itself now — `gate3_reason` carries the direction the
rejection ran, so the ledger is no longer the only place it is recorded (`0eb535f`). The gate's value
is unchanged: narrowing it to one side would be an amendment to the acceptance rule, not a wording fix.

### The retune moved the tuning window and nothing else

This is the entry's reason to exist.

```
                  tuning span        test span            sensitivity span
incumbent            0.20472    0.20102  +0.00055      0.19739  +0.00068
retuned              0.20428    0.20101  +0.00054      0.19744  +0.00073
                    -0.00044   -0.00001               +0.00005  (worse)
```

The tuning-span gain was **resolved** under the rule added on 2026-08-25: −0.000444, 95% CI
[−0.000754, −0.000105], clustered by season. That rule exists to stop a shipped value moving on this
window's own noise, and it had never once said yes. It said yes here, and what it bought on the
decade the arm is judged on is 0.00001 — on the other decade it is negative.

So the resolution check did its job, and its job is narrower than it looked when it was written. It
certifies that **this window can tell two configurations apart**. It says nothing about whether the
difference it resolved is a property of football or a property of 1996-2006, and here it was the
second.

**This is the fourth era-transfer failure**, after `dc-gas`'s retune, the per-parameter decay axes
and the promotion prior. Three of those reversed sign across decades. This one does not reverse, it
simply evaporates — the milder version to read and the more discouraging one to hold, because a
reversal at least says the window measured something real about its own era. Here there was nothing
to transfer.

### What the tree actually bought, since it is not nothing

Murphy decomposition on the test span, baseline -> arm, where reliability is a penalty and
resolution is a credit:

```
          reliability            resolution              brier
draw   0.00016 -> 0.00039   0.00202 -> 0.00256   0.17617 -> 0.17622
home   0.00030 -> 0.00059   0.03327 -> 0.03323   0.21287 -> 0.21333
away   0.00070 -> 0.00056   0.02983 -> 0.02863   0.18806 -> 0.18869
```

**All three Briers are worse**, which is the only summary line that needs defending. Underneath it
the movement is not uniform. `gbm` discriminates draws better by +0.00054 of resolution — against a
standing expectation in this project that nothing moves draw resolution — and hands the whole gain
back by calibrating them worse, draw reliability more than doubling. Away is the mirror image: the
worst-calibrated outcome of the three improves, 0.00070 -> 0.00056, while away resolution falls by
0.00120 and takes the Brier with it. Home resolution is flat to within 0.00004 and home reliability
doubles.

So the tree is not finding nothing. It is finding a little extra draw signal, mis-pricing it, and
losing more on away discrimination than the draw gain is worth. That is one arm's diagnostic on one
decade, it is not a gate, and nothing is built on it.

### Predictions, scored

| prediction | outcome |
|---|---|
| at least one axis moves — 75% | **right** — two moved, `num_leaves` 5 -> 3 and `n_estimators` 200 -> 400 |
| the pre-flight resolves — 30% | **wrong**, and scored wrong when it happened rather than now |
| if it reaches the gate, `gbm` still fails — 70% | **right**, on all four gates |

The one I got wrong is the one that mattered least, and the shape of that is worth naming: I was
wrong about whether the search could resolve anything, and right about whether resolving anything
would help. Those are separate questions and this run separated them cleanly.

### What is closed

Arm 5's structural finding is untouched, exactly as the pre-registration said it would be. This run
scored `gbm` alone, so the blend-weight collapse — exactly zero at 91.3% of test-span barriers, the
whole ensemble penalty arriving from 9.8% of matches — was never re-tested and nothing here speaks
to it.

**The second look is spent.** The hazard that pre-registration opened with was re-running rejected
arms until one passes. One arm was named before the instrument was repaired, one arm was run, and it
failed on a better instrument than the one that rejected it the first time. The rejection was safe.
`gbm` is not revisited again.

### Status

No config value moves. `model.gbm` keeps the re-selected hyperparameters: they are the honest
tuning-span optimum, the arm they belong to is not in production, and nothing in the production path
reads them.

Thirteen arms attempted — this run adds no arm, it re-scores one — one accepted under a rule since
tightened, nothing in production but the model that was there at the start.

654 unit tests pass.

---

## 2026-09-22 — INSTRUMENT: the `draw res` column is grid noise at the magnitudes this ledger prints

The retuned `gbm` gained **+0.00054 of draw resolution** on the test span, against a standing
expectation — recorded at the start of this project and cited as reasoning in Arm 9 — that nothing
moves draw resolution. It was written up yesterday as a lead worth exactly one arm's diagnostic.

Chased, it is not a signal at all. It is an artifact of where ten bin edges happen to fall, and the
useful finding is about the instrument rather than the tree.

### The bin-free checks, which is where a bin-dependent lead should be taken first

```
                            test span                     sensitivity span
draw Brier      0.17617 -> 0.17622  +0.00005      0.18941 -> 0.18946  +0.00006
   clustered CI  [-0.00007, +0.00017] P 0.190      [-0.00014, +0.00024] P 0.272
draw AUC         0.5671 -> 0.5676   +0.0005        0.5595 -> 0.5611   +0.0016
   clustered CI   [-0.0028, +0.0033] P 0.598        [-0.0033, +0.0058] P 0.725
```

Both intervals straddle zero on both decades and the Brier leans the wrong way. Ten seasons, the
honest sample size. There is no draw discrimination difference between these two arms.

### The resolution difference is not stable in the bin count

```
bins      5        10        20        50       100
test   +0.00058  +0.00054  -0.00000  -0.00004  +0.00039
sens   +0.00011  +0.00006  +0.00016  -0.00008  +0.00013
```

It changes sign twice on the test span. A difference in discrimination cannot depend on where the
bin edges are drawn; this one does, so it is not one.

Worth noting separately: the resolution **level** is not a fixed property either. It climbs
monotonically with the bin count for both arms — dixon-coles 0.00174 at 5 bins to 0.00340 at 100,
`gbm` 0.00232 to 0.00379 — which is the ordinary upward bias of a binned estimate as bins get
emptier. Every absolute draw-resolution figure in this ledger is a statement about a 10-bin grid on
3,800 matches, not about a forecaster.

### What I got wrong, stated plainly

I predicted the mechanism before looking and the data refuted it. My reading was that a Dixon-Coles
draw probability is nearly a deterministic function of the two rates and therefore tightly
clustered, while a tree spreads its draw forecasts wider and so fills more bins and books resolution
for the spread. The distributions are near-identical, and `gbm`'s is if anything the **narrower** of
the two:

```
                  sd      p05     p50     p95     max    modal-bin share
dixon-coles     0.0444  0.1547  0.2482  0.3014  0.4004       0.776
gbm             0.0437  0.1591  0.2473  0.3012  0.4005       0.784
```

The real mechanism is duller. **Both** arms put ~78% of matches in a single bin, so a 10-bin
decomposition is reading the ~22% that fall outside it, and which side of an edge those few hundred
matches land on decides the answer. At 20 bins the test-span gap vanishes outright; the
sensitivity span, where there was barely a gap at 10 bins to begin with, wanders instead of
converging, which is the same statement about noise made less tidily.

The binning residuals I flagged first — −0.00035 against +0.00002 on the test span, and nearly equal
on the sensitivity span where the gain was nearly nil — tracked the gain for the same reason, not
because one causes the other. Both are functions of the same grid-placement accident.

### What this does and does not change

**It changes how the `draw res` column should be read.** Eight entries print it. A difference of
~0.0005 between two arms is inside this statistic's grid noise on this corpus and means nothing on
its own.

**It changes no verdict, and that is not luck.** No gate reads resolution: the acceptance rule
scores RPS, gate 2 scores RPS against the market, gate 3 reads a DM p-value on RPS, gate 4 reads
P(better) on RPS. The decomposition has always been a diagnostic here, printed by `pl audit` and
carried in the reports, and the one place draw resolution entered an argument — Arm 9's premise that
a Frank copula is in RPS terms a bet on draw probabilities — used the standing *expectation* as
prior reasoning and never a measured difference. I checked the ledger for a decision resting on one
and did not find any.

**`calibration.py` already knew.** It computes `brier_from_decomposition` beside the direct Brier
and its docstring says reporting both "makes the discretisation visible instead of hiding it". The
JSON carries both. `cmd_audit`'s printed table drops the pair, which is where the visibility was
lost, and that is the one change worth making off the back of this.

### Status

No config value moves and no code changed for this entry. The forecasts these numbers come from are
cached under `output/walk_cache_draw`, so any further sub-analysis of these two arms is seconds
rather than the 37 minutes of walks it took to get them back — which is the case for the cache
module doing exactly what its docstring promises.

662 unit tests pass.

## 2026-09-22 — SCREEN: recalibration is dead on both decades, so the market gap is resolution

Production sits **+0.00824 RPS behind the de-vigged closing line** on the test decade — CI
[+0.00582, +0.01074] on the 2,660 priced matches, an interval nowhere near zero. That gap is either
a calibration defect or a discrimination one, and the two cost wildly different amounts to close. A
calibration defect is a map applied to forecasts already in hand. A discrimination defect needs
information the model does not have, and the base rate for finding some, in this ledger, is one arm
in thirteen.

Nothing in the repo separated them. `_market_block` scores the market on RPS and log loss and never
decomposes it; `calibration_report` runs on arms only. The obvious fix — print the market's Murphy
decomposition beside each arm's — was considered and rejected before it was built, for reasons that
belong here because they will come up again:

* **It is single-span forever.** `n_covered` is 2,660 on the test span and **0** on the sensitivity
  span. Closing odds begin in 2019/20 and no amount of work changes that. Every acceptance claim in
  this project has had to clear two spans; this instrument structurally cannot produce one.
* **Nothing here can put an interval on it.** `paired_delta`, `paired_delta_losses` and
  `paired_delta_clustered` all consume a per-match loss vector — that pairing is exactly what
  resolves 0.002-level differences on a thousand matches. Reliability is a bin-level statistic, not
  a per-match loss, so none of them can be pointed at it.
* Two un-intervalled point estimates of order 0.0003, with binning residuals of the same order
  underneath, is the precise configuration of the entry above this one.

So the question was asked a different way.

### The screen, and what kind of evidence it is

This is a **screen, not an acceptance run**. No gate, no FDR, no registered arm, and nothing below
accepts anything. It is a cheap question asked of data already on disk, to decide whether an
expensive question was worth asking.

Both decades' walk-forward `dixon-coles` forecasts were already cached under
`output/walk_cache_draw`, so no walk was re-run: loading both pools and both forecast arrays takes
eight seconds. Each span is cut at a **date boundary** at its midpoint — no matchday straddles the
cut — the map is fitted on the first half and applied to the second. Strictly forward in time, so
the screen itself cannot leak.

Two maps, both fitted by minimising mean log loss, the proper scoring rule for the thing being
tested:

```
temperature   softmax(log p / T)         1 param    global over/under-confidence
vector        softmax(a * log p + b)     6 params   per-class scale and bias
```

The second rung is there because the audit's reliability figures are not symmetric across outcomes
— home 0.00030, draw 0.00016, away 0.00070 — and temperature scaling is symmetric by construction,
so it cannot fix a class-specific bias even in principle.

### The maps fit, and every gain is overfit

```
                        in-sample d RPS      held-out d RPS
test span
  temperature               -0.00029            +0.00039
  vector                    -0.00052            +0.00081
sensitivity span
  temperature               -0.00012            +0.00018
  vector                    -0.00055            +0.00106
```

The optimiser works: both maps improve both metrics on both spans in-sample, which is what rules out
reading a broken fit as a finding. Then every gain reverses out of sample, and reverses **by more
than it gained**, with near-identical magnitudes on two independent decades. That is the signature
of fitting noise.

### Held out, with intervals

```
test span        hold 2021-08-28 -> 2026-05-24, n=1,880
  raw              RPS 0.20381    log loss 0.98652
  temperature          +0.00039            +0.00134    CI [-0.00019, +0.00098]  P 0.096
  vector               +0.00081            +0.00445    CI [+0.00009, +0.00153]  P 0.015

sensitivity span hold 2011-05-15 -> 2016-05-17, n=1,916
  raw              RPS 0.20229    log loss 0.99211
  temperature          +0.00018            +0.00077    CI [-0.00013, +0.00049]  P 0.125
  vector               +0.00106            +0.00592    CI [+0.00033, +0.00182]  P 0.003
```

Positive is worse; `P` is P(recalibrated better), the bootstrap's one-sided quantity, at `n_boot`
10,000 and seed 20260822. Vector scaling's interval **excludes zero on the worse side on both
decades independently**. This is not a null result. It is a replicated, resolvable loss.

### Three ways out, all closed

**Metric mismatch.** The maps were fitted to minimise log loss and they degrade log loss out of
sample — all four cells positive, and by a wider margin than they degrade RPS. The evaluation
metric is not what is failing them.

**The two decades disagree about what the correction is.** Fitted `a`, home/draw/away:

```
test span         [0.8031  1.4542  1.3005]     b  [-0.4306  +0.2811  +0.1496]
sensitivity span  [0.9212  0.9796  1.2584]     b  [-0.0982  -0.0343  +0.1326]
```

The draw coefficient is 1.45 against 0.98 — one map sharpens draws hard, the other leaves them
alone. Fitted temperature is 0.9013 against 0.9443. A stable miscalibration would produce agreeing
maps; these are each fitting whatever their own half happens to contain.

**Reliability itself gets worse.** On the held-out halves, at 10 bins:

```
                     home      draw      away
test span    raw   0.00044   0.00015   0.00113
             temp  0.00107   0.00040   0.00109
             vec   0.00063   0.00128   0.00263
sens  span   raw   0.00087   0.00016   0.00028
             temp  0.00171   0.00011   0.00058
             vec   0.00201   0.00036   0.00212
```

Ten of the twelve recalibrated cells are worse than raw, and the two exceptions are both
temperature and both improve by under 0.00005. Correcting for a bias that is not there injects
one. These are 10-bin figures on ~1,900 matches and carry the residual the entry above
describes, so they are read here for direction and sign only, which is all they can carry.

### What I got wrong, stated plainly

I argued the away/draw reliability asymmetry — 0.00070 against 0.00016 in the full-span audit —
pointed at a class-specific bias worth a per-class term. It does not replicate. Away reliability is
the **worst** class on the test hold-out at 0.00113 and among the **best** on the sensitivity
hold-out at 0.00028. The asymmetry was a property of the slice I read it off, not of the model, and
the per-class map built to exploit it is the one that did the most damage on both spans.

This is the second time in two days that a decomposition number of order 0.0005 has been read as a
lead and turned out to be noise. The pattern is now specific enough to state as a rule: **a
reliability or resolution difference in this project is not evidence until it survives a second
decade.**

### What this settles, and what it does not

**The market gap is resolution, not calibration.** Dixon-Coles is already as well calibrated as any
fixed reshaping of its own output can make it. There is no headroom there to reclaim.

**The recalibration arm is not worth building.** The production version — a map refitted before
every barrier, nested inside the walk under `assert_no_leakage` — was costed at multiple hours and
is now cancelled. It would face a strictly harder problem than this screen did, refitting on less
data per barrier than the ~1,900 matches that already failed to generalise.

**It sharpens what the rejected arms mean.** They were not failing to exploit an available
calibration gain. There was no calibration gain available. An arm that reshapes forecasts the model
already produces is not a candidate; only an arm that brings information is.

**It does not close these.** A *rolling* recalibration is not strictly refuted, only made
implausible — though the two decades' disagreement about the correction is evidence against it
rather than merely absence of evidence for it. The market's own calibration remains unmeasured and
unmeasurable to the standard this project uses. And the de-vig audit — whether Shin produces
coherent probabilities at all, which is a check on our own instrument rather than a claim about the
market — is untouched and still open.

### Status

No config value moves and no code changed for this entry. The screen was scratch tooling run
against cached forecasts and is not committed; every number above is reproducible from
`output/walk_cache_draw` plus the protocol described here, in under a minute.

## 2026-09-23 — CORRECTION: the sensitivity decade has a market benchmark, and yesterday's entry says it cannot

Yesterday's SCREEN entry rejected a market-decomposition instrument on two grounds. The first one
is wrong. Quoted from it verbatim:

> **It is single-span forever.** `n_covered` is 2,660 on the test span and **0** on the sensitivity
> span. Closing odds begin in 2019/20 and no amount of work changes that. Every acceptance claim in
> this project has had to clear two spans; this instrument structurally cannot produce one.

Every sentence there is true of `avg_closing`. None of it is true of the market. Measured today
against the families **already defined in `odds.py`**, with no new parsing:

```
sensitivity span, n=3,800
  avg_closing        covered      0 (  0.0%)
  betbrain_avg       covered  3,800 (100.0%)   market 0.19332   gap +0.00339
  bet365             covered  3,800 (100.0%)   market 0.19328   gap +0.00343
  william_hill       covered  3,693 ( 97.2%)   market 0.19403   gap +0.00306
  pinnacle_closing   covered  1,520 ( 40.0%)   market 0.19554   gap +0.00464
```

I reasoned from one family to all families. `n_covered` was zero in the report in front of me, and
I wrote down a structural claim about the corpus when what I had was a fact about the benchmark
the gate happens to be configured with.

### What this changes

**Gate 2 on the sensitivity decade is evaluable today**, at 100% coverage, with two independent
families agreeing to within 0.00004. The obstacle is `odds.py`'s refusal to mix settlement timings
in one benchmark — a deliberate and defensible policy, and a different thing entirely from the
absence of data. A separately labelled pre-close gate, reported on the sensitivity span and never
pooled with the closing one, is available whenever this project wants it.

**What it does not change: the instrument stays rejected**, because the second ground still holds
and was always the stronger one. Reliability is a bin-level statistic; `paired_delta`,
`paired_delta_losses` and `paired_delta_clustered` all consume per-match scalar losses, so none of
them can put an interval on it. Two un-intervalled point estimates of order 0.0003 remain the
configuration that produced the draw-resolution error. The conclusion survives; one of its two
legs does not.

### The finding this hands over

`bet365` is priced on 3,800 of 3,800 matches on **both** decades — one family, one settlement
convention, complete coverage at each end. So the decades can be compared like for like, with no
transported penalty and no assumption:

```
bet365, Shin de-vigged, 100% coverage on both spans
  sensitivity 2006-07..2015-16   gap +0.00343   CI [+0.00190, +0.00496]
  test        2016-17..2025-26   gap +0.00648   CI [+0.00461, +0.00840]

  difference  +0.00305   unpaired bootstrap CI [+0.00061, +0.00550]  P 0.993
                         season-clustered  CI [+0.00028, +0.00609]  P 0.983
```

**The model's deficit against the same benchmark has grown by +0.00305 between the two decades**,
and the interval excludes zero even when seasons rather than matches are the resampling unit,
which is the honest choice with ten seasons a side.

Read it carefully, because it is a weaker claim than it looks. The two pools are disjoint, so this
is an unpaired comparison carrying every confound that separates 2006-2016 from 2016-2026: a
different competitive balance, a different bookmaker margin regime — the Premier League overround
roughly halved across this period — and a different `bet365` pricing operation. It says the gap is
bigger now than it was. It does not say the model got worse, and it does not identify what changed.

It also sits oddly beside the within-decade season series, which is noise: seven seasons of test-span
gaps have an observed standard deviation 1.67x what sampling alone predicts, marginal on six degrees
of freedom, non-monotone, with 2025-26 the second-lowest value. Between decades there is a resolved
difference; within a decade there is not a trend. Both can be true and this entry claims only the
first.

### Status

No code, no config, no gate changed. `odds.py` already defines every family used above. The
sensitivity-span pre-close gate is now a decision this project can take rather than a thing it was
told it could not have.



## 2026-09-23 — RESEARCH: the gap is at the literature's floor, and the survivors are two arms and a scraper

A structured survey of the literature, of obtainable data, and of the 202 corpus columns production
does not read. Commissioned to answer one question: **is the +0.00824 RPS gap to the closing line
closeable, and if so by what?**

The programme's honest shape, stated first because it governs how everything below should be read:
roughly sixty candidate mechanisms and sources were considered and three survive. That is a
selection from N, and Benjamini-Hochberg across a family of three does not correct for the
fifty-seven that were discarded. The survivors' priors are correspondingly worse than any
pre-registration will make them look. This is the same error gate 3 exists to prevent, one level up,
and it deserves to be written down rather than assumed away.

**A procedural failure to record.** The design for this programme called for a PRE-REGISTRATION
entry before any agent ran, stating the success criteria and the budget ceiling. I did not write
one. Everything below is therefore reported after the fact, which is exactly the posture this
project's whole apparatus exists to avoid. The findings are what they are, but the discipline was
not applied to the programme itself, and the next one should open with the entry rather than close
with it.

### The instrument, measured rather than assumed

Two arms have died on the resolution floor (Arm 11 at -0.00059, Arm 12 at -0.000303), and the floor
itself had never been measured. It is not one number: it depends on which gate binds and on how
large a family is declared.

Method: take the real per-match dixon-coles loss vector on each span, inject a synthetic improvement
of mean `delta` with the per-match standard deviation actually observed between two real arms
(0.01757, gbm against dixon-coles), and run this project's own gate machinery on the result.

```
                       MDE      gap    share of the gap
  rps   family 1    0.0008   0.0082        9.7%
  rps   family 3    0.0008   0.0082        9.7%
  rps   family 5    0.0008   0.0082        9.7%
  log   family 1    0.0022   0.0243        9.1%
  log   family 3    0.0020   0.0243        8.2%
  log   family 5    0.0026   0.0243       10.7%
```

**The four-gate floor is 0.0008 to 0.0010 RPS**, against 0.00055 for gate 1's bootstrap alone. A
candidate must deliver **roughly a tenth of the entire remaining headroom in a single arm** to be
acceptable. At most a handful of non-overlapping arms fit inside the gap.

A methodological note worth keeping: injecting a *uniform* improvement instead — every match
improving by exactly delta — passes all four gates at 0.0002, the smallest value on the grid, because
zero variance in the improvement makes a paired test trivially powerful. No arm behaves that way.
That model's only value was proving itself useless.

**A recommendation tested and rejected.** Wheatcroft (arXiv:1908.08980) argues on 39,343 English
matches that the ignorance score resolves a model imperfection in fewer matches than RPS, which
would attack the binding constraint at zero data cost. It does not transfer here: as a share of the
gap the two metrics are indistinguishable, and the log column is non-monotone in family size, which
is noise. Keep RPS.

### Where the gap is

Localised against the closing line on the test decade, reconciling exactly to the pooled +0.008242.

```
  established_only   +0.00818  [+0.00531, +0.01109]      involves_promoted  +0.00840  [+0.00362, +0.01314]
  big_six_derby      +0.01283  [+0.00338, +0.02217]      rest_vs_rest       +0.00757  [+0.00387, +0.01124]
  home_favourite     +0.00636  [+0.00342, +0.00934]      away_favourite     +0.01132  [+0.00703, +0.01566]
```

**The gap is uniform, not concentrated.** Promoted and established fixtures are the same number to
within a fifth of a standard error. Four arms were spent on promoted-club mispricing; whatever is
missing, it is not concentrated there.

One asymmetry survives: the model is substantially worse when the **away side is favoured**.
Bringing away-favourite fixtures to the home-favourite gap would improve the pooled figure by
**0.00188**, which is 2.3x the four-gate floor and roughly 23% of the whole gap. Capturing half of
the asymmetry gives 0.00094 and only just clears; a quarter gives 0.00047 and fails. That is the
pre-registration threshold, and it is bounded below by this project's own measurement rather than by
a paper's claim.

Caveat on all of it: roughly twenty group comparisons with no multiplicity correction. These direct
a search; they do not accept anything.

### The literature's answer, which is not the one hoped for

**Pitcan, Y. (2026), arXiv:2608.11505**, "Does a Structural Model Add Anything to the Closing
Price?" — verified directly, not taken on report. Dixon-Coles against Shin de-vigged closing odds on
Serie A, walk-forward, test window 2019-20..2025-26, n=2,660 by the same arithmetic that gives this
project 7 x 380.

```
  Serie A   model 0.1972    market 0.1905    gap +0.0067   CI [0.0046, 0.0088]
  here      model 0.20501   market 0.19676   gap +0.00824  CI [0.00582, 0.01074]
```

Overlapping intervals, and it independently reproduces **three** results this ledger already holds:
the log-pool weight on the structural model collapses to exactly 0.000 against the market; a
shots-on-target model earns 0.35 weight against the goals model but 0.00 against the market; and the
diagnosis is that "the market's advantage is discrimination rather than honesty", calibration slope
0.995 for the model against 1.103 for the market.

That third one retrospectively explains yesterday's screen. **The model is better calibrated than
the market and less sharp.** Recalibration was structurally incapable of closing a sharpness
deficit — the screen did not merely fail, it could not have succeeded, and the literature says so
independently.

No peer-reviewed demonstration was found of a goals-only public-data model reaching parity with
de-vigged closing odds on a multi-season out-of-sample test. Every documented case of parity is one
of two things: **the market is an input** (a market-calibrated AFT model reaches 0.183 against
Betfair's 0.185, its authors conceding "calibration to market prices is the dominant driver"), or
**non-public information is added** (Constantinou & Fenton's pi-football reached parity only after
subjective team-news inputs; the objective-data-only version did not).

The thirteen refuted arms are not thirteen failures of execution. The gap is approximately the
documented floor for this class of model.

### Lines closed by this programme

**Half-time goals.** 92.8% covered from 1995, 100% on both evaluation decades, never touched by any
arm — and flagged in the programme's own plan as the standout lead. It is dead, and provably so
rather than merely unresolvable. A team-season's share of goals scored in the first half has
observed variance 0.00486 against a pure-binomial null of 0.00522: **excess variance is negative**,
permutation p = 0.881. Disattenuated correlation between a team's first- and second-half scoring
rates is 1.03. It is one parameter with noise, not two. Incremental RPS over DC-plus-trailing-form
is +0.00011 on test and +0.00043 on sensitivity — both on the wrong side of zero. There is also no
"this club holds a lead" trait: the club-level odd-versus-even-season correlation of the
lead-holding residual is **-0.311**.

**Referee as a 1X2 feature.** 165 referees, 100% coverage on both decades. Between-referee variance
in home-win residual is 0.00082 against a permutation null of 0.00114 — **below chance**, p = 0.850.
The detection limit of the design is a between-referee SD of 0.0232 in home-win probability, worth
about 0.00027 RPS. Even the largest effect the corpus could be hiding is half the floor. Dead, and
the corpus can prove it rather than merely fail to find it.

**Parsing the Asian-handicap and over/under columns into market families.** They do not reach
further back than the 1X2 families already parsed (`william_hill` 2000-08-19, `bet365` 2002-08-17,
against the earliest AH at 2003-08-16), they add no sensitivity-span coverage over families already
at 100%, and a de-vigged AH+OU inversion is **not sharper** than the direct 1X2 it would replace
(0.17970 against 0.17937 on the 1,190 half-ball matches where the comparison is clean).

**The backward xG gap.** Shot coordinates in the European Soccer Database are 0.0% populated for
2008-09 through 2013-14 and 99.9% for 2014-15 and 2015-16 — the earliest free shot-location data
merely overlaps the Understat mirror already held. No free per-match xG or shot-location series
exists for 2006-2016. Since gate 4 needs the sensitivity decade and xG begins in 2015, the binding
constraint was always the backward gap, not the forward one the 2026-08-21 survey chased. Record it
as settled rather than re-surveyed; the forward gap remains an operational limit on `pl predict` and
is not a lead.

**Transfermarkt, and a trap worth recording.** ToS 11.1 prohibits automated collection *and*
prohibits use for machine learning specifically, with the Section 44b UrhG text-and-data-mining
exception expressly reserved. Its robots.txt is permissive (`Allow: /`), which is the trap: the
terms govern. Separately, the CC0-labelled `transfermarkt-datasets` mirror advertises transfers from
1993, and the range is real while the *density* is not — 13 rows touch nine of the largest clubs in
the world in 2006 against 356 in 2024, because it holds only the career histories of currently
profiled players and thins backwards as they retire out. Net spend computed from it for 2006 would
be near zero for every club and would look like a signal. **This is the FPL collection-era failure
in a new disguise**, and it fails quietly.

### What survives

**1. Shots on target as a trailing-form regressor.** The strongest measured candidate.

```
  test  -0.00100  CI [-0.00167, -0.00028]   (excludes zero, both window lengths)
  sens  -0.00068 to -0.00098   P(better) 0.91-0.97
```

Two to three times the floor on both decades, same sign at K=20 and K=38, measured against the
honest control of DC plus trailing full-time goal form rather than against raw DC. The mechanism is
distinct from the refuted `dc+sot` arm: that pooled shots on target as a second observation channel
**inside the likelihood**, forcing shots and goals to share one latent strength. As an external
regressor **on top of** goal-based strength it is not constrained that way, and the earlier null does
not cover it.

Underlying it, the literature's claim quantified on this corpus: a shot differential carries a
signal-to-noise ratio of 0.247 per match against 0.131 for goals, reaching a given rating precision
in **16 matches rather than 31**.

Three cautions, all of which belong in the pre-registration. The measurement is a stacked logit over
DC probabilities using raw unadjusted counts, which could be a floor or a ceiling. Shots win at K=5
to K=10 and **lose** at K=38, which says the gain lives in the short-memory regime — the same place a
shorter half-life lives, and this proxy cannot separate the two. And roughly nine feature sets across
two windows and two spans were tried, so **gate 3 is the binding constraint, not gate 1**; the
sensitivity-span result at P around 0.97 uncorrected very likely does not survive BH.

**2. Strength-dependent home advantage.** One interaction parameter: home advantage as a function of
the already-estimated strength differential, not twenty free per-club parameters. It addresses the
away-favourite asymmetry directly, since an away-favourite fixture is by construction a weak home
side against a strong away side, and a single global `h` would systematically under-credit the home
side there if home advantage is larger for weaker teams. Goals and team identity only, so both
decades trivially. Not covered by the refuted home-advantage arms, which tested a time trend and
empty stadiums. The literature is **contested on the direction** of the interaction, which makes it a
test rather than an assumption. Headroom bounded below at 0.00188 by this project's own partition.

Note the tension with Arm 12, which should be argued in the pre-registration rather than waved at:
twenty free per-club home advantages is the setting where "there is no general shrinkage effect on
this corpus" predicts failure. The one-parameter interaction is the construction that avoids it.

**3. Lineups, back to 2006 — the Arm 7 blocker may be breakable.** `11v11.com` carries confirmed
starting XIs, the manager of each club on the date, referee, venue and attendance for English
top-flight matches, verified at both ends of the evaluation window under one schema. It is the only
Target-1 candidate found that reaches 2006. This matters because the literature says the only two
routes to parity are to consume the market or to add team news the market already contains, and this
is a source for the second.

**It is not actionable as it stands, and the constraint is not technical.** The site's terms permit
download "for your own personal use only" and separately forbid users to "create derivative works,
or in any way exploit, any of the content". Whether a derived feature table for a private model is
permitted personal use or a prohibited derivative work is genuinely ambiguous, and it is a decision
for the project's owner rather than for a research programme. Nothing was scraped. The honest first
step is a licence enquiry to AFS, who do licence commercially.

Also standing: `PhysioRoom` injury tables via the Internet Archive, continuously from 2005, content
complete on every capture with only the capture cadence varying — a materially milder defect than
the FPL flags, whose *meaning* drifted. And per-club transfer spend from Wikipedia's transfer-list
series back to 2002-03, CC BY-SA, machine-readable via `{{ntsh}}` sort keys, with roughly 20% of
rows "Undisclosed" and not missing at random.

### What I got wrong, stated plainly

**Half-time goals were my own flagged standout** and they are dead, with the variance component that
would have to exist measured at zero. I promoted them on coverage — 92.8%, both decades, untouched —
without asking whether the quantity had any team-specific variance to estimate. Coverage is not
signal, and I had the corpus in front of me the whole time.

**I told the user the decade-over-decade gap had "nearly doubled", then that overlapping intervals
made that too strong, then that it was resolved after all.** The first statement was right, the
second was the overlapping-confidence-interval fallacy, and only the third was properly tested. Two
intervals that overlap can still differ; the comparison belongs on the difference, not on the pair.

**I reasoned from one odds family to all of them** and committed a structural claim about the corpus
that was a fact about a configuration choice. That has its own CORRECTION entry above.

**The programme ran without its pre-registration**, as recorded at the top.

### Status

No config value moves, no code changed, no arm registered. `NOTES.md` is the only file this work
touches. Three agents, roughly sixty candidates considered, three surviving, and the honest summary
of the literature is that this project's remaining headroom is not in the goals pipe.

## 2026-09-23 — CORRECTION: the research entry counts one source twice and credits the wrong verification

Yesterday's RESEARCH entry presents Pitcan (2026) as an external finding the literature survey
turned up, and says of it:

> **Pitcan, Y. (2026), arXiv:2608.11505** ... verified directly, not taken on report.
> [...] Overlapping intervals, and it independently reproduces **three** results this ledger
> already holds

Both halves of that are wrong, and they are wrong in a way that inflates the evidence.

### Pitcan is not an external finding. It is a foundational reference of this project

`pl reproduce --paper pitcan2026` has existed since **2026-08-17**, six days after the preprint was
submitted. The entry recording it sits at line 711 of this file. That reproduction fetched the
paper's HTML, transcribed §§4, 5.1-5.5 and 6.3-6.4 rather than reconstructing from the abstract,
implemented the specification on Premier League data, and reproduced **three of four pool weights
exactly**, establishing that the zero weight is a genuine boundary rather than an optimiser
stopping early. There is also a `Correction 2 - Pitcan (2026) is load-bearing and was unverified`
near the top of this ledger, and the name appears at lines 72, 97, 170, 512, 1036, 1189, 1235,
1309, 1360 and 1388.

So the survey did not find a replication. It rediscovered a reference this project had already
verified computationally a month earlier, and by a much stronger method than the one I used.

### "Verified directly" credits the wrong work

What I did was fetch the arXiv abstract page and confirm the headline numbers matched what a
subagent reported. What already existed in the repository was a full reimplementation scored on
this corpus. Calling mine "verified directly, not taken on report" claims the stronger position
while having done the weaker thing, in a repository that contained the stronger thing.

I had also listed `pl reproduce` among the commands earlier in the same session and did not connect
it. The briefing I gave the literature agent described the closed arms in detail and never
mentioned that the project has a `reproduce` module, so the agent could not have known. That is a
briefing failure, not an agent failure.

### What this actually costs: the evidence is one source, not two

The damaging sentence is "it independently reproduces three results this ledger already holds".
The causation runs the other way for at least part of that list. The pooling-weight-zero result and
the shots-channel result are in this ledger **because** Pitcan was reproduced here and Arm 4 was
designed against it (lines 1189, 1235, 1309). Presenting them as independent corroboration counts
one source twice.

**Corrected position.** That a goals-only public-data model sits at roughly this distance from the
closing line rests on: one preprint, un-peer-reviewed, about a different league, whose central
result is a boundary solution — already reproduced here on our own corpus, which is real and
substantial evidence — **plus** the survey's failure to find any counterexample in the peer-reviewed
literature. Those are two different kinds of support, and the second is an absence rather than a
finding. It is not two independent replications, and yesterday's entry reads as though it were.

### What survives unchanged

The conclusion. The gap is still approximately the documented floor for this class of model, the
model is still better calibrated than the market and less sharp, and recalibration still could not
have succeeded. The August reproduction supports all of that more firmly than the survey did. What
changes is how much independent weight sits behind it, and who did the verifying.

The rest of yesterday's entry stands: the measured four-gate floor, the gap localisation, the five
closed lines and the three survivors were all produced by this programme and none of them depend on
Pitcan.

### Status

No code, no config. Found while auditing an unrecognised filename in a test run --
`tests/test_reproduce_pitcan2026.py` scrolled past, I did not recognise it, and checking rather
than assuming is what surfaced this.

## 2026-09-23 — PRE-REGISTRATION: the two survivors of the research programme, as a family of two

Written before any code, which is the thing the research programme itself failed to do and was
corrected for earlier today. Declaring the family, the bars and the falsifiers now is what stops
the results being read backwards later.

### The family: two arms, declared

**`dc+sot-form`** — shots on target as a trailing-form regressor on top of goal-based strength.
**`dc+ha-strength`** — home advantage as a function of the fitted strength differential.

`--family-size 2`. Not three, not five. The measured four-gate MDE is 0.0004 at family 1, 0.0008 at
family 3 and 0.0010 at family 5; the candidate effect measured for `dc+sot-form` is -0.00100 on the
test decade and -0.00068 to -0.00098 on the sensitivity decade, so a declared family of 3 leaves it
marginal on the second span and a family of 5 puts it under the floor before it runs. There are
exactly two survivors, so a third slot would raise the bar in exchange for nothing. The declaration
can only ever tighten, so it is made once, here.

### The selection burden, stated rather than assumed

These two were chosen from roughly sixty candidate mechanisms and sources, and `dc+sot-form`
specifically emerged from a screen that tried about nine feature sets across two trailing windows
and two spans. Benjamini-Hochberg across a family of two corrects for the two arms actually run. It
does **not** correct for the fifty-eight that were discarded or for the nine-way feature search.

The screen's feature sets are not counted into the family because they were a screen and not arms —
the same distinction this ledger already draws for Arms 11 and 12, which were stopped before a gate
and never spent a slot. But a reader should treat a bare pass here as weaker than a bare pass from a
cold pre-registration, and this paragraph exists so that judgement is available to them.

### Arm 1: `dc+sot-form`

**Hypothesis.** A shot-on-target differential estimates current team strength with less noise than a
goal differential does, so a trailing-form regressor built from shots on target carries information
about the next match that the goal-based fit has not yet absorbed.

**Mechanism.** Measured on this corpus: a shot differential carries a signal-to-noise ratio of 0.247
per match against 0.131 for goals, reaching a given rating precision in 16 matches rather than 31.

**Distinction from the refuted arm.** Arm 4 (`dc+sot`) pooled shots on target as a second
observation channel **inside the likelihood**, which forces shots and goals to share one latent
strength, and was null at +0.00003. This uses shots as an external regressor **on top of** the
goal-based strength, where no such constraint applies. The earlier null does not cover this
construction.

**Pre-registered bar.** The four gates, unchanged, at `--family-size 2`.

**Falsifier — and it runs first.** Shots win at trailing windows of 5 to 10 matches and **lose** at
38. That is the signature of recency rather than of shot information, and the shipped 730-day
half-life is weakest exactly there. So: **if refitting the half-life on the tuning span absorbs the
gain, the mechanism is recency and not shots, and the arm is withdrawn** whatever its RPS does.

This is a pre-flight, not a gate, and it costs one tuning-span sweep against the ~33 minutes plus a
permanent family slot that a full gate run costs. `sweep_half_life` and `selection_is_resolved`
already exist for exactly this.

**Outcomes.**
* **FALSIFIER FIRES** — the gain is the 730-day half-life being too long, not shots. That closes the
  shots-as-form line and hands over a live hyperparameter question, which is the more valuable of
  the two results and the cheaper to act on.
* **PASS** — shot counts carry strength information goals do not, and the 2000-08-19 count block
  becomes a live input after twenty-six years of sitting unread.
* **NULL** — the stacked-logit screen overstated it, which would say the proxy is not a safe way to
  size a candidate and would put every future screen of that shape in doubt.
* **UNRESOLVED** — the effect is real and under the floor, joining Arms 11 and 12. Distinct from
  NULL: no measurement was made.

### Arm 2: `dc+ha-strength`

**Hypothesis.** Home advantage is not constant across teams; it varies with team strength. A single
global `h` therefore mis-prices fixtures where the two sides are far apart.

**Mechanism.** An away-favourite fixture is by construction a weak home side against a strong away
side. If home advantage is larger for weaker home teams, a global `h` under-credits the home side in
exactly those fixtures. The diagnostic says that is where the model is worst: away-favourite
fixtures sit at +0.01132 against the closing line, home-favourite at +0.00636.

**Distinction from the refuted arms.** Arm 2 tested a **time trend** and an **empty-stadium**
indicator. Neither tested whether home advantage varies **across teams**. The literature is
contested on the direction of the interaction, which makes this an estimate rather than an
assumption.

**Distinction from the closed shrinkage line.** Twenty free per-club home advantages is the setting
where "there is no general shrinkage effect on this corpus" predicts failure, and with roughly 19
home matches per club per season it is also the setting where the standard error swamps the effect.
This arm is **one interaction parameter** on the already-fitted strength differential, not twenty
free parameters, and that is the whole reason it is not Arm 12 again.

**Pre-registered bar.** The four gates at `--family-size 2`, plus an arm-specific threshold. The
asymmetry is worth 0.00188 pooled if it closes entirely. At a declared family of two the floor sits
near 0.0006, so **the arm must capture roughly a third of the asymmetry** to be acceptable. Capturing
a quarter yields 0.00047 and fails.

**Falsifier.** If the gain does not concentrate in `slice_favourite == away_favourite`, the mechanism
is not the claimed one and the arm is withdrawn even on a passing RPS. This is Arm 12's falsifier
shape, which fired cleanly and closed a whole line, and it is the reason that arm was worth running.

**Outcomes.**
* **PASS** — home advantage is heterogeneous in team strength, and the one diagnostic asymmetry this
  project has found is a real mis-specification.
* **NULL** — the asymmetry is not home advantage, and the +0.00496 of structure between the two
  halves needs a different explanation.
* **FALSIFIER FIRES** — an RPS gain from somewhere other than away-favourite fixtures means the
  interaction is absorbing something else, most likely a strength-scale artefact, and the reading of
  the diagnostic is wrong.

### Sequence and cost

```
1. half-life absorption pre-flight, tuning span          ~45 min   can kill Arm 1
2. if Arm 1 survives: implement, then tuning-span pre-flight
3. gate both arms, --family-size 2, both spans           ~33 min each
```

No arm reaches an evaluation span before its tuning-span resolution check. That rule has now saved
this project two three-hour walks and two permanent family slots.

### What would make this whole family not worth running

Stated now so it cannot be rationalised later. The research programme's own conclusion is that the
gap is approximately the documented floor for a goals-only public-data model, and the only routes to
parity in the literature are to consume the market or to add team news. **Both arms are therefore
expected to fail.** They are worth running because each is cheap, each has a falsifier that closes a
line whichever way it goes, and neither has been tested. They are not worth running twice, and they
are not worth a third arm.

### Status

No code yet. `--family-size 2` is the declaration; nothing below it can be loosened.

## 2026-09-23 — PRE-FLIGHT: the shots falsifier does not fire, and `dc+sot-form` proceeds

The pre-registration written earlier today gave `dc+sot-form` a falsifier that runs before the arm
is built: shots beat goals at trailing windows of 5-10 matches and lose at 38, which is the
signature of recency rather than shot information, so **if refitting the half-life absorbs the gain,
the mechanism is not the claimed one and the arm is withdrawn**. It ran. It did not fire.

### First, the effect was re-derived rather than inherited

The -0.00100 in the pre-registration came from a subagent's screen. Taking a reported number and
calling it verified is the error corrected this morning over Pitcan, so the construction was rebuilt
from the cached walk-forward forecasts and the corpus: a multinomial stack on the dixon-coles log
odds, refit each season on strictly earlier seasons, with trailing-20 differentials built only from
prior matches, controlling against DC **plus trailing full-time goal form** rather than against raw
DC.

```
                    DC + goal form   + SoT form       delta            95% CI          P
test span              0.20266        0.20141      -0.00125   [-0.00205, -0.00043]   0.999
sensitivity span       0.19894        0.19801      -0.00093   [-0.00171, -0.00016]   0.992
```

Both intervals exclude zero. Slightly stronger than reported: the screen had the sensitivity span
at P 0.91-0.97 with the interval straddling zero.

Note what the control already contains. Trailing **goal** form at the same K=20 window is in the
baseline, so this is not generic recency — it is information a goal differential over an identical
window does not carry.

### The half-life sweep reproduces 2026-08-25 exactly

```
   30  0.24269      365  0.20399   <- winner
   60  0.22006      548  0.20426
   90  0.21895      730  0.20434   <- incumbent
  120  0.20717     1095  0.20460
```

Same winner, same margin of 0.000275, interior to the grid. The re-selection entry of 2026-08-25
already tested this move and Rule 1 refused it as UNRESOLVED at delta -0.000355, CI [-0.001220,
+0.000557]. Nothing new; the instrument reproduces.

That alone is a strong magnitude argument. The half-life axis's best available move is 0.000355 and
cannot be resolved from zero, while the shots effect is 0.00125 and is resolved on two decades. An
axis that cannot produce a resolved gain of any size is unlikely to be the source of one three and a
half times larger.

### But it was measured, not argued

Dixon-Coles refit at 365 days on both evaluation spans, the same stack rebuilt on each base:

```
                      base 730d (shipped)                 base 365d (grid winner)
test span         -0.00125 [-0.00205, -0.00043]      -0.00135 [-0.00230, -0.00039]
sensitivity span  -0.00093 [-0.00171, -0.00016]      -0.00102 [-0.00184, -0.00020]
```

**Giving the base the shorter memory does not absorb the gain. It slightly enlarges it**, on both
decades, with all four intervals excluding zero. The falsifier holds.

### An observation that must not become a selection

```
raw dixon-coles   test span   730d 0.20047   365d 0.19940   -0.00107
                  sens span   730d 0.19671   365d 0.19670   -0.00001
```

A 0.00107 improvement on the test span from a one-line config change is exactly the temptation the
tuning protocol exists to refuse. It is not available: selecting a hyperparameter on the acceptance
instrument is the thing the separate tuning span is for, and that span returned UNRESOLVED.

The sensitivity span settles it independently anyway — the same change is worth 0.00001 there. A
gain that appears on one decade and vanishes on the other is what an unresolved plateau looks like
from the inside, and it is a cleaner demonstration of why Rule 1 exists than the rule's own
founding case.

### Status

`dc+sot-form` proceeds to implementation under the pre-registration, family size 2. No config value
moves; 730 stands. The refits live in the session scratchpad and not in `output/walk_cache*`, so the
project's cache is untouched and still fingerprinted on the shipped configuration.

Recorded because it is the second time today that work was re-derived which the ledger already
held — Pitcan this morning, this sweep now — and in both cases the existing version was the better
one. The ledger is 6,700 lines and is being treated as a reference when it should be read first.

## 2026-09-23 — FIX: `ht_result` was an ingest bug, not a source gap, and is now populated

The unused-data survey found `ht_result` declared in `data/schema.py` and populated on zero rows,
and filed it as a gap on the source's side. It was not. `read_season` ran every column of the
half-time group through `pd.to_numeric(..., errors="coerce")`, and `HTR` is a letter. Every `H`,
`D` and `A` became NaN without a warning, on every row of every season.

Before tightening anything, the raw files were audited directly: across the 136 cached season files,
56,539 rows carry both `HTR` and half-time goals, every code is `H`/`D`/`A`, and **not one** row
disagrees with its own `HTHG`/`HTAG`. So the half-time code is now held to the same check as `FTR`
— valid codes, agreement with its goals — through one loop over `RESULT_CODE_COLUMNS` rather than a
second copy of the check.

```
                      before   after
ht_result, all divs        0   56,539   (= rows with half-time goals, row for row)
ht_result, E0              0   11,830   92.8%, from 1995-08-19
```

Three unit tests, each confirmed to fail against the old ingest; `test_real_corpus_loads` now
asserts the code is present exactly where the goals are. No arm reads the column, and the walk-cache
fingerprint hashes only the pool's identity columns, so no cached forecast moves.

What this does **not** do is make half-time data an arm. The column is redundant with the half-time
goals, which were already populated and are the input any half-time arm would actually use.

## 2026-09-23 — PRE-FLIGHT: `dc+ha-strength` is withdrawn, because the direction is wrong

The pre-registration's mechanism for the second arm is directional: a global `h` **under-credits
the home side when it is the underdog**, because home advantage is larger for weaker home teams, and
that is why away-favourite fixtures trail the closing line by +0.01132 against +0.00636 for home
favourites. That claim was checked before any seam was written, two ways, on each decade separately.

### A — does dixon-coles under-credit home underdogs out of sample?

On the cached walk forecasts (loaded by fingerprint from `output/walk_cache_draw`, nothing refit),
residual `r = (1[H] − 1[A]) − (pH − pA)` against the model's own differential `d = pH − pA`. The
claim predicts `r > 0` where `d < 0` and a negative slope.

```
                                   sensitivity 2006-16            test 2016-26
residual, away favourites (d<0)   +0.0137 [-0.0347, +0.0620]   -0.0079 [-0.0512, +0.0363]
slope of r on d                   +0.0170 [-0.0512, +0.0859]   +0.0402 [-0.0266, +0.1059]
```

Nothing to recover: the away-favourite residual changes sign between decades around zero, and the
slope has the wrong sign on both.

### B — is home advantage heterogeneous in strength at all?

Per club-season, `HA = mean GD at home − mean GD away` on venue-neutral strength (their mean):

```
slope of HA on strength           +0.0631 [-0.0514, +0.1700]   +0.1368 [+0.0324, +0.2351]
sampling-noise bias in the slope  -0.0035                      -0.0076
```

It is — **the other way round.** Stronger clubs take more home advantage, positive on both decades
and resolved on the test one, and the noise bias is negative so correcting for it only strengthens
that. Yet A shows the forecasts are not mis-priced along the differential, so the fitted strengths
already carry it. This agrees with the recalibration screen of 2026-09-22: on the H-versus-A axis an
`h × Δ` interaction behaves much like temperature scaling, which degraded out of sample on both
decades.

### Status

`dc+ha-strength` is **withdrawn at pre-flight**: never built, no gate slot spent. In the
pre-registration's terms this is its NULL: the away-favourite asymmetry against the market is not
home advantage. The consistent reading is resolution — the market knows more about those fixtures —
not mis-specification.

`dc+sot-form` proceeds alone. `--family-size` stays at the declared 2 rather than being reduced
after looking at data: the measured effect of -0.00125 clears even the family-3 MDE of 0.0008, so
the conservative bar costs nothing, and moving it would be an amendment made after the fact.

## 2026-09-23 — BUILD and TUNING CHECK: `dc+sot-form` as a covariate, and it holds on unseen seasons

Written before either gate run, so the pre-gate record is fixed before a gate result exists.

### What was built, and what was not

The screen measured shots as a **stack**: a multinomial logit on cached dixon-coles log-odds plus
trailing goal and shots-on-target form, refit each season on earlier seasons. As a registered arm
that construction needs two warm-up seasons of honest out-of-sample base forecasts before every
span, and leaves early rows unforecast or falling back to the base.

What was built instead is a `sot_form` term on the existing covariate seam: each side's mean
shots-on-target differential over its previous 20 **recorded** league matches, entering the rates
as one differential coefficient (`log lam += b·(v_home − v_away)`, `log mu −= …`). That is the
pre-registered hypothesis — a trailing-form regressor on top of goal-based strength — in the
project's own machinery, with no warm-up gap. **It is not the construction the screen measured**,
so the screen's effect size belongs to the stack, not to this arm; the check below is the first
measurement of this one. Missing counts are skipped, not zero-filled; the window crosses the summer;
rows being forecast never contribute their own shots. The window of 20 is screened, not tuned, and
`config.yaml` says so beside it.

### A margin the screen's entries did not state

The screen's control was DC plus goal form, not raw DC. Against **raw** dixon-coles on the same
rows — the gate's actual baseline:

```
                    raw DC     stack+goal   stack+goal+SoT   vs raw DC
test span          0.20291     0.20266       0.20141        -0.00150
sensitivity span   0.19850     0.19894       0.19801        -0.00049
```

On the sensitivity decade the goal-form control is itself worse than raw DC, so the shots gain
against the real baseline there is -0.00049, at the resolution floor. Gate 4 asks only for
direction on that decade, so the arm remains viable; the margin is thinner than the pre-registration
implied.

### The tuning-span check

Bar declared before the run: withdraw if the arm is not better than dixon-coles on the
shots-covered tuning seasons (delta ≥ 0 or P(better) < 0.5); resolution reported, not required.

`pl compare` applies `min_train_matches: 3800` to every span, so its tuning walk opens on
2003-01-11 (the 2026-08-25 correction). The same two arms were therefore also run through
`run_arm` at `tuning_min_train_matches`, over every season with shots, 2000-01 to 2005-06:

```
window                 n     delta      95% CI                 P(better)
2000-01..2005-06    2,280  -0.00084  [-0.00180, +0.00013]      0.958
before 2003-01-11     977  -0.00030  [-0.00210, +0.00144]      0.626
from 2003-01-11     1,303  -0.00124  [-0.00234, -0.00016]      0.986   = pl compare's -0.0012
per season: -0.00057  -0.00035  -0.00036  -0.00175  -0.00126  -0.00073
```

**It passes: negative on the window and in all six seasons**, on data the screen never touched —
the third independent window pointing the same way. The early seasons are weaker for a known
reason: shots begin in 2000-08, so each side's window is built on little history there.

One edge case recorded because it will recur for any term fitted from the first rows of new data:
`cov_sot_form` settles at +0.030 to +0.034, but one early fit, estimated on a few weeks of shots,
went to the box edge at -0.10. Both evaluation decades open with at least six seasons of shots
behind them, so the gate does not meet it.

### Next

The gate, both decades, `--family-size 2`: sensitivity first, then the test span with
`--against-span`. Roughly 45 minutes a span; the arm walks at about 1.7x the baseline.

## 2026-09-23 — RESULT: `dc+sot-form` passes all four gates, the first arm ever to

```
                               RPS      vs baseline                        vs market (Shin, avg_closing)
sensitivity  dixon-coles     0.1967     (baseline)
2006-16      dc+sot-form     0.1953    -0.0014 [-0.0021, -0.0006] P=1.000
test         dixon-coles     0.2005     (baseline)                         +0.0082
2016-26      dc+sot-form     0.1982    -0.0022 [-0.0032, -0.0012] P=1.000  +0.0050   (2,660 priced)

ACCEPT  gate1 pass (CI excludes 0)   gate2 pass   gate3 pass (BH p = 0.0001, declared family of 2)
        gate4 pass (sensitivity P(better) = 1.000)
```

Log loss 0.9718 → 0.9650 on the test decade; skill 16.1% → 17.1%. **The gap to the closing line
falls from +0.0082 to +0.0050, about 39% of it.** Still behind the market by a clear margin, so this
is not an apparent edge and the parity-seeking rule has nothing to object to.

### Larger than the screen, which is why it was audited before being written down

The stack's gain against raw DC was -0.00150 on the test decade and -0.00049 on the sensitivity
decade; the covariate construction delivers -0.0022 and -0.0014. A result better than the thing that
predicted it is the shape a leak takes, so the arm was re-run at 12 randomly chosen test-decade
barriers with **every shot count dated on or after the barrier deleted from the corpus**. All 12
forecasts are byte-identical. The term cannot see the future.

(The first version of that check blanked shots from the first barrier of a 15-barrier stretch and
found differences — correctly, because by the tenth barrier those matches are the past. The check was
wrong, not the model; it is recorded because a reader rerunning it would hit the same thing.)

The plausible reason the covariate beats the stack: the stack learned one weighting per season from
out-of-sample log-odds, while the covariate is refit at every barrier inside the likelihood, on the
same time-decayed sample as the strengths it sits on top of.

### What the acceptance does not settle

* **The selection burden stands** as the pre-registration stated it: this came out of a screen of
  about nine feature sets and two windows, chosen from roughly sixty candidates. BH corrects for the
  two arms declared, not for that search. The tuning-span check (-0.00084, all six seasons negative)
  and the sensitivity decade are the evidence that is independent of it.
* **The window of 20 is screened, not tuned.** The rule is explicit: *an accepted variant earns a
  hyperparameter retune BEFORE production wiring.* That is the window, and the half-life, whose
  optimum may move now that shots carry part of the recency the decay used to — on the tuning span,
  at `tuning_min_train_matches`, through `selection_is_resolved`.
* **Nothing is wired.** Production is still plain dixon-coles.

## 2026-09-23 — RETUNE: `dc+sot-form` after acceptance — unresolved, and the incumbent stands

The rule: *an accepted variant earns a hyperparameter retune BEFORE production wiring.* Two axes —
the shots window K, which was screened and never tuned, and the decay half-life, whose optimum could
move now that shots carry part of the recency. Tuning span only, scored on its shots-covered seasons
2000-01..2005-06 at `tuning_min_train_matches` (597 barriers, 2,280 matches; before 2000-01 the term
is undefined and the arm is dixon-coles). Coordinate descent, point estimates, then the winner against
the incumbent through `selection_is_resolved`, clustered by season.

```
K at 730d      5 0.20126   10 0.20100   15 0.20094   20 0.20106   30 0.20098   45 0.20103   60 0.20120
HL at K=15    30 0.23835   60 0.22309   90 0.20759  120 0.20568  180 0.20362  240 0.20240
             365 0.20151  548 0.20106 1095 0.20089 1460 0.20081 1825 0.20098
K at 1460d     5 0.20127   10 0.20091   15 0.20081   20 0.20092   30 0.20081   45 0.20089   60 0.20110

winner K=15, HL=1460 (both interior)   vs incumbent K=20, HL=730
  delta -0.00024  clustered CI [-0.00098, +0.00064]  P 0.730  (6 seasons)   -> UNRESOLVED
```

**No value moves.** K is flat from 10 to 45 — K=15 and K=30 tie exactly at 1460 days — so the
screened 20 sits inside a plateau rather than on a lucky point, which is the reassurance the retune
was for.

One direction recorded and not acted on: the half-life optimum moved **longer**, to 1460, where plain
dixon-coles's own search (2026-08-25) pointed shorter, to 365 — both unresolved. It is what the
mechanism predicts: once shots carry current form, the goal-based strengths can afford a longer
memory. It is inside this window's noise, and that is the whole of what the protocol lets it say.

## 2026-09-23 — WIRED: production is `dc+sot-form`

With the retune unresolved and K=20 / 730 days standing, the accepted arm is now production.

* `config.yaml`: `seams.covariates: [sot_form]` — the first seam ever switched on in production.
  `test_seams.ADOPTED_SEAMS = ("covariates",)` in the same commit, as that mechanism was built for,
  and the four tests that asserted "every seam ships off" now assert the adopted truth instead.
* `production_fit` passes `covariate_spec()` from the config, so the configuration remains the one
  place that says what production is.
* `PRODUCTION_ARM = "dc+sot-form"`, which `pl backtest` scores. `pl live` freezes `dc+sot-form`
  first and keeps `dixon-coles` beside it, so the frozen ledger carries the old and new production
  models head to head on matches neither has seen.
* `pl predict` and the `pl fit` table pass the training history, which a covariate fit requires.

**The guarantee that matters:** a new unit test asserts `production_fit`'s forecasts are
byte-identical to the `dc+sot-form` arm's at a barrier. What ships is exactly what passed the gates,
not a second implementation that happens to agree.

**One bug the unit suite could not see, found by running the commands.** `pl fit` and `pl predict`
describe fixtures typed at the command line — a date and two teams, no season — and the helper that
joins those rows onto the history demanded a `season` column, which the calendar terms need and the
form term does not. Both commands raised `KeyError`. The form term now asks only for the columns it
reads, and a unit test in that frame shape keeps it that way. `pl fit`, `pl predict` and
`pl simulate` all run end to end; `pl live --dry-run` found no fixtures to freeze because matchweek 6
has not yet been published.

**For every arm from here:** the acceptance baseline is `dc+sot-form`, i.e.
`pl compare --arms dc+sot-form,<candidate>`. The `dixon-coles` arm stays pinned and plain, because
`test_the_baseline_arm_stays_plain_dixon_coles_whatever_the_seams_say` exists so that every delta
already in this ledger keeps meaning what it says. `CLOSED-LINES.md` is updated to match.

677 unit tests pass; the seams, covariates, live, predict and config integration tests pass (15, in
9.5 minutes).

## 2026-09-23 — PRE-REGISTRATION: the second round, a family of three, judged against `dc+sot-form`

The first round's research programme ran without a pre-registration and recorded that as a
procedural failure: *"the next one should open with the entry rather than close with it."* This is
that entry. **Nothing below has been screened, fetched or built.** Every number here is either an
existing ledger measurement or a bar being fixed now.

### The baseline has moved

Production is `dc+sot-form` (wired today), so every arm in this round is judged against it:

```
pl compare --arms dc+sot-form,<A>,<B>,<C> --family-size 3            then --sensitivity
```

`dixon-coles` stays pinned and plain as the historical baseline; nothing in this round is measured
against it. The gap still to close is **+0.0050** against the Shin de-vigged closing line.

### The instrument, re-measured before any candidate touches it

The four-gate MDE was measured against plain dixon-coles's loss vector. The ledger states it twice and
the two statements disagree at family 1 (the research entry's table gives 0.0008 flat; the first
pre-registration quotes 0.0004 / 0.0008 / 0.0010 at families 1 / 3 / 5). **They agree at family 3:
0.0008.** Step 0 repeats the injection measurement against `dc+sot-form`'s own per-match losses on
both decades, using the same machinery. It touches no candidate, so running it first is permitted.
If the family-3 MDE against the new baseline exceeds **0.0012**, this round is not worth running as
declared, and that is recorded rather than run anyway.

### What is excluded, and why: exposure, not just prior

**More match counts as form: total shots, corners, shots + SoT, all counts.** They look like the
obvious next step and are **not eligible**, because the research screen already measured them on
**both evaluation decades**. What it saw, against the goal-form control at K=20:

```
                  test decade    sensitivity decade
SoT alone          -0.00102         -0.00098
shots + SoT        -0.00143         -0.00052
all counts         -0.00120         -0.00057
corners            -0.00063         -0.00094
```

Adding counts on top of shots on target made the sensitivity decade **worse** in both combinations.
A result seen on the acceptance instrument cannot be pre-registered afterwards as if unseen. If this
line is ever reopened, it has to be on seasons that screen never touched, which means live seasons.

**The half-life move to 1460 days** that the retune pointed at is unresolved on the tuning instrument
(-0.00024, CI [-0.00098, +0.00064]), and more tuning seasons do not exist. Not an arm.

**Referee → cards and fouls.** Real and large, but a counts target with no market, so gate 2 is
permanently NOT EVALUABLE. Outside a 1X2 family.

**Decisions for the project's owner, deliberately outside this family:** lineups via 11v11
(terms-of-use judgement, still open); PhysioRoom injury tables via the Internet Archive (terms never
reviewed); and **using pre-close market prices as a model input.** The last is one of the literature's
two documented routes to parity. It changes what this project is: the harness judges a model against
the market, and a model built from the market is a different object. It is not a modelling choice to
make inside a pre-registration.

### The selection, stated

Six candidates were considered for this entry: the four exclusions above, plus the survivors below
from the first programme's list and from the ledger's own notes. Three are declared. Benjamini-Hochberg
across three corrects for three. It does not correct for the first programme's sixty.

### Arm A: `dc+sot-form-adj` — opponent-adjusted shots-on-target form

**Hypothesis.** Raw trailing SoT form mixes a team's quality with its recent schedule. Twenty matches
against weak sides inflate it, twenty against strong sides deflate it. Removing the schedule leaves a
cleaner regressor.

**Construction.** Replaces the `sot_form` term rather than adding to it, because the two would be
near-collinear. For each past match, the side's adjusted differential is
`(SoT_for − opp_conceded) − (SoT_against − opp_produced)`. Here `opp_conceded` and `opp_produced` are
the opponent's own trailing means over *its* previous 20 recorded matches, strictly before. The window
stays 20: the retune found K flat from 10 to 45, and this arm is not a second search over it.

**Why it is not covered by the acceptance.** The screen named it as its first caution ("raw
unadjusted counts, no opponent adjustment") and never measured it.

**Pre-flight falsifier, on the tuning span only (2000-01..2005-06).** If the adjusted and raw trailing
differentials correlate above **0.98** across club-matches, the schedule component is too small to
matter and the arm is withdrawn unbuilt.

**Outcomes.** PASS: schedule noise was hiding shot information, and production's term is replaced.
NULL: the raw term already carries what shots carry. FALSIFIER FIRES: the same, found for free.

### Arm B: `dc+sot-form+manager` — managerial change

**Hypothesis.** A change of manager shifts a club's level in a way that a 730-day goal memory and a
20-match shots window both learn late. Named as a candidate by this ledger on 2026-08-17 ("more
mid-season managerial change … would be an arm, not an entry"), never tested.

**Construction.** One covariate term per side: whether the club's manager changed within its
previous **10** league matches. Caretaker appointments count as changes. Ten is fixed now, a priori,
as roughly a quarter of a season, and it is **not tuned**. **The sign is not assumed.** The literature
is split between a genuine new-manager effect and pure regression to the mean after a bad run, and an
estimate is the point.

**Data.** The "Managerial changes" tables in Wikipedia's per-season Premier League articles, CC BY-SA
4.0, read through the MediaWiki API.

**Pre-flight, the collection-era trap first.** Changes per season, every season 2000-01..2025-26.
Withdrawn unbuilt if either decade's mean density falls below **70%** of the other's, if any season's
table is missing, or if a spot check of ten changes against the clubs' own articles finds more than
one disagreement on the date. A dataset whose range is real and whose density is not has already
cost this project twice.

**Magnitude, stated honestly.** Roughly eight to twelve changes a season touch perhaps a fifth of
matches. Delivering 0.0008 pooled needs about 0.004 RPS on each affected match, which is large. The
prior is weak.

**Falsifier.** If the gain does not concentrate in matches where the term is non-zero, the
coefficient is absorbing something else, and the arm is withdrawn even on a passing RPS.

### Arm C: `dc+sot-form+spend` — summer net transfer spend

**Hypothesis.** Summer squad investment is information about the coming season that last season's
goals and shots cannot carry. It speaks directly to the "widening wealth gap" this ledger offered on
2026-08-17 as a reason the modern decade needs more drift.

**Construction.** One covariate term per side: the club's net disclosed summer spend, **z-scored within
each season** across its twenty clubs. The raw number is meaningless across twenty years of fee
inflation; the within-season rank is what could carry information. Constant for the season. One
coefficient, estimated by the fit.

**Data.** Wikipedia's "List of English football transfers summer YYYY" series, CC BY-SA 4.0, from
2002-03 (verified by the first programme). About 20% of fees are "Undisclosed", **not missing at
random**, and are counted as zero. That biases the term toward zero; it does not invent signal.
Transfermarkt is not an alternative: closed on licence.

**Pre-flight, the collection-era trap first.** Disclosed-fee transfers per club-season, compared
across the two decades at the same 70% bar. Plus the exact test that exposed `transfermarkt-datasets`:
rows touching the league's largest clubs in 2006 against 2024. A backward thinning withdraws the arm.

**Tuning span is thin.** The data starts in 2002-03, so the tuning-span check covers four seasons.
Stated now so a weak check is not read later as a strong one.

**Falsifier.** A spend term is correlated with being good, so it can absorb strength rather than add
information. If its gain is concentrated in the second half of seasons, where goals have already
revealed what the spend bought, rather than the first half, the arm is withdrawn.

### Sequence, cost, and the bar that does not move

```
0. MDE vs dc+sot-form, both decades                         ~1.5 h   can stop the round
1. A pre-flight (correlation, tuning span)                  minutes  can kill A
2. B and C data: fetch, density pre-flights                 ~1 day   can kill B and/or C
3. build survivors on the covariate seam                    B and C need a lookup table handed to the
                                                            design, which today reads only history
4. tuning-span check per survivor, bar as for dc+sot-form   ~5 min each
5. one compare run per decade, all survivors, family 3      ~1-1.5 h each
```

**`--family-size` stays 3 whatever is withdrawn before the gate.** Declared once, here. Withdrawals
shrink the work, never the bar.

**Expected outcome, stated now.** Most likely none passes. A refines a construction the gates have
already accepted, and its ceiling is whatever schedule noise the raw term carries. B and C are the
first arms in this project aimed at information the goals record does not contain. That is the kind
of input the literature says can move the gap, but both arrive through a thin, coarse public proxy.

**Licence.** Wikipedia text is CC BY-SA 4.0. Raw pulls go to `data/cache/` (gitignored). Any derived
table committed to this repository carries attribution and the same licence.

### Status

Nothing screened, fetched or built. No config value moves.

## 2026-11-17 — INSTRUMENT: the four-gate MDE against `dc+sot-form` is 0.0007 to 0.00095, under the 0.0012 bar, so the round proceeds

The second round's first step, run before any candidate was touched. The bar fixed at
pre-registration: if the family-3 MDE against the new baseline exceeds **0.0012**, the round stops.

### Method, rebuilt rather than inherited

The script behind the 2026-09-23 measurement was never committed and could not be recovered, so the
injection was rebuilt on this project's own `paired_delta_losses`, `diebold_mariano` and
`benjamini_hochberg`, at config's `n_boot` and seed. Candidate loss = baseline loss − delta + e, with
e ~ N(0, SD). The gates are the acceptance rule's:

* gate 1 on the test decade (CI excludes 0 or P(better) ≥ 0.95)
* gate 2 on its 2,660 market-covered matches (the candidate's gap is no worse than the baseline's)
* gate 3 as the DM p-value under BH with the declared family, one p-value scored
* gate 4 from an independent draw on the sensitivity decade, P(better) ≥ 0.5

The MDE is the smallest delta on a 0.00005 grid that passes all four in 50% (p50) and 80% (p80) of
1,000 draws. The bootstrap uses one fixed seed, so a shifted differential shifts every resample mean
and leaves the HAC variance unchanged. One bootstrap per draw therefore serves the whole grid. A
check inside the script asserts that the shortcut reproduces the three real functions exactly, at two
deltas, against both baselines.

The baselines' walks were recomputed through `run_compare` and reproduce the acceptance run to every
printed digit: test decade 0.2005 → 0.1982 (−0.00222, CI [−0.00322, −0.00122]), sensitivity decade
0.1967 → 0.1953 (−0.00138, P = 0.9999). 3,800 matches on each decade.

### Result

```
                                 gate 1 alone     family 1         family 3         family 5
                                 p50     p80      p50     p80      p50     p80      p50     p80
ledger SD 0.01757 (registered)   0.0005  0.00075  0.0006  0.00085  0.0007  0.00095  0.00075 0.0010
observed SD, dc+sot-form vs dc   0.0009  0.00135  0.00105 0.0015   0.00125 0.0017   0.00135 0.0018
  (0.0315 test, 0.0240 sensitivity; not registered, reported only)
```

**The registered measurement passes: 0.0007 at p50 and 0.00095 at p80, both under 0.0012.** The
round proceeds as declared, with `--family-size 3`.

### Three things this measurement says beyond its verdict

**The check could not have failed, and that should have been seen when it was registered.** Under
this injection, gates 1, 3 and 4 depend only on the match count and the spread of the per-match
differential, never on the baseline's own losses. Gate 2 depends on them only through which matches
the market covers. Swapping `dixon-coles` for `dc+sot-form` therefore cannot move the MDE, and the
script confirms that by producing identical gates against both. The entry asked a question whose
answer was fixed by construction.

**The ledger's family-1 figure of 0.0004 is wrong, and the "0.0008 flat" table is right.** Passing
all four gates cannot be easier than passing gate 1 alone, which needs 0.0005 at p50. The 2026-09-23
figures are consistent with this measurement read off a 0.0002 grid somewhere between p50 and p80.

**The MDE scales with the differential's spread, and that spread is where the real risk lies.** On
both rows the family-3 MDE is about **0.040 × SD at p50 and 0.054 × SD at p80**. The one real
covariate arm measured against a goal-only baseline, `dc+sot-form` against `dixon-coles`, has an SD
of 0.0315 on the test decade, nearly twice the registered 0.01757. An arm with that spread faces an
MDE of 0.00125 to 0.0017, above this round's bar. Each candidate's own SD against `dc+sot-form`
will be known only once it is built:

* B and C touch a minority of matches and should sit well below the crossing.
* A replaces the form term, so its spread is the open question.

The crossing points are SD ≈ 0.030 at p50 and ≈ 0.022 at p80. Recorded for reading the results, not
as a new gate: the registered bar has been applied and has passed.

### Status

Nothing screened, fetched or built. No config value moves. Next: Arm A's pre-flight correlation on
the tuning span.

## 2026-11-17 — PRE-FLIGHT: `dc+sot-form-adj` is withdrawn unbuilt; the opponent adjustment is collinear with the raw term wherever a scored forecast lives

Arm A's registered falsifier: if the adjusted and raw trailing shots-on-target differentials correlate
above **0.98** across club-matches on the tuning span (2000-01..2005-06), the schedule component is
too small to matter, and the arm is withdrawn before it is built.

### What was measured

* **The raw term is production's own `trailing_differential`** (K = 20, strictly before, E0 history,
  as the walk sees it). The script rebuilds it a second way and asserts the two agree value for value.
* **The adjusted term follows the registered construction.** For each past match of side X against
  O: `(SoT_for − O_conceded) − (SoT_against − O_produced)`. O's means come from its own previous 20
  recorded matches, strictly before that match. X's term is the mean of these over X's previous 20
  matches where the adjustment is defined. Nothing after 2005-06 is read.

```
club-matches, tuning span                          corr     n
  pooled, as registered                            0.949    4,508
  2000-01 alone                                    0.822      720
  excluding 2000-01                                0.986    3,788
  club's own 20-match window full                  0.990    3,960
  per season, 2001-02 .. 2005-06                   0.980  0.978  0.991  0.990  0.988
  the column the design carries (home − away)      0.943    pooled
```

### The verdict, and the reading it rests on

**By the letter, the arm proceeds:** 0.949 is under 0.98. **It is withdrawn anyway, by the owner's
decision, and the reason is stated here so the reading can be checked.**

2000-01 is the first season with shots in the source. Every 20-match window in it is still filling,
and the opponent means the adjustment subtracts are built from one to a handful of matches. The
adjustment in that season is noise added to the raw term, and that noise alone pulls the pooled
correlation under the bar. From 2001-02 the windows are full, and the two terms agree at 0.978 to
0.991. Both evaluation decades start in 2006-07, inside that regime. **Wherever a gated forecast
would be made, the adjusted term carries only 1 to 3% of variance the raw term does not**, which is
the case the bar was registered to exclude.

**Why reading a rule after seeing the data is acceptable here, and only here:** this reading can only
withdraw an arm. It cannot accept one or loosen a gate. The registered figure is kept above beside
the one that was acted on.

**For the next pre-registration:** a correlation falsifier on a trailing feature should state its
warm-up exclusion in advance. "Club-matches whose windows are full" is the natural definition, and
the one this entry would have registered had the warm-up been anticipated.

### Status

Arm A withdrawn unbuilt. **`--family-size` stays 3**, as declared: withdrawals shrink the work, never
the bar. B (managerial change) and C (summer net spend) remain. Their data fetch and density
pre-flights are next. No config value moves.

## 2026-11-17 — PRE-FLIGHT: `dc+sot-form+manager` and `dc+sot-form+spend` are both withdrawn unbuilt; the second round ends with no arm reaching the gates

Both arms' data were fetched and parsed through the MediaWiki API, the raw pulls cached under
`data/cache/wikipedia/` (gitignored), and both registered pre-flights were run. **Each fails a
registered rule.** With Arm A already withdrawn, no candidate of the three reaches `pl compare`.

### Arm B: managerial change

**Source.** The "Managerial changes" table of every per-season article, 2000-01 to 2026-27. All 27
tables were present and every row parsed, with team and both dates read. Revisions used:

```
2000:1371813087 2001:1377477843 2002:1384505570 2003:1377475949 2004:1377460135 2005:1379044704
2006:1377459064 2007:1384509247 2008:1377454716 2009:1378398479 2010:1384511010 2011:1384352217
2012:1378398117 2013:1385873035 2014:1384514780 2015:1383831346 2016:1378797326 2017:1378397285
2018:1383879278 2019:1383879360 2020:1383879490 2021:1383732454 2022:1376677138 2023:1385234693
2024:1385234983 2025:1380557932 2026:1386193958
```

**Density passes.**

```
per season                   2006-07..2015-16   2016-17..2025-26   lower/higher
table rows                         10.7               12.6            0.849
departures                         10.1               10.7            0.944
in-season departures                6.7                7.9            0.848
interim appointments recorded       0.6                2.9            (convention, see below)
```

**The date spot-check fails.** Ten changes were drawn with the project's seed. Each one's outgoing end
date and incoming start date were compared against the club's own "List of … managers" article.
Two automated flags were the matcher reading the wrong row (Clement at Swansea, Rosenior at Chelsea).
Both agree on direct reading. **Two genuine disagreements remain:**

* **Middlesbrough, McClaren's departure.** The season table says 4 May 2006, when England announced
  him. The club list says 11 May 2006, after the UEFA Cup final.
* **Newcastle, Kinnear's appointment.** The season table says 26 Sep 2008, the interim
  announcement. The club list says 29 Sep 2008.

The registered rule withdraws the arm at more than one disagreement in ten, so it fires. Neither
difference is cosmetic. **Each gap straddles a league match:** Fulham v Middlesbrough on 7 May 2006,
Newcastle v Blackburn on 27 Sep 2008. In both cases the match falls on one side of the change or the
other depending on which article is believed.

The disagreements are also systematic rather than random. The season tables record when a change was
**announced**, while the club lists record when the manager **took charge**. A new-manager term needs
the second. A tolerance that would have let these through was not registered, and adding one now
would be the one direction this protocol forbids.

**A convention change, recorded for whoever reopens this.** Recent tables give interim spells their
own rows ("End of interim spell": 0.6 a season in 2006-16, 1.9 in 2016-26). Older tables name a
caretaker only as the incoming manager, if at all. A term keyed on both dates of every row would see
more changes in the recent decade for reasons of bookkeeping.

### Arm C: summer net spend

**Source.** "List of English football transfers summer YYYY", 2002 to 2026, permanent moves only.
Loans sit inside the main table to 2016 and in their own table from 2017, and are excluded in both
cases. Summer 2004 is written as a definition list rather than a table and was parsed from its
bullets (83 rows). Clubs were mapped through an explicit table of the 45 corpus clubs since 2002, with
no fuzzy matching. The only Premier League-looking names left unmapped are Villarreal and Newcastle
Jets, both correctly excluded. Revisions used:

```
2002:1381531482 2003:1381531405 2004:1385347960 2005:1381531241 2006:1381531077 2007:1381530743
2008:1383042149 2009:1381530367 2010:1383042100 2011:1383041924 2012:1383042434 2013:1381529733
2014:1385694896 2015:1381529221 2016:1381529068 2017:1381528929 2018:1381527539 2019:1381527606
2020:1385862329 2021:1381527805 2022:1385894457 2023:1385862564 2024:1385866250 2025:1381540833
2026:1381539763
```

**Density fails, by the narrowest margin it could.**

```
per Premier League club-season          2006-07..2015-16   2016-17..2025-26
disclosed-fee transfers                       3.325              4.765        ratio 0.698  (bar 0.70)
undisclosed                                   4.465              4.150
undisclosed share of fee-bearing moves        57.3%              46.6%
club-seasons with no disclosed fee              31                  8         of 200 each

big six, permanent rows: summer 2006 = 63, summer 2024 = 90                  ratio 0.700
```

**0.698 is under the bar, and the arm is withdrawn.** It is three transfers short: the earlier decade
needed 668 disclosed fees and has 665. That is close enough that a parsing error could move it either
way, and the parse was audited for exactly that before this was written: club mapping as above, fee
classes read directly in the weakest year (2010-11: 34 disclosed, 120 "Undisclosed", 113 free,
208 loans, across rows touching any club in the mapping). No error was found. A recount pursued only because the verdict went against the arm
would be a search in one direction, and none was run.

**The big-club test does not fire.** The pre-registration gave it no number, only the
`transfermarkt-datasets` precedent of 13 rows against 356. Here the ratio is 0.700, and the summer
series shows no backward thinning (49, 54, 40, 27, 63 from 2002 to 2006, then 47 to 113). Its verdict
does not matter, because density alone withdraws the arm.

**Two premises of the pre-registration were wrong, and both point the same way.**

* **It expected about 20% of fees to be "Undisclosed".** Among moves touching a Premier League club
  the share is 57% and 47%, and it falls between the decades. A term that counts undisclosed fees as
  zero would therefore mean something different in each decade. That is the missing-not-at-random
  bias the entry named, larger than it assumed, and not constant.
* **"Undisclosed" no longer means unknown.** In 2016-26, 1,444 rows marked "Undisclosed" carry a
  reported amount in their `{{ntsh}}` sort key. In 2006-16 only 2 do. Anyone who builds a spend term
  from these lists and reads the sort keys will import information that exists in only one decade.
  This is a trap to record alongside the FPL flags and `transfermarkt-datasets`.

### Where the round ends

**All three arms are withdrawn at pre-flight. No compare run happens, and production stays
`dc+sot-form`.** The round's own expected outcome was "most likely none passes". It ended earlier than
that, on its data rather than on its gates. The cost was one day and no exposure of either evaluation
decade.

Both withdrawn data lines stay open in principle on sources that record what they need:

* **Managerial change** needs dates for when each manager took charge, not when it was announced.
* **Spend** needs fees disclosed consistently across both decades.

Neither source here does. No config value moves.

## 2026-11-17 — PRE-REGISTRATION: stale shots form for promoted clubs, a family of two judged against `dc+sot-form`

**Nothing below has been built, and nothing that reads a match result has run.** The design facts
quoted are counts of dates, measured before this entry to set the constants. No outcomes were used.

### The defect

`trailing_differential` reads E0 history only and is not time-bounded. A promoted club's form
therefore comes from its last Premier League spell, however long ago that was. At their first match
of 2026-27, Coventry's term was built from 2000-01 (25 years old), Hull's from 2016-17 and Ipswich's
from its 2024-25 relegation season. Of the 78 promotions from 2001-02 to 2026-27, **52 carry form
from a previous spell**. The other 26 have no E0 shots history, so the term is already off for them.

Each promoted club carries this for up to 20 matches: about 60 club-matches a season, a sixth of
fixtures. Over 2016-26, production's gap to the closing line is +0.0044 on promoted fixtures and
+0.0052 on established ones. **This is a correction aimed at a defect, not at a known gap.**

**What has already been closed and is not reopened here:** a pooled E0+E1 fit (`dc-tiers`), the
promotion prior and general shrinkage. All three moved promoted clubs as a group. The ledger's
lesson was "the mean can be fixed, the ordering cannot" without new information. Arm E below is
the first to bring new information about **which** promoted club is good: its own Championship shots,
complete from 2000-01.

### Design facts, measured on dates only

* **Continuous E0 clubs:** the oldest match in any 20-match window is 285 days old, covid pause
  included (99.9th percentile 280).
* **Promoted clubs:** the shortest gap back to their previous E0 match is 384 days.

**So the recency bound is D = 365 days.** It removes every promoted club's previous-spell form at
its first match back and changes no other club's term anywhere in the corpus. Fixed now, not tuned.
The arm's own build asserts the no-other-club property.

### Arm R: `dc+sot-form-recent`

The sot_form term with one change: a past match counts towards a side's 20-match window only if it
was played within **365 days** before the match being forecast. A side with no such match is
undefined, and the design switches the term off for that match, exactly as production already does
for clubs with no E0 shots history. As a promoted club plays, its window refills from its new spell.

### Arm E: `dc+sot-form+e1`

Arm R's window, drawn from **E0 and E1 together**: the side's 20 most recent recorded matches
within 365 days, in either division. Each E1 match's differential is mapped onto the E0 scale by an
affine map, `x_E0 = a + b · x_E1`. A level shift is required: promoted clubs out-shoot Championship
opponents, then are out-shot in the Premier League, and no pure scale can turn a positive into a
negative.

* **a and b are re-estimated at every barrier**, by OLS over every promotion completed strictly
  before it. Completed means the club's first 20 E0 matches are behind the barrier.
* y is the club's mean SoT differential over those 20 E0 matches; x is its mean over its last 20 E1
  matches before promotion.
* **Shots only, never results, and causal.** No constant is chosen by hand.
* With fewer than **10** completed promotions behind a barrier, E1 rows are not used and the arm is
  Arm R. Both evaluation decades open with at least 15 behind them.
* E1 rows reach the design through the multi-division history the walk already hands the tiered
  arms (`tiers=`).

### Pre-flights, on the tuning span only (2000-01..2005-06, 15 promotions)

**Arm R:** none beyond the design fact above, which it passes by construction. It is a defect
correction with no mechanism to falsify.

**Arm E, withdrawn unbuilt if either holds:**

1. b ≤ 0 when fitted on the tuning span's promotions. More Championship dominance must mean more
   Premier League dominance, or the map is noise.
2. The map's E1-derived form at promotion does not order the promoted clubs' points per game over
   their first 20 E0 matches: Spearman ρ ≤ 0.

The second bar is deliberately weak. With n = 15, a one-sided 5% test would need ρ ≈ 0.44, and this
is a direction check, not a significance test. **The stale-form ρ is reported alongside but is not a
bar**, because most tuning-span promotions have no stale form to compare (shots start in 2000-01).

### Then, both arms if they survive

1. **Build** on the covariate seam, with unit tests: the 365-day bound, the no-other-club property,
   E1 mapping, fallback below 10 promotions, and the forecast rows never contributing their own shots.
2. **Tuning-span check**, with the bar used for `dc+sot-form`: withdraw if the arm is not better than
   `dc+sot-form` on 2000-01..2005-06 (delta ≥ 0 or P(better) < 0.5). **This check is weak and is
   stated so now.** On the tuning span, only promoted clubs with an E0 spell from 2000-01 onward
   carry stale form, so few matches differ.
3. **The gate**, one compare run per decade: `pl compare --arms dc+sot-form,dc+sot-form-recent,
   dc+sot-form+e1 --family-size 2`, sensitivity first, then test with `--against-span`.
   **`--family-size` stays 2 whatever is withdrawn.**

### Size, stated honestly

Both arms change only promoted clubs' early matches, about a sixth of fixtures. The MDE scales
with the per-match spread of the differential against the baseline (2026-11-17: family-3 MDE ≈ 0.040
× SD), and that spread is small here because five sixths of matches are untouched. So the pooled bar
will sit well under 0.0007. But the gain has to come from a sixth of the matches, where the whole
market gap is +0.0044. **The expected outcome is that R is NULL, and E passes only if Championship
shots carry real ordering information.**

### The one outcome this entry adds a decision for

Arm R corrects a defect whatever its score. If it fails gate 1 but holds P(better) ≥ 0.5 on **both**
decades and passes gate 2, it is reported to the project's owner as a **defect correction
candidate**. Adoption on that basis is the owner's decision. It is not an acceptance, and the
ledger will not call it one. This path is fixed now, before any number exists, and it does not
apply to Arm E, which adds information rather than correcting a defect.

### Status

Registered. Next: Arm E's two pre-flights on the tuning span.

## 2026-11-17 — PRE-FLIGHT: `dc+sot-form+e1` passes both registered checks and proceeds to build

The 15 promotions of the tuning span (into 2001-02..2005-06). x is each club's mean SoT differential
over its last 20 E1 matches before promotion, y the same over its first 20 E0 matches, and ppg its
points per game over those 20.

```
club            season  x_E1   y_E0   ppg   stale E0 form at first match
Blackburn       2001-02  4.30  -0.55  1.10   -
Bolton          2001-02  1.75  -1.45  1.10   -
Fulham          2001-02  1.60  -0.30  1.35   -
Birmingham      2002-03  1.70  -1.10  1.25   -
Man City        2002-03  2.60   0.85  1.35  -1.5
West Brom       2002-03  1.25  -1.30  0.80   -
Leicester       2003-04 -0.15  -1.30  0.95  -1.5
Portsmouth      2003-04  1.00  -0.85  0.95   -
Wolves          2003-04  1.85  -3.10  0.75   -
Crystal Palace  2004-05  1.45  -4.15  0.75   -
Norwich         2004-05  0.55  -4.10  0.75   -
West Brom       2004-05  2.50  -1.95  0.55  -2.0
Sunderland      2005-06  1.65  -2.10  0.30  -2.1
West Ham        2005-06  0.75  -3.20  1.30   0.2
Wigan           2005-06  3.30  -1.40  1.70   -
```

**1. The map's slope: b = +0.497, a = −2.599. Passes (bar: b ≤ 0 withdraws).** Championship shot
dominance carries over at about half strength, after a level drop of 2.6 shots on target a match.
corr(x, y) = +0.39.

**2. Ordering: Spearman(x, ppg) = +0.244, n = 15. Passes (bar: ρ ≤ 0 withdraws).** This is a
direction check and nothing more: the two-sided p is 0.38.

**Reported, not a bar, and it points the other way.** On the five clubs that carried stale E0 form,
that stale form ordered their ppg at ρ = +0.82, against +0.20 for E1 form on the same five. Five
clubs cannot carry a conclusion. It is recorded so that a NULL for Arm E later is not a surprise,
and so that nobody reads Arm R's premise, that stale form is worthless, as already established.

### Status

Both arms proceed to build, as registered. Next: implement `dc+sot-form-recent` and
`dc+sot-form+e1` on the covariate seam, with the five unit tests the pre-registration lists, then the
tuning-span check. `--family-size` stays 2.

## 2026-11-17 — BUILD and TUNING CHECK: `dc+sot-form-recent` is withdrawn; `dc+sot-form+e1` passes and goes to the gate

### What was built

Two new covariate terms, `sot_form_recent` and `sot_form_e1`, behind arms `dc+sot-form-recent` and
`dc+sot-form+e1`. **Production's `sot_form` and its `trailing_differential` are untouched.**

* **Shared trailing mean.** The new terms share a long-format trailing mean,
  `trailing_mean_bounded`. A unit test asserts it equals `trailing_differential` exactly when
  unbounded, so the recency arm differs from production in the bound and nothing else.
* **The map.** `promotion_map` fits the E1→E0 level and slope by OLS over completed promotions,
  memoised on a content hash because it is asked for twice per barrier.
* **Championship rows** reach the spec from `ctx.tiers`, so they are truncated at each barrier by
  `training_frame` exactly as E0 is. `pl compare` now hands extra divisions to the arms in
  `ARMS_NEEDING_TIERS` (`dc-tiers`, `dc-tiers3`, `dc+sot-form+e1`), which it did not do before.
* **Config.** `sot_form_recency_days: 365` and `sot_form_e1_min_promotions: 10`, each with its
  justification, and outer boxes for the two new coefficients matching `cov_sot_form`'s.
* **Tests.** `tests/test_stale_form.py` covers the five registered properties: a brute-force
  reading of the bound, the no-other-club property on the real corpus, the map as the OLS line, the
  fallback below the promotion minimum, and that no forecast row reads its own shots. It adds the
  unbounded identity above and a refusal to run the E1 term without Championship rows.
  **686 unit tests pass**, plus the corpus test.

### The tuning-span check

The bar was registered before the run: withdraw if the arm is not better than `dc+sot-form` on
2000-01..2005-06 (delta ≥ 0 or P(better) < 0.5). Walked with `run_arm` at
`tuning_min_train_matches`, as the `dc+sot-form` check was: 2,280 matches over 597 barriers from
2000-08-19.

```
arm                    delta      95% CI                  P(better)   verdict
dc+sot-form-recent   +0.00003  [-0.00008, +0.00014]        0.294      WITHDRAWN (delta >= 0)
dc+sot-form+e1       -0.00005  [-0.00021, +0.00011]        0.710      passes

per season          2000-01  2001-02  2002-03   2003-04   2004-05   2005-06
recent               0        0       -0.00001  -0.00001  +0.00010  +0.00011
e1                   0        0       -0.00001  -0.00001  +0.00015  -0.00040
```

**`dc+sot-form-recent` is withdrawn.** The registered defect-correction path does not reach it. That
path was written for an arm that fails gate 1 at the compare, and this one stopped one step earlier,
on a bar fixed in advance. Withdrawing a defect correction on a check registered as weak is
uncomfortable, and it is recorded rather than argued away. The finding is real: **on the tuning span,
dropping a promoted club's previous-spell form made the forecast slightly worse, not better.** That
agrees with the pre-flight's five-club note, where stale form ordered those clubs at ρ = +0.82. Old
Premier League shots are not worthless; a club's long-run level persists.

**`dc+sot-form+e1` passes**, weakly, as registered. Two facts qualify it:

* **The map is live for only a quarter of the walk.** 443 of 597 refits had fewer than 10
  completed promotions behind them and ran as the recency arm, which is why the two arms agree to
  the digit through 2003-04. The evaluation decades have 15 or more promotions behind every
  barrier, so the gate will see the map throughout, unlike this check.
* **The final map, a = −2.599 and b = +0.497, equals the pre-flight's to every printed digit.**
  It was fitted on the same 15 promotions through independent code, which is a check on both.

`cov_sot_form_e1` settles at +0.0288 against production's +0.030 to +0.034. The term does the same
job on the same scale.

### Next

The gate, with **`--family-size` 2 as registered**, although only one arm remains:

```
pl compare --arms dc+sot-form,dc+sot-form+e1 --family-size 2 --sensitivity --out gate_e1_sens.json
pl compare --arms dc+sot-form,dc+sot-form+e1 --family-size 2 --against-span output/gate_e1_sens.json --out gate_e1_test.json
```

## 2026-11-17 — RESULT: `dc+sot-form+e1` REJECTS — a clean null that does the right thing too weakly; the promoted-club line stays closed

The gate, with `--family-size 2` as registered, `dc+sot-form` as baseline. Both decades were run
from commit 3ccb920.

```
                      RPS (base -> arm)   delta     95% CI              P(better)  DM p   vs market
test 2016-26          0.1982 -> 0.1982   -0.0001  [-0.0004, +0.0002]    0.695    0.592  +0.0050 -> +0.0049
sensitivity 2006-16   0.1953 -> 0.1952   -0.0001  [-0.0003, +0.0001]    0.838    0.317      --

gate1 FAIL (P 0.695)   gate2 pass   gate3 FAIL   gate4 pass (0.838)   ->  REJECT
```

### It worked as designed, and it was not enough

**The gain is where the mechanism says it should be:**

```
change in RPS                     involves_promoted (n=1,080)   established_only (n=2,720)
sensitivity 2006-16                      -0.00036                      -0.00001
test 2016-26                             -0.00017                      -0.00004
```

**The map was live at every refit on both decades**, with no barrier below the promotion minimum. Its
trajectory is stable and agrees with the pre-flight's:

| decade | level a | slope b |
|---|---|---|
| sensitivity | −2.23 to −2.60 | +0.32 to +0.50 |
| test | −2.17 to −2.35 | +0.31 to +0.41 |

`cov_sot_form_e1` stays positive at every fit, with a mean of +0.034 and +0.045.

**So Championship shots do order promoted clubs, in the right direction, on both decades.** The
effect is two to four ten-thousandths of RPS on a sixth of the matches. Pooled, that is a tenth of
the detectable effect. The pre-registration's size paragraph predicted this outcome in advance, and it
is the outcome that happened.

### What closes, and what stays open

* **Promoted-club strength, all four routes, is now closed**, each on a different mechanism: a
  pooled E0+E1 fit, a group prior, general shrinkage, and now the club's own Championship shots. The
  last is the first to move the ordering the right way, and it still cannot reach the bar. Whatever
  separates promoted clubs beyond this is in information the corpus does not hold: squads, spend,
  the market's own view.
* **The stale-form defect remains in production.** Dropping it made the tuning span slightly
  worse (`dc+sot-form-recent`, withdrawn), and replacing it with Championship form is a null.
  Neither fix earns its place. A club's old Premier League form is a weak but not worthless prior on
  its level.

### Two engineering findings from the run

**1. The first test-decade run ran out of memory, and the cause was this arm.** Every fit keeps its
covariate spec, and each spec held a full-width copy of the Championship rows: 192 columns, held for
all 1,153 barriers. Fixed in 3ccb920 by keeping only the five columns the term reads. Bit-identity
was checked directly: at 11 barriers across the sensitivity walk, the term's values are
**identical** with full and slim rows, at fit time and at forecast time.

**2. The `pl` command is not BLAS-pinned, so CLI gate numbers move in the third decimal between
identical runs.** The sensitivity decade gave P(better) = 0.835 before the fix and 0.838 after, with
the baseline row identical and the term proven identical. The variation is in the fit's
floating-point summation order. `tests/conftest.py` pins OpenBLAS to one thread, and the 2026-08 entry
recorded why: deterministic summation, and 84 MB at import instead of 1,106 MB on this 16-core host.
The CLI never received the pin, so every `pl compare` in this ledger ran unpinned. **No recorded
verdict is near enough to its bar for this to matter.** It is still a gap in a project that asserts
byte-identity in six places, and it also inflated the memory that made finding 1 fatal.

## 2026-11-17 — CORRECTION: the run-to-run variation was a set-order bug in `promotion_map`, not BLAS; the CLI is now pinned anyway

The result entry above attributes the sensitivity decade's P(better) of 0.835 against 0.838 to
unpinned BLAS summation order. **That was wrong.** It was inferred from a plausible mechanism and
written down without a test, which is how this ledger has been wrong before.

### What was tested

The same `pl compare --arms dc+sot-form,dc+sot-form+e1` over 2026-27 to date, run twice per
configuration, with the BLAS variables removed from the environment. The reports were compared
byte for byte:

```
before the fix   pinned:   differ     unpinned: differ     only the e1 arm's numbers move
after the fix    pinned, PYTHONHASHSEED 1 vs 2:   byte-identical
                 unpinned, PYTHONHASHSEED 1 vs 2: byte-identical
                 pinned vs unpinned:              byte-identical
```

**The cause was mine.** `promotion_map` walked the promoted clubs in set order. Python randomises
string hashing per process, so the OLS summed its pairs in a different order on every run. The fits
are warm-started across barriers, and the resulting last-bit differences in the map grew into
third-decimal differences in P(better). The baseline was identical throughout, which should have
pointed here and not at BLAS. **Fixed by iterating in sorted order.** A test now computes the map
under four hash seeds in fresh processes and requires identical output. It fails without the fix.

**BLAS threading changes no number on this workload.** Pinned and unpinned reports are
byte-identical.

### What this does to the recorded gate result

The 2026-11-17 gate numbers for `dc+sot-form+e1` came from one arbitrary club ordering, so they are
reproducible only to about the third decimal. **The verdict cannot move:** P(better) of 0.695 and 0.838
against a bar of 0.95, with run-to-run spread under 0.01. They are left as recorded rather than
re-run, and this entry is the caveat. No earlier result in the ledger touches `promotion_map`.

### The pin, kept for its other reason

`plmodel/__init__.py` now sets the four BLAS thread variables to 1 with `setdefault`, before any
submodule can import numpy. Under `pl`, OpenBLAS now reports 1 thread where it reported 16. This
removes about a gigabyte of import-time commit on this host (1,106 MB against 84 MB, the 2026-08
measurement), which is what made the first test-decade walk fragile. It changes no output, as shown
above.

* An exported thread count is respected; a test covers it.
* A third test keeps the package's variable list identical to `tests/conftest.py`'s.
* **690 unit tests pass.**

## 2026-11-18 — LINE-UPS: a permitted source for 1992-2018 passes its checks, and a registered falsifier says recorded line-ups carry the news the model lacks

Arm 7 (line-ups and availability) has been blocked on data since 2026-08-20. Today's work asked whether
it can be unblocked from sources whose terms permit a private predictive model. **Nothing here touches
a match result in either evaluation decade, and no config value moves.**

### Sources, by what their own terms say (all read on 2026-11-18)

| source | covers | what its terms say | standing |
|---|---|---|---|
| FBref / Sports Reference | line-ups, substitution and goal minutes, back to 2006 | data-use page bars use "for purposes of ... supporting machine learning methods used to predict, classify, label, or score inputs"; bots limited to 10 requests a minute; custom datasets from $5,000 | **closed on terms** |
| Transfermarkt | full history | clause 11.1: no bots or screen scraping; no use "for the training or development of artificial intelligence (AI), including ... machine learning"; § 44b UrhG reserved | **closed on terms**, including as a manual verification tool |
| Fantasy Premier League | minutes and starts, flags | 2026/27 T&C 28(d): no "automated systems to access the Game and extract information"; clause 29 reserves "any Game data"; premierleague.com bars "creating a database" from its material | **closed on terms**; the public FPL archives were built the same way |
| worldfootball.net | line-ups and substitution minutes back to 2006 | personal, non-commercial use allowed; robots.txt has `Disallow: /` for `Claude-User`, `ClaudeBot` and other AI agents | human reading only; a permission request is drafted |
| Understat | 2014-15 on | site down ("We will come back soon"); robots.txt was `Disallow: /` when up | unavailable |
| European Soccer Database (Kaggle) | starting XIs 2008-16, no substitution minutes | ODbL tag, contents owned by the original source, no commercial use | redundant given the next row |
| **`pssguy/epldata`** (Andrew Clark) | **every Premier League match, Aug 1992 to May 2018**: starters, time on and off, cards, goal minutes, players with birth dates | **`License: MIT`**, compiled by the author over 25 years, "none of the data is official"; no updates after May 2018 | **usable**; downloaded to `data/cache/epldata/` (git-ignored), source commit `c61f77a` |

**A process note against myself:** I read three worldfootball.net pages through the Chrome agent before
its robots.txt was checked; that file disallows `Claude-User`. It will not be done again. Any check
against worldfootball.net is the owner's, by hand.

### `epldata`, structure check D1 (thresholds fixed in the plan before the data was opened)

Over 2006-07..2017-18:

* **Join:** 100% of matches in every season, on (season, home, away), which identifies a fixture
  uniquely here. A first pass with a ±3-day date window missed one: Crystal Palace v Everton, which
  `epldata` dates 17 April 2016 and the corpus dates 13 April, the rearranged midweek fixture. That
  was my join, not the data.
* **Scores:** agree in 99.7-100% of matches each season. Counting the goals table alone matters: it
  already credits own goals to the side that benefits, and `own_goals` is a separate statistic.
* **Starting elevens:** exactly 11 per side in 99.9-100% of team sheets.
* **Dates of birth:** present for 99.6-99.8% of players each season.
* **Benches:** 5 named substitutes to 2008, 7 from 2008-09, which is the real rule change.
* **Minutes:** coded consistently from 1998-99. Earlier seasons use a different time encoding, and
  an unused substitute carries `time_on = 0` exactly like a starter, so the build must read it as 0.

**D1 fails as written, on two records.** The plan required no substitution without a player going
off. Two have none: Kanu on at 69' for Portsmouth on 2008-11-08, and Bendtner on at 64' for Arsenal on
2014-01-01. Both are genuine source errors (a missing `time_off` for the player replaced), in about
9,100 team sheets.

**Accepted by the owner's decision, 2026-11-18, and recorded here because it runs against the rule.**
The reasons it was put to the owner on: both errors are in minutes, which the falsifier below does not
read, since it uses `started` only. D1 exists to catch a source thinning out over time, and this one
does not. **This waives a pre-set bar after seeing the result, in the direction that lets data
through**, which this project normally refuses. It is written down so it can be judged. The build
treats those two players' minutes in those two matches as unknown.

### The falsifier, as registered before the data was downloaded

The specification was written at 01:55:57 and the data first downloaded at 01:58:23. It is copied
here because the plan file sits outside the repository.

* **Data:** `epldata` line-ups and the corpus's Pinnacle prices, Friday (`PSH/PSD/PSA`) and closing
  (`PSCH/PSCD/PSCA`), both Shin de-vigged. 2012-13..2017-18, 2,279 matched matches, 2,259 with both
  sides scorable.
* **Outcome:** the Friday-to-close change in P(home) − P(away), SD 0.0462. No match result is read.
* **Feature, fixed with no alternatives:** for each side, its previous ten league matches; each
  player's weight is the share of those he started; the regulars are the eleven heaviest.
  * `new_absent` is the regulars' weight missing from today's eleven among those who started the
    previous match.
  * `old_absent` is the same among those who did not.
  * Each is taken home minus away. Sides with fewer than five previous matches are dropped.
* **Two details the plan left open, fixed before computing:** ties among regulars break on the most
  recent start, then player ID; "the placebo shows nothing" means its 95% interval includes zero.
* **Pass:** `new_absent` r ≤ −0.10, the same sign in 2012-16 and 2016-18, `old_absent` under half its
  size, and a placebo that gives each side another match's eleven from the same club-season shows
  nothing.

```
                         r        95% CI               n
new_absent, all       -0.182   [-0.222, -0.142]     2,259    bar -0.10        pass
  2012-16             -0.189   [-0.238, -0.141]     1,509
  2016-18             -0.168   [-0.238, -0.099]       750    same sign        pass
old_absent, all       -0.033   [-0.074, +0.008]     2,259    < half           pass
placebo new_absent    -0.020   [-0.061, +0.022]     2,259    includes zero    pass
placebo old_absent    +0.021   [-0.021, +0.062]
```

**It passes on every criterion.** When a regular who started last time drops out of the eleven, the
home-minus-away price moves against that side between Friday and kick-off. When the absence was
already known by Friday, it does not, because the Friday price already holds it. Recorded line-ups
carry the news the model is missing, and the split separates late news from known news.

**Reported, not part of the test:** dropping sides whose previous league match was more than 120 days
earlier, mainly promoted clubs reading a previous spell, gives `new_absent` −0.188 and `old_absent`
−0.034.

### What this does and does not establish

* **It establishes:** the feature measures what moves the line, on permitted data, at nearly nine
  standard errors.
* **It does not establish** that it improves forecasts. That needs the gates. The plan sized the
  realistic prize at about 0.001 RPS, against a detectable effect of 0.0007-0.00095 for a family of
  three, and up to twice that under season clustering (see the independent review of 2026-11-18).
* **The announced eleven exists about an hour before kick-off.** A forecast that uses it cannot be
  part of a Thursday or Friday freeze, and its fair benchmark is the closing line.
* **The blocker has moved, not gone.** `epldata` covers the tuning span and the whole sensitivity
  decade from one source with recorded starters. It covers only 2016-17 and 2017-18 of the test
  decade. **No permitted source for August 2018 onward is known.** The gates need it, and so does any
  live use.

### Next

1. Write to Andrew Clark, asking whether private model use is fine and whether the data continues
   past May 2018. If it does, one compiler and one schema span both decades.
2. Ask Heimspiel Medien (worldfootball.net) for 2016-17 to date, so two seasons overlap for an
   equivalence test.
3. A written-consent request to the Premier League, ranked last.

All three are drafts for the owner to send. Nothing has been sent.

## 2026-11-18 — CORRECTION: a self-collected FPL archive is not free of licence questions

The 2026-08-20 entry says a twice-daily FPL snapshot archive raises "no licence question about data
the project collects itself for research". **That is wrong.** The Fantasy Premier League 2026/27
Terms clause 28(d) forbids using "automated systems to access the Game and extract information from
the Game", for "any user of this website whatsoever", and clause 29 reserves "any Game data" pending
the Premier League's prior written consent. Checked against the terms text on 2026-11-18.

A separate assessment the same day also put the live value of FPL availability flags at about 0.0003
RPS (range −0.0003 to +0.0006). One live season detects roughly 0.0013-0.0027, so a credible live test
would take about 8-18 seasons. **The archive is not started.** The only open route is a
written-consent request.

---

## 2026-11-18 — DEFECT, PRE-STATED CHECK: the cold-start bar is measured against every club ever seen, not the current league

Written before the fix is coded or any walk is run.

### The defect

`fit_dixon_coles` pins a club at the league average until its effective (decay-weighted) history
reaches `min_effective_share` (0.15) of the **median club's**. The median is taken over every club
in the training history, and that roll only grows: at 2026-08-21 it holds 51 clubs and the median
one is a former member with 15.4 effective matches. The bar has fallen to about 2.3 effective
matches against the ~15 the config comment intends (15% of a current member's ~105). It was 3.9-8.9
across the sensitivity decade and 2.4-6.3 across the test decade. Found by an independent review and
confirmed here.

It reached live forecasts in 2026-27. Coventry were fitted after three scoreless matches, with attack
at the box edge (−3.0), and given 0.4% to win at Nottingham Forest on 2026-09-19. They won.

### The fix, as it will be built

1. The median is taken over clubs with a match in the 365 days before the fit's reference date:
   the current league plus anyone just relegated. If no club qualifies, every club is used as before.
2. **Box-edge guard.** A fitted club whose attack or defence ends at the strength box edge did not
   get an estimate; it ran out of room. Such a club is pinned with the cold-start clubs, the fit is
   redone once, and the club is reported by name.
3. `pl live` warns, without changing anything, when a forecast gives any outcome below 2%.
4. A unit test: a new club with three scoreless matches among established clubs stays pinned.

### The check, fixed now

This restores the documented rule rather than adding something new, so it is not asked to beat
production. It is asked to do no harm. `dc+sot-form` is re-walked on both decades under the shipped
and corrected rules, with the same code in the same process.

**It ships unless either decade's mean RPS gets worse by more than +0.0002.** That is about a third
of the gate's minimum detectable effect, and a real cost that size would show.

Reported alongside, not gating:
- paired-bootstrap intervals, i.i.d. and season-clustered
- log loss and the gap to the close
- the bar's range under each rule
- how often the box guard fires
- 2026-27 to date (n = 100). This season is where the defect was found, so it describes the fix
  and cannot test it.

The review's own emulation found −0.00017 (sensitivity) and −0.00011 (test). Those figures are not
this check. The walks below are.

---

## 2026-11-18 — RESULT: the cold-start correction passes its no-harm check and ships

`dc+sot-form` was walked under the shipped rule and the corrected rule, with the same code in the
same harness, on the cached corpus. The pre-stated bar was that neither decade's RPS may get worse by
more than +0.0002. **Both decades improve slightly, so the correction ships.**

| | sensitivity 2006-07..2015-16 | test 2016-17..2025-26 | 2026-27 to date (n = 100) |
|---|---|---|---|
| bar, shipped → corrected (eff. matches) | 3.9–8.9 → 13.4–16.4 | 2.4–6.3 → 13.1–16.4 | 2.1–2.3 → 14.6–15.3 |
| cold-start clubs per fit | 10.4 → 15.3 | 16.0 → 21.6 | 17.3 → 25.6 |
| RPS, shipped → corrected | 0.19533 → 0.19516 | 0.19824 → 0.19813 | 0.21733 → 0.21033 |
| **delta** | **−0.00017** | **−0.00011** | −0.00700 |
| i.i.d. 95% CI | [−0.00067, +0.00032] | [−0.00059, +0.00036] | [−0.0227, +0.0054] |
| season-clustered 95% CI | [−0.00050, +0.00015] | [−0.00041, +0.00018] | — |
| P(better), seasons better | 0.754, 7/10 | 0.681, 6/10 | — |
| log loss | 0.97441 → 0.97360 | 0.96503 → 0.96475 | 1.07803 → 1.02675 |
| lowest outcome probability | 0.0129 → 0.0118 | 0.0151 → 0.0147 | 0.0042 → 0.0435 |
| gap to the close (avg_closing) | — | +0.00496 → +0.00487 | **+0.0125 → +0.0055** |

What this shows:
- **On the decades, the change is neutral to slightly favourable and cannot be resolved.** It was not
  asked to be anything more. The review's emulation (−0.00017, −0.00011) is reproduced exactly by the
  real code.
- **On 2026-27, more than half of the season's shortfall to the market was this defect.** This season
  is where the defect was found, so the number describes the fix rather than testing it.
- **The box-edge guard never fired** in 2,180 decade fits or 32 season fits under the corrected rule.
  Under the shipped rule no decade fit reached the edge (largest |strength| 0.88 and 1.13), but six
  2026-27 fits did. With the active-club bar restored the guard is a backstop, not a working part.
  It stays because a value stopped by the box is never an estimate.
- **Every recorded 2026-27 figure that used the shipped rule was hurt by this defect,** including the
  +0.0125 in earlier entries. The figures stand as records of what shipped. From this entry on, the
  season's comparison against the market starts at +0.0055.

The walk cache was moved aside to `output/walk_cache.before-cold-start-fix`, not deleted. Its
fingerprint covers config, not code, so every entry in it describes the old rule.

---

## 2026-11-18 — RECORDED: three evaluation caveats from the independent review (season clustering, the 2013-14 shots break, the 2025-26 benchmark)

None of these changes a forecast or overturns an accepted result. Each changes how earlier numbers
should be read.

### 1. Gate 1's interval is about half as wide as it should be (review F2, checked here)

Gate 1's paired bootstrap (`metrics.paired_delta`) resamples matches. `dc+sot-form`'s gain over
`dixon-coles` does not arrive match by match. It arrives in team-season blocks: a club whose level
moves between seasons (Forest, Leicester, Southampton and Tottenham 2024-25; Chelsea, Brighton and
Newcastle 2022-23). Match-to-match autocorrelation is nil at short lags, so resampling by date or by
week agrees with the i.i.d. figure. Resampling by season does not.

| test decade, `dc+sot-form` − `dixon-coles` | SE | 95% interval |
|---|---|---|
| resample matches (as reported at acceptance) | 0.00051 | [−0.0032, −0.0012] |
| resample seasons | 0.00106 | [−0.0045, −0.0004] |

Per season: +0.0008, −0.0001, −0.0001, −0.0009, −0.0020, −0.0001, −0.0066, −0.0001, −0.0099, −0.0036.
The t statistic on season means is −2.02 on 9 df. The sensitivity decade is uniform (10 of 10
seasons negative, season SE 0.00030 against 0.00039 by match).

- **`dc+sot-form`'s acceptance stands.** The season-clustered interval still excludes zero, the
  sensitivity decade is uniform, and the tuning span was 6 of 6.
- **The headline interval was too narrow by about 2x.** With ten clusters even the percentile
  season bootstrap is a little narrow, and a t interval on season means is the conservative reading.
- **The MDE table is optimistic for effects that come in team-season blocks.** It was calibrated by
  injecting independent per-match noise. For such an arm, the effect detectable on the test decade
  is up to twice the 0.0007 (p50) / 0.00095 (p80) recorded. Every closed line whose falsifier used
  that MDE was judged against a bar that was, if anything, too easy to clear, so none reopens.
- Gate 3's Diebold-Mariano p-value inherits this through its HAC lag: 0.00003 at lag 8, 0.0011 at
  100, 0.013 at 380.
- The gap to the market is barely affected: [+0.0024, +0.0074] clustered against [+0.0028, +0.0071].

**From now on**, every gate-1 reading in this ledger quotes the season-clustered interval beside the
by-match one. `metrics.paired_delta_clustered` already exists but is not wired into gate 1.

### 2. Shots on target change definition in 2013-14 (review F3, the break checked here)

Mean shots on target per Premier League match falls from 14.24 (2012-13) to 8.92 (2013-14), while
total shots stay flat (25.1 → 26.9). Goals per shot on target rise from 0.196 to 0.310. The break
is source-wide, at different sizes:

| | factor 2012-13 → 2013-14 |
|---|---|
| E0 | ×0.63 |
| E1 | ×0.77 |
| E2 | ×0.84 |

The E0 differential's SD falls from 5.5 to 3.8. The trailing differential in `dc+sot-form` reads raw
counts, so for most of 2013-14 a club's 20-match window mixed two scales. From 2013 to about 2020 the
term was under-weighted by 15-45%, measured by its fitted coefficient with and without rescaling.

The review's full walks (not re-run here), with pre-2013-14 shots on target ×0.608:
- sensitivity −0.00026, CI [−0.00050, −0.00003], almost all of it 2013-14 to 2015-16;
- test −0.00012, CI [−0.00031, +0.00007].

That is real, below the gate's floor, and long since decayed out of live forecasts. Four things it
touches:
- **Gate 4 for `dc+sot-form`** was read on a decade containing the break. The effect is to
  understate the term slightly.
- **`dc+sot-form+e1`'s promotion map** regressed E0 form on E1 form across promotions from 2001.
  The E0/E1 scale ratio changed in 2013-14, so that regression pooled two regimes. This plausibly
  blurred a null that was already small; it does not reopen the line.
- **The tuning span** (2000-01..2005-06) is entirely old-definition.
- **The coefficient box `cov_sot_form: [-0.1, 0.1]`** was sized for a ±6 differential. The coefficient
  has doubled since 2022 (0.033 → 0.061) and has room left, but should be watched.

If shots work resumes, the differential should be expressed in units of the trailing league mean,
computed behind the barrier, so the term is scale-free. That is not worth a gate run on its own.

### 3. The market benchmark is redefined by its publisher (review F5, checked here)

Gate 2 benchmarks against `avg_closing` (football-data's `AvgC*`). The bookmakers behind it change:
- **2024-25:** VC, IW and V closing columns end; 1XB, BF and BFE appear.
- **2025-26:** BFD, BMGM, BV, CL and LB appear.

The average's margin is 0.039-0.042 from 2019-20 to 2024-25, then **0.057 in 2025-26 and 0.061 in
2026-27 to date**. `MaxC`'s summed implied probability goes from about −0.01 to +0.019.

**After Shin de-vigging, nothing has moved yet.** On the 2,490 rows from 2019-20 where all four have
closing odds, RPS is 0.19566 for `AvgC`, 0.19563 for `B365C`, 0.19557 for `MaxC` and 0.19573 for
Pinnacle. In 2025-26, `AvgC` scores 0.20470 and `B365C` 0.20484. Every gap to the close in this ledger
therefore stands.

It belongs beside the Pinnacle termination as a known discontinuity: a benchmark whose membership
changes is no longer quite the same benchmark. If the de-vigged average and bet365 ever separate by
more than 0.0005 in a season, gate 2 should be read against bet365 too.

---

## 2026-11-18 — BUILT: the three code follow-ups to the review's evaluation and live findings

### Gate 1 now prints its season-clustered interval beside it

`pl compare` now prints a second line under each gate-1 verdict, and the JSON report carries the same
result as `vs_baseline_by_season`. The line gives:
- the season bootstrap interval;
- a t interval on season means (n − 1 df), the conservative reading with ten clusters;
- how many seasons favour the arm.

**It is reported, not gated on.** The acceptance rule in `config.yaml` is unchanged; changing it is
the owner's decision. Every gate-1 reading in this ledger quotes the line from now on, as the earlier
entry today says.

### Two entries added to `KNOWN_DISCONTINUITIES`

Both are now listed in every coverage report:
- the 2013-14 shots-on-target definition change, in every division;
- the 2024-26 change in the bookmakers behind `AvgC*`.

### `pl live` checks the corpus is current before freezing (review F4)

Before this, `pl live` read the cached corpus and fetched only the fixture feed. Run without
`pl ingest` first, it would have frozen on a history missing the last round. It now:

1. **Fetches the current season file** (one request, the same file `pl ingest` reads, never cached).
   It refuses to freeze if the source has a result dated after the corpus's last one, or if the
   source cannot be reached. `--no-feed` remains the explicit way to freeze offline, and the frozen
   file then records that the check was not made.
2. **Sets aside fixtures dated before today** that the corpus still has as unplayed (postponed, or
   played and not ingested), and names them. Left in, the earliest would have become the barrier and
   the freeze would have gone back in time.
3. **Writes into each frozen file** the corpus's last training date and what the check found.

`pl live --dry-run` shows the check's result and whether a real run would refuse. Against the
source on 2026-11-18 both end 2026-11-08, so the corpus is current.

**Still open from F4:**
- each run still freezes only the earliest matchday date;
- frozen fixtures that never resolve (postponements) are not yet counted at scoring.

---

## 2026-11-18 — BUILT: `pl live` freezes the whole coming round in one run, and scoring accounts for every frozen fixture (rest of review F4)

### One run, the whole round

`pl live` used to freeze only the earliest unplayed date. A Friday run froze Saturday, and Sunday's
and Monday's fixtures were lost unless someone ran it again on each of those days. It now freezes
**every date of the coming round**, one file and one commit per date, as before.

A round runs from the earliest unplayed date through each following date, stopping before the first
date that would bring back a club already in the round. Friday to Monday is one round; a Tuesday on
which Friday's club plays again starts the next.

**What this costs, stated plainly.** A Sunday forecast frozen on Friday lacks Saturday's results,
which the backtest at the same barrier would have had. The rule bounds that cost: none of the missing
results is the Sunday club's own previous match, only other clubs' matches that move its rating
indirectly through the fit. Each frozen file records the count as `n_pending_before_barrier`.

A later run on Sunday finds that date already frozen and leaves it, because a frozen forecast is
never rewritten. Missing a weekend run is now the larger risk, and this removes it.

### Every frozen fixture accounted for at scoring

A frozen fixture is scored only on the date it was frozen for. A postponed match never matches that
key and used to drop out of scoring without trace. `pl live --score` now reports four counts:
- fixtures frozen;
- fixtures scored;
- fixtures still to come;
- fixtures past their date with no result.

Each unresolved fixture is named with its status:
- **rescheduled:** the same pairing was played on a later date. It is not scored, because the
  forecast was for a different date and different information.
- **no result yet:** postponed and not yet replayed, or played and not yet ingested.

### What is left of F4

Nothing. The review's three F4 items, the currency check (f793da3), freezing the whole round, and
counting unresolved fixtures, are all done. The first freeze itself still has not happened. It needs
the feed to publish the next round, `pl ingest`, then `pl live --dry-run` and `pl live`.

---

## 2026-11-18 — CLOSED: the independent review's remaining items (F6, F7, the market findings, CLOSED-LINES)

### The walk cache now keys on what the data says, not only which matches it is (review F6)

The fingerprint hashed the arm, the splits, the configuration and the pool's identity columns.
football-data.co.uk revises published rows, so a re-ingest that corrected a score, a shot count or a
price left every key unchanged, and a cached walk was served as if current.
- **The fix:** it now also hashes every column of every match the walk reads, training rows
  included, and the full contents of any multi-division frame. That takes 0.2 s for the E0 corpus.
- **Checked for real:** an identical re-run is served from the cache; a corrected shot count or score
  in a 2001 training row forces a fresh walk.
- `pl compare` never passed the cache, so no gate result was exposed. The scratch analyses were.
  Every key made before this entry is now unreachable, which is right.

### Partial shots windows (review F7): a design note, recorded rather than changed

A side with 1-19 recorded matches enters the form term with the mean of what it has, at full weight.
When either side is undefined, the whole term is zeroed. On the evaluation pools this affects 94 test
and 204 sensitivity matches, and the review's measurement is inside the noise, so nothing changes.

It does change how one closed line reads. `dc+sot-form-recent` replaced stale 20-match windows with
windows of one to three matches at full weight. Its +0.00003 tested stale form against very noisy
form, not against no form. CLOSED-LINES.md now says so.

### The market findings, re-checked on corrected production before recording

Re-run here on the test-decade walk of `dc+sot-form` under the corrected cold-start rule (n = 2,660
priced matches; my own script, not the review's):

| check | result |
|---|---|
| log pool of production with the close, weight fitted with each season held out | weight on the model 0.00-0.13; pool minus line +0.00017 |
| the same with the Friday line | weight 0.02-0.19; pool minus line +0.00014 |
| does model − Friday predict the Friday-to-close move? | slope −0.0002 |
| does model − close predict the home result beyond the close? | 0.024 ± 0.122 |

These match the review's figures. **The model holds no information the market lacks.** Mixing it into
the line makes the line worse, and its disagreements with the market predict nothing.

Totals and Asian handicap are not softer targets for this model: on over/under 2.5 it has 55% of the
market's skill against 86% on 1X2. That figure is the review's and was not re-run. All three are now
closed lines.

### CLOSED-LINES.md updated

- **The resolution floor** says the MDE table assumes evenly spread gains and is up to 2x optimistic
  for gains that arrive in team-season blocks. No closed line reopens, because each failed the easier
  bar.
- **Three closed lines added:** the log pool, the model's disagreement with the market as a signal,
  and totals as a softer target.
- **Two traps added:** the source redefining its own series (the shots break, the bookmaker set),
  and caches keyed on identity.
- **The standing conclusion** carries the review's split of the +0.0050 gap (≈0.0015 strength, ≈0.0022
  Friday news, ≈0.0013 after Friday), the +0.0036 gap to the Friday line, and the two open owner
  decisions.

### What remains from the review

- **The first freeze:** waiting on the feed to publish the next round.
- **Two owner decisions:**
  - lagged-odds ratings: a form of the market as input. If yes, a half-day tuning-span falsifier,
    then pre-registration as a family of one;
  - whether the stated target becomes the Friday line, with the close kept as a reported diagnostic.

Every finding (F1-F7) is now fixed or recorded.

---

## 2026-11-18 — DECISION: two tracks, and the Friday line as the target

The owner answered two open questions:
- **Market prices as an input** (parked since 2026-09-23) and **lagged-odds ratings** (from the
  independent review): **both tracks**. The project keeps an independent model and adds a separately
  named market-informed one, with the bookmakers as the yardstick for both.
- **The target** (from the review): **the Friday line**, with the close kept as a reported
  diagnostic.

### The two tracks, as now written into the acceptance rule

| | independent | market-informed |
|---|---|---|
| reads | goals, shots, dates and other match facts only | any bookmaker price, past or this match's own |
| production | always the best independent arm | never |
| adopted if | it beats independent production under the four gates | it beats independent production under the four gates |
| gate 2 against | the Friday line | the Friday line; **the close** if it reads its own match's pre-close prices |

The last cell is the guard against a circular comparison: a model fed this match's Friday odds
cannot be credited for matching the Friday odds. Every arm declares its track where it is registered
(`register(name, track=..., reads_match_prices=...)`), and a test pins every arm registered so far as
independent.

### The Friday target

football-data.co.uk collects its pre-close prices on Friday afternoon (Tuesday for midweek rounds).
The model forecasts before kickoff without team news, so the Friday line is the information-matched
market. The close adds news the model can never see.

`odds.gate_benchmark` is now `bet365`'s pre-close line, chosen over the Friday market average
because it covers both decades. Measured on corrected production (the walks from the cold-start
check):

| market | test decade | sensitivity decade |
|---|---|---|
| bet365 Friday (**the gate**) | +0.0041 (3,800 matches) | **+0.0019** (3,800) |
| Friday market average | +0.0035 (2,660) | not published |
| the close, market average (the old gate) | +0.0049 (2,660) | not published |

**What changed and what did not:**
- **The verdicts did not change.** Gate 2 compares an arm's gap with the baseline's on the same rows,
  so the benchmark cancels out of the verdict. `dc+sot-form` beat `dixon-coles` on the full test
  decade, so it passes gate 2 on the new benchmark too.
- **Coverage did change.** Gate 2 is evaluable on the sensitivity decade for the first time, and on
  all 3,800 test-decade matches rather than 2,660.
- **The headline moved, and that is not progress.** The gap reads +0.0041 instead of +0.0049 because
  the stick is fairer, not because the model improved.
- **The sensitivity decade's gap is less than half the test decade's.** That is new information:
  either the market has sharpened or the model has lost ground since 2016. Not yet explained.

### What was built

- **`config.yaml`:**
  - the rule text: gate 2 on the Friday line, the close for arms reading their own match's prices,
    and the two-track paragraph;
  - `gate_benchmark: bet365`, `informed_gate_benchmark: avg_closing`;
  - diagnostics `[avg_preclose, avg_closing, pinnacle_closing]`.
- **`pl compare`:**
  - scores every arm against each diagnostic market and prints them under "other markets";
  - prints gate 2's benchmark in its reason line;
  - names any market-informed arm.
- **`pl live`:**
  - each frozen file records every arm's track;
  - each file records the Friday prices the feed carried at the freeze, raw and de-vigged. That is
    the only Friday line that matches a live forecast exactly;
  - `pl live --score` scores that frozen market beside the arms.
- **Tests:**
  - the rule text is pinned anew;
  - an arm reading its own prices cannot register as independent, and is gated on the close;
  - the Friday market is frozen and scored.

The unit suite passes. The real-corpus odds tests pass: gate-2 coverage is 3,800 on the test decade.
`pl compare` was smoke-run on both decades.

### Next on the market-informed track

Lagged-odds ratings is its first candidate. The step is the half-day falsifier on the tuning span
only, then pre-registration as a family of one. The tuning span has bet365 prices only from 2002-03,
so the falsifier has four tuning seasons, not six. Not started.

---

## 2026-11-18 — PRE-REGISTRATION: lagged-odds ratings, the first market-informed candidate, tuning-span falsifier

Written and committed before the falsifier's code is written or run. The arm and its evidence so far
are the independent review's (2026-11-18), measured on the evaluation decades with a half-life read
off those decades, so they are a reason to look, not a result:
- test −0.0024, CI [−0.0039, −0.0009];
- sensitivity −0.0010.

### The idea

Fit each team's attack and defence to the goal rates implied by bookmakers' prices for its
**earlier** matches, never the match being forecast, then forecast with those ratings. A price is a
near noise-free reading of strength, and it already reflects injuries, transfers and managers at the
time. **Track: market-informed** (it reads bookmaker prices). It does not read its own match's
prices, so its gate 2 is the Friday line like every other arm. It can never become production.

### The estimator, fixed now (the review's, unchanged)

1. **Prices:** bet365 pre-close where present (2002-03 on), William Hill pre-close otherwise
   (2000-01 and 2001-02). Both are pre-close single books, de-vigged by Shin.
2. **Implied rates:** each priced match's home and away goal rates are the pair whose independent
   Poisson 1X2 probabilities reproduce its de-vigged home and away probabilities. The inversion must
   reproduce them to within 1e-6.
3. **Ratings:** weighted least squares of log implied rates on intercept, home advantage, attack and
   defence. Only priced E0 matches **strictly before** the forecast date and within 1,500 days, with
   exponential decay at half-life h and ridge 0.05 on the team terms.
4. **Forecast:** independent Poisson 1X2 from the fitted rates.

### The check, fixed now

- **Pool:** 2002-03..2005-06, inside the tuning span, 1,520 E0 matches. Neither evaluation decade
  is touched.
- **Comparator:** production `dc+sot-form`, walked over the same pool with `run_arm` at
  `tuning_min_train_matches`, as the earlier tuning checks were.
- **Half-life:** chosen from {15, 30, 60} days, the grid the review stated in advance, by pooled RPS
  on this pool. This is what the tuning span is for. All three are reported.

**Withdraw unless BOTH hold:**
1. **Better than production:** the chosen half-life's paired RPS delta against `dc+sot-form` is
   below 0, with P(better) ≥ 0.5. This is the same weak bar as the earlier tuning checks.
2. **Placebo:** permute the implied rates among matches **within each season**, keeping dates and
   team labels, and refit at the chosen half-life. The placebo must **not** beat production
   (delta ≥ 0). If shuffled prices do as well, the gain comes from the method, not from what the
   prices know.

Reported, not gating: the season-clustered interval (four seasons, so wide), per-season deltas, the
gap to the same match's bet365 Friday price (the gate benchmark; expected positive, since the ratings
cannot beat the market), and the inversion error.

**If it passes:** pre-registration as a family of one, a build as a registered market-informed arm,
then both decades through `pl compare`. **If it fails:** it is withdrawn and recorded in
CLOSED-LINES.md.

---

## 2026-11-18 — RESULT: lagged-odds ratings pass the tuning-span falsifier

Run exactly as pre-registered (commit 6f8491b). The script and outputs are in
`docs/plans/2026-11-18-lagged-odds/` (git-ignored).

### Setup checks
- **Prices:** 2,274 priced E0 matches from 2000-08-19 were used, 754 of them from William Hill
  (before bet365 starts in 2002-03).
- **Inversion:** reproduces every de-vigged price to within 1.1e-13.
- **Production walk:** 398 barriers over 1,520 matches, 2002-03..2005-06.

### Result

| half-life | RPS | vs `dc+sot-form` | 95% CI (by match) | P(better) |
|---|---|---|---|---|
| production | 0.20016 | | | |
| 15 d | 0.19932 | −0.00084 | [−0.00308, +0.00138] | 0.774 |
| **30 d (chosen)** | **0.19859** | **−0.00157** | [−0.00373, +0.00050] | **0.931** |
| 60 d | 0.19875 | −0.00141 | [−0.00349, +0.00060] | 0.918 |

- **Per season at 30 days:** −0.00114, −0.00219, −0.00289, −0.00008. All four favour the ratings.
  The season-clustered interval [−0.00254, −0.00061] rests on four clusters and is not to be leaned
  on.
- **Placebo** (implied rates permuted within each season, 30 days): RPS 0.23051, **+0.03035** worse
  than production, CI [+0.02353, +0.03701], P(better) 0.000. With the prices attached to the wrong
  matches the ratings are useless, so the gain comes from what the prices say about these teams, not
  from the method.
- **Gap to the same match's bet365 Friday price** (the gate benchmark), all 1,520 matches: ratings
  **+0.00074**, production +0.00232. The ratings close two-thirds of production's gap to the Friday
  line on these seasons, and still do not beat it, as expected.

### Verdict: PASSES both registered conditions

1. Better than production: delta −0.00157 < 0, P(better) 0.931 ≥ 0.5.
2. The placebo does not beat production: +0.03035 ≥ 0.

The chosen half-life (30 days) is the one the review read off the evaluation decades. Here it was
chosen on the tuning span alone, from a grid fixed in advance, so it is now a legitimate selection.
The size on the tuning span (−0.0016) sits between the review's two decade figures (−0.0024 test,
−0.0010 sensitivity).

### What this does not establish

The bar was deliberately weak, and P(better) 0.931 on 1,520 matches is not a gate result. Nothing is
accepted.

### Next, as registered

Pre-register `dc-odds-ratings` (name provisional) as a family of one on the market-informed track,
with:
- the estimator above, half-life fixed at 30 days;
- ridge 0.05 and a 1,500-day lookback.

Then build it as a registered arm (`track=market-informed`, `reads_match_prices=False`) with tests,
and put it through `pl compare` on both decades against `dc+sot-form`.

---

## 2026-11-18 — PRE-REGISTRATION: `odds-ratings`, a family of one on the market-informed track

Written and committed before the arm is built or either decade is walked with it.

### The arm

`odds-ratings` is the estimator that passed the tuning-span falsifier, unchanged:
1. **Prices:** bet365 pre-close, with William Hill pre-close where bet365 is absent, de-vigged by
   Shin.
2. **Implied rates:** each priced match is inverted to the independent-Poisson goal rates that
   reproduce its home and away probabilities.
3. **Ratings:** weighted least squares of log implied rates on intercept, home advantage, attack and
   defence. Only priced matches strictly before the barrier and within 1,500 days, with half-life
   **30 days** (chosen on the tuning span) and ridge 0.05 on team terms.
4. **Forecast:** independent Poisson 1X2.

All four settings go into `config.yaml` with these values and are not tuned again.

**Track:** market-informed, `reads_match_prices=False`. It reads earlier matches' prices only, never
the forecast match's own, so gate 2 is the Friday line as for every arm.

### The run, fixed now

- **Comparator:** `dc+sot-form`, independent production.
- **Family size:** 1.
- **Commands:**

```
pl compare --arms dc+sot-form,odds-ratings --family-size 1 --sensitivity --out gate_odds_sens.json
pl compare --arms dc+sot-form,odds-ratings --family-size 1 --against-span output/gate_odds_sens.json --out gate_odds_test.json
```

**Accepted onto the market-informed track iff all four gates pass** on the test decade, with the
sensitivity decade supplying gate 4. Gate 2 is now evaluable on both decades (bet365 Friday covers
them at 100%).

The season-clustered interval is quoted beside gate 1, as the ledger now requires.

**What acceptance means here.** `odds-ratings` becomes the market-informed track's model: frozen live
beside production and reported under that name. **It does not become production.** Production stays
`dc+sot-form`.

### Expectations, stated so they can be wrong

| span | estimate | source |
|---|---|---|
| test decade | about −0.0024 | the review, evaluation-span half-life |
| sensitivity decade | about −0.0010 | the review, evaluation-span half-life |
| tuning span | −0.0016 | measured, P 0.931 |

The per-match SD of this differential is large (the review measured about 0.047). The by-match MDE
for a family of one is therefore about 0.0017, and the season-clustered one can be up to twice that.
**The test decade may clear gate 1; the sensitivity decade is expected to lean the right way without
resolving**, which is all gate 4 asks.

---

## 2026-11-18 — RESULT: `odds-ratings` passes all four gates and is accepted onto the market-informed track

Run exactly as pre-registered (4f54934), against code committed before the run (cf00da1). Reports:
`output/gate_odds_sens.json` and `output/gate_odds_test.json`.

### Test decade, 2016-17..2025-26 (3,800 matches, 1,153 barriers)

| | `dc+sot-form` | `odds-ratings` |
|---|---|---|
| RPS | 0.1981 | **0.1958** |
| log loss | 0.9648 | 0.9572 |
| skill | 17.1% | 18.1% |
| gap to bet365 Friday (the gate) | +0.0041 | **+0.0019** |
| gap to the Friday average (n = 2,660) | +0.0035 | +0.0022 |
| gap to the close (n = 2,660) | +0.0049 | **+0.0035** |
| gap to Pinnacle's close (n = 3,630) | +0.0055 | +0.0031 |

| gate | result |
|---|---|
| 1 | **pass**: −0.0023, 95% CI [−0.0037, −0.0008], P(better) 0.999 |
| 1, by season (reported) | CI [−0.0038, −0.0007], t on season means [−0.0042, −0.0004]; 8 of 10 seasons favour the arm |
| 2 | **pass**: gap to the Friday line +0.0019 against production's +0.0041 |
| 3 | **pass**: Diebold-Mariano p = 0.0020 (family of 1); the loss differential favours the arm |
| 4 | **pass**: sensitivity P(better) 0.889 ≥ 0.5 |

Per season: −0.0067, −0.0025, −0.0042, **+0.0023** (2019-20), −0.0009, −0.0026, −0.0033, −0.0048,
−0.0014, **+0.0011** (2025-26). Log loss improves by 0.0075.

### Sensitivity decade, 2006-07..2015-16 (3,800 matches, 995 barriers)

- **Delta:** −0.0008, CI [−0.0022, +0.0005], P(better) 0.889, DM p 0.226. By season the interval is
  [−0.0026, +0.0011]; 7 of 10 seasons favour the arm.
- **Gap to bet365 Friday:** +0.0010 against production's +0.0019, the first market comparison this
  decade has had.
- **On its own this decade would not pass,** as the pre-registration expected: it leans the right
  way without resolving, which is all gate 4 asks.

### Against the expectations stated in advance

| span | expected | measured |
|---|---|---|
| test decade | about −0.0024 | **−0.0023** |
| sensitivity decade | about −0.0010 | **−0.0008** |
| tuning span | −0.0016 | (the falsifier) |

Both decades land where the review's numbers put them, now under a half-life chosen on the tuning
span rather than read off these decades.

### What this means, and what it does not

- **`odds-ratings` is the market-informed track's model.** It is the most accurate forecaster this
  project has built.
- **It does not become production, by the rule.** Production stays `dc+sot-form`, the best
  independent model.
- **It still does not beat the market:** +0.0019 behind the Friday line and +0.0035 behind the
  close. It gets most of the way to "what the market thought of these teams last week" and no
  further. Its remaining gap is match-specific news, which is the line-up line's target.
- **The gain is the market's knowledge, not the project's.** By construction it cannot say anything
  the market does not already know; that is why it sits on its own track.

### Next, by the acceptance rule

"An accepted variant earns a hyperparameter retune BEFORE production wiring." Read here, wiring
means adding the arm to `pl live`'s frozen set. Two settings were not tuned:
- the ridge (0.05);
- the half-life, chosen from only three points.

The retune is a tuning-span grid on ridge and half-life, with interior optima required, run before
the arm is frozen live. Not started.

---

## 2026-11-18 — PRE-REGISTRATION: the retune `odds-ratings` earned by acceptance

The rule: "an accepted variant earns a hyperparameter retune BEFORE production wiring". For this
track, wiring means joining `pl live`'s frozen set. The protocol is `dc+sot-form`'s retune
(2026-09-23), unchanged. Written and committed before the grid runs.

- **Pool:** 2002-03..2005-06, the tuning-span seasons where the ratings exist: 1,520 matches over
  398 barriers at `tuning_min_train_matches`. No evaluation season is read.
- **Axes and grids:**
  - half-life: {10, 15, 20, 30, 45, 60, 90} days;
  - ridge: {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5}.
  - The lookback is not an axis: at 30 days, a match 1,500 days old already weighs 2^-50.
- **Search:** coordinate descent from the incumbent (30 days, 0.05):
  1. half-life at the current ridge;
  2. ridge at the winning half-life;
  3. repeat until neither moves.
  Point estimates of pooled RPS. A winner on a grid edge extends that edge by one step before it can
  stand.
- **Rule 1, the verdict:** the final winner against the incumbent through `selection_is_resolved`,
  clustered by season. Four clusters make resolution hard, and that is the honest consequence of the
  window's size. **Resolved** means the values move and both registered gate runs are repeated with
  the new values. **Unresolved** means the incumbent stands, as it did for `dc+sot-form`.
- **Rule 2, stationarity:** team strength demonstrably moves on this window (the falsifier's ratings
  spread to ±0.8), so a half-life is selectable here.

Whatever the verdict, the arm then joins `pl live`'s frozen set beside production, under its track's
name.

---

## 2026-11-18 — RETUNE: `odds-ratings` — the search did not converge, nothing it found is resolved, and the incumbent stands; WIRED into `pl live`

Run as pre-registered (bde4819) on 2002-03..2005-06 (1,520 matches). The script and log are in
`docs/plans/2026-11-18-lagged-odds/` (git-ignored). The incumbent reproduced the gate's arm exactly
(RPS 0.198589) before the search began.

### What the surface looks like

```
HL at ridge 0.05        10 0.20068  15 0.19932  20 0.19872  30 0.19859  45 0.19866  60 0.19875  90 0.19900
ridge at HL 30          ... 7.8e-5 0.19849  0.005 0.19854  0.02 0.19855  0.05 0.19859  0.1 0.19866  0.5 0.19932
HL at ridge ~0          10 0.19847  15 0.19837  20 0.19841  30 0.19836  45 0.19849  60 0.19862  90 0.19892
```

- **The half-life is flat between 15 and 30 days and interior at every ridge.** Shorter than 15 or
  longer than 45 costs real accuracy.
- **The ridge has no interior optimum.** Less ridge is better at every half-life, all the way to
  zero, and the edge extension followed it down to 6e-10. The ridge buys nothing on this window.

### What went wrong with the protocol, stated plainly

- **The descent never satisfied its stopping rule.** It alternated between (15 days, ridge ≈ 0) and
  (30 days, ridge 7.8e-5) until a five-cycle cap that I wrote into the script, and **that cap was
  not in the pre-registration.** So there is no registered winner.
- **The pre-registered verdict function was given the cycle-5 point anyway** and reported
  "resolved" (−0.00010, clustered CI [−0.00014, −0.00005]). With four clusters a percentile
  bootstrap is nearly degenerate, so the ledger's own conservative reading, a t interval on the
  season means, was computed beside it:

| candidate vs incumbent (30 d, 0.05) | delta | t interval on 4 season means |
|---|---|---|
| 30 d, ridge 7.8e-5 (the cycle-5 point) | −0.00010 | [−0.00018, −0.00002] |
| 30 d, ridge ≈ 0 (the lowest RPS seen) | −0.00023 | [−0.00065, +0.00020] |
| 15 d, ridge ≈ 0 | −0.00021 | [−0.00057, +0.00014] |
| 30 d, ridge 0.005 | −0.00005 | [−0.00011, +0.00001] |

### Verdict: the incumbent stands (30 days, ridge 0.05)

- **No registered winner exists,** because the search never stopped.
- **The best points it found are not resolved** on the conservative reading.
- **Even the one narrow interval excluding zero is worth 0.0001,** a tenth of what the gates can
  detect.

The ledger's rule is that post-hoc reading may only withdraw, never advance. Moving a value here
would advance on a reading the pre-registration did not make, so nothing moves and the gate results
stand as run.

**Recorded and not acted on:** the ridge is doing nothing useful. A future build might drop it.
That would be a change of estimator, and it needs its own registration.

**For the next retune:** the cycle cap goes into the pre-registration, and so does what happens when
the descent oscillates.

### Wired into `pl live`

- **The default frozen set** is now `dc+sot-form, odds-ratings, dixon-coles, home-rate, uniform`.
  Production leads; the market-informed model sits beside it under its own name.
- **A market-informed arm that fails** (for example, prices not yet published) is recorded in the
  frozen file's `arm_errors` and skipped, so it never costs the production freeze. An independent
  arm failing still stops the freeze.
- **Rehearsed on the real corpus** with a made-up fixture list in a scratch folder: all five arms
  froze in 11 s, with no errors and the Friday prices recorded. Nothing was committed.
- Two unit tests cover the skip and the default set. The unit suite passes.

---

## 2026-11-21 — DIAGNOSTIC: why production's gap to the Friday line doubled between the decades

Production's gap to bet365's Friday line is **+0.0019 on 2006-16 and +0.0041 on 2016-26**. The
question: has the model lost ground, or has the market got sharper? This is a diagnostic only: no
arm, no gate, nothing changes. Script and outputs are in `docs/plans/2026-11-21-gap-diagnostic/`
(git-ignored).

### Method

The gap splits into two parts:
- **strength:** production minus `odds-ratings`. `odds-ratings` knows the market's view of team
  strength from earlier matches.
- **news:** `odds-ratings` minus the Friday line, i.e. what the market knows about this match
  specifically.

"Skill" is a forecast's improvement on a uniform 1/3-1/3-1/3. "Share captured" is the model's skill
over the market's, which corrects for a league that may simply have become more or less
predictable. Decade differences come with a season bootstrap.

### Result

| | 2006-16 | 2016-26 | change | season-bootstrap 95% CI |
|---|---|---|---|---|
| gap to the Friday line | +0.0019 | +0.0041 | +0.0023 | [−0.0001, +0.0046] |
| strength part | +0.0008 | +0.0023 | +0.0015 | [−0.0010, +0.0039] |
| news part | +0.0010 | +0.0019 | +0.0008 | [−0.0006, +0.0021] |
| market's skill | 0.0415 | 0.0451 | +0.0036 | [−0.0064, +0.0135] |
| model's skill | 0.0396 | 0.0409 | +0.0013 | [−0.0075, +0.0101] |
| share of the market's skill captured | 95.5% | 90.8% | −4.6 pts | [−9.4, +0.2] |

**Robustness, against a closing line both decades share** (Pinnacle close, 2012-16 against 2016-26):
**+0.0030 → +0.0055.** The gap roughly doubles against the close as well. So the change is not an
artefact of when football-data collected its "Friday" prices.

### What it says

1. **The model has not got worse.** Its own skill is flat to slightly up (0.0396 → 0.0409).
2. **The market got better faster.** Its skill rose more (0.0415 → 0.0451), and the share the model
   captures fell from 95.5% to 90.8%.
3. **Both parts of the gap grew.**
   - The strength part, which is what the market knows about teams from week to week, grew most:
     0.0008 → 0.0023.
   - The news part, which is what it knows about this match, grew from 0.0010 to 0.0019.
   The market has improved at exactly the two things this project's data cannot see: squad and
   manager changes, and team news.
4. **It is borderline, not resolved.** Every change's season-bootstrap interval just includes zero,
   because ten seasons a side cannot separate a trend from noise. The direction is consistent
   across both parts and both benchmarks; the size is not established.

### Seasons that stand out (gap to the Friday line)

- **2013-14 (+0.0065), almost all strength (+0.0066).** This is the season of the shots-on-target
  redefinition (2026-11-18 entry). The form term read two scales that season, and the
  harmonisation the review measured recovered about −0.0013 of it.
- **2016-17 (+0.0098), mostly strength (+0.0067).** Every model in this project lags a summer of
  large managerial change. The market priced it in at once; goals and shots took months.
- **2022-23 and 2023-24 (+0.0070, +0.0067).** Both parts are elevated.
- **The model is level with or ahead of the market in 2008-09, 2012-13, 2015-16 and 2019-20.** In
  2015-16 (Leicester's season) the strength part is −0.0057: the market's view of the clubs was
  more wrong than the goals were.

### The consequence for what to work on

- **The independent model's gap is not something to fix by modelling goals and shots better.** On
  that data the model keeps pace with the game, and the evidence of this whole ledger agrees.
- **What widened the gap is information the project does not hold:** squad and manager changes
  (the strength part) and team news (the news part).
- **Line-up data is aimed at both.** It is the one route that could reverse the trend for either
  track.

---

## 2026-11-24 — INSTRUMENT and BASELINE: the goal-market yardstick (`pl goals`)

Every selection in this project was made on home/draw/away RPS, which is nearly blind to how many
goals are scored. So the goal markets `pl predict` prints have never been measured. `pl goals`
(eval/goal_markets.py, 704fef8) measures them for any arm whose forecast is a full scoreline
distribution. It is measurement only, not a gate.

It rebuilds each arm's scoreline grid from the fit the arm left behind, and checks the grid
reproduces the arm's own home/draw/away to 1e-9, so the markets scored are the forecast the gates
judged. "Skill" is improvement in Brier score over climatology, the base rate of the five seasons
before the pool. Market comparisons use proportionally de-vigged two-way prices. Handicaps are
scored on half-goal lines only (about 23% of priced matches), because whole and quarter lines can
refund all or half the stake.

Logs are in `docs/plans/2026-11-24-goal-markets/` (git-ignored); reports are
`output/goals_<arm>_<span>.json`.

### Baseline, test decade (2016-17..2025-26, 3,800 matches)

| | `dc+sot-form` (production) | `dixon-coles` | `odds-ratings` |
|---|---|---|---|
| expected / scored total goals | 2.776 / 2.835 (**−2.1%**) | 2.773 / 2.835 | 2.582 / 2.835 (**−8.9%**) |
| expected / scored away goals | 1.236 / 1.280 (**−3.4%**) | 1.235 / 1.280 | 1.138 / 1.280 |
| over 2.5: skill over climatology | +1.8% | +1.7% | +0.4% |
| both teams to score: skill | **+0.4%** | +0.4% | −0.8% |
| each side to score / clean sheet: skill | +6.0 to 6.3% | +5.7 to 5.9% | +5.8 to 6.0% |
| win to nil: skill | +7.0 / 7.9% | +6.5 / 7.4% | +7.0 / 8.2% |
| total-goals RPS (climatology 0.1470) | 0.1448 | 0.1450 | 0.1463 |
| exact-score log loss (climatology 3.0894) | **2.9358** | 2.9449 | 2.9388 |
| over/under vs the Friday average: Brier gap, share of market skill | +0.0030, **60%** | +0.0032, 56% | +0.0065, **13%** |
| over/under vs the close (n = 2,660) | +0.0030, 62% | +0.0033, 57% | +0.0056, 29% |
| handicap vs the Friday average (half lines, n = 862) | +0.0052 | +0.0072 | **+0.0042** |

### Baseline, sensitivity decade (2006-07..2015-16, 3,800 matches)

| | production | `dixon-coles` | `odds-ratings` |
|---|---|---|---|
| expected / scored total goals | 2.619 / 2.677 (−2.2%) | 2.617 / 2.677 | 2.327 / 2.677 (**−13.1%**) |
| over 2.5: skill | +0.5% | +0.4% | **−2.4%** |
| both teams to score: skill | +0.5% | +0.5% | −2.5% |
| over/under vs the Friday average: gap, share | +0.0038, **24%** | +0.0041, 19% | +0.0111, negative |
| handicap vs the Friday average (n = 874) | +0.0011 | +0.0038 | **−0.0008** |

### What it shows

1. **Production under-predicts goals by about 2% on both decades, most of it away goals (−3%).**
   This confirms the 2026-08-21 measurement with a second instrument. It is constant enough to be a
   level error, not noise.
2. **Production's over/under skill is small:** 60% of the market's on the test decade, 24% on the
   sensitivity decade. Its skill over a base rate is 1.8% and 0.5%.
3. **Both teams to score has essentially no skill for any model** (+0.4%). Nothing here knows more
   than the base rate about whether both sides score. The data has no market for it to be judged
   against.
4. **Each-side-to-score, clean sheets and win to nil do have skill (6-8%).** Who scores against whom
   is mostly a strength question, which the model answers well.
5. **Exact scores beat climatology clearly** on both decades.
6. **`odds-ratings` is good at margins and bad at totals.**
   - It is the best of the three on handicaps: it beats the Friday market on the sensitivity
     decade (−0.0008).
   - It under-predicts goals by 9-13%, and its over/under skill is near zero or negative.
   - The mechanism is the inversion. It fits independent-Poisson rates to reproduce each match's
     home and away probabilities. Independent Poisson produces too few draws at realistic rates, so
     matching the market's draw-heavy prices pulls both rates down. A 1X2 price pins down who is
     better, but its implied goal level is biased.
   - This is the clearest case yet for adding over/under prices to it.
7. **Production beats plain `dixon-coles` on every goal market,** a little. The shots term helps
   here too.

### What it points at

- **Market-informed track:** invert the over/under price together with the 1X2 price, so the level
  comes from the market that prices it. The baseline makes the expected gain on totals large
  (`odds-ratings` sits at 13-30% of the market's skill there).
- **Independent track:** the 2% goal-level error is now measurable. A level correction, or a faster
  memory for the level, can be judged on this instrument instead of on home/draw/away RPS, which
  cannot see it.
- **Both teams to score:** there is no skill to protect and no market to judge against, so it is
  not worth targeting directly.

---

## 2026-11-24 — PRE-REGISTRATION: `odds-ratings-ou`, over/under prices in the market-informed ratings (tuning-span falsifier)

Written and committed before any forecast of this candidate is scored. Only the price inversion has
been run, which reads prices and no results.

### Why

The goal-market baseline (66b8b67) found that `odds-ratings` under-predicts goals by 9-13% and has
little or no over/under skill, while being the best model on handicaps. The cause is its inversion:
it fits independent-Poisson rates to each match's home and away probabilities, and independent
Poisson gives too few draws, so matching the market's draw-heavy prices pulls both rates down.

### The candidate

Identical to `odds-ratings` (half-life 30 days, ridge 0.05, lookback 1,500 days, independent
Poisson forecast) except for the inversion:
- **Where a match has both a 1X2 and an over/under price:** the rates are the pair that reproduces
  the **supremacy**, P(home) − P(away), and **P(over 2.5)**. The level then comes from the market
  that prices it, and the draw is left to fall where the model puts it. Over/under prices are
  pre-close (bet365, then Gamebookers, then the Betbrain average, then football-data's average),
  proportionally de-vigged. They are 100% from 2002-03 and absent before.
- **Otherwise:** the incumbent's 1X2-only inversion.

The inversion check (prices only): 9,228 matches inverted to 1e-12. The implied goal level is 2.75 a
match. The implied draw is 22.9% against the market's 24.7%. **That shortfall is the risk this
candidate carries for home/draw/away.**

### The falsifier, fixed now

**Pool:** 2002-03..2005-06 (1,520 matches), as for the incumbent's falsifier. The incumbent is
re-run with the same code.

**Withdraw unless ALL THREE hold:**
1. **Better on over/under:** over-2.5 Brier against the incumbent, delta < 0 with P(better) ≥ 0.5
   (paired bootstrap).
2. **No harm on home/draw/away:** RPS against the incumbent, delta ≤ +0.0002. That is the
   cold-start correction's bar; a market-informed model that trades its 1X2 skill for totals is not
   an improvement.
3. **Placebo:** the over/under prices permuted among matches within each season, keeping each
   match's own 1X2 price. The real candidate must beat the placebo on over-2.5 Brier (delta < 0,
   P(better) ≥ 0.5).
   - The placebo still gets the season's *average* goal level right, so it separates "fixing the
     average level" from "knowing which matches will be high-scoring".
   - Only the second is market information that the incumbent lacked.

Reported, not gating:
- the goal level;
- every yardstick market (both teams to score, each side to score, clean sheets, total-goals RPS,
  exact score);
- handicaps against the Friday average where priced;
- the same figures for production.

**If it passes:** build `odds-ratings-ou` as a registered market-informed arm, then
`pl compare --arms odds-ratings,odds-ratings-ou` on both decades plus `pl goals` on both. **If it
fails:** withdrawn and recorded.

---

## 2026-11-24 — RESULT: `odds-ratings-ou` passes its tuning-span falsifier, but almost all of the gain is the average goal level

Run as pre-registered (d1addc2) on 2002-03..2005-06, 1,520 matches. The script, inversion and
result are in `docs/plans/2026-11-24-odds-ratings-ou/` (git-ignored).

| | delta | 95% CI | P(better) | registered bar |
|---|---|---|---|---|
| over-2.5 Brier, candidate vs incumbent | **−0.0064** | [−0.0110, −0.0019] | 0.998 | < 0, P ≥ 0.5: **pass** |
| home/draw/away RPS, candidate vs incumbent | −0.00007 | [−0.0004, +0.0003] | 0.661 | ≤ +0.0002: **pass** |
| over-2.5 Brier, candidate vs placebo | −0.00008 | [−0.0017, +0.0014] | 0.542 | < 0, P ≥ 0.5: **pass, barely** |

| | goals expected / scored | over-2.5 skill | total-goals RPS | exact-score loss |
|---|---|---|---|---|
| incumbent `odds-ratings` | 2.264 / 2.586 (−12%) | −2.2% | 0.1499 | 2.8609 |
| **candidate** | **2.596 / 2.586** | +0.4% | **0.1469** | **2.8359** |
| placebo (over/under shuffled) | 2.591 / 2.586 | +0.4% | 0.1469 | 2.8373 |
| production `dc+sot-form` | 2.588 / 2.586 | −0.7% | 0.1481 | 2.8468 |

Against production on the same pool, the candidate is better on over/under (−0.0028, P 0.978) and on
home/draw/away (−0.0016, P 0.943).

### Verdict: PASSES all three registered conditions

**Read honestly:**
- **The goal-level bias is gone.** 2.596 expected against 2.586 scored, where the incumbent was 12%
  short.
- **Home/draw/away is not harmed.** The feared draw shortfall cost nothing measurable.
- **But the placebo condition passed only at P = 0.542.** Shuffling the over/under prices within a
  season does almost as well. Nearly all of the gain therefore comes from the market's *average*
  goal level for the season. Very little comes from knowing which matches will be high-scoring.
- The placebo also scores slightly better on home/draw/away (+0.0002 to the candidate, P 0.10).
- The bar is met as written, so the candidate proceeds. The finding stands beside the result: what
  over/under prices mainly fix is the level.

### Next, as registered

Build `odds-ratings-ou` as a market-informed arm, then:
- `pl compare --arms odds-ratings,odds-ratings-ou` on both decades;
- `pl goals --arm odds-ratings-ou` on both decades, judged against the incumbent's baseline.

To be pre-registered before it runs.

---

## 2026-11-24 — PRE-REGISTRATION: the full test of `odds-ratings-ou`, to replace `odds-ratings` as the market-informed model

Written and committed before the arm is built or either decade is walked with it.

### The arm

`odds-ratings-ou` is the falsifier's candidate, unchanged: the incumbent's estimator (30 days, ridge
0.05, lookback 1,500 days, independent Poisson forecast) with the two-market inversion.
- **Matches priced on both markets:** rates from P(home) − P(away) and P(over 2.5).
- **Matches priced on 1X2 only:** the 1X2-only inversion.

**Track:** market-informed, `reads_match_prices=False`. It reads only earlier matches' prices.

### What it must show, fixed now

It is a candidate to **replace `odds-ratings`** as the market-informed track's model. It has to
clear every one of these:

1. **The track's entry rule:** all four gates against independent production:
   ```
   pl compare --arms dc+sot-form,odds-ratings-ou --family-size 1 --sensitivity --out gate_ou_sens.json
   pl compare --arms dc+sot-form,odds-ratings-ou --family-size 1 --against-span output/gate_ou_sens.json --out gate_ou_test.json
   ```
2. **No harm on home/draw/away against the incumbent:** the paired RPS delta against `odds-ratings`
   is ≤ +0.0002 on the test decade and ≤ +0.0002 on the sensitivity decade.
3. **Better on over/under than the incumbent:** over-2.5 Brier against `odds-ratings`.
   - On the test decade: a 95% interval excluding zero on the favourable side, or P(better) ≥ 0.95.
     The season-clustered interval is quoted beside it.
   - On the sensitivity decade: P(better) ≥ 0.5.

**If all three pass:**
- `odds-ratings-ou` replaces `odds-ratings` in `pl live`'s frozen set;
- `odds-ratings` stays registered, so every number already recorded keeps its meaning;
- the retune the rule requires before wiring comes first, pre-registered with a cycle cap and an
  oscillation rule (the lesson of 2026-11-18).

**If any fails:** the incumbent stays and the result is recorded.

### Expectations, stated so they can be wrong

- **Over/under:** a large gain against the incumbent, since its goal level is 9-13% short on both
  decades.
- **Home/draw/away:** a delta near zero; the falsifier measured −0.00007.
- **Against production:** about the incumbent's −0.0023 on the test decade.

---

## 2026-11-24 — RESULT: `odds-ratings-ou` passes every registered condition and is accepted as the market-informed track's model

Run as pre-registered (7474605) against code committed before the run (50e9370). Reports:
- `output/gate_ou_{sens,test}.json`;
- `output/goals_odds-ratings-ou_{sens,test}.json`;
- `docs/plans/2026-11-24-odds-ratings-ou/versus_incumbent.json` (git-ignored).

### Condition 1: all four gates against production — PASS

| | test decade | sensitivity decade |
|---|---|---|
| RPS, production → candidate | 0.1981 → **0.1958** | 0.1952 → 0.1945 |
| gate 1 | **pass**: CI excludes 0. By season: [−0.0040, −0.0005]; t interval [−0.0045, −0.0002]; 8/10 seasons | P(better) 0.830, 7/10 seasons |
| gate 2: gap to bet365 Friday | **+0.0018** against production's +0.0041 | +0.0012 against +0.0019 |
| gate 3 | pass (family of 1) | |
| gate 4 | pass, sensitivity P 0.830 | |

### Condition 2: no harm on home/draw/away against `odds-ratings` — PASS

| | delta | bar |
|---|---|---|
| test decade | −0.00003, P(better) 0.62 | ≤ +0.0002: **pass** |
| sensitivity decade | **+0.00018**, P(better) 0.04 | ≤ +0.0002: **pass, close to the bar** |

On the earlier decade it is slightly worse than the incumbent on home/draw/away, inside the
registered bar. This is the draw shortfall the pre-registration named as the risk.

### Condition 3: better on over/under than `odds-ratings` — PASS, decisively

| | over-2.5 Brier delta | by-match CI | by season | seasons |
|---|---|---|---|---|
| test decade | **−0.0059** | [−0.0080, −0.0038] | [−0.0083, −0.0036] | 10/10 |
| sensitivity decade | **−0.0103** | [−0.0131, −0.0075] | [−0.0135, −0.0072] | 10/10 |

### The goal markets, now (test decade; sensitivity decade in brackets)

| | `odds-ratings` (was) | **`odds-ratings-ou`** | production |
|---|---|---|---|
| goals expected / scored | 2.58 / 2.84 (−9%) | **2.84 / 2.84** (2.67 / 2.68) | 2.78 / 2.84 (−2%) |
| over/under: share of the market's skill (Friday average) | 13% | **92%** (84%) | 60% (24%) |
| over-2.5 skill over climatology | +0.4% | **+2.7%** (+1.7%) | +1.8% (+0.5%) |
| both teams to score: skill | −0.8% | +0.9% (+1.0%) | +0.4% |
| each side to score / clean sheet: skill | about 6% | **about 7%** | about 6% |
| exact-score log loss | 2.9388 | **2.9228** | 2.9358 |
| handicap gap to Friday (half lines) | +0.0042 | +0.0043 (−0.0008) | +0.0052 |

### What it means

- **`odds-ratings-ou` is now the market-informed track's model.** Production stays `dc+sot-form`, by
  the two-track rule.
- **On over/under it now captures 92% of the market's skill** (84% on 2006-16), against 13% before
  and 60% for production. It predicts the right number of goals on both decades.
- **On home/draw/away it equals the incumbent:** test −0.0023 against production, the same as
  before. It is fractionally worse on the earlier decade.
- **The tuning-span placebo's lesson holds.** Most of the over/under gain is the market's level for
  the season rather than match-by-match information. That is still information the incumbent
  lacked.

### Next, as registered

- **Before wiring:** the retune the acceptance rule requires, pre-registered with a cycle cap and an
  oscillation rule.
- **Then:** `odds-ratings-ou` replaces `odds-ratings` in `pl live`'s frozen set. `odds-ratings` stays
  registered, so earlier numbers keep their meaning.

---

## 2026-11-24 — PRE-REGISTRATION: the retune `odds-ratings-ou` earned by acceptance

The acceptance rule requires a retune before wiring. This one fixes what went wrong with
`odds-ratings`' retune (2026-11-18): a cycle cap that was not registered, and no rule for a search
that oscillates. Both are written here before the search runs.

### The search

- **Pool:** 2002-03..2005-06 (1,520 matches, 398 barriers) at `tuning_min_train_matches`. No
  evaluation season is read.
- **Axes:**
  - half-life: {10, 15, 20, 30, 45, 60, 90} days;
  - ridge: {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5}.
  - Lookback is not an axis (inert at these half-lives).
- **Selection metric:** pooled home/draw/away RPS, the acceptance rule's metric.
- **Coordinate descent** from the incumbent (30 days, 0.05): half-life at the current ridge, then
  ridge at the winning half-life.
- **Edge rule:** a winner on a grid edge extends that edge by one step, **at most twice per axis per
  cycle**. A winner still on the edge after two extensions is recorded as "no interior optimum" for
  that axis, and that axis keeps the incumbent's value.
- **Stopping rule:** stop when a full cycle moves neither value. **Cycle cap: 4.**
- **Oscillation rule:** if a cycle lands on a point already visited, or the cap is reached, the
  search stops. The winner is then the lowest-RPS point among the cycle end-points visited.

### The verdict, fixed now

The winner is compared with the incumbent (30 days, 0.05). **The values move only if all three
hold:**
1. **Resolved by the conservative reading:** `selection_is_resolved`'s season-clustered interval
   AND the t interval on the four season means both exclude zero on the favourable side. With four
   clusters the percentile bootstrap alone is nearly degenerate (the 2026-11-18 lesson).
2. **No harm on over/under:** the winner's over-2.5 Brier against the incumbent is ≤ 0 as a point
   estimate. A retune chosen on home/draw/away must not give back the goal-market gain that earned
   the acceptance.
3. **At least one axis moved to an interior optimum.** A value at a grid edge does not move.

**Otherwise the incumbent stands.** Either way, `odds-ratings-ou` then replaces `odds-ratings` in
`pl live`'s default frozen set. If values move, the replacement uses the moved values, and both
registered gate runs are repeated with them first.

---

## 2026-11-24 — RETUNE: `odds-ratings-ou` keeps 30 days and ridge 0.05; WIRED into `pl live`

Run exactly as pre-registered (137b7f5); script and log in `docs/plans/2026-11-24-odds-ratings-ou/`.

```
cycle 1  HL at ridge 0.05      10 0.20056  15 0.19922  20 0.19864  30 0.19852  45 0.19857  60 0.19865  90 0.19889
         ridge at HL 30        0.00125 0.19846 ... 0.05 0.19852  0.1 0.19858  0.5 0.19923
cycle 2  HL at ridge 0.00125   10 0.19878  15 0.19839  20 0.19840  30 0.19846  45 0.19852  60 0.19859  90 0.19883
         ridge at HL 15        0.00125 0.19839  0.0025 0.19842  0.005 0.19847 ... 0.05 0.19922
cycle 3  identical to cycle 2: converged
```

- **The search converged** at (15 days, ridge 0.00125), within the cycle cap and with no
  oscillation.
- **The ridge has no interior optimum again:** smaller is better down to the extended edge, exactly
  as for `odds-ratings` (2026-11-18). By rule 3 the ridge keeps the incumbent's 0.05.
- **That leaves a winner of (15 days, 0.05).** It is worse than the incumbent: +0.0007, by-season
  CI [+0.0005, +0.0009], t interval [+0.0003, +0.0011], and +0.0002 on over/under Brier.
- **Values move: no.** The incumbent stands at 30 days and ridge 0.05.

Recorded and not acted on, for the second time: the ridge buys nothing on these ratings.
- At ridge ≈ 0 the best half-life shortens to 15-20 days and RPS improves by 0.00013, a tenth of
  anything gateable.
- Dropping the ridge would be a change of estimator, and would need its own registration.
- A note on the rules: the edge rule paired the half-life chosen at ridge ≈ 0 with the incumbent's
  ridge, a combination the search never chose. It did not change the outcome, since the converged
  point would not have resolved either, but the next retune's edge rule should say what happens to
  the other axis.

### Wired

- **`pl live`'s default frozen set** is now `dc+sot-form, odds-ratings-ou, dixon-coles, home-rate,
  uniform`.
- **`odds-ratings` stays registered.** It froze the first round, 2026-11-21..23, and those files are
  never rewritten.
- **Rehearsed on the real corpus** with a made-up fixture in a scratch folder: all five arms froze in
  9 s with no errors. Nothing was committed from the rehearsal.

---

## 2026-11-24 — DIAGNOSTIC: fixing production's 2% goal shortfall is possible and worth almost nothing on goal markets

Production predicts about 2% too few goals on both decades, mostly away goals (−3%). Before
pre-registering a fix, the yardstick was run on the three level-tracking arms this project already
built. They had only ever been judged on home/draw/away, which is blind to the level:
- `dc-decay`: separate memories for team strength, the league level and home advantage;
- `dc-gas`: score-driven dynamic states;
- `dc-gas-decay`: both.

This is a diagnostic on evaluation spans, used to decide whether to pre-register anything, not to
select a value. `goal_markets.py` was widened to read the dynamic and decay arms' fits, under the
same 1e-9 consistency check.

| test decade (sensitivity in brackets) | total goals bias | away bias | over-2.5 skill | over/under share of market skill | total RPS |
|---|---|---|---|---|---|
| `dixon-coles` | −2.2% (−2.2%) | −3.5% (−3.0%) | +1.7% (+0.4%) | 56% (19%) | 0.1450 |
| `dc+sot-form` (production) | −2.1% (−2.2%) | −3.4% (−3.0%) | +1.8% (+0.5%) | 60% (24%) | 0.1448 |
| `dc-decay` | **−1.2% (−1.4%)** | **−0.8% (+0.1%)** | +1.8% (+0.4%) | 62% (21%) | 0.1447 |
| `dc-gas` | +1.5% (+1.5%) | −2.3% (+0.5%) | +1.4% (−0.2%) | 45% (negative) | 0.1455 |
| `dc-gas-decay` | +1.3% (+1.4%) | +1.1% (+2.2%) | +1.4% (−0.2%) | 47% (negative) | 0.1453 |
| `odds-ratings-ou` (market-informed) | +0.1% (−0.5%) | −2.0% (−0.8%) | **+2.7% (+1.7%)** | **92% (84%)** | **0.1438** |

### What it shows

1. **Per-parameter decay fixes the bias's shape.** It removes the away-goal shortfall (−3.5% →
   −0.8%) and halves the total one.
2. **But it buys almost nothing on goal markets:** over/under share 56% → 62% on the test decade and
   19% → 21% on the sensitivity decade, Brier gap +0.0032 → +0.0028. A 2% mean error is a small part
   of over/under error. What limits the model there is not knowing which matches will be
   high-scoring, not the average.
3. **The dynamic arms overshoot.** They put the level 1.5% too high and make every goal market worse,
   negative skill on the sensitivity decade. Fast-moving states chase noise in the scoring level.
4. **The market-informed model is far ahead on every goal market.** The over/under gap the
   independent track could close by fixing the level (about 0.0004) is a fraction of the gap
   `odds-ratings-ou` has already closed (+0.0030 → +0.0006).

### Decision: no arm is pre-registered

- **The independent track's only working mechanism is not buildable as it stands.** Per-parameter
  decay cannot run with the covariate seam: the code refuses, because its block layout has nowhere
  to put the shots coefficient. Building it would take real engineering.
- **The prize is about 0.0003-0.0004 in over/under Brier.** `dc-decay` was also +0.0003 *worse* on
  home/draw/away and failed all four gates on 2026-08-25.
- **The goal markets are served by `odds-ratings-ou`,** now available through
  `pl predict --arm odds-ratings-ou`.

Closed line: "fix the independent model's goal level". It is fixable, and worth a tenth of the
gate's floor.

---

## 2026-11-24 — DIAGNOSTIC: lower-division markets are not softer for this model

**The question:** the Premier League is the most heavily bet league, so its prices should be the
sharpest. Is the model closer to the market in the Championship (E1), League One (E2) or League Two
(E3)?

**Method:**
- Production (`dc+sot-form`) and `odds-ratings-ou`, walked on each division's own history with every
  setting unchanged from the Premier League.
- Each scored against that division's de-vigged bet365 Friday line and closing average.
- Season-bootstrap intervals on the gaps.
- Diagnostic only. Script and results in `docs/plans/2026-11-24-lower-divisions/` (git-ignored).

| gap to bet365 Friday | E0 (reference) | E1 | E2 | E3 |
|---|---|---|---|---|
| production, test decade | +0.0041 | +0.0047 [+0.0028, +0.0062] | +0.0051 [+0.0037, +0.0065] | +0.0054 [+0.0037, +0.0068] |
| production, sensitivity decade | +0.0019 | +0.0031 [+0.0015, +0.0047] | +0.0041 [+0.0035, +0.0046] | +0.0040 [+0.0029, +0.0052] |
| `odds-ratings-ou`, test decade | +0.0018 | +0.0019 | +0.0022 | +0.0018 |
| `odds-ratings-ou`, sensitivity decade | +0.0012 | +0.0009 | +0.0015 | +0.0017 |

Against the closing average (test decade, 2019-20 on), production is +0.0044 (E1), +0.0069 (E2) and
+0.0066 (E3), against +0.0049 in E0. The market is ahead in 9 or 10 of 10 seasons in every division
and decade.

### What it shows

1. **No lower division is softer.** Production is further behind the market in all three, on both
   decades, every interval excluding zero.
2. **The settings caveat does not rescue it.** `odds-ratings-ou` borrows the market's own view of
   strength, so it is untouched by Premier League tuning. Its gap is the same size in every division
   (+0.0018 to +0.0022). The market knows about the same amount of match-week news everywhere; lower
   divisions are priced as efficiently, relative to what they know, as the top one.
3. **Lower-division bookmakers take larger margins** (closing average 6.6% in E2 and E3, against
   5.4% in E1). Once that margin is removed, the price underneath is no less accurate.

**Closed line:** "lower divisions as softer markets". They are not softer for a goals-and-shots
model, and not softer for the market-informed one either.

---

## 2026-11-29 — LEDGER: four fixtures of round two were missed, and the freeze is now automatic

The scheduled check reported round two "ready to freeze" at 17:14 on Friday 27 November: 10 fixtures
over three dates, starting with Forest v Chelsea that evening. The report needed the owner to see it
and hand it back, and nobody did before kickoff. **Four fixtures were played unfrozen; their
forecasts do not exist in the ledger and never will:**

| date | fixture |
|---|---|
| Fri 27 Nov | Nott'm Forest v Chelsea |
| Sat 28 Nov | Ipswich v Aston Villa |
| Sat 28 Nov | Leeds v Coventry |
| Sat 28 Nov | Man United v Brentford |

The other six (Sunday 29 November) were frozen at 01:12 and pushed before kickoff (e5138c7). They
are the first live forecasts of `odds-ratings-ou`.

**The fix.** The scheduled check now runs twice daily, every day, not on four weekdays. When the dry
run shows an unfrozen round and the corpus check passes, it runs `pl live` itself: it freezes every
date of the round and commits each file. **It never pushes.** The commit records the forecast, and
the owner's `git push` makes its timestamp independently witnessed, so the report ends by asking for
it. A round starting on a Friday evening is now frozen by the Friday 17:00 run at the latest.

---

## 2026-12-04 — LEDGER: the 1-3 December round was frozen on time but pushed late

The scheduled check froze the midweek round by itself on 1 December and committed it. **Nobody pushed
it until 4 December at 00:25**, after all ten fixtures were due to be played:

| date | fixtures | frozen (UTC) | commit |
|---|---|---|---|
| Tue 1 Dec | 1 (Coventry v Ipswich) | 1 Dec 17:16:26 | 8f2190d |
| Wed 2 Dec | 8 | 1 Dec 17:16:34 | 8b141c0 |
| Thu 3 Dec | 1 (Tottenham v Fulham) | 1 Dec 17:16:42 | 67deb5d |

**What that means for the record.** The freeze times and commit times come from the owner's own
computer. Nothing independent shows that these ten forecasts existed before kickoff. The other 16
(21-23 and 29 November) were pushed before their first kickoff and are witnessed. Each file's
training data ends on 29 November, and the corpus check passed; both are also the project's own
record. Coventry v Ipswich has the least room: it was frozen on match day, and no kickoff time is on
record here to show the margin.

**How to read the ledger.** The ten stay in and `pl live --score` still counts them; they are not
marked in the files, and no file was edited. Anyone quoting the ledger as witnessed evidence should
leave out 2026-12-01, 2026-12-02 and 2026-12-03, and report both versions if they differ.

**Cause.** The automatic freeze removed the owner from the freeze but not from the push, which still
needs someone to see the report before kickoff. The check still never pushes.

---

## 2026-12-05 — LEDGER: the scheduled check now pushes its own freezes

Two rounds in a week went up late. The 1-3 December round was pushed after kickoff (entry above), and
the 5-6 December round, frozen at 20:35 on Friday, was pushed at 12:35 UTC on Saturday, with
Saturday's matches already due. The step that failed both times was the owner seeing the report in
time, so the owner decided the check should push.

**How it pushes.** On every run, after the freeze step, it pushes `master` with a plain
`git push origin master`, never forced, and only if all of these hold: the branch is `master`; after
a fetch, `master` is strictly ahead of `origin/master`; and every file changed between them is a
ledger file, `output/live/YYYY-MM-DD.json`. If anything else is waiting (a NOTES entry, code), it
pushes nothing and asks the owner, because pushing someone else's commit is the owner's decision. A
freeze left unpushed by one run is pushed by the next.

**Witnessing.** The push still comes from the owner's account, so GitHub's receipt time is the
evidence that a forecast existed before kickoff. Each round is witnessed up to about 12 hours after
it is frozen, at the next run, and usually at the run that freezes it.

---

## 2026-12-08 — LEDGER: one Saturday fixture kicked off before the late push

The 5-6 December round was frozen at 20:35 UTC on Friday 4 December and pushed at 12:35 UTC on
Saturday 5 December. Football-data's kickoff times (UK time, which is UTC in December):

| kickoff | fixture | before the push? |
|---|---|---|
| Sat 12:30 | Chelsea v Liverpool | **yes, by five minutes** |
| Sat 15:00 to 20:00 | the other six Saturday fixtures | no |
| Sun 14:00, 16:30 | Everton v Fulham, Newcastle v Sunderland, Tottenham v Arsenal | no |

**Chelsea v Liverpool (2026-12-05) is not independently witnessed**, the same as the ten 1-3 December
fixtures. The other nine of the round are witnessed. The two 1-3 December fixtures with a recorded
time, Coventry v Ipswich and Tottenham v Fulham, kicked off at 20:00 on their days: the freeze came
before them, but it is still only on the owner's computer.

**Witnessed ledger to date: 25 of 36 scored fixtures**, all except 2026-12-01, 2026-12-02,
2026-12-03 and Chelsea v Liverpool. Production is 0.0185 RPS ahead of bet365's Friday line on all
36, and about 0.024 ahead on the 25 witnessed, both within two standard errors of zero.

---

## 2026-12-14 — LEDGER: an unpushed NOTES commit held back the 12-14 December round

The scheduled check froze the 12-14 December round by itself at 17:16 UTC on Friday 11 December, the
day before the first kickoff, and committed each file. It could not push them. The entry above was
committed on 8 December (32ba990) and not pushed, and the check pushes only when every waiting file
is a ledger file, so NOTES.md held the freezes back with it. All four commits were pushed together at
17:10 UTC on Monday 14 December.

| date | fixtures | frozen (UTC) | commit | witnessed? |
|---|---|---|---|---|
| Sat 12 Dec | 4 | 11 Dec 17:16:16 | 258ba22 | no |
| Sun 13 Dec | 5 | 11 Dec 17:16:24 | 39c1768 | no |
| Mon 14 Dec | 1 (Hull v Tottenham) | 11 Dec 17:16:32 | 37a45ba | only if it kicked off after 17:10 |

**The nine 12-13 December fixtures are not independently witnessed**: all of them kicked off before
the push. Monday matches usually start at 20:00, but no kickoff time for Hull v Tottenham is on record
here yet; football-data's `Time` column will settle it once the result is published.

**Witnessed ledger to date: 25 of 46 frozen fixtures, or 26 with Hull v Tottenham**, all except
2026-12-01, 2026-12-02, 2026-12-03, Chelsea v Liverpool, 2026-12-12 and 2026-12-13. As before, the
late fixtures stay in, `pl live --score` still counts them, and no file was edited. None of this
round is scored yet.

**Cause.** The rule that keeps the check from pushing anything but ledger files worked as written.
What failed was a NOTES commit left unpushed from 8 December: a NOTES or code commit has to be pushed
the day it is made, or the next freeze waits behind it.

---

## 2026-12-14 — DIAGNOSTIC: when production backs a home side the market does not, the market is right

**The question.** Hull v Tottenham (14 December) is the ledger's largest disagreement so far:
production gives Hull 39.9%, bet365's Friday line 19.3%. It is also the shape of almost all of the
live lead. Of production's 0.667 RPS lead over bet365 on the 36 scored fixtures, 0.460 comes from
Hull's four matches. The nine fixtures involving a promoted club (Hull, Coventry, Ipswich) average
+0.065 a match in production's favour; the other 27 average +0.003. Have matches like this gone
production's way before?

**Method.**
- Production (`dc+sot-form`) re-walked on both evaluation decades with every setting unchanged, and
  scored against the Shin de-vigged bet365 Friday line, the gate benchmark.
- The walk reproduces the recorded gate figures to five decimals: sensitivity 0.19516 against
  0.19328 (+0.00188), test 0.19813 against 0.19399 (+0.00414). It takes about four minutes a decade.
- Diagnostic only: not pre-registered, no arm, and the subsets below overlap, so read the trend
  rather than any single z. Scripts, per-match probabilities and output are in
  `docs/plans/2026-12-14-similar-matches/` (git-ignored).

**By the size of the disagreement** (production's home-win probability minus bet365's, both decades,
7,600 matches; a positive RPS difference means production did worse):

| gap (points) | n | production home | bet365 home | home won | production − bet365 RPS (SE) |
|---|---|---|---|---|---|
| −15 or less | 96 | 44% | 62% | 53% | +0.0006 (0.0129) |
| −15 to −10 | 374 | 47% | 59% | 55% | +0.0087 (0.0043) |
| −10 to −5 | 1,115 | 49% | 56% | 56% | +0.0045 (0.0016) |
| −5 to +5 | 4,366 | 44% | 44% | 45% | +0.0006 (0.0003) |
| +5 to +10 | 1,224 | 42% | 35% | 36% | +0.0043 (0.0016) |
| +10 to +15 | 334 | 47% | 35% | 35% | +0.0081 (0.0049) |
| **+15 or more** | **91** | **50%** | **32%** | **26%** | **+0.0443 (0.0136)** |

**Matches shaped like Hull v Tottenham** (home / away win probabilities):

| subset | n | production | bet365 | happened | production − bet365 | z |
|---|---|---|---|---|---|---|
| production ≥15 pts above on home, bet365 makes away favourite | 52 | 40% / 34% | 23% / 53% | 15% / 50% | +0.0477 | +2.6 |
| production makes home favourite, bet365 makes away favourite | 320 | 40% / 32% | 32% / 40% | 26% / 39% | +0.0120 | +2.9 |
| promoted home v established away, production ≥10 pts above on home | 92 | 42% / 33% | 28% / 46% | 27% / 40% | +0.0138 | +1.2 |
| promoted side rated ≥10 pts above bet365, November-December | 35 | — | — | — | +0.0160 | +0.9 |
| the 20 matches nearest tonight's four probabilities | 20 | 38% / 36% | 21% / 54% | 20% / 50% | +0.0261 | +0.9 |
| the 100 nearest | 100 | 35% / 38% | 23% / 52% | 21% / 44% | +0.0118 | +1.1 |

The first subset splits +0.0344 (n=23) on the sensitivity decade and +0.0583 (n=29) on the test
decade. Overall, production trails bet365 by +0.0030 a match (SE 0.0006) across both decades.

### What it shows

1. **The outcome tracks bet365 in every band.** Production's departures from the line are noise
   around it, and the further it strays, the more it costs. This is the closed line "the model's
   disagreement with the market as a signal" (2026-11-18) seen match by match, and it agrees.
2. **Matches like tonight's go the market's way.** Home sides that production rated near 40% and
   bet365 near 23% won 15% of the time.
3. **The live lead rests on exactly this kind of match.** Over 36 fixtures it has paid; over twenty
   seasons it has cost. Expect the promoted-club part of the lead to shrink, and read the live lead
   with it set aside (+0.003 a match on the other 27) until the season says otherwise.

Nothing changes: no arm, no setting, no closed line reopened.

---

## 2026-12-14 — DEFECTS: season forecasts were docked for deductions in advance, and live arms shared one state

Both were found by an external audit, checked against the code here before anything changed, and
fixed with a regression test each. The unit suite passes (734).

### 1. Points deductions reached the season forecast, not only the actual table

The rule in `season/validate.py` and `config.yaml` is that a deduction is applied to the actual
table and to nothing else. `run_span` broke it. It passed the season's deductions to
`simulate_season` at every barrier, so a Week 0 forecast started from a table docked months before
any deduction was imposed. `pl simulate` did the same for past seasons.

- **2023-24, Week 0, after the fix:** Everton relegation 0.147 (mean 45.3 points) and Nottingham
  Forest 0.310 (39.7). These match the audit's undocked figures. Its docked figures were 0.340 and
  0.410; those were not re-run here.
- **Seasons it reached:** 1996-97 (tuning), 2009-10 (sensitivity) and 2023-24 (test).
- **Recorded results run through it:** the season simulator's point-versus-drift result
  (2026-08-20) and the promotion prior's simulator gate (2026-08-26). Both compare two settings that
  received the same deductions, so the paired deltas should move little. **Neither was re-run**, so
  that is an expectation, not a measurement.
- `pl simulate` now leaves deductions out too. The config records each deduction as an
  end-of-season figure with no date, so nothing can say whether a barrier came after it. A deduction
  imposed during a live season would need its date recorded before it could enter a forecast.
  `simulate_season` keeps its `deductions` parameter for that case.

### 2. `pl live` arms shared one state dict

`freeze_matchday` built one `state` before the loop over arms, while `run_arm` gives each arm its
own. So `dixon-coles` warm-started its optimiser from the fit `dc+sot-form` had just left in
`state["fit"]`.

I re-froze three rounds in a scratch folder from the training rows each file records. The paired
run reproduces every frozen file bit for bit.

| barrier | fixtures | `dixon-coles` alone vs as frozen (largest gap) |
|---|---|---|
| 2026-12-06 | 3 | 3.2e-5 |
| 2026-12-13 | 5 | 5.3e-5 |
| 2026-12-14 | 1 | 5.8e-4 |

After the fix the two runs are identical.

- **Production is unaffected:** `dc+sot-form` freezes first, from an empty state.
- **`odds-ratings-ou` is unaffected:** it reads none of the keys the goal models write.
- **Only the `dixon-coles` reference arm moved**, by well under a ten-thousandth of RPS per match
  at these sizes.
- **The frozen files are not rewritten.** Every `dixon-coles` forecast frozen up to and including
  2026-12-14 carries the warm start.

### The rest of the audit, checked and not acted on

- **Real but latent:** gate 2's `None` counts as a pass in `accepted`. The test span is always
  priced, so it has never decided a verdict.
- **Already recorded here:**
  - the 2013-14 shots-on-target break;
  - the `cov_sot_form` coefficient drift;
  - the odds-ratings ridge doing nothing.
- **Untried and open:**
  - **Closing prices of past matches as odds-ratings inputs.** `odds_ratings.families` reads only
    bet365 and William Hill pre-close. The catch: the tuning span has almost no closing prices.
  - **A pooled shots channel with its own short half-life.** Arm 4 fitted it at the goals
    half-life, despite the design consequence recorded on 2026-08-17.
- **Proposals that reopen CLOSED lines:** continuous shrinkage and a promoted-club prior. The case
  for reopening them is that `dc-shrink` and `dc-promo` ran before the 2026-11-18 cold-start
  correction. That would need its own registration.

---

## 2026-12-14 — RE-RUN: season validation without the deductions; drift still wins on every span, by the same margins

This repeats the season validation of 2026-08-20 on all three spans with the corrected code:
- barriers at matchweeks 0, 9, 19 and 28;
- 10,000 replicates;
- point against drift.

"Before" re-runs only the season carrying a deduction (1996-97, 2009-10, 2023-24) the old way and
splices those rows in. Everything else is held fixed: fits, seed and draws. Script and rows are in
`docs/plans/2026-12-14-season-validation-rerun/` (git-ignored). About 100 s a span.

```
                        Brier delta, drift vs point (clustered)     points log score delta
span                    before                after                 before            after
tuning 1996-2006        -0.00022 P=0.648      -0.00024 P=0.660      -0.0428 P=1.000   -0.0429 P=1.000
sensitivity 2006-2016   -0.00032 P=0.702      -0.00037 P=0.725      -0.0230 P=0.929   -0.0257 P=0.946
test 2016-2026          -0.00043 P=0.754      -0.00041 P=0.741      -0.0843 P=1.000   -0.0854 P=1.000

PIT tail mass (0.20 is calibrated), point / drift, after:
  tuning 0.275 / 0.207   sensitivity 0.279 / 0.210   test 0.315 / 0.239
```

### What it shows

- **The paired comparison barely moves.** Brier deltas shift by at most 0.00005, and the points
  log-score deltas by at most 0.003. As expected, because both settings received the same
  deductions.
- **Drift stays the shipped setting**, on the same grounds as before. Sensitivity's points
  log-score P(better) rises from 0.929 to 0.946, still short of 0.95.
- **The absolute scores moved in both directions.**
  - Point Brier got worse where the docked club went down: tuning 0.04956 → 0.04984 (Middlesbrough,
    relegated by the deduction) and sensitivity 0.05082 → 0.05136 (Portsmouth).
  - It got better on the test span, 0.04543 → 0.04498. Everton and Forest survived 2023-24, so the
    advance docking had hurt there.
  - So the defect did not uniformly flatter the figures. It gave the simulator hindsight, which
    helps only when the docked club then finishes low.

### Not the same numbers as 2026-08-20, and why

The "before" column does not reproduce the 2026-08-20 table (point Brier 0.04926 / 0.05381 /
0.04759 then). Since then:
- production became `dc+sot-form`;
- the cold-start bar was corrected (2026-11-18).

That shift is the model's, not the deductions'. Read beside the old table, it says production now
simulates seasons better calibrated: the test span's drift tail mass is 0.239, against 0.263
recorded. The point setting is still too narrow on every span.

The promotion prior's simulator gate (2026-08-26) has not been re-run. It was rejected on three of
four conditions, by margins far larger than the shifts above, so the verdict is not expected to change. That is an expectation, not a measurement.

---

## 2026-12-14 — RE-RUN: the promotion prior's simulator gate without the deductions; still rejected, on the same three conditions

The gate pre-registered on 2026-08-26 ran through the deduction defect, so it is repeated here as
registered:
- the production fit of that date (plain Dixon-Coles; the shots covariate shipped 2026-09-23)
  against the same fit with the promotion seam on at shrinkage 16;
- `drift` spec;
- barriers at matchweeks 0, 9, 19 and 28, 10,000 replicates;
- shared barriers, seeds and replicate streams;
- relegation Brier, clustered on seasons.

"Before" re-runs the docked season the old way. Script, rows and reports are in
`docs/plans/2026-12-14-promotion-gate-rerun/` (git-ignored). About 4 minutes a span.

```
relegation Brier, prior vs base, clustered on seasons (n = 120 promoted / 680 established a span)

                       promoted                                    established
span          when     delta     95% CI                P           delta      95% CI
tuning        before   -0.03852  [-0.07246, -0.00556]  0.993       -0.00079  [-0.00215, +0.00050]
              after    -0.03848  [-0.07241, -0.00555]  0.993       -0.00083  [-0.00219, +0.00047]
sensitivity   before   -0.01051  [-0.05236, +0.03350]  0.680       -0.00017  [-0.00194, +0.00187]
              after    -0.01032  [-0.05216, +0.03350]  0.678       -0.00017  [-0.00194, +0.00186]
test          before   +0.01191  [-0.03294, +0.05370]  0.292       -0.00062  [-0.00371, +0.00236]
              after    +0.01266  [-0.03161, +0.05384]  0.279       -0.00045  [-0.00339, +0.00243]

promoted mean relegation forecast, after:  base -> prior   (actual)
  sensitivity  0.342 -> 0.427  (0.400)      test  0.456 -> 0.529  (0.533)
```

### The four conditions, after

| condition | verdict | evidence |
|---|---|---|
| 1. promoted CI excludes zero on test | FAIL | +0.01266 [−0.03161, +0.05384]: wrong sign, includes zero |
| 2. established not worse | pass | −0.00045 |
| 3. same sign on sensitivity | FAIL | sensitivity −0.01032, test +0.01266 |
| 4. calibration toward, no overshoot | FAIL | sensitivity 0.342 → 0.427, past an actual of 0.400 |

**One of four holds, the same one as on 2026-08-26. The rejection stands.** The deductions moved
the promoted-club delta by under 0.001 on every span.

### The mechanism is unchanged too

| span | promoted clubs that were relegated | promoted clubs that survived |
|---|---|---|
| sensitivity | 0.485 → 0.551 (+0.066, n=48) | 0.247 → 0.344 (+0.097, n=72) |
| test | 0.655 → 0.692 (+0.037, n=64) | 0.229 → 0.343 (+0.114, n=56) |

The prior still lifts the clubs that survive about three times as much as the ones that go down. It
compresses the promoted group toward its mean, which fixes the mean and costs the ordering.

### Not the same numbers as 2026-08-26

August's test-span figures were promoted +0.01153 [−0.01750, +0.03893] and established −0.00002.
The tuning and sensitivity promoted deltas then were −0.032 and −0.008. The baseline itself has
moved since: test promoted Brier 0.1580 then, 0.1613 here with the old deductions. Most likely
cause: the 2026-11-18 cold-start correction, the main change to `fit_dixon_coles` since, which
changes which promoted clubs are fitted rather than pinned. **Not isolated here.**

The question this does not answer: whether the prior behaves differently on today's production,
which carries the shots-on-target form term. That is a new arm, it reopens a closed line, and it
would need its own pre-registration.

---

## 2026-12-14 — FIX: `pl predict` warns when a market-informed rating rests on few or no prices

`pl predict --arm odds-ratings-ou` (and `odds-ratings`) printed no club warnings at all. The
production notes describe its cold-start rule, which the ratings do not have, so they were switched
off for market arms and nothing replaced them.

That hid a real case. A club with no priced Premier League match in the 1,500-day lookback is
absent from the ratings and scored at 0, the league average, in silence. Every promoted club on the
opening day is that club.

The command now measures each club's priced evidence with the ratings' own decay (30-day
half-life) and judges it against the same yardstick as the production notes: a share of the median
active club's effective count (`min_effective_share`), with a thin band at three times that.

Smoke run at 2026-08-21, the opening weekend:

| club | note |
|---|---|
| Coventry, Hull | no priced match in the last 1,500 days: scored at the league average |
| Ipswich | almost no recent prices: 0.0 effective priced matches against a median of 0.8, last priced 2025-05-25 |
| Liverpool, Chelsea, Arsenal | none |

At 2026-12-07 none of the three promoted clubs is flagged. Each has fourteen priced matches this
season.

The frozen live forecasts do not change: this is a printed and saved note, not a model change. One
unit test was added, and the suite passes (735).

### Left open: gate 2 when it cannot be evaluated

The external audit called `gate2 is not False` in `compare.gate_verdicts` a bug: an unevaluable
gate 2 lets an arm be accepted. **It is a decision, not an oversight.** The 2026-08-21 amendment
made an uncovered market "neither a pass nor a failure", and
`test_an_unevaluable_market_gate_is_neither_pass_nor_failure` asserts that such an arm is accepted.

Gate 4 takes the other reading of an absent result: a run without it "accepts nothing". The two are
inconsistent, but it has never mattered. A gate-4 run is a test-span run, and the test span is
always priced from 2019-20. Changing it amends the acceptance rule, so it waits for the owner.

---

## 2026-12-14 — RULE AMENDMENT: an unevaluable gate 2 now blocks acceptance

**The owner's decision, made today.** Where the market prices no match in the pool, gate 2 is
still reported as NOT EVALUABLE, and never as a failure. It now also blocks acceptance, the way a
missing gate 4 always has: a gate that was not run has not been passed.

Until today `gate_verdicts` accepted an arm whose gate 2 was `None`. That was the 2026-08-21 reading
of "neither a pass nor a failure", and its test asserted it.

The rule's own text in `config.yaml` now says so. Changed with it:
- the verbatim copy in `tests/test_config.py`;
- `compare.gate_verdicts`;
- the gate test, renamed and inverted;
- the gate-2 reason line, which now prints "not evaluable" instead of nothing.

Frozen ledger files keep the rule text they were frozen with. New ones carry the amended text.

**It changes no recorded verdict.** Of 42 saved verdicts in `output/` and `docs/`, two were accepted
with gate 2 unevaluated: `dixon-coles` against `home-rate` in `output/backtest.json` (2026-08-21)
and `output/backtest_sensitivity.json` (2026-08-17). Both come from the harness before the four-gate
rule, carry only gates 1 and 2, and record the baseline, not an adoption. No four-gate verdict was
ever accepted this way. `pl backtest` today never supplies gate 4, so it accepts nothing either way.

---

## 2026-12-14 — CORRECTIONS from a review of today's fixes, and the audit item that went unlogged

A review of today's commits found two errors in this ledger and three small faults in the code.

**Correction 1, to the gate-2 entry of earlier today.** It said "the test span is always priced from
2019-20". The 2019-20 start belongs to `avg_closing`. That is the benchmark only for an arm that
reads the match's own prices. The gate benchmark for every other arm is bet365's Friday line, which
prices both evaluation spans in full. `gate_verdicts`' docstring carried the same error and is
corrected.

**Correction 2, an omission from the defects entry.** That entry listed the audit items checked and
not acted on, and left one out: **the season simulator holds Day-0 `sot_form` for every remaining
fixture.**
- `simulate_season` calls `match_rates(remaining, history)` once. Each club's trailing 20-match
  form at the barrier therefore applies, at full strength, to its matches months later.
- Against a club with no form window, the blank rule zeroes the term for all of those matches.
- True by construction, never measured. It is pre-registered below.

**Code, fixed with tests:**
- `_ratings_evidence` built the last-priced dates from the raw `date` column. It now carries the
  parsed dates. A string-dated frame used to fail in `cold_start_bar` and now gives the same notes.
- The not-evaluable gate-2 reason names its benchmark, for example "bet365 priced no match in this
  pool".
- The "median of 0.8" in the opening-weekend notes is the summer break decaying every club alike at
  a 30-day half-life. It is left as it is.

---

## 2026-12-14 — PRE-REGISTRATION: does the season simulator's shots form need to fade with the horizon?

*Written before any simulation of the variants is run. The only tuning-span fact read so far is
coverage, given below.*

### The question

`simulate_season` applies each club's Day-0 `sot_form` term, at full strength, to every remaining
fixture. Production's form is a trailing 20-match window. By the time a club has played 20 more
matches, every match in the window it was simulated with has been replaced by matches the simulator
itself draws. Holding the term fixed says the form will last all season. Does a fading term
forecast the final table better?

### Three settings, fixed now

All three share the production fit, barriers, seed and replicate stream. Only the weight `w` on the
`sot_form` contribution to each remaining fixture's log rates differs.

| setting | weight `w` on each remaining fixture |
|---|---|
| `frozen` (incumbent) | 1 |
| `fade` | `max(0, 1 − k / 20)`. `k` is the mean, over the two clubs, of how many of its remaining fixtures come before this one; 20 is `sot_form_window` |
| `off` | 0: goal strengths alone |

`fade`'s shape follows from the window, not from a search, and no other shape is run.

### The instrument and the rule

- **Spec and settings:** `drift` (production), barriers at matchweeks 0, 9, 19 and 28, 10,000
  replicates, deductions on the actual table only.
- **Span:** the tuning span only, the one window selection may use.
- **Primary score:** points log score per club-season, with paired deltas against `frozen`
  bootstrapped by season. It is the whole-distribution proper score that decided `drift` on
  2026-08-20. The Brier deltas on title, top four and relegation are reported, not gating.
- **Two challengers, so the bar is P(better) ≥ 0.975.**
- **If neither clears it,** the line closes as unresolved and `frozen` stays. No evaluation span is
  run, because looking there after a tuning null would be selecting on the acceptance instrument.
- **If one clears it,** it goes to the evaluation spans under the promotion prior's simulator rule:
  test span P(better) ≥ 0.95 or a 95% interval excluding zero, and the same sign on the sensitivity
  span. Only then does it ship, and `season.drift` gets the retune any accepted change earns.

### Coverage, and why this is probably underpowered

Shots on target begin in 2000-01, so the term is zero at every barrier from 1996-97 to 1999-2000.
At Week 0 it is live for 71-89% of fixtures in 2001-02 to 2005-06, with its largest absolute value
growing from 0.021 to 0.240. 2000-01 has it only from later barriers.

So about five seasons carry the question, and the clustered bootstrap has five or six groups that
differ. The term is also smaller than in the modern league: the audit measured 0.407 in 2023-24.

### Prediction, recorded to be scored

- `fade` ahead of `frozen` on the points log score, by a few thousandths of a nat.
- `off` close to `frozen`, slightly worse.
- About 75% that neither clears 0.975, because of the five clusters, and that the line closes as
  unresolved.

---

## 2026-12-14 — RESULT: fading the simulator's shots form makes the season forecast worse; the line closes and `frozen` stays

Run exactly as pre-registered above:
- tuning span, `drift`, matchweeks 0, 9, 19 and 28;
- 10,000 replicates;
- shared fits, seeds and replicate stream.

At weight 1 the comparison's proxy reproduces production's season forecast exactly. Script, rows
and report are in `docs/plans/2026-12-14-simulator-sot-fade/` (git-ignored). About 140 s.

```
points log score per club-season, challenger vs frozen (lower is better), clustered by season

                    frozen -> challenger    delta      95% CI                P(better)
fade, all 10        3.3304 -> 3.3457       +0.01530   [+0.00127, +0.03015]  0.014
fade, 2000-01 on    3.3470 -> 3.3725       +0.02549   [+0.00343, +0.04348]  0.012
off,  all 10        3.3304 -> 3.3547       +0.02429   [+0.00189, +0.05137]  0.016
off,  2000-01 on    3.3470 -> 3.3875       +0.04048   [+0.00523, +0.07615]  0.013

Brier, all 10 (not gating), fade / off:
  title       -0.00011 / -0.00020     top four  +0.00012 / +0.00022     relegation  +0.00045 / +0.00102
```

### Verdict

- **Neither challenger clears P(better) ≥ 0.975.** Both are worse than `frozen`, with intervals
  excluding zero on the wrong side.
- **The line closes. `frozen` stays.** No evaluation span is run.

The pre-registration expected a null for lack of power. It got a resolved answer the other way:
- **Fading costs about half what dropping the term costs** (+0.015 against +0.024 nats). The cost
  grows with how much of the term is removed.
- **The relegation Brier moves the same way,** at P 0.130 and 0.061. Title Brier leans to the
  challengers but is unresolved.

### Prediction scoring

| prediction | outcome |
|---|---|
| `fade` ahead of `frozen` by a few thousandths | **wrong in direction:** +0.0153, worse |
| `off` close to `frozen`, slightly worse | **direction right, size wrong:** +0.0243, resolved |
| ~75% that the line closes unresolved | **wrong:** it closes resolved, against both challengers |

### What it says

- **The audit's premise does not hold on this span.** Its premise was that a 20-match form
  signal mean-reverts within about 15 fixtures, so it should fade. Here it does not.
- **A plausible reading, not tested here:** the goal strengths' long memory lags a club's real
  level, and Day-0 shots form carries part of that lag. Part of it is lasting level, not transient
  form, and it stays informative for the rest of the season.
- **Caveats:**
  - It rests on 2001-02 to 2005-06, where the term is small (at most 0.24). The modern league's
    larger term is not measured.
  - Per the rule, the evaluation spans were not consulted after this result.
  - The blanking of a club's opponents against a club with no form window is part of `frozen` and
    was not tested separately.
- `season.drift` stays at 0.15. Nothing here moves it.

---

## 2026-12-14 — PRE-REGISTRATION: `odds-ratings-ou-close`, the market-informed ratings fed earlier matches' CLOSING prices

Written and committed before the arm is built or any forecast of it is scored. The only data read
so far is which seasons carry which price columns.

### Why

`odds-ratings-ou` fits its ratings to the goal rates implied by earlier matches' **pre-close**
prices: bet365, then William Hill, for home/draw/away. For a match already played, its closing
price is just as leak-free, because it was set before that match kicked off, and it is sharper.
The close has absorbed the team news and late money the Friday price had not. The ratings have
never seen it.

This is the strength half of the market-informed track's gap. The 2026-11-21 diagnostic split
the gap to the Friday line into strength and news. This arm improves the strength input. It cannot
touch the news about the match being forecast.

### The arm

Identical to `odds-ratings-ou` (half-life 30 days, ridge 0.05, lookback 1,500 days, two-market
inversion, independent-Poisson forecast) except for which prices each earlier match contributes,
first available winning, per row:

| market | order |
|---|---|
| home/draw/away | `avg_closing` → `pinnacle_closing` → `bet365` → `william_hill` |
| over/under 2.5 | `AvgC` → `PC` → `B365C` closing → the incumbent's pre-close order |

- Shin de-vig for 1X2 and proportional de-vig for over/under, as now.
- **Track:** market-informed, `reads_match_prices=False`. Gate 2 stays bet365's Friday line.
- **Where closing prices exist (E0):**
  - Pinnacle's closing 1X2 from 2012-13; its feed stops 2026-01-08.
  - The closing average for both markets from 2019-20, including all of 2026-27.
  - Nothing before 2012-13.
- **What that means per span:**
  - The test decade is closing-fed throughout. 2016-17 to 2018-19 mix closing 1X2 with pre-close
    over/under.
  - The sensitivity decade differs from the incumbent only from 2012-13.
  - The tuning span has no closing price at all.
- **No hyperparameter is chosen.** Everything is inherited, so the tuning span is not needed to
  select anything. It also cannot host a falsifier, which this arm therefore does not have.

### What it must show, fixed now

It is a candidate to **replace `odds-ratings-ou`**. All three must hold:

1. **The track's entry rule:** all four gates against independent production.
   ```
   pl compare --arms dc+sot-form,odds-ratings-ou-close --family-size 1 --sensitivity --out gate_ouc_sens.json
   pl compare --arms dc+sot-form,odds-ratings-ou-close --family-size 1 --against-span output/gate_ouc_sens.json --out gate_ouc_test.json
   ```
2. **Better on home/draw/away than `odds-ratings-ou`:** the paired RPS delta.
   - Test decade: a 95% interval excluding zero on the favourable side, or P(better) ≥ 0.95, with
     the season-clustered interval quoted.
   - Sensitivity decade: P(better) ≥ 0.5.
3. **No harm on over/under against `odds-ratings-ou`:** over-2.5 Brier delta ≤ +0.0002 on each
   decade.

Conditions 2 and 3 come from the 2026-11-24 versus-incumbent script with the arms swapped. The
script lives in `docs/plans/2026-12-14-odds-ratings-ou-close/`.

**If all three pass:**
- `odds-ratings-ou-close` becomes the market-informed track's model, and the incumbent stays
  registered.
- **Wiring into `pl live` waits for the owner.** The rule requires a retune before wiring, and the
  tuning span, the only window a retune may use, has no closing prices. Two ways out, both the
  owner's call: wire with the inherited settings and record that the retune could not be run, or
  name a window for it.

**If any fails:** the incumbent stays and the result is recorded.

### Expectations, stated so they can be wrong

- **Home/draw/away against the incumbent:** −0.0003 on the test decade (plausible range −0.0001 to
  −0.0006). About 55% that it clears P(better) ≥ 0.95. The paired delta between two near-identical
  models has little variance, so a small effect can resolve.
- **Gap to bet365's Friday line:** +0.0018 → about +0.0015.
- **Over/under:** level or slightly better.
- **Sensitivity decade:** a delta near zero, since only four of its ten seasons differ.

---

## 2026-12-14 — RESULT: `odds-ratings-ou-close` passes every registered condition and is accepted as the market-informed track's model; wiring waits for the owner

Run as pre-registered (0a64fad), against code committed before the run (e0ec1ec). Reports:
- `output/gate_ouc_{sens,test}.json`;
- `docs/plans/2026-12-14-odds-ratings-ou-close/versus_incumbent.json` (git-ignored).

One process note: the first attempt ran the versus-incumbent script beside the two gate walks.
That process died with no output and exit 1. Run alone, unchanged, it completed. The cause was not
investigated and is not recorded as known.

### Condition 1: all four gates against production — PASS

| | test decade | sensitivity decade |
|---|---|---|
| RPS, production → arm | 0.1981 → **0.1954** (incumbent 0.1958) | 0.1952 → 0.1943 (incumbent 0.1945) |
| gate 1 | **pass**: −0.00271 [−0.00423, −0.00120]. By season [−0.00431, −0.00102]; 8/10 seasons | P(better) 0.901 (incumbent 0.830), 7/10 seasons |
| gate 2: gap to bet365 Friday | **+0.00143** (incumbent +0.0018, production +0.0041) | +0.00098 (incumbent +0.0012) |
| gate 3 | pass (family of 1), BH p 0.0004 | |
| gate 4 | pass, sensitivity P 0.901 | |

### Condition 2: better on home/draw/away than `odds-ratings-ou` — PASS

| | RPS delta | by-match 95% CI | P(better) | by season | seasons favouring |
|---|---|---|---|---|---|
| test decade | **−0.00039** | [−0.00078, +0.00001] | **0.973** ≥ 0.95 | [−0.00075, −0.00003] | 7/10 |
| sensitivity decade | −0.00025 | [−0.00049, −0.00001] | 0.980 ≥ 0.5 | [−0.00056, +0.00002] | 3 |

- **The test decade passes on P(better), not on the interval.** The by-match interval touches zero
  at +0.00001. The season-clustered interval, quoted as the rule requires, excludes zero.
- **Sensitivity decade:** only 2012-13 on differ from the incumbent; earlier seasons are identical
  by construction. The 3 seasons favouring the arm are out of those four.

### Condition 3: no harm on over/under against `odds-ratings-ou` — PASS

| | over-2.5 Brier delta | bar |
|---|---|---|
| test decade | −0.00005, P(better) 0.58 | ≤ +0.0002: pass |
| sensitivity decade | +0.00003, P(better) 0.35 | ≤ +0.0002: pass |

### Prediction scoring

| prediction | outcome |
|---|---|
| −0.0003 vs incumbent on the test decade, range −0.0001 to −0.0006 | **right:** −0.00039 |
| ~55% that it clears P ≥ 0.95 | cleared, at 0.973 |
| gap to Friday about +0.0015 | **right:** +0.00143 |
| over/under level or slightly better | **right:** −0.00005 and +0.00003 |
| sensitivity delta near zero | **wrong in size:** −0.00025 at P 0.980, about two-thirds of the test effect from four differing seasons |

### What it means

- **`odds-ratings-ou-close` is the market-informed track's best model.** Production stays
  `dc+sot-form` by the two-track rule. `odds-ratings-ou` stays registered, so earlier numbers keep
  their meaning.
- **The gap to the Friday line falls by about a fifth** (+0.0018 → +0.0014 on the test decade). The
  closing prices of earlier matches carry strength information the Friday prices lacked.
- **Not done, as pre-registered: wiring into `pl live`.** The acceptance rule requires a retune
  before wiring, and the tuning span has no closing prices. The owner chooses between:
  - wiring with the inherited settings (30 days, ridge 0.05) and recording that the retune could
    not be run on the tuning span;
  - naming a window for the retune.
- **Live data:** the closing average already prices all of 2026-27, so the live arm would read the
  close for every earlier match this season.

---

## 2026-12-14 — WIRED: `odds-ratings-ou-close` replaces `odds-ratings-ou` in `pl live`, on inherited settings

**The owner's decision:** wire as-is. The acceptance rule requires a retune before wiring. The
tuning span has no closing prices, so **the retune was not run**:
- the arm keeps `odds-ratings-ou`'s settings, 30 days and ridge 0.05;
- those were themselves retuned and kept on 2026-11-24.

This is a recorded departure from the rule, not a retune that passed.

### What changed

- **`pl live`'s default arms:** `dc+sot-form, odds-ratings-ou-close, dixon-coles, home-rate,
  uniform`. `odds-ratings-ou` froze 2026-11-29 to 2026-12-14 and stays registered, so `pl live
  --score` still scores its frozen rounds.
- **`pl predict --arm odds-ratings-ou-close`:** available, with the same club-evidence warnings.
  A test confirms predict and the live freeze give the same home/draw/away for both market arms.
- **First frozen round:** the next one. 2026-12-14 (Hull v Tottenham) was already frozen with
  `odds-ratings-ou`, and frozen files are never rewritten.

---

## 2026-12-14 — PRE-REGISTRATION: `odds-ratings-ou-close-rho`, the market-informed ratings forecasting the market's own draw

Written and committed before the arm is built or any forecast of it is scored. Only prices have
been read (`docs/plans/2026-12-14-odds-ratings-rho/prices_only.py`, git-ignored); no result.

### Why

The market-informed model forecasts with independent Poisson. Its rates are fitted to two numbers
per earlier match: P(home) − P(away) and P(over 2.5). The draw price, the third number, is never
used.

Prices alone show the cost: in **every** season from 2002-03 to 2026-27, the model's draw, at the
market's own rates, sits **1.4 to 2.2 points below the market's draw price**. The external audit
(2026-12-14) found the same shortfall in the live files, 2.1 to 3.6 points per fixture.

### The mechanism, and why it needs no new setting

Dixon-Coles' rho moves `2·rho·λμ·e^-(λ+μ)` of probability from home and away into the draw, equal
amounts from each. It touches only 0-0, 1-0, 0-1 and 1-1.
- **P(home) − P(away) is unchanged exactly,** because the two moves are both `rho·λμ·e^-(λ+μ)`.
- **P(over 2.5) is unchanged exactly,** because every cell touched has two goals or fewer.

So rho leaves the two-market inversion, and every fitted rating, exactly as they are.

Each match priced on both markets then gives its own rho in closed form:
`rho_i = (D_market − D_independent) / (−2·λμ·e^-(λ+μ))`.
- Per match, rho_i has a standard deviation of 0.03-0.06.
- Its season means are −0.05 to −0.11, negative every season. The 2000s sit near −0.10, the
  2020s near −0.06.

### The arm

`odds-ratings-ou-close` (incumbent, unchanged settings), plus:
- **Rho:** the mean of rho_i over the same priced matches the ratings fit uses, with the same
  30-day decay weights, re-estimated at every refit. It is the market's own draw, with the same
  memory as everything else the model reads. **No value is chosen or searched.**
- **Forecast:** the Dixon-Coles grid at that rho, clamped per match as production's is.
- **No match priced on both markets in the lookback:** rho = 0, the incumbent exactly. This
  happens only before 2002-03.

Track: market-informed, `reads_match_prices=False`.

### Stage 1: tuning-span falsifier

**Pool:** 2002-03..2005-06, as for the earlier falsifiers. The incumbent is re-run with the same
code, and is identical to `odds-ratings-ou` there, since no closing price exists.

**Withdraw unless BOTH hold** (paired bootstrap against the incumbent):
1. home/draw/away **log loss** delta < 0, with P(better) ≥ 0.5;
2. RPS delta ≤ +0.0002.

Reported, not gating:
- forecast vs observed draw rate;
- exact-score log loss;
- over-2.5 Brier, which must be unchanged to grid precision; a difference above 1e-9 is a bug and
  stops the run.

### Stage 2: the full test, only if stage 1 passes

It is a candidate to **replace `odds-ratings-ou-close`**. All three must hold:

1. **The track's entry rule:** all four gates against production.
   ```
   pl compare --arms dc+sot-form,odds-ratings-ou-close-rho --family-size 1 --sensitivity --out gate_ocr_sens.json
   pl compare --arms dc+sot-form,odds-ratings-ou-close-rho --family-size 1 --against-span output/gate_ocr_sens.json --out gate_ocr_test.json
   ```
2. **Better on home/draw/away log loss than the incumbent.**
   - Test decade: a 95% interval excluding zero on the favourable side, or P(better) ≥ 0.95, with
     the season-clustered interval quoted.
   - Sensitivity decade: P(better) ≥ 0.5.
3. **No harm on RPS against the incumbent:** delta ≤ +0.0002 on each decade.

Log loss is the primary score here, not RPS. RPS barely registers a move of equal mass from home
and away into the draw, which is why gate 1 against production stays on RPS: the arm must still
earn its place on the rule's own score.

**If all three pass:** it replaces the incumbent. Wiring keeps the inherited settings, as for the
closing arm, since the arm adds no setting to retune.
**If any fails:** the incumbent stays and the result is recorded.

### Expectations, stated so they can be wrong

- **Draw rate:** the forecast draw rises by about 1.8 points. On the tuning span that may
  **overshoot** the observed rate. The audit found rho −0.05 matched the observed draw there, and
  the prices imply about −0.09.
- **Log loss vs the incumbent:** −0.0004 to −0.0008 on the test decade. About 60% that condition
  2 passes on the test decade.
- **RPS:** within ±0.00005 of the incumbent.
- **Main risk:** the market's draw price is itself too high (draw over-pricing, a known
  favourite-longshot cousin). The forecast would then copy that error at full strength.

---

## 2026-12-14 — RESULT, stage 1: `odds-ratings-ou-close-rho` passes its tuning-span falsifier, but overshoots the draw

Run as pre-registered (49e7d86) against code committed before the run (9712624). Pool:
2002-03..2005-06, 1,520 matches. Script and output in `docs/plans/2026-12-14-odds-ratings-rho/`
(git-ignored).

| | incumbent | arm | delta, arm − incumbent | 95% CI | P(better) |
|---|---|---|---|---|---|
| home/draw/away log loss | 0.98137 | 0.98064 | **−0.00073** | [−0.00333, +0.00188] | **0.707** |
| RPS | 0.198517 | 0.198515 | −0.000003 | [−0.00025, +0.00024] | 0.506 |
| exact-score log loss (reported) | 2.8359 | 2.8387 | **+0.0028** | [−0.0010, +0.0067] | 0.074 |
| over-2.5 Brier (reported) | 0.248428 | 0.248428 | max per-match difference 3e-16 | | |

- **Draw rate:** forecast 24.2% → **26.4%**, against **25.3%** observed. The arm overshoots by about
  as much as the incumbent undershot.
- **Falsifier: PASS.** Log loss delta < 0 at P 0.707 ≥ 0.5, and RPS within +0.0002.
- **Over/under is unchanged to 3e-16,** as the mechanism requires, so the check that would have
  stopped the run did not fire.

### Read before stage 2

- **The prediction of an overshoot was right.** On 2002-06 the market's draw price, which rho
  copies, sits above the observed draw rate.
- **Exact-score log loss gets worse.** Copying the market's draw puts too much on 0-0 and 1-1.
  Home/draw/away log loss still improves, because the incumbent's shortfall was costlier than the
  overshoot.
- **Stage 2 runs as registered.** It cannot be redesigned now, for example by shrinking rho toward
  the observed draw: that would be a new candidate selected on this span's results.

---

## 2026-12-14 — RESULT, stage 2: `odds-ratings-ou-close-rho` FAILS condition 2 on the test decade; the incumbent stays

Run as pre-registered (49e7d86) against code committed before the run (9712624), with the three runs
in sequence. Reports:
- `output/gate_ocr_{sens,test}.json`;
- `docs/plans/2026-12-14-odds-ratings-rho/versus_incumbent.json` (git-ignored).

### Condition 1: all four gates against production — pass

| | test decade | sensitivity decade |
|---|---|---|
| gate 1 | pass, by season [−0.00424, −0.00108], 9/10 seasons | P(better) 0.938 |
| gate 2: gap to bet365 Friday | +0.00144 (incumbent +0.00143) | |
| gates 3 and 4 | pass, BH p 0.0004; sensitivity P 0.938 | |

### Condition 2: better home/draw/away log loss than `odds-ratings-ou-close` — FAIL

| | log-loss delta | 95% CI | P(better) | by season | seasons favouring |
|---|---|---|---|---|---|
| **test decade** | **+0.00007** | [−0.00118, +0.00130] | **0.451** (bar 0.95) | [−0.00120, +0.00149] | 6/10 |
| sensitivity decade | −0.00187 | [−0.00348, −0.00020] | 0.986 (bar 0.5) | [−0.00343, −0.00025] | 7/10 |

### Condition 3: no harm on RPS — pass

| | RPS delta |
|---|---|
| test decade | +0.000004 |
| sensitivity decade | −0.00017, P(better) 0.987 |

### Draw rates (reported)

| | observed | incumbent | arm |
|---|---|---|---|
| tuning 2002-06 | 25.3% | 24.2% | 26.4% |
| sensitivity 2006-16 | 25.8% | 23.4% | 25.4% |
| test 2016-26 | 23.2% | 22.5% | 24.0% |

Exact-score log loss: −0.0006 (P 0.70) on the sensitivity decade and −0.0002 (P 0.57) on the test
decade, against +0.0028 on the tuning span.

### Verdict

**Not accepted; `odds-ratings-ou-close` stays.** The arm stays registered so these numbers keep
their meaning.

### What it says

- **It works where the incumbent's draw shortfall is large, and not where it is small.**
  - 2006-16: shortfall 2.4 points. Copying the market's draw nearly closes it: 25.4% against
    25.8%, and log loss is clearly better.
  - 2016-26: the incumbent is only 0.7 points short. The market's draw, copied at full strength,
    overshoots by 0.8 points, and the gain is gone.
  - The market's draw price runs above the observed rate on both the tuning and test spans.
- **The prediction:** −0.0004 to −0.0008 on the test decade with about 60% to pass. **Wrong:**
  +0.00007. The overshoot named as the main risk is what happened on the test decade.
- **Re-entry.** A rho estimated from results rather than prices, or a market rho shrunk toward
  them, would be a new candidate, selected on the tuning span. The evaluation decades have now
  been seen for the market-draw idea, so a successor must justify itself on the tuning span alone.
  It must also beat this arm's tuning numbers, not just the incumbent's.

---

## 2026-12-15 — PRE-REGISTRATION: `odds-ratings-ou-close-slow`, the market ratings with a year's memory for the level and home advantage

Written and committed before the arm is built or any forecast of it is scored. Only prices have
been read; no result.

### Why

The external audit (2026-12-14) proposed fitting the league's goal level and home advantage with
a 365-day half-life instead of the 30 days the team ratings use. It reported −0.00016 RPS on the
tuning span. That is the audit's number, not reproduced.

### What the prices already show

- **2002-06, refits every fifth matchday:** between refits, the 30-day fit moves the level and the
  home advantage by about 0.0075 in log terms; the 365-day fit moves them by 0.0015. That is under
  1% in the rates either way.
- **2020-21, empty stadiums:** the market's own home advantage, read at 30 days, fell from 0.25
  (February 2020) to 0.13-0.15 (December 2020 to March 2021).
  - At 365 days it stayed 0.06-0.07 higher all season.
  - It then lagged the other way once crowds returned: 0.186-0.192 against 0.206-0.218 at 30 days
    in 2021-22.
  - The level lagged too: +0.135 against +0.210 in December 2020.
- **So the slow memory buys a small noise reduction and pays for it whenever the league really
  shifts.** The tuning span has no such shift and the test decade has the largest on record.

### The arm

`odds-ratings-ou-close`, unchanged, except how the level and home advantage are fitted:
1. **Fit them at 365 days:** the same weighted least squares, the same lookback and ridge, at
   `odds_ratings.level_half_life_days` = 365. Keep only those two numbers.
2. **Fit the team terms at 30 days with those two held fixed,** attack and defence each constrained
   to average zero over the clubs in the fit.
   - The incumbent already lands on exactly that centring: with a free level and a ridge on the
     teams, the ridge minimum puts both averages at zero.
   - So at a level half-life of 30 days the arm **is** the incumbent, and a test holds it to that.

365 is the audit's value. No other value is tried.

### Stage 1: tuning-span falsifier

**Pool:** 2002-03..2005-06, 1,520 matches, against the incumbent re-run with the same code.

**Withdraw unless BOTH hold:**
1. RPS delta < 0, with P(better) ≥ 0.5;
2. over-2.5 Brier delta ≤ +0.0002, since the level sets the goal markets.

### Stage 2: the full test, only if stage 1 passes

A candidate to **replace `odds-ratings-ou-close`**. All three must hold:
1. All four gates against production:
   ```
   pl compare --arms dc+sot-form,odds-ratings-ou-close-slow --family-size 1 --sensitivity --out gate_ocs_sens.json
   pl compare --arms dc+sot-form,odds-ratings-ou-close-slow --family-size 1 --against-span output/gate_ocs_sens.json --out gate_ocs_test.json
   ```
2. **Better RPS than the incumbent.**
   - Test decade: a 95% interval excluding zero on the favourable side, or P(better) ≥ 0.95, with
     the season-clustered interval quoted.
   - Sensitivity decade: P(better) ≥ 0.5.
3. **No harm on over/under:** over-2.5 Brier delta ≤ +0.0002 on each decade.

Per-season deltas are reported, with 2020-21 named.

### Expectations, stated so they can be wrong

- **Stage 1:** a delta within ±0.0001 of zero. About 50% that it passes, since P ≥ 0.5 is a coin
  toss on an effect this small.
- **Stage 2, if run:** about 10% that it passes. 2020-21 is the arm's worst season on the test
  decade, by more than any other season.
- If stage 1 passes on the audit's scale (−0.00016) and stage 2 fails on 2020-21, the lesson is
  that **the tuning span cannot select a memory length for league-wide terms**, since it contains
  no shift to punish a long one.

---

## 2026-12-15 — RESULT, stage 1: `odds-ratings-ou-close-slow` passes its tuning-span falsifier, at the audit's scale

Run as pre-registered (518a4e0) against code committed before the run (421069a). Pool: 2002-03..2005-06,
1,520 matches. Script and output in `docs/plans/2026-12-15-odds-ratings-slow/` (git-ignored).

| | incumbent | arm | delta | 95% CI | P(better) |
|---|---|---|---|---|---|
| RPS | 0.198517 | 0.198318 | **−0.00020** | [−0.00057, +0.00017] | **0.862** |
| log loss (reported) | 0.98137 | 0.98073 | −0.00064 | [−0.00175, +0.00049] | 0.873 |
| over-2.5 Brier | 0.248428 | 0.248468 | **+0.00004** | [−0.00020, +0.00030] | 0.386 |

- **By season, RPS:** 2002-03 −0.00075, 2003-04 +0.00024, 2004-05 −0.00009, 2005-06 −0.00019.
- **Home share:** forecast 46.6% → **47.3%**, against **47.3%** observed. The arm corrects a small
  bias in the home share, not only noise.

### Verdict and scoring

- **Falsifier: PASS.** RPS delta < 0 at P 0.862, and over-2.5 Brier within +0.0002.
- **Prediction "within ±0.0001 of zero": wrong.** −0.00020, the audit's scale. The log-loss gain
  matches the audit's figure exactly.
- **Stage 2 runs as registered.**

---

## 2026-12-15 — RESULT, stage 2: `odds-ratings-ou-close-slow` FAILS on the test decade, sunk by 2020-21; the incumbent stays

Run as pre-registered (518a4e0) against code committed before the run (421069a), the three runs in
sequence. Reports:
- `output/gate_ocs_{sens,test}.json`;
- `docs/plans/2026-12-15-odds-ratings-slow/versus_incumbent.json` (git-ignored).

### Condition 1: all four gates against production — pass

| | test decade | sensitivity decade |
|---|---|---|
| gate 1 | pass, by season [−0.00436, −0.00078], 7/10 seasons | P(better) 0.905 |
| gate 2: gap to bet365 Friday | +0.00155 (incumbent +0.00143) | |
| gates 3 and 4 | pass, BH p 0.0006; sensitivity P 0.905 | |

### Condition 2: better RPS than `odds-ratings-ou-close` — FAIL

| | RPS delta | 95% CI | P(better) | by season | seasons favouring |
|---|---|---|---|---|---|
| **test decade** | **+0.00012** | [−0.00013, +0.00038] | **0.183** (bar 0.95) | [−0.00026, +0.00067] | 7/10 |
| sensitivity decade | −0.00002 | [−0.00013, +0.00008] | 0.658 (bar 0.5) | [−0.00009, +0.00005] | 6/10 |

Test decade, RPS delta by season:

| season | delta | | season | delta |
|---|---|---|---|---|
| 2016-17 | −0.00050 | | 2021-22 | −0.00041 |
| 2017-18 | +0.00008 | | 2022-23 | +0.00036 |
| 2018-19 | −0.00012 | | 2023-24 | −0.00001 |
| 2019-20 | −0.00036 | | 2024-25 | −0.00023 |
| **2020-21** | **+0.00244** | | 2025-26 | −0.00007 |

### Condition 3: no harm on over/under — pass

| | over-2.5 Brier delta |
|---|---|
| test decade | −0.00002 |
| sensitivity decade | −0.00005 |

Log loss (reported): test +0.00039 (P 0.17), sensitivity −0.00007.

### Verdict

**Not accepted; `odds-ratings-ou-close` stays.** The arm stays registered.

### Prediction scoring

| prediction | outcome |
|---|---|
| about 10% to pass stage 2 | **right:** it failed |
| 2020-21 the worst season by more than any other | **right:** +0.00244 against a next-worst of +0.00036 |
| the tuning span cannot select a memory length for league-wide terms | **confirmed** |

On 2002-06 the long memory gained the audit's −0.00020. In the decade that contains a real shift
it lost, and the year that shift lasted outweighed the small gains of the other nine.

### Re-entry

- A long memory that resets at a known break (empty stadiums) would be a new candidate. It would
  be chosen after seeing this decade, so it could not be tested on the evaluation spans honestly.
- Outside a shift the measured gain is about −0.0001 a season, which is not worth an arm.
- **Closed.**

---

## 2026-12-15 — PRE-REGISTRATION: `dc+sot-form+shots`, production pooled with a shots model on its own short memory

Written and committed before the arm is built or any forecast of it is scored.

### Why

- **2026-08-17, the Pitcan reproduction:** a shots-on-target model improves steadily as its memory
  shortens: RPS 0.2020 at 1,460 days, 0.2000 at 730, 0.1985 at 365, 0.1975 at 180. NOTES then
  wrote that "a second observation channel must get its own decay rate". That table was measured on
  2013-19, which overlaps both evaluation decades, so it can motivate the arm but cannot choose its
  memory.
- **Arm 4 (2026-08-18) never did that.** `_pooled_channel_arm` fits the channel at
  `model.decay_half_life_days`, the goals model's 730 days (`compare.py:936`). Its `dc+sot` pool
  earned weight 0.103 and changed nothing. The external audit (2026-12-14) found the same.
- **So the short-memory shots channel has never been tested.** Production now carries a 20-match
  raw shots differential, which is short-memory shots information already. The question is whether
  a full shots ratings model adds anything beside it: one that adjusts for opponent and venue and
  has its own memory.

### The arm

- **Production (`dc+sot-form`), logarithmically pooled with the shots-on-target channel model**
  (`model/channels.py`). The channel model is fitted at `observation.channel_half_life_days`. It
  forecasts goals through a league-wide finishing factor, as Arm 4 did.
- **The pool weight** is fitted online exactly as Arm 4's was: at each barrier it minimises log
  loss over every earlier forecast whose result has landed, and it is pinned at 0 until 380 have.
- **Without shots history:** the arm is production exactly.
- Production's fit and forecast are untouched. Only the pool is added.

### Stage 1: choose the memory on the tuning span, and a falsifier

**Grid, fixed now:** 90, 180 and 365 days. Each runs the arm over the tuning span, 1996-97..2005-06.
Shots begin in 2000-01 and the weight needs a season of resolved forecasts, so only about 2001-02
on can differ from production.

- **Selection:** the lowest tuning-span RPS among the three. That value goes into config and is
  committed before stage 2.
- **Falsifier, on the selected value:** withdraw unless RPS delta against production < 0 with
  P(better) ≥ 0.5.
- **Reported:** log loss, the mean and range of the pool weight, and the same for all three
  memories.

### Stage 2: the full test, only if stage 1 passes

A candidate to replace production, so the acceptance rule in full:
```
pl compare --arms dc+sot-form,dc+sot-form+shots --family-size 1 --sensitivity --out gate_shots_sens.json
pl compare --arms dc+sot-form,dc+sot-form+shots --family-size 1 --against-span output/gate_shots_sens.json --out gate_shots_test.json
```
Family of 1: the memory is selected on the tuning span, as every earlier retune grid was.

**If it passes:** production changes. That is the owner's decision, with the retune the rule
requires, and nothing is wired before it.
**If it fails:** recorded, and the arm stays registered.

### Expectations, stated so they can be wrong

- **Selection:** 180 days, the reproduction's value.
- **Pool weight:** 0.15 to 0.35, between Arm 4's 0.10 for shots and its 0.46 for xG.
- **Stage 1:** passes, about 65%.
- **Stage 2:** test-decade RPS −0.0002 against production; about 15% to pass gate 1. The four-gate
  minimum detectable effect against `dc+sot-form` is 0.0007 to 0.00095 (2026-11-17), and xG, a
  stronger channel than this, earned −0.0004.
- **The 2013-14 shots-definition break:** a 180-day memory forgets it within a season, so the test
  decade should not suffer from it. The level shift lands in the channel's own scale, which the
  finishing factor absorbs.

---

## 2026-12-15 — RESULT, stage 1: the shots channel's memory is 90 days, and `dc+sot-form+shots` passes its tuning-span falsifier

Run as pre-registered (4681bc1) against code committed before the run (36d7b2b). Tuning span,
3,800 matches. Script and output in `docs/plans/2026-12-15-shots-channel/` (git-ignored).

**One false start, recorded:** the first attempt was named `select.py`. That shadows Python's
`select` module, so it died loading the corpus before any forecast was made. It was renamed
`choose_memory.py` and re-run unchanged.

| memory | RPS | delta vs production | 95% CI | P(better) | log-loss delta | weight: mean / max |
|---|---|---|---|---|---|---|
| **90 days** | **0.20358** | **−0.00015** | [−0.00040, +0.00009] | **0.888** | −0.00045 (P 0.869) | 0.080 / 0.243 |
| 180 days | 0.20362 | −0.00011 | [−0.00030, +0.00009] | 0.864 | −0.00031 (P 0.827) | 0.074 / 0.217 |
| 365 days | 0.20377 | +0.00005 | [−0.00011, +0.00020] | 0.269 | +0.00012 (P 0.310) | 0.049 / 0.162 |

Production: RPS 0.20373, log loss 1.00529.

- **Mean weight:** over all barriers. It is non-zero on 49% of them, from 2001-02 on, once a season
  of shots forecasts has resolved. Among those it averages about 0.16.
- **90 days, RPS delta by season:**

  | 2001-02 | 2002-03 | 2003-04 | 2004-05 | 2005-06 |
  |---|---|---|---|---|
  | +0.00003 | −0.00073 | −0.00081 | −0.00108 | **+0.00107** |

### Verdict and scoring

- **Selected: 90 days,** the lowest RPS, now in config as `observation.channel_half_life_days`.
- **Falsifier: PASS.** −0.00015 at P 0.888.
- **Shorter memory is better at every step,** the reproduction's direction. **90 is the edge of
  the grid,** so the best memory may be shorter. The grid was fixed in advance and is not
  extended after seeing this.

| prediction | outcome |
|---|---|
| 180 days selected | **wrong:** 90 |
| weight 0.15-0.35 | **right** among weighted barriers (about 0.16), max 0.24 |
| stage 1 passes, about 65% | **right** |

**Stage 2 runs as registered.**

---

## 2026-12-15 — RESULT, stage 2: `dc+sot-form+shots` REJECTS — gate 1 P 0.901 on the test decade; production stays `dc+sot-form`

Run as pre-registered (4681bc1) with the memory selected on the tuning span and committed before
the run (f90f9b8: 90 days). Reports: `output/gate_shots_{sens,test}.json`.

| | test decade | sensitivity decade |
|---|---|---|
| RPS, production → arm | 0.19813 → 0.19763 | 0.19516 → 0.19516 |
| gate 1 | **FAIL:** −0.00050 [−0.00126, +0.00025], **P 0.901** (bar 0.95). By season [−0.00100, +0.00001], 6/10 | P 0.517, 3/10 |
| gate 2: gap to bet365 Friday | pass: +0.00364 against +0.00414 | +0.00188 against +0.00188 |
| gate 3 | FAIL, BH p 0.158 | |
| gate 4 | pass, sensitivity P 0.517 | |
| log loss (reported) | −0.00125, P 0.844 | +0.00003, P 0.456 |

RPS delta by season:

| | 06-07 | 07-08 | 08-09 | 09-10 | 10-11 | 11-12 | 12-13 | 13-14 | 14-15 | 15-16 |
|---|---|---|---|---|---|---|---|---|---|---|
| sensitivity | 0 | +0.00031 | +0.00001 | 0 | 0 | −0.00004 | −0.00004 | −0.00036 | +0.00002 | +0.00009 |

| | 16-17 | 17-18 | 18-19 | 19-20 | 20-21 | 21-22 | 22-23 | 23-24 | 24-25 | 25-26 |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 0 | −0.00118 | +0.00028 | +0.00038 | −0.00182 | +0.00082 | −0.00109 | −0.00025 | −0.00111 | −0.00107 |

- **The first season of each decade is production exactly,** because the weight needs a season of
  resolved forecasts. On the sensitivity decade the fitted weight also stayed at 0 through 2009-11.

### Verdict

**Rejected.** Production stays `dc+sot-form`. The arm stays registered.

### What it says

- **The short-memory channel is real on the test decade, and too weak for the instrument.**
  - −0.00050 is the largest RPS gain an independent arm has shown against `dc+sot-form`, larger
    than xG's −0.0004 against plain Dixon-Coles in Arm 4.
  - Six of nine free seasons favour it, and the market gap narrows by 0.0005. (Corrected
    2026-12-15 by review: this first read seven. 2017-18, 2020-21 and 2022-23 to 2025-26 favour
    it; 2018-19, 2019-20 and 2021-22 do not.)
  - It is under the four-gate minimum detectable effect of 0.0007-0.00095 (2026-11-17), so P 0.901
    is about what an effect this size returns.
- **On 2006-16 it does nothing.** The pool rarely finds a use for the channel, which suggests the
  gain is a feature of the modern decade rather than a stable property.

### Prediction scoring

| prediction | outcome |
|---|---|
| test-decade RPS −0.0002 | **wrong in size:** −0.00050, two and a half times larger |
| about 15% to pass gate 1 | **direction right:** it failed, at P 0.901 |
| the 2013-14 shots break does not hurt | **held:** 2013-14 is the sensitivity decade's best season, −0.00036 |

### Re-entry

- **Two open threads, neither re-testable on these decades:**
  - the memory sat on the grid's short edge (90 days) on the tuning span;
  - the channel was strongest on the test decade.
- A shorter memory, or a fixed weight in place of the online one, would be a new candidate chosen
  after both decades were seen.
- **The live ledger cannot test this arm as built.**
  - Its weight is fitted from its own earlier forecasts within a walk, and every live freeze
    starts each arm from empty state (`live.py:156`, the 2026-12-14 fix).
  - **It would not even freeze.** Once the shots model fits, the arm records the outcomes of the
    fixtures it forecasts (`outcomes_of(ctx.test)`), and that refuses rows without a result. So
    `pl live --arms dc+sot-form+shots` would raise. (Corrected 2026-12-15 by review: this first
    said the arm would freeze an exact copy of production.) It is not in `pl live`'s default arms,
    so nothing live is affected.
  - A live test needs a **fixed** weight, for example the test walk's final 0.27, and no outcome
    bookkeeping. That is a new specification, and adopting it is the owner's call.

**Pool weight (from the report's `blend` field; it is labelled `weight_on_gbm` because the
summary code is shared):**

| | test decade | tuning span |
|---|---|---|
| mean | **0.30** | about 0.16 among weighted barriers |
| max | 0.62 | 0.24 |
| final | 0.27 | |
| barriers with weight above 0.05 | 91% | |

The pool leaned on the channel far more in the modern decade than on the tuning span.

---

## 2026-12-15 — PRE-REGISTRATION: re-opening the promotion prior on production, after the cold-start fix (`dc+sot-form+promo`)

Written and committed before the arm is built or any forecast of it is scored. The only thing
computed is exposure: fixture counts, with no results read.

### Why re-open a closed line

**Arm 11 (2026-08-25) stopped at its pre-flight.** Its promotion prior, shrinkage 16 against the
seam off, gained −0.000591 on the tuning span, season-clustered 95% CI [−0.001296, +0.000064]. That
missed by 6e-5. It also found **"Site A is inert"**: the pin moved RPS by 4e-5, because the pinned
clubs "do not appear often enough in the scored pool".

The external audit (2026-12-14) pointed out that Arm 11 ran before two changes:
- **The 2026-11-18 cold-start fix.** Arm 11's bar was the broken one, 2.3-8.9 effective matches
  instead of the intended ~15. So a promoted club was fitted, noisily, after a handful of matches,
  where it is now held at the league average far longer. Site A replaces exactly that default.
- **The production model.** Arm 11 sat on plain Dixon-Coles. Production is now `dc+sot-form`, which
  already carries a promoted club's stale top-flight shots form.

**Exposure, counted without results** (`docs/plans/2026-12-15-promotion-prior/pinned_exposure.py`).
Scored fixtures involving a pinned or unseen club:

| span | rule Arm 11 ran under | corrected rule |
|---|---|---|
| tuning | 136 of 3,800 (3.6%) | **199 (5.2%)** |
| sensitivity | 79 (2.1%) | **244 (6.4%)** |
| test | 36 (0.9%) | **156 (4.1%)** |

**The pin's reach grew 1.5× on the tuning span and 4.5× on the test decade.** Scaled by exposure
alone, Site A is still worth only about −0.00006 on the tuning span, but Arm 11 missed by 6e-5.

**General shrinkage (Arm 12) is NOT re-opened.** It closed because its whole gain sat in promoted
fixtures, and +0.000056 on everything else. The cold-start fix does not change that, and it pins
the thin-data clubs that general shrinkage would have reached.

### The arm

`dc+sot-form+promo`: production (`dc+sot-form`, through the same `_context_arm`) with the promotion
seam switched on.
- **Site A:** unidentified clubs are scored at the promoted-club prior, not at the league average.
- **Site B:** fitted promoted clubs are ridged toward the prior.
- **The prior** is estimated per barrier from training rows, E0 only, exactly as in Arm 11.
- **Where fewer than `min_prior_clubs` promoted clubs are in the window,** the arm is production
  exactly.

### Stage 1: Arm 11's own pre-flight, on the tuning span

**Grid, fixed now:** shrinkage 0 (Site A alone), 4, 16 and 64. These are Arm 11's points around its
optimum.
- **Selection:** the lowest tuning RPS.
- **Rule 1, as Arm 11 applied it:** the selected value against production, season-clustered 95%
  interval. **It must exclude zero on the favourable side, or the arm stops** and the line stays
  closed with these numbers added.
- **Reported:** every grid point's delta; RPS split into fixtures involving a promoted club versus
  established only, as Arm 12's falsifier did.

### Stage 2, only if rule 1 resolves

The four gates against production, family of 1:
```
pl compare --arms dc+sot-form,dc+sot-form+promo --family-size 1 --sensitivity --out gate_promo_sens.json
pl compare --arms dc+sot-form,dc+sot-form+promo --family-size 1 --against-span output/gate_promo_sens.json --out gate_promo_test.json
```

**If accepted:** production changes, which is the owner's decision. The season simulator's own
rejection of the prior (2026-08-26, re-run 2026-12-14) is a separate instrument and stays
recorded; it would need its own re-test.

### Expectations, stated so they can be wrong

- **Shrinkage 0 (Site A alone):** about −0.00006, no longer inert but still small.
- **Selected value:** 16 again. Delta −0.0006 to −0.0008.
- **Rule 1:** about 35% that it resolves. It sat 6e-5 short, and production's shots form may already
  hold part of what the prior adds for returning clubs.
- **Stage 2, if reached:** about 25% that gate 1 passes.

---

## 2026-12-15 — RESULT, stage 1: the promotion prior on production stops at its pre-flight again; the line stays closed

Run as pre-registered (9292688) against code committed before the run (6b361c0). Tuning span,
3,800 matches; 1,080 of them involve a promoted club. Script and output in
`docs/plans/2026-12-15-promotion-prior/` (git-ignored).

Production: RPS 0.20373, log loss 1.00529.

| shrinkage | RPS | delta | promoted fixtures | established only | log loss |
|---|---|---|---|---|---|
| 0 (the pin alone) | 0.20356 | −0.00017 | −0.00059 | 0 exactly | 1.00475 |
| 4 | 0.20339 | −0.00034 | −0.00121 | +0.00001 | 1.00406 |
| **16** | **0.20331** | **−0.00042** | −0.00153 | +0.00002 | 1.00367 |
| 64 | 0.20348 | −0.00024 | −0.00098 | +0.00005 | 1.00413 |

- **Selected: 16,** the lowest RPS, the same interior optimum as Arm 11.
- **Rule 1: UNRESOLVED.** −0.00042, season-clustered 95% CI [−0.00117, +0.00033], P 0.865. By
  match the interval is [−0.00110, +0.00025]. It misses by 0.00033, five times Arm 11's 0.00006
  miss. **The arm stops before the gate,** as registered. No evaluation decade was walked, so the
  multiplicity family is unchanged.

RPS delta by season, in units of 1e-5:

| shrinkage | 96-97 | 97-98 | 98-99 | 99-00 | 00-01 | 01-02 | 02-03 | 03-04 | 04-05 | 05-06 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | +29 | −126 | +53 | −250 | −23 | +108 | −14 | −34 | −67 | +157 |
| 16 | −27 | −258 | −25 | −190 | +105 | −23 | −9 | −82 | −92 | +181 |

At shrinkage 16, 8 of 10 seasons favour the arm, but 2005-06 and 2000-01 go the other way by
enough to keep the interval open.

### What it says

1. **The cold-start fix woke the pin.** At shrinkage 0, scoring the pinned clubs at the promoted
   prior gains −0.00017. Arm 11 measured 4e-5. That is four times as much, all of it in promoted
   fixtures, and exactly 0 elsewhere. Exposure grew 1.5×, so the pin also does more per fixture
   now: under the old bar a club was released to a noisy fit before the pin could matter.
2. **On production, the total is smaller than on plain Dixon-Coles:** −0.00042 against Arm 11's
   −0.00059. The penalty site lost more than the pin gained. Production's stale shots form already
   carries part of what the prior said about returning clubs (compare the `dc+sot-form+e1` and
   `-recent` entries). That reading is plausible and was not tested separately.
3. **Arm 12's falsifier pattern holds again.** The whole gain sits in promoted fixtures
   (−0.00153), and established fixtures get slightly worse at every strength. The prior is a
   promoted-club correction and nothing else.

### Prediction scoring

| prediction | outcome |
|---|---|
| shrinkage 0, about −0.00006 | **wrong in size:** −0.00017, about three times larger |
| 16 selected | **right** |
| delta −0.0006 to −0.0008 | **wrong:** −0.00042 |
| about 35% that rule 1 resolves | it did not, by a wide margin |

### Status

- `model.seams.promotion.enabled` stays **false**, and production stays `dc+sot-form`.
- The `dc+sot-form+promo` arm stays registered.
- The CLOSED-LINES row is amended, and the re-entry condition is unchanged: materially more data,
  or a mechanism with a larger effect.
- **This closes the audit's P2 list:**
  - the closing-price market model is accepted and live;
  - the market's draw rate, a slow level and home advantage, the short-memory shots channel, and
    this prior are each rejected or stopped.

---

## 2026-12-17 — FIX: `pl goals` scores the multi-division arms

`pl goals --arm dc-tiers` crashed with the arm's own refusal ("needs multi-division history"),
because `walk_grids` built each context without the lower divisions. The arms in
`ARMS_NEEDING_TIERS` (`dc-tiers`, `dc-tiers3`, `dc+sot-form+e1`) could therefore never have their
goal markets measured.

**The fix:**
- `walk_grids` takes `tiers` and truncates it at every barrier with `training_frame`, as `run_arm`
  does.
- `cmd_goals` passes the played corpus for those arms only, as `pl compare` does.
- Without `tiers`, such an arm is now refused with a `GoalMarketError` rather than a traceback.

**Tests, each failing on the old source:**
- the clean refusal;
- the grids collapse to `run_arm`'s forecast to 1e-9, and differ from E0 alone;
- rewriting E1 results from the first barrier on leaves that barrier's grids bit-identical and
  moves the later ones.

**Smoke run, 2024-25 only.** No forecast changed, and this is not an evaluation:

| arm | total-goals RPS | climatology |
|---|---|---|
| `dc-tiers` | 0.14199 | 0.14252 |
| `dc-tiers3` | 0.14196 | 0.14252 |
| `dc+sot-form+e1` | 0.1423 | 0.14252 |
| `dc+sot-form` | 0.1423 | 0.14252 |

All three multi-division arms pass the built-in grid-against-forecast check.

---

## 2026-12-20 — LEDGER: Hull v Tottenham was witnessed, and the 12-14 December round is scored

**Settled.** Football-data's `Time` column gives Hull v Tottenham a 20:00 kickoff on Monday 14
December. The push that carried its freeze went up at 17:10 UTC, so **the forecast is witnessed**.
This closes the open question in the 2026-12-14 ledger entry. The other nine fixtures of the round
kicked off between Saturday 15:00 and Sunday 19:00, before the push, and stay unwitnessed.

**Witnessed ledger to date: 26 of 46 scored fixtures**, all except 2026-12-01, 2026-12-02,
2026-12-03, Chelsea v Liverpool (2026-12-05), 2026-12-12 and 2026-12-13.

**The round.** Production 0.2051 against bet365's Friday line at 0.2038 over the ten fixtures. It
was worse than the line by 0.013 in total: Hull's 2-0 win gained 0.247, and the other nine lost 0.260,
0.110 of it on Coventry 0-6 Aston Villa.

**The ledger after 46** (production minus bet365 RPS per match; negative means production is ahead):

| fixtures | n | production | bet365 | difference (SE) | z |
|---|---|---|---|---|---|
| all | 46 | 0.2033 | 0.2175 | −0.0142 (0.0103) | −1.4 |
| witnessed | 26 | 0.2211 | 0.2535 | −0.0324 (0.0153) | −2.1 |
| Hull's matches | 5 | 0.3076 | 0.4490 | −0.1414 (0.0405) | −3.5 |
| all without Hull | 41 | 0.1906 | 0.1893 | +0.0013 (0.0077) | +0.2 |
| witnessed without Hull | 22 | 0.1976 | 0.2044 | −0.0068 (0.0099) | −0.7 |

**How to read it.** The whole lead is Hull: 0.707 RPS from five matches, against 0.653 in total.
Without them production is level with the line. The witnessed rows look stronger than the full ledger
because four of Hull's five matches are among them, so that z of −2.1 is the same Hull effect and not
separate evidence. Hull was picked out after seeing the results, so its own z is descriptive only.

The 2026-12-14 diagnostic found that home sides rated this way by production and not by the line won
15% of the time over twenty seasons. Hull won this one. One result does not change that finding, and
nothing else changes: no arm, no setting, no file in `output/live` edited.

The 19-21 December round was frozen and pushed on Friday 18 December, with the push at 17:16:46 UTC,
the day before its first kickoff.
