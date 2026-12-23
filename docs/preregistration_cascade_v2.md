# Pre-registration: does composition pay on MMLU-Pro?

*composita, OpenMined Ensembles & Routing grant. Written 2026-12-22, before any MMLU-Pro
answer has been collected. The git commit that adds this file is its timestamp; amended
2026-12-22, still before any MMLU-Pro data (see Amendments before data).*

## Why

On SeqQA (Week 6, [`docs/week6_method_v1.md`](week6_method_v1.md)) five compositions and one
cost-aware cascade beat the single-model cost-accuracy frontier. But the cascade rule (v2)
was designed after seeing the SeqQA results, and many methods were compared. This document
fixes the rule, the tests and the decision criteria **before** the MMLU-Pro data exists, so
the MMLU-Pro results are a test, not a second fit.

## What is fixed here

Everything below is fixed. Any change after the first MMLU-Pro answer is collected is a
**deviation**: it is logged in the Deviations section at the end with its date and reason,
and the pre-registered analysis is still reported next to the changed one.

### Data

- **Benchmark:** `inspect-mmlu_pro`, revision `145edec84bfc2324`, 12,032 questions, pins in
  `configs/benchmarks.json` (dataset TIGER-Lab/MMLU-Pro test @ `527feea0`, serving shuffle
  seed 20260917). 10 options, no "Insufficient information" option.
- **Questions:** one subject-stratified, randomly ordered list of all 12,032 case ids, written
  by a script with master seed **20261222** before any run and committed. The study runs the
  longest prefix of that list the remaining credit covers, **at least 2,000 questions**
  (`configs/budget.json`). The size N is set from measured cost and remaining credit only,
  before any answers are seen, and is never changed because of results.
- **Held-out splits:** 1,000 fixed 50/50 splits of the N questions, made by
  `make_splits.py` with master seed **20261223**, ids stored explicitly, committed before
  analysis.

### Models and sampling

- The same 7 models and settings as SeqQA (`configs/models.json`, `configs/sampling.json`):
  cheap models haiku, luna, flash with k = 5 samples (seeds 0–4); expensive and frontier
  models opus, terra, argon, sol with k = 1. Temperature, reasoning effort (medium; argon at
  provider default), max_tokens 16,000, benchmark default prompt, request cache off, capture on.
- **Versions:** every run is checked against `configs/model_versions.json` before and after;
  a mismatch invalidates that run, and versions are never mixed. If a model's version has
  changed since SeqQA, its MMLU-Pro results are reported under the new version and **not**
  presented as a replication of the SeqQA result for that model or any composition using it.
- **Failures:** a refusal, failed call or no extractable answer counts as not correct. Failed
  chunks are re-run whole (same settings); individual questions are never re-run selectively.

### Metric and frontier

- **Accuracy:** correct / N. Accuracy excluding refusals is reported alongside but is not
  used for any decision.
- **Cost:** tokens × the **Dec 13 price table** (`configs/prices_2026-12-13.json`), the same
  for every method. Sensitivity: the Nov 15 table and a price snapshot taken on the day the
  MMLU-Pro runs finish. Decisions use the Dec 13 table only.
- **Frontier:** upper hull of the 7 single models in (cost, accuracy) on the same questions,
  with mixing (any point on the line between two models). **Gain** = accuracy − frontier
  accuracy at the same cost.
- **Analysis code:** `analysis/load.py` and `analysis/method.py` as of this commit. The only
  allowed changes are loading MMLU-Pro instead of SeqQA: file paths, case ids, N, and reading
  the answer letter and correct/incorrect from MMLU-Pro's scorer output. Scoring is SF's. Votes count every extracted
  letter; failed calls abstain; ties go to the first sample holding a top letter.

### The cascade rule (v2), fixed

For a cheap model with k samples and threshold t:
1. Take the plurality letter over the k cheap samples.
2. **Answer** with it if it has at least t votes, is not tied, and exists.
3. **Otherwise escalate:** ask the expensive model (its single sample) and use its answer.
   Cost = the k cheap calls, plus the expensive call when escalated.

On SeqQA, v2 also escalated when the top letter was the "Insufficient information" option.
**MMLU-Pro has no such option, so this trigger never fires**; v2 on MMLU-Pro is the rule
above. This is decided now, not after seeing results.

(k, t) are chosen per pair on each split's select half: the (k, t) with the largest gain over
the select half's frontier, over k = 1…5 and t = 1…k+1 (t = k+1 = always escalate). The
chosen (k, t) is scored on the report half against the report half's frontier.

## Hypotheses and tests

**Held-out cascade test (used for every cascade below).** For each of the 1,000 splits:
choose (k, t) on the select half as above; then draw 10 bootstrap resamples (with
replacement) of the report-half questions and compute, for each, the chosen cascade's gain
over that resample's single-model frontier. This gives 10,000 held-out gains that reflect
both the split and the sampling of questions. The estimate is their mean; the interval is
their percentiles.

**Bootstrap test (used for votes and trios).** Gain over the full-N single-model frontier,
10,000 bootstrap resamples of the N questions; estimate on the full N, interval from the
percentiles.

**Primary (one test, no correction).**
- **H1: the haiku → opus v2 cascade pays on MMLU-Pro.** Held-out cascade test. H1 is
  supported if the 95% interval is above 0 (2.5th percentile > 0).

**Secondary (5 tests, Bonferroni: each at 0.05 / 5, i.e. its 99% interval must be above 0;
0.5th percentile > 0).** Reported as estimate and 99% interval.
1. flash → argon, v2 cascade (held-out cascade test)
2. luna → terra, v2 cascade (held-out cascade test)
3. haiku vote ×5 (bootstrap test)
4. trio → argon: flash, luna, haiku vote; ask argon unless unanimous (bootstrap test)
5. sol + argon + opus vote (bootstrap test)

Votes and trios are averaged over seed subsets exactly as on SeqQA. Bonferroni is used
rather than Holm so that every decision can be read from its reported interval.

**Exploratory.** Everything else is reported as exploratory and never as confirming
anything: haiku vote ×3, trio → sol and trio → terra, other k, other pairs such as
haiku → argon, per-subject results, refusal analysis, latency.

## How results will be read

- **"Composition pays on MMLU-Pro"** only if H1 is supported. Secondary results that pass
  their corrected test are reported as also paying; those that fail are reported as not
  paying, not as "trending".
- **"Generalises from SeqQA"** only for methods that paid on SeqQA and pass here, with all
  models on the same versions as on SeqQA.
- If H1 fails, the write-up says composition did not pay on MMLU-Pro for the pre-registered
  rule, whatever exploratory analyses show.
- Price sensitivity is reported for every test, but does not change the decision.

## Known limitations, stated in advance

- Intervals cover question sampling and (for cascades) the choice of split, but not
  run-to-run variation of the models.
- Expensive and frontier models run once (k = 1); their run-to-run variation is not measured.
- SF does not record which OpenRouter provider served each call.
- N depends on remaining credit; the minimum of 2,000 questions is fixed.

## Amendments before data

- **2026-12-22** (before any MMLU-Pro answer): secondary family cut from 7 to 5 tests
  (haiku vote ×3 and trio → sol moved to exploratory: they largely repeat haiku vote ×5 and
  trio → argon); Bonferroni level changed accordingly (0.05 / 5, 99% intervals); the
  held-out cascade test now also resamples report-half questions, so its interval covers
  question sampling, not only the choice of split. Reason: more power per test and a
  rigorous primary test. No MMLU-Pro data existed when this was decided.

## Deviations

None yet. Each deviation is added here with date, what changed, why, and where the
pre-registered result is reported.
