# Does Composition Pay? Week 6: first iteration of the method

*composita, OpenMined Ensembles & Routing grant. Draft, 2026-12-16; leaderboard run added 2026-12-21.*

## Summary

On SeqQA (600 multiple-choice questions on DNA sequence tasks) we ran seven models and
evaluated, offline, whether composing them beats the best single models at the same cost.
The answer for this benchmark is **yes, for some compositions**:

- **haiku answering 5 times and voting** reaches 0.882 at $0.0081 per question. It beats
  every single model, including sol (0.877 at $0.053), at about 1/6 of sol's cost. Gain over
  the single-model frontier: +4.4 points, 95% CI [+2.7, +6.0]. A fresh 600-question run on
  the SF leaderboard scored lower, 0.863 at $0.0101 (+2.2 [+0.2, +4.2]), so +4.4 is optimistic;
  see [Leaderboard run](#leaderboard-run-haiku-vote-5).
- **haiku → opus cascade** (haiku answers 5 times; opus is asked only when haiku's top answer
  is "Insufficient information" or its samples tie): 0.899 at $0.011 per question on held-out
  questions, +5.5 points over the frontier [+3.5, +7.2]. Opus sees about 5% of the questions.
- **Cheap trio with escalation** (flash, luna and haiku vote; ask argon or sol when they
  disagree) and the **frontier vote** (sol, argon, opus) also pay, by +2.2 to +2.7 points.
- **Votes of luna or flash, the plain trio vote, and the flash → argon and luna → terra
  cascades do not clearly pay.**

All five compositions that pay do so at both price tables we tested (Dec 13 prices and the
older Nov 15 prices). These are results on one benchmark; see Limitations.

![Cost-accuracy plot, Dec 13 prices](../results/method_v1_frontier.png)

*Single models (grey) and their cost-accuracy frontier; compositions (blue) and held-out
cascades (orange diamonds). Filled: 95% CI of the gain is above the frontier. Nov 15 prices:
[`results/method_v1_nov15prices_frontier.png`](../results/method_v1_nov15prices_frontier.png).
All tables: [`results/method_v1_tables.md`](../results/method_v1_tables.md).*

## Setup

**Benchmark.** `inspect-lab_bench_seqqa` on ScreamingFace (SF), 600 cases, pinned revision
`48e1368633436c5a`. Every question has one "Insufficient information to answer the question"
option, which is never the correct answer.

**Models.** Three cascade pairs (cheap → expensive) chosen for price gaps of about 3×, 10× and
30×+, plus a frontier ensemble. All through OpenRouter; versions checked before and after every
run (canonical slug), and no results combine two versions.

| role | model | version | samples |
|---|---|---|---|
| cheap | flash | google/gemini-3.8-flash-20260902 | 5 |
| expensive | argon | google/gemini-4-argon-20261013 | 1 |
| cheap | luna | openai/gpt-5.6-luna-20260709 | 5 |
| expensive | terra | openai/gpt-5.6-terra-20260709 | 1 |
| cheap | haiku | anthropic/claude-haiku-5.5-20261007 | 5 |
| expensive | opus | anthropic/claude-opus-5.5-20260921 | 1 |
| frontier | sol | openai/gpt-5.6-sol-20260709 | 1 |

Settings: reasoning effort medium, max 16,000 tokens, temperature 1.0, seeds 0–4 for the
cheap models' 5 samples. Exceptions: argon rejects every reasoning-effort value, so it runs at
Google's default effort; OpenAI and Anthropic models omit temperature (fixed at 1.0 by their
reasoning modes) and Anthropic omits seed. Benchmark's default prompt; SF cache off for every
measured run, so every sample is a real call.

**Runs.** Cases 1–50 in a pilot (Nov 22), cases 51–600 in 35 chunks (Dec 10–11), all 7 models,
same configs and versions. 11,400 answers in total; $137.39 billed. Per-case table:
`results/seqqa_cases.csv`; export hashes: `results/exports_sha256_2026-12-11.txt`.

**Cost.** Tokens × one price table, so every method is priced the same way. Primary: OpenRouter
prices of Dec 13. Sensitivity: Nov 15 prices. Between the two, argon went from $2/$10 to
$4/$20 per million input/output tokens and sol from $4.4/$22 to $5.5/$33 (same versions);
other models are unchanged.

**Accuracy.** Correct answers / 600. A refusal, a failed call or the "Insufficient
information" option counts as not correct; this matches SF's leaderboard score. Accuracy
excluding refusals is reported next to it (it only changes opus, 0.573 → 0.862).

## Methods

All methods are computed offline from the 11,400 recorded answers; no new model calls.

- **Self-consistency vote:** plurality of k samples of one cheap model (k = 3, 5; averaged over
  every subset of k of the 5 samples).
- **Cheap trio vote:** plurality of flash, luna and haiku (one sample each, averaged over all
  125 seed combinations), ties to flash. **trio → X:** ask model X whenever the trio is not
  unanimous.
- **Frontier vote:** sol, argon and opus, ties to sol.
- **Cascade:** k cheap samples; answer if the top letter has at least t votes and is not tied,
  otherwise ask the expensive model.
  - *v1 rule:* pick the cheapest t whose accuracy matches the expensive model.
  - *v2 rule (cost-aware):* also escalate when the top letter is the "Insufficient
    information" option (visible in the question, so a deployed system can use it); pick
    (k, t) to maximise gain over the single-model frontier, which prices in cost.
  - Both rules are fit on one half of the questions and scored on the other half, over 1,000
    fixed 50/50 splits (`configs/splits_seqqa.json`).

Votes count the "Insufficient information" option as a (wrong) vote, as SF's Fusion vote does;
only failed calls abstain.

**Does it pay?** The single-model frontier is the upper hull of the seven single models in
(cost, accuracy); mixing two models gives any point on the line between them. A method's gain
is its accuracy minus the frontier's accuracy at the same cost. It **pays** when the 95% CI of
the gain (1,000 bootstraps over questions) is above zero.

## Results

**Single models** (Dec 13 prices):

| model | accuracy | excl. refusals | $/question |
|---|---|---|---|
| sol | 0.877 | 0.877 | 0.0530 |
| argon | 0.870 | 0.870 | 0.0284 |
| haiku (mean of 5) | 0.828 | 0.830 | 0.0016 |
| flash (mean of 5) | 0.827 | 0.827 | 0.0134 |
| terra | 0.825 | 0.825 | 0.0217 |
| luna (mean of 5) | 0.796 | 0.796 | 0.0027 |
| opus | 0.573 | 0.862 | 0.0301 |

Frontier: haiku → argon → sol.

**Compositions that pay** (gain in points over the frontier, 95% CI):

| method | accuracy | $/q (Dec 13) | gain, Dec 13 | gain, Nov 15 |
|---|---|---|---|---|
| haiku vote ×3 | 0.868 | 0.0049 | +3.5 [+2.5, +4.5] | +3.0 [+1.8, +4.1] |
| haiku vote ×5 | 0.882 | 0.0081 | +4.4 [+2.7, +6.0] | +3.2 [+1.1, +5.4] |
| trio → argon | 0.897 | 0.0312 | +2.6 [+1.5, +3.6] | +2.4 [+1.2, +3.4] |
| trio → sol | 0.898 | 0.0503 | +2.2 [+0.2, +2.9] | +2.1 [+0.2, +2.8] |
| sol + argon + opus vote | 0.903 | 0.1115 | +2.7 [+0.8, +3.7] | +2.7 [+0.8, +3.7] |

Do not pay: luna and flash votes (−1 to −3 points), the plain trio vote (0.869, +1.6
[−0.2, +3.2] at Dec 13 prices, −0.2 at Nov 15), trio → terra.

**Cascades, v2 rule, held-out** (Dec 13 prices):

| pair | accuracy | vs expensive model | gain over frontier | cost vs expensive | escalated |
|---|---|---|---|---|---|
| haiku → opus | 0.899 | +32.6 | +5.5 [+3.5, +7.2] | 0.38× | 5% |
| flash → argon | 0.887 | +1.7 | +1.8 [−0.7, +3.8] | 1.49× | 14% |
| luna → terra | 0.841 | +1.6 | −1.0 [−3.7, +1.4] | 0.72× | 13% |

At Nov 15 prices haiku → opus still pays (+3.6 [+0.9, +5.6]); the other two do not.

- haiku → opus is the haiku 5-vote plus opus on the ~5% of questions where haiku is unsure;
  that adds +1.7 points over the vote alone.
- luna → terra is better and cheaper than terra (+1.6 points at 0.72× its cost) but stays
  below the frontier, because haiku and argon are better buys.
- The "Insufficient information" signal is what makes v2 work: under the v1 rule no cascade
  beat its expensive model by more than +0.8 points (apart from haiku → opus, where the
  comparison with opus is dominated by refusals).

**The trio and the leaderboard.** Our Week 2 leaderboard entry, the cheap trio vote as an SF
Fusion, scored 0.8633. Rebuilding SF's vote from that run's member outputs reproduces 0.8633
(same answer on 600/600). The offline trio vote averages 0.869 over 125 seed combinations
(range 0.850–0.893); the leaderboard run is one draw from that spread.

## Leaderboard run: haiku vote ×5

We submitted haiku vote ×5 to the SF leaderboard as an SF Fusion: five optional haiku calls,
majority vote, quorum 1, the same answer extraction and tie-break as the Week 2 entry. It is a
new paid run ($6.05; cache off, capture on), not a replay of the study samples.

| | accuracy | $/question | gain, Dec 13 prices | gain, Nov 15 prices |
|---|---|---|---|---|
| offline (study samples) | 0.882 | 0.0081 | +4.4 [+2.7, +6.0] | +3.2 [+1.1, +5.4] |
| leaderboard run | 0.863 (518/600) | 0.0101 | +2.2 [+0.2, +4.2] | +0.7 [−1.8, +3.2] |

Score id `30eac197-a0a9-4348-9125-e5155b18061a`, verified by ScreamingFace; rank 5 of 6 on
the board on 2026-12-21. It ties the Week 2 trio on score (by coincidence) at 40% less cost.

- **Lower than offline.** The offline 0.882 is one vote over one set of 5 samples; the
  leaderboard run is a second, independent set. The gap is 11 questions. Resampling the study
  samples puts the run-to-run SD of a 5-vote at roughly 0.7 points, so the gap is about 1.8 SD
  of the difference: an unlucky draw is plausible, but we treat +4.4 as optimistic.
- **More expensive than offline.** The run used 11.3M output tokens (10.3M reasoning), about
  25% more per question than the study samples, at the same model version. Its cost is
  priced from the run's own tokens at each price table.
- **Price-sensitive.** At Dec 13 prices the run beats the frontier; at Nov 15 prices, when the
  other models were cheaper, the gain's CI includes 0. A single leaderboard run is weaker
  evidence than the offline analysis, and it says the haiku vote's advantage is modest.
- **7 questions failed** with `quorum_not_met` (all 5 calls failed; SF does not report why per call);
  they count as not correct.
- **Recovered report.** The run finished on the engine, but SDK 0.1.12 crashed decoding it
  because it does not declare the engine's `quorum_not_met` failure code (SDK 0.1.22 does).
  We decoded the locally saved result with that code added (`baseline.py`); scores are SF's.
  The model version was checked before and after the run, with no change. Pinned cache
  `a833cdf8-fd2f-4026-a937-62683e764de7`; export hashes in
  `results/exports_sha256_2026-12-20.txt`.

## Opus refusals

Opus refused 201 of 600 questions: the provider returned an empty answer with
`finish_reason: content_filter`. **200 of the 201 are primer/PCR-design questions**, 62% of
the 320 such questions; opus refused 0–1% of every other question type. No other model
refused more than about 2 per sample.

| question type | cases | opus refused | opus accuracy | best other model |
|---|---|---|---|---|
| primer/PCR design | 320 | 200 (62%) | 0.375 | argon 0.969 |
| restriction/cloning | 80 | 0 | 0.975 | sol 0.950 |
| translation/ORF | 160 | 1 | 0.669 | flash, sol 0.744 |
| GC/length | 40 | 0 | 0.975 | argon 0.850 |

(Question types from rough keyword rules on the question text.)

On the 399 questions it answered, opus is the most accurate model (0.862, vs sol 0.847 and
argon 0.830). The haiku → opus cascade never sends opus a question it refuses: haiku is
unsure only on question types opus answers. Of the ~29 questions it escalates, opus answers
16 correctly. So the cascade's gain does not come from, or suffer from, opus's refusals.
Opus alone, though, cannot be used on this benchmark without a fallback.

## Corrections during this iteration

- **"Insufficient information" as abstention (fixed Dec 14).** The first analysis treated a
  pick of the "Insufficient information" option as no answer, which removed wrong votes and
  inflated every vote. Found when the offline trio (0.884) did not match the leaderboard
  (0.863). After the fix the two agree. Cascade v1 gains reported before the fix (luna → terra
  +2.6, flash → argon +3.3) are retracted.
- **Prices changed mid-study.** argon and sol prices rose between the pilot and the full runs
  (same model versions). Billed costs therefore mix two price levels; analysis uses one price
  table at a time.

## Limitations

- **One benchmark.** SeqQA rewards careful sequence work; a large share is primer design,
  where every model except opus is above 0.93. Results may not carry over (MMLU-Pro next).
- **Post-hoc choices.** The v2 cascade rule, including the "Insufficient information" signal,
  was designed after seeing these results, and many methods were compared. The held-out splits
  protect the threshold choice, not the design of the rule. v2 should be confirmed on a
  benchmark it was not designed on.
- **One sample of each expensive model.** The expensive and frontier models ran once (k = 1);
  their run-to-run variation is not measured. Bootstrap CIs cover question sampling only.
- **Frontier of seven models.** "Pays" means beating these seven models, not every model
  available.
- **Provider not recorded.** SF does not record or pin which OpenRouter provider served a call,
  and drops the provider's response id. Versions are verified by canonical slug only.
- **argon at provider-default effort.** argon rejects the reasoning-effort setting, so it runs
  at Google's default, unlike the others.
- **Prices move.** Gains depend on prices; we report two price tables, and all five paying
  compositions pay at both.

## Next steps

- Pre-register cascade v2 (rule and thresholds fixed now) and test it on MMLU-Pro (Weeks 9–10).
- Latency of each composition (Week 8): votes and cascades add wall-clock time.
- Try haiku as the cheap model with other expensive models (haiku → argon, haiku → sol),
  flagged as exploratory.
- A haiku → opus entry on the leaderboard only makes sense once SF's Gate can skip the
  fallback; today the fallback runs on every question, so the entry would show no savings.

## Reproduce (free, offline)

```bash
.venv/bin/python analysis/load.py --out results/seqqa_cases.csv     # from local exports
.venv/bin/python analysis/method.py                                 # Dec 13 prices
.venv/bin/python analysis/method.py --prices configs/prices_2026-11-15.json --out results/method_v1_nov15prices
.venv/bin/python analysis/trio_check.py                             # leaderboard trio check
.venv/bin/python analysis/leaderboard_check.py                       # leaderboard haiku vote x5
.venv/bin/python analysis/plot.py                                   # needs matplotlib
.venv/bin/python analysis/tables.py
```
