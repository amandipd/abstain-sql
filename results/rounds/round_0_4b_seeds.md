# Round 0 on the 4B: 3 seeds

I reran the 4B's round 0 at c = 1 twice more (plan step 7A.4), with everything the same as the first run except the seed, the random choices of question order and sampled answers (`train/configs/round0_4b_c1_s1.yaml` and `_s2.yaml`, seeds 1 and 2; the first run is seed 0). The first attempt at this pair was lost at step 238 of 300: the Thunder credit hit $0, Thunder deleted both machines, and no checkpoint had been copied back. The reruns copied the newest checkpoint to the laptop every 30 minutes. Each trained for 300 steps in about 279 minutes on one A100, about $5.30 per machine with setup and scoring. Both were scored on the same 2,240 dev questions as every other run.

The 4B's round 0 is even more stable than the 2B's: the 3 seeds land within 0.9 points of each other at c = 1, against 1.8 for the 2B. A single 4B run is a fair stand-in for the recipe.

## Scores on the 2,240 dev questions

| Penalty c | Seed 0 | Seed 1 | Seed 2 |
|---:|---:|---:|---:|
| 0.5 | 88.2 | 88.5 | 88.8 |
| 1 | 84.3 | 84.7 | 85.2 |
| 4 | 61.0 | 62.1 | 63.3 |

At c = 1 the mean is 84.7 and the spread from lowest to highest is 0.9 points. Paired against seed 0 on the same questions, seed 1 differs by +0.4 (95% interval −0.6 to +1.4) and seed 2 by +0.8 (−0.2 to +1.9). Both intervals cross 0, so neither rerun is distinguishable from the first. The spread grows with the penalty, to 2.3 points at c = 4, because a harsher penalty amplifies the differences in wrong answers.

| Measure | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Answerable questions answered right | 96.9% | 97.1% | 97.2% |
| Answerable questions declined | 0.2% | 0.2% | 0.4% |
| Questions to decline, declined | 80.2% | 80.3% | 80.5% |

The 3 seeds learn the same habits. None declines answerable questions, unlike the 2B, which declines about 15% of them on every seed. All 3 miss about 1 in 5 questions they should decline, and the misses fall in the same place: ambiguous questions, declined 141, 141 and 145 times out of 215, against about 176 of 210 out-of-scope and about 196 of 215 unanswerable.

The seeds agree on the outcome of 98% of questions (both reruns against seed 0), against 86% for the 2B. On the 200-question subset used for the frontier comparison all 3 score 88.0.

## What it means

The noise floor for the 4B is under 1 point on the full dev split. Any later 4B change that moves the score by more than about 1 point is larger than seed luck. The largest remaining miss is ambiguous questions, which every seed declines only about 2 times in 3.

## Spend

Machines E and F, about $10.65 together (`results/spend.md`). The lost first pair cost about $8.00 with nothing to show.
