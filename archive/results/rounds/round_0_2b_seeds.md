# Round 0 on the 2B: 3 seeds

I reran the 2B's round 0 at c = 1 twice more (plan step 7A.4), with everything the same as the first run except the seed, the random choices of question order and sampled answers (`train/configs/round0_2b_c1_s1.yaml` and `_s2.yaml`, seeds 1 and 2; the first run is seed 0). Each trained for 300 steps in about 132 minutes on one A100, about $2.65 per machine with setup and scoring. Both were scored on the same 2,240 dev questions as every other run.

The 2B's round 0 is stable: the 3 seeds land within 1.8 points of each other at c = 1. That makes the noise floor for the rounds' stop rule small, and round 1's 55.9 sits above every seed.

## Scores on the 2,240 dev questions

| Penalty c | Seed 0 | Seed 1 | Seed 2 | Round 1 (seed 0) |
|---:|---:|---:|---:|---:|
| 0.5 | 60.9 | 61.1 | 59.7 | 63.8 |
| 1 | 51.8 | 51.6 | 50.0 | 55.9 |
| 4 | −2.7 | −5.4 | −8.4 | 8.6 |

At c = 1 the mean is 51.1 and the spread from lowest to highest is 1.8 points. Paired against seed 0 on the same questions, seed 1 differs by −0.2 (95% interval −2.6 to +2.3) and seed 2 by −1.8 (−4.3 to +0.7). The spread grows with the penalty, to 5.7 points at c = 4, because a harsher penalty amplifies the differences in wrong answers.

| Measure | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Answerable questions answered right | 68.2% | 70.3% | 68.2% |
| Answerable questions declined | 16.6% | 14.5% | 15.6% |
| Questions to decline, declined | 74.4% | 71.4% | 72.3% |

All 3 seeds learn the same habit of declining about 15% to 17% of answerable questions, so that habit belongs to the recipe, not to one lucky or unlucky run. Plan step 7A.13 tests a penalty for it.

The seeds agree on the outcome of 86% of questions (seed 1 against seed 0). The 200-question subset is far noisier than the full dev split: the same 3 models score 49.5, 52.5 and 44.5 there, an 8-point spread, against 1.8 on the 2,240. Comparisons with the frontier models on that subset need this caveat.

## What it means for round 1

Round 1 (one run, from seed 0) scores 55.9 at c = 1: 4.1 points above seed 0, 4.3 above seed 1 and 5.9 above seed 2. The gap is 2 to 3 times the round-0 seed spread. That does not yet settle the rounds claim, for 2 reasons the plan already covers: round 1 is one run, and it had 300 more training steps than round 0. Plan steps 7A.5 and 7A.6 (round-1 seeds 1 and 2, and the compute-matched control at 3 seeds) start from these 3 checkpoints.
