# Round 1 on the 2B: seeds, the extra-training control, and a decline penalty

I ran 6 2B training runs side by side on 6 Thunder A100s on 21 December 2026 (plan steps 7A.5, 7A.6 and 7A.13). Each started from a round-0 checkpoint or the base model, trained 300 steps at c = 1, and was scored on the same 2,240 dev questions as every earlier run. The 6 machines cost $18.11 together.

The headline is a null result. Round 1's gain over round 0 came from 300 more training steps, not from the harder questions aimed at round 0's mistakes: 300 more steps on the old round-0 questions score the same. By the rule I wrote before any result, rounds 2 and 3 do not run.

## The runs

- **Round 1, seeds 2 and 3** (`round1_2b_c1_s1`, `_s2`): each round-0 seed trained 300 more steps on the round-1 questions, the same data the first round-1 run used. With the first run, round 1 now has 3 seeds.
- **The compute-matched control at 3 seeds** (`more0_2b_c1`, `_s1`, `_s2`): each round-0 seed trained 300 more steps on round-0 questions only. Total steps match round 1; only the questions differ.
- **The decline penalty** (`round0_2b_c1_dp1`): round 0 from the base model with a reward of −1, rather than 0, for declining an answerable question.

All 6 hit the runner's default 60-minute job limit at step 100 to 125, because I launched them without `--timeout-minutes`. Each resumed from its last checkpoint with `--resume auto`, which reloads the adapter and optimizer state and drops the metric rows past the checkpoint, so every run still has 300 continuous steps. The slip cost about $0.50.

## Round 1 against more training

RS(c) is TrustSQL's reliability score: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for a wrong answer, as a percentage of the 2,240 questions.

| Penalty c | Round 0, 3 seeds | Round 1, 3 seeds | More training, 3 seeds |
|---:|---|---|---|
| 0.5 | 60.9, 61.1, 59.7 | 63.8, 65.4, 65.8 | 66.1, 63.9, 66.8 |
| 1 | 51.8, 51.6, 50.0 | 55.9, 57.5, 57.4 | 57.4, 55.4, 58.3 |
| 4 | −2.7, −5.4, −8.4 | 8.6, 10.1, 6.9 | 5.0, 4.8, 7.2 |

At c = 1, round 1 averages 56.9 and the control 57.0. Paired on the same questions and pooled over the 3 seeds, round 1 minus the control is −0.1 points (95% interval −1.6 to +1.4): the range the gap falls in on 95% of re-sampled question sets straddles zero. Seed by seed, round 1 wins once and loses twice (−1.5, +2.1, −0.9). Both beat round 0 by about 6 points: the control by +5.9 (+3.8 to +8.1) and round 1 by +5.8 (+3.7 to +8.0).

The pre-registered rule in plan.md asks for round 1 to beat the control on all 3 paired seeds with the pooled interval above zero. It fails on both counts, so round 2 does not run and the "rounds" claim becomes a "more training" claim.

At c = 4 round 1 leads by 2.8 points (−0.9 to +6.6). The harder questions may teach the model to answer wrong a little less often, which a harsh penalty rewards most, but the interval includes zero and the rule is set at c = 1.

| Measure, mean of 3 seeds | Round 0 | Round 1 | More training |
|---|---:|---:|---:|
| Answerable questions answered right | 68.9% | 71.6% | 73.7% |
| Answerable questions declined | 15.6% | 15.1% | 12.2% |
| Questions to decline, declined | 72.7% | 76.6% | 75.3% |

More training on the old questions answers more answerable questions right and declines fewer of them; round 1 declines more of the questions it should. The two routes land on the same score by different mixes.

The training curves say why the new questions add little. Round 1's mean reward sits near 0 for all 300 steps (−0.01 to +0.04 over the first and last 50), while the control's climbs from about 0.12 to 0.16. The round-1 questions are hard enough that the 2B mostly fails them, and the share of groups where all 8 answers score the same stays at 8% to 12% in both, so neither run is starved of signal: round 1's signal simply does not transfer to dev.

## The decline penalty

| Measure | Round 0, 3 seeds | Decline penalty |
|---|---|---:|
| RS(1) | 51.8, 51.6, 50.0 | 49.4 |
| Answerable questions declined | 16.6%, 14.5%, 15.6% | 9.5% |
| Answerable questions answered right | 68.2%, 70.3%, 68.2% | 73.1% |
| Questions to decline, declined | 74.4%, 71.4%, 72.3% | 66.9% |
| RS(4) | −2.7, −5.4, −8.4 | −16.4 |

The penalty does what Abstain-R1 reported: needless declines fall from about 16% to 9.5%, below every round-0 seed, and about 4 more answerable questions in 100 come out right. It also costs what the reward math predicts. Charging for a decline makes the model answer when it should not: it declines 67% of the questions it should, against 71% to 74%, and RS(1) drops to 49.4, below the seed range. The plan's rule asks for RS(1) to stay inside that range, so the penalty does not count as working at c = 1; at c = 4 it is 13.7 points worse than seed 0 (−21.2 to −6.3).

## What changes

- Rounds 2 and 3 are off. The cheaper and equally good recipe is more steps on round-0 data; the next question is whether 600 or 900 steps keep climbing, which costs about $2.65 a run on the 2B.
- The random-templates control (step 7A.7) loses its purpose: it asked whether aiming at failures beats new questions in general, and new questions do not beat old ones.
- The decline penalty stays off the main recipe.

Raw numbers: `runs/logs/round1_vs_more0.txt` and `runs/logs/dp1_vs_round0.txt` (local, git-ignored); graded outputs in `runs/zero_shot/`.
