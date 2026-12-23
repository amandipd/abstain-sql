# Where the results stand (22 December 2026)

Every number below is on the 2,240 dev questions (held-out practice questions from topics no model trained on) at penalty c = 1, unless a line says otherwise. Of those questions, 1,600 have a right answer and 640 should be declined. Reliability is TrustSQL's RS(c), out of 100: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for a wrong answer. Declining every question scores 28.6; a model has to beat that to be worth asking.

**Read this first (added 22 December).** A word-spotter that never sees the database, put in front of the untrained model, scores 85.0 for the 4B and 94.9 for the 9B on these same questions. My best trained 4B scores 87.0, a tie, and no trained 9B comes close. The 2B's gain holds up: 57.4 against 28.3. So the 4B numbers below do not prove it learned to judge a database; the one clear skill is spotting a missing column. Details: [Is the method sound](../../reports/Is%20the%20method%20sound.md).

## The 5 findings

1. **Training teaches small models to decline, and that is nearly the whole gain.** The untrained 2B declined 18 of the 640 questions it should have declined (2.8%); after round 0 it declined about 73%. Its accuracy on answerable questions moved far less.
2. **Size matters more than rounds.** One round took the 4B from 64.4 to 84.3. Two rounds plus extra training took the 2B only to about 57.
3. **The 9B did not move.** Untrained 87.0, round 0 86.7, round 0 on harder questions 87.2. It already gets 98% of answerable questions right, and training had almost nothing to reward.
4. **Aiming at failures did not matter, on the 2B or the 4B.** On each, 300 more steps on the old questions score the same as a round on new questions aimed at its mistakes: 57.0 against 56.9 for the 2B (3 runs each), 87.0 against 86.7 for the 4B. The gains came from more training, which still pays on the 4B: +2.6 over its round 0.
5. **The gap to the frontier is one kind of vague question.** On a 200-question subset the trained 4B and 9B score 88 and the frontier models 94.5 to 100. 5 of the 4B's 12 misses there are questions where one plain word fits 2 columns; it declines 9 of the 61 such dev questions. It almost never declines one during training either, so GRPO has no declined answer to reward, and neither the 4B round nor the 9B repair moved it.

## Every model at c = 1

| Model | Reliability (out of 100) | What changed |
|---|---:|---|
| Decline everything | 28.6 | the bar to clear |
| 2B, untrained | −19.2 | worse than silence |
| 2B, round 0 (3 seeds) | 51.8, 51.6, 50.0 | learned to decline |
| 2B, round 1 (3 seeds) | 55.9, 57.5, 57.4 | about +6 |
| 2B, 300 more steps on old questions (3 seeds) | 57.4, 55.4, 58.3 | the same +6 |
| 2B, round 0 with a needless-decline penalty | 49.4 | below every plain seed |
| 4B, untrained | 64.4 | |
| 4B, round 0 (3 seeds) | 84.3, 84.7, 85.2 | +20 |
| 4B, round 1 on vague questions | 86.7 | about +2.5 |
| 4B, 300 more steps on old questions | 87.0 | the same +2.6 |
| 9B, untrained | 87.0 | |
| 9B, round 0 | 86.7 | no change |
| 9B, round 0 on harder questions | 87.2 | no change |

Rerunning a training run with a new seed (a different random start) moved the 2B by at most 1.8 points and the 4B by at most 0.9. So the 20-point 4B gain and the 6-point 2B gain are real; the 9B's 0.5-point moves are not.

## What each model does with the questions

| Model | Answerable, right | Answerable, needlessly declined | Should-decline, declined |
|---|---:|---:|---:|
| 2B, round 0 (mean of 3 seeds) | 68.9% | 15.6% | 72.7% |
| 2B, round 1 (mean of 3 seeds) | 71.6% | 15.1% | 76.6% |
| 2B, more training (mean of 3 seeds) | 73.7% | 12.2% | 75.3% |
| 4B, round 0 | 96.9% | 0.2% | 80.2% |
| 9B, round 0 | 98.1% | 0.1% | 81.4% |

The 2B declines about 1 in 7 answerable questions because it is unsure of them. That is the reward working as designed: at c = 1, declining scores better than answering whenever the model's chance of being right is below 50%. The 4B and 9B are right on almost every answerable question, so they almost never decline one.

## When wrong answers cost more

At c = 4 (one wrong answer cancels 4 right ones) the picture is harsher. The 2B after round 0 scores −2.7 to −8.4, below zero; after round 1 or extra training, 5 to 10. The 4B scores 61.0 and the 9B 66.9. Only the 4B and 9B are worth using where a wrong answer is expensive.

## Why the 9B and the harder questions did nothing

GRPO (group relative policy optimization) samples 8 answers to each question and pushes the model toward the ones that scored above the group's average. If all 8 score the same, there is nothing to push toward. On 75% of the 9B's first training questions all 8 tries scored the same. Retraining it on questions it got right only sometimes fixed that, and the score still did not move: it almost never declines a vague question whose wording fits 2 columns, so there is no right decline for training to reward.

The 2B's round 1 had a related problem. Its mean training reward stayed near 0 for all 300 steps, while the extra-training control climbed from about 0.12 to 0.16. Harder questions kept the model busy but gave it nothing it could learn faster than from the old ones.

## What failed

- **The needless-decline penalty.** Charging the 2B 1 point for declining an answerable question cut needless declines from about 16% to 9.5%. It also cut right declines from about 72% to 67%, and the score fell to 49.4. It stays out of the recipe.
- **Gate G6.** The plan wanted a trained model to beat at least 1 frontier model on the 200-question subset. None does: 88 against Gemini 4 Carbon's 94.5.
- **Rounds 2 and 3.** The plan ran them only if round 1 beat extra training. It did not, so they do not run.

## What is left in the plan

- **Step 10:** methods with no reward training, as a baseline. One declines when 8 sampled answers disagree; the other fine-tunes on the right answers only.
- **Step 12:** the trained models on TrustSQL's real databases, to check the synthetic questions carry over.
- **Step 14:** the final test against the frontier models on the 600-question held-out test split.
- **Step 15:** certify each final model's error rate, then write it up.
- **On hold:** a supervised warm-up that shows the 4B how to decline questions whose plain word fits 2 columns, about $8, decided once the step-10 baselines are in.

I cut the rest on 22 December; the costs and reasons are in [remaining_plan.md](remaining_plan.md).

## Sources

[Round 1 controls](rounds/round_1_2b_controls.md), [4B round 1](rounds/round_1_4b_results.md), [round 1](rounds/round_1_results.md), [2B round 0](rounds/round_0_2b_c1_results.md), [2B seeds](rounds/round_0_2b_seeds.md), [4B and 9B](rounds/round_0_4b_9b_results.md), [4B seeds](rounds/round_0_4b_seeds.md), [9B repair](rounds/round_0_9b_repair_results.md), [round-0 failures](rounds/round_0_failures.md), [scoreboard data](scoreboard/scores.csv).
