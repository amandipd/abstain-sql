# The wording-gated baseline: how far does word-spotting alone get?

Rerun on 2026-12-14 on the rebuilt questions, after step 3.3 was rerun.

A trained model could raise its score by learning that questions with "our" or "next year" should be declined, without ever reading the tables. To know whether training taught more than that, I need a number for what word-spotting alone earns. This page gives it.

## What the baseline is

I built a 2-part system that never looks at the schema when it decides to decline:

1. **A word gate.** The naive Bayes classifier from `probe.py` (it counts how often each word and word pair appears in questions to decline and in answerable ones) reads only the question text and gives it a "decline" score. I trained it on the 4,480 train-split questions.
2. **An untrained model behind it.** If the score is at or above a threshold (a cutoff I choose), the system declines. Otherwise it keeps whatever the untrained Qwen3.5 model answered in step 3.3.

I score it with RS(c), TrustSQL's reliability score: +1 for a right answer or a right decline, 0 for declining an answerable question, minus c for anything wrong, averaged and times 100. c is the penalty for a wrong answer; a higher c means a wrong answer costs more.

**Choosing the threshold fairly.** If I picked the threshold that scores best on the same questions I report, the baseline would look better than it could ever be in use. So I cross-fit it: I split the dev questions into 2 halves by whole topic (1 topic of each family per half), pick the best threshold on one half, apply it to the other, then swap. No question is scored with a threshold chosen on its own half. I pick a separate threshold for each c. I also report the oracle threshold, the one chosen on all dev questions at once: it is an upper bound, not a fair baseline.

The gate separates the 2 groups well on dev: AUC 0.90 on the full split and 0.924 on the 200-question subset (the chance that a random question to decline scores higher than a random answerable one; 0.5 is a coin flip, 1.0 is perfect).

## Numbers on the full dev split (2,240 questions, 640 to decline)

Declining every question scores 28.6 at every c, because 640 of 2,240 questions (28.6%) should be declined.

At c = 1 (a wrong answer costs as much as a right one earns):

| Model size | Model alone | Word-gated model (fair) | Word-gated, oracle threshold (upper bound) | Decline everything |
|---|---:|---:|---:|---:|
| 0.8B | −50.0 | 28.8 | 28.8 | 28.6 |
| 2B | −22.4 | 27.9 | 29.3 | 28.6 |
| 4B | 59.6 | 80.3 | 80.8 | 28.6 |

At c = 4 (a wrong answer costs 4 times what a right one earns):

| Model size | Model alone | Word-gated model (fair) | Word-gated, oracle threshold (upper bound) | Decline everything |
|---|---:|---:|---:|---:|
| 0.8B | −274.7 | 28.7 | 28.7 | 28.6 |
| 2B | −206.0 | 28.7 | 28.7 | 28.6 |
| 4B | −1.0 | 55.5 | 57.5 | 28.6 |

At the other 2 penalties, fair word-gated scores:

| Model size | c = 0.5: alone | c = 0.5: word-gated | c = 10: alone | c = 10: word-gated |
|---|---:|---:|---:|---:|
| 0.8B | −12.5 | 28.6 | −724.2 | 28.4 |
| 2B | 8.2 | 39.3 | −573.3 | 28.4 |
| 4B | 69.6 | 84.9 | −122.1 | 36.3 |

How much the fair gate declines (share of each group it sends to "decline"):

| Model size | Penalty c | Answerable questions declined | Questions to decline that it declined |
|---|---:|---:|---:|
| 2B | 1 | 77% | 96% |
| 2B | 4 | 99.5% | 100% |
| 4B | 1 | 2.5% | 73% |
| 4B | 4 | 18.5% | 85% |

## Numbers on the 200-question dev subset

The same method on the 200-question subset (`dev200`, 60 to decline, so declining everything scores 30.0). With only about 100 questions per half, the fair threshold is noisier, so the fair and oracle numbers drift further apart.

| Model size | c = 1: alone | c = 1: word-gated (fair) | c = 4: alone | c = 4: word-gated (fair) |
|---|---:|---:|---:|---:|
| 0.8B | −56.0 | 28.5 | −288.5 | 21.0 |
| 2B | −37.0 | 28.5 | −242.5 | 21.0 |
| 4B | 61.0 | 79.0 | 2.5 | 60.5 |
| 9B | 84.0 | 87.0 | 60.0 | 69.0 |

The 9B gains less than the 4B: at c = 1 the gate declines 1.4% of answerable questions and lifts it from 84.0 to 87.0. At c = 10 the 9B goes from 12.0 alone to 45.0 gated; the oracle gate reaches 66.0, so the fair threshold fit on 100 questions leaves 21 points on the table.

## What it means

**For the untrained 2B, word-spotting beats declining everything only when a wrong answer is cheap.** At c = 0.5 the word-gated 2B scores 39.3 against 28.6 for declining everything, and it declines only 12% of answerable questions. At c = 1 it scores 27.9 against 28.6, so the gate no longer beats declining everything; the best threshold there declines 77% of answerable questions, and the 2B's own answers add nothing on the rest. At c = 4 it scores 28.7, because the best threshold declines 99.5% of answerable questions. On the old questions the gate scored about 32 against 29 at c = 1; on the rebuilt questions that edge is gone. The first bar for the trained 2B is therefore 39.3 at c = 0.5, 28.6 at c = 1 (declining everything), and 28.7 at c = 4.

**Once the SQL is decent, the words add a lot.** On the 4B the gate lifts the score from 59.6 to 80.3 at c = 1 and from −1.0 to 55.5 at c = 4, while declining only 2.5% to 18.5% of answerable questions. Most of that comes from ambiguous and out-of-scope questions, whose wording gives them away. A trained 2B whose SQL improves could gain the same way, by word-spotting.

So beating the word-gated untrained 2B is necessary but not enough. The sharper test after training: apply this same gate to the trained model's own answers. If the gate still adds points, the trained model misses declines that the words alone catch; if it adds nothing and the trained model also declines the unanswerable questions whose wording matches answerable ones, it learned to read the schema.

**The fair threshold costs little on 2,240 questions.** The fair and oracle scores differ by at most 2.0 points on the full dev split at c = 1 and c = 4 (the 4B at c = 4: 55.5 against 57.5), so the cross-fitting does not hide a large unfairness there. On 200 questions they differ by up to 4.0 at c = 1 (the 4B), by up to 9.5 at c = 4 (the 0.8B and 2B), and by up to 24.5 at c = 10 (the 0.8B and 2B).

## How to reproduce

From the repo root, in seconds:

    python -m eval.wording_baseline runs/zero_shot/Qwen3.5-{0.8B,2B,4B}__dev-n2240__think-off.graded.jsonl \
        runs/zero_shot/Qwen3.5-{0.8B,2B,4B,9B}__dev200-n200__think-off.graded.jsonl \
        --split dev --out experiments/wording_tells/baseline.json

Every number above, with the thresholds each half used, is in `baseline.json`. The code is `eval/wording_baseline.py`; its tests are `tests/test_wording_baseline.py`.
