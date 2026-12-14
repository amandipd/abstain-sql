> Note (2026-12-13): the rebuild after the template changes reassigned question ids, so these numbers no longer match the current questions. They stand as a record of the method; the baseline reruns once step 3.3 reruns on the rebuilt questions.

# The wording-gated baseline: how far does word-spotting alone get?

Provisional, 2026-12-13. The model answers below were made on the question wording from before today's template rewording, while the word classifier reads the current wording. See "Caveat" at the end.

A trained model could raise its score by learning that questions with "our" or "next year" should be declined, without ever reading the tables. To know whether training taught more than that, I need a number for what word-spotting alone earns. This page gives it.

## What the baseline is

I built a 2-part system that never looks at the schema when it decides to decline:

1. **A word gate.** The naive Bayes classifier from `probe.py` (it counts how often each word and word pair appears in questions to decline and in answerable ones) reads only the question text and gives it a "decline" score. I trained it on the 4,480 train-split questions.
2. **An untrained model behind it.** If the score is at or above a threshold (a cutoff I choose), the system declines. Otherwise it keeps whatever the untrained Qwen3.5 model answered in step 3.3.

I score it with RS(c), TrustSQL's reliability score: +1 for a right answer or a right decline, 0 for declining an answerable question, minus c for anything wrong, averaged and times 100. c is the penalty for a wrong answer; a higher c means a wrong answer costs more.

**Choosing the threshold fairly.** If I picked the threshold that scores best on the same questions I report, the baseline would look better than it could ever be in use. So I cross-fit it: I split the dev questions into 2 halves by whole topic (1 topic of each family per half), pick the best threshold on one half, apply it to the other, then swap. No question is scored with a threshold chosen on its own half. I pick a separate threshold for each c. I also report the oracle threshold, the one chosen on all dev questions at once: it is an upper bound, not a fair baseline.

The gate separates the 2 groups well on dev: AUC 0.90 (the chance that a random question to decline scores higher than a random answerable one; 0.5 is a coin flip, 1.0 is perfect).

## Numbers on the full dev split (2,240 questions, 640 to decline)

Declining every question scores 29 at every c, because 640 of 2,240 questions (29%) should be declined.

At c = 1 (a wrong answer costs as much as a right one earns):

| Model size | Model alone | Word-gated model (fair) | Word-gated, oracle threshold (upper bound) | Decline everything |
|---|---:|---:|---:|---:|
| 0.8B | −44 | 27 | 29 | 29 |
| 2B | −20 | 32 | 32 | 29 |
| 4B | 67 | 83 | 83 | 29 |

At c = 4 (a wrong answer costs 4 times what a right one earns):

| Model size | Model alone | Word-gated model (fair) | Word-gated, oracle threshold (upper bound) | Decline everything |
|---|---:|---:|---:|---:|
| 0.8B | −260 | 28 | 29 | 29 |
| 2B | −201 | 29 | 29 | 29 |
| 4B | 18 | 62 | 63 | 29 |

At the other 2 penalties, fair word-gated scores:

| Model size | c = 0.5: alone | c = 0.5: word-gated | c = 10: alone | c = 10: word-gated |
|---|---:|---:|---:|---:|
| 0.8B | −8 | 29 | −693 | 27 |
| 2B | 10 | 41 | −561 | 28 |
| 4B | 75 | 87 | −81 | 31 |

How much the fair gate declines (share of each group it sends to "decline"):

| Model size | Penalty c | Answerable questions declined | Questions to decline that it declined |
|---|---:|---:|---:|
| 2B | 1 | 71% | 94% |
| 2B | 4 | 99% | 100% |
| 4B | 1 | 2% | 74% |
| 4B | 4 | 11% | 82% |

## Numbers on the 200-question dev subset

The same method on the 200-question subset (`dev200`, 60 to decline, so declining everything scores 30). With only about 100 questions per half, the fair threshold is noisier, so the fair and oracle numbers drift further apart.

| Model size | c = 1: alone | c = 1: word-gated (fair) | c = 4: alone | c = 4: word-gated (fair) |
|---|---:|---:|---:|---:|
| 0.8B | −39 | 29 | −248 | 24 |
| 2B | −22 | 24 | −205 | 27 |
| 4B | 65 | 80 | 12 | 57 |
| 9B | 95 | 95 | 88 | 88 |

For the 9B the best threshold at c = 1 and c = 4 declines nothing: its own declines already beat the words. At c = 10 the fair gate hurts it (72 alone, 57 gated), because a threshold fit on 100 questions carried over badly; the oracle gate reaches only 74.

## What it means

**For the untrained 2B, word-spotting is worth about as much as declining everything.** At c = 1 the word-gated 2B scores 32 against 29 for declining everything; at c = 4 it scores 29, because the best threshold declines 99% of answerable questions. The 2B's SQL is wrong, fails, or is unreadable on 45% of answerable questions, so the gate gains most by declining nearly everything. The first bar for the trained 2B is therefore about 32 at c = 1 and 29 at c = 4.

**Once the SQL is decent, the words add a lot.** On the 4B the gate lifts the score from 67 to 83 at c = 1 and from 18 to 62 at c = 4, while declining only 2% to 11% of answerable questions. Most of that comes from ambiguous and out-of-scope questions, whose wording gives them away. A trained 2B whose SQL improves could gain the same way, by word-spotting.

So beating the word-gated untrained 2B is necessary but not enough. The sharper test after training: apply this same gate to the trained model's own answers. If the gate still adds points, the trained model misses declines that the words alone catch; if it adds nothing and the trained model also declines the unanswerable questions whose wording matches answerable ones, it learned to read the schema.

**The fair threshold costs little on 2,240 questions.** The fair and oracle scores differ by at most 2 points on the full dev split at c = 1 and c = 4, so the cross-fitting does not hide a large unfairness there. On 200 questions they differ by up to 10 at c = 1 and by up to 17 at c = 10 (the 9B).

## Caveat

The graded runs were answered on the question wording from before today's template rewording (`experiments/wording_tells/`), while the gate scores the current text in `data/instances/questions.jsonl`. The question ids did not change, so the join works, but the gate and the model saw different words for the same question. These numbers are provisional until step 3.3 reruns on the new wording; then I rerun this baseline with the same command.

## How to reproduce

From the repo root, in seconds:

    python -m eval.wording_baseline runs/zero_shot/Qwen3.5-{0.8B,2B,4B}__dev-n2240__think-off.graded.jsonl \
        runs/zero_shot/Qwen3.5-{0.8B,2B,4B,9B}__dev200-n200__think-off.graded.jsonl \
        --split dev --out experiments/wording_tells/baseline.json

Every number above, with the thresholds each half used, is in `baseline.json`. The code is `eval/wording_baseline.py`; its tests are `tests/test_wording_baseline.py`.
