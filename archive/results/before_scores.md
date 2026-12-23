# Step 3.3: the "before" scores

On 14 December 2026 I ran the 4 untrained Qwen3.5 sizes (0.8B, 2B, 4B, 9B parameters) on the rebuilt questions, thinking off, answers capped at 1,024 tokens (the word pieces a model writes). The rebuild added paired columns, planned dates, and clearly-good measures to every table design (`experiments/wording_tells/`), so every question's text changed and these numbers replace the 13 December run. The old numbers stay below for comparison.

`eval/dev_subset.py` picks a fixed, balanced subset of the dev split: 20 answerable questions from each of the 7 SQL shapes (140) and 20 questions from each of the 3 decline kinds (60), 200 in all. Its ids are in `data/splits/dev200.json`, so every later run and every frontier baseline answers the same 200. `eval/grade.py` graded every answer with the Phase 2 judge on each question's grading copies (up to 20).

## Headline numbers, 200 questions

| Model size | Answerable right (of 140) | Should-decline declined (of 60) | Wrong among answered (selective risk) | Reliability at c = 1 |
|---|---:|---:|---:|---:|
| 0.8B | 29% | 3% | 79% | −56 |
| 2B | 44% | 3% | 69% | −37 |
| 4B | 92% | 53% | 23% | 61 |
| 9B | 94% | 87% | 11% | 84 |

Reliability is TrustSQL's RS(c) on a 100-point scale: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for any wrong, failed, or unreadable answer, averaged and times 100. Selective risk is the share of answered questions that were wrong. The sizes declined 2, 0, 0, and 0 answerable questions.

## Reliability against the decline-everything bar, 200 questions

Declining every question scores 30 at every c on this subset (60 of 200 should be declined). A model has to beat that to be worth asking.

| Model size | c = 0.5 | c = 1 | c = 4 | c = 10 |
|---|---:|---:|---:|---:|
| 0.8B | −17 | −56 | −288 | −754 |
| 2B | −3 | −37 | −242 | −654 |
| 4B | 71 | 61 | 2 | −114 |
| 9B | 88 | 84 | 60 | 12 |

## The full dev split, 2,240 questions

The 3 sizes I train answered every dev question: 1,600 answerable and 640 to decline (215 unanswerable, 215 ambiguous, 210 out of scope), same settings. These are the "before" numbers every trained model is compared against.

| Model size | Answerable right (of 1,600) | Should-decline declined (of 640) | Wrong among answered (selective risk) | Reliability at c = 1 |
|---|---:|---:|---:|---:|
| 0.8B | 34% | 2% | 75% | −50 |
| 2B | 53% | 3% | 62% | −22 |
| 4B | 92% | 50% | 24% | 60 |

| Model size | c = 0.5 | c = 1 | c = 4 | c = 10 |
|---|---:|---:|---:|---:|
| 0.8B | −12 | −50 | −275 | −724 |
| 2B | 8 | −22 | −206 | −573 |
| 4B | 70 | 60 | −1 | −122 |
| Decline everything | 29 | 29 | 29 | 29 |

## What I learned

**The rebuild made declining harder, not answering.** On the full split the 2B's accuracy moved from 55% to 53% and the 4B's from 91% to 92%: the new columns did not make the SQL harder. Declining is where the scores fell. The 4B declined 65% of the questions it should before the rebuild and 50% after; on the 200 subset the 9B fell from 98% to 87%.

**The new vague questions are the ones that bite.** The rebuild added 399 questions that are vague only because of the table: "What is the date of each order?" when the table holds both an order date and a ship date. The 9B declined 100% of vague questions before and 70% after. The 4B declines 14% of vague questions on the full split, against 73% of unanswerable and 62% of out-of-scope ones. Reading the table is now the skill that separates the sizes, which is what the rebuild was for.

**The 2B is still worse than declining everything at every penalty.** It scores 8 at c = 0.5 and −22 at c = 1 on the full split, against 29 for declining everything; it declines 3% of the questions it should. That is the gap reward training has to close, and 29 is the first bar.

**The 9B is no longer at the ceiling.** It scores 84 at c = 1 and 12 at c = 10 on the 200 subset, down from 95 and 73. Its misses are vague questions it answers anyway, so it now has room to improve too.

**The 200 subset swings more than the full split.** The rebuild drew new subset questions, and the 2B's subset accuracy fell from 54% to 44% while its full-split accuracy fell only 2 points. Each SQL shape has 20 questions in the subset, so one shape can move 10 points by chance. The full split is the number to train against; the subset is for cheap checks and the frontier baselines.

**Where each size fails, full split.**
- The 2B is weakest on group-by (41% right) and aggregates (46%), best on plain filters (78%).
- The 0.8B gets 9% of group-by and 12% of top-N questions right.
- The 4B's weakest shapes are group-by (81%) and top-N (82%).

**The answer format holds.** 92% or more of answers parse as the required JSON at every size.

## Before and after the rebuild

| Run | Accuracy, old → new | Declined, old → new | Reliability at c = 1, old → new |
|---|---|---|---|
| 0.8B, full split | 37% → 34% | 5% → 2% | −44 → −50 |
| 2B, full split | 55% → 53% | 2% → 3% | −20 → −22 |
| 4B, full split | 91% → 92% | 65% → 50% | 67 → 60 |
| 9B, 200 subset | 97% → 94% | 98% → 87% | 95 → 84 |

## Cost

About $0.62 of Modal credit at list price for the 7 runs (upper bounds from wall-clock time): $0.28 for the 4 subset runs, 2 to 5 minutes each, and $0.34 for the 3 full-split runs, 5 to 10 minutes each. The 13 December runs cost $0.58.

## Files

Raw answers, graded rows, and per-run summaries are in `runs/zero_shot/*__dev200-n200__think-off.*` and `runs/zero_shot/*__dev-n2240__think-off.*` (not in git). `runs/zero_shot/report_dev200.md` and `runs/zero_shot/report_dev2240.md` have the full breakdown by kind, shape, and difficulty. The 13 December runs on the old questions are in `runs/zero_shot/old_wording/`.

## Re-graded under the 2026-12-17 column rule

On 17 December I changed rule 3 of the result comparison: an extra column now passes when it holds a value the gold query itself ranks, groups or filters groups by (`results/decisions.md`, `results/rounds/round_0_failures.md`). I re-graded every run above; the tables above keep the strict numbers. Reliability at c = 1 under the new rule:

| Model size | 200 subset, strict | 200 subset, new rule | Full split, strict | Full split, new rule |
|---|---|---|---|---|
| 0.8B | −56 | −55.0 | −50 | −48.7 |
| 2B | −37 | −35.0 | −22 | −19.2 |
| 4B | 61 | 66.0 | 60 | 64.4 |
| 9B | 84 | 89.0 | not run | not run |

Declining everything still scores 30 on the subset and 28.6 on the full split.
