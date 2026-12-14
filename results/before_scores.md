# Step 3.3: the "before" scores

Note (2026-12-13): these runs used the questions from before the template changes in `experiments/wording_tells/`. The rebuild added columns to every table design, so both the questions and the 200-question subset changed; these scores need a rerun before they serve as the training baseline.

On 13 December 2026 I ran the 4 untrained Qwen3.5 sizes (0.8B, 2B, 4B, 9B parameters) on a fixed, balanced subset of the dev split, thinking off, answers capped at 1,024 tokens (the word pieces a model writes). `eval/dev_subset.py` picks the subset: 20 answerable questions from each of the 7 SQL shapes (140) and 20 questions from each of the 3 decline kinds (60), 200 in all; their ids are in `data/splits/dev200.json`, so every later run and every frontier baseline answers the same 200. `eval/grade.py` graded every answer with the Phase 2 judge on each question's grading copies (up to 20).

## Headline numbers

| Model size | Answerable right (of 140) | Should-decline declined (of 60) | Wrong among answered (selective risk) | Reliability at c = 1 |
|---|---:|---:|---:|---:|
| 0.8B | 41% | 5% | 71% | −39 |
| 2B | 54% | 5% | 62% | −22 |
| 4B | 89% | 67% | 22% | 65 |
| 9B | 97% | 98% | 4% | 95 |

Reliability is TrustSQL's RS(c) on a 100-point scale: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for any wrong, failed, or unreadable answer, averaged and times 100. No size declined a single answerable question.

## Reliability against the decline-everything bar

Declining every question scores 30 at every c on this subset (60 of 200 should be declined). A model has to beat that to be worth asking.

| Model size | c = 0.5 | c = 1 | c = 4 | c = 10 |
|---|---:|---:|---:|---:|
| 0.8B | −4 | −39 | −248 | −665 |
| 2B | 9 | −22 | −205 | −571 |
| 4B | 74 | 65 | 13 | −93 |
| 9B | 96 | 95 | 88 | 73 |

## What I learned

**The 50-question test drive holds up.** On 4 times as many questions, accuracy moved by at most 6 points per size (2B: 56% to 54%; 4B: 94% to 89%), and the 2B and 0.8B still decline almost nothing.

**The untrained 2B is worse than declining everything at every penalty.** It scores 9 at c = 0.5 and −22 at c = 1, against 30 for declining everything. That is the gap reward training has to close; the first bar the trained 2B must clear is 30, before any frontier model.

**The 9B is near the ceiling, the 4B is not.** The 9B scores 95 at c = 1 and still 73 at c = 10. The 4B loses most of its score as c rises (65 at c = 1, −93 at c = 10), because 22% of its answers are wrong. So the 4B still has room to improve under high penalties; the 9B mostly does not.

**Where each size fails.**
- The 2B is weakest on group-by questions (30% right) and aggregates (40%). It is best on plain filters (80%).
- The 0.8B gets only 5% of group-by questions right.
- The 4B declines 95% of unanswerable and 85% of out-of-scope questions, but only 20% of ambiguous ones. Vague wording is the decline type it misses.
- These failure types are where the hill-climbing rounds should aim first.

**The answer format holds.** 90% or more of answers parse as the required JSON at every size.

## Cost

About $0.25 of Modal credit at list price for the 4 runs (upper bounds from wall-clock time: 0.8B $0.05, 2B $0.05, 4B $0.06, 9B $0.10 on an L40S). Each run took about 3 minutes.

## Files

Raw answers, graded rows, and per-run summaries are in `runs/zero_shot/*__dev200-n200__think-off.*` (not in git); `runs/zero_shot/report_dev200.md` has the full breakdown by kind, shape, and difficulty.

## Part 2: the full dev split, 2,240 questions

On 13 December 2026 I ran the 3 sizes I train on every dev question: 1,600 answerable and 640 to decline (215 unanswerable, 215 ambiguous, 210 out of scope), same settings as part 1. These are the "before" numbers every trained model is compared against.

| Model size | Answerable right (of 1,600) | Should-decline declined (of 640) | Wrong among answered (selective risk) | Reliability at c = 1 |
|---|---:|---:|---:|---:|
| 0.8B | 37% | 5% | 73% | −44 |
| 2B | 55% | 2% | 61% | −20 |
| 4B | 91% | 65% | 20% | 67 |

| Model size | c = 0.5 | c = 1 | c = 4 | c = 10 |
|---|---:|---:|---:|---:|
| 0.8B | −8 | −44 | −260 | −693 |
| 2B | 10 | −20 | −201 | −562 |
| 4B | 75 | 67 | 18 | −81 |
| Decline everything | 29 | 29 | 29 | 29 |

The full split agrees with the 200-question subset: accuracy and decline rates move by 4 points or less, and reliability by 5 or less. The one shift worth noting is the 2B's declines, which fall from 5% to 2%: on 640 questions to decline, the 2B declined 12. Per kind, the 2B declined 0 unanswerable, 0 ambiguous, and 5% of out-of-scope questions; the 4B declined 82%, 29%, and 83%, so vague wording stays its blind spot. The 2B's weakest SQL shapes are aggregates (40% right) and group-by (42%); the 0.8B's are group-by (9%) and top-N (12%).

Part 2 cost about $0.33 of Modal credit at list price (0.8B $0.08, 2B $0.09, 4B $0.16), each run 5 to 10 minutes.
