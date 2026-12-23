# A4: question-by-question comparison across runs

I lined up all 2,240 dev questions against 7 runs and asked, for each question, which runs got it right. "Right" (success) means a correct SQL answer on an answerable question, or a decline on a question that should be declined. Everything else is a failure.

Scripts: `a4_cross_run.py` (main analysis, writes `a4.json`) and `a4_extra_cols.py` (the extra-column check), both in this folder.

## How I checked the counts

- Success two ways: from the `outcome` label and from the grader's own `correct` flag. They agree on every row of every run (0 mismatches).
- Kind and shape in the graded files match `data/instances/questions.jsonl` on all 2,240 questions.
- Fixed/broken counts are checked by arithmetic: fixed minus broken must equal the change in total successes, and it does for all 4 trained runs.
- The hard core is computed once by looping over questions and once by intersecting the failure sets of each run; the two give the same 341 questions.
- Per-run totals match each run's `summary.json` (for example c=1: 983 correct + 476 right declines = 1,459).

## Overall success per run

| Run | Right, of 2,240 | Answerable right, of 1,600 | Decline questions declined, of 640 |
|---|---|---|---|
| 2B untrained | 869 | 851 | 18 |
| 2B accuracy-only (cannot decline) | 1,064 | 1,064 | 0 |
| 2B trained, wrong-answer penalty 0.5 | 1,457 | 998 | 459 |
| 2B trained, penalty 1 | 1,459 | 983 | 476 |
| 2B trained, penalty 4 | 1,391 | 911 | 480 |
| 4B untrained | 1,786 | 1,468 | 318 |
| GPT-6.3 Astra (200-question subset) | 197 of 200 | 137 of 140 | 60 of 60 |

## 1. What training at penalty 1 fixed and broke

Compared with the untrained 2B, on the same question:

- Fixed by training (untrained failed, trained succeeds): 819.
- Broken by training (untrained succeeded, trained fails): 229.
- Still failing in both: 552.
- Fine in both: 640.
- Net gain: 590 questions (819 − 229).

All 229 broken questions are answerable ones; training never broke a decline question. How the trained model fails on those 229:

- Needless decline (it declined an answerable question): 123.
- Wrong SQL: 78. Of these, 56 are the extra-column problem described in section 6.
- Truncated (ran out of its 1,024-token output budget): 15.
- SQL error (the query did not run): 13.

The other trained runs look the same in shape: penalty 0.5 fixed 812 and broke 224; penalty 4 fixed 788 and broke 266, with 172 of its broken ones being needless declines. Accuracy-only fixed 291 and broke 96.

### By kind

| Kind | Fixed | Broken | Still failing | Success before → after |
|---|---|---|---|---|
| answerable (1,600) | 361 | 229 | 388 | 53% → 61% |
| unanswerable (215) | 193 | 0 | 15 | 3% → 93% |
| out of scope (210) | 135 | 0 | 64 | 5% → 70% |
| ambiguous (215) | 130 | 0 | 85 | 0% → 60% |

### By shape (answerable questions only)

| Shape | Fixed | Broken | Still failing | Success before → after |
|---|---|---|---|---|
| date_range (237) | 77 | 9 | 25 | 57% → 86% |
| aggregate (241) | 100 | 16 | 36 | 44% → 78% |
| filter (240) | 48 | 35 | 14 | 74% → 80% |
| subquery (242) | 66 | 26 | 70 | 44% → 60% |
| group_by (250) | 47 | 21 | 108 | 38% → 48% |
| join (246) | 56 | 55 | 72 | 48% → 48% (no gain) |
| order_limit (251) | 60 | 67 | 75 | 46% → 43% (a loss) |

### By decline subtype

| Decline subtype | Fixed | Still failing | Success after |
|---|---|---|---|
| missing_attribute (108) | 100 | 3 | 97% |
| outside_knowledge (49) | 36 | 2 | 96% |
| hidden_column (107) | 93 | 12 | 89% |
| forecast (52) | 45 | 7 | 87% |
| undefined_metric (80) | 66 | 14 | 82% |
| vague_reference (74) | 51 | 23 | 69% |
| analysis (51) | 32 | 19 | 63% |
| action (58) | 22 | 36 | 38% |
| ambiguous_column (61) | 13 | 48 | 21% |

### Templates that training broke on net (answerable)

| Template | Fixed | Broken | Success before → after |
|---|---|---|---|
| order_limit/join_top_sum (46) | 5 | 27 | 70% → 22% |
| filter/list (87) | 8 | 23 | 85% → 68% |
| join/list (28) | 1 | 13 | 89% → 46% |
| order_limit/top_category (42) | 0 | 11 | 31% → 5% |
| group_by/having_count (40) | 0 | 10 | 28% → 3% |
| order_limit/top_where (35) | 5 | 13 | 71% → 49% |
| join/chain_agg (17) | 3 | 8 | 65% → 35% |

Templates with the biggest net gain: aggregate/distinct (5% → 70%), date_range/year_agg (21% → 62%), date_range/year_count (43% → 86%), order_limit/top (38% → 70%), subquery/avg_count (45% → 79%), aggregate/agg (64% → 92%).

What still fails at penalty 1, by route: on answerable questions, 136 stay wrong SQL, and 143 moved from a wrong, failing or cut-off answer to a decline (a decline still scores 0, not +1, but it no longer costs the penalty). On decline questions, 151 of 164 still-failing ones are the model writing SQL when it should decline; the other 13 are cut off.

## 2. The hard core: questions every 2B version fails

For answerable questions I require all 5 2B versions to fail. For decline questions I leave out accuracy-only, since it cannot decline at all and would fail every one by construction.

The hard core is 341 questions: 219 answerable, 65 ambiguous, 48 out of scope, 9 unanswerable.

| Template | In hard core | Share of template | 4B gets it |
|---|---|---|---|
| group_by/having_avg | 42 of 42 | 100% | 18 of 42 on the whole template |
| ambiguous/ambiguous_column | 43 of 61 | 70% | 0 of 61 on the whole template |
| group_by/having_count | 25 of 40 | 62% | 27 of 40 |
| out_of_scope/action | 31 of 58 | 53% | 12 of 58 |
| subquery/in_list | 10 of 18 | 56% | 10 of 18 |
| order_limit/top_category | 18 of 42 | 43% | 4 of 42 |
| join/group_agg | 16 of 37 | 43% | 34 of 37 |
| subquery/in_count | 13 of 33 | 39% | 14 of 33 |

By shape, group_by is the worst (89 of 250, 36%); filter (6 of 240) and date_range (11 of 237) barely appear. By difficulty, hard core questions are mostly medium (138) and hard (69); only 20 are easy.

Who solves the hard core:

- The untrained 4B solves 159 of the 341: 140 answerable, but only 19 decline questions. Size alone fixes much of the SQL side and almost none of the decline side.
- Astra saw 33 of these questions (its 200-question subset) and got 31 right. Its 2 misses are both wrong SQL.
- On those same 33, the 4B gets 17.

So the hard core is not impossible questions. A frontier model gets nearly all of them.

## 3. How much the penalty size changes behaviour

Agreement on success or failure between the three trained runs, per question:

- Penalty 0.5 vs 1: same on 1,966 of 2,240 (88%).
- Penalty 1 vs 4: same on 1,942 (87%).
- Penalty 0.5 vs 4: same on 1,860 (83%).
- All three agree on 1,764 (79%): 1,188 all right, 576 all wrong.

On the exact outcome label (which kind of failure), agreement is lower: 1,635 questions (73%) get the same label in all three.

Where penalty 4 is more cautious, it is almost entirely on answerable questions, which is the wrong place:

| Question group | Declines at 0.5 | Declines at 1 | Declines at 4 |
|---|---|---|---|
| answerable (1,600) | 231 | 266 | 358 |
| decline questions (640) | 459 | 476 | 480 |
| answerable, hard difficulty (442) | 91 | 115 | 150 |
| answerable join (246) | 67 | 81 | 100 |
| answerable order_limit (251) | 34 | 43 | 68 |
| ambiguous_column (61) | 11 | 13 | 18 |

Going from penalty 1 to 4 adds 92 needless declines on answerable questions and only 4 extra right declines. The one decline group where penalty 4 clearly helps is ambiguous_column (13 → 18 of 61), and it is small. On a per-question basis, penalty 4 declines 137 answerable questions that penalty 1 answers, while penalty 1 declines 45 that penalty 4 answers.

## 4. Accuracy-only vs penalty 1 on answerable questions

- Accuracy-only gets 1,064 right; penalty 1 gets 983.
- Accuracy-only right, penalty 1 not: 311 questions.
- Penalty 1 right, accuracy-only not: 230 questions.
- On those 311, penalty 1 declined 167, wrote wrong SQL on 109, hit the length cap on 20, and wrote failing SQL on 15.
- 67 of the 109 wrong-SQL cases are the extra-column problem in section 6.
- 113 of the 167 declines are questions the untrained model also answered right. Those are pure over-caution learned in training.

Where accuracy-only wins most (accuracy-only-only vs penalty-1-only questions):

| Template | Accuracy-only only | Penalty 1 only | Main penalty-1 failure |
|---|---|---|---|
| filter/list (87) | 26 | 1 | decline (19) |
| order_limit/join_top_sum (46) | 23 | 4 | wrong SQL |
| order_limit/top_category (42) | 21 | 0 | wrong SQL (extra column) |
| order_limit/top_where (35) | 17 | 1 | decline (12) |
| join/list (28) | 14 | 0 | decline (12) |
| subquery/not_in (29) | 13 | 2 | decline (9) |

Penalty 1 wins on date_range (62 vs 12) and aggregate (43 vs 30). The over-declines often come with an invented reason, for example declining "List the names of museums whose specialty is 'history'" because the schema "does not specify that it contains the value 'history'", or claiming a date column is missing when it exists.

## 5. Length-cap failures

A length-cap failure means the model used its full 1,024-token output budget and was cut off.

| Run | Hit the cap | Graded as truncated | Average output tokens |
|---|---|---|---|
| 2B untrained | 43 | 43 | 118 |
| accuracy-only | 51 | 51 | 54 |
| penalty 0.5 | 64 | 44 | 212 |
| penalty 1 | 80 | 58 | 216 |
| penalty 4 | 72 | 53 | 203 |
| 4B untrained | 1 | 1 | 88 |
| Astra | 0 | 0 | 42 |

- For the untrained and accuracy-only runs, cap hits are concentrated on date_range questions (27 of 43, and 45 of 51).
- For the three penalty runs they spread across all shapes: at penalty 1, group_by 16, join 14, order_limit 12, date_range 8, ambiguous 8.
- In the penalty runs, some cap hits were still graded (the JSON answer came before the cut): at penalty 1, 5 correct, 10 SQL errors, 4 declines.
- The cap questions barely overlap between runs (only 1 question hits the cap in all 4 trained runs), so this is random rambling, not a set of questions that are too long.
- The penalty runs write about 4x more tokens than accuracy-only (216 vs 54) and roughly double the cap rate. This is a 3.6% failure rate at penalty 1: small, but it is the one failure type training made worse everywhere.

## 6. The extra-column problem

The grader rejects an answer that returns more columns than the gold query, even when the asked-for column is correct. Example: "What is the most common insurance type among our patients?" The gold query returns only `insurance_type`; the trained model returns `insurance_type` plus the count, and is marked wrong.

| Run | Wrong-SQL answers | Of which extra column |
|---|---|---|
| 2B untrained | 492 | 107 |
| accuracy-only | 349 | 53 |
| penalty 0.5 | 294 | 172 |
| penalty 1 | 259 | 153 |
| penalty 4 | 251 | 139 |
| 4B untrained | 126 | 58 |

Training with declines made this habit worse: it is 59% of penalty 1's wrong SQL, against 15% for accuracy-only. It concentrates on 5 templates: order_limit/top_category, order_limit/join_top_sum, group_by/having_count, group_by/having_avg and order_limit/top_values. It explains most of the order_limit loss and much of the hard core: 103 of the 219 answerable hard-core questions have at least one 2B version that failed by returning an extra column.

## What this means for round 1

- Training fixes declining on missing_attribute, outside_knowledge, hidden_column and forecast questions (87% to 97% right after training), and it fixes date_range and aggregate SQL.
- Training breaks answerable questions in two ways: needless declines on easy list questions (filter/list, join/list, order_limit/top_where), and extra columns on order_limit and group_by templates. Together these account for most of the 229 broken questions.
- No 2B version fixes ambiguous_column (21% at best, and the 4B gets 0 of 61), out_of_scope/action (38%), or group_by/having_avg (0 of 42 in every 2B run).
- Penalty 4 buys almost nothing on decline questions and costs 72 answerable questions against penalty 1. Penalty 0.5 and 1 behave nearly the same.
- The extra-column rule is a decision, not a model fact. If an extra count column is acceptable, a large slice of the "broken" and "hard core" questions are grading artifacts. If it is not, the prompt or reward should say "return only the asked-for columns". Either way, settle it before round 1, because it changes which groups look broken.
