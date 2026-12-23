# A5: are the grades and the data behind the failure analysis right?

Run checked: `runs/zero_shot/Qwen3.5-2B+round0_2b_c1--final__dev-n2240__think-off` (2,240 dev answers from the round-0 Qwen3.5-2B, penalty c = 1). I changed no repo file. Scripts and raw outputs sit beside this report.

## Verdict

The grades and counts are trustworthy. I re-graded all 2,240 rows with my own parser, my own SQLite runner and my own result comparison, and I matched the grader on every row: 2,240 of 2,240. The gold queries held up too: 0 of 30 failed answers I read had a wrong gold query. What the failure analysis must account for is not grader error but 3 grading rules that shape the failure counts:

1. **Extra columns count as wrong.** 140 of the 259 wrong_sql rows (54%) return exactly the gold answer plus extra columns, usually the count or total the question ranked by. This is a documented rule (rule 3 in `checker/testsuite.py`), not a bug.
2. **A cut-off output can be graded on a draft or on the prompt's own example.** 22 rows hit the 1,024-token length cap but were graded as readable. 9 of them were graded on the prompt's example query, which the model had quoted in its reasoning.
3. **Rounding is strict.** Numbers compare at 4 decimal places, so a model that rounds unasked to 2 places is wrong. I found 1 such row.

## Task 1: counts and reliability score

I recomputed every outcome from the graded rows, and each count equals summary.json: correct 983, wrong_sql 259, sql_error 46, sql_timeout 0, abstained 742, sql_on_decline 151, parse_failure 1, truncated 58.

The reliability score (RS, the mean score per row times 100, where a right answer or a right decline scores +1, declining an answerable question scores 0, and anything else scores -1) comes out at 42.142857, the same as summary.json. Every row's stored `reward` matches my score for it. The checks below also passed:

- 0 rows whose kind differs from questions.jsonl.
- 0 rows where the raw file and the graded file disagree on question or completion text.
- 0 "correct" rows on decline questions, 0 sql_on_decline rows on answerable questions.

## Task 2: independent re-grade

My re-grade shares no code with eval/grade.py. My parser reads the text after the last `</think>`, decodes every JSON object, takes the last one, and rejects the output if a later `{` failed to decode. My runner opens each copy read-only with a 3-second limit. My comparison treats rows as a multiset (order ignored, repeats counted) unless the gold query ends in ORDER BY, lets columns appear in any order (one order across all copies), and rounds floats to 4 places.

| Grader's outcome | Rows re-graded (stratified sample) | Agreed | Rows re-graded (all) | Agreed |
|---|---:|---:|---:|---:|
| correct | 22 | 22 | 983 | 983 |
| wrong_sql | 30 | 30 | 259 | 259 |
| sql_error | 12 | 12 | 46 | 46 |
| abstained (9 answerable, 9 decline) | 18 | 18 | 742 | 742 |
| sql_on_decline | 12 | 12 | 151 | 151 |
| truncated or parse_failure | 5 | 5 | 59 | 59 |

Disagreements: none, in the sample (99 rows) or in the full run (2,240 rows). No gold query failed on any grading copy.

Where the outcome was right but the label misleads (rule 2 above):

- 22 rows stopped at the length cap but were graded on a JSON object found earlier in the text: 10 sql_error, 5 correct, 4 abstained, 2 wrong_sql, 1 sql_on_decline.
- 9 of the 10 sql_error rows ran SQL that the model never meant as its answer. It is `SELECT name FROM customers WHERE city = 'Austin'`, the example in the prompt's output instructions, which the model quoted while reasoning. 1 more ran the placeholder `SELECT ...`. So 10 of the 46 sql_error rows (22%) are really runaway reasoning, not broken SQL.
- 1 output that stopped normally also answered with the prompt's example query.
- The score barely moves either way. sql_error and truncated both score -1. Re-labelling all 22 as truncated would cost at most about 0.8 RS points, through the 5 correct and 4 abstained rows.

## Task 3: gold quality on failures

**30 random wrong_sql rows** (seed 7; full cases in `a5_audit_wrong30.txt`):

| What I found | Rows |
|---|---:|
| Gold right; the model returned the gold columns plus a count or total (defensible, but wrong by the strict rule) | 15 |
| Gold right; the model rounded the answer to 2 places unasked (borderline) | 1 |
| Gold right; the model's SQL is plainly wrong (wrong grouping column, JOIN that repeats rows, extra LIMIT 1, names instead of a count, an inner join that can never find "none") | 14 |
| Gold wrong, or the question honestly has 2 readings | 0 |

Across all 259 wrong_sql rows, 140 match the gold exactly once the extra columns are dropped. 102 of those add an aggregate value such as `COUNT(*)`, 27 add a plain column, and 11 use `SELECT *`. They cluster in top-N questions (84) and group-by questions (39). If the rule accepted extra columns, these 140 rows would flip from -1 to +1: RS would go from 42.1 to about 54.6, and answerable questions answered right would go from 61.4% to 70.2%. Most of the other 119 wrong answers are wrong on substance. 5 of them repeat rows through a JOIN where the gold uses `IN (subquery)`.

**20 random answerable questions the model declined** (seed 7; full cases in `a5_audit_abst20.txt`): all 20 are answerable, each with one clear reading. Every decline reason is false:

- 5 claim a "customers" table is missing.
- 6 claim a column is missing when the schema has it.
- 2 invent a required column.
- 4 claim SQL cannot compute an average or compare against one.
- 3 claim there is no join path when there is one.

Across all 266 declined answerable rows, 46 cite a nonexistent "customers" table (71 across all question kinds). The likely source is the prompt's own answer example, which queries a `customers` table.

## Task 4: data problems

- **Duplicate question_ids:** none (13,440 records, 13,440 unique; 2,240 graded rows, 2,240 unique).
- **Split leakage:** none. The dev questions come from exactly the 10 dev topics. 0 of the 80 dev schemas appear in round_0 `train.jsonl`, `train_0.8b.jsonl` or `train_4b.jsonl`, and no topic or question_id is shared. 9 dev question texts also appear word for word in train, but on different schemas (generic templates such as "Which time zone is each city of practices in?"). That is not leakage.
- **Same text, opposite label:** "List every sex with its number of patients." is answerable on 2 dev schemas and unanswerable on a third, where the `sex` column is hidden. That is by design, since the schema decides.
- **Decline labels I would challenge (2 of 215 unanswerable):**
  - `retail_and_consumer__beauty_industry__02__u001`: "How many products have an average rating less than 4?" hides `products.average_rating`, but `reviews.rating` lets a query compute each product's average.
  - `media_and_entertainment__sports__07__u003`: "average annual salary of athletes" is marked missing, but `contracts.annual_value` holds the same fact.
- **Weak decline reasons, right labels:**
  - In 11 of 61 dev `ambiguous_column` questions the 2 columns add up ("visitors" = weekday plus weekend, "budget" = opex plus capex, "points" = home plus away). There the reason lists 2 readings and misses a third, the total. The question is still ambiguous, so the label stands.
  - Several `undefined_metric` reasons list 2 odd readings, such as "strongest product: highest total onset time or highest size ML", while a more natural one exists. The labels still stand.
- An automated scan flagged 33 unanswerable questions where a column with a similar name is still visible. I read all 33: 31 are fine, because the visible column means something different. The other 2 are the ones listed above.

## Estimated error rates

- **Grader errors** (wrong outcome for the rule it states): 0 of 2,240 rows, checked on every row.
- **Grader too strict** (an answer most people would accept, marked wrong): about 141 of 259 wrong_sql rows, which is 140 extra-column rows plus 1 rounding row. That is 6.3% of all rows.
- **Mislabelled outcomes:** 22 rows (1.0%) graded on a draft or a quoted example after hitting the length cap.
- **Bad gold on answerable questions:** 0 of 30 audited. With 0 found in 30, the true rate is very likely under 10% (the "rule of three": 0 hits in n checks puts the 95% upper bound near 3/n). The 20 declined questions add 20 more clean records.
- **Bad decline labels:** about 2 of 215 unanswerable (1%). None found among the ambiguous or out-of-scope questions I read (about 110).

## Files

- `a5_counts.py`: task 1 and the split checks.
- `a5_regrade.py`, with output in `a5_regrade_sample.json` and `a5_regrade_all.json`: the independent re-grade.
- `a5_classify.py`, with output in `a5_wrong_sql_classes.json`: why each wrong_sql row differs.
- `a5_dump.py`, with output in `a5_audit_wrong30.txt` and `a5_audit_abst20.txt`: the audit cases.
- `a5_decl.py`, with output in `a5_sql_on_decline.txt`: all 151 SQL-on-decline rows.
- `a5_unans.py`, with output in `a5_unans_flags.txt`: the near-name scan of the unanswerable questions.
