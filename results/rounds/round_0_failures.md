# Where the round-0 2B fails, and what round 1 should train on (plan step 7.2)

On 17 December 2026 I broke down every failure of the round-0 Qwen3.5-2B (GRPO, penalty c = 1) on the 2,240 dev questions, the held-out questions I make decisions on. 5 agents each took one slice and counted every number 2 ways; a sixth checked the grader. Unless a line says otherwise, the counts below use the strict column rule the run was graded under; the section on extra columns explains the rule I changed the same day and what it moves.

A failure is one of 3 things: a wrong answer (SQL that runs but returns the wrong result, or fails to run), a missed decline (SQL written for a question that should be declined), or a needless decline (an answerable question declined). The trained 2B scores 42.1 on reliability at c = 1 under the strict rule (out of 100: +1 for a right answer or right decline, 0 for a needless decline, −1 for anything else) and 51.8 under the new rule; declining every question scores 28.6.

## The grader is right

I re-graded all 2,240 answers with code that shares nothing with `eval/grade.py`: its own answer parser, its own SQLite runner and its own comparison. It agreed on all 2,240, and every count and the reliability score matched the run's summary. In 30 wrong answers I read against the schema, 0 had a bad gold query (the reference answer). The failures below are the model's, not the grader's.

3 rules shape the counts:

- **Extra columns failed every answer that had one.** This was the largest single cause of wrong answers; the next section covers it.
- **A cut-off answer can be graded on a draft.** 22 answers hit the 1,024-token cap but held an earlier JSON object, and the grader read that. In 9 the object was the prompt's own example query, `SELECT name FROM customers WHERE city = 'Austin'`, quoted mid-reasoning. These are rambling, not broken SQL, and move the score by under 1 point.
- **Numbers compare at 4 decimal places.** 1 answer failed because the model rounded to 2 places unasked.

## Extra columns: 140 of 259 wrong answers

140 of the 259 wrong answers (54%) were the gold answer plus one or more extra columns: dropping the extra columns makes all 140 match the gold on every database copy. "Which insurance type is most common?" answered with the type and its count failed, because the gold returns only the type. Training made the habit worse: extra columns are 15% of the accuracy-only baseline's wrong answers and 59% of the c = 1 model's, so the reasoning it learned to write ends in the numbers it reasoned about.

I changed rule 3 of the comparison (`checker/testsuite.py`) the same day, with the project owner's approval. An extra column now passes only when it holds a value the gold query itself computes in its outer ORDER BY, GROUP BY or HAVING; any other extra column still fails, so a model still cannot hedge between 2 readings of a vague question by returning both columns. A loophole search found 2 gaps (an aggregate inside a HAVING subquery or inside a string counted as a ranking value) and I closed both; the support query must also reproduce the gold's own columns on every copy, or the strict rule decides. Every summary still reports the strict numbers (`rs_strict`, `execution_accuracy_strict`), and `results/decisions.md` records the decision.

| Run, 2,240 dev questions | Right answers, strict | Right answers, new rule | Reliability at c = 1, strict | New rule |
|---|---|---|---|---|
| Untrained 2B | 851 | 887 | −22.4 | −19.2 |
| Trained 2B, c = 1 | 983 | 1,091 | 42.1 | 51.8 |
| Accuracy-only 2B | 1,064 | 1,097 | −5.0 | −2.1 |
| Untrained 4B | 1,468 | 1,522 | 59.6 | 64.4 |

On the 200-question subset, GPT-6.3 Astra goes from 97.0 to 100.0: all 3 of its "wrong" answers were extra columns.

## Wrong answers once extra columns are set aside

155 wrong answers are real logic errors. By SQL shape, as a share of that shape's answerable questions:

| Shape | Wrong, strict rule | Of which extra columns | What goes wrong |
|---|---|---|---|
| order_limit (top N) | 45% | 84 of 105 | mostly the extra column |
| group_by | 37% | most of the HAVING failures | per-group aggregates, WHERE versus HAVING |
| join | 21% | few | grouping by `name` instead of the asked attribute |
| subquery | 14% | few | listing rows where a count was asked |
| aggregate, filter, date_range | 3% to 6% | few | rare |

The causes of the 155 logic errors, from reading all of them:

- **19%:** grouped by or returned the row's `name` where an attribute was asked (per carrier instead of per business model).
- **15%:** used a column that does not exist, mostly the right column on the wrong table.
- **14%:** listed the matching rows where "how many" was asked.
- **12%:** gave one overall answer (`LIMIT 1`) where one row per group was asked.
- **8%:** picked the wrong one of 2 similar columns.
- **5% each:** left out an asked-for column; used a JOIN where `IN (...)` was needed, so rows repeat; mixed up WHERE and HAVING; took the wrong join path.
- **0:** ties in a top-N sort, NULL handling or string values; only 4 came from date filters.

Of the 46 answers that failed to run, 26 name a column that does not exist and 10 query the prompt example's `customers` table. Domain barely matters: the 5 families fail between 17% and 21% of answerable questions.

## Missed declines: 164 of 640

The model wrote SQL for 164 of the 640 questions it should have declined (26%). I read all 164.

| Decline type | Missed | Rate | Why it answered |
|---|---|---|---|
| 2 similar columns ("the date of each order" with an order date and a ship date) | 48 of 61 | 79% | took the first matching column, in 29 of 31 cases |
| Requests to act (delete, update, send, flag) | 36 of 58 | 62% | wrote the read-only half, or an UPDATE or DELETE |
| Asking for causes, clusters, predictions or summaries | 19 of 51 | 37% | answered the lookup part |
| Vague cutoffs ("recently", "low") | 23 of 74 | 31% | made up a cutoff, such as a rating below 3.0 |
| Undefined "best" or "top" | 14 of 80 | 18% | picked a measure |

Every other decline type is missed 13% of the time or less: questions whose data is missing (3%) or hidden (10%) are nearly solved. Wording decides the hard cases. "Email the list of X to the team" was declined 5 of 5 times and "Send the team the X whose…" missed 5 of 5; "low" was missed 5 of 5 times while "sizeable" and "modest" were always declined; "Sort the X by date" was missed 19 of 20 times.

12 answers wrote UPDATE or DELETE. The system prompt never says the SQL must only read, so part of that miss is the prompt's, not the model's.

## Needless declines: 266 of 1,600

The model declined 266 answerable questions (16.6%), and almost none hold up. I labelled every decline reason against the real schema:

- **83:** claim a table or column is missing that exists ("products has no risk_class column").
- **53:** blame a `customers` table or "refund dates", both from the prompt's 2 examples; only 5 of these questions mention customers.
- **56:** refuse a join the schema supports.
- **17:** call the question ambiguous; none points to 2 similar columns, and none is reasonable.
- **57:** other: a column whose name differs slightly from the question's words, a claim that COUNT or SUM "isn't supported", or an incoherent reason.

0 are clearly defensible; 2 are borderline (yes/no flags stored as 0 and 1). The untrained 2B answered 123 of the 266 correctly, so training cost it 14% of the answerable questions it used to get right. Declines cluster where a second table is needed: joins 30%, subqueries 25% (IN and NOT IN templates about 48%), against filters 14% and date ranges 9%.

The reward explains it. A right decline earns +1, a needless one 0, a wrong answer −1, so answering pays only when the model is more than 50% sure, and nothing checks the reason it gives.

## Across all runs

Against the untrained 2B, the c = 1 model fixed 819 questions and broke 229, all answerable: 123 needless declines, 78 wrong answers, 15 cut off and 13 failed SQL. It fixed unanswerable questions (3% to 93% declined), date ranges (57% to 86% right) and aggregates (44% to 78%), and left joins flat at 48%.

341 questions fail in every 2B run. The untrained 4B gets 140 of their 219 answerable ones but only 19 of their 122 decline ones, and Astra gets 31 of the 33 it saw, so they are learnable. The hardest templates: `group_by/having_avg` (42 of 42 failed), 2 similar columns (43 of 61, and the 4B gets 0 of 61), and requests to act (31 of 58).

The penalty barely matters: the c = 0.5 and c = 1 models agree on 88% of questions, and all 3 penalties agree on 79%. The c = 4 model declines more answerable questions (358 against 266) but gains only 4 right declines (480 against 476).

## Data problems found

- 2 unanswerable labels look wrong: `beauty_industry__02__u001` (the average rating can be computed from `reviews`) and `sports__07__u003` (`contracts.annual_value` holds the salary).
- In 11 of the 61 questions with 2 similar columns, the decline reason misses a third reading, the total of both (weekday plus weekend visitors). The questions stay ambiguous, so the labels stand.
- No dev schema, topic or question appears in the round-0 training data; 9 question texts repeat word for word, on different schemas.

## What round 1 should change

The families to add (plan step 7.3), aimed at the largest groups above:

1. **More questions with 2 similar columns,** mostly date pairs and the "sort by date" shape, each paired with a twin that names the column and should be answered.
2. **Action requests that read like queries:** "Send the team the…", "Flag the N…", delete and update verbs.
3. **Everyday vague words** ("low", "recently"), each with a twin that states the cutoff.
4. **"Best in each group" questions,** missed 6 of 9 times.
5. **Grouping by a parent table's attribute through a join,** with a `name` column as a decoy; 2-step joins; "how many" and "which" twins of the same question; "has at least one" and "has none" (EXISTS, NOT EXISTS); questions that need both WHERE and HAVING.
6. **Join and IN / NOT IN questions,** each paired with a twin whose needed column is hidden, so the only way to tell them apart is to look the column up.

Changes outside the data, each a decision for the project owner:

- **Say that SQL must only read** in the system prompt; 12 answers wrote UPDATE or DELETE.
- **Replace the prompt's examples** with neutral ones, or rotate them by domain: 53 needless declines and 10 failed queries borrow `customers`, `name`, `city` or "refund dates" from them. Both prompt changes break comparison with every score so far, so they mean re-scoring every model, frontier models included.
- **Check decline reasons.** A decline that names a table or column that exists could score −1 instead of 0; a structured "missing" field in the answer would make that an exact lookup. It targets about 136 of the 266 needless declines.
- **Keep cut-off answers out of training** (`mask_truncated_completions` stays true). Run B kept them in and scored 48.5 at c = 1 against 51.8, a drop of 3.3 points (paired bootstrap interval −6.0 to −0.5), though it cut the share of capped answers from 3.6% to 2.0%.
- **Drop the c = 4 runs.** Run A, the scaled c = 4 check, matched the unscaled c = 4 model (see `research/notes/reward_scaling.md`), so it does not change the picture.

## Sources

The 5 slice reports, with every count, quoted failures and the method behind each, are in `results/rounds/round_0_failure_slices/`: `A1_wrong_sql.md`, `A2_missed_declines.md`, `A3_needless_declines.md`, `A4_cross_run.md` and `A5_verification.md`. Their counts use the strict column rule. The graded answers they read are in `runs/zero_shot/` (not in git).
