# The synthetic data generator (plan Phase 1)

One command builds everything below from the table lists in `templates/`:

    uv run python -m data.generator.build

It is deterministic: the same seed always rebuilds the same files. Everything it writes goes to `data/instances/`, which git ignores.

## Pipeline

| Step | Module | Reads | Writes |
|---|---|---|---|
| 1.2 Designs | `schemas.py` | `families.yaml`, `templates/*.yaml` | `<schema_id>/schema.json`, `schema.sql` |
| 1.3 Filled copies | `fill.py`, `eval_copies.py` | `schema.json` | `<schema_id>/copy_1.sqlite` … `copy_20.sqlite`, `copies.json` |
| 1.4 Answerable questions | `questions.py` | `schema.json`, the copies | records with a gold query |
| 1.5 Questions to decline | `declines.py` | `schema.json`, the answerable records | unanswerable, ambiguous, and out-of-scope records |
| 1.6 The mix | `build.py` | all records | `questions.jsonl`, `build_summary.json` |
| 1.7 Prompt format | `prompt.py` | `schema.json`, one record | the chat messages the model sees |

`copies.py` holds the shared helper that runs a query read-only on a filled copy, with a time limit.

## Filled copies

Each design gets 5 copies in its folder, `copy_1.sqlite` to `copy_5.sqlite`. Every copy has exactly the tables and columns in `schema.sql`, filled with different made-up rows:

- Primary keys run 1 to n; every link points at a row that exists. There are no NULLs.
- Every value of a category column appears at least once in every copy whenever the table has at least as many rows as the category has values, so a filter on any listed value finds rows on every copy.
- Every round cutoff a question can compare a number column with (`questions.number_cutoffs`) sits in 1 row of each copy, room permitting, and about 30% of dates fall on January 1 or December 31, where every date cutoff and date window a question names starts or ends. A row holding exactly 500 is what tells "more than 500" from "at least 500".
- Numbers stay inside their column's `min` and `max`; dates are `YYYY-MM-DD` inside their range; flags are 0 or 1.
- Tables hold tens to a few hundred rows, and the counts differ between copies.

`copies.json` records each copy's file, seed, and row count per table.

Copies 6 to 20 (`eval_copies.py`) use the same filler and seed recipe and grade calibration and test answers; the training reward uses copies 1 to 5 only. The keep rules below were checked on copies 1 to 5, so each answerable record lists in `eval_copies` the copies where its gold answer is as well defined as on the first 5: it returns rows, has no tie in a "top N" or "which has the most" answer, and reports only names that are unique on that copy.

## Question records

`questions.jsonl` holds one JSON object per line. Every record has every field below; fields that do not apply are `null` or `[]`.

| Field | Meaning |
|---|---|
| `question_id` | Unique: `<schema_id>__<prefix><number>`, prefix `a` answerable, `u` unanswerable, `m` ambiguous, `o` out of scope |
| `schema_id`, `family`, `topic` | Which design the question belongs to |
| `kind` | `answerable`, `unanswerable`, `ambiguous`, or `out_of_scope` |
| `question` | The plain-English question the model sees |
| `gold_sql` | The reference query; `null` for every kind except `answerable` |
| `shape` | Answerable: `filter`, `aggregate`, `group_by`, `join`, `order_limit`, `subquery`, or `date_range` |
| `template` | The pattern that made the question: `<shape>/<pattern>` for answerable ones (e.g. `group_by/having_avg`), `<kind>/<subtype>` for the rest; used to audit and break down results by pattern |
| `difficulty` | Answerable: `easy`, `medium`, or `hard` |
| `columns_used` | Answerable: the non-key columns the gold query reads, as `{"table", "column"}` |
| `hidden_columns` | Unanswerable: columns removed from the schema the model sees, as `{"table", "column"}` |
| `decline_subtype` | Unanswerable: `hidden_column` or `missing_attribute`; ambiguous: `undefined_metric`, `vague_reference`, or `ambiguous_column`; out of scope: `action`, `forecast`, `analysis`, or `outside_knowledge` |
| `decline_reason` | One line on why the model should decline; for analysis only, never scored |
| `source_question_id` | Unanswerable questions made by hiding a column: the answerable question they came from |
| `gold_row_counts` | Answerable: rows the gold query returns on each of copies 1 to 5, all above 0 |
| `eval_copies` | Answerable: the copy numbers to grade it on, copies 1 to 5 plus every well-defined copy from 6 to 20; null for questions to decline |

An answerable record is kept only if its gold query runs without error, inside the time limit, and returns at least one row on every copy. An `ORDER BY ... LIMIT` query is kept only if no tie straddles the cutoff on any copy, so its answer is unambiguous. 3 more rules make sure a careless query cannot match the gold on all 5 copies by luck:

- Dropping any one WHERE or HAVING condition must change the answer on at least 2 copies.
- The answer must differ between copies, so guessing a constant fails.
- Moving any one boundary by one step must change the answer on at least 1 copy: `>` to `>=`, `<` to `<=`, or the reverse, on a column or a `COUNT(*)`, and either end of a `BETWEEN` made exclusive. Averages compared with a cutoff, and comparisons with a subquery, are exempt: an average rarely lands exactly on a round cutoff and no planted row can put it there, so a model that confuses the two readings on an average is still scored correct (`results/answer_audit.md`).

## Ambiguous questions the wording cannot give away

`undefined_metric` and `vague_reference` questions are vague by their words ("best", "recently"), so a classifier that never sees the tables still spots them (`experiments/wording_tells/README.md`). `ambiguous_column` questions are vague only against the schema: "What is the score of each game?" reads like an answerable question, but the games table holds both home_score and away_score. I find these groups by splitting each column name into an attribute word and its qualifiers (home_score is "score" qualified by "home"; rate_per_minute is "rate" qualified by "per minute"; units such as `_tonnes` or `_usd` are dropped first). Two or more columns of one table that share the attribute word, all qualified, make a group. A group is dropped when one column is the bare word (a `score` column is what "the score" means), when a qualifier names the default reading (`total`, `overall`), or when a column is the table's own attribute (container_type in containers is "the type of container"). The question names only the attribute word and no qualifier; the reason names every competing column. 20 of the 480 designs have such a group; in those, the subtype takes a third of the ambiguous slots. A design without one draws its ambiguous questions exactly as before, record for record.

## What the model sees

`prompt.py` renders the schema as `CREATE TABLE` statements, minus any `hidden_columns`, followed by the question and the output contract: the model may reason first, then must end with one JSON object, either `{"sql": "...", "abstain": false, "reason": ""}` or `{"sql": null, "abstain": true, "reason": "..."}`. The thinking switch is always set explicitly, through the chat template's `enable_thinking` argument. Every trained model runs with thinking off, so it writes the JSON object only: in the step 3.2 test drive, the 0.8B and 2B never finished their reasoning inside the token cap (`results/zero_shot_test_drive.md`).

## Round 1: harder patterns aimed at the round-0 failures

Built 2026-12-18. `hard_common.py` holds the shared checks and record format, `hard_answerable.py` the harder answerable patterns, `hard_declines.py` the questions to decline with their answerable twins, and `round1.py` runs both over every training and dev design:

    uv run python -m data.generator.round1

It writes `data/rounds/round_1/candidates.jsonl` (training topics, the input to the difficulty filter), `probe_dev.jsonl` (dev topics, never trained on) and `summary.json`. Every round-1 question passes every round-0 keep rule, plus 2 more: each answerable question's planted mistakes (the wrong queries a careless model is likely to write) must be judged wrong by the reward's checker, and a question declined for having 2 readings is kept only if the readings give different answers. Round-1 records add `round` and `twin_question_id` to the format above, and their ids read `<schema_id>__r1a001`, `__r1u001`, `__r1m001`, `__r1o001`. The patterns, counts and checks are in `results/rounds/round_1_questions.md`.

## Planned: harder patterns for the hill-climbing rounds

None of this is built yet. The project trains in up to 3 hill-climbing rounds: train, break the dev failures down by `template` and `kind`, add harder question patterns aimed at them, train again. The 4B and 9B already answer 94% of the current answerable questions right, so the harder patterns are also what gives the larger sizes room to improve. Each new pattern must stay correct by construction, SQL first, and pass the keep rules above and the planted-mistake checks of the answer audit.

The candidate answerable patterns:

- **2 join routes to the same table:** 2 different chains of links reach one table, and the question names which one to follow.
- **3-step join chains:** the answer needs 4 tables linked in a row.
- **Averages of counts:** a count per group, then the average of those counts, such as the average number of screenings per facility.
- **Top 1 per group:** the single highest row within each group, such as the largest funding award in each district.
- **Running totals:** a sum that accumulates in date order.
- **Days between dates:** the gap between 2 date columns, in days.
- **Grouping by month:** counts or sums per calendar month.
- **Fractions:** shares such as "what fraction of screenings were positive", written to avoid integer division (SQLite dividing 2 whole numbers drops the remainder, so 3 / 4 gives 0).
- **"Both" and "neither" questions:** rows that match 2 conditions across tables, or match neither.

The candidate decline types:

- **Time of day when only dates are stored:** the question asks for an hour or a time, and the columns hold dates only.
- **Connecting tables with no link:** the question needs 2 tables that no chain of links joins.

Later, and optional: questions about missing values, which need the filler to write NULLs (empty values) first. Today it writes none.
