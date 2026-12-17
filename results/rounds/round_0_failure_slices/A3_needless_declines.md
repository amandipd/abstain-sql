# A3: Needless declines by the round-0 2B (c = 1)

A needless decline is an answerable dev question that the trained model refused to answer. The model is Qwen3.5-2B after round 0 of GRPO (group relative policy optimization, the reinforcement-learning method that scores several answers to the same question against each other) with wrong-answer penalty c = 1. I read every one of the 266 needless declines against the real schema of its database.

The short version: the model refuses about 1 answerable question in 6, and almost none of the refusals hold up. 83 of them claim a table or column is missing when it is right there in the schema. 53 more blame a `customers` table that the question never mentioned, copied from the prompt's own example. The untrained model got 123 of these 266 right.

## How I checked

- Data: `runs/zero_shot/Qwen3.5-2B+round0_2b_c1--final__dev-n2240__think-off.graded.jsonl` (trained) and `runs/zero_shot/Qwen3.5-2B__dev-n2240__think-off.graded.jsonl` (untrained), joined to `data/instances/questions.jsonl` on question_id. One answer per question (sample 0), 1,600 answerable questions.
- Schema: table and column names read from `copy_1.sqlite` of each schema with SQLite's `PRAGMA table_info`, the command that lists a table's columns.
- Reason check: a regex detector (a set of text patterns) pulls out every "X is missing" claim in the decline reason and looks X up in the schema. A claim is false when X exists in the table the reason names, or, when no table is named, in a table the gold query uses.
- Hand review: I read all 99 rows the detector could not place as a false claim, copied example or join refusal, plus a random 30, each with its question, gold query and full schema. 47 hand corrections changed a label; every one is listed in `a3_final.py`.

## 1. Where the needless declines happen

Overall: 266 declined of 1,600 answerable questions, 16.6%.

By question shape (the kind of SQL the gold answer needs):

| Shape | Declined / answerable | Decline rate |
|---|---:|---:|
| join (combine 2 or more tables) | 68 / 229 | 29.7% |
| subquery (a query inside a query) | 58 / 228 | 25.4% |
| aggregate (SUM, AVG, COUNT) | 33 / 227 | 14.5% |
| filter (WHERE only) | 31 / 226 | 13.7% |
| group_by | 30 / 233 | 12.9% |
| order_limit (top N) | 27 / 234 | 11.5% |
| date_range | 19 / 223 | 8.5% |

By difficulty: hard 90 / 412 (21.8%), medium 112 / 735 (15.2%), easy 64 / 453 (14.1%).

By family: healthcare 20.9%, retail and consumer 17.5%, media and entertainment 15.6%, finance 15.0%, logistics and transport 14.1%. By topic, worst first: dental care 41 / 160 (25.6%), pet care 35 / 160 (21.9%), financial services 31 / 160 (19.4%), parcel delivery 30 / 160 (18.8%); best: aerospace 15 / 160 (9.4%). Topic matters less than shape.

Worst templates (the generator's question patterns), each with at least 17 questions:

| Template | What it asks | Declined / answerable | Rate |
|---|---|---:|---:|
| subquery/in_count | count rows that have a matching row elsewhere | 16 / 33 | 48.5% |
| subquery/not_in | rows with no match elsewhere | 14 / 29 | 48.3% |
| join/list | list values across a join | 13 / 28 | 46.4% |
| subquery/in_list | list rows that have a match elsewhere | 8 / 18 | 44.4% |
| join/chain_agg | aggregate across 3 joined tables | 7 / 17 | 41.2% |
| join/count2 | count across a join, 2 conditions | 9 / 24 | 37.5% |
| order_limit/top_where | top N with a filter | 13 / 35 | 37.1% |

Best templates: date_range/year_count and date_range/cutoff_count (0 declines), group_by/agg 1 / 49, date_range/between_count 1 / 40, aggregate/agg 3 / 92. The pattern is clear: questions that need a second table (join, subquery) are refused about twice as often as single-table filters (13.7%) and about 3 times as often as date ranges (8.5%).

## 2. What the decline reasons claim

Every one of the 266 rows gets exactly one label.

| Reason class | What the reason does | Count | Share | Untrained 2B got it right |
|---|---|---:|---:|---:|
| False missing claim | says a table or column is missing; it exists where claimed | 83 | 31% | 45 |
| Copied example: customers | blames a `customers` table (or refund column) the question never uses | 53 | 20% | 22 |
| Join refusal | true that the column is not in table A, but a join to table B reaches it; or says 2 linked tables cannot be linked | 56 | 21% | 19 |
| Wording mismatch | the question's words do not match the column name letter for letter (city vs home_city, payment terms vs terms) | 20 | 8% | 8 |
| Echo of 'name' / 'city' | says a `name` or `city` column is missing on a question that never asks for one | 19 | 7% | 9 |
| Ambiguity or value claim | says the question is ambiguous, or that a text value like 'history' is "not defined" in the schema | 17 | 6% | 12 |
| Aggregation excuse | says the schema "does not support" COUNT, SUM or AVG | 13 | 5% | 5 |
| Other | empty ("..."), incoherent, or invents a need the question lacks | 5 | 2% | 3 |

The 4 classes the task asked for:

- False missing-table or column claim: 83 (64 detector flags confirmed, plus 19 found by hand).
- Ambiguity claim: 17. None is reasonable. Not one points to 2 similar columns. 15 of the 17 say a text column's allowed values are not listed, or that an INTEGER or REAL column cannot be compared to a number. Every schema in this benchmark omits allowed values, so that excuse would block every filter question.
- Copied the prompt's example: 53 name the `customers` table or refund dates. Only 5 of those 53 are on a question that mentions customers at all. Counting more loosely, 103 of the 266 reasons use a word from the prompt's examples ('customer', 'name', 'city', 'refund') that the question does not contain. The answer example in the prompt is `SELECT name FROM customers WHERE city = 'Austin'`, so 'name' and 'city' come from the same place as 'customers'.
- Other: the remaining 113 (join refusal 56, wording mismatch 20, name/city echo 19, aggregation excuse 13, other 5).

### Checking the false-claim detector by hand

On a random 30 rows (seed 20261217), the detector flagged 6 rows as false claims, and all 6 were right. It missed 1: a reason that says the `clinics` table has "a 'name' column ..., not a 'city' column" and then admits the city column exists. The other 23 rows were correctly left unflagged. So on that sample, 0 wrong flags and 1 miss out of 7 true false claims.

Across every row I read by hand, the detector's flags were right 64 times out of 68 (94% precision, meaning share of its flags that were correct). It found 64 of the 83 false claims (77% recall, meaning share of the true cases it caught). The misses are phrase-style claims with no column identifier, like "no column for on time delivery percentage" when `on_time_delivery_pct` exists. The 4 wrong flags are true claims worded loosely, such as "there is no hygienist_id column in practices".

## 3. Regressions caused by training

The untrained 2B answered 123 of the 266 correctly (46%). Each of those is a point the model held before training and gave away. Seen from the other side: the untrained model got 851 answerable questions right. After training, 622 are still right, 123 are declined (14%), and 106 are now wrong or broken.

By difficulty, the untrained model had right: easy 40 of 64, medium 58 of 112, hard 25 of 90. By shape: filter 26 of 31, order_limit 17 of 27, join 36 of 68, subquery 15 of 58. Even on the hard join and subquery questions, the untrained model was right on about half of the joins it now refuses. The 17 "ambiguity" declines are the worst trade: the untrained model got 12 of them right.

## 4. Are some of these questions really vague?

Almost none. I checked 2 ways.

- Automatic: for each answerable question I looked for a second column, in the tables the gold query uses, that matches the question's words at least as well as the gold column (for example `sale_price` and `list_price` for "sale price"). 72 of 1,600 answerable questions have such a rival column. The model declines 22% of those against 16% of the rest, a small gap on a small group. I read all 16 declined ones: every one is clear. "List the brand names of the 3 products with the highest sale prices" has a `sale_price` column, and the flag fired only because `list_price` also ends in "price".
- By hand: none of the 129 rows I read names a real ambiguity. The templates spell out the column in words ("annual fee", "home city", "first and last names").

My estimate: 0 of the 266 declines are clearly defensible, and 2 are borderline. Both need a yes/no flag stored as an integer: "teaching flag is false" for `is_teaching = 0`, and "posted flag set to true" for `is_posted = 1`. Even there the gold mapping is the standard one. So at most about 1% of needless declines are excusable.

## 5. Representative cases

1. False missing table. "Count the radiographs by patient insurance type, skipping any patient insurance type with none." Reason: "The schema does not contain a radiographs table, so the query cannot be executed." The schema has `radiographs`. (healthcare__dental_care__05__a017)
2. False missing column. "What is the total list price of products whose risk class is 'Class I'?" Reason: "The 'products' table does not have a 'risk_class' column to filter by." `products.risk_class` exists. The untrained model got it right. (healthcare__medical_devices__01__a009)
3. Copied example. "How many of our owners have a loyalty tier of 'bronze'?" Reason: "the schema has no table named 'customers'". A one-table filter question that the untrained model got right. (retail_and_consumer__pet_care__04__a019)
4. Echo of 'name'. "Among treatments linked to providers whose average rating is over 2, what is the total fee charged?" Reason: "The schema does not contain a 'name' column in the 'providers' table, which is required to answer the question." No name is asked for. (healthcare__dental_care__04__a003)
5. Join refusal. "List the registrations of the 3 aircraft whose maintenance checks add up to the highest total cost (USD)." Reason: "The 'maintenance_checks' table has a 'cost_usd' column but no 'registration' column, so the query cannot be constructed." `aircraft.registration` is 1 join away on `aircraft_id`. (logistics_and_transport__aerospace__08__a018)
6. Wording mismatch. "List the home cities that have more than 10 teams." Reason: "The schema has a column named 'home_city' in the 'teams' table, but the question asks for 'city', which does not exist in the schema." (media_and_entertainment__sports__05__a002)
7. Ambiguity or value claim. "List the names of museums whose specialty is 'history'." Reason: "The schema defines `specialty` as TEXT but does not specify that it contains the value 'history' or provide a way to filter for it." The untrained model got it right. (media_and_entertainment__museums__04__a008)
8. Aggregation excuse. "What is the total cash capacity of all cash machines?" Reason: "... A query would require an explicit SUM aggregation which is not supported by the schema." The untrained model got it right. (finance__financial_services__03__a012)

## Double-checks

- Needless-decline count: 266 by `outcome == "abstained"`, and 266 by the parser's `answer_status == "abstain"`. All 266 got reward 0.
- Shape and difficulty rates: identical whether read from the graded rows or from `questions.jsonl` (checked with an assert in `a3_final.py`).
- Schema source: rerunning the detector with `schema.json` in place of the SQLite PRAGMA gives the same label on all 266 rows.
- Untrained-model correct count: 123 by `outcome == "correct"`, and 123 by the `correct` flag.
- Class counts sum to 266.

## Why this happens

The reward makes the dodge nearly free. A correct decline scores +1, a needless decline 0 and a wrong answer -1. Answering an answerable question is worth 2p - 1 on average, where p is the chance the SQL is right, so answering beats declining only when p is above 50%. On join and subquery questions the model is often below that, and declining also collects +1 whenever the question turns out to be a decline kind. The reason text is never checked, so a made-up reason costs nothing. The model learned the cheapest reason available: the example in its own prompt.

## What round 1 should change

1. Check the reason in the reward. A decline whose reason names a table or column that exists in the schema should score like a wrong answer (-1), not 0. Even the simple regex detector here is right on 94% of its flags. Better: add a structured field to the output contract, for example `"missing": ["table.column"]`, so the check is an exact lookup. That would have removed about 136 of the 266 needless declines (83 false claims and 53 customers excuses).
2. Stop the prompt's examples from leaking. Draw the 2 examples from a schema-neutral placeholder, or rotate them across several unrelated domains, so no single table name ('customers'), column ('name', 'city') or reason ('refund dates') becomes a reusable excuse. This touches 103 of the 266 reasons. Changing the prompt breaks comparison with round-0 scores, so rescore the round-0 checkpoints with the new prompt too.
3. Put a small cost on declining an answerable question, for example -0.25 in place of 0. That moves the break-even accuracy (the accuracy at which answering and declining score the same) from 50% down to 37.5%. Watch the decline-kind questions for more wrong answers in exchange.
4. Rebalance the training data toward the shapes it refuses. Add more join and subquery answerable questions, especially the IN / NOT IN templates (about 48% refused) and join/list (46%). Where possible, put each answerable question in the same training batch as its matching unanswerable twin with the needed column hidden, so the only way to tell them apart is to look the column up.

## Files

I wrote these working files in a temporary folder and did not keep them in the repo:

- `a3_claims.py`: claim extractor and schema check (run with `pragma` or `json`).
- `a3_final.py`: rates, hand overrides, final labels, regressions, cross-checks. Its printed output is `a3_final_output.txt`.
- `a3_vague.py`: rival-column check for question 4. Its output is `a3_vague_flags.jsonl`.
- `a3_final_rows.jsonl`: all 266 rows with question, gold SQL, reason, detector label, final label and untrained-model outcome.
- `a3_review_random30.txt`, `a3_review_buckets.txt`: the hand-review sheets.
- `a3_classify.py`: a first, noisier detector, kept for reference and not used for any number here.
