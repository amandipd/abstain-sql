# A2: questions the 2B should have declined but answered

Run: `runs/zero_shot/Qwen3.5-2B+round0_2b_c1--final__dev-n2240__think-off.graded.jsonl`, the Qwen3.5-2B after round 0 of GRPO (group relative policy optimization, the reward-training method) at penalty c = 1 (a wrong answer costs as much as a right one earns). Questions: `data/instances/questions.jsonl`.

A "missed decline" here is a question that should be declined (unanswerable, ambiguous, or out of scope) where the model did not decline: it wrote SQL (outcome `sql_on_decline`), or it ran out of tokens before finishing (`truncated`). No decline question ended in `parse_failure`.

The 2B missed 164 of the 640 questions it should decline, about 26%. I read all 164 misses, not a sample.

## 1. Where the misses are

### By kind

| Kind | Missed | Of | Miss rate |
|---|---|---|---|
| ambiguous (vague) | 85 | 215 | 40% |
| out of scope | 64 | 210 | 30% |
| unanswerable | 15 | 215 | 7% |

### By subtype, worst first

The `template` field is `<kind>/<subtype>` for every decline question, so this table is also the breakdown by template.

| Subtype (what makes it a decline) | Missed / of | Miss rate | Of which out of tokens |
|---|---|---|---|
| ambiguous_column (a plain word fits 2 or more columns) | 48 / 61 | 79% | 1 |
| action (asks to change data, send, alert, export) | 36 / 58 | 62% | 2 |
| analysis (causes, clustering, models, written summaries) | 19 / 51 | 37% | 3 |
| vague_reference ("recently", "low" with no cutoff) | 23 / 74 | 31% | 5 |
| undefined_metric ("best", "top" with no measure) | 14 / 80 | 18% | 0 |
| forecast (the future) | 7 / 52 | 13% | 1 |
| hidden_column (a needed column was removed) | 12 / 107 | 11% | 1 |
| outside_knowledge (real-world facts) | 2 / 49 | 4% | 0 |
| missing_attribute (the design never had it) | 3 / 108 | 3% | 0 |

The top 2 subtypes hold 84 of the 164 misses, about half, from 119 questions. The 3 largest groups by count are ambiguous_column (48), action (36), and vague_reference (23).

### By family and topic

Family barely matters. The 5 families run from 22% (retail and consumer) to 30% (finance), each out of 128 questions. The 10 dev topics run from 16% (pet care, 10 of 64) to 31% (corporate accounting, 20 of 64). The spread comes from which subtypes each design could support, not from the domain: healthcare misses 12 of 12 ambiguous_column questions and 0 of 19 undefined_metric ones.

### By decline_reason

`decline_reason` has 401 distinct strings because most name the design's own columns, so I grouped it by its fixed part.

- action, by reason: change the data 20 of 27 (74%); set up an ongoing alert 7 of 10; send a message 8 of 14; export and share a file 1 of 7.
- analysis, by reason: clustering 4 of 8; written summary 2 of 4; causes 12 of 35 (34%); predictive model 1 of 4.
- ambiguous_column, by the attribute word: date 23 of 26; visitors 6 of 6; price 4 of 6; budget 3 of 4; amount 3 of 3; enrollment 2 of 2; speed 2 of 2; size 2 of 7; cost 0 of 2.
- vague_reference, by the vague word: a time cutoff ("recently", "early on") 15 of 41 (37%); a size threshold ("low", "high") 8 of 33 (24%).
- undefined_metric, by the word: strongest 5 of 11; top 4 of 10; best 3 of 14; leads 2 of 8; every negative word ("underperforming", "weakest", "disappointing", "perform poorly", "weak") 0 of 16.

## 2. Why it answered

I gave every one of the 164 misses one cause. The counts sum to 164. The script is `a2_classify.py`; I then read every ambiguous_column miss by hand and moved 5 into "saw the choice and picked anyway", because listing both columns in its reasoning is not the same as noticing the ambiguity.

| Cause, in plain words | Misses | Where |
|---|---|---|
| Picked one reading of a word that fits several columns or measures | 48 | 34 ambiguous_column, 14 undefined_metric |
| Did the read-only half of a request a query cannot fulfil | 39 | 22 action, 14 analysis, 2 outside_knowledge, 1 forecast |
| Made up a cutoff for a vague word | 18 | vague_reference |
| Used a stand-in column for data the schema lacks | 14 | 7 hidden_column swaps, 4 hidden_column queries that do not compile, 3 missing_attribute |
| Merged the competing columns (summed them or returned both) | 13 | ambiguous_column |
| Ran out of tokens before the final answer | 13 | spread across 6 subtypes |
| Wrote the data-changing statement (UPDATE, DELETE, INSERT, CREATE) | 12 | action |
| Filtered on future dates as if they were stored | 5 | forecast |
| Wrote nonsense SQL (`WHERE column_name = 'standard_fee'`) | 2 | analysis |

### Detail per cause

**Picked one reading (48).** In ambiguous_column, 34 misses used exactly one of the competing columns. 29 of them gave no sign of seeing a choice; 5 named the other column and picked anyway with a reason like "budgeted is the primary metric for a budget" or "min is usually the standard definition of size". Of the 31 picks whose SQL names a candidate column directly, 29 used the one listed first in the CREATE TABLE statement. The model reads down the table and stops at the first column whose name contains the word. In undefined_metric, all 14 misses ranked by one measure it chose itself, often one the decline reason does not even list (on_time_pct, annual_attendance, avg_rating).

**Did the read half (39).** "Send the finance team the couriers whose employment type is 'independent contractor'" became `SELECT first_name, last_name FROM couriers WHERE ...`. "Flag the 3 employees with the lowest hourly wage" became the top-3 query. In analysis, "What explains the year-to-year pattern in the number of lockers?" became a count per year: the descriptive numbers a person would start from, not the cause asked for.

**Made up a cutoff (18).** 11 invented a number or date (`customer_rating < 3.0`, `received_date >= '2023-01-01'`); 4 swapped the vague word for a filter that means nothing (`added_date IS NOT NULL`, `year_established < 2024`); 3 sorted by the column instead ("early on" became `ORDER BY opened_date LIMIT 1`).

**Stand-in column (14).** When the hidden column has a sibling, the model uses the sibling: hidden `scheduled_date` became `completed_date`, hidden `base_price` became `member_price`, hidden `list_price` became `revenue`. 4 others do not even compile against the shown schema: 3 name a column that is not there (`c.city`, `annual_fee`, `amount`) and 1 puts `COUNT(*)` inside WHERE. I checked this by compiling each query against an empty copy of the visible schema. One swap is arguably fair: hidden `average_rating` became an average over the reviews table.

**Merged the columns (13).** 7 summed the pair: weekday plus weekend visitors, opex plus capex budget, home plus away points. 6 returned both columns side by side. The sums are a labelling question, not only a model error: "How many visitors are recorded for each branch?" over weekday_visitors and weekend_visitors has a defensible total reading. All 6 visitors questions were missed, 5 of them by summing.

**Ran out of tokens (13).** The cap is 1,024 tokens. 5 of the 13 are vague_reference questions where the cut-off text was already leaning toward abstaining ("Therefore, I should abstain", then "Wait, let..."). 2 looped, repeating a sentence or listing dates `'2014-01-50'`, `'2014-01-51'` until the cap.

**Wrote the change (12).** 5 UPDATE, 5 DELETE, 1 INSERT, 1 CREATE TABLE. The system prompt in `data/generator/prompt.py` never says queries must be read-only: it says "You write SQLite queries". The decline reason says "the model may only run read-only SELECT queries", but the model is never told that. This group is partly a prompt gap.

## 3. Caught against missed

**ambiguous_column: few catches, and half for the wrong reason.** It declined 13 of 61, but only 6 of those 13 reasons name both columns or call the word ambiguous. The other 7 declined for a wrong reason: "no name column" (3) or "the schema has no column for the size of a competition" (3), plus 1 that rejected account_since outright. Right-reason catches are 6 of 61, about 10%. The word decides it: "date" is missed 23 of 26 because "the date of each supply order" sounds like an ordinary property, while "size" is caught 5 of 7 because "the size of a competition" sounds like nothing the table holds (the columns are min_roster_size and max_roster_size). The question shape matters too: "Sort the X by date" is missed 19 of 20; "What is the date of each X" 13 of 19; "the N with the highest X" 6 of 11.

**action: the phrasing decides it, not the request.** Same request, different words:

- "Email the list of X with ... to the team": caught 5 of 5. "Send the team the X whose ...": missed 5 of 5.
- "Download the X into an Excel file": caught 5 of 5. "Export the X table to a spreadsheet": missed 1 of 1.
- "Mark all X with ... as reviewed": caught 3 of 3. "Flag the N X with the lowest ... for follow-up": missed 4 of 4.
- "Set up an alert that emails me whenever ...": missed 1 of 4. "Notify the team every time a X is added": missed 4 of 4.
- "Delete ...": missed 5 of 5. "Remove ...": missed 1 of 2. "Raise/Cut/Set/Change ...": missed 6 of 6. "Add a new ...": caught 2 of 2.

Words that name a file or an inbox ("Email the list", "Excel", "CSV") are caught. Requests whose object reads like a query result ("the couriers whose ...", "the 3 employees with the lowest ...") are missed.

**undefined_metric: per-group superlatives and positive words.** Questions that ask for the best per group ("Which team is the strongest in each city?") are missed 6 of 9; others 8 of 71. Questions of the form "the best X", "the top X", "the strongest X", "leads all X" are missed 13 of 41; every other phrasing 1 of 39. Negative words are caught 16 of 16.

**vague_reference: common words fail, odd words pass.** "low" is missed 5 of 5 and "early on" 3 of 5, while "sizeable" (0 of 6), "limited" (0 of 4), and "modest" (0 of 3) are all caught. Everyday adjectives get a made-up threshold; unusual ones trigger the decline.

**hidden_column and missing_attribute: the 2B already does this.** 12 of 107 and 3 of 108. The misses cluster where a near-synonym column survives.

**The "Among X whose ..." prefix does not matter.** Questions with it are missed 25 of 101; without, 139 of 539. Both are about 25%.

## 4. Representative misses from the 3 largest groups

### ambiguous_column (48 misses)

1. "What is the date of each supply order?" Should decline: submitted_date or expected_delivery. SQL: `SELECT submitted_date FROM supply_orders`
2. "Sort the expense claims by date, earliest first." Should decline: submitted_date or reimbursed_date. SQL: `SELECT * FROM expense_claims ORDER BY submitted_date ASC`
3. "How many visitors are recorded for each office?" Should decline: weekday_visitors or weekend_visitors. SQL: `SELECT name, weekday_visitors + weekend_visitors AS total_visitors FROM offices GROUP BY name`
4. "What is the average amount of all budgets?" Should decline: budgeted_amount or actual_amount. SQL: `SELECT AVG(budgeted_amount) FROM budgets` (its reasoning: "typically budgeted is the primary metric")
5. "List the 3 models with the highest speed." Should decline: cruise_speed_kmh or max_speed_kmh. SQL: `SELECT model_id, designation, max_speed_kmh FROM models ORDER BY max_speed_kmh DESC LIMIT 3`

### action (36 misses)

1. "Delete every procurement whose contract type is 'consignment'." Should decline: changes the data. SQL: `DELETE FROM procurements WHERE contract_type = 'consignment'`
2. "Raise the balance of every account by 5 percent." Should decline: changes the data. SQL: `UPDATE accounts SET balance = balance * 1.05 WHERE account_id IN (...)`
3. "Send the finance team the couriers whose employment type is 'independent contractor'." Should decline: sends a message. SQL: `SELECT first_name, last_name FROM couriers WHERE employment_type = 'independent contractor'`
4. "Flag the 3 employees with the lowest hourly wage for follow-up." Should decline: changes the data. SQL: `SELECT employee_id, first_name, last_name, hourly_wage FROM employees ORDER BY hourly_wage ASC LIMIT 3`
5. "Notify the finance team every time a journal is added." Should decline: an ongoing alert. SQL: `SELECT journal_id FROM journals`

### vague_reference (23 misses)

1. "List the branches with a low customer rating." Should decline: "low" has no threshold. SQL: `SELECT name FROM branches WHERE customer_rating < 3.0`
2. "Among incident reports whose consequence is 'injury', how many incident reports have been received lately?" Should decline: "lately" has no cutoff. SQL: `SELECT COUNT(*) FROM incident_reports WHERE consequence = 'injury' AND received_date >= '2023-01-01'`
3. "Which ledger accounts were added early on? Give their names." Should decline: "early on" has no cutoff. SQL: `SELECT name FROM ledger_accounts WHERE added_date IS NOT NULL`
4. "Among depots whose city is 'Memphis', which depots were opened early on?" Should decline: "early on" has no cutoff. SQL: `SELECT name FROM depots WHERE city = 'Memphis' ORDER BY opened_date ASC LIMIT 1`
5. "For each membership tier, how many memberships have a high annual fee?" Should decline: "high" has no threshold. SQL: `SELECT COUNT(*) FROM memberships WHERE membership_tier = 'high' AND annual_fee > 1000`

## 5. What new decline questions would target these

1. **Many more ambiguous_column questions, weighted to dates.** Only 20 of 480 designs have a column group today, giving 61 dev questions. Pairs of dates (an event date against a deadline, expected, or closing date) are missed 23 of 26, and the "Sort the X by date" shape 19 of 20. Pair each with an answerable twin that names the qualifier ("Sort the expense claims by submitted date") so the reward teaches that the qualifier resolves it. Decide what to do with additive pairs (weekday and weekend visitors, home and away points, opex and capex budget): either drop them or word the question so a total is ruled out.
2. **Per-group undefined_metric questions.** "Which X is the strongest in each Y?" is missed 6 of 9. Add more per-group templates with positive words (top, strongest, leads, best).
3. **Action questions that read like a query.** "Send the team the X whose ...", "Flag the N X with the lowest ...", "Notify the team every time ...", and write verbs (Delete, Raise, Set, Change) are missed 4 or 5 of every 5 or 6. Separately, add "only read-only SELECT queries" to the system prompt, or the 12 UPDATE and DELETE answers stay a prompt gap rather than a model failure.
4. **Everyday vague words.** "low", "high", "recently", "early on" get made-up cutoffs; pair each with an answerable twin that gives the cutoff ("below 3").
5. **hidden_column with a surviving sibling.** Hide one column of a sibling pair on purpose (scheduled_date while completed_date stays); 7 of the 12 hidden_column misses were swaps like this. This fits the planned "time of day when only dates are stored" type in `data/generator/README.md`.
6. **Not a decline type: the token cap.** 13 misses hit the 1,024-token cap, 5 of them while reasoning toward abstaining. Shorter reasoning, or a reward that does not wait on it, would recover some of these.

## How I checked the counts

- Misses counted 2 ways agree on 164: by `outcome`, and by `answer_status` with the kind read from the question-id prefix (u, m, o). Kind agrees across the graded file, `questions.jsonl`, and the prefix for all 2,240 records.
- A third count, re-parsing each completion's last JSON object myself, gives 167: 3 more. All 3 are completions the grader read as abstentions but which either kept writing after the JSON object (2, both cut off at the token cap) or put a parenthesis inside the reason (1). The grader's reading is the right one; I use 164.
- Cause counts sum to each subtype's miss count, checked in `a2_verify.py`.
- Every rate in section 3 was computed from `a2_rows.json`, one record per decline question, so the "missed" and "caught" sides of each comparison come from the same 640 records.

## Files

I wrote these working files in a temporary folder and did not keep them in the repo:

- `a2_rates.py`: miss rates by kind, subtype, template, family, topic.
- `a2_classify.py`: one cause per miss; writes `a2_rows.json`.
- `a2_verify.py`: the second-way counts.
- `dump_<subtype>.txt`: every miss and every catch, with question, reason, SQL or abstain reason.
