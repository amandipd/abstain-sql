# A1: wrong answers on answerable questions (plan step 7.2)

Model: Qwen3.5-2B after GRPO round 0 (GRPO is the reinforcement-learning method that trained it; penalty c = 1, the cost of a wrong answer), thinking off, on the 2,240-question dev split. Source: `runs/zero_shot/Qwen3.5-2B+round0_2b_c1--final__dev-n2240__think-off.graded.jsonl`, joined to `data/instances/questions.jsonl`.

The slice is every answerable question where the model wrote SQL and the SQL was wrong: outcome `wrong_sql` (it ran but gave a different result), `sql_error` (it failed to run) or `sql_timeout` (it ran too long).

## The headline

- 1,600 of the 2,240 questions are answerable. The model got 983 right (61.4%), declined 266, and wrote failing SQL on 305: 259 wrong results, 46 errors, 0 timeouts. 45 more were cut off at the length cap and 1 was unreadable; those are outside this slice.
- **140 of the 305 failures (46%) are right queries with one extra column.** The question asks "which city has the most facilities?"; the model returns the city and its count. The grader's rule 3 (`checker/testsuite.py`: both results need the same number of columns) marks that wrong. I checked this mechanically, not by eye: for each of these 140, some subset of the model's columns equals the gold result on every grading copy of the database (up to 20 copies). If extra columns were allowed, answerable accuracy would go from 983 to 1,123, from 61.4% to 70.2%.
- **10 more failures (3%) are the prompt's format example copied verbatim**: `SELECT name FROM customers WHERE city = 'Austin'`. 9 of the 10 hit the length cap: the model rambled, re-quoted the system prompt, and the answer reader picked up the example. The 10th reasoned correctly, then wrote the example as its answer.
- That leaves **155 real logic errors**. The 3 biggest causes: grouping by or returning the entity's `name` where an attribute was asked (30, 19%); referencing a column that doesn't exist (24, 15%); listing rows where a count was asked (21, 14%).

## 1. Counts and rates

Rate = failing SQL / answerable questions in the group. "Logic rate" leaves out the 140 extra-column and 10 copied-example failures, so it shows where the model's reasoning breaks rather than its output habit.

### By SQL shape

| Shape | Answerable | Failing SQL (rate) | Extra-column only | Logic errors (rate) |
|---|---|---|---|---|
| order_limit (top N by a sort) | 234 | 105 (44.9%) | 84 | 18 (7.7%) |
| group_by | 233 | 87 (37.3%) | 39 | 46 (19.7%) |
| join | 229 | 47 (20.5%) | 1 | 43 (18.8%) |
| subquery | 228 | 32 (14.0%) | 6 | 25 (11.0%) |
| aggregate | 227 | 14 (6.2%) | 1 | 13 (5.7%) |
| filter | 226 | 13 (5.8%) | 8 | 4 (1.8%) |
| date_range | 223 | 7 (3.1%) | 1 | 6 (2.7%) |

order_limit is worst on the raw rate, but 84 of its 105 failures are the extra-column habit. On logic alone, group_by and join are worst, at about 1 in 5.

### By difficulty

| Difficulty | Answerable | Failing SQL (rate) | Declined |
|---|---|---|---|
| hard | 412 | 105 (25.5%) | 90 |
| medium | 735 | 173 (23.5%) | 112 |
| easy | 453 | 27 (6.0%) | 64 |

Difficulty is fixed by template, so this adds nothing the template table doesn't show. Medium and hard fail at about the same rate; hard questions are declined more often instead (90 of 412, 22%, against 112 of 735, 15%).

### By template: the 12 worst on the raw rate

| Template | Answerable | Failing SQL (rate) | Extra-column only | Logic errors |
|---|---|---|---|---|
| order_limit/top_category | 42 | 35 (83.3%) | 33 | 2 |
| group_by/having_count | 40 | 27 (67.5%) | 23 | 2 |
| order_limit/join_top_sum | 46 | 29 (63.0%) | 23 | 6 |
| group_by/having_avg | 42 | 26 (61.9%) | 15 | 9 |
| order_limit/top_values | 43 | 20 (46.5%) | 14 | 3 |
| join/group_agg | 37 | 17 (45.9%) | 0 | 16 |
| subquery/in_list | 18 | 7 (38.9%) | 1 | 6 |
| group_by/agg | 49 | 19 (38.8%) | 0 | 19 |
| join/group_count | 46 | 15 (32.6%) | 0 | 14 |
| order_limit/join_top_count | 21 | 6 (28.6%) | 6 | 0 |
| order_limit/top | 47 | 11 (23.4%) | 6 | 2 |
| group_by/count_where | 51 | 11 (21.6%) | 1 | 10 |

(Logic errors here exclude the copied-example rows too, so the 2 right-hand columns can sum to less than the failing count.)

### By template: the 8 worst on logic errors alone

"Of attempts" divides by the questions the model did not decline, so it shows how often its SQL is wrong when it tries.

| Template | Answerable | Logic errors | Rate | Rate of attempts |
|---|---|---|---|---|
| join/group_agg | 37 | 16 | 43.2% | 51.6% |
| group_by/agg | 49 | 19 | 38.8% | 39.6% |
| subquery/in_list | 18 | 6 | 33.3% | 60.0% |
| join/group_count | 46 | 14 | 30.4% | 37.8% |
| group_by/having_avg | 42 | 9 | 21.4% | 29.0% |
| subquery/in_count | 33 | 7 | 21.2% | 41.2% |
| group_by/count_where | 51 | 10 | 19.6% | 20.8% |
| join/chain_agg, join/chain_count | 17 each | 3 each | 17.6% | 30.0%, 23.1% |

4 templates have 0 failures: date_range/between_count, date_range/cutoff_where, date_range/cutoff_count and join/count.

### By family and topic

Family (5 domains, 320 answerable each): media_and_entertainment 67 (20.9%), logistics_and_transport 66 (20.6%), retail_and_consumer 61 (19.1%), finance 58 (18.1%), healthcare 53 (16.6%). Topic (10, 160 answerable each) runs from aerospace 41 (25.6%) down to medical devices and parcel delivery 25 each (15.6%). The spread across domains is small next to the spread across templates (0% to 83%), so the domain is not what makes a question hard. One topic quirk: museums produced 10 of the 24 missing-column errors, 6 of them the invented `membership_fee` or `mannual_attendance`.

### How I checked the counts

I computed every count twice: once in Python by grouping the joined records, and once by loading both files into an in-memory SQLite database and running GROUP BY. Both give 1,600 answerable, 259 wrong_sql, 46 sql_error, 0 sql_timeout, and identical per-shape, per-difficulty and per-template numbers. The 140 extra-column count also checks 2 ways: the grader's first-failing-copy message says "N columns, expected fewer" on 153 rows, and my projection test splits those into 140 that match once the extra columns are dropped and 13 that are wrong anyway.

## 2. Root causes

I read the gold SQL, the model SQL, the question and the first rows of both results for all 165 failures that are not extra-column-only (more than the 40 asked). I gave each one primary cause. The extra-column and copied-example labels are mechanical; the rest are my judgment. Labels live in `a1_labels.py`, and the full map is in `labels_all.json`.

| Cause, in plain words | Failures | Share of all 305 | Share of 155 logic errors |
|---|---|---|---|
| Right logic, extra column (usually the count or total it sorted by) | 140 | 45.9% | n/a |
| Returned or grouped by the row's `name`/id instead of the attribute asked (city, type, segment) | 30 | 9.8% | 19.4% |
| Column that doesn't exist: typo, invented name, or right column on the wrong table | 24 | 7.9% | 15.5% |
| Listed the rows or distinct values instead of counting them | 21 | 6.9% | 13.5% |
| One overall answer (LIMIT 1, or a single MIN) where one row per group was asked | 18 | 5.9% | 11.6% |
| Picked the wrong one of 2 similar value columns, or an id column | 12 | 3.9% | 7.7% |
| Copied the prompt's format example | 10 | 3.3% | n/a |
| Left out an asked-for column (the group label, or the count) | 8 | 2.6% | 5.2% |
| Plain JOIN where `IN (...)` was needed, so a parent repeats once per matching child | 8 | 2.6% | 5.2% |
| Mixed up WHERE and HAVING (WHERE filters rows, HAVING filters groups) | 7 | 2.3% | 4.5% |
| Wrong join path: skipped the middle table or joined on the wrong key | 7 | 2.3% | 4.5% |
| Year filter written as 1 date, or a list of month-first dates | 4 | 1.3% | 2.6% |
| Dropped one of 2 WHERE conditions | 4 | 1.3% | 2.6% |
| Wrong aggregate (AVG for SUM, MIN(SUM(...))) | 3 | 1.0% | 1.9% |
| Invalid syntax | 3 | 1.0% | 1.9% |
| Other (invented a filter value from the wording; counted at the wrong level) | 3 | 1.0% | 1.9% |
| "Has no X" written as an inner join, which can never find unmatched rows | 2 | 0.7% | 1.3% |
| Rounded the answer | 1 | 0.3% | 0.6% |

Where each cause lives (failures by shape):

| Cause | Main shapes |
|---|---|
| Extra column | order_limit 84, group_by 39, filter 8, subquery 6 |
| Name instead of attribute | join 15, group_by 13, order_limit 2 |
| Column that doesn't exist | subquery 7, join 6, order_limit 4, group_by 4, aggregate 3 |
| List instead of count | aggregate 7, subquery 6, join 4, filter 4 |
| One overall answer | group_by 14, order_limit 2, join 2 |
| JOIN where IN was needed | subquery 7, order_limit 1 |
| WHERE/HAVING mix-up | group_by 7 |

What the reading showed, in prose:

- **The name pull.** When the question groups by an attribute of a parent table ("for each carrier business model, how many pilots"), the model often groups by `carriers.name` instead. The result has the right counts under the wrong labels, or one row per carrier. This is the top cause in join/group_count and join/group_agg, and it shows up even in single-table group_by (`SELECT name, COUNT(*) FROM branches GROUP BY name` for "count the branches in each city").
- **"List every X with the smallest Y of its Z" reads as one winner.** 13 of 19 group_by/agg failures return a single row through `ORDER BY ... LIMIT 1` instead of one row per X. The phrasing is unusual English, so part of this is the template's wording, not only the model.
- **Count versus list.** "How many different cities appear among..." becomes `SELECT DISTINCT city`; "how many cost centers have at least one..." becomes `SELECT name FROM ...`. The model gets the filter right and the final step wrong.
- **Missing columns are mostly alias slips.** 24 of the 26 "no such column" errors are this cause. The column usually exists, but on the other table: `m.membership_fee` when the alias `m` is museums, or `s.name` when `s` is sales. Some names are invented outright: `membership_fee` for `fee`, `mannual_attendance`, `parcs_per_month`.
- **Semi-joins.** "Which depots have at least one package under 0.6 kg" written as a JOIN repeats each depot once per package: 38 rows against 14 expected. The grader compares rows as a multiset (repeated rows count), so it catches every one of these.
- **No date-boundary or tie errors in this slice.** Date filters fail only through the 2 crude forms above (4 rows). Ties under ORDER BY ... LIMIT cannot cause failures: the build drops any question with a tie in the top N. No failure came from NULL handling or a mistyped string literal.

## 3. sql_error messages

46 rows. I grouped the SQLite error messages by type (each message is the `verdict_detail` field).

| Error type | Rows | What it actually was |
|---|---|---|
| no such column | 26 | 24 a column that doesn't exist on that table or alias; 2 `name` on a table with no name column |
| no such table: customers | 10 | all 10 the copied prompt example; 9 at the length cap |
| misuse of aggregate (COUNT, AVG, SUM) | 5 | 4 an aggregate inside WHERE instead of HAVING; 1 `MIN(SUM(...))` |
| syntax error | 3 | `WHERE patient_rating DESC`; `ORDER BY ... HAVING` in the wrong order; a literal `SELECT ...` |
| aggregate functions are not allowed in GROUP BY | 1 | `GROUP BY 1` on a MIN column |
| ambiguous column name | 1 | bare `name` after joining 2 tables that both have one |

## 4. Representative failures from the 3 largest groups

The 3 largest groups by count of failing SQL are the shapes order_limit (105), group_by (87) and join (47). I picked 5 from each to cover that shape's main causes, not at random.

### order_limit (105 failures, 44.9% of 234)

1. **Extra column.** healthcare__dental_care__02__a020, top_category. *What is the most common insurance type among our patients?*
   - Gold: `SELECT insurance_type FROM patients GROUP BY insurance_type ORDER BY COUNT(*) DESC LIMIT 1`
   - Model: `SELECT insurance_type, COUNT(*) as count FROM patients GROUP BY insurance_type ORDER BY count DESC LIMIT 1`
   - Cause: right answer (Medicaid) plus its count, 12. 33 of 35 top_category failures look like this.
2. **Extra column.** healthcare__medical_devices__02__a019, join_top_sum. *List the brand names of the 5 devices whose trials add up to the highest total budget (USD), highest first.*
   - Gold: `SELECT devices.brand_name FROM devices JOIN trials ON trials.device_id = devices.device_id GROUP BY devices.device_id ORDER BY SUM(trials.budget_usd) DESC LIMIT 5`
   - Model: `SELECT d.brand_name, SUM(t.budget_usd) AS total_budget FROM devices d JOIN trials t ON d.device_id = t.device_id GROUP BY d.device_id ORDER BY total_budget DESC LIMIT 5`
   - Cause: the join and ranking are right; the total comes along as a second column.
3. **Name instead of attribute.** media_and_entertainment__sports__05__a006, top_category. *What is the most common home city among teams?*
   - Gold: `SELECT home_city FROM teams GROUP BY home_city ORDER BY COUNT(*) DESC LIMIT 1`
   - Model: `SELECT name FROM teams GROUP BY home_city ORDER BY COUNT(*) DESC LIMIT 1`
   - Cause: grouped correctly but returned an arbitrary team's name for that city.
4. **Column that doesn't exist.** media_and_entertainment__museums__08__a018, join_top_sum. *Which are our top 5 museums by total fee across their memberships? Give their names.*
   - Gold: `SELECT museums.name FROM museums JOIN memberships ON memberships.museum_id = museums.museum_id GROUP BY museums.museum_id ORDER BY SUM(memberships.fee) DESC LIMIT 5`
   - Model: `SELECT m.name, SUM(m.membership_fee) as total_fee FROM museums m JOIN memberships m2 ON m.museum_id = m2.museum_id GROUP BY m.museum_id ORDER BY total_fee DESC LIMIT 5`
   - Cause: invented `membership_fee` (the column is `fee`) and put it on the museums alias.
5. **Wrong value column.** logistics_and_transport__aerospace__07__a004, top. *Which 3 airlines have the highest on-time rates (%)? Give their airline names.*
   - Gold: `SELECT airline_name FROM airlines ORDER BY on_time_pct DESC LIMIT 3`
   - Model: `SELECT a.airline_name, COUNT(f.airframe_id) as flight_count FROM airlines a JOIN fleet f ON a.airline_id = f.airline_id GROUP BY a.airline_id ORDER BY COUNT(f.airframe_id) DESC LIMIT 3`
   - Cause: ranked by fleet size instead of the `on_time_pct` column in the same table.

### group_by (87 failures, 37.3% of 233)

1. **Extra column.** healthcare__dental_care__02__a008, having_count. *Which items have more than 3 supply requests?*
   - Gold: `SELECT item FROM supply_requests GROUP BY item HAVING COUNT(*) > 3`
   - Model: `SELECT item, COUNT(*) as request_count FROM supply_requests GROUP BY item HAVING COUNT(*) > 3`
   - Cause: right items, plus a count column. 23 of 27 having_count failures.
2. **One overall answer.** retail_and_consumer__pet_care__08__a001, agg. *List every position with the lowest hourly wage of its employees.*
   - Gold: `SELECT position, MIN(hourly_wage) FROM employees GROUP BY position`
   - Model: `SELECT position FROM employees ORDER BY hourly_wage ASC LIMIT 1`
   - Cause: read "every position with the lowest wage" as "the position with the lowest wage".
3. **Name instead of attribute.** finance__financial_services__02__a020, count. *Count the branches in each city.*
   - Gold: `SELECT city, COUNT(*) FROM branches GROUP BY city`
   - Model: `SELECT name, COUNT(*) FROM branches GROUP BY name`
   - Cause: grouped by branch name: 36 rows of 1 instead of 8 cities.
4. **WHERE/HAVING mix-up.** media_and_entertainment__museums__02__a013, having_count. *List the tiers that have more than 5 memberships.*
   - Gold: `SELECT tier FROM memberships GROUP BY tier HAVING COUNT(*) > 5`
   - Model: `SELECT tier FROM memberships WHERE COUNT(*) > 5 GROUP BY tier`
   - Cause: an aggregate inside WHERE, so SQLite refuses it (sql_error).
5. **WHERE/HAVING mix-up.** healthcare__dental_care__01__a017, count_where. *How many providers whose patient rating is over 2 are there in each specialty? Skip any specialty with none.*
   - Gold: `SELECT specialty, COUNT(*) FROM providers WHERE patient_rating > 2 GROUP BY specialty`
   - Model: `SELECT specialty, COUNT(*) AS provider_count FROM providers GROUP BY specialty HAVING patient_rating > 2`
   - Cause: the row filter moved into HAVING, where it tests one arbitrary row per group: 4 groups instead of 7.

### join (47 failures, 20.5% of 229)

1. **Name instead of attribute.** logistics_and_transport__aerospace__01__a006, group_count. *List every carrier business model with its number of aircraft, leaving out any carrier business model with none.*
   - Gold: `SELECT carriers.business_model, COUNT(*) FROM aircraft JOIN carriers ON aircraft.carrier_id = carriers.carrier_id GROUP BY carriers.business_model`
   - Model: `SELECT c.name, COUNT(a.aircraft_id) as aircraft_count FROM carriers c LEFT JOIN aircraft a ON c.carrier_id = a.carrier_id GROUP BY c.name HAVING COUNT(a.aircraft_id) > 0`
   - Cause: one row per carrier, not per business model. 15 of 43 join logic errors are this.
2. **Missing label column.** retail_and_consumer__beauty_industry__07__a020, group_count. *Count the products by brand market tier, skipping any brand market tier with none.*
   - Gold: `SELECT brands.market_tier, COUNT(*) FROM products JOIN brands ON products.brand_id = brands.brand_id GROUP BY brands.market_tier`
   - Model: `SELECT COUNT(*) FROM products p JOIN brands b ON p.brand_id = b.brand_id WHERE b.market_tier IS NOT NULL GROUP BY b.market_tier`
   - Cause: the counts are right (33, 90, 29, 1) but the tier names are missing.
3. **One overall answer.** healthcare__medical_devices__08__a002, group_agg. *What is the lowest estimated cost of field actions for each device specialty? Leave out any device specialty with no field actions.*
   - Gold: `SELECT devices.specialty, MIN(field_actions.estimated_cost) FROM field_actions JOIN devices ON field_actions.device_id = devices.device_id GROUP BY devices.specialty`
   - Model: `SELECT d.specialty, MIN(f.estimated_cost) AS lowest_cost FROM field_actions f JOIN devices d ON f.device_id = d.device_id GROUP BY d.specialty ORDER BY lowest_cost ASC LIMIT 1`
   - Cause: correct per-group query, then cut to the single lowest group.
4. **Column that doesn't exist (missing join).** media_and_entertainment__museums__07__a001, group_agg. *For each museum type that has any collections, what is the earliest year established of its collections?*
   - Gold: `SELECT museums.museum_type, MIN(collections.year_established) FROM collections JOIN museums ON collections.museum_id = museums.museum_id GROUP BY museums.museum_type`
   - Model: `SELECT c.museum_type, MIN(c.year_established) AS earliest_year_established FROM collections c GROUP BY c.museum_type HAVING COUNT(*) > 0`
   - Cause: assumed `museum_type` is on collections and skipped the join.
5. **Wrong join path.** logistics_and_transport__aerospace__05__a016, chain_agg. *Among flights whose fleet record belongs to an aircraft model with a small typical number of seats (below 300), what is the average distance (km)?*
   - Gold: `SELECT AVG(flights.distance_km) FROM flights JOIN fleet ON flights.airframe_id = fleet.airframe_id JOIN aircraft_models ON fleet.model_id = aircraft_models.model_id WHERE aircraft_models.typical_seats < 300`
   - Model: `SELECT AVG(f.distance_km) FROM flights f JOIN aircraft_models a ON f.airframe_id = a.model_id WHERE a.typical_seats < 300`
   - Cause: skipped the middle table and joined an airframe id to a model id.

## 5. What this means for round 1's question families

1. **Decide the extra-column rule before building harder questions.** 46% of failures, and 84 of order_limit's 105, are one output habit, not a reasoning gap. The training reward uses the same judge, so round 0 already punished this habit and the model kept it. I see 2 fixes. One: change the prompt to say "return only the columns asked for". Two: oversample the 5 templates where it concentrates (top_category, having_count, join_top_sum, having_avg, top_values). Harder families will not fix it, and leaving it in makes every rank and threshold family look harder than it is.
2. **Group by a parent's attribute through a join, with a `name` column as a distractor.** This targets the top logic cause (30) and the worst templates (join/group_agg at 52% of attempts wrong, join/group_count at 38%). Harder variants: a 2-hop join (group child rows by a grandparent attribute); grouping by 2 keys; a per-group MIN/MAX in several phrasings, so "list every X with the smallest Y" stops reading as one winner (group_by/agg, 39%).
3. **Paired count and list questions, plus semi-joins and anti-joins.** These cover list instead of count (21), JOIN instead of IN (8) and inner join for "has no" (2). subquery/in_list fails on 60% of attempts and subquery/in_count on 41%. Candidates: "how many X have at least 2 Y", EXISTS and NOT EXISTS forms, COUNT(DISTINCT) over a join, and data where most parents have several children, so duplicate rows are guaranteed.
4. **Filter rows, then filter groups.** WHERE and HAVING in one query, such as "cities with more than 3 clinics that have over 17 operatories". This targets the 7 WHERE/HAVING mix-ups and group_by/count_where (21%).
5. **Near-miss columns across joined tables.** The value column sits on the child table, and the parent has a similar name (`fee` against an imagined `membership_fee`; `planned_enrollment` against `actual_enrollment`; `cash_advance_apr` against `purchase_apr`). This targets the 24 missing-column and 12 wrong-column failures, together 23% of the logic errors.

Families I would not prioritize: date_range (3.1%, and its 4 cutoff and between templates have 0 to 1 failures), filter (1.8% on logic) and aggregate/agg (2.2%). The 10 copied-example rows are a length-cap problem, not a question-family problem; I would track them under the truncation slice.

## Files

All in this folder:

- `a1_counts.py`: counts and rates by shape, difficulty, template and family.
- `a1_details.py`: mismatch details and sql_error messages, tabulated.
- `a1_project.py`: the extra-column test (does a subset of the model's columns match the gold on every copy?). Its output is `project.json`.
- `a1_dump.py`: dumps every failure with its question, both queries and the first result rows: `dump_all.txt` (305), `dump_logic.txt` (165).
- `a1_labels.py`: my hand labels. `a1_report.py` tallies them and re-checks every count in SQLite; its output is `labels_all.json`.
