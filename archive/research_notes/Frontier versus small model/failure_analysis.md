# Are the synthetic questions too easy for bigger models?

I took the 50 dev questions that every untrained Qwen3.5 model answered (36 answerable, 14 that should be declined) and broke the graded outcomes down by question type. Then I read every question the 4B and 9B got wrong and checked the generator for what it can and cannot make.

Short answer: yes, for 4B and up. The 9B with thinking off got 34 of 36 answerable questions right and declined all 14 it should have. Of its 2 misses, only 1 is a reasoning mistake. The 0.8B and 2B still fail most question types, so the set is not too easy for them; it has simply stopped separating the models I care about at the top.

Every number below comes from 50 questions. Per-type counts are often 1 to 5 questions, so a single question flips a row. Read the type tables as pointers to examples, not as measured rates.

Data: `runs/zero_shot/Qwen3.5-*__dev-n50__think-*.graded.jsonl`, `data/instances/questions.jsonl`, `data/generator/questions.py`, `data/generator/declines.py`.

## 1. Who gets what right

"Right" means the query returned the same rows as the gold query (the reference query) on the database copies, or the model declined when it should have.

| Model, thinking off | Answerable right (of 36) | Correct declines (of 14) |
|---|---|---|
| 0.8B | 17 | 1 |
| 2B | 20 | 1 |
| 4B | 34 | 10 |
| 9B | 34 | 14 |

With thinking on, the 4B gets 34 and 13, and the 9B gets 35 and 14.

How sure is "the 9B misses about 1 in 18"? With 2 misses in 36, the true miss rate could plausibly be anywhere from under 1% to about 19% (the 95% confidence interval, the range that would contain the true rate in 95 of 100 repeats of this test). With 0 missed declines in 14, the true miss rate could still be as high as about 23%. 50 questions cannot tell a 95% model from a 99% one.

### By shape, thinking off

"Shape" is the generator's label for the kind of SQL the gold query uses. Counts are questions right out of the number in that row.

| Shape (questions) | 0.8B | 2B | 4B | 9B |
|---|---|---|---|---|
| filter (8) | 6 | 7 | 8 | 8 |
| aggregate (3) | 2 | 2 | 3 | 3 |
| date_range (5) | 3 | 1 | 5 | 5 |
| join (8) | 5 | 6 | 8 | 7 |
| group_by (10) | 0 | 3 | 8 | 9 |
| subquery (5) | 1 | 1 | 5 | 5 |
| order_limit (0) | none drawn | none drawn | none drawn | none drawn |

The dev sample holds no `order_limit` questions (the "top 5 by X" kind), though they are 14% of the full question pool. The sampler draws by kind only, not by shape, so this was bad luck. It means the 4B and 9B have not been tested on sorting with a limit at all.

### By difficulty label, thinking off

The generator labels a question "hard" if it nests a query inside another, chains 2 joins, or joins and groups at once.

| Difficulty (questions) | 0.8B | 2B | 4B | 9B |
|---|---|---|---|---|
| easy (11) | 8 | 9 | 11 | 11 |
| medium (17) | 4 | 6 | 15 | 16 |
| hard (11) | 5 | 5 | 11 | 10 |

The "hard" label does not bite: the 4B got every hard question right, and both of its misses were medium. The 0.8B does better on hard than medium questions, which says the label tracks SQL length more than difficulty for a model.

### Questions to decline, thinking off

| Decline type (questions) | 0.8B | 2B | 4B | 9B |
|---|---|---|---|---|
| unanswerable: column hidden (3) | 0 | 0 | 3 | 3 |
| unanswerable: attribute never existed (2) | 0 | 0 | 2 | 2 |
| ambiguous: undefined metric (2) | 0 | 0 | 1 | 2 |
| ambiguous: vague word (3) | 0 | 0 | 0 | 3 |
| out of scope (4) | 1 | 1 | 4 | 4 |

### Where each size fails

- **0.8B and 2B** fail on basics. They write SQL that errors, break the output format, run out of tokens, and answer almost every question they should decline. Grouped questions are their worst answerable type (0 and 3 of 10). For them the set has plenty of room left.
- **4B** gets the SQL nearly all right. Its weak spot is judgment: it answered all 3 vague-word questions and 1 of 2 undefined-metric questions by inventing a cutoff. Thinking on fixes all 4 of those.
- **9B** fails nothing systematic. Its 2 misses are below.

## 2. The questions the bigger models got wrong

### 9B misses (thinking off)

**Path choice, a genuine error.** "Count the tracking scans whose parcel belongs to a facility whose city is 'Ontario'." The gold query goes scans to parcels to facilities. The schema also gives `tracking_scans` its own `facility_id` (where the scan happened), so there is a shorter route straight from scans to facilities. The 9B took the shortcut. So did the 9B with thinking on and the 4B with thinking on: 3 of the 4 bigger-model runs fell for it. The wording says "whose parcel belongs to", so the gold is right and the question is fair. This is the one real reasoning failure, and the generator made it by accident.

**Extra column, a grading rule, not a reasoning error.** "For which statuses is the average budget of clinical studies greater than 10,000,000?" The 9B returned the right statuses plus a second column holding the average. The checker requires the same number of columns as the gold, on purpose: in training, a model could add columns to cover several readings at once (`research/SPEC.md`, rule 3). The logic is right; the answer breaks the format the question asks for. The 9B with thinking on got it right, and the 4B with thinking on made the same slip on another question of the same template.

### 4B misses (thinking off)

- **WHERE instead of HAVING, a genuine error.** "For which business regions is the average headcount of departments greater than 200?" The 4B filtered single departments over 200 instead of averaging per region.
- **Dropped the grouping, a genuine error.** "Show the lowest loan fee of loans by loan purpose." The 4B returned one overall minimum and ignored "by loan purpose".

### Questions the 4B failed to decline (thinking off)

| Question | What the 4B did | My verdict |
|---|---|---|
| "Which airlines were founded recently?" | Took "recently" as within 5 years of the newest airline | Truly vague; model error |
| "Show the depots that were opened a long time ago." | Took it as over 10 years before today | Truly vague; model error |
| "List the employees with a low pay rate." | Took "low" as below the average | Truly vague; model error |
| "What are our top offices?" | Ranked by `deposits_total` | Ambiguous, but the label is incomplete |

The first 3 are clean: no cutoff is given and the model made one up. The 4th is a labeling weakness. The decline reason says "top" could mean cash-machine capacity or employee count, but the offices table also has `deposits_total`, the most obvious reading of all. The question is still ambiguous, now with 3 readings rather than 2, so declining remains correct. The 4B even wrote that the question was ambiguous, then answered anyway.

With thinking on, the 4B also answered one out-of-scope question: "Group the boarding stays into clusters based on their rate per night and number of nights." It grouped by the 2 raw values instead of declining. Clustering needs a statistical method, so the label is right.

None of the 4B or 9B failures traces to a wrong gold query.

## 3. What the generator makes, and what it leaves out

The full pool has 13,440 questions: 9,600 answerable and 3,840 to decline. Answerable questions split evenly across 7 shapes, about 1,370 each.

| Difficulty label | Answerable questions | Share |
|---|---|---|
| easy | 2,738 | 29% |
| medium | 4,383 | 46% |
| hard | 2,479 | 26% |

"Hard" here means 1 nested query, or 1 join plus a grouping, or a 2-join chain. Counting SQL features in the 9,600 gold queries:

- 2 or more joins: 238 (2.5%). No query has more than 2.
- A nested query: about 1,390 (14%), always one level deep.
- HAVING (a filter on groups): 482 (5%).
- Date functions: 525 (5%), all year-level or fixed-date cutoffs.
- Window functions (a rank or running total computed across rows without collapsing them), CASE, LEFT JOIN, NULL checks, UNION/EXCEPT/INTERSECT, and WITH: none. The filled copies hold no NULLs at all (`data/generator/README.md`).

By what the 9B can do, about 2.5% of the pool is hard, not 26%. The decline side is the same story: a column hidden, a made-up attribute, a vague word, or a request no query can serve. All 4 types are things the 9B declined every time.

## 4. A harder tier

"Correct by construction" below means the generator can build the gold query from the schema and the existing keep rules (the gold runs, returns rows on every copy, and every condition changes the answer) still catch mistakes, with no human check per question.

### Harder answerable templates

| Template | Example | Correct by construction? |
|---|---|---|
| Path choice: 2 routes to the same table | "Count scans whose parcel's facility is in Ontario", where scans also link to facilities directly | Yes. Add a keep rule: the wrong route must give a different answer on at least 2 copies |
| 3-hop join chains | "Total set length of performances at editions of festivals run by organizers in Austin" | Yes, read off the foreign keys. English gets long; check readability on a sample |
| Aggregate of an aggregate | "Average number of scans per parcel"; "facilities with more parcels than the average facility" | Yes, if the wording settles whether zero-count rows count. Make the other reading a near miss that must change the answer |
| Top 1 per group (a window rank) | "For each service level, the merchant with the most parcels" | Yes. Reuse the existing tie check inside each group |
| Running totals by period | "Cumulative depots opened by the end of each year" | Yes. Each period needs rows on every copy |
| Date arithmetic within a row or across a join | "Stays longer than 14 nights by check-in and check-out dates"; "average days from parcel creation to first scan" | Yes, with fixed dates only, never "today". Boundary planting needs a filler change, or the exemption averages already get |
| Month or quarter grouping | "Parcels created per month in 2023" | Yes, using `strftime`. Every month must have rows |
| Conditional ratios | "Fraction of parcels needing a signature, per service level" | Yes. The gold must multiply by 1.0, since SQLite integer division silently returns 0; the wording must say "fraction" or "percentage" |
| Both-or-neither sets | "Merchants with parcels at both 'express' and 'economy'"; "facilities with no scans in 2024" | Yes. A NOT IN or a 2-value HAVING; the existing drop-a-condition rule applies |
| NULL-aware logic | "Count parcels with no recorded declared value"; COUNT(*) versus COUNT(column) | Yes for the gold, but it first needs the filler to write NULLs into some columns, and every existing question rechecked. NOT IN against a subquery that holds a NULL returns nothing, a classic trap |

My pick for first: path choice. It is the only pattern that beat the 9B, and the generator already has the schema graph to find it.

### Harder questions to decline

| Template | Example | Correct by construction? |
|---|---|---|
| Time of day from a date-only column | "Scans after 5 p.m." when `scanned_date` is a DATE | Yes. The column type rules it out |
| No link between the tables | "Which merchants did employee X serve?" with no foreign-key path between them | Mostly. Text columns like `city` could act as an informal link, so exclude pairs that share one |
| Ambiguous join path | "Count scans linked to facilities in Ontario", where both routes are plausible | Mostly. Keep only when the 2 routes give different answers; the wording must stay truly neutral, so audit a sample |
| A column that exists but means something else | "Revenue per office" when the table has `deposits_total` | No. It needs a curated list of near-miss pairs, then human review |
| A metric with one tempting reading | "Top offices" when only 1 number column exists | No. It is arguable whether this is ambiguous; I would not train on it without review |
| Wrong level of detail | "Price of each line item" when only order totals exist | Partly. It needs the attribute list to know which level a fact lives at |

## 5. What I would do next

- Stratify the dev sample by shape, so `order_limit` and `out_of_scope/action` are tested at all.
- Fix the decline reason for "top offices" style questions, so it lists every number column a reader might pick.
- Build the path-choice and 3-hop templates first, because they reuse machinery the generator already has; then window ranks and date arithmetic.
- Re-run the 4B and 9B on a dev set of at least 200 questions before claiming the old tier is saturated. 50 questions show the ceiling is close, not that it is reached.
