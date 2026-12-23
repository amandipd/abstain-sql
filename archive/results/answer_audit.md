# Answer audit (Phase 1 quality check)

I checked whether each question's English and its gold SQL really match, in 2 independent ways, on 2026-11-27. No gold answer turned out wrong. The audits did find 4 weaknesses that let a careless model score points it should not, or marked a reasonable answer wrong. I fixed all 4 on 2026-11-29 (section 4): the 5-copy check now catches all 3,797 planted boundary mistakes on columns, dates, counts, and date windows, against 900 of 3,985 before, and only comparisons on averages stay exempt.

Everything here is rebuilt by `uv run python -m data.generator.audit prepare`, `compare`, and `sensitivity --label <name>`; the inputs, answers, verdicts, and counts are in [audit/](audit/).

## 1. The differential audit: 200 of 200 agree

4 independent writers saw only the schema and the English question for 200 random answerable questions, about 29 of each of the 7 shapes, and wrote their own SQL without seeing the gold. Run on all 5 filled copies, **all 200 matched the gold's results on every copy**. With 200 of 200, the error rate of the gold answers is at most about 1.5% (95% confidence, the "rule of 3": 3 ÷ 200).

The writers worked independently. Their SQL was word for word the gold's only where a question has one natural form (29 of 29 aggregates and filters); for joins it matched in 0 of 28, written in their own style (table aliases, `NOT EXISTS` instead of `NOT IN`), yet the results agreed. 5 answers used different comparisons from the gold and still matched, and all 5 were truly equivalent: "in 2022" written as a date range instead of `strftime('%Y', ...) = '2022'`.

This audit ran on the build before the fixes (commit `78d0729` rebuilds it). The fixes change which questions are kept and how they are worded, not how any gold query is written, so the result carries over. I also re-scored the same 200 answers on the rebuilt copies, which now hold rows on every cutoff, so a writer's off-by-one comparison would show: 199 of 200 agree. The 1 difference is not a wrong answer but a tie: on 1 copy, 2 depots have 8 fleet units each, so "which depot has the most fleet units?" has 2 right answers. The rebuilt question set drops that question for exactly this reason. `audit/differential_summary.json` holds the re-scored counts.

## 2. The template audit: 0 wrong across 46 templates

A reviewer read 2 examples of every template, 92 questions, writing the expected SQL before reading the gold, and judged the questions to decline from the schema the model sees.

| Verdict | Questions | Meaning |
|---|---|---|
| Pass | 69 | Correct and clear |
| Minor | 23 | Correct answer, awkward or slightly unclear wording |
| Fail | 0 | Wrong gold, a second reading with a different answer, or a decline that is answerable |

Every question to decline really should be declined.

## 3. How sensitive the 5-copy check is

To test the check itself, I planted mistakes in every answerable gold query, one at a time, and counted how often the 5 copies exposed them. A mistake counts as caught when its result differs from the gold's on at least 1 copy, since a model's answer must match on all 5.

| Planted mistake | Caught before the fixes | Caught after |
|---|---|---|
| Drop one WHERE or HAVING condition | 7,841 of 7,841 | 7,690 of 7,690 |
| Reverse a sort (DESC for ASC) | 1,377 of 1,377 | 1,377 of 1,377 |
| Swap `>` and `>=`, or `<` and `<=`, on a number column | 584 of 2,324 (25%) | 2,191 of 2,191 |
| The same swap on a date column | 40 of 348 (11%) | 296 of 296 |
| The same swap on a count (`HAVING COUNT(*) > 5`) | 168 of 251 (67%) | 232 of 232 |
| Make one end of a date window (`BETWEEN`, which includes both ends) exclusive | 108 of 1,062 (10%) | 1,078 of 1,078 |
| The same swap on an average, or against a subquery (exempt) | 30 of 871 | 44 of 906 |

The 2 columns count different question sets, because the rebuild replaced some questions; each holds 9,600 answerable questions. Before the fixes, boundary mistakes mostly slipped through: the copies rarely held a value exactly equal to a cutoff, so "more than 5,000" and "at least 5,000" returned the same rows. The counts are in `audit/sensitivity_before.json` and `audit/sensitivity_after.json`.

Averages and comparisons with a subquery stay exempt. An average such as 3,127.46 rarely lands exactly on a round cutoff such as 3,000, so "an average above 3,000" and "an average of at least 3,000" usually give the same answer on every copy; no single planted row moves a group's average onto the cutoff. The same holds for a value compared with a computed average. Requiring a difference there would drop about 6 in 7 `having_avg` questions, so I left them in and state the gap: a model that confuses the two readings on an average is scored correct, and the readings differ only when an average hits the cutoff exactly.

## 4. The 4 fixes (2026-11-29)

### Fix 1: boundary mistakes are now caught

The filler now plants, in 1 row of each copy, every round cutoff a question can compare a number column with (`questions.number_cutoffs`), and moves about 30% of dates onto January 1 or December 31. Date windows now run over whole years ("from January 1, 2003 through December 31, 2024") rather than whole months, so their ends fall on those planted dates. The build then drops any question where moving one boundary by one step leaves the answer the same on all 5 copies: `>` for `>=` and back, `<` for `<=` and back, on a column or a count, and either end of a date window made exclusive. Section 3 shows the result.

An independent review of the change caught 2 problems before the rebuild, both fixed. Planting each cutoff twice tied the top values of "top 5" lists, which cut `order_limit/top` from 256 questions to 98; I plant once. Month-long date windows rarely had a row on both end dates, which cut `date_range/between_list` from 237 to 75; whole-year windows bring it back to 215.

The cost is a shift in the question mix, not in its size: still 9,600 answerable questions and about 1,370 of each shape. Templates whose cutoff sits behind a second filter lose the most, because a single planted row must also pass that filter: `date_range/cutoff_where` fell from 227 to 167 and `aggregate/distinct` from 415 to 356, while templates with no boundary grew to fill the space.

### Fix 2: "for each" questions say to leave out empty groups

In `group_by/count_where`, `join/group_count`, and `join/group_agg`, the gold query leaves out a group with no matching rows, but "for each X" also reads as "list every X, with 0 for the empty ones". The questions now pin the gold's reading:

- "For each status, how many policies have a premium greater than 4,000? Leave out any status with none."
- "How many injury reports are there for each player birth country? Skip any player birth country with none."
- "For each venue type that has any concerts, what is the total base ticket price of its concerts?"

### Fix 3: every answer differs between copies

The build now drops any question whose answer is the same on all 5 copies, since a model that guessed that constant would pass. Before, 42 questions had one answer everywhere, mostly totals over tiny lookup tables; the test suite now checks that none remain.

### Fix 4: wording

Column names no longer appear pasted in as nouns. A helper (`num_words`) turns each of the 1,252 number column names in the templates into a noun phrase, and a test checks every one: counts read "number of" or keep their plural, units go in brackets, and calendar years read "year founded", with earliest and latest for their minimum and maximum. About 70 names no rule handles have a fixed phrase ("floor area (square feet)"). Scores, prices, and rates read highest and lowest rather than largest; people are "their", not "its"; 25 category names that cannot be counted gain a noun ("management type"); and plurals such as "lines of business" and "pet species" come out right.

- "recall campaigns whose vehicles affected is above 1,000,000" → "recall campaigns with more than 1,000,000 vehicles affected"
- "a work whose pages are below 800" → "a work with fewer than 800 pages"
- "the aircraft maker with the largest founded year" → "the aircraft maker with the latest year founded"
- "Which 3 borrowers have the largest FICO score?" → "Which 3 borrowers have the highest FICO scores?"
- "Which member has the most rides? Give its first and last name." → "... Give their first and last name."
- "Which countries of reserves have an average extent (square km) greater than 3,000?" → "For which countries is the average extent (square km) of reserves greater than 3,000?"

2 kinds of question are gone rather than reworded. Totals of a per-row limit or average (adding up `max_guests` or `average_engaged_seconds`) have no clear meaning, so the build no longer writes them. Forecast declines now ask only about amounts tied to dated events, such as the cost of veterinary cases next quarter, never a standing figure such as a monthly budget, where today's total is a fair answer.

The wording changes touch no gold query: generating every candidate query for all 480 designs before and after gave 319,650 identical SQL strings. Some phrasing is still stiff but clear ("the most total acres", "the 3 highest values of the test cost"); the plan's optional paraphrase step (version 1) could smooth it.

## What the fixes changed in the data

The build still writes 13,440 questions: 9,600 answerable, about 1,370 of each of the 7 shapes, and all 46 templates. The mix inside each shape moved. Templates with a boundary that a single planted row struggles to reach lost questions, and templates with none gained:

- `date_range/cutoff_where` 227 → 167, `aggregate/distinct` 415 → 356, `filter/count2` 403 → 377, `date_range/between_list` 237 → 215, `group_by/having_count` 251 → 232
- `date_range/year_count` 243 → 278, `aggregate/agg` 474 → 509, `date_range/between_count` 294 → 324

All 148 tests pass, including new ones that check every kept question has an answer that varies across copies and a boundary that matters.
