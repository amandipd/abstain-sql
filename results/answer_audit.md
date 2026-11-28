# Answer audit (Phase 1 quality check)

I checked whether each question's English and its gold SQL really match, in 2 independent ways, on 2026-11-27. No gold answer turned out wrong. The audits did find 4 weaknesses, ranked below, that let a careless model score points it should not, or mark a reasonable answer wrong; each has a fix.

Everything here is rebuilt by `uv run python -m data.generator.audit prepare` and `compare`; the inputs, answers, and verdicts are in [audit/](audit/).

## 1. The differential audit: 200 of 200 agree

4 independent writers saw only the schema and the English question for 200 random answerable questions, about 29 of each of the 7 shapes, and wrote their own SQL without seeing the gold. Run on all 5 filled copies, **all 200 matched the gold's results on every copy**. With 200 of 200, the error rate of the gold answers is at most about 1.5% (95% confidence, the "rule of 3": 3 ÷ 200).

The writers worked independently. Their SQL was word for word the gold's only where a question has one natural form (29 of 29 aggregates and filters); for joins it matched in 0 of 28, written in their own style (table aliases, `NOT EXISTS` instead of `NOT IN`), yet the results agreed. 5 answers used different comparisons from the gold and still matched, and all 5 were truly equivalent: "in 2022" written as a date range instead of `strftime('%Y', ...) = '2022'`.

## 2. The template audit: 0 wrong across 46 templates

A reviewer read 2 examples of every template, 92 questions, writing the expected SQL before reading the gold, and judged the questions to decline from the schema the model sees.

| Verdict | Questions | Meaning |
|---|---|---|
| Pass | 69 | Correct and clear |
| Minor | 23 | Correct answer, awkward or slightly unclear wording |
| Fail | 0 | Wrong gold, a second reading with a different answer, or a decline that is answerable |

Every question to decline really should be declined.

## 3. How sensitive the 5-copy check is

To test the check itself, I planted mistakes in gold queries and counted how often the 5 copies exposed them.

| Planted mistake | Caught |
|---|---|
| Drop the WHERE condition | 102 of 102 |
| Reverse a sort (DESC to ASC) | 25 of 25 |
| `>` written as `>=` | 18 of 48 |
| `<` written as `<=` | 8 of 28 |

Off-by-one comparisons mostly slip through: the copies rarely hold a value exactly equal to a cutoff, so "more than 5,000" and "at least 5,000" return the same rows.

## Weaknesses and fixes, most serious first

1. **Off-by-one comparisons go undetected (50 of 76 planted).** A model that writes `>=` for "more than" would be scored correct. Plan step 2.5 already requires the checker to reject such near misses. Fix: have the filler put round values (the kind questions use as cutoffs) into the copies, and require at build time that the strict and inclusive versions of every comparison give different answers on at least 1 copy.
2. **"For each" questions drop empty groups (3 templates, 736 questions).** In `group_by/count_where`, `join/group_agg`, and `join/group_count`, "for each X" is answered with an inner join or a filter, so a group with no matching rows vanishes. A model that lists every group, with 0 for the empty ones, is marked wrong, and on most copies at least one group is empty. The blind writers all chose the same reading as the gold, but the other reading is reasonable. Fix: keep only questions where listing empty groups would not change the answer on any copy, or word them "for each X that has at least one ...".
3. **42 questions have the same answer on all 5 copies (0.4%).** Mostly totals over tiny lookup tables. A model that guesses a constant would pass. Fix: require the gold answer to differ on at least 2 copies.
4. **Wording.** Column names pasted in as nouns cause most of the minor verdicts, across 11 templates ("whose vehicles affected is", "largest founded year"); one template calls people "it"; one forecast template asks about a standing figure (a monthly budget). The meaning is clear in every case. Fix: adjust those templates; the plan's optional paraphrase step (version 1) could smooth the rest.

None of these changes a gold answer. Fixes 1–3 tighten what counts as correct; fix 4 is polish.
