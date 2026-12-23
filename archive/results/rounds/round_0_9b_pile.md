# The 9B repair: the candidate pile (plan steps 7A.2 and 7A.3)

The 9B's first round 0 moved its dev score by −0.3. It taught the model almost nothing: in 75% of its training groups all 8 answers scored the same, because the untrained 9B got 2,468 of 3,200 answerable training questions right on every sample. Its biggest miss on dev is one skill. It answers 57 of the 61 questions where a plain word fits 2 columns ("List the 3 clinical studies with the highest enrollment." over actual_enrollment and target_enrollment) when it should decline them. In the first filter run it declined 98 of the 137 such training questions on none of its 8 samples, so those questions carried no signal either.

So the repair trains only on questions the 9B gets right on 1 to 7 of 8 samples, answerable and decline alike, with none of the 1,653 always-right anchors the first run used. This report covers the pile those questions come from. The GPU sampling and the filter come next.

## Where the questions come from

| Source | Questions | Status |
|---|---:|---|
| Round 0's training questions already in the 9B's band | 1,117 | done: 725 answerable, 392 to decline |
| Round 1's harder candidates, never sampled from the 9B | 3,814 | to sample |
| New answerable families (`r9_answerable.py`) | 2,560 | to sample |
| New decline pairs and their twins (`r9_declines.py`) | 2,598 | to sample |

The first row needed no GPU. I re-graded the first filter run's 35,840 samples with the filter's new `--filter-declines` option, which applies the 1-to-7 band to questions to decline too, "right" meaning declined. Its report is [round_0_9b_repair_round0.md](round_0_9b_repair_round0.md). Of round 0's 1,280 questions to decline, 392 stay in the band; 725 the 9B always declines and 163 it never declines. Only 39 of the 137 column questions stay.

The other 3 rows make up `data/rounds/round_0_9b/candidates.jsonl`, 8,972 questions on the 160 training designs. The same new families on the 80 dev designs make `probe_dev.jsonl`, 2,700 questions that are never trained on; they show family by family whether the repair moved what it aimed at.

## The new families

All are code templates, SQL first, built the way round 1's are (`data/generator/hard_common.py`): every round-0 keep rule, planted mistakes the reward's checker must mark wrong on copies 1 to 5, and no text or query repeated from round 0 or round 1.

Answerable, 2,560 questions, 16 on every training design:

| Family | Questions | What it asks |
|---|---:|---|
| r9_avg_of_counts | 277 | the average number of children per parent, parents with none counted as 0 |
| r9_share | 285 | the percentage of rows meeting a condition, with integer division planted as a mistake |
| r9_by_year, r9_by_month | 546 | counts or totals per calendar year or month of a date |
| r9_days_between | 188 | rows whose 2 dates lie more than N days apart, with julianday |
| r9_both, r9_neither | 470 | parents with children meeting 2 conditions, or neither |
| r9_above_group_avg | 285 | rows above the average of their own group |
| r9_nth_highest | 239 | the 2nd or 3rd highest, overall or in each group, with no tie at the named ranks |
| r9_count_distinct | 270 | how many distinct parents or values among filtered rows |

To decline, each with an answerable twin that states the missing piece:

| Family | Pairs | Kind | Example |
|---|---:|---|---|
| r9_column_pair | 819 | ambiguous, `ambiguous_column` | "Which loan products have an amount under 1,400,000?" over min_amount and max_amount; the twin says "maximum amount" |
| r9_action_pair | 480 | out of scope, `action` | "Please lock the loans whose loan amount is greater than 8,000 so that nobody can edit them."; the twin asks for their number |

Round 1 asked about column pairs in 6 frames. The new family adds 10 more, such as the value of each row, an average over the table, a sort of every row, and a category filter with a top 3, because the dev questions the 9B misses come in those frames ("What is the date of each merchant?"). No design has 2 text columns a plain word could mean, so every pair is 2 dates or 2 numbers.

## How I checked it

- **The reward handles it.** I fed 400 random new questions' right answers (the gold query, or a decline) through the real grader on training copies 1 to 5: all 400 earned +1.
- **Grading copies.** Every new answerable question has extra grading copies for dev, 19.2 on average. Copies 6 to 20 are dropped for a question that sorts every row with no LIMIT, and wherever a tie touches the rank a "2nd highest" question names, since ties there are ruled out only on copies 1 to 5.
- **Tests.** 47 new tests across the 2 families, the pile builder and the filter option; the full suite passes (1,263 tests).
- **Read-throughs.** Each family's builder read its own samples and fixed what it found: unit tags inside questions, "highest" over a minimum and a maximum, parts that add up to a whole, a table that owns its date, and year answers that came back as text without saying so (each such question now names the format, "4-digit text, such as '2021'").
- **An independent review** of 40 answerable questions and 20 pairs, every gold query run on copy 1, found no wrong gold answer and no answerable question with a second fair reading. 38 of the 40 answerable questions were fine and 2 read awkwardly. All 10 action pairs were fine. 7 of 10 column pairs were fine; 3 were borderline, below.

## Known limits

- **Some column pairs lean toward one column.** Plain "price" beside list_price and discount_price leans toward the list price, and "dated" beside earned_date and expiry_date leans toward the earned date. I kept them: round 0's dev questions label the same cases ambiguous, the frontier models decline them, and in every reviewed case the 2 readings give different answers. The cost is that training may nudge the 9B to decline plain "price" questions on such tables. The dev probe will show it.
- **Some day-gap questions read oddly.** r9_days_between pairs any 2 dates of a table, so it can ask for a planned date more than 365 days after the completed date. Each has one reading.
- **Exact day cutoffs are not checked.** "More than N days" is not boundary-tested, so `>=` grades as right there, as it does for averages in round 0.
- **Some families may still be easy for the 9B,** such as counts by year. The filter will drop those.

## Next

1. **Sample the pile with the untrained 9B:** 8 answers per question, thinking off, temperature 1.0, 512 tokens, about 72,000 answers. At the first run's speed of about 33 minutes for 35,840, that is about 66 minutes of A100 time, about $1.20.
2. **Filter both ends** with `train.difficulty_filter --questions data/rounds/round_0_9b/candidates.jsonl --filter-declines`, then join the kept questions with the 1,117 from round 0 (`python -m data.generator.round_0_9b --mix ...`), at 65% to 70% answerable.
3. **Train** `train/configs/round0_9b_repair_c1.yaml` for 300 steps at c = 1 (about 5.5 hours, about $6), then score on the 2,240 dev questions and the probe. It counts as a fair test only if fewer than 55% of training groups have all 8 answers scoring the same.
