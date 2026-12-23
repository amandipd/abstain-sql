# Are 5 filled copies enough?

The judge (`checker/testsuite.py`) pays +1 only when a model's SQL returns the same result as the gold query on all 5 filled copies of a database: the same tables, filled 5 times with different made-up rows. A wrong query can match on one set of rows by luck; more copies make that luck rarer. More copies also cost more: every judgement runs the query once per copy. I ran 2 experiments on 2026-12-11 to see whether 5 is enough.

**Short answer.** For mistakes that change what a query computes, such as the wrong column or the wrong aggregate, 5 copies are plenty: they miss 14 of 12,146 that 20 copies catch, about 0.1%. Across every kind I tried, 5 copies miss 599 of 16,839, about 3.6%, and 10 copies would halve that. The misses gather in 3 places: a cutoff nudged off its round number, repeated rows, and parents with no children. I chose 5 copies for the training reward and 20 for grading (see [the decision](#the-decision-this-informs)).

## Part 1: how much room to spare on the planted mistakes

[`margin.py`](margin.py) takes every planted mistake from the answer audit ([results/answer_audit.md](../../results/answer_audit.md)) and counts how many of the 5 copies expose it. A mistake caught by only 1 copy is caught with no room to spare: drop that copy and it slips through. From those counts I work out how many would slip through with only k copies, picked at random. Raw numbers: [`margin.json`](margin.json).

| Planted mistake | Mistakes | Caught by only 1 copy | Slip through with 1 copy | Slip through with 4 copies |
|---|---|---|---|---|
| A condition dropped | 7,690 | 0 | 3.9% | 0.0% |
| A sort reversed | 1,377 | 0 | 0.0% | 0.0% |
| An off-by-one boundary (`>` for `>=`, a `BETWEEN` end) | 3,797 | 1,056 (27.8%) | 41.7% | 5.6% |

All 3 kinds are caught by 5 copies every time, but partly by construction: Phase 1 drops any question whose planted mistakes the 5 copies cannot catch. The margin is the real finding. Dropped conditions and reversed sorts are caught by nearly every copy; off-by-one boundaries are often caught by just 1, the copy that happens to hold a row exactly on the cutoff. Boundary mistakes on averages stay the known exemption: 862 of 906 are caught by no copy.

## Part 2: fresh mistakes on 5 copies against 20

Part 1 cannot say whether 5 is enough for mistakes the keep rules never looked at. [`twenty.py`](twenty.py) builds copies 6 to 20 of every design with the filler's own seed recipe, so they are exactly the copies `fill --copies 20` would write, and writes 24,860 fresh wrong queries of 8 kinds from the 9,600 gold queries. Each runs on all 20 copies. I count a mistake as real when at least 1 of the 20 copies exposes it, then ask how many of those the first 5 copies miss. Raw numbers: [`twenty.json`](twenty.json).

| Kind of wrong query | Exposed by some of the 20 | Missed by copies 1 to 5 | Share missed |
|---|---|---|---|
| A number column swapped for another | 3,397 | 1 | 0.03% |
| MAX for MIN, SUM for AVG, or the reverse | 3,378 | 9 | 0.3% |
| A category value swapped for another | 2,662 | 0 | 0% |
| A date's year moved by 1 | 1,332 | 4 | 0.3% |
| `LIMIT N` made `N + 1` | 1,377 | 0 | 0% |
| A cutoff nudged: 3,000 made 3,001, 2,999, or 5% higher | 4,261 | 401 | 9.4% |
| `DISTINCT` added or removed | 423 | 175 | 41.4% |
| `JOIN` made `LEFT JOIN` | 9 | 9 | 100% |
| All kinds | 16,839 | 599 | 3.6% |

The curve has not flattened at 5. Of the 16,839 exposed mistakes, the first copy alone misses 16.0%, 3 copies miss 6.7%, 5 miss 3.6%, 10 miss 1.8%, and 15 miss 0.8%.

8,021 of the wrong queries gave the gold's answer on all 20 copies. Nearly all are not wrong at all: 5,076 add `DISTINCT` to a result with no repeated rows, 1,746 turn `JOIN` into `LEFT JOIN` where every row has a match, and 1,156 nudge a cutoff where no row sits in between.

One trap I caught in my own test. Phase 1 rules out ties in a "top N" answer on copies 1 to 5 only. On an extra copy, 2 departments can tie for "most rooms", and a right answer that names the other one would look like a catch. A first run counted 132 such false catches among the `LEFT JOIN` queries alone. The final run skips, for each sorted question, any copy where 2 opposite tie-breaks give different answers: 758 copies, none of them among copies 1 to 5.

## Why the misses gather where they do

- **Nudged cutoffs.** A copy exposes `> 3001` written for `> 3000` only if some row holds exactly 3,001. Tables hold 3 to 300 rows, so a given value rarely appears. The filler plants the round cutoffs questions use, which protects the exact boundary (Part 1), not a value next to it. A model copies the number from the question, so this mistake is less likely than the others, but a typo or a unit slip would land here.
- **Repeated rows.** Adding `DISTINCT` changes an answer only on a copy where the gold result repeats a row, which depends on the luck of the fill. This kind is also partly a wording question: whether "list the cities" means with or without repeats. Rule 1 counts repeats, so the question's wording must settle it.
- **Parents with no children.** `LEFT JOIN` differs from `JOIN` only when a parent row, such as a department, has no child rows, such as rooms. The filler links every child to a parent and rarely leaves a parent empty.

## Limits

- The extra copies come from the same filler, so the test measures luck within the filler's own kind of data, not mistakes that no filling of this kind would expose.
- The wrong queries are written by rule, not by a model. The real test reruns Part 2 on the model's own answers after the zero-shot run in plan step 3.2, which costs nothing extra.
- "Exposed by some of the 20" is not proof a query is wrong everywhere, and "same on all 20" is not proof it is right.

## The decision this informs

How many copies should the judge use, and where? The options, with my reading of the evidence:

1. **Keep 5 everywhere** and report the measured leftover miss rate in the paper: about 0.1% for mistakes that change what a query computes, about 3.6% across every kind tried.
2. **Use 10 copies everywhere.** It halves the misses at about twice the judging time (about 2 ms to about 4 ms per answer, small next to generation). Phase 1's keep rules would rerun on 10 copies, so the question set would shift slightly.
3. **Use 5 for the training reward and 20 for calibration and test.** The reward stays cheap and slightly noisy, while the numbers the guarantee rests on use the strictest judge. Copies 6 to 20 would need Phase 1's tie and unique-name checks before they grade anything.
4. **Fix the filler's blind spots** whichever option is chosen: leave some parent rows without children, and plant values just beside each round cutoff.

**Decided 2026-12-11: option 3.** The training reward judges on copies 1 to 5; calibration, test, and every reported number are judged on copies 1 to 20, each question on the copies where its gold answer is well defined (`data/generator/eval_copies.py`, [results/decisions.md](../../../results/decisions.md)). Option 4, fixing the filler's blind spots, stays open.
