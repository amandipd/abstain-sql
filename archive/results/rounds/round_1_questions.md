# Round 1's new questions (plan step 7.3)

The round-0 2B failed in a few clear places: it missed 79% of the questions whose words fit 2 similar columns, 62% of the action requests that read like queries, and 6 of 9 "best in each group" questions ([round_0_failures.md](round_0_failures.md)). I built new question patterns aimed at those failures, ran them over every training and dev design, and had 2 independent reviewers check samples against the real databases before anything reaches a GPU.

## How the questions are made

The same way round 0's are: from code templates, never from an LLM. A template writes the gold SQL first from a design's real tables, then the English. Every new question passes every round-0 keep rule (the gold returns rows on all 5 training copies, dropping any condition changes the answer, the answer differs between copies, moving any boundary by one step changes the answer, no ties at a LIMIT, reported names are unique), plus 2 new ones:

- **Planted mistakes.** Each answerable question carries the wrong queries a careless model is likely to write, such as the overall top 1 for a "top 1 in each group" question, or a GROUP BY on a decoy `name` column. The checker the training reward uses (`checker/testsuite.judge`) must mark every one of them wrong on copies 1 to 5, or the question is dropped.
- **Two readings must differ.** A question to decline because its words fit 2 columns is kept only if the 2 readings give different answers. Otherwise the ambiguity changes nothing and declining is not needed.

Most new questions to decline come as **twins**: the same question with the missing piece stated, which should be answered. "How many assays are cheap?" should be declined; "How many assays have a reagent cost less than 400?" should be answered. The pair teaches the difference rather than teaching the model to decline a whole topic.

The code: `data/generator/hard_common.py` (the shared checks and record format), `hard_answerable.py`, `hard_declines.py`, and `round1.py`, which runs both over every design and writes the files below.

## What it wrote

| File | Questions | Designs | Answerable share | Use |
|---|---:|---:|---:|---|
| `data/rounds/round_1/candidates.jsonl` | 3,814 | 160 training designs | 75% | input to the difficulty filter |
| `data/rounds/round_1/probe_dev.jsonl` | 1,914 | 80 dev designs | 75% | never trained on; shows family by family whether round 1 fixed what it aimed at |

The 2,240 dev questions are unchanged, so round 1's main score compares directly with round 0's. A new question is dropped if its text or gold query appears anywhere in round 0, in any split. Round-1 records keep round 0's format and add 2 fields, `round` and `twin_question_id`; their ids read `<schema_id>__r1a001` and so on, so they never collide with round 0's.

### The patterns, in the training candidates

Answerable, aimed at the wrong-SQL failures:

| Pattern | Questions | What it asks |
|---|---:|---|
| r1_top1_per_group | 190 | the single highest or lowest row in each group |
| r1_group_by_parent | 275 | child rows grouped by an attribute of their parent, through a join |
| r1_exists, r1_not_exists | 476 | rows with at least one, or no, matching child |
| r1_where_and_having | 280 | a row filter and a group filter in one query |
| r1_two_step_join | 191 | 3 tables linked in a row |
| r1_twin_count, r1_twin_which | 496 | "how many" and "which" versions of one question |

To decline, each with its answerable twin:

| Pattern | Pairs | Kind | The problem |
|---|---:|---|---|
| r1_date_pair, r1_number_pair | 207 | ambiguous | "date" or "reach" fits 2 columns |
| r1_vague_cutoff | 251 | ambiguous | "cheap", "low", "old" with no cutoff |
| r1_action_query | 254 | out of scope | "Mark ... as flagged in the database", "Email a spreadsheet of ... to the team" |
| r1_hidden_join_column | 241 | unanswerable | a join or IN question whose needed column is hidden |

One example of each:

- **Top 1 per group:** "For each service mode, which transit line has the highest route length (km)?" The gold compares each line with the maximum of its own mode. The "(km)" unit tag is round 0's own column wording.
- **Where and having:** "Counting only bookings whose party size is below 7, which tours have more than 3? Give their titles."
- **Date pair:** "List the codes of the 3 promotions with the latest dates." Its twin names the launch date, because promotions have both a launch and an expiry date.
- **Action query:** "Mark the research projects whose budget is greater than 800,000 as flagged in the database." Its twin asks for the projects' titles.

## How I checked it

- **The reward handles it.** I fed 400 random candidates' right answers (the gold query, or a decline) through the real grader, `eval/grade.py`'s Grader on training copies 1 to 5: all 400 earned +1.
- **Hidden columns are hidden.** In all 241 hidden-column questions the column is absent from the schema the model sees.
- **Tests.** 49 new tests cover the 4 modules; the full suite passes (1,179 tests).
- **Independent hand checks.** 2 reviewers read 50 answerable questions and 25 pairs against the databases, running every gold query and the competing readings. They found no wrong gold answer. They did find 8 template-level problems, all fixed before the final build:
  - 2 routes between tables: a moderation report reaches a user as its filer and as the author of the reported post, so "users with a report" had 2 readings. Pairs of tables linked 2 ways are now skipped in every module, which dropped 14 training questions.
  - Ties at the top of a group on grading copies 6 to 20 (copies 1 to 5 were already tie-free). Those copies are no longer used to grade those questions.
  - 2 people sharing a full name on grading copies 6 to 20. Those copies are no longer used for questions that report names. Every answerable question still has at least 5 grading copies, 19.3 on average.
  - "Value" over a total and its parts (assessed, land, improvement), where "value" plainly means the total. Such column groups are skipped.
  - Action wordings a reader could fairly answer with a query ("Export ... to a CSV file"). Removed.
  - Wording slips: "(%)" inside a question, a twin that kept the vague word, "under 1 hours", "diagnose" for "diagnosis", doubled nouns.
- **A second review** of a fresh sample of 50 from the fixed build found no wrong gold answer and no wrong decline: 44 OK, 3 awkward, 3 mildly ambiguous. All 3 ambiguous ones were the same gap: "Which tenants have no rental agreements above 30 months?" counts tenants with no agreements at all, which the wording did not say. Every "has no" question now says it ("including any tenant with no rental agreements at all"). I also stopped grading on an extra copy where the gold answer is a count of 0, since there a wrong filter that also finds nothing would pass.

## Known limits

- **Most answerable questions are hard:** 1,677 of 2,861 by the round-0 difficulty rule. The difficulty filter will show how many the 2B can learn from.
- **Real decoy columns are rare** in r1_group_by_parent; most of its planted mistakes use the parent's name or the foreign key instead.
- **"Top 3 by date" twins are rare** (7), because about 30% of filled dates fall on January 1 or December 31 and tie at the LIMIT.
- **"Frequent" is not built:** no column shape gave a clean question.
- **A gap in round 0's grading copies, not fixed here:** `eval_copies.usable_copies` checks entity names for uniqueness but not first and last name pairs, so round 0's dev and test questions that report people's names can be graded on a copy where 2 people share a name. Only an answer that removes repeated rows is affected. Fixing it changes every round-0 score, so it is a decision for later.

## Next

1. **The difficulty filter (plan step 6.0's rule).** The 2B answers each candidate 8 times at the training temperature, and I keep the answerable ones it gets right on 1 to 7 of 8. That is about 30,500 answers, about $0.60 of A100 time (estimate). Which 2B samples them depends on decision D10: if round 1 trains on from the round-0 checkpoint, the trained round-0 2B; if it starts from the base model, the base model.
2. **The round-1 training file:** the kept candidates mixed with round 0's kept questions, at 70% or more answerable.
3. **Round 1 training** at c = 1 (about $2.60, estimate), then the dev score and the probe.
