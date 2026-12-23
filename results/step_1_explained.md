# Step 1 results, in plain words (22 December 2026)

**In short:** I now have a test that my models have never seen, and a grader that marks it correctly. The test's official answers are mostly right. The one weak spot is that some wrong answers still pass by luck. No model of mine has taken the test yet, so this page says nothing about how good they are.

## Why I needed a new test

I wrote my old test questions myself, and their wording gave the answer away. A simple program that reads only the wording, never the database, helped the untrained 4B model score 85.0. My best trained 4B scored 87.0, which is a tie. So the old test could not show whether training taught a real skill.

The new test uses questions other people wrote: 2 public sets called TrustSQL and ABISS.

## What the test looks like

A model sees a question and the database's layout, which is its list of tables and columns. It either writes a database query (SQL) or says "I don't know".

| Question | Database | Right reply |
|---|---|---|
| "What are the airports in the WESTCHESTER COUNTY area?" | flights | a query; the database lists the airport HPN |
| "What are the courses conducted offline?" | courses | "I don't know"; nothing says if a course is online or offline |

There are 9,241 questions in 3 groups:

- **3,886 for the next step:** TrustSQL's flights, courses and hospital questions. Half should get "I don't know".
- **4,301 as a second test:** ABISS, which also has vague questions. About 87% should get "I don't know".
- **1,054 locked away for the final exam:** TrustSQL's mixed-topic questions, on 10 other databases.

## Result 1: the grader works

The grader runs the model's query and the official query, then compares what comes back. I tested it with replies whose mark I already knew:

- The official reply to every question. All 9,241 passed.
- The opposite reply to every question, such as "I don't know" where there is an answer. None passed.

TrustSQL has its own grader too. It rejects 32 of its own official answers, 28 of them because of a bug with quotation marks. I use mine for the pass mark and show theirs beside it.

## Result 2: some wrong answers pass by luck

Suppose a question asks for Delta flights from Boston to Philadelphia, and the model forgets the "Delta" part. If only Delta flies that route, the wrong query returns the right flights.

To catch this, I made 12 extra copies of each database with random rows deleted. A reply has to be right on every copy that suits the question. Then I planted small mistakes in official queries and counted how many still passed:

| Questions | Mistakes that passed before | With the extra copies |
|---|---|---|
| Flights | about 13 in 100 | about 10 in 100 |
| Courses | about 21 in 100 | about 15 in 100 |
| Hospital | about 18 in 100 | about 14 in 100 |

The copies help less than I hoped. In the Delta example, deleting rows never adds another airline, so the mistake stays hidden. I accept this and report it, because every model faces the same grader. These are mistakes I planted, so a real model's rate could be different.

## Result 3: the official answers are mostly right

I took 100 random questions and had them answered again without looking at the official replies. Claude agents answered all 100, and I answered 30.

- **"Answer" or "I don't know":** the agents agreed with TrustSQL on 99 of 100. The other one is debatable: it asks for the total billing amount for patients with diabetes, and the database holds costs, which are not quite the same thing.
- **The official queries:** about 2 of the 51 answerable ones look wrong. One misses a matching course, and one picks a single winner from a tie.
- **My own answers:** I agreed with TrustSQL on 20 of 30. I changed 4 more after hearing what TrustSQL says, so only the 20 counts as independent.

2 cautions: I skipped the SQL, so the check on the queries rests on the agents alone. And the agents are all Claude, so they could share a blind spot.

## What I changed because of this

- **House rules.** TrustSQL has habits its questions never mention, such as listing a course by department and number. Every model now gets a short list of them.
- **A forgiving score.** It accepts a right answer that comes with extra columns. I report it beside the strict score, which is the one that decides.
- **No questions dropped.** Every question counts for every model, and I report the error rates beside the scores.

## What is left

- **Asking the questions in a different order,** to check that one question does not affect the next. This needs a model, so it runs first in step 2.
- **Checking 100 of the locked questions,** right before the final exam.

**Next is step 2:** the untrained and trained 2B and 4B take this test, for about $9. All 3 repeats of the trained 4B have to beat the untrained 4B on TrustSQL by more than luck, and none may do worse on ABISS by more than luck. If that happens, the training taught something real.

The full numbers are in [the detailed report](outside_test.md), and the steps ahead are in [the plan](../plan.md).
