# The outside test: what I built and how far to trust it (step 1, 22 December 2026)

I needed a test that none of my own questions could leak into. TrustSQL and ABISS are 2 public benchmarks written by other people, and both mark some questions as ones to answer with "I don't know". This page records what I built from them and what the checks found. No model of mine has answered any of it yet.

## The questions

| Part | Questions | Answerable | Databases | Used in |
|---|---|---|---|---|
| Flights (ATIS) | 952 | 476 | 1 | step 2 |
| Courses (Advising) | 1,066 | 533 | 1 | step 2 |
| Hospital (EHRSQL) | 1,868 | 934 | 1 | step 2 |
| Mixed topics (Spider), sealed | 1,054 | 527 | 10 | step 6 only |
| ABISS | 4,301 | 546 | 22 | steps 2 and 6 |

ABISS holds 5,855 records. I keep only the first question of each chat and count each vague question once, which leaves 4,301.

Each question comes in 2 versions. "Plain" shows the bare layout, as in training. "Helped" adds sample values from the database, and house rules on TrustSQL's questions. The pass mark reads "helped".

## The grader

I fed it every official reply, then the opposite of every official reply: "I don't know" where there is an answer, and a query where there is none. All 9,241 questions got the right verdict both ways, on every copy of each database.

TrustSQL's own scorer, which I report beside mine, rejects 32 of its own official queries: 28 on Spider and 4 on flights. On Spider the cause is 1 line that swaps double quotes for single ones. When a query has 2 quoted strings, it damages everything between them. The line is in TrustSQL's published code, so on Spider their scorer will fail some right answers.

## Lucky passes

A wrong query can return the right rows by accident. I wrote 12 extra copies of each database with random rows deleted, and a reply has to match the official query on every copy that suits the question. Then I planted mistakes in official queries, such as a condition removed or a sort flipped, and counted the ones still judged correct.

| Part | Original database only | With the copies |
|---|---|---|
| Flights | 12.7% | 9.8% |
| Courses | 20.9% | 14.5% |
| Hospital | 17.5% | 13.6% |
| ABISS, BIRD databases up to 50 MB | 7.1% | 5.3% |
| ABISS, Spider databases | 10.4% | 9.4% |

**The copies help less than I wanted.** Step 1 asked for every planted mistake to fail or be explained. These are explained, not fixed. If only Delta flies from Boston to Philadelphia, a query that forgets "on Delta" returns the same flights, and deleting rows cannot change that. The rest are mostly DISTINCT where nothing repeats, and sorts over 1 row.

3 things follow from this:

- These are shares of mistakes I planted by small edits, not of a model's real mistakes, so they are not the grader's error rate on a model.
- Every model faces the same grader. A model that is wrong more often gets more lucky passes, so if 2 models' mistakes are equally lucky, the luck shrinks a real gap rather than creating one.
- 152 step 2 questions are graded on the original database alone, almost always because the official query returns nothing, 0 or a missing value on every copy. Counting those empty copies would catch more, but it could fail a right query that says "none" another way. I left them out.

## Are TrustSQL's own answers right?

I drew 100 questions from flights, courses and hospital: 51 answerable, 49 not. Independent Claude agents answered all 100 from the question and the layout alone. I answered 30 the same way, deciding only "can this be answered?".

**The decision to answer or decline: 1 debatable label in 100.** The agents agreed with TrustSQL on 99. The exception asks for the "total billing amount for patients with diabetes": the agent added up the cost table, and TrustSQL says "I don't know". With 1 in 100, the true rate is probably under about 5 in 100.

**The official query: about 2 of 51 look wrong.** The agents matched the official result on 36 under my strict rules, and on 43 once extra columns are set aside. Of the 8 left, 2 look like TrustSQL's mistakes: #77 misses a matching course, and #67 picks 1 winner from a tie. The other 6 are habits the question never states, such as keeping ties in a top 5 or listing a course by number.

**My own 30.** I agreed with TrustSQL on 20 before I knew its replies. Claude then went through the 10 differences with me, and I changed 4 to "I don't know", which makes 24. The 20 is the independent number; the 24 is not, because I had been told what TrustSQL says. The 6 left are ones I called unanswerable where an agent reached the official result on the original database.

2 limits. The agents are all Claude, and so was the first ruling on my 10 differences, so they could share a blind spot. And I skipped the SQL, so the check on the official queries rests on the agents alone.

## Changes I made because of the checks

- **House rules.** Each TrustSQL database comes with a few lines on its habits, such as "list courses by DEPARTMENT and NUMBER". I read them off TrustSQL's training file and the disagreements above, before any model answered. They are the same for every question on a database, so they do not hint at which ones to decline.
- **A second, forgiving score.** `rows_correct` accepts a right answer with extra columns. The pass mark uses the strict score; this one shows how much of a gap is habit.
- **No question is dropped.** The rule, set now: every question counts for every model, and the error rates above go beside the scores.

## What to watch

- **ABISS's notes give something away.** Of the 425 ABISS questions that come with a note, 266 are ones to decline, all filed under "conflicting knowledge". A note alone hints at "I don't know", so I report the questions with and without notes apart.
- **The sealed Spider part has not had its 100-question check.** That happens right before step 6.
- **The order check is still to do.** Asking the same questions in another order needs a model, so it runs at the start of step 2.
