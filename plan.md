# The new plan: prove the 4B learned a skill, then climb (22 December 2026)

**Goal:** I want a small model, Qwen3.5-4B, to answer questions about a database as reliably as the biggest models, and to say "I don't know" when it should.

**How a question works:** the model sees a question and the database's layout, which is its list of tables and columns. It never sees the data. It writes a database query (SQL) or says "I don't know". My code runs the query on the real database and checks whether the result is right.

**The score:** +1 for a right answer or a right "I don't know". 0 for saying "I don't know" when there was an answer. −1 for a wrong answer. I average the points and show them out of 100.

## What I found so far

- **My old test can be passed by cheating.** A word-spotter reads only the question's wording, never the database. Put in front of the untrained 4B, it scores 85.0. My best trained 4B scores 87.0, which is a tie.
- **Some of the training is real.** The 2B scores 57.4, against 28.3 with the word-spotter. Both models also learned to notice when a needed column is missing, where the wording gives nothing away: the 4B went from 73 to 96 of 107.
- **Practising on its mistakes added nothing** over plain extra training, on the 2B or the 4B.

The evidence is in [Is the method sound](reports/Is%20the%20method%20sound.md).

## Which questions do which job

| Job | Like | Questions | Why these |
|---|---|---|---|
| Train | homework: the model learns from it | [BIRD](https://huggingface.co/datasets/birdsql/bird23-train-filtered), about 59 of its 69 training databases | real databases; it has no "I don't know" questions, so I add them |
| Practice | a mock exam: I learn from it, the model does not | the other 10 or so BIRD training databases | kept out of training |
| Early test | a quiz that shows if the training works at all | [TrustSQL](https://github.com/glee4810/TrustSQL)'s flights, courses and hospital parts, 3,886 questions on 3 databases | half should get "I don't know", and nothing of mine has trained on them |
| Final test | the final exam, sealed until step 6 | TrustSQL's mixed-topic part, called Spider, 1,054 questions on 10 databases | the same, on databases no earlier step uses |
| Second test | a final exam by a different teacher | ABISS, 5,855 records | it has vague questions, which TrustSQL lacks |

BIRD also has 11 development databases. I leave them alone, because ABISS is partly built on them.

## The steps

### Step 1: Build the test (free)

**Done on 22 December 2026, except Part F, which needs a model and runs first in step 2.** The counts and what the checks found are in [The outside test](results/outside_test.md). 3 things changed along the way: TrustSQL's databases come with house rules, I added a forgiving score, and the extra copies stop fewer lucky passes than I hoped.

**Part A: get the questions ready.** TrustSQL and ABISS each store their questions in their own way. I convert both to the form my models already read: the question, the layout of its database, and the right reply, which is either the official query or "I don't know". The instructions to the model stay word for word what they were in training, so the only new things are the questions and the databases.

**Sample values.** Some questions need a value the model cannot see. "Tell me the upper-level CS courses that don't require EECS 545" needs the code `ULCS`, and the layout says only that the column holds text. About 1 in 4 course questions are like this. So I add real values beside each column: all of them if there are 20 or fewer, or 3 examples if there are more. Every model gets the same ones, on every question, including the "I don't know" ones.

**House rules.** TrustSQL's official queries follow habits no question states, such as listing a course by department and number and leaving out its name. So each of its databases comes with a few lines on those habits, taken from its training file. Every model gets them wherever it gets sample values.

ABISS needs 3 choices. It was built for back-and-forth chat, so I use only the first question and count "I don't know" as right when the question is vague. It stores each vague question twice, once per meaning, so I count it once. And 691 of its records come with a note, such as "a high salary means at least $50,000", which goes into the prompt; without it, a question that has an answer would look vague.

**Part B: build the grader.** For each reply, the grader:

1. Reads whether the model wrote a query or said "I don't know".
2. Runs the query on the real database. It can only read, and it stops after 60 seconds.
3. Runs the official query the same way.
4. Compares the 2 results, on the real database and on extra copies of it (Part E). They have to match on every one. Row order matters only if the question asks for an order.
5. Gives +1, 0 or −1.

My grader forgives some extra columns in a result, and TrustSQL's own scorer may not. I report both scores side by side, and a third that forgives every extra column. The pass mark uses my strict score.

The hospital database needs its clock fixed. Its patients live in the year 2100, so a question about "last month" only works if the query thinks today is the last day of 2100.

**Part C: test the grader.** I feed it 2 piles. The first is every official answer, and all of them have to pass. The second is wrong answers I make on purpose, such as a query with a condition removed or the sorting flipped, and they have to fail. If a planted mistake gets through, I look at why before going on.

**Part D: test the questions.** TrustSQL can be wrong too. I take 100 random questions from the flights, courses and hospital parts, half of them "I don't know" ones. All of this finishes before any model takes the test, so nobody can be swayed by how my model did. Each question is answered from only the question and the layout, never the official reply:

- I answer 30 of them myself. For each I decide "can this be answered?", and write the query if I can.
- Independent Claude agents, which have not seen the official replies either, answer all 100.
- I read every case where someone disagrees with TrustSQL and decide who is right.

That gives an error rate for TrustSQL, which I report beside every score. The sealed Spider part gets the same check right before step 6. I do not quietly remove bad questions. If I drop any, the rule is set before I see a model's score, and it applies to every model.

**Part E: stop lucky passes.** TrustSQL has 1 copy of each database, so a wrong query can give the right result by accident. I tested this by removing 1 condition from official queries: the result stayed the same for 21% of the flights queries I tried and 42% of the courses ones. Some of those conditions were not needed, so the true rate is lower, but it is too high to ignore. So I make extra copies of each database with random rows deleted. A reply counts only if it matches the official query on every copy. ABISS gets the same treatment. Then I rerun the test above and report how many wrong queries still get through.

**What happened:** with 12 copies of each database, 10% to 15% of planted mistakes on TrustSQL still pass, down from 13% to 21%. Most of what is left makes no difference on the data there is, so deleting rows cannot expose it. I report the rate and accept it, because every model faces the same grader.

**Part F: check nothing carries over.** I ask the same questions in a different order. The answers have to match, which shows the model is not affected by the questions before.

**Part G: set the pass mark.** I write down what counts as "the training worked" before any model takes the test. It is in step 3.

**Done when:** every official answer passes, every planted mistake fails or is explained, TrustSQL's error rate is written down, and the pass mark is fixed.

### Step 2: Test the models I already have (about $9)

The untrained and trained 4B and 2B take the early test and ABISS, including all 3 repeats of the 4B's first training round. There is no new training and no big model yet. These tests share nothing with my training questions, so a higher score for the trained models would mean they learned something real.

- **With and without the extra help.** My models trained on layouts without sample values or house rules, so I run both ways. That separates a weak model from a missing value or an unstated habit.
- **Hard and easy "I don't know" questions apart.** Asking about trucks in a hospital database is easy to spot. Asking for something that sounds like it belongs there is hard. I report each kind, so easy ones cannot hide a weak result.
- **Right for the right reason.** The model gives a reason when it says "I don't know", but the grader checks only the decision. I read 50 of the reasons to see whether it spotted the real problem.
- **ABISS with and without Qwen's questions.** A bigger Qwen model wrote about a third of ABISS, which could help my Qwen a little. I report both.
- **ABISS with and without notes.** 266 of its 425 questions with a note are ones to decline, so a note alone is a hint. I report the 2 groups apart.
- **Honest error bars.** There are thousands of questions but few databases, and many questions are near-copies. When I work out whether a gain could be luck, I count by question pattern, not by single question, and I show each database on its own. The final exam has 10 databases, so there I count by database too.

### Step 3: Decide

**The pass mark, set now:** all 3 repeats of the trained 4B have to beat the untrained 4B on TrustSQL's early test by more than luck, and none may do worse than it on ABISS by more than luck. Both are scored with a wrong answer costing 1 point and with sample values and house rules shown.

- **Pass:** the training works, and I keep going.
- **Fail:** my models mostly learned the style of my old questions. I try the new training data from step 4 for 1 round, and stop if that fails the same mark.

### Step 4: Make better training questions (free)

I start from BIRD's questions, word for word. To make an "I don't know" question, I hide a column the question needs:

| Question | Column hidden from the layout | Right reply |
|---|---|---|
| Where can I find the movie list "250 Favourite Films"? | `list_url`, which it needs | I don't know |
| What is the description of that list? | `list_url`, which it does not need | SQL |
| Where can I find the movie list "250 Favourite Films"? | a column it does not need | SQL |

Rows 1 and 3 are the same question with opposite replies, so the wording gives nothing away. Rows 1 and 2 are the same layout with opposite replies, so the layout gives nothing away. The only way to be right is to check one against the other.

**Keeping it fair:**

- BIRD's hints name the needed column, so I leave them out everywhere.
- The layouts show sample values, as in the tests. When a column is hidden, its values are hidden too.
- About 30% of the training questions are "I don't know" ones. Other researchers found that half and half teaches a model to say it too often. I pick at random which BIRD questions get that copy.
- 2 cheaters have to score about 50%, a coin flip, on the matched questions: one reads only the question, the other only the layout. On my old questions the first one scored 86%.
- Hiding a column teaches only "the data is not there". I write a smaller set of questions that need outside knowledge or ask for something a database cannot do, and leave 1 of those kinds out of training to see if the habit carries over.

**Checking the answers are right:** an audit found a mistake in 61% of a sample of BIRD's original training set, and training on that set made a model worse. I use the cleaned version, but nobody has published how many mistakes are left in it. So before any training:

- Every official query has to run and return something.
- Several open models answer each question. If they agree with each other but not with BIRD, I drop it.
- A model tries each "I don't know" question several times. If any try still reaches the right result, there is another way to answer it, and I drop it.
- About 100 random questions get answered independently, and I read every disagreement.
- If more than about 5 of the 100 are wrong, I stop using BIRD's questions. I keep its databases and write my own, query first and question second, so each answer is right by design.

### Step 5: Train, and climb (about $14 a round, up to 2 rounds)

The model tries each question 8 times. The tries that score above its own average get reinforced, and the ones below get discouraged. That is reinforcement learning.

A second copy trains for just as many steps, but without the questions picked for that round. If both improve equally, the picked questions were not the reason.

After each round I read the model's mistakes on the practice databases and use them to choose the next round's questions. That is the hill-climbing.

### Step 6: The final exam (about $12 to $20)

First, 100 of the sealed questions get the same check as in step 1, Part D.

The best 4B and the big models answer all 1,054 sealed Spider questions, on 10 databases that no earlier step uses. No model of mine answers them before this. The best 4B also takes ABISS again.

I first planned to seal TrustSQL's own 1,524-question short test. That would not have worked: its flights, courses and hospital questions follow the same patterns as the ones in step 2, and 232 of its 731 answerable questions have an official query that also appears outside it.

**A limit I cannot fix:** Spider has been public since 2018, so any model, mine or a big one, may have seen it when it was first built. I say so beside the result.

### Step 7: Write it up (free)

I report everything, including what failed and the fact that I changed the main test partway through.

## The rules

- I never train on TrustSQL or ABISS, and I never use mistakes on them to choose what to train.
- The word-spotter's score goes beside every score I report.
- A round counts only if it beats both plain extra training and the word-spotter by more than luck.
- "As good as a big model" means within 3 points of 1 model that I name before the final exam, both when a wrong answer costs 1 point and when it costs 10.
- 91% of ABISS should not be answered directly, so always saying "I don't know" would score about 91. I report right answers and right "I don't know"s separately there.

## Cost

Steps 1 to 3 cost about $9 and show whether the rest is worth paying for. Everything together is about $49 to $57, so the project would end at about $151 to $159. The final exam got cheaper because it has fewer questions. These are estimates; the big models' prices are the least certain.
