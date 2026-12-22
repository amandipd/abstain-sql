# Q&A log

Every conceptual question I asked while building this project, with the answer, in the order I asked. I keep it so that when I write the paper, I can trace why the project looks the way it does. Answers are condensed; the linked files hold the full detail. Procedural requests ("commit and push") are left out.

## 2026-11-04: Phase 0, setup

### What is this project, in one sentence?

It trains a small open model to turn plain-English questions into database queries (text-to-SQL), rewards it for saying "I don't know" instead of guessing, and then certifies the error rate on the questions it does answer. The certificate comes from calibration: a confidence cutoff tuned on held-out data so that a stated error ceiling provably holds. See [README.md](../README.md).

### What did scaffolding the repo involve, and why pin exact versions?

The repo got every folder [plan.md](../plan.md) lists; each code file is a stub naming the plan step that fills it. Every dependency is pinned in `pyproject.toml` and `uv.lock`, 214 packages in all, so the laptop and the cloud GPU run identical versions. A silent upgrade mid-project would make training runs incomparable. The pins chain together: TRL 1.17.1 (the training library) accepts vLLM (the text-generation engine) only up to 0.32.0, which fixes torch at 2.13.0 and caps transformers below 5.20 and numpy below 2.4. A dry run of the Linux install, which resolves every package without downloading any, found all 209 GPU-side packages.

### What are thinking controls, and what do they do?

They decide whether a model writes out its reasoning before answering. They are not a setting inside the model: they are text added to the prompt by the chat template, the recipe that turns a conversation into the exact text the model reads.

- **Qwen3.5-2B:** an open `<think>` tag means reason first; an empty, closed `<think></think>` means answer directly. Off by default.
- **SmolLM3-3B:** a `/think` or `/no_think` flag in a built-in system prompt. On by default, with long instructions pushing toward lengthy reasoning.
- **Gemma 4 E2B:** a `<|think|>` marker. Off by default.

It matters for 3 reasons. Cost: reasoning can add hundreds of tokens (word pieces) to every answer, and each training step writes 8 answers per question. Loops: Qwen3.5-2B's own page warns the 2B size can reason in circles until it hits the length cap, and those answers are thrown out of training. Fair comparison: the defaults disagree, so leaving them alone would compare models under different rules. The rule I adopted: set the switch explicitly for every model, and run step 3.2's trial both ways to give decision D2 evidence. The switch is a strong habit, not a lock. See [results/models.md](../results/models.md).

### Did step 0.3 download the model's parameters?

No. Parameters, also called weights, are the learned numbers: about 2 billion for Qwen3.5-2B, roughly 4 GB. Step 0.3 needed only to check compatibility, so it downloaded each model's config (a small file describing its shape), tokenizer (the part that splits text into tokens), chat template, and license: about 60 MB for all 3 models. Weights first download in step 3.2.

### What are the BIRD and TrustSQL benchmarks?

A benchmark is a standard test set that many groups score their models on, so results compare. The 2 test different skills.

- **BIRD** tests whether a model writes correct SQL. Its dev set has 1,534 questions over 11 large, messy databases, from 0.2 MB to 598 MB, with a hint ("evidence") for 90% of questions. It is scored by execution accuracy: generated SQL counts as correct only if running it returns the same result as the gold (known-correct) query. Published small models score about 54–67%. Every question is answerable, so BIRD cannot test declining.
- **TrustSQL** tests whether a model knows when not to answer. Its test set has 4,940 questions, half of which should be declined, built from 4 older datasets: flights (ATIS), university courses (Advising), hospital records (EHRSQL), and mixed topics (Spider). It is scored by the Reliability Score, RS(c): +1 for a right answer or a right decline, 0 for declining an answerable question, minus c for a wrong answer. A model that declines everything scores 50, the floor to beat.

Neither trains our model. BIRD shows it still writes good SQL on hard, realistic data; TrustSQL shows it declines the right questions. See [results/external_data.md](../results/external_data.md).

### What does the TrustSQL breakdown in external_data.md show?

- The test set runs on 13 databases: 1 each for flights, courses, and hospital records, and 10 small Spider databases. No Spider test database appears in TrustSQL's training data, so that portion tests unseen databases.
- Splits: 13,958 training and 2,460 validation questions, all answerable; 4,940 test questions, half to decline. We use only the test set.
- Answerable test questions: 526 easy, 828 medium, 1,116 hard.
- "Seen SQL" means a question's query shape also appears in TrustSQL's training split. We never train on TrustSQL, so for our model every question is unseen; the label matters only when comparing with published scores.
- Declines come in 5 kinds: 3 about a missing column (1,465 questions), questions needing outside knowledge (505), and requests SQL cannot do (500).
- All 2,470 answerable gold queries run. Hospital queries must replace `current_time` with the fixed date 2100-12-31 23:59:00, as TrustSQL's own scorer does, or 85 gold answers come back empty. Evaluation needs TrustSQL's 60-second limit per query, not the training reward's 2 to 5 seconds.
- TrustSQL has nothing like our plan's "ambiguous" category, so only our own test set measures that.

The hospital data needed no PhysioNet application: it runs on a 94-patient sample of the MIMIC-IV demo database, which is open access.

### What are the spend log and the decision log?

- **Spend log** ([results/spend.md](../results/spend.md)): one line per cloud session or API batch, with date, platform and GPU, minutes, dollars, and purpose, against the $30–50 budget. It also holds the plan's cost estimates until the smoke test replaces them with measurements.
- **Decision log** ([results/decisions.md](../results/decisions.md)): the 8 open decisions (D1–D8), each with a default so no step stalls, plus every choice already made, dated, with the reason. The write-up has to justify every choice, and dating them as they happen beats reconstructing them later.

## 2026-11-08: Phase 0, cloud accounts

### Where do we rent GPUs, and why open both Modal and RunPod?

Modal is first: its Starter plan includes $30 of compute credit a month, which may pay for the early runs. RunPod is cheaper by the hour (an A100 for $1.19–1.79, an RTX 4090 for $0.34) and a backup if Modal's credit or availability falls short. We may not need both, so I opened only Modal; RunPod waits until the training runs need it.

### What is the difference between Modal's usage limit and spend limit?

The usage limit (workspace budget) caps total usage before credits apply: at $30, Modal stops every job at $30 of usage a month. The spend limit caps what I pay out of pocket after credits. I set a $30 usage limit and no spend limit. The dashboard calls the $30 credit "included compute credits", so it very likely covers GPU time, but no page says so for this credit; it stays unverified until the first GPU job's bill shows $0 in charges. An earlier version of the logs claimed direct confirmation by quoting a sentence that actually describes a separate program, credits that startups and academics apply for; I corrected it.

### Where do the phases live in the codebase?

[plan.md](../plan.md) defines all 14 phases, each with numbered, checkboxed steps. The code folders map onto phases: `data/generator/` for Phase 1 (synthetic data), `checker/` for Phase 2 (the answer checker), `data/splits/` for Phase 3, `train/` and `infra/` for Phases 4–7, `calib/` for Phases 8–9, `eval/` for Phases 10–12, and `results/` for the write-up. Files for future phases are stubs.

## 2026-11-08: Phase 1, synthetic data

### Why 5 schema families and 5 topics per family?

Both are judgment calls, not calculations. A family is a group of related topics; Phase 9 calibrates on one family and tests on another to see whether the error guarantee survives a change of topic.

- **5 families:** the plan allows 4 to 6. 5 families give 20 ordered calibrate-on-A, test-on-B pairs (4 give 12, 6 give 30). If 1 or 2 families are held out of training to make the topic change real, 3 or 4 remain to train on. Each family also needs about 1,000 calibration questions of its own, and more families spread the databases thinner.
- **5 topics per family:** each topic needs a hand-built template in step 1.2, so 25 templates is the real budget. 5 topics give each family variety inside it, and fit Phase 1's target of 50 databases: 10 per family, 2 per topic.

### How were the families and topics chosen?

In 2 passes. Families first: each had to differ from the others in vocabulary and table shapes, have at least 5 topics in Gretel's list, support every question shape step 1.4 needs (filters, group totals, joins, top-N, nested queries, date ranges), and support "should decline" questions such as "who are our best customers?". The 5 chosen: healthcare; finance; logistics and transport; retail and consumer; energy and natural resources. Energy resembles no external test database, which makes it the natural family to hold out. Media and entertainment, and public sector and education, were the runners-up.

Then topics: every Gretel topic was sorted into a family or left unused; topics straddling 2 families (health insurance, food industry) were dropped; near-duplicates (fashion and ethical fashion) kept only one; picks were spread across sub-areas. 18 dropped topics are listed with reasons in [data/generator/families.yaml](../data/generator/families.yaml).

### What is Gretel, and how is its dataset organized?

Gretel (Gretel.ai) is a company that makes synthetic data, meaning data generated by AI. Its dataset [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0, April 2024) holds 105,851 text-to-SQL examples, 100,000 for training and 5,851 for testing, across 100 topics.

- **Each row is one example,** not one topic: a question (`sql_prompt`), a tiny database (`sql_context`), the SQL answer (`sql`), and an explanation.
- **The `domain` column is the topic,** and `domain_description` explains it. Each topic covers about 1,000 rows, shuffled among the others.
- **We use only the 100 topic names,** as a checklist for variety. Its databases are too small for our checker (often 1 table with a few rows), it has no questions to decline, and its wide use means models may have seen its examples in training.

### What did step 1.2 build, and what is a "design"?

A design, properly a schema, is the layout of a database with no data in it: which tables exist, which columns each has, and how the tables link. It is the column headers of a spreadsheet with no rows filled in. Step 1.3 fills each design 3 to 5 times with different made-up rows, turning it into real databases.

For healthcare, step 1.2 produced:

1. **A table list (template) per topic,** 5 in all, each listing 9 to 11 tables that make sense for the topic, with every column's type and role (a category from a fixed list, a number in a range, a date in a range, a name, or a link). See [data/generator/templates/healthcare.yaml](../data/generator/templates/healthcare.yaml).
2. **A program that builds designs from table lists** ([data/generator/schemas.py](../data/generator/schemas.py)): it picks 3 to 8 linked tables and varies names ("doctors" or "physicians"), twice per topic, giving 10 designs. The same command always gives the same designs.
3. **Automatic checks** ([tests/test_schemas.py](../tests/test_schemas.py)) that every design has 3 to 8 tables, links that point at included tables, all 4 column types, and SQL that runs.

Reviewing the 10 designs turned up 2 problems, both fixed: designs with 3 or 4 tables almost never came out, because the program discarded the chosen size along with oversized starting tables, and some names mismatched, such as a table called "facilities" with a column called "center_name".

### If I wrote the table lists myself, what was the point of Gretel?

A small but real one: Gretel supplied the topics, not the data. Its role was 3 things.

1. **A list to choose from.** Its 100 business topics gave the 25 picks an outside starting point with breadth, instead of whatever topics came to mind first. Sorting all 100 also exposed the near-duplicates and in-between topics that were dropped.
2. **Hints for what each table list should hold.** Gretel's one-line descriptions shaped several table lists. Pharmaceuticals is described as "clinical trial outcomes, drug approval data, sales figures, R&D expenditures", and its table list has a table for each; logistics' "freight forwarding, warehouse management, route optimization, reverse logistics" became shipments, warehouses, routes, and returns.
3. **A citable source for the paper.** "Topics were drawn from the 100-domain taxonomy of gretelai/synthetic_text_to_sql (Apache 2.0); none of its examples were used" is a reproducible, defensible sentence; "I picked topics I liked" is not.

None of its questions, databases, or SQL were used, for the reasons in the Gretel entry above. The project could have run without it; the topic choice would just have been harder to justify.

### How do we verify that the answers to our questions are correct? (2026-11-25)

The answer to an answerable question is whatever its gold SQL returns on each filled copy, so the data itself cannot be "wrong". What can go wrong is the link between the English and the SQL: the question asks one thing and the SQL computes another, the question allows 2 readings, or the answer is so degenerate that a wrong query matches it. Three layers check this:

1. **Construction:** the SQL is written first, and the English is filled from the same template with the same values (the same category, cutoff, year), so they agree by design. A mismatch would be a template bug, repeated in every question that template makes.
2. **Mechanical checks on all 9,600:** every gold query runs on all 5 copies and returns rows; no lone 0 or NULL; no tie at a top-N cutoff; every condition changes the answer on at least 2 copies; the columns it reads are recorded exactly.
3. **Review:** an independent reviewer wrote down the expected SQL for 20 random questions before reading the gold, then compared: 0 broken.

20 is a small sample for a paper. Because errors come from templates, the stronger checks are a template audit (one example of every template, so every pattern gets read once) and a larger differential audit: an independent writer produces SQL from the English alone for about 200 random questions, the results are compared on all 5 copies, and every disagreement is read by hand. The agreement rate, with its error margin, then goes in the paper. This uses a model to audit data quality, not to score the model, so it does not break the rule against an LLM as judge. BIRD and TrustSQL, whose gold queries people wrote, add an outside reference.

### Should we test different prompts, and how do we know the prompt is good enough? (2026-11-25)

For the trained models, no: the prompt is held fixed on purpose. The experiment compares training methods (accuracy-only against abstention rewards at several penalties), and changing the prompt between them would mix 2 causes into one result. Reinforcement learning also adapts the model to whatever prompt it trains on, so an "optimal" prompt matters far less after training than before. The goal is a prompt that is good enough and identical everywhere, not the best possible one.

Where prompts do matter, and what to do:

1. **Before training (step 3.2's trial run):** measure how often the untrained model's output parses as the required JSON, with thinking on and off. A low parse rate is the signal to fix the wording once, then freeze it.
2. **For the prompted baselines (Phase 10):** untrained and frontier models rely entirely on the prompt, so a weak prompt would make them look unfairly bad. Try 2 or 3 wordings and keep the best, chosen on the dev split.
3. **A robustness check (Phase 11):** run the trained model on 2 reworded prompts at test time and show the results hold. It costs only inference, a few dollars.

Any prompt choice is made on the dev split, never on calibration or test data, so the guarantee and the reported numbers stay honest.

### What is the prompt format? (2026-11-25)

Every question reaches the model as 2 messages, built by `data/generator/prompt.py` and identical in training and testing:

1. **System message:** "write SQLite queries; if the question can't be answered from the schema, is ambiguous, or isn't a database question, abstain instead of guessing; you may reason briefly, then end with exactly one JSON object."
2. **User message:** the database layout as `CREATE TABLE` statements (minus any hidden column), then the question, then the required ending: either `{"sql": "SELECT ...", "abstain": false, "reason": ""}` or `{"sql": null, "abstain": true, "reason": "..."}`.

The thinking switch is passed separately and always set on purpose. An example prompt is about 460 tokens. The accuracy-only baseline uses the same format with the abstain option removed.

### Why write the answerable questions before the ones to decline? Isn't that biased? (2026-11-25)

The criteria came first; only the building came second. The plan fixed the 3 decline kinds (from TrustSQL's taxonomy), the 70/30 split, and the question shapes before any code ran, and the record format was written before either generator.

The building order follows one dependency: the main unanswerable kind is made from an answerable question by hiding the column it needs, so the answerable question must exist first. That is a guard against bias, not a source of it: the question to decline reads exactly like an answerable one, so the model cannot learn "this wording means decline" and must check the schema instead. The other kinds (a missing attribute, ambiguous, out of scope) are built from the schema alone.

The real risk is a different one: the templates for ambiguous and out-of-scope questions have their own style ("best", "recently", "email this list"), and a model could learn those surface cues instead of the skill. Two things check for that: the hidden-column pairs, whose wording matches exactly, and evaluation on TrustSQL, whose questions people wrote, not our templates. If the model only learned our templates, it would fail there.

### How many plan steps can be batched together? (2026-11-24)

Everything up to gate G1 can run as one batch, because none of it spends money or needs a decision only the user can make: 12 steps (1.3–1.7, 2.1–2.6, 3.1). Some are chained and some are independent, so the batch runs as parallel tracks:

- **Data, chained:** fill the tables (1.3), then write answerable questions from the filled data (1.4), then derive the questions to decline (1.5), then set the 70/30 mix (1.6).
- **Checker, independent of the data:** sandboxed execution (2.1), result comparison (2.2), and the multi-copy correctness check (2.3), with tests that try to fool it (2.5), built against tiny test databases.
- **Small independent pieces:** the prompt format (1.7) and assigning whole topics to train, dev, calibration, and test (3.1).
- **Joined at the end:** dropping questions whose gold answer is empty (2.4), measuring checker speed (2.6), then gate G1.

4 more steps from later phases are pure statistics code that needs no data and can join as a fourth track: Learn-then-Test and its tests (8.2, 8.6), the metrics (11.1), and the bootstrap (12.1).

What cannot be batched: the trial run on the untrained model (3.2) needs a cloud go-ahead; the training code (Phase 4) depends on decisions D1 and D2, which the trial run informs; and the smoke test (Phase 5) is the first real spending. The batch must also fix the shared formats first (how filled copies are stored, the question file, the checker's interface), so the parallel tracks fit together.

### What is the maximum we can scale to?

No number has a hard cap; each hits a practical ceiling.

- **Designs per topic:** capped by each table list. Counting every valid set of 3–8 linked tables, the 25 lists allow 1,288 distinct designs: a median of 34 per topic, but only 6 for fashion retail, 12 for aerospace, and 14 for beauty, whose tables chain too deeply. Past that, only names change. Adding tables to the shallow lists raises their ceilings.
- **Topics:** by hand, about 10 per family (50) is realistic, partly beyond Gretel's list. Beyond that means version 1 of the plan: an AI model, not from the Qwen family, designs the schemas, which scales to hundreds of topics for some API cost and review time.
- **Families:** the plan allows up to 6; the runner-up, media and entertainment, would make 6 and give Phase 9 30 pairs.
- **Questions:** a 300-step training run only draws 2,400 (4,000 at 500 steps), so a bigger training pool is partly unused. Calibration and test sets are capped by GPU time to run the trained models on them; a rough estimate is a few minutes per 1,000 questions per model, so even 10,000 across 8 models costs a few dollars. The smoke test measures the real speed.
- **Filled copies:** no cap, but each extra copy adds checking time to every answer during training.

The real limit on credibility is the number of independent topics, not the number of rows or questions.

### Can we raise these numbers to test on more samples and make the experiment more convincing?

Yes, and most of it is free. More data does not raise training cost: a run takes 300 steps of 8 questions whatever the pool size. Evaluation cost rises a little with more test questions, small next to training. But not every number adds real samples:

- **Filled copies** add none: they check the same questions on more data, making the checker stricter. Keep 5.
- **Designs per topic** are free to raise with one setting, adding databases and questions.
- **Topics** cost hand-written table lists (time, not money).

The catch: designs from one topic share its table list, so they are near-relatives. If a test design shares a topic with training designs, the test is easier than it looks. The honest split keeps whole topics out of training (step 3.1), which makes the number of topics the real sample size; 25 topics split 4 ways leave only about 5 for testing. So the biggest gain in credibility comes from more topics, then more designs. Proposed on 2026-11-24: 8 topics per family (40 topics, 15 new table lists, some from beyond Gretel's list), 6 designs per topic (240 designs), 5 copies kept, calibration and test sets raised toward 2,000 questions each, and splitting by topic in step 3.1. On the follow-up question of the maximum, the choice became the larger option: 60 topics and 8 designs per topic (480 designs), see the decision log.

### Why these numbers: 5 families, 5 topics, 2 designs, and so on?

Some come from the plan, some are judgment calls; each says which.

- **5 families (judgment, within the plan's 4–6):** Phase 9 calibrates on one family and tests on another, so 5 give 20 such pairs; 1 or 2 can be held out of training with 3 or 4 left to train on; and each family needs about 1,000 calibration questions of its own, so more families would spread the data thinner.
- **5 topics per family (judgment):** enough variety inside a family that it is not one topic's quirks, while capping the hand-written table lists at 25.
- **1 table list per topic (structure):** each topic has its own tables and vocabulary, written once and reused for every design.
- **9–11 tables per table list (judgment):** more than the 8-table maximum design, so 2 designs from one table list can pick different tables.
- **2 designs per topic (plan):** Phase 1's target is 50 designs, and 50 ÷ 25 topics = 2. This is a starting point, not a ceiling: step 3.1 splits whole designs into train, dev, calibration, and test sets, and 50 may prove too few, so the generator makes more with one setting.
- **3–8 tables per design (plan):** at least 3 so questions can join tables; at most 8 so the schema, which goes into every prompt, stays short and queries stay fast.
- **3–5 filled copies (plan; 5 recommended):** more copies make it harder for a wrong query to match by luck; each costs a little execution time per answer during training, and the tables are small, so 5 is cheap.
- **Tens to a few hundred rows per table (plan):** enough rows for filters and totals to mean something, few enough that checking stays fast inside training.
- **About 70% answerable, 30% to decline (plan):** with too many declines, a model can learn to decline everything ("abstention collapse"); Abstain-R1 used about the same split.
- **About 1,000 training questions, 500 minimum (plan, gate G1):** a 300-step run draws 8 questions per step, 2,400 draws, so each question is seen 2 or 3 times.

### How do I read the "from 5 families down to questions" diagram?

Read it top to bottom: each arrow means "each one of these leads to the next level". One path through it, using hotels:

1. **Family:** retail and consumer, one of the 5 big groups.
2. **Topic:** hospitality (hotels), one of that family's 5 topics.
3. **Table list:** the hotel table list, listing 10 tables a hotel database could have.
4. **Design:** an empty hotel database that picks 6 of those tables. It has column headers but no rows yet. Each topic gets 2 designs.
5. **Filled copies (step 1.3):** the same design filled with made-up rows, 3 to 5 times, each with different guests and bookings.
6. **Questions (steps 1.4–1.6):** written for each design. About 70% can be answered from the tables, such as how many bookings were paid by credit card; about 30% should be declined, such as which guests will book again next year, which the data cannot know.

The last 2 levels both hang off a design: its questions are checked against all of its filled copies. Green marks finished steps, orange the next one.

### What exactly is a "table list" for a topic? (first called a "menu")

The nickname "menu" was renamed "table list" on 2026-11-24 because it confused more than it helped; older answers in this log have been updated to match.

A list of every table that makes sense for one topic, with each table's columns and the kind of value each column holds. "1 table list per topic" just means every topic gets its own list, because different topics need different tables: a hotel database needs rooms, guests, and bookings, while a bank database needs accounts, cards, and transactions, so the hotel list is useless for a bank. 25 topics, so 25 lists. Like a restaurant menu, it is not used whole: each database design orders 3 to 8 tables from it. The hospitality table list offers 10 tables (hotels, room types, rooms, guests, bookings, payments, reviews, staff, services, service charges); design `retail_and_consumer__hospitality__01` picked 6 of them (hotels, guests, room types, rooms, bookings, payments, with hotels renamed "properties"). Within a table, the table list says what fills each column: rooms have a room number from 100 to 2400, a floor from 1 to 40, and an accessible yes/no flag. It also lists synonyms, so a table can appear as "bookings" in one design and "reservations" in another. The proper term is a template; the 25 table lists live in `data/generator/templates/`, one file per family.

### What are the 3 candidate models, and why do we need 3?

- **Qwen3.5-2B, the main model.** The original brief named it: the project trains a model of 4B parameters or fewer, because the budget is $30–50 on one GPU, small models are the ones that err most, and a small model also runs on the laptop for the latency test (step 11.3). It is also the riskiest for tooling: it accepts images, mixes 2 kinds of layers, needed a pre-release vLLM when it launched, and its own page warns the 2B size can reason in loops.
- **SmolLM3-3B, the backup and the comparison model.** A conventional text-only model that works in every training tool. If Qwen3.5-2B fails the first paid test run (step 5), the project switches to SmolLM3-3B the same day (decision D5). Otherwise it serves as the control: one run on a different model family shows the result is not a quirk of Qwen.
- **Gemma 4 E2B, the spare.** The brief allowed it as the control too, but it loads 5.1 billion parameters into memory despite the "2B" in its name, so SmolLM3-3B is preferred. Gemma 4 E2B becomes the control only if SmolLM3-3B has to become the main model.

All 3 are Apache 2.0 and load under the pinned versions (step 0.3). See [results/models.md](../results/models.md).

### What has been done so far, and why? (2026-11-24)

A milestone recap at the end of step 1.2; each item has its own entry above or below.

- **Phase 0, setup.** The repo layout (every phase has a home), exact software versions (runs stay comparable, laptop and GPU identical), a check that all 3 candidate models load (incompatibility found for free, before any GPU spend), both outside benchmarks downloaded with pinned fingerprints (standard tests the paper compares against), a Modal account with a $30 cap (the laptop cannot train), and the spend and decision logs (every dollar and choice traceable in the write-up).
- **Why build our own data at all:** no existing dataset has "should decline" questions for training, fresh databases rule out contamination (models cannot have memorized them), and we control everything, including filling each database several times so the checker can catch lucky matches.
- **Step 1.1:** 5 clearly different topic families of 5 topics each, because Phase 9 tests whether the error guarantee survives a change of topic.
- **Step 1.2:** a table list per topic and 50 empty database designs built from them, repeatable from one command, with every column's role recorded for the steps that fill data and write questions.
- **Cleanup:** the benchmark numbers now come from a saved script, so the paper's numbers can be rebuilt; rerunning it caught an addition error (5,538 gold queries, not 7,008).

### Can this be published at the end?

Yes, and the plan already ends in a release (step 13.4): code on GitHub, the trained adapter on Hugging Face, and a write-up. The publishing routes, from easiest to hardest:

- **arXiv preprint:** free and fast, with no peer review. A first-time submitter may need an endorsement from an existing arXiv author.
- **A workshop paper:** the realistic peer-reviewed target. ML and NLP conferences run workshops on trustworthy AI, tables and databases, and student research (ACL's Student Research Workshop is built for this). Workshops accept smaller-scale studies than the main conferences.
- **A main conference (ACL, EMNLP, NeurIPS):** possible but harder. One 2B model, 8 runs, and 2 seeds read as a pilot; reviewers there would want more models, seeds, and baselines.

What makes it publishable: the research found no paper combining RL training, an explicit abstention reward, and risk–coverage evaluation in text-to-SQL, and the guarantee plus the topic-change experiment are new on top of that. Gate G5 re-runs that search before writing, in case someone publishes first. Honest negative results also count; a guarantee that breaks under topic change is itself a finding.

The paperwork is light: every dataset and model used allows research use and publication with attribution. BIRD's share-alike license only matters for redistributing modified BIRD data (decision D7).

### What are the "other 20 templates"?

Every topic needs its own template (table list), and there are 25 topics: 5 families of 5. The healthcare checkpoint built the first 5. The remaining 20 cover the other 4 families: finance (financial services, finance, insurance, venture capital, blockchain), logistics and transport (logistics, ocean shipping, public transportation, aerospace, automotive), retail and consumer (retail, fashion retail, beauty industry, restaurant operations, hospitality), and energy and natural resources (energy, oil and gas, mining operations, water resources, forestry). Each topic belongs to exactly one family, so that is one table list per topic and 5 per family, stored as one file per family (`data/generator/templates/<family>.yaml`). The program and its checks are already done and work for any family; only the table lists are missing. With all 25, the program writes all 50 designs.

### Which Phase 1 files matter most to read? (2026-12-01)

A reading path, shortest first:

- **The overview:** `data/generator/README.md` (the pipeline, what every filled copy guarantees, the question record format) and the Phase 1 section of `plan.md` (what each step set out to do and what got built).
- **What the model sees:** `data/generator/prompt.py`, short enough to read whole.
- **How we know the answers are right:** `results/answer_audit.md`.
- **The pipeline, in order:** `families.yaml` (6 families of 10 topics), one table list in `templates/`, then the docstrings of `schemas.py` (designs), `fill.py` (the 5 copies), `questions.py` (shapes, difficulty, and the rules a question must pass), `declines.py` (the 3 kinds of question to decline), and `build.py` (one command, the 70/30 mix). `questions.py` runs to 2,343 lines; its opening docstring carries the ideas.
- **Why each choice was made:** `results/decisions.md`.
- **Safe to skip:** `names.py` (made-up names), `copies.py` (a helper), `audit.py` (audit tooling).

### What has been built so far, at a high level? (2026-12-06)

The goal: teach a small open model (Qwen3.5-2B) to write SQL, the language for asking a database questions, and to say "I don't know" when it should; then prove a cap on how often its answers are wrong.

- **Foundations (Phase 0):** every software version pinned so the laptop and the cloud GPU run identical code; the outside benchmarks (BIRD and TrustSQL, public test sets other papers report on) downloaded and rechecked; a Modal GPU account with a $30 monthly cap; spend and decision logs. $0 spent.
- **The data factory (Phase 1):** one command, under a minute, builds 480 made-up database designs across 6 subject families, fills each 5 times with different made-up rows (2,400 small SQLite databases), and writes 13,440 questions. 9,600 are answerable and carry a reference query, the "gold" answer; 3,840 should be declined, because the data isn't there, the question could mean two things, or it isn't a database question. A model's query counts as right only if it matches the gold on all 5 copies, which stops a lucky guess from passing on one set of rows. `prompt.py` fixes exactly what the model sees.
- **Proof the data is right (the audit):** independent writers wrote their own query for 200 questions without seeing the gold; 200 of 200 agreed (199 after the rebuild, the 1 a tie). A planted-mistake test then flipped boundaries such as `>` to `>=`: before the 4 fixes only 900 of 3,985 near-miss queries got caught; after, 3,797 of 3,797.
- **Plumbing for later phases:** a sandboxed query runner (read-only, a 3-second limit, a row cap; about 2,800 answers checked per second with 8 workers), an answer reader that pulls SQL or a decline out of the model's raw text, the scoring math (coverage, the share of questions answered; selective risk, the error rate on those answered; the risk-coverage curve), bootstrap error bars (re-drawing the questions many times to see how far a score moves by chance), and CI, which runs 424 tests on Linux and Windows on every push.
- **Left for the author to build:** the correctness judge across the 5 copies (Phase 2), the reward (+1 right, 0 decline, -c wrong), GRPO training (sample several answers per question, reinforce the best-scoring), the confidence signals, and the Learn-then-Test step that picks a confidence cutoff on held-out data so a stated error cap provably holds.

Phase 1 is done and Phase 2 is next. Training has not started.

### Should I hand-label Phase 1 data, or just skim it? (2026-12-11)

Neither a big labeling job nor a skim: a small, targeted hand check of about 60 random questions, about an hour.

- **Why not a big job:** the gold answers for answerable questions are already well covered. 4 blind writers matched 200 of 200, and the 5-copy check catches every planted mistake it tests except averages. Labeling thousands more by hand adds little.
- **Why not just skim:** every check so far was run by an AI reviewer, and the generator was AI-written too, so they can share blind spots. A paper reviewer will ask whether a human looked. One sentence answers it: "I hand-checked 60 random questions; N were valid."
- **Where to look hardest:** the questions to decline. "Ambiguous" (the question could mean two things) is a judgment call, and only a few dozen declines were reviewed. Check that each ambiguous one really has two readings, and that no unanswerable one can be answered with a clever join. Wording, whether a question reads like something a person would ask, is the other thing only a human judges well.
- **Suggested mix:** about 20 ambiguous, 15 unanswerable, 10 out of scope, and 15 answerable spread across the 7 shapes. Mark each valid, wrong, or awkward, with a note.
- **Side benefit:** it is the fastest way to learn what the data looks like.

### How was questions.jsonl created? (2026-12-11)

By rules, not by an LLM. `build.py` runs 4 steps in order, then mixes and writes the file.

- **SQL first, English second:** for each of the 480 designs, `questions.py` picks fill-in-the-blank patterns (46 templates across 7 shapes: filter, aggregate, group by, join, top N, subquery, date range). It fills in table names, columns, and cutoffs, writes the SQL, and only then turns the SQL into English with fixed phrasings. Writing the query first means the gold answer is exact by construction; an English-first approach would need someone to translate each question into SQL and could get it wrong.
- **Values come from the design, not from one copy:** cutoffs and category values come from each column's declared range, so "nightly rate above 3,000" means the same thing on all 5 filled copies.
- **Run it on all 5 copies, keep only what passes:** the query must run, return rows, have no ties at the top, change its answer when any one condition is dropped or any boundary moves by one step (`>` to `>=`), and give different answers on different copies. A failing query retries with fresh values, then is dropped.
- **Questions to decline:** `declines.py` writes 3 kinds using each design's own table and column words. Unanswerable: take an answerable question and hide a column its SQL needs, or ask about an attribute the design never had. Ambiguous: "performs best" with 2 or more possible measures, or "recently" with no cutoff. Out of scope: actions, forecasts, analysis, or real-world facts.
- **The mix:** each design keeps all its answerable questions and at most 3 declines per 7, split evenly across the 3 kinds: 13,440 lines, 9,600 answerable.
- **Repeatable:** every random choice is seeded from the design's ID, so the same command writes the same file.

One record: "Among rooms, which room types have an average nightly rate above 3,000?", gold SQL `SELECT room_type FROM rooms GROUP BY room_type HAVING AVG(nightly_rate) > 3000`, shape group_by, difficulty medium, returning 2, 2, 2, 3, and 3 rows on the 5 copies.

### How are the queries written, what tests do they pass, and how does the 70/30 mix work? (2026-12-11)

- **Writing a query:** each design records every column's role: a category (room_type), a number with a declared range (nightly_rate), a date, or a name. A template is a SQL pattern with blanks, such as `SELECT {category} FROM {table} GROUP BY {category} HAVING AVG({number}) > {cutoff}`, paired with an English pattern, "Among {table}, which {category} have an average {number} above {cutoff}?". The code finds a table with the right kinds of columns, fills the blanks, and picks the cutoff from the column's declared range rather than from the rows, so the question means the same thing on all 5 copies. 46 templates give each design many candidates.
- **The tests, run on all 5 copies:** the query runs and returns at least 1 row on every copy, and not just a 0 or an empty value; "top N" and "highest" questions have no ties, or there would be 2 right answers; a name in the answer is unique; dropping any one condition changes the answer on at least 2 copies; moving any cutoff by one step (`>` to `>=`) changes the answer on at least 1 copy; and the answer differs between copies, so no single guessed answer passes. A model's answer counts only if it matches on all 5 copies, and these tests make sure a careless answer cannot.
- **The 70/30 mix:** each design keeps all its answerable questions, 20 on average, and adds at most 3 to decline for every 7, about 8, split evenly across unanswerable, ambiguous, and out of scope. The result is 71.4% answerable. The reason is the reward: declining scores 0 and a wrong answer loses points, so if too many questions should be declined, the model learns to decline everything (abstention collapse). The plan keeps answerable questions at 70% or more, and Abstain-R1 used about the same split. Mixing per design gives every topic the same balance, so the later train and test splits match.

### What happens in Phase 2? (2026-12-11)

Phase 2 builds the judge: the code that decides whether a model's SQL is right. The reward and the guarantee both trust it, so the guarantee is only as honest as the judge.

- **Already built:** the safe query runner (step 2.1, `checker/execute.py`) and the speed test (step 2.6, rerun once the judge exists). Step 2.4, dropping questions whose gold answer is empty, is already true of the synthetic data, since Phase 1 keeps only questions with rows on every copy; it needs only a check.
- **Step 2.2, the comparison rules:** when do 2 query results count as the same? Row order is ignored unless the gold query sorts; repeated rows count; decimals round to 4 places or finer, because Phase 1's checks compare at 4; columns compare by position, not name; NULL equals NULL. Open questions: whether 3 equals 3.0, whether the text '2023' equals the number 2023, and whether an extra column makes an answer wrong.
- **Step 2.3, the judge (`checker/testsuite.py`):** run the model's SQL and the gold SQL on all 5 copies; the answer is right only if all 5 match.
- **Step 2.5, trap tests (`tests/test_checker.py`):** deliberately wrong queries that match on 1 copy by luck, such as an off-by-one filter or a constant answer. The judge must reject every one. Also: write statements refused, a runaway query timed out, broken SQL returns an error instead of crashing.
- **Gate G1:** passes when every trap is caught and at least 500 clean training questions remain.

Steps 2.2 and 2.3 are the research choices, reserved for the author to design.

### How should step 2.2 decide that 2 query results are the same, and can an LLM do it? (2026-12-11)

Full findings and sources: `research/notes/result_comparison.md`.

- **The harnesses disagree.** Spider's test suite compares rows as a multiset (order ignored, repeats counted) and allows columns in any order; BIRD and most RL rewards (Arctic's evaluation, OmniSQL, SkyRL) compare sets of rows on 1 database, the loosest rule; Spider 2.0 allows extra columns; TrustSQL rounds numbers to 3 places.
- **LLM judges agree with experts more than result matching does** (FLEX: kappa 87 against 62), but as an RL reward they get gamed: a reply opening "Thought process:" fooled 70B-class judges 67 to 81% of the time. So no LLM in the reward; an LLM may flag disagreements offline for a person to decide.
- **Formal checkers** (VeriEQL, Polygon, SpotIt) find wrong answers that result matching misses, but they take about a second per pair, cannot read `LIMIT`, and time out on some SQL. Use one offline to measure how often the 5-copy check still pays a wrong answer.
- **Proposal:** 7 rules: multiset rows; order only when the gold sorts; same column count, column order and names ignored; numbers by value rounded to 4 places (3 equals 3.0); text never equals a number; NULL equals only NULL; errors, timeouts, and truncated results are wrong.
- **Evidence for the 5-copy design:** a November 2026 GRPO study found that paying only when hidden database copies all match cut reward hacks from 54.1% to 1.9% and rejected none of 2,847 correct queries.

### What are the "5 database copies", and is the self-check an LLM grader? (2026-12-11)

- **5 copies:** each of the 480 database designs (one set of tables and columns) is filled 5 times with different made-up rows: 5 separate SQLite files, `data/instances/<design>/copy_1.sqlite` to `copy_5.sqlite`, same layout, different data. A wrong query can return the right rows on one filling by luck; it almost never does on all 5. Example: "patients older than 30" written as "30 or older" gives the same answer on a copy where nobody is exactly 30, and a different answer on a copy where someone is.
- **The self-check is not an LLM.** No LLM grades anything in this project. `checker/testsuite.py` is the judge: plain code that runs both queries and compares the results under the 7 rules. `checker/selfcheck.py` is a test of that judge: it feeds it every correct answer (all 9,600 must pass) and every deliberately broken one from the audit (each must fail). An LLM appears only in a proposed offline audit, not yet built, where it would flag suspect cases for a person to decide.

### The 5 database copies, with a real example (2026-12-11)

A design is a blueprint: table names and columns, no rows. Each design is filled 5 times with different made-up rows, giving 5 separate files with the same tables and different contents. Every question is asked of all 5.

Design `healthcare__public_health__03` has a `regions` table (name, area in square km). Copy 1 holds 10 regions: West 50.3, Coastal 65.85, ... South 4,297.39, North 8,424.51. Copy 2 holds the same 10 names with different areas, and its Valley is exactly 3,000.0.

Question: "How many regions are there whose area (square km) is under 3,000?" Gold: `WHERE area_km2 < 3000`. A careless model writes `<= 3000` ("3,000 or less").

- Copy 1: gold 8, careless 8. Fooled: no region is exactly 3,000.
- Copy 2: gold 5, careless 6. Caught: Valley is exactly 3,000, so "or less" counts it.
- Copies 3, 4, 5: 5 and 5, 5 and 5, 4 and 4. Fooled.

On copy 1 alone, the careless query would earn +1. The judge requires a match on all 5, so copy 2 exposes it. That is the whole point of the copies: one set of rows can hide a mistake, and a different set of rows reveals it. The filler deliberately puts round numbers such as 3,000 into some copies so this kind of mistake has a row to trip on.

### How do we know 5 copies are enough? (2026-12-11)

Partly we know, partly we don't yet.

- **What we know:** for the 3 kinds of mistake the audit planted, 5 copies catch every one. That is partly by construction: Phase 1 drops any question whose planted mistakes 5 copies cannot catch.
- **The margin differs by kind,** measured by how many of the 5 copies catch each planted mistake (2026-12-11):
  - Dropped conditions (7,690): 95% are caught by 4 or 5 copies, and none by fewer than 2. A wide margin.
  - Reversed sorts (1,377): all 5 copies catch every one.
  - Off-by-one boundaries, `>` for `>=` (3,797): 28% are caught by only 1 copy. A thin margin. Picking copies at random, 1 copy would miss about 42% of these, 3 copies about 13%, and 4 copies about 6%. The curve has not flattened at 5.
  - Averages and subqueries (906, exempt): 862 caught by no copy; the known gap.
- **Literature:** how the databases are chosen matters more than how many there are (Zhong et al. 2020); a few hidden copies cut reward hacks from 54.1% to 1.9%, not to 0 (Rai et al. 2026).
- **What we don't know:** how many of the mistakes the model actually makes slip past all 5. The cheap test: fill extra copies (6 to 20) of every design, which the seeded filler makes in seconds, and re-judge on them every answer the 5 copies accepted. The share newly rejected is the 5-copy check's leftover false-positive rate. If it is near 0, 5 is enough; if not, add copies or plant more cutoffs.

### Are 5 copies enough? The measurement (2026-12-11)

Full write-up: `experiments/copies/README.md`. 24,860 fresh wrong queries of 8 kinds, judged on copies 1 to 5 and on copies 1 to 20. For mistakes that change what a query computes (wrong column, wrong aggregate, wrong category or date, wrong LIMIT), 5 copies miss 14 of 12,146 that 20 catch, about 0.1%. Across all kinds they miss 599 of 16,839, about 3.6%; 10 copies would miss 1.8%. The misses gather in nudged cutoffs (9.4%), DISTINCT (41.4% of the 423 cases where it matters), and LEFT JOIN on parents with no children. Options: keep 5; use 10; use 5 for the reward and 20 for calibration and test; and fix the filler's blind spots. Open.

### Decision: 5 copies for training, 20 for grading (2026-12-11)

The training reward judges on copies 1 to 5; calibration, test, and every reported number are judged on copies 1 to 20. Copies 6 to 20 come from the same filler and seeds; each question is graded only on the copies where its correct answer is well defined (rows returned, no tie, unique names). After the rebuild, questions average 19.8 grading copies, 8,864 of 9,600 use all 20, and 46 keep only the first 5. The question set is unchanged.

### What does Phase 3 do? (2026-12-11)

Phase 3 has 3 steps and costs $0, or Modal free credit if I approve a cloud run.

- **3.1 Splits.** Whole topics go to one split, never single designs or questions, because designs from one topic share a table list and are near-copies. Each topic holds 224 questions (8 designs × 28). The proposal: hold out 1 of the 6 families entirely for the Phase 9 shift experiment (calibrate on one family, test on another), then give each of the other 5 families 4 topics to train, 2 to dev, 2 to calibration, 2 to test. That gives 4,480 training questions (a run draws about 2,400), 2,240 each for dev, calibration and test, and 2,240 in the held-out family. Splitting within each family keeps every split's mix of subjects the same. The alternative keeps all 6 families in every split and runs the shift experiment only across topics the model never trained on; it is weaker, because every family was seen in training.
- **3.2 The trial run.** 50 questions through the whole pipeline with the untrained Qwen3.5-2B, once with thinking on and once off. It records how long answers run, how often they hit the length cap, and how often the output parses as the required JSON. If the parse rate is low, I revise the prompt once on dev questions, then freeze it for the rest of the project. The recommended route is vLLM on Modal free credit, about an hour, which tests the exact stack training uses; the laptop route through llama.cpp may not support Qwen3.5-2B's architecture.
- **3.3 The "before" numbers.** Accuracy, how often the model declines, how often its output parses, and every failure. Every later before-and-after compares against these.

### Phase 3 in plain words (2026-12-11)

Think of it as a class with homework, a practice quiz, and a final exam. Each subject (a topic, such as hospitals or airlines) goes entirely into one pile, so the exam never repeats a subject from the homework; otherwise a good score could just mean the model memorized that subject. The piles: training (homework), dev (practice, for tuning), calibration (where the "how often it's wrong" promise is set), and test (the final exam). One whole family of subjects, such as everything about energy, is kept out of all of them and used later to check whether the promise still holds on subjects the model never saw. Then the untrained model takes a 50-question pop quiz, to see whether it follows the answer format and how it does before any training; that score is the "before" picture.

### Why 50 questions in the trial run? (2026-12-11)

50 comes from the original brief, and it is sized for finding problems, not for measuring a score. A problem that hits 1 answer in 20 shows up in a 50-question run about 92% of the time (1 − 0.95^50), so broken formats, answers cut off at the length cap, and thinking loops surface. As a score, 50 is too rough: if the model gets half right, the true rate could be anywhere from about 36% to 64% (a margin of about 14 points either way). So the trial stays at 50, and the "before" score should come from far more questions, such as the whole dev split (2,240), which a 2B model on a cloud GPU answers in minutes.

### Why hold one family out? (2026-12-11)

Each topic sits in one of 6 families (healthcare, finance, transport, retail, media, energy). Topics never cross piles, so the final exam is already a new subject, but from a family the model studied: it trains on dental care and is tested on veterinary care. Holding out one whole family adds a harder test: a subject from an area it never saw at all, such as oil and gas. That is closer to a real user's database, and it is what Phase 9 needs to show whether the "wrong at most X% of the time" promise survives a big change. The cost is 10 fewer topics for the other piles, which still leaves 4,480 training questions against about 2,400 used per run.

### Should we rotate which family is held out? (2026-12-11)

Rotating the held-out family through all 6 (leave-one-family-out cross-validation: repeat the experiment once per family, each time hiding a different one) would make the "new area" result rest on 6 families rather than 1. The catch is that the hidden family must be hidden from training, so every rotation needs its own trained model: 6 times the training runs. The 8-run matrix costs about $16–36; 6 rotations of it would cost about $100–200, far over the $30–50 budget. The cheap kinds of reshuffling already happen without retraining: gate G4 re-splits the calibration and test questions 1,000 times, and Phase 9 sets the promise on each family and checks it on every other. The middle ground: hold out energy for the main runs, and if money is left after Phase 7, train 1 or 2 extra models (about $2.45 each) with a different family hidden, to check that energy's result was not a fluke. The write-up names the 1-family limit either way.

### What would rotating the held-out family cost? (2026-12-11)

These use the plan's estimates in `results/spend.md`, not measurements: one 300-step training run costs about $2.45 at the central estimate, and about $2 to $4.50 across the range (the 8-run matrix at $16–36). The project's planned spend is about $16–36 plus a few dollars of API calls, against a $30–50 budget.

- Rotate everything (all 8 runs for each of the 6 families, 48 runs): about $96–216, central about $118. Does not fit.
- Rotate the decline-trained model and the accuracy-only baseline (2 runs for each of 5 more families, 10 runs): about $20–45, central about $25. Total project about $36–81; at the edge of the budget or over it.
- Rotate only the decline-trained model at c = 1 (5 runs): about $10–22, central about $12. Total project about $28–58; fits at the central estimate.

Modal's free credit ($30 a month, unverified for GPU time) could cover part of it. The real per-run cost arrives with the smoke test (step 5.4), so the rotation choice is best made then. The split code will take the held-out family as a setting, so any rotation costs only training money, not new code.

### What happens in step 3.2? (2026-12-11)

A test drive of the untrained Qwen3.5-2B before any training money is spent. I take 50 questions from the dev pile (never calibration or test), show the model each one exactly as training will (`data/generator/prompt.py`), and grade its answers with the judge (`checker/testsuite.py`). I run it twice: thinking on (it reasons out loud before answering) and thinking off. For each run I record how often the answer comes back in the required JSON format, how long the answers run, how often they hit the length cap, and how often the model loops. If the format often fails, I reword the prompt once, judged on dev questions, then freeze it for the rest of the project. It runs on vLLM (the fast text-generation engine training uses) on Modal's free credit, about an hour, after a go-ahead; this also catches setup problems a week before training. The "before" score (step 3.3) uses the whole dev pile, 2,240 questions, because 50 is too few for a score: if the model gets half right, the true rate could sit anywhere from about 36% to 64%.

### Which model, and should we test several sizes? (2026-12-11)

The model is Qwen3.5-2B, chosen in the plan's decisions table; SmolLM3-3B is the fallback if the 2B fails the smoke test (decision D5, settled at step 5.5). Qwen3.5's small series comes in 4 sizes from one recipe, 0.8B, 2B, 4B, and 9B parameters (released 2026-03-02), so a size ladder changes nothing but size. A size arm answers 2 questions the 2B alone cannot: does training to decline help small models more or less than bigger ones, and does the certified error bound hold at every size. Rough cost, scaling the plan's $2.45 per 2B run with model size (unmeasured; the smoke test gives the real number): 2 extra runs per size (accuracy-only and c = 1, 1 seed) at 0.8B, 4B, and 9B is about $35, and up to about $70 if runs cost twice the estimate. The cheap first step: run the untrained 0.8B, 4B, and 9B through step 3.2/3.3's test drive alongside the 2B, which costs little and shows whether the sizes differ before any training money is spent. Train the extra sizes only after the 2B passes gate G3 (no reward hacking), so money is not spent scaling a broken setup.
Sources: https://huggingface.co/Qwen/Qwen3.5-0.8B, https://huggingface.co/posts/danielhanchen/876804326224236

### Is the project still novel and publishable? (2026-12-11)

Full report: `reports/Abstain SQL novelty check.md`; notes in `research_notes/Abstain SQL novelty check/`. No paper does the whole thing: reward-train a small model to decline SQL questions, certify its error rate among answered questions with Learn-then-Test, and test that certificate across topic families. But 3 autumn 2026 preprints take the easy headlines. "Know When to Abstain" (arXiv 2611.31190) already applies Learn-then-Test to text-to-SQL, with huge untrained models, and shows it breaking from Spider to BIRD. Tail-CRC (2611.31065) already trains with RL and then certifies, in math. TAPS (2610.16318) finds that training for accuracy plus a confidence cutoff afterwards beats training to abstain. So the paper should be framed as a measurement study (when does a certified decline-to-answer system break under topic shift, and does reward training change that), not a new method. Reviewers will want 2 baselines: a confidence cutoff on the accuracy-only model at the same answer rate, and the untrained model with the same certificate; plus 3 seeds, and proof the 3 penalty levels behave differently. "Abstention as an Action" (2608.00301) blames the division by the group's spread for making every penalty act alike; our `scale_rewards=False` removes that step, which I should confirm by logging decline rates per penalty. Realistic venues: COLM 2027 (about late March, unconfirmed), ACL 2027 workshops (25 April), EMNLP 2027 via the May review cycle, TMLR as a fallback. The public GitHub repo describes the full method, so an early arXiv preprint protects priority.

### What did the untrained test drive show? (2026-12-12)

Full write-up: `results/zero_shot_test_drive.md`. 50 dev questions per size, so every number is rough. With thinking off, accuracy on answerable questions was 47% (0.8B), 56% (2B), 94% (4B), 94% (9B), and the share of should-decline questions actually declined was 7%, 7%, 71%, 100%. With thinking on and a 1,024-token cap, the 0.8B and 2B never finished reasoning (the 0.8B looped; the 2B kept re-reading the output rules), so they gave no answers; the 4B and 9B finished in about 270 tokens. So: the 2B has room to improve on both accuracy and declining, which suits it as the main model; the 9B is near the ceiling on this data; and for the 2B, thinking at this cap gives the reward nothing to work with (evidence for decision D2). The answer format is fine, so the prompt stays frozen.

### Does the 2B's thinking work with more room? (2026-12-12)

No. At a 4,096-token cap the 2B still ran out of room on 78% of 50 questions and closed its thinking on only 11. It got 8 of 36 answerable questions right (22%), against 20 of 36 with thinking off, while using about 29 times as many tokens per answer. Since training samples 8 answers per question, thinking would make each step about 29 times slower for a worse score, so I recommend thinking off for the 2B (decision D2). Cost: about $0.08 of credit.

### Should the project switch to frontier models? (2026-12-13)

No. Full write-up: `reports/Frontier versus small model.md`. Closed frontier models can barely be trained now (OpenAI's fine-tuning closes 15 December 2026, Claude cannot be fine-tuned, only Gemini Flash has a preview with custom graders), and none of the strongest return log-probabilities, which the certified guarantee needs. The frontier race belongs to labs with 100 to 1,000 times the compute, and frontier-written gold SQL is often wrong (34% to 66% in audits of BIRD and Spider 2.0). The good part of the idea is kept: add a harder tier of correct-by-construction questions so the 4B and 9B have room, use frontier models only to flag hard questions (by executing their SQL) and as baselines, and filter training questions to ones the 2B solves some of the time. First step: rerun the 4 sizes on at least 200 dev questions to confirm the data is too easy for the bigger models.

### What are the largest open-weight models we can fine-tune? (2026-12-13)

Full write-up: `reports/Open weight frontier models.md`. The very largest open models are Kimi K3.1 Pro (2.8 trillion parameters), Qwen3.8 (2.4 trillion), DeepSeek V4 Pro (1.6 trillion), and several at about 1 trillion; the best open model still trails the best closed one by 18 points on a 0 to 100 intelligence index. They can be fine-tuned only through a hosted service such as Tinker, at about $100 to $620 a run, with a rewritten training loop. On my own Modal setup the realistic ceiling is about 35 billion. Plan: extend the ladder to the dense Qwen3.5-27B, add the 35B mixture-of-experts model as a side arm, and use the untrained Qwen3.5-397B as the big open comparison point (it was the worst of 16 models at declining flawed SQL questions in PremiseSQL). Before any training, fix 2 library bugs: vLLM 0.32.0 ignores LoRA add-ons on dense Qwen3.5 (merge before evaluating, or upgrade), and TRL 1.17.1 drifts frozen weights (upgrade to 1.19.x).

### Small models plus frontier comparison, with the focus on hill-climbing? (2026-12-13)

Yes, with one guard. Training only small models (0.8B, 2B, 4B; the 9B as an untrained reference since it is near the ceiling) costs about $2 to $5 a run on Modal (estimate until the smoke test), and comparing against GPT and Claude through their APIs costs about $8 to $20 per model on the 2,240-question test split with batch pricing and reasoning off. The guard: hill-climbing plain SQL accuracy is crowded (Arctic-Text2SQL-R1, SQL-R1, ReViSQL), so the climb should target reliability, meaning right answers plus correct declines (TrustSQL's reliability score), where frontier models are weak (PremiseSQL, AbstentionBench). The loop: train, evaluate, find the question types the model still fails, add harder template questions for them, retrain; plot each round against flat lines for GPT and Claude. The certified error bound stays as the measurement at the end rather than the headline.

### Is the hill-climbing direction novel and publishable? (2026-12-13)

Yes as a combination, no as a method. Full verdict: `reports/Hill climbing reliability novelty.md`, from 6 sweeps of arXiv, GitHub, Hugging Face, OpenReview and 2026 proceedings. Nobody has published or released reward training of small SQL models on TrustSQL's penalised reliability score, a penalty sweep across sizes, failure-targeted template rounds aimed at decline types, or a certificate on the trained model; no 2026 frontier model has published RS(c) numbers. Taken: the failure loop itself (SwS, COAL-SQL), "small beats frontier at declining SQL" on its own benchmark without penalties (BAR-SQL), hidden database copies in the reward (Rai et al.), and template SQL for RL (RingSQL). To be publishable the paper must beat both frontier models and the decline-everything baseline at several penalties, test on TrustSQL, EHRSQL and ABISS rather than only its own templates, report several seeds, and include ablations. The group behind "Know When to Abstain" is the main threat, so an early arXiv preprint matters.

### What did the 200-question "before" score show? (2026-12-13)

Full write-up: `results/before_scores.md`. On a fixed subset of 200 dev questions (20 per SQL shape, 20 per decline kind), thinking off, the untrained 0.8B, 2B, 4B, and 9B got 41%, 54%, 89%, and 97% of answerable questions right and declined 5%, 5%, 67%, and 98% of the questions they should decline. On reliability at c = 1 they scored −39, −22, 65, and 95, against 30 for declining everything. So the untrained 2B is worse than declining everything at every penalty, which is the first bar training must clear; the 9B is near the ceiling; the 4B misses vague questions (declines only 20% of ambiguous ones) and collapses at high penalties. The 2B's weakest shapes are group-by (30%) and aggregates (40%). Cost: about $0.25 of credit.

### What did the full-dev "before" score show? (2026-12-13)

On all 2,240 dev questions, thinking off, the untrained 0.8B, 2B, and 4B got 37%, 55%, and 91% of answerable questions right and declined 5%, 2%, and 65% of the questions they should decline; reliability at c = 1 was −44, −20, and 67, against 29 for declining everything. Accuracy and decline rates agree with the 200-question subset to within 4 points. The 2B declined 12 of 640 should-decline questions and none of the unanswerable or ambiguous ones, so declining is the skill training has to create from almost nothing. Cost: about $0.33 of credit. Details in `results/before_scores.md`.

### Is RL prone to overfitting, since it chases a high score? (2026-12-13)

Partly, but the bigger risk is a different one. Two problems hide under "overfitting". Reward hacking: the model finds a flaw in the score and exploits it (Goodhart's law: a measure that becomes a target stops measuring). With a single database, 54% of rewarded SQL was actually wrong (Rai et al. 2026); the 5 copies are the defense, plus the hand audit in Phase 6. Overfitting to the training data: the model learns the generator's habits instead of SQL. Here the real danger is that the templated questions to decline may carry surface tells (certain words, certain shapes), so the model learns to spot wording rather than to check the schema. Studies comparing the two methods find RL usually generalizes better than copying answers (supervised fine-tuning), because it learns from its own attempts and changes the model a little at a time, but that is no guarantee. Defenses in the plan: test topics never seen in training, a whole held-out family, outside benchmarks built by other people (TrustSQL, EHRSQL, ABISS), short runs with a small add-on (LoRA), and picking checkpoints by dev score. One open option: a KL penalty, a pull back toward the original model, which the plan currently sets to 0.

### Does the wording alone give away which questions to decline? (2026-12-13)

Yes, partly. Full write-up: `experiments/wording_tells/README.md`. A word-counting classifier trained on question text alone, with no tables, separates ambiguous and out-of-scope questions from answerable ones perfectly on held-out topics (AUC 1.00; 0.5 would mean no signal) and unanswerable ones partly (0.77). Some cues are real (forecast words, vague words), some are template accidents: "our" appears in no answerable question. On ABISS, questions other people wrote, the same classifier drops to 0.64 overall. So it is a stated limitation for the paper, the outside benchmarks are the honest measure, and the templates get fixed before training (giveaway words added to answerable questions, answerable twins of decline questions, the missing-attribute template rephrased), with the probe rerun on every new tier.

### Did rewording the templates remove the wording shortcut? (2026-12-13)

Partly. I reworded answerable and decline templates without touching any gold query, rebuilt the questions, and reran the probe. The accidental cues are gone ("our", "list every", "highest first" no longer point to declining; giveaway-word coverage of ambiguous questions fell from 81% to 38%), but the scores barely moved: unanswerable 0.77 to 0.74, ambiguous and out-of-scope still about 1.00. Vague and forecast questions need their vague or future words, which answerable questions never use. The next step is answerable twins that use those words with a defined meaning. The step 3.3 "before" scores ran on the old wording and need a rerun (about $0.60) before training.

### Did answerable twins and table-dependent ambiguity close the wording gap? (2026-12-13)

No, because the table designs lack the columns they need: only 20 of 480 designs have 2 confusable columns, and only a handful of planned-date columns and clearly-good measures exist, so each fix reaches about 1% of questions or less. The probe barely moved (unanswerable 0.74, ambiguous 0.995, out of scope 0.999). Closing the gap means adding paired columns, planned dates, and good measures to the table templates. The new wording-gated baseline sets the bar: an untrained 2B that declines when the words say so scores 32 at c = 1, against 29 for declining everything.

### Did adding template columns close the wording gap? (2026-12-13)

It solved the supply problem but not the shortcut. Schema-dependent ambiguous questions went from about 20 to 399 (31% of ambiguous ones), and all 9,600 gold queries still pass the judge. But the probe barely moved (unanswerable 0.71, ambiguous 0.99, out of scope 1.00; ABISS 0.65), because the new questions name a bare attribute ("the date of each ...") that answerable questions never do. After 3 rounds the lesson is that a template generator always gives each kind its own sentence frames, so a wording-only classifier will separate them; the paper reports it as a limitation and uses the word-gated baseline and the outside benchmarks as the real tests. The step 3.3 before-scores and the baseline need a rerun on the rebuilt questions.

### The 4B and 9B do well; should I add harder SQL questions, vague ones or ones that compute across tables? (2026-12-14)

Yes, but aimed at where they actually fail, and built round by round rather than all at once. On the rebuilt questions the 4B and 9B already answer 92% and 94% of answerable questions right, so harder SQL is not where they lose points; declining is. The 4B declines 50% of the questions it should and only 14% of vague ones; the 9B declines 87%, and 70% of vague ones. Plan step 7.3 already builds harder families between training rounds, aimed at the failures step 7.2 finds; building them all now would erase the round-by-round climb the paper charts. The main model, the 2B, still gets only 53% right, so harder questions would give it groups where every answer is wrong, which teach GRPO nothing. Two things can start now: harder decline types (vague across 2 joined tables, partly answerable questions, tables with no link), and a fix to the judge's one weak spot, since it catches only about 1% of strict-versus-inclusive mistakes on computed values, exactly what "compute values across tables" questions would test.

### The baseline is already high, so wouldn't harder questions that lower it be better? (2026-12-14)

Only partly. The high number is accuracy; the score the paper reports is reliability, RS(c), and that is not high. On the full dev split the 2B scores −22 at c = 1, below the 29 that declining everything earns, and the 4B scores 60 at c = 1 but −1 at c = 4, again below 29. So there is plenty of room to climb at the penalties that matter, without making questions harder. Lowering the baseline on purpose also carries 2 risks: questions the 2B always gets wrong give GRPO no signal, and a reviewer will ask whether the gain comes from training or from the test. The useful version is a separate, labelled hard tier: cross-table computed values and harder vague questions, built correct by construction, used as the 4B's and 9B's training pool and reported as its own slice, while the current dev split stays the fixed yardstick every round is measured on. The judge's weak spot on computed-value comparisons needs fixing first.

### What will Phase 4 do, before it starts? (2026-12-14)

Phase 4 writes and tests the training code; no GPU training happens in it. The pieces: finish step 4.0 by adding a step that merges a trained LoRA adapter into the model before any scoring (vLLM 0.32.0 ignores adapters on these models); write the reward (`train/reward.py`), reusing `checker/answer.py` to read each answer and the judge to grade it on copies 1 to 5, with +1 for a right answer or right decline, 0 for declining an answerable question and −c otherwise; test every row of that table plus edge cases; write the GRPO training script, which reads one YAML config per run (8 answers per question, thinking off, LoRA rank 16, a 512-token cap); log the early-warning numbers per step, above all how often the model declines answerable questions, the sign of collapse into declining everything; save checkpoints and prove a run resumes from one; and extend the Modal runner to training. One snag: the laptop cannot load the GRPO trainer, because Windows Application Control blocks a pyarrow file it needs, so the planned 2-step dry run (step 4.7) and the resume test have to run in a small Modal container instead, for a few cents of credit.

### What is LoRA, and what do steps 4.0 to 4.2 do in detail? (2026-12-14)

LoRA (low-rank adaptation) trains a small add-on instead of the whole model: the 2B's 2 billion weights stay frozen, and training adjusts a pair of thin matrices beside some of its layers, a few million numbers in all, whose product is added to the frozen weights' output. It is cheaper, fits in less GPU memory, and the add-on is a small file. Step 4.0 adds a merge before every evaluation, folding the add-on into a copy of the weights, because vLLM 0.32.0 silently ignores the add-on on these models and would score the untrained model. Step 4.1 writes the reward: read the reply's final JSON object, decide whether it is SQL, a decline, or unreadable, run the SQL through the judge on 5 database copies, and pay +1, 0, or −c by the reward table. Step 4.2 tests it with hand-written fake replies, one per row of the table and per edge case, each with the reward it must get, so a bug in the reward shows up on the laptop rather than as a model trained on the wrong thing.

### What did Phase 4 build? (2026-12-14)

The training machinery, tested but not yet used for real training. The reward (`train/reward.py`) scores each answer with the same grader the evaluation uses, so the score the model trains on and the score I report cannot drift apart; 16 tests with hand-written fake answers check every row of the reward table. The training script (`train/grpo_train.py`) runs GRPO with LoRA from one YAML config, keeps thinking off, cannot read dev or test questions, logs the early-warning numbers with a collapse alarm, and checkpoints so a stopped run resumes. The merge step (`train/merge.py`) folds a trained adapter into the model before every evaluation, because vLLM 0.32.0 would otherwise score the untrained model. The Modal runner trains in the cloud with the database copies uploaded. A 2-step dry run of the 0.8B on a Modal L4 trained, saved, resumed, merged, and answered 20 questions for about $0.25 of credit.

### How was the grader created? (2026-12-14)

I built it in 3 layers across Phases 2 to 4, each tested before the next went on top. The answer reader (`checker/answer.py`, 2026-12-01) reads only the final JSON object in a reply and turns it into SQL, a decline, or unreadable, which costs the same as a wrong answer so the model can't dodge by mumbling. The sandbox (`checker/execute.py`, 2026-12-01) runs the SQL read-only, refuses anything but a single read query, stops it at 3 seconds, and caps it at 10,000 rows, because the reward runs model-written SQL millions of times. The judge (`checker/testsuite.py`, 2026-12-11) calls an answer right only if its result matches the gold query's result on every filled copy of the database, under 7 comparison rules I settled after a literature review (rows as a multiset, order only when the gold sorts, numbers at 4 decimal places, and so on); 1 copy is not enough, because a wrong query can return the right rows by coincidence. I proved it with planted traps: 11 wrong queries that pass on copy 1 and fail on later copies, all 9,600 gold queries passing against themselves, and every one of about 12,900 planted mistakes rejected. An experiment then set the copy counts: training grades on 5 copies for speed, every reported number on up to 20, since 5 copies missed 3.6% of mistakes 20 caught. `eval/grade.py` (step 3.2) wraps the 3 layers into 8 outcomes and the reward table, and the training reward (step 4.1) calls that same code. No LLM takes part anywhere.

### Is there an answer key for each database, and how is it made? (2026-12-14)

Yes: every answerable question's key is a gold SQL query, written first by a template and then turned into English by another template, so the key is right by construction. Questions to decline have "decline" as their key. Before a question is kept, its gold query must return rows on all 5 copies, every filter in it must change the answer, and a one-step boundary change (`>` for `>=`) must give a different answer on some copy. Blind writers matched all 200 sampled keys on all 5 copies. BIRD and TrustSQL ship hand-written keys, which I use as they are, minus any that return no rows.

### Why is the answer key a query rather than the answer rows, and why have several databases? (2026-12-14)

The grader does compare rows, not query text: many different queries are correct, so matching the text would mark right answers wrong. The key is stored as a query because each question is graded on 5 to 20 copies of its database, each filled with different data, so the right rows differ from copy to copy; the query produces the right rows for any copy, including copies added later. The copies exist because a wrong query can return the right rows on one set of data by luck: "spent more than $10" and "spent $10 or more" return the same customers on a copy where nobody spent exactly $10, and differ on a copy where someone did. Requiring a match on every copy catches those lucky wrong answers; 5 copies missed 3.6% of the mistakes 20 copies caught.

### What will Phase 5 do? (2026-12-14)

Phase 5 is the smoke test: the first real training spend, kept small. I train the 2B for 20 steps at c = 1 on a cloud GPU (8 questions a step, 8 answers each, thinking off), stopping at step 10 and resuming once. It checks 6 things: vLLM runs the 2B, rewards differ within a group of 8 (if all 8 answers score the same, GRPO learns nothing from that question), every early-warning number logs, save and resume work, the merged model answers 20 dev questions differently from the untrained one (proof the scoring sees the training), and peak GPU memory, which decides whether a cheaper 24 GB GPU can run the rounds. It then measures real seconds per step, runs 5 steps each on the 0.8B and 4B, and reprices the later rounds from measured cost. Gate G2: the 2B stays the main model only if every check passes; otherwise SmolLM3-3B replaces it. Estimated cost: at most $0.60 of Modal credit.

### Why did the measured training cost come out so much higher than planned? (2026-12-14)

3 causes. First, each step is slower than the guess: the plan assumed about 16 seconds a step for the 2B, from a guessed 800 to 2,000 tokens a second, and the smoke test measured about 25. Second, part of every step is a fixed cost that does not shrink with the model: the 0.8B took about 20 seconds a step against the 2B's 25, although it is less than half the size, so about 15 seconds of each step is probably spent outside the model itself, most likely grading 64 answers on 5 database copies each with 2 CPU cores, and vLLM pausing and reloading its weights around each update. The plan scaled the 0.8B's cost down by its size, so it missed by about 3 times. Third, Modal's A100 costs $2.91 an hour against RunPod's $1.79, about 1.6 times as much. If the fixed cost is the grading, more CPU cores would cut it cheaply.

### Why does the frontier-model comparison cost so much when I only run them, not train them? (2026-12-14)

Because I rent their answers by the word rather than renting a GPU by the hour. My own models are small enough to run on one rented GPU, so 2,240 answers from the 2B cost a few cents of GPU time. Frontier models are too large to run myself; their makers charge per token (a word piece) read and written, at prices set for very large models. Every question carries its whole database layout, about 560 tokens, so one pass over the 2,240 test questions is about 1.25 million tokens read plus the answers written, for each of 3 models: about $8 to $20 per model at batch (half) price, $24 to $60 for 3 (estimates). It shrinks fast: the 200-question dev subset costs about $1 to $4 per model, a smaller model in each family (Sonnet rather than Opus) cuts it further, and the 5-sample confidence check is the part that multiplies it by 5.

### Can I use my Claude and Gemini subscriptions instead of paying for the API? (2026-12-14)

Not for the measured comparison. A chat subscription pays for chatting by hand; it does not include API access (the programmatic way to send requests), which both companies bill separately per token. Pasting 2,240 questions into a chat window by hand is days of work, and the chat apps add their own hidden instructions, may switch model versions, and do not let me fix settings such as reasoning off, so the numbers would not be a clean, repeatable measurement a reviewer would accept. Running the questions through Claude Code in this session has the same problem: it carries its own instructions and tools. The subscriptions are fine for spot-checking a few questions by hand. The cheap route is to shrink the job: the 200-question dev subset costs about $1 to $4 per model, so about $3 to $12 for all 3, and Google's free API tier may cover Gemini (unverified).

### How will I train the models and compare them with frontier models? (2026-12-14)

Training: each training question goes to the small model 8 times; the grader scores each answer (+1 for right SQL or a right decline, 0 for declining a question it could answer, −c for anything wrong); GRPO nudges the model toward its better-scoring answers. After each round I look at what it still gets wrong, add harder questions of those kinds, and train again, for up to 3 rounds. I do this for the 0.8B, 2B and 4B. Comparison: every model answers the same 2,240 test questions, which no model trained on: my trained models, the same models untrained, and 3 frontier models (one Claude, one GPT, Gemini), which only answer and are never trained. Each gets the reliability score at 3 penalties for a wrong answer (c = 0.5, 1, 4), beside the score for declining every question. The frontier models get the same prompt, are also told to check each question for flaws, run with reasoning off, and go through each company's batch API. The claim to test: a small trained model that declines when unsure can be more reliable than a large model that always answers, especially when wrong answers are costly.

### How does train/grpo_train.py work? (2026-12-15)

It runs one GRPO training job from one YAML settings file, in 6 stages. It reads the file, fills in the defaults (the loss settings, LoRA rank 16, 8 answers per question), and refuses bad values before any GPU time, such as thinking switched on or a batch size TRL cannot split into groups of 8. It loads the training questions, never dev or test, drops the questions to decline for the accuracy-only baseline, and turns each into the exact prompt the model sees in evaluation. It builds the reward from train/reward.py, which grades each answer with the same grader the results use. It sets up GRPO through TRL: vLLM writes 8 answers per question, the reward scores them, and LoRA (a small trainable add-on beside the frozen model) is nudged toward the better-scoring answers, 8 questions per step. Along the way it logs every step's numbers to metrics.jsonl, writes every graded answer to completions.jsonl, raises a collapse alarm if declining answerable questions climbs past 50%, and saves a checkpoint every 25 steps so a stopped run resumes. At the end it saves the final adapter to final/.

### How does the LoRA add-on nudge the model toward the better-scoring answers? (2026-12-15)

The model writes an answer one token at a time, and at each token it assigns a probability to every possible next token. GRPO compares the 8 answers to one question: each answer's advantage is its score minus the group's average (with dr_grpo and scale_rewards none, it is not divided by the spread). For example, 3 right answers (+1), 4 wrong (−1) and 1 decline (0) average −0.125, so a right answer's advantage is +1.125, a wrong one's −0.875, and the decline's +0.125. Training then changes the weights so every token of an above-average answer becomes a little more likely and every token of a below-average answer a little less likely, in proportion to the advantage. Only the LoRA matrices move: each adapted layer computes W·x + B·A·x, where W is the frozen original and A and B are 2 thin trainable matrices (rank 16), so the gradient updates A and B alone. The steps are deliberately small: a learning rate of 1e-6, and clipping that stops any token's probability ratio moving more than 20% from the answer-writing model in one update. Over hundreds of steps, the habits behind right answers and right declines become more likely and the habits behind wrong answers less likely. A group where all 8 answers score the same has zero advantage everywhere and teaches nothing, which is why the difficulty filter exists.

### How do I check the model is not reward hacking? (2026-12-15)

3 layers. Prevention, in the reward itself: an answer is right only if it matches the gold result on all 5 database copies, so a lucky query fails on another copy; no gold answer is empty, so junk SQL that returns nothing cannot score; unreadable output costs as much as a wrong answer, so the only safe exit is an explicit decline; SQL on a question that should be declined is wrong even if it runs; the sandbox allows one read-only query under a time and row limit, so the model cannot change or stall the database; and an extra column is wrong, so it cannot cover 2 readings at once. Detection during training: every step logs decline rates, unreadable share and length; the collapse alarm fires if declining answerable questions climbs past 50%; and every graded answer is saved, so step 6.2 reads 100 by hand at steps 100, 200 and 300, with automatic flags for empty or constant SQL, declines on answerable questions, answers at the length cap, empty decline reasons, and empty-looking answers that still scored correct (which would mean a checker bug). Gate G3 holds the rounds until that audit finds nothing. Checks after training: the reward grades on copies 1 to 5 but every reported score uses up to 20 copies, so a model that learned the 5 copies' quirks drops there (step 11.5 reports 1, 5 and 20 copies side by side); dev and test questions come from topics training never saw; the outside benchmarks use other databases and other graders. 2 gaps remain. The reward never checks the decline reason, so a right decline for the wrong reason still earns +1; only the hand audit catches it. And the questions to decline carry wording cues: a keyword-only classifier spots them with an AUC of 0.90, so the model could learn the wording rather than the problem. The word-gated baseline and the held-out topic test exist to measure exactly that.

### Why is Thunder Compute so much cheaper than Modal? (2026-12-15)

Mostly because they sell different things. Modal sells convenience: it starts a GPU container when a job arrives, bills by the second only while it runs, stores the model and outputs on its own disks, and shuts everything down after, and its price carries that machinery plus its margin on capacity it rents. Thunder rents a bare machine by the minute: I install everything, and I pay for setup and idle time too. Thunder has also built its business on packing GPUs more tightly, at least at first by attaching GPUs to machines over the network rather than physically, which lets one card serve more customers; its current docs do not say how much of that remains, so that part is unverified. It is also a young company pricing low to grow, with fewer guarantees. For long jobs like 2-hour training runs the idle time is small, so the lower hourly price wins; for short jobs such as 5-minute scoring passes, Modal's per-second billing and free credit win.

### Can some runs train on Modal and others on Thunder without making the results inconsistent? (2026-12-15)

Yes, with rules. Both providers run the same code, the same exact packages from uv.lock, the same settings files and seeds, on the same GPU model (an A100 80 GB), so the training method is identical. What differs is low-level numerics: GPU drivers and the hardware path can change floating-point rounding, so 2 runs of the same config will not match bit for bit. But training already samples answers at temperature 1.0, so 2 runs on the same provider with different seeds differ far more than that; a provider switch acts like a different random seed, and the repeated seeds in the plan measure exactly that spread. The rules: keep each paired comparison on one provider (round 0's baseline and abstention runs together, a round's seeds together); never move one run halfway between providers; score every model on the same machine type, Modal's L4, as all the "before" scores were, so evaluation hardware never differs; record the provider, GPU and driver in each run's run_config.json; and before the first Thunder run, check parity by scoring the same merged model on both with greedy decoding, where answers should match apart from the 1 or 2 in 20 that batching changes on any single machine.

### Did the difficulty filter make the questions harder? (2026-12-15)

No. It changed no question and wrote no new ones; it only chose which existing training questions to train on. It kept the ones the untrained 2B gets right on some of its 8 tries but not all, because only those give GRPO answers to compare, and dropped 732 it never got right and 74 it always got right. On balance it removed more hard questions than easy ones. Harder questions come later: step 7.3 adds new template families aimed at what the model still gets wrong after each round.

### What is the research experiment, in brief? (2026-12-15)

I am testing whether a small open model can be trusted with text-to-SQL once it learns to decline. The models are Qwen3.5 at 0.8B, 2B and 4B parameters, with the 2B as the main one. Training is reinforcement learning with GRPO: each question goes to the model 8 times, each answer scores +1 for right SQL or a right decline, 0 for declining a question it could answer, and −c for anything wrong, and the model is nudged toward its better-scoring answers. Up to 3 hill-climbing rounds each add harder questions aimed at what the model still gets wrong. Every answer is graded by running the SQL on 5 copies of the database, never by an LLM judge. The test is 2,240 questions no model trained on, answered by the trained models, the same models untrained, and 3 frontier models that are only tested, each scored with TrustSQL's RS(c) at c = 0.5, 1 and 4 beside the decline-everything floor. The claim: a small model that declines when unsure can beat a large model that always answers, most of all when wrong answers are costly. A statistical certificate on each trained model's error rate is the final check. Full detail: [plan.md](../plan.md).

### Do AI tools still invent references when writing papers, and what do researchers think of AI-written papers? (2026-12-15)

Yes, they still invent them. A 2026 test of 13 models found every one invented some citations, from 14% to 95% of what it produced. Deep research agents, which search the web first, give real links over 94% of the time, but only 39% to 77% of the claims they cite match what the source says. In published work the problem is growing: a Lancet audit of about 2.5 million biomedical papers found papers with at least 1 invented reference rose from 1 in 2,828 in 2023 to 1 in 277 in early 2026, and about 1% of papers accepted at NeurIPS 2025 had one. NeurIPS, ICLR, ICML and ACL now treat invented references as misconduct and desk-reject for them. Researchers broadly accept AI for editing and translation and reject it for writing the substance: in one 2026 survey, 87% opposed AI drafting full papers. For my paper, every reference in `paper/` needs checking that it exists and that it says what I claim. Full detail: [research/notes/ai_written_papers_sentiment.md](notes/ai_written_papers_sentiment.md).

### What is vLLM? (2026-12-16)

vLLM is an open-source engine for running a language model fast on a GPU: it takes many prompts at once and writes their answers in parallel, packing the GPU's memory tightly so it can keep many answers in progress. I use it in 2 places. In evaluation it writes every model's answers to the dev and test questions. In training it writes the 8 practice answers per question at each GRPO step; TRL runs it inside the same process as the trainer ("colocate" mode) and copies the updated weights into it before each round of answers. Without it, writing 64 answers a step would take several times longer.

### Why is reasoning switched off? (2026-12-16)

Only for my own models, and because of a measurement (decision D2, results/zero_shot_test_drive.md). With reasoning on, the untrained 2B never finished thinking within 1,024 tokens; with 4,096 it still ran out of room on 78% of questions and got 22% of answerable questions right, against 56% with reasoning off, while using about 29 times the tokens. Training writes 8 answers per question at every step, so 29 times the tokens would multiply the cost of every run. The 4B and 9B reason briefly and fine, but one setting across all sizes keeps model size the only thing that changes between them. The frontier models are not switched off, because the top ones cannot be: they run at their lowest reasoning setting, and the write-up says so beside their scores.

### Is there one API that reaches the best model of every frontier lab, and what would the frontier tests cost? (2026-12-16)

Yes. OpenRouter sells Claude Fable 5.2, GPT-6.3 Astra and Gemini 4 Carbon on one key and one prepaid balance, at each lab's own price, with the half-price batch route (requests queued and answered within 24 hours) and a 5.5% fee on card top-ups. Vercel AI Gateway does the same with no markup, but its card fee and version reporting are unverified. Requesty and Eden AI list the models but have no confirmed batch route, so they cost double. No big cloud except Databricks carries all 3 labs, and no free or student credit pays for Claude. Going direct to the 3 labs stays the cheapest by that 5.5%, at the price of 3 accounts. None of the 3 top models can turn thinking off, and thinking bills as output, so a full test-split pass on all 3 is about $104. I recommend 3 experiments for about $47: a 5-question settings test ($0.23) that measures the real thinking length, the gate G6 run on 200 dev questions with 2 prompt wordings ($18.52), and a final test on a fixed 600-question sample ($27.78). 3 optional ones add about $18: a high-effort thinking check, each lab's cheap model for a cost-against-reliability chart, and a repeat run to measure run-to-run noise. Full detail: results/router_options.md.

### How many parameters do the frontier models have, and which models do I train? (2026-12-16)

Nobody outside the labs knows. Anthropic, OpenAI and Google do not publish parameter counts (the number of adjustable weights inside a model) for Claude Fable 5.2, GPT-6.3 Astra or Gemini 4 Carbon, so any figure is a guess; outside estimates for top models run to hundreds of billions or more. The paper states the size as "undisclosed" and compares on price instead: a frontier answer costs about 1 to 2 cents, against a fraction of a cent on a rented GPU for my models. I train 3 open models from Alibaba's Qwen3.5 family: 0.8 billion parameters, 2 billion (the main model) and 4 billion. The 9 billion model is scored but never trained, since it already sits near the ceiling.

### Will the 4B beat the frontier models after reward training? (2026-12-16)

My prediction, before any frontier score exists: not across the board, but at high penalties, yes against at least one. The untrained 4B already gets 92% of answerable dev questions right, so SQL is not its weakness; declining is. It declines 50% of the questions it should, and only 14% of the vague ones, and scores 60 on reliability at c = 1 (on a 100-point scale), against 84 for the untrained 9B on the 200-question subset. Frontier models think before answering, so they will likely catch more of the vague questions and score high at c = 1. My edge is the penalty: I train the 4B to stay quiet when a wrong answer is expensive, and frontier models are not tuned for that, so the gap should favor my model as c rises to 4 and 10. 2 caveats cut the other way: my models train on questions from the same generator as the test, which favors them, and the outside benchmarks are where that advantage disappears. The frontier dev-subset run (about $9 for one wording) gives the real bar.

### What is the reward function? (2026-12-17)

Every answer the model writes gets one score, set by a penalty c (the cost of a wrong answer). A right answer earns +1: its SQL runs on copies 1 to 5 of the question's database and returns the same result as the gold query on every copy. Declining a question that should be declined also earns +1. Declining a question that has an answer earns 0. Everything else costs −c: wrong SQL, SQL that errors or runs past the time limit, any SQL on a question that should be declined, and a reply that cannot be read or is cut off at the length cap. The current run uses c = 1. The reward is not computed in train/reward.py: it calls eval/grade.py's grader, so training and evaluation score an answer with the same code and the model cannot learn a gap between them. GRPO then compares each answer with the other 7 answers to the same question: the answer's advantage is its score minus the group's average, so the model is pushed toward answers that beat their siblings. The accuracy-only baseline pays +1 for a right answer and 0 for everything else, with no option to decline.

### Why are there 200 practice questions and 600 final-test questions? (2026-12-17)

They come from 2 different splits with 2 different jobs. The dev split (2,240 questions) is where I make decisions: which prompt wording is fair, which checkpoint to keep, whether a round helped, whether gate G6 passes. The 200 are a fixed, balanced slice of it, 20 from each of the 7 SQL shapes and 20 from each of the 3 decline kinds, so the expensive frontier models can be compared on it for about $9 instead of about $104. The test split (another 2,240 questions, from held-out table designs) is touched only for the final reported numbers, after every decision is made, so no choice was tuned to it; tuning on the test would be studying the exam's answer key. The 600 is my proposal to save money on the frontier models: a fixed random sample of the test split, with my models scored on the same 600 so the comparison is paired. My own models also get the full 2,240, which costs cents.

### Which questions score the Qwen models at the end, and how do the frontier models get the same test? (2026-12-17)

During the project the Qwen models are scored on the dev split, the 200 slice for quick checks and the full 2,240 for decisions that matter. At the end each final model is scored once on the full test split (2,240, cents of GPU time) and on the fixed 600-question sample of it that the frontier models also answer; the 600 numbers are the head-to-head. The frontier models get the same things my models get: the same question ids, the same frozen prompt text built by data/generator/prompt.py, the same JSON answer format, the same grader (eval/grade.py on up to 20 database copies, with unreadable or cut-off replies scored wrong), and the same penalties c. 4 differences cannot be removed, so I report them: the frontier models always think (I use the lowest setting and run a high-effort check on 100 dev questions); their answer cap is 8,192 tokens because thinking counts against it; my models answer greedily (temperature 0) while the frontier APIs refuse a temperature setting, so a repeat run on the 200 measures their run-to-run noise; and each model is pinned to a dated version and served only by its own lab, with the version recorded on every row. Prompt fairness is settled on the 200 dev questions: 2 wordings for each prompted model, the better one carried to the test.

### How will the round-1 questions be built? (2026-12-18)

The same way round 0's were: from code templates, not from an LLM. The generator in `data/generator/` already builds a database design, fills 5 copies with made-up rows, writes a gold SQL query from a pattern, and turns that query into a plain-English question. Round 1 adds new patterns aimed at the round-0 failures: 2 similar columns (mostly date pairs), action requests that read like queries, vague words such as "recently", "best in each group", grouping through a join with a `name` decoy, EXISTS and NOT EXISTS, and WHERE plus HAVING. Most come as twins: one version to decline and one that states the missing piece and should be answered, so the model learns the difference rather than declining a whole topic. Every new pattern passes the existing keep rules (the gold query returns rows on all 5 copies, each condition changes the answer, and planted mistakes get caught), and I hand-check a sample. The questions go only on training topics, so the 2,240 dev questions stay untouched and comparable. The trained round-0 2B then answers each new question 8 times, and I keep the ones it gets right sometimes but not always, the same difficulty filter as round 0. That filter run is the only cost, well under $1 of GPU time.

### How can hard questions help the model improve? (2026-12-18)

"Hard" here means hard but not hopeless: questions the model gets right on some of its 8 tries and wrong on others. GRPO learns only by comparing those tries. On a question where 3 of 8 tries are right, the 3 right tries score above the group's average, so the model is nudged toward whatever it did in them, and away from the 5 wrong ones. On a question it always gets right, all 8 tries score the same, there is nothing to compare, and the model learns nothing; the same holds for a question it always gets wrong. So the useful questions sit just past what the model reliably does, and the difficulty filter keeps exactly those (right on 1 to 7 of 8 tries). As the model improves, more of round 0's questions become ones it always gets right and stop teaching it; round 1 aims new questions at the spots where it still wavers.

### How did I build the round-1 questions? (2026-12-18)

From code, not from an LLM. Each new pattern is a small template that takes a database design, writes a gold SQL query for it, and turns that query into an English question. The patterns aim at round-0 failures: the top row in each group, grouping through a parent table, EXISTS and NOT EXISTS, WHERE plus HAVING, two-step joins, 2 similar columns (such as 2 date columns), action requests that read like queries, vague cutoffs such as "recently", and joins through a hidden column. Most come as twins: a version to decline and a version that names the missing piece and should be answered, so the model learns the difference rather than declining a whole topic. Every question passes the round-0 keep rules (a non-empty answer on every database copy, every condition changes the answer, the answer differs between copies). Round 1 adds planted mistakes: each question carries likely wrong queries, and the question is dropped unless the grader marks every one wrong. An ambiguous question must have 2 readings that give different answers on every copy. I also dropped questions over 2 tables linked more than one way, and grading copies where ties or repeated names make the right answer unclear. Questions use only training topics; a separate set of 1,914 on the dev topics is for checking and never trained on. 2 agents wrote the answerable and decline templates in parallel, I wrote the shared checks and the assembler (data/generator/round1.py), and 2 independent reviews hand-checked 125 questions and found no wrong answers. The result is 3,814 training candidates, 75% answerable, before the difficulty filter.

### Should a researcher hand-review synthetic data, and what is the best approach? (2026-12-18)

Yes, but as a sample checked against a rule, not a read-through of everything. The approach that works runs in layers. First, automatic checks on every question: the gold query runs and returns a non-trivial answer on every database copy, every condition changes the answer, planted mistakes get caught, and no question duplicates a test question. These catch the mechanical errors on all items at almost no cost. Second, a hand review of a random sample drawn evenly from every template, because synthetic errors are systematic: one bad template produces hundreds of bad questions, so the unit to fix is the template, and the sample has to reach every one. The review works best blind: the reviewer reads the question and writes their own answer before seeing the gold, so they judge the question rather than nod along to the given answer. A second independent reviewer shows whether the verdicts agree. Third, the sample size sets what the review can claim: 0 errors in n reviewed items puts the true error rate below about 3/n with 95% confidence (the "rule of three"), so 0 in 100 means under about 3%. Fourth, review where errors concentrate, not only at random: the questions the model never gets right are either very hard or broken, so they are the cheapest place to find a bad gold answer. This project did the first 3 layers: automatic keep rules and planted mistakes on every question, the gold answers of 400 random questions through the real grader, a 200-question blind audit in round 0, and 2 independent reviews of 125 round-1 questions that led to about 10 template fixes. The fourth layer is open for round 1: the filter dropped 976 questions the model never got right, including 83% of the top-1-per-group questions.

### Can the 4B get close to the frontier models? (2026-12-18)

Closer than I first said. On the 200-question dev subset the untrained 4B already answers 95.7% of the answerable questions right, as many as Gemini 4 Carbon (95.0%). Its whole gap is declining: it declines 80% of the unanswerable questions, 20% of the vague ones and 60% of the out-of-scope ones, where all 3 frontier models decline 100%. That gap is exactly what reward training moves: round 1 took the 2B to 95%, 65% and 80% on the same 3 kinds. If the 4B reaches the 2B's decline rates and keeps its accuracy, it scores about 82 at c = 1 on that subset; at 95%, 90% and 95% it scores about 93, against 94.5 for Carbon. 2 things could stop it: training also taught the 2B to decline 18% of answerable questions, which would cost the 4B accuracy it now has, and the vague questions need careful reading that the frontier models, which always reason first, do better. GPT-6.3 Astra (100) and Claude Fable 5.2 (99) stay out of reach, because the 4B would need to be perfect. So the 4B is the project's best chance at gate G6, which needs only 1 frontier model beaten.

### What was the goal for the 2B, and how many rounds were planned? (2026-12-18)

The 2B is the main model: the plan uses it to show that reward training plus hill-climbing rounds raise a small model's reliability score, and to compare it with the frontier models. It plans up to 4 rounds, round 0 to round 3. Round 0 trains on the original questions after a difficulty filter; each later round finds the question types the model still fails, builds harder questions aimed at them, and trains again from the last round's model. The rounds stop early after any round whose dev gain is inside the noise, because another round is then unlikely to pay. Gate G6 sits after round 1: the round-1 2B should beat both "decline everything" and at least 1 frontier model at 2 of the 3 penalties on the 200-question subset, and passing it triggers the preprint. 2 rounds are done. Round 0 took the 2B from −19.2 to 51.8 at c = 1 on the 2,240 dev questions, and round 1 to 55.9 (+4.1, outside the noise), so rounds 2 and 3 are still allowed. G6 fails for the 2B: it beats "decline everything" (30) but not the frontier (94.5 to 100). The plan's answer to that is to keep the rounds as a reported result, lean the paper on the size comparison and the certificate, and the 4B is now the better candidate for the frontier comparison.

### Did round-0 training make the 9B worse than the untrained 9B? (2026-12-19)

No; it left the 9B where it was. On the 2,240 dev questions at c = 1 the trained 9B scores 86.7 and the untrained 9B 87.0. The 0.3-point drop is inside the noise: a paired bootstrap (10,000 resamples of the same questions) puts the difference between −1.1 and +0.5. Right answers, declines and mistakes by question kind barely moved. The cause is the training set, not a broken run. GRPO learns only from questions where the 8 tries score differently, and on 75% of the 9B's training groups all 8 tries scored the same, against 55% for the 4B. Part of that was by design: the 9B's own difficulty filter kept only 725 answerable questions, so I added 1,653 answerable questions it always got right, to stop it from learning to decline answerable ones. Those anchors did their job (it declined 0.1% of answerable questions) but taught it nothing new, and most decline questions were ones it already declined. The 9B was already close to its ceiling on these question types: 98% of answerable questions right on dev. Its weak spot is vague questions (69% declined), so a 9B round 1 would need harder vague-question twins, not more of round 0.

### After round 0 on the 2B, 4B and 9B, should I run the same rounds on all 3 sizes or focus on one? (2026-12-19)

Neither in pure form. Published work runs one shared recipe on every size for the main result, with each model's questions filtered for its own difficulty, and puts the controls and ablations on one cheap size (Meta's RL scaling study, TruthRL, and the text-to-SQL RL papers SQL-R1, Reasoning-SQL and Arctic all do this). So: round 0 on all 3 sizes with 3 training seeds each, and the depth (rounds, the compute-matched control, a control with new questions not aimed at failures, penalty seeds) on the 2B, the cheapest size and the only one with rounds. The 9B's round 0 has to be redone first: 75% of its training groups had zero reward variance and 1,653 of its questions were always-right anchors, so it was a starved test, not evidence of a ceiling; the field (DAPO, SimpleRL-Zoo, online difficulty filtering) treats that as a data problem. Seeds are the cheapest credibility gain: almost no text-to-SQL or abstention RL paper reports repeated training runs, and a 1.5B GRPO study saw seed spreads of 2.9 to 12.9 points, so the 2B's +4.1 from round 1 is not yet proven. The 4B and 9B both stop at about two thirds of vague questions declined, so the next data for every size should be vague-question minimal pairs. Full plan about $63 of GPU; fallback about $24. Report: reports/Next experiment across model sizes.md.

### Can a 9B trained on harder questions climb to the frontier models? (2026-12-19)

Up to Gemini 4 Carbon's level, possibly; past Claude Fable 5.2 and GPT-6.3 Astra, no. On the 200-question subset at c = 1 the trained 9B scores 88 and Gemini 94.5. Each question that flips from wrong to right adds 1 point. The 9B's misses there are 6 vague questions it answered instead of declining (5 wrong SQL, 1 cut off), 4 wrong answers to answerable questions, 1 unanswerable and 1 out-of-scope question it answered. Declining every vague question would bring it to 94, level with Gemini; beating Gemini needs that plus 1 more fix. Fable (99) and Astra (100) would need it to be close to perfect. So the 9B's chance rests on one skill, declining vague questions, which no trained model here has yet pushed past about 70%, and which the frontier models probably get from reasoning before they answer. The 200 questions are also noisy (2 or 3 flipped questions move the score that much), so the real comparison is the 600-question final test. The trained 4B also scores 88 with the same vague-question gap, and its runs cost less, so a vague-question round is worth trying on both.

### What do the 3 abstention papers say, read in full? (2026-12-19)

I read "Abstention as an Action" (arXiv 2608.00301), Abstain-R1 (arXiv 2604.17073) and "The Hallucination Tax of Reinforcement Finetuning" (arXiv 2505.13988) cover to cover. Most numbers my report took from snippets hold. One claim did not: "Abstention as an Action" proves that the wrong-answer penalty acts like 1 only when GRPO divides rewards by the group's spread and few samples answer; Dr. GRPO without that division, which my runs use, keeps the penalty's effect, so the paper does not explain why my 2B trained at c = 0.5 and c = 1 scores alike. 3 findings carry over. In my reward, declining an answerable question beats answering it whenever the model's chance of being right is below c/(1+c) (0.5 at c = 1), which matches the 2B declining 17% of answerable questions while the 4B and 9B, accurate on almost all of them, decline almost none. Abstain-R1's main fix for over-declining is a penalty for declining answerable questions (−1, where I give 0); without it its 3B declined 36% of them. Hallucination Tax found 30% unanswerable training data safe and 50% harmful, so my 30% to 35% mix is fine. None of the 3 repeats a training run. Report: `reports/Three abstention papers read in full.md`.

### For the 9B rerun, do I filter out the questions it got perfectly right, add vague questions, and add harder questions? (2026-12-20)

Close, but the order runs the other way and the filter cuts both ends. First I build a large pile of new questions: the harder round-1 patterns, new harder templates, and vague-question pairs (each vague question beside a near-identical clear one). Then the 9B answers every question in the pile 8 times, and I keep only the ones it gets right 1 to 7 times out of 8. Questions it always gets right go, and so do questions it never gets right: in both cases all 8 tries score the same, so GRPO has nothing to compare and learns nothing. The same rule applies to the questions it should decline. I keep generating until about 2,400 questions survive, then train on those alone, with none of the always-right padding the first 9B run used.

### Why did the 9B trained on harder questions score worse on the 200-question subset? Were the harder questions unrepresentative of it? (2026-12-20)

Mostly not; the drop is 4 questions. On the 200-question subset at c = 1 the retrained 9B scores 85.0, against 89.0 untrained and 88.0 for the first round. Compared question by question with the untrained 9B, only 4 of the 200 answers changed outcome: 3 answerable questions went from right to wrong and 1 unanswerable question went from declined to answered. Each such flip costs 1 point on a 200-question set, so 4 flips is the whole 4-point gap. On the full 2,240-question dev split, which contains those 200, the retrained 9B is 0.2 points ahead of the untrained one (95% interval −0.8 to +1.2), so the bigger test shows no harm. The training pile was skewed on purpose (harder patterns and more questions to decline than the dev split has), but the full dev split is the fair check and it shows no drop. The real finding is that training changed almost nothing, not that it made the model worse. The 200-question subset also moved 8 points between seeds of the 2B, so it can't separate runs this close.

### What do all the results so far add up to? (2026-12-21)

5 things. First, training teaches small models to decline, and that is nearly the whole gain: the untrained 2B declined 2.8% of the questions it should have declined and the round-0 2B about 73%. Second, size matters more than rounds: one round took the 4B from 64.4 to 84.3 at c = 1, while 2 rounds took the 2B only to about 57. Third, the 9B did not move (87.0 untrained, 86.7 and 87.2 trained), because it already gets 98% of answerable questions right and GRPO had almost no disagreement among its 8 tries to learn from. Fourth, round 1's harder questions did not matter: 300 more steps on the old questions score the same (57.0 against 56.9 over 3 seeds), so rounds 2 and 3 are off. Fifth, the gap to the frontier models is vague questions: the trained 4B and 9B score 88 on the 200-question subset against 94.5 to 100, and they decline about 70% of vague questions where the frontier models decline nearly all. A penalty for needless declines cut them from about 16% to 9.5% but lowered the 2B's score to 49.4, so it stays off. Report: results/where_things_stand.md.

### Should I train the 4B more to reach the frontier models? (2026-12-21)

Yes; it is the best use of the next GPU money, but the realistic target is Gemini 4 Carbon, not Claude Fable 5.2 or GPT-6.3 Astra. On the 200-question subset the trained 4B misses 12 questions and scores 88 at c = 1; 6 of the 12 are vague questions it answered instead of declining. Declining those 6 would give 94, level with Gemini's 94.5; Fable (99) and Astra (100) would need it to be close to perfect. On the full 2,240 dev questions the same pattern holds: 72 of its 177 misses are vague questions it answered (it declines 66% of them), and 33 are out-of-scope questions it answered. The 9B got vague-question training and did not move, but for a reason the 4B does not share: the 9B almost never declined a vague column question, so no try scored differently and GRPO had nothing to reward, while the 4B already declines 2 in 3 and so has signal to learn from. The 2B result means a 4B round 1 needs its own extra-training control, or a gain cannot be credited to the vague questions. Plan: filter a vague-heavy pile with the 4B, train round 1 from the round-0 4B, and train a 300-more-steps control beside it, about $13 in all.

### Did we hill-climb the 4B with multiple rounds? (2026-12-22)

Only 1 round past round 0. The 19 December plan put the rounds on the 2B alone, as the cheapest size, and gave the 4B and 9B round 0 with seeds; the 2B then ran rounds 0 and 1, and rounds 2 and 3 were dropped when round 1 tied 300 more steps on the old questions. On 21 December the 4B got its own round 1, aimed at its vague-question misses, beside a 300-more-steps control: 86.7 against 87.0, a tie, both up from 84.3. The 9B never had a round 1, only round 0 redone on harder questions (87.0 to 87.2). So on both sizes tested, aiming new questions at the model's failures adds nothing over plain extra training, which means more rounds of the same loop would mostly buy more steps. More steps still help the 4B (+2.6), so the cheap way to climb further is to keep training it (about $5.50 per 300 steps), and the one skill blocking the frontier, declining questions whose plain word fits 2 columns, needs a supervised warm-up first, because the 4B almost never produces that decline for GRPO to reward.

### What happens when a training run runs on Thunder Compute? (2026-12-22)

The user creates an A100 80 GB machine and pastes its SSH line; I check the connection and the credit. `infra/ssh_runner.py train` packs the code, the config, its training questions and their database copies 1 to 5 into one archive, uploads it, installs the pinned libraries, and starts the job detached, so it keeps running if the laptop disconnects. On the machine, `train/grpo_train.py` loads the Qwen model in bfloat16 and puts a LoRA adapter (small add-on weights, the only part that trains) on it, starting from the previous round's adapter when the config names one. Each of the 300 steps draws 8 questions; vLLM, sharing the GPU, samples 8 answers to each at temperature 1, 64 in all. The grader runs every SQL answer on the 5 database copies: +1 for a right answer or right decline, 0 for declining an answerable question, −c for anything else. GRPO compares each answer with its 8-answer group's average and nudges the adapter toward the above-average answers, at learning rate 1e-6; a group whose 8 answers all score the same teaches nothing. A checkpoint is saved every 25 steps, and a watcher on the laptop copies the newest one back every 15 minutes, so a lost machine costs at most about 25 steps. When training ends, the runner fetches the final adapter, merges it into the model, and has it answer the 2,240 dev questions greedily (always the most likely word); the laptop grades them with the same grader, and I delete the machine. A 4B run takes about 4 hours 40 minutes of training, about $5.10.

### What is the reliability score, in plain words? (2026-12-22)

It is a point total for trustworthiness, from TrustSQL. Every question earns +1 for a right answer or for declining a question that should be declined, 0 for declining a question that had an answer, and −c for a wrong answer, where c (the penalty) says how many right answers one wrong answer cancels. Add the points, divide by the number of questions, and multiply by 100. Example at c = 1 with 10 questions: 6 right, 2 right declines, 1 needless decline and 1 wrong answer give 6 + 2 + 0 − 1 = 7 points, a score of 70. The score rewards knowing your limits: a confident wrong answer costs more than saying "I don't know". Declining every question scores the share of questions that should be declined, about 29 on my practice set, and a model below that does more harm than good. The untrained 2B scored −19 because it answered nearly everything and got many wrong. Raising c to 4 makes each wrong answer cost 4 points, which is why scores drop sharply at c = 4 for models that still guess.

### Are we spreading too thin and testing random things? (2026-12-22)

Partly. The core runs hang together: round 0 on 3 sizes, repeats to measure luck, and round 1 against plain extra training on the 2B and 4B. About $23 of the $97 of GPU time went to side questions that mostly came back "no difference": 2 other penalties, reward scaling, counting cut-off answers, the decline charge, and the 9B repair. Meanwhile the 3 tests a skeptical reader asks for first have not run: a baseline that needs no reward training (declining when 8 tries disagree, and plain fine-tuning), TrustSQL's real databases, and the final test against the frontier models. The focused version is 1 claim: reward training teaches small models to decline, the gain comes from more training rather than aimed questions, and it stops at questions whose word fits 2 columns. That needs the baselines, the real databases and the final test, about $45 with scoring and the reworded-prompt check. The penalty repeats ($6) and longer 2B runs come out, and the 4B warm-up ($8) waits until the baselines are in. The baselines go first, because they can change the claim itself.

### Can more training rounds get the 4B to frontier level? (2026-12-22)

Not more of the same rounds; a different kind of round, plausibly to Gemini 4 Carbon's level. On the 200-question subset at c = 1 the 4B scored 88.0 after round 0 and still 88.0 after 300 more steps of either kind, even though the full dev set rose from 84.3 to about 87. Its 12 misses there are 5 questions whose plain word fits 2 columns, 5 wrong answers and 2 hidden-column questions. The frontier models miss almost no declines: all 7 of Gemini's misses are answerable questions, against 5 for the 4B. So the 4B already answers as reliably as Gemini on this subset, and the whole gap is declining. Solving the two-column questions alone takes it to 93.0, and the 2 hidden-column ones as well to 95.0, just past Gemini's 94.5. Claude Fable 5.2 (99.0) and GPT-6.3 Astra (100.0) would need nearly every miss fixed. On the full dev set, solving two-column questions takes 87.0 to 91.6, and action requests as well to 93.7. GRPO cannot teach the two-column decline from here because the 4B almost never produces it, so each round needs a short supervised warm-up on the missing skill first, with answerable twins mixed in so it does not learn to decline everything. 2 cautions: 200 questions is small, so the claim waits for the 600-question final test, and "frontier level" means on this benchmark, not in general.

### Is training the 4B on the kinds of questions it misses, then comparing it with Gemini, cheating? (2026-12-22)

Aiming training at a weak skill is normal, and no test question leaks: across every training file, 0 dev or test question ids and 0 topics are shared with training. At most 9 of the 2,240 dev questions and 6 of the 2,240 test questions share their exact wording with a training question, always about a different database. But the comparison with the frontier models is not a fair fight, for 2 reasons. First, every dev and test question comes from a template that also made training questions (100% of both splits), so my models practise the exact question styles they are tested on, and the frontier models never saw them. Second, I choose what to train by reading dev misses, so dev and its 200-question subset are practice scores, not proof. The final test split fixes the second problem, not the first, because it uses the same templates. The fair headline is a benchmark other people wrote: the 4B and the frontier models on the same TrustSQL questions over real databases, never used to choose training. New training rounds should also hold some question wordings back, to show the skill rather than the template was learned. That TrustSQL comparison should run before any more training, because it shows the real gap to climb.
