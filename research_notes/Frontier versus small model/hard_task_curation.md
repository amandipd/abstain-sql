# Hard task curation for RL on text-to-SQL: what the evidence says (Dec 2026)

I spent about 10 minutes checking this. Each source is tagged by how I checked it:

- **[abstract]**: I read the arXiv abstract page or the official site myself.
- **[snippet]**: the claim comes from a search-engine summary of the arXiv page. I did not open the page.
- **UNVERIFIED**: the claim comes from a secondary site (a blog, an aggregator, or a news site), or I could not trace it to a primary source.

The question behind this: my untrained test drive showed Qwen3.5-2B gets 56% right and rarely abstains (declines to answer when the question can't be answered). 4B and 9B get about 95% right and abstain well. So my template data may be too easy for bigger models. Should I use frontier models to find much harder tasks?

## Bottom line

- **For GRPO, the useful questions are the ones the model being trained sometimes gets right and sometimes gets wrong.** GRPO (Group Relative Policy Optimization, which scores each answer against the other answers to the same question) learns nothing from a question it always gets right or always gets wrong: every answer in the group has the same reward, so the learning signal is zero. "Hard" only means something relative to the model you are training.
- **For my 2B model, the current data is already in the useful zone.** At 56% right, a large share of my questions will give mixed groups. For 4B and 9B at 95%, most questions will give all-correct groups and teach nothing. A harder tier is needed only if I want to train those bigger models.
- **Questions that are far too hard are wasted on a small model unless I give it help.** The fixes are teacher hints (part of a stronger model's solution shown during training), or generating new questions just above the model's current level.
- **The biggest risk in using a frontier model to write hard questions is a wrong gold answer.** Expert audits find that 30% to 66% of gold SQL in popular benchmarks is wrong. My template approach, where the gold SQL is correct because the template built it, is a real strength. I should keep it rather than swap it for LLM-written gold SQL.
- **Frontier models still fail public SQL tasks, and they are poor at abstaining.** They are strong on plain BIRD (about 83% right versus 93% for human experts). They are weak on interactive, ambiguous, and false-premise tasks. They rarely refuse a question whose premise is wrong.

## 1. What difficulty works best for GRPO and RLVR data

RLVR means reinforcement learning with verifiable rewards: the reward comes from a checker, such as running the SQL, rather than from a judge model.

- **DAPO's dynamic sampling** (ByteDance Seed, arXiv 2503.14476) [snippet]: the method over-samples, then drops every question where all answers were right or all were wrong. It keeps sampling until the batch is full of mixed questions. The paper reports the model reaches its target in fewer training steps even though each step costs more. https://arxiv.org/abs/2503.14476
- **The cost of that filter** (Confucius3-Math, arXiv 2506.18330) [snippet]: the filter can mean generating 3 to 9 times as many samples per batch. https://arxiv.org/abs/2506.18330
- **The usual rule of thumb** (Lambert, RLHF book, arXiv 2504.12501) [snippet]: keep problems that the starting model solves 20% to 80% of the time. Many teams also filter each batch while training runs, and save harder problems for later in training. https://arxiv.org/abs/2504.12501
- **Profiling once before training works too** (sGPO, arXiv 2606.08854) [snippet]: one pass before training measures each question's solve rate. That rate then sets the filter, the group size (about 1 divided by the solve rate), and an easy-to-hard order. It matched accuracy at 2.5 to 3.1 times less compute than filtering during training (methods such as GRESO and Knapsack RL). https://arxiv.org/html/2606.08854v1
- **Most of a public corpus can be wasted** (MagicBeanStalk, arXiv 2610.12659) [abstract]: in a pooled open-source math corpus, about 88% of problems were always solved or always failed for a fixed model. Filtering can only discard. Their fix is to generate new problems from hard seed problems, tuned to the model. Results:
  - gpt-oss-120b rose from 61.2 to 69.8 averaged over 8 math benchmarks (+8.6 points).
  - Training on the full 78K-problem source corpus gave only +1.1 points.
  - The best filtered subset of real problems gave +5.8 points.
  - The paper also reports that simply asking a teacher model to make hard problems harder did not give the right difficulty.

  https://arxiv.org/abs/2610.12659
- **Problems the model can't solve can still be used, with help** (Teacher-Guided Curriculum, arXiv 2609.13997, Findings of EMNLP 2026) [abstract]:
  - A stronger teacher's partial solution is shown during training, and the hint is shortened step by step until the model solves the problem alone.
  - 128 problems the model couldn't solve matched or beat GRPO trained on 2,000 problems, about 16 times more data-efficient.
  - The authors warn of a cost when training only on unsolvable problems: those problems differ from normal data, and the model drifts.

  https://arxiv.org/abs/2609.13997
- **Related papers with the same idea** [snippet]:
  - Off-Context GRPO (arXiv 2607.19313) finds hard problems separately for 1.5B, 3B and 7B models and shows hints during training. https://arxiv.org/html/2607.19313
  - Curriculum RL Beyond the Base Model (arXiv 2606.22317) gives similar targeted help on unsolved problems. https://arxiv.org/html/2606.22317

**Does very hard data help or hurt small models?**

- **Directly, it hurts or does nothing.** With no correct answers in a group, there is no signal. The only effect left is the cost of generating those answers.
- **Small models learn worse from strong models' long solutions** (Small Models Struggle to Learn from Strong Reasoners, arXiv 2502.12143, ACL Findings 2025) [snippet]:
  - Models of about 3B learn better from short solutions and from smaller teachers.
  - Large students benefit from long solutions and large teachers.

  This matters if I warm-start (fine-tune before RL) on frontier-written solutions. https://arxiv.org/abs/2502.12143
- **How well zero-RL works depends on the model and on question difficulty** (SimpleRL-Zoo, arXiv 2503.18892, COLM 2025) [abstract]: zero-RL means RL straight from a base model, with no fine-tuning first. The abstract lists "controlling query difficulty" as a key design choice. The detail for small models is in the paper body, which I did not read. https://arxiv.org/abs/2503.18892
- **Small SQL models can collapse under RL** (FINER-SQL, arXiv 2605.03465) [snippet]: RL on models of 3B or less often collapses or stalls. Graded execution feedback (partial credit for nearly right results) helped. The 0.5B model went from 42.9% to 49.3% right (execution accuracy) on BIRD dev. https://arxiv.org/html/2605.03465v1

## 2. Using strong models to generate hard SQL or code training data

**How the gold SQL is kept correct:**

- **OmniSQL / SynSQL-2.5M** (arXiv 2503.02240, VLDB 2025) [snippet]:
  - It builds synthetic databases first, then writes SQL for them, then writes the question last ("SQL-first").
  - Correctness rests on executing the SQL plus LLM-judge checks. Nothing proves the question and the SQL mean the same thing.
  - There are 2.5M examples over 16,583 databases, all made with open-source models.
  - Adding the data gave OmniSQL-7B about +8.4 points on average.

  https://arxiv.org/abs/2503.02240
- **SQL-Zero** (arXiv 2609.04697) [abstract, plus snippet for filter details]:
  - Self-play: one copy of the model proposes tasks and the other solves them.
  - The proposer writes SQL first, and running it on the database is the only ground truth.
  - A difficulty reward pushes the proposer toward "hard but solvable" tasks.
  - The snippet says a pair is admitted only if the SQL is a deterministic SELECT (same result every run) with a non-empty result, and the question does not leak the SQL.
  - Gains on BIRD dev: +6.6 points at 3B and +7.3 at 7B, with no human-labelled data.
  - At 7B, only the first round kept the gains on Spider.

  https://arxiv.org/abs/2609.04697
- **Other synthesis methods** [snippet]:
  - EvolSQL (arXiv 2601.04875) evolves existing queries into harder variants, in the style of Evol-Instruct (which repeatedly rewrites instructions to make them harder). https://arxiv.org/pdf/2601.04875
  - SemanticAgent (arXiv 2604.21414). https://arxiv.org/pdf/2604.21414
  - ExeSQL (arXiv 2505.17231) generates many candidates and keeps only those that execute correctly (rejection sampling). https://arxiv.org/pdf/2505.17231
  - SQL-Factory, SQLForge and SPFT-SQL are cited by SQL-Zero but I did not check them.
- **Building new problems from the model's weak spots** (SwS, arXiv 2506.08989, NeurIPS 2025, math) [snippet]:
  - It runs RL first and flags problems the model keeps failing.
  - It pulls out the concepts behind them and writes new problems at a suitable difficulty.
  - Gains: +10.0 points on a 7B model and +7.7 on 32B, averaged over 8 benchmarks.

  https://arxiv.org/abs/2506.08989
- **Single failures make poor seeds** (Forge, arXiv 2609.15209) [snippet]: asking a model to write new tasks from one failed example tends to give near-copies of it. Their fix is to keep a memory of failure types that can be reused. https://arxiv.org/pdf/2609.15209
- **The same loop for tool-using agents** (SENTINEL, arXiv 2606.12908) [snippet]: it finds failures, turns them into tasks, then trains on them with RL. https://arxiv.org/html/2606.12908v1

**What goes wrong when an LLM writes the gold answer:**

- **Benchmark gold SQL is very often wrong** (Pervasive Annotation Errors, arXiv 2601.08778, CIDR 2026) [snippet]:
  - Expert review found errors in 52.8% of BIRD Mini-Dev and 62.8% to 66.1% of Spider 2.0-Snow examples with public gold SQL. The two versions of the paper differ.
  - The most common error is misreading the data or schema, about 58% of the errors.
  - Fixing the labels moved agents up to 9 places on the leaderboard.

  https://arxiv.org/abs/2601.08778
- **A second audit agrees** (SALUS, arXiv 2610.05540) [snippet]: a manual check of 200 BIRD questions found 34% of gold answers wrong. https://arxiv.org/html/2610.05540
- **Wrong training labels mislead RL** (ReViSQL / BIRD-Platinum, arXiv 2603.20004) [abstract]:
  - Errors fixed in 61% of 2.5K BIRD training examples.
  - Fine-tuning on the corrected set beat the original BIRD training set by 11 to 16 points.
  - Rewards that only compare query results let some wrong SQL through (false positives).

  https://arxiv.org/abs/2603.20004
- **Comparing results on one database can be gamed** (Single-Database Rewards Are Hackable, arXiv 2611.34363) [abstract]:
  - A wrong query can match the gold result by luck, because the data happens to lack the rows that would expose the bug.
  - Checking against several hidden, code-generated copies of the database cut reward hacks (wrong queries that still get paid) from 54.1% to 1.9%.
  - It cut full credit for buggy queries from 29.5% to 16.8%.
  - It rejected none of 2,847 correct queries.
  - In GRPO training on a 3.35B model, the effect was small, and a single random seed reversed it.

  https://arxiv.org/abs/2611.34363
- **Meaning for my project:**
  - If a frontier model writes the question and SQL, I have to check that they mean the same thing, not just that the SQL runs.
  - The safer pattern is to let the frontier model propose harder templates or harder schema patterns. I write or check the generator, and the gold SQL stays correct by construction.
  - Counterfactual databases (extra hidden copies of the database with changed rows) are cheap to add on top.

## 3. How frontier models score on hard SQL benchmarks (late 2026)

- **BIRD test** (official board, https://bird-bench.github.io/) [abstract, meaning official page read]:
  - The best system, AskData (AT&T), gets 83.40% right (Oct 2026).
  - Human experts get 92.96%.
  - The best single trained model, Gemini-SQL2, gets 80.04%.
  - About half the remaining gap may be label noise (see section 2).
- **BIRD-Interact** (arXiv 2510.05318, ICLR 2026) [snippet, plus the official news post]: GPT-5 completes only 8.67% of tasks when it must ask for clarification in conversation (c-Interact) and 17.00% when it acts as an agent (a-Interact). The official page shows no newer leaderboard. https://arxiv.org/abs/2510.05318
- **LiveSQLBench**, a benchmark refreshed over time so its questions can't have leaked into training data [official news posts]:
  - Gemini-2.5-pro scored 28.67 on casually worded questions and 35.67 on normal ones (Full V1, Sep 2025).
  - I found no 2026 frontier numbers.
- **ARCS** (arXiv 2610.09396), a benchmark of ambiguous questions [abstract]: the best model, gpt-6-sol, got 51% right end to end. No open-source model beat 27%. https://arxiv.org/abs/2610.09396
- **Spider 2.0** (UNVERIFIED, from secondary news sites):
  - The Snow track tops out at 96.70 (Genloop) using semantic layers (business definitions mapped onto the raw tables).
  - About 31% is reported for SQL written straight from the raw schema.
  - The Lite track tops out at 76.23 (Tencent + GLM 5.2).
  - The Snow track's own evaluation is reportedly suspended since Aug 2026.

  https://www.nl2sql.ai/news/bird-spider-leaderboard-stalls-september-2026

**Do frontier models abstain well on SQL?**

- **They trust the question's premise** (PremiseSQL, arXiv 2610.22158) [abstract]:
  - Frontier models "are strongly premise-trusting by default" and rarely flag a question built on a false assumption.
  - Prompting them to critique raises abstention, but it also makes them wrongly reject valid questions.
  - The abstract gives no per-model numbers.

  https://arxiv.org/abs/2610.22158
- **Reasoning training makes abstention worse** (AbstentionBench, arXiv 2506.09038, not SQL-specific) [snippet]: reasoning fine-tuning cut abstention by 24% on average across 20 frontier models, and bigger models barely helped. https://arxiv.org/abs/2506.09038
- **TrustSQL** (arXiv 2403.15879) [snippet]: its scoring rewards right answers and right refusals and charges a penalty for wrong SQL. Under strict penalties, pipelines (a separate checker that spots unanswerable questions, plus the SQL writer) did best. Its model results are from 2024. https://arxiv.org/abs/2403.15879
- **Meaning for my project:** the frontier is not a good source of abstention labels, because it over-answers. Abstention is where a small RL-trained model has the most room to stand out.

## 4. Training small models on frontier-model failures

- **I found no paper that does exactly this for SQL:** collect the questions a frontier model fails, then RL-train a small model on them.
- **The closest SQL work:**
  - ReToolSQL (arXiv 2608.27796) [snippet]: for hard questions where every RL attempt fails, it first fine-tunes on teacher solutions written while the teacher could see the gold SQL. It also uses DAPO's dynamic sampling. It gets 73.66% right on BIRD dev, and the smaller model gained more. https://arxiv.org/html/2608.27796
  - SQL-Zero's difficulty-targeted self-play (section 2).
  - ReViSQL's verified-data RL (section 2).
- **Closest outside SQL:**
  - SwS, which builds new problems from the model's own weak spots (section 2).
  - MagicBeanStalk, which grows new problems from hard seeds (section 1).
  - Teacher-Guided Curriculum, which uses teacher hints on problems the model can't solve (section 1).

  All report gains, but they target the trained model's own failures, not the frontier's.
- **The likely problem with frontier-failure tasks for a 2B model:**
  - Tasks a frontier model fails will almost always be unsolvable for 2B, so GRPO gets zero signal from them.
  - Their gold labels are also the hardest to verify, because no strong model can confirm them.
  - The evidence points to targeting the small model's own boundary (the questions it sometimes gets right), not the frontier's.

## What this suggests for the next step

1. **Measure each question's solve rate first.** Before RL, sample 8 to 16 answers per question from 2B and drop questions it always gets right or always gets wrong. This is the sGPO and DAPO idea. It likely helps 2B now, at almost no extra cost.
2. **For 4B and 9B, add harder template tiers rather than LLM-written gold SQL.** Harder tiers could mean more joins, nested queries, window functions, near-miss unanswerable questions, and false-premise questions. A frontier model can suggest new template families. My generator keeps the gold answer correct.
3. **If I use frontier-proposed questions, use frontier failures only as seeds.** Keep a question only if:
   - the SQL runs and gives the same result on several changed copies of the database (counterfactual databases);
   - a second check confirms the question and the SQL mean the same thing;
   - the target model's solve rate falls strictly between 0 and 1.
4. **Report abstention against frontier models as a headline comparison.** The literature says frontier models over-answer false-premise SQL.
