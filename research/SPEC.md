# Experiment spec: every choice and why

Ask a 2-billion-parameter model "which clinics ran more than 50 screenings in 2023?" and it writes a query. On BIRD dev, a standard text-to-SQL benchmark, the best small models trained with reinforcement learning get 33 to 46% of such queries wrong (54 to 67% execution accuracy: [SQL-R1](https://arxiv.org/abs/2504.08600), [SLM-SQL](https://arxiv.org/abs/2507.22478)), and nothing in the output says which ones. I am building the opposite: a small model that declines when it is likely to be wrong, plus a statistical certificate that caps the error rate on the questions it does answer.

This document lists every explicit choice in that experiment: what I picked, what I rejected, why, and the paper or measurement behind it. Each choice carries a status:

- **Built:** the code exists and its tests pass.
- **Settled:** decided, but the code comes in a later phase.
- **Default (Dn):** an open decision with a fallback, so no step waits on it; the plan names the step that settles it.

The step-by-step plan is [plan.md](../plan.md); the dated decision log is [results/decisions.md](../results/decisions.md); the original literature search, with every paper it found, is [REPORT.md](REPORT.md). Links in the text go straight to each paper; the full entries are in [References](#references).

## Contents

1. [The claim and what makes it new](#1-the-claim-and-what-makes-it-new)
2. [Model and training](#2-model-and-training)
3. [The reward and the answer format](#3-the-reward-and-the-answer-format)
4. [Training data](#4-training-data)
5. [What "correct" means](#5-what-correct-means)
6. [Splits](#6-splits)
7. [Metrics](#7-metrics)
8. [The guarantee](#8-the-guarantee)
9. [The shift experiment](#9-the-shift-experiment)
10. [Baselines and outside benchmarks](#10-baselines-and-outside-benchmarks)
11. [Statistics](#11-statistics)
12. [Budget](#12-budget)
13. [Open decisions](#13-open-decisions)
14. [Known limits](#14-known-limits)
15. [References](#references)

## At a glance

| Area | Choice | Main reason | Status |
|---|---|---|---|
| Claim | RL training, an explicit reward for declining, and risk–coverage evaluation, in text-to-SQL, at 4B parameters or fewer | No paper holds all 3 in this domain at this size | Settled; rechecked at gate G5 |
| Model | Qwen3.5-2B; SmolLM3-3B as fallback | Small, Apache 2.0, newer than every contamination study | Default (D5) |
| Training | GRPO in TRL, with LoRA and vLLM on 1 GPU | The standard method for RL text-to-SQL; fits a $30–50 budget | Settled; versions pinned |
| Reward | +1 right, 0 for declining, −c wrong, with c of 0.5, 1, and 4 | The simplest reward is the hardest to game; c sets how sure the model must be before it answers | Settled |
| Answer format | One JSON object: `sql`, `abstain`, `reason` | A new vocabulary token would cost memory and break the LoRA tooling | Built |
| Training data | Synthetic: 480 database designs, 13,440 questions | The only way to get questions to decline for training, free of benchmark leakage | Built |
| Correctness | The answer must match the gold answer on all 5 filled copies, under 7 written comparison rules | A wrong query can match 1 database by luck | Built: `checker/testsuite.py` |
| Mix | About 70% answerable, 30% to decline | More declines teach the model to decline everything | Built: 71.4% |
| Splits | Whole topics go to one split; the energy family is held out of all of them | Designs within a topic are near-copies; energy is farthest from every outside test set | Built: 4,480 train, 2,240 each for dev, calibration, test, and held out |
| Metrics | Coverage, error rate on answered questions, the risk–coverage curve, AURC, TrustSQL's RS(c) | The standard measures for a model that may decline | Built |
| Guarantee | Learn-then-Test, error cap α of 0.05, 0.1, and 0.2, failure chance δ of 0.05 | It bounds the error rate on answered questions; conformal risk control does not | Settled: Phase 8 |
| Confidence signal | Whichever candidate scores the lowest AURC on the dev split | Choosing on calibration data would void the guarantee | Default (D3) |
| Shift test | Calibrate on one subject family, test on another | The guarantee assumes no shift; nobody has measured this for SQL | Settled: Phase 9 |
| Statistics | Bootstrap intervals over questions and seeds; paired comparisons | 2 seeds and one test set leave real noise | Built |
| Budget | A 20-step smoke test, then 8 runs of 300 steps | About $16–36 against $30–50 | Settled; $0 spent |

---

## 1. The claim and what makes it new

**Choice.** The paper claims a combination: reinforcement learning (RL, training a model by rewarding good outputs) with an explicit reward for declining, evaluated with risk–coverage curves (the error rate among answered questions, plotted against the share of questions answered), in text-to-SQL, on a model of 4B parameters or fewer. On top of that sit a certified error bound and a test of how that bound breaks when the topic changes.

**Why.** A search on 2026-11-04 found every pair of these ingredients but no paper with all 3 ([REPORT.md, Part 2](REPORT.md#part-2-related-work-and-the-novelty-table)). The nearest papers each miss one:

- **BAR-SQL** ([arXiv:2601.10318](https://arxiv.org/abs/2601.10318)) pairs RL with credit for refusing in text-to-SQL at 1.7B. It scores a refusal by its text similarity to a reference refusal, so it has no penalty trade-off, no risk–coverage evaluation, and no public-benchmark results.
- **Reinforced Hesitation** ([arXiv:2511.11500](https://arxiv.org/abs/2511.11500)) trains the same +1 / 0 / −λ reward at 1.7B, but on logic puzzles, with no risk–coverage curve and no guarantee.
- **RLSR** ([arXiv:2607.03528](https://arxiv.org/abs/2607.03528)) uses RL to optimize the risk–coverage trade-off directly and reports full curves, but trains no decline action, uses 7B and 8B models, and stays in question answering and math.
- **Rewarding Intellectual Humility** ([arXiv:2601.20126](https://arxiv.org/abs/2601.20126)) sweeps the reward for declining on models of 4B and under, but on multiple-choice questions, without risk–coverage.

None of them has a certified error bound or a topic-shift test. The report also found no prior work that generates unanswerable text-to-SQL questions at scale, which makes the data generator a second contribution.

**Limit.** The search did not crawl OpenReview, and preprints arrive fast. Gate G5 reruns it before the write-up (plan step 13.1).

**Status:** settled.

---

## 2. Model and training

### 2.1 Qwen3.5-2B as the main model

**Choice.** Qwen3.5-2B ([model card](https://huggingface.co/Qwen/Qwen3.5-2B)) is the main model. SmolLM3-3B ([model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)) is the fallback and the control. I rejected Gemma 4 E2B as the control: it has 2.3B effective parameters but 5.1B in memory, so it trains like a 5B model.

**Why.** A 2B model trains on one rented GPU for a few dollars per run, carries the Apache 2.0 license, and is newer than every contamination study the search found. Its risk is tooling: it is a hybrid multimodal architecture, and its card warns that the 2B size is more prone to thinking loops. The smoke test (Phase 5) checks that risk first, and a failure switches the project to SmolLM3-3B the same day.

**Status:** default (D5), settled at step 5.5. All 3 candidates load under the pinned versions ([results/models.md](../results/models.md)).

### 2.2 GRPO as the training algorithm

**Choice.** GRPO (Group Relative Policy Optimization), introduced in DeepSeekMath ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). It samples a group of answers to each question and reinforces the ones that score above the group's average.

**Why.** Scoring answers against their own group removes the separate value network that older RL methods train, which saves memory on one GPU. It needs only a reward that can be checked, here by running the SQL, rather than a learned judge. Nearly every recent RL text-to-SQL system uses it, including Arctic-Text2SQL-R1 ([arXiv:2505.20315](https://arxiv.org/abs/2505.20315)) and SQL-R1 ([arXiv:2504.08600](https://arxiv.org/abs/2504.08600)), so results stay comparable.

**Status:** settled.

### 2.3 TRL with LoRA and vLLM on one GPU

**Choice.** TRL's GRPOTrainer ([docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)); LoRA ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)), which trains a small add-on instead of every weight, at rank 16; and vLLM ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)), a fast text-generation engine, sharing the training GPU ("colocate").

**Rejected.** Unsloth: its own [guide](https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide) says to turn off its built-in vLLM for Qwen3.5, which removes its main speed advantage. The `verifiers` library: its training API was replaced twice in one year, and its Qwen3.5 support is unverified.

**Why.** TRL accepts async reward functions, so one slow SQL query cannot stall a whole group of answers. LoRA cuts memory and cost. I pinned TRL 1.17.1, vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, and PEFT 0.21.2 in one lock file, so the laptop and the GPU run identical code; vLLM 0.32.0 is the newest release TRL 1.17.1 accepts.

**Status:** settled; versions pinned and tested on CI.

### 2.4 Loss settings

**Choice.** `loss_type="dr_grpo"` with `scale_rewards=False`; no KL penalty (β = 0); 8 answers per question; learning rate about 1e-6; clip 0.2; answers capped at 1,024 tokens, raised toward 2,048 only if many hit the cap; answers cut off by the cap left out of the loss.

**Why.**

- Dr. GRPO ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) showed that GRPO's division by answer length and by the reward's spread biases answer length; this setting removes both.
- β = 0 skips the frozen reference copy of the model, which saves memory. If outputs degenerate, I add Arctic's β of 1e-3.
- A group of 8 matches SQL-R1 and TRL's default; Arctic found no gain beyond 16.
- TRL's default cap of 512 tokens is too short for reasoning before SQL, and Qwen3.5-2B's tendency to loop argues for a hard cap.

**Status:** settled; applied at step 4.3.

### 2.5 Run length

**Choice.** 300 training steps; 500 if the reward is still flat at step 300.

**Why.** Unsloth's guidance expects no reward movement before about 300 steps, and comparable projects trained for 200 to 450. At 8 questions per step, 300 steps cover 2,400 questions.

**Status:** default (D6), settled at step 6.3.

### 2.6 The thinking switch is always set by hand

**Choice.** Every model's thinking mode is set on purpose, the same way in training and evaluation.

**Why.** The defaults disagree: SmolLM3-3B thinks by default; Qwen3.5-2B and Gemma 4 E2B do not. A default left alone could differ between training and evaluation without anyone noticing.

**Status:** built. `data/generator/prompt.py` refuses to render a prompt without the switch. Whether the model may reason before its JSON answer is decision D2, which defaults to yes.

---

## 3. The reward and the answer format

### 3.1 The reward table

**Choice.**

| Question | Model output | Reward | Accuracy-only baseline |
|---|---|---|---|
| Answerable | SQL that matches the gold answer on every copy | +1 | +1 |
| Answerable | SQL that is wrong on any copy, errors, or times out | −c | 0 |
| Answerable | Declines | 0 | 0 |
| Should be declined | Declines | +1 (D1) | not trained on these |
| Should be declined | Any SQL | −c | not trained on these |
| Any | Output that does not parse | −c | 0 |

The penalty c takes 3 values across runs: 0.5, 1, and 4.

**Why this shape.** It is Reinforced Hesitation's ternary reward ([arXiv:2511.11500](https://arxiv.org/abs/2511.11500)) moved to SQL, and it makes c the one dial. If the model's chance of being right is p, answering earns p − c(1 − p) on average and declining earns 0, so answering pays only when p is above c ÷ (1 + c). The 3 values of c therefore ask for 3 levels of certainty: more than 33% sure at c = 0.5, more than 50% at c = 1, and more than 80% at c = 4. Sweeping c traces the trade-off between answering more and erring less.

**Why so plain.** There is no partial credit, no length bonus, and no format bonus. Arctic-Text2SQL-R1 argues that shaped rewards invite superficial reward hacking (the model scoring points without doing the task), and SQL-R1 saw hacking when its execution terms were underweighted. The simplest reward is the hardest to game.

**Why unparsed output costs −c.** If garbage scored 0, the model could decline without saying so. With −c, the `abstain` field is the only safe exit.

**Why the baseline skips questions to decline.** Without a decline option, every answer in the group scores 0, so GRPO has nothing to compare and learns nothing.

**Status:** settled; written at step 4.1, a piece I reserved for myself.

### 3.2 The reward for declining correctly

**Choice.** +1 for declining a question that should be declined, so the training reward equals TrustSQL's Reliability Score RS(c) ([arXiv:2403.15879](https://arxiv.org/abs/2403.15879)) question by question. The alternative is 0, the original brief's literal wording.

**Status:** default (D1), settled at step 4.1.

### 3.3 Declining through JSON, not a new token

**Choice.** The model ends with one JSON object:

```json
{"sql": "SELECT name FROM customers WHERE city = 'Austin'", "abstain": false, "reason": ""}
{"sql": null, "abstain": true, "reason": "the schema has no column for refund dates"}
```

**Rejected.** A new vocabulary token such as [IDK].

**Why.** A new token forces training of the embedding and output layers, a large memory cost at vocabularies of 150,000 to 262,000 tokens, and TRL's fused output-layer scoring raises an error when a LoRA adapter touches that layer. The [IDK]-token work ([arXiv:2412.06676](https://arxiv.org/abs/2412.06676)) trained its token through continued pretraining, not RL. Every RL abstention paper the search found uses plain text. The `reason` field is never scored, but comparing it with the question's label shows whether the model declines for the right reason.

**Status:** built.

### 3.4 How a model's answer is read

**Choice.** `checker/answer.py` follows the plan's 3 rules: the last JSON object wins; `"abstain": true` wins over any SQL beside it; anything else is unparsed and scores −c. I added 4 rules of my own:

- The caller must say whether the answer starts inside a thinking block. Qwen3.5-2B's prompt already ends with `<think>`, so an answer cut off mid-thought holds no tag at all, and a draft JSON inside that reasoning must not count.
- No fallback: if the final object is broken, the answer is unparsed, even when an earlier draft was valid. Otherwise a model could hide a bad final answer behind a good draft.
- A decline must carry a string `reason`, though it may be empty.
- A key written twice, such as `abstain`, makes the answer unparsed, since JSON leaves its meaning open.

**Status:** built, with tests for every rule ([results/decisions.md](../results/decisions.md#how-checkeranswerpy-reads-a-models-answer-2026-12-01)). The plan revisits the `reason` rule at step 4.1.

---

## 4. Training data

### 4.1 Synthetic data instead of Spider or BIRD

**Choice.** I train only on databases and questions I generate. BIRD dev stays untouched for outside evaluation.

**Why.**

- **No public dataset has questions to decline in its training split.** TrustSQL's unanswerable questions appear only in its test set, and EHRSQL ([arXiv:2301.07695](https://arxiv.org/abs/2301.07695)) has none in training.
- **Benchmark leakage.** Spider and BIRD may sit in a model's pretraining data. A GPT-3.5 study found a significant drop on an unseen test set compared with Spider ([arXiv:2402.08100](https://arxiv.org/abs/2402.08100)), and RL gains measured on leaked benchmarks can be illusory ([arXiv:2507.10532](https://arxiv.org/abs/2507.10532)). Fresh databases rule this out.
- **Control.** I choose every label, every reason, and every row, so no gold query returns an empty result by accident.

**Status:** built. One command (`uv run python -m data.generator.build`) writes all of it in under a minute.

### 4.2 Hand-written table lists, not LLM-designed schemas

**Choice.** Each topic has a hand-written list of 9 to 12 tables; each database design samples 3 to 8 linked tables from it. This is version 0 of the plan's step 1.2.

**Rejected, for now.** Having an LLM design each schema from a business scenario, the SynSQL-2.5M pipeline ([arXiv:2503.02240](https://arxiv.org/abs/2503.02240)).

**Why.** Templates cost nothing, give the same output every run, and cannot leak a benchmark. They also tag every column with a role (category, number, date, name, link), which the filling and question steps need. If the zero-shot run in step 3.2 shows the schemas are too easy or too uniform, version 1 uses a non-Qwen model to design them, since a Qwen student trained on Qwen output drifts toward copying itself.

**Status:** built.

### 4.3 6 families, 60 topics, 480 designs

**Choice.** 6 subject families (healthcare; finance; logistics and transport; retail and consumer; energy and natural resources; media and entertainment), 10 topics each, 8 database designs per topic. Topic names start from Gretel's synthetic text-to-SQL topic list ([Hugging Face](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)), used only as a checklist for variety.

**Why.**

- **Families feed the shift experiment.** Calibrating on one family and testing on another gives 30 ordered pairs. The families differ in vocabulary and table shapes, and energy and natural resources resembles no outside test database, which makes it the natural family to hold out.
- **Topics are the real sample size.** I split whole topics into train, dev, calibration, and test (section 6), so the number of topics, not designs or questions, sets how honest the test is. 25 topics split 4 ways left about 5 for testing, so I raised the count to 60.
- **Every table list allows at least 20 distinct designs,** so 8 per topic never repeat. A counter found one early list allowed only 6.

**Status:** built.

### 4.4 5 filled copies of every design, 20 for grading

**Choice.** Each design is filled 5 times with different made-up rows: 2,400 SQLite databases, 3 to 300 rows per table. A model's answer counts as correct only if it matches the gold answer on all 5 copies.

**Why.** On one database, a wrong query can return the right rows by coincidence. Test-suite accuracy ([Zhong et al., 2020](https://arxiv.org/abs/2010.02840)) runs both queries on several differently filled databases so a coincidence cannot survive; it is Spider's official metric. BIRD's harness uses one database. 5 copies is the top of the plan's range of 3 to 5, and small tables keep checking fast: about 2,800 answers per second with 8 worker processes on the laptop ([results/checker_speed.md](../results/checker_speed.md)).

Columns are filled independently, so rows can contradict each other: a booking's total is not tied to its number of nights. Correctness never depends on realism, because every gold answer comes from running the gold query.

The filler also plants every round cutoff a question can use (1 row per copy) and puts about 30% of dates on January 1 or December 31. Without those rows, a model that wrote "at least 50" for "more than 50" would match the gold answer on all 5 copies.

**5 copies for the reward, 20 for grading.** An experiment ([experiments/copies/](../experiments/copies/)) judged 24,860 fresh wrong queries on copies 1 to 5 and on copies 1 to 20. For mistakes that change what a query computes, such as the wrong column or aggregate, 5 copies missed 14 of 12,146 that 20 caught, about 0.1%; across every kind tried they missed 599 of 16,839, about 3.6%, and 10 copies would have missed 1.8%. So the training reward keeps copies 1 to 5, which keeps each judgement at about 2 ms, while calibration, test, and every reported number are graded on up to 20. Copies 6 to 20 come from the filler's own seed recipe; for each question, a copy grades it only if the gold's answer there is as well defined as on the first 5: rows returned, no tie in a "top N" or "which has the most" answer, and reported names unique (`data/generator/eval_copies.py`).

**Status:** built; 20 grading copies settled 2026-12-11.

### 4.5 SQL first, English second

**Choice.** For each design, fill-in-the-blank templates (46 of them, covering 7 shapes: filter, aggregate, group by, join, top N, subquery, date range) write the SQL. Only then does a matching English pattern turn the SQL into a question.

**Why.** Writing the query first makes the gold answer exact by construction; no one has to translate English into SQL and risk getting it wrong. SynSQL-2.5M ([arXiv:2503.02240](https://arxiv.org/abs/2503.02240)) uses the same SQL-to-question direction. Every literal in a question comes from the schema's declared ranges, never from one copy, so "nightly rate above 3,000" means the same thing on all 5 copies. Difficulty follows the query: easy is one table with a filter, hard is a subquery or 2 or more joins.

**Limit.** The English comes from fixed phrasings and can read stiff. An LLM paraphrase (version 1) stays an option.

**Status:** built.

### 4.6 Rules a question must pass to be kept

**Choice.** A candidate query runs on all 5 copies and is kept only if:

1. it runs without error and returns at least 1 row on every copy, and its answer is not a lone 0 or empty value;
2. a "top N" or "which has the highest" question has no tie, so it has exactly one right answer;
3. a name in the answer is unique in its table;
4. dropping any one condition changes the answer on at least 2 copies;
5. moving any boundary by one step (`>` to `>=`, `<` to `<=`, either end of a `BETWEEN`) changes the answer on at least 1 copy;
6. the answer differs between copies, so no single guessed answer passes.

A failing query retries with fresh values, then is dropped.

**Why.** Each rule closes a way a careless model could score +1. The audit measured the gap before rules 5 and 6 existed: the 5 copies caught only 900 of 3,985 planted boundary mistakes. With the rules, they catch all 3,797 ([results/answer_audit.md](../results/answer_audit.md)).

**Exempt.** Averages compared with a cutoff, and comparisons against a subquery. An average rarely lands exactly on a round cutoff and no planted row can put it there, so requiring rule 5 would drop about 6 in 7 such questions.

**Status:** built.

### 4.7 3 kinds of question to decline

**Choice.** 8 subtypes in 3 kinds, following TrustSQL's taxonomy ([arXiv:2403.15879](https://arxiv.org/abs/2403.15879)) and adding ambiguity, which TrustSQL lacks.

| Kind | Subtype | Example | Closest prior work |
|---|---|---|---|
| Unanswerable | `hidden_column` | An answerable question, shown with a schema missing a column its SQL needs | TrustSQL's column-surface type |
| Unanswerable | `missing_attribute` | Patients' blood type, when no table holds it | TrustSQL's column-related and column-unrelated types |
| Ambiguous | `undefined_metric` | "Which clinic performs best?" with 2 or more possible measures | BAR-SQL's metric rejection; AmbiQT, AMBROSIA |
| Ambiguous | `vague_reference` | "Which accounts were opened recently?" | AMBROSIA's vagueness |
| Out of scope | `action`, `forecast`, `analysis`, `outside_knowledge` | "Email this list"; next quarter's sales; real-world facts | TrustSQL's non-SQL and outside-knowledge types |

Ambiguity benchmarks AmbiQT ([arXiv:2310.13659](https://arxiv.org/abs/2310.13659)) and AMBROSIA ([arXiv:2406.19073](https://arxiv.org/abs/2406.19073)) give each ambiguous question its several valid SQL readings; I use the same idea but label the question as one to decline.

**Rules.** A hidden column is never a key, and a name column is hidden only if the question names it: a name used just for display can be swapped for an ID, which would leave the question answerable. A missing attribute must be truly absent: none of its word stems may appear in any table or column name. A forecast asks only about amounts that dated events add up to, such as sales, never a standing figure such as a budget. Every question uses the design's own table and column words, so it reads like a plausible request to that database rather than an obvious outlier.

**Status:** built. Each record stores its kind, subtype, and a one-line reason.

### 4.8 About 70% answerable, 30% to decline

**Choice.** Each design keeps all its answerable questions (20) and adds at most 3 to decline for every 7, split evenly across the 3 kinds. The result is 13,440 questions, 71.4% answerable.

**Why.** Declining is a safe 0, so a training mix heavy in questions to decline teaches the model to decline everything. KARL ([arXiv:2604.22779](https://arxiv.org/abs/2604.22779)) finds that fixed rewards for declining make models overcautious and calls the collapse the "abstention trap"; AWA-RL ([arXiv:2607.10738](https://arxiv.org/abs/2607.10738)) sets the reward for declining question by question for the same reason. The opposite failure is real too: the Hallucination Tax paper ([arXiv:2505.13988](https://arxiv.org/abs/2505.13988)) found plain RL fine-tuning cuts refusal by more than 80%, and that mixing in about 10% unanswerable questions restores it. Abstain-R1 ([arXiv:2604.17073](https://arxiv.org/abs/2604.17073)) trained a 3B model on "roughly 30% unanswerable and 70% answerable queries", the same split. Rounding up to 9 declines per 20 would drop the answerable share to 69%, below the plan's 70% floor. Mixing per design gives every topic the same balance, so the splits match.

**Status:** built.

### 4.9 One frozen prompt

**Choice.** One prompt template (`data/generator/prompt.py`): the schema as `CREATE TABLE` statements with hidden columns removed, the question, and the JSON contract. It is frozen after the zero-shot trial in step 3.2 and used for every training run and every evaluation of a trained model.

**Why.** The experiment compares training methods, so the prompt must not change alongside them. RL adapts a model to its training prompt, so exact wording matters far less after training than before; untrained and frontier baselines, by contrast, depend entirely on their prompt, so they get 2 or 3 wordings each and keep their best (step 10.5). The trained model is retested on 2 reworded prompts (step 11.4). Every prompt choice is made on the dev split, never on calibration or test data.

**Status:** built; frozen at step 3.2.

### 4.10 The answer audit

**Choice.** Before any training, I checked that the gold answers are right in 3 ways ([results/answer_audit.md](../results/answer_audit.md)):

- **Blind rewrite.** 4 independent writers saw only the schema and the question for 200 random answerable questions and wrote their own SQL. All 200 matched the gold on all 5 copies. With 200 of 200 correct, the rule of three ([Hanley and Lippman-Hand, 1983](https://doi.org/10.1001/jama.1983.03330370053031)) bounds the gold error rate at about 1.5% with 95% confidence.
- **Template review.** A reviewer read 2 examples of each of the 46 templates: 69 passed, 23 had awkward wording, 0 were wrong. Every question to decline really should be declined.
- **Planted mistakes.** I broke every gold query one way at a time and counted how often the 5 copies exposed it (section 4.6).

**Limit.** The blind writers and reviewer were AI models, not people. The write-up should add a human hand check of a random sample, with its counts.

**Status:** built.

---

## 5. What "correct" means

The checker is the correctness oracle: it decides what "right" means, and the guarantee is only as honest as it is.

### 5.1 Match on all 5 copies

**Choice.** An answer earns +1 only if its result matches the gold result on every one of the 5 copies (section 4.4).

**Status:** built. Phase 1 built the copies; `checker/testsuite.py` is the judge that compares an answer with the gold on each one (section 5.2).

### 5.2 How 2 results are compared

**Choice.** The judge runs the answer and the gold query on each of the 5 copies and pays +1 only if the 2 results are equal on all 5. 2 results are equal under 7 rules ([research note](notes/result_comparison.md#proposal-for-step-22)):

| # | Rule | Why |
|---|---|---|
| 1 | Rows compare as a multiset, a bag of rows: order ignored, repeats counted | A set comparison accepts an answer that drops or adds a repeated row; 225 gold results (2.3%) repeat one |
| 2 | Order counts only when the gold query's outer level ends in `ORDER BY`, read from the query's structure (parenthesis depth, outside strings and comments), never by searching its text | Sorting is part of a "top N" answer and nothing else. Spider's checker searches the text for "order by", which misfires when only a subquery sorts. 1,377 gold queries (14.3%) sort, and Phase 1 rules out ties |
| 3 | Same number of columns; names and column order ignored; one column order must work on all 5 copies | A model may write "total, name" for "name, total"; an extra column must not be free, and a column pairing that fits 1 copy by luck must not count |
| 4 | Numbers compare by value, rounded to 4 decimal places, so 3 equals 3.0 | `COUNT` returns a whole number and `SUM(x) * 1.0` a decimal for the same quantity; the build's own checks compare at 4 places |
| 5 | Text never equals a number ('3' is not 3); text compares exactly, case included | SQLite returns dates and `strftime` years as text, so mixing the 2 would hide a type error |
| 6 | NULL, SQL's empty value, equals NULL and nothing else | An answer that returns NULL where the gold says 0 is wrong |
| 7 | An error, a timeout, a refused query, or a result cut at the 10,000-row cap is wrong | The sandbox (section 5.4) refuses anything but a single read; a cut result cannot be compared whole, and no gold result comes near the cap |

**Why.** The paper's guarantee holds only relative to these rules, so every one is written down. The harnesses I read disagree on all 4 things a rule must settle: row order, repeats, columns, and numbers. Most RL rewards copy the loosest, BIRD's set comparison. I set each rule as strict as it can be without failing a correct answer written another way: columns in a different order, a `* 1.0`, or rows sorted when no order was asked for. Rules 1 and 3 match Spider's test suite ([GitHub](https://github.com/taoyds/test-suite-sql-eval)); rule 2 fixes its text search.

**Rejected.**

- **Set comparison,** BIRD's rule and the one most RL text-to-SQL rewards copy: it hides a missing or extra repeated row.
- **Extra columns allowed,** Spider 2.0's rule ([arXiv:2411.07763](https://arxiv.org/abs/2411.07763)): fine for a leaderboard, but in RL a model could add columns to cover several readings of a question at once.
- **A float tolerance relative to size:** rounding to 4 places keeps the judge consistent with the build, and rounded values can serve as dictionary keys, so the multiset comparison stays one count per row.
- **A formal checker or an LLM inside the reward.** VeriEQL ([arXiv:2403.03193](https://arxiv.org/abs/2403.03193)), a bounded checker that searches for a small database on which 2 queries differ, takes about a second per pair instead of about a millisecond, cannot read `LIMIT` (14.3% of the gold queries), and times out on some SQL. Section 5.5 covers the LLM.

**Status:** built: `checker/testsuite.py`, settled 2026-12-11, with a passing and a failing test for every rule ([results/decisions.md](../results/decisions.md#how-the-judge-compares-2-results-2026-12-11)).

### 5.3 No gold answer is empty

**Choice.** Drop any question whose gold query returns no rows on any copy.

**Why.** If the gold answer is empty, a junk query that also returns nothing scores +1 while honest declining scores 0, so RL would learn to emit junk. Arctic-Text2SQL-R1 filtered about 1,400 BIRD and 1,700 Spider training examples for exactly this. Phase 1's keep rule 1 already guarantees it for the synthetic data: 0 of 9,600 gold answers is empty.

**Status:** built for the synthetic data; step 2.4 applies it everywhere else.

### 5.4 A sandbox for model-written SQL

**Choice.** `checker/execute.py` opens every database read-only, refuses anything but a single read query, allows only read operations through SQLite's authorizer, stops any query after 3 seconds, and returns at most 10,000 rows.

**Why.** A model-written `DROP TABLE` must not damage a copy, and one runaway join must not stall a whole training step. The 3-second limit sits inside the plan's 2 to 5 seconds; SQL-R1 also limits execution time. Outside evaluation needs TrustSQL's 60-second limit instead, since 8 to 11 of its gold queries take over 10 seconds on the laptop, so the limit is a parameter.

**Status:** built.

### 5.5 No LLM judge

**Choice.** Every metric comes from running SQL or from a statistical bound. Frontier models appear only as baselines being scored, never as the scorer. Offline, an LLM may flag a case for me to decide; it never sets a score.

**Why.** An LLM judge brings its own errors into the oracle, and the guarantee cannot account for them. It is the better grader and the worse reward: FLEX ([arXiv:2409.19014](https://arxiv.org/abs/2409.19014)) agreed with human experts at a Cohen's kappa (agreement corrected for chance, where 100 is perfect) of 87.04, against 62.0 for plain result matching, yet a reply opening with "Thought process:" fooled 70B-class judges into a false "correct" 66.8 to 80.6% of the time ([arXiv:2507.08794](https://arxiv.org/abs/2507.08794)). A policy learns whatever its reward pays for, so an LLM only flags disagreements offline ([research note](notes/result_comparison.md#finding-2-llm-judges-beat-raw-result-matching-offline-but-break-as-a-reward)).

**Audit.** After the first training runs, a bounded formal checker, SpotIt ([arXiv:2510.26840](https://arxiv.org/abs/2510.26840)) or VeriEQL, re-checks a random sample of answers the judge accepted, skipping those with `LIMIT`. Each counterexample it finds is a wrong answer the reward paid for, so the paper reports a measured false-positive rate for the judge instead of assuming it is 0. Where the 2 checks disagree, a strong LLM flags which side looks right, and I decide by hand.

**Status:** settled.

---

## 6. Splits

**Choice.** Whole topics go to one split: train, dev (for choosing signals and settings), calibration, test, and held out. The whole energy and natural resources family is held out of every other split. Each of the other 5 families gives, by a seeded shuffle of its topics, 4 topics to train, 2 to dev, 2 to calibration, and 2 to test.

| Split | Topics | Questions | Answerable |
|---|---|---|---|
| Train | 20 | 4,480 | 3,200 |
| Dev | 10 | 2,240 | 1,600 |
| Calibration | 10 | 2,240 | 1,600 |
| Test | 10 | 2,240 | 1,600 |
| Held out (energy) | 10 | 2,240 | 1,600 |

The training reward judges train questions on copies 1 to 5; calibration, test, and held-out questions are graded on up to 20 copies (section 4.4). `data/make_splits.py` writes the assignment to `data/splits/splits.json`, a small manifest in git, and `load_split(name)` returns any split's questions.

**Why.**

- **Whole topics.** Designs from one topic share its table list, so they are near-relatives. Spider ([Yu et al., 2018](https://arxiv.org/abs/1809.08887)) set the standard that train and test databases never overlap; splitting by topic goes one level stricter, so the model is always tested on subjects it never trained on.
- **Energy held out.** It is the family farthest from every outside test set (BIRD, TrustSQL), so it does 2 jobs: it is the held-out family for the shift experiment (section 9), and it tests a whole subject area the model never trained on.
- **Split inside each family.** Every split then holds the same mix of families, so a gap between splits cannot come from a different subject mix.
- **Sizes.** A training run draws about 2,400 questions, so train's 4,480 is enough. Learn-then-Test needs several hundred answered calibration questions; at an assumed coverage of about 60%, that means at least about 1,000 calibration questions, an estimate to recheck once coverage is measured. Calibration's 2,240 clears that and meets the plan's target of 2,000 to 3,000.

**Rejected:** rotating the held-out family through all 6 (leave-one-family-out, where each family takes a turn as the one held out). Each rotation needs its own trained models: about $118 more for the whole matrix at the central estimate of $2.45 per run. The held-out family is a command-line option, so a rotation costs only training money. The middle ground stays open as decision D9: once the smoke test measures real cost, about 5 extra models trained at c = 1, each with another family held out, would check that energy's result is not a fluke, for about $12. If they are skipped, the write-up names the 1-family limit.

**Status:** built 2026-12-11 at step 3.1. Changed from "split by schema" on 2026-11-24; rotation open as D9.

---

## 7. Metrics

**Choice.** `eval/metrics.py` computes, for every model on every evaluation set:

- **Execution accuracy:** the share of questions whose SQL matches the gold on every copy.
- **Coverage:** the share of questions the model answers.
- **Selective risk:** the error rate among the questions it answers.
- **The risk–coverage curve:** selective risk plotted against coverage as the confidence cutoff moves ([El-Yaniv and Wiener, 2010](https://www.jmlr.org/papers/v11/el-yaniv10a.html); [SelectiveNet, 2019](https://proceedings.mlr.press/v97/geifman19a.html)).
- **AURC and E-AURC** ([Geifman et al., 2019](https://arxiv.org/abs/1805.08206)): the area under that curve, one number for the whole trade-off where lower is better, and that area minus the best area a perfect ranking could reach.
- **RS(c):** TrustSQL's Reliability Score at c of 0, 10, and N (the test-set size). +1 for a correct answer or a correct decline, 0 for declining an answerable question, −c for a wrong answer or for answering a question that should be declined. At c = N, one wrong answer wipes out a perfect score on everything else. Declining everything scores 50 on TrustSQL's half-and-half test set, so 50 is the bar to beat.
- **Tokens per question,** and latency on the laptop through llama.cpp.
- **Realized risk at each certified cutoff,** which shows whether the guarantee held.

**Conventions I chose** where the sources leave room:

- AURC averages over the answered questions, not all N; dividing by N would give declining everything a perfect 0.
- Questions with tied confidence enter the curve as one block, so the result does not depend on input order.
- A question counts as answered when its confidence is at or above the cutoff, which lets coverage reach 100%, as Geifman et al.'s exact AURC sum needs.

**Status:** built, tested against hand-worked values.

---

## 8. The guarantee

### 8.1 Learn-then-Test, not conformal risk control

**Choice.** Learn-then-Test (LTT, [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)) certifies the confidence cutoff. It treats each candidate cutoff as a hypothesis test: at each cutoff, count n answered calibration questions and k wrong ones, compute the chance of seeing k or fewer errors if the true error rate were α (a binomial p-value), and certify the cutoff if that chance is at most δ. Cutoffs are tested from strictest to loosest, stopping at the first failure; this fixed-sequence walk avoids the full multiple-testing penalty. The certified cutoff is the loosest one that passed.

The result reads: the error rate on answered questions is at most α, with probability at least 1 − δ over the calibration draw. I certify at α of 0.05, 0.1, and 0.2, with δ = 0.05.

**Rejected.**

- **A plain threshold,** picking the cutoff where calibration error equals α. It has no finite-sample guarantee, and test error lands above α about half the time.
- **Conformal risk control** (CRC, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)) as the headline. It bounds the expected rate of "answered and wrong" over all questions. The promise here is about the error rate among answered questions, a ratio, which CRC does not bound. I report CRC's bound as a secondary result.

**Why LTT.** It bounds exactly the quantity a reader assumes from "error at most α on the questions it answers". Geifman and El-Yaniv's selection with guaranteed risk ([arXiv:1705.08500](https://arxiv.org/abs/1705.08500)) is the 2017 special case of the same idea. The cost is caution: at the same calibration size, LTT certifies a stricter cutoff.

**Assumptions, stated plainly.** New questions must resemble the calibration questions (exchangeability). The guarantee holds on average over calibration draws, so any single draw can land above α. "Correct" means what the checker says, so a lenient checker inflates the certified reliability: a 2026 study ([arXiv:2609.25938](https://arxiv.org/abs/2609.25938)) found that switching a conformal abstention certificate from one lenient database to a multi-database test suite raised held-out risk by 2.73 to 10.23 percentage points.

**Status:** settled; built at steps 8.2 and 8.3, a piece I reserved for myself.

### 8.2 The confidence signal

**Choice.** Pick, on the dev split, whichever candidate has the lowest AURC:

- the SQL's sequence log-probability (how likely the model found its own answer), summed;
- the same, divided by answer length;
- agreement among 5 sampled answers' executed results.

**Why.** The RL decline decision is a yes or no; it cannot be thresholded, so it supplies the base selectivity and the signal sits on top. Sequence probability is cheap and beat self-checking and stated confidence for SQL ([Ramachandran and Sarawagi, 2024](https://arxiv.org/abs/2411.16742)). Sample agreement costs 5 times as much but ranks well; the strongest conformal-abstention paper uses it ([arXiv:2405.01563](https://arxiv.org/abs/2405.01563)). Choosing on calibration data would void the guarantee, so the choice happens on dev.

**Status:** default (D3), settled at step 8.1.

### 8.3 Proving the guarantee holds where it should

**Choice.** Gate G4: pool the calibration and test questions, re-split them 1,000 times, certify on each calibration half, and measure realized risk on each test half. Realized risk should sit at or below α in about 1 − δ of the splits.

**Why.** It is CRC's own evaluation protocol, and it catches calibration bugs before the shift experiment relies on the code. A unit test on simulated data with a known error rate (step 8.6) checks the same thing in isolation.

**Status:** settled; Phase 8.

---

## 9. The shift experiment

**Choice.** For every ordered pair of families (A, B): calibrate on A, test on B, and record realized risk, coverage, and overshoot (realized risk minus α). With 6 families that is 30 pairs. An i.i.d. control calibrates and tests on disjoint halves of the same family, which separates ordinary sampling noise from true shift. BIRD dev and TrustSQL's 4 source datasets serve as extra test sets. The result is a heatmap of overshoot with bootstrap intervals, one per α.

**Why.** The guarantee assumes new questions look like the calibration questions; real users change subjects. No published study measures calibration transfer for text-to-SQL. The best proxy, a 2026 selective-prediction study ([arXiv:2607.06799](https://arxiv.org/abs/2607.06799)), found fine-tuned verifiers dropped from about 0.78 to about 0.66 AUROC (how well a score ranks right answers above wrong ones, where 0.5 is chance) on unseen schemas, so I expect visible breakage. A guarantee that breaks badly is still a result.

**Status:** settled; Phase 9.

---

## 10. Baselines and outside benchmarks

### 10.1 Baselines

**Choice.**

- **Prompted declining:** the untrained model with the same prompt. The anchor: frontier models told they will be penalized for errors still "typically abstain less than 1% of the time", with error rates above 10% (Reinforced Hesitation).
- **Self-consistency:** sample 5 answers and answer only if their results agree. TrustSQL found 5-sample unanimous voting notably strong.
- **Accuracy-only GRPO:** the same training without the decline option. Its curve isolates what the reward for declining buys.
- **1 or 2 frontier models** through an API, prompted to decline, capped at a few dollars.

**Why.** Each baseline answers one question a reviewer would ask: does training help over prompting, over cheap voting, over plain RL, and over a much bigger model? Prompted baselines get 2 or 3 wordings each, chosen on dev, so a weak prompt cannot make them look unfairly bad.

**Status:** settled; Phase 10.

### 10.2 Outside benchmarks

**Choice.**

- **BIRD dev** ([arXiv:2305.03111](https://arxiv.org/abs/2305.03111)): 1,534 questions on 11 databases, untouched by training. It labels no questions to decline, so it measures coverage and selective risk on answerable questions only. It ships one database per question, so its accuracy is single-copy, a weaker oracle; I say so beside every BIRD number. I report both the original and the cleaned 2025-11-06 release, which rewrites 451 of the 1,534 gold queries (D8). An audit in PVLDB ([Jin et al., 2026](https://www.vldb.org/pvldb/vol19/p931-jin.pdf)) found annotation errors in 52.8% of the BIRD Mini-Dev questions it examined, so I spot-check disagreements by hand.
- **TrustSQL test:** 4,940 questions across 4 sources, half answerable and half to decline, for RS(c) comparisons. Its hospital-records portion runs on an open-access 94-patient demo database, so no credentialed access is needed.

**Why.** BIRD ties the model to published small-model accuracy; TrustSQL is the only public benchmark with labeled questions to decline and a penalty score.

**Status:** both downloaded, fingerprinted, and rerun ([results/external_data.md](../results/external_data.md)). Whether to feed BIRD's hints is D4.

---

## 11. Statistics

**Choice.** `eval/bootstrap.py` gives:

- **Percentile bootstrap intervals over questions** ([Efron, 1979](https://doi.org/10.1214/aos/1176344552)): re-draw the test questions many times with replacement and read the spread of the metric.
- **Intervals over seeds and questions together,** with one shared question draw for all seeds: the Multi-Bootstrap ([Sellam et al., 2022](https://arxiv.org/abs/2106.16163)).
- **Paired bootstrap comparisons** on the same questions ([Koehn, 2004](https://aclanthology.org/W04-3250/); [Berg-Kirkpatrick et al., 2012](https://aclanthology.org/D12-1091/)), which closes the gap REPORT.md flagged.

With 2 seeds I report both and their mean; the interquartile mean the rliable playbook recommends ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) has nothing to trim at 2, so I use it only if a third seed fits the budget.

**Why.** Every seed answers the same test questions, so drawing separate questions per seed would make intervals about √(number of seeds) too narrow. A paired comparison removes the noise of which questions happened to be drawn, so it detects smaller real differences.

**Status:** built.

---

## 12. Budget

**Choice.** $30–50 of cloud spend in total, on Modal (whose Starter plan includes $30 of credit a month) or RunPod. Nothing over $1 is spent before the 20-step smoke test, which costs at most about $0.60.

| Runs | Reward | Count |
|---|---|---|
| 1 | Accuracy-only GRPO | 1 |
| 2–7 | c of 0.5, 1, and 4, 2 seeds each | 6 |
| 8, optional | The control model at the best c | 1 |

**Why.** At the central estimate a 300-step run costs about $2.45 on an A100, so the 8-run matrix costs about $16–36 with overhead. Every throughput figure is an estimate: no published benchmark measures GRPO with LoRA and vLLM on a 2B model on one GPU, so the smoke test measures seconds per step before the matrix starts, and the matrix runs only if it fits in about 2/3 of the remaining budget. If money runs short, the control run goes first, then second seeds for all but the best and worst c.

**Status:** settled; $0 spent ([results/spend.md](../results/spend.md)).

---

## 13. Open decisions

Each has a default, so no step waits on it. The dated outcome goes in [results/decisions.md](../results/decisions.md).

| ID | Decision | Default | Settled at |
|---|---|---|---|
| D1 | Reward for correctly declining | +1, so training reward equals RS(c) | Step 4.1 |
| D2 | Reasoning before the JSON, or JSON only | Allow reasoning, capped by the length limit | Step 4.1 |
| D3 | Confidence signal | Lowest AURC on dev | Step 8.1 |
| D4 | Feed BIRD's hints | Match the published small-model setting | Step 11.2 |
| D5 | Main model | Qwen3.5-2B, if the smoke test passes | Step 5.5 |
| D6 | Run length | 300 steps; 500 if reward is flat at 300 | Step 6.3 |
| D7 | License for the synthetic data | Permissive, unless Spider or BIRD content forces share-alike | Step 13.4 |
| D8 | Which BIRD dev to report | Both the original and the 2025-11-06 cleaned release | Step 11.2 |
| D9 | Rotate the held-out family | Energy only; about 5 extra c = 1 runs with other families held out if budget allows | Step 5.4 |

---

## 14. Known limits

- **The guarantee is conditional.** It assumes new questions resemble calibration questions, holds on average over calibration draws, and is only as strict as the checker. Section 9 measures the first assumption; the write-up states all 3.
- **Synthetic rows are unrealistic.** Columns are filled independently. This never affects correctness, but it may make the synthetic test easier than real databases; BIRD and TrustSQL check that.
- **Template English reads stiff.** An LLM paraphrase pass stays an option if the trained model fails to transfer to natural wording.
- **Averages escape the boundary check.** Only 44 of 906 planted boundary mistakes on averages or subqueries are caught; the audit report states the gap.
- **The audits so far are automated or AI-run.** A human hand check of a random sample, with counts, belongs in the paper.
- **Training speed is unmeasured.** Every cost figure is an estimate until the smoke test.
- **The novelty search has a boundary.** It did not crawl OpenReview; gate G5 reruns it.
- **BIRD uses one database per question,** so its numbers come from a weaker oracle than the synthetic ones.
- **The held-out result rests on 1 family.** Only energy is held out of training unless decision D9's rotation runs happen.

---

## References

I checked every entry's title, authors, year, venue, and link against its arXiv, ACL Anthology, journal, or Hugging Face page on 2026-12-11. Claims taken from a paper's body rather than its abstract trace to the research notes of 2026-11-04 ([REPORT.md](REPORT.md)) and 2026-12-11 ([notes/result_comparison.md](notes/result_comparison.md)).

**The closest prior work**

- Tian, Zhuo, Wang, et al. 2026. Boundary-Aware NL2SQL: Integrating Reliability through Hybrid Reward and Data Synthesis (BAR-SQL). arXiv preprint. https://arxiv.org/abs/2601.10318
- Mohamadi, Wang, and Li. 2025. Honesty over Accuracy: Trustworthy Language Models through Reinforced Hesitation. arXiv preprint. https://arxiv.org/abs/2511.11500
- Luo, Wu, Zhang, et al. 2026. Aligning Language Models with Selective Prediction (RLSR). NeurIPS 2026. https://arxiv.org/abs/2607.03528
- Jha, Mahajan, Aravindan, et al. 2026. Rewarding Intellectual Humility: Learning When Not to Answer in Large Language Models. arXiv preprint. https://arxiv.org/abs/2601.20126

**RL training for text-to-SQL and reasoning**

- Shao, Wang, Zhu, et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). arXiv preprint. https://arxiv.org/abs/2402.03300
- Liu, Chen, Li, et al. 2025. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv preprint. https://arxiv.org/abs/2503.20783
- Yao, Sun, Borchmann, et al. 2025. Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL. arXiv preprint. https://arxiv.org/abs/2505.20315
- Ma, Zhuang, Xu, et al. 2025. SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning. NeurIPS 2025. https://arxiv.org/abs/2504.08600
- Sheng and Xu. 2025. SLM-SQL: An Exploration of Small Language Models for Text-to-SQL. arXiv preprint. https://arxiv.org/abs/2507.22478

**Declining, reliability, and ambiguity**

- Lee, Chay, Cho, et al. 2024. TrustSQL: Benchmarking Text-to-SQL Reliability with Penalty-Based Scoring. arXiv preprint. https://arxiv.org/abs/2403.15879
- Lee, Hwang, Bae, et al. 2022. EHRSQL: A Practical Text-to-SQL Benchmark for Electronic Health Records. NeurIPS 2022 Datasets and Benchmarks. https://arxiv.org/abs/2301.07695
- Bhaskar, Tomar, Sathe, et al. 2023. Benchmarking and Improving Text-to-SQL Generation under Ambiguity (AmbiQT). EMNLP 2023. https://arxiv.org/abs/2310.13659
- Saparina and Lapata. 2024. AMBROSIA: A Benchmark for Parsing Ambiguous Questions into Database Queries. NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.19073
- Song, Shi, and Zhao. 2025. The Hallucination Tax of Reinforcement Finetuning. arXiv preprint. https://arxiv.org/abs/2505.13988
- Zhai, Liang, and Kang. 2026. Abstain-R1: Calibrated Abstention and Post-Refusal Clarification via Verifiable RL. ACL 2026. https://arxiv.org/abs/2604.17073
- Gao, Huang, Luo, et al. 2026. KARL: Mitigating Hallucinations in LLMs via Knowledge-Boundary-Aware Reinforcement Learning. arXiv preprint. https://arxiv.org/abs/2604.22779
- Zhang, Fan, Zheng, et al. 2026. To Answer or to Abstain: Mitigating Search-Agent Hallucinations via Abstention-Aware Reinforcement Learning (AWA-RL). arXiv preprint. https://arxiv.org/abs/2607.10738
- Cohen, Dobler, Biran, et al. 2024. I Don't Know: Explicit Modeling of Uncertainty with an [IDK] Token. NeurIPS 2024. https://arxiv.org/abs/2412.06676

**Data, benchmarks, and correctness**

- Yu, Zhang, Yang, et al. 2018. Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task. EMNLP 2018. https://arxiv.org/abs/1809.08887
- Li, Hui, Qu, et al. 2023. Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs (BIRD). NeurIPS 2023 Datasets and Benchmarks. https://arxiv.org/abs/2305.03111
- Zhong, Yu, and Klein. 2020. Semantic Evaluation for Text-to-SQL with Distilled Test Suites. EMNLP 2020. https://arxiv.org/abs/2010.02840; code: https://github.com/taoyds/test-suite-sql-eval
- Li, Wu, Zhang, et al. 2025. OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale (SynSQL-2.5M). arXiv preprint. https://arxiv.org/abs/2503.02240
- Gretel.ai. synthetic_text_to_sql, 100 domains, Apache 2.0. Hugging Face dataset. https://huggingface.co/datasets/gretelai/synthetic_text_to_sql
- Ranaldi, Ruzzetti, Onorati, et al. 2024. Investigating the Impact of Data Contamination of Large Language Models in Text-to-SQL Translation. Findings of ACL 2024. https://arxiv.org/abs/2402.08100
- Wu, Zhang, Dong, et al. 2025. Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination. AAAI 2026. https://arxiv.org/abs/2507.10532
- Jin, Choi, Zhu, and Kang. 2026. Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards. PVLDB 19(5): 931–944. https://www.vldb.org/pvldb/vol19/p931-jin.pdf
- Lei, Chen, Ye, et al. 2024. Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows. ICLR 2025. https://arxiv.org/abs/2411.07763
- Kim, Jeon, Choi, et al. 2024. FLEX: Expert-level False-Less EXecution Metric for Text-to-SQL Benchmark. NAACL 2025: 4448–4475. https://arxiv.org/abs/2409.19014
- Zhao, Liu, Yu, et al. 2025. One Token to Fool LLM-as-a-Judge. arXiv preprint. https://arxiv.org/abs/2507.08794
- He, Zhao, Wang, and Wang. 2024. VeriEQL: Bounded Equivalence Verification for Complex SQL Queries with Integrity Constraints. OOPSLA 2024. https://arxiv.org/abs/2403.03193
- Klopfenstein, He, Tremante, et al. 2025. SpotIt: Evaluating Text-to-SQL Evaluation with Formal Verification. ICLR 2026. https://arxiv.org/abs/2510.26840

**Selective prediction and guarantees**

- El-Yaniv and Wiener. 2010. On the Foundations of Noise-free Selective Classification. JMLR 11: 1605–1641. https://jmlr.org/papers/v11/el-yaniv10a.html
- Geifman and El-Yaniv. 2017. Selective Classification for Deep Neural Networks. NeurIPS 2017. https://arxiv.org/abs/1705.08500
- Geifman, Uziel, and El-Yaniv. 2019. Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers (AURC and E-AURC). ICLR 2019. https://arxiv.org/abs/1805.08206
- Geifman and El-Yaniv. 2019. SelectiveNet: A Deep Neural Network with an Integrated Reject Option. ICML 2019, PMLR 97: 2151–2159. https://proceedings.mlr.press/v97/geifman19a.html
- Angelopoulos, Bates, Candès, et al. 2021. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. arXiv preprint. https://arxiv.org/abs/2110.01052
- Angelopoulos, Bates, Fisch, et al. 2022. Conformal Risk Control. arXiv preprint. https://arxiv.org/abs/2208.02814
- Liu, Qiao, Zhang, and Chen. 2026. Certified Against Which Oracle? Execution Labels Set the Reported Risk of Conformal Abstention for Text-to-SQL. arXiv preprint. https://arxiv.org/abs/2609.25938
- Ramachandran and Sarawagi. 2024. Text-to-SQL Calibration: No Need to Ask, Just Rescale Model Probabilities. arXiv preprint. https://arxiv.org/abs/2411.16742
- Abbasi Yadkori, Kuzborskij, Stutz, et al. 2024. Mitigating LLM Hallucinations via Conformal Abstention. arXiv preprint. https://arxiv.org/abs/2405.01563
- Richardson. 2026. What Predicts Correctness in Text-to-SQL? A Selective-Prediction Study. arXiv preprint. https://arxiv.org/abs/2607.06799

**Statistics**

- Efron. 1979. Bootstrap Methods: Another Look at the Jackknife. Annals of Statistics 7(1): 1–26. https://doi.org/10.1214/aos/1176344552
- Koehn. 2004. Statistical Significance Tests for Machine Translation Evaluation. EMNLP 2004: 388–395. https://aclanthology.org/W04-3250/
- Berg-Kirkpatrick, Burkett, and Klein. 2012. An Empirical Investigation of Statistical Significance in NLP. EMNLP-CoNLL 2012: 995–1005. https://aclanthology.org/D12-1091/
- Sellam, Yadlowsky, Wei, et al. 2022. The MultiBERTs: BERT Reproductions for Robustness Analysis (the Multi-Bootstrap). ICLR 2022. https://arxiv.org/abs/2106.16163
- Agarwal, Schwarzer, Castro, et al. 2021. Deep Reinforcement Learning at the Edge of the Statistical Precipice (rliable). NeurIPS 2021. https://arxiv.org/abs/2108.13264
- Hanley and Lippman-Hand. 1983. If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators (the rule of three). JAMA 249(13): 1743–1745. https://doi.org/10.1001/jama.1983.03330370053031

**Models and tools**

- Qwen team. Qwen3.5-2B model card, Apache 2.0. https://huggingface.co/Qwen/Qwen3.5-2B
- Hugging Face. SmolLM3-3B model card, Apache 2.0. https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- Hu, Shen, Wallis, et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. https://arxiv.org/abs/2106.09685
- Kwon, Li, Zhuang, et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023. https://arxiv.org/abs/2309.06180
- Hugging Face. TRL GRPOTrainer documentation. https://huggingface.co/docs/trl/main/en/grpo_trainer
- Unsloth. Reinforcement learning guide. https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide
