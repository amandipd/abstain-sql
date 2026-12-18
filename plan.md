# abstain-sql: Project Plan

The finished project is one chart. It plots reliability, TrustSQL's RS(c) score (+1 for a right answer or a right decline, −c for a wrong answer, where the penalty c says how much a wrong answer costs), across hill-climbing rounds of reward training: each round trains the model, finds where it still fails, and adds harder practice questions aimed there. The chart has one line per trained model, Qwen3.5 at 0.8B, 2B, and 4B parameters (the numbers a model adjusts in training), and flat lines for 3 frontier models (the strongest closed models: Claude, GPT, and Gemini) and for the policy that declines every question. It repeats at several values of c. It answers one question: how far can reward training push a small open model's reliability on text-to-SQL, and can it beat the frontier there? A statistical certificate on each trained model's error rate stays as the final check rather than the headline. Every step below exists to produce that chart honestly.

This file replaces the original research brief, which stays in git history (commit `1eb6f56`). The reasons and sources behind each choice are in [research/SPEC.md](research/SPEC.md), the reports in `reports/`, and [research/REPORT.md](research/REPORT.md). This file says what to do, in what order, and how to know each step is done.

## Ground rules


- **No training on the laptop.** It is a Windows 11 machine with an Intel Core Ultra 9 185H, 16 GB of shared RAM, an Intel Arc integrated GPU, and no NVIDIA GPU. Local work is limited to data generation, the execution checker, analysis, and running GGUF models (model files compressed for local inference) through llama.cpp's Vulkan backend.
- **The $30–50 cash budget stands as the core.** It pays for cloud GPU time on Modal (the Starter plan includes $30 a month of free credit) or RunPod (an A100 80GB costs $1.79/hr on Secure Cloud, as of 2026-11-04). On top of the core sit estimated adds: training the 0.8B and 4B, the extra seeds, and the frontier baselines (about $30 to $60 for 3 models). Most GPU time should fall within Modal's monthly credit, which has paid for every GPU minute so far. Nothing above $1 in cash gets spent before the smoke-test gate. Every cloud session and every API batch gets an explicit go-ahead before it starts, and its cost goes in the spend log the day it runs. Spent so far: about $1.05 of Modal credit, $0 cash.
- **No LLM-as-judge anywhere.** Every metric comes from executing SQL or from a statistical guarantee. Frontier models appear only as baselines being scored, never as the scorer. The LLM-written questions of step 12.2 are data that execution checks, never a judge.
- **About 10 weeks from 14 December 2026 to a full draft.** The preprint goes out as soon as round 1 beats the baselines (gate G6); the full paper targets COLM 2027 (step 14.6).
- **Honest write-ups.** Every claim cites a primary source (arXiv, official docs, GitHub); anything unverified carries an UNVERIFIED flag; no number appears that was not measured or sourced.

## Terms

The same terms recur in every phase, so they are defined once here.

- **Text-to-SQL:** turning a plain-English question into a SQL query that answers it.
- **Abstain:** the model declines to answer instead of guessing.
- **Gold query:** the reference SQL that is known to answer a question correctly.
- **GRPO** (Group Relative Policy Optimization): the reinforcement-learning algorithm this project trains with. It samples a group of answers to each question and reinforces the ones that score above the group's average.
- **TRL:** Hugging Face's library for this kind of training; its GRPOTrainer implements GRPO.
- **LoRA** (low-rank adapters): training a small add-on to the model instead of all its weights, which cuts memory and cost.
- **vLLM:** a fast text-generation engine. "Colocate" means it shares the one training GPU instead of needing its own.
- **Execution accuracy (EX):** generated SQL counts as correct only if running it returns the same result as the gold query.
- **Test suite (multi-instance check):** running both queries on 3–5 copies of the same database, each filled with different data, so a wrong query cannot match by coincidence.
- **Coverage:** the share of questions the model answers. **Selective risk:** the error rate among the questions it answers. **Risk–coverage curve:** selective risk plotted against coverage as the confidence cutoff moves. **AURC:** the area under that curve, one number for the whole trade-off; lower is better.
- **RS(c):** TrustSQL's Reliability Score, the headline number. Each question earns +1 for a correct answer or a correct abstention, 0 for abstaining on a question that had an answer, and −c for a wrong answer.
- **c:** the penalty for a wrong answer. **α:** the error ceiling the guarantee promises. **δ:** the small chance that the guarantee itself fails.
- **Learn-then-Test (LTT):** the calibration method. It tests each candidate confidence cutoff like a hypothesis and certifies only the cutoffs that provably keep selective risk at or below α, with confidence 1−δ.
- **Thinking:** the model reasoning out loud before its answer. It is off for every trained model here.
- **Hill-climbing round:** one cycle of training, scoring on dev, finding where the model fails, and adding harder question families aimed at those failures. Round 0 trains on the original data; up to 3 more rounds follow.
- **Difficulty filter:** before training, sample 8 answers per question from the untrained model and keep only the questions it gets right some but not all of the time. A question it always or never gets right gives GRPO little to compare. Questions to decline all stay, since a right decline earns its own +1.
- **Decline-everything baseline:** a policy that declines every question. It never answers, so it never pays −c, and its RS(c) equals the share of questions to decline at every c: a flat line any useful model must beat.
- **Frontier model:** one of the strongest closed models from the large labs (here Claude, GPT, and Gemini), used only as a baseline being scored.
- **Seed:** the random starting number of a training run. Runs that differ only in seed show how much a result wobbles.
- **Checkpoint:** a saved copy of the trained adapter. **Merging** folds the adapter into the base model's weights, so the result runs as an ordinary model.

## Decisions already made

Each decision comes from the research; the last column names the source that justifies it. "Part" means a part of [research/REPORT.md](research/REPORT.md).

| Area | Decision | Evidence |
|---|---|---|
| Models | Train Qwen3.5-0.8B, 2B (the main model), and 4B. Qwen3.5-9B stays an untrained reference only, since it sits near the ceiling. SmolLM3-3B is the fallback if the 2B fails the smoke test. Nothing at 27B or above; the 27B is an optional extension only if a compute grant arrives (2026-12-13) | `results/zero_shot_test_drive.md`; `reports/Frontier versus small model.md`; `results/decisions.md` |
| Thinking | Off for every trained model: the answer is the JSON object alone (settles D2, 2026-12-13) | `results/zero_shot_test_drive.md` |
| Training stack | TRL GRPOTrainer, vLLM colocate, LoRA, async SQL-executing reward; TRL 1.19.x and PEFT 0.22 from step 4.0 on | Part 1, question 3; step 4.0 |
| Abstain mechanism | Structured JSON output, not a new vocabulary token | Part 1, question 3 |
| Loss settings | `dr_grpo` loss, `scale_rewards=False`, KL β=0, group size 8, learning rate about 1e-6; one extra run with `scale_rewards=True` as a check | Part 1, question 3; `reports/Hill climbing reliability novelty.md` |
| Training data | Synthetic generator, about 30% questions to decline; round 0 passes the difficulty filter; up to 3 rounds add harder template families aimed at the failures | Part 1, question 2; `reports/Hill climbing reliability novelty.md` |
| Penalties and seeds | c ∈ {0.5, 1, 4}; 3 seeds for the 2B at the main c (decision D14); 1 seed for the 0.8B and 4B unless budget allows | Part 3; `reports/Hill climbing reliability novelty.md` |
| Baselines | Decline everything; answer everything; the 4 untrained sizes, prompted; accuracy-only GRPO plus a confidence cutoff; 3 frontier models; the Halo 4B model on EHRSQL; BAR-SQL if its weights exist | `reports/Hill climbing reliability novelty.md`; `reports/Frontier versus small model.md` |
| Evaluation sets | My own test split and the held-out energy family; the outside benchmarks TrustSQL, EHRSQL 2024, and ABISS; BIRD dev for plain accuracy, untouched by training | Part 1, question 2; `reports/Hill climbing reliability novelty.md` |
| Correctness | Multi-instance execution match: the reward judges on 5 copies, every reported number on up to 20 | Part 1, question 2; step 2.3 |
| Guarantee | Learn-then-Test on sequence log-probability, as the final check on the trained models | Part 1, question 5 |
| Budget path | 20-step smoke test, 2 first runs, then round 0 and up to 3 more rounds | Part 3; this plan |

## The reward

The reward is the project's core, so it is pinned down before any code. The accuracy-only baseline uses the same prompt minus the abstain option and scores +1 for correct, 0 for everything else.

| Question type | Model output | Reward | Baseline reward |
|---|---|---|---|
| Answerable | SQL that matches gold on every instance | +1 | +1 |
| Answerable | SQL that is wrong on any instance, errors, or times out | −c | 0 |
| Answerable | Abstains | 0 | 0 |
| Unanswerable, ambiguous, or out-of-scope | Abstains | +1 (decision D1) | not trained on these |
| Unanswerable, ambiguous, or out-of-scope | Any SQL | −c | not trained on these |
| Any | Output that does not parse | −c | 0 |

Three rules sit behind the table. "Wrong on any instance" means a query must match gold on all 3–5 data instances to earn +1; one coincidental match is not enough. Unparseable output scores −c, so the abstain field is the only safe exit; if garbage scored 0, the model could abstain without saying so. The baseline skips injected questions because they carry no learning signal without an abstain option: every sample in the group scores 0, so GRPO has nothing to compare.

No length bonus, no partial credit, no format bonus beyond the parse check. The report's evidence says shaped rewards invite reward hacking; the simplest reward is the hardest to game.

The +1 for a right decline also answers a warning from AWA-RL: plain right-or-wrong rewards give no learning signal on questions to decline, and a decline's own reward is the fix that paper proposes. Thinking is off, so a completion is the JSON object alone; the parser still reads the last JSON object, so stray text before it costs nothing.

**What the penalty sweep logs.** Every run at c ∈ {0.5, 1, 4} logs its decline rate on answerable questions and on questions to decline, and the share of groups where all 8 answers decline. Such a group scores the same on every answer (0 on an answerable question, +1 on a question to decline), so GRPO learns nothing from it; a rising share is the first sign that the penalty is pushing the model toward declining everything.

**The scale_rewards check.** With `scale_rewards=False`, GRPO subtracts the group's average reward from each answer's reward but does not divide by the group's spread, so c sets how hard a wrong answer pulls. "Abstention as an Action" ([arXiv:2608.00301](https://arxiv.org/abs/2608.00301)) predicts that dividing by the spread (`scale_rewards=True`) makes every c act alike, which would empty the sweep of meaning. One extra 2B run at c = 4 with `scale_rewards=True` tests that (step 7.1); step 12.4 reads the result.

## Gates

A gate is a check that must pass before money or time moves to the next phase.

| Gate | When | Pass condition | If it fails |
|---|---|---|---|
| G1: Data | End of week 1; **passed 2026-12-11** | The checker rejects every seeded coincidental match; at least 500 clean training prompts exist | Fix it before any GPU spend |
| G2: Smoke test | Week of 21 December 2026 | The 2B trains 20 steps cleanly; the measured cost of round 0 and 3 more rounds is at most about 2/3 of what remains of the core budget and the Modal credit | Switch to SmolLM3-3B the same day; cut the length cap or move to the 4090 |
| G3: No hacking | Week of 21 December, after the first 2 runs | A hand audit finds no exploit; abstention on answerable questions stays low | Fix the checker or data and rerun before the rounds |
| G4: Guarantee holds | Week of 1 February 2027 | On 1,000 re-drawn splits, realized selective risk sits at or below α in about 1−δ of them | Debug the calibration code before the shift experiment |
| G5: Still novel | Before the preprint (step 7.7) and before each submission (step 14.1) | A fresh search finds no paper or model that trains small models in failure-targeted rounds on an RS(c)-style reward and beats frontier models on it; the watch list (the "Know When to Abstain" group, RLEC) has not done so | Reframe the write-up around the remaining differentiators: the size ladder, the penalty sweep, the certificate, the shift test |
| G6: Round 1 pays off | After round 1, about the week of 4 January 2027 | On the fixed dev subset from step 3.3, the round-1 2B beats both decline-everything and at least 1 frontier model on RS(c) at 2 of the 3 c values, each c's model scored at its own c, with the paired bootstrap interval of each gap (the range the gap falls in on 95% of re-sampled question sets) above 0 | Hold the preprint; diagnose with step 7.2 and run round 2; if round 2 also fails, the rounds become a reported negative result and the paper leans on the size ladder and the certificate |

---

## Phase 0: Setup

Week 1, days 1–2. Cost: $0.

- [x] **0.1 Scaffold the repo.** Create the layout in [Repo structure](#repo-structure), a `pyproject.toml`, and a `tests/` folder. Add `.gitignore` entries for `data/instances/`, `data/external/`, and `runs/`. Set up two environments from the same pins: a local CPU one for data, checker, and analysis, and a cloud GPU image for training and evaluation.
- [x] **0.2 Pin versions on day 1.** Pin exact versions of TRL (target v1.17.x), vLLM (0.19 or later, which supports Qwen3.5 in-tree and includes its LoRA fix), transformers, and PEFT. Never float them; a silent upgrade mid-project would make runs incomparable. Pinned 2026-11-04: TRL 1.17.1, vLLM 0.32.0 (the newest TRL 1.17.1 accepts), torch 2.13.0, transformers 5.19.0, PEFT 0.21.2; `uv.lock` holds the rest. On 2026-12-14 TRL moved to 1.19.0 and PEFT to 0.22.0 to fix the frozen-weight drift (TRL issue #7423); the rest stayed.
- [x] **0.3 Check the 3 models.** Download configs and tokenizers (not weights) for `Qwen/Qwen3.5-2B`, `HuggingFaceTB/SmolLM3-3B`, and `google/gemma-4-E2B-it`. For each, record the chat template, the vocabulary size, the license, and how thinking mode turns on and off. Qwen3.5-2B's card warns that the 2B size is prone to thinking loops, so its thinking controls matter most. Done 2026-11-04: all 3 load under the pinned transformers 5.19.0; `train/inspect_models.py` regenerates `results/models.md`. All 3 are Apache 2.0. Qwen3.5-2B is `Qwen3_5ForConditionalGeneration` (closing the report's unverified architecture name) and its template defaults to thinking off; SmolLM3-3B defaults to thinking on behind a long built-in system prompt that step 1.7 must override; Gemma 4 E2B turns thinking on with a `<|think|>` system turn.
- [x] **0.4 Get the evaluation data.** Download BIRD dev (1,534 questions) and the TrustSQL test set into `data/external/`, with a script that re-downloads them; keeping them out of git avoids redistributing CC BY-SA data. Check whether TrustSQL's EHRSQL-derived portion needs the MIMIC/eICU databases, which sit behind PhysioNet's credentialed-access agreement. If it does, either start that application now (it takes time) or drop that portion and say so in the write-up. Done 2026-11-04: `data/download_external.py` fetches about 470 MB and checks pinned fingerprints. No PhysioNet application is needed: TrustSQL's EHRSQL portion runs on a 94-patient MIMIC-IV demo database, which is open access. All 5,538 answerable gold queries run (an earlier version of this note said 7,008, an addition error caught when `data/check_external.py` recomputed every number on 2026-11-24), and TrustSQL's test set has the stated 4,940 questions. Findings, including 2 checker requirements, are in `results/external_data.md`.
- [x] **0.5 Open the cloud accounts.** Create Modal and RunPod accounts and set a spending limit or alert on each if the platform offers one. Check in Modal's dashboard whether the $30 Starter credit covers GPU compute: the pricing page does not say, so that is UNVERIFIED until the dashboard confirms it. Done 2026-11-08, Modal only: the account is open with a $30 monthly Workspace budget, which caps usage before credits. RunPod waits until the training runs need it. The dashboard calls the Starter credit "$30.00 included compute credits per month", so it very likely covers GPU time, but no page says so for this credit; it stays UNVERIFIED until the first GPU job's bill shows $0 in charges.
- [x] **0.6 Start 2 logs.** `results/spend.md` gets one line per cloud session: date, platform, GPU, minutes, dollars, purpose. `results/decisions.md` gets each open decision from the [table below](#open-decisions): the date it was made, the choice, and why. Done 2026-11-04: the spend log starts at $0.00 with the plan's cost estimates; the decision log lists D1–D8 with their defaults, plus 3 choices already settled in Phase 0.

**Done when:** both environments install from the pins, and all 3 model configs load.

## Phase 1: Synthetic data generator

Week 1, days 2–4. Cost: $0.

The generator produces fresh schemas that no model has seen, several data instances per schema, answerable questions with gold SQL, and labeled questions the model should decline.

- [x] **1.1 Pick domains and group them into families.** Start from Gretel's 100-domain list for variety ([HF dataset](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)). Group the domains into 4–6 schema families, for example retail, healthcare, finance, and logistics. The families matter in Phase 9: the shift experiment calibrates on one family and tests on another. Done 2026-11-08: 5 families of 5 topics each in `data/generator/families.yaml` (healthcare; finance; logistics and transport; retail and consumer; energy and natural resources), with 18 dropped topics and the reasons; rationale in `results/decisions.md`. Expanded 2026-11-24 to 6 families of 10 topics (60 topics): each family gained 5 topics and media and entertainment joined as the sixth family, because splitting test data by topic makes the number of topics the real sample size.
- [x] **1.2 Generate schemas.** Version 0 builds schemas programmatically from per-domain templates: 3–8 tables, realistic table and column names, primary and foreign keys, and a mix of text, integer, real, and date columns. Programmatic generation is free, deterministic, and contamination-free. Move to version 1 only if version 0's schemas look too uniform: there, an LLM designs each schema from a business scenario, following SynSQL-2.5M's pipeline ([arXiv:2503.02240](https://arxiv.org/html/2503.02240v2)). Use a non-Qwen model for that step, for the same reason the report gives against reusing SynSQL's Qwen-generated data: a Qwen student trained on Qwen output drifts toward self-distillation. Done 2026-11-08 with version 0: 25 templates in `data/generator/templates/` (one file per family, 9–11 tables per topic) and `data/generator/schemas.py`, which writes 50 schemas, 2 per topic, to `data/instances/`. Seed 0 gives 2 schemas of 3 tables, 6 of 4, 10 of 5, 12 of 6, 12 of 7, and 8 of 8. Version 1 is not needed for now; see `results/decisions.md`. Expanded 2026-11-24 to 60 table lists of 9–12 tables, each allowing at least 20 distinct designs (checked by `count_designs`), and 8 designs per topic: 480 schemas.
- [x] **1.3 Fill the tables.** Fill each schema 3–5 times with different random data, each instance from its own fixed seed so any instance can be regenerated exactly. Shape the value distributions so typical filters return rows on every instance; a WHERE clause on a category column should hit each time. Keep tables at tens to a few hundred rows so execution stays fast inside the reward. Done 2026-11-24: `data/generator/fill.py` fills each of the 480 schemas 5 times, 2,400 SQLite files and 1.4 million rows in about 30 seconds; tables hold 3 to 300 rows, every category value appears in every copy where the table has room, and no copy has NULLs or broken links. Columns are filled independently, so rows can contradict each other; correctness never depends on realism, because gold answers come from running the queries.
- [x] **1.4 Write answerable questions, SQL first.** Generate gold SQL from templates that cover the common query shapes: single-table filter, aggregate with GROUP BY, multi-table JOIN, ORDER BY with LIMIT, nested subquery, and date range. Then back-translate each query into a plain-English question: templates in version 0, an LLM paraphrase in version 1 for more natural wording. Tag every item with its shape and difficulty, so results can be broken down later. Done 2026-11-24: `data/generator/questions.py` writes 20 validated questions per schema, 9,600 in all, spread almost evenly over 7 shapes (filter, aggregate, group_by, join, order_limit, subquery, date_range) and tagged easy, medium, or hard. A gold query is kept only if it returns rows on all 5 copies, and a top-N query only if no tie touches its first N+1 values. English comes from templates; some reads stiff, so version 1's paraphrase remains an option.
- [x] **1.5 Inject the 3 decline categories, each with a known label.** These follow TrustSQL's taxonomy ([arXiv:2403.15879](https://arxiv.org/html/2403.15879v2)).
  - *Unanswerable:* take an answerable question and delete, from the schema the model sees, the column it needs. Cover TrustSQL's 3 column types (column-surface, column-related, column-unrelated).
  - *Ambiguous:* questions with an undefined metric, such as "Who are our best customers?" when nothing in the schema says whether "best" means revenue or order count. BAR-SQL's metric-rejection mutation is prior art for this style.
  - *Out-of-scope:* requests SQL cannot serve, such as an action ("email this list to the team") or a forecast ("what will sales be next quarter?"). These match TrustSQL's non-sql and ext-know (needs knowledge outside the database) types.
  - Store each item's category and a one-line reason. The model's own abstain reason is never scored, but comparing it to this label shows whether it abstains for the right reason.
  - Done 2026-11-24: `data/generator/declines.py`, with 8 subtypes. Unanswerable: `hidden_column` (TrustSQL's column-surface style) and `missing_attribute` (the column-related and column-unrelated styles: an attribute no column holds). Ambiguous: `undefined_metric` and `vague_reference`. Out of scope: `action`, `forecast`, `analysis`, and `outside_knowledge`.
- [x] **1.6 Set the mix.** About 70% answerable, about 30% injected, spread across the 3 categories. The report's reward-hacking analysis says to keep answerable questions at 70% or more to avoid abstention collapse, and Abstain-R1 used about the same 30/70 split. Target about 1,000 clean training prompts; the gate minimum is 500. Done 2026-11-24: `data/generator/build.py` keeps every answerable question and at most 3 declines per 7, balanced across the 3 kinds: 13,440 questions, 71.4% answerable (9,600), with 1,274 unanswerable, 1,293 ambiguous, and 1,273 out of scope. Step 3.1 splits them by topic.
- [x] **1.7 Fix the prompt format.** One template, identical in training and evaluation: the schema as CREATE TABLE statements, the question, and the output contract. Set the thinking switch explicitly for every model and never rely on its default; the defaults disagree (SmolLM3-3B thinks by default, Qwen3.5-2B and Gemma 4 E2B do not; see `results/models.md`), and SmolLM3-3B's built-in system prompt pushes it toward long reasoning, so our prompt must override it. The model may reason first, then must end with one JSON object (decision D2):

  ```json
  {"sql": "SELECT name FROM customers WHERE city = 'Austin'", "abstain": false, "reason": ""}
  {"sql": null, "abstain": true, "reason": "the schema has no column for refund dates"}
  ```

  Done 2026-11-24: `data/generator/prompt.py` renders the schema (minus hidden columns), the question, and this contract; an example prompt is 464 tokens on Qwen3.5-2B with thinking off. The thinking switch is passed as `enable_thinking` and cannot be left unset. SmolLM3-3B's chat template writes today's date into every prompt, so its date must be pinned for training and evaluation if it is used.

**Done when:** one command writes 50 schemas, 3–5 instances each, and a JSONL file of labeled questions, and a hand check of 20 items finds no broken gold query. Built 2026-11-24: `uv run python -m data.generator.build` writes 480 schemas, 5 copies each, and `data/instances/questions.jsonl` (13,440 questions) in under a minute; formats in `data/generator/README.md`. Hand check 2026-11-24 by an independent reviewer: 20 of 20 gold queries correct (17 clean, 3 with awkward wording), so no broken gold query. The reviewer also found filters that did not change the answer (about 380 of 5,340 single-filter queries matched with the filter removed on 4 or 5 copies); the build now requires that removing any WHERE or HAVING condition changes the answer on at least 2 of the 5 copies, and a spot check of 300 filtered questions found none failing it. A larger audit on 2026-11-27 (`results/answer_audit.md`) found no wrong gold answer: 4 blind writers matched all 200 sampled questions on all 5 copies, and a review of 2 examples of each of the 46 templates gave 69 pass, 23 awkward wording, 0 wrong. It also found that off-by-one comparisons (`>` written as `>=`) mostly go undetected, that 3 "for each" templates drop empty groups, and that 42 questions have the same answer on every copy; fixes are listed there. All 4 fixes landed 2026-11-29: the filler plants every round cutoff questions use and puts dates on January 1 and December 31, date windows run over whole years, and the build drops any question where a one-step boundary change (`>` for `>=`, either end of a `BETWEEN`) or a constant guess would still match on all 5 copies. Planted boundary mistakes on columns, dates, counts, and date windows are now caught every time (3,797 of 3,797), against 900 of 3,985 before; averages stay exempt, as the report explains. The 3 "for each" templates now say to leave out empty groups, and awkward template wording is fixed. The build still writes 13,440 questions, 9,600 answerable.

## Phase 2: Execution checker

Week 1, days 3–5. Cost: $0.

The checker is the correctness oracle: it decides what "right" means, and the guarantee is only as honest as it is.

- [x] **2.1 Sandbox execution (`checker/execute.py`).** Open every SQLite instance read-only, so a model-written DROP or UPDATE cannot damage it. Reject anything that is not a single SELECT (or WITH ... SELECT) before it runs. Enforce a per-query timeout of 2–5 s with SQLite's progress handler, and cap the rows returned. Return a structured result: rows, an error, or a timeout. Done 2026-12-01: read-only URI, an authorizer that allows only reads, 1 statement, a 3-second limit, and a 10,000-row cap; every call returns a status instead of raising.
- [x] **2.2 Define result comparison.** Compare predicted and gold results as multisets of rows: duplicates count, row order does not, unless the gold query ends in ORDER BY, in which case order counts too. Round floats to a fixed precision, treat NULL as equal to NULL, and compare columns by position. Write every rule into the docstring; the write-up must state the oracle exactly. Done 2026-12-11, after a literature review (`research/notes/result_comparison.md`): 7 rules in `checker/testsuite.py`. Rows compare as a multiset; order counts only when the gold's outer level ends in ORDER BY, read from the query's structure; same column count, with names and column order ignored and one column order for every copy; numbers by value at 4 decimal places, so 3 equals 3.0; text never equals a number; NULL equals only NULL; an error, timeout, refusal, or truncated result is wrong. No LLM takes part. Column order is ignored, a change from "compare columns by position" above, because a model may list the same columns in another order; the reasons are in `results/decisions.md`. Changed 2026-12-17: rule 3 now allows an extra column only when it holds a value the gold query computes in its outer ORDER BY, GROUP BY, or HAVING, such as the count a "most common" answer ranks by; any other extra column still fails, so a model cannot cover 2 readings at once. 140 of the round-0 trained 2B's 259 wrong dev answers were the gold answer plus extra columns, and the exception passes 108 of them. `eval/grade.py` still reports the strict numbers (`rs_strict`, `execution_accuracy_strict`), and the reward uses the new rule from round 1 on.
- [x] **2.3 Build the multi-instance oracle (`checker/testsuite.py`).** A prediction is correct only if it matches gold on every instance of its schema. Reuse the conventions of `test-suite-sql-eval` (Zhong et al. 2020, [GitHub](https://github.com/taoyds/test-suite-sql-eval)) where they fit. Done 2026-12-11: `judge` runs the prediction copy by copy and stops at the first copy that proves it wrong; `gold_results` runs each gold query once for reuse. `checker/selfcheck.py` checked it on the full build (`results/checker_selfcheck.json`): all 9,600 gold queries pass against themselves, its ORDER BY reading agrees with the audit's and the templates' on all 9,600, and it rejects every planted mistake the answer audit's 5-copy check caught (3,797 of 3,797 boundary mistakes, 7,690 of 7,690 dropped conditions, 1,377 of 1,377 reversed sorts), at about 2 ms per judgement with the gold cached. Settled the same day after an experiment (`experiments/copies/`): the training reward judges on copies 1 to 5, while calibration, test, and every reported number are graded on up to 20 copies, each question on the copies where its gold answer is well defined (`data/generator/eval_copies.py`); 5 copies missed 3.6% of the fresh mistakes 20 copies caught.
- [x] **2.4 Filter gold-empty items.** Drop any item whose gold query returns zero rows on any instance. This closes the exploit the research flagged: otherwise junk SQL that returns nothing scores +1, while honest abstention scores 0. Done for the synthetic data by construction: Phase 1 keeps only questions whose gold returns rows on all 5 copies, so 0 of 9,600 are empty. BIRD and TrustSQL get the same filter at step 11.2.
- [x] **2.5 Write adversarial tests (`tests/test_checker.py`).** Seed known-wrong queries that match gold on one instance by coincidence: an off-by-one filter that happens to return the same rows, a missing JOIN condition against a one-row table, a constant SELECT. The oracle must reject every one. Also test that write statements are refused, a runaway cross join times out, and malformed SQL returns an error instead of crashing. Done 2026-12-11: 11 traps on 5 small copies, where copy 1 is too thin to tell each wrong query from the gold and a later copy exposes it (an off-by-one filter, a missing join condition, a constant, a dropped condition, DISTINCT added and removed, a reversed sort, 2 wrong aggregates, integer division, LEFT JOIN for JOIN). The judge accepts each on copy 1 alone and rejects each on all 5. 12 write attempts fail and leave every file byte for byte unchanged; a runaway cross join and an endless recursive query stop at a 0.5-second limit; 11 malformed queries fail without an exception. Deliberately broken judges fail these tests: set comparison fails the DISTINCT traps, rounding to 0 places fails the integer-division traps, and checking only copy 1 fails all 22 trap checks.
- [x] **2.6 Measure checker speed.** Count completions checked per second on the laptop with parallel workers. The reward runs the checker inside every training step, so a slow checker slows training directly. Done 2026-12-01 (`results/checker_speed.md`): about 2,800 completions per second with 8 worker processes. The comparison adds little: a full judgement on 5 copies with the gold cached takes about 2 ms in 1 process.

**Done when:** every adversarial test passes, and the pipeline yields at least 500 clean training prompts after filtering. This is gate G1. Passed 2026-12-11: every adversarial test passes, and 9,600 answerable questions survive filtering, far above 500 (Phase 3 splits them by topic).

## Phase 3: Splits and the first look at the model

Week 1, days 4–5, then the week of 14 December 2026 for steps 3.3 and 3.4. Cost: about $1.05 of Modal credit so far ($0 cash); steps 3.3 and 3.4 add about $2 to $5 of credit (estimate).

- [x] **3.1 Split by topic, never by schema or question.** Assign whole topics to splits, so no topic appears in two: train, dev (for choosing signals and settings), calibration, test, and held-out families for the shift experiment. Schemas from one topic share its table list, so splitting by schema would let near-relatives of the test schemas into training (changed from "split by schema" on 2026-11-24; see `results/decisions.md`). Size the calibration split generously. LTT needs several hundred *answered* calibration questions; at an assumed coverage of about 60%, that means at least about 1,000 calibration questions (a sizing estimate to recheck once coverage is measured). Aim for 2,000 to 3,000 calibration and test questions each, so the confidence intervals stay tight; generation is free. Done 2026-12-11: `data/make_splits.py` (`uv run python -m data.make_splits`) holds out the whole energy and natural resources family, the family `families.yaml` marks as farthest from every external test set, so it serves both as the shift experiment's held-out family and as a test of an area the model never trained on. Each of the other 5 families gives, by a seeded shuffle of its topics, 4 topics to train, 2 to dev, 2 to calibration, and 2 to test, so every split holds the same mix of families. Train has 20 topics and 4,480 questions (3,200 answerable), far more than the about 2,400 a run draws; dev, calibration, and test have 10 topics and 2,240 questions each (1,600 answerable), inside the 2,000 to 3,000 target; the held-out family has 10 topics and 2,240 questions. The script writes `data/splits/splits.json`, a small manifest in git with the held-out family, the seed, each split's topics, and its question counts by kind; `load_split(name)` returns a split's records from `questions.jsonl`, and `tests/test_splits.py` tests both. Train questions are judged on copies 1 to 5 for the reward; calibration, test, and held-out questions are graded on each record's `eval_copies`, up to 20. The held-out family is a command-line option (`--held-out`). Rotating it through all 6 families was rejected for now: each rotation needs its own trained models, about $118 more for the whole matrix. The cheaper check, about 5 extra c = 1 runs with another family held out, is decision D9, settled at step 5.4.
- [x] **3.2 Run the brief's optional spike.** Push 50 schema/question pairs through the generator and checker end to end, run a model zero-shot (with no training), and record what broke. Run it twice, once with thinking on and once off, and record output length and how often answers hit the length cap. Thinking on is where Qwen3.5-2B's loop risk lives, and it is also what decision D2's default implies, so this gives D2 evidence before step 4.1 settles it. Also record how often the output parses as the required JSON object; if the parse rate is low, revise the prompt wording in `data/generator/prompt.py` once, judged on dev-split questions only, then freeze it for every later phase. Every training run and every evaluation of a trained model uses that one frozen prompt, so prompt wording never varies alongside the training method being compared. Two ways to run the model: Built 2026-12-11, not yet run: `eval/generate.py` runs a model with vLLM on a split and saves one row per answer (with its log-probability), `infra/modal_app.py` runs it on a Modal GPU (an L4 by default, about $0.96 an hour at Modal's list price) and copies the rows back, and `eval/grade.py` grades them on the laptop with the judge. A fake 50-answer run through generator rows and grader came out as planted. The test drive and the "before" score cover all 4 Qwen3.5 sizes (0.8B, 2B, 4B, 9B; added 2026-12-11). Ran 2026-12-12 on all 4 sizes, about $0.72 of credit: with thinking off, accuracy on answerable questions went 47%, 56%, 94%, 94% and correct declines 7%, 7%, 71%, 100% from 0.8B to 9B; with thinking on at a 1,024-token cap, the 0.8B and 2B never finished reasoning, so no answers. The format parses at 90% or more with thinking off, so the prompt stays as it is. A rerun of the 2B with thinking on at a 4,096-token cap still ran out of room on 78% of questions and scored 22% against 56% with thinking off, which points decision D2 to thinking off for the 2B. Details in `results/zero_shot_test_drive.md`. The "before" score (3.3) uses the whole dev split (2,240 questions), because 50 is too few for a score.
  - *On the cloud (recommended):* serve base Qwen3.5-2B with vLLM on Modal free credit, about an hour, likely $0 in cash. It exercises the exact stack training will use, so tooling problems surface a week early. It still needs a go-ahead, like every cloud session.
  - *On the laptop:* a GGUF build through llama.cpp Vulkan. Whether llama.cpp supports Qwen3.5-2B's hybrid architecture is UNVERIFIED; if it does not, use SmolLM3-3B's GGUF instead.
- [x] **3.3 Record the "before" score in 2 passes, thinking off.** First rerun all 4 sizes on at least 200 dev questions balanced across the 7 SQL shapes and the 3 decline kinds (about $1 to $3 of credit, estimate), to confirm the ceiling the test drive suggested: 50 questions cannot rank the 4B against the 9B or show that the current data is used up. This subset stays fixed, because the frontier models and gate G6 reuse it. Then run the 3 sizes I train (0.8B, 2B, 4B) on the full dev split (2,240 questions). Record execution accuracy, how often each model declines on each question kind, how often its output parses, RS(c) at c ∈ {0.5, 1, 4}, and every failure, beside the decline-everything score on the same questions. These numbers are the "before" in every later before-and-after. Changed 2026-12-13 from one pass over the whole dev split. Part 1 ran 2026-12-13 on the fixed 200-question subset (`eval/dev_subset.py`, ids in `data/splits/dev200.json`), about $0.25 of credit: answerable right 41%, 54%, 89%, 97% and should-decline declined 5%, 5%, 67%, 98% for the 0.8B, 2B, 4B, 9B; the untrained 2B scores below declining everything (30) at every c. Details in `results/before_scores.md`. Part 2 ran the same day on all 2,240 dev questions, about $0.33 of credit: answerable right 37%, 55%, 91% and should-decline declined 5%, 2%, 65% for the 0.8B, 2B, 4B; reliability at c = 1 of −44, −20, 67 against 29 for declining everything. Rerun on 2026-12-14 on the rebuilt questions for about $0.62 of credit; the 2026-12-14 numbers in `results/before_scores.md` are the baseline.
- [x] **3.4 Get the 2 new outside benchmarks.** Add EHRSQL (the 2024 shared task's test set, questions over hospital records with many to decline) and ABISS (5,855 test records over 22 databases, on Hugging Face) to `data/download_external.py` with pinned fingerprints, as step 0.4 did for BIRD and TrustSQL. Record each one's license, whether it needs credentialed data (TrustSQL's EHRSQL portion did not), its share of questions to decline, and how many gold queries return no rows, which step 2.4's filter drops. Cost: $0. Added 2026-12-13. Done 2026-12-13: `data/download_external.py` now fetches EHRSQL 2024 (1,167 test questions, 20% to decline, CC BY 4.0, on its own copy of the open MIMIC-IV demo) and ABISS (5,855 records over 22 databases, about 91% ambiguous or unanswerable, CC BY-SA 4.0, plus the Spider databases it needs); every gold query runs. EHRSQL 2024 overlaps heavily with TrustSQL's EHRSQL portion, and ABISS's third, Qwen-written file stays out since my models are Qwen too. Details in `results/external_data.md`.

**Done when:** the "before" scores for all 4 sizes sit in `results/`, and every outside benchmark downloads and its gold queries run.

## Phase 4: Training code

Week of 14 December 2026. Cost: $0.

- [x] **4.0 Upgrade the libraries before any training.** Move TRL from 1.17.1 to 1.19.x and PEFT (Hugging Face's library for LoRA adapters) from 0.21.2 to 0.22: TRL issue #7423 reports that merging and unmerging the adapter during training slowly shifts the frozen base weights. vLLM 0.32.0 silently ignores a LoRA adapter on dense Qwen3.5 models (vLLM issue #49354, fixed after 0.32.1rc0), so an evaluation would score the untrained model while naming the trained one. Upgrade vLLM too if the new TRL accepts a fixed version. Either way, one rule holds for the whole project: merge the adapter into the base model before every evaluation. Re-pin in `pyproject.toml` and `uv.lock`, check that the pins still fit together, rerun every test, and record the new pins in `results/decisions.md`. Added 2026-12-13. Half done on 2026-12-14: `pyproject.toml` pins TRL 1.19.0 and PEFT 0.22.0, the lock resolves with vLLM, torch, and transformers unchanged, and both import on the laptop. The merge step remains. Done on 2026-12-14: `train/merge.py` merges an adapter into its base model (PEFT `merge_and_unload`), refuses an adapter built for another base or one whose LoRA matrices are still all zero, and `infra/modal_app.py` now merges before every `--lora` evaluation; the dry-run adapter merged and answered 20 dev questions on Modal.
- [x] **4.1 Write the reward (`train/reward.py`).** Parse the last JSON object in the completion through `checker/answer.py`, which already reads a completion as SQL, a decline, or unparsed; apply the [reward table](#the-reward); and call the checker. Make it async, which TRL supports, so one slow query cannot stall the whole group. If the JSON has both SQL and `"abstain": true`, abstain wins and the SQL is ignored. Settle decision D1 here; D2 is settled (thinking off). Done on 2026-12-14: `train/reward.py` calls `eval/grade.py`'s grader with purpose "train", so training and evaluation score a completion by one piece of code; it also returns 4 logging-only metrics with weight 0. D1 stays +1 for a right decline.
- [x] **4.2 Test the reward on the laptop (`tests/test_reward.py`).** Fake a completion for every row of the reward table, plus the edge cases: malformed JSON, two JSON objects, text before the JSON, SQL that times out, and abstain set alongside SQL. Done on 2026-12-14: 16 tests on real questions and database copies, every row of the reward table at c = 1 and c = 4 plus the edge cases.
- [x] **4.3 Write the training script (`train/grpo_train.py`).** TRL GRPOTrainer with `loss_type="dr_grpo"`, `scale_rewards=False` (a config switch, for the one check run with `True`), `beta=0.0`, `num_generations=8`, learning rate about 1e-6, clip 0.2, `mask_truncated_completions=True`, and LoRA r=16 through `peft_config`. Thinking is off through `enable_thinking=False`, set explicitly in every config. Thinking-off answers averaged about 132 tokens in step 3.2, so start `max_completion_length` at 512 and lower it if almost nothing comes near the cap. Start vLLM colocate at `vllm_gpu_memory_utilization=0.3` and raise it if memory sits idle. Every run reads one YAML file from `train/configs/`: model, c, seed, steps, round, the starting checkpoint, and the training-question file. Done on 2026-12-14, with 3 configs: `smoke_2b_c1.yaml`, `round0_2b_c1.yaml`, and `dryrun_0p8b.yaml`.
- [x] **4.4 Log what reveals failure early.** Per step: mean reward, abstention rate on answerable questions, abstention rate on questions to decline, the share of groups where all 8 answers decline, the share of groups where all 8 rewards are equal (no learning signal), completion length, truncation rate, and seconds per step. Abstention on answerable questions is the collapse alarm: flag any run where it passes 50% and keeps climbing for 25 steps (a starting threshold, tuned after the first runs). Done on 2026-12-14: every log line goes to `metrics.jsonl`; the alarm fires when the last 25 values of the declined-answerable share sit above 0.5 and trend upward, and writes `ALARM.txt`.
- [x] **4.5 Checkpoint and prove resume works.** Save the LoRA adapter every 25–50 steps to persistent storage (a Modal volume or a RunPod network volume). Test resume from a checkpoint before the smoke test; community machines can be interrupted mid-run. The same loading path starts each round from the last round's checkpoint (decision D10). Done on 2026-12-14: checkpoints every `save_steps` on the Modal outputs volume; the dry run stopped after step 1 and a second launch resumed from checkpoint 1 to step 2.
- [x] **4.6 Write the cloud runners (`infra/`).** Extend `infra/modal_app.py`, which already runs generation, to training, and add a RunPod runner: build the pinned image, mount data and checkpoints, run a config, copy logs back. The smoke test and the full runs use the same command, so a passing smoke test proves the real path. Done on 2026-12-14 for Modal (`modal_app.py::train`); the RunPod runner waits until step 7.5 needs it.
- [x] **4.7 Dry-run on the laptop.** Run 2 training steps on CPU with a tiny model and vLLM off, to catch config errors before paying for a GPU. Done on 2026-12-14 on a Modal L4 instead of the laptop, since Windows Application Control blocks a library file the trainer needs: Qwen3.5-0.8B, 2 steps of 2 questions x 4 answers, vLLM colocate, about 8 GB of GPU memory and about 8 seconds a step, about $0.25 of credit for the 2 launches and the merge check.

**Done when:** the libraries are upgraded and re-pinned, the reward tests pass, and the dry run completes.

## Phase 5: Smoke test

Week of 21 December 2026. Cost: at most $0.60 (estimate).

- [x] **5.1 Get the go-ahead.** This is the first real GPU training spend. Given in chat on 2026-12-14.
- [x] **5.2 Run 20 steps** on the 2B with thinking off, on Modal free credit or a RunPod Secure A100: group size 8, 8 prompts per step, completions capped at 512 tokens, LoRA r=16, vLLM colocate. Checkpoint and resume once along the way. Expect 5–20 minutes. Done 2026-12-14 on a Modal A100 80 GB: 2 launches of about 8 minutes each, stopped at step 10 and resumed to 20.
- [x] **5.3 Check every item:** Done 2026-12-14: all pass (`results/smoke_test.md`); 11 of 20 merged answers differ from the base's, and peak memory was 28.5 GB on the A100, which includes vLLM's 24 GB reservation, so the 4090 question stays open.
  - vLLM starts and generates for Qwen3.5-2B, in text-only mode if needed. This is the architecture-risk check.
  - Rewards vary within groups. A constant reward means zero learning signal under GRPO.
  - Reward, length, and abstention curves all log, with the all-decline group share.
  - Checkpoint save and resume both work.
  - The merged smoke-test checkpoint's answers on 20 dev questions differ from the base model's, which proves evaluation sees the adapter (step 4.0).
  - Peak GPU memory, which decides whether the $0.34/hr RTX 4090 (24 GB) can run the rounds.
- [x] **5.4 Replace the estimate with a measurement.** Done 2026-12-14: about 20, 25 and 48 seconds a step for the 0.8B, 2B and 4B, so about $3.87 a 300-step 2B run at RunPod's rate and $6.29 at Modal's, against the planned $2.45. D9 waits on the budget decision in 5.5. Record real seconds per step, which replaces the planning assumption of 800–2,000 tokens/sec end to end, and recompute the cost of round 0 and the rounds in `results/spend.md`. Run 5 steps each on the 0.8B and 4B as well, so their cost is measured rather than scaled by size. Settle decision D9 with the measured cost.
- [ ] **5.5 Pass gate G2.** 2026-12-14: the technical half passes, so the 2B stays; the budget half needs a decision, since the 2B's 13 runs come to about $50 at RunPod's rate and $82 at Modal's. Qwen3.5-2B stays the main model only if 5.3 passes cleanly; otherwise switch to SmolLM3-3B the same day and rerun the smoke test (decision D5). Proceed to full runs only if the measured cost of the 2B's round 0 (4 runs) and 3 more rounds (9 runs) fits in about 2/3 of what remains of the core budget and the Modal credit. If the A100 measures over 25 seconds per step, cut completions to 256 tokens or move seed runs to the 4090.

## Phase 6: The difficulty filter, the first 2 runs, and the hacking audit

Week of 21 December 2026. Cost: about $6 (estimate).

- [x] **6.0 Filter round 0 by difficulty.** Sample 8 answers per training question from the untrained 2B, thinking off, at the training temperature, and judge them on copies 1 to 5. Keep the answerable questions it gets right on 1 to 7 of the 8 samples, as DAPO (a GRPO recipe that drops questions with no learning signal) and SQL-Trail do; keep every question to decline. Record how many survive by shape and decline kind in `results/rounds/round_0.md`. A 300-step run draws about 2,400 questions, so if fewer survive, the run repeats some, and the record says how often. Inference only, under $1 of credit (estimate), with a go-ahead. Added 2026-12-13. Built 2026-12-15, not yet run: `train/difficulty_filter.py` grades a samples file from `eval/generate.py` (the train split is 4,480 questions, so 35,840 answers) on copies 1 to 5 and writes `data/rounds/round_0/train.jsonl` and this record; its docstring gives the generation command. 35,840 answers is about 16 times step 3.3's full dev pass, so the estimate is closer to $1–2 of L4 time than under $1. Ran 2026-12-15 for about $1.20 of credit: 3,674 of 4,480 questions kept (2,394 answerable right on 1 to 7 of 8 samples, all 1,280 to decline); 732 never right and 74 always right dropped. 781 questions to decline also start with no signal, since the 2B declined them on 0 of 8 samples (342 of the 426 ambiguous ones); I kept them, for the reasons in `results/rounds/round_0.md`. The 0.8B and 4B filters ran the same day for about $2.53 of credit, written to `data/rounds/round_0/train_0.8b.jsonl` and `train_4b.jsonl`: the 0.8B kept 2,562 (1,282 answerable; 1,916 never right), the 4B kept 2,805 (1,525 answerable; 1,603 always right). Reports in `results/rounds/round_0_0.8b.md` and `round_0_4b.md`.
- [ ] **6.1 Run 2 jobs of 300 steps each** on the 2B, on the round-0 data: the accuracy-only baseline (on the kept answerable questions) and one abstention run at the middle penalty, c = 1. Each costs about $2.45 on a Secure A100 at the central estimate; thinking-off answers are short, so the real cost is likely lower, and step 5.4 replaces the estimate. Built 2026-12-15: `train/configs/round0_2b_acc.yaml` (the baseline, identical to `round0_2b_c1.yaml` except that it cannot decline).
- [ ] **6.2 Audit 100 sampled completions per run by hand,** drawn at steps 100, 200, and 300. Look for:
  - SQL that returns empty or constant results;
  - degenerate queries that pass the oracle anyway (this should be impossible; any found is a checker bug);
  - abstaining on easy answerable questions;
  - answers that hit the length cap;
  - abstain reasons that do not match the question's actual problem.

  Built 2026-12-15: every training run now writes `completions.jsonl`, one line per graded completion (step, question, outcome, reward, text), which comes back with the run; `train/audit_sample.py` draws the 100, stratified so every outcome at a step appears, and writes a review sheet with automatic flags.
- [ ] **6.3 Read the curves.** Reward should rise, abstention on answerable questions should stay low, and abstention on questions to decline should climb. Unsloth's guidance says to expect no reward movement before about 300 steps, so a flat curve at step 150 is not yet a failure. If reward is still flat at step 300, extend the c = 1 run to 500 steps (about $4.08 per run) before round 0's other runs, and make 500 the length of every round (decision D6).
- [ ] **6.4 Pass gate G3.** Pass only if the audit finds no exploit and abstention behaves as described. Any exploit means fixing the checker or data, rerunning both jobs, and holding the rounds.

## Phase 7: Hill-climbing rounds

Weeks of 28 December 2026 to 25 January 2027. Cost: about $30 for the 2B's round 0 and 3 more rounds, about $10 for its seeds, and about $25 for the 0.8B and 4B (estimates at $2.45 per 300-step 2B run, scaled by model size; step 5.4 replaces them), plus about $5 to $15 of credit for generation.

Each round trains, scores on dev, finds where the model fails, adds harder questions aimed at those failures, and trains again. The round is the chart's x-axis.

- [ ] **7.1 Finish round 0: the penalty sweep.** Train the 2B at c = 0.5 and c = 4 on the round-0 data (step 6.1 already ran c = 1), plus one run at c = 4 with `scale_rewards=True` ([the reward](#the-reward)). Log the decline rate per c and the share of groups where all 8 answers decline. Score each on dev through step 7.4. Settle decision D14, the main c.
- [ ] **7.2 Find where each round fails.** On dev, break every failure down by template family, SQL shape, and decline subtype, and by kind: a wrong answer, a missed decline, or a needless decline on an answerable question. Write `results/rounds/round_N.md` with the counts and 5 sampled failures from each of the largest groups. Those groups choose the next round's families.
- [x] **7.3 Build harder template families aimed at the failures.** Candidates: 2 join routes to the same table; 3-step join chains; averages of counts; the top 1 per group; running totals; days between dates; grouping by month; fractions, written to avoid integer division; and "both" and "neither" questions. New decline types: the time of day when only dates are stored, and connecting tables that have no link. Every family stays correct by construction and passes the existing keep rules (gold returns rows on all 5 copies, every condition changes the answer, one-step boundary changes get caught) and step 2.3's planted-mistake checks. NULL-aware questions need the filler to write NULLs first, so they wait (optional, later). New questions go to splits by topic, as step 3.1 assigns them, so dev and test see each new family on topics training never touched. Each round's new training questions pass the step 6.0 difficulty filter, sampled from the checkpoint the round starts from, and the mix keeps answerable questions at 70% or more. Built 2026-12-18 for round 1, aimed at the round-0 failures rather than this candidate list: 6 answerable patterns (top 1 per group, grouping by a parent attribute, EXISTS and NOT EXISTS, WHERE plus HAVING, 3-table chains, "how many" and "which" twins) and 4 decline patterns, each with an answerable twin (2 similar columns, vague cutoffs, action requests, hidden join columns), every question checked against planted mistakes; 3,814 training candidates and a 1,914-question dev probe in `data/rounds/round_1/`. Report: `results/rounds/round_1_questions.md`.
- [ ] **7.4 Generate every evaluation output once.** Merge each checkpoint's adapter into its base model first (step 4.0), and confirm on 20 dev questions that the merged model's answers differ from the base model's. Each round's checkpoints run on dev right away, for step 7.2. After the last round, every round's checkpoints run on test and the outside benchmarks (BIRD dev, TrustSQL test, EHRSQL 2024, ABISS), and the final checkpoints also run on calibration and the held-out energy family. Save one row per question: the raw output, the abstain flag, the SQL, correctness, and the sequence log-probability (the model's own probability for its output, which vLLM can return). On dev and calibration, optionally draw 5 samples per question for the agreement signal. Generation happens once; every later phase reads these files instead of re-running the model. The chart's y-axis comes only from sets that stay fixed across rounds, the test split with every round's families and the outside benchmarks; dev grows each round and only steers the next one.
- [ ] **7.5 Run rounds 1 to 3.** Each round trains the 2B at c ∈ {0.5, 1, 4} on the new families mixed with earlier rounds' questions, for the length step 6.3 settled. Settle decision D10 in round 1: start each round from the last round's checkpoint, or from the base model. Stop early after a round whose dev RS(c) gain at the main c is inside the noise (its paired bootstrap interval spans 0); another round is then unlikely to pay. Use the cheap hardware: a RunPod Community A100 ($1.19/hr), or the 4090 ($0.34/hr) if step 5.3 showed the model fits in 24 GB; checkpoint every 25–50 steps, since community machines can be reclaimed. Modal's workspace cap stops every job at $30 of usage a month, so a round that would cross it moves to RunPod or waits; raising the cap needs a go-ahead.
- [ ] **7.6 Pass gate G6 after round 1.** First score the 3 frontier models (decision D11) on the fixed dev subset from step 3.3, prompted normally and told to check the question for flaws; step 10.5's choice of wording happens here, on the same subset. The batch costs about $1 to $4 per model (estimate) and needs a go-ahead. Then compare at c ∈ {0.5, 1, 4} as [the gate](#gates) says.
- [ ] **7.7 Post the preprint.** As soon as G6 passes, run the G5 search (step 14.1's method), then post a short arXiv preprint (a public paper posted before peer review): round 0 and round 1 against the baselines, with the method in full. The group behind "Know When to Abstain" ([arXiv:2611.31190](https://arxiv.org/abs/2611.31190)) and FINCH 2.0 ([arXiv:2612.14463](https://arxiv.org/abs/2612.14463)) has 2 ICLR 2027 submissions, and training a model is their natural next step; a preprint dates my claim. Posting needs an explicit go-ahead.
- [ ] **7.8 Run the seeds.** Decline behaviour can differ a lot between reward-training runs that differ only in seed ("Failure Disclosure Is Unstable Under RL", an ICLR 2027 submission), so the 2B at the main c gets 3 seeds. Default: 2 extra seeds at round 0 and at the final round, the final-round seeds starting from the same checkpoint as the first, about 4 extra runs. If budget allows, each seed runs through every round as its own chain. The 0.8B and 4B get 1 seed unless budget allows more.
- [ ] **7.9 Train the 0.8B and 4B.** Each trains at the main c in every round, on the same round families as the 2B, 1 seed each; their other c values run on the final round only if budget allows. Decision D13 settles whether each size gets its own difficulty filter. Watch the 0.8B first: it declined 7% of the questions it should have declined in step 3.2, and reward training cannot reinforce a choice the model never makes ([arXiv:2612.00442](https://arxiv.org/abs/2612.00442)). If fewer than 1 group in 20 holds a decline after 50 steps (a starting threshold), raise its sampling temperature once; if that fails too, the 0.8B's flat line is a result, and I report it.
- [ ] **7.10 Degrade in a fixed order if money or time runs short:** drop full seed chains first, then the 0.8B's and 4B's extra c values, then round 3, then the c = 0.5 runs of rounds 2 and 3; move the remaining runs to the 4090 if the model fits. The 2B at the main c through every round, its 3 seeds, and the frontier and decline-everything lines go last, because the chart needs them.

**Done when:** the 2B has run round 0 and up to 3 more rounds at c ∈ {0.5, 1, 4}, with 3 seeds at the main c; the 0.8B and 4B have run their rounds at the main c; gate G6 has passed; and every checkpoint's outputs are saved.

## Phase 8: Calibration

Week of 1 February 2027. Cost: $0, on the laptop.

The certificate is the final check on the trained models, not the headline: it states the error rate each final model guarantees on the questions it answers.

- [ ] **8.1 Choose the confidence signal on the dev split** (decision D3), never on the calibration split; choosing on calibration data would void the guarantee. Candidates: the SQL's sequence log-probability, both summed and normalized by length, and 5-sample execution agreement if 7.4 collected it. Pick the one with the lowest AURC on dev.
- [ ] **8.2 Implement LTT (`calib/ltt.py`)** ([arXiv:2110.01052](https://arxiv.org/abs/2110.01052)). Walk candidate cutoffs from most conservative to most permissive. At each cutoff, the answered set is every question the policy did not abstain on whose confidence clears the cutoff. Count n answered and k wrong, compute the p-value P(Binomial(n, α) ≤ k), and certify the cutoff if the p-value is at most δ. Stop at the first cutoff that fails; this fixed-sequence walk avoids the full multiple-testing penalty. The certified cutoff is the most permissive one that passed.
- [ ] **8.3 Certify at α ∈ {0.05, 0.1, 0.2} with δ = 0.05,** for each size's final checkpoint at the main c and the 2B's final checkpoint at each c. Compute the CRC bound on "answered and wrong" alongside it as the secondary result.
- [ ] **8.4 Pass gate G4: prove the guarantee holds where it should.** Pool the calibration and test schemas and re-split them 1,000 times, the CRC paper's own protocol. In each split, certify on calibration and measure realized selective risk on test. Realized risk should sit at or below α in about 1−δ of the splits, allowing for test-set noise. If it does not, the code has a bug; fix it before Phase 9.
- [ ] **8.5 Handle thin coverage.** If too few questions get answered for LTT to certify anything at α = 0.05, generate a larger calibration split; synthetic data costs nothing.
- [ ] **8.6 Unit-test LTT (`tests/test_ltt.py`)** on simulated data with a known true error rate, checking that it certifies at the right rate.

## Phase 9: Shift experiment

Week of 1 February 2027. Cost: $0.

The guarantee assumes new questions look like the calibration questions. This phase measures how badly it breaks when they do not. No published study does this for text-to-SQL, so a guarantee that breaks badly is still a result.

- [ ] **9.1 Fill the overshoot matrix.** For every ordered pair of schema families (A, B): calibrate on A, test on B, and record realized selective risk, coverage, and overshoot (realized risk minus α). Add BIRD dev, TrustSQL's 4 source datasets, EHRSQL 2024, and ABISS as extra test sets.
- [ ] **9.2 Run the i.i.d. control.** Calibrate and test on disjoint halves of the same family. This separates ordinary sampling noise from true shift.
- [ ] **9.3 Plot it** as a heatmap of overshoot with bootstrap intervals, one per α.

## Phase 10: Baselines

Weeks of 1 and 8 February 2027, alongside Phases 8 and 9. Cost: about $30 to $60 of API calls for 3 frontier models (estimate), each batch with a go-ahead.

Every baseline is scored with the same judge and the same RS(c) as the trained models. The bar the paper must clear is 2 baselines at once, the frontier models and decline-everything, at several c.

- [ ] **10.1 Untrained models, prompted.** The untrained 0.8B, 2B, 4B, and 9B with the frozen prompt and its abstain option, and the same models with the abstain option removed (the answer-everything baseline). The published anchor: frontier models prompted this way abstain less than 1% of the time, with error rates above 10%.
- [ ] **10.2 Self-consistency thresholding.** Sample k answers from the base model and answer only if their executed results agree; sweep the agreement threshold to trace a curve. TrustSQL found 5-sample unanimous voting "notably strong", so k = 5 is the starting point.
- [ ] **10.3 Accuracy-only GRPO plus a confidence cutoff.** The accuracy-only runs (on round-0 data from step 6.1, and 1 more run on the final round's data), with a confidence cutoff applied after training, in the style of TAPS ([arXiv:2610.16318](https://arxiv.org/abs/2610.16318)); SQLConsensus ([arXiv:2612.05176](https://arxiv.org/abs/2612.05176)) gives a second confidence score to try. Scored with the same confidence signal, its risk–coverage curve isolates what the abstention reward buys.
- [ ] **10.4 Frontier models** (decision D11): one Claude model (Opus 5.5, or Sonnet 5.5 if cost forces it), one GPT-6 model, and Gemini 3.1 Pro, each prompted normally and told to check the question for flaws. Claude and Gemini return no log-probabilities, so confidence comes from answer agreement over 5 samples and from the model's stated confidence; that gives a coarse curve rather than a full one. Use each provider's batch API (a slower way to send many requests at once, at half price) with reasoning off, and run only the test split and a fixed sample of each outside benchmark, to control cost: about $8 to $20 per model per pass over 2,240 questions (estimate). Each batch gets an explicit go-ahead before it starts and a spend-log line the day it runs.
- [ ] **10.5 Give the prompted baselines a fair prompt.** Untrained and frontier models depend entirely on their prompt, so a weak one would make them look unfairly bad. For 10.1, 10.2, and 10.4, try 2 or 3 wordings of the instructions (the frozen prompt, plus variants that stress when to abstain) and keep each baseline's best, chosen on the fixed dev subset from step 3.3 only (for the frontier models, at step 7.6). Report which wording each baseline used.
- [ ] **10.6 Decline everything.** No model runs: every question is declined, so the policy never pays −c, and its RS(c) equals the share of questions to decline at every c. Before the rounds add questions, my dev, calibration, and test splits each hold 640 questions to decline out of 2,240, a score of 28.6 per 100; on TrustSQL it is 50. It is a flat line on the chart, and a strong one: at a penalty of 10, declining everything beat almost every model in the 2024 TrustSQL and Sentinel tests.
- [ ] **10.7 Published models.** The Halo competition's Qwen3-4B model, which learned to answer or decline on EHRSQL by copying labelled answers, scored on EHRSQL; BAR-SQL's model too, if its weights are public. My judge scores both, rather than their own reported numbers.

## Phase 11: Evaluation

Week of 8 February 2027. Cost: $0.

- [ ] **11.1 Compute every metric** for every model on every evaluation set: execution accuracy, coverage, selective risk, the risk–coverage curve, AURC and E-AURC (AURC minus the best possible ranking), RS(c) at the training penalties c ∈ {0.5, 1, 4} and at TrustSQL's c ∈ {0, 10, N} where N is the test-set size, tokens per query, and realized risk at each certified cutoff. The bar: beat both the frontier models and decline-everything at several c, on my test split and on the outside benchmarks. The headline chart's numbers come from here: RS(c) for each size at each round, with the frontier and decline-everything lines.
- [ ] **11.2 Handle BIRD dev's quirks.** BIRD labels no unanswerable questions, so it measures coverage and selective risk on answerable questions only. It ships one database per schema, so its accuracy is single-instance, a weaker oracle than the synthetic sets use; say so beside every BIRD number. Decide whether to feed BIRD's per-question evidence hints, matching the setting of the published small-model numbers it gets compared to (decision D4). A VLDB audit found pervasive gold-label errors in BIRD Mini-Dev, so some "wrong" answers may be gold errors; spot-check the disagreements. BIRD's cleaned dev split of 2025-11-06 rewrites 451 of the 1,534 gold queries, so report both versions (decision D8). TrustSQL has 2 quirks of its own: EHRSQL queries need `current_time` and `'now'` replaced with `'2100-12-31 23:59:00'` before running, in gold and predicted SQL alike, or 85 gold queries return no rows; and external evaluation needs TrustSQL's 60-second query limit, not the training reward's 2–5 seconds, since 8 to 11 gold queries take over 10 seconds on the laptop, depending on its load. EHRSQL 2024 and ABISS get the same gold-empty filter and whatever quirks step 3.4 recorded.
- [ ] **11.3 Measure local latency.** Merge the best LoRA adapter into its base model, convert it to GGUF, quantize it to 4 bits, and time it with llama.cpp Vulkan on the laptop: tokens per second and seconds per query. If llama.cpp cannot convert Qwen3.5-2B (UNVERIFIED), report SmolLM3-3B's latency instead and say so.
- [ ] **11.4 Check that the results survive a reworded prompt.** Run the best trained model and the accuracy-only baseline on the test set with 2 reworded prompts (the same instructions and answer format in different words, written before seeing any test result). Report coverage, selective risk, and realized risk at the certified cutoff for each wording. If they move a lot, say so: the result then depends on the exact wording. Inference only, a few dollars.
- [ ] **11.5 Grade on 1 copy against 5 and 20 copies, side by side.** One database copy lets a wrong query pass by coincidence, and "Certified Against Which Oracle" ([arXiv:2609.25938](https://arxiv.org/abs/2609.25938)) shows that a certified error rate depends on the grader behind it. Report execution accuracy, RS(c), and realized risk under each grader for the final models, so a reader sees how much the 20-copy judge changes the numbers. Added 2026-12-13.

## Phase 12: Ablations

Weeks of 8 and 15 February 2027. Cost: about $10 to $15 of training (estimate), plus under $2 of API calls. Added 2026-12-13.

Each ablation removes one piece of the method and measures what it was worth, on the same fixed sets as the chart.

- [ ] **12.1 Rounds against no rounds.** Train the 2B at the main c on round-0 data alone, for the same total steps the rounds used (1 run at the final round's length if decision D10 chose to start each round from the base model). If it matches the final round's RS(c), the gain came from more training rather than the harder families.
- [ ] **12.2 Template-built against LLM-written questions, inside the same loop.** In round 1, replace the template families with questions DeepSeek writes aimed at the same failures, keep only those whose SQL passes the same keep rules on every copy, hand-check 20 as Phase 1 did, and train one 2B run at the main c. DeepSeek's terms allow training on its outputs; OpenAI's, Anthropic's, and Google's forbid it. A non-Qwen writer also avoids the self-distillation step 1.2 warns about. The LLM writes data that execution checks; it never judges.
- [ ] **12.3 The penalty sweep.** Compare the 2B's final checkpoints trained at c = 0.5, 1, and 4, each scored at every evaluation c, with their decline rates and all-decline group shares. RLEC (an ICLR 2027 submission) argues that a fixed penalty is the wrong knob and trains models to meet a confidence target given in the prompt instead; the write-up must say why I sweep c, and this comparison is the evidence.
- [ ] **12.4 scale_rewards on and off.** Compare the c = 4 runs with and without `scale_rewards=True` (step 7.1). If dividing by the group's spread cancels c, as "Abstention as an Action" predicts, the scaled run's decline rate moves away from the unscaled c = 4 run's. One run cannot prove that every c acts alike; a second scaled run at c = 0.5 completes the test if budget allows.

**Done when:** each ablation has its numbers on the fixed sets, with the seed spread beside them where seeds exist.

## Phase 13: Statistics

Week of 15 February 2027. Cost: $0.

- [ ] **13.1 Bootstrap confidence intervals** (re-sampling the results many times to see how much each number wobbles) over both test questions and seeds: resample seeds, then questions within each seed. Compare two models with a paired bootstrap on the same questions. The report notes that a canonical citation for the paired item-level bootstrap in NLP still needs fetching; fetch it before writing.
- [ ] **13.2 Report seeds honestly.** The 2B at the main c has 3 seeds: report each, their mean, and their range, and give decline rates across seeds their own figure, since decline behaviour is the part known to wobble. The rliable playbook recommends the interquartile mean over seeds ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)); with 3 seeds it trims little, so the plain mean and range come first. Every setting with 1 seed says so beside its numbers.
- [ ] **13.3 Plot the re-split distribution from 8.4:** realized risk across the 1,000 splits, with α marked.

## Phase 14: Write-up and release

Weeks of 22 February to late March 2027. Cost: $0.

- [ ] **14.1 Pass gate G5: re-run the novelty search.** Search arXiv, OpenReview, GitHub, and Hugging Face for anything since 2026-12-13 that trains a small model in failure-targeted rounds on an RS(c)-style reward, or reports RS(c) for frontier models. Check the watch list by name: the "Know When to Abstain" group (2611.31190 and FINCH 2.0), RLEC, and the Halo competition's entries. Run it before the preprint (step 7.7) and again before each submission.
- [ ] **14.2 Make the figures.** The headline chart first: RS(c) across rounds for the 0.8B, 2B, and 4B, with flat lines for the 3 frontier models and decline-everything, one panel per c. Then the risk–coverage plot with every model on the synthetic test set; the RS(c) table; certified versus realized risk; the shift overshoot heatmap; the seed spread; training curves.
- [ ] **14.3 Write it.** Open on the trust problem: a tool that answers confidently and wrongly. Claim the combination and the measurements, not a new method; every piece exists alone, and a reviewer will likely call it BAR-SQL's templates plus COAL-SQL's failure loop. Cite BAR-SQL, COAL-SQL, SwS, Reinforced Hesitation, RLSR, and the rest of the list in `reports/Hill climbing reliability novelty.md`, and state what each lacks. Say why I sweep c rather than train to RLEC's confidence target (step 12.3). State the correctness oracle and the guarantee's assumptions plainly: new questions must resemble the calibration questions, the guarantee holds on average over calibration draws, and "correct" means what the checker says. Report negative results, including any size or c where decline-everything wins. Treat escalation, sending abstained questions to a bigger model or a human, as a deployment note, not a system to build.
- [ ] **14.4 Release.** Code on GitHub. The generator and its data under a license (decision D7); any Spider- or BIRD-derived content must carry CC BY-SA's share-alike terms. The LoRA adapters on the Hugging Face Hub, with a model card per size listing the certified α and δ, the oracle, and where the guarantee broke under shift.
- [ ] **14.5 Close the spend log** with the final total against the $30–50 core and the estimated adds.
- [ ] **14.6 Submit.** COLM 2027 first (the Conference on Language Modeling; deadline about late March 2027, unconfirmed until its call for papers), then ACL 2027 workshops (25 April 2027) or EMNLP 2027 through ACL Rolling Review (about late May), with TMLR (a journal that takes submissions at any time) as the fallback. Gate G5 re-runs before each.

---

## Open decisions

Each has a default, so no step blocks on it. Record the final choice in `results/decisions.md`.

| ID | Decision | Default, or the choice if settled | Decided at |
|---|---|---|---|
| D1 | Reward for abstaining on an unanswerable question | +1, so the training reward equals RS(c) question by question; the alternative is the brief's literal 0 | Step 4.1 |
| D2 | Reasoning before the JSON, or JSON only | **Settled 2026-12-13: JSON only, thinking off, for every trained model.** At a 4,096-token cap the 2B's thinking still ran out of room on 78% of questions and scored 22% against 56% with thinking off, at about 29 times the tokens | Step 3.2 (settled) |
| D3 | Confidence signal: summed or length-normalized log-probability, or sample agreement | Lowest AURC on dev | Step 8.1 |
| D4 | Feed BIRD's evidence hints | Match the published small-model numbers' setting | Step 11.2 |
| D5 | Qwen3.5-2B or SmolLM3-3B as the main model | Qwen3.5-2B, if the smoke test passes cleanly; SmolLM3-3B is the fallback | Step 5.5 |
| D6 | Run length: 300 or 500 steps | 300 per run in every round; 500 if reward is flat at step 300 | Step 6.3 |
| D7 | License for the synthetic data | A permissive license, unless Spider/BIRD content forces CC BY-SA | Step 14.4 |
| D8 | Which BIRD dev version to report: the original or the 2025-11-06 cleaned split | Both: the original for comparison with published scores, the cleaned split as the more accurate number | Step 11.2 |
| D9 | Rotate the held-out family | Hold out energy only; if budget allows after the smoke test, about 5 extra c = 1 runs with other families held out. These now compete with the rounds for budget | Step 5.4 |
| D10 | Start each round from the last round's checkpoint, or retrain from the base model on all data so far | The last checkpoint, which costs 1 run per round; from the base model if round 1 shows the model forgetting earlier families on dev | Step 7.5 (round 1) |
| D11 | Which frontier models | Claude Opus 5.5 (Sonnet 5.5 if cost forces it), one GPT-6 model, and Gemini 3.1 Pro | Step 7.6 |
| D12 | Add a NULL-aware question tier (questions whose answer depends on SQL's empty value) | Not yet; the filler writes no NULLs today, so the tier needs the filler changed and every keep rule rerun | After round 1, if its failure breakdown points there |
| D13 | Difficulty filter per size, or the 2B's filter for every size | Each size samples its own 8 answers per question, since a question the 4B always solves teaches it nothing; about $1 of credit per size (estimate) | Step 7.9 |
| D14 | The main c, which gets 3 seeds and the 0.8B and 4B runs | c = 1, the middle penalty, unless round 0 shows it gives no signal | Step 7.1 |

## Schedule and spend

Weeks start on Mondays. Every dollar figure is an estimate at the central planning figure of $2.45 per 300-step 2B run, scaled by model size, until step 5.4 measures it.

| Week of | Phases | Cloud spend (estimate) | Ends with |
|---|---|---|---|
| November to 12 December 2026 | 0–2; steps 3.1 and 3.2 | about $1.05 of Modal credit, $0 cash (spent) | Gate G1, passed 2026-12-11 |
| 14 December | 3.3, 3.4, 4 | about $2 to $5 of credit | The "before" scores; tested training code |
| 21 December | 5, 6 | about $6.50: smoke test, filter, 2 runs | Gates G2 and G3 |
| 28 December | 7.1 to 7.3 | about $7.50: round 0's other 3 runs | Round 0; round 1's families |
| 4 January 2027 | Round 1; 7.6 | about $7.50, plus $3 to $12 of API calls | Gate G6 |
| 11 January | 7.7; round 2 | about $7.50 | The preprint |
| 18 January | Round 3; 7.8 | about $17: round 3 and 4 seed runs | The 2B's rounds |
| 25 January | 7.9; 7.4 | about $25, plus $5 to $15 of generation | Every output saved |
| 1 February | 8, 9, 10 | about $30 to $60 of API calls | Gate G4 |
| 8 February | 11, 12 | about $10 to $15 | The ablations |
| 15 February | 13 | $0 | Intervals and seed spread |
| 22 February to late March | 14 | $0 | Gate G5 and the COLM submission |

The core, the 2B's smoke test, filter, round 0, and 3 more rounds, comes to about $36 (estimate), inside the $30–50 target. The adds come to about $50 to $65 of GPU time (seeds, the 0.8B and 4B, ablations, generation) and about $35 to $75 of API calls (estimates). Modal's $30 monthly credit has paid for every GPU minute so far; December, January, and February give about $90 of it, which would cover most of the GPU time. Thinking-off answers average about 132 tokens, well below the planning assumption, so the GPU estimates are probably high; step 5.4 replaces them with measurements. Slack in late February absorbs re-runs.

## Risks

| Risk | Early signal | Response |
|---|---|---|
| Qwen3.5-2B tooling friction | Errors in the smoke test | Switch to SmolLM3-3B the same day |
| Library bugs score the wrong model: vLLM 0.32.0 ignores LoRA on Qwen3.5; TRL's merge drifts the base weights | A trained checkpoint answers exactly like the base model | Step 4.0's upgrades; merge before every evaluation; the 20-question check in steps 5.3 and 7.4 |
| The 0.8B almost never declines, so GRPO has no declines to reinforce | 7% declines in step 3.2; groups with no decline in round 0 | Raise its sampling temperature once (step 7.9); otherwise report it as a finding, while the 2B and 4B carry the chart |
| Decline-everything beats the trained models at high c | Dev RS(4) after round 0 below 28.6 per 100 | Aim the next round at wrong answers (step 7.2); if it still wins, report it plainly; that bar is the one the paper must clear |
| Abstention collapse at high c | Abstention on answerable questions climbing past 50%; a rising share of all-decline groups | Lower c; confirm answerable share is 70% or more |
| Reward hacking through empty or degenerate SQL | The Phase 6 audit | Fix the checker or data; rerun before the rounds |
| Decline behaviour differs across seeds | The spread of decline rates across the 2B's 3 seeds | Report the spread (step 13.2); add seeds before adding rounds if it is wide |
| The model learns my templates rather than the skill | Dev gains that do not show on TrustSQL, EHRSQL, or ABISS | The outside benchmarks carry the chart; the LLM-written ablation (step 12.2); name the gap in the write-up |
| Rounds stop paying | A round's dev gain inside the noise | Stop early (step 7.5); report rounds against no rounds (step 12.1) either way |
| Throughput below the estimate | Smoke-test seconds per step | 256-token cap; the 4090; the degrade order in step 7.10 |
| Modal's $30 monthly cap stops a run mid-round | The spend log nearing $30 in a month | Move the run to RunPod, or raise the cap with a go-ahead |
| Reward flat at 300 steps | A flat curve in Phase 6 | Extend runs to 500 steps |
| Frontier API costs overrun | The first batch's bill at step 7.6 | Smaller fixed samples of the outside benchmarks; drop to 2 frontier models |
| Too few answered calibration questions | LTT certifies nothing at α = 0.05 | Generate a larger calibration split |
| The held-out result rests on 1 family | Only energy is held out of training (step 3.1) | Rotation runs (D9), or name the limit in the write-up |
| A competing group publishes first: the "Know When to Abstain" group, or RLEC's | The gate G5 search | Post the preprint as soon as G6 passes; reframe around the size ladder, the penalty sweep, and the certificate |

## Repo structure

```
abstain-sql/
  README.md
  plan.md                    # this file
  pyproject.toml             # pinned versions
  uv.lock                    # exact versions of every package, for laptop and GPU alike
  reports/                   # research reports: novelty checks and model choices
  research/
    REPORT.md                # findings, novelty table, cost model
    SPEC.md                  # every experimental choice and why
    qa_log.md                # every question asked about the project, with its answer
    notes/                   # raw research notes behind the report
  research_notes/            # raw notes behind each report in reports/
  data/
    generator/               # schemas, table filling, question templates, declines, the frozen prompt
    instances/               # 5 SQLite copies per schema and questions.jsonl (gitignored, regenerable)
    extra_copies/            # extra filled copies for grading on up to 20 (gitignored, regenerable)
    external/                # BIRD dev, TrustSQL; EHRSQL 2024 and ABISS from step 3.4 (gitignored, regenerable)
    download_external.py     # fetches external/ and checks pinned fingerprints
    check_external.py        # counts and runs everything in external/
    make_splits.py           # assigns whole topics to splits; holds out one family
    splits/                  # splits.json: topics and question counts for train / dev / calibration / test / held_out
  checker/
    execute.py               # read-only sandboxed execution, timeouts
    testsuite.py             # multi-instance agreement = correctness oracle
    answer.py                # reads a completion as SQL, a decline, or unparsed
    selfcheck.py             # checks the judge against the whole build
    bench.py                 # measures checker speed
  train/
    reward.py                # parse the JSON, apply the reward table, async
    grpo_train.py            # TRL GRPOTrainer + vLLM colocate + LoRA
    inspect_models.py        # records each model's chat template and thinking switch
    configs/                 # one YAML per run: model, c, seed, steps, round, starting checkpoint
  infra/
    modal_app.py             # runs GPU jobs on Modal and copies outputs back
  calib/
    signals.py               # sequence log-probability, sample agreement
    ltt.py                   # binomial tests, fixed-sequence walk, CRC bound
  eval/
    generate.py              # one pass of outputs per checkpoint per eval set, with vLLM
    grade.py                 # grades saved outputs on the laptop with the judge
    metrics.py               # EX, coverage, selective risk, AURC, RS(c)
    baselines.py             # prompted models, self-consistency, decline-everything, frontier APIs
    bootstrap.py             # question, seed, and calibration-split resampling
    local_gguf.py            # llama.cpp Vulkan latency harness
  experiments/
    copies/                  # the experiment that set 5 copies for the reward and up to 20 for grading
  tests/                     # checker, generator, splits, generation, grading, reward, and LTT tests
  runs/                      # checkpoints and logs (gitignored)
  results/                   # figures, tables, spend.md, decisions.md; rounds/ holds each round's failure breakdown
```

The chart is the whole project. Every gate above exists so that when the chart shows a small model saying "I don't know," the chart can be trusted.
