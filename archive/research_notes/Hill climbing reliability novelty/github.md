# GitHub novelty sweep: public code near abstain-sql

Swept 13 December 2026, in about 10 minutes. I used `gh search repos`, `gh search code`, `gh api` (READMEs and one reward file only; nothing cloned or run) and web search. Star counts and last-push dates come from the GitHub API on the same day. I skipped amandipd/abstain-sql itself.

The plan I checked against has 7 parts:

1. GRPO training (an RL method that samples a group of answers per question and pushes the model toward the better-scored ones) of Qwen3.5 0.8B to 4B for text-to-SQL.
2. An answer-or-abstain output, so the model may decline.
3. A reward equal to TrustSQL's RS(c): +1 for a correct answer or a correct decline, -c for a wrong answer.
4. Correctness checked by running the SQL on several differently-filled copies of the database (the test-suite idea: a wrong query rarely matches on every copy by luck).
5. Synthetic, template-generated training questions, including unanswerable, ambiguous and out-of-scope ones.
6. Iterative hill-climbing on failures, compared against GPT and Claude.
7. A Learn-then-Test certificate at the end (a statistical test that picks an operating threshold and guarantees, with stated confidence, that the error rate on answered questions stays below a target).

## Verdict

No public repo does what I plan. The closest repos each cover 2 or 3 of the 7 parts, never the combination.

- **The nearest single repo is ChinaStark/ABSTRAIN-SQL.** It does GRPO with an ABSTAIN answer on Qwen3-4B. Its abstention target is different: a question counts as "beyond the model" when all 8 sampled answers are wrong, not when the question is unanswerable. A wrong SQL scores 0, so it has no -c penalty. It has no RS(c), no multi-copy check, no synthetic unanswerable data and no certificate.
- **The nearest published system is BAR-SQL.** It does SFT plus GRPO on Qwen3-1.7B, with synthetic refusal and clarification data, and compares against GPT-5 and Claude 4.5. Its refusals are judged by GPT-4o rather than by a penalty reward. It runs on a single database, on a private enterprise schema, and has no certificate.
- **The multi-copy reward exists in two repos without abstention:** RishiiGamer2201/counterfactual-sql-rewards (with a paper) and devChaudhari7/rl-sql (now returns 404).
- **Learn-then-Test for text-to-SQL exists in 3 repos, all applied after the fact to untrained models:** taabishahmad/text2sql-confidence, yahiko-l/text-to-sql-oracle-certificates and rafi-002/SQL-abstention. None trains the model to abstain.
- **Generators of unanswerable and ambiguous questions exist:** SQUAB and PRACTIQ. Neither is wired to RL training.
- **TrustSQL and EHRSQL code** is evaluation and pipeline baselines only. I found no public repo that trains on RS(c) as the reward.

What stays new: RS(c) itself as the GRPO reward, plus the multi-copy correctness check, plus generated unanswerable/ambiguous/out-of-scope data, plus a Learn-then-Test certificate on the trained small model. The differentiation is the combination and the RS(c) reward, not any single piece.

## Closest overlaps

Each table cell repeats the plain meaning; "overlap" counts the 7 plan parts above.

| Repo | Stars, last push | What it does | Overlap with my plan |
|---|---|---|---|
| [ChinaStark/ABSTRAIN-SQL](https://github.com/ChinaStark/ABSTRAIN-SQL) | 0 stars, 2026-09-17 | GRPO on verl with an ABSTAIN answer, Qwen3-4B, BIRD databases | 2 of 7 (GRPO, abstain); reward and abstain target differ |
| [TianSongS/BAR-SQL](https://github.com/TianSongS/BAR-SQL) | 0 stars, 2026-02-09 | SFT then GRPO, Qwen3-1.7B, synthetic refusal data, vs GPT-5/Claude | 4 of 7 (GRPO, abstain, synthetic data, frontier comparison) |
| [RishiiGamer2201/counterfactual-sql-rewards](https://github.com/RishiiGamer2201/counterfactual-sql-rewards) | 0 stars, 2026-11-26 | GRPO reward that also runs SQL on hidden database copies | 2 of 7 (GRPO, multi-copy check); no abstain |
| [taabishahmad/text2sql-confidence](https://github.com/taabishahmad/text2sql-confidence) | 0 stars, 2026-11-20 | Compares 4 ways to certify an abstain threshold, Learn-then-Test included | 1 of 7 (certificate); no training |
| [Sathviktr/LMA_ClarifySQL](https://github.com/Sathviktr/LMA_ClarifySQL) | 0 stars, 2026-11-15 | Qwen3-4B fine-tuned (supervised, not RL) to inspect, clarify, run or abstain | 1 of 7 (abstain); uses TrustSQL data |

## Repo notes, by theme

### 1. RL (GRPO) for text-to-SQL with an abstain option

- **[ChinaStark/ABSTRAIN-SQL](https://github.com/ChinaStark/ABSTRAIN-SQL)** (0 stars, created 2026-09-13, last push 2026-09-17; no paper linked; README title "REIN-SQL v3: Boundary-Aware Text-to-SQL GRPO"). The model writes a draft SQL, a reflection, then a final SQL or ABSTAIN. After 8 rollouts, a prompt is "WITHIN" if any final SQL matches gold and "BEYOND" if none does. The reward ladder in `boundary.py`: 1.2 correct final and draft, 1.0 correct final, 0.6 abstain on BEYOND, 0.3 to 0.4 wrong SQL, 0.3 abstain on WITHIN. Wrong SQL scores 0.3, higher than nothing, so there is no penalty below zero. It has an abstention warm-up of 30 steps and a cap of 2 rewarded abstentions per group. It uses Qwen3-4B-Instruct-2507 and BIRD train/dev databases, and executes on one database. **Overlap:** high on method (GRPO, verl, abstain token, same model size). **Difference:** it learns to abstain on questions *it* cannot solve, not on questions that *have no answer*; no RS(c), no unanswerable data, no multi-copy check, no certificate, no frontier comparison. It reads as an in-progress personal research repo.
- **[TianSongS/BAR-SQL](https://github.com/TianSongS/BAR-SQL)** (0 stars, last push 2026-02-09; paper "Boundary-Aware NL2SQL: Integrating Reliability through Hybrid Reward and Data Synthesis", [arXiv 2601.10318](https://arxiv.org/abs/2601.10318)). Qwen3-1.7B, cold-start SFT, then GRPO with a weighted reward: execution accuracy or semantic similarity, format, SQL syntax, length. It covers 8 task types, 4 of which are natural-language replies: clarify ambiguity, ask for a missing constraint, reject an undefined dimension, reject an undefined metric. It ships seed-mutation data synthesis scripts and a 1,262-item benchmark, Ent-SQL-Bench. It compares against GPT-5, Claude 4.5 Sonnet and Gemini, reporting 91.48% average accuracy against 60-80% for the frontier models on SQL tasks and 0-20% on refusal tasks. **Overlap:** the closest published system. **Difference:** refusal correctness is judged by GPT-4o voting, not a -c penalty; there is no RS(c); synthesis is LLM-driven on a private enterprise schema, not template-generated with proved labels; one database; no certificate. Training used 48+8 A800 GPUs.
- **[clavinci94/rl-text2sql](https://github.com/clavinci94/rl-text2sql)** (0 stars, last push 2026-12-04; no paper). GRPO with a 0/1 execution reward on Qwen2.5-Coder 0.5B and 1.5B, Spider. A separate `reliable.py` abstains *after* training, below a self-consistency confidence threshold (agreement among sampled answers). **Overlap:** small model, GRPO, post-hoc abstention. **Difference:** abstention is not trained.
- **[JaneEyre0530/TrustSQL](https://github.com/JaneEyre0530/TrustSQL)** (10 stars, last push 2026-03-19). Despite the name, this is multi-turn GRPO/GSPO on the Slime framework with a schema-linking reward. I found no abstention in the README. It is likely the code for TRUST-SQL ([arXiv 2603.16448](https://arxiv.org/abs/2603.16448)), which is about unknown schemas, not the TrustSQL benchmark.
- **Plain execution-reward GRPO repos (no abstention):** [yai333/Text-to-SQL-GRPO-Fine-tuning-Pipeline](https://github.com/yai333/Text-to-SQL-GRPO-Fine-tuning-Pipeline) (54 stars, 2025-04-16), [I-You-Dream/NL2SQL_GRPO](https://github.com/I-You-Dream/NL2SQL_GRPO) (41 stars, 2026-10-25), [DataArcTech/SQL-R1](https://github.com/DataArcTech/SQL-R1) (153 stars, 2025-11-20, NeurIPS 2025), [thanhdath/finer-sql](https://github.com/thanhdath/finer-sql) (16 stars, 2026-11-16, ICDE 2026), [uiuc-kang-lab/ReViSQL](https://github.com/uiuc-kang-lab/ReViSQL) (40 stars, 2026-07-18), [shanghongsim/text2sql-verl](https://github.com/shanghongsim/text2sql-verl) (0 stars, 2026-11-09), [RishDevs/verifiergym](https://github.com/RishDevs/verifiergym) (0 stars, 2026-10-30), plus about 10 personal repos with 0-1 stars. None has abstention. SkyRL ([skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL), 2,618 stars) has a SQL recipe, SkyRL-SQL, without refusal.
- **General-domain RL abstention (not SQL):** [facebookresearch/TruthRL](https://github.com/facebookresearch/TruthRL) (22 stars, 2026-10-10) uses a three-way reward, +1 correct, 0 abstain, -1 wrong, for knowledge QA. [Blackzxy/AbstentionTemporalQA](https://github.com/Blackzxy/AbstentionTemporalQA) (9 stars, ICLR 2026) does RL abstention for temporal QA. [Ruvaifa/crestrl-paper](https://github.com/Ruvaifa/crestrl-paper) (0 stars) adds a signed abstention reward to GRPO for QA hallucination. These are the method precedent for a penalty-based abstain reward; none touches SQL.

### 2. Rewards that execute SQL on several database copies

- **[RishiiGamer2201/counterfactual-sql-rewards](https://github.com/RishiiGamer2201/counterfactual-sql-rewards)** (0 stars, last push 2026-11-26; paper "Single-Database Rewards Are Hackable", [arXiv 2611.34363](https://arxiv.org/abs/2611.34363)). The reward runs the final query on a few hidden, code-generated copies of the database and pays only if all match (strict) or by the share matched (mean). On their audit, the strict form cut fully-paid buggy queries from 29.5% to 16.8% and paid reward hacks from 54.1% to 1.9%, rejecting 0 of 2,847 correct queries. In GRPO on a 3.35B model, the mean form did not help in-domain (8.4% vs 11.7% verified accuracy) and gained 1.6 points on Spider. They report that one seed reverses both signs. **Overlap:** this is my part 4, already published as an RL reward. **Difference:** no abstention, no RS(c). I should cite it and position my multi-copy check as borrowed infrastructure, not a contribution.
- **devChaudhari7/rl-sql** (now 404 on the GitHub API; web search still indexes it). Per the indexed README: GRPO, reward 1.0 only if the result matches gold on all 3 seeded SQLite copies, across 158 schemas, with a reward-hacking audit. No abstention.
- **[Jwrede/text2sql-testsuite](https://github.com/Jwrede/text2sql-testsuite)** (0 stars, 2026-12-08). Test-suite accuracy for an evaluation harness on a dbt warehouse, not a training reward.
- **[taoyds/test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval)** (322 stars, 2024-06-05). The original distilled test-suite evaluation (Zhong et al., EMNLP 2020). Evaluation only.

### 3. Generators and datasets of unanswerable or ambiguous questions

- **[spapicchio/squab](https://github.com/spapicchio/squab)** (1 star, 2025-10-29; EMNLP 2025, "SQUAB"). Generates ambiguous and unanswerable text-to-SQL test cases from any database, with `ambiguity_generators` and `unanswerable_generators`. It uses LLM verbalization and is single-table. **Overlap:** closest to my generator. **Difference:** it is built for benchmarking, not RL training, and does not programmatically prove out-of-scope unanswerability.
- **[amazon-science/conversational-ambiguous-unanswerable-text2sql](https://github.com/amazon-science/conversational-ambiguous-unanswerable-text2sql)** (5 stars, 2026-04-21; PRACTIQ, NAACL 2025, [arXiv 2410.11076](https://arxiv.org/abs/2410.11076)). Generates 4 ambiguous and 4 unanswerable categories from Spider by parsing the SQL with SQLGlot and modifying databases. Output is 4-turn clarification conversations. No training.
- **[saparina/ambrosia](https://github.com/saparina/ambrosia)** (16 stars, NeurIPS 2024), **[testzer0/AmbiQT](https://github.com/testzer0/AmbiQT)** (10 stars, EMNLP 2023), **[yszh8/TriageSQL](https://github.com/yszh8/TriageSQL)** (32 stars, 2021). Ambiguity and intent-classification datasets with their collection code. No RL.
- **[vegeet/PremiseSQL](https://github.com/vegeet/PremiseSQL)** (3 stars, 2026-10-15; [arXiv 2610.22158](https://arxiv.org/abs/2610.22158)). 1,800 flawed-premise questions paired with originals; prompting-only evaluation.

### 4. TrustSQL and EHRSQL reliability code

- **[glee4810/TrustSQL](https://github.com/glee4810/TrustSQL)** (0 stars, created 2026-05-14; [arXiv 2403.15879](https://arxiv.org/abs/2403.15879)). The official benchmark code: OpenAI prompting baselines, a classify-then-generate pipeline, T5/SQLCoder/Llama model code and RS(c) evaluation. No RL. Data comes as a Google Drive zip.
- **[glee4810/EHRSQL](https://github.com/glee4810/EHRSQL)** (118 stars) and **[glee4810/ehrsql-2024](https://github.com/glee4810/ehrsql-2024)** (48 stars). Benchmark and shared-task code with RS scoring and an abstain-all baseline.
- **Shared-task entries:** [venzino-han/probgate_ehrsql](https://github.com/venzino-han/probgate_ehrsql) (7 stars), [snoop2head/EHRSQL](https://github.com/snoop2head/EHRSQL) (2 stars), [jr-john/ehrsql-2024](https://github.com/jr-john/ehrsql-2024). All use classifiers, thresholds or self-training (the winner, PLUQ, retrains on pseudo-labeled unanswerable questions). The overview paper lists no RL entry.
- **[LOOK4869/TrustSQL](https://github.com/LOOK4869/TrustSQL)** (0 stars, 2026-04-30). "A reliability-oriented LLM-based text-to-SQL system"; no README detail on training.

### 5. Conformal prediction and Learn-then-Test for SQL or code

- **[taabishahmad/text2sql-confidence](https://github.com/taabishahmad/text2sql-confidence)** (0 stars, 2026-11-20; paper "Certified abstention for text-to-SQL"). On Spider with GPT-4o-mini over 300 random splits, it compares heuristic thresholds, conformal risk control (guarantees the *average* error), RCPS and Learn-then-Test (both guarantee the error *with high probability*). Average-risk methods broke their promise in about half of individual deployments; Learn-then-Test broke it in 0.5%. It uses a 24-feature confidence score from sampled queries. **Overlap:** my part 7, on frozen API models. **Difference:** no training.
- **[yahiko-l/text-to-sql-oracle-certificates](https://github.com/yahiko-l/text-to-sql-oracle-certificates)** (0 stars, 2026-10-22; [arXiv 2609.25938](https://arxiv.org/abs/2609.25938)). Shows the certified risk shifts 2.73 to 10.23 points depending on which correctness oracle labels the calibration data. This matters for me: my multi-copy check is a stricter oracle, and I should state which oracle my certificate is against.
- **[rafi-002/SQL-abstention](https://github.com/rafi-002/SQL-abstention)** (0 stars, 2026-11-10). Tests whether a risk-controlled abstention guarantee holds for a ReAct SQL agent on Spider 2.0-Lite under unreliable labels and unseen databases. Leave-database-out folds. No training.
- **[kckevinchen/RTS-SQL](https://github.com/kckevinchen/RTS-SQL)** (0 stars, 2026-01-04; EDBT 2026 RTS++, and RTS at SIGMOD 2025, [arXiv 2501.10858](https://arxiv.org/abs/2501.10858)). Conformal calibration over execution-clustered candidates for abstention. No RL.
- **General Learn-then-Test code:** [aangelopoulos/ltt](https://github.com/aangelopoulos/ltt) (78 stars, 2024-11-17), [aangelopoulos/conformal-risk](https://github.com/aangelopoulos/conformal-risk) (90 stars). About 10 personal repos from 2026 apply Learn-then-Test gates in other domains (fraud, clinical, code-security triage). None trains the model it certifies.
- The paper "Know When to Abstain: Conformal Confidence Estimation for Text-to-SQL" ([arXiv 2611.31190](https://arxiv.org/abs/2611.31190)) uses Learn-then-Test on Spider with a GPT-OSS-120B generator and a Gemma critic. I found no separate code repo for it in this sweep.

### 6. Curated list worth watching

- **[duyvuleo/awesome-reliable-text-to-sql](https://github.com/duyvuleo/awesome-reliable-text-to-sql)** (0 stars, pushed today, 2026-12-13). Annotated list on ambiguity, clarification, unanswerability and abstention. Its "answerability and abstention" section lists BAR-SQL as the only entry that trains abstention with RL rewards; every other entry uses classifiers, probes, prompting or post-hoc calibration. If someone publishes my combination, it will likely show up here first.

## Search terms that returned nothing

Repo search found 0 results for: "text2sql grpo abstain" variants, "text-to-sql refusal", "unanswerable text-to-sql", "text-to-sql unanswerable", "sql reward grpo", "conformal text-to-sql", "text-to-sql conformal", "abstain grpo", "abstention reward", "trustsql grpo", "sql refuse rl", "risk-controlled text-to-sql", "text2sql abstain", "nl2sql abstain", "nl2sql reject", "infeasible sql", "answerability sql". Code search for `"infeasible" text2sql reward grpo` and `"test_suite" grpo sql reward` also returned 0 hits. GitHub search rate limits (30 repo searches and 10 code searches a minute) cut one batch short, so a few terms ran only once.

## What this means for the write-up

- Cite BAR-SQL and ABSTRAIN-SQL as the closest RL-plus-abstain work, and state the 2 differences plainly: their reward does not price a wrong answer below an abstention, and their abstain target is "too hard for me" or LLM-judged refusal rather than a proved-unanswerable label.
- Cite counterfactual-sql-rewards for the multi-copy reward; do not claim it as new.
- Cite text2sql-confidence and the oracle-certificates paper for Learn-then-Test on SQL; my addition is certifying a model *trained* to abstain, against a stated oracle.
- Watch BAR-SQL's repo and the awesome list for updates before submission.
