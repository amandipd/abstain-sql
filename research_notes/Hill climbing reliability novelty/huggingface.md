# Hugging Face novelty sweep: abstaining text-to-SQL (13 December 2026)

I searched the Hugging Face Hub API on 13 December 2026 for models, datasets, Spaces and paper pages that overlap with the project: GRPO training (a reinforcement-learning method that scores a group of sampled answers against each other) of Qwen3.5 0.8B to 4B for text-to-SQL, where the model may answer or decline, rewarded +1 for a right answer or a right decline and −c for a wrong answer, on 13,440 template-generated questions over 480 schemas.

Download counts are the Hub's own figure, which counts the last 30 days only, not all time. Dates are repo creation dates.

## Bottom line

- No public small model does what I plan. The closest is a Qwen3-4B adapter fine-tuned on EHRSQL 2024 to output `null` (decline), scored with the same kind of penalty (RS(10): +1 per right answer, −10 per wrong one). It uses supervised fine-tuning (imitating labeled answers) rather than RL, one hospital database rather than 480 schemas, and Qwen3 rather than Qwen3.5. It is 7 days old and has 46 downloads.
- No public Qwen3.5 text-to-SQL model declines. The one Qwen3.5 0.8B and 4B pair trained on an abstention-bearing benchmark (EHRSQL) says on its card that it "does not decline questions that the database cannot answer."
- My 13,440-question set is still the largest training set of its kind on the Hub. The largest decline-capable SQL training set I found has 5,199 rows (EHRSQL, one database, mostly answerable). The largest unanswerable-and-ambiguous SQL resource is ABISS: 8,901 rows across 3 test-only files, over 22 databases, built for multi-turn clarification rather than training.
- Name collision: "TrustSQL" on the Hub is TRUST-SQL (2026), an agentic schema-exploration model with no abstention. It is not the 2024 TrustSQL abstention benchmark, which is not on the Hub at all.
- No leaderboard or Space ranks SQL models on reliability or abstention. MedHELM ranks EHRSQL on plain execution accuracy only.

## 1. Models

### Closest overlap

**Akisayo/halo-ehrsql-null2-lora**: https://huggingface.co/Akisayo/halo-ehrsql-null2-lora
- Created 6 Dec 2026. 46 downloads. Tags include `abstention`. An entry in the White Circle Halo Competition (a December 2026 post-training contest), track ft-hf.
- What it is: a LoRA adapter (a small add-on weight file trained on top of a frozen model) for Qwen3-4B-Instruct-2507. It writes SQLite or `null` for EHRSQL 2024 questions over the MIMIC-IV demo hospital database.
- How: supervised fine-tuning only. 5,199 EHRSQL rows with the `null` rows repeated twice, plus 1,000 general chat rows. At inference it answers only when the greedy query runs, returns rows, and 6 extra samples at temperature 0.7 agree on the result; 3 hand-written rule checks can then turn an answer into a decline.
- Result: the reliability score with a 10-point penalty per wrong answer (RS(10)) rose from −48.82 for the base model to 81.18 on half B of validation, averaged over 3 inference seeds. Wrong answers on the full validation set (1,163 questions) fell from 90, 99 and 95 for the base model to 8 on every seed for the adapter. The authors state that the rule checks were written after reading errors from both validation halves, so the numbers are optimistic, and that retraining with other seeds spans at least 5 points.
- Writeup Space: https://huggingface.co/spaces/Akisayo/halo-ehrsql-2026-writeup (0 likes). Data: https://huggingface.co/datasets/Akisayo/halo-ehrsql-null2-training-data (46 downloads; viewer shows 1,000 rows, the file itself 5,199).
- Overlap with mine: high on the objective (penalized reliability, a decline action, a 4B model). Low on method: no RL and no reward that pays a right decline, one database rather than 480 schemas, no ambiguous or out-of-scope categories, no c sweep, no frontier-model comparison, and much of the gain comes from inference-time sampling agreement rather than the trained weights. It is a useful baseline recipe to cite: SFT plus self-consistency at c = 10.

**arxohq/Arxo-Materia-0.8B-EHRSQL-0.1** and **arxohq/Arxo-Materia-4B-EHRSQL-0.1**
- https://huggingface.co/arxohq/Arxo-Materia-0.8B-EHRSQL-0.1 (56 downloads) and https://huggingface.co/arxohq/Arxo-Materia-4B-EHRSQL-0.1 (51 downloads). Both created 14 Nov 2026.
- What they are: LoRA adapters on **Qwen3.5-0.8B and Qwen3.5-4B**, my exact base models, trained on the EHRSQL (eICU) training split.
- Result: execution accuracy (share of queries whose result matches the reference) on MedHELM's 1,959 EHRSQL questions rose from 3.3% to 66.8% for 0.8B and from 16.5% to 67.5% for 4B. Both beat Claude Opus 5.5 (63.2%) on the MedHELM leaderboard of 9 Nov 2026.
- Overlap with mine: same base models and a benchmark that contains unanswerable questions, but the card states plainly that the model "does not decline questions that the database cannot answer." Training method is not stated beyond LoRA. Useful as evidence that a 0.8B Qwen3.5 can match a frontier model on in-domain SQL after task training.

### Name collision: TRUST-SQL is not TrustSQL

**AIJian/TrustSQL-4B** (31 downloads), **AIJian/TrustSQL-8B** (63), GGUF copies by mradermacher (100 and 112), overview repo **AIJian/TrustSQL** (0). Created 20 Mar 2026.
- https://huggingface.co/AIJian/TrustSQL-4B, https://huggingface.co/AIJian/TrustSQL-8B
- What it is: TRUST-SQL (arXiv 2603.16448, 57 upvotes on the paper page), Qwen3-4B and Qwen3-8B trained with SFT then "Phase-Aware GRPO" to explore an unknown schema with tools before writing SQL. BIRD-Dev execution accuracy 64.9 (4B) and 65.8 (8B).
- Overlap with mine: GRPO on a small Qwen for text-to-SQL, and nothing more. It has no decline action and no wrong-answer penalty. The name will confuse reviewers searching for the 2024 TrustSQL abstention benchmark (Lee et al., arXiv 2403.15879), which has a Hub paper page but no model or dataset on the Hub.
- Demo Space: https://huggingface.co/spaces/hugging-apps/trust-sql-text2sql-demo (1 like, created 12 Sep 2026).

### Small GRPO text-to-SQL models, none with abstention

I read the cards of the closest ones; none mentions declining, unanswerable questions or a wrong-answer penalty.

- bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo: Qwen3.5-0.8B, GRPO, DuckDB, 11 downloads, 4 Dec 2026. https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo
- oliverkinch/qwen3.5-9b-text2sql-grpo: Qwen3.5-9B, agentic GRPO with no SFT, 9 downloads, 18 Aug 2026.
- hmn2av/qwen3.5-0.8b-bird-text2sql-lora plus a verifier LoRA that scores candidate queries: 30 and 28 downloads, 10 Dec 2026. A verifier could drive abstention, but the card does not use it that way.
- hjerpe/sqlenv-qwen3-{0.6b,1.7b,4b}-grpo: Qwen3, 18 to 119 downloads, April to June 2026. Blank cards.
- Bigyan08/qwen3-4b-sql-halo: Qwen3-4B, SFT then offline GRPO, Halo competition, 8 downloads, 5 Dec 2026. Its SFT set happens to be 13,434 rows (Spider plus synthetic), all answerable.
- bimal2004/sql-grpo-{0.5b,1.5b}, kazisohrab/qwen3-{0.6b,1.7b,4b}-text2sql-grpo, neyssemhajji16/smollm2-*-text2sql-grpo, SQL-R1 3B/7B/14B (MPX0222forHF, 2025): plain execution-reward GRPO.
- Other Qwen3.5 SQL fine-tunes (EuricoGVP/Qwen3.5-{0.8B,2B,4B,9B}_text2sql, enescobann/qwen3.5-0.8b-text2sql-tr at 436 downloads, Privoid-SQL-Qwen3.5-2B, AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B at 794): SFT, no abstention.

### Abstention models outside SQL

Many abstention models appeared in November and December 2026, a large share from the Halo competition, all on other tasks: tool calls (siva-0104/qwen2.5-*-toolcall-abstain-v6, about 420 to 490 downloads each), citing sources (chinesepowered-halo/*-cite-or-abstain, including a qwen3.5-4b one), document extraction (jtillyt/extract-or-abstain-qwen3.5-4b), bias QA (Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-*), and answer-versus-abstain reward-mix sweeps on Qwen3-4B and Llama (resistz/Answer{0,50,75,100}-Abstain*, 7 to 10 downloads, 5 Oct 2026). The resistz sweep is the closest in spirit to a c sweep, but on general QA, not SQL. Searches for "sql abstain", "text2sql refusal", "unanswerable sql", "reliable sql", "sql abstention", "sql selective" and "sql uncertainty" returned no models.

## 2. Datasets

| Dataset (Hub link below) | Rows on the Hub | What the rows are | Train or test | Overlap with mine |
|---|---|---|---|---|
| ABISS-Spider | 2,984 | ambiguous and unanswerable questions on 11 Spider databases | test only | high on categories, low on use |
| ABISS-BIRD | 2,871 + 3,046 | same, on 11 BIRD databases; second set written by Qwen3.5 alone | test only | high on categories, low on use |
| halo-ehrsql-null2-training-data | 5,199 (viewer shows 1,000) | EHRSQL 2024 questions, answer is SQL or `null` | training | medium: decline labels, one database |
| ARCS (megagonlabs) | 311 | 101 naturally ambiguous questions, 6 databases | test only | low: ambiguity only |
| TrustSQL-data (AIJian) | 70,970 | tool-use trajectories for TRUST-SQL | training | none: no decline labels |

**giosullutrone/ABISS-Spider** and **giosullutrone/ABISS-BIRD**
- https://huggingface.co/datasets/giosullutrone/ABISS-Spider (228 downloads), https://huggingface.co/datasets/giosullutrone/ABISS-BIRD (166 downloads). Both created 3 Dec 2026. Paper arXiv 2607.23340. License CC BY-SA 4.0.
- What it is: questions written and validated by a council of 3 LLMs, across 13 subcategories. "Most of them cannot be answered with one SQL query": an ambiguous question should trigger a clarification question to a simulated user, an unanswerable one an explanation. Balanced subsets have 1,066 (Spider) and 988 (BIRD) questions. Results for 10 tested systems are in the repo.
- Correction to my earlier notes: `Abstain SQL novelty check/abstention_rl_and_data.md` gave 2,203 and 2,098 questions, marked unverified. The Hub viewer shows 2,984 and 2,871, plus a 3,046-row Qwen3.5-only set. Total: 8,901 rows over 22 databases.
- Overlap with mine: same failure modes (ambiguous, unanswerable) and a generator for any SQLite database. Differs in purpose: a multi-turn test benchmark with a simulated user, not single-turn RL training data. It has no out-of-scope class in my sense, every split is labelled `test`, and 8,901 is about two thirds of my 13,440. It remains the strongest external held-out test for me.

**Akisayo/halo-ehrsql-null2-training-data**: https://huggingface.co/datasets/Akisayo/halo-ehrsql-null2-training-data (46 downloads, 6 Dec 2026). EHRSQL 2024 training questions on 1 database, with `null` targets oversampled twice. From the writeup, 4,674 of the rows are answerable, so only about 260 distinct `null` questions are present.

**megagonlabs/arcs**: https://huggingface.co/datasets/megagonlabs/arcs (1,090 downloads, 6 Oct 2026, paper 2610.09396 with 12 upvotes). 101 ambiguous questions expanded to 311 test instances. GPT-6 Sol reaches 51% execution accuracy and no open model exceeds 27%. Ambiguity only; resolved by structured choice, not by declining.

**AIJian/TrustSQL-data**: https://huggingface.co/datasets/AIJian/TrustSQL-data (162 downloads, 23 Mar 2026). 70,970 rows of TRUST-SQL training trajectories (about 9.2k SFT, about 11.6k RL). No unanswerable or decline labels. Listed only because of the name.

**EHRSQL on the Hub**: nannullna/ehrsql_mimic_iii (58 downloads, 2023) and JimHue/EHRSQL_PostgreSQL_data (173 downloads, 28 Jul 2026, database files only). The EHRSQL 2024 shared-task data itself lives on GitHub, not the Hub.

**Not on the Hub at all**: PRACTIQ, AmbiQT, the 2024 TrustSQL benchmark, and the SQL Ambrosia benchmark (the `rshwndsz/ambrosia*` repos are an unrelated 2025 ranking dataset). The "Query Carefully" paper (2512.21345, OncoMX-NAQ, 80 no-answer questions) has a paper page but no dataset repo.

**Other new SQL training sets, none with decline labels**: vedssharma/halo-text2sql-rft (17,323 rows, 150 downloads, 6 Dec 2026), Bigyan08/sqlrl-sft-data (13,434 SFT rows, 5 Dec 2026), adib233/halo-sql-data (7,953 SFT rows, 9 Dec 2026), counterfactual-sql/counterfactual-sql-data (426 downloads, 24 Nov 2026; paper 2611.34363 on reward hacking in text-to-SQL RL). I scanned the top 1,000 datasets matching "sql" and all matching "text2sql", "text-to-sql" and "nl2sql" for abstention words in their names and found none.

## 3. Leaderboards and Spaces

- No Space ranks models on SQL reliability, abstention or penalty-based score. Searches for leaderboard, abstain, unanswerable, trust and reliability Spaces around SQL, BIRD and Spider returned none.
- MedHELM (https://leaderboard.medhelm.org/, off the Hub) has an EHRSQL column, but scores execution accuracy only, so a model that declines unanswerable questions gets no credit there.
- The ABISS repos ship results for 10 systems as JSON files, which work as an informal leaderboard for ambiguous and unanswerable SQL; there is no Space for them.
- RL environment Spaces exist for plain text-to-SQL: shambhuyadav/nl2sql-arena (1 like, 6 Apr 2026) and ritvik360/nl2sql-bench (0 likes, 8 Apr 2026). Neither has a decline action.
- Akisayo/halo-ehrsql-2026-writeup is a static article, not a leaderboard.

## 4. Paper pages worth knowing (Hub paper search)

- 2403.15879 TrustSQL (2024): the penalty-based scoring my reward copies. Paper page only.
- 2607.23340 ABISS (Jul 2026): linked to the two datasets above.
- 2603.16448 TRUST-SQL (Mar 2026): the name collision, 57 upvotes.
- 2512.21345 Query Carefully (Dec 2025): detects unanswerable biomedical SQL questions with an LLM pipeline; 80 test questions.
- 2611.34363 Single-Database Rewards Are Hackable (Nov 2026): RL text-to-SQL rewards can pay wrong queries that match by luck; relevant to my reward design.
- 2611.17169 Parsed, Plausible, Wrong (Nov 2026, 9 upvotes): LoRA on Qwen3.5-0.8B for semantic parsing, about silent wrong outputs; not SQL and no abstention.
- 2606.28733 Agentic Abstention (Jun 2026, 46 upvotes): abstention for tool-using agents in general.

## Verdict

1. **Is there already a public small model that does what I plan?** No. Nothing on the Hub combines RL, a reward that pays a correct decline, a wrong-answer penalty, many schemas, and a small Qwen3.5. The nearest neighbour is Akisayo/halo-ehrsql-null2-lora: same goal and metric (RS(10)), but supervised fine-tuning plus inference-time voting on one hospital database, on Qwen3-4B. The nearest Qwen3.5 models (Arxo Materia 0.8B and 4B) explicitly never decline.
2. **Is there a public dataset that does what I plan?** No training set. ABISS (8,901 test rows) covers the same failure types but is test-only, built for clarification dialogue, and smaller.
3. **Is 13,440 questions still the largest training set of its kind?** Yes, on the Hub as of 13 December 2026. The next largest decline-labelled SQL training file is 5,199 rows on a single database, with only about 260 distinct decline questions. My out-of-scope class still has no Hub counterpart.
4. **What changed since my last check:** the Halo competition (early December 2026) produced the first public abstention-aware SQL adapter and showed a working penalized-reliability recipe at 4B. I should cite it and, if time allows, use its sampling-agreement rule as a baseline. The ABISS counts in my earlier notes were too low and should be updated to 2,984 and 2,871.

## Gaps in this sweep

- I read model cards, not weights or training code, so "no abstention" means the card does not mention it.
- Download counts cover 30 days only.
- I did not search GitHub or arXiv directly; that is the other sweeps' job.
