# Big open-weight models on text-to-SQL and on knowing when not to answer

Checked 13 Dec 2026 against leaderboards, arXiv papers and Hugging Face model cards. This was a 10-minute pass. Anything I could not confirm on a primary page is marked UNVERIFIED. "Open-weight" means anyone can download the model's weights and run it; "closed" means API only.

"Execution accuracy" (EX) below always means: the share of questions where the model's SQL returned the same rows as the reference query.

## Bottom line

- On plain text-to-SQL, the best general-purpose open model trails the best closed one by about 2 to 4 points on BIRD. On BIRD's single-model track, Qwen3-Coder-480B-A35B scores 68.14 test EX, Claude Opus 4.6 scores 70.15 and GPT-5.5-xhigh scores 72.55.
- Fine-tuned open specialists close that gap and pass the general closed models. SiriusAI-SQL-27B (Tencent) scores 78.70 test EX; only Google's closed, SQL-tuned Gemini-SQL2 is higher, at 80.04. Whether SiriusAI's weights are public is UNVERIFIED.
- On agentic, enterprise-scale SQL (Spider 2.0), open models power some entries but rarely lead. The one exception: GLM-5.2 (MIT licence, about 744B total parameters) sits under the #1 Spider 2.0-Lite system at 76.23. On Spider 2.0-Snow the best open-model entry is DeepSeek V3.2 at 70.38, against 96.70 for the leader.
- On abstention (declining questions that cannot or should not be answered), size does not help. In PremiseSQL (Oct 2026), the 397B Qwen3.5 was the worst of 16 models at spotting flawed questions by default, and when told to check, it rejected almost every valid question too.
- For your size ladder: use **Qwen3.5-27B** as the top trained rung and **Qwen3.5-397B-A17B** (untrained, prompted) as the main open baseline. Reasoning in section 4.

## 1. SQL leaderboards

### BIRD (bird-bench.github.io)

BIRD is about 12,750 question/SQL pairs over 95 real databases; the test set is hidden. Human experts score 92.96 test EX. Two boards matter: "single trained model" (one model, no multi-stage pipeline) and "overall" (any system).

Single-model track, untuned "baseline" rows (general models, no SQL fine-tuning):

| Model | Open? | Dev EX | Test EX |
|---|---|---|---|
| GPT-5.5-xhigh (Apr 2026) | closed | not listed | 72.55 |
| Claude Opus 4.6 (Feb 2026) | closed | 68.77 | 70.15 |
| Qwen3-Coder-480B-A35B (Feb 2026) | open | 66.17 | 68.14 |
| Claude 4.5 Sonnet | closed | 67.34 | 66.85 |
| GLM-4.7 | open | 63.82 | 62.94 |
| DeepSeek-R1 | open | 61.67 | 60.93 |
| Kimi-K2-Thinking | open | 60.63 | 59.87 |

Single-model track, SQL fine-tuned models (top rows plus ones relevant to us):

| Model (org) | Size | Test EX | Weights public? |
|---|---|---|---|
| Gemini-SQL2 (Google) | unknown | 80.04 | no, closed |
| SiriusAI-SQL-27B (Tencent, Nov 2026) | 27B | 78.70 | UNVERIFIED |
| ReToolSQL (JPMorganChase) | 31B | 78.14 | UNVERIFIED |
| Prime SeQueL (Amazon) | 35B-A3B | 77.81 | UNVERIFIED |
| SiriusAI-SQL-9B (Tencent) | 9B | 77.08 | UNVERIFIED |
| Kwai-AutoSQL-32B (Kuaishou) | 32B | 74.12 | yes per a blog, UNVERIFIED |
| Arctic-Text2SQL-R1-32B (Snowflake) | 32B | 73.84 | yes |
| Arctic-Text2SQL-R1-7B (Snowflake) | 7B | 70.43 | yes |
| XiYanSQL-QwenCoder-32B (Alibaba) | 32B | 69.03 | yes |
| xorazm-text2sql-0.8b (MLU Halle) | 0.8B | 59.59 | yes |

The 27B, 9B and 35B-A3B sizes match Qwen3.5 sizes exactly, so SiriusAI and Prime SeQueL are probably Qwen3.5 fine-tunes. That is my inference, UNVERIFIED. xorazm-text2sql-0.8b is confirmed on its model card as a GRPO fine-tune of Qwen3.5-0.8B; it is the nearest public point to your smallest rung.

Overall board: the top system is AskData (AT&T) at 83.40 test EX; no top-15 system names its base model. Gap to humans: about 9.6 points.

### Spider 2.0 (spider2-sql.github.io)

Spider 2.0 is 547 enterprise tasks with huge schemas. Lite runs on BigQuery, Snowflake and SQLite; Snow runs all tasks on Snowflake. These are agent systems, not bare models, so scores reflect the whole harness.

| Track | Leader | Best open-model entry |
|---|---|---|
| Snow | Genloop Sentinel Agent v2 Pro, 96.70 (model not stated) | QiSi-SQL + DeepSeek V3.2, 70.38; FlexSQL + gpt-oss-120b, 65.45 |
| Lite | Tianqiong Data Agent + GLM 5.2, 76.23 | same: GLM 5.2 is the leader |
| DBT | SignalPilot Agent, 65.6 | none listed |

A blog claims Snow evaluation has been suspended since 12 Aug 2026; the official page shows no such notice. UNVERIFIED.

### BIRD-Interact and LiveSQLBench

- BIRD-Interact (arXiv 2510.05318, ICLR 2026 oral) tests multi-turn SQL with a simulated user who answers clarifying questions. At launch, GPT-5 earned 25.52% of available reward and the best model solved about 16% of Full tasks end to end.
- The project site did not render its table for me, so I have no official per-model open-weight numbers. A vendor page (AtScale) reports Kimi K2.5 at 28.4% and Nemotron 3 Ultra at 29.2% on all 600 tasks without its add-on, with about 53% as the board top. Vendor numbers, UNVERIFIED.
- LiveSQLBench (github.com/bird-bench/livesqlbench): the GitHub page only shows the May 2025 Base-Lite table, led by closed models (o3-mini 47.78). Newer tracks exist (Large-v1, Mar 2026; CLI and Agent, Apr 2026) but their scores sit on livesqlbench.ai, which I did not check.
- HarnessSQL (arXiv 2610.12274, Oct 2026) trains Qwen3-8B and Qwen3-14B as SQL agents: Spider 2.0-SQLite rises from 15.5% to 45.2% (8B) and from 22.2% to 54.8% (14B). It reports transfer to BIRD-Interact and LiveSQLBench, but the abstract gives no numbers.

## 2. Open models fine-tuned for SQL, 2025 to 2026

| Model | Base | Headline scores |
|---|---|---|
| OmniSQL-7B/14B/32B (Mar 2025) | Qwen2.5-Coder-7B/14B/32B-Instruct | BIRD dev 63.9 / 64.2 / 64.5 greedy (one try); Spider test about 88 |
| Arctic-Text2SQL-R1-7B/14B/32B (May 2025) | Qwen2.5-Coder-Instruct | BIRD test 70.43 / 72.22 / 73.84; 7B card: Spider test 88.8, EHRSQL 36.7 |
| XiYanSQL-QwenCoder-32B | Qwen2.5-Coder-32B | BIRD test 69.03 |
| ReViSQL-235B (UIUC, arXiv 2603.20004, v4 Aug 2026) | Qwen3-235B-A22B | Arcwise-Plat-SQL 87.34, Arcwise-Plat-Full 88.75, Spider2-SQLite 37.04 (all greedy) |
| ReViSQL-BIRD-K2.6 (same paper, v4) | Kimi-K2.6 | Arcwise-Plat-Full 93.8 greedy; first to pass the 92.96 human mark |

Notes on these:

- OmniSQL's own table shows plain Qwen2.5-Coder-32B-Instruct at the same 64.5 BIRD dev as OmniSQL-32B. That may be a misread by my extraction tool; check Table 4 before citing.
- ReViSQL's main claim is about data, not model size: 61% of a 2.5k sample of BIRD Train had at least one annotation error, and RL on the fixed set (BIRD-Platinum) beat RL on raw BIRD Train by 11 to 16 points. Arcwise-Plat is an expert-corrected version of BIRD Mini-Dev, not the official test set.
- ReViSQL dropped the 1.5% of questions that the schema cannot answer and has no abstention mechanism. Of its remaining failures, 69% came from ambiguous questions. That is exactly the gap your project targets.
- Whether ReViSQL weights are public is UNVERIFIED. The 30B-A3B variant appears in v1/v2 of the paper.

## 3. Abstention and calibration in big open models

- **PremiseSQL** (arXiv 2610.22158, Oct 2026): 1,800 flawed questions (ambiguous, contradictory, missing premise, beyond SQL) paired with 1,800 valid originals from Spider and BIRD. 16 models, including Qwen3.5-35B, 122B and 397B, DeepSeek V3.2, GLM-5.1 and Llama 4 Maverick.
  - By default, every model trusts the question. The best flaw detector, Claude Opus 5.5, caught only 49%.
  - Qwen3.5-397B had the lowest default abstention score of all 16 (0.054 on a 0-to-1 scale). Told explicitly to check, it caught about 97% of flaws but answered only 0.4% of the valid questions. It flips from never declining to always declining.
  - No size trend: under implicit prompting, Qwen3.5-35B detected flaws better (0.780) than the 122B (0.711) or 397B (0.723).
  - Closed models are not uniformly better. Only Gemini 3.1 Pro kept most valid questions while detecting flaws under explicit prompting.
  - Ambiguity and unclear intent were the hardest flaw types (detection below 25%); contradictions were the easiest (above 91%).
- **TrustSQL** (arXiv 2403.15879): scores +1 for a right answer or right decline, 0 for declining an answerable question, and a penalty for any wrong SQL. I found no 2026 results on it for large open models.
- **AbstentionBench** (arXiv 2506.09038, Meta, 2025): over 35,000 unanswerable questions, 20 models. Reasoning fine-tuning cut abstention by about 24% on average. Making Llama bigger did not improve abstention. Not SQL-specific.
- **AMBROSIA** (arXiv 2406.19073): ambiguous questions with several valid SQL readings. Models found almost never all readings (best 1.9%), and over-flagged ambiguity in about 80% of cases. Newer methods (IntentRL, AIR at arXiv 2610.24248) report gains, but I found no 2026 table of large open models.

The pattern across all four: large models answer flawed questions by default, and simple prompting swaps that for over-refusal. No source shows a large open model hitting a good balance without training. That supports training for calibrated abstention rather than relying on scale.

## 4. Recommendation for a Qwen3.5 size ladder (0.8B to 9B)

Qwen3.5 open sizes (Feb to Mar 2026, Apache-2.0): dense 0.8B, 2B, 4B, 9B, 27B; mixture-of-experts (only a fraction of parameters run per word) 35B-A3B, 122B-A10B, 397B-A17B. Qwen3.6 open weights exist only at 27B and 35B-A3B (Apr 2026); later Qwen flagships are API-only. Reports of open Qwen3.8 and Qwen4 sizes are UNVERIFIED.

**Top rung: Qwen3.5-27B.**
- Same family, same dense design and tokenizer as your 0.8B to 9B rungs, so one training recipe runs end to end.
- It is the next dense size after 9B, so the ladder stays a clean size curve.
- It sits where the strongest SQL fine-tunes live: a 27B (SiriusAI-SQL-27B, 78.70 BIRD test) leads every open single model. If it was trained from Qwen3.5-27B, as I infer (UNVERIFIED), your top rung has a known SQL ceiling.
- It fits one 80GB GPU for inference in bf16 (about 54GB of weights); RL training needs LoRA (training a small add-on instead of the full weights) or more GPUs.
- Optional second top rung: Qwen3.5-35B-A3B. It runs only about 3B parameters per word, so you could show whether abstention tracks total size or active size.

**Main open baseline: Qwen3.5-397B-A17B, untrained and prompted.**
- Same family, largest open member, so "is our trained 9B better than the untrained 397B?" is a like-for-like question.
- PremiseSQL already measured it on SQL abstention: it never declines by default and over-declines when told to check. That gives you a published reference point.
- You can read token log-probabilities (the model's own per-word confidence scores) when you host it yourself. Your frontier baseline notes say Claude and Gemini never return them. So this is the one large baseline you can certify with the same confidence signal as your own models.

**Second open baseline, if budget allows: GLM-5.2 or DeepSeek V3.2.**
- GLM-5.2 (MIT licence) is under the #1 Spider 2.0-Lite system; it is the strongest open SQL model by that measure. It is about 744B total parameters and needs about 8 H100s.
- DeepSeek V3.2 is cheaper to call through its own API, has a published PremiseSQL result, and its terms allow training on its outputs.
- For a specialist SQL baseline, Arctic-Text2SQL-R1-7B is open and close to your 9B rung in size. It was trained for accuracy only, so it shows what SQL RL without abstention looks like.

## Sources

- BIRD leaderboard: https://bird-bench.github.io/
- Spider 2.0 leaderboard: https://spider2-sql.github.io/
- ReViSQL, arXiv 2603.20004 (v4): https://arxiv.org/abs/2603.20004v4 and https://arxiv.org/html/2603.20004v4
- PremiseSQL, arXiv 2610.22158: https://arxiv.org/html/2610.22158
- OmniSQL, arXiv 2503.02240: https://arxiv.org/html/2503.02240v2
- Arctic-Text2SQL-R1-7B card: https://huggingface.co/Snowflake/Arctic-Text2SQL-R1-7B
- xorazm-text2sql-0.8b card: https://huggingface.co/shakha-de/xorazm-text2sql-0.8b
- Qwen3.5-397B-A17B card: https://huggingface.co/Qwen/Qwen3.5-397B-A17B
- Qwen3.6-27B card: https://huggingface.co/Qwen/Qwen3.6-27B
- Qwen3.5 lineup (secondary): https://unsloth.ai/docs/models/qwen3.5
- GLM-5.2 open weights (secondary): https://techjacksolutions.com/ai-brief/open-source-ai-news-zai-drops-glm-52-weights-on-hugging-face/
- BIRD-Interact, arXiv 2510.05318: https://arxiv.org/abs/2510.05318 ; site: https://bird-interact.github.io/
- LiveSQLBench: https://github.com/bird-bench/livesqlbench
- AtScale BIRD-Interact numbers (vendor, UNVERIFIED): https://www.atscale.com/benchmarks/bird-interact-results/
- HarnessSQL, arXiv 2610.12274: https://arxiv.org/abs/2610.12274
- TrustSQL, arXiv 2403.15879: https://arxiv.org/abs/2403.15879
- AbstentionBench, arXiv 2506.09038: https://arxiv.org/abs/2506.09038
- AMBROSIA, arXiv 2406.19073: https://ambrosia-benchmark.github.io/
- Spider 2.0 blog claims (secondary): https://ai.blocksize.hr/blog/en/text-to-sql-ai-data-agents-benchmarks-2026
