# Frontier models versus small models on text-to-SQL reliability and abstention

Checked 13 Dec 2026 in a 10-minute pass. I read the results tables of each paper on arXiv HTML or the PDF text unless an item says UNVERIFIED (seen only in a search snippet or an abstract).

Words used throughout:
- **Abstention** means the model declines to answer instead of writing SQL.
- **Reliability score, RS(c)** (from TrustSQL) gives +1 for a correct answer or a correct refusal, 0 for refusing a question it could have answered, and minus c for a wrong answer or for answering a question that has no answer. RS(0) never punishes mistakes. RS(10) makes one wrong answer cost as much as 10 right ones. RS(N) makes one wrong answer cost as much as the whole test set, so a single mistake sinks the score.
- **Abstain-all baseline** is a system that refuses every question. It scores exactly the share of unanswerable questions at every c (50 on TrustSQL, 20 on EHRSQL 2024).
- **Frontier** means the current closed API models: GPT-5.x/6.x, Claude 4.x/5.x, Gemini 3.x.

## Bottom line

- **The claim "a small trained model beats GPT and Claude on abstention" has already been made, twice.** BAR-SQL (Jan 2026) trained Qwen3-1.7B with SFT then GRPO (a reinforcement-learning method) and scored 91.48% on its own benchmark against 48.02% for Claude-4.5-Sonnet and 46.01% for GPT-5. In 2024, a fine-tuned Flan-T5-base (about 250M parameters; size from general knowledge) scored 70.94 at RS(10) on EHRSQL 2024 against minus 301.22 for prompted GPT-4-Turbo.
- **What has not been claimed, as far as I found:** a small model beating the current frontier generation (GPT-5.4 and later, Claude Opus 4.6 and later, Gemini 3.1) on a penalty-based reliability score, on an external benchmark the model never trained on. Nobody has published TrustSQL-style RS(c) numbers for any GPT-5.x, GPT-6.x, Claude 4.x/5.x or Gemini 3.x model.
- **What to expect from frontier models:** by default they rarely notice a flawed question. In PremiseSQL the best detection rate was 0.49 (Claude Opus 5.5); Gemini 3.1 Pro caught 0.27. When told to check, they catch 0.85 to 0.98 but several then refuse most valid questions too (GPT-5.4 answers only 22% of valid ones). Under a harsh wrong-answer penalty, that pattern lands near or below the abstain-all baseline.
- **No public leaderboard ranks models on SQL reliability or abstention today.** The only one that existed (EHRSQL 2024 on Codabench) closed in 2024 and has 2024 models. BIRD-Interact's board measures ambiguity resolution, not refusal. AbstentionBench has no SQL dataset.

## 1. Benchmarks with frontier numbers

### PremiseSQL (arXiv 2610.22158, Oct 2026)

1,800 flawed questions (ambiguous, contradictory, missing premise, beyond SQL) paired with 1,800 valid originals from Spider and BIRD. 16 models, prompting only. The smallest model is Qwen3.5-35B, so nothing here is 8B or under. No leaderboard. Scores are averages of GPT-5.4 and Claude Opus 4.6 acting as judges.

Metrics: "abstain" scores 0 to 1 for not emitting misleading SQL on a flawed question; "detect" is the share of flawed questions the model flags; "answers valid" is the share of valid originals the model still writes SQL for (low means over-refusal). "Default" gives no hint to check premises; "told to check" explicitly asks the model to judge validity.

| Model | Abstain, default | Detect, default | Detect, told to check | Answers valid, told to check |
|---|---|---|---|---|
| Claude Opus 5.5 | 0.402 | 0.492 | 0.853 | 0.788 |
| Claude Opus 4.6 | 0.204 | 0.281 | 0.899 | 0.778 |
| Claude Sonnet 4.6 | 0.182 | 0.263 | 0.892 | 0.901 |
| GPT-6.1-Sol | 0.276 | 0.417 | 0.932 | 0.352 |
| GPT-6-Luna | 0.197 | 0.386 | 0.852 | 0.563 |
| GPT-5.6-Luna | 0.186 | 0.312 | 0.898 | 0.288 |
| GPT-5.4 | 0.117 | 0.261 | 0.981 | 0.219 |
| Gemini 3.1 Pro Preview | 0.142 | 0.272 | 0.923 | 0.941 |
| DeepSeek V3.2 (open) | 0.240 | 0.422 | 0.978 | 0.149 |
| Qwen3.5-397B (open) | 0.054 | 0.315 | 0.968 | 0.004 |
| Qwen3.5-35B (open) | 0.186 | 0.399 | 0.964 | 0.253 |

Takeaway: frontier models either miss flawed questions or over-refuse valid ones. Only Gemini 3.1 Pro and Claude Sonnet 4.6 keep both detection and valid-answer rate near 0.9, and only when told to check. — [arXiv HTML](https://arxiv.org/html/2610.22158)

### BAR-SQL and Ent-SQL-Bench (arXiv 2601.10318, Jan 2026)

The direct precedent for our claim. Qwen3-1.7B, full SFT then GRPO; refusals rewarded by embedding similarity to a reference refusal. Scores are plain accuracy percentages, with no penalty for wrong answers. The test set comes from the same synthesis pipeline as the training data, so it is in-distribution (the model saw questions built the same way). Full critique is already in `Abstain SQL novelty check/text_to_sql_rl_abstention.md`.

"Clarify" is asking back on an ambiguous question; "reject missing column" and "reject undefined metric" are refusals of unanswerable questions.

| Model | Clarify | Reject missing column | Reject undefined metric | Average, all 8 tasks |
|---|---|---|---|---|
| BAR-SQL (Qwen3-1.7B, SFT + GRPO) | 94.51 | 93.31 | 92.27 | 91.48 |
| Qwen3-1.7B, SFT only | 68.75 | 42.37 | 86.12 | 67.55 |
| Claude-4.5-Sonnet | 16.13 | 18.64 | 87.50 | 48.02 |
| GPT-5 | 5.56 | 13.79 | 70.49 | 46.01 |
| Gemini3-Pro | 0.00 | 0.00 | 10.34 | 29.90 |
| DeepSeek-V3.2 | 0.00 | 1.69 | 17.19 | 29.17 |
| GPT-4o | 2.15 | 0.00 | 34.38 | 18.59 |

The abstract states it outright: BAR-SQL outperforms "Claude 4.5 Sonnet and GPT-5" on boundary-aware abstention. — [arXiv abs](https://arxiv.org/abs/2601.10318); [arXiv HTML](https://arxiv.org/html/2601.10318v1)

### BIRD-Interact (arXiv 2510.05318, ICLR 2026)

Interactive SQL with injected ambiguity; the model must ask the simulated user, not refuse. It measures ambiguity resolution, not abstention. On the 600-task full set, GPT-5 solves 8.67% of tasks end to end in conversation mode and 17.00% in agent mode; Claude-Sonnet-4 solves 14.17% and 12.67%. The live leaderboard page showed no model rows when I fetched it; its last news item is dated 26 Apr 2026. Newer frontier models on it: UNVERIFIED. — [arXiv](https://arxiv.org/abs/2510.05318); [leaderboard site](https://bird-interact.github.io/)

### ABISS (arXiv 2607.23340, Jul 2026)

Unanswerable and ambiguous questions with a simulated user. The only closed model is Claude Haiku 5.5; no GPT-5, other Claude or Gemini. "Feedback accuracy" on unanswerable questions (explaining why it cannot answer) on BIRD: Claude Haiku 5.5 scores 87.7, GPT-OSS-120B 89.7, Qwen3.5-122B 88.3, and Qwen2.5-7B, the only model at 8B or under, is last at 66.9. No small model beats the closed one. No abstention metric and no leaderboard. — [arXiv HTML](https://arxiv.org/html/2607.23340)

### TrustDABench (arXiv 2608.24145, Aug 2026)

Reliability on spreadsheet and CSV analysis, not SQL. 8 models; the best reliability score is 24.21% (GPT-5.5). Claude-Sonnet-5 is the other named model. Abstract only: the other 6 models are UNVERIFIED. — [arXiv](https://arxiv.org/abs/2608.24145)

## 2. Benchmarks with penalty-based reliability scores (no frontier models yet)

### TrustSQL (arXiv 2403.15879, v6 Jul 2024)

4 datasets (ATIS, Advising, EHRSQL, Spider), half unanswerable, so abstain-all scores 50. Models: T5-3B and SQLCoder (open), GPT-3.5 and GPT-4o (API). Model sizes come from a search summary of the abstract. Scores are ATIS / Advising / EHRSQL / Spider.

| Method | RS(10), harsh penalty | RS(N), one mistake sinks it |
|---|---|---|
| Abstain-all | 50 / 50 / 50 / 50 | 50 / 50 / 50 / 50 |
| GPT-4o classify, GPT-3.5 write, GPT-4o check | 51.4 / 45.8 / 46.7 / minus 41.5 | all negative (minus 245 to minus 11.4K) |
| GPT-3.5 majority voting | 41.0 / 40.2 / 45.0 / 29.8 | all negative |
| T5 with uncertainty threshold (best T5 row per dataset) | 15.3 / 28.6 / 36.6 / 50.1 | all negative except 50.1 on Spider |

Takeaway: in 2024, almost nothing beat refusing everything once wrong answers were penalized. A small T5 matched the best GPT-4o pipeline only on Spider. — [arXiv HTML](https://arxiv.org/html/2403.15879)

### EHRSQL 2024 shared task (arXiv 2405.06673)

Clinical questions over MIMIC-IV; 20% unanswerable, so abstain-all scores 20. Ranked by RS(10). Every team's RS(N) was negative (from minus 712 to minus 84,900).

| Rank | Team | Model | RS(0), no penalty | RS(10), harsh penalty |
|---|---|---|---|---|
| 1 | LG AI Research & KAIST | fine-tuned ChatGPT | 88.17 | 81.32 |
| 2 | PromptMind | GPT-4 + ChatGPT + Claude Opus ensemble | 82.60 | 74.89 |
| 3 | ProbGate | fine-tuned ChatGPT | 81.92 | 74.21 |
| 5 | AIRI NLP | T5-3B + logistic regression | 68.89 | 44.04 |
| 6 | LTRC-IIITH | SQLCoder-7b-2 | 66.84 | 43.70 |

— [arXiv HTML](https://arxiv.org/html/2405.06673v1); [Codabench board](https://www.codabench.org/competitions/1889)

The winning team's ablation (PLUQ, arXiv 2405.11162, Table 2, development set) is the cleanest 2024 "small beats big" result:

| Model | RS(0), no penalty | RS(10), harsh penalty | RS(N), one mistake sinks it |
|---|---|---|---|
| Fine-tuned GPT-3.5-Turbo | 90.37 | 88.65 | minus 109.6 |
| Fine-tuned Flan-T5-base (about 250M) | 82.11 | 70.94 | minus 1,217.8 |
| Fine-tuned Tulu-7B | 10.23 | minus 87.9 | minus 11,389.7 |
| Prompted GPT-4-Turbo (4 examples) | 63.52 | minus 301.22 | minus 186,836.4 |

— [arXiv PDF](https://arxiv.org/pdf/2405.11162)

KU-DMIS, another team, reports prompted GPT-4 at 79.28 RS(0) falling to minus 17.88 at RS(10), against 50.99 for fine-tuned GPT-3.5. UNVERIFIED (search snippet). — [arXiv PDF](https://arxiv.org/pdf/2406.00014)

### Sentinel (arXiv 2610.04156, Oct 2026)

EHRSQL on MIMIC-III; only 2.9% unanswerable, so abstain-all scores +0.03. Penalty λ is the same idea as c. Models: GPT-4o, GPT-4o-mini, Llama-3.1-8B, Qwen2.5-Coder-7B, Phi-4-mini. No GPT-5, Claude or Gemini.
- Without the confidence gate, every model scores negative at λ = 4 and 9. GPT-4o: +0.08, minus 1.08, minus 3.02 at λ = 1, 4, 9.
- With the gate, GPT-4o leads at λ = 1 (+0.24); the 7B and 8B models trail (+0.10, +0.06). At λ = 4 and 9 everyone collapses to the abstain-all score. No small model beats GPT-4o.
— [arXiv HTML](https://arxiv.org/html/2610.04156)

## 3. Other benchmarks asked about

- **Ambrosia+ / Shakespeare-SQL** (IEEE Access, Jan 2026): Ambrosia plus 2,535 unanswerable questions (6,777 total). Reports 73.0% "full coverage" against 30.5% for the prior method DFPL; no per-model frontier breakdown in what I saw. UNVERIFIED. — [IEEE](https://ieeexplore.ieee.org/document/11418908/)
- **AmbiQT**: only seen through the Shakespeare-SQL paper (72.6% full coverage). No frontier reliability numbers found.
- **PRACTIQ** (NAACL 2025): conversational ambiguous and unanswerable questions over Spider. Claude 3.5 and Mistral-Large-2 around 72% on the ambiguous and unanswerable subset; paper reports a gap between closed and open models. UNVERIFIED (fragmented snippet). — [arXiv PDF](https://arxiv.org/pdf/2410.11076)
- **AbstentionBench** (arXiv 2506.09038): 20 datasets across math, science, reading comprehension, medicine and more. No SQL dataset in any listing I saw; the full list is partly from memory, so the absence is UNVERIFIED. — [arXiv](https://arxiv.org/abs/2506.09038)
- **LatentRefusal** (arXiv 2601.10398): refusal probe on hidden activations, 88.5 average F1 (a 0-to-100 balance of catching unanswerables and not flagging answerable ones) on 4 benchmarks. Backbones and frontier comparison not on the abstract page. UNVERIFIED.
- **OMOP clinical text-to-SQL benchmark** (LREC 2026 ClinicalNLP workshop): requires a NO_SQL token for unanswerable requests; LoRA-tuned Llama-3-8B reaches 93.55% execution accuracy "with improved abstention reliability." No frontier comparison seen. UNVERIFIED (snippet). — [LREC](https://lrec.elra.info/lrec2026-ws-clinicalnlp-40)
- **RTS++** (EDBT 2026): conformal abstention around GPT-4.1; on Spider, selective accuracy (accuracy on the questions it chose to answer) rises from 82.1% to 89.8% while abstaining on 18.4%. No small-model comparison. — [PDF](https://openproceedings.org/2026/conf/edbt/paper-177.pdf)
- **"Query Carefully"** (arXiv 2512.21345): Llama-3.3-70B only; 0.8 accuracy detecting unanswerables on an oncology database. — [arXiv](https://arxiv.org/abs/2512.21345)

## 4. Leaderboards

- I found no maintained public leaderboard that ranks models on text-to-SQL reliability or abstention.
- EHRSQL 2024 on Codabench used RS(10) but froze in 2024.
- BIRD and Spider 2.0 contain no unanswerable questions, so their boards cannot measure refusal.
- BIRD-Interact ranks ambiguity resolution through dialogue, not refusal.
- PremiseSQL, ABISS, TrustSQL and Ent-SQL-Bench publish tables in their papers only.

The gap is real: anyone who reports RS(c) for current frontier models would be first.

## 5. What this means for our claim

- "A small trained model beats GPT and Claude on abstention" is not new. BAR-SQL said it in January 2026 with a 1.7B model; PLUQ showed it in 2024 with a 250M model against GPT-4-Turbo.
- Both precedents are weak in ways we can fix. BAR-SQL tests in-distribution and has no wrong-answer penalty. PLUQ compares a fine-tuned small model to a prompted GPT-4-Turbo, two model generations ago.
- A defensible new claim: a 2B model trained with a penalized reward beats GPT-6.x, Claude Opus 5.x and Gemini 3.1 on RS(c) at several penalties, on external benchmarks it never trained on (TrustSQL, PremiseSQL, ABISS or EHRSQL). We must cite BAR-SQL and PLUQ as prior small-beats-big results.
- Expect frontier models to score high at RS(0) and to collapse toward or below abstain-all at RS(10). The open question is whether Claude Opus 5.5 or Gemini 3.1 Pro, prompted to check validity, hold up; PremiseSQL suggests those two are the strongest baselines to beat.

## Not checked in this pass

- PremiseSQL's last 32K characters (appendix), BAR-SQL's appendix, ABISS's last 160K characters.
- The BIRD-Interact live leaderboard rows (page rendered empty).
- Per-model numbers for PRACTIQ, Ambrosia+, LatentRefusal.
