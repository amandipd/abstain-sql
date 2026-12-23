# Pivoting to frontier models would trade an open gap for a crowded race

Checked 13 December 2026, in about 10 minutes of searching. Every claim carries a link. Claims I could not confirm from a primary source (the paper, the official docs or the official leaderboard) are marked UNVERIFIED.

**Short verdict:** I should keep the current project and borrow one idea from the pivot: a hard tier of questions, chosen by checking which ones frontier models (the largest commercial models, such as GPT-5.x, Claude and Gemini) get wrong. The pivot itself, "find SQL tasks frontier models fail, fine-tune them, then climb with RL", puts me in a race against labs that fine-tune 235-billion-parameter models, and it removes the one contribution nobody else holds: a certified error cap on a reward-trained model under topic shift. It also breaks on a practical fact. The certificate I planned needs token log-probabilities (how probable the model found each word it wrote), and the closed frontier APIs mostly do not return them; OpenAI is also closing fine-tuning to new jobs on 15 December 2026.

## 1. "Hard SQL for frontier models, climbed with RL" is crowded, and the rivals have lab compute

The space already has strong, well-funded entries in every part of the proposed pivot.

| Work | What it does | Scale | Source |
|---|---|---|---|
| ReViSQL (Zhu, Jin, Choi, Kang; Mar 2026, v4 Aug 2026) | Hand-fixes 2,500 BIRD training questions (errors in 61% of them), then trains with RL on execution rewards | Fine-tunes Qwen3-235B; its best system uses Kimi-K2.6 and reaches 92.96% on an expert-checked BIRD set, which it calls human-level | [2603.20004](https://arxiv.org/abs/2603.20004) |
| Arctic-Text2SQL-R1 (Snowflake; ACL 2026 Findings) | GRPO (a reinforcement-learning method that scores each sampled answer against its group) with a plain execution reward | 7B, 14B and 32B models; the 32B took first place on BIRD-test at 71.83% | [2505.20315](https://arxiv.org/html/2505.20315v2), [Snowflake blog](https://www.snowflake.com/en/blog/engineering/arctic-text2sql-r1-sql-generation-benchmark/) |
| BIRD-Interact (ICLR 2026 Oral) | Interactive SQL tasks with clarifying questions and follow-ups | GPT-5 solved 8.67% in chat mode and 17% in agent mode on the full 600-task set | [2510.05318](https://arxiv.org/abs/2510.05318), [site](https://bird-interact.github.io/) |
| Spider 2.0 agents | Enterprise SQL workflows; many agent systems on the board | Spider 2.0-Lite leader: Tianqiong Data Agent with GLM 5.2 (Tencent) at 76.23; Spider 2.0-Snow leader at 96.70 | [Spider 2.0 site](https://spider2-sql.github.io/) (scores from secondary trackers, UNVERIFIED on the official board: [nl2sql.ai](https://www.nl2sql.ai/news/genloop-spider2-snow-9670-method-disclosure-gap)) |
| 2026 RL-for-SQL wave | Multi-turn RL, progressive rewards, tool use, hard-but-solvable filtering | SQL-Trail, TRUST-SQL, SQL-ASTRA, Progress-SQL, ReToolSQL (a single 31B model) | [2601.17699](https://arxiv.org/html/2601.17699), [2603.16448](https://arxiv.org/pdf/2603.16448), [2603.16161](https://arxiv.org/pdf/2603.16161), [2606.06825](https://arxiv.org/pdf/2606.06825), [2608.27796](https://arxiv.org/pdf/2608.27796) |

Three facts make this race a bad one for a single student.

- **The compute gap is about 100 to 1,000 times my budget.** RL on a 235-billion-parameter model needs many GPUs (graphics processors) across several machines for days. I did not find ReViSQL's GPU-hour count, so the size of the gap is my estimate, UNVERIFIED. With $50 to $300, I can run GRPO on 0.8B to 9B models, not on a frontier-scale one.
- **"Tasks frontier models fail" are often broken tasks.** ReViSQL found annotation errors in 61% of the BIRD training items it checked ([2603.20004](https://arxiv.org/abs/2603.20004)); a separate 2026 paper argues that annotation errors break text-to-SQL leaderboards ([2601.08778](https://arxiv.org/abs/2601.08778), title from a citation, UNVERIFIED); another finds BIRD's own gold answers inflate counts through bad joins on 4.2% of dev questions ([2611.29009](https://arxiv.org/html/2611.29009v2)). Mining frontier failures from public benchmarks largely mines label noise, and reviewers now know it.
- **The hard-task niche already has benchmarks.** BIRD-Interact and Spider 2.0 exist precisely to be hard for frontier models. A new "hard set" would need to beat them on a dimension they lack.

The takeaway: in the pivot I would compete on accuracy, which is the axis where compute wins.

## 2. A frontier-model version mostly loses the certified guarantee

My guarantee is Learn-then-Test (LTT, a method that picks a confidence cutoff and certifies, with a stated probability, that the error rate among answered questions stays under a budget). My planned confidence score is the sequence log-probability. That needs token log-probabilities from the model.

| Provider | Returns token log-probabilities? | Fine-tuning a frontier model? | Source |
|---|---|---|---|
| Anthropic (Claude) | No. The OpenAI-compatible endpoint lists `logprobs` as "Ignored" and the response field as "Always empty" | Not checked; UNVERIFIED | [Claude OpenAI SDK compatibility docs](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk) |
| OpenAI (GPT-5.x, GPT-6) | Partly. Reasoning models reject it; GPT-5.1 to GPT-5.6 return it only with reasoning effort set to "none"; GPT-6 and later do not | Ending. "Eligible existing customers can create new training jobs until December 15, 2026"; listed tunable models are GPT-4.1 and GPT-4.1-mini | Logprobs: [Vercel AI SDK docs](https://ai-sdk.dev/providers/ai-sdk-providers/openai) (secondary, UNVERIFIED against OpenAI's own reference). Fine-tuning: [OpenAI model optimization guide](https://developers.openai.com/api/docs/guides/model-optimization) (primary) |
| Google (Gemini) | Gemini 2.x yes; Gemini 3 and later return the error "Logprobs is not supported for this model" | Supervised tuning offered for Gemini 2.5 and 3.x Flash models; whether tuned models return log-probabilities is untested, UNVERIFIED | [LiteLLM PR 31642](https://github.com/BerriAI/litellm/pull/31642) (secondary, UNVERIFIED with Google), [Vertex tuning docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning) |

What this means:

- **Fine-tune a closed frontier model, then certify it on log-probability: not possible in 2026.** Claude gives no log-probabilities; OpenAI is closing new fine-tuning jobs in 2 days and its tunable models are a generation old; Gemini's newest models block log-probabilities.
- **A black-box certificate still works, but it is not new.** LTT accepts any confidence score, for example agreement among several sampled answers. That is exactly what "Know When to Abstain" did, with a 120B generator, a 31B critic and 5 fused signals ([2611.31190](https://arxiv.org/abs/2611.31190)). A frontier version of my project would land on top of that paper.
- **Open-weight frontier models (Qwen3-235B, Kimi, GLM) do give log-probabilities**, but training them with RL is the compute problem from section 1.

The takeaway: the pivot keeps a guarantee only in its weakest, already-published form.

## 3. The hybrid: keep the project, add a hard tier chosen by frontier models

The useful part of the proposal is "harder tasks". I can take that without the rest.

**A. Frontier models as a difficulty filter.** Run 1 or 2 frontier models once over my generated questions, grade each answer by execution on my 5 database copies, and tag every question as "frontier solves it" or "frontier fails it". This is grading, not judging: no model scores another model's text, so it keeps the plan's "no LLM-as-judge" rule. Cost: my 13,440 questions at about 2,000 tokens each is about 27 million tokens; at a few dollars per million tokens, that is about $50 to $150 (prices UNVERIFIED). Filtering only a held-out evaluation slice of about 2,000 questions cuts that to about $10 to $20.

**B. A hard tier gives 4B and 9B somewhere to go.** If the 9B model already answers most of the easy tier correctly, its error-versus-answer-rate curve is flat and the certificate is trivially easy. A hard tier raises the base error, which is where a guarantee has to decline more. One 2026 paper proves the decline rate needed to hold an error budget grows with base error, and found no system could meet a 10% budget in 31 of 44 problems ([2606.29054](https://arxiv.org/abs/2606.29054), from my 11 December check). The hard tier lets me show where my certificate stops being feasible, by model size.

**C. Keep hard questions out of the GRPO training pool, or keep only "hard but solvable" ones.** GRPO learns nothing from a question where all 8 samples get the same reward. SQL-Trail filters for "non-degenerate pass@6", meaning questions where some but not all of 6 samples succeed ([2601.17699](https://arxiv.org/html/2601.17699)); a teacher-guided curriculum paper makes the same point for unsolvable questions ([2609.13997](https://arxiv.org/pdf/2609.13997)). So the hard tier is mainly an evaluation and calibration tier. Hard questions that the 9B model solves 1 to 7 times out of 8 can join training.

**D. Frontier models as a black-box baseline on both tiers (already planned as step 10.4).** Certify them with LTT on sample agreement, since log-probabilities are mostly unavailable. That gives a clean comparison: a small reward-trained model certified on its own log-probability, against a frontier model certified on a black-box score, on the same easy and hard questions and the same topic shift. Nobody has run that comparison in SQL as far as I found.

**E. Use a "hard tier" as a shift axis.** Calibrating on easy questions and testing on hard ones is a difficulty shift, a second shift next to the topic shift. It is cheap, since it reuses the same machinery.

The takeaway: the hybrid adds headroom, a harder test of the guarantee and a sharper frontier comparison, for about $10 to $150, without leaving the gap I hold.

## 4. Verdict for COLM 2027, EMNLP 2027 and TMLR on about $50 to $300

| Framing | Novelty | Feasible on $50 to $300? | Realistic outcome |
|---|---|---|---|
| Frontier pivot: hard tasks, fine-tune, climb with RL | Low; ReViSQL, Arctic, BIRD-Interact and Spider 2.0 agents hold the ground | No for RL on frontier-scale models; closed-model fine-tuning is closing or lacks log-probabilities | Likely rejected as underpowered next to lab papers |
| Current project as planned | Moderate; the full combination is unpublished | Yes | COLM 2027 or EMNLP 2027 Findings; TMLR as a safe fallback |
| Current project plus hard tier and frontier black-box baseline | Moderate, with a stronger evaluation | Yes; adds about $10 to $150 | Best odds at COLM 2027 and EMNLP 2027; TMLR fallback unchanged |

**I should run the third row.** Its pitch stays the one from the 11 December check: a controlled study of when a certified decline-to-answer system breaks under shift, and whether reward training changes that. The hard tier turns "under shift" into 2 shifts (topic and difficulty) and makes the frontier baseline meaningful rather than decorative. Venue dates are unchanged from the novelty check: COLM 2027 about late March (projected), EMNLP 2027 via the May ARR cycle (projected), TMLR rolling.

The pivot asked how to beat frontier models at SQL. The better question for my budget is the one I already hold: when a model says "I'm sure", can I certify it, and does that certificate survive a harder or different database?

## Sources checked

- ReViSQL: https://arxiv.org/abs/2603.20004
- Arctic-Text2SQL-R1: https://arxiv.org/html/2505.20315v2 ; https://www.snowflake.com/en/blog/engineering/arctic-text2sql-r1-sql-generation-benchmark/
- BIRD-Interact: https://arxiv.org/abs/2510.05318 ; https://bird-interact.github.io/
- Spider 2.0: https://spider2-sql.github.io/ ; secondary tracker https://www.nl2sql.ai/news/genloop-spider2-snow-9670-method-disclosure-gap (UNVERIFIED)
- SQL-Trail: https://arxiv.org/html/2601.17699
- Teacher-guided curriculum: https://arxiv.org/pdf/2609.13997
- Grain-aware fan-out: https://arxiv.org/html/2611.29009v2
- Claude OpenAI compatibility (logprobs ignored): https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk
- OpenAI fine-tuning wind-down: https://developers.openai.com/api/docs/guides/model-optimization
- OpenAI logprobs by model (secondary): https://ai-sdk.dev/providers/ai-sdk-providers/openai
- Gemini 3+ logprobs (secondary): https://github.com/BerriAI/litellm/pull/31642
- Gemini tuning: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning
- Know When to Abstain: https://arxiv.org/abs/2611.31190
- Feasibility of error budgets: https://arxiv.org/abs/2606.29054
