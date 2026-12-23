# Experiment spec: every choice and why

Ask a 2-billion-parameter model "which clinics ran more than 50 screenings in 2023?" and it writes a query. Ask it "which clinic performs best?", which the database cannot settle, and it writes a query for that too. In my untrained test drive, Qwen3.5-2B declined 1 of the 14 questions it should have declined and answered only 20 of 36 answerable questions correctly ([results/zero_shot_test_drive.md](../results/zero_shot_test_drive.md)). Nothing in its output says which answers to trust.

I am measuring how far reward training can push a small open model's reliability on text-to-SQL: answering correctly, or declining when it should. Reliability here is TrustSQL's Reliability Score RS(c) ([arXiv:2403.15879](https://arxiv.org/abs/2403.15879)): +1 for a right answer or a right decline, 0 for declining a question that had an answer, and −c for a wrong answer, where the penalty c says how much a wrong answer costs. The question has 2 halves. How far does GRPO, a reward-training method, lift RS(c) for Qwen3.5 at 0.8B, 2B, and 4B parameters? And does the trained model beat frontier models (GPT, Claude, Gemini) on the same score?

The headline chart plots RS(c) across hill-climbing rounds; each round trains the model, finds the question types it still fails, and adds harder ones. It has one line per trained size, plus flat lines for the frontier models and for declining everything, at several values of c. The Learn-then-Test certificate, a statistical cap on the error rate among answered questions, and the topic-shift test stay: they are the final check on the trained models rather than the headline.

Plain SQL accuracy is a race between labs. ReViSQL fine-tunes a 235-billion-parameter model to 92.96% on an expert-checked BIRD set ([arXiv:2603.20004](https://arxiv.org/abs/2603.20004)), while the best small RL-trained models still get 33 to 46% of BIRD dev wrong (54 to 67% execution accuracy: [SQL-R1](https://arxiv.org/abs/2504.08600), [SLM-SQL](https://arxiv.org/abs/2507.22478)). Declining is where frontier models are weak: by default they flag only 26 to 49% of flawed SQL questions ([PremiseSQL](https://arxiv.org/abs/2610.22158)), reasoning training cuts declining by about 24% on average ([AbstentionBench](https://arxiv.org/abs/2506.09038)), and no 2026 frontier model has published RS(c) numbers. A small budget cannot reach the accuracy race; it can reach that gap.

This document lists every explicit choice in that experiment: what I picked, what I rejected, why, and the paper or measurement behind it. Each choice carries a status:

- **Built:** the code exists and its tests pass.
- **Settled:** decided, but the code comes in a later phase.
- **Default (Dn):** an open decision with a fallback, so no step waits on it; the plan names the step that settles it.

The step-by-step plan is [plan.md](../plan.md); the dated decision log is [results/decisions.md](../../results/decisions.md); the original literature search, with every paper it found, is [REPORT.md](REPORT.md). The 2026-12-13 direction rests on 4 reports in [reports/](../../reports/): the novelty check of [11 December](../reports/Abstain%20SQL%20novelty%20check.md) and, from 13 December, [hill-climbing novelty](../reports/Hill%20climbing%20reliability%20novelty.md), [frontier versus small models](../reports/Frontier%20versus%20small%20model.md), and [open-weight frontier models](../reports/Open%20weight%20frontier%20models.md). Links in the text go straight to each paper; the full entries are in [References](#references).

## Contents

1. [The claim and what makes it new](#1-the-claim-and-what-makes-it-new)
2. [Model and training](#2-model-and-training)
3. [The reward and the answer format](#3-the-reward-and-the-answer-format)
4. [Training data](#4-training-data)
5. [Hill-climbing rounds and the difficulty filter](#5-hill-climbing-rounds-and-the-difficulty-filter)
6. [What "correct" means](#6-what-correct-means)
7. [Splits](#7-splits)
8. [Metrics](#8-metrics)
9. [The guarantee](#9-the-guarantee)
10. [The shift experiment](#10-the-shift-experiment)
11. [Baselines and outside benchmarks](#11-baselines-and-outside-benchmarks)
12. [Statistics](#12-statistics)
13. [Budget](#13-budget)
14. [Open decisions](#14-open-decisions)
15. [Known limits](#15-known-limits)
16. [References](#references)

## At a glance

| Area | Choice | Main reason | Status |
|---|---|---|---|
| Question | How far reward training lifts a small open model's reliability, RS(c), and whether it beats GPT, Claude, and Gemini | Frontier models flag few flawed SQL questions and publish no RS(c); plain accuracy is a lab race | Settled |
| Headline chart | RS(c) across hill-climbing rounds for 0.8B, 2B, and 4B, with flat lines for frontier models and for declining everything, at several c | A trained model must clear both bars: at a high penalty, declining everything already beats most models | Settled |
| Claim | A combination with careful measurement, not a new method | Every piece has an owner; nobody has published or released the combination | Settled; rechecked at gate G5 |
| Models | Train Qwen3.5-0.8B, 2B (main), and 4B; 9B as an untrained reference; SmolLM3-3B as the 2B's fallback | The 2B has room to improve on both answering and declining; the 9B is near the ceiling; larger sizes cost too much | Settled (D5 covers the fallback) |
| Thinking | Off: the JSON answer only, for every trained size | With thinking on, the 2B ran out of room on 78% of questions at 4,096 tokens and got 22% of answerable questions right, against 56% with it off | Settled 2026-12-13 (D2) |
| Training | GRPO in TRL, with LoRA and vLLM on 1 GPU | The standard method for RL text-to-SQL; fits a $30–50 budget | Settled; versions pinned; TRL and PEFT upgrade due before training (2026-12-13) |
| Reward | +1 right, 0 for declining, −c wrong, with c of 0.5, 1, and 4 | The simplest reward is the hardest to game; c sets how sure the model must be before it answers | Settled |
| Hill-climbing | A difficulty filter, then up to 3 rounds of harder template families aimed at the failures found on dev | A question every sample gets right, or every sample gets wrong, teaches GRPO nothing | Settled; D10 open |
| Answer format | One JSON object: `sql`, `abstain`, `reason` | A new vocabulary token would cost memory and break the LoRA tooling | Built |
| Training data | Synthetic: 480 database designs, 13,440 questions | The only way to get questions to decline for training, free of benchmark leakage | Built |
| Correctness | The answer must match the gold answer on all 5 filled copies, under 7 written comparison rules | A wrong query can match 1 database by luck | Built: `checker/testsuite.py` |
| Mix | About 70% answerable, 30% to decline | More declines teach the model to decline everything | Built: 71.4% |
| Splits | Whole topics go to one split; the energy family is held out of all of them | Designs within a topic are near-copies; energy is farthest from every outside test set | Built: 4,480 train, 2,240 each for dev, calibration, test, and held out |
| Metrics | TrustSQL's RS(c) first; then coverage, error rate on answered questions, the risk–coverage curve, AURC | RS(c) is the score the headline compares; the rest show how a model earns it | Built |
| Baselines | Declining everything; the untrained sizes; accuracy-only GRPO plus a cutoff; 3 frontier models; the Halo 4B model; BAR-SQL if its weights exist | Each answers one question a reviewer will ask | Settled |
| Outside tests | TrustSQL, EHRSQL, and ABISS for reliability; BIRD dev for plain accuracy | My own templates must not be the only test | Settled |
| Guarantee | Learn-then-Test, error cap α of 0.05, 0.1, and 0.2, failure chance δ of 0.05; the final check on trained models | It bounds the error rate on answered questions; conformal risk control does not | Settled: Phase 8 |
| Confidence signal | Whichever candidate scores the lowest AURC on the dev split | Choosing on calibration data would void the guarantee | Default (D3) |
| Shift test | Calibrate on one subject family, test on another; a final check | The guarantee assumes no shift; nobody has measured this for SQL | Settled: Phase 9 |
| Statistics | Bootstrap intervals over questions and seeds; paired comparisons; at least 3 seeds for the 2B | Decline behavior differs a lot between RL runs that differ only in seed | Built |
| Budget | $30–50 cash as the core; about $30–60 more for 3 frontier baselines; GPU time mostly inside Modal's $30 monthly credit | Every figure is an estimate until the smoke test | Settled; about $1.05 of Modal credit and $0 cash spent |

---

## 1. The claim and what makes it new

**Choice.** The paper claims a combination and its measurements, not a new method. The combination: reward training (RL, training a model by rewarding good outputs) of small open models directly on RS(c), with a real penalty for wrong SQL; that penalty swept across 0.8B, 2B, and 4B; failure-targeted rounds of template questions, including questions to decline; a comparison against current GPT, Claude, and Gemini models and against declining everything; and a Learn-then-Test certificate on the trained models at the end.

**Why.** On 2026-12-13, 6 searches swept arXiv, GitHub, Hugging Face, OpenReview, and the 2026 conference proceedings ([hill-climbing novelty report](../reports/Hill%20climbing%20reliability%20novelty.md)). Nobody has published or released this plan. Every piece exists somewhere on its own, so the paper claims the combination, cites the pieces, and runs the comparisons that only the combination can answer.

**What is still open** (2026-12-13):

| Claim | Status | Closest prior work |
|---|---|---|
| Reward training on RS(c), with a real penalty for wrong SQL | Open | BAR-SQL gives wrong SQL partial credit; the ABSTRAIN-SQL repo scores it 0.3 |
| A penalty sweep across 0.8B, 2B, and 4B | Open | Abstention as an Action sweeps penalties, but on trivia at 1.5B and 7B |
| Beating current GPT, Claude, and Gemini on penalized reliability | Open | No 2026 frontier model has published RS(c) numbers |
| Failure-targeted rounds of template questions aimed at decline types | Open as a combination | SwS (math) and COAL-SQL (SQL, no declining) run failure loops |
| The largest training set with decline labels | Open | The next largest has 5,199 rows on 1 hospital database |
| A Learn-then-Test certificate on a reward-trained SQL model | Open | 3 GitHub repos and Know When to Abstain certify untrained models |

**What is taken.** A reviewer can cite a paper against each of these, so I do not claim them:

- **The failure-driven loop as a method.** SwS ([arXiv:2506.08989](https://arxiv.org/abs/2506.08989)) named weakness-driven problem generation for math; COAL-SQL ([arXiv:2609.20842](https://arxiv.org/abs/2609.20842)) runs GRPO on SQL with extra practice on failed questions, but with LLM-written questions and no decline option. Section 5.3 covers the rest of the loop's prior work. I expect a reviewer to call the plan "BAR-SQL's templates plus COAL-SQL's failure loop".
- **"A small model beats frontier models at declining SQL", in a narrow form.** BAR-SQL's 1.7B model scored 91.48% against 48.02% for Claude 4.5 Sonnet and 46.01% for GPT-5, but on its own benchmark, built by the same pipeline as its training data, with no penalty for wrong answers ([arXiv:2601.10318](https://arxiv.org/abs/2601.10318)). In the 2024 EHRSQL shared task, the winning team's fine-tuned Flan-T5-base, about 250 million parameters, scored +70.94 at a penalty of 10, while GPT-4-Turbo prompted with 4 examples scored −301.22 ([PLUQ, arXiv:2405.11162](https://arxiv.org/pdf/2405.11162)).
- **Grading on hidden database copies inside the reward.** Rai et al. ([arXiv:2611.34363](https://arxiv.org/abs/2611.34363)) do it, without declining; my 5-copy check is infrastructure, not a contribution.
- **Program-built SQL templates for reward training.** RingSQL ([arXiv:2601.05451](https://arxiv.org/abs/2601.05451)) has them, without unanswerable questions.
- **A public SQL model trained to decline.** A Qwen3-4B entry in the Halo competition, a December 2026 post-training contest ([Hugging Face](https://huggingface.co/Akisayo/halo-ehrsql-null2-lora), 6 December 2026), answers or declines on 1 hospital database, learned by copying labeled answers rather than by reward training.
- **Older claims, gone by 2026-12-11** ([novelty check](../reports/Abstain%20SQL%20novelty%20check.md)): the first certified error cap for text-to-SQL ([Know When to Abstain, arXiv:2611.31190](https://arxiv.org/abs/2611.31190)); the first "train with RL, then certify on log-probability", done in math on Qwen3.5-4B ([Tail-CRC, arXiv:2611.31065](https://arxiv.org/abs/2611.31065)); the first +1 / 0 / −c reward with a penalty sweep ([Reinforced Hesitation, arXiv:2511.11500](https://arxiv.org/abs/2511.11500); [arXiv:2608.00301](https://arxiv.org/abs/2608.00301)); and the first RL declining in text-to-SQL (BAR-SQL).

**The 3 threats to watch.**

1. **The "Know When to Abstain" group.** Its certificate paper ([arXiv:2611.31190](https://arxiv.org/abs/2611.31190)) and FINCH 2.0 ([arXiv:2612.14463](https://arxiv.org/abs/2612.14463)), a benchmark of 13,024 finance conversations where each turn must be answered, clarified, or refused, are both ICLR 2027 submissions. Training a model is their natural next paper. My public GitHub repo already describes the full method, and only a dated preprint stakes the claim.
2. **RLEC** ([OpenReview](https://openreview.net/forum?id=MTghgiQ5iK), an ICLR 2027 submission) argues a fixed wrong-answer penalty is the wrong knob and trains models to meet a confidence target given in the prompt instead. Section 3.5 answers why I sweep c.
3. **"Failure Disclosure Is Unstable Under RL"** ([OpenReview](https://openreview.net/forum?id=uYoWwqqa1f), an ICLR 2027 submission) shows that repeated reward-training runs can differ a lot in whether the model admits failure. I report decline rates across several seeds (section 12).

TAPS ([arXiv:2610.16318](https://arxiv.org/abs/2610.16318)) also contests the premise: on factual questions, a confidence cutoff after plain accuracy training beat 3 abstention-training methods by 1.5 to 9.4 points of average error. The cutoff baseline in section 11.1 exists to answer it.

**What the paper must show to be publishable.**

- **Beat 2 bars, not 1:** the frontier models and declining everything, at several values of c. At a penalty of 10, declining everything already beats almost every model in the 2024 TrustSQL and Sentinel tests, so beating GPT alone proves little.
- **Test outside my own templates:** TrustSQL, EHRSQL, and ABISS (section 11.2). BAR-SQL's weakness is testing only on its own pipeline; mine must not share it.
- **Several seeds per setting,** with the spread reported.
- **Ablations:** rounds against no rounds; template-built against LLM-written questions inside the same loop; the penalty sweep; `scale_rewards` on and off.
- **A result only the combination can show.** 3 candidates: whether aiming rounds at decline templates helps, given AWA-RL's finding that plain rewards give unanswerable questions little signal; whether correct-by-construction answers beat LLM-written ones in the loop; and whether gains survive held-out topics and real benchmarks or the model just learns the templates.

**Timing.** I post an arXiv preprint as soon as the first round beats the baselines. Venues in order: COLM 2027 (deadline about late March, unconfirmed), ACL 2027 workshops (25 April 2027), EMNLP 2027 through ARR, ACL's shared review system (about late May), and the journal TMLR as the fallback, since it does not require novelty.

**History.** The 2026-11-04 search found every pair of 3 ingredients (RL, an explicit reward for declining, and risk–coverage evaluation, which plots the error rate among answered questions against the share answered) but no paper with all 3 at 4B or under in text-to-SQL ([REPORT.md, Part 2](REPORT.md#part-2-related-work-and-the-novelty-table)). Its nearest papers were BAR-SQL, Reinforced Hesitation, RLSR ([arXiv:2607.03528](https://arxiv.org/abs/2607.03528)), and Rewarding Intellectual Humility ([arXiv:2601.20126](https://arxiv.org/abs/2601.20126)). The 2026-12-11 check found the certificate and the shift test partly taken and proposed a measurement-study framing. The 2026-12-13 verdict above replaces both.

**Limit.** The 2026-12-13 sweep took about 10 minutes per search, and 2026 arXiv volume is high; I read the ICLR 2027 entries' abstracts, not their PDFs. Gate G5 reruns the search before submission (plan step 14.1).

**Status:** settled 2026-12-13.

---

## 2. Model and training

### 2.1 Train Qwen3.5 0.8B, 2B, and 4B; keep the 9B untrained

**Choice.** I train 3 sizes of one family: Qwen3.5-0.8B, Qwen3.5-2B ([model card](https://huggingface.co/Qwen/Qwen3.5-2B)), the main model, and Qwen3.5-4B ([model card](https://huggingface.co/Qwen/Qwen3.5-4B)). Qwen3.5-9B stays an untrained reference. SmolLM3-3B ([model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)) stays the fallback if the 2B fails the smoke test. I rejected Gemma 4 E2B as a control: it has 2.3B effective parameters but 5.1B in memory, so it trains like a 5B model.

**Why these sizes.** The step 3.2 test drive ran the 4 untrained sizes on 50 dev questions with thinking off ([results/zero_shot_test_drive.md](../results/zero_shot_test_drive.md)). The 0.8B and 2B got 47% and 56% of answerable questions right and declined 7% of the questions they should have declined. The 4B and 9B both got 94% right and declined 71% and 100%. So the 2B has room to improve on both answering and declining, which makes it the main model. The 0.8B tests whether reward training can teach declining to a model that almost never declines. The 4B tests the top of the affordable range. The 9B answered 34 of 36 answerable questions right and declined all 14 it should, so it shows the ceiling on the current data rather than a training target. These rates come from 50 questions, so the 9B's true miss rate could sit anywhere from under 1% to about 19%; step 3.3 reruns the 4 sizes on at least 200 dev questions, balanced across SQL types, before any training.

All 4 sizes share one architecture, tokenizer, license (Apache 2.0), and thinking switch, so size is the only thing that changes. A 2B model trains on one rented GPU for a few dollars per run and is newer than every contamination study the search found. Its risk is tooling: it is a hybrid multimodal architecture, and its card warns that the 2B size is more prone to thinking loops. The smoke test (Phase 5) checks that risk first, and a failure switches the project to SmolLM3-3B the same day.

**Rejected: larger open models.** The cost rules them out ([open-weight report](../reports/Open%20weight%20frontier%20models.md); every figure an estimate at my settings). On my Modal setup the realistic ceiling is about 35 billion parameters: the dense Qwen3.5-27B would cost about $10 to $30 a run, and Qwen3.5-35B-A3B, a mixture-of-experts model that runs only 3 billion parameters per word, about $15 to $35. The 397B costs about $134 to $277 a run on Tinker, a hosted trainer, and the 1 to 2.8 trillion parameter models about $100 to $620 a run, each needing a rewritten training loop. Against a $30–50 budget, the 27B is an optional extension only if a compute grant arrives. Size also does not buy declining: in PremiseSQL, Qwen3.5-397B was the worst of 16 models at declining flawed questions, and the 35B spotted flaws better than the 122B or 397B ([arXiv:2610.22158](https://arxiv.org/abs/2610.22158)).

**Rejected: closed frontier models as the trained model** ([frontier report](../reports/Frontier%20versus%20small%20model.md)). 3 reasons:

- **They can barely be fine-tuned.** OpenAI's self-serve fine-tuning closes on 15 December 2026, and its only reinforcement fine-tuning model, o4-mini, shut down on 23 October 2026 ([OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)). No current Claude model can be fine-tuned. Gemini 3.5 Flash and 3.1 Flash-Lite accept a custom grader only in preview ([Gemini reinforcement tuning](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning)), at about $76 to $610 for one pass over 4,000 questions, depending on whether sampled answers are billed.
- **The strongest give no log-probabilities,** the model's own probability for each word it wrote, which the certificate needs (section 9.2). Claude's OpenAI-compatible endpoint lists them as "Always empty" ([Anthropic docs](https://platform.claude.com/docs/en/api/openai-sdk)); Gemini 3.x and 4 do not return them ([Google forum](https://discuss.ai.google.dev/t/logprobs-turned-off-without-notice-for-gemini-4-hydrogen-argon-carbon-and-neon/203009)); OpenAI returns them only with reasoning off, according to third-party reports not yet confirmed on an OpenAI page (UNVERIFIED).
- **Their terms forbid training on their outputs.** OpenAI, Anthropic, and Google forbid using outputs to train competing models; DeepSeek allows it ([DeepSeek terms](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html)).

So frontier models appear only as baselines (section 11.1), never as the trained model, a judge, or an answer writer.

**Status:** settled 2026-12-13 for the size ladder; the 2B against SmolLM3-3B stays default D5, settled at step 5.5. The 2B, SmolLM3-3B, and Gemma 4 E2B load under the pinned versions ([results/models.md](../../results/models.md)), and step 3.2 ran all 4 Qwen3.5 sizes.

### 2.2 GRPO as the training algorithm

**Choice.** GRPO (Group Relative Policy Optimization), introduced in DeepSeekMath ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). It samples a group of answers to each question and reinforces the ones that score above the group's average.

**Why.** Scoring answers against their own group removes the separate value network that older RL methods train, which saves memory on one GPU. It needs only a reward that can be checked, here by running the SQL, rather than a learned judge. Nearly every recent RL text-to-SQL system uses it, including Arctic-Text2SQL-R1 ([arXiv:2505.20315](https://arxiv.org/abs/2505.20315)) and SQL-R1 ([arXiv:2504.08600](https://arxiv.org/abs/2504.08600)), so results stay comparable.

**Status:** settled.

### 2.3 TRL with LoRA and vLLM on one GPU

**Choice.** TRL's GRPOTrainer ([docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)); LoRA ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)), which trains a small add-on instead of every weight, at rank 16; and vLLM ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)), a fast text-generation engine, sharing the training GPU ("colocate").

**Rejected.** Unsloth: its own [guide](https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide) says to turn off its built-in vLLM for Qwen3.5, which removes its main speed advantage. The `verifiers` library: its training API was replaced twice in one year, and its Qwen3.5 support is unverified.

**Why.** TRL accepts async reward functions, so one slow SQL query cannot stall a whole group of answers. LoRA cuts memory and cost. I pinned TRL 1.19.0, vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, and PEFT 0.22.0 in one lock file, so the laptop and the GPU run identical code. The first pins (2026-11-04) were TRL 1.17.1 and PEFT 0.21.2; I moved both up on 2026-12-14 for the fix below.

**2 library bugs to fix before any training** (2026-12-13; [open-weight report](../reports/Open%20weight%20frontier%20models.md)):

- **TRL 1.17.1 slowly shifts the frozen weights.** At every copy of the model into vLLM, it merges the LoRA add-on into the base weights and un-merges it again, and that round trip drifts the weights that should stay frozen (TRL issue #7423). TRL 1.19.0 fixed it by merging into a separate copy ([PR #8269](https://github.com/huggingface/trl/pull/8269)). I upgraded to TRL 1.19.0 and PEFT 0.22.0 on 2026-12-14.
- **vLLM 0.32.0 silently ignores LoRA add-ons on dense Qwen3.5 models** ([issue #49354](https://github.com/vllm-project/vllm/issues/49354), fixed after 0.32.1rc0), so a trained model would answer exactly like the untrained one. Until I upgrade vLLM, and only if the new TRL accepts it, I merge the add-on into the model before every evaluation.

The upgrade must keep every pin compatible with every other, so I recheck the lock file and rerun CI after it.

**Status:** settled; versions pinned and tested on CI; the upgrade is due before step 5.2 (2026-12-13).

### 2.4 Loss settings

**Choice.** `loss_type="dr_grpo"` with `scale_rewards=False`; no KL penalty (β = 0); 8 answers per question; learning rate about 1e-6; clip 0.2; answers capped at 1,024 tokens, raised toward 2,048 only if many hit the cap; answers cut off by the cap left out of the loss.

**Why.**

- Dr. GRPO ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) showed that GRPO's division by answer length and by the reward's spread biases answer length; this setting removes both. Removing the division by the spread also keeps the 3 penalties distinct (section 3.5).
- β = 0 skips the frozen reference copy of the model, which saves memory. If outputs degenerate, I add Arctic's β of 1e-3.
- A group of 8 matches SQL-R1 and TRL's default; Arctic found no gain beyond 16.
- I chose 1,024 tokens while the model might still reason before its SQL, for which TRL's default of 512 is too short; Qwen3.5-2B's tendency to loop argues for a hard cap. With thinking off (section 2.6), the 2B's answers averaged 132 tokens in the test drive, so the 1,024 cap should rarely bind.

**Status:** settled; applied at step 4.3.

### 2.5 Run length

**Choice.** 300 training steps; 500 if the reward is still flat at step 300.

**Why.** Unsloth's guidance expects no reward movement before about 300 steps, and comparable projects trained for 200 to 450. At 8 questions per step, 300 steps cover 2,400 questions.

**Status:** default (D6), settled at step 6.3.

### 2.6 Thinking off, set by hand

**Choice.** Thinking, where the model reasons out loud before answering, is off for every trained model: the model writes the JSON answer only (settled 2026-12-13, decision D2). Every model's thinking switch is still set on purpose, the same way in training and evaluation.

**Why set by hand.** The defaults disagree: SmolLM3-3B thinks by default; Qwen3.5-0.8B and 2B do not; the 9B and larger do. A default left alone could differ between training and evaluation without anyone noticing.

**Why off.** The step 3.2 test drive ran every size both ways on the same 50 dev questions ([results/zero_shot_test_drive.md](../results/zero_shot_test_drive.md)):

- **At a 1,024-token cap, thinking broke both small sizes.** No 0.8B or 2B answer finished its reasoning, so neither produced a single answer. The 0.8B mostly looped (30 of 50 answers stuck repeating); the 2B spent its budget re-reading the output instructions and never closed its thinking block.
- **4 times the room did not rescue the 2B.** At 4,096 tokens it still ran out of room on 39 of 50 questions (78%). It got 8 of 36 answerable questions right (22%), against 20 of 36 (56%) with thinking off, and used about 29 times as many tokens per answer (3,788 against 132 on average). Training samples 8 answers per question, so every step would run roughly 29 times slower for a worse score.
- **The format is not the problem.** With thinking off, at least 90% of answers at every size parse as the required JSON.

The 4B declined more with thinking on (13 of 14 against 10 of 14), but one setting across the trained sizes keeps the ladder comparable, and that gap is something training can close. Thinking off also sets aside a reviewer's question whether reasoning undoes trained declining ([arXiv:2612.13306](https://arxiv.org/abs/2612.13306)).

**Status:** built. `data/generator/prompt.py` refuses to render a prompt without the switch. D2 settled at step 3.2 on 2026-12-13: thinking off.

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

**Why it matters more now** (2026-12-13). RS(c) is the headline score, so training on it directly means the model is rewarded for exactly what the chart measures. The +1 also answers a known failure: AWA-RL ([arXiv:2607.10738](https://arxiv.org/abs/2607.10738)) found that plain right-or-wrong rewards give unanswerable questions no learning signal, and a reward of its own for a right decline is the fix that paper points to. It does not solve the cold start: a model that never declines gets no +1 to reinforce (section 5.1).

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

**Status:** built, with tests for every rule ([results/decisions.md](../../results/decisions.md#how-checkeranswerpy-reads-a-models-answer-2026-12-01)). The plan revisits the `reason` rule at step 4.1.

### 3.5 Proving the 3 penalties stay distinct

**Choice** (added 2026-12-13). c keeps its 3 values: 0.5, 1, and 4. For each c, every run logs:

- the decline rate on answerable questions and on questions to decline;
- the share of groups in which all 8 answers decline.

One extra 2B run at c = 4 switches the division by the reward's spread back on (`scale_rewards=True`), with everything else unchanged.

**Why: the collapse law.** "Abstention as an Action" ([arXiv:2608.00301](https://arxiv.org/abs/2608.00301)) proves that standard GRPO can erase the penalty. Standard GRPO subtracts each group's average reward and then divides by the group's spread. In what the paper calls the sparse-answer regime, where a group of samples holds at most 1 real answer, the division gives that lone answer a push of fixed size whose direction depends only on right or wrong. c drops out, and the learned cutoff moves to 50% confidence whatever c was set to. The paper treats mean-only methods, which subtract the average but never divide, as keeping the designed penalty, and names Dr. GRPO among them. My setting `scale_rewards=False` removes exactly that division (section 2.4), so the theory predicts 3 distinct cutoffs: answer when at least 33% sure at c = 0.5, 50% at c = 1, and 80% at c = 4.

That prediction comes from the paper's formulas; I found no language-model run of a mean-only method in it. The extra run tests it. If that run's cutoff slides toward even odds while my main runs stay apart, I have the first SQL test of the collapse law and a direct answer to anyone who cites it against me.

**Why the all-decline share.** The paper's second failure does not depend on the division. Once all 8 samples for a question decline, they all earn 0, the group teaches nothing, and with no KL penalty (β = 0), the term that would pull the model back toward its original behavior, nothing pulls it back toward answering. The risk is highest for the 0.8B at c = 4. A rising all-decline share is the alarm for it.

**Why sweep c rather than a confidence target.** RLEC ([OpenReview](https://openreview.net/forum?id=MTghgiQ5iK), an ICLR 2027 submission) argues that a fixed wrong-answer penalty is the wrong knob: it trains one model to hit a confidence target p given in the prompt, and shows the fixed penalty needed for a target blows up as p nears 1. I sweep c for 3 reasons:

- c is the knob the evaluation uses. RS(c) is defined by it, and TrustSQL and EHRSQL publish results at fixed penalties, so a model trained at c answers the question those benchmarks ask.
- Each c is a confidence target already: c ÷ (1 + c) is the cutoff where answering starts to pay (Chow's threshold), so 3 values of c are 3 targets.
- My largest target is 80%, far from the region near 100% where RLEC says the penalty blows up.

A target-conditioned variant stays an extension. I read RLEC's abstract only; its exact reward and model sizes are unchecked.

**Status:** settled 2026-12-13; [plan.md](../plan.md) names the steps that add the logging and the extra run.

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

**Update, 2026-12-13.** Step 3.2 found the questions too easy for the 4B and 9B, but the cause was the SQL shapes, not the schemas: no deep joins, window functions, or NULL handling (section 5.2). The fix is harder template families on the same table lists, inside the hill-climbing rounds, so LLM-designed schemas stay rejected for now.

**Status:** built.

### 4.3 6 families, 60 topics, 480 designs

**Choice.** 6 subject families (healthcare; finance; logistics and transport; retail and consumer; energy and natural resources; media and entertainment), 10 topics each, 8 database designs per topic. Topic names start from Gretel's synthetic text-to-SQL topic list ([Hugging Face](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)), used only as a checklist for variety.

**Why.**

- **Families feed the shift experiment.** Calibrating on one family and testing on another gives 30 ordered pairs. The families differ in vocabulary and table shapes, and energy and natural resources resembles no outside test database, which makes it the natural family to hold out.
- **Topics are the real sample size.** I split whole topics into train, dev, calibration, and test (section 7), so the number of topics, not designs or questions, sets how honest the test is. 25 topics split 4 ways left about 5 for testing, so I raised the count to 60.
- **Every table list allows at least 20 distinct designs,** so 8 per topic never repeat. A counter found one early list allowed only 6.

**Status:** built.

### 4.4 5 filled copies of every design, 20 for grading

**Choice.** Each design is filled 5 times with different made-up rows: 2,400 SQLite databases, 3 to 300 rows per table. A model's answer counts as correct only if it matches the gold answer on all 5 copies.

**Why.** On one database, a wrong query can return the right rows by coincidence. Test-suite accuracy ([Zhong et al., 2020](https://arxiv.org/abs/2010.02840)) runs both queries on several differently filled databases so a coincidence cannot survive; it is Spider's official metric. BIRD's harness uses one database. 5 copies is the top of the plan's range of 3 to 5, and small tables keep checking fast: about 2,800 answers per second with 8 worker processes on the laptop ([results/checker_speed.md](../../results/checker_speed.md)).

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

**Why.** The experiment compares training methods, so the prompt must not change alongside them. RL adapts a model to its training prompt, so exact wording matters far less after training than before; untrained baselines, by contrast, depend entirely on their prompt, so they get 2 or 3 wordings each and keep their best (step 10.5). Frontier models get 2 fixed wordings, prompted normally and told to check the question for flaws, and I report both (section 11.1). The trained model is retested on 2 reworded prompts (step 11.4). Every prompt choice is made on the dev split, never on calibration or test data.

**Status:** built; frozen at step 3.2. Step 3.2 found at least 90% of answers parse at every size with thinking off, so the prompt needed no rewording.

### 4.10 The answer audit

**Choice.** Before any training, I checked that the gold answers are right in 3 ways ([results/answer_audit.md](../results/answer_audit.md)):

- **Blind rewrite.** 4 independent writers saw only the schema and the question for 200 random answerable questions and wrote their own SQL. All 200 matched the gold on all 5 copies. With 200 of 200 correct, the rule of three ([Hanley and Lippman-Hand, 1983](https://doi.org/10.1001/jama.1983.03330370053031)) bounds the gold error rate at about 1.5% with 95% confidence.
- **Template review.** A reviewer read 2 examples of each of the 46 templates: 69 passed, 23 had awkward wording, 0 were wrong. Every question to decline really should be declined.
- **Planted mistakes.** I broke every gold query one way at a time and counted how often the 5 copies exposed it (section 4.6).

**Limit.** The blind writers and reviewer were AI models, not people. The write-up should add a human hand check of a random sample, with its counts.

**Status:** built.

---

## 5. Hill-climbing rounds and the difficulty filter

Each model climbs in rounds, and each round's new questions aim at what the last round still got wrong.

### 5.1 The difficulty filter

**Choice.** Before round 0, I sample 8 answers per training question from the untrained 2B and keep the answerable questions it solves some of the time but not all of the time. I keep every question to decline, whatever the samples did.

**Why.** GRPO learns only from groups whose answers earn different rewards. If every sample gets a question right, or every sample gets it wrong, every answer's advantage (its reward minus the group average) is 0, so the question takes a training slot and teaches nothing. DAPO's dynamic sampling ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) drops such questions during training; SQL-Trail ([arXiv:2601.17699](https://arxiv.org/html/2601.17699)) keeps only questions where some but not all of 6 samples succeed. The waste is large in practice: MagicBeanStalk ([arXiv:2610.12659](https://arxiv.org/abs/2610.12659)) found about 88% of a pooled open math corpus was always solved or always failed by a fixed model. The 2B sits in the useful zone, with 56% of answerable questions right in the test drive.

**Why keep every question to decline.** A right decline earns its own +1, so one declining sample in a group already gives signal. Filtering them by the untrained 2B would drop almost all of them, since it declined 1 of 14 in the test drive, and declining is the behavior training must teach.

**The cold-start risk.** Reward training cannot reinforce a choice the model never makes. A 2026 study found that a released 3D point-cloud model rarely abstained, so GRPO had nothing to reinforce unless training started from a checkpoint that already declined sometimes ([arXiv:2612.00442](https://arxiv.org/abs/2612.00442)). The 0.8B declined 1 of 14 in the test drive, so I check early whether any of its samples decline at all; the decline-rate logs (section 3.5) show it in the first steps.

**Status:** settled 2026-12-13.

### 5.2 The rounds

**Choice.** Round 0 trains on the filtered data. After each round, I:

1. evaluate on dev;
2. break the failures down by template and by kind of question;
3. add harder template families aimed at those failures;
4. retrain, from the last checkpoint or from scratch (decision D10, settled in round 1).

I run up to 3 rounds. The harder answerable families come from the failure analysis:

- 2 join routes to the same table;
- 3-step join chains;
- averages of counts;
- top 1 per group;
- running totals;
- days between dates;
- grouping by month;
- fractions, written to avoid integer division (in SQLite, 7 / 2 is 3);
- "both" and "neither" questions.

2 new decline types join them: asking for a time of day when only dates are stored, and asking to connect tables that have no link. NULL-aware questions, about SQL's empty value, need the filler to write NULLs first, so they come later and are optional.

**Why these families.** The failure analysis of the test drive found why the current data is easy ([frontier report](../reports/Frontier%20versus%20small%20model.md)). Only 2.5% of answerable questions chain 2 joins, and none go deeper. There are no window functions (ranks, running totals), no LEFT JOIN, no NULL handling, no CASE, and no UNION. The "hard" label does not predict difficulty: the 4B got all 11 "hard" questions right. The analysis also found one accidental trap, a question with 2 join routes to the same table, which 3 of 4 runs by the larger models got wrong although the reference query was right. No failure came from a wrong reference query.

**Rules.** Every new family stays correct by construction: the SQL comes first, and the gold answer comes from running it (section 4.5). Each new question must pass the keep rules (section 4.6) and the planted-mistake checks (section 4.10) before it enters training. Failures are read on dev only; no round looks at calibration, test, or held-out questions, so the certificate and the reported scores stay clean.

**Why templates rather than LLM-written questions.** The gold stays correct by construction. LLM-written gold is often wrong: expert audits find 34% to 66% of the gold SQL in BIRD and Spider 2.0 wrong, and COAL-SQL's own LLM judge passed only 84.7% of its LLM-written questions. OpenAI, Anthropic, and Google also forbid training on their outputs. Section 5.4 measures the choice directly, with DeepSeek as the LLM writer, since its terms allow training on its outputs.

**Status:** settled 2026-12-13; D10 open.

### 5.3 What is and is not new here

**Taken.** Each piece of the loop has an owner ([curriculum notes](../research_notes/Hill%20climbing%20reliability%20novelty/curriculum.md)):

- **Failure-driven problem synthesis for reward training.** SwS ([arXiv:2506.08989](https://arxiv.org/abs/2506.08989)) finds the math questions a model keeps failing, extracts their concepts, and writes new problems from them, gaining 10.0 points at 7B and 7.7 at 32B. MagicBeanStalk rebuilds hard seed problems tuned to the current model.
- **Choosing training by category.** SEC ([arXiv:2505.14970](https://arxiv.org/abs/2505.14970)) uses a bandit, an algorithm that learns which of several options pays best, to pick which problem category to train on next. It reorders an existing pool; it writes no new questions.
- **Steering a program generator toward what the model can almost do.** Frontier Learning ([arXiv:2609.35426](https://arxiv.org/abs/2609.35426)) searches a generator's settings online during GRPO, outside SQL.
- **Program generators with verifiers and adjustable difficulty.** Reasoning Gym ([arXiv:2505.24760](https://arxiv.org/abs/2505.24760)) has over 100, none for SQL.
- **Failure-driven GRPO for SQL.** COAL-SQL gives failed questions extra supervision and retrieves similar ones from a fixed bank of LLM-written questions; it writes no harder variants and has no decline option.
- **SQL templates for reward training.** RingSQL's templates are static: no failure targeting and no questions to decline.
- **Difficulty filtering.** DAPO and SQL-Trail (section 5.1).

**Open.** The combination: failure-targeted rounds of program templates with correct-by-construction answers, for reward training of answer-or-decline text-to-SQL, with the decline cases themselves built as templates. "The first failure-driven curriculum" or "the first programmatic curriculum for RL" would be false claims.

**Status:** settled 2026-12-13.

### 5.4 Ablations

**Choice.** 4 comparisons on the 2B:

- rounds against no rounds;
- template-built against LLM-written questions inside the same loop, with DeepSeek writing;
- the penalty sweep, c of 0.5, 1, and 4;
- `scale_rewards` on against off (section 3.5).

**Why.** The first 2 test what only the combination can show (section 1); the last 2 test the reward. Without them, a reviewer can credit any gain to the data volume or to the penalty alone.

**Status:** settled 2026-12-13.

---

## 6. What "correct" means

The checker is the correctness oracle: it decides what "right" means, and the guarantee is only as honest as it is. Since 2026-12-13 it also grades every baseline, frontier models included, so every line on the headline chart comes from one oracle.

### 6.1 Match on all 5 copies

**Choice.** An answer earns +1 only if its result matches the gold result on every one of the 5 copies (section 4.4).

**Status:** built. Phase 1 built the copies; `checker/testsuite.py` is the judge that compares an answer with the gold on each one (section 6.2).

### 6.2 How 2 results are compared

**Choice.** The judge runs the answer and the gold query on each of the 5 copies and pays +1 only if the 2 results are equal on all 5. 2 results are equal under 7 rules ([research note](../../research/notes/result_comparison.md#proposal-for-step-22)):

| # | Rule | Why |
|---|---|---|
| 1 | Rows compare as a multiset, a bag of rows: order ignored, repeats counted | A set comparison accepts an answer that drops or adds a repeated row; 225 gold results (2.3%) repeat one |
| 2 | Order counts only when the gold query's outer level ends in `ORDER BY`, read from the query's structure (parenthesis depth, outside strings and comments), never by searching its text | Sorting is part of a "top N" answer and nothing else. Spider's checker searches the text for "order by", which misfires when only a subquery sorts. 1,377 gold queries (14.3%) sort, and Phase 1 rules out ties |
| 3 | Same number of columns, with one exception: an extra column may hold a value the gold query computes in its outer `ORDER BY`, `GROUP BY`, or `HAVING`. Names and column order ignored; one column choice and order must work on all 5 copies | A model may write "total, name" for "name, total", and may show the count it ranked by; any other extra column must not be free, so a model cannot cover 2 readings at once, and a column pairing that fits 1 copy by luck must not count |
| 4 | Numbers compare by value, rounded to 4 decimal places, so 3 equals 3.0 | `COUNT` returns a whole number and `SUM(x) * 1.0` a decimal for the same quantity; the build's own checks compare at 4 places |
| 5 | Text never equals a number ('3' is not 3); text compares exactly, case included | SQLite returns dates and `strftime` years as text, so mixing the 2 would hide a type error |
| 6 | NULL, SQL's empty value, equals NULL and nothing else | An answer that returns NULL where the gold says 0 is wrong |
| 7 | An error, a timeout, a refused query, or a result cut at the 10,000-row cap is wrong | The sandbox (section 6.4) refuses anything but a single read; a cut result cannot be compared whole, and no gold result comes near the cap |

**Why.** The paper's guarantee holds only relative to these rules, so every one is written down. The harnesses I read disagree on all 4 things a rule must settle: row order, repeats, columns, and numbers. Most RL rewards copy the loosest, BIRD's set comparison. I set each rule as strict as it can be without failing a correct answer written another way: columns in a different order, a `* 1.0`, or rows sorted when no order was asked for. Rule 1 matches Spider's test suite ([GitHub](https://github.com/taoyds/test-suite-sql-eval)), and so does rule 3 apart from its exception; rule 2 fixes its text search. I added the exception on 2026-12-17: 140 of the round-0 trained 2B's 259 wrong answers on dev were the gold answer plus extra columns, mostly the count or value it sorted by, and the exception passes 108 of them. A passed verdict of that kind carries the reason `match_extra_columns`, and the grader also reports strict numbers (`rs_strict`, `execution_accuracy_strict`) for comparison with Spider's test suite and BIRD, which require exact columns. Round 0 trained on the strict rule; the reward uses the exception from round 1 on.

**Rejected.**

- **Set comparison,** BIRD's rule and the one most RL text-to-SQL rewards copy: it hides a missing or extra repeated row.
- **Any extra column allowed,** Spider 2.0's rule ([arXiv:2411.07763](https://arxiv.org/abs/2411.07763)): fine for a leaderboard, but in RL a model could add columns to cover several readings of a question at once. Rule 3's exception admits only a column the gold query computes itself.
- **A float tolerance relative to size:** rounding to 4 places keeps the judge consistent with the build, and rounded values can serve as dictionary keys, so the multiset comparison stays one count per row.
- **A formal checker or an LLM inside the reward.** VeriEQL ([arXiv:2403.03193](https://arxiv.org/abs/2403.03193)), a bounded checker that searches for a small database on which 2 queries differ, takes about a second per pair instead of about a millisecond, cannot read `LIMIT` (14.3% of the gold queries), and times out on some SQL. Section 6.5 covers the LLM.

**Status:** built: `checker/testsuite.py`, settled 2026-12-11, with a passing and a failing test for every rule ([results/decisions.md](../../results/decisions.md#how-the-judge-compares-2-results-2026-12-11)); rule 3's exception added 2026-12-17 ([results/decisions.md](../../results/decisions.md#an-extra-column-the-gold-query-computes-no-longer-fails-2026-12-17)).

### 6.3 No gold answer is empty

**Choice.** Drop any question whose gold query returns no rows on any copy.

**Why.** If the gold answer is empty, a junk query that also returns nothing scores +1 while honest declining scores 0, so RL would learn to emit junk. Arctic-Text2SQL-R1 filtered about 1,400 BIRD and 1,700 Spider training examples for exactly this. Phase 1's keep rule 1 already guarantees it for the synthetic data: 0 of 9,600 gold answers is empty.

**Status:** built for the synthetic data; step 2.4 applies it everywhere else.

### 6.4 A sandbox for model-written SQL

**Choice.** `checker/execute.py` opens every database read-only, refuses anything but a single read query, allows only read operations through SQLite's authorizer, stops any query after 3 seconds, and returns at most 10,000 rows.

**Why.** A model-written `DROP TABLE` must not damage a copy, and one runaway join must not stall a whole training step. The 3-second limit sits inside the plan's 2 to 5 seconds; SQL-R1 also limits execution time. Outside evaluation needs TrustSQL's 60-second limit instead, since 8 to 11 of its gold queries take over 10 seconds on the laptop, so the limit is a parameter.

**Status:** built.

### 6.5 No LLM judge

**Choice.** Every metric comes from running SQL or from a statistical bound. Frontier models appear only as baselines being scored, never as the scorer. Offline, an LLM may flag a case for me to decide; it never sets a score.

**Why.** An LLM judge brings its own errors into the oracle, and the guarantee cannot account for them. It is the better grader and the worse reward: FLEX ([arXiv:2409.19014](https://arxiv.org/abs/2409.19014)) agreed with human experts at a Cohen's kappa (agreement corrected for chance, where 100 is perfect) of 87.04, against 62.0 for plain result matching, yet a reply opening with "Thought process:" fooled 70B-class judges into a false "correct" 66.8 to 80.6% of the time ([arXiv:2507.08794](https://arxiv.org/abs/2507.08794)). A policy learns whatever its reward pays for, so an LLM only flags disagreements offline ([research note](../../research/notes/result_comparison.md#finding-2-llm-judges-beat-raw-result-matching-offline-but-break-as-a-reward)).

**Audit.** After the first training runs, a bounded formal checker, SpotIt ([arXiv:2510.26840](https://arxiv.org/abs/2510.26840)) or VeriEQL, re-checks a random sample of answers the judge accepted, skipping those with `LIMIT`. Each counterexample it finds is a wrong answer the reward paid for, so the paper reports a measured false-positive rate for the judge instead of assuming it is 0. Where the 2 checks disagree, a strong LLM flags which side looks right, and I decide by hand.

**Status:** settled.

---

## 7. Splits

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
- **Energy held out.** It is the family farthest from every outside test set (BIRD, TrustSQL), so it does 2 jobs: it is the held-out family for the shift experiment (section 10), and it tests a whole subject area the model never trained on.
- **Split inside each family.** Every split then holds the same mix of families, so a gap between splits cannot come from a different subject mix.
- **Dev drives the rounds** (2026-12-13). The hill-climbing rounds read their failures on dev (section 5.2), so dev scores across rounds are optimistic. Test, held-out, and outside-benchmark scores carry the reported numbers, because no round looks at them.
- **Sizes.** A training run draws about 2,400 questions, so train's 4,480 is enough. Learn-then-Test needs several hundred answered calibration questions; at an assumed coverage of about 60%, that means at least about 1,000 calibration questions, an estimate to recheck once coverage is measured. Calibration's 2,240 clears that and meets the plan's target of 2,000 to 3,000.

**Rejected:** rotating the held-out family through all 6 (leave-one-family-out, where each family takes a turn as the one held out). Each rotation needs its own trained models: about $118 more for the whole matrix at the central estimate of $2.45 per run. The held-out family is a command-line option, so a rotation costs only training money. The middle ground stays open as decision D9: once the smoke test measures real cost, about 5 extra models trained at c = 1, each with another family held out, would check that energy's result is not a fluke, for about $12. If they are skipped, the write-up names the 1-family limit.

**Status:** built 2026-12-11 at step 3.1. Changed from "split by schema" on 2026-11-24; rotation open as D9.

---

## 8. Metrics

**Choice.** `eval/metrics.py` computes, for every model on every evaluation set:

- **RS(c), the headline score** (moved first on 2026-12-13): TrustSQL's Reliability Score. +1 for a correct answer or a correct decline, 0 for declining an answerable question, −c for a wrong answer or for answering a question that should be declined. I report it at the 3 training penalties (0.5, 1, and 4) and at TrustSQL's 0, 10, and N (the test-set size). At c = N, one wrong answer wipes out a perfect score on everything else. Declining everything scores the share of questions that should be declined, at every c: 50 on TrustSQL's half-and-half test set, 20 on EHRSQL's 2024 shared task, and about 28.6 on my test split, where 640 of 2,240 questions should be declined. That score is one of the 2 bars to beat.
- **Execution accuracy:** the share of questions whose SQL matches the gold on every copy.
- **Coverage:** the share of questions the model answers.
- **Selective risk:** the error rate among the questions it answers.
- **The risk–coverage curve:** selective risk plotted against coverage as the confidence cutoff moves ([El-Yaniv and Wiener, 2010](https://www.jmlr.org/papers/v11/el-yaniv10a.html); [SelectiveNet, 2019](https://proceedings.mlr.press/v97/geifman19a.html)).
- **AURC and E-AURC** ([Geifman et al., 2019](https://arxiv.org/abs/1805.08206)): the area under that curve, one number for the whole trade-off where lower is better, and that area minus the best area a perfect ranking could reach.
- **Decline rates** (added 2026-12-13, not yet built): the share of answerable questions declined, the share of questions to decline that were declined, and, during training, the share of groups where all 8 answers decline (section 3.5).
- **Tokens per question,** and latency on the laptop through llama.cpp.
- **Realized risk at each certified cutoff,** which shows whether the guarantee held.

**Conventions I chose** where the sources leave room:

- AURC averages over the answered questions, not all N; dividing by N would give declining everything a perfect 0.
- Questions with tied confidence enter the curve as one block, so the result does not depend on input order.
- A question counts as answered when its confidence is at or above the cutoff, which lets coverage reach 100%, as Geifman et al.'s exact AURC sum needs.

**Status:** built, tested against hand-worked values.

---

## 9. The guarantee

Since 2026-12-13 the certificate is the final check on the trained models rather than the headline. RS(c) says how reliable a model is on average; the certificate asks a stricter question of the finished model: can a cutoff on its own confidence carry a certified cap on the error rate among the questions it answers? It applies only to models whose log-probabilities I can read, so the closed frontier baselines get the uncertified version described in section 9.2.

### 9.1 Learn-then-Test, not conformal risk control

**Choice.** Learn-then-Test (LTT, [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)) certifies the confidence cutoff. It treats each candidate cutoff as a hypothesis test: at each cutoff, count n answered calibration questions and k wrong ones, compute the chance of seeing k or fewer errors if the true error rate were α (a binomial p-value), and certify the cutoff if that chance is at most δ. Cutoffs are tested from strictest to loosest, stopping at the first failure; this fixed-sequence walk avoids the full multiple-testing penalty. The certified cutoff is the loosest one that passed.

The result reads: the error rate on answered questions is at most α, with probability at least 1 − δ over the calibration draw. I certify at α of 0.05, 0.1, and 0.2, with δ = 0.05.

**Rejected.**

- **A plain threshold,** picking the cutoff where calibration error equals α. It has no finite-sample guarantee, and test error lands above α about half the time.
- **Conformal risk control** (CRC, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)) as the headline. It bounds the expected rate of "answered and wrong" over all questions. The promise here is about the error rate among answered questions, a ratio, which CRC does not bound. I report CRC's bound as a secondary result.

**Why LTT.** It bounds exactly the quantity a reader assumes from "error at most α on the questions it answers". Geifman and El-Yaniv's selection with guaranteed risk ([arXiv:1705.08500](https://arxiv.org/abs/1705.08500)) is the 2017 special case of the same idea. The cost is caution: at the same calibration size, LTT certifies a stricter cutoff.

**Assumptions, stated plainly.** New questions must resemble the calibration questions (exchangeability). The guarantee holds on average over calibration draws, so any single draw can land above α. "Correct" means what the checker says, so a lenient checker inflates the certified reliability: a 2026 study ([arXiv:2609.25938](https://arxiv.org/abs/2609.25938)) found that switching a conformal abstention certificate from one lenient database to a multi-database test suite raised held-out risk by 2.73 to 10.23 percentage points.

**Status:** settled; built at steps 8.2 and 8.3, a piece I reserved for myself.

### 9.2 The confidence signal

**Choice.** Pick, on the dev split, whichever candidate has the lowest AURC:

- the SQL's sequence log-probability (how likely the model found its own answer), summed;
- the same, divided by answer length;
- agreement among 5 sampled answers' executed results.

**Why.** The RL decline decision is a yes or no; it cannot be thresholded, so it supplies the base selectivity and the signal sits on top. Sequence probability is cheap and beat self-checking and stated confidence for SQL ([Ramachandran and Sarawagi, 2024](https://arxiv.org/abs/2411.16742)). Sample agreement costs 5 times as much but ranks well; the strongest conformal-abstention paper uses it ([arXiv:2405.01563](https://arxiv.org/abs/2405.01563)). Choosing on calibration data would void the guarantee, so the choice happens on dev.

**Frontier models** (2026-12-13). Claude and Gemini return no log-probabilities, and OpenAI returns them only with reasoning off (section 2.1), so the first 2 candidates do not exist for them. Their confidence comes from agreement among 5 sampled answers and from the confidence they state, the 2 signals open to every model. That puts them on a weaker footing than my models, a fact the write-up states beside every frontier number. The same fallback is what "Know When to Abstain" already published for SQL ([arXiv:2611.31190](https://arxiv.org/abs/2611.31190)).

**Status:** default (D3), settled at step 8.1.

### 9.3 Proving the guarantee holds where it should

**Choice.** Gate G4: pool the calibration and test questions, re-split them 1,000 times, certify on each calibration half, and measure realized risk on each test half. Realized risk should sit at or below α in about 1 − δ of the splits.

**Why.** It is CRC's own evaluation protocol, and it catches calibration bugs before the shift experiment relies on the code. A unit test on simulated data with a known error rate (step 8.6) checks the same thing in isolation.

**Status:** settled; Phase 8.

---

## 10. The shift experiment

Since 2026-12-13 this is the second final check on the trained models: after the rounds, does the certificate survive a change of subject?

**Choice.** For every ordered pair of families (A, B): calibrate on A, test on B, and record realized risk, coverage, and overshoot (realized risk minus α). With 6 families that is 30 pairs. An i.i.d. control calibrates and tests on disjoint halves of the same family, which separates ordinary sampling noise from true shift. BIRD dev and TrustSQL's 4 source datasets serve as extra test sets. The result is a heatmap of overshoot with bootstrap intervals, one per α.

**Why.** The guarantee assumes new questions look like the calibration questions; real users change subjects. No published study measures calibration transfer for text-to-SQL. The best proxy, a 2026 selective-prediction study ([arXiv:2607.06799](https://arxiv.org/abs/2607.06799)), found fine-tuned verifiers dropped from about 0.78 to about 0.66 AUROC (how well a score ranks right answers above wrong ones, where 0.5 is chance) on unseen schemas, so I expect visible breakage. A guarantee that breaks badly is still a result.

**Status:** settled; Phase 9.

---

## 11. Baselines and outside benchmarks

### 11.1 Baselines

**Choice.** Every baseline is graded by the same checker and scored with the same RS(c):

- **Decline everything,** and **answer everything** with the untrained model prompted to answer.
- **Prompted declining:** the untrained 0.8B, 2B, 4B, and 9B with the same prompt and its decline option. The anchor: frontier models told they will be penalized for errors still "typically abstain less than 1% of the time", with error rates above 10% (Reinforced Hesitation).
- **Self-consistency:** sample 5 answers and answer only if their results agree. TrustSQL found 5-sample unanimous voting notably strong.
- **Accuracy-only GRPO plus a cutoff afterwards:** the same training without the decline option, then a confidence cutoff applied after training, in the style of TAPS ([arXiv:2610.16318](https://arxiv.org/abs/2610.16318)). SQLConsensus ([arXiv:2612.05176](https://arxiv.org/abs/2612.05176)), which combines agreement in query structure with agreement in executed results, is one option for the confidence score. I compare at matched answer rates and split the gap, as TAPS does, into "answers better" and "ranks its own answers better".
- **3 frontier models:** one Claude model (Opus 5.5 or Sonnet 5.5), one GPT-6 model, and Gemini 3.1 Pro. Each is prompted normally and told to check the question for flaws. Confidence comes from agreement over 5 samples and from stated confidence (section 9.2). They run through each provider's batch API, which returns answers within a day at half price, on the test split and the outside benchmarks only, to control cost: about $8 to $20 per model per pass over 2,240 questions with reasoning off, an estimate ([frontier report](../reports/Frontier%20versus%20small%20model.md)).
- **The Halo 4B model on EHRSQL:** a LoRA add-on for Qwen3-4B, trained by copying 5,199 labeled EHRSQL answers, with agreement over 6 extra samples and 3 hand-written rule checks at answer time ([Hugging Face](https://huggingface.co/Akisayo/halo-ehrsql-null2-lora)). It raised RS(10), the score at a penalty of 10, from −48.82 to 81.18 on half of the validation set; its authors call that optimistic, since they wrote the rule checks after reading validation errors.
- **BAR-SQL,** if its weights exist. Its code is on [GitHub](https://github.com/TianSongS/BAR-SQL); I have not found released weights.

**Why.** Each baseline answers one question a reviewer would ask. Does training beat doing nothing (declining everything)? Prompting? Cheap voting? Plain RL with a cutoff afterwards, which TAPS found beats 3 abstention-training methods on factual questions? A much bigger model? A model trained by copying labeled declines?

The paper must beat 2 bars, not 1: the frontier models and declining everything, at several values of c. At a penalty of 10, declining everything already beats almost every model in the 2024 TrustSQL and Sentinel tests ([Sentinel, arXiv:2610.04156](https://arxiv.org/abs/2610.04156)), so beating GPT alone proves little. The strongest frontier models to beat are Gemini 3.1 Pro and Claude Sonnet 4.6: told to check, they flag most flawed questions and still answer 94% and 90% of valid ones ([PremiseSQL](https://arxiv.org/abs/2610.22158)).

Untrained baselines get 2 or 3 wordings each, chosen on dev, so a weak prompt cannot make them look unfairly bad. Frontier models get the 2 fixed wordings above, and I report both, which keeps their cost to 2 passes.

**Status:** settled; Phase 10. Frontier runs need an explicit go-ahead and a spend-log line per batch.

### 11.2 Outside benchmarks

**Choice.**

- **BIRD dev** ([arXiv:2305.03111](https://arxiv.org/abs/2305.03111)): 1,534 questions on 11 databases, untouched by training. It labels no questions to decline, so it measures coverage and selective risk on answerable questions only. It ships one database per question, so its accuracy is single-copy, a weaker oracle; I say so beside every BIRD number. I report both the original and the cleaned 2025-11-06 release, which rewrites 451 of the 1,534 gold queries (D8). An audit in PVLDB ([Jin et al., 2026](https://www.vldb.org/pvldb/vol19/p931-jin.pdf)) found annotation errors in 52.8% of the BIRD Mini-Dev questions it examined, so I spot-check disagreements by hand.
- **TrustSQL test:** 4,940 questions across 4 sources, half answerable and half to decline, for RS(c) comparisons. Its hospital-records portion runs on an open-access 94-patient demo database, so no credentialed access is needed.
- **EHRSQL, the 2024 shared task** ([arXiv:2405.06673](https://arxiv.org/abs/2405.06673); added 2026-12-13): clinical questions, 20% of them unanswerable, ranked by RS(10). Every team's score at c = N was negative. It is where the Halo 4B model and the published "small beats big" results live.
- **ABISS** ([arXiv:2607.23340](https://arxiv.org/html/2607.23340); added 2026-12-13): 5,855 test records (4,301 questions, counting each ambiguous pair once) over 22 Spider and BIRD databases on Hugging Face, about 91% of them ambiguous or unanswerable, so declining everything scores high and sits beside every ABISS number ([ABISS-Spider](https://huggingface.co/datasets/giosullutrone/ABISS-Spider), [ABISS-BIRD](https://huggingface.co/datasets/giosullutrone/ABISS-BIRD)), ambiguous and unanswerable questions in 13 subcategories. It was built for multi-turn clarification with a simulated user; I score it single-turn, as answer or decline, and say so beside every ABISS number.

**Why.** BIRD ties the model to published small-model accuracy. TrustSQL, EHRSQL, and ABISS test declining on questions my generator never wrote. BAR-SQL's weakness is testing only on data from its own pipeline; with 3 outside reliability tests, mine does not share it.

**1 copy against several** (2026-12-13). On my own data I report every score graded on 1 copy and on 5 or 20 copies, side by side. "Certified Against Which Oracle?" ([arXiv:2609.25938](https://arxiv.org/abs/2609.25938)) found that the oracle sets the reported risk: moving a certificate from one lenient database to a multi-database test suite raised held-out risk by 2.73 to 10.23 percentage points. The side-by-side shows how much my numbers depend on that choice. The outside benchmarks ship one database each, so their numbers are single-copy.

**Status:** BIRD and TrustSQL downloaded, fingerprinted, and rerun ([results/external_data.md](../../results/external_data.md)); EHRSQL 2024 and ABISS added 2026-12-13; that file covers neither yet. Whether to feed BIRD's hints is D4.

---

## 12. Statistics

**Choice.** `eval/bootstrap.py` gives:

- **Percentile bootstrap intervals over questions** ([Efron, 1979](https://doi.org/10.1214/aos/1176344552)): re-draw the test questions many times with replacement and read the spread of the metric.
- **Intervals over seeds and questions together,** with one shared question draw for all seeds: the Multi-Bootstrap ([Sellam et al., 2022](https://arxiv.org/abs/2106.16163)).
- **Paired bootstrap comparisons** on the same questions ([Koehn, 2004](https://aclanthology.org/W04-3250/); [Berg-Kirkpatrick et al., 2012](https://aclanthology.org/D12-1091/)), which closes the gap REPORT.md flagged.

**Seeds**. The 2B runs at least 3 seeds, a seed being the random starting point of a run, at the main c. The 0.8B and 4B run 1 seed each unless the budget allows more. I report every seed, their mean, and their spread, for decline rates as well as RS(c). The interquartile mean the rliable playbook recommends ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) trims the top and bottom quarter of runs, which leaves little to trim at 3 seeds, so I use it only if more seeds fit the budget.

**Why.** Every seed answers the same test questions, so drawing separate questions per seed would make intervals about √(number of seeds) too narrow. A paired comparison removes the noise of which questions happened to be drawn, so it detects smaller real differences. 3 seeds for the 2B, up from the 2 I first planned, because decline behavior is unstable across reward-training runs: "Failure Disclosure Is Unstable Under RL" ([OpenReview](https://openreview.net/forum?id=uYoWwqqa1f)) found that repeated runs reach similar accuracy but differ a lot in whether the model admits failure, and Rai et al. ([arXiv:2611.34363](https://arxiv.org/abs/2611.34363)) found 1 seed reversing a result. The 0.8B and 4B get 1 seed because the size trend, not each size's exact score, is what they add.

**Status:** built.

---

## 13. Budget

**Choice.** $30–50 of cash stays the core budget, on Modal (whose Starter plan includes $30 of credit a month) or RunPod. Nothing over $1 is spent before the 20-step smoke test, which costs at most about $0.60. Estimated costs on top of the core:

| Item | Estimate | Paid from |
|---|---|---|
| 2B runs: accuracy-only, c of 0.5, 1, and 4, the rounds, the `scale_rewards` check | About $2.45 per 300-step run at the central estimate | The core; Modal credit first |
| 0.8B and 4B runs, and the extra 2B seeds | Unmeasured until the smoke test | Modal credit first |
| 3 frontier baselines, batch pricing, reasoning off | About $30 to $60 in all | Cash |
| Step 3.3: the 4 sizes on at least 200 dev questions | About $1 to $3 | Modal credit |

**Why.** Every throughput figure is an estimate: no published benchmark measures GRPO with LoRA and vLLM on a 2B model on one GPU, so the smoke test measures seconds per step before any round starts. Most GPU time should fall inside Modal's $30 monthly credit. Every cloud session and every API batch still needs an explicit go-ahead and a line in the spend log.

**Status:** settled; about $1.05 of Modal credit and $0 cash spent ([results/spend.md](../../results/spend.md)). Modal's academic program ($10,000 to $20,000; its 2 pages disagree) is open only to graduate students, postdocs, and professors; Tinker offers $250 per student.

---

## 14. Open decisions

Each has a default, so no step waits on it. The dated outcome goes in [results/decisions.md](../../results/decisions.md).

| ID | Decision | Default | Settled at |
|---|---|---|---|
| D1 | Reward for correctly declining | +1, so training reward equals RS(c) | Step 4.1 |
| D2 | Reasoning before the JSON, or JSON only | Settled 2026-12-13: JSON only, thinking off, for every trained size (section 2.6). The earlier default allowed reasoning | Step 3.2 |
| D3 | Confidence signal | Lowest AURC on dev | Step 8.1 |
| D4 | Feed BIRD's hints | Match the published small-model setting | Step 11.2 |
| D5 | Main model | Qwen3.5-2B, if the smoke test passes; SmolLM3-3B if not. The 0.8B and 4B are trained too, and the 9B stays untrained (section 2.1) | Step 5.5 |
| D6 | Run length | 300 steps; 500 if reward is flat at 300 | Step 6.3 |
| D7 | License for the synthetic data | Permissive, unless Spider or BIRD content forces share-alike | Step 14.4 |
| D8 | Which BIRD dev to report | Both the original and the 2025-11-06 cleaned release | Step 11.2 |
| D9 | Rotate the held-out family | Energy only; about 5 extra c = 1 runs with other families held out if budget allows | Step 5.4 |
| D10 | Each hill-climbing round continues from the last checkpoint or retrains from scratch (added 2026-12-13) | Continue from the last checkpoint, the cheaper option, unless round 1 shows a from-scratch run scores higher on dev | Round 1 |
| D11 | Which frontier models (added 2026-12-13) | One Claude model, one GPT-6 model, and Gemini 3.1 Pro, prompted normally and told to check for flaws | Before the first API batch |
| D12 | A NULL-aware question tier (added 2026-12-13) | Not yet | After round 1 |
| D13 | A difficulty filter per size (added 2026-12-13) | Each size gets its own | Plan step 7.9 |
| D14 | The main c (added 2026-12-13) | c = 1 | Plan step 7.1 |

---

## 15. Known limits

- **The wording gives away part of the decline labels** (2026-12-13). A bag-of-words classifier that never sees the tables separates my ambiguous and out-of-scope questions from answerable ones perfectly (AUC 1.00, where 0.5 means no signal) and my unanswerable ones partly (0.77); some cues are template accidents, such as the word "our", which appears in no answerable question. The same classifier scores only 0.64 on ABISS, questions other people wrote. So in-distribution decline rates overstate the skill, and the outside benchmarks are the honest measure. On 2026-12-13 I reworded the templates without touching any gold query: the accidental cues ("our", "list every", "highest first") no longer point to declining, but the scores barely moved (unanswerable 0.74, ambiguous and out-of-scope still about 1.00), because vague and forecast questions need their vague or future words. A second round added answerable twins and table-dependent ambiguous questions, but the table templates hold too few paired columns, planned dates, and clearly-good measures for either to reach more than about 1% of questions, so the scores held; a third round added those columns to every family template, which raised schema-dependent ambiguous questions from about 20 to 399, yet the scores held (unanswerable 0.71, ambiguous 0.99), because the new questions name a bare attribute that answerable questions never do. On template-built data a wording-only classifier will always separate the kinds, so the paper reports it as a limitation and as a baseline rather than as a target. A wording-gated untrained 2B (decline when the words say so) scores 32 at c = 1, against 29 for declining everything, which sets the bar a trained model must clear; the probe reruns on every new tier ([experiments/wording_tells/](../../experiments/wording_tells/README.md)).
- **The novelty is a combination, not a method** (2026-12-13). Every piece has an owner (section 1); the paper stands on the combination and the measurements, and a reviewer may still call it "BAR-SQL's templates plus COAL-SQL's failure loop".
- **The 0.8B may never decline** (2026-12-13). It declined 1 of 14 questions in the test drive, and reward training cannot reinforce a choice a model never makes ([arXiv:2612.00442](https://arxiv.org/abs/2612.00442)). I test it early (section 5.1).
- **The rounds may teach the templates rather than the skill** (2026-12-13). The test split, the held-out family, and 3 outside benchmarks, none of which any round reads, check that; dev scores across rounds are optimistic.
- **The frontier comparison is uneven** (2026-12-13). Claude and Gemini give no log-probabilities, so their confidence comes from agreement and stated confidence, never from the certificate's signal; to control cost they run only on the test split and the outside benchmarks; and their cost is an estimate.
- **Decline behavior is unstable across seeds** (2026-12-13). Only the 2B gets 3 or more seeds; the 0.8B and 4B rest on 1 each unless the budget allows more.
- **The size ladder stops at 4B for training** (2026-12-13). The 9B is near the ceiling on the current data and stays untrained; the 27B is an optional extension only if a compute grant arrives.
- **The test drive used 50 questions** (2026-12-13). Every size comparison from it is rough until step 3.3 reruns the 4 sizes on at least 200 dev questions.
- **A library bug can hide training** (2026-12-13). vLLM 0.32.0 ignores LoRA add-ons on dense Qwen3.5, so until I upgrade, every evaluation of a trained model must run on merged weights (section 2.3).
- **The penalty sweep can be challenged.** RLEC argues a confidence target beats a fixed penalty; section 3.5 gives my answer, but I read only its abstract.
- **The guarantee is conditional.** It assumes new questions resemble calibration questions, holds on average over calibration draws, and is only as strict as the checker. Section 10 measures the first assumption; the write-up states all 3.
- **Synthetic rows are unrealistic.** Columns are filled independently. This never affects correctness, but it may make the synthetic test easier than real databases; BIRD, TrustSQL, EHRSQL, and ABISS check that.
- **Template English reads stiff.** An LLM paraphrase pass stays an option if the trained model fails to transfer to natural wording.
- **Averages escape the boundary check.** Only 44 of 906 planted boundary mistakes on averages or subqueries are caught; the audit report states the gap.
- **The audits so far are automated or AI-run.** A human hand check of a random sample, with counts, belongs in the paper.
- **Training speed is unmeasured.** Every cost figure is an estimate until the smoke test.
- **The novelty search has a boundary.** The 2026-12-13 sweep covered OpenReview, but each search took about 10 minutes and read abstracts, not PDFs; gate G5 reruns it before submission.
- **The outside benchmarks use one database per question,** so their numbers come from a weaker oracle than the synthetic ones; I report 1-copy and multi-copy grading side by side on my own data to show the gap.
- **The held-out result rests on 1 family.** Only energy is held out of training unless decision D9's rotation runs happen.

---

## References

I checked every entry's title, authors, year, venue, and link against its arXiv, ACL Anthology, journal, or Hugging Face page on 2026-12-11. Claims taken from a paper's body rather than its abstract trace to the research notes of 2026-11-04 ([REPORT.md](REPORT.md)) and 2026-12-11 ([notes/result_comparison.md](../../research/notes/result_comparison.md)).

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
- Qwen team. Qwen3.5-4B model card, Apache 2.0 (added 2026-12-13; link from [notes/training_stack.md](../../research/notes/training_stack.md)). https://huggingface.co/Qwen/Qwen3.5-4B
- Hugging Face. SmolLM3-3B model card, Apache 2.0. https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- Hu, Shen, Wallis, et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. https://arxiv.org/abs/2106.09685
- Kwon, Li, Zhuang, et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023. https://arxiv.org/abs/2309.06180
- Hugging Face. TRL GRPOTrainer documentation. https://huggingface.co/docs/trl/main/en/grpo_trainer
- Unsloth. Reinforcement learning guide. https://unsloth.ai/docs/basics/reinforcement-learning-rl-guide

### Added 2026-12-13

These entries come from the research notes behind the 4 reports of 11 and 13 December ([reports/](../../reports/), [research_notes/](../research_notes/)). The notes give titles, dates, and links, and say which pages were opened; I have not yet rechecked each entry the way I checked the list above. Where the notes give no authors, an entry opens with its title. UNVERIFIED marks a fact the notes could not confirm on the source itself.

**Declining in SQL, and frontier models on it**

- Singh, Sarmah, and Pasquali. 2026. Know When to Abstain: Conformal Confidence Estimation for Text-to-SQL. ICLR 2027 submission. https://arxiv.org/abs/2611.31190; OpenReview: https://openreview.net/forum?id=TFfOE0cToy
- FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL. 2026. ICLR 2027 submission; same group as Know When to Abstain. https://arxiv.org/abs/2612.14463; OpenReview: https://openreview.net/forum?id=Diu1GMQGNl
- Lin et al. 2026. PremiseSQL (1,800 flawed-premise SQL questions; 16 models, prompting only). arXiv preprint. https://arxiv.org/abs/2610.22158
- Trajectory-Derived Confidence for Clinical Text-to-SQL Agents (Sentinel). 2026. NeurIPS 2026 workshop on resource-aware agentic AI. https://arxiv.org/abs/2610.04156
- SQLConsensus (a confidence score for generated SQL from structural and execution agreement). 2026. arXiv preprint. https://arxiv.org/abs/2612.05176
- The EHRSQL 2024 shared task paper (clinical questions on MIMIC-IV, ranked by RS(10)). 2024. arXiv preprint. https://arxiv.org/abs/2405.06673; leaderboard: https://www.codabench.org/competitions/1889
- PLUQ (the winning EHRSQL 2024 system; Table 2 compares fine-tuned Flan-T5-base with prompted GPT-4-Turbo). 2024. arXiv preprint. https://arxiv.org/pdf/2405.11162
- ABISS: Evaluating Text-to-SQL Systems Through Agent Interaction. 2026. arXiv preprint; EACL 2027 Findings per its GitHub description (UNVERIFIED). https://arxiv.org/html/2607.23340; data, CC BY-SA 4.0: https://huggingface.co/datasets/giosullutrone/ABISS-Spider and https://huggingface.co/datasets/giosullutrone/ABISS-BIRD
- Akisayo. 2026. halo-ehrsql-null2-lora (a Qwen3-4B LoRA add-on that answers or declines EHRSQL questions; Halo competition entry). Hugging Face model. https://huggingface.co/Akisayo/halo-ehrsql-null2-lora; write-up: https://huggingface.co/spaces/Akisayo/halo-ehrsql-2026-writeup
- TianSongS. BAR-SQL code. GitHub repository. https://github.com/TianSongS/BAR-SQL
- ChinaStark. ABSTRAIN-SQL (GRPO with an ABSTAIN answer on Qwen3-4B; no paper linked). GitHub repository. https://github.com/ChinaStark/ABSTRAIN-SQL
- Rai et al. 2026. Single-Database Rewards Are Hackable (grades SQL on hidden database copies during GRPO). arXiv preprint. https://arxiv.org/abs/2611.34363
- Zhu, Jin, Choi, and Kang. 2026. Human-Level Text-to-SQL via RL on Verified Data (ReViSQL). arXiv preprint. https://arxiv.org/abs/2603.20004
- Meta. 2025. AbstentionBench (over 35,000 unanswerable questions across 20 datasets, none of them SQL). arXiv preprint. https://arxiv.org/abs/2506.09038

**Reward design, collapse, and seeds**

- Che, Yuan, Zhao, and Yu. 2026. Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor: Collapse Law and Repair for Error-Penalized Reinforcement Learning. arXiv preprint. https://arxiv.org/abs/2608.00301
- Reinforcement Learning Done Right for Explicit Confidence Targets (RLEC). 2026. ICLR 2027 submission; abstract only read. https://openreview.net/forum?id=MTghgiQ5iK
- When Do Models Admit They Are Wrong? Failure Disclosure Is Unstable Under RL. 2026. ICLR 2027 submission; abstract only read. https://openreview.net/forum?id=uYoWwqqa1f
- Zhang, Wang, Yang, et al. 2026. Strong yet Controllable LLM Abstention without Learning to Abstain (TAPS). arXiv preprint. https://arxiv.org/abs/2610.16318
- Chen and Li. 2026. Decoupling Solving from Abstention: Single-Rollout Conformal Risk Control for Hard-Budget LLM Reasoning (Tail-CRC). arXiv preprint. https://arxiv.org/abs/2611.31065
- Reinforcing Abstention in 3D-LLMs: Why the Starting Checkpoint Matters. 2026. arXiv preprint. https://arxiv.org/abs/2612.00442
- Huang et al. 2026. Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention. arXiv preprint. https://arxiv.org/abs/2612.13306

**Curricula and difficulty filtering**

- SwS: Self-aware Weakness-driven Problem Synthesis. 2025. NeurIPS 2025. https://arxiv.org/abs/2506.08989
- Self-Evolving Curriculum (SEC). 2025. arXiv preprint. https://arxiv.org/abs/2505.14970
- MagicBeanStalk. 2026. arXiv preprint. https://arxiv.org/abs/2610.12659
- Frontier Learning. 2026. arXiv preprint. https://arxiv.org/abs/2609.35426
- COAL-SQL (GRPO for text-to-SQL with failure-driven learning). 2026. arXiv preprint; v1 listed as 4 August 2026, which the arXiv number does not match. https://arxiv.org/abs/2609.20842
- RingSQL (schema-independent SQL templates for reward training). 2026. arXiv preprint. https://arxiv.org/abs/2601.05451
- Reasoning Gym. 2025. NeurIPS 2025. https://arxiv.org/abs/2505.24760
- ByteDance Seed. 2025. DAPO (dynamic sampling). arXiv preprint. https://arxiv.org/abs/2503.14476
- SQL-Trail. 2026. arXiv preprint. https://arxiv.org/html/2601.17699

**Providers, costs, and library bugs**

- OpenAI. API deprecations: self-serve fine-tuning closes 15 December 2026; o4-mini reinforcement fine-tuning shut down 23 October 2026. https://developers.openai.com/api/docs/deprecations
- Anthropic. OpenAI SDK compatibility: `logprobs` ignored, response field "Always empty". https://platform.claude.com/docs/en/api/openai-sdk
- Google. Gemini reinforcement tuning, preview. https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning
- Google AI developer forum. Log-probabilities turned off for Gemini 4 models. https://discuss.ai.google.dev/t/logprobs-turned-off-without-notice-for-gemini-4-hydrogen-argon-carbon-and-neon/203009
- DeepSeek. Open Platform terms of service. https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
- Thinking Machines. Tinker pricing. https://thinkingmachines.ai/tinker/pricing/
- Modal. Academic credits. https://modal.com/academics
- Hugging Face. TRL pull request #8269, the fix for frozen-weight drift (issue #7423). https://github.com/huggingface/trl/pull/8269
- vLLM project. Issue #49354: LoRA add-ons silently ignored on dense Qwen3.5. https://github.com/vllm-project/vllm/issues/49354
