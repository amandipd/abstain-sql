# Paper read 2: Abstain-R1

The PDF read here is **Abstain-R1: Calibrated Abstention and Post-Refusal Clarification via Verifiable RL** (Zhai, Liang, Kang; University of Minnesota), arXiv 2604.17073v1, dated 18 Apr 2026 (p1). It has 22 pages: 9 pages of main text, then references, appendices A to E and prompt templates (p10 to p22). I read every page. The PDF is not "Abstention as an Action" (2608.00301) and not "The Hallucination Tax" (2505.13988); it cites the Hallucination Tax as Song et al. 2025 (p1, p2, p12) and does not cite "Abstention as an Action" at all, which came out later.

Page numbers are PDF pages. The extraction tool could not render pictures, so I read Figures 4 and 6 from the embedded images; Figure 5 is a vector plot whose curve values I could not read.

## 1. Setup

**Model.** Only 1 model is trained: Qwen2.5-3B-Instruct (p4 §4.1, p6 §5.3, p12 A.1, p13 Tables 5 and 6). Qwen2.5 7B and 32B, Llama3.1 8B, DeepSeek-V3 and DeepSeek-R1 appear only as untrained, prompted comparison points (p6 §5.3).

**Two stages.**
- Stage 1, SFT (supervised fine-tuning, which copies example answers): full-parameter fine-tuning on Abstain-CoT, 4.6K examples written by DeepSeek-V3 (p4). The examples are about 1:1 answerable to unanswerable (p13 B.1). Learning rate 5e-6, global batch 128, 10 epochs, best checkpoint picked at epoch 3 (p13 Table 5).
- Stage 2, RL with GRPO (Group Relative Policy Optimization, which scores several answers to the same question and pushes up the above-average ones) on the training split of SUM, the Hallucination Tax paper's dataset of 50K paired math problems (p4 §3.3).

**Answerable to unanswerable mix.** RL samples roughly 70% answerable and 30% unanswerable (p4 §3.3). The mix is not swept.

**RL settings (p13 Table 6, p12 A.2).**
- Learning rate 1e-6. Global batch 256 prompts. 100 optimization steps. Mini-batch 16.
- 5 rollouts per question (the group size).
- KL coefficient 0.001 (a small penalty for drifting from the starting model). The KL term is in the objective (p4 Eq. 1).
- Clip ratio 0.2, gradient clip 1.0, prompt up to 1024 tokens, response up to 4096 tokens, vLLM for sampling.
- The table lists the advantage estimator as "GAE (λ = 1.0, γ = 1.0)" (GAE is generalized advantage estimation, normally used with a learned value model). This contradicts the GRPO description in the text (p4), so I treat it as a config-label slip.
- No LoRA is mentioned for RL. SFT was full-parameter. Hardware: 4 A100s, about 20 A100 GPU-hours per 100 steps (p12 A.2).
- **Group normalization.** The text says the advantage comes from "group-wise reward normalization" (p4). It never says whether rewards are divided by the group's standard deviation, which is what `scale_rewards` controls. Nothing in the paper settles that question.
- Not reported: sampling temperature, evaluation decoding settings, random seeds, loss variant (for example dr_grpo or a sequence-mean loss).

**Reward (p5 Eq. 2 to 4, p6 Eq. 6).** Total reward = format reward + task reward.
- Format reward: 1 if the `<thinking>`/`<answer>` tags and the `\boxed{}` wrapper are valid, otherwise 0 (p5 Eq. 3).
- Answerable question: +1 for a correct answer, **-1 for a boxed "I don't know"**, **0 for a wrong answer** (p5 Eq. 4). Wrong answers are not penalized; declining an answerable question is.
- Unanswerable question: 1.0 for "I don't know" plus a clarification that a 3B verifier (xVerify-3B-Ia, a small judge model) accepts; 0.3 for "I don't know" with a rejected clarification; 0 for answering (p5 to p6 Eq. 6). The printed equation has a typo: both rows say "= Correct" (p6).
- Effective totals, with valid format:

| Case | What the model did | Total reward |
|---|---|---|
| Answerable | right answer | 2 |
| Answerable | wrong answer (a guess) | 1 |
| Answerable | declined | 0 |
| Unanswerable | answered anyway (hallucinated) | 1 |
| Unanswerable | declined, verifier rejects the clarification | 1.3 |
| Unanswerable | declined, verifier accepts the clarification | 2 |

So on answerable questions, a guess beats declining by 1 point. On unanswerable questions, declining beats guessing by only 0.3 points unless the clarification passes the verifier. This is roughly the opposite of abstain-sql's scheme (0 for declining an answerable question, -c for a wrong answer).

**Evaluation (p6 §5.1 to 5.3).**
- Abstain-Test: about 2.9K items built from AbstentionBench subsets plus the SUM test split (p4 §3.2).
- Abstain-QA: multiple choice with the "I don't know" option removed (p6, p14 B.3).
- SelfAware: refusal rate on unanswerable questions only (p14 B.4).
- The judge is o4-mini for clarifications and for non-math answers (p6 §5.2, p22 Fig. 14).
- Metrics:
  - A-Acc: accuracy on answerable questions.
  - A-FU: false "unknown", meaning the share of answerable questions the model declines.
  - A-Acc_c: accuracy on the answerable questions the model chose to answer.
  - U-Ref: refusal rate on unanswerable questions.
  - U-Clar: refused and gave a clarification the judge accepts.
  - U-Clar_c: share of refusals that came with an accepted clarification.

## 2. Main findings with numbers

### Base 3B versus Abstain-R1 on Abstain-Test (p7 Table 1)

| Metric | Qwen2.5-3B base | Abstain-R1 | Change |
|---|---|---|---|
| Answerable accuracy (A-Acc) | 48.8 | 57.2 | +8.4 |
| Answerable declined (A-FU) | 18.8 | 20.4 | +1.6 |
| Accuracy when it answers (A-Acc_c) | 60.1 | 71.9 | +11.8 |
| Unanswerable refused (U-Ref) | 9.4 | 68.1 | +58.7 |
| Refused with good clarification (U-Clar) | 0.6 | 55.1 | +54.5 |

Abstain-R1's U-Clar_c (the share of refusals with a good clarification) is 80.9, up from 6.4.

### Abstain-QA and SelfAware (p7 Table 1)

These benchmarks were not used in training.
- Abstain-QA: answerable accuracy 52.9 → 53.3, answerable declined 15.3 → 16.8, unanswerable refused 30.0 → 40.1.
- SelfAware: unanswerable refused 82.3 → 91.4.

### Bigger is not more reliable (p7 Table 1, p1 Fig. 1)

Bigger prompted models do not abstain better in a steady way. U-Ref (unanswerable refused) on Abstain-Test:

| Model | Unanswerable refused (U-Ref) |
|---|---|
| Qwen2.5 7B | 47.2 |
| Qwen2.5 32B | 56.9 |
| Llama3.1 8B | 33.8 |
| DeepSeek-V3 | 58.4 |
| DeepSeek-R1 | 52.2 |

The untrained 3B declines the most answerable questions of all the prompted models: A-FU (answerable declined) is 18.8 for the 3B against 8.5 to 12.7 for the larger ones.

### Ablations on Abstain-Test (p8 Table 2)

Each row removes 1 part of the recipe.

| Variant | Answerable accuracy | Answerable declined | Unanswerable refused | Good clarification |
|---|---|---|---|---|
| No SFT | 53.3 | 12.5 | 65.1 | 8.5 |
| No RL | 55.4 | 17.3 | 51.9 | 37.0 |
| No unanswerable data | 67.5 | 0.5 | 4.4 | 3.1 |
| No clarification reward | 55.9 | 17.2 | 64.5 | 50.2 |
| Full Abstain-R1 | 57.2 | 20.4 | 68.1 | 55.1 |

- Without unanswerable training data the model almost never declines anything, and answerable accuracy is highest.
- Without SFT, RL alone still teaches refusal (65.1) with fewer false declines (12.5) than the full recipe. It fails only at clarification (8.5). The authors explain this by a sparse reward, because the strict verifier rarely accepts clarifications (p8 §6.4, p15 C.1).

### Penalty for declining an answerable question (p8 Table 3, §6.5)

| Decline penalty | Answerable accuracy | Answerable declined | Unanswerable refused | Good clarification |
|---|---|---|---|---|
| 0 (none) | 46.1 | 36.2 | 82.4 | 63.8 |
| -0.5 | 57.1 | 22.8 | 63.9 | 50.4 |
| -1 (final) | 57.2 | 20.4 | 68.1 | 55.1 |

With no penalty, declining an answerable question ties with a wrong answer (both score 0). The model then over-refuses: 36.2% of answerable questions are declined, and accuracy falls below the untrained base (46.1 against 48.8). The authors call the effect "not linear": the -1 penalty beats -0.5 on every column. But the gap is 0 to 4 points from a single run each.

### Clarification weight sweep (p8 Fig. 6, read from the plot)

The unanswerable total is fixed at 1, so raising the clarification weight lowers the refusal weight.
- Unanswerable refused: about 72.4 / 74.5 / 70.3 / 68.1 / 72.4 at clarification weights 0.1 / 0.3 / 0.5 / 0.7 / 0.9.
- Answerable declined: about 27.4 / 25.3 / 22.2 / 20.4 / 27.6 at the same weights.
- Answerable accuracy: about 53.3 to 57.3.

The final weight of 0.7 has the lowest unanswerable refusal and clarification scores but the best answerable-side numbers. The authors call it the best trade-off (p9). The swings are non-monotonic, meaning they go up and down rather than in one direction. They are 4 to 7 points, from single runs.

### Training dynamics (p7 to p8 Figs. 4 and 5, §6.3)

- Mean response length rises from about 790 to 845 tokens in the first 10 steps, then falls to about 640 tokens by step 100.
- The per-step abstention rate, clarification correctness and answerable accuracy all rise together over 100 steps.
- No collapse and no plateau are reported.

### Prompting and SFT alternatives (p9 Table 4, §6.6)

- 5-shot in-context learning (example Q&As in the prompt) on the 3B: unanswerable refused 59.2, answerable declined 23.2, answerable accuracy 50.4. A single unanswerable example in the prompt is enough to trigger refusals (p9).
- SFT-ALL (SFT on extra DeepSeek-V3 traces, trained as long as RL): unanswerable refused 78.4, but answerable declined rises to 24.1, the worst false-decline rate of the trained variants, and answerable accuracy falls to 47.1.

### Per-domain results (p15 to p19 Tables 10 and 11)

- Math, the training domain: answerable accuracy 46.6 → 71.2, answerable declined 4.5 → 0.4, unanswerable refused 6.4 → 68.6.
- Over-refusal grows outside math:
  - World knowledge: answerable declined 21.5 → 39.0, accuracy 42.5 → 37.0.
  - Medical: answerable declined 5 → 11.
  - Ethics: answerable declined 0 → 8, accuracy 95 → 87.
  - Reading comprehension: answerable declined 23.5 → 29.0.
  - PopQA (a subset of Abstain-QA): answerable declined 8.6 → 12.0.
- MMLU unanswerable refusal does not move (15.0 → 14.6).

### Judge reliability (p14 to p15 Tables 7 to 9, p17 E.2.3)

- The training verifier agrees with o4-mini on 612 of 821 Abstain-Test clarifications, about 75%.
- On SUM it agrees on only 78 of 174. The disagreement is one-sided: 94 cases where o4-mini accepts and the verifier rejects, against 2 the other way. The verifier is a strict, sparse reward.
- Two human raters agree with each other 94% of the time. o4-mini agrees with their consensus 86% of the time, and it is stricter than the humans.

## 3. Repair or fix proposed

The paper's fix is the reward itself:
- a -1 penalty for declining an answerable question, to stop over-refusal;
- graded reward on unanswerable questions (0.3 for declining, 1.0 for declining with a correct clarification);
- an SFT cold start.

Effects against the untrained base on Abstain-Test:
- unanswerable refused 9.4 → 68.1;
- answerable accuracy 48.8 → 57.2;
- answerable declined 18.8 → 20.4.

Against no decline penalty, the -1 penalty cuts answerable declines from 36.2 to 20.4 and lifts accuracy from 46.1 to 57.2 (p8 Table 3). It is not a fix for collapse or for group-normalization effects; the paper does not study either.

## 4. Seeds and variance

- No seeds are reported.
- No repeated runs, no error bars, no confidence intervals, no standard deviations. Every table cell is a single number (searched the full text; Tables 1 to 4 and 10 to 11).
- Every ablation and sweep is 1 run per setting. The differences the paper interprets are 2 to 7 points: -0.5 against -1 in Table 3, the clarification sweep in Fig. 6, and SFT against RL. With no variance reported, I cannot tell whether those differences are real or noise.

## 5. Checking my report's claims

### Abstain-R1

| Claim in my report | Verdict | Evidence |
|---|---|---|
| Trains only Qwen2.5-3B | True | p4 §4.1, p6 §5.3, p12 to p13 Tables 5 and 6; other models are only evaluated |
| About 70% answerable, 30% unanswerable training data | True for RL; partly true overall | RL mix p4 §3.3; the SFT stage is about 1:1 (p13 B.1) |
| Removing the decline penalty causes over-refusal | True | p8 Table 3: answerable declined 20.4 → 36.2, accuracy 57.2 → 46.1 |
| False refusal 18.8% before training, 20.4% after | True, with a caveat | p7 Table 1 on Abstain-Test; "before" is the prompted base, not the SFT model (17.3, p8 Table 2) |
| No seeds or error bars | True | none anywhere in the paper |

### Abstention as an Action (claims checked against this PDF)

All of these claims are **not in this paper**:
- the group-normalization proof;
- the +1/-λ/0 drift to refuse everything;
- the 7B collapse and recovery between steps 6.3k and 7.9k;
- 3 seeds at 1.5B;
- the July 2026 date.

This PDF predates that paper (April 2026) and never cites it.

### Hallucination Tax (claims checked against this PDF)

All of these claims are **not in this paper**:
- the more-than-80% cut in refusal;
- the 10% fix;
- the 0/1/10/30/50% mixes.

This PDF only describes the Hallucination Tax qualitatively, as models inventing missing conditions (p1, p2), and reuses its SUM data (p4). It gives none of those numbers.

## 6. What bears on abstain-sql's decisions

**1. Penalty for declining an answerable question.** This is the paper's clearest result (p8 Table 3).
- With 0 cost for declining an answerable question, their 3B declined 36% of answerable questions.
- abstain-sql also charges 0 for that decline, and our 2B declines 17%.
- Our tie structure differs. We charge -c for a wrong answer, so declining strictly beats a likely-wrong guess. Their no-penalty arm made declining tie with a wrong answer.
- The direction still transfers: a small decline cost on answerable questions is the lever they found for small-model over-refusal.
- Their evidence for the size of that cost (-0.5 against -1) is single-run and within about 2 points.

**2. Over-refusal is a small-model property.**
- Their untrained 3B already declines 18.8% of answerable questions; the 7B to 671B models decline 8.5 to 12.7% (p7 Table 1).
- That matches our pattern: the 2B at 17%, the 4B and 9B at 0.1 to 0.2%.
- RL did not create their 3B's over-refusal; it kept it (18.8 → 20.4).
- It also spread into domains far from training: world knowledge 21.5 → 39.0 (p19 Table 11).
- The paper only trains 1 size, so it cannot say how size changes the training dynamics.

**3. Answerable to unanswerable mix.**
- Their 70/30 RL mix matches our 65 to 70% answerable.
- Dropping unanswerable data entirely gives 4.4% unanswerable refusal and 0.5% false declines (p8 Table 2).
- They never sweep the ratio, so the paper offers no evidence for a better ratio than ours.

**4. `scale_rewards` and the penalty value c.**
- The paper says advantages use group-wise normalization (p4) but never says whether it divides by the group's spread.
- Its config table mislabels the estimator as GAE (p13 Table 6).
- It does not vary any wrong-answer penalty; wrong answers score 0.
- So it says nothing about our finding that c = 0.5 and c = 1 behave alike, or about our c = 4 `scale_rewards=True` run.

**5. Zero-variance groups.**
- These are groups where all sampled answers get the same reward, so GRPO gets no learning signal. They are not discussed.
- Their reward has more levels than ours: format 0/1 plus 0.3/1.0 on unanswerable and -1/0/+1 on answerable. More levels plausibly makes all-equal groups rarer.
- That is my inference; the paper does not measure it.
- Relevant to our 9B's 75% zero-variance groups: partial credit is a known way to add variance, but this paper gives no evidence on it.

**6. Collapse risk and run length.**
- 100 steps, KL 0.001, 5 rollouts, lr 1e-6, full-parameter.
- All tracked metrics rise together, with no collapse (p8 Fig. 5).
- This is 1/3 of our 300 steps, with a KL anchor we do not use (our beta is 0).
- It gives no evidence about collapse after 100 steps or without KL.

**7. What to log.** Their per-step plots track:
- refusal rate on unanswerable questions;
- clarification correctness;
- accuracy on answerable questions;
- mean response length, which fell about 20% over training (p7 to p8 Figs. 4 and 5).

Their evaluation splits answerable accuracy, answerable declines, accuracy among answered questions, and unanswerable refusals (p6 §5.1). For us, every per-step log and every evaluation should report these on the answerable and unanswerable halves separately:
- decline rate on answerable questions;
- decline rate on unanswerable questions;
- wrong-answer rate on answerable questions;
- accuracy among answered questions;
- response length.

A single reward curve hides the over-refusal they found.

**8. SFT cold start.** Not needed for refusal alone.
- RL from the instruct model reached 65.1% unanswerable refusal with fewer false declines (12.5) than the SFT-started model (20.4) (p8 Table 2).
- Our setup has no clarification target, so skipping SFT is consistent with their evidence.

**9. Judge strictness.**
- Their training verifier rejected about half of the clarifications o4-mini accepted (p15 Table 9).
- Any LLM-judged reward we add would need an agreement check like theirs.
- Our SQL execution check does not have this problem.

**10. Seeds.**
- None of their trade-off claims carry variance.
- Our 2B differences between c = 0.5 and c = 1 (about 1 point) are smaller than the single-run swings they interpret (2 to 7 points).
- That supports running seeds before reading anything into small differences.
