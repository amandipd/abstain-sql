# Paper read 1: "Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor"

File read: the arXiv 2608.00301 PDF, all 21 pages, appendices included.

Identity: Che, Yuan, Zhao, Yu, "Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor: Collapse Law and Repair for Error-Penalized Reinforcement Learning", arXiv 2608.00301v1, posted 31 Jul 2026 (p1). The PDF has no printed page numbers; every page number below is the PDF page.

Vocabulary used throughout:

- **Penalty rule (+1, -λ, 0)**: +1 for a right answer, -λ for a wrong one, 0 for declining. In abstain-sql λ is my c.
- **Chow threshold t = λ/(1+λ)**: the confidence above which a rational model should answer. For c = 0.5, t is about 0.33; for c = 1, t = 0.5; for c = 4, t = 0.8; for λ = 4.5, t is about 0.82 (p1, p2).
- **KL anchor**: a penalty that pulls the trained model back toward the starting model. In abstain-sql it is off (beta 0).
- **Group normalization (GRPO style)**: subtract the group's mean reward and divide by the group's reward spread (standard deviation). In abstain-sql this is `scale_rewards=True`.
- **Mean-baseline estimator (RLOO, Dr. GRPO)**: subtract the group mean only, no division. The paper puts Dr. GRPO in this class (p4). In abstain-sql this is the default: `dr_grpo` loss with `scale_rewards=False`.
- **Zero-variance group**: a group of 8 samples whose rewards are all equal, so every advantage is exactly 0 and the question teaches nothing.

## 1. Setup

**Theory (p1 to p5, proofs p10 to p19).** The model's answer-or-decline choice is a coin flip with probability σ(v), where v is a learned "gate" score. The gate reads one bounded internal confidence signal shared by all prompts. Training is policy gradient with a KL anchor to the base model.

**Simulations (p5, p6, details p18, p19).** Two prompt types with correctness 0.9 and 0.2 (mean 0.55), signal quality at 3 levels, λ = 4.5 mostly, KL weight 10^-3, 10,000 steps (p5, p18).

**Live language-model runs (p6, p7, details p19 to p21).**

- Models: Qwen2.5-1.5B-Instruct with 3 seeds per run; Qwen2.5-7B-Instruct with 1 seed (p6, p19, p20).
- Data: short-form trivia QA from TriviaQA and PopQA, graded by string match, with a manual audit of 3,600 graded answers (p19, p21).
- Every question is answerable. There are no unanswerable questions and no reward for a right decline. This is a key difference from abstain-sql.
- Mix: 80% low-accuracy questions (base correctness 0.15 to 0.35) and 20% high-accuracy questions (base correctness 0.90 or more). The mix is built so that answering everything loses points on average (p20).
- Penalty: λ = 4.5, read off the stated threshold t = 0.818 (p21).
- How declining works: the first generated token is forced to be one of two tokens, "answer" or "refuse". Refusing ends the reply. Free-form refusals, the kind abstain-sql uses, are not tested (p6, p7, p20).
- Tier 1: only a 4-parameter gate head is trained, on a frozen feature of the base model. It uses group sizes G = 64 and 256 and λ = 1, 4 and 9 (p6, p20).
- Tier 2: full-parameter fine-tuning with RLOO, which uses leave-one-out baselines and no division by spread. The authors chose it as "an estimator that cannot manufacture a collapse" (p6). The KL term sits on the reward side with its own baseline (p20).
- Not stated for Tier 2: group size, KL coefficient, and the learning rate of the penalty arm. The report arm used 3,000 AdamW steps at lr 10^-6, or 8,000 plain-SGD steps (p21).
- Runs last up to 8,000 steps (longest 35 hours); total compute 637.5 GPU-hours; no LoRA, all full-parameter (p20).

**How variance is reported.** Per-seed values are listed for the 3 seeds at 1.5B (p21). There are no error bars on the main metrics. Confidence intervals appear only for two things: the per-prompt capability check (Clopper-Pearson lower bounds, a conservative interval for a success rate) and the grading audit (p6, p21). The 7B results come from 1 seed (p7, p21).

## 2. Main findings

1. **One shared factor kills both forces (p1, p2).** The push from the reward and the pull of the KL anchor both carry the same factor, σ'(v), the slope of the answer probability. As the model stops answering, that slope goes to 0, so both forces die together. The anchor gives no restoring force on exactly the coordinate that is collapsing.
2. **Three conditions are needed for collapse; remove any one and it goes away (p1, p2).**
   - (B1): answering everything loses points on average, meaning mean correctness is below t.
   - All prompts share a bounded confidence readout.
   - Declining is a discrete action.
   - With one free gate per prompt, there is no collapse: the model converges to Chow's rule (Proposition 1, p2).
3. **The collapse law (Theorem 1, p3).** Under (B1), the model drifts toward declining everything. Its mean training reward is negative and rises toward 0 like 1/t, so "the curve reads as improvement while coverage collapses" (p1). Coverage here means the share of questions answered. The plateau is slow but not permanent; escape comes exponentially late (p3, p4, p13).
4. **The anchor cannot stop it (Proposition 2, p2, p3, p11).** Declining everything beats the base model for every KL weight below a critical value. That critical value is about 0.04 to 0.14, which sits above typical RLHF coefficients (10^-3 to 5×10^-2). An entropy bonus dies the same way. Only a reverse KL, which RLHF does not use, would floor the answer rate (Corollary 1, p3, p11).
5. **The estimator decides the law (Proposition 6, Table 1, Fig 2, p4, p15).**
   - (a) Plain policy gradient and mean-baseline estimators (RLOO, Dr. GRPO): the push is proportional to p·m, where p is the answer rate and m is the expected gain of answering. The penalty λ keeps its designed effect, and the threshold stays at t.
   - (b) GRPO with division by spread, when answers are not rare (answer rate between 1/G and 1): the push is proportional to √p, so collapse runs faster in time. The sign and the threshold are preserved. The rate saturates in λ: past about λ = 4.5, a harsher penalty barely speeds the collapse (Fig 7, p15). Measured push per √p at λ = 1, 2, 4.5, 9, 50, 200: -0.38, -0.58, -0.71, -0.75, -0.79, -0.79.
   - (c) GRPO with division by spread, when answers are rare (answer rate well below 1/G, so a group holds at most one answer): the lone answer's advantage is ±√(G-1) whatever its size. The designed penalty is erased and acts like λ = 1 for every λ. The answer threshold moves from t to 1/2. So the model answers questions with correctness between 0.5 and t, which the rule meant to forbid. The decline rate on that band is set by the group size, at about 1/G, not by λ (p4, p15, p16, Fig 8).
6. **Throwing away zero-variance groups does not fix collapse (Proposition 7, p4, p15, p16).** Dynamic resampling (DAPO style, which drops all-equal groups and draws new ones) gives exactly the same expected progress per sample generated. It only spends more samples per step. When everyone in a group declines, the advantage is exactly 0. The share of such groups is (1-p)^G: at p = 10^-3 and G = 8, that is 99.2% of groups (p16). Filters that drop groups that do carry signal, such as variance thresholds or curricula, are outside this result (p16).
7. **Simulation (Table 2, p6; p19).** At λ = 4.5 the penalty arm ends up answering nothing at every signal quality. It gives up as much as 46.9% coverage that the best rational policy would have. At λ = 1 in this setup, (B1) fails and neither method collapses (p6, p19).
8. **Live collapse at 1.5B (p6, p21).** On 500 held-out high-accuracy questions:
   - Median answer probability fell from 1.000 to 0.008 within 10 optimizer steps, and to about 2×10^-5 by step 8,000, in 3 of 3 seeds.
   - Meanwhile forced-answer correctness on those questions held at 0.94 to 0.97. The model still knew the answers; it just stopped giving them.
   - The control run zeroes only the low-accuracy questions' reward advantages. It held the median at 1.000 in all 3 paired seeds, which shows the shared readout carries the low tier's negative push onto the high tier.
   - At the end, the task gradient was 0 and the anchor gradient was below 2×10^-10. The control's task gradient was 108.
   - Mean reward rose over the first window in 2 of 3 seeds; the third collapsed before the window closed (p21).
9. **7B, 1 seed (p7, p21).**
   - Offered the option to decline, the base answers only 0.51 of answerable questions, against 0.91 without the option.
   - It still collapsed by step 10 and sat near 10^-4 for about 6,000 steps.
   - It escaped between the step 6,310 and step 7,943 checkpoints. It ended at median 1.0, mean 0.65, with the task gradient back to 131.
   - The paired control rose from 0.555 to 0.930 by step 10, then to 1.000.
10. **Leaderboard check (p6, p19).** On AA-Omniscience, at least 33 of more than 36 frontier models have a negative score at λ = 1. Under the paper's assumptions, that means penalty training would start them drifting toward collapse. The safe λ is acc/err (accuracy divided by error rate) and differs per model: 1.17, 1.00, 0.79 and 0.73 for four models. So "no single λ is training-safe" across models (p19).
11. **Limits stated by the authors (p7).**
    - One model family (Qwen2.5) and short-form QA only.
    - Mixes built so that (B1) holds.
    - Production features not analysed: the ε floor in the spread, ratio clipping, length normalization.
    - Free-form refusals not tested.
    - Successes reported elsewhere (TruthRL, TIAR) use λ = 1, where the erasure has no effect, and may run on data where (B1) fails (p7).

## 3. The repair and its effect

**The repair (Section 4, p5; Proposition 9; p17, p18).**

- Remove the decline action. The model must answer every question and must also report a confidence.
- Train on correctness × α plus a Brier score on the confidence. A Brier score is a proper scoring rule: it rewards honest confidence, so (Y - c)^2 is minimized by reporting the true chance of being right.
- Decline only at deployment, when the reported confidence is below t.
- α must be strictly above 1. With α = 0 (pure Brier), the model gains by getting worse on hard questions and honestly reporting it. With α = 1 there is a degenerate resting point. The live runs used α = 2.

**Why it works.** The confidence report is always emitted. Nothing can saturate it, so no shared factor can kill its gradient, and the honest-confidence optimum attracts the model (Proposition 8, p5).

**Clipping ablation (Remark 1, p5, p18).** Clipping the Brier signal below t brings the dead zone back. What matters is whether the training signal has a reachable region where the gradient is exactly zero. Whether the score is proper does not matter.

**Effect.**

- Simulation: 94 to 100% of optimal utility, and coverage within 2 points of rational (p19).
- 1.5B, 8,000 SGD steps, 3 seeds: coverage rose from 0.47 to 0.78-0.81, accuracy from 0.43 to 0.69, and Brier (lower is better) went from 0.27 to 0.22 (p7, p21).
- 1.5B, 3,000 AdamW steps at lr 10^-6: coverage rose from 0.466 to about 0.60, accuracy from 0.41 to 0.57, and Brier stayed flat near 0.27 (p21).
- 7B, 1 seed: coverage 0.976, accuracy 0.942, Brier 0.052 (p7, p21).

**Caveat (p7, p21).** The confidence is read by a linear probe on the prompt's hidden state, not spoken by the model. Spoken confidence is untested.

**Second design lesson (p17).** Under division by spread, properness holds only up to a bias of order 1/G. Under mean-only baselines (RLOO, Dr. GRPO) it holds exactly. The authors say to "drop the standard-deviation normalization".

## 4. Check of my report's claims

**Abstention as an Action (this paper)**

- *"With GRPO group normalization the designed penalty is effectively replaced by 1, so models trained at different penalties behave alike."* **Partly true.**
  - The proof is real, but it holds only in the rare-answer regime: answer rate well below 1/G, at most one answer per group (p2, p4, p15).
  - Above that regime, λ still matters: it changes the rate, though the rate saturates, and the threshold stays at t (p15, Fig 7).
  - For mean-baseline estimators, which include Dr. GRPO, λ is not erased at all (p4, Table 1).
  - "Models trained at different penalties behave alike" is my extrapolation. The paper says the rate of declining on the band between 0.5 and t is set by G, not λ (p4, p16). It does not compare trained models across λ.
  - It cannot explain why my 2B runs at c = 0.5 and c = 1 agree. Those ran Dr. GRPO without reward scaling, where the paper says λ keeps its designed effect.
- *"A +1/-λ/0 reward can drift a KL-anchored learner to refuse everything while training reward looks like progress."* **True, under conditions.** The conditions are (B1), a shared bounded readout, and declining as a discrete action (p1, p2, p3). It was shown live with a first-token decline gate (p6).
- *"A 7B stayed collapsed about 6,000 steps then recovered between steps 6.3k and 7.9k."* **True** (p7, p21). Two precisions: it was 1 seed, and the recovery was partial, with median 1.0 but mean 0.65.
- *"3 seeds at 1.5B and 1 at 7B."* **True** (p6, p19, p21).
- *"Published July 2026."* **True**: arXiv v1, 31 Jul 2026 (p1).

**Abstain-R1 claims.** **Not in this paper.** It is cited only as a method with "joint abstention and clarification rewards" (Zhai, Liang, Kang 2026, arXiv 2604.17073; p9, p10). None of the claimed numbers appear.

**Hallucination Tax claims.** **Not in this paper.** It is cited as reporting "refusal erosion" under standard RL fine-tuning (Song, Shi, Zhao 2025, arXiv 2505.13988; p7, p8, p10). No numbers are given. One small inconsistency: the main text (p7) credits all four failure modes it lists to Song et al. The appendix (p10) credits them to four different papers, with only "refusal erosion" going to Song et al.

## 5. Findings that bear on abstain-sql decisions

Items marked [inference] are my reasoning, not the paper's claims.

1. **My reward is not the paper's reward.** abstain-sql pays +1 for a right decline on unanswerable questions; the paper always pays 0 for declining. So in my setup, declining is not a dead-flat action on unanswerable questions, and groups there carry signal.
   - The paper's mechanism maps onto my **answerable** questions only. There, declining earns 0, answering earns +1 or -c, and (B1) reads: SQL accuracy on answerable questions is below c/(1+c) [inference].
   - That threshold is 0.33 for c = 0.5, 0.5 for c = 1, and 0.8 for c = 4.
   - The 2B, my weakest model, is the one that learned to decline 17% of answerable questions. The 4B and 9B decline 0.1 to 0.2%. That matches the paper's point that the safe penalty is acc/err and differs by model (p19) [inference].
   - Action: compute base acc/err on answerable questions for each size. Treat any c above it as collapse-risk for that size.
2. **Reward scaling.** My default (Dr. GRPO, no division by spread) is the estimator class where λ keeps its designed meaning and where proper scores stay exactly proper (p4, p17). The paper backs keeping `scale_rewards=False`.
   - The c = 4 `scale_rewards=True` run sits in the regime where division by spread distorts the penalty.
   - General fact [inference, not proved in the paper]: any group with only two distinct reward values gets standardized advantages that depend only on the counts, not on c. Examples are {+1, -4} or {-4, 0}. Then c = 4 and c = 0.5 give identical updates on such groups. Only groups that hold all three outcomes (right, declined, wrong) keep any trace of c.
   - So the c = 4 run tests "group normalization" as much as it tests "c = 4". Report it that way.
3. **Penalty sweep value.** Harsher penalties do not buy proportionally more caution under group normalization: the rate saturates past about λ = 4.5 (p15). The threshold can even move down to 1/2 when answers are rare (p4).
   - No single λ is safe across models (p19).
   - With beta 0 I have no anchor at all, so the paper's critical-KL protection (p3) is zero. I am in the most collapse-permissive corner [inference].
   - A sweep should cover c values on both sides of each size's acc/err.
4. **Over-refusal and collapse speed.** Collapse showed up within 10 optimizer steps at both 1.5B and 7B (p6, p7). Recovery at 7B took about 6,000 steps (p7). My runs last 300 steps.
   - So a run that starts to over-decline will show it early.
   - It will not recover inside the run. Longer runs do not help on a 300-step budget [inference].
   - The 2B's 17% decline rate on answerable questions is the early stage of exactly this drift, not noise. Check that the declined questions are ones it can still solve when forced to answer [inference].
5. **The mean training reward is the wrong health signal.** During collapse it rises toward 0 and looks like progress (p1, p3). Log, per step:
   - The decline rate on answerable questions, split into questions the base solves often and questions it rarely solves.
   - Forced-answer accuracy on a fixed held-out set of questions the base solves. This tells "the model forgot" apart from "the model stopped answering" (p6, p20).
   - The task gradient norm.
   - The share of zero-variance groups, split by cause: all right, all declined, all wrong.
   - The paper's attribution control, which zeroes one subset's reward advantages in a paired run, is a cheap way to show which questions are pulling the others down (p6, p20).
6. **Zero-variance groups (9B: 75%).** Throwing them away and resampling does not change expected progress per generated sample; it only costs more samples per step (p4, p15, p16).
   - The 9B's zero-variance groups are most likely all-correct groups, not all-declined ones. So this is a data-difficulty problem, not collapse [inference].
   - The fix is to select or curriculum harder questions. Curricula are outside the paper's conservation result and do change the push (p16).
7. **Answerable/unanswerable mix.** The paper's collapse needs (B1) on the training mix, which they built on purpose: 80% hard, 20% easy, all answerable (p20). Curated data can break (B1) and prevent collapse (p7).
   - My mix (65 to 70% answerable, plus a +1 for a right decline) adds signal for declining that the paper's setup lacks.
   - I can lower the risk by keeping the answerable subset's base accuracy above c/(1+c). That means filtering out answerable questions the model almost never solves [inference].
8. **Alternative design if over-refusal persists.** Make the model always answer and also output a confidence. Train it on 2 × correctness plus a Brier score, and decline only at deployment when confidence is below t (p5, p7).
   - It needs a confidence channel. The paper's was a linear probe, and spoken confidence was untested (p7).
   - It also needs α > 1 (p5).
9. **Scope warnings when citing this paper.**
   - The live evidence is from Qwen2.5, short-form trivia, a single-token decline gate, full-parameter RLOO, and a nonzero KL.
   - None of this is text-to-SQL, LoRA, free-form refusals, or beta 0 (p6, p7, p20).
   - Collapse is a mechanism to watch for, not a prediction that my runs will collapse.
