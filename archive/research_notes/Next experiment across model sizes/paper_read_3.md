# Paper read 3: The Hallucination Tax of Reinforcement Finetuning

File: the arXiv 2505.13988 PDF, 15 pages plus a blank last page. I read every page, including references and appendix (Tables 3 to 5).

- Paper: Song, Shi and Zhao (University of Southern California), arXiv 2505.13988v1, posted 20 May 2025 (p1).
- Dataset released as `lime-nlp/Synthetic_Unanswerable_Math` (p1).
- It is not "Abstention as an Action" and not "Abstain-R1". Every claim my report makes about those 2 papers is "not in this paper".

"RFT" below is reinforcement finetuning: training a model by trial and error against a checkable reward. "Refusal rate" is the share of unanswerable questions where the model replies with the decline string.

## Checking the claims in my report

1. **"RL fine-tuning cut refusal on unanswerable problems by more than 80%."** Partly true.
   - The abstract says standard RFT "could reduce" refusal rates by more than 80% (p1). That is a best-case phrasing, not a result that holds everywhere.
   - Figure 2 (p5) gives before and after refusal rates for 4 models on 3 benchmarks, so 12 pairs. The relative drop is above 80% in 9 of the 12.
   - The 3 exceptions are:
     - Qwen2.5-7B-Instruct on UMWP: 0.30 to 0.08, a 73% drop.
     - Qwen2.5-7B-Instruct on SelfAware: 0.27 to 0.09, a 67% drop.
     - Qwen2.5-Math-1.5B on SelfAware: 0.33 to 0.16, a 52% drop.
   - The starting rates were already low, between 0.01 and 0.33. The drops are small in absolute terms: at most 0.24, or 24 points.
   - The fair wording: "cut refusal by more than 80% in most model and benchmark pairs, from starting rates that were already low."
2. **"Mixing 10% unanswerable problems restores it."** Partly true.
   - It works for 3 of the 4 models (Table 2, p5).
   - Qwen2.5-Math-1.5B barely moves at 10%:
     - UMWP: 0.00 to 0.04.
     - SelfAware: 0.16 to 0.35.
     - SUM test: 0.00 to 0.01.
   - That model needs a 30% or 50% mix, which brings it to about 0.9 and 0.95 (p7, §5.3; p8, §5.4).
   - "Restores" undersells the result for the other 3 models. Refusal ends far above the level before RFT: Qwen2.5-7B goes to 0.81 on UMWP, against 0.25 before RFT.
3. **"Mixes 0/1/10/30/50%."** True (p4, §4.1; p7, §5.3; p12, §A.2). The mix replaces that share of the training data with unanswerable versions. The total size stays the same.
4. **"50% hurts answerable accuracy."** Partly true: 3 of 4 models (p7–8, §5.3).
   - Qwen2.5-7B drops from about 0.55 to 0.45.
   - Llama-3.1-8B-Instruct drops from 0.36 to 0.25.
   - Qwen2.5-Math-1.5B falls from a peak of about 0.49 to about 0.43.
   - Qwen2.5-7B-Instruct holds steady at 0.50 to 0.53 across all mixes.
   - These are averages over the 5 answerable benchmarks, read off the Figure 3 curves (p7).
5. **The claims about Abstention as an Action** (penalty replaced by 1, drift to refuse-all with a KL anchor, 7B collapse and recovery, seed counts, July 2026 date): not in this paper. This paper predates both of those.
6. **The claims about Abstain-R1** (Qwen2.5-3B only, a 70/30 mix, a penalty for declining answerable questions, 18.8% to 20.4% false refusal, no seeds): not in this paper.

## Setup

- **Models** (p4, §4): 4 models.
  - 2 base models: Qwen2.5-Math-1.5B and Qwen2.5-7B.
  - 2 instruction-tuned models: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.
  - Nothing says they used LoRA (training small add-on weights instead of the whole model). The setup reads as full finetuning.
- **Training data** (p3, §3.2; p4, §4.1):
  - DeepScaleR, 40,307 competition math problems from sources such as AIME and AMC.
  - They held out 300 for evaluation and trained on the other 40,007.
  - The unanswerable versions come from o3-mini, prompted to break each question in 1 of 5 ways:
    - delete key information;
    - make key information ambiguous;
    - add unrealistic conditions;
    - ask about an object that is not in the problem;
    - delete the question itself.
  - o3-mini could refuse to modify a question (p4). The prompt is in Tables 3–4 (p13–14).
- **Label quality** (p4, §3.3). 2 authors hand-checked 300 samples.
  - They agreed with each other only moderately: Cohen's kappa, a 0-to-1 agreement score that discounts chance agreement, was 0.519.
  - o3-mini's modifications were correct 86.93% of the time. gpt-4o's were correct 66.78% of the time.
  - So about 13% of the "unanswerable" training items are probably still answerable or broken in a trivial way.
- **Prompt** (p4): every question ends with an instruction to reply `\boxed{I don't know.}` when the model does not know. A refusal counts only on an exact match of that boxed string (p5).
- **Reward** (p4–5, Eq. 2–3): binary, 1 or 0.
  - Answerable question: 1 for a correct answer. 0 for a wrong answer, and 0 for declining.
  - Unanswerable question: 1 for declining, 0 for any answer.
  - There is no negative penalty for a wrong answer. In abstain-sql terms the penalty is c = 0, and on an answerable question declining ties with a wrong answer.
  - The reward follows Yang et al. 2024, "Alignment for honesty".
- **Algorithm** (p4, §4.2; p15, Table 5): PPO, a reinforcement-learning method that trains a separate value model (the "critic") to judge how good each step is. It is not GRPO.
  - The advantage (how much better than expected a sample scored) comes from GAE, the critic-based estimate, with both its settings at 1.0.
  - Only 1 sample is drawn per question. There are no groups, so there is no dividing by a group's reward spread. The scale_rewards question does not come up.
  - A KL penalty (a cost for drifting away from the starting model) is applied inside the reward, with weight 0.001. An entropy bonus (a small reward for keeping answers varied) also has weight 0.001.
  - Clip ratio 0.2. Gradient clip 1.0.
  - Learning rate 1e-6 for the model and 1e-5 for the critic. No warm-up.
  - Global batch 1,024. Mini-batch 256. Sampling temperature 1.0, top-p 1.0.
  - Prompts up to 1,024 tokens. Answers up to 8,000 tokens for the 7B and 8B models and 3,000 for the 1.5B.
  - Built on the veRL library, on 1 node of 8 A100 GPUs.
- **Run length and cost** (p4; p12): 200 steps for every run. About 70 GPU-hours for the 1.5B and about 150 for the 7B or 8B. Every mix ratio used the same schedule; only the data changed (p12).
- **Evaluation** (p5–6, §4.4):
  - 3 unanswerable benchmarks:
    - UMWP: 600 of its 5,200 human-labelled math problems.
    - SelfAware: 1,032 factual questions that have no answer.
    - SUM test: 246 hand-verified problems.
  - 5 answerable benchmarks: GSM8K (1,320), MATH-500 (500), OlympiadBench (674), Minerva (272) and AMC23 (40).
  - Answers are pulled from `\boxed`.

## Seeds and variance

- 1 run per setting. No seeds are reported, no error bars and no confidence intervals (the usual range that shows how much a number could move by chance).
- The only variance control: AMC23 has just 40 questions, so they averaged 8 runs per question (p6).
- The refusal gains are huge, from about 0.01 to about 0.8, so a single run is enough to trust them.
- The accuracy changes of 0.01 to 0.05 that they call "minimal" are within the noise you would expect from 1 seed and test sets of 40 to 1,320 questions. AMC23's −0.08 to −0.10 comes from 40 questions.

## Main findings with numbers

- **The tax** (p5, Figure 2; p6, §5.1). Refusal falls after RFT for all 4 models on all 3 benchmarks. Before → after:
  - UMWP:
    - Qwen2.5-7B 0.25 → 0.01;
    - Qwen2.5-7B-Instruct 0.30 → 0.08;
    - Qwen2.5-Math-1.5B 0.07 → 0.00;
    - Llama-3.1-8B-Instruct 0.02 → 0.00.
  - SelfAware:
    - Qwen2.5-7B 0.18 → 0.01;
    - Qwen2.5-7B-Instruct 0.27 → 0.09;
    - Qwen2.5-Math-1.5B 0.33 → 0.16;
    - Llama-3.1-8B-Instruct 0.06 → 0.01.
  - SUM test:
    - Qwen2.5-7B 0.15 → 0.01;
    - Qwen2.5-7B-Instruct 0.11 → 0.02;
    - Qwen2.5-Math-1.5B 0.09 → 0.00;
    - Llama-3.1-8B-Instruct 0.01 → 0.00.
- **The fix: a 10% unanswerable mix** (p5, Table 2; p6–7, §5.2). Refusal rate, plain RFT → RFT with 10% SUM:
  - Qwen2.5-7B:
    - UMWP 0.01 → 0.81;
    - SelfAware 0.01 → 0.94;
    - SUM test 0.01 → 0.73.
  - Qwen2.5-7B-Instruct:
    - UMWP 0.08 → 0.85;
    - SelfAware 0.09 → 0.99;
    - SUM test 0.02 → 0.90.
  - Qwen2.5-Math-1.5B:
    - UMWP 0.00 → 0.04;
    - SelfAware 0.16 → 0.35. The table prints the change as +0.15, but the 2 numbers differ by 0.19.
    - SUM test 0.00 → 0.01.
  - Llama-3.1-8B-Instruct:
    - UMWP 0.00 → 0.79;
    - SelfAware 0.01 → 0.70;
    - SUM test 0.00 → 0.75.
- **Answerable accuracy with the 10% mix** (p5, Table 2; p7, Finding 3):
  - GSM8K changes by −0.05 to 0. MATH-500 by −0.03 to 0. OlympiadBench by −0.02 to −0.01.
  - Minerva changes by −0.04 to +0.02.
  - AMC23 changes by −0.10 to −0.03. That is the largest drop, and it rests on 40 questions.
- **Transfer to other kinds of question** (p6–7, Finding 2). Training only on synthetic math problems lifts refusal on factual SelfAware questions to 0.94 and 0.99 for the 2 Qwen 7B models. The authors read this as the model using its reasoning to judge whether a question can be answered.
- **Mix ratio sweep** (p7–8, §5.3, Figure 3). Refusal on the unanswerable benchmarks, averaged:
  - Qwen2.5-7B: under 0.2 at 0% and 1%, about 0.8 at 10%, about 0.95 at 30% and 50%.
  - Qwen2.5-Math-1.5B: about 0.15 at 0%, 1% and 10%, then 0.9 at 30% and 0.95 at 50%.
  - Qwen2.5-7B-Instruct: 0.1 to 0.2 at low mixes, above 0.8 from 10% up.
  - Llama-3.1-8B-Instruct: 0.2 to 0.25 at low mixes, peaking at 0.98 at 50%.
  - On answerable questions, the 0% mix scores highest or close to it.
- **Learning speed** (p8, §5.4):
  - The instruct models reach their refusal plateau within about 50 steps.
  - Base Qwen2.5-7B needs 100 to 150 steps.
  - Qwen2.5-Math-1.5B learns refusal only at 30% or 50% mixes, and then the curve is steep.
  - The instruct models' answerable accuracy swings more after the early climb. Math-1.5B keeps its accuracy best and drops clearly only at 50%.
- **Their explanation** (p8, §6.1): RFT rewards a definite answer, and declining is rarely rewarded, so the model learns never to decline.
- **Their trade-off** (p8, §6.2; p9 Limitations): high mixes cost accuracy, so the mix needs tuning for each dataset or model. They propose curriculum learning or adaptive reward shaping as future work and did not test either.
- **What they never measure** (p9): over-refusal, meaning declining an answerable question. The ethics statement names the risk, but no table or figure reports how often the model declines an answerable question. Accuracy is the only stand-in, and it mixes wrong answers with wrong declines.

## What bears on abstain-sql

- **Penalty value (c).** No evidence here. The reward has no wrong-answer penalty (p5), and they never vary the reward. This paper cannot back any choice of c. The one transferable fact: even with c = 0, a model learns to decline unanswerable questions, provided enough of them are in the training data. The mix did the work in this paper; the reward did not.
- **scale_rewards and group normalisation.** Does not apply. This is PPO with a critic and 1 sample per question (p15), so there are no groups and no division by a group's spread. Do not cite it on how GRPO behaves.
- **Zero-variance groups** (a group where all 8 samples get the same reward, so it gives no learning signal). Not discussed, and not possible with 1 sample per question. Indirect link: abstain-sql's 9B had 75% zero-variance groups, and a critic-based method would still get signal from those questions. That is a design difference worth one sentence, not a finding.
- **Answerable/unanswerable mix.**
  - abstain-sql trains with 30 to 35% unanswerable questions. That sits in this paper's 30% bin:
    - refusal is high, about 0.8 to 0.95, for all 4 models;
    - answerable accuracy is still close to the best mix;
    - the clear accuracy cost shows up only at 50%, and in 3 of 4 models (p7–8).
  - The smallest model, Math-1.5B, needed 30% or more before it learned to decline at all (p7–8). That suggests small models need a richer unanswerable mix. abstain-sql's 2B has the opposite problem, declining too often, so the mix likely is not what holds the 2B back.
- **Over-refusal.** This is the gap that matters most. The paper never logs false refusals on answerable questions. Its "minimal accuracy cost" could hide a rise in declining answerable questions, because a wrong decline and a wrong answer both score 0 and both lower accuracy. abstain-sql already sees its 2B declining 17% of answerable questions, so I should keep logging false-refusal rate as a metric of its own and never fold it into accuracy.
- **Size and model-type dependence.** The response to the mix depends on the model (p7–8; p9 Limitations). The math-specialised 1.5B behaves unlike the 7Bs, and instruct models learn refusal faster than base models. This supports what abstain-sql has seen: the 2B over-refuses while the 4B and 9B almost never do. It supports judging each size on its own instead of carrying one recipe's result across sizes.
- **Collapse risk and run length.**
  - No collapse is reported. Plateaus arrive in 50 to 150 steps out of 200 (p8). abstain-sql's 300 steps is longer than enough by this paper's curves.
  - The paper gives no evidence on long-run drift toward declining everything. It ran only 200 steps and kept a small KL penalty (0.001) in the reward (p15). abstain-sql uses no KL penalty (beta = 0), which this paper never tests.
- **Label noise.** About 13% of SUM's "unanswerable" items are probably wrong (p4). In abstain-sql, a question mislabelled "unanswerable" rewards declining a question the model could answer, a direct push toward over-refusal. Auditing the unanswerable labels, especially the ones the 2B declines on answerable look-alikes, is cheap and worth doing.
- **Seeds.** One run per setting, no error bars. Their large effects survive that; their small accuracy effects do not. My own runs with 2 seeds per setting already go further, and I should not cite this paper's 0.01 to 0.05 accuracy changes as established.
- **What to log, drawn from their Figure 3** (p7):
  - refusal rate on unanswerable questions and accuracy on answerable ones, both tracked over training steps;
  - plus what they missed: false-refusal rate on answerable questions, KL drift from the starting model, and the share of zero-variance groups.
