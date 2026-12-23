# How RLVR / GRPO papers study model sizes and make results credible

Scope: RLVR means reinforcement learning with verifiable rewards, where a program checks each answer and the score is the reward. GRPO, group relative policy optimization, samples a group of answers per question and pushes the model toward the answers that scored above the group's average. Notes collected 2026-12-18. Dates of each source are given inline.

Project context the notes are judged against: Qwen3.5 at 2B, 4B and 9B (0.8B also available), LoRA adapters (small trainable add-on weights, the base model stays frozen), 300 steps, 8 samples per question, one training seed per size. Dev scores on 2,240 questions: 2B from -19.2 to 51.8 (round 0) to 55.9 (round 1); 4B from 64.4 to 84.3 (round 0); 9B from 87.0 to 86.7 (round 0), with 75% of its training groups scoring all 8 samples the same.

## 1. How do the major papers compare sizes? Do they run one identical recipe on every size?

### Takeaway
No major paper runs a truly identical recipe across sizes. The common pattern is one shared core recipe (batch size, group size, temperature, clip ratio) with per-size adjustments to data difficulty, prompt and KL strength, and a clear statement of what changed. Labs with a strong large model often skip RL on small models entirely and distill instead, because distillation beats RL at small sizes for far less compute.

### Cited Findings
- SimpleRL-Zoo (Zeng et al., March 2025) trained 10 base models: Mistral-v0.1-7B, Llama-3.1-8B, DeepSeek-Math-7B, Mistral-Small-24B, Qwen-2.5 at 0.5B, 1.5B, 7B, 14B and 32B, plus Qwen-2.5-Math-7B — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- SimpleRL-Zoo shared settings across models: prompt batch 1,024, 8 rollouts per prompt, max length 8,192, mini-batch 256, temperature 1.0, clip ratio 0.2 — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- SimpleRL-Zoo changed three things per model: KL coefficient (1e-4 up to 14B, 1e-3 above), prompt complexity (simpler prompts for Llama, Mistral-7B and Qwen 0.5B/1.5B because they follow instructions poorly), and training-data difficulty (Easy for Llama, Mistral-7B, DeepSeek-Math; Medium for Qwen-0.5B; Hard for Qwen 1.5B to 32B, Mistral-24B, Qwen-Math-7B) — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- SimpleRL-Zoo states that zero-RL training data must match the base model's reasoning ability: Mistral-7B collapsed on hard data, while Qwen-2.5-7B lost accuracy and response length on easy data — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- Yue et al. (April 2025, "Does RL Really Incentivize Reasoning Capacity") compared base vs RL models at Qwen2.5 7B, 14B and 32B plus Llama-3.1-8B, mostly reusing SimpleRL-Zoo checkpoints, and added code, vision and Magistral-Medium; the size sweep came from public checkpoints, not new uniform training — [Yue et al.](https://arxiv.org/html/2504.13837)
- Qwen3 tech report (May 2025): only the flagships (235B-A22B, 32B) went through the full 4-stage pipeline with RL; the 0.6B, 1.7B, 4B, 8B, 14B and 30B-A3B models got strong-to-weak distillation (learning from a bigger teacher's outputs and logits) instead — [Qwen3 report](https://arxiv.org/html/2505.09388)
- Qwen3-8B head-to-head from the same starting checkpoint: RL reached AIME'24 67.6 using 17,920 GPU-hours; on-policy distillation reached 74.4 using 1,800 GPU-hours, about 1/10 of the compute, and scored higher on every benchmark listed (AIME'25 55.5 vs 65.5, LiveCodeBench 52.9 vs 60.3) — [Qwen3 report](https://arxiv.org/html/2505.09388)
- Qwen3 reasoning-RL stage: 3,995 question-verifier pairs with GRPO; Qwen3-235B-A22B AIME'24 went from 70.1 to 85.1 in 170 steps — [Qwen3 report](https://arxiv.org/html/2505.09388)
- DeepSeek-R1 (January 2025) ran over 10K RL steps on Qwen-32B-Base and got AIME'24 pass@1 47.0, MATH-500 91.6, GPQA 55.0, LiveCodeBench 40.2; the distilled DeepSeek-R1-Distill-Qwen-32B got 72.6, 94.3, 62.1 and 57.2. Their stated conclusion: smaller models relying on large-scale RL need huge compute and may not even match distillation — [DeepSeek-R1 v1, Table 6](https://arxiv.org/pdf/2501.12948v1)
- DeepSeek-R1 also notes RL on top of distilled models gives significant further gains, but they did not report it — [DeepSeek-R1 v1](https://arxiv.org/pdf/2501.12948v1)
- ProRL (Liu et al., NVIDIA, May 2025) used a single 1.5B model (from DeepSeek-R1-Distill-Qwen-1.5B) for over 2K RL steps; it compared against a 7B distilled model only as a reference, not as a second training run; seeds are not reported — [ProRL](https://arxiv.org/html/2505.24864)
- "The Art of Scaling RL Compute" (Khatri et al., Meta, October 2025, ICLR 2026) ran most ablations at one size (8B dense) at about 3.5K-4K GPU-hours each, then scaled the final recipe to 100K GPU-hours on 8B and 50K on a 17Bx16 MoE; it reports that the larger model has a substantially higher asymptote (ceiling) — [arXiv abs](https://arxiv.org/abs/2510.13786); [HTML](https://arxiv.org/html/2510.13786)
- That paper's method: fit a sigmoid curve of pass rate vs log compute with asymptote A (ceiling) and exponent B (efficiency), fitting only after about 1.5K GPU-hours, on a held-out set of 1,000 prompts scored every 100 steps with 16 samples each — [Art of Scaling RL](https://arxiv.org/html/2510.13786)
- CodeGym (ICLR 2026) trained models under 32B with 3 seeds and larger models with one seed, citing compute — [CodeGym](https://arxiv.org/html/2509.17325)
- "An Imperfect Verifier is Good Enough" (April 2026) studied 3 families (GLM4, Qwen3, Llama 3.1) at 4B to 9B; most results single-seed, key results 2 to 3 seeds, because each run cost about 64 H100 GPU-hours — [arXiv 2604.07666](https://arxiv.org/pdf/2604.07666v1)
- "Evaluating Parameter Efficient Methods for RLVR" (arXiv 2512.23165, v2) tested over 12 adapter variants across several model scales; it reports that structural variants such as DoRA beat standard LoRA and can beat full fine-tuning, while very low-capacity adapters (rank-1, VeRA) cap reasoning gains — [arXiv 2512.23165](https://arxiv.org/pdf/2512.23165)
- Spurious Rewards (Shao et al., June 2025): on Qwen2.5-Math-7B, GRPO with random rewards raised MATH-500 by 21.4 points vs 29.1 with true rewards; these spurious gains often fail on Llama3 or OLMo2. The authors urge validating RL methods across diverse models — [Spurious Rewards](https://arxiv.org/abs/2506.10947)

### Inferences
- "Same rounds on all sizes" is defensible only as "same core recipe, same data, same reward, same steps", with any per-size change listed. SimpleRL-Zoo is the closest precedent and it still tuned data difficulty per model. For this project, the 9B's 75% saturated groups are exactly the case SimpleRL-Zoo describes: the data is too easy for that model.
- Two common designs exist. Design A: sweep sizes with one recipe (SimpleRL-Zoo, Yue et al.). Design B: do ablations at one cheap size, then confirm the winner at a bigger size (Art of Scaling RL, ProRL). A conclusive small-budget study can combine them: main multi-seed comparison at one size, plus a lighter confirmation at the other sizes.
- The Spurious Rewards result matters directly because this project uses Qwen only. A Qwen-specific gain is a known trap. A random-reward or shuffled-reward control on one size is a cheap way to rule it out.

### Gaps
- Exact per-size numbers for the Yue et al. 7B/14B pass@k curves are only in figures; I did not extract them.
- I did not confirm the exact asymptote value for the 17Bx16 MoE in the Art of Scaling paper (the text says "much higher" without a number in the part I read).
- I found no paper that runs GRPO for abstention (choosing to decline) across sizes; all multi-size evidence here is from math/code reasoning.

## 2. Do stronger or larger models gain less from RL, and why?

### Takeaway
Yes, in absolute points: weaker starting points gain more, stronger ones gain less, but larger models end higher. Three mechanisms are documented: saturated groups (all samples correct, so GRPO gets no learning signal), a pass@k ceiling (RL mostly reweights answers the base model could already sample), and data that is too easy for the stronger model.

### Cited Findings
- SimpleRL-Zoo base to final averages: Mistral-7B 5.3 to 18.6; Llama-3.1-8B 10.6 to 22.0; Qwen-2.5-0.5B 12.1 to 20.9; Qwen-2.5-1.5B 18.5 to 36.1; Qwen-2.5-7B 40.3 to 55.2; Qwen-2.5-14B 43.2 to 56.8; Qwen-2.5-32B 45.9 to 61.9. Within the Qwen-2.5 family, gains were +8.8, +17.6, +14.9, +13.6, +16.0 points — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- SimpleRL-Zoo flags that Mistral-7B's gains came with incoherent, mixed-language output, so not all gains on weak bases are real reasoning — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892)
- ProRL reports a significant negative correlation between the base model's pass@128 (chance that at least one of 128 samples is right) and its RL gain; tasks where the base already did well showed little or negative gain — [ProRL](https://arxiv.org/html/2505.24864)
- Yue et al.: RL models win at k=1 but base models catch up and pass them as k grows into the tens or hundreds; at 32B on Minerva the base model leads by about 9 points at k=128 — [Yue et al.](https://arxiv.org/html/2504.13837)
- Yue et al. coverage on AIME24 at k=1024: 63.3% solved by both base and RL, 13.3% base only, 0.0% RL only — [Yue et al.](https://arxiv.org/html/2504.13837)
- Yue et al. training dynamics: from step 150 to 450, pass@1 rose 26.1 to 42.5 while pass@256 fell 66.3 to 64.3 — [Yue et al.](https://arxiv.org/html/2504.13837)
- Qwen3-8B: RL raised AIME'24 pass@1 from 55.0 to 67.6 but left pass@64 at 90.0; distillation raised pass@64 to 93.3 — [Qwen3 report](https://arxiv.org/html/2505.09388)
- DAPO (ByteDance, March 2025): when every sample in a group gets the same reward, the group's advantage is zero and gives no gradient; the share of all-correct prompts grows during training. Dynamic sampling (drop groups that are all right or all wrong, resample until the batch is full) raised AIME'24 from 42 to 50 — [DAPO](https://arxiv.org/html/2503.14476)
- Art of Scaling RL drops zero-variance prompts from the loss and permanently removes prompts with past pass rate of 0.9 or more ("no-positive-resampling"); both raised the asymptote — [Art of Scaling RL](https://arxiv.org/html/2510.13786)
- GRPO Training Dynamics for Small Language Models (September 2026, 1.5B/4B/7B, 2 seeds): most gains came in the first about 500 steps; larger group size helped the 1.5B but gave diminishing returns for 4B and 7B; when reward variation is low, they suggest raising sampling temperature — [arXiv 2609.39321](https://arxiv.org/html/2609.39321v1)

### Inferences
- The project's 9B result (87.0 to 86.7, 75% of groups uniform) matches the documented saturation failure, not a finding that "RL cannot help the 9B". With 75% zero-advantage groups, the 9B ran on roughly a quarter of the effective batch. Before concluding anything about size, the 9B needs a run with harder or filtered data (DAPO-style dynamic sampling, or dropping questions the 9B already gets right 8 of 8 times), or more samples per question.
- A pass@k check of each base model (sample, say, 8 or 16 answers per dev question and ask "was any of them right, and was declining ever chosen when it should be") would show how much room each size had. That is how Yue et al. and ProRL explain shrinking gains.

### Gaps
- No source I found measured the fraction of zero-variance groups by model size under one fixed dataset; the size-vs-saturation link is inferred from mechanism plus DAPO's training curves.

## 3. How many seeds do credible papers use, and how big is seed-to-seed variance?

### Takeaway
Credible recent RLVR papers use 3 seeds as a floor for the main comparison, often 1 seed for the biggest model, and the strictest studies use 10. Seed-to-seed variance in RL fine-tuning of small LLMs is large: standard deviations of 3 to 13 points on benchmarks are documented at 1.5B, often bigger than the claimed effects. Question-level bootstrap intervals do not capture this; only multiple training runs do.

### Cited Findings
- A Sober Look (Hochlehnert et al., April 2025): evaluation-seed standard deviation of 5 to 15 points on AIME'24/AMC'23 (30 and 40 questions); one question moves the score 2.5 to 3.3 points — [Sober Look](https://arxiv.org/html/2504.07086)
- Sober Look on larger test sets: MATH500 standard deviation only 0.3 points for both 1.5B and 7B distilled models; AIME'24 4.8 (1.5B) and 6.3 (7B) — [Sober Look](https://arxiv.org/html/2504.07086)
- Sober Look found temperature changes moved accuracy by up to 15 points, top_p by up to 8, hardware cluster by up to 8, and eval framework by 1 to 2 (one case 22.2 vs 17.7) — [Sober Look](https://arxiv.org/html/2504.07086)
- Sober Look recommends at least 30 evaluation seeds for small benchmarks, reporting mean and standard deviation, tuning sampling settings per model then fixing them, and releasing code, prompts and outputs — [Sober Look](https://arxiv.org/html/2504.07086)
- Sober Look's replication: most RL variants on R1-Distill-1.5B showed no significant gain; OpenRS's reported 10 to 15 point gains did not replicate; RL on Qwen2.5-Math base gave gains roughly equal to plain instruction tuning — [Sober Look](https://arxiv.org/html/2504.07086)
- "What Standard Evaluation Misses in Small-Model RLVR" (Lian, December 2026): 30 training runs, 10 seeds each of PPO, GRPO and DAPO-style on Qwen2.5-1.5B-Instruct. Runs of the same method ended 36.6 to 52.3 points apart on Countdown. Benchmark standard deviation across 10 training seeds: GRPO 2.9 to 12.9 points depending on prompt format, PPO 8.6 to 22.3 — [arXiv 2612.04560](https://arxiv.org/html/2612.04560v1)
- Same paper: bootstrap over the 10 seeds gave intervals including zero for PPO minus GRPO (-11.1 to +10.6 points); the author says 10 seeds detect only large differences, that item-level tests such as McNemar (a paired yes/no test per question) "do not replace independent runs", and that non-significance does not prove equivalence. Recommends reporting every run, the selection rule, 95% intervals across seeds, and Holm correction for multiple comparisons — [arXiv 2612.04560](https://arxiv.org/html/2612.04560v1)
- Art of Scaling RL: 3 independent runs of the final recipe gave about ±0.02 spread on the asymptote, and they use that as the bar for a real difference — [Art of Scaling RL](https://arxiv.org/html/2510.13786)
- GVPO (April 2025) used 10 seeds on Qwen2.5-Math-1.5B; MRPO used 3 seeds (AIME'24 range 53.3 to 56.7, MATH-500 87.0 to 88.8); EAPO used 3 seeds on Qwen3-4B; GRPO Training Dynamics for SLMs used 2 seeds; Dropout-GRPO reported 0.24-point multi-seed variance on GSM8K — [search summary, GVPO](https://arxiv.org/pdf/2504.19599); [MRPO](https://arxiv.org/pdf/2602.02545); [EAPO](https://arxiv.org/pdf/2609.33781); [GRPO SLM dynamics](https://arxiv.org/html/2609.39321v1); [Dropout-GRPO](https://arxiv.org/html/2606.10184v1)
- Miller, "Adding Error Bars to Evals" (Anthropic, November 2024): treat questions as a sample from a larger population; use CLT standard errors (the normal-approximation error of a mean); use clustered errors when questions come in related groups (up to about 3x larger in their examples); sample each question several times to cut variance; compare two models with paired, per-question differences rather than two separate averages; run a power analysis. Example: detecting a 3-point difference at 80% power needs about 969 independent questions, so evals should have at least 1,000 — [Miller 2024](https://arxiv.org/html/2411.00640v1)
- Background from classic deep RL (not re-fetched this session): Agarwal et al. 2021 "Deep RL at the Edge of the Statistical Precipice" recommends stratified bootstrap confidence intervals over runs and interquartile mean instead of point estimates from 3 to 5 runs; Henderson et al. 2018 "Deep RL that Matters" showed different seed sets of the same algorithm can look like different algorithms — [Agarwal 2021](https://arxiv.org/abs/2108.13264); [Henderson 2018](https://arxiv.org/abs/1709.06560)

### Inferences
- With 2,240 dev questions, question-sampling noise is small (by Miller's power example, 2,240 questions is more than double what is needed to detect a 3-point accuracy gap). The unmeasured noise is training-seed noise. One run per size cannot separate "the 4B gained 20 points" from "this 4B seed was lucky". Gains of 20 and 70 points are likely far bigger than seed noise; the 2B's round 1 vs round 0 gain of 4.1 points and the 9B's -0.3 are within the seed ranges reported above.
- Practical floor matching the literature: 3 training seeds per condition for the comparison that carries the paper's claim, reported as mean plus range or a bootstrap interval over seeds, with paired per-question tests as a second layer. At about $2.50 to $6 per run, 3 seeds of 3 sizes for one round costs about $35 to $40.
- The project score is a penalty-weighted score, not plain accuracy, so per-question variance is larger than for a 0/1 score; the paired per-question bootstrap is still the right tool for the question-level layer.

### Gaps
- No source gives seed-to-seed variance specifically for LoRA GRPO at 2B to 9B on text-to-SQL; the 1.5B Countdown study is the closest.
- I did not find an explicit community rule like "report 3+ seeds" from a venue's checklist; 3 is the observed norm, not a written standard.

## 4. What controls do credible papers include?

### Takeaway
The strongest controls in recent work are: the base model scored the same way (best prompt, tuned sampling, pass@k), an SFT or distillation baseline, a random or spurious-reward control, and a held-out set or second family. A compute-matched "more steps on the old data" control is uncommon in papers but is what reviewers would ask for when the claim is that a new round helps.

### Cited Findings
- Pass@k of the base model at large k (up to 1024) is the central control in Yue et al. and the coverage table (base-only vs RL-only solved problems) — [Yue et al.](https://arxiv.org/html/2504.13837)
- ProRL compares against the base, an intermediate RL checkpoint, domain-specialist models of the same size, and pass@k with 256 samples per prompt — [ProRL](https://arxiv.org/html/2505.24864)
- SFT / distillation baselines: Sober Look compares RL against SFT methods (OpenThinker, OpenR1) at 1.5B, 7B and 32B and finds SFT generally stronger and more consistent — [Sober Look](https://arxiv.org/html/2504.07086); DeepSeek-R1 compares RL on Qwen-32B with distillation and QwQ-32B — [DeepSeek-R1 v1](https://arxiv.org/pdf/2501.12948v1); Qwen3 compares RL vs on-policy distillation from the same checkpoint with GPU-hours reported — [Qwen3 report](https://arxiv.org/html/2505.09388)
- Random, incorrect and format-only reward controls (Spurious Rewards) show how much of a gain arises without a real signal — [Spurious Rewards](https://arxiv.org/abs/2506.10947)
- Sober Look's controls on the evaluation side: fixed sampling settings tuned per model, same chat template, same answer extraction, same hardware/framework reported — [Sober Look](https://arxiv.org/html/2504.07086)
- Art of Scaling RL compares recipes by fitted ceiling and efficiency rather than by the score at one checkpoint, and warns that methods that look best at small compute can be worse at large compute — [Art of Scaling RL](https://arxiv.org/html/2510.13786)
- "Measuring the Marginal Value of Verifier-Based RL Beyond SFT" (November 2026) frames GRPO's value relative to an SFT baseline and lists its own threats: one 3B model, 60 steps, one seed — [arXiv 2611.07639](https://arxiv.org/pdf/2611.07639)

### Inferences
- For this project's round structure, the control that settles "did round 1 help, or just more training" is a round-0 model trained for the same extra 300 steps on the round-0 data (compute-matched). Without it, round 1 vs round 0 confounds new data with more steps.
- An SFT baseline at matched compute (for example, fine-tuning on the correct answer or the correct "decline" for each training question) is the standard way to show RL adds something beyond imitation.
- A random-reward run on one size (cheapest: 2B) guards against the Qwen-specific spurious-gain effect.

### Gaps
- I found no RLVR paper that ran an explicit "same steps, old data" control for multi-round training; this is a recommendation derived from experimental logic, not a cited norm.

## 5. What do reviewers criticize most often?

### Takeaway
I could not retrieve OpenReview reviewer text directly in this session. The evidence for common criticisms comes from what papers list as their own limitations and from the meta-studies: single seed, one model family (especially Qwen-only), one size, gains inside noise, no SFT or compute-matched baseline, and evaluation-setting inconsistency.

### Cited Findings
- Papers self-report single seed as a limitation: "single seed per arm" with no variance estimate — [arXiv 2610.00202](https://arxiv.org/pdf/2610.00202); one 3B model, 60 steps, one seed — [arXiv 2611.07639](https://arxiv.org/pdf/2611.07639); single seed except key results with 2 to 3 seeds — [arXiv 2604.07666](https://arxiv.org/pdf/2604.07666v1); single seed for large models only — [CodeGym](https://arxiv.org/html/2509.17325)
- Sober Look's central criticism of the field: many RL gains fall within seed variance and do not replicate under standardized evaluation — [Sober Look](https://arxiv.org/html/2504.07086)
- Spurious Rewards' central criticism: relying on one model family (Qwen) can produce gains even from random rewards — [Spurious Rewards](https://arxiv.org/abs/2506.10947)
- The 30-run Countdown study's central criticism: an algorithm comparison's outcome can depend on the seed, implementation details, and how many runs are compared — [arXiv 2612.04560](https://arxiv.org/html/2612.04560v1)
- An RL-scaling digest flags single-seed, short runs as a weakness in recent work — [rlscaling.com](https://rlscaling.com/research)

### Inferences
- For this project, the criticisms most likely to land are: one seed per size; Qwen-only; the 9B "no gain" being a data-difficulty artifact rather than a size effect; no compute-matched control for round 1; no SFT baseline.

### Gaps
- No OpenReview forum text was fetched; a reviewer-comment survey would need targeted searches on openreview.net for specific RLVR papers.
