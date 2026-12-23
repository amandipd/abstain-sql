# Data difficulty, zero-variance groups, curricula and iterative data rounds for GRPO

Scope: how the field picks, filters and generates RL training questions when the model already solves most of them, and how papers prove the data method (not extra steps) caused the gain. Written 2026-12-18 for abstain-sql (Qwen3.5 0.8B/2B/4B/9B, GRPO, answer-or-decline text-to-SQL).

Terms used throughout:
- "Zero-variance group": a GRPO group where all sampled answers get the same reward, so the group-relative advantage (each answer's reward minus the group mean) is zero and the question teaches nothing.
- "Pass rate" p: fraction of the model's own samples that are correct on a question.
- "Compute-matched control": a baseline that trains for the same number of steps on the old data, so any gain from the new data cannot be explained by extra training.

## 1. How do DAPO, online difficulty filtering, Polaris, GRESO, curriculum RL and pass-rate selection handle zero-variance groups? Measured gains?

### Takeaway
The field's default is to never spend a gradient step on a zero-variance group: either resample until the batch is full of mixed-outcome questions (DAPO), skip questions predicted to be zero-variance before rollout (GRESO), or keep only questions near p = 0.5 (online difficulty filtering), and these choices give some of the largest single ablation gains in the literature (DAPO: 42 to 50 on AIME24). A newer line (RL-ZVP) extracts some signal from zero-variance groups instead of dropping them, but its gains shrank sharply when re-tested on Qwen3.5 0.8B/2B.

### Cited Findings
- DAPO "dynamic sampling": prompts whose samples are all correct or all wrong give zero advantage and no gradient; DAPO over-samples, drops those prompts and keeps sampling until each batch is full of prompts with accuracy strictly between 0 and 1, so the number of useful prompts per batch stays constant. Sampling cost per batch becomes variable. (arXiv 2503.14476, Mar 2025) — [DAPO paper](https://arxiv.org/html/2503.14476v2)
- DAPO ablation on AIME24 (avg@32) with Qwen2.5-32B: naive GRPO 30, +overlong filtering 36, +clip-higher 38, +soft overlong punishment 41, +token-level loss 42, +dynamic sampling 50. Dynamic sampling is the largest single step (+8). The authors say wall-clock training time is not much affected and convergence is faster because fewer steps are needed. — [DAPO paper](https://arxiv.org/html/2503.14476v2)
- Online difficulty filtering (Bae et al., NAVER Cloud/KAIST; arXiv 2504.03380, v2 dated Jan 2026): for binary rewards, reward variance is p(1-p); the paper proves a lower bound on how far the policy can move from the start that is proportional to p(1-p), which peaks at p = 0.5 and is zero at p = 0 or 1. It keeps prompts whose current-policy pass rate is in a band around 0.5, refilling filtered slots asynchronously to keep the batch at 16 prompts x 16 rollouts. — [Online Difficulty Filtering](https://arxiv.org/html/2504.03380)
- Measured gains vs plain GRPO (Bae et al., tables): Qwen2.5-3B average over 5 math benchmarks 26.3 to 30.1 with band 0.3-0.7 (+3.8), MATH500 57.2 to 64.6; band 0.1-0.9 gave AIME 3.3 to 13.3. Qwen2.5-7B average 39.6 to 41.8 (+2.2). Balanced filtering reached plain GRPO's performance in under half the gradient updates. Too-narrow band (0.4-0.6) needed many more rollouts to fill a batch. Note: the paper's text claims +4.2 / +4.5 average, which does not match the table rows I read. — [Online Difficulty Filtering](https://arxiv.org/html/2504.03380)
- GRESO ("Act Only When It Pays", Zheng et al., arXiv 2506.02177, Jun 2025): a pre-rollout filter that predicts and skips uninformative prompts from their reward history, based on the observation that prompts uninformative in one epoch tend to stay uninformative. Up to 2.4x faster rollout and up to 2.0x faster total training with no accuracy loss, on Qwen2.5-Math-1.5B, DeepSeek-R1-Distill-Qwen-1.5B and Qwen2.5-Math-7B. — [GRESO abstract](https://arxiv.org/abs/2506.02177)
- Polaris (HKU NLP blog, 2025): difficulty is measured with 8 rollouts from the model being trained; the main filter removes questions solved 8/8; a stricter filter (drop p > 4/8) was tested and hurt training. Target difficulty shape is a "mirrored J" (most questions hard-ish, some easy). During training, after each phase, questions with accuracy > 0.9 are removed to stop the data drifting toward easy. Results: Polaris-4B-Preview AIME24 81.2, AIME25 79.4; Polaris-7B-Preview AIME24 72.6, AIME25 52.6. — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris/)
- AdaRFT (arXiv 2504.05520, TMLR; v4 Jun 2026): adjusts the target difficulty of sampled problems from recent reward signals to stay "challenging but solvable"; reports up to 2x less training time when problem-level difficulty labels are available. The abstract gives no exact accuracy numbers. — [AdaRFT](https://arxiv.org/abs/2504.05520)
- E2H Reasoner (arXiv 2506.06632, ICLR 2026): splits data into Trivial/Easy/Medium/Hard by human labels or model error rates and samples with Gaussian or Cosine schedules that start easy and fade easy tasks out; argues fading easy tasks is needed to stop overfitting to trivial patterns. Main benefit is for 1.5B-3B models, for which direct training on hard tasks was largely ineffective. — [E2H paper](https://arxiv.org/html/2506.06632v1)
- Counterpoint on curricula (from search snippet, not fetched): a controlled RLVR data-allocation study (arXiv 2605.26934) reports neither easy-to-hard nor hard-to-easy matches uniform mixing overall. — [Reasoning Depth and Environment Complexity](https://arxiv.org/pdf/2605.26934)
- RL-ZVP ("No Prompt Left Behind", arXiv 2509.21880, Sep 2025): instead of dropping zero-variance prompts, gives them an entropy-weighted, asymmetric advantage (different treatment for all-correct vs all-wrong groups). Reports up to +8.61 accuracy points over GRPO on 6 math benchmarks and beats DAPO-style dynamic sampling and GRESO baselines. — [RL-ZVP](https://arxiv.org/abs/2509.21880)
- Re-test of RL-ZVP on Qwen3.5-0.8B and 2B (ZPPO paper, arXiv 2606.18216, from search snippet): RL-ZVP improved only slightly over GRPO with a prompt replay buffer (for example 29.0 vs 28.7). — [ZPPO](https://arxiv.org/pdf/2606.18216)
- Even at hundred-billion-parameter MoE scale with tuned sample sizes, about 5% of groups stayed zero-variance and the authors added RL-ZVP for them (arXiv 2512.07710, from search snippet). — [Each Prompt Matters](https://arxiv.org/pdf/2512.07710)

### Inferences
- The 9B run in abstain-sql had about 75% zero-variance groups. In DAPO's framing, that means about 3 of every 4 rollouts produced no gradient, so the effective batch was about 1/4 of its nominal size. That alone can explain "did not move" without any claim about the 9B's capacity.
- The cheap fixes, in order of how standard they are: (a) DAPO-style resampling so every batch is full of mixed-outcome questions; (b) re-measure pass rates with the current checkpoint and drop questions above about 0.9, as Polaris does between phases; (c) GRESO-style skipping to save compute. RL-ZVP is optional and its benefit at 0.8B/2B scale looks small.
- Bae et al.'s result that a 0.1-0.9 or 0.3-0.7 band beats no filter suggests the project's 1-7 of 8 band (0.125-0.875) is in the normal range; the problem for the 9B is supply of questions in that band, not the band itself.

### Gaps
- I did not read the GRESO paper body, so I lack its exact skip rule and per-benchmark numbers.
- I did not find Bae et al.'s exact online-vs-offline (proxy-model) filtering numbers; the paper has an offline baseline using Qwen2.5-7B-Instruct as the difficulty proxy, but I did not extract its score.
- AdaRFT exact accuracy gains not extracted.

## 2. How do iterative / self-evolving data papers design rounds, and what controls show the new data (not extra steps) caused the gain?

### Takeaway
The cleanest template for abstain-sql's "hill-climbing rounds" is SwS: train, find the questions the model keeps failing, synthesize new questions from their concepts, filter them to 25-75% pass rate for that model, then continue training and compare against a "BaseRL" control that continues training for the same number of steps on the original data only. Self-play papers (R-Zero, Absolute Zero) show gains that level off or decline after 2 to 3 rounds, so round count must be reported, not assumed to keep helping.

### Cited Findings
- SwS (Self-aware Weakness-driven Problem Synthesis, arXiv 2506.08989, Jun 2025) pipeline: initial RL for 200 steps; a question is a "weakness" if it never reaches 50% accuracy at any checkpoint and its accuracy trend is negative; concepts are extracted from failures and the synthesis budget per category is proportional to its failure rate; LLaMA-3.3-70B writes new questions; two judge models filter quality (78.35% of 1M candidates removed); a reasoning model labels answers with at least 50% self-consistency; synthetic questions are kept only if the initially trained model solves them 25-75% of the time; augmented training then runs 600 steps on original + synthetic data using only prompts at 10-90% accuracy. 40k synthetic questions per base model. — [SwS paper](https://arxiv.org/html/2506.08989)
- SwS control and results: "BaseRL" is the same initially trained model continued for the same number of steps on the original data only, which is the compute-matched control. Average gains over BaseRL: Qwen2.5-3B 40.4 to 42.9 (+2.5), Qwen2.5-7B 46.7 to 56.7 (+10.0), Qwen2.5-Math-7B 51.9 to 58.3 (+6.4), Qwen2.5-32B 60.7 to 68.4 (+7.7); self-evolving variant on Qwen2.5-14B-Instruct only +1.2. A second control compares weakness-targeted selection against random selection from the same pool (Big-Math). — [SwS paper](https://arxiv.org/html/2506.08989)
- SwS difficulty ablation: easy synthetic questions (5-7 of 8 correct) help early but saturate; medium (3-5) and hard (1-4) converge more slowly but keep improving. — [SwS paper](https://arxiv.org/html/2506.08989)
- R-Zero (arXiv 2508.05004, ICLR 2026): one base model is split into a Challenger and a Solver; the Challenger is rewarded for questions where the Solver's samples disagree most (maximum uncertainty, i.e. pass rate near 0.5); each round generates 8,000 candidate questions, filters by a consistency threshold and a BLEU-based repetition threshold, labels by Solver majority vote, then trains the Solver with GRPO. Qwen3-4B-Base gained +6.49 on math and +7.54 on general reasoning. Gains level off or slip after round 2 or 3; the paper names loss of diversity and bias amplification. — [R-Zero search summary](https://arxiv.org/pdf/2508.05004); [R-Zero code](https://github.com/Chengsong-Huang/R-Zero)
- Follow-ups to R-Zero (from search snippet): R-Few adds a small pool of human-labeled anchor examples; Prism (arXiv 2603.13309) targets "curriculum collapse" in self-evolving loops. — [Prism](https://arxiv.org/pdf/2603.13309)
- Absolute Zero Reasoner (arXiv 2505.03335, NeurIPS 2025): self-play where the model proposes and solves code-reasoning tasks verified by a code executor. Qwen2.5-7B-Coder overall average 40.2 to 50.4 (+10.2); gains grow with size: 3B +5.7, 7B +10.2, 14B +13.2; the 3B plateaus while 7B and 14B keep improving past 200 steps. Ablations remove each task type and the proposer role (full 46.8 vs solver-only 45.4 on the 7B base). — [AZR paper](https://arxiv.org/html/2505.03335)

### Inferences
- For abstain-sql, a round's gain should be reported against a compute-matched control: the same starting checkpoint trained the same number of steps on the previous round's data (re-filtered for the current checkpoint). Without that, the 2B's +4.1 from round 1 cannot be separated from "more steps."
- A second, cheaper control from SwS: targeted new templates vs an equal number of random new templates from the same generator. This tests whether "aimed at failure types" matters, not just "more varied data."
- Report every round, including flat or negative ones; the self-play literature shows plateaus after 2-3 rounds are normal and reviewers expect to see them.
- SwS and AZR both find larger models gain more from new data; the abstain-sql 9B result (no gain) is therefore more likely a data-supply/zero-variance issue than a size ceiling.

### Gaps
- I did not research SPICE (self-play in corpus environments) within my budget.
- R-Zero's paper body was not fetched; its round-by-round numbers come from a search summary of the paper and repo.
- I found no paper that runs a full "more steps on old data" control for every round of a multi-round loop; SwS has one augmented round.

## 3. Should difficulty filtering be per-model or shared across sizes?

### Takeaway
Every method I found filters per model: pass rate is measured on the model being trained (often its current checkpoint), because the same question is easy for one model and informative for another. For a fair size comparison, the field's practice is to share the source pool and the filter rule (same band, same number of samples), then let each model's own filter pick its subset, and report how many questions each size kept.

### Cited Findings
- Polaris measures difficulty with 8 rollouts from the model being trained, and gave the 4B an extra filtering pass that cut the 7B's 53K questions to 30K. — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris/)
- SwS filters synthetic questions by the pass rate of "the initially trained model" for each base model (25-75%) and then by 10-90% during training. — [SwS paper](https://arxiv.org/html/2506.08989)
- Online difficulty filtering uses the current policy's pass rate; its offline variant uses a fixed proxy model (Qwen2.5-7B-Instruct or the SFT model) as a baseline, and the online version is the paper's recommended method. — [Online Difficulty Filtering](https://arxiv.org/html/2504.03380)
- DAPO filters on the current policy's own samples every batch. — [DAPO paper](https://arxiv.org/html/2503.14476v2)
- R-Zero's Challenger targets the current Solver's uncertainty, so its questions are by design specific to that Solver. — [R-Zero](https://arxiv.org/pdf/2508.05004)

### Inferences
- A shared filter (for example, the 2B's filtered set used for the 9B) would hand the 9B mostly always-right questions, which is exactly the 75% zero-variance failure seen. Shared filtering is the unfair choice, not the fair one.
- The fair design: same template generator, same total generation budget or same target count of filtered questions, same band (1-7 of 8), same steps and batch size, same evaluation set. If the 9B's filter keeps fewer questions, generate more (harder templates) until counts match, and report the generation cost.

### Gaps
- I found no paper that directly ablates per-model vs shared filtering across sizes.

## 4. Evidence on mixing easy "anchor" examples to prevent regressions or over-refusal, and their cost

### Takeaway
Abstention RL papers do mix answerable questions with unanswerable ones (commonly about 70/30) and penalize declining answerable questions, because without that the model collapses into refusing everything. But those anchors are only useful if they carry gradient: always-right anchors produce zero-variance groups, so the field's alternative is a reward penalty for wrong refusals plus answerable questions that are still in the informative band, not a large block of solved questions.

### Cited Findings
- "The Hallucination Tax of Reinforcement Finetuning" (arXiv 2505.13988, EMNLP 2025 Findings, SUM dataset): mixed 0%, 1%, 10%, 30% and 50% unanswerable variants into RL data; more unanswerable data raised refusal on unanswerable questions but lowered accuracy on answerable ones, with 50% clearly degrading answerable benchmarks. — [Hallucination Tax](https://arxiv.org/pdf/2505.13988) (summary from search result, paper body not fetched)
- Abstain-R1 (arXiv 2604.17073, 2026): samples about 30% unanswerable and 70% answerable questions during RL; removing the penalty for abstaining on answerable questions made the model much more conservative (false refusals rose, answerable accuracy fell sharply). — [Abstain-R1](https://arxiv.org/html/2604.17073v1) (from search snippet)
- AWA-RL "To Answer or to Abstain" (arXiv 2607.10738, search agents): mixing 10-30% unanswerable questions with plain binary-reward GRPO led to either "lazy refusal" collapse (52.2% refusal when trained from scratch) or overconfidence; even a small fixed refusal reward of 0.05 caused 99.9% refusal through reward hacking. — [AWA-RL](https://arxiv.org/html/2607.10738) (from search snippet)
- A 2026 theory paper argues abstention as an action can kill both the reward gradient and the KL anchor under error-penalized RL. — [Abstention as an Action](https://arxiv.org/pdf/2608.00301) (title and claim from search snippet only)
- Polaris removes questions with accuracy above 0.9 between phases, treating solved questions as wasted compute rather than as anchors. — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris/)
- E2H fades easy tasks out over training and argues keeping them causes overfitting to trivial patterns. — [E2H paper](https://arxiv.org/html/2506.06632v1)

### Inferences
- The 9B's 1,653 always-right anchors added to 725 filtered answerable questions means about 70% of answerable questions were zero-variance by construction. That is a direct cause of the 75% zero-variance figure, so the anchor fix traded over-declining for lost signal.
- Two cheaper ways to stop over-declining: (a) keep the reward penalty for declining answerable questions (Abstain-R1's key ablation) and make sure answerable questions in the batch are in the 1-7 of 8 band; (b) if anchors are kept, cap them to a small share and use them as a regression check rather than as training data, or let DAPO-style resampling drop them from gradient batches automatically.
- Report the mix ratio and the refusal rate on answerable questions for every run; the literature treats this ratio as a key hyperparameter.

### Gaps
- I found no paper that directly measures the cost of always-right anchors in GRPO (they are zero-advantage, so the cost is compute and smaller effective batch, which follows from DAPO's analysis rather than a dedicated study).
- The 2026 abstention papers above were read only through search snippets; exact numbers should be re-checked before citing in the paper.

## 5. Work on detecting ambiguous / underspecified questions that suggests how to build harder ambiguous training data

### Takeaway
Ambiguous text-to-SQL benchmarks build ambiguity from concrete, typed sources (schema-level synonyms, scope, attachment, vagueness), and the newer clarification-RL papers reward deciding when to ask using an asymmetric bonus tied to an ambiguity label. For abstain-sql, the 66-69% vague-decline rate suggests generating vague questions by ambiguity type and by "minimal pair" (a vague question next to a near-identical clear one), so the model cannot use surface cues.

### Cited Findings
- AmbiQT (Bhaskar et al., arXiv 2310.13659, 2023): over 3,000 examples, each with two plausible SQL queries, built from four types of lexical and structural schema ambiguity. — [AmbiQT](https://arxiv.org/pdf/2310.13659)
- AMBROSIA (Saparina and Lapata, 2024): human-written questions with scope ambiguity, attachment ambiguity and vagueness on generated databases, each with its interpretations and SQL. — [AMBROSIA repo](https://github.com/saparina/ambrosia)
- PRACTIQ (arXiv 2410.11076): conversational text-to-SQL dataset with ambiguous and unanswerable questions, meant as training data for clarification. — [PRACTIQ](https://arxiv.org/pdf/2410.11076)
- 2026 work (from search snippets, not fetched): AIR (arXiv 2610.24248) builds clarifications from real differences in the rows returned by candidate queries, tested on AmbiQT and AMBROSIA; SpecBridge (arXiv 2611.04318) finds "decide-then-answer" returns all interpretations for about 29 points more ambiguous AMBROSIA questions than a single answer without losing precision. — [AIR](https://arxiv.org/pdf/2610.24248); [SpecBridge](https://arxiv.org/html/2611.04318)
- CIGAsk (arXiv 2609.24290, from search snippet): multi-turn GRPO for when and how to clarify; a terminal asymmetric bonus (+ρ, -ρ or 0 by ambiguity label and whether the model asked), with no bonus just for not asking on a clear query; removing the asymmetric bonus sharply cut recall of ambiguous cases. — [CIGAsk](https://arxiv.org/html/2609.24290v1)
- ACA-RL (arXiv 2608.16554): rewards a hierarchy of responses to missing premises (ask, then condition, then abstain) and penalizes unsupported assumptions. — [ACA-RL](https://arxiv.org/pdf/2608.16554) (from search snippet)
- Clarify-or-Answer / GRPO-CR (arXiv 2601.16400, VQA): rewards clarification questions whose answers would change the final answer. — [Clarify or Answer](https://arxiv.org/html/2601.16400v1)

### Inferences
- A concrete generator for harder vague questions: for each template, produce a clear version and a vague version that differ by one phrase (for example "top customers" vs "top 5 customers by revenue in 2024"), labeled by ambiguity type (scope, attachment, vagueness, schema synonym from AmbiQT). Minimal pairs force the model to detect the missing piece rather than learn "short question means decline."
- AIR's idea gives a verifiable check for template authors: a question is truly ambiguous if at least two reasonable SQL readings return different rows on the database. This can be run automatically before a vague question enters training.
- CIGAsk's asymmetric reward matches what abstain-sql already does (reward decline only on truly vague questions); its ablation supports keeping that asymmetry.
- Run the same pass-rate filter on vague questions: the 4B/9B decline 66-69% of vague questions, so many vague questions are probably always-declined (zero variance) while a subset is never declined; those never-declined types are the ones to generate more of.

### Gaps
- I did not verify the 2026 ambiguous-SQL and clarification-RL papers beyond search snippets; their numbers need a direct read before citation.
- I found no paper that trains a text-to-SQL model with RL specifically to decline vague questions; abstain-sql appears to sit in a gap between AMBROSIA-style benchmarks and general abstention RL.
