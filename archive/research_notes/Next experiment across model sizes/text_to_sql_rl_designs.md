# Experimental design in text-to-SQL RL and trustworthy text-to-SQL

Scope: how 2025 to 2026 GRPO text-to-SQL papers and abstention/ambiguity text-to-SQL papers design and report experiments, so abstain-sql (Qwen3.5 0.8B/2B/4B/9B, GRPO + LoRA, TrustSQL RS(c) on synthetic databases, about $2.50 to $6 per run, 1 run per size so far) can copy what makes results credible. Notes compiled 2026-12-18. Sources are arXiv HTML full texts unless noted. Most numbers are execution accuracy (EX): the share of questions where the generated SQL returns the same result as the gold SQL.

## Which model sizes do they train, is the recipe the same per size, and how do gains change with size?

### Takeaway
Every major paper trains a ladder of 3 sizes from one model family (3B/7B/14B or 7B/14B/32B) with one shared recipe and reports a single table row per size. Gains from training shrink as the base model gets stronger: the largest jumps are at the smallest sizes, and the top size often adds under 1 point.

### Cited Findings
- **Arctic-Text2SQL-R1 (Snowflake, arXiv 2505.20315; v1 22 May 2025, v2 12 Jan 2026)**: trains 7B, 14B and 32B, all starting from OmniSQL checkpoints (which are built on Qwen2.5-Coder); one final setup is described, not one per size. Average EX over 6 benchmarks: 7B 57.2, 14B 59.0, 32B 59.5, so 14B to 32B adds only 0.5 points. BIRD-dev: 68.9 / 70.1 / 70.5. BIRD test (greedy, single model): 32B 71.83%, 7B 68.5. — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- Arctic reward is deliberately simple: 1 if the result matches gold, 0.1 if the SQL is valid and executes, 0 otherwise. They report that finer-grained rewards caused "lazy" behavior and other reward variants gave no significant gain. Compute: 64 H100s; a few hours for 7B, up to 2.5 days for 32B. Limitation they state: not tested on other model families. — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- **SQL-R1 (arXiv 2504.08600; v1 11 Apr 2025, v5 9 Oct 2025, NeurIPS 2025)**: Qwen2.5-Coder 3B, 7B, 14B with one listed hyperparameter set. BIRD-dev: 3B 54.6, 7B 63.1 (from raw Qwen) or 66.6 (when started from OmniSQL-7B), 14B 67.1. Spider test: 78.9 / 88.7 / 88.1, so 14B is slightly worse than 7B on Spider. The 14B base model already scores 66.1 on BIRD-dev, so RL adds only 1.0 point at 14B, against 7B going from 58.2 to 63.1 (+4.9). — [SQL-R1](https://arxiv.org/html/2504.08600v5); the 66.6 vs 63.1 split is clarified in [Arctic's comparison table](https://arxiv.org/html/2505.20315v2)
- **Reasoning-SQL (Pourreza et al., Google, arXiv 2503.23157; Mar 2025, COLM 2025)**: Qwen2.5-Coder 3B, 7B, 14B with the same GRPO recipe (lr 1e-6, batch 32, 3 epochs, group size 6, 8 H100s, 8,026 filtered BIRD training pairs). BIRD-dev EX with GRPO vs SFT: 3B 58.67 vs 55.9; 7B 64.01 vs 61.53; 14B 65.31 vs 63.75. Headline: 14B inside the CHASE-SQL pipeline reaches 72.29 dev / 72.78 test. — [Reasoning-SQL](https://arxiv.org/html/2503.23157v2); COLM venue per [search listing](https://aclanthology.org/2025.trl-1.20.pdf) context
- **Think2SQL (arXiv 2504.15077, 2025)**: Qwen2.5-Coder-Instruct from 0.5B to 14B, GRPO. BIRD-dev weighted EX: 3B 0.382 to 0.500, 7B 0.476 to 0.561, 14B 0.602. The paper states improvements are more pronounced at 0.5B, 1.5B and 3B than at 7B and 14B. — [Think2SQL](https://arxiv.org/html/2504.15077)
- **OmniSQL (arXiv 2503.02240, Mar 2025)**: SFT, not RL, on SynSQL-2.5M synthetic data; 7B, 14B (full fine-tune) and 32B (LoRA). Gain over the Qwen2.5-Coder base (greedy, average of 9 datasets): +8.4 at 7B, +2.9 at 14B, +2.4 at 32B. 14B and 32B underperform their own base models on Spider-DK. — [OmniSQL](https://arxiv.org/html/2503.02240)
- **CogniSQL-R1-Zero (arXiv 2507.06013, 8 Jul 2025)**: a single size, Qwen2.5-Coder-7B-Instruct, trained with LoRA (rank 64 best) on 4 A100 40GB GPUs; BIRD-dev 59.97% single-sample, 69.68% best-of-6. This is the closest compute profile to abstain-sql and it focuses on one size. — [CogniSQL-R1-Zero](https://arxiv.org/html/2507.06013)
- **SLM-SQL (arXiv 2507.22478, 30 Jul 2025, work in progress)**: 5 small models from 0.5B to 1.5B, SFT plus RL; BIRD-dev 56.87% (0.5B) and 67.08% (1.5B); reports an average +31.4 point gain without a per-size breakdown. — [SLM-SQL](https://arxiv.org/abs/2507.22478)
- **ReViSQL / BIRD-Platinum (Zhu, Jin, Choi, Kang; arXiv 2603.20004; Mar 2026, v4 Aug 2026)**: RL with verifiable rewards at very large scale (Qwen3-235B, Kimi-K2.6) on 2.5k expert-verified BIRD instances; 61% of sampled BIRD train instances needed corrections; cleaned data gives 11 to 16% over BIRD Train; 92.96% on an expert-verified BIRD variant. Message: label quality of training data drives RL gains. — [Human-Level Text-to-SQL via RL on Verified Data](https://arxiv.org/abs/2603.20004)

### Inferences
- Running the same recipe on every size is the field norm, not an extra. A paper with only one size reads as a demonstration (CogniSQL) rather than a finding about the method.
- "Large gain at small size, little gain at the top size" is the expected shape (OmniSQL, SQL-R1, Think2SQL all show it). abstain-sql's pattern (4B gains about 20 points, 9B does not move) fits this shape, so it is a reportable result, but only if it survives repeated runs; with one run per size it cannot be separated from noise.
- The common explanation in these papers is a stronger base: the base is already near the ceiling the reward can teach (SQL-R1 14B base 66.1 vs trained 67.1). For abstain-sql, a check is whether the 9B zero-shot RS(c) is already high, and whether the 9B's GRPO groups have low reward variance (all rollouts scoring the same gives GRPO no learning signal). That second point is an inference, not a claim from these papers.
- Arctic notes no cross-family test; adding a second family at one size is a cheap credibility add for a small paper, not a requirement.

### Gaps
- No paper gives a separate learning-rate or step sweep per size; all report one shared hyperparameter set, so it is unknown whether per-size tuning would change the scaling shape.
- Reasoning-SQL's full-text table alignment is ambiguous in the HTML; the per-size base-model (untrained) numbers for 3B and 14B could not be cleanly extracted.
- I found no paper that trains Qwen3/Qwen3.5 sizes below 1B with GRPO on text-to-SQL with abstention.

## Seeds and variance: how many runs, any error bars?

### Takeaway
Almost no text-to-SQL RL paper repeats training runs or reports error bars. Results are single runs with point estimates, and 1-point differences are discussed as meaningful. This is the field's weakest point, and it is the easiest place for a cheap paper to be more credible than expensive ones.

### Cited Findings
- Arctic-Text2SQL-R1: no seeds, variance or error bars; all single runs. — [Arctic](https://arxiv.org/html/2505.20315v2)
- SQL-R1: no seeds, repeated runs or error bars. It calls a 61.9 vs 63.1 difference (database values ablation) "not statistically significant" without reporting a test. — [SQL-R1](https://arxiv.org/html/2504.08600v5)
- Reasoning-SQL: no seeds, repeated runs or error bars reported. — [Reasoning-SQL](https://arxiv.org/html/2503.23157v2)
- OmniSQL: single-run numbers, no standard deviations or confidence intervals. — [OmniSQL](https://arxiv.org/html/2503.02240)
- CogniSQL-R1-Zero: seeds and variance not reported. — [CogniSQL](https://arxiv.org/html/2507.06013)
- Think2SQL is the partial exception: all runs use seed 42; evaluation is repeated 3 times and averaged, with standard deviations under 0.01 omitted; training itself is not repeated. — [Think2SQL](https://arxiv.org/html/2504.15077)
- "A Sober Look at Progress in Language Model Reasoning" (Hochlehnert et al., arXiv 2504.07086, Apr 2025, COLM 2025): reasoning benchmarks are highly sensitive to decoding settings, random seeds, prompt format and hardware; after standardizing, most RL methods give only modest gains, far below claims; RL overfits especially on small benchmarks; SFT generalizes more consistently in their settings. They release code, prompts and outputs. — [A Sober Look](https://arxiv.org/abs/2504.07086)

### Inferences
- At $2.50 to $6 per run, 3 training seeds for each of 3 sizes is 9 runs, about $25 to $55. That buys something none of the headline papers above report: training-run variance. Reviewers aware of the Sober Look paper will ask for it, especially for a small synthetic test set.
- The specific risk for abstain-sql: the "9B did not move" and "4B +20 points" claims rest on 1 run each. A single seed can produce a collapsed run (for example, always abstaining scores well at high penalties), so a second and third seed is what turns the size comparison from anecdote into a result.
- Evaluation-side variance can be measured for free: sample several decodes on the fixed test set, or bootstrap the test questions (resample them with replacement and recompute RS(c)) to get an interval. Think2SQL's "repeat eval 3 times" is the minimum the field shows.

### Gaps
- I did not retrieve the Sober Look paper's exact seed-variance magnitudes or its recommended number of seeds (the abstract page does not give them); the full text would be needed.
- No text-to-SQL RL paper I found reports how often GRPO runs fail or collapse across seeds.

## Baselines and ablations

### Takeaway
The standard baseline set is: the base model prompted zero-shot, an SFT model on the same data, other open models of similar and larger size, and GPT-4o/o3-mini/Gemini APIs. The standard ablations are: remove one reward component at a time, change data filtering, SFT cold start vs pure RL, and number of rollouts per prompt.

### Cited Findings
- Reasoning-SQL baselines: base model, SFT, STaR-SFT, GPT-4o-mini, o3-mini, Gemini-2.0-Flash, Gemini-1.5-Pro-002 (for example BIRD-dev EX: o3-mini 61.34, Gemini-2.0-Flash 66.49). Reward ablation on 7B: execution-only GRPO 68.90 vs all rewards 70.66 (filtered-schema setting); rewards are execution (weight 3), LLM judge (2), syntax, schema linking, n-gram and format (1 each). — [Reasoning-SQL](https://arxiv.org/html/2503.23157v2)
- Reasoning-SQL generalization argument: on Spider-DK and Spider-Syn, the 7B SFT model falls below the untrained base (62.8 vs 66.54; 51.93 vs 66.24) while GRPO stays above it (73.27; 69.34). This is their evidence that RL generalizes better than SFT. — [Reasoning-SQL](https://arxiv.org/html/2503.23157v2)
- SQL-R1 leave-one-out reward ablation (BIRD-dev, 7B): full 63.1; without format 60.4; without execution 60.7; without result 62.4; without length 61.0; base 58.2. Also a reward-weight sensitivity table and a rollout-count study (8 rollouts at temperature 0.8 chosen). Cold start: SFT on 200K synthetic examples then RL gave 59.2 vs pure RL 63.1 on BIRD-dev. — [SQL-R1](https://arxiv.org/html/2504.08600v5)
- Arctic ablations: data (unfiltered Gretel synthetic data hurts, 64.6 vs 64.9; filtered helps, 66.5), algorithm (PPO 63.0 vs GRPO 64.9 at 32B), starting checkpoint (QwQ-32B only 55.2; OmniSQL-32B best), online vs batch RL, prompt format (Llama-3.1-70B BIRD-dev from 57.4 to 65.1 just by changing prompt). Rollouts 16, 24, 32 gave no significant gain. Training on BIRD alone was about 1.4 points lower on the 6-benchmark average, which they read as overfitting risk. — [Arctic](https://arxiv.org/html/2505.20315v2)
- Arctic also re-ran prior methods under matched conditions (for example Reasoning-SQL 14B vs Arctic 14B both on BIRD-train only: BIRD-dev 64.21 vs 66.49), a credibility move: compare recipes on equal data and base. — [Arctic](https://arxiv.org/html/2505.20315v2)
- Think2SQL partial-credit ablation: QATCH partial reward (cell precision, cell recall, tuple cardinality) beats binary execution reward (3B 0.500 vs 0.485; 7B 0.561 vs 0.552); also shows the recipe transfers to Llama-8B (0.355 to 0.509) and DeepSeek-Qwen-7B. — [Think2SQL](https://arxiv.org/html/2504.15077)
- CogniSQL ablations: reward weighting, group size and temperature, KL penalty, LoRA rank, prompt format, cold start vs pure RL; pure RL best; SFT on distilled traces dropped accuracy from about 52% to about 46%. — [CogniSQL](https://arxiv.org/html/2507.06013)

### Inferences
- For abstain-sql the natural equivalents are: (a) base model zero-shot with an abstention prompt, (b) SFT on the same synthetic data with "decline" targets, (c) a confidence-threshold baseline (abstain when the model's probability or entropy is past a cutoff, which is TrustSQL's own open-source method family), (d) 1 or 2 API models prompted to abstain, (e) the trivial "abstain on everything" policy.
- The penalty c in the reward is the abstain-sql analog of a reward component; training at more than one c and evaluating at all c is the analog of SQL-R1's reward-weight sensitivity table.
- Several of these ablation gaps are 1 to 2 points, single-run; abstain-sql should not copy that habit. A small number of ablations with seeds beats many single-run ablations.

### Gaps
- No paper reports API cost or dollar budget per run, so there is no direct comparison point for abstain-sql's cost per run.

## Evaluation: which benchmarks, held-out domains, more than one benchmark?

### Takeaway
Credible papers train on BIRD and/or Spider and then test on 5 to 9 benchmarks, including out-of-domain ones (EHRSQL for medical, ScienceBenchmark, Spider-DK/Syn/Realistic for perturbed questions, Spider 2.0-SQLite for harder enterprise-style queries). Generalization beyond the training distribution is the main credibility test.

### Cited Findings
- Arctic: 6 benchmarks, BIRD-dev, Spider-test, Spider2.0-SQLite, Spider-DK, EHRSQL, ScienceBenchmark; headline is the 6-benchmark average plus BIRD test leaderboard rank. — [Arctic](https://arxiv.org/html/2505.20315v2)
- OmniSQL: 9 datasets, Spider dev and test, BIRD dev, Spider2.0-SQLite, ScienceBenchmark, EHRSQL, Spider-DK, Spider-Syn, Spider-Realistic; headline is the 9-dataset average (7B 61.2, 14B 62.2, 32B 63.2 greedy vs GPT-4o 58.9). — [OmniSQL](https://arxiv.org/html/2503.02240)
- SQL-R1: Spider dev/test, BIRD dev, Spider-DK, Spider-Syn, Spider-Realistic, Spider2.0-SQLite subset; BIRD broken down by difficulty. — [SQL-R1](https://arxiv.org/html/2504.08600v5)
- Reasoning-SQL: BIRD dev/test plus Spider, Spider-DK, Spider-Syn as generalization tests. — [Reasoning-SQL](https://arxiv.org/html/2503.23157v2)
- Think2SQL: BIRD dev plus Spider, Spider-Syn, Spider-DK and KaggleDBQA for robustness; up to 79% relative gain on KaggleDBQA at 7B. — [Think2SQL](https://arxiv.org/html/2504.15077)
- CogniSQL: BIRD dev only. — [CogniSQL](https://arxiv.org/html/2507.06013)
- Small-benchmark overfitting warning for RL: [A Sober Look](https://arxiv.org/abs/2504.07086).

### Inferences
- abstain-sql evaluates only on synthetic template databases. The strongest single credibility add is a real held-out test: TrustSQL's own released test sets (ATIS, Advising, EHRSQL, Spider, each with an equal count of infeasible questions) at the same RS(c) penalties. That shows the learned abstention is not a template artifact.
- A second held-out check for ambiguity could be AMBROSIA or AmbiQT (see next section), scored only as "did it abstain on ambiguous vs answer on unambiguous."
- Holding out entire synthetic templates or database domains from training (a held-out-domain split) is the cheap in-distribution version of the same idea.

### Gaps
- None of the RL papers evaluate abstention, so there is no precedent for which benchmark mix a reviewer expects for abstaining text-to-SQL RL specifically.

## Trustworthy and abstaining text-to-SQL work (TrustSQL, ambiguity and unanswerable benchmarks)

### Takeaway
TrustSQL defines the metric abstain-sql uses and evaluates pipelines and threshold methods, not RL. Ambiguity benchmarks (AMBROSIA, AmbiQT, PRACTIQ) show even GPT-4o almost never handles ambiguity fully. As of the search on 2026-12-18 I found no published paper that combines RL training with an explicit abstention reward for text-to-SQL; general GRPO abstention work exists outside SQL.

### Cited Findings
- **TrustSQL** (Lee, Chay, Cho, Choi; arXiv 2403.15879, v6 Jul 2024): databases ATIS, Advising, EHRSQL (MIMIC-IV Demo) and Spider. Feasible test sizes 476 / 533 / 934 / 527, each paired with an equal number of infeasible questions (5 infeasible types: column-surface, column-related, column-unrelated, non-SQL, external knowledge). RS(c): +1 for correct SQL or correct abstention, 0 for abstaining on a feasible question, -c for wrong SQL or answering an infeasible one; reported at c = 0, 10 and N (N = number of test samples). Abstain-on-everything scores 50.0 at every penalty. Best RS(0) about 89 on ATIS and Advising; best RS(10) about 51 (ATIS), 46 (Advising), 47 (EHRSQL), all from a GPT pipeline with a feasibility classifier and an error checker; at RS(N) every method is negative. Open-source methods are T5-3B plus SQLCoder-7B detectors, or T5 with probability/entropy thresholds chosen on validation. No seeds or variance seen. — [TrustSQL](https://arxiv.org/html/2403.15879v6)
- **AMBROSIA** (Saparina and Lapata, 2024): linguistically ambiguous questions (scope, attachment, vagueness) with several valid SQL readings; zero-shot recall on ambiguous questions: Llama3-70B 30.7, GPT-4o 27.1; full coverage of all readings near 0 (best 1.9). Common split: 131 ambiguous and 309 unambiguous test examples. — [AMBROSIA project page](https://ambrosia-benchmark.github.io/); [AMBROSIA paper](https://arxiv.org/html/2406.19073v2)
- **AmbiQT** (Bhaskar et al., 2023): schema-level ambiguity built from Spider (synonym columns/tables, split tables, pre-computed aggregates); used as an out-of-domain test for models trained on AMBROSIA. — [Reasoning about Intent for Ambiguous Requests](https://arxiv.org/pdf/2511.10453)
- **PRACTIQ**: conversational text-to-SQL with answerable, ambiguous and unanswerable queries; LLMs benchmarked on category classification and clarification. — [PRACTIQ](https://www.researchgate.net/publication/384938276_PRACTIQ_A_Practical_Conversational_Text-to-SQL_dataset_with_Ambiguous_and_Unanswerable_Queries)
- Ambrosia+ ("To RAG or Not to RAG"): adds 2,535 unanswerable questions to AMBROSIA (6,777 total). — [ResearchGate listing](https://www.researchgate.net/publication/401528766_To_RAG_or_Not_to_RAG_That_Is_the_Question_Effective_Text-to-SQL_Generation_Under_Ambiguity)
- General GRPO abstention work outside SQL: Abstain-R1 (arXiv 2604.17073) trains a 3B with GRPO mixing unanswerable samples and finds removing that component raises answerable accuracy but largely removes refusal ability; TIAR (arXiv 2605.25850) compares against a ternary +1 / 0 / -1 reward (TruthRL); AWA-RL (arXiv 2607.10738) mixes 10% to 30% unanswerable queries into RL training as a baseline. — [Abstain-R1](https://arxiv.org/html/2604.17073v1); [TIAR](https://arxiv.org/html/2605.25850v1); [AWA-RL](https://arxiv.org/html/2607.10738)
- Search for RL plus abstention in text-to-SQL surfaced only the abstain-sql repo itself. — [abstain-sql GitHub](https://github.com/amandipd/abstain-sql)

### Inferences
- The TruthRL ternary reward (+1 / 0 / -1) is the same shape as abstain-sql's +1 / 0 / -c reward; citing it positions abstain-sql's reward as an established design, with the penalty sweep as the new axis.
- Abstain-R1's trade-off (more answering accuracy, less refusal) predicts a specific failure to check for: a size or seed where RS(c) looks fine at c = 0 but the model rarely abstains, or the reverse, abstaining on everything and scoring 50 at all c. Reporting the abstain rate and answered-question accuracy next to RS(c) makes this visible.
- TrustSQL's own best open-source baselines are threshold methods; a probability-threshold baseline on the untrained Qwen3.5 model is the field-matching comparison for "does RL add anything over calibrated thresholding."

### Gaps
- I did not verify TrustSQL's final venue (the arXiv listing says "under review"; other sources cite it as ICLR 2025, which I did not confirm here).
- PRACTIQ model-specific numbers were not retrieved.

## What is the headline result, and what would a reviewer expect from a small-budget paper?

### Takeaway
Headlines are one of: a leaderboard rank (Arctic BIRD test 71.83%), a small model beating a large or proprietary one (Reasoning-SQL 14B beats o3-mini by about 4 points; Think2SQL 14B beats GPT-4o; Arctic 7B beats 70B-class systems), or an average across many benchmarks. For a small-budget paper the credible headline is a controlled claim, held across sizes and seeds, not a leaderboard number.

### Cited Findings
- Arctic headline: BIRD leaderboard top rank and 7B outperforming prior 70B-class systems, plus a 6-benchmark average. — [Arctic abstract](https://arxiv.org/abs/2505.20315)
- Reasoning-SQL headline: 14B beats o3-mini by 4% and Gemini-1.5-Pro-002 by 3% on BIRD; RL generalizes better than SFT. — [Reasoning-SQL abstract](https://arxiv.org/abs/2503.23157)
- SQL-R1 headline: 88.6% Spider, 67.1% BIRD. — [SQL-R1 abstract](https://arxiv.org/abs/2504.08600)
- Think2SQL headline: small models gain most from RL; 14B beats GPT-4o on BIRD-dev. — [Think2SQL](https://arxiv.org/html/2504.15077)
- CogniSQL headline: competitive BIRD results on 4 A100 40GB GPUs, framed as efficiency. — [CogniSQL](https://arxiv.org/html/2507.06013)
- Reviewers are primed to discount RL gains reported without variance or standardized evaluation. — [A Sober Look](https://arxiv.org/abs/2504.07086)

### Inferences
- What the field does for scale: same recipe on 3 sizes from one family, one table row per size. abstain-sql already has 4 sizes; using 3 of them (for example 2B, 4B, 9B) with the identical recipe matches the norm.
- What the field skips and a small paper can afford: training seeds. Recommended minimum, based on the gaps above: 3 seeds per size for the main recipe, reported as mean and spread; ablations (penalty c, SFT vs RL, threshold baseline) can run at 1 size with seeds, matching how Arctic and SQL-R1 run most ablations at 1 size (7B or 14B/32B).
- So "same rounds on all sizes" and "focus on one size" are not exclusive in the literature's design: the main result goes on every size; the ablations go deep on one size. The size to go deep on is the one where training moves the score (the 4B in abstain-sql's case), since ablating a model that does not move shows nothing.
- A defensible small-budget headline shape: "GRPO with an abstention reward raises RS(c) at penalty c over the zero-shot model and over a threshold baseline, at 2B and 4B, across 3 seeds, and transfers to TrustSQL's real test sets; gains vanish at 9B where the base is already strong." The last clause matches the OmniSQL/SQL-R1/Think2SQL shrinking-gain pattern and is a finding, not a weakness, if seeds confirm it.
- Expected reviewer checklist, drawn from the papers above: zero-shot base, SFT baseline, a strong API model, at least 1 out-of-distribution benchmark, reward/penalty ablation, abstain rate and answered-accuracy breakdown, seeds or intervals, and released prompts and outputs.

### Gaps
- No source gives an explicit reviewer standard for workshop vs main-venue text-to-SQL papers; the checklist above is an inference from what accepted papers contain.
