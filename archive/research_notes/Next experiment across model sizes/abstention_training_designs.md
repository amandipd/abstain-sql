# How abstention-training papers design their experiments (2023 to 2026)

Scope: papers that train LLMs to abstain, refuse, or say "I don't know", mostly with RL (GRPO, a reinforcement-learning method that compares a group of sampled answers to the same prompt and pushes the model toward the better ones). Goal: find what makes their results credible, to guide the abstain-sql decision on Qwen3.5 0.8B/2B/4B/9B.

Research budget note: about 17 tool calls. OpenReview review pages were blocked by a browser check, so reviewer complaints could not be read directly (see Gaps).

## Which papers (2023 to 2026) train models to abstain, and with what method?

### Takeaway
The field moved from fine-tuning on "I don't know" labels (R-Tuning, 2023) to RL with a ternary reward (correct / abstain / wrong) in 2025 to 2026 (TruthRL, Abstain-R1, Rewarding Intellectual Humility, behaviorally calibrated RL). A 2026 strand of work now shows that this ternary reward can collapse into refusing everything, and proposes confidence-report rewards instead.

### Cited Findings
- **R-Tuning** (Zhang, Diao et al., arXiv 2311.09677, v1 16 Nov 2023, NAACL 2024). It builds refusal-aware fine-tuning data: questions the base model gets wrong are relabeled "I don't know", then the model is instruction-tuned on that. Models: OpenLLaMA-3B, LLaMA-7B, LLaMA-13B. It claims refusal is a "meta-skill" that transfers out of domain. — [arXiv](https://arxiv.org/html/2311.09677v3); [repo](https://github.com/shizhediao/r-tuning)
- **CRaFT** (arXiv 2410.06913, Oct 2024). It names the main failure of R-Tuning-style training as over-refusal: models refuse questions they could have answered. It gives two causes: "static conflict" (similar questions get opposite labels) and "dynamic conflict" (the model learns during training, but the "I don't know" labels were fixed from the starting model). — [arXiv](https://arxiv.org/abs/2410.06913)
- **TrustSQL** (Lee, Chay, Cho, Choi, KAIST, arXiv 2403.15879; under review at ICLR 2025). This is a text-to-SQL benchmark with a penalty-based Reliability Score: +1 for correct SQL or correct abstention, 0 for abstaining on a feasible question, a penalty for wrong SQL or for answering an infeasible one. An "abstain on everything" baseline scores 50%, and it often beats complex models under strict penalties. RS later became the official metric of the EHRSQL 2024 shared task. — [arXiv](https://arxiv.org/abs/2403.15879); [OpenReview PDF](https://openreview.net/pdf?id=7ZeoPg3eTA)
- **The Hallucination Tax of Reinforcement Finetuning** (Song, Shi, Zhao, arXiv 2505.13988, 20 May 2025, Findings of EMNLP 2025). Standard RL fine-tuning cut refusal on unanswerable math problems by more than 80%. Mixing 10% unanswerable problems (their SUM dataset) into RL training "substantially" restored refusal, at a cost on answerable accuracy they describe only as minimal. — [arXiv](https://arxiv.org/abs/2505.13988)
- **AbstentionBench** (Kirichenko et al., FAIR/Meta, arXiv 2506.09038, June 2025). An evaluation-only benchmark: 20 datasets, more than 35,000 questions where abstaining is correct, 20 frontier LLMs tested. — [arXiv](https://arxiv.org/html/2506.09038v1); [GitHub](https://github.com/facebookresearch/AbstentionBench)
- **RLCR, "Beyond Binary Rewards"** (Damani et al., arXiv 2507.16806, July 2025; v2 May 2026). GRPO where the model also states a confidence, and the reward adds a Brier score (a penalty for confident wrong answers and unconfident right ones). Main model: Qwen2.5-7B base, no KL penalty (KL is the term that keeps the trained model close to the starting model). — [arXiv](https://arxiv.org/html/2507.16806)
- **TruthRL** (arXiv 2509.25760, about Sept 2025; v2 June 2026). GRPO with a ternary reward: +1 correct, 0 abstain, −1 wrong ("hallucination"). — [arXiv](https://arxiv.org/html/2509.25760)
- **Behaviorally calibrated RL** (Wu, Liu, Zeng, Zhan, Cai, Huang, arXiv 2512.19920, 22 Dec 2025; ICLR 2026 workshop). RL trains the model to output a calibrated probability of being right, using a strictly proper scoring rule (a reward that is maximized only by reporting your true confidence), then abstain below a user-chosen risk threshold. Model: Qwen3-4B-Instruct. — [arXiv](https://arxiv.org/abs/2512.19920)
- **Rewarding Intellectual Humility** (arXiv 2601.20126, 27 Jan 2026). GRPO (TRL library) with a ternary reward and a tunable abstention reward. Models: Granite-3.3-2B-Instruct and Qwen-3-4B-Instruct, on MedMCQA and MATH. — [arXiv](https://arxiv.org/html/2601.20126)
- **Abstain-R1** (arXiv 2604.17073, 18 Apr 2026). SFT then GRPO on Qwen2.5-3B-Instruct. Unanswerable questions get 0.3 for abstaining plus 0.7 if a follow-up clarification is judged correct; answerable questions get +1 correct, −1 for a false refusal, 0 otherwise. — [arXiv](https://arxiv.org/html/2604.17073)
- **"Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor"** (Che, Yuan, Zhao, Yu, arXiv 2608.00301, 31 Jul 2026). It proves that the +1 / −λ / 0 reward can drift a KL-anchored learner to refuse everything, while training reward climbs toward 0 and looks like progress. With GRPO's group normalization (rescaling rewards within each group of samples) in a regime where few samples answer, the designed penalty λ is effectively replaced by 1, which moves the learned "answer only if this confident" threshold to 1/2. — [arXiv abs](https://arxiv.org/abs/2608.00301); [HTML](https://arxiv.org/html/2608.00301)
- **"Honesty Is a Race"** (Bottman, Oblomkov, arXiv 2611.15779, 11 Nov 2026). Theory plus small experiments on when verifiable-reward RL teaches a model to bluff versus be honest; it includes abstention on grade-school math. It notes earlier work showing a static ternary reward can lock in early over-abstention, and an adaptive-reward method (AWA-RL). — [arXiv](https://arxiv.org/abs/2611.15779); [PDF](https://arxiv.org/pdf/2611.15779)
- Other 2026 titles found but not read: TIAR (arXiv 2605.25850, advantage reweighting for abstention), "Rewarding Efficient Reasoning Improves Abstention" (arXiv 2609.20846), a clinical text-to-SQL confidence paper (arXiv 2610.04156), TrustDABench (arXiv 2608.24145). A curated list exists. — [search results](https://arxiv.org/pdf/2605.25850); [awesome list](https://github.com/saikrishnarallabandi/awesome-rl-calibrated-decisions)

### Inferences
- The abstain-sql reward (+1 / 0 / −c) is the same ternary shape as TruthRL and Intellectual Humility. That makes the collapse paper (2608.00301) directly relevant: it predicts that GRPO's normalization can change the effective penalty, so a sweep over c may behave less differently than designed.
- No paper found trains text-to-SQL abstention with RL. TrustSQL evaluates pipelines and prompting. That is a gap abstain-sql can claim, provided it states it as "I found none" rather than "none exist".

### Gaps
- "Rewarding Doubt" and the "Know Your Limits" abstention survey (Wen et al.) were not fetched in this budget. Their designs are not recorded here.
- No RL-based text-to-SQL abstention paper was found in the searches run.

## How many model sizes and families do they train? Same recipe on all, or one focus plus checks?

### Takeaway
The dominant design is one main model (or two around 7B from different families), with the full set of baselines and ablations on that model only. Other sizes appear in a smaller scaling appendix with fewer comparisons. No paper found runs the full ablation grid on every size.

### Cited Findings
- TruthRL: main experiments on 2 models from 2 families, Llama3.1-8B-Instruct and Qwen2.5-7B-Instruct. A separate scaling appendix adds Llama3.2-3B, Qwen2.5-3B and Qwen2.5-32B, and TruthRL is also applied to Llama3.3-70B for a comparison against GPT-5/o3. The scaling appendix reports only truthfulness and hallucination, not the full metric set. — [TruthRL](https://arxiv.org/html/2509.25760)
- Abstain-R1: trains 1 model only, Qwen2.5-3B-Instruct. Larger models (Qwen2.5 7B and 32B, Llama3.1-8B, DeepSeek-V3, DeepSeek-R1) appear only as untrained comparison points. — [Abstain-R1](https://arxiv.org/html/2604.17073)
- Behaviorally calibrated RL: trains 1 model, Qwen3-4B-Instruct, and compares it to frontier APIs (GPT-5, Gemini-2.5-pro). — [arXiv](https://arxiv.org/abs/2512.19920)
- RLCR: main results on 1 model (Qwen2.5-7B); an appendix checks OLMo-2 and Qwen3 for generality. — [RLCR](https://arxiv.org/html/2507.16806)
- Rewarding Intellectual Humility: 2 models (Granite 2B, Qwen3 4B), which differ in family as well as size. Most of the penalty sweeps (up to 12 values on MATH) were run on Granite only. — [arXiv](https://arxiv.org/html/2601.20126)
- Collapse paper: 2 sizes of one family, Qwen2.5-1.5B and Qwen2.5-7B. — [HTML](https://arxiv.org/html/2608.00301)
- R-Tuning: 3 sizes (3B, 7B, 13B), with the same recipe on each; this is fine-tuning, which is far cheaper per run than RL. — [R-Tuning](https://arxiv.org/html/2311.09677v3)
- AbstentionBench isolates size within a family: Llama 3.1 Instruct at 8B, 70B and 405B; the OpenReview version adds a Qwen 2.5 size series. It isolates the effect of reasoning training by pairing each reasoning model with its non-reasoning base. — [arXiv](https://arxiv.org/html/2506.09038v1); [OpenReview](https://openreview.net/pdf?id=OkHC30LLpO)

### Inferences
- The credible pattern to copy: pick one "focus" size for the full experiment (seeds, penalty sweep, baselines, ablations), then run the single best recipe on the other sizes as a scaling check. abstain-sql's 2B is the natural focus: it has the most headroom (−19.2 to 55.9) and is cheapest. The 4B and 9B then answer "does it hold, and does the gain shrink with size".
- AbstentionBench's pairing trick is worth copying: compare each trained model with its own untrained base, at every size, under the same prompt and decoding.

### Gaps
- No paper found states whether its smaller-size scaling runs used identical hyperparameters to the main model (TruthRL's training-details appendix was cut off in the fetch).

## How many random seeds, and how do they report variance?

### Takeaway
Almost none of the abstention-RL papers report multiple training seeds or error bars. This is the clearest weakness in the field and the cheapest place for abstain-sql to be more rigorous than published work.

### Cited Findings
- TruthRL: no seed count and no error bars found; single point estimates. — [TruthRL](https://arxiv.org/html/2509.25760)
- Abstain-R1: no seeds, repeated runs, or error bars reported. — [Abstain-R1](https://arxiv.org/html/2604.17073)
- RLCR: no seeds or error bars in the main text; it notes results matched across A100 and H100 hardware. — [RLCR](https://arxiv.org/html/2507.16806)
- Rewarding Intellectual Humility: no seeds or error bars, and a held-out test set of about 100 questions, so one question moves accuracy by about 1 point. — [arXiv](https://arxiv.org/html/2601.20126)
- Collapse paper: 3 seeds per run at 1.5B, a single seed at 7B. — [HTML](https://arxiv.org/html/2608.00301)
- Honesty Is a Race: 3 seeds reported for one experiment (depth-3 Datalog), where at least 67% honesty held across seeds. — [arXiv](https://arxiv.org/abs/2611.15779)
- The wider RL-reasoning literature has called this out. "A Sober Look at Progress in Language Model Reasoning" (Hochlehnert et al., arXiv 2504.07086, 2025) found that changing only the random seed causes double-digit swings on small benchmarks (up to 15 points on AIME'24, 30 problems), and that many claimed RL gains shrink to modest under careful evaluation. They recommend many evaluation seeds for small test sets (the current version says at least 30; they used 10 for AIME/AMC and 3 elsewhere). — [arXiv](https://arxiv.org/html/2504.07086); [abs](https://arxiv.org/abs/2504.07086)
- ReasonBENCH (arXiv 2512.07795) runs 30 independent trials per configuration, set by a power analysis (a calculation of how many runs are needed to detect a given effect). — [search result](https://arxiv.org/pdf/2512.07795)

### Inferences
- For abstain-sql, 3 training seeds on the focus model plus a bootstrap interval on the test set (resampling test questions to see how much the score would move by chance) would already exceed every abstention-RL paper reviewed here.
- The 9B result (87.0 to 86.7) is a 0.3-point change. Without seeds or a test-set interval, it cannot be distinguished from "no effect" or a small effect either way. The 4B gain (about 20 points) is very likely larger than seed noise, but that is unverified until seeds are run.
- Two kinds of noise should be separated: training-seed noise (rerun training) and evaluation noise (resample test questions or decoding seeds). "Sober Look" shows the second alone can be large on small test sets.

### Gaps
- Could not access OpenReview reviews (browser verification wall) to confirm whether reviewers of TrustSQL or AbstentionBench complained about seeds.

## What baselines do they compare against?

### Takeaway
Standard baselines are: the untrained model prompted to abstain, SFT on "I don't know" labels (R-Tuning style), plain RL without an abstention option (binary reward), a confidence-threshold method, larger untrained models, and frontier APIs. TrustSQL adds the "abstain on everything" floor, which is essential under penalty scoring.

### Cited Findings
- TruthRL baselines: prompting, vanilla SFT, RFT (rejection-sampling fine-tuning: fine-tune on the model's own correct samples), R-Tuning, RLHF, RLKF, and a binary-reward version of itself. — [TruthRL](https://arxiv.org/html/2509.25760)
- RLCR baselines: base model prompted for confidence, binary-reward RL, RL plus a separately trained confidence classifier, RL plus a linear probe on hidden states, token-probability confidence, and an SFT-warmup variant. — [RLCR](https://arxiv.org/html/2507.16806)
- Abstain-R1 baselines: 5-shot prompting, several SFT variants (one using DeepSeek-V3 reasoning traces), and larger untrained models up to 32B plus DeepSeek-V3/R1. — [Abstain-R1](https://arxiv.org/html/2604.17073)
- Behaviorally calibrated RL: compares a trained 4B model against GPT-5 and Gemini-2.5-pro; its headline is that the 4B's gain on a log-scale accuracy-to-hallucination ratio (0.806) beats GPT-5's (0.207) on BeyondAIME. — [arXiv](https://arxiv.org/abs/2512.19920)
- Rewarding Intellectual Humility: base model with and without an explicit "I don't know" option, RL-only, SFT-then-RL with random "I don't know" labels, and SFT-then-RL with R-Tuning labels. — [arXiv](https://arxiv.org/html/2601.20126)
- TrustSQL: "abstain on everything" scores 50% on RS and often beats complex pipelines under strict penalties; pipelines (SQL generator plus infeasible-question detector plus error detector) and unified single-model methods are both compared. — [arXiv](https://arxiv.org/abs/2403.15879)

### Inferences
- A minimal credible baseline set for abstain-sql: (1) untrained model with the same abstain prompt, at each size; (2) "abstain on everything"; (3) "answer everything" (the plain text-to-SQL model); (4) the same RL with no abstain option or no penalty (isolates the abstention reward); (5) a confidence-threshold method on the untrained model (abstain when sampled SQL answers disagree); (6) the larger untrained model, so "trained 2B vs untrained 9B" is a headline comparison. Behaviorally calibrated RL shows "small trained beats big untrained" is a result reviewers find compelling.

### Gaps
- No paper found used a self-consistency threshold (abstain when samples disagree) as a baseline for SQL specifically.

## What ablations do they run?

### Takeaway
Nearly every paper sweeps the abstention reward or the wrong-answer penalty. Fewer vary the share of unanswerable training data, though the Hallucination Tax paper shows that share (10%) matters a lot.

### Cited Findings
- TruthRL ablations: binary vs ternary reward; abstention reward of −0.5, 0, +0.5; rule-based vs LLM judge; offline DPO vs iterative DPO vs online GRPO; three different LLM judges. No data-mix ablation found. — [TruthRL](https://arxiv.org/html/2509.25760)
- Rewarding Intellectual Humility: abstention reward swept from −0.5 to +0.3 on MedMCQA and over 12 values from −0.95 to +0.25 on MATH (Granite only). It attributes R-Tuning's weak result to a data mix that ended about 60% "I don't know" after SFT, versus about 30% for random labeling, and proposes 10 to 30% as future work. — [arXiv](https://arxiv.org/html/2601.20126)
- Abstain-R1: removes SFT, removes RL, removes unanswerable training data, removes the clarification reward; sweeps the false-refusal penalty at 0, −0.5, −1. — [Abstain-R1](https://arxiv.org/html/2604.17073)
- Hallucination Tax: 10% unanswerable data in RL training restored refusal that standard RL had cut by more than 80%. — [arXiv](https://arxiv.org/abs/2505.13988)
- Collapse paper: penalty λ swept over {1, 4, 9} and {1, 2, 4.5, 9}; at 1.5B the answer probability fell from 1.000 to at most 0.008 within 10 optimizer steps under the penalty reward. At 7B the model collapsed by step 10, stayed collapsed about 6,000 steps, then recovered between steps 6.3k and 7.9k. Their fix (train a confidence report, abstain only at deployment) raised 1.5B coverage from 0.47 to about 0.8 and accuracy from 0.43 to 0.69. — [HTML](https://arxiv.org/html/2608.00301)

### Inferences
- For abstain-sql, the two ablations with the most support are the penalty c (already part of RS(c)) and the answerable share of training data. Tracking coverage (share of questions answered) across training steps would catch the collapse pattern the 2026 paper describes.
- The collapse paper's 7B "stuck then escaped" timeline is a warning that the 9B's flat result could depend on run length, not only on model size.

### Gaps
- No paper found ablates the number of training rounds (iterated RL rounds as in abstain-sql round 0 / round 1).

## Does the benefit of abstention training shrink with model size?

### Takeaway
Yes, roughly: the strongest models gain least, but the trend is not smooth below 8B. Untrained abstention also barely improves with scale, so the "room to gain" depends on starting score, not size alone.

### Cited Findings
- TruthRL scaling table, truthfulness gain from prompting to TruthRL: Llama3.2-3B +25.5, Qwen2.5-3B +22.2, Qwen2.5-7B +22.5, Llama3.1-8B +31.9, Qwen2.5-32B +10.9. The paper says the relative gain is larger for smaller models, which hallucinate more when prompted. The 32B starts much higher (29.1 vs −0.3 to 10.6 for the others). — [TruthRL](https://arxiv.org/html/2509.25760)
- AbstentionBench: model scale has almost no effect on untrained abstention (Llama 8B vs 70B vs 405B). Reasoning fine-tuning lowers abstention by 24% on average, and more reasoning tokens make it worse. — [arXiv](https://arxiv.org/html/2506.09038v1)
- Rewarding Intellectual Humility: the 4B kept more accuracy under moderate penalties than the 2B, which the authors read as better internal calibration; based on 2 models only. — [arXiv](https://arxiv.org/html/2601.20126)
- Behaviorally calibrated RL: a trained 4B beat GPT-5 and Gemini-2.5-pro on its uncertainty metric, and the authors argue uncertainty estimation is a skill separable from raw accuracy. — [arXiv](https://arxiv.org/abs/2512.19920)

### Inferences
- abstain-sql's pattern (2B +75 points, 4B +20, 9B about 0) matches TruthRL's "largest, highest-starting model gains least". The 9B starts at 87.0, close to a ceiling, as TruthRL's 32B started far above its smaller models.
- A plausible mechanical cause for the flat 9B, not yet tested: when most of a GRPO group's samples are already correct, all samples get the same reward, the advantage (how much better a sample is than its group's average) is zero, and no learning signal flows. The collapse paper (Proposition 7) adds that simply filtering such groups does not fix a drift problem. Logging the share of zero-advantage groups per step at each size would test this.
- To make a size claim conclusive, report the gain as a share of available headroom (gain divided by 100 minus starting score), not only raw points. By this measure the 9B's headroom is 13 points and the 2B's is about 119.

### Gaps
- No paper found trains 4 sizes of one family with one identical RL recipe and seeds; TruthRL's scaling appendix is the closest, and it mixes two families.

## How do they measure over-refusal (declining answerable questions)?

### Takeaway
The better papers report a false-refusal rate on answerable questions as its own number. Many only report an overall abstention rate, which hides whether the model refused the right questions.

### Cited Findings
- Abstain-R1 reports the False-Unknown rate on answerable questions: 18.8% for the base 3B, 20.4% after training, while refusal on unanswerable questions rose from 9.4% to 68.1%. — [Abstain-R1](https://arxiv.org/html/2604.17073)
- TruthRL reports an "uncertainty rate" (all abstentions) and a truthfulness score (accuracy minus hallucination, with abstention weight 0 by default), but no separate over-refusal number on answerable questions. — [TruthRL](https://arxiv.org/html/2509.25760)
- Rewarding Intellectual Humility reports Adjusted Accuracy (correct divided by correct plus wrong) and Abstention Recall (abstentions divided by abstentions plus wrong), but no explicit over-refusal metric. — [arXiv](https://arxiv.org/html/2601.20126)
- CRaFT defines over-refusal as refusing questions the model could have answered correctly; it treats "could have answered" as relative to the model's own knowledge, which shifts during training. — [arXiv](https://arxiv.org/abs/2410.06913)
- AbstentionBench reports abstention precision close to 1 for most models, so in untrained models the main failure is answering when they should not, not over-refusing. — [arXiv](https://arxiv.org/html/2506.09038v1)
- TrustSQL's five-case breakdown separates "abstain on a feasible question" (case II, scored 0) from correct and wrong answers, so over-refusal is a directly countable cell. — [arXiv](https://arxiv.org/abs/2403.15879)

### Inferences
- abstain-sql already has TrustSQL's five cases. Reporting cases I to V separately for every model and round, plus a CRaFT-style over-refusal count ("declined, but the untrained model's samples got it right"), would answer the over-refusal question better than most papers here.

### Gaps
- Could not confirm the exact over-refusal metrics in R-Tuning's tables (fetched tables lacked headers).
