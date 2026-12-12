# Abstention RL outside text-to-SQL, synthetic unanswerable SQL data, and abstention across model sizes (Sept–Dec 2026 check, as of 2026-12-11)

Scope note: I ran about 14 searches and fetches over about 10 minutes. "Verified" means I read the arXiv abstract page (or HTML) myself. Items I saw only in search snippets are marked UNVERIFIED. Papers from the 2026-11-04 survey list are not re-described.

## Q1. New RL-trained abstention papers outside text-to-SQL (Sept–Dec 2026), especially penalty sweeps with risk–coverage

### Takeaway
The new work since September 2026 mostly argues *against* putting the wrong-answer penalty inside RL. It says: train for accuracy, then abstain after training with a confidence threshold. That idea first appeared in July. The closest threat to our penalty sweep is 2608.00301 (31 July 2026, just before the window). It proves that GRPO's per-group normalization (rescaling rewards within each group of sampled answers) makes the effective penalty drift toward 1 whatever c is set to. If true, our c ∈ {0.5, 1, 4} sweep could collapse to the same behavior. I found no Sept–Dec paper that sweeps the wrong-answer penalty *and* reports a full risk–coverage curve (error rate plotted against the share of questions answered).

### Cited Findings
- **2608.00301 "Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor: Collapse Law and Repair for Error-Penalized RL"**, by Che, Yuan, Zhao and Yu, submitted 31 Jul 2026 (verified). It studies the reward +1 correct / −λ wrong / 0 abstain. It argues that abstention as a discrete action shuts down both the reward gradient and the KL anchor (the pull back toward the original model). The policy can then drift into refusing everything while training reward rises toward 0. GRPO group normalization moves the learned answer threshold from Chow's t* = λ/(1+λ) (the confidence above which answering pays off) to 1/2. Their fix: train a confidence report with a proper scoring rule, then threshold it at deployment. — [arXiv abs](https://arxiv.org/abs/2608.00301)
  - From the HTML (verified): models are Qwen2.5-1.5B (3 seeds) and Qwen2.5-7B (1 seed) on TriviaQA and PopQA. λ grids are {1, 2, 4.5, 9} in mean-field analysis and {1, 4, 9} in a "Tier-1" sweep; the headline table is at λ = 4.5. On 1.5B, report-level training raised coverage from 0.47 to about 0.8 and accuracy from 0.43 to 0.69. On 7B, the answer gate collapsed by about step 10 and escaped only around steps 6.3k–7.9k (single seed). They also state that "no single λ is training-safe across models." — [arXiv HTML](https://arxiv.org/html/2608.00301)
  - Overlap with us: very high. Same ternary reward, GRPO, a λ sweep that includes 1 and about 4, and two model sizes. It does not cover text-to-SQL, unanswerable-by-construction questions, or a 4-rung ladder.
- **2610.16318 "Strong yet Controllable LLM Abstention without Learning to Abstain" (TAPS)**, by Zhang, Wang, Yang et al., v1 12 Oct 2026, v2 26 Oct 2026 (verified). At matched coverage, it splits risk into answering ability and distinguishing ability (telling right answers from wrong ones). Abstention training wins mainly by answering better. TAPS (train for accuracy, then select post hoc with a probing-based confidence estimator) has 1.5 to 9.4 points lower mean risk than 3 abstention-training methods. It uses 3 LLMs (not named on the abstract page) and 3 factual QA benchmarks. — [arXiv abs](https://arxiv.org/abs/2610.16318)
  - Search-snippet detail (UNVERIFIED in full text): raising TruthRL's abstention reward from −1 to −0.9 gives an abrupt drop in coverage, so coverage can't be tuned smoothly through the reward. — [arXiv HTML](https://arxiv.org/html/2610.16318v1)
  - Overlap: a direct competing baseline. Reviewers will ask why we don't threshold post hoc. Our c sweep is exactly the "reward knob" they call uncontrollable.
- **2611.31065 "Decoupling Solving from Abstention: Single-Rollout Conformal Risk Control for Hard-Budget LLM Reasoning" (Tail-CRC)**, by Chen and Li, v1 23 Nov 2026, v3 30 Nov 2026 (verified). It trains with binary correctness rewards, freezes the model, then applies conformal risk control (a statistical method that guarantees the expected error rate stays under a chosen target) to a token-surprise score. Models: Qwen3.5-4B and Qwen3-8B. On 8B Omni-MATH, wrong submissions drop from 30.3% to 5.8% at a 4K-token budget and from 41.8% to 6.5% at 8K. — [arXiv abs](https://arxiv.org/abs/2611.31065)
  - Search-snippet detail (UNVERIFIED): it derives when wrong-answer penalties starve GRPO exploration. With λ = 1, abstaining has positive expected advantage whenever fewer than 50% of submitted answers are correct. — [arXiv HTML](https://arxiv.org/html/2611.31065)
  - Overlap: it uses a Qwen3.5 model and makes a penalty-RL vs. post-hoc comparison. It is math, not SQL.
- **2611.36016 "AbstentionOPSD: One Example Is Enough to Change When a Reasoning Model Abstains"**, by Li and Gu, 26 Nov 2026 (verified). It uses on-policy reverse-KL self-distillation from a copy of the model prompted to abstain. It trains on 1 unanswerable arithmetic problem for 10 updates. Tested on 7 benchmarks; on Qwen3-4B and 8B it beats training on more than 1,000 examples. Not RL with a reward. — [arXiv abs](https://arxiv.org/abs/2611.36016)
- **2612.13306 "Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention"**, by Yilin Huang et al. (Tsinghua), 8 Dec 2026 (verified). Qwen3-1.7B is RL-trained to answer TriviaQA or say "I don't know", then given more RL on Countdown puzzles. It loses hundreds of net points per 1,000 factual questions, because it now explains before the answer box and states an answer there. Deciding in direct format recovers 71–109% of the loss. — [arXiv abs](https://arxiv.org/abs/2612.13306)
  - Overlap: a warning for us. Abstention learned in one output format can be bypassed by later reasoning-style training. This matters if we add a thinking mode or chain RL stages.
- **Binary RAR** (OpenReview id 9KKNiNKgNk). RL for calibrated "I don't know" on Qwen3-4B and 8B. Hallucination falls from 60.6 to 27.6 on short-form QA for 8B. **UNVERIFIED**: the OpenReview page was behind a browser check, and I could not confirm the venue, the date, or whether it is an ICLR 2027 submission. — [OpenReview PDF](https://openreview.net/pdf?id=9KKNiNKgNk)
- Before the window, but surfaced and relevant: 2607.08456 "Two Axes of LLM Abstention: Answer Correctness and Question Answerability" (a 3-class decision) — [arXiv](https://arxiv.org/pdf/2607.08456); 2607.04332 on RL reward functions for confidence calibration, including a 1/0/−t quiz rule — [arXiv](https://arxiv.org/pdf/2607.04332). Both are from search snippets only: UNVERIFIED.

### Inferences
- The field's direction since July 2026 is "decouple": train for correctness, then abstain post hoc (2608.00301, 2610.16318, 2611.31065). Our project needs a post-hoc-threshold baseline at matched coverage, or reviewers will cite these.
- 2608.00301's collapse law predicts a specific failure for our design. Under GRPO with std normalization, c = 0.5, 1 and 4 may produce near-identical thresholds. Our sweep becomes either a test of that prediction (novel in SQL) or a casualty of it. The cheap guard is to log the effective threshold and run a Dr. GRPO or RLOO variant (both drop the std scaling).
- Our remaining novelty: unanswerability caused by the schema (a hidden column) rather than by the model's lack of knowledge. None of these papers separates "the model doesn't know" from "the question can't be answered from this database", except the July "Two Axes" paper.

### Gaps
- I could not confirm whether 2608.00301 plots risk–coverage across λ. The first 100k characters show only λ = 4.5 in the main table.
- I could not load OpenReview, so I did not systematically scan ICLR 2027 submissions.
- I did not check ACL Anthology (EMNLP 2026 proceedings) directly.

## Q2. Synthetic unanswerable / ambiguous / out-of-scope text-to-SQL data at scale (released after Jan 2026)

### Takeaway
I found no large-scale (more than about 5K questions) synthetic unanswerable text-to-SQL training set released after January 2026. The largest new resources are ABISS (about 2.1K questions per split, with a generator for any SQLite database) and EvoSchema (column-removal perturbations that make questions unanswerable). Our 13,440 questions over 480 schemas would be larger than anything I found, and the out-of-scope category is not covered by any of them.

### Cited Findings
- **ABISS: "Evaluating Text-to-SQL Systems Through Agent Interaction"**, arXiv 2607.23340 (July 2026). It has a question generator for any SQLite database. ABISS-BIRD has 2,098 questions and ABISS-Spider 2,203; unanswerable questions are the majority (50.2% and 52.1%). Agents talk with a simulated user and answer with SQL or an explanation. The GitHub description says EACL 2027 Findings. Sizes and venue come from the search result and GitHub blurb: UNVERIFIED against the paper. — [arXiv HTML](https://arxiv.org/html/2607.23340); [GitHub](https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction)
  - Overlap: the same goal (a generator for unanswerable and ambiguous questions over arbitrary schemas). It differs in that it is an evaluation benchmark, not RL training data, and is about 6x smaller than ours.
- **EvoSchema**, arXiv 2603.10697 (Mar 2026). It applies controlled schema perturbations, including removing the columns the gold SQL uses, which makes the question unanswerable. Training data is built fully automatically; models gain up to 33 points on perturbed evaluation sets. From a search snippet: UNVERIFIED. — [arXiv HTML](https://arxiv.org/html/2603.10697v1)
  - Overlap: nearly identical in mechanism to our "hidden column" unanswerable type. We should cite it and state the difference (our three-way taxonomy plus RL with abstention).
- **"Beyond Correctness: Resolving Underspecification in Agentic Text-to-SQL" (PlanPool)**, arXiv 2610.02739, by Li, Gong, Kanellis and Narayanaswamy, 2 Oct 2026 (verified). It keeps a clarification question pool for agentic SQL and uses benchmarks derived from BIRD-Interact and Spider. No RL and no synthetic generation on the abstract page. — [arXiv abs](https://arxiv.org/abs/2610.02739)
- **BIRD-Interact** (ICLR 2026, arXiv 2510.05318) has 900 tasks; HF `birdsql/bird-interact-lite` (300) and `-full` (600) contain injected ambiguities. It covers ambiguity only, not unanswerable questions. — [HF paper page](https://huggingface.co/papers/2510.05318); [HF dataset](https://huggingface.co/datasets/birdsql/bird-interact-lite)
- **"To RAG or Not to RAG…" (Shakespeare-SQL)**, Hoang et al., IEEE Access vol. 14, 2026. It has 2,535 LLM-generated unanswerable questions over 845 schemas. UNVERIFIED (ResearchGate snippet only; exact date unknown). — [ResearchGate](https://www.researchgate.net/publication/401528766_To_RAG_or_Not_to_RAG_That_Is_the_Question_Effective_Text-to-SQL_Generation_Under_Ambiguity)
- **OMOP text-to-SQL benchmark** (Clinical NLP workshop @ LREC 2026). It has 6,690 paraphrases from 75 templates, with a `<NO_SQL>` abstention token and a reliability score that rewards correct abstention and penalizes unsafe attempts. It is domain-specific (clinical) and template-based. UNVERIFIED (search snippet). — [LREC 2026](https://lrec.elra.info/lrec2026-ws-clinicalnlp-40)
- **LatentRefusal**, arXiv 2601.10398 (Jan 2026). It refuses unanswerable text-to-SQL queries using latent signals inside the model; method not inspected. UNVERIFIED. — [arXiv PDF](https://arxiv.org/pdf/2601.10398)
- Answerable-only synthesis from 2026 (not competitors on abstention): RingSQL 2601.05451 — [arXiv](https://arxiv.org/abs/2601.05451); EvolSQL 2601.04875 — [arXiv](https://arxiv.org/pdf/2601.04875).

### Inferences
- Our dataset scale (13,440 questions, 480 schemas) and the out-of-scope class look novel relative to everything found. "Hidden column" unanswerables are not novel as a mechanism (EvoSchema, BAR-SQL, PRACTIQ).
- ABISS is the strongest held-out evaluation set for us: it is external, generator-based and recent.

### Gaps
- I did not search the Hugging Face hub exhaustively. A quietly released large dataset without a paper could exist.
- I could not verify the ABISS and EvoSchema numbers on the papers themselves.

## Q3. Abstention-trained models across model sizes (scaling)

### Takeaway
No paper I found runs abstention RL across a ladder of 3 or more sizes with a penalty sweep. Existing evidence comes from 2-size side comparisons, and it hints that small models are less stable. 2608.00301 finds collapse at both 1.5B and 7B, with different dynamics. AbstentionOPSD finds 1.7B degrades late while 4B and 8B hold. A 0.8B/2B/4B/9B Qwen3.5 ladder with a c sweep would fill a real gap.

### Cited Findings
- 2608.00301: the 1.5B model silenced questions it still answered correctly (forced-answer correctness 0.94–0.97), with no escape. The 7B model collapsed by about step 10 and escaped late (about 6.3k–7.9k steps, single seed). The 7B base abstained on 0.51 of answerable questions once offered the option. — [arXiv HTML](https://arxiv.org/html/2608.00301)
- 2611.36016 AbstentionOPSD (search snippet, UNVERIFIED in full text): Qwen3-4B and 8B keep their gains through the 10th update with low false abstention. Qwen3-1.7B peaks at 80.4% and settles at 73.1%. The authors attribute late-horizon stability to model capacity. — [arXiv HTML](https://arxiv.org/html/2611.36016)
- 2612.13306: the bypass result is at Qwen3-1.7B. The snippet says the binding appeared at the 1.7B and 8B starts, with stage-2 RL run only at 1.7B and 4B (UNVERIFIED; the abstract mentions only 1.7B). — [arXiv abs](https://arxiv.org/abs/2612.13306)
- Binary RAR: 4B and 8B only (UNVERIFIED). — [OpenReview](https://openreview.net/pdf?id=9KKNiNKgNk)
- Non-RL context: "Reliability Scales Inversely" (2607.18292) measures hallucination across Qwen3 0.6B–14B. FActScore (share of generated facts that are supported) goes 8.7 → 13.4 → 28.1 → 47.5 for 0.6B → 8B (search snippet, UNVERIFIED). — [arXiv](https://arxiv.org/html/2607.18292v3). 2610.29657 looks at abstention on social-bias QA across Qwen3 sizes and quantization (UNVERIFIED). — [arXiv](https://arxiv.org/html/2610.29657)

### Inferences
- A size ladder is the clearest novelty lever we have. The literature gives 2-point comparisons that point to capacity-dependent stability, but no one has traced how the best c, or the collapse point, moves with size.
- The collapse law predicts that small models with low base accuracy (where few submitted answers are correct) are most at risk of abstaining on everything under GRPO. 0.8B on hard SQL is the obvious place to look.

### Gaps
- I did not find TruthRL / KARL / Abstain-R1 follow-ups that add new sizes. A dedicated search of ICLR 2027 OpenReview submissions was blocked.
- I did not verify any results for Qwen3.5 sizes specifically, except Tail-CRC's use of Qwen3.5-4B.
