# Prior-art sweep: failure-driven curricula for RL of language models

Sweep date: 13 December 2026. Time budget: about 10 minutes. Sources checked against arXiv abstract pages, arXiv HTML full text, or ACL Anthology pages. Anything I saw only in a search-result list, or recall from memory, is marked UNVERIFIED.

## The plan being checked

Train a small model with GRPO (group relative policy optimization: the model writes several answers to each question and each answer is scored against the group's average). Evaluate. Find the question templates it still fails. Generate more and harder questions of those templates from a program, so every answer is correct by construction rather than written by an LLM. Retrain. Repeat for several rounds. The task is text-to-SQL with abstention: the model either writes SQL or declines.

Five features define the plan:

1. Weakness is measured per template (question type), not per single question.
2. The generator is a program with known-correct answers, not an LLM.
3. The loop runs in rounds: train, evaluate, generate, retrain.
4. The domain is text-to-SQL.
5. The output space includes "decline", and the decline cases are themselves templates.

## Closest prior art, ranked by overlap

### 1. COAL-SQL (closest on features 3 and 4)

- URL: https://arxiv.org/abs/2609.20842 (full text read at https://arxiv.org/html/2609.20842)
- Date: v1 listed as 4 August 2026. The arXiv number (2609) does not match that date; the listing may carry an error.
- Domain: text-to-SQL, BIRD. Backbones Qwen2.5-Coder-7B and Llama-3.1-8B.
- What it does: "Failure-Driven Learning" keeps GRPO as the main objective and turns questions the model never solves into extra training. At each step it adds corrective reasoning traces from a teacher LLM (Qwen3.6-35B-A3B). At each epoch it retrieves more examples whose SQL skeleton matches the failed one.
- Generator: LLM-written. A program picks SQL skeletons (the shape of a query with names stripped); a strong LLM fills in the SQL and the question. SQL is kept if it parses, runs, returns rows and matches the skeleton. An LLM judge checks the question; it passed 84.7% of the time, so answers are not correct by construction.
- How it differs from my plan: failure-targeted practice is retrieved from a fixed bank, not generated fresh, and the paper does not make harder variants. No abstention. Failure is tracked per question and per skeleton, with no evaluate-then-regenerate rounds.
- Status: verified (abstract and HTML full text).

### 2. BAR-SQL, "Boundary-Aware NL2SQL" (closest on features 2, 4 and 5)

- URL: https://arxiv.org/abs/2601.10318 (full text read at https://arxiv.org/html/2601.10318)
- Date: 15 January 2026.
- Domain: enterprise text-to-SQL with abstention. Policy model Qwen3-1.7B. SFT (supervised fine-tuning: copying worked examples), then GRPO with a reward that scores SQL execution and the quality of the abstention reply. Releases Ent-SQL-Bench, which tests SQL accuracy and abstention on ambiguous and unanswerable questions.
- Generator: mixed. 1,575 combinatorial templates filled by random sampling are programmatic. An LLM writes the question text and the SQL (3 samples, kept only if all agree), followed by execution checks and a human spot check. Some decline cases are built by a program, for example by removing a column definition from the schema; the teacher LLM writes the refusal text.
- How it differs from my plan: a single pass, not a loop. No evaluate-then-target step, no curriculum, no rounds. The paper treats error-injection "reflection" data as a one-time synthesis step.
- Status: verified (abstract and HTML full text, first 100,000 characters).

### 3. Frontier Learning (closest on features 1 and 2, outside SQL)

- URL: https://arxiv.org/abs/2609.35426
- Date: 28 September 2026.
- Domain: general reasoning tasks with procedural generators; tasks not named in the abstract.
- What it does: treats each generator's parameters as a search space and uses regret (how much the model could still gain on problems from a given setting) to decide where to generate new problems, online during GRPO. A search-result excerpt says it mutates settings directly with no LLM step; I did not confirm that in the full text.
- How it differs from my plan: online and continuous rather than in rounds; no SQL; no abstention.
- Status: abstract verified; "no LLM step" and the related-work list are UNVERIFIED (search excerpt only).

### 4. SwS, Self-aware Weakness-driven Problem Synthesis (the canonical name for this idea)

- URL: https://arxiv.org/abs/2506.08989
- Date: 10 June 2025. NeurIPS 2025 poster.
- Domain: math reasoning, RLVR (reinforcement learning with verifiable rewards: the reward comes from an automatic checker). 7B and 32B models; average gains of 10.0 points (7B) and 7.7 points (32B) over 8 benchmarks.
- What it does: finds questions the model keeps failing during RL, extracts their core concepts, and synthesizes new problems from those concepts.
- Generator: the abstract does not name it; I believe it is LLM-written (UNVERIFIED). Answers are not correct by construction.
- How it differs from my plan: weakness is per question and per concept, not per template; generator is not a program; math, not SQL; no abstention.
- Status: abstract verified; generator type UNVERIFIED.

### 5. Self-Evolving Curriculum, SEC (closest on feature 1)

- URL: https://arxiv.org/abs/2505.14970
- Date: 20 May 2025 (v4, 30 October 2025).
- Domain: planning (Countdown), inductive reasoning (ARC), math.
- What it does: a bandit (an algorithm that learns which of several options pays off best) picks which predefined problem category to train on next, scored by absolute advantage (how far each answer's reward sits from the group average, which measures learning signal).
- Generator: none. It reorders an existing pool by category.
- How it differs from my plan: it chooses among existing categories; it does not create new or harder questions. It also favors categories with learning signal, not categories with failures.
- Status: verified (abstract).

### 6. MagicBeanStalk

- URL: https://arxiv.org/abs/2610.12659
- Date: 8 October 2026.
- Domain: math, plus a finance extension (14K verifiable problems built from 340 solutions).
- What it does: shows about 88% of a pooled open math corpus is either always solved or always failed, so it gives no GRPO signal (the "zero-advantage trap"). It breaks seed problems apart and rebuilds new problems tuned to the current policy, with up to 3 retry rounds.
- Generator: appears to use a teacher LLM; not confirmed from the abstract (UNVERIFIED).
- How it differs from my plan: per problem, not per template; LLM-driven; no SQL; no abstention.
- Status: abstract verified.

### 7. Weakness-diagnosis loops for agents (2026)

These run the same evaluate, diagnose, generate, retrain loop, but for agents and environments.

- Agent-World. https://arxiv.org/abs/2604.18292. 20 April 2026. Tool-use agents (MCP services). A self-evolving arena finds capability gaps and synthesizes verifiable tasks over rounds. Generator type not stated in the abstract. Verified (abstract).
- DeliveryGym. https://arxiv.org/abs/2609.19801. 17 September 2026. Embodied delivery agent in Unreal Engine 5. Adapts future training shifts to the weaknesses it observes and keeps evaluation fixed. A search excerpt says new tasks come from predefined parameter ranges, with 70% of training aimed at the weakness profile and 30% at the base mix (UNVERIFIED, excerpt only). Abstract verified.
- WEDGE, "From Failures to Learnable Worlds". https://arxiv.org/abs/2610.19420. 14 October 2026. Embodied navigation. An LLM proposes weakness features by contrasting successful and failed runs, checks them on a diagnostic set, maps them to environment settings, and builds new environments over several rounds. Verified (abstract).
- Learning to Build the Environment (EvoEnv). https://arxiv.org/abs/2605.14392. 14 May 2026. General reasoning. The model writes its own Python environments that sample instances, compute reference answers and score responses. Calibrated to the solver's difficulty, not to named failure types. Verified (abstract).

How they differ from my plan: none is SQL and none has abstention. Agent-World, WEDGE and EvoEnv use an LLM somewhere in diagnosis or generation.

### 8. Self-play task generators (model writes its own tasks)

All of these have a model propose tasks at the edge of its own ability. They are the main contrast with a program generator.

- Absolute Zero. https://arxiv.org/abs/2505.03335. 6 May 2025, NeurIPS 2025. The model proposes code reasoning tasks; a code executor checks the tasks and the answers. Closest of this group to "verified by construction", but the tasks are LLM-written. Verified (search excerpt of abstract and project page).
- R-Zero. https://arxiv.org/abs/2508.05004. 7 August 2025, ICLR 2026. A Challenger model writes questions aimed at about 50% Solver success; answers come from Solver majority vote, so they are not guaranteed correct. Verified (search excerpts).
- SPICE. https://arxiv.org/abs/2510.24684. 28 October 2025. A Challenger mines documents to write tasks; grounding in documents reduces hallucinated tasks. Verified (search excerpts of abstract).
- Variational problem synthesis (SvS), "Beyond Pass@1". https://arxiv.org/abs/2508.14029. ICLR 2026. Shares an author with SwS. UNVERIFIED (title only).
- PROPEL, "Breaking the Solver Bottleneck". https://arxiv.org/html/2606.18284. 2026. Trains an LLM task generator with RL to hit a target solve rate. UNVERIFIED (search excerpt only).

### 9. Program generators with verifiers (feature 2, no failure targeting)

- Reasoning Gym. https://arxiv.org/abs/2505.24760. 30 May 2025, NeurIPS 2025 spotlight. Over 100 generators and verifiers with adjustable difficulty; the paper runs curriculum experiments. No SQL. Verified (abstract via search excerpts).
- Enigmata. https://arxiv.org/abs/2505.19914. 26 May 2025, NeurIPS 2025. 36 puzzle tasks, each with a generator and a rule-based verifier; difficulty set by parameters, tiers set by pass@k (the share of k attempts that succeed). Verified (search excerpts).
- Reasoning Core. https://arxiv.org/abs/2509.18083. 2025. Generators with a continuous difficulty knob. UNVERIFIED (excerpt only).
- SynLogic. arXiv about 2505.19641. UNVERIFIED (from memory).

### 10. SQL data generators (feature 2 or 4, no loop)

- RingSQL. https://arxiv.org/abs/2601.05451. 9 January 2026 (v2, 4 August 2026). Schema-independent SQL templates plus LLM paraphrase of the question, built for RLVR. Reports 69.8% average accuracy, 2.1 points above the next-best synthetic set. Closest SQL precedent for "templates with correct answers", but static: no failure targeting, no abstention. Verified (abstract).
- SPFT-SQL. https://aclanthology.org/2025.findings-emnlp.59/. EMNLP 2025 Findings. Iterative self-play fine-tuning with schema-based synthesis and validation feedback, and an error-driven loss. Not RL; no abstention. Verified (ACL abstract).
- ReViSQL, "Human-Level Text-to-SQL via RL on Verified Data". https://arxiv.org/abs/2603.20004. 20 March 2026. Expert-verified BIRD subset (2.5k instances, 61% corrected). Fixes the data, not the model's weak spots; drops unanswerable questions from training. Verified (abstract).

### 11. RL plumbing that filters by difficulty (must cite as baselines)

- DAPO. https://arxiv.org/abs/2503.14476. 18 March 2025. "Dynamic sampling" drops prompts where every sampled answer scores the same, since they give no gradient. Verified (abstract).
- Online Difficulty Filtering. https://arxiv.org/abs/2504.03380. 4 April 2025. Shows the expected improvement is bounded below by the spread of success rates, so mid-difficulty questions teach most; filters batches online. Verified (abstract).
- Evol-Instruct (WizardLM). arXiv 2304.12244, 2023. LLM rewrites instructions to be harder; SFT, not RL. UNVERIFIED (from memory).

### 12. Abstention trained with RL (feature 5, no curriculum)

- AWA-RL, "To Answer or to Abstain". https://arxiv.org/abs/2607.10738. 2026. Search agents. Reports that mixing 10% to 30% unanswerable questions into binary-reward GRPO gives zero relative advantage, so those questions teach little; adds an adjusted refusal reward. Verified (search excerpt of HTML). This matters directly: generating more decline questions may not help unless the reward gives them signal.
- Abstain-R1. https://arxiv.org/abs/2604.17073. 18 April 2026, ACL 2026 Findings. 3B model, RLVR reward for answering, abstaining, and naming the missing information. General QA, not SQL. Verified (abstract).
- Reliable Text-to-SQL with Adaptive Abstention. https://arxiv.org/abs/2501.10858. 18 January 2025. Abstention through conformal checks on schema linking; no RL training described. Verified (abstract).

## Verdict

No paper in this sweep combines all five features. Each feature on its own has clear precedent.

- Failure-driven synthesis for RLVR is named and published: SwS (2025), MagicBeanStalk (2026).
- Choosing training by category is published: SEC (2025).
- Searching a program generator's settings toward the model's frontier is published: Frontier Learning (2026).
- Diagnose-then-generate loops in rounds are published for agents: Agent-World, DeliveryGym, WEDGE (all 2026).
- Failure-driven GRPO for text-to-SQL is published: COAL-SQL (2026), with LLM-written data and retrieval.
- Templates plus GRPO plus abstention for text-to-SQL on a small model is published: BAR-SQL (2026), with no loop.

So the novelty is the combination, and it is narrow. The defensible claim is: "a failure-targeted curriculum, built from program templates with correct-by-construction answers, for RL of selective text-to-SQL (answer or decline), run in evaluate-and-regenerate rounds." Claims like "first failure-driven curriculum" or "first programmatic curriculum for RL" are false.

The gap between my plan and BAR-SQL plus COAL-SQL is thin. A reviewer will say "BAR-SQL's templates plus COAL-SQL's failure loop." The paper needs a result that only the combination can show. Three candidates:

1. Whether targeting the decline templates helps, given AWA-RL's finding that unanswerable questions give little GRPO signal under a plain reward.
2. Whether correct-by-construction answers beat LLM-written ones in the loop, measured directly (COAL-SQL's LLM judge passed 84.7%).
3. Whether gains survive on held-out topics and real benchmarks, or the model just learns the templates.

The residual risk: this was a 10-minute sweep, and 2026 arXiv volume is high. A closer 2026 paper may exist. Before writing related work, search full text of BAR-SQL (second half unread), COAL-SQL and Frontier Learning for follow-ups that cite them.

## Must cite

- Core idea: SwS (2506.08989), SEC (2505.14970), MagicBeanStalk (2610.12659), Frontier Learning (2609.35426).
- SQL neighbors: COAL-SQL (2609.20842), BAR-SQL (2601.10318), RingSQL (2601.05451), ReViSQL (2603.20004).
- Program generators: Reasoning Gym (2505.24760), Enigmata (2505.19914).
- Difficulty filtering baselines: DAPO (2503.14476), Online Difficulty Filtering (2504.03380).
- Self-play contrast: Absolute Zero (2505.03335), R-Zero (2508.05004), SPICE (2510.24684).
- Agent loops: Agent-World (2604.18292), DeliveryGym (2609.19801), WEDGE (2610.19420).
- Abstention by RL: AWA-RL (2607.10738), Abstain-R1 (2604.17073), Reliable Text-to-SQL with Adaptive Abstention (2501.10858).
