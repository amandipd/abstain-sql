# Prior work: RL-trained text-to-SQL with abstention, wrong-answer penalties, and multi-database rewards

Current as of 2026-12-11. Verified items were checked on their arXiv abstract page (and the full HTML for BAR-SQL). Items marked UNVERIFIED were seen only in search snippets or carried over from the 2026-11-04 survey.

Glossary used below:
- GRPO (Group Relative Policy Optimization): an RL method that samples several answers per question and scores each one against the group average.
- Risk-coverage curve: a plot of how often the model is wrong on the questions it chooses to answer (risk) against what share of questions it answers (coverage).
- Learn-then-Test (LTT): a calibration method that picks an abstention threshold and certifies, with a stated probability, that the error rate on answered questions stays under a budget.
- Test-suite / multi-database reward: running the SQL on several differently-filled copies of a database, so a wrong query cannot match the reference answer by luck.

## Q1. Has anyone published RL + explicit abstention reward + text-to-SQL at 10B or smaller since Nov 2026?

### Takeaway
I found none. The only RL + abstention-reward + text-to-SQL paper remains BAR-SQL (January 2026, 1.7B). Every Sept to Dec 2026 text-to-SQL RL paper I found has no abstention; every Sept to Dec 2026 text-to-SQL abstention paper I found has no RL. The closest new threats are two non-RL conformal papers, one of which already uses Learn-then-Test and tests transfer across benchmarks.

### Cited Findings

Text-to-SQL RL papers, Sept to Dec 2026 (no abstention in any):
- Rai, Singh, Aggarwal, "Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL", arXiv 2611.34363, submitted 25 Nov 2026. GRPO on a 3.35B model; reward runs SQL on hidden database copies. Abstract page does not mention abstention or refusal; no risk-coverage or statistical guarantee — [arXiv](https://arxiv.org/abs/2611.34363)
- Reward Blindness (Nair et al.), arXiv 2611.29930, submitted 23 Nov 2026. Theory of which errors an RL reward cannot "see" (a reward that scores a buggy and a correct query the same gives no learning signal to fix the bug). Finds database-level checks with no LLM calls catch 45 to 60% of semantic errors. No abstention, no multi-database reward, model sizes not stated — [arXiv](https://arxiv.org/abs/2611.29930)
- DualSQL (Chen et al., Google/OSU authors), arXiv 2609.18135, submitted 16 Sep 2026. Multi-agent RL, 4B and 8B models, reward uses a stricter correctness check called "robust execution match" (REX). No abstention; abstract does not say REX uses multiple databases — [arXiv](https://arxiv.org/abs/2609.18135)
- ReToolSQL (Kakkar et al.), arXiv 2608.27796, submitted 28 Aug 2026. 31B Gemma 4, supervised warm start then agentic RL with tool use; "composite rewards anchored on execution correctness". No abstention, no risk-coverage, no guarantee, no shift test. Also above the 10B cap — [arXiv](https://arxiv.org/abs/2608.27796)

Text-to-SQL abstention papers, Sept to Dec 2026 (no RL in any):
- Singh, Sarmah, Pasquali, "Know When to Abstain: Conformal Confidence Estimation for Text-to-SQL", arXiv 2611.31190, submitted 23 Nov 2026. A Random-Forest confidence score over a GPT-OSS-120B generator and Gemma-4-31B critic. Uses an LTT threshold (with probability 1 minus delta, error on accepted queries stays under the budget) plus a conformal bound on false abstention. On Spider at a 15% risk budget it answers 52.4% of queries with 9.1% observed error. Transfer to BIRD: confidence still ranks well (AUROC, a 0-to-1 ranking score, 0.72 vs 0.79 on Spider) but the risk guarantee does not transfer, which the authors blame on lost exchangeability (calibration and test data no longer coming from the same distribution). No RL training — [arXiv](https://arxiv.org/abs/2611.31190)
- Liu et al., "Certified Against Which Oracle? Execution Labels Set the Reported Risk of Conformal Abstention for Text-to-SQL", arXiv 2609.25938, submitted 22 Sep 2026. Shows conformal abstention certificates built on single-database correctness labels understate true risk: a multi-instance test suite raises held-out risk 2.73 to 10.23 points above the certified level, and expert labels show a nominal 0.10 certificate carrying 20.0 and 17.2 points of risk. No RL — [arXiv](https://arxiv.org/abs/2609.25938)
- PremiseSQL (Lin et al.), arXiv 2610.22158, submitted 15 Oct 2026. Benchmark of 1,800 flawed-premise queries in 4 categories, evaluated with prompting only. No training, no RL — [arXiv](https://arxiv.org/abs/2610.22158)
- Sentinel, "Trajectory-Derived Confidence for Reliable, Resource-Aware Clinical Text-to-SQL Agents", arXiv 2610.04156 (about Oct 2026). Two ModernBERT scoring heads refuse unanswerable questions before the agent runs; reports Phi-4-mini fabricating answers on half its unanswerable questions. UNVERIFIED (search snippet only); no sign of RL — [arXiv](https://arxiv.org/html/2610.04156v1)
- Richardson, "What Predicts Correctness in Text-to-SQL? A Selective-Prediction Study", arXiv 2607.06799, submitted 7 Jul 2026. Compares correctness signals on BIRD and Spider: self-consistency and log-probability reach 0.61 to 0.68 AUROC, LLM judges 0.72 to 0.78, a two-provider ensemble 0.82; fine-tuned verifiers drop from about 0.78 to about 0.66 on unseen schemas. Reports abstention frontiers (e.g. answering 27% of questions at 24% error). No RL, no guarantee — [arXiv](https://arxiv.org/abs/2607.06799)

General (non-SQL) RL-with-abstention work that bears directly on our reward:
- Che et al., "Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor", arXiv 2608.00301, submitted 31 Jul 2026. Same reward shape as ours (+1 correct, minus lambda wrong, 0 abstain). Claims a KL-anchored learner can drift to refusing everything while mean reward rises toward zero (looks like progress while coverage collapses), and that in the sparse-answer regime group normalization in the advantage estimator effectively replaces any designed penalty with a penalty of 1, moving the learned confidence threshold from lambda/(1+lambda) to 1/2. Repair: train a confidence report with a proper scoring rule and threshold it only at deployment. Not text-to-SQL; model sizes not stated on abstract page — [arXiv](https://arxiv.org/abs/2608.00301)
- "When Silence Is Golden" (ICLR 2026, arXiv 2602.04755): GRPO abstention in temporal QA; at natural rates the model ignores abstention, and balancing the data can flip it into always abstaining. UNVERIFIED (snippet only) — [arXiv](https://arxiv.org/pdf/2602.04755)
- Abstain-R1, arXiv 2604.17073: 3B model, verifiable RL for abstention plus clarification, with an over-abstention penalty. Not SQL. UNVERIFIED (snippet only) — [arXiv](https://arxiv.org/html/2604.17073)
- "Reinforcing Abstention in 3D-LLMs", arXiv 2612.00442 (Dec 2026): abstention after GRPO depends on the starting checkpoint and prompt wording. Not SQL. UNVERIFIED (snippet only) — [arXiv](https://arxiv.org/pdf/2612.00442)
- "Certify or Refuse", arXiv 2608.10893: selective risk control with coverage floors under covariate shift, cross-model. Not confirmed to be SQL. UNVERIFIED (snippet only) — [arXiv](https://arxiv.org/pdf/2608.10893)

Older text-to-SQL abstention work (pre-Sept 2026), from the prior survey:
- LatentRefusal, arXiv 2601.10398 (v3 dated 14 Apr 2026): predicts answerability from hidden activations as a refusal gate; no RL. Confirmed from search listing, abstract not re-read — [arXiv](https://arxiv.org/abs/2601.10398)
- Adaptive Abstention, arXiv 2501.10858 ("Reliable Text-to-SQL with Adaptive Abstention"): title confirmed in search; details not re-read this pass — [arXiv](https://arxiv.org/pdf/2501.10858)
- TrustSQL (2403.15879) and Somov and Tutubalina (2501.09527): not re-checked this pass. UNVERIFIED.

Public visibility of this project:
- The project's own GitHub repo (amandipd/abstain-sql) is indexed by search engines and states the full method (GRPO, +1/0/minus c reward, LTT, 30% decline data, the 2026-11-04 novelty claim) — [GitHub](https://github.com/amandipd/abstain-sql)

### Inferences
- The combination of RL training, an explicit abstain action with a tunable wrong-answer penalty, a risk-coverage sweep, an LTT certificate, and a cross-schema shift test is still unpublished in text-to-SQL as far as I found.
- The certificate half is no longer novel on its own: 2611.31190 already applies LTT to text-to-SQL and already finds the guarantee breaks on a benchmark shift. Our novelty must rest on training the abstention with RL and on how the certificate behaves on an RL-trained abstainer across schema families.
- 2609.25938 supports our test-suite design choice: certificates computed from single-database labels understate risk. Citing it strengthens the case for 5 database copies.
- 2608.00301 is a direct technical risk for the c sweep. If group normalization collapses every c to an effective penalty of 1, the c in {0.5, 1, 4} arms may learn the same threshold. We should check whether learned abstention rates actually differ across c, and cite this paper either way.

### Gaps
- I could not confirm whether any ICLR 2027 or NeurIPS 2026 OpenReview submission combines these pieces; I did not search OpenReview directly in the time budget.
- Model sizes for 2608.00301, 2609.25938, and 2611.29930 are not on their abstract pages.

## Q2. What exactly does Rai et al. 2026 do?

### Takeaway
It is a reward-design paper, not an abstention paper. It runs the final SQL on the original database plus 2 (rarely 3) hidden, code-generated copies, and shows this almost eliminates reward hacks in an audit, but the GRPO training gains are small and noisy. No abstention, no risk-coverage, no guarantee.

### Cited Findings
- Title "Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL"; authors Shreshth Rai, Rishii Kumar Singh, Aksh Aggarwal; submitted 25 Nov 2026 — [arXiv](https://arxiv.org/abs/2611.34363)
- Reward: a "counterfactual database" reward. Strict form pays only if results match on all copies; mean form pays the share of copies that match. Copies from a generator blind to the bug family performed about as well — [arXiv](https://arxiv.org/abs/2611.34363)
- Copies are generated by code one bug family at a time; each query is graded on the original plus two (rarely three) hidden copies — [arXiv HTML/PDF via search](https://arxiv.org/html/2611.34363)
- Audit on 1,302 synthetic questions: the strict form cut buggy queries paid in full from 29.5% to 16.8%, and reward hacks from 54.1% to 1.9%, while rejecting 0 of 2,847 correct queries — [arXiv](https://arxiv.org/abs/2611.34363)
- GRPO on a 3.35B model (search snippet names it the Tiny Aya Global model; SFT trains a LoRA adapter, GRPO continues it). In-domain, the mean CF reward did worse: 8.4% vs 11.7% for single-database reward. On Spider, CF-trained policies reached 29.3% test-suite accuracy vs 27.8% (+1.6 points); per seed the gap was +1.9, minus 0.5, and +3.3 — [arXiv](https://arxiv.org/abs/2611.34363); seed detail from [search snippet of PDF](https://arxiv.org/pdf/2611.34363)
- The two rewards disagreed on only 5 to 7% of rollouts; one seed reversed both signs, so the authors warn single-seed reward comparisons mislead — [arXiv](https://arxiv.org/abs/2611.34363)
- Found an exploit in AgentTune's SQL reward ("WHERE 1 = 1" plus always "yes" earned the same reward as honest SQL; fixed upstream) and the same gap in SkyRL-SQL; in 8 published Spider systems, 8.1 to 14.9% of execution-correct answers fail a test-suite database. UNVERIFIED detail (search snippet of the PDF) — [arXiv PDF](https://arxiv.org/pdf/2611.34363)
- Abstention or refusal: not mentioned on the abstract page — [arXiv](https://arxiv.org/abs/2611.34363)
- Code: github.com/RishiiGamer2201/counterfactual-sql-rewards — [GitHub](https://github.com/RishiiGamer2201/counterfactual-sql-rewards)

### Inferences
- Overlap with us is the multi-database reward only. Our 5-copy correctness check is the same idea as their strict form; we should cite them as concurrent work and note our copies are filled differently rather than per-bug-family.
- Their finding that the stricter reward did not raise in-domain accuracy, and that seeds flip signs, argues for multiple seeds per c arm in our runs.

### Gaps
- I did not read the full paper body, so whether any experiment includes a "cannot answer" output is confirmed only at abstract level.

## Q3. Does BAR-SQL have risk-coverage curves, wrong-answer penalties, or calibration?

### Takeaway
No to all three. BAR-SQL (Qwen3-1.7B, SFT then GRPO) rewards free-text refusals by embedding similarity to a reference, gives partial credit to wrong SQL rather than a penalty, and reports only accuracy on its own benchmark with no shift test.

### Cited Findings
- "Boundary-Aware NL2SQL: Integrating Reliability through Hybrid Reward and Data Synthesis", Tian et al., arXiv 2601.10318, submitted 15 Jan 2026, v1 only — [arXiv](https://arxiv.org/abs/2601.10318)
- Base model: Qwen3-1.7B. Full-parameter SFT (paper says 10 epochs in Sec 4.1, 5 in Sec 3.1, an internal inconsistency) then GRPO — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- SQL reward: 1.0 when execution matches gold; otherwise a fallback of 0.5 times AST F1 (structural overlap with the gold query) plus 0.5 times a dense result-match score. So a wrong query can still earn positive reward — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- Refusal reward: cosine similarity from a Qwen3-0.6B embedding model, stepped: 0.96 or above earns full credit, 0.90 to 0.96 earns 0.8, below earns 0 — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- Wrong-answer penalty: no explicit negative term. Invalid SQL gets 0 from a grammar term; overlong output gets minus 1. The paper mentions an "adversarial penalty" for hallucinated SQL but gives no formula — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- Abstention is free text inside an answer tag, not a structured field — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- No risk-coverage curves, selective accuracy, AURC (area under the risk-coverage curve), calibration analysis, or conformal guarantee — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- No distribution-shift test: the test set Ent-SQL-Bench (1,262 instances) comes from the same synthesis pipeline as training; Spider and BIRD are discussed but not evaluated — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- Unanswerable data is synthetic: ambiguity injection, removing required metric constraints, and deleting schema fields or asking for undefined metrics ("Seed Mutation") — [arXiv HTML](https://arxiv.org/html/2601.10318v1)
- Headline: 91.48% average accuracy on Ent-SQL-Bench vs 48.02% for Claude-4.5-Sonnet — [arXiv HTML](https://arxiv.org/html/2601.10318v1)

### Inferences
- BAR-SQL overlaps with us on: RL (GRPO) + text-to-SQL + small model + synthetic unanswerable data. It differs on every reliability piece: no negative wrong-answer penalty, no penalty sweep, no risk-coverage evaluation, no certificate, no shift test, single-database correctness.
- Its partial credit for wrong SQL pushes the opposite way from our design: it rewards attempting over abstaining when unsure.

### Gaps
- The last 42,000 characters of the BAR-SQL HTML (appendix) were not read; an appendix could contain a calibration figure, though the main text has none.

## Overlap summary per paper

- BAR-SQL (2601.10318, Jan 2026, 1.7B): RL yes; abstention reward yes (embedding similarity); wrong-answer penalty no; risk-coverage no; guarantee no; shift test no; synthetic unanswerable data yes. Highest overlap on training; none on reliability evaluation.
- Rai et al. (2611.34363, Nov 2026, 3.35B): RL yes; multi-database reward yes; abstention no; risk-coverage no; guarantee no; shift test no. Overlaps on the 5-copy reward only.
- Know When to Abstain (2611.31190, Nov 2026, 31B critic + 120B generator): RL no; abstention yes (post-hoc); LTT guarantee yes; benchmark transfer test yes (guarantee fails). Overlaps on the certificate and shift-test halves.
- Certified Against Which Oracle (2609.25938, Sep 2026): RL no; conformal certificate yes; multi-instance test-suite labels yes. Overlaps on test-suite labelling for certificates.
- Abstention as an Action (2608.00301, Jul 2026): RL yes; abstain action with minus-lambda penalty yes; not SQL. Overlaps on the reward shape and predicts a failure mode for our c sweep.
- DualSQL (2609.18135, 4B/8B), ReToolSQL (2608.27796, 31B), Reward Blindness (2611.29930): text-to-SQL RL without abstention.
- Richardson (2607.06799), PremiseSQL (2610.22158), Sentinel (2610.04156), LatentRefusal (2601.10398): text-to-SQL abstention or selective prediction without RL.
