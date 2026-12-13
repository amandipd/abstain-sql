# Conference sweep: submissions under review and newly accepted papers

Checked 13 December 2026, in about 10 minutes. I searched OpenReview directly through its public search API (the machine-readable search that returns titles and full abstracts), plus the ACL Anthology proceedings pages for EMNLP 2026, Findings 2026 and AACL 2026, plus web search. This sweep skips the papers already known: BAR-SQL, Know When to Abstain (2611.31190), Tail-CRC, TAPS, Abstention as an Action, Rai et al. 2611.34363 and PremiseSQL. It also skips the arXiv-only papers in `papers.md` in this folder, except where a conference listing adds something new.

**Bottom line:** no submission or newly accepted paper does my plan. No one trains a small open model with GRPO (a reinforcement-learning method that scores a group of sampled answers against each other) on text-to-SQL with a decline option and a +1 / 0 / −c style reward, then certifies it with Learn-then-Test (a threshold-picking method that guarantees the error rate on answered questions stays under a target, with stated confidence). The pieces exist separately. The nearest threats are HERA (a failure-driven loop for abstention, but for agents and without training weights), a GRPO-trained 4B SQL **autocomplete** model with an abstention gate, and RLEC (RL abstention with a tunable confidence target, but for general QA).

## How I verified

- "API abstract" means I read the full abstract returned by the OpenReview search API. The forum link is given; I did not open the PDF.
- "Page opened" means I fetched the ACL Anthology or arXiv page myself.
- "UNVERIFIED" means I saw the title or a search snippet only.
- Google Scholar redirected to a bot check (a CAPTCHA page), so I did not use it. Paper Copilot had no ICLR 2027 page in search results; I could not search it. papers.cool search returned nothing on abstention.

## Search terms used

OpenReview ICLR 2027 (group `ICLR.cc/2027/Conference`): text-to-SQL abstention; abstain; refusal; unanswerable; reinforcement learning; GRPO; conformal; reliable; trustworthy; small language model; ambiguous; SQL abstention; learning to abstain reinforcement learning; abstention reward GRPO; I don't know reward hallucination; refusal RL hallucination; selective answering RL; abstention calibration RL; answer or abstain reward; reliability reward penalty wrong answers; unanswerable questions RL; know what they don't know RL; selective prediction risk coverage database; TrustSQL reliability score; penalty wrong answer abstain reward database; failure-driven data synthesis RL SQL; test suite database execution multiple databases; EHRSQL unanswerable; table question answering abstain.
OpenReview NeurIPS 2026 and ICML 2026 groups: the same SQL terms, plus abstention RL terms for NeurIPS. OpenReview with no venue filter: the SQL abstention terms, which surfaced ACL Rolling Review (ARR) and NeurIPS 2026 workshop entries.

## ICLR 2027 submissions (all under review unless noted)

### Text-to-SQL with abstention, refusal or reliability

| Paper | What it does | Overlap with my plan | Link |
|---|---|---|---|
| Know When to Abstain: Conformal Confidence Estimation for Text-to-SQL | Same as arXiv 2611.31190, now confirmed as an ICLR 2027 submission. Critic model plus Random Forest score, Learn-then-Test threshold. No training. | Known. Owns "Learn-then-Test certificate for text-to-SQL". | [forum TFfOE0cToy](https://openreview.net/forum?id=TFfOE0cToy) (API abstract) |
| FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL | Same as arXiv 2612.14463, also an ICLR 2027 submission. Benchmark: answer, ask or refuse per turn; 13,024 conversations. Tests 3 open-weight models; no training. | Synthetic decline data at scale in SQL. Same group as the paper above. | [forum Diu1GMQGNl](https://openreview.net/forum?id=Diu1GMQGNl) (API abstract) |
| DualMind: When to Answer and When to Clarify in Text-to-SQL | Conformal calibration keeps plausible readings; emits SQL only when all survivors mean the same thing; proves an error bound. Tested on a 41,344-parameter toy Transformer, not an LLM. | A certified error bound for text-to-SQL answering, but no RL and no real model. | [forum 9jNUkCuHPs](https://openreview.net/forum?id=9jNUkCuHPs) (API abstract) |
| Separating Ordering, Calibration, and Audit Evidence in Text-to-SQL Acceptance | A trained Qwen "residual readout" scores whether to accept a query. On WikiSQL, risk among accepted queries drops from 7.1% to 2.7%. | Accept-or-reject scoring for SQL with risk calibration. A scorer, not an RL-trained generator. | [forum xetELCttF2](https://openreview.net/forum?id=xetELCttF2) (API abstract) |
| Beyond Correctness: Resolving Underspecification in Agentic Text-to-SQL | Agents that ask clarifying questions; shows a correct result can hide unverified assumptions. Also arXiv 2610.02739. | Ambiguity handling, by asking, not declining. | [forum VAawHh8qdz](https://openreview.net/forum?id=VAawHh8qdz) (API abstract) |
| Asking What Matters: Disagreement-Guided Ambiguity Detection | Detects SQL-changing ambiguity before asking. **Withdrawn.** | Ambiguity detection only. | [forum A0J3gUSlxW](https://openreview.net/forum?id=A0J3gUSlxW) (API abstract) |
| When Valid SQL Is Still Wrong: Evidence-Bound Query Contracts | Pass, fail or unknown checks on SQL. **Desk rejected** (rejected without review). | Three-way accept decision; no training. | [forum gwiJbEPT0N](https://openreview.net/forum?id=gwiJbEPT0N) (API abstract) |

### Small models or RL for SQL (no decline option)

| Paper | What it does | Overlap with my plan | Link |
|---|---|---|---|
| Context-Grounded Data Curation and Gate-First RL Reward Design for SQL Autocomplete | GRPO with a hard abstention gate before an LLM-judge reward. Trains a 4B model to stay silent when the cursor context is not enough. Beats a 30B model live. Also listed at the "Pre-to-Post NeurIPS 2026" venue on OpenReview. | **Closest RL design in SQL.** Small model, GRPO, rewarded silence. But it is autocomplete, not question-to-SQL, and has no penalty sweep or certificate. | [forum 2zNMbonNRe](https://openreview.net/forum?id=2zNMbonNRe) (API abstract) |
| SQaLe: A Large Realistic Dataset to Empower Small Specialized Text-to-SQL Models | 1.4 million semi-synthetic questions; GRPO on a small model gives about 33 points on BIRD. | Small model plus GRPO plus synthetic data, but no abstention. | [forum wmDr8UmXdG](https://openreview.net/forum?id=wmDr8UmXdG) (API abstract) |
| State-of-the-Art Text-to-SQL via RL with Verified Data (ReViSQL) | RL with execution plus bounded SQL equivalence checks; beats GPT-5.6 and Claude Fable 5 by 3 to 8 points at 12 to 15% of the cost. Uses Kimi-K2.6, a large model. | Shows execution reward can pass wrong SQL that returns the right rows: the same problem my multi-database check targets. No abstention. | [forum wzJJlwuRRa](https://openreview.net/forum?id=wzJJlwuRRa) (API abstract) |
| Enhancing Robustness of Small-Scale Models for Text-to-SQL | Schema enrichment plus noise-aware training for small models. | Small models; no abstention. | [forum aF5khK6kyD](https://openreview.net/forum?id=aF5khK6kyD) (API abstract) |

### Abstention with RL in general (not SQL)

| Paper | What it does | Overlap with my plan | Link |
|---|---|---|---|
| HERA: Harness–Environment Co-Evolution for Reliable Agentic Abstention | Builds feasible and infeasible task pairs by mutating environments; uses failures on past tasks to generate new tasks and adapt the agent harness. Abstention accuracy rises from 61.7% to 83.3%. | **Closest to my hill-climbing loop.** Failure-driven generation of decline cases. But it evolves the prompt-and-tool harness, not model weights, and is not SQL. | [forum aqyvExE4ST](https://openreview.net/forum?id=aqyvExE4ST) (API abstract) |
| Reinforcement Learning Done Right for Explicit Confidence Targets (RLEC) | Says most RL abstention uses a fixed error penalty. Trains one model to hit a confidence target p given in the prompt; the old penalty blows up as p nears 1. | Directly about my −c penalty. A reviewer will ask why I sweep c instead of conditioning on a target. General QA only. | [forum MTghgiQ5iK](https://openreview.net/forum?id=MTghgiQ5iK) (API abstract) |
| Bridging the Detection-to-Abstention Gap (Judge-Then-Solve) | SFT warm-up plus RL; the model first judges whether premises are enough, then solves or abstains. Qwen, 3 seeds. | RL abstention on missing information. Not SQL. | [forum SdNqYzEWkM](https://openreview.net/forum?id=SdNqYzEWkM) (API abstract) |
| Strong yet Controllable LLM Abstention without Learning to Abstain | Same as TAPS (arXiv 2610.16318), confirmed as an ICLR 2027 submission. | Known. | [forum fyg41v8ETo](https://openreview.net/forum?id=fyg41v8ETo) (API abstract) |
| When Do Models Admit They Are Wrong? Failure Disclosure Is Unstable Under RL | Repeated GRPO runs reach similar accuracy but differ a lot in whether they admit failure; small sampling differences redirect it. | A seed-variance warning: I should report decline behavior across several seeds, not one. | [forum uYoWwqqa1f](https://openreview.net/forum?id=uYoWwqqa1f) (API abstract) |

## NeurIPS 2026 (accepted, December 2026)

- **Cross-Question Reliable Reinforcement Learning** (poster). RL post-training of confidence across questions so a model can abstain or defer. General, not SQL. [forum 7WpdfgWglP](https://openreview.net/forum?id=7WpdfgWglP) (API abstract, first 400 characters only).
- **Aligning Language Models with Selective Prediction** (poster). Trains for selective prediction (answering only where likely correct). General. [forum vXRPlOT3KJ](https://openreview.net/forum?id=vXRPlOT3KJ) (API abstract, first 400 characters only).
- **Agentic Abstention: Do Agents Know When to Stop Instead of Act?** (poster). Defines when an agent should stop calling tools. General. [forum eURViGZicT](https://openreview.net/forum?id=eURViGZicT) (API abstract, partial).
- **Be CARE-ful with Text-to-SQL Benchmarks** (Evaluations and Datasets track poster). Tests concurrency, access control and rule compliance for SQL agents. No abstention training. [forum EF3uDjMiF1](https://openreview.net/forum?id=EF3uDjMiF1) (API abstract, partial).
- SQL papers in the main track (CAPER, DiagSQL, BIRD-RL) are RL for accuracy; none has a decline option (titles from the API; abstracts not checked in full).
- **Workshops.** Sentinel (arXiv 2610.04156, NeurIPS 2026 Resource-Aware Agentic AI workshop; page opened): a post-hoc classifier that refuses, halts or withholds answers for clinical text-to-SQL, tuned to the EHRSQL reliability score. No RL. SQL-Zero (CL4FMAgents workshop at NeurIPS 2026): self-play text-to-SQL with zero labelled pairs; no abstention ([forum noIVUIuOSA](https://openreview.net/forum?id=noIVUIuOSA), API abstract partial).

## ICML 2026 (accepted)

Only RL-for-accuracy SQL papers: MARS-SQL, AST-matching rewards, dynamic workflows. None declines. Titles from the API only: UNVERIFIED beyond titles.

## EMNLP 2026, Findings 2026 and AACL 2026 (ACL Anthology, published)

I scanned every title on the EMNLP 2026, Findings 2026 and AACL 2026 event pages.

- **Complete or Abstain? Aligning SQL Completion with User Preferences (PACE-SQL)**, EMNLP 2026 Industry Track (page opened). RL reward plus abstention samples for SQL **autocomplete**; live acceptance rises from 5% to 29%. Overlap: SQL plus RL plus abstain, but completion, not question-to-SQL. [aclanthology 2026.emnlp-industry.16](https://aclanthology.org/2026.emnlp-industry.16/)
- **Ask, Condition or Abstain: RL for Missing-Premise Reasoning (ACA-RL)**, EMNLP 2026 main (page opened). RL with a structured reward over 5 behaviors; builds missing-premise training data by removing facts from well-posed problems; Qwen3 and Llama. Math and logic, not SQL. [aclanthology 2026.emnlp-main.1440](https://aclanthology.org/2026.emnlp-main.1440/)
- **To Answer or to Abstain: Abstention-Aware RL for search agents (AWA-RL)**, EMNLP 2026 main. Shapes the abstention reward per question. Search agents, not SQL. Search snippet only: UNVERIFIED. [aclanthology 2026.emnlp-main.161](https://aclanthology.org/2026.emnlp-main.161/)
- **TRUST-SQL: Tool-Integrated Multi-Turn RL for Text-to-SQL over Unknown Schemas**, EMNLP 2026 main (page opened). Phase-Aware GRPO at 4B, 8B and 14B. No abstention on the page. [aclanthology 2026.emnlp-main.2560](https://aclanthology.org/2026.emnlp-main.2560/)
- **Same SQL, Different Decision**, ORACLE workshop at EMNLP 2026 (page opened). Execute-or-defer verifier thresholds flip on 14 to 27% of identical queries across 7 languages. No training. [aclanthology 2026.oracle-main.6](https://aclanthology.org/2026.oracle-main.6/)
- **LatentRefusal**, Findings of ACL 2026: a refusal gate from hidden activations for unanswerable text-to-SQL. Already in `papers.md`. [aclanthology 2026.findings-acl.1007](https://aclanthology.org/2026.findings-acl.1007/)
- **Abstain-R1**, Findings of ACL 2026: RL-trained 3B model for abstention and clarification in general QA. Search snippet only: UNVERIFIED. [aclanthology 2026.findings-acl.985](https://aclanthology.org/2026.findings-acl.985/)
- Titles only, UNVERIFIED: "Teaching LLMs to Abstain via Fine-Grained Semantic Confidence Reward" ([2026.emnlp-main.243](https://aclanthology.org/2026.emnlp-main.243/)); "RepairGate: RL-Trained Skill Repair and Abstention for Lifelong Agent Libraries" ([2026.findings-emnlp.648](https://aclanthology.org/2026.findings-emnlp.648/)); "SCOPE-SQL" RL for SQL repair agents ([2026.findings-emnlp.951](https://aclanthology.org/2026.findings-emnlp.951/)); Progress-SQL ([2026.findings-emnlp.834](https://aclanthology.org/2026.findings-emnlp.834/)).
- **AACL 2026:** 781 titles; no text-to-SQL abstention paper. The nearest are "Policy-Conditioned Constrained Decoding for Column-Level Access Control in Text-to-SQL" ([2026.aacl-long.239](https://aclanthology.org/2026.aacl-long.239/), title only) and "The Missing 'I Don't Know'" ([2026.aacl-short.34](https://aclanthology.org/2026.aacl-short.34/), title only, general).

## ACL Rolling Review submissions visible on OpenReview

- **When Does Ambiguity Matter? A Survey of Ambiguity and Unanswerability in Reliable Text-to-SQL** (ARR October 2026). A survey, so it will map this space and may cite me if I post soon. [forum f8mlT1HmXk](https://openreview.net/forum?id=f8mlT1HmXk) (API abstract, partial).
- PremiseSQL (ARR May 2026) and LatentRefusal (ARR January 2026) also appear here; both known.

## Verdict

No under-review or newly accepted paper does my plan. The full combination is still open: GRPO on a 0.8B to 4B open model, a decline action rewarded under a +1 / −c reliability score, correctness checked by running SQL on several database copies, template-built unanswerable, ambiguous and out-of-scope questions, a failure-driven retraining loop, a comparison against GPT and Claude, and a Learn-then-Test certificate.

What is taken, piece by piece:

- The Learn-then-Test certificate for text-to-SQL: Know When to Abstain (ICLR 2027 submission).
- A large synthetic decline benchmark in SQL: FINCH 2.0 (ICLR 2027 submission), from the same group. That group is the most likely to publish an RL training paper next.
- A failure-driven loop that generates new decline cases: HERA (ICLR 2027 submission), for agent harnesses rather than weights.
- GRPO rewarding silence in a 4B SQL model: the Gate-First autocomplete paper (ICLR 2027 submission) and PACE-SQL (EMNLP 2026 Industry), both for autocomplete.
- The critique of a fixed wrong-answer penalty: RLEC (ICLR 2027 submission).

What I should do about it:

- Cite HERA and say what differs: I train weights, on SQL, with an executable reward.
- Cite RLEC and either add a target-conditioned variant or argue why a c sweep is enough.
- Report decline behavior across several seeds, because "Failure Disclosure Is Unstable Under RL" shows single runs can mislead.
- Watch the Singh, Sarmah and Pasquali group. They now have the certificate and the benchmark; a trained model is their obvious third paper.

## Gaps

- ICLR 2027 reviews and scores: I did not read them. Decisions are due in late January 2027.
- ACL Rolling Review submissions are mostly private; only those the authors made public appear.
- Google Scholar blocked automated access; Paper Copilot had no searchable ICLR 2027 listing I could reach.
- I read the full abstract for the ICLR entries above, but not the PDFs. HERA's and RLEC's exact rewards and model sizes are unchecked.
