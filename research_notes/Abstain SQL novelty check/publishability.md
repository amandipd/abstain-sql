# Publishability of a small-budget abstaining text-to-SQL paper in 2027

Scope: where a single-author, about $30-100 GPU paper can go in 2027. The paper trains Qwen3.5-2B with GRPO (Group Relative Policy Optimization, an RL method that scores several sampled answers against each other) to abstain, then certifies its error rate with Learn-then-Test (LTT, a calibration method that picks a confidence threshold and guarantees, with high probability, that the error rate among answered queries stays below a set budget). It then measures how that guarantee breaks under schema-family shift. Notes current as of 2026-12-11. I checked dates against official pages where they exist. Anything not confirmed on an official page is marked UNVERIFIED.

## 1. Realistic venues with 2027 deadlines

### Takeaway
The two confirmed near-term main-conference deadlines are ARR January 2027 for ACL 2027 (4 Jan 2027) and ICML 2027 (abstract 14 Jan, paper 22 Jan 2027). Both are too close for a paper whose experiments are unfinished. The realistic targets are COLM 2027 (late March, UNVERIFIED), EMNLP 2027 via the ARR May cycle (late May, UNVERIFIED), NeurIPS 2027 (early-to-mid May, UNVERIFIED), and TMLR (rolling, no deadline). Workshop calls for 2027 are mostly not out yet.

### Cited Findings

**ACL 2027 (via ACL Rolling Review, January 2027 cycle). Dates VERIFIED on the official site.**
- ACL 2027 is in Kyoto, Japan, 17-22 Aug 2027. The ARR submission deadline is 4 Jan 2027, author response runs 14-18 Feb, reviews and meta-reviews arrive 9 Mar, commitment is due 15 Mar, and notification comes 7 May 2027. All times are AoE (anywhere on Earth, UTC-12). — [ACL 2027 Main Conference call](https://2027.aclweb.org/calls/main/); [ACL 2027 home](https://2027.aclweb.org/)
- Papers reviewed in the January 2027 ARR cycle or an earlier one can be committed to ACL 2027. ARR reviews; ACL makes the final decision. — [ACL 2027 call](https://2027.aclweb.org/calls/main/)
- From October 2026, every author needs an OpenReview account with ORCID. ARR caps each author at 20 submissions per cycle, and at 5 as first author. — [ARR dates page (GitHub)](https://github.com/acl-org/aclrollingreview/blob/main/dates.md), as summarised by [reviewpaper.ai ARR guide](https://reviewpaper.ai/guides/acl-rolling-review-cycles). The cap figures come from a secondary source: UNVERIFIED.
- The joint ACL 2027 workshop call gives a direct-submission deadline of 25 Apr 2027 for workshop papers, an ARR-commitment deadline in April 2027, and notification on 22 May 2027. — [Joint Call for Workshop Proposals 2027](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027). Individual workshop dates may differ: UNVERIFIED per workshop.
- ACL 2025 accepted 1,699 Main papers (20.3%) and 1,392 Findings papers (16.7%) out of 8,360 ARR submissions, so about 37% overall. Findings is ACL's second-tier track: papers are published in the Anthology but not presented in the main programme. — [ACL 2025 proceedings front matter](https://aclanthology.org/2025.acl-long.0.pdf)

**EMNLP 2027. UNVERIFIED.**
- The official ACL workshop call says EMNLP 2027 is hybrid, tentatively in early November 2027, in Mexico or Central America. — [Joint Call for Workshop Proposals 2027](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027)
- No official ARR cycle is assigned to EMNLP 2027 yet. Trackers expect an ARR May 2027 cycle, with submission around 24-28 May 2027 and commitment around early August. The 2026 cycle closed on 25 May. All of this is UNVERIFIED. — [mlciv tracker](https://mlciv.com/ai-deadlines/conference/?id=emnlp27); [ambress92 tracker](https://ambress92.github.io/ml-deadlines/emnlp/); [trybibby](https://trybibby.com/conference-deadlines/emnlp-2027)
- One tracker says the venue is Riviera Maya, Mexico, announced at EMNLP 2026. Single source: UNVERIFIED. — [deadlines.pieter.ai](https://deadlines.pieter.ai/emnlp-2027)

**Other ARR-fed 2027 venues (cycles already closed).**
- EACL 2027 used the 3 Aug 2026 cycle. NAACL 2027 and COLING 2027 used the 12 Oct 2026 cycle, with NAACL commitment due 23 Dec 2026. That commitment window is still open only for papers already reviewed in ARR. — [ARR dates (GitHub)](https://github.com/acl-org/aclrollingreview/blob/main/dates.md)

**ICML 2027. VERIFIED on the official call.**
- The submission site opens 8 Jan 2027. Abstracts are due 14 Jan and full papers 22 Jan 2027 (AoE), through OpenReview. First-stage rejections go out by 23 Feb 2027. The limit is 8 pages, with unlimited appendix. — [ICML 2027 Call for Papers](https://icml.cc/Conferences/2027/CallForPapers)
- The conference is in Rio de Janeiro, 31 Jul-6 Aug 2027. Review now has two stages with early rejection, plus reciprocal reviewing: an author may be required to review up to six submissions. — [ICML blog, New Peer Review Policies for ICML 2027 (24 Nov 2026)](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)

**NeurIPS 2027. UNVERIFIED.**
- No call has been posted. Trackers project an abstract deadline in early-to-mid May 2027 and a paper deadline between about 5 May and 21 May 2027, with the conference somewhere in Europe. — [reviewpaper.ai](https://reviewpaper.ai/deadlines/neurips-2027); [opencurious](https://www.opencurious.com/ai-conference-deadlines/neurips-2027); [researchtheta](https://researchtheta.com/conferences/neurips-2027/)

**COLM 2027 (Conference on Language Modeling). UNVERIFIED.**
- No call has been posted. Past paper deadlines were 29 Mar 2024, 27 Mar 2025 and 31 Mar 2026. Trackers project an abstract deadline around 25-26 Mar 2027 and a paper deadline around 30-31 Mar 2027, with the conference in early October 2027. — [mlciv tracker](https://mlciv.com/ai-deadlines/conference/?id=colm27); [reviewpaper.ai](https://reviewpaper.ai/deadlines/colm-2027); [conferencedeadlines](https://www.conferencedeadlines.com/conference/colm)
- Acceptance: COLM 2025 accepted 418 of 1,305 papers (32.0%), per the program chairs' slides as relayed in a tracker PR. A COLM 2026 program-chair blog post gives a preliminary overall accept rate of 29%. — [ccf-deadlines PR #2503](https://github.com/ccfddl/ccf-deadlines/pull/2503); [Greg Durrett, COLM 2026 blog](https://gregdurrett.github.io/colm2026-blog/ai-papers.html)

**TMLR (Transactions on Machine Learning Research). Rolling submission, no deadline.**
- TMLR has two acceptance criteria: the claims are supported by accurate and convincing evidence, and some of its audience would be interested. Novelty is explicitly *not* required, and papers are not to be rejected for lacking state-of-the-art results. — [TMLR Acceptance Criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- Acceptance rates from TMLR annual reports, as relayed: 2023 about 50% of all submissions (66% ignoring desk rejections and withdrawals). 2025: 46.3% of all submissions, 70.6% of reviewed ones. Median time to decision is about 91 days. — [Gautam Kamath, 2023 report thread](https://x.com/thegautamkamath/status/1780695733928358007?lang=en); 2025 figures via [CASRAI summary](https://casrai.org/guides/tmlr-acceptance-rate) (secondary source: UNVERIFIED against the primary report)
- TMLR papers can be presented at ICLR, NeurIPS and ICML through a journal-to-conference track. UNVERIFIED in this pass: I did not fetch the page.

**VLDB 2027 / PVLDB Volume 20. VERIFIED official.**
- Research-track papers are due on the 1st of each month until 1 Mar 2027, with a mandatory abstract by the 25th of the previous month. Deadlines are 5 p.m. PT. Notification comes on the 15th of the next month. VLDB 2027 is in Athens, 23-27 Aug 2027. — [VLDB 2027 call for research track](https://vldb.org/2027/call-for-research-track.html); [VLDB 2027 important dates](https://www.vldb.org/2027/important-dates.html)
- Rejected research-track papers cannot be resubmitted for 12 months. Each author may submit at most 2 papers per month. — [PVLDB Vol. 20 submission guidelines](https://www.vldb.org/2027/submission-guidelines.html)
- SIGMOD 2027 deadlines: not checked. UNVERIFIED.

**Workshops.**
- Table Representation Learning (TRL) workshop: I found no 2026 or 2027 edition page. Past editions ran at NeurIPS 2023, NeurIPS 2024 (deadline 20 Sep 2024) and ACL 2025 (deadline 21 Apr 2025, extended). Text-to-SQL is explicitly in scope. TRL ACL 2025 was non-archival-friendly: it rejected papers already published at NLP venues as-is, but welcomed papers published at data-management or ML venues. — [TRL @ ACL 2025](https://table-representation-learning.github.io/ACL2025/); [TRL @ NeurIPS 2024](https://table-representation-learning.github.io/NeurIPS2024/)
- Other tabular-data workshops: VLDB 2026 had a Workshop on Tabular Data Analysis (TaDA), and a 2026 survey cites an AI for Tabular Data workshop at EurIPS. — [TaDA 2026 mention via search](https://tabular-data-analysis.github.io/tada2026); [arXiv 2609.07629](https://arxiv.org/pdf/2609.07629)
- ICML 2027 and NeurIPS 2027 workshop lists (uncertainty in LLMs, reliable ML, distribution shift, conformal prediction) are not published yet. Typical timing: ICML workshop papers are due around late May, NeurIPS workshop papers around late August to September. UNVERIFIED for 2027.

### Inferences
- Realistic sequence: a TRL-style or ICML-workshop paper by about May 2027 if one exists, then a main-track try at COLM 2027 (late March) or EMNLP 2027 (ARR May). TMLR is the fallback, or a parallel path for the full version.
- ACL 2027 (4 Jan) and ICML 2027 (22 Jan) are only 3-6 weeks away. They are realistic only if the main results already exist.
- Findings at EMNLP or ACL is the realistic main-conference outcome for a narrow, single-domain, small-model paper. ARR routes a paper to Findings when it is sound but low on "excitement" (reviewers' personal enthusiasm score).
- VLDB fits poorly. Its research track expects systems or database contributions, and a 12-month lockout follows rejection.
- TMLR's criteria match this paper best. It is a careful empirical study with modest scale and no novelty requirement, and certification is judged on correctness rather than impact.

### Gaps
- Official 2027 dates for EMNLP, NeurIPS and COLM are not posted, nor is ARR's May 2027 cycle.
- No 2026 or 2027 TRL workshop page was found. Workshop calls for ICML and NeurIPS 2027 on trustworthy LLMs, uncertainty or distribution shift are not out.
- EMNLP 2025 and 2026 acceptance rates and SIGMOD 2027 dates were not checked.

## 2. What reviewers expect (baselines, seeds, statistics, sizes, open code and data)

### Takeaway
ARR and NeurIPS guidelines both ask for statistical significance on main results, enough detail to reproduce, and a stated reason for the chosen models and benchmarks. Both explicitly bar rejection for "not SOTA" (state of the art), "too simple" or "narrow topic". The live risks are baselines that were not tuned fairly, best-of-unknown-runs reporting, and a closely related Nov 2026 preprint on LTT for text-to-SQL.

### Cited Findings
- ARR reviewer guidelines call these invalid as standalone rejection reasons: not SOTA ("SOTA results are neither necessary nor sufficient for a scientific contribution"), too simple, narrow topic, missing extra experiments the claim doesn't depend on, and acknowledged limitations ("Limitations != weaknesses"). — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- "Not novel" counts only if the reviewer gives a reference. Reproductions and analyses "deserve a fair hearing." — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- ARR lists as valid problems: presenting the "best" results out of an unknown number of trials, and baselines that are not tuned well enough for a fair comparison. ARR also says main results "should be accompanied by appropriate information about their statistical significance", and effect sizes are "very welcome". — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- ARR flags model or benchmark choices made without a reason: reviewers ask "why this sample was selected". — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- A short paper (ARR, 4 pages) may be "a proof of concept, an interesting finding … a negative result". Asking it for extra experiments is valid only if the argument depends on them. — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- The NeurIPS checklist asks for error bars, confidence intervals or significance tests on the main claims. It also asks what variability they capture (for example initialization, data split or sampling) and whether they are standard deviations or standard errors. It prefers two-sigma bars when normality isn't checked. It asks for compute per run and in total, including failed or preliminary runs. It asks for code and data with exact commands, anonymized at submission. Answering "No" with a justification is not grounds for rejection; omitting the checklist means desk rejection. — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- Comparable text-to-SQL RL work: Reasoning-SQL trains with GRPO and partial rewards. It reports that GRPO lowers sample diversity, so the SFT (supervised fine-tuning) model has a slightly higher pass@k, the chance that at least one of k samples is right. — [Reasoning-SQL arXiv 2503.23157](https://arxiv.org/html/2503.23157v1)
- Later work criticizes GRPO-for-SQL papers because the results are "highly sensitive to the design of reward functions" and can be gamed by reward hacking, where the model finds a shortcut that scores well without doing the task. — [ConstrainedSQL (OpenReview PDF)](https://openreview.net/pdf/860acb995e11c70c3c9a705d91fe5e9df4ebc15c.pdf)
- Reasoning-SQL-7B (on Qwen2.5-Coder-7B) scores 64.0 execution accuracy on BIRD dev, per a later comparison table. — [Anonymous OpenReview submission](https://openreview.net/pdf/430ddf24109db344ef6ec35d9844f839806d5e29.pdf)
- Directly competing preprint: "Know When to Abstain: Conformal Confidence Estimation for Text-to-SQL" (Singh, Sarmah, Pasquali; arXiv 2611.31190, 23 Nov 2026). It uses LTT to certify the error rate on accepted queries for text-to-SQL. Confidence comes from a critic LLM plus feature fusion with a Random Forest, with no RL training, on GPT-OSS-120B. It reports that the guarantee did *not* transfer from Spider to BIRD, a dataset shift, while AUROC (how well the score ranks right above wrong answers) fell from 0.79 to 0.72. At a 15% risk budget it accepted 52.4% of queries, with 9.1% observed error. — [arXiv 2611.31190](https://arxiv.org/abs/2611.31190)
- Other related certified-abstention work: conformal abstention for hallucinations (Abbasi-Yadkori et al. 2024, which bounds *marginal* risk). "When Can Risk Control Certify LLM Outputs?" (arXiv 2606.29054) argues that selective LTT bounds *conditional* risk, meaning the error among answered queries, and studies when certification is feasible under an abstention budget. — [arXiv 2606.29054](https://arxiv.org/pdf/2606.29054); [arXiv 2405.01563](https://arxiv.org/abs/2405.01563)
- "Strong yet Controllable LLM Abstention without Learning to Abstain" (arXiv 2610.16318) argues against training models to abstain. A reviewer could cite it to ask why RL training for abstention is needed at all. — [arXiv 2610.16318](https://arxiv.org/pdf/2610.16318) (title only; contents not read)

### Inferences
- Minimum expected baselines: (a) the base model plus LTT on a post-hoc confidence score, for example token log-probability or self-consistency (agreement among several sampled answers); (b) SFT-only abstention; (c) GRPO without the abstention reward; (d) the Singh et al. 2611.31190 style of critic or feature confidence, or an argued reason it doesn't apply. Without (a), a reviewer will ask whether GRPO adds anything over threshold-plus-LTT.
- Seeds: at least 3 GRPO training seeds, with error bars over seeds and over calibration/test resplits. Report the LTT δ (the allowed chance the guarantee fails) and the risk budget α explicitly. Coverage of the guarantee across many random resplits is the natural evidence; Singh et al. use 10.
- A significance test belongs on the main comparison, for example a paired bootstrap, which resamples the test questions many times to see how often one method beats the other. The shift result should be stated as an effect size: how far realized error exceeds α.
- Open code, generator and checkpoints are a strong plus in both checklists. They matter most because the paper releases a synthetic data generator.
- The shift study is the natural novelty against Singh et al. They report a single Spider-to-BIRD failure; this paper would measure *how* the guarantee breaks across controlled schema families. That framing should lead.

### Gaps
- I did not retrieve actual OpenReview review text for a GRPO text-to-SQL paper or a conformal-LLM paper within the time budget. Reviewer expectations above come from guidelines and later-paper criticisms, not quoted reviews.
- I could not confirm whether TrustSQL is commonly used as a benchmark in reviewed venues.

## 3. Does a model-size ladder (0.8B/2B/4B/9B) materially help acceptance?

### Takeaway
No official guideline requires several model sizes. ARR asks only that model choice be motivated, and bars "should have done X" critiques unless the claim depends on X. A ladder helps when the paper claims generality. In practice, a second family or size is a common reviewer request for RL-fine-tuning papers. I found no direct quoted evidence that it changes outcomes.

### Cited Findings
- ARR: requests for extra experiments are valid only if "the authors' choices prevent them from answering their research question". Model and benchmark samples must be motivated. — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- ARR: comparisons to closed models are reasonable "only if it directly bears on the claim." — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- ReviewRL (EMNLP 2025) included a cross-family result and wrote that the "training recipe generalizes across model families". This suggests authors anticipate the one-family critique. — [ReviewRL, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.857.pdf)
- Evidence that fine-tuning gains shrink with scale: one study found fine-tuning LLaMA-3 helped small models substantially but the 405B model only marginally. Reviewers can use this kind of result to question whether small-model findings carry over to larger models. — [medRxiv 2026.01.02.25343289](https://www.medrxiv.org/content/10.64898/2026.01.02.25343289.full.pdf)
- OpenReview reviews of an RL-fine-tuned small LLM paper (CVRP, 2025) criticized unquantified training cost and single-distribution evaluation, not model size. — [Scribd copy of OpenReview page](https://www.scribd.com/document/992115867/Refining-Hybrid-Genetic-Search-for-CVRP-via-Reinforcement-Learning-Finetuned-LLM-OpenReview)

### Inferences
- A ladder strengthens claims like "the guarantee breaks under shift regardless of scale" or "the RL abstention gain shrinks or grows with size". That is a finding in itself, not padding. It is worth more than extra seeds only if the size trend is part of the story.
- A cheaper middle path: run the full method on 2B with seeds, plus a single-seed 0.8B and 4B for the headline numbers. Run LTT and the shift study, which need no training, on all sizes. This answers "does it generalize?" within budget.
- For TMLR and workshops, a single well-motivated size with honest limitations is sufficient. For COLM, EMNLP or NeurIPS main tracks, expect at least one reviewer to ask for another size or family.

### Gaps
- I found no systematic data linking the number of model sizes to acceptance rates, and no quoted review text demanding scale ladders for text-to-SQL or abstention papers.

## 4. Novelty bar for combining known pieces (RL abstention + LTT certification + shift study)

### Takeaway
ARR and TMLR both reject "not novel" without a cited prior work, and TMLR drops novelty as a criterion entirely. But a Nov 2026 preprint already does LTT-certified abstention for text-to-SQL and notes the guarantee fails under Spider-to-BIRD shift. The bar is therefore no longer "first to combine". It is a controlled, explanatory finding about *when and why* the certification breaks, plus whether RL-trained abstention changes that.

### Cited Findings
- ARR: a "not novel" judgment needs a reference. Analyses and reproductions deserve a fair hearing. "Too simple" and "narrow subfield" are invalid reasons. — [ARR Reviewer Guidelines](https://aclrollingreview.org/reviewerguidelines)
- TMLR: novelty is not a required criterion. A reproducibility-style study that systematically tests robustness or generalizability and draws actionable lessons meets the interest bar; a class-report rerun without generalizable insight may not. — [TMLR Acceptance Criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- Prior work that occupies parts of the combination:
  - LTT for text-to-SQL with a shift observation: Singh et al., arXiv 2611.31190. — [arXiv 2611.31190](https://arxiv.org/abs/2611.31190)
  - Conformal abstention for LLM hallucination: Abbasi-Yadkori et al., 2024. — [arXiv 2405.01563](https://arxiv.org/abs/2405.01563)
  - When risk control can certify LLM outputs under abstention budgets: arXiv 2606.29054. — [arXiv 2606.29054](https://arxiv.org/pdf/2606.29054)
  - GRPO for text-to-SQL: Reasoning-SQL, SQL-R1. — [arXiv 2503.23157](https://arxiv.org/abs/2503.23157); [arXiv 2504.08600](https://arxiv.org/pdf/2504.08600)
  - A scoping review groups conformal-LLM methods into six families, including conformal selective prediction and conformal abstention. The space is crowded. — [Phil. Trans. R. Soc. A 2026, doi:10.1098/rsta.2026.0061](https://doi.org/10.1098/rsta.2026.0061)

### Inferences
- Pieces that look defensible as contributions, given the prior work above:
  1. A controlled schema-family shift protocol, enabled by the released synthetic generator, which quantifies how far realized error exceeds the certified α as shift grows. Singh et al. show only one uncontrolled shift.
  2. Whether RL-trained abstention makes the confidence score more or less robust to shift than post-hoc scores.
  3. A small-model, low-budget recipe ($30-100) as a practical result.
- The paper must cite and position against 2611.31190 and 2610.16318. Missing them is the most likely concrete "not novel" reference a reviewer would give.
- Framed as "an empirical study of when certified abstention fails under schema shift", the paper fits TMLR and Findings well, and COLM plausibly. Framed as "a new method combining RL and conformal", it invites a "known pieces" critique at NeurIPS or ICML.
- A mitigation result would raise the paper above "analysis only": for example, recalibrating with a few target-family examples, or weighted conformal methods that reweight calibration data toward the new distribution. Even a negative mitigation result helps.

### Gaps
- I could not retrieve OpenReview reviews that explicitly judge a "combination of known pieces" paper in this area, so the bar above is inferred from guidelines plus the prior-work landscape.
- I did not read the full text of 2610.16318 or 2606.29054, so their exact overlap is unconfirmed.
