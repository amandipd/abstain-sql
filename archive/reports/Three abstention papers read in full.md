# Three abstention papers, read in full

Read 19 December 2026, cover to cover with appendices, to check what `reports/Next experiment across model sizes.md` said about them from search snippets. Page-by-page notes are in `research_notes/Next experiment across model sizes/paper_read_1.md` (Abstention as an Action), `paper_read_2.md` (Abstain-R1) and `paper_read_3.md` (Hallucination Tax).

The short version: the report's numbers mostly hold, and its main use of "Abstention as an Action" does not. That paper cannot explain why my 2B models trained at c = 0.5 and c = 1 score alike, because its penalty-cancelling result needs the reward rescaling I turned off. Two facts matter more for the next runs: in my reward, declining an answerable question beats answering it whenever the model's accuracy on it is below c/(1+c); and none of the 3 papers repeats a training run.

## What each paper is

| Paper | Model trained | Method and reward | Repeat runs |
|---|---|---|---|
| Abstention as an Action (arXiv 2608.00301, July 2026) | Qwen2.5 1.5B and 7B Instruct, full fine-tuning | RLOO with a KL anchor (a pull toward the starting model), trivia questions, all answerable; +1 right, −4.5 wrong, 0 declined | 3 seeds at 1.5B, 1 at 7B; per-seed values, no error bars |
| Abstain-R1 (arXiv 2604.17073, April 2026) | Qwen2.5-3B-Instruct only, full fine-tuning | SFT, then 100 GRPO steps, 5 samples per question, KL 0.001; answerable: +1 right, 0 wrong, −1 declined; unanswerable: 0.3 for a decline, 1.0 if it explains what is missing | None; every ablation is 1 run |
| The Hallucination Tax of Reinforcement Finetuning (arXiv 2505.13988, May 2025) | 4 models from 1.5B to 8B | PPO (not GRPO), 1 sample per question, 200 steps, KL 0.001; +1 right, 0 otherwise | None |

## What the report claimed, and what the papers say

| Claim in the report | Verdict | Where |
|---|---|---|
| Group normalization replaces the wrong-answer penalty with 1, so different penalties behave alike | Partly true. Proved only when dividing by the group's spread and when answers are rare (about 1 per group). Mean-only methods such as Dr. GRPO, my default, keep the penalty's effect. The paper never compares trained models across penalties | 2608.00301, pp. 4, 15, 17 |
| A +1/−λ/0 reward can drift a model to decline everything while training reward rises | True, when answering everything loses points on average | 2608.00301, pp. 1–3 |
| A 7B stayed collapsed about 6,000 steps, then recovered | True; 1 seed, and the recovery was partial | 2608.00301, pp. 7, 21 |
| Abstain-R1 trains only a 3B, on about 70% answerable data | True for the RL stage; its SFT stage is about 50/50 | 2604.17073, pp. 4, 13 |
| Removing Abstain-R1's penalty for declining answerable questions causes over-refusal | True: false refusal 36.2% against 20.4%, accuracy 46.1% against 57.2% | 2604.17073, p. 8 |
| Abstain-R1's false refusal is 18.8% before training and 20.4% after | True; "before" is the prompted model | 2604.17073, p. 7 |
| Reward training cut refusal on unanswerable problems by more than 80% | Partly true: in 9 of 12 model and benchmark pairs | 2505.13988, p. 5 |
| Mixing in 10% unanswerable problems restores refusal | Partly true: for 3 of 4 models, and refusal ends far above its starting level; the math 1.5B needs 30% or more | 2505.13988, pp. 5, 7–8 |
| 50% unanswerable data hurts answerable accuracy | Partly true: in 3 of 4 models | 2505.13988, pp. 7–8 |

## What changes for abstain-sql

**Over-declining has a simple threshold, and it explains the 2B.** Under my reward, answering an answerable question earns p − c(1 − p) on average, where p is the model's chance of getting it right, and declining earns 0. Declining wins whenever p is below c/(1+c): 0.33 at c = 0.5, 0.5 at c = 1, 0.8 at c = 4. The untrained 2B is below 0.5 on many answerable questions; the 4B and 9B are above it on almost all of them. That matches the 2B declining 17% of answerable questions while the 4B and 9B decline 0.1% to 0.2%. "Abstention as an Action" shows this drift starts within 10 steps and can take thousands to undo, and my runs have no KL anchor at all.

**Abstain-R1's main lever is a penalty for declining answerable questions.** It charges −1 for that; I charge 0. Without its penalty, its 3B declined 36% of answerable questions. In my reward that penalty would also lower the threshold above. It is a one-line change and a candidate 2B ablation, not yet in the plan.

**The c = 0.5 and c = 1 result stays unexplained.** Both runs used Dr. GRPO without rescaling, where the papers say c should matter. The 2 extra seeds at c = 0.5 (plan step 7A.8) still decide whether the gap is real; the plan no longer says a paper predicts it. The c = 4 run with `scale_rewards=True` tests reward rescaling as much as it tests c = 4, so I keep `scale_rewards=False` as the default.

**The 65% to 70% answerable mix is in the safe range.** Hallucination Tax found 30% unanswerable data taught every model to decline while keeping accuracy close to its best, with a clear cost only at 50%. Abstain-R1 used 70/30. The mix is unlikely to be the 2B's problem.

**Log answerable and unanswerable behaviour separately at every checkpoint.** All 3 papers show that one reward curve hides over-declining. The list: declines on answerable questions, declines on questions to decline, wrong answers, accuracy on answered questions, output length, and the share of zero-variance groups split into all right, all declined and all wrong. Plan step 7A.1 covers most of this; the split of zero-variance groups is new.

**Resampling will not fix the 9B.** "Abstention as an Action" shows that discarding all-equal groups and drawing new ones makes the same progress per generated sample. The 9B's dead groups are mostly all-right ones, so harder questions (plan step 7A.3) remain the fix.

**Nobody repeats runs.** None of the 3 papers reports error bars on training runs, and Abstain-R1 reads meaning into single-run gaps of 2 to 7 points. The 3-seed design of plan Phase 7A stays the cheapest way to be more careful than this literature.
