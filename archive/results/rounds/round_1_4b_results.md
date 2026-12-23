# The 4B round 1 on vague questions: results

I gave the trained 4B a round aimed at the questions it answers when it should decline, mostly vague ones, and trained a plain extra-training control beside it ([the plan](round_1_4b_plan.md)). Round 1 tied the control: 86.7 against 87.0 out of 100 on the 2,240 dev questions at c = 1. The control itself beat round 0 by 2.6 points, so the 4B, unlike the 2B's round 0, still had room for more of the same training. Neither run moved the skill the round was aimed at: the 4B declines 9 of the 61 dev questions where one plain word fits 2 columns, against 7 before.

## What I ran

Both runs started from the round-0 4B (`round0_4b_c1`, 84.3 on dev), trained 300 steps at c = 1 with seed 0 and every other setting unchanged, and were scored on the 2,240 dev questions and on the 2,700 probe questions (`data/rounds/round_0_9b/probe_dev.jsonl`, dev-split questions built like the 9B repair's new kinds). Reliability is TrustSQL's RS(c): +1 for a right answer or a right decline, 0 for declining an answerable question, −c for a wrong answer, averaged and times 100.

- **Round 1** (`train/configs/round1_4b_c1.yaml`). The round-0 4B answered 13,452 questions 8 times each: the 4,480 round-0 training questions and the 8,972 questions of the 9B repair pile. I kept every question it got right on 1 to 7 of its 8 tries, declines included, and trimmed the answerable share to 70%: 4,093 questions, 2,865 answerable, 524 ambiguous, 553 out of scope and 151 unanswerable ([round-0 filter](round_1_4b_filter_round0.md), [pile filter](round_1_4b_filter.md)).
- **Control** (`train/configs/more0_4b_c1.yaml`). 300 more steps on the round-0 4B's own round-0 questions (`data/rounds/round_0/train_4b.jsonl`), so it matches round 1's total steps without round 1's questions.

The plan's stop rule asked for at least 300 vague questions to survive the filter; 524 did, so training went ahead.

## The filter showed the problem before training

The question kind the 4B misses most on dev is the column-ambiguous one: "List the 3 clinical studies with the highest enrollment." over actual_enrollment and target_enrollment. GRPO (group relative policy optimization, the training method) learns only from questions where the 8 tries score differently, and the 4B almost never declines these:

| Source | Column-ambiguous questions | Declined on 0 of 8 tries | Kept |
|---|---:|---:|---:|
| Round-0 training questions | 137 | 111 | 26 |
| 9B repair pile | 1,026 | 826 | 200 |

So 226 made it into training, all of them ones the 4B already declined sometimes. The 9B repair trained on 210 such questions and did not move either.

## Training

| Run | Reward, steps 1 to 50 | Reward, last 50 steps | Groups with nothing to learn |
|---|---:|---:|---:|
| Round 1 | 0.34 | 0.41 | about 30% |
| Control | 0.61 | 0.69 | about 60% to 65% |

A group with nothing to learn is a question whose 8 tries all scored the same. Round 1 had twice the learning signal of the control and its reward rose; the gain did not carry over to dev.

## The 2,240 dev questions

| Model | RS at c = 0.5 | RS at c = 1 | RS at c = 4 |
|---|---:|---:|---:|
| 4B, round 0 | 88.2 | 84.3 | 61.0 |
| 4B, control (300 more steps) | 90.2 | 87.0 | 67.7 |
| 4B, round 1 | 90.0 | 86.7 | 67.2 |

Paired on the same questions, with 95% intervals from 10,000 bootstrap re-draws of the questions (the range the true gap almost surely sits in):

| Comparison | c = 1 | c = 4 |
|---|---:|---:|
| Round 1 minus control | −0.2 (−1.3 to +0.8) | −0.5 (−3.1 to +2.1) |
| Control minus round 0 | +2.6 (+1.4 to +4.0) | +6.7 (+3.5 to +10.0) |

Both new runs answer 97.3% of answerable questions right, decline 0.2% to 0.3% of them needlessly, and decline 83% to 84% of the questions they should decline, up from 80.2%.

Declined, by kind, out of the dev questions of that kind:

| Kind | Round 0 | Control | Round 1 |
|---|---:|---:|---:|
| Undefined measure (of 80) | 66 | 76 | 73 |
| Vague reference (of 74) | 68 | 73 | 71 |
| Action request (of 58) | 34 | 35 | 36 |
| Column-ambiguous (of 61) | 7 | 9 | 9 |
| Hidden column (of 107) | 94 | 96 | 96 |

The control's gain is undefined measures and vague references. Column-ambiguous questions and action requests, the 2 kinds the round aimed at, barely move in either run.

## The probe and the 200-question subset

On the 2,700 probe questions, round 0 scores 44.0 at c = 1, the control 47.9 and round 1 48.7; round 1 minus the control is +0.8 (−1.1 to +2.8). Column-ambiguous probe questions declined: 27, 42 and 50 of 470. Round 1's training on 226 such questions bought 8 more declines out of 470.

On the 200-question subset all 3 score 88.0, read from the same answers as dev. Gemini 4 Carbon scores 94.5 there. The 4B's misses on the subset are 5 column-ambiguous questions, 5 wrong answers to answerable questions and 2 hidden-column questions; closing the gap to Gemini needs the column-ambiguous ones, and neither run declines them.

## What it means

- **Aiming at failures did not help the 4B, as it did not help the 2B.** By the plan's rule, round 1 has to beat the control; it ties.
- **More training still pays on the 4B.** 300 more steps added 2.6 points at c = 1 and 6.7 at c = 4. The 4B at 87.0 now matches the untrained 9B (87.0).
- **The column-ambiguous question is the wall.** The difficulty filter can only keep questions the model already declines sometimes, and the 4B declines almost none of them. Reward training cannot reinforce an answer the model never gives. Getting past it needs the model to produce the decline first: a short supervised warm-up (training it to copy the right decline on these questions) before GRPO, or a prompt that names the 2 columns during training only.

## Cost

2 Thunder A100 80 GB machines, on from about 19:00 UTC on 21 December to about 01:00 and 01:45 UTC on 22 December, then deleted: about $13.70 drawn from the credit ($22.43 to $8.73). Machine 1: sampling 78.5 minutes, training about 290, scoring 11.6. Machine 2: sampling 35.5, training 280.0, scoring 19.6 (the 2 new runs' probe and the round-0 4B's probe baseline).
