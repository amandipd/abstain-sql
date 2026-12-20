# The 9B's repaired round 0: harder questions did not move it

The 9B's first round 0 scored 86.7 on dev against 87.0 untrained. The likely cause was the training data: about 3 in 4 question groups had no reward variance, because the 9B answered almost every question right on all 8 tries, and GRPO (group relative policy optimization, the training method) learns nothing from a group whose answers all score the same. Plan step 7A.3 tested that cause. I trained the 9B again on questions it gets right only some of the time.

The repair fixed the training signal but not the score. Dev moved from 87.0 to 87.2, inside the noise; the probe of the new question kinds moved 1.6 points, at the edge of the noise. The 9B still almost never declines a question whose plain word fits 2 columns.

## What I trained on

I sampled the 9B 8 times on 8,972 candidates (`results/rounds/round_0_9b_pile.md`) and kept those it got right on 1 to 7 of 8 tries, declines included (`results/rounds/round_0_9b_filter.md`): 3,942 kept. With 1,117 round-0 questions already in that band, and the answerable share trimmed to 70%, the training set holds 3,643 questions: 2,550 answerable, 571 out of scope, 401 ambiguous and 121 unanswerable (`data/rounds/round_0_9b/train.jsonl`). Everything else matches the first run: 300 steps at c = 1, seed 0, a 512-token cap (tokens are the word pieces the model writes).

The filter could not keep the 9B's worst case. Of 1,026 column-ambiguity candidates, the 9B declined 850 on none of its 8 tries; with no right answer in the group there is nothing to reinforce, so the filter drops them, and only 171 survived.

## Training

| Steps | Mean reward | Groups with no signal | Answers cut off at 512 tokens |
|---|---:|---:|---:|
| 1 to 20 | 0.34 | 31% | 17% |
| 141 to 160 | 0.45 | 38% | 15% |
| 281 to 300 | 0.42 | 31% | 17% |
| First run, 281 to 300 | 0.85 | 78% | 2% |

The plan's fairness bar was fewer than 55% of groups with no signal; the repair sat at about 31% to 38% throughout, against about 75% for the first run. The reward rose from 0.34 to about 0.43 and then flattened. About 1 answer in 6 hit the length cap for the whole run and scored as wrong; the model did not learn to shorten them.

## Scores on the 2,240 dev questions

| Model | RS(1), out of 100 | RS(4) | Answerable right | To-decline declined |
|---|---:|---:|---:|---:|
| 9B untrained | 87.0 | 67.6 | 98.3% | 81.4% |
| 9B round 0 (first run) | 86.7 | 66.9 | 98.1% | 81.4% |
| 9B round 0, repaired | 87.2 | 68.2 | 97.9% | 82.8% |

RS(c) is the reliability score: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for a wrong answer. Paired on the same questions, the repair beats the untrained 9B by 0.2 points (95% interval −0.8 to +1.2) and the first run by 0.5 (−0.4 to +1.4). Neither gap is distinguishable from 0. By kind, the repair declines 154 of 215 ambiguous questions against 149 untrained, 183 of 210 out-of-scope against 177, and 193 of 215 unanswerable against 195. On the 200-question subset it scores 85.0, against 88.0 for the first run; that subset moves 8 points between seeds of the 2B, so the drop is within its noise.

## Scores on the 2,700 probe questions

The probe (`data/rounds/round_0_9b/probe_dev.jsonl`) holds dev-split questions built like the new training kinds: hard answerable families, column-ambiguity pairs and action pairs, on the 80 dev designs.

| Model | RS(1) | RS(4) | Answerable right | Ambiguous declined | Out of scope declined |
|---|---:|---:|---:|---:|---:|
| 9B untrained | 50.7 | −23.3 | 92.4% | 23 of 470 | 172 of 240 |
| 9B round 0, repaired | 52.3 | −19.3 | 92.8% | 29 of 470 | 180 of 240 |

The repair gains 1.6 points (95% interval 0.0 to +3.3). The ambiguous column pairs barely move: 6 more declined out of 470.

## What it means

The first run's failure was not only a data problem. Giving the 9B questions with a learning signal raised its training reward and still left dev unchanged, and the one behaviour that would most raise its score, declining column-ambiguous questions, is the one the filter cannot teach: the 9B never declines most of them, so GRPO never sees a declined answer to reward. Plan step 7A.12 (9B seeds 2 and 3) ran only if this step moved the 9B, so I skip it.

Two levers remain untested and are cheap to name: a higher learning rate for the 9B (all sizes use 1e-6), and keeping some never-declined ambiguous questions with a hint or a worked example so the 9B produces at least 1 decline per group. Neither is in the plan; both would need a new go-ahead.

## Spend

Machine G, about $9.00 (`results/spend.md`): sampling about $1.53, training about $6.88, scoring about $0.33.
