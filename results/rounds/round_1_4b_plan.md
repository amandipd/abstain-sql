# Plan: a round 1 for the 4B, aimed at vague questions

Written 21 December 2026, before any of it runs. Nothing here starts without a go-ahead and the machines.

## Why

On the 200-question subset the trained 4B (`round0_4b_c1`) scores 88 at c = 1 and misses 12 questions. 6 of the 12 are vague questions it answered when it should have declined. Declining those 6 would give 94, level with Gemini 4 Carbon's 94.5. On the full 2,240 dev questions it misses 74 of the 215 vague questions, 34 of the 210 out-of-scope ones and 19 of the 215 unanswerable ones; only 50 of its 177 misses are on answerable questions. The weak spot is declining, and mostly declining vague questions.

The 9B got the same kind of training and did not move. Of its 1,026 column-ambiguity candidates (a plain word that fits 2 columns), it declined 850 on none of its 8 tries, so GRPO had no declined answer to reward. The trained 4B declines about 2 in 3 vague dev questions, so I expect more of its groups to hold at least 1 decline. Step 2 below checks that before I spend money on training.

## The steps

### 1. The questions (laptop, $0)

I reuse what already exists rather than generating more:

- `data/rounds/round_0_9b/candidates.jsonl`: 8,972 questions on the training designs, built for the 9B repair. It holds round 1's harder answerable questions, 8 new answerable families, 819 column-ambiguity pairs and 480 action pairs, each vague or out-of-scope question beside an answerable twin that states the missing piece.
- `data/rounds/round_0/train.jsonl`: the 4,480 round-0 training questions.

13,452 questions in all. None is from the dev or test split.

### 2. The difficulty filter (machine 1, about 70 minutes, about $1.30)

The trained 4B answers every question 8 times: thinking off, temperature 1, a 512-token cap, the same settings training uses. I grade every answer on copies 1 to 5 and keep a question only if the 4B is right on 1 to 7 of its 8 tries, where "right" for a question to decline means it declined. Questions it always gets right or never gets right teach GRPO nothing.

**Stop rule, set now:** if fewer than 300 column-ambiguity or other vague questions survive, I stop here and report, because the round could not teach the skill it is aimed at. That costs only the filter.

### 3. The training set (laptop, $0)

The kept questions, with the answerable share trimmed to 70% as in the 9B repair, so the model is not pushed into declining answerable questions. I expect about 3,000 to 4,000 questions.

### 4. Two training runs side by side (about 4 hours 40 minutes each, about $5.10 each)

| Run | Machine | Starts from | Trains on |
|---|---|---|---|
| Round 1 | 1, after the filter | `round0_4b_c1` | the step-3 set |
| Extra-training control | 2, right away | `round0_4b_c1` | the old round-0 4B questions (`train_4b.jsonl`) |

Both run 300 steps at c = 1, seed 0, with every other setting as in `round0_4b_c1.yaml`. I pass `--timeout-minutes 400`, since the default 60 minutes stopped every run on 21 December. Checkpoints copy back to the laptop every 15 minutes.

The control is there because of the 2B: its round 1 scored the same as 300 more steps on old questions, so a gain cannot be credited to the vague questions without it.

### 5. Scoring (about 15 minutes per machine, about $0.50)

Each trained model answers the 2,240 dev questions, the 200-question subset and the 2,700 probe questions (`probe_dev.jsonl`, dev-split questions built like the new kinds). Then I delete both machines.

## How I will read the result, set now

- Round 1 beats the control only if its paired interval (the range the true gap almost surely sits in, from re-sampling the same questions) sits above 0 on the 2,240 dev questions.
- The 4B's seeds moved its dev score by at most 0.9 points, so a gap under about 1 point is noise even if the interval clears 0.
- If round 1 wins, 2 more seeds of each run follow (about $20, a separate go-ahead) before I claim it.
- No frontier claim comes from the 200-question subset. That waits for the 600-question final test.

## Cost and time

| Item | Time | Cost |
|---|---:|---:|
| Machine 1: setup, filter, round 1, scoring | about 7 hours | about $7.60 |
| Machine 2: setup, control, scoring | about 5 hours 20 minutes | about $5.80 |
| Total | | about $13.40 |

With a 30% margin that is about $17.50. The Thunder balance is $7.43, so it needs about $15 added before launch.

## What I need

1. A go-ahead.
2. About $15 of Thunder credit.
3. 2 A100 80 GB machines, and their SSH lines.
