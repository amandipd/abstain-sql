# Round 0 for the 4B and 9B: results

I trained Qwen3.5-4B and Qwen3.5-9B for 300 GRPO steps each at c = 1, with the same settings as the 2B's round 0 (`train/configs/round0_4b_c1.yaml`, `train/configs/round0_9b_c1.yaml`). Each model trained on the questions its own difficulty filter kept: 2,805 for the 4B ([round_0_4b.md](round_0_4b.md)); 2,005 for the 9B, plus 1,653 answerable questions it always got right, added to hold the answerable share at 65% ([round_0_9b.md](round_0_9b.md)). The runs ran side by side on 2 A100 machines at $1.09 an hour: the 4B trained for 279.6 minutes (about $5.08), the 9B for 331.4 minutes (about $6.02).

The 4B gained 20 points. The 9B did not move.

## The 2,240 dev questions

The same questions and grader as every other run, so each comparison is paired: both models answered every question. The interval is a 95% paired bootstrap over questions (10,000 re-draws).

| Model and penalty c | Untrained | Round 0 | Change (95% interval) |
|---|---:|---:|---:|
| 4B, c = 0.5 | 73.3 | 88.2 | +15.0 (+12.9 to +17.0) |
| 4B, c = 1 | 64.4 | 84.3 | +20.0 (+17.2 to +22.7) |
| 4B, c = 4 | 11.1 | 61.0 | +50.0 (+43.1 to +56.9) |
| 9B, c = 0.5 | 90.2 | 90.0 | −0.2 (−0.8 to +0.4) |
| 9B, c = 1 | 87.0 | 86.7 | −0.3 (−1.1 to +0.5) |
| 9B, c = 4 | 67.6 | 66.9 | −0.7 (−2.7 to +1.3) |

I scored the untrained 9B on the full 2,240 for this report; before, it had answered only the 200-question subset.

| Measure | 4B untrained | 4B round 0 | 9B untrained | 9B round 0 |
|---|---:|---:|---:|---:|
| Answerable questions answered right | 95.1% | 96.9% | 98.3% | 98.1% |
| Answerable questions declined | 0.1% | 0.2% | 0.1% | 0.1% |
| Questions to decline, declined | 49.7% | 80.2% | 81.4% | 81.4% |
| Replies cut off at the length cap | 0.0% | 0.5% | 0.2% | 0.2% |

The 4B's gain is almost all declining. It now declines 91% of unanswerable questions (from 74%), 66% of vague ones (from 14%) and 84% of out-of-scope ones (from 62%), and it kept its accuracy rather than trading it away: 1,550 answerable questions right against 1,522, with 3 needless declines in 1,600. That is the habit the 2B picked up in round 0 (17% of answerable questions declined), and the 4B avoided it. Its replies doubled in length, from 88 to 184 tokens on average, because it now reasons before answering.

## The 200-question subset, against the frontier

| Model | Reliability at c = 1 |
|---|---:|
| Decline everything | 30.0 |
| Qwen3.5-2B, round 1 | 55.5 |
| Qwen3.5-4B, round 0 | 88.0 |
| Qwen3.5-9B, round 0 | 88.0 |
| Gemini 4 Carbon | 94.5 |
| Claude Fable 5.2 | 99.0 |
| GPT-6.3 Astra | 100.0 |

The trained 4B closed the gap to Gemini from about 28 points to 6.5. Both trained models still fall short of every frontier model, so gate G6 (beat at least 1 frontier model) stays failed. The remaining gap is vague questions: the frontier models decline nearly all of them; the 4B and 9B decline about 70%.

## Why the 9B did not move

GRPO learns only from question groups where the 8 tries score differently. On 75% of the 9B's training groups all 8 tries scored the same, against 55% for the 4B. The 1,653 always-right anchors carry no signal by construction; they kept the 9B from learning to decline answerable questions, and it did not, but they taught it nothing else. Most of its decline questions it already declined. Its outputs did change (1,230 of 2,240 replies differ from the untrained model's), just not in what they got right. The 9B was close to its ceiling on round-0 question types before training: 98% of answerable questions right.

## What it means

The 4B is the project's best model: it matches the 9B on the 200-question subset at less than half the size, and it trails the untrained 9B by only 2.7 points on the full dev split. A 4B round 1 aimed at vague questions is the next step with the most room. The 9B needs harder questions than round 0 has before training can help it.
