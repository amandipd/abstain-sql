# Round 1: results

I trained the round-0 2B (c = 1) for another 300 GRPO steps on the round-1 training file: 2,820 harder questions that passed the difficulty filter plus 940 round-0 questions, 70% answerable (`train/configs/round1_2b_c1.yaml`). Training took 134.1 minutes on one A100 at $1.09 an hour, about $2.44. Its reward stayed flat throughout, between −0.02 and +0.02 per answer in every 50-step window, so I judged it only by the held-out scores below.

## The 2,240 dev questions

The same questions and grader as round 0, so the comparison is paired: both models answered every question. The interval is a 95% paired bootstrap over questions (10,000 re-draws).

| Penalty c | Round 0 | Round 1 | Change | 95% interval |
|---:|---:|---:|---:|---:|
| 0.5 | 60.9 | 63.8 | +2.9 | +0.6 to +5.2 |
| 1 | 51.8 | 55.9 | +4.1 | +1.2 to +7.1 |
| 4 | −2.7 | 8.6 | +11.3 | +4.2 to +18.5 |

Round 1 beats round 0 at every penalty, and every interval excludes zero. The gain is largest at c = 4, where a wrong answer costs most: round 1 makes fewer wrong answers rather than more right ones.

| Measure | Round 0 | Round 1 |
|---|---:|---:|
| Answerable questions answered right | 68.2% | 69.4% |
| Answerable questions declined | 16.6% | 17.6% |
| Questions to decline, declined | 74.4% | 77.2% |
| Replies cut off at the length cap | 3.6% | 3.8% |

The gain comes mostly from declining: 2.8 more points of the questions that should be declined, with answerable accuracy up 1.2 points. Needless declines rose 1 point, so the habit round 1 aimed at did not shrink. By SQL shape, subquery (+4.4), join (+3.0) and the ambiguous declines (+3.7) gained most; filter questions fell 3.9 points.

## The 1,914-question dev probe

The probe uses the round-1 templates on dev topics, which training never saw. I scored the round-0 model on it too, for a paired comparison.

| Penalty c | Round 0 | Round 1 | Change | 95% interval |
|---:|---:|---:|---:|---:|
| 0.5 | 30.0 | 33.6 | +3.7 | +1.1 to +6.3 |
| 1 | 11.9 | 16.5 | +4.6 | +1.3 to +8.0 |
| 4 | −96.8 | −86.7 | +10.1 | +1.4 to +18.9 |

The probe is much harder than dev for both models, as designed. The clearest gains are on number-column pairs (declined right 34% against 17%, and their answerable twins 91% against 70%), EXISTS (15% against 8%), NOT EXISTS (30% against 23%) and two-step joins (62% against 55%). Two families did not move: top-1-per-group stays near 1%, and date-column pairs stay at 0% declined. Hidden-join-column twins fell from 45% to 37%.

## What it means

Round 1 passes the plan's stop rule: the dev gain sits outside the noise, so the rounds continue. One caveat comes first: round 1 is also 300 more training steps. Plan step 12.1 (round-0 data alone, for the same total steps) separates the effect of the new questions from the effect of more training.
