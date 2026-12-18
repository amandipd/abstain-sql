# How GRPO turns scores into nudges, with and without reward scaling

A note for the paper's method section and for the discussion of the penalty sweep (plan step 7.1, decision D14). It explains one training setting, `scale_rewards`, with a worked example, and records what round 0 showed. Written 17 December 2026.

## The mechanism

GRPO (Group Relative Policy Optimization, the reinforcement-learning method I train with) asks the model the same question 8 times and scores each of the 8 answers with the reward: +1 for a right answer or a right decline, 0 for declining a question that has an answer, and −c for a wrong answer, where c is the penalty. Each answer's advantage, the signed size of the nudge it gets, is its score minus the average score of its group of 8. Answers above the average are made more likely; answers below it, less likely. A group whose 8 scores are equal has no spread and teaches nothing.

`scale_rewards` decides one further step. With it off, the setting all my round-0 runs used, the advantage stays in raw points. With it on, TRL (the training library) divides each advantage by the standard deviation of its group's scores, a measure of how spread out the 8 scores are, using the n − 1 formula and adding 0.0001 to avoid dividing by zero (TRL 1.19, `grpo_trainer.py`).

## A worked example

2 questions, 8 answers each:

- **Question 1** gets 4 right answers, 2 declines and 2 wrong answers.
- **Question 2** gets 4 right answers and 4 declines, and no wrong answer.

Advantages without scaling, as in round 0:

| Answer | Question 1, c = 1 | Question 1, c = 4 | Question 2, any c |
|---|---|---|---|
| Right | +0.75 | +1.50 | +0.50 |
| Declined | −0.25 | +0.50 | −0.50 |
| Wrong | −1.25 | −3.50 | none |

Advantages with scaling:

| Answer | Question 1, c = 1 | Question 1, c = 4 | Question 2, any c |
|---|---|---|---|
| Right | +0.85 | +0.68 | +0.94 |
| Declined | −0.28 | +0.23 | −0.94 |
| Wrong | −1.41 | −1.59 | none |

The group averages are +0.25 and −0.5 for question 1 at c = 1 and c = 4, and +0.5 for question 2. The spreads are 0.886, 2.204 and 0.535.

## What the example shows

**The penalty works through 2 channels.** The first is the sign of a decline's nudge. In question 1 a decline is pushed down at c = 1 (−0.25) and pushed up at c = 4 (+0.50): when wrong answers are expensive, a decline beats the group average, so the model learns caution. Scaling keeps this channel, since dividing by a positive number never flips a sign (−0.28 and +0.23).

The second channel is size. Without scaling, c = 4 makes question 1's nudges about 2.8 times as large as at c = 1, and its push away from a wrong answer (−3.50) is 7 times question 2's whole lesson (±0.50). Questions with wrong answers dominate training. Scaling removes this channel: every group's nudges come out on a similar scale (question 1's largest is −1.59, question 2's is ±0.94), whatever c is.

So scaling is not a way to strengthen the penalty. It removes the part of the penalty's effect that comes from size. "Abstention as an Action" ([arXiv:2608.00301](https://arxiv.org/abs/2608.00301)) predicts that this makes every c act alike, which is why the plan keeps scaling off and runs one scaled c = 4 model only as a check (plan, "The scale_rewards check").

## What round 0 showed

I trained the 2B at c = 0.5, 1 and 4, all without scaling, for 300 steps each, and scored each on the 2,240 dev questions at every c:

| Trained at | Scored at c = 0.5 | Scored at c = 1 | Scored at c = 4 |
|---|---|---|---|
| c = 0.5 | 52.7 | 40.4 | −33.5 |
| c = 1 | 53.6 | 42.1 | −26.8 |
| c = 4 | 51.1 | 40.2 | −25.6 |

Reliability is out of 100; declining every question scores 28.6 at every c. The 3 models behave almost alike. The c = 4 model declines more answerable questions (24% against 16% for c = 0.5), so the sign channel did something, but not enough to beat declining everything at c = 4.

Under the column rule I adopted on 17 December (an extra column passes when the gold query ranks, groups or filters groups by it), the same 3 models score:

| Trained at | Scored at c = 0.5 | Scored at c = 1 | Scored at c = 4 |
|---|---|---|---|
| c = 0.5 | 60.4 | 50.7 | −7.9 |
| c = 1 | 60.9 | 51.8 | −2.7 |
| c = 4 | 58.0 | 49.4 | −2.6 |

Every model gains about 10 points and the finding holds: the 3 penalties produce nearly the same model.

The penalties already act nearly alike without scaling, so the outcome that scaling is predicted to cause is already here. Possible reasons, none tested yet:

- **The optimizer evens out step sizes.** Adam rescales each update by a running average of recent gradient sizes, which undoes much of the size channel.
- **Gradient clipping** caps large updates.
- **300 steps at a learning rate of 1e-6** may be too short for the sign channel to show.

The scaled c = 4 run is still worth doing as the plan's check. A model that matches the unscaled c = 4 run would confirm that, in this setup, the size channel contributes little.

## The scaled check (run 17 December)

I trained the 2B at c = 4 with scaling on (`round0_2b_c4_scaled`), with every other setting the same as the unscaled c = 4 run, and graded it under the new column rule:

| Trained at | Scored at c = 0.5 | Scored at c = 1 | Scored at c = 4 | Answerable questions declined |
|---|---|---|---|---|
| c = 1, unscaled | 60.9 | 51.8 | −2.7 | 16.6% |
| c = 4, unscaled | 58.0 | 49.4 | −2.6 | 22.4% |
| c = 4, scaled | 58.7 | 50.4 | 0.8 | 23.2% |

The scaled model matches the unscaled one. Its score at c = 4 is 3.4 points higher, but a paired bootstrap over the 2,240 questions (re-drawing the question set 10,000 times and recomputing the gap each time) puts the gap anywhere from −2.4 to 9.3, so it is inside the noise. It declines 0.8 points more answerable questions than the unscaled c = 4 model (interval −0.6 to 2.2: also noise).

The sign channel survives scaling. Both c = 4 models decline more answerable questions than the c = 1 model: 5.8 points more unscaled (interval 4.1 to 7.4) and 6.6 more scaled (4.9 to 8.1). Both intervals stay clear of 0. That is the part of the penalty's effect that comes from which answers rank below which, and scaling keeps it.

So the check confirms what the note expected: in this setup the size channel contributes little, and scaling does not make every c act alike. The penalties already act nearly alike, and the small difference they do make, more declines at higher c, comes from the sign channel. Each setting was trained once, so seed-to-seed variation is not in these intervals.

## For the paper

- **Method section:** the advantage definition, the example table without scaling, and one sentence on why scaling is off.
- **Results or discussion:** the round-0 table above, with the finding that the penalties produced nearly the same models at this training length, and the scaled c = 4 check, which matched the unscaled c = 4 model.
- **A figure:** the interactive version of this example (the 2 questions as nudge bars, toggled between scaled and unscaled) becomes a 2-panel static figure.
