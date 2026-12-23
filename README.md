# abstain-sql

I asked Qwen3.5-2B, a small open model, 50 questions about databases it had never seen. 14 of them had no right SQL answer: a needed column was missing, the wording was too vague, or the question asked for something a query cannot do. It declined 1 and wrote confident, wrong SQL for 10.

This project trains small open models to do better: answer when they can, and decline when they should.

## Where this stands (22 December 2026)

**I changed route.** I spent the first plan training the 2B, 4B and 9B on questions I generated, and the scores went up: the 4B went from 64.4 to 87.0 out of 100. Then I checked my own test and found that the wording of my questions gives the right reply away. A word-spotter, a simple program that never looks at the database, lifts the untrained 4B to 85.0. That is a tie, so my old scores cannot show that the 4B learned the skill I wanted.

So I stopped training and built a test out of other people's questions.

- **Goal now:** get the 4B as reliable as the frontier models, on questions I did not write.
- **Done:** step 1, the new test: 9,241 questions from TrustSQL and ABISS on 35 databases, and a grader that gave the right verdict on every reply I fed it. I also checked TrustSQL itself: 1 of 100 labels is debatable, and about 2 of 51 official queries look wrong. [The results in plain words](results/step_1_explained.md), or [in full](results/outside_test.md).
- **Next:** step 2, giving that test to the trained and untrained 2B and 4B. No model of mine has taken it yet, so whether the training taught a real skill is still an open question.
- **After that:** new training only if the trained 4B beats the untrained one there, by a mark I set in advance. If it does not, I try 1 round on new questions, and stop if that fails too.

The steps are in [plan.md](plan.md). The first plan and everything it produced are in [archive/](archive/).

## The score

I use TrustSQL's reliability score, RS(c), which turns that trade-off into one number:

- **+1** for a right answer, or for declining a question that should be declined
- **0** for declining a question that had an answer
- **−c** for a wrong answer

c is the penalty: how many right answers one wrong answer cancels. A model that declines everything scores about 29 out of 100; a model has to beat that to be worth trusting.

## Results from the first plan, on my own questions

**Read this first.** A word-spotter that reads only the question's wording, never the database, scores 85.0 when I put it in front of the untrained 4B on these same questions. The best trained 4B scores 87.0: a tie. With the untrained 9B it scores 94.9, above every model I trained. The 2B's gain holds up (57.4 against 28.3), and both the 2B and 4B learned to notice a missing column, where wording gives nothing away. So the table below shows what training did on my questions, not how a model would do on yours, and the comparison with the frontier models is not a fair one. Details: [Is the method sound](<reports/Is the method sound.md>).

All on 2,240 practice questions from topics the model never trained on, at c = 1:

| Model | Reliability (out of 100) |
|---|---:|
| Qwen3.5-2B, untrained | −19.2 |
| Decline everything | 28.6 |
| Qwen3.5-2B, after round 0 of training | 51.8 |
| Qwen3.5-2B, after round 1 (3 seeds) | 55.9, 57.5, 57.4 |
| Qwen3.5-2B, 300 more steps on round-0 questions (3 seeds) | 57.4, 55.4, 58.3 |
| Qwen3.5-4B, untrained | 64.4 |
| Qwen3.5-4B, after round 0 | 84.3 |
| Qwen3.5-4B, round 1 on vague questions | 86.7 |
| Qwen3.5-4B, 300 more steps on round-0 questions | 87.0 |
| Qwen3.5-9B, untrained | 87.0 |
| Qwen3.5-9B, after round 0 | 86.7 |
| Qwen3.5-9B, round 0 on harder questions | 87.2 |

One round of training took the 2B from worse than silence to well above it, and the 4B from 64.4 to 84.3, almost all by learning to decline. The 9B did not move: it already got 98% of answerable questions right, and most of its training questions were ones it never got wrong. Retraining it on questions it gets right only sometimes fixed that, and it still did not move (87.2): it almost never declines a question whose word fits 2 columns, so there is no declined answer for training to reward. Details: [9B repair](archive/results/rounds/round_0_9b_repair_results.md). On a 200-question subset the trained 4B and 9B both score 88; the frontier models (GPT-6.3 Astra, Claude Fable 5.2, Gemini 4 Carbon) score 94.5 to 100. Rerunning round 0 with 2 new seeds moved the 2B by at most 1.8 points and the 4B by at most 0.9 (84.3, 84.7, 85.2), so these gaps are not luck. Round 1's harder questions turned out not to matter: 300 more steps on the old round-0 questions score the same (57.0 against 56.9, averaged over 3 seeds), so the 2B's gain from round 1 is a gain from more training. The 4B told the same story: a round aimed at its vague-question misses scored 86.7, and 300 more steps on its old questions 87.0, both up from 84.3. Neither taught it to decline a question whose plain word fits 2 columns (9 of 61 declined), which is most of its remaining gap to Gemini 4 Carbon, because it almost never declines one and so training has nothing to reward. Details: [round 1 controls](archive/results/rounds/round_1_2b_controls.md), [4B round 1](archive/results/rounds/round_1_4b_results.md), [round 1](archive/results/rounds/round_1_results.md), [4B and 9B](archive/results/rounds/round_0_4b_9b_results.md), [2B seeds](archive/results/rounds/round_0_2b_seeds.md), [4B seeds](archive/results/rounds/round_0_4b_seeds.md).

On the 200-question subset, every model side by side, including the frontier models:

![Reliability score on the 200-question dev subset, penalty 1: frontier models 94.5 to 100, trained 4B and 9B 88, trained 2B 44.5 to 55.5, untrained 2B −35](archive/results/scoreboard/reliability_dev200.svg)

Full scoreboard: [archive/results/scoreboard/](archive/results/scoreboard/); `python archive/results/scoreboard/plot.py` redraws the chart from it.

## The plan

1. **Done:** build a test from questions other people wrote, and check the test itself
2. **Next:** score the models I already have on it
3. Decide, against a pass mark set in advance, whether the training worked
4. Build new training questions on BIRD's real databases, where wording gives nothing away
5. Train the 4B on them, up to 2 rounds, each beside plain extra training
6. Final exam against the frontier models on 10 databases kept sealed until then
7. Write it up, including what failed

Details: [plan.md](plan.md).

## How it works

This is how the first plan's data and training work. The grader and the training code carry over to the new plan; the questions do not.

- **Synthetic data.** Code templates build 480 database designs across 60 topics, fill each with made-up rows, and write questions SQL first, so every answer is known. About 70% are answerable; the rest should be declined.
- **Checked automatically and by hand.** Every question passes automatic checks: its gold query returns a real answer on every database copy, every condition in it changes the answer, and planted wrong queries get caught. On top of that, I read samples of the questions myself, and independent reviewers (Claude agents that wrote their own SQL from the schema and question before seeing the gold) checked about 400 sampled questions across rounds 0 and 1, including 73 the model never got right. They found 0 wrong gold answers; the template wording they flagged is fixed or listed. Details: [results/answer_audit.md](archive/results/answer_audit.md) and [results/rounds/](archive/results/rounds/).
- **A strict grader.** An answer counts as right only if its result matches the reference query on every one of several different fillings of the database (5 in training, up to 20 in testing), so a lucky match fails.
- **GRPO training.** The model writes 8 answers per question, and the ones that score above their group's average get reinforced. The reward is the reliability score itself. I train LoRA adapters (small add-on weights) on Qwen3.5 0.8B, 2B and 4B.
- **Hill-climbing rounds.** After each round I find the question types the model still fails, generate harder questions aimed at them, keep the ones it gets right only sometimes, and train again.

## Layout

```
data/        question and database generator, splits; data/outside/ builds the new test
checker/     sandboxed SQL runner and the grader
train/       reward, GRPO training, difficulty filter, run configs
eval/        answer generation, grading, metrics, frontier-model runs
infra/       runners for rented GPUs (Modal, or any machine over SSH)
results/     spending, decisions, and checks on the outside benchmarks
tests/       about 1,400 tests
plan.md      the current plan
archive/     the first plan and everything it produced: reports, scores, run settings
```

## Running it

```bash
uv sync                                       # laptop tools
uv run python -m pytest                       # tests
uv run python -m data.generator.build         # build the databases and questions
uv run python -m data.make_splits             # split topics into train, dev and test
uv sync --frozen --extra train                # on a GPU machine: TRL, vLLM, PEFT
python -m train.grpo_train --config archive/train/configs/round0_2b_c1.yaml
uv run python -m eval.grade runs/zero_shot/<answers>.jsonl
```

Every dependency is pinned in `uv.lock`, so the laptop and the GPU machine run identical versions.

## Training setup

Each run trains on one rented GPU. I ran the round-0 2B runs on Thunder Compute; earlier smoke tests and the round-0 difficulty filters ran on Modal. `infra/ssh_runner.py` drives any Linux GPU machine over SSH, and `infra/modal_app.py` drives Modal.

| Setting | Value |
|---|---|
| GPU | 1 NVIDIA A100 80 GB (SXM4), Ubuntu, CUDA 13.0 |
| Cost | $1.09 an hour on Thunder Compute |
| Time | for 300 steps: about 2 hours 15 minutes for the 2B, 4 hours 40 minutes for the 4B, 5 hours 30 minutes for the 9B |
| Peak GPU memory | about 28.5 GB for the 2B, about 46.4 GB for the 9B |
| Libraries | TRL 1.19.0 (GRPO trainer), vLLM 0.32.0 (answer sampling, sharing the GPU with training), PEFT 0.22.0, transformers 5.19.0, torch 2.13.0 |
| Model | Qwen3.5-2B, 4B or 9B in bfloat16, thinking off |
| Adapter | LoRA rank 16, alpha 32, on every attention and MLP projection |
| Steps | 300; each draws 8 questions and samples 8 answers per question, so 64 answers a step |
| Loss | `dr_grpo`, no reward scaling, no KL penalty, clip 0.2 |
| Learning rate | 1e-6, linear decay |
| Sampling | temperature 1.0, answers capped at 512 tokens; answers cut off at the cap are left out of the loss |
| Checkpoints | every 25 steps, so a lost machine costs at most 25 steps |

Grading runs on a laptop CPU with the same code the training reward uses, so training and evaluation can never score an answer differently.

The code is MIT licensed; see [LICENSE](LICENSE).

The goal is the one from that first test: a model that knows when not to answer.
