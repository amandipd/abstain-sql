# abstain-sql

I asked Qwen3.5-2B, a small open model, 50 questions about databases it had never seen. 14 of them had no right SQL answer: a needed column was missing, the wording was too vague, or the question asked for something a query cannot do. It declined 1 and wrote confident, wrong SQL for 10.

This project trains small open models to do better: answer when they can, and decline when they should.

## The score

I use TrustSQL's reliability score, RS(c), which turns that trade-off into one number:

- **+1** for a right answer, or for declining a question that should be declined
- **0** for declining a question that had an answer
- **−c** for a wrong answer

c is the penalty: how many right answers one wrong answer cancels. A model that declines everything scores about 29 out of 100; a model has to beat that to be worth trusting.

## Results so far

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

One round of training took the 2B from worse than silence to well above it, and the 4B from 64.4 to 84.3, almost all by learning to decline. The 9B did not move: it already got 98% of answerable questions right, and most of its training questions were ones it never got wrong. Retraining it on questions it gets right only sometimes fixed that, and it still did not move (87.2): it almost never declines a question whose word fits 2 columns, so there is no declined answer for training to reward. Details: [9B repair](results/rounds/round_0_9b_repair_results.md). On a 200-question subset the trained 4B and 9B both score 88; the frontier models (GPT-6.3 Astra, Claude Fable 5.2, Gemini 4 Carbon) score 94.5 to 100. Rerunning round 0 with 2 new seeds moved the 2B by at most 1.8 points and the 4B by at most 0.9 (84.3, 84.7, 85.2), so these gaps are not luck. Round 1's harder questions turned out not to matter: 300 more steps on the old round-0 questions score the same (57.0 against 56.9, averaged over 3 seeds), so the 2B's gain from round 1 is a gain from more training. The 4B told the same story: a round aimed at its vague-question misses scored 86.7, and 300 more steps on its old questions 87.0, both up from 84.3. Neither taught it to decline a question whose plain word fits 2 columns (9 of 61 declined), which is most of its remaining gap to Gemini 4 Carbon, because it almost never declines one and so training has nothing to reward. Details: [round 1 controls](results/rounds/round_1_2b_controls.md), [4B round 1](results/rounds/round_1_4b_results.md), [round 1](results/rounds/round_1_results.md), [4B and 9B](results/rounds/round_0_4b_9b_results.md), [2B seeds](results/rounds/round_0_2b_seeds.md), [4B seeds](results/rounds/round_0_4b_seeds.md).

On the 200-question subset, every model side by side, including the frontier models:

![Reliability score on the 200-question dev subset, penalty 1: frontier models 94.5 to 100, trained 4B and 9B 88, trained 2B 44.5 to 55.5, untrained 2B −35](results/scoreboard/reliability_dev200.svg)

Full scoreboard: [results/scoreboard/](results/scoreboard/); `python -m results.scoreboard.plot` redraws the chart from it.

## The plan

Struck-through steps are done. The full plan, with costs and the rules each result must pass, is in [plan.md](plan.md).

1. ~~Build the question generator and the grader~~
2. ~~Score the untrained models: Qwen3.5 0.8B, 2B, 4B and 9B~~
3. ~~Round 0 on the 2B: penalties 0.5, 1 and 4, plus an accuracy-only baseline~~
4. ~~Score 3 frontier models on the 200-question subset~~
5. ~~Round 1 on the 2B: harder questions aimed at its round-0 mistakes~~
6. ~~Round 0 on the 4B and 9B~~
7. ~~Rerun round 0 on the 2B and 4B, 2 more times each, to measure how much luck moves a score~~
8. ~~Redo the 9B's round 0 with harder questions picked for it, including vague questions paired with clear twins~~
9. ~~Rerun the 2B's round 1 twice, and compare it with 300 more steps on the old questions~~ (round 1 ties extra training; the random-questions comparison is dropped)
10. Compare with methods that need no reward training: declining when 8 samples disagree, and plain fine-tuning on the right answers
11. ~~Charge the 2B for declining questions it could answer, to cut its 17% of needless declines~~ (needless declines fell, the score fell too)
12. Test the trained models on TrustSQL's real databases
13. ~~Run rounds 2 and 3, only if round 1 beats the extra-training comparison~~ (it did not, so they do not run)
14. Final test against the frontier models on the held-out test split
15. Certify each final model's error rate, then write it up

## How it works

- **Synthetic data.** Code templates build 480 database designs across 60 topics, fill each with made-up rows, and write questions SQL first, so every answer is known. About 70% are answerable; the rest should be declined.
- **Checked automatically and by hand.** Every question passes automatic checks: its gold query returns a real answer on every database copy, every condition in it changes the answer, and planted wrong queries get caught. On top of that, I read samples of the questions myself, and independent reviewers (Claude agents that wrote their own SQL from the schema and question before seeing the gold) checked about 400 sampled questions across rounds 0 and 1, including 73 the model never got right. They found 0 wrong gold answers; the template wording they flagged is fixed or listed. Details: [results/answer_audit.md](results/answer_audit.md) and [results/rounds/](results/rounds/).
- **A strict grader.** An answer counts as right only if its result matches the reference query on every one of several different fillings of the database (5 in training, up to 20 in testing), so a lucky match fails.
- **GRPO training.** The model writes 8 answers per question, and the ones that score above their group's average get reinforced. The reward is the reliability score itself. I train LoRA adapters (small add-on weights) on Qwen3.5 0.8B, 2B and 4B.
- **Hill-climbing rounds.** After each round I find the question types the model still fails, generate harder questions aimed at them, keep the ones it gets right only sometimes, and train again.

## Layout

```
data/        question and database generator, splits, outside benchmarks
checker/     sandboxed SQL runner and the grader
train/       reward, GRPO training, difficulty filter, run configs
eval/        answer generation, grading, metrics, frontier-model runs
infra/       runners for rented GPUs (Modal, or any machine over SSH)
results/     every reported number, with the report behind it
tests/       about 1,200 tests
plan.md      the full plan, with what is done
```

## Running it

```bash
uv sync                                       # laptop tools
uv run python -m pytest                       # tests
uv run python -m data.generator.build         # build the databases and questions
uv run python -m data.make_splits             # split topics into train, dev and test
uv sync --frozen --extra train                # on a GPU machine: TRL, vLLM, PEFT
python -m train.grpo_train --config train/configs/round0_2b_c1.yaml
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
