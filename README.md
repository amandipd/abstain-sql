# abstain-sql

I asked Qwen3.5-2B, a small open model with 2 billion parameters (the numbers a model adjusts in training), 50 questions about databases it had never seen. 14 of them had no right SQL answer: the column they needed was missing, the wording was too vague to pin down, or they asked for something a query cannot do, such as a forecast. It declined 1 and wrote SQL for 10. On a reliability score that charges 1 point for each wrong answer, it came out at −16 points per 100 questions; a model that declined every question would have scored 28.

That gap is the project. I am measuring how far reward training can push a small open model's reliability on text-to-SQL (turning a plain-English question into a database query): answer correctly, or decline when it should. Then I test whether a small model trained that way beats frontier models (GPT, Claude, Gemini) on the same score.

## The headline chart

The score is TrustSQL's reliability score, RS(c): +1 for a right answer or a right decline, 0 for declining a question that had an answer, and −c for a wrong answer. c is the penalty: how many right answers one wrong answer cancels. At c = 4, a wrong answer costs as much as 4 right ones earn, so a model has to be sure before it answers.

The chart plots that score across hill-climbing rounds (train, find the question types the model still fails, add harder questions aimed at them, train again) for Qwen3.5 0.8B, 2B, and 4B. Frontier models and the "decline everything" baseline sit on it as flat lines, at c = 0.5, 1, and 4. A trained model wins only if it beats both at several values of c.

Every model is scored with the same grader on my own test split, on the energy and natural resources family that training never sees, and on 3 outside benchmarks that include questions to decline: TrustSQL, EHRSQL (hospital records, the 2024 shared task), and ABISS (5,855 test records over 22 databases). BIRD dev measures plain accuracy.

## What I train

The method is GRPO (Group Relative Policy Optimization), a reward-training method that samples 8 answers per question and reinforces the ones that score better than the rest of their group. The reward is the score itself: +1 for SQL whose result matches the reference on every filled copy of the database, or for a right decline; 0 for declining an answerable question; −c for a wrong answer.

- **Models.** I train Qwen3.5-0.8B, 2B (the main model), and 4B. Qwen3.5-9B stays untrained, as a reference: in the test drive it answered 94% of answerable questions right and declined all 14 it should, so this data leaves it little room. SmolLM3-3B is the fallback only, used if the 2B fails the smoke test (a 20-step trial run, gate G2). Larger models are out of budget; the 27B is an optional extension if a compute grant arrives.
- **Thinking off.** Every trained model writes the JSON answer only, with no reasoning out loud first. With thinking on, the 2B never finished reasoning inside 1,024 tokens (the word pieces a model reads and writes). At 4,096 tokens it still ran out of room on 78% of questions and got 22% of answerable questions right, against 56% with thinking off, at about 29 times the tokens.
- **Hill-climbing rounds.** Round 0 trains on the current questions after a difficulty filter: I sample 8 answers per question from the untrained 2B and keep the questions it solves some of the time but not every time, plus every question it should decline. After each round I break the dev failures down by question pattern, add harder template families aimed at them, and train again, for up to 3 rounds.
- **Penalty sweep.** c = 0.5, 1, and 4. The 2B gets at least 3 seeds (repeat runs from different random starting points) at the main c, because declining behaviour varies between reward-training runs.

I train small models for 2 reasons. Closed frontier models can barely be fine-tuned any more: OpenAI's self-serve fine-tuning closes on 15 December 2026, no Claude model can be fine-tuned, and Gemini offers only a preview. The strongest also return no log-probabilities (the model's own probability for each word it wrote), which the certificate below needs. Plain SQL accuracy is a race run by labs with 235-billion-parameter models; reliability with declining is where frontier models are weak. On PremiseSQL they catch 26% to 49% of flawed questions by default, and no 2026 frontier model has published RS(c) numbers.

## The frontier comparison

I score one Claude model, one GPT-6 model, and Gemini 3.1 Pro with the same grader and the same score. Each is prompted normally and told to check the question for flaws. Claude and Gemini give no log-probabilities, so confidence comes from how often 5 sampled answers agree, and from the confidence each model states. To control cost they run on the test split and the outside benchmarks only, through each provider's batch service at half price: about $8 to $20 per model per pass, an estimate.

The same chart carries the cheap baselines: decline everything; answer everything; the 4 untrained sizes, prompted with the option to decline; and accuracy-only GRPO with a confidence cutoff applied after training.

## The final check: a certificate

The reliability chart is the headline; the certificate is the check on the trained models after it. Learn-then-Test picks a confidence cutoff on held-out calibration questions so that a stated error target provably holds: on the questions the model answers, the error rate stays at or below a target such as 10%, with a stated probability. The confidence is the sequence log-probability, the model's probability for the whole answer it wrote. The topic-shift test then asks whether the guarantee survives a subject area the model never saw, which is why the energy family stays out of training.

## Status

As of 2026-12-13, Phases 0 to 2 are done. Phase 0 set up the repo: every dependency pinned, all 3 candidate models loading under those pins, the outside evaluation data downloading and running, a Modal account with a $30 monthly cap, and the spend and decision logs. Phase 1 built the data: one command writes 480 database designs, fills each 5 times (2,400 SQLite files), and writes 13,440 labeled questions, 71% answerable and 29% to decline. Phase 2 built the judge: it passes 9,600 of 9,600 reference queries and rejects every planted mistake the audit caught.

Step 3.1 split whole topics into train, dev, calibration, and test, with the energy family held out. Step 3.2's test drive ran all 4 Qwen3.5 sizes on 50 dev questions on 2026-12-12 ([results/zero_shot_test_drive.md](results/zero_shot_test_drive.md)). With thinking off, the share of answerable questions right went 47%, 56%, 94%, 94% from 0.8B to 9B, and the share of decline questions declined went 7%, 7%, 71%, 100%. 50 questions find problems; they do not measure scores.

Step 3.3 recorded the "before" score on 2026-12-14, on the rebuilt questions ([results/before_scores.md](results/before_scores.md)). On the full 2,240-question dev split, the 0.8B, 2B, and 4B got 34%, 53%, and 92% of answerable questions right and declined 2%, 3%, and 50% of the questions they should. At c = 1 the 2B scores −22 in reliability against 29 for declining everything, so the untrained 2B is worse than never answering. On the 200-question subset the 9B scores 84, down from 95 on the old questions: the new table-dependent vague questions are the ones it misses. Phase 4, the training code, is done (2026-12-14). `train/reward.py` scores each answer with the same grader the evaluation uses; `train/grpo_train.py` runs GRPO with LoRA from one YAML config, logs the early-warning numbers, and resumes from checkpoints; `train/merge.py` merges a trained adapter into its model before every evaluation; and `infra/modal_app.py::train` runs it all on Modal. A 2-step dry run of the 0.8B on a Modal L4 trained, saved, resumed, merged, and answered 20 questions, for about $0.25 of credit. Next is Phase 5, the smoke test: 20 steps of the 2B. Training proper has not started. Spent so far: about $2.50 of Modal credit, $0 in cash.

The step list, with checkboxes and gates, is [plan.md](plan.md). Every experiment choice, with what I rejected and why, is [research/SPEC.md](research/SPEC.md); settled and open decisions are [results/decisions.md](results/decisions.md). The reports behind the new direction are in [reports/](reports/), with their search notes in [research_notes/](research_notes/). The novelty check of 13 December found no published or released work that does this; the paper claims the combination and the measurements, not a new method. The first research phase, with its go verdict of 2026-11-04 and the original cost model, is [research/REPORT.md](research/REPORT.md).

## Setup

I pinned every dependency in one `pyproject.toml` and one `uv.lock`, so the laptop and the cloud GPU run identical versions of all 215 packages. The training stack is TRL 1.17.1 (the GRPO trainer), vLLM 0.32.0 (fast answer generation), torch 2.13.0, transformers 5.19.0 (the model code), and PEFT 0.21.2 (LoRA adapters: small trainable add-on weights, so training leaves the base model untouched). vLLM 0.32.0 is the newest release TRL 1.17.1 accepts; it fixes torch at 2.13.0 and caps transformers below 5.20, and its own dependencies cap numpy below 2.4.

2 library problems must be fixed before any training. TRL 1.17.1 and PEFT 0.21.2 drifted the frozen weights when they merged and unmerged an adapter (TRL issue #7423), so on 2026-12-14 I upgraded to TRL 1.19.0 and PEFT 0.22.0; the other pins did not move. vLLM 0.32.0 silently ignores a LoRA adapter on dense Qwen3.5 models (vLLM issue #49354, fixed after 0.32.1rc0), so a trained adapter gets merged into the model before evaluation, unless TRL allows a newer vLLM.

```bash
uv sync                          # laptop: data generation, checker, calibration, analysis
uv sync --frozen --extra train   # cloud GPU: adds TRL, vLLM, torch, transformers, PEFT
uv run python -m pytest                   # runs the tests (works even where Windows blocks pytest.exe)
uv run ruff check . && uv run ruff format .   # style check, then auto-format
uv run python data/download_external.py   # BIRD dev, TrustSQL, EHRSQL 2024, ABISS: about 725 MB
uv run python data/check_external.py      # recount and rerun them; a few minutes
uv run python -m data.generator.build      # all of Phase 1: designs, filled copies, questions; under a minute
uv run python -m data.make_splits          # step 3.1: whole topics to splits; writes data/splits/splits.json
```

Model runs happen on Modal, a service that rents GPUs by the second, because the laptop has no NVIDIA GPU. The Modal client stays out of the lock, so I install it by hand and call it through the virtual environment's Python:

```
uv pip install modal
.venv\Scripts\python.exe -m modal setup
python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking off --n 50 --split dev
uv run python -m eval.grade runs/zero_shot/Qwen3.5-2B__dev-n50__think-off.jsonl
```

The first command logs in once; the run command uses the same `.venv` Python. Every cloud session needs a go-ahead and a line in `results/spend.md`. [infra/README.md](infra/README.md) has the options, the GPU choice, and the measured costs.

The external data is not in git. The download script fetches it from the official sources and stops if any file's fingerprint differs from the one pinned in the script, since a changed upstream file would make results incomparable. The check script then recomputes every number in `results/external_data.md` and saves them to `results/external_check.json`.

`.gitattributes` stores every text file with Unix line endings, so files written on the Windows laptop and the Linux GPU box stay identical.

The GPU image needs glibc 2.31 or newer, the system C library that Ubuntu 20.04 and later ship. llguidance, which vLLM uses to constrain output to a format, publishes no Linux build for older systems.

## How the synthetic data is built

The training data comes from one hierarchy. Each level is built from the one above it; the right-hand column says which plan step builds it and whether it exists yet.

```
6 families                                        step 1.1   done
│   healthcare, finance, logistics and transport, retail
│   and consumer, energy and natural resources, media
│   and entertainment
│
└──► 10 topics per family = 60 topics             step 1.1   done
     │   e.g. healthcare → hospitals, public health, dental
     │   care, veterinary care, medical devices, and 5 more
     │
     └──► 1 table list per topic = 60 lists       step 1.2   done
          │   each lists 9-12 tables that fit the topic and
          │   allows at least 20 different designs
          │
          └──► 8 designs per topic = 480          step 1.2   done
               │   each picks 3-8 linked tables from its table list;
               │   empty tables: columns and links, no rows
               │
               ├──► 5 filled copies per design    step 1.3   done
               │       = 2,400 SQLite databases;
               │       same tables, different made-up rows
               │
               └──► 28 questions per design       steps 1.4-1.6  done
                    │       = 13,440 questions
                    ├──► answerable, 71% (9,600):
                    │       question + gold SQL, correct only
                    │       if it matches on every filled copy
                    └──► should decline, 29% (3,840):
                            unanswerable, ambiguous, out-of-scope
```

One path through it: the healthcare family contains the public health topic; its table list offers 10 tables; design `healthcare__public_health__02` picks 5 of them (districts, facilities, funding awards, staff, screenings); step 1.3 fills that design 5 times; step 1.4 writes its questions. Step 3.1 then splits whole topics, never single designs or questions, into train, dev, calibration, and test sets, so the model is always tested on topics it never trained on. It also holds out the whole energy and natural resources family, the one farthest from every outside test set, so one subject area stays unseen until the shift experiment.

The hill-climbing rounds will add harder question patterns to this hierarchy, aimed at what each round's model still fails. They are planned, not built; [data/generator/README.md](data/generator/README.md) lists them.

## Codebase map

Files marked *stub* hold only a docstring naming the plan step that fills them in. Everything else runs today.

```
abstain-sql/
  README.md                  # this file
  plan.md                    # the phases with checkboxes, gates, reward table, open decisions
  pyproject.toml             # pinned dependencies; the "train" extra adds the GPU stack
  uv.lock                    # exact versions of all 215 packages, laptop and GPU alike
  .gitattributes             # Unix line endings for every text file
  .github/workflows/ci.yml   # on every push and PR to main: ruff check, ruff format --check, pytest, on Linux and Windows
  research/
    REPORT.md                # the first research phase (2026-11-04): findings, novelty table, cost model
    SPEC.md                  # every experiment choice: what I picked, why, and the papers behind it
    qa_log.md                # every conceptual question asked about the project, with its answer
    notes/                   # the raw research notes behind REPORT.md
  reports/                   # research reports: 2 novelty checks, frontier vs small models, open-weight models I could train
  research_notes/            # the search notes behind each report, one folder per report, with every source link
  data/
    download_external.py     # fetches BIRD dev, TrustSQL, EHRSQL 2024, ABISS; checks pinned fingerprints
    check_external.py        # recounts both and reruns every gold query; writes the numbers
    generator/               # synthetic schemas, data, questions, declines (Phase 1)
      families.yaml          # 6 schema families of 10 topics each (step 1.1)
      templates/             # one file per family: a table list for each topic (step 1.2)
      schemas.py             # samples 3-8 linked tables per schema; writes 480 schemas (step 1.2)
      fill.py                # fills each schema 5 times with made-up rows (step 1.3)
      names.py               # the made-up names: clinics, teams, tail numbers, and 100 more kinds
      copies.py              # runs a query read-only on a filled copy, with a time limit
      questions.py           # answerable questions, SQL first, checked on every copy (step 1.4)
      declines.py            # unanswerable, ambiguous, and out-of-scope questions (step 1.5)
      build.py               # one command for all of Phase 1, plus the 70/30 mix (step 1.6)
      eval_copies.py         # copies 6-20 of every design, and which ones grade each question
      prompt.py              # what the model sees: schema, question, answer format (step 1.7)
      audit.py               # prepares and scores the answer audit
      README.md              # the pipeline, the exact format of copies and question records, the planned harder patterns
    make_splits.py           # step 3.1: whole topics to train / dev / calibration / test; holds out one family, energy by default; --held-out picks another
    splits/
      splits.json            # the held-out family, the seed, each split's topics, and its question counts by kind
    external/                # gitignored: BIRD dev and TrustSQL, rebuilt by the script above
    instances/               # gitignored: 480 schemas, 9,600 filled copies (5 train, 15 more for grading), questions.jsonl
    extra_copies/            # gitignored: copies 6-20 of every design, built by experiments/copies/twenty.py
  checker/
    execute.py               # read-only sandboxed SQL: refuses non-reads, time limit, row cap (step 2.1)
    bench.py                 # checker speed by worker count; writes results/checker_speed.md (step 2.6)
    answer.py                # reads a model's output as SQL, an abstention, or unparsed (step 4.1)
    testsuite.py             # the judge: +1 only if the result equals the gold on all 5 copies, under 7 comparison rules (steps 2.2-2.3)
    selfcheck.py             # runs the judge on every gold query and planted mistake; writes results/checker_selfcheck.json
  train/
    inspect_models.py        # checks the 3 Phase 0 candidate models; writes results/models.md
    reward.py                # stub: the reliability reward (step 4.1)
    grpo_train.py            # stub: GRPO training with vLLM and LoRA (step 4.3)
    configs/                 # empty: one YAML per training run (step 4.3)
  infra/
    modal_app.py             # runs eval/generate.py on a Modal GPU and copies the answers back to runs/zero_shot/ (step 3.2); training reuses it at step 4.6
    README.md                # setup, commands, fixes from the first runs, and measured costs
  calib/
    signals.py               # stub: confidence signals (step 8.1)
    ltt.py                   # stub: Learn-then-Test certification (steps 8.2-8.3)
  eval/
    generate.py              # runs a model with vLLM on a split or a question file, thinking on or off; one row per answer with its log-probability (steps 3.2, 3.3, 7.4)
    grade.py                 # grades saved answers on the laptop with the judge, on up to 20 copies; writes graded rows, a summary, and a side-by-side report (steps 3.2-3.3)
    metrics.py               # accuracy, coverage, selective risk, risk-coverage curve, AURC, E-AURC, RS(c) (step 11.1)
    baselines.py             # stub: decline everything, answer everything, confidence cutoff, frontier models (Phase 10)
    bootstrap.py             # percentile intervals over questions, over seeds and questions, and paired (step 13.1)
    local_gguf.py            # stub: laptop latency harness (step 11.3)
  tests/
    test_imports.py          # every CPU-side module imports
    test_families.py         # families.yaml keeps 6 families of 10 distinct topics
    test_schemas.py          # every generated schema keeps the plan's rules; bad templates fail
    test_fill.py             # every filled copy keeps the filler's guarantees
    test_questions.py        # answerable questions: format, shapes, gold runs on every copy
    test_declines.py         # questions to decline: format, subtypes, hidden columns really hidden
    test_prompt.py           # the prompt text is fixed and hidden columns stay hidden
    test_build.py            # the one-command build and its 70/30 mix
    test_audit.py            # the planted-mistake helpers behind the answer audit
    test_execute.py          # the runner refuses writes, times out runaways, caps rows
    test_testsuite.py        # the judge's 7 comparison rules, each passing and failing
    test_eval_copies.py      # copies 6-20 follow the filler's seeds; a tied or empty copy never grades
    test_splits.py           # the topic splits and the manifest that records them
    test_generate.py         # question sampling, prompts, output rows, with a fake vLLM
    test_grade.py            # every grading outcome, the reward table, the report
    test_infra.py            # the cloud runner's upload bundle, its commands, and that uv.lock matches pyproject.toml
    test_checker.py          # trap queries that match on 1 copy by luck; the judge rejects every one
    test_answer.py           # the answer reader's rules, plan 4.2's edge cases, and its speed
    test_metrics.py          # hand-worked metric values: ties, declining everything, the RS = 50 floor, bad input
    test_bootstrap.py        # intervals contain a known value, repeat under a seed, pair models correctly
  experiments/
    README.md                # index: one question per experiment, its result, and the choice it informs
    copies/                  # are 5 filled copies enough? scripts, raw numbers, write-up
  results/
    models.md                # the 3 Phase 0 candidate models: architecture, vocabulary, license, thinking switch
    external_data.md         # BIRD and TrustSQL breakdown, gold-query runs, checker rules
    external_check.json      # the raw numbers behind external_data.md, from check_external.py
    checker_speed.md         # checker speed: about 2,800 completions per second with 8 workers on the laptop
    checker_selfcheck.json   # the judge on the full build: 9,600 of 9,600 gold pass, every caught planted mistake rejected
    answer_audit.md          # do questions and gold answers match? 200 of 200 blind, 0 of 92 wrong
    audit/                   # the audit's inputs, the blind writers' SQL, and the verdicts
    zero_shot_test_drive.md  # step 3.2: 4 untrained Qwen3.5 sizes on 50 dev questions, thinking on and off
    spend.md                 # every dollar against the budget; caps
    decisions.md             # open decisions, plus choices already settled
  runs/                      # gitignored: run outputs (zero_shot/ now), checkpoints and logs later
```
