# abstain-sql

Small text-to-SQL models answer every question and get a third to half of them wrong: the best RL-trained models at 4B parameters or smaller reach about 54–67% execution accuracy on BIRD dev (execution accuracy means the generated SQL counts as correct only if running it returns the same result as the reference query). A model that wrong loses its users' trust one confident answer at a time. This project trains a small open model to do the thing none of them does: say "I don't know."

## How

The method is GRPO, a reinforcement-learning algorithm that samples a group of candidate answers per question and reinforces the ones that score best. The reward is three numbers: +1 for SQL whose execution result is correct, 0 for abstaining, −c for a wrong answer. Sweeping the penalty c traces the trade-off between answering more and erring less. A conformal calibration step — choosing a confidence cutoff on held-out data so a stated error target provably holds — then turns the trained behavior into a guarantee: error ≤ α on the queries the model answers.

## Status

Research phase complete; verdict: go. As of 2026-11-04, no published work combines RL training, an explicit abstention reward, and risk–coverage evaluation (how many queries get answered vs. how often those answers are wrong) in text-to-SQL at any model size. Three near-misses each hold two of the three pieces; the full catalog and the differentiators are in the novelty table.

What to do next lives in [plan.md](plan.md): 14 phases with checkboxes, 5 gates that must pass before money moves, the reward table, open decisions with defaults, and the proposed repo structure. Why each step is there lives in [research/REPORT.md](research/REPORT.md), in 3 parts: the flags that changed the plan and the go/no-go verdict (Part 1), the novelty table with one row per paper (Part 2), and the cost model, where the full 8-run matrix is estimated at $16–36 against a $30–50 budget (Part 3). The raw research notes behind it sit in [research/notes/](research/notes/). Every explicit choice in the experiment, with what I rejected, why, and a verified citation for each source, is in [research/SPEC.md](research/SPEC.md).

Phase 0 is complete. The repo follows the layout in plan.md, every dependency is pinned, all 3 candidate models load under those pins, the external evaluation data downloads and runs, a Modal account is open with a $30 monthly cap, and the spend and decision logs have started (steps 0.1 to 0.6). Phase 1 is built: one command writes 480 database designs, fills each 5 times (2,400 SQLite files), and writes 13,440 labeled questions, 71% answerable and 29% to decline (steps 1.1 to 1.7). Code folders for later phases hold stubs that name the plan step each file implements. Training has not started, and no money has been spent.

## Setup

I pinned every dependency in one `pyproject.toml` and one `uv.lock`, so the laptop and the cloud GPU run identical versions of all 215 packages. The training stack is TRL 1.17.1, vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, and PEFT 0.21.2. vLLM 0.32.0 is the newest release TRL 1.17.1 accepts; it fixes torch at 2.13.0 and caps transformers below 5.20, and its own dependencies cap numpy below 2.4.

```bash
uv sync                          # laptop: data generation, checker, calibration, analysis
uv sync --frozen --extra train   # cloud GPU: adds TRL, vLLM, torch, transformers, PEFT
uv run python -m pytest                   # runs the tests (works even where Windows blocks pytest.exe)
uv run ruff check . && uv run ruff format .   # style check, then auto-format
uv run python data/download_external.py   # BIRD dev and TrustSQL, about 470 MB
uv run python data/check_external.py      # recount and rerun them; a few minutes
uv run python -m data.generator.build      # all of Phase 1: designs, filled copies, questions; under a minute
uv run python -m data.make_splits          # step 3.1: whole topics to splits; writes data/splits/splits.json
```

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

## Codebase map

Files marked *stub* hold only a docstring naming the plan step that fills them in. Everything else runs today.

```
abstain-sql/
  README.md                  # this file
  plan.md                    # 14 phases with checkboxes, gates, reward table, open decisions
  pyproject.toml             # pinned dependencies; the "train" extra adds the GPU stack
  uv.lock                    # exact versions of all 215 packages, laptop and GPU alike
  .gitattributes             # Unix line endings for every text file
  .github/workflows/ci.yml   # on every push and PR to main: ruff check, ruff format --check, pytest, on Linux and Windows
  research/
    REPORT.md                # findings, novelty table, cost model
    SPEC.md                  # every experiment choice: what I picked, why, and the papers behind it
    notes/                   # 7 raw research notes behind the report
  data/
    download_external.py     # fetches BIRD dev and TrustSQL, checks pinned fingerprints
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
      README.md              # the pipeline, and the exact format of copies and question records
    make_splits.py           # whole topics to train / dev / calibration / test; holds out one family, energy by default (step 3.1)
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
    inspect_models.py        # checks the 3 candidate models; writes results/models.md
    reward.py                # stub: the abstention reward (step 4.1)
    grpo_train.py            # stub: GRPO training with vLLM and LoRA (step 4.3)
    configs/                 # empty: one YAML per training run (step 4.3)
  infra/
    modal_app.py             # runs the generator on a Modal GPU and copies outputs back (steps 3.2, 4.6)
    README.md                # setup, commands, and cost of a cloud run
  calib/
    signals.py               # stub: confidence signals (step 8.1)
    ltt.py                   # stub: Learn-then-Test certification (steps 8.2-8.3)
  eval/
    generate.py              # runs a model with vLLM on a split; one row per answer with its log-probability (steps 3.2, 7.4)
    grade.py                 # grades saved answers with the judge; writes the zero-shot report (steps 3.2-3.3)
    metrics.py               # accuracy, coverage, selective risk, risk-coverage curve, AURC, E-AURC, RS(c) (step 11.1)
    baselines.py             # stub: prompted, self-consistency, frontier baselines (Phase 10)
    bootstrap.py             # percentile intervals over questions, over seeds and questions, and paired (step 12.1)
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
    test_infra.py            # the cloud runner's upload bundle and commands
    test_checker.py          # trap queries that match on 1 copy by luck; the judge rejects every one
    test_answer.py           # the answer reader's rules, plan 4.2's edge cases, and its speed
    test_metrics.py          # hand-worked metric values: ties, declining everything, the RS = 50 floor, bad input
    test_bootstrap.py        # intervals contain a known value, repeat under a seed, pair models correctly
  experiments/
    README.md                # index: one question per experiment, its result, and the choice it informs
    copies/                  # are 5 filled copies enough? scripts, raw numbers, write-up
  results/
    models.md                # the 3 models: architecture, vocabulary, license, thinking switch
    external_data.md         # BIRD and TrustSQL breakdown, gold-query runs, checker rules
    external_check.json      # the raw numbers behind external_data.md, from check_external.py
    checker_speed.md         # checker speed: about 2,800 completions per second with 8 workers on the laptop
    checker_selfcheck.json   # the judge on the full build: 9,600 of 9,600 gold pass, every caught planted mistake rejected
    answer_audit.md          # do questions and gold answers match? 200 of 200 blind, 0 of 92 wrong
    audit/                   # the audit's inputs, the blind writers' SQL, and the verdicts
    spend.md                 # every dollar against the $30-50 budget; caps
    decisions.md             # open decisions D1-D9, plus choices already settled
  runs/                      # gitignored: checkpoints and logs (Phase 5 on)
```
