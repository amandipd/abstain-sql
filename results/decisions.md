# Decision log

Every choice the write-up must justify goes here, dated, with the reason. The 13 open decisions are D1 and D3 to D9, from the table in [plan.md](../archive/plan.md#open-decisions), and D10 to D14, added 2026-12-13. Each has a default, so no step waits on one; when a decision is settled, its entry moves to "Settled so far" with the date, the choice, and why, and keeps its ID in the heading. D2 is settled.

## Open decisions

### D1: Reward for declining a question that should be declined

- **Default:** +1, so the training reward equals TrustSQL's Reliability Score, RS(c), question by question. The alternative is the original brief's literal 0.
- **Settled at:** step 4.1.
- **Status:** open.

### D3: Which confidence signal decides when to answer

- **Default:** whichever candidate gives the lowest AURC on the dev split. AURC is the area under the risk–coverage curve, one number for the whole trade-off between answering more and erring less; lower is better. The candidates are the answer's log-probability (how likely the model found its own answer), summed or divided by length, and agreement across 5 sampled answers.
- **Settled at:** step 8.1.
- **Status:** open.

### D4: Whether to give the model BIRD's hints

- **Default:** match whatever setting the published small-model scores used.
- **Settled at:** step 11.2.
- **Note:** the BIRD team says it will remove these hints in favor of an interactive track (see `results/external_data.md`).
- **Status:** open.

### D5: Qwen3.5-2B or SmolLM3-3B as the main model

- **Default:** Qwen3.5-2B, if the smoke test passes cleanly.
- **Settled at:** step 5.5.
- **Status:** open.

### D6: Training run length, 300 or 500 steps

- **Default:** 300; 500 if the reward is still flat at step 300.
- **Settled at:** step 6.3.
- **Status:** open.

### D7: License for the synthetic data

- **Default:** a permissive license, unless Spider or BIRD content forces CC BY-SA's share-alike terms.
- **Settled at:** step 14.4.
- **Status:** open.

### D8: Which BIRD dev version to report

- **Default:** both. The original allows comparison with published scores; the 2025-11-06 cleaned version, which rewrites 451 of 1,534 gold queries, is the more accurate number.
- **Settled at:** step 11.2.
- **Status:** open.

### D9: Rotate the held-out family

- **Default:** hold out energy and natural resources only. If the budget allows after the smoke test, train about 5 extra decline-trained models at c = 1, each with a different family held out, to check that energy's result is not a fluke: about $12 at the central estimate of $2.45 per run.
- **Settled at:** step 5.4, once the smoke test has measured real cost.
- **If skipped:** the write-up states that the held-out result rests on 1 family.
- **Status:** open.

### D10: Each hill-climbing round retrains from the last checkpoint, or from scratch

- **Default:** from the last checkpoint, the saved model the previous round ended with. It is the cheaper option, since each round builds on the last rather than repeating it. The rounds-versus-no-rounds ablation (the comparison that removes one ingredient) then gets a no-rounds run with the same total training steps, so extra training alone cannot explain a gain.
- **The trade-off:** from scratch, each round's gain comes from its new data alone and every round costs the same; from the checkpoint, later rounds carry more total training, and the model can forget what earlier rounds taught it.
- **Settled at:** hill-climbing round 1.
- **Status:** open.

### D11: Which frontier models, and how they are prompted

- **Default:** 3 frontier models (the largest closed models from the major labs): one Claude model (Opus 5.5 or Sonnet 5.5), one GPT-6 model, and Gemini 3.1 Pro. Each is prompted normally and also told to check the question for flaws before answering, with reasoning off, through each provider's batch API (requests run in bulk rather than instantly, at half price). Confidence comes from answer agreement over 5 samples and from the model's stated confidence, because Claude and Gemini give no log-probabilities (how likely the model found each word it wrote). They run on the test split and the outside benchmarks only, to control cost: about $8 to $20 per model per pass on 2,240 questions (estimate).
- **Confirmed 2026-12-13:** all 3 models stay, accepting about $24 to $60 of cash for one pass over the test split (estimate), rather than capping at 2 to keep cash near $50.
- **Open within it:** Opus or Sonnet; which GPT-6 model; whether the 5-sample agreement runs on every question, since it multiplies a pass's cost by up to 5; whether one reasoning-on pass is worth its cost, given AbstentionBench's finding that reasoning training cuts abstention by about 24%.
- **Settled at:** before the first frontier API batch.
- **Status:** open.

### D12: Whether to add a NULL-aware question tier

- **Default:** no such tier yet. NULL is SQL's empty value; a NULL-aware question is one whose right answer depends on handling it, as when `COUNT(column)` skips empty cells that `COUNT(*)` counts. The filler writes no NULLs today, so the tier first needs the filler to write them, then every keep rule and planted-mistake check rerun on the new copies.
- **Settled at:** after hill-climbing round 1, if its failure breakdown points there.
- **Status:** open.

### D13: A difficulty filter per size, or the 2B's filter for every size

- **Default:** each size samples its own 8 answers per question and keeps the questions it solves some but not all of the time, because a question the 4B always solves teaches it nothing. About $1 of Modal credit per size (estimate).
- **Settled at:** plan step 7A.
- **Status:** settled 2026-12-19: each size filters for itself (see below).

### D14: The main c

- **Default:** c = 1, the middle penalty, gets the 3 seeds and the 0.8B and 4B runs, unless round 0 shows it gives no learning signal.
- **Settled at:** plan step 7.1.
- **Status:** settled 2026-12-19: c = 1 (see below).

## Settled so far

Newest entries sit near the top. A decision from the plan's table keeps its ID in the heading; the rest sit outside the table.

### The outside test: what counts, and what I leave alone (2026-12-22)

Set before any model of mine answered an outside question. The evidence is in [outside_test.md](outside_test.md), the steps in [plan.md](../plan.md), which replaces the plan in the next entry.

- **Pass mark:** all 3 repeats of the trained 4B beat the untrained 4B on TrustSQL's early test by more than luck, and none does worse on ABISS by more than luck, at c = 1, with sample values and house rules shown, under my strict score.
- **No question is dropped.** 100 checked questions gave 1 debatable label and about 2 wrong official queries in 51. I report those rates beside the scores.
- **Lucky passes stay in.** On the extra copies, 10% to 15% of planted mistakes on TrustSQL still pass. Deleting rows cannot expose the rest, and every model faces the same grader.
- **Copies where the official query returns nothing, 0 or a missing value do not count.** Counting them would catch more, but it could fail a right query that says "none" another way.

### Cut the plan down to one claim (2026-12-22)

- **Choice:** build the paper on one claim: rewarding "I don't know" teaches small models to decline, the gain comes from more training rather than aimed questions, and it stops at questions whose plain word fits 2 columns. The runs left are the 2 baselines, TrustSQL's real databases, a reworded-prompt check and the final frontier test: about $45, down from $51.
- **Why:** about $23 of the $97 of GPU time went to side questions that mostly came back "no difference", while the tests a skeptical reader asks for first had not run.
- **Cut:** the 2B penalty seeds (7A.8) and longer 2B training. **On hold:** the 4B supervised warm-up, about $8, until the baselines are in.
- **Order:** the baselines run first, because a tie with reward training would change the claim. Costs and the rule for reading them: `results/remaining_plan.md`.

### The conclusive experiment: one recipe on 3 sizes, the depth on the 2B (2026-12-19)

Round 0 ran on the 2B, 4B and 9B, 1 seed each. On the 2,240 dev questions at c = 1 the 4B went from 64.4 to 84.3 and the 9B from 87.0 to 86.7; the 2B's round 1 added 4.1 points over its round 0. I chose the full plan in plan Phase 7A (about $63 of GPU time) over a $24 fallback. The main result runs on the 2B, 4B and 9B with one shared recipe, 3 seeds each where the budget allows; the controls and ablations run on the 2B; the 9B's round 0 is redone with harder questions and no always-right anchors, because 75% of its training groups had zero reward variance. The 0.8B drops out. This follows what published work does: SQL-R1, Reasoning-SQL and Arctic-Text2SQL-R1 train 3 sizes with one recipe, and Meta's RL scaling study and TruthRL run their ablations on one size. Sources and costs: `reports/Next experiment across model sizes.md`.

### D13 (settled 2026-12-19): each size filters for itself

Every published method measures difficulty on the model being trained (DAPO, Polaris, SwS). A fair size comparison shares the question generator, the 1-to-7-of-8 band and the step budget, and each model keeps its own subset; the kept counts are reported. Handing one size questions filtered for another, or padding a thin filter with always-right questions as round 0 did for the 9B, leaves most groups with no learning signal.

### D14 (settled 2026-12-19): the main c is 1

Round 0 gave signal at c = 1 for every size. The 2B trained at c = 0.5 scores within about 1 point of the c = 1 model at either evaluation penalty (60.4 against 60.9 at c = 0.5; 50.7 against 51.8 at c = 1), so c = 1 keeps the seeds and the larger sizes, and 2 seeds at c = 0.5 (plan step 7A.8) test whether the training penalty matters at all.

### An extra column the gold query computes no longer fails (2026-12-17)

- **Choice:** rule 3 of the judge (`checker/testsuite.py`) still requires the same number of columns, with one narrow exception. A prediction may carry an extra column only when it holds a value the gold query itself computes in its outer `ORDER BY`, `GROUP BY`, or `HAVING`. "Which insurance type is most common?" may come back as the type and its count, because the gold query ranks by that count. Any other extra column still fails, such as a second date column, so a model still cannot hedge between 2 readings of a question by returning both columns. `support_sql` builds the gold query with those expressions added to its SELECT list; the prediction must equal that result cut down to the gold columns plus some of the added ones, under one column choice and order on every copy. A `DISTINCT`, compound, or `WITH` gold query keeps the strict rule. A verdict passed through the exception carries the reason `match_extra_columns`.
- **Why:** a failure analysis of the round-0 trained 2B found that 140 of its 259 wrong answers on the 2,240 dev questions were the gold answer plus extra columns, mostly the count or value it sorted by. The SQL in those answers was right; the strict rule failed them for showing the number behind the answer. Under the new rule 108 of the 140 pass. The trained 2B's reliability at c = 1 (TrustSQL's RS(c): +1 for a right answer or a right decline, −c for a wrong answer, averaged per question and times 100) rises from 42.1 under the strict rule to 51.8.
- **Rejected:**
  - Keeping the strict rule: it scored 108 right answers as wrong, about 2 in 5 of the 2B's errors, so the failure breakdown and the reward punished a formatting habit rather than wrong SQL.
  - Allowing any extra column, the rule of Spider 2.0 and of relaxed equivalence (a published lenient rule that passes an answer when every gold column is matched by some predicted column): the reward uses the same grader, so training would learn to hedge by returning one column per reading of a question.
- **Strict numbers kept:** `eval/grade.py`'s summaries also report `rs_strict`, `execution_accuracy_strict`, and `correct_extra_columns`, the count of answers right only through the exception. Spider's test suite and BIRD require exact columns, so a comparison with them uses the strict numbers; Spider 2.0 and relaxed equivalence allow extra columns.
- **Training:** `train/reward.py` calls `eval/grade.py`'s `Grader`, so the reward changes too, from round 1 on. Every round-0 training run used the strict rule, so round 0 and round 1 differ in their reward as well as their data.
- **Cost:** $0. The grader runs 1 extra gold query per question whose gold sorts, groups, or filters groups, once, and caches it.

### Research question: hill-climb small models on reliability, against frontier models (2026-12-13)

- **Choice:** the project asks how far reward training can push a small open model's reliability on text-to-SQL (turning a question into a database query), and whether it can beat frontier models (GPT, Claude, Gemini, the largest closed models from the major labs) there. Reliability is TrustSQL's Reliability Score, RS(c): +1 for a right answer or a right decline, −c for a wrong answer. The training method is GRPO (group relative policy optimization), which samples 8 answers per question and pushes the model toward the better ones in each group. I train Qwen3.5 0.8B, 2B (the main model), and 4B in hill-climbing rounds: train, evaluate on dev, sort the failures by template and kind, add harder template families aimed at them, and retrain, for up to 3 rounds. The headline chart plots RS(c) across rounds for the 3 sizes against flat lines for the frontier models and for declining everything, at several c; the trained models must beat both. The Learn-then-Test certificate (a bound on the error rate, certified from a calibration set) and the topic-shift test stay, as the final check on the trained models rather than the headline.
- **Why:**
  - Cost. I cannot afford to train large models; a 2B run costs about $2.45 at the plan's central estimate.
  - Closed fine-tuning is going away. OpenAI's self-serve fine-tuning closes on 15 Dec 2026, Claude offers none, and Gemini's is only a preview. The strongest closed models also give no log-probabilities (how likely the model found each word it wrote), which the certificate needs. A small open model is the only kind I can both train and certify.
  - Plain SQL accuracy is a race the labs lead with large models (ReViSQL at 235B parameters, Arctic-Text2SQL-R1). Reliability with declining is where frontier models are weak: on PremiseSQL they catch only 26% to 49% of flawed questions by default, AbstentionBench finds that reasoning training cuts abstention by about 24%, and no 2026 frontier model has published RS(c) numbers.
  - The step 3.2 test drive (50 dev questions, thinking off) shows room at the bottom of the ladder and little at the top. Right answers on answerable questions: 47% for the 0.8B, 56% for the 2B, 94% for the 4B, 94% for the 9B. Right declines: 7%, 7%, 71%, and 100%. The 2B has room on both; the 9B sits near the ceiling of the current data (`results/zero_shot_test_drive.md`).
- **Rejected:**
  - Fine-tuning frontier models instead. OpenAI's self-serve fine-tuning closes on 15 Dec 2026, there is no Claude fine-tuning, and Gemini's is a preview; none would give the log-probabilities the certificate needs.
  - Training large open models, 27B to 2.8 trillion parameters. The 1 to 2.8 trillion models train only through a hosted service such as Tinker, at about $100 to $620 a run, and each needs a rewritten training loop and several servers just to run the result. On my Modal setup the ceiling is about 35B: the dense Qwen3.5-27B costs about $10 to $30 a run, and the 35B-A3B (35B parameters, 3B active per word) about $15 to $35 (`reports/Open weight frontier models.md`). Across rounds and seeds that is several times the budget. The 27B returns as an optional extension only if a compute grant arrives.
  - Hill-climbing on plain accuracy. It enters the race the labs already lead, and it ignores the declining that RS(c) rewards.
- **Cost:** the $30–50 cash target stands as the core. This adds training for the 0.8B and 4B, extra 2B seeds (repeats of a run with different randomness), and about $24 to $60 for one test-split pass of 3 frontier models through the API (estimates; `results/spend.md`). Most GPU time should fall within Modal's $30 monthly credit. Every cloud session and every API batch still needs an explicit go-ahead and a spend-log line.
- **Revisit:**
  - After round 1: if the harder families do not raise the 2B's RS(c) on dev over round 0, I rethink the rounds before paying for rounds 2 and 3.
  - At gate G5 (the novelty check), which reruns before submission. The group behind "Know When to Abstain" (arXiv 2611.31190) and FINCH 2.0 (arXiv 2612.14463) has 2 ICLR 2027 submissions, and training a model is their natural next step, so I post an arXiv preprint as soon as round 1 beats the baselines. RLEC, another ICLR 2027 submission, argues a fixed penalty is the wrong knob, so the paper must justify sweeping c.

### D2 (settled 2026-12-13): thinking off, JSON answer only, for every trained model

- **Choice:** the 0.8B, 2B, and 4B train and are evaluated with thinking off: the model writes the JSON answer with no reasoning before it. This replaces the default, which allowed reasoning capped by the length limit.
- **Why:** on 50 dev questions, the untrained 2B with thinking on never finished reasoning inside 1,024 tokens (the word pieces a model reads and writes). At 4,096 tokens it still ran out of room on 78% of questions and got 22% of answerable questions right, against 56% with thinking off, while using about 29 times the tokens (`results/zero_shot_test_drive.md`). GRPO samples 8 answers per question, so 29 times the tokens would raise the cost of every training step many times over. The 4B and 9B finish thinking in about 270 tokens, but one setting across the ladder keeps size the only thing that changes between models.
- **Rejected:** thinking on with a larger cap for the 2B, which costs about 29 times the tokens for a lower score; thinking on for the 4B only, which would make size and thinking change together.
- **Cost:** $0; it shortens every sampled answer.
- **Revisit:** only as a separate 4B arm, if budget allows after the main runs. The main runs stay JSON-only.

### Library fixes before training (2026-12-13)

- **Choice:** upgrade TRL, the training library, from 1.17.1 to 1.19.x, and PEFT, the library that trains LoRA adapters (small add-on weights trained in place of the whole model), from 0.21.2 to 0.22. Merge each LoRA adapter into the model's weights before evaluating with vLLM, the engine that generates answers fast; or upgrade vLLM, if TRL 1.19.x accepts a version with the fix.
- **Why:** TRL merges the adapter into the weights to hand them to vLLM during training, then takes it out again; TRL issue #7423 shows this round trip drifts the frozen weights, the ones training should leave alone. vLLM 0.32.0 silently ignores LoRA adapters on dense Qwen3.5 models (issue #49354, fixed after 0.32.1rc0), so it would score the untrained model while I report it as trained, with no error to warn me.
- **Rejected:** staying on the 2026-11-04 pins, which carry both bugs.
- **Cost:** a new lock file, and a check that the new pins still fit together: the vLLM range TRL accepts, torch, and transformers.
- **Status:** applied on 2026-12-14. `pyproject.toml` now pins TRL 1.19.0 and PEFT 0.22.0; the lock resolves with vLLM 0.32.0, torch 2.13.0, and transformers 5.19.0 unchanged, since TRL 1.19.0 accepts vLLM from 0.23 up to 0.35. Both import on the laptop. `train/merge.py` merges every adapter before evaluation, and `infra/modal_app.py` runs the merge in the container before generation; the dry-run adapter merged and answered 20 dev questions. vLLM 0.33.0 and 0.34.0 now exist inside TRL's range; moving to one would change the engine the "before" scores ran on, so I keep 0.32.0 and merge instead.
- **Also (2026-12-14):** plan step 4.7's dry run moved from the laptop to a Modal L4, because Windows Application Control blocks a pyarrow file that TRL's GRPO trainer imports; the laptop still runs every test, which never import the trainer.

### Exact versions for the training stack (2026-11-04)

- **Choice:** TRL 1.17.1, vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, PEFT 0.21.2, with every other package pinned in `uv.lock`.
- **Why:** vLLM 0.32.0 is the newest release TRL 1.17.1 accepts, and it fixes torch and caps transformers. One lock for the laptop and the GPU keeps runs comparable.
- **Superseded in part (2026-12-14):** TRL is now 1.19.0 and PEFT 0.22.0; see "Library fixes before training" above.

### Set the thinking switch explicitly (2026-11-04)

- **Choice:** every model's thinking mode is set on purpose, the same way in training and evaluation, never left at its default.
- **Why:** the defaults disagree. SmolLM3-3B thinks by default; Qwen3.5-2B and Gemma 4 E2B do not (`results/models.md`).

### Modal only for now; RunPod later (2026-11-08)

- **Choice:** open only a Modal account in Phase 0, with a $30 monthly Workspace budget. Open RunPod when the training runs need it.
- **Why:** Modal's $30 monthly credit may pay for the early GPU work outright, and a second account adds nothing until the 8-run matrix. RunPod stays the backup, and the cheaper option if the RTX 4090 fits the model.

### Modal's Starter credit very likely covers GPU compute (2026-11-08)

- **Finding:** the dashboard's Overview page says "Starter plan with $30.00 included compute credits per month", and the $30.00 credit and the $30 workspace usage limit draw from the same pool, both at $0.00 used. GPU time is compute, so the credit very likely covers it, but no page states that for the Starter credit.
- **Status:** UNVERIFIED until the first GPU job's bill shows $0 in charges.
- **Correction:** an earlier version of this entry cited the Credits tab's sentence "These credits can be used towards GPU compute" as direct confirmation. That sentence describes a separate program, free credits that startups and academics apply for, not the Starter credit.
- **Why it matters:** if it holds, the smoke test (Phase 5) and early runs cost $0 out of pocket, up to $30 of credit per month.

### Schema families and topics (2026-11-08)

- **Choice:** 5 families of 5 topics each, 25 topics in all, saved in `data/generator/families.yaml`: healthcare; finance; logistics and transport; retail and consumer; energy and natural resources. Topic names come from Gretel's 100-topic list ([gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), Apache 2.0), used as a variety checklist only.
- **Why 5 × 5:** 5 families give the Phase 9 shift experiment 20 ordered calibrate-on-A, test-on-B pairs, and leave 3 or 4 families to train on if 1 or 2 are held out. 5 topics per family give each family variety inside it, while capping step 1.2 at about 25 hand-built templates.
- **Why these families:** each differs from the others in vocabulary and table shapes, has at least 5 Gretel topics, supports every query shape in step 1.4, and supports the decline categories in step 1.5. Energy and natural resources resembles no external test database, which makes it the natural candidate to hold out. Media and entertainment, and public sector and education, were the runners-up.
- **Why these topics:** each family's topics cover different sub-areas. 18 topics were dropped as near-duplicates or as straddling 2 families; the file lists each with its reason.

### One frozen prompt for training; prompt checks around it (2026-11-25)

- **Choice:** every training run and every evaluation of a trained model uses one prompt (`data/generator/prompt.py`), frozen after step 3.2's trial run. Prompts vary in only 2 places: the prompted baselines get 2 or 3 wordings each, keeping the best on the dev split (step 10.5), and the trained model is re-tested on 2 reworded prompts (step 11.4).
- **Why:** the experiment compares training methods, so the prompt must not change alongside them, or a result could come from either. Reinforcement learning adapts the model to its training prompt, so the exact wording matters far less after training than before it; untrained and frontier baselines, by contrast, live or die by their prompt, and a weak one would make them look unfairly bad. The reworded-prompt check shows whether the result depends on exact wording.
- **Rule:** every prompt choice is made on the dev split, never on calibration or test data, so the guarantee and the reported numbers stay honest.

### How Phase 1 builds its questions (2026-11-24)

- **Filled copies:** 5 per schema, columns filled independently. Rows can contradict each other (a booking's total is not tied to its nights); correctness never depends on realism, because every gold answer comes from running its query on the copies.
- **Answerable questions:** literal values come from the schema (category lists, the middle of number ranges, years inside date ranges), never from one copy, so a question means the same on every copy. A gold query is kept only if it returns rows on all 5 copies, is not a lone 0 or NULL, and, for top-N questions, has no tie touching its first N+1 values. Joins through 2 links to the same table, and counts per year, are skipped for now: the year can come back as text or a number, which a strict checker could misjudge.
- **The mix:** every answerable question is kept, plus at most 3 declines per 7, taken in turn from the 3 kinds starting with a different kind in each schema: 71.4% answerable overall. Rounding up would give 9 declines per 20 and drop the share to 69%, below the plan's 70% floor.
- **Fixes from the independent review:** every WHERE and HAVING condition must change the answer on at least 2 of the 5 copies when removed, so a model that ignores a condition cannot be scored correct (411 of 6,841 conditions failed this before the fix, 0 after); cutoffs on year columns are round decades or centuries; decline questions no longer assert unchecked facts about the data ("Why are X higher?" became "Why does X vary?").
- **Requirement this sets for Phase 2:** the checker must compare decimal results at 4 decimal places or finer, because the build's condition check compares at 4; coarser rounding could blur differences the build relies on.
- **Requirements this sets for Phase 4:** the reward parser must treat a missing `"abstain"` field as false, since the accuracy-only baseline's answer format has only `"sql"`; and if SmolLM3-3B is used, its chat template's date must be pinned, because it writes today's date into every prompt and would make training and evaluation prompts differ.

### Scale up to 60 topics and 480 designs (2026-11-24)

- **Choice:** 6 families of 10 topics (60 topics, up from 25), with media and entertainment as the sixth family; 8 designs per topic (480, up from 50); every table list must allow at least 20 distinct designs; 5 filled copies per design kept. Calibration and test sets aim for 2,000 to 3,000 questions each.
- **Why:** designs from one topic share its table list, so they are near-relatives. An honest test keeps whole topics out of training (plan step 3.1 now splits by topic, not by schema), which makes the number of topics, not designs or questions, the real sample size; 25 topics split 4 ways left about 5 for testing. More data adds no training cost (a run draws 2,400 questions whatever the pool), and testing on more questions adds only a few dollars. The 20-design floor matters because a counter found some table lists allowed as few as 6 distinct designs (fashion retail), which would have made 8 designs per topic impossible.
- **Cost:** time to write 35 new table lists and deepen 8 shallow ones; $0 more in training.
- **Sources of new topics:** 12 come from Gretel's unused topics; 23 are added beyond Gretel's list where a family had too few distinct topics left, marked `source: added` in `data/generator/families.yaml`. Gyms join retail as "fitness clubs", run as membership businesses, though Gretel's broader "fitness industry" stays dropped for straddling healthcare.

### Schemas from hand-written templates, version 0 (2026-11-08)

- **Choice:** generate schemas from 25 hand-written templates, one per topic, rather than having an LLM design them (the plan's version 1).
- **Why:** templates are free, deterministic, and contamination-free, and they give every column a role (category, number, date, name, link) that steps 1.3 to 1.5 need for filling data, writing questions, and removing columns. Variety comes from sampling 3 to 8 of each topic's 9 to 11 tables and from synonyms for table and column names; the 2 schemas per topic always use different table sets.
- **Checks:** reviewing the first 10 schemas turned up a sampling bias against 3- and 4-table schemas and 2 mismatched name pairs, all fixed. A scripted scan of all 50 schemas for column names that match a table's unused synonym flagged 40 spots, nearly all normal usage ("appointments.visit_date"); 1 odd case was fixed.
- **Revisit:** move to version 1 if the model's zero-shot results in step 3.2 suggest these schemas are too easy or too uniform.

### A model-size ladder: Qwen3.5 0.8B, 2B, 4B, and 9B (2026-12-11)

- **Choice:** Qwen3.5-2B stays the main model, and 3 more sizes of the same family join it: 0.8B, 4B, and 9B parameters (the numbers a model adjusts in training). All 4 sizes take the step 3.2 test drive and the step 3.3 "before" score. After the 2B passes gate G3 (no reward hacking), each extra size gets 2 training runs: the accuracy-only baseline and c = 1, 1 seed each.
- **Why:** the 4 sizes come from one recipe (Qwen3.5 Small, released 2026-03-02), so size is the only thing that changes. The ladder answers 2 questions the 2B alone cannot: does training to decline help small models more or less than bigger ones, and does the certified error bound hold at every size. The 2026-12-11 novelty check found no paper that trains abstention with RL across 3 or more sizes (`reports/Abstain SQL novelty check.md`).
- **Rejected:** full seeds and the whole c sweep at every size. That would multiply the matrix by 4.
- **Cost:** the test drives cost little; the 9B needs a 48 GB card (an L40S, about $1.99 an hour at Modal's list price) because its weights alone take about 20 GB. The 6 extra training runs cost about $35 at the plan's central estimate, scaled by model size, and up to about $70 if runs are twice as slow; the user agreed to raise the budget for this. The smoke test (step 5.4) replaces these estimates.
- **Revisit:** at step 5.4, with measured cost; and after gate G3, before any extra-size training.
- **Changed (2026-12-13):** the 9B is now an untrained reference only; I train the 0.8B, 2B, and 4B. The step 3.2 test drive put the 9B near the ceiling of the current data: it got 94% of answerable questions right and declined 100% of the questions it should decline, so training it would show little, and its L40S runs were the costliest on the ladder, about $22 of the $35 estimate above. The 0.8B and 4B now go through the hill-climbing rounds at 1 seed each, in place of the 2 fixed runs above (see "Research question" at the top of this list).
- **New evidence (2026-12-14), not yet acted on:** on the rebuilt questions the 9B is no longer at the ceiling. On the 200-question subset it declines 87% of the questions it should, down from 98%, and 70% of vague ones, down from 100%; its reliability is 84 at c = 1 and 12 at c = 10, down from 95 and 73 (`results/before_scores.md`). Training it would now show something, at the L40S cost above. The choice stays as written until I revisit it at step 5.4.

### Splits: whole topics, energy held out (2026-12-11)

- **Choice:** the whole energy and natural resources family is held out of every split. Each of the other 5 families gives, by a seeded shuffle of its topics, 4 topics to train, 2 to dev, 2 to calibration, and 2 to test. Train has 20 topics and 4,480 questions (3,200 answerable); dev, calibration, and test have 10 topics and 2,240 questions each (1,600 answerable); the held-out family has 10 topics and 2,240 questions (1,600 answerable). `data/make_splits.py` writes the assignment to `data/splits/splits.json`, a small manifest in git: the held-out family, the seed, each split's topics, and its question counts by kind. `load_split(name)` returns a split's records from `data/instances/questions.jsonl`. Train questions are judged on copies 1 to 5 for the reward; calibration, test, and held-out questions are graded on each record's `eval_copies`, up to 20.
- **Why:** designs within a topic share a table list, so only whole topics keep near-relatives of test questions out of training. Energy is the family `families.yaml` marks as farthest from every outside test set (BIRD, TrustSQL), so holding it out serves 2 purposes at once: it is the held-out family for the Phase 9 shift experiment (calibrate on one family, test on another), and it tests a whole subject area the model never trained on. Splitting inside each family keeps every split's mix of families the same, so a difference between splits cannot come from a different subject mix. A run draws about 2,400 questions, so train's 4,480 is enough; calibration's 2,240 meets the plan's 2,000 to 3,000 target.
- **Rejected:** rotating the held-out family through all 6 families (leave-one-family-out, where each family takes a turn as the one held out). Each rotation needs its own trained models, about $118 more for the whole matrix at the central estimate of $2.45 per run (`results/spend.md`).
- **Cost:** $0. The held-out family is a command-line option (`--held-out <family>`), so a rotation costs only its training runs.
- **Revisit:** at step 5.4, decision D9. Once the smoke test measures real cost, about 5 extra c = 1 runs with other families held out (about $12 at the central estimate) would check that energy's result is not a fluke. If they are skipped, the write-up names the 1-family limit.

### 5 copies for the reward, 20 for grading (2026-12-11)

- **Choice:** the training reward judges answers on copies 1 to 5; calibration, test, and every reported number are judged on copies 1 to 20. Each answerable record's `eval_copies` lists the copies it is graded on: copies 1 to 5, plus each of copies 6 to 20 where the gold's answer is as well defined as on the first 5 (`data/generator/eval_copies.py`). `copies.question_paths(root, record, "train" or "eval")` returns the right files.
- **Why:** on 24,860 fresh wrong queries ([experiments/copies/](../archive/experiments/copies/)), 5 copies missed about 0.1% of the mistakes 20 copies caught for errors that change what a query computes, and 3.6% across every kind tried; the curve had not flattened at 5. The guarantee rests on the calibration and test grades, so they get the strictest judge; the reward tolerates a little noise and runs inside every training step, where 5 copies keep a judgement at about 2 ms.
- **Rejected:** 5 copies everywhere, which would certify reliability against a judge known to miss about 3.6% of mistakes; 10 or 20 everywhere, which would rerun Phase 1's keep rules on more copies and change the question set, for a reward that does not need it.
- **Cost:** 7,200 more SQLite files, about 4 times the disk of the training copies, rebuilt by the same command. Copies 6 to 20 carry none of Phase 1's other keep rules, such as the boundary check, so they add strength without being tuned to any planted mistake.
- **Revisit:** after the zero-shot run (step 3.2), rerun experiments/copies/twenty.py on the model's own answers; and consider the filler's blind spots the experiment found: parents with no children, values beside each round cutoff, and repeated rows.

### How the judge compares 2 results (2026-12-11)

- **Choice:** an answer earns +1 only if its result equals the gold result on all 5 copies, judged by `checker/testsuite.py`. 2 results are equal under 7 rules.
  1. Rows compare as a multiset, a bag of rows: order ignored, repeats counted.
  2. Order counts only when the gold query's outer level ends in `ORDER BY`, read from the query's structure (parenthesis depth, outside strings and comments), never by searching its text.
  3. Same number of columns; names and column order ignored; one column order must work on all 5 copies.
  4. Numbers compare by value, rounded to 4 decimal places, so 3 equals 3.0.
  5. Text never equals a number ('3' is not 3); text compares exactly, case included.
  6. NULL, SQL's empty value, equals NULL and nothing else.
  7. An error, a timeout, a refused query, or a result cut at the 10,000-row cap is wrong.
- **No LLM in the reward:** offline, an LLM may flag disagreements for me to decide, and a bounded formal checker (SpotIt or VeriEQL, which searches for a small database on which 2 queries differ) re-checks a sample of accepted answers to measure how many wrong answers the judge still pays for.
- **Why:** the paper's guarantee holds only relative to these rules. Each is as strict as it can be without failing a correct answer written another way, such as columns in a different order or a `* 1.0`. Spider's checker searches the gold text for "order by", which misfires when only a subquery sorts; rule 2 reads the structure instead. Rounding at 4 places meets the requirement the Phase 1 build set on 2026-11-24. LLM judges agree with human experts more than result matching does, but a reply opening with "Thought process:" fooled 70B-class judges 66.8 to 80.6% of the time, so as a reward they get gamed. The evidence is in `research/notes/result_comparison.md`.
- **Rejected:**
  - Set comparison, BIRD's rule and the one most RL rewards copy: it hides a missing or extra repeated row.
  - Extra columns allowed, Spider 2.0's rule: in RL a model could add columns to cover several readings of a question at once.
  - A float tolerance relative to size: rounding keeps the judge consistent with the build and keeps the multiset comparison one dictionary count.
  - A formal checker or an LLM inside the reward: the checker takes about a second per pair instead of about a millisecond, cannot read `LIMIT`, and times out on some SQL; the LLM can be gamed.
- **Revisit:** at step 11.2, for BIRD's and TrustSQL's quirks. BIRD's gold queries use `ORDER BY ... LIMIT` without Phase 1's tie check, so a correct answer that breaks a tie differently can be scored wrong, a false negative.
- **Changed (2026-12-17):** rule 3 now allows an extra column that holds a value the gold query computes in its outer `ORDER BY`, `GROUP BY`, or `HAVING`; see "An extra column the gold query computes no longer fails" above. The rejection of extra columns in general stands, and the grader still reports the strict numbers.

### How `checker/answer.py` reads a model's answer (2026-12-01)

- **Choice:** the plan's 3 rules (the last JSON object wins, abstain wins, anything else is unparsed and scores −c), plus 4 calls of my own.
  - The caller must say whether the completion starts inside a thinking block (`starts_in_thinking`). Qwen3.5-2B's prompt already ends with `<think>`, so its completions hold only `</think>`, and one cut off mid-thought holds no tag at all.
  - No fallback: if the final object is broken, the answer is unparsed, even when an earlier draft was valid.
  - An abstention must carry a string `reason`, though the string may be empty.
  - A key written twice, such as `abstain`, is unparsed.
- **Why:** without the first call, a draft JSON object inside cut-off reasoning would be scored as the answer. Without the second, a model could hide a bad final answer behind a good draft. The last 2 refuse output whose meaning JSON leaves open.
- **Revisit:** at step 4.1, when the reward is written; the required `reason` is the easiest to relax.

### Scoring conventions in `eval/metrics.py` (2026-12-01)

- **Choice:** 4 conventions the sources leave open or the plan words loosely.
  - AURC (one number for the whole risk-versus-coverage trade-off) is averaged over the questions the model answered, not over all N.
  - Questions with tied confidence enter the risk-coverage curve as one block.
  - The answered set at a cutoff is "not abstained and confidence at or above the cutoff".
  - The bootstrap across seeds re-draws one set of questions shared by every seed (Sellam et al.'s Multi-Bootstrap), not a separate set per seed.
- **Why:** dividing AURC by N would make declining everything score a perfect 0. Tie blocks make the result independent of input order. The inclusive cutoff lets coverage reach 100%, which Geifman et al.'s exact AURC sum needs. Every seed answers the same test questions, so separate re-draws per seed would make intervals about √(number of seeds) too narrow; plan step 13.1's literal wording stays available as `questions="per_seed"`.
- **Revisit:** at step 8.1. Tie blocks charge a coarse signal such as 5-sample agreement, which takes only 6 values, for coverage levels it cannot reach; averaging over random tie-breaks is the alternative. `calib/ltt.py` must use the same inclusive cutoff.

### Every boundary in a gold query must matter (2026-11-29)

- **Choice:** the filler plants every round cutoff a question can use, and puts about 30% of dates on January 1 or December 31; date windows run over whole years; the build drops any question where moving one boundary by one step (`>` for `>=`, `<` for `<=`, either end of a `BETWEEN`), or guessing a constant, still matches the gold on all 5 copies.
- **Why:** the answer audit found the 5-copy check caught only 900 of 3,985 planted boundary mistakes, so a model that wrote "at least" for "more than" would have been rewarded. After the change it catches all 3,797.
- **Exempt:** averages compared with a cutoff, and comparisons with a subquery. An average rarely lands exactly on a round cutoff and no planted row can put it there; requiring it would drop about 6 in 7 `having_avg` questions. `results/answer_audit.md` states the gap.
- **Cost:** the question mix shifts toward templates with no boundary (`date_range/cutoff_where` 227 to 167, `aggregate/distinct` 415 to 356); the totals and the spread across the 7 shapes stay the same.

### Keep TrustSQL's hospital-records portion (2026-11-04)

- **Choice:** evaluate on all 4 TrustSQL sources, EHRSQL included.
- **Why:** EHRSQL runs on a 94-patient MIMIC-IV demo database, which is open access, so no PhysioNet application is needed (`results/external_data.md`).
