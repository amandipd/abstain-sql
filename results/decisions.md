# Decision log

Every choice the write-up must justify goes here, dated, with the reason. The 8 open decisions come from the table in [plan.md](../plan.md#open-decisions). Each has a default, so no step waits on one; when a decision is settled, its entry gains the date, the choice, and why.

## Open decisions

### D1: Reward for declining a question that should be declined

- **Default:** +1, so the training reward equals TrustSQL's Reliability Score, RS(c), question by question. The alternative is the original brief's literal 0.
- **Settled at:** step 4.1.
- **Status:** open.

### D2: Reasoning before the JSON answer, or the JSON answer only

- **Default:** allow reasoning, capped by the length limit, and read the last JSON object.
- **Settled at:** step 4.1.
- **Evidence to gather first:** step 3.2's trial run, with thinking on and off. For Qwen3.5-2B, allowing reasoning means turning thinking on, which is where its looping risk lives.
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
- **Settled at:** step 13.4.
- **Status:** open.

### D8: Which BIRD dev version to report

- **Default:** both. The original allows comparison with published scores; the 2025-11-06 cleaned version, which rewrites 451 of 1,534 gold queries, is the more accurate number.
- **Settled at:** step 11.2.
- **Status:** open.

## Settled so far

These were settled during Phase 0 and sit outside the plan's table.

### Exact versions for the training stack (2026-11-04)

- **Choice:** TRL 1.17.1, vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, PEFT 0.21.2, with every other package pinned in `uv.lock`.
- **Why:** vLLM 0.32.0 is the newest release TRL 1.17.1 accepts, and it fixes torch and caps transformers. One lock for the laptop and the GPU keeps runs comparable.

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
- **Why:** dividing AURC by N would make declining everything score a perfect 0. Tie blocks make the result independent of input order. The inclusive cutoff lets coverage reach 100%, which Geifman et al.'s exact AURC sum needs. Every seed answers the same test questions, so separate re-draws per seed would make intervals about √(number of seeds) too narrow; plan step 12.1's literal wording stays available as `questions="per_seed"`.
- **Revisit:** at step 8.1. Tie blocks charge a coarse signal such as 5-sample agreement, which takes only 6 values, for coverage levels it cannot reach; averaging over random tie-breaks is the alternative. `calib/ltt.py` must use the same inclusive cutoff.

### Every boundary in a gold query must matter (2026-11-29)

- **Choice:** the filler plants every round cutoff a question can use, and puts about 30% of dates on January 1 or December 31; date windows run over whole years; the build drops any question where moving one boundary by one step (`>` for `>=`, `<` for `<=`, either end of a `BETWEEN`), or guessing a constant, still matches the gold on all 5 copies.
- **Why:** the answer audit found the 5-copy check caught only 900 of 3,985 planted boundary mistakes, so a model that wrote "at least" for "more than" would have been rewarded. After the change it catches all 3,797.
- **Exempt:** averages compared with a cutoff, and comparisons with a subquery. An average rarely lands exactly on a round cutoff and no planted row can put it there; requiring it would drop about 6 in 7 `having_avg` questions. `results/answer_audit.md` states the gap.
- **Cost:** the question mix shifts toward templates with no boundary (`date_range/cutoff_where` 227 to 167, `aggregate/distinct` 415 to 356); the totals and the spread across the 7 shapes stay the same.

### Keep TrustSQL's hospital-records portion (2026-11-04)

- **Choice:** evaluate on all 4 TrustSQL sources, EHRSQL included.
- **Why:** EHRSQL runs on a 94-patient MIMIC-IV demo database, which is open access, so no PhysioNet application is needed (`results/external_data.md`).
