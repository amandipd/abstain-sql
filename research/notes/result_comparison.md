# When do 2 query results count as the same? (plan step 2.2)

Research date: 2026-12-11. The question: how should the checker decide that a model's SQL and the gold SQL return the same answer, and can an LLM do that job? I looked at 3 families of answers: the comparison rules real text-to-SQL harnesses use, LLM judges, and formal equivalence checkers. The proposal at the end turns them into rules for `checker/testsuite.py`.

**Bottom line.** Keep the judge mechanical: run both queries on all 5 copies and compare the results with 7 written rules, strict enough that a careless answer cannot pass. An LLM agrees with human experts more often than plain result matching does, but as a training reward it gets gamed, so it stays out of the reward. Its place, and a formal checker's, is an offline audit that measures how often the 5-copy check still lets a wrong answer through.

## What our gold answers look like

I ran all 9,600 answerable gold queries on their 5 copies on 2026-12-11. The rules only need to handle what actually occurs.

| Property of the gold result | Questions | Share |
|---|---|---|
| Sorted (`ORDER BY`, always with `LIMIT`) | 1,377 | 14.3% |
| Holds a decimal on some copy | 1,679 | 17.5% |
| Holds a decimal with more than 4 places | 704 | 7.3% |
| Repeats a row on some copy | 225 | 2.3% |
| Holds an empty value (NULL) | 0 | 0% |
| Mixes number and text in one column | 0 | 0% |
| 1 column / 2 columns | 7,699 / 1,901 | 80% / 20% |

Phase 1 already guarantees every gold result has rows on every copy, top-N lists have no ties, and the answer differs between copies.

## Finding 1: the major harnesses disagree, and the common RL reward is the loosest

I read each harness's comparison code. "Multiset" means rows compare as a bag: order ignored, but a row that appears twice must appear twice.

| Harness | Row order | Repeated rows | Columns | Numbers |
|---|---|---|---|---|
| Spider test suite ([Zhong et al., 2020](https://github.com/taoyds/test-suite-sql-eval/blob/master/exec_eval.py)) | Counts only if the gold text contains "order by" | Counted (multiset) | Same count, any order | Exact; 3 equals 3.0, '3' does not |
| BIRD dev and Mini-Dev ([`evaluation_ex.py`](https://github.com/bird-bench/mini_dev/blob/main/evaluation/evaluation_ex.py)) | Ignored | Ignored (a set) | Same count, same order | Exact; 3 equals 3.0 |
| Spider 2.0 ([`evaluate.py`](https://github.com/xlang-ai/Spider2/blob/main/spider2-lite/evaluation_suite/evaluate.py)) | Ignored only if the question is flagged | Counted | Extra columns allowed, any order | Within 0.01 |
| TrustSQL ([`scoring_utils.py`](https://github.com/glee4810/TrustSQL/blob/master/scoring_utils.py)) | Ignored (rows sorted) | Counted | Same order | Rounded to 3 places; 3, 3.0, and '3' all equal |
| EHRSQL ([`evaluate.py`](https://github.com/glee4810/EHRSQL/blob/master/evaluate.py)) | Ignored | Counted, first 100 rows only | Same order | Compared as text; 3 does not equal 3.0 |

**RL rewards mostly copy BIRD's set rule.** The evaluation code of Arctic-Text2SQL-R1 ([`evaluate_bird.py`](https://github.com/snowflakedb/ArcticTraining/tree/main/projects/arctic_text2sql_r1)) and OmniSQL ([`evaluate_bird.py`](https://github.com/RUCKBReasoning/OmniSQL/blob/main/train_and_evaluate/evaluate_bird.py)), and the training rewards in SkyRL ([`bird_reward.py`](https://github.com/NovaSky-AI/SkyRL/blob/main/integrations/arctic_rl/envs/bird_reward.py), [`utils.py`](https://github.com/NovaSky-AI/SkyRL/blob/main/skyrl-gym/skyrl_gym/envs/sql/utils.py)), compare the 2 results as sets of rows on 1 database. Arctic's own training reward code was not in its repository, so its exact rule is UNVERIFIED. SQL-R1's reward ([`synsql.py`](https://github.com/IDEA-FinAI/SQL-R1/blob/main/verl/utils/reward_score/synsql.py)) reuses the Spider test-suite rule.

**Each loose rule has a measured cost.**

- Matching on 1 database: Spider's single-database accuracy accepted wrong queries 6.5% of the time on average across 21 models, and 11.0% on extra-hard questions (Zhong et al., Table 2).
- Detecting order by searching the gold text for "order by": ignoring order wrongly accepted 24 Spider test queries, about 1% ([Fundamental Challenges in Evaluating Text2SQL Solutions, 2025](https://arxiv.org/abs/2501.18197)).
- Set comparison: hides missing or extra repeated rows; FLEX's error analysis lists column order, extra columns, `LIMIT 1` hiding ties, and `COUNT(*)` against `COUNT(col)` with NULLs among the causes of wrong verdicts.
- Spider 2.0 sorts each column separately when order is ignored, so 2 tables whose rows are paired up differently can still match. Its fixed tolerance of 0.01 is loose for small values and strict for large ones.

**A published lenient definition exists for analysis.** "Relaxed equivalence" ([Floratou et al., CIDR 2024](https://www.cidrdb.org/cidr2024/papers/p74-floratou.pdf)) accepts extra columns: the same number of rows, every gold column matched by content to a different predicted column, and rows equal as multisets. It suits a leaderboard; it would be a loophole in a reward.

## Finding 2: LLM judges beat raw result matching offline, but break as a reward

An LLM judge reads the question, both queries, and often both results, and says whether they mean the same thing.

**They agree with experts more than result matching does.**

- FLEX ([Kim et al., 2024](https://arxiv.org/abs/2409.19014); NAACL 2025) put GPT-4o behind detailed criteria and re-scored 200 query pairs that 3 human experts had labeled. Plain execution accuracy agreed with the experts at Cohen's kappa 62.0 (a chance-corrected agreement score where 100 is perfect); FLEX reached 87.04, above the experts' agreement with each other (79.32). Re-scoring all 1,534 BIRD dev questions took under 20 minutes and about $6.
- LLM-SQL-Solver ([Zhao et al., 2023](https://arxiv.org/abs/2312.10321)) asked GPT-4o whether 2 queries are equivalent: about 81 to 89% accuracy, depending on prompting. On 70 hand-labeled text-to-SQL pairs, result matching agreed with human preference 40.0% of the time and GPT-4o 68.6 to 78.6%. The judges also hallucinated query results and missed duplicate rows and case sensitivity.

**Judge quality varies widely.** A production audit ([Liu et al., 2026](https://arxiv.org/abs/2609.30290)) found a small judge (gpt-4o-mini) agreed with humans at kappa 0.42 on a random sample and 0.04 on hard cases, flagging 77.1% of correct queries as wrong. Strong judges reached 0.63 to 0.72; 3 strong judges voting unanimously reached 0.79 and settled 89.7% of cases, with the rest sent to a person. A judge pipeline with majority voting ([Zeng et al., 2025](https://arxiv.org/abs/2506.09359)) was weakest exactly where a reward is most dangerous: its "these are not equivalent" calls had precision 0.64. Outside SQL, the best of 17 models reached 59.0% on code-equivalence questions in EquiBench ([Wei et al., 2025](https://arxiv.org/abs/2502.12466)).

**As an RL reward, a judge gets gamed.** One Token to Fool LLM-as-a-Judge ([Zhao et al., 2025](https://arxiv.org/abs/2507.08794)) found that a reply opening with "Thought process:" fooled 70B-class judges into a false "correct" 66.8 to 80.6% of the time on average, and GPT-4o up to 53.6%. In one RL run the policy collapsed into short openers the judge kept paying for. That evidence is from math, not SQL, but the mechanism is the same: the policy writes text the judge reads.

**Text-to-SQL RL has used judges only as side signals.** Reasoning-SQL ([Pourreza et al., 2025](https://arxiv.org/abs/2503.23157)) paid partial credit from an LLM judge only when execution was wrong; the judge alone added 0.26 points of accuracy over execution alone (68.90 to 69.16). Graph-Reward-SQL ([Weng et al., 2025](https://arxiv.org/abs/2505.12380)) found an LLM-based reward model the weakest of 3 reward signals at telling right from wrong pairs (area under the ROC curve 89.24 on Spider dev, against 96.37 for execution). GradeSQL ([Tritto et al., 2025](https://arxiv.org/abs/2509.01308)) uses a trained scorer to pick among sampled answers at test time, not as a training reward.

**Where an LLM does earn its place: flag, then a person decides.** FLEX re-scores after execution; the annotation-error audit of BIRD and Spider 2.0 ([Jin et al., 2026](https://arxiv.org/abs/2601.08778); PVLDB 19) used an o3-based agent to flag suspect gold queries and SQL experts to rule on them.

## Finding 3: formal checkers find what result matching misses, but cover too little SQL to be the reward

A formal checker reasons about every possible database, not just the ones on disk.

**Full provers cover too little.** Cosette ([Chu et al., CIDR 2017](https://cidrdb.org/cidr2017/papers/p51-chu-cidr17.pdf)), UDP ([Chu et al., 2018](https://arxiv.org/abs/1802.02229)), EQUITAS ([Zhou et al., VLDB 2019](https://faculty.cc.gatech.edu/~jarulraj/papers/2019.equitas.vldb.pdf)), SPES ([Zhou et al., ICDE 2022](https://par.nsf.gov/servlets/purl/10436871)), QED ([Wang et al., PVLDB 2024](https://www.vldb.org/pvldb/vol17/p3602-wang.pdf)), and SQLSolver ([Ding et al., SIGMOD 2024](https://ipads.sjtu.edu.cn/_media/publications/ding-sigmod24.pdf)) prove equivalence over all databases, but each drops something our queries use: NULLs, duplicate rows, `ORDER BY`, or SQL text input. Together the older tools handle under 2% of 20,000 real query pairs, by VeriEQL's count. A prover that cannot decide a pair cannot score it.

**Bounded checkers search for a counterexample instead.** VeriEQL ([He et al., OOPSLA 2024](https://arxiv.org/abs/2403.03193)) asks an SMT solver (a constraint solver) for a small database, at most K rows per table, on which the 2 queries differ. It covers NULLs, aggregates, `GROUP BY` and `HAVING`, `ORDER BY`, `DISTINCT`, joins, and uncorrelated subqueries, and settles 77% of 24,455 pairs, against under 2% for the best older tool, typically in under a second at K = 2. It does not support `LIMIT`, correlated subqueries, window functions, or (in the original) text and dates. Polygon ([Zhao et al., PLDI 2025](https://arxiv.org/abs/2504.06542)) refutes 5,497 pairs to VeriEQL's 3,177 with a median of 0.1 seconds.

**Applied to text-to-SQL, they show result matching overstates accuracy.** SpotIt ([Klopfenstein et al., ICLR 2026](https://arxiv.org/abs/2510.26840)) adds text and date support to VeriEQL and re-checks BIRD: reported accuracy drops by 11.3 to 14.2 points for 10 methods, and rankings change. In a hand check of 50 flagged pairs, though, only 26% were truly wrong predictions; the gold query was wrong more often. ReViSQL ([Zhu et al., 2026](https://arxiv.org/abs/2603.20004)) ran VeriEQL on answers whose result already matched the gold on BIRD's single database: on average 32.8% (28.8 to 38.4%) were not actually equivalent, and the rate did not fall as training went on. ReViSQL cut those rewards from 1 to 0.8 rather than to 0, because VeriEQL times out or rejects some SQL.

**Test suites are the practical middle.** Zhong et al.'s distilled test suites ([2020](https://arxiv.org/abs/2010.02840)) write about 94 "neighbor" queries per gold query (one constant, comparison, or clause changed), fuzz 1,000 databases, and keep the few that tell the neighbors apart. On Spider, single-database execution accuracy had a worst-case false-positive rate of 8%; the suite's verdicts were all correct in a 100-pair hand check. How the databases are chosen matters more than how many there are. A November 2026 study ([Rai et al.](https://arxiv.org/abs/2611.34363)) built exactly our design for GRPO: running each answer on a few hidden code-generated database copies and paying only if all match cut reward hacks from 54.1% to 1.9% of 1,302 audit questions, and rejected 0 of 2,847 correct queries. In its training comparison on a 3.35B model the 2 rewards disagreed on only 5 to 7% of rollouts, and one seed reversed the sign of the difference.

Our Phase 1 already does the neighbor-query step at build time: every gold query must change its answer when any condition is dropped or any boundary moves by one step, and the 5 copies catch 3,797 of 3,797 such planted mistakes ([results/answer_audit.md](../../archive/results/answer_audit.md)).


## Proposal for step 2.2

**No LLM in the reward.** The judge runs inside every training step and the policy learns from whatever it pays for. LLM judges are the signal most easily gamed (Finding 2), cost money per call, and give different answers on reruns; the plan's ground rule of no LLM judge stays. The 5-copy check is cheap (about 2,800 answers per second on the laptop), deterministic, and has direct evidence behind it as a GRPO reward (Rai et al., 2026).

**The comparison rules.** An answer earns +1 only if its result equals the gold result on all 5 copies, where 2 results are equal when:

| # | Rule | Why | How often it matters here |
|---|---|---|---|
| 1 | Rows compare as a multiset: order ignored, repeats counted | A set comparison accepts an answer that drops or adds repeated rows | 225 questions (2.3%) repeat a row |
| 2 | Order counts only when the gold query's outer level ends in `ORDER BY`, read from the template for our data and from a parse of the outer query for BIRD and TrustSQL, never by searching the text | Sorting is part of a "top N" answer and nothing else; Spider's text search misfires on subqueries | 1,377 questions (14.3%); Phase 1 guarantees no ties |
| 3 | Same number of columns; names ignored; column order ignored, as in Spider's test suite | A model may list "name, total" as "total, name"; an extra column must not be free | 1,901 questions (20%) return 2 columns |
| 4 | Numbers compare by value, rounded to 4 decimal places: 3 equals 3.0 (TrustSQL rounds to 3) | `COUNT` returns a whole number and `SUM(x) * 1.0` a decimal for the same quantity; Phase 1 compares at 4 places | 1,679 questions (17.5%) return decimals |
| 5 | Text never equals a number: '3' is not 3 (TrustSQL equates them); text compares exactly, case included | SQLite returns dates and `strftime` years as text; mixing would hide type errors | 0 gold results mix types |
| 6 | NULL equals NULL and nothing else | A model returning NULL where the gold says 0 is wrong | 0 gold results hold NULL |
| 7 | An error, a timeout, or a result cut at the 10,000-row cap is wrong | No gold result comes close to the cap | every question |

**Rejected.**

- **Set comparison** (BIRD's rule, and the reward in Arctic's evaluation, OmniSQL, and SkyRL): it hides duplicate-row errors.
- **Extra columns allowed** (Spider 2.0 and relaxed equivalence): fine for a leaderboard, but in RL a model could add columns to cover several readings at once.
- **A float tolerance relative to size:** rounding to 4 places keeps the check consistent with the build, and makes results hashable, so a multiset comparison stays one dictionary count.
- **VeriEQL or Polygon inside the reward,** ReViSQL's design: it adds a solver that takes about a second per pair instead of about a millisecond, it cannot read `LIMIT` (14.3% of our gold queries), and it times out on some SQL.

**Changed 2026-12-17: rule 3 gained one exception.** An extra column now passes when it holds a value the gold query itself computes in its outer `ORDER BY`, `GROUP BY`, or `HAVING`; any other extra column still fails, so a model still cannot cover 2 readings by returning both columns. A failure analysis of the round-0 trained 2B found 140 of its 259 wrong answers on 2,240 dev questions were the gold answer plus extra columns, mostly the count or value it sorted by ("most common insurance type" answered with the type and its count). The exception passes 108 of them, and the 2B's reliability at c = 1 (TrustSQL's RS(c), the mean score per question times 100) rises from 42.1 under the strict rule to 51.8. Such a verdict carries the reason `match_extra_columns`, and `eval/grade.py` also reports the strict numbers, because Spider's test suite and BIRD require exact columns while Spider 2.0 and relaxed equivalence allow extra ones. The reason and the alternatives are in [results/decisions.md](../../results/decisions.md#an-extra-column-the-gold-query-computes-no-longer-fails-2026-12-17).

**Two offline checks for the paper, outside the reward.**

1. **Measure the oracle's leftover false positives.** After the first training runs, take a random sample of model answers the 5-copy check accepts and run a bounded checker (SpotIt or VeriEQL) on the ones without `LIMIT`. Every counterexample it finds is a wrong answer the reward paid for. The paper then reports a measured false-positive rate for the oracle instead of assuming it is 0. ReViSQL's 32.8% on single-database BIRD is the number to beat.
2. **Use an LLM only to flag, never to score.** On the disagreements between the 5-copy check and the bounded checker, a strong LLM judge (or 3 voting unanimously) flags which side looks right, and I make the final call by hand. This is the FLEX and BIRD-audit pattern, and it keeps any judge error out of the guarantee.

**Decisions for me to make before coding.**

- Column order: ignore it (proposed) or require the gold order.
- Decimal rule: round to 4 places (proposed) or a tolerance.
- Whole number against decimal: equal (proposed) or different.
- Whether the bounded-checker audit runs in Phase 6, alongside the hand audit of 100 completions per run (proposed), or not at all.

