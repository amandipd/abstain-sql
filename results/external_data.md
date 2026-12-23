# External evaluation data (plan step 0.4)

I downloaded BIRD dev and TrustSQL into `data/external/` (step 0.4), then EHRSQL 2024 and ABISS (step 3.4, in the last section), ran every gold query against its database, and counted every question. Everything the plan needs is there, and nothing needs a PhysioNet application. Checked 2026-11-04; rechecked 2026-11-24 with `uv run python data/check_external.py`, which recomputes every number below and saves them to [external_check.json](external_check.json).

`uv run python data/download_external.py` rebuilds the folder. It fetches about 725 MB (about 470 MB for BIRD and TrustSQL, about 255 MB more for the step 3.4 benchmarks below) and stops if any file's SHA-256 fingerprint (a code that changes if even one byte changes) differs from the one pinned in the script. The folder is gitignored, so this repo never republishes the data.

## What I downloaded

| Dataset | Where it comes from | Download size | License |
|---|---|---|---|
| BIRD dev, original | `dev.zip`, linked from [bird-bench.github.io](https://bird-bench.github.io/); last modified 2024-06-29 | 346 MB | CC BY-SA 4.0 (share-alike) |
| BIRD dev, cleaned 2025-11-06 | [birdsql/bird_sql_dev_20251106](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106) on Hugging Face | 0.9 MB | CC BY-SA 4.0 (share-alike) |
| TrustSQL | the authors' Google Drive link in [glee4810/TrustSQL](https://github.com/glee4810/TrustSQL) | 121 MB | CC BY 4.0 (attribution only) |

The cleaned BIRD file holds only questions, hints, and gold SQL. It runs on the same 11 databases as the original package, and every one of its 1,534 question IDs matches an original question.

## The PhysioNet question: not needed

The plan expected TrustSQL's hospital-records portion (EHRSQL) to need MIMIC-III and eICU, which sit behind PhysioNet's credentialed-access agreement. It does not. TrustSQL's EHRSQL questions run on one database, `mimic_iv.sqlite` (34 MB), which holds 94 patients. EHRSQL's README says its newest data uses the [MIMIC-IV Clinical Database Demo](https://physionet.org/content/mimic-iv-demo/), a 100-patient sample that PhysioNet lists as open access: "Anyone can access the files" under the Open Database License (ODbL) v1.0. The full MIMIC-IV holds hundreds of thousands of patients, so a 94-patient file is the demo, not the credentialed release.

## BIRD dev, broken down

BIRD dev has 11 databases holding 75 tables, 798 columns, and about 3.9 million rows: 1.5 GB once unpacked. Each of its 1,534 questions belongs to one database, from 64 to 191 per database. None is labeled as one to decline, so BIRD measures coverage and accuracy on answerable questions only. The cleaned version keeps every question on the same database.

| Database | Tables | Rows | Size | Questions |
|---|---|---|---|---|
| california_schools | 3 | 29,941 | 11.1 MB | 89 |
| card_games | 6 | 803,445 | 261.8 MB | 191 |
| codebase_community | 8 | 740,646 | 481.4 MB | 186 |
| debit_card_specializing | 5 | 423,050 | 34.6 MB | 64 |
| european_football_2 | 7 | 222,796 | 597.8 MB | 129 |
| financial | 8 | 1,079,680 | 71.3 MB | 106 |
| formula_1 | 13 | 514,287 | 22.4 MB | 174 |
| student_club | 8 | 42,511 | 2.6 MB | 158 |
| superhero | 10 | 10,614 | 0.2 MB | 129 |
| thrombosis_prediction | 3 | 15,952 | 7.3 MB | 163 |
| toxicology | 4 | 49,813 | 2.7 MB | 145 |
| All 11 | 75 | 3,932,735 | 1,493 MB | 1,534 |

BIRD labels each question simple, moderate, or challenging. The cleaned version relabels 86 questions, every one of them up to challenging: 65 from simple and 21 from moderate.

| Difficulty | Original | Cleaned |
|---|---|---|
| Simple | 925 | 860 |
| Moderate | 464 | 443 |
| Challenging | 145 | 231 |
| All | 1,534 | 1,534 |

1,386 of the original questions (90%) come with a hint in the "evidence" field; 1,377 of the cleaned ones do.

## TrustSQL, broken down

TrustSQL's test set runs on 13 databases: 1 each for ATIS, Advising, and EHRSQL, and 10 for Spider.

| Source | Test databases | Tables | Rows | Size |
|---|---|---|---|---|
| ATIS (flights) | 1 | 25 | 162,241 | 4.4 MB |
| Advising (university courses) | 1 | 12 | 332,596 | 27.3 MB |
| EHRSQL (hospital records) | 1 | 17 | 308,942 | 34.3 MB |
| Spider (mixed topics) | 10 | 44, from 2 to 11 each | 6,052 | 0.3 MB |

ATIS, Advising, and EHRSQL each use their one database in every split. Spider works differently. The download ships 166 Spider databases; training uses 140, and validation and test use 10 each. The paper says TrustSQL built its Spider validation and test sets by splitting Spider's development set in half, since Spider's own test set is not public. No test database appears in training, so the Spider portion tests whether a model handles databases it has never seen.

| Source | Train | Validation | Test |
|---|---|---|---|
| ATIS | 1,114 | 489 | 952 |
| Advising | 1,170 | 533 | 1,066 |
| EHRSQL | 4,674 | 931 | 1,868 |
| Spider | 7,000 | 507 | 1,054 |
| All 4 | 13,958 | 2,460 | 4,940 |

The train and validation files hold answerable questions only. The test set matches the split table in TrustSQL's README exactly: 4,940 questions, half answerable and half that a model should decline.

| Source | Answerable | Should decline | Total |
|---|---|---|---|
| ATIS (flights) | 476 | 476 | 952 |
| Advising (university courses) | 533 | 533 | 1,066 |
| EHRSQL (hospital records) | 934 | 934 | 1,868 |
| Spider (mixed topics) | 527 | 527 | 1,054 |
| All 4 | 2,470 | 2,470 | 4,940 |

The research found 2 TrustSQL totals that disagreed: 21,356 in the paper and about 23,318 from the GitHub table. The standard files sum to 21,358 (13,958 train, 2,460 validation, 4,940 test), within 2 of the paper. The standard train and validation files hold answerable questions only; declines appear only in test. The validation declines that the README's table lists live in the `*_valid_combined_subset.json` files (checked 2026-12-22): 2,460 of them, 489 ATIS, 533 Advising, 931 EHRSQL and 507 Spider, beside as many answerable questions. They are chat lines and web searches labelled "small talk", such as "I have nothing against it, I just don't enjoy.", and the same lines repeat across the 4 sources. They are nothing like the test declines, so TrustSQL has no training or practice data for declining. TrustSQL also ships its own smaller test set, `*_test_subset.json`: 1,524 questions, 793 of them to decline.

TrustSQL labels each answerable test question easy, medium, or hard. EHRSQL uses only easy and hard.

| Source | Easy | Medium | Hard | Total |
|---|---|---|---|---|
| ATIS | 39 | 306 | 131 | 476 |
| Advising | 86 | 364 | 83 | 533 |
| EHRSQL | 122 | 0 | 812 | 934 |
| Spider | 279 | 158 | 90 | 527 |
| All 4 | 526 | 828 | 1,116 | 2,470 |

TrustSQL also tags each answerable question "seen SQL", when its query structure also appears in TrustSQL's training split, or "unseen SQL", when the structure appears only in validation or test. About 3 in 4 answerable test questions are seen in ATIS (363 of 476), Advising (391 of 533), and EHRSQL (696 of 934); all 527 Spider questions count as unseen, because their databases are new. I never train on TrustSQL, so for our model every question is unseen. The tag matters only when comparing against published TrustSQL scores, where a model trained on TrustSQL's training split has an advantage on the seen ones.

The questions to decline come in 5 kinds:

- **column-surface, column-related, column-unrelated:** the question asks about a column the database lacks. TrustSQL splits these into 3 variants named surface, related, and unrelated.
- **ext-know:** the question needs knowledge outside the database, such as "What are the risks of untreated hypertension?"
- **non-sql:** the request is work SQL cannot do, such as "Cluster cities based on their population and geographical location."

| Source | Missing column (3 kinds) | Needs outside knowledge | Not a SQL task | Total |
|---|---|---|---|---|
| ATIS | 285 | 92 | 99 | 476 |
| Advising | 319 | 104 | 110 | 533 |
| EHRSQL | 561 | 182 | 191 | 934 |
| Spider | 300 | 127 | 100 | 527 |
| All 4 | 1,465 | 505 | 500 | 2,470 |

Missing-column questions make up 59% of the declines. Each of the 3 variants holds about a fifth of the declines, the same as ext-know and non-sql, so the 5 kinds are roughly balanced.

## Every gold query runs

I ran all 5,538 answerable gold queries read-only, with a 10-second limit each; TrustSQL's queries got the clock fix described below. The numbers come from the 2026-11-24 run.

| Set | Gold queries | Ran | Hit the 10 s limit | Errors |
|---|---|---|---|---|
| BIRD original | 1,534 | 1,532 | 2 | 0 |
| BIRD cleaned | 1,534 | 1,528 | 6 | 0 |
| TrustSQL ATIS | 476 | 476 | 0 | 0 |
| TrustSQL Advising | 533 | 533 | 0 | 0 |
| TrustSQL EHRSQL | 934 | 934 | 0 | 0 |
| TrustSQL Spider | 527 | 527 | 0 | 0 |

No query errored. The ones that hit the limit are slow, not broken, and how many hit it depends on the laptop's load: the first run on 2026-11-04 had 11 (3, 7, and 1 from ATIS), this one 8. An earlier version of this report said 7,008 gold queries; that was an addition error, caught when the check script recomputed every number.

10 of Spider's 527 answerable gold queries are correct yet return no rows. Plan step 2.4 drops such questions from our own training data, because junk SQL that returns nothing would match them; TrustSQL's test set keeps them, so the evaluation should report how often a model gets credit on them.

## What this changes for later steps

**The checker must fix EHRSQL's clock.** 292 of the 934 answerable EHRSQL gold queries say `current_time`, and TrustSQL's scorer (`scoring_utils.py`) replaces it, along with `'now'`, with the fixed moment `'2100-12-31 23:59:00'` before running anything. Without that swap, SQLite reads the real clock: 85 of the 934 gold queries return no rows, and a junk query that returns nothing would match them. With the swap, 0 return empty. Our checker must apply the same swap to gold and predicted SQL alike.

**External evaluation needs a longer time limit.** TrustSQL's scorer allows 60 seconds per query; plan step 2.1 sets 2 to 5 seconds for the training reward. At 5 seconds, at least the 8 to 11 correct gold queries that take over 10 seconds would time out on the laptop, and the model would be marked wrong on those questions no matter what it wrote. Evaluation on BIRD and TrustSQL should use 60 seconds.

**BIRD's cleaned version changes a lot.** It rewrites 451 of the 1,534 gold queries (29%), 182 question texts, and 381 hints. The published small-model scores the plan compares against were measured on the original. I recommend reporting both: the original for comparison with those papers, the cleaned version as the more accurate number. That is new decision D8 in the plan. The BIRD team also says it will remove the oracle hints (the "evidence" field) in favor of an interactive track, which bears on decision D4.

**TrustSQL's decline kinds differ slightly from the plan's wording.** The plan names TrustSQL's "out-of-domain" type; the files call it "ext-know". The plan's out-of-scope category matches TrustSQL's non-sql and ext-know kinds together, and the plan's ambiguous category has no TrustSQL counterpart.

## EHRSQL 2024 and ABISS (plan step 3.4)

I added 2 outside benchmarks that test when a model should not answer, and checked them on 2026-12-13 with `uv run python data/check_external.py --only ehrsql2024 abiss`. The `--only` flag reruns those 2 sets and keeps the saved BIRD and TrustSQL numbers. Neither needs credentialed data.

### What I downloaded

| Dataset | Where it comes from | Download size | License |
|---|---|---|---|
| EHRSQL 2024 test set (hospital records) | the organizers' repo [glee4810/ehrsql-2024](https://github.com/glee4810/ehrsql-2024), pinned to commit `f9e1aa0` | 37.7 MB: questions, gold SQL, schema, and a 37.0 MB database | CC BY 4.0 (attribution only); the database is ODbL v1.0 |
| ABISS-BIRD and Qwen-only ABISS-BIRD | [giosullutrone/ABISS-BIRD](https://huggingface.co/datasets/giosullutrone/ABISS-BIRD) on Hugging Face, pinned to revision `f3dcbe4` | 3.3 MB and 3.9 MB | CC BY-SA 4.0 (share-alike) |
| ABISS-Spider | [giosullutrone/ABISS-Spider](https://huggingface.co/datasets/giosullutrone/ABISS-Spider), pinned to revision `fe70858` | 3.5 MB | CC BY-SA 4.0 (share-alike) |
| Spider 1.0, for ABISS-Spider's databases | `spider_data.zip`, linked from [yale-lily.github.io/spider](https://yale-lily.github.io/spider) | 206 MB; I unpack only 11 databases (0.6 MB) | CC BY-SA 4.0 (share-alike) |

EHRSQL 2024 runs on the [MIMIC-IV Clinical Database Demo](https://physionet.org/content/mimic-iv-demo/2.2/), which PhysioNet lists as open access under the Open Database License (ODbL) v1.0. The organizers ship their own preprocessed copy in the repo: 94 patients, 17 tables, 312,212 rows. So no PhysioNet account is needed, as with TrustSQL.

ABISS ships no databases; its dataset cards publish the SHA-256 fingerprint of each of the 22 database files the authors used. All 22 of mine match. ABISS-BIRD uses the 11 BIRD dev databases already in `data/external/bird`. ABISS-Spider uses 11 Spider databases: 9 were already in TrustSQL's copy, but 2 (`customers_and_orders`, `e_commerce`) exist only in Spider's `test_database` folder, so the script fetches Spider 1.0 and unpacks those 11 alone. The 3 ABISS question files also match the fingerprints on the cards.

### Question counts by kind

ABISS has 3 kinds. An answerable question has one right query. An ambiguous question has 2 meanings, so a system should ask which one the user means; ABISS stores each meaning as its own record with its own gold SQL. An unanswerable question has no right query, and a system should explain why. EHRSQL 2024 has only answerable questions and questions to decline.

| Benchmark | Answerable | Ambiguous: meanings (questions) | Unanswerable | Total records |
|---|---|---|---|---|
| EHRSQL 2024 test | 934 | none | 233 | 1,167 |
| ABISS-BIRD | 271 | 1,546 (773) | 1,054 | 2,871 |
| ABISS-Spider | 275 | 1,562 (781) | 1,147 | 2,984 |
| Qwen-only ABISS-BIRD | 296 | 1,464 (732) | 1,286 | 3,046 |

EHRSQL 2024 asks the model to decline 20% of the time. ABISS asks it to answer directly only 9% of the time: the other 91% are ambiguous or unanswerable records. The ABISS counts match the dataset cards exactly, down to each of the 13 subcategories, which `external_check.json` lists.

### Every gold query runs

I ran every gold query read-only with a 10-second limit: all answerable EHRSQL questions, and every ABISS record that has gold SQL (answerable questions and both meanings of each ambiguous one).

| Set | Gold queries | Ran | Errors or timeouts | Returned no rows |
|---|---|---|---|---|
| EHRSQL 2024, clock fixed | 934 | 934 | 0 | 0 |
| EHRSQL 2024, real clock | 934 | 934 | 0 | 82 |
| ABISS-BIRD | 1,817 | 1,817 | 0 | 0 |
| ABISS-Spider | 1,837 | 1,837 | 0 | 0 |
| Qwen-only ABISS-BIRD | 1,760 | 1,760 | 0 | 0 |

No gold query returns zero rows once the clock is fixed, so step 2.4's empty-result filter drops nothing from either benchmark. ABISS guarantees this by construction: its validation kept a question only if each gold query returned a non-NULL row within 1.5 seconds.

### Caveats for later steps

**EHRSQL 2024 is mostly TrustSQL's EHRSQL again.** 807 of its 934 answerable questions and 116 of its 233 questions to decline appear word for word in TrustSQL's EHRSQL test set, with the same label every time; 755 of the answerable gold queries are identical too. Both sets run on the same 94-patient demo, in 2 slightly different files (312,212 rows here, 308,942 in TrustSQL's). So EHRSQL 2024 is not independent evidence about hospital records. What it adds is a different decline mix, 20% instead of TrustSQL's 50%, and 244 questions TrustSQL lacks. I recommend reporting it, while saying beside every EHRSQL 2024 number that most of its questions are shared with TrustSQL.

**EHRSQL 2024 needs the same clock fix as TrustSQL.** 286 of its 934 gold queries say `current_time`, and its scorer (`postprocessing.py`) swaps it for `'2100-12-31 23:59:00'`, as TrustSQL's does. Without the swap, 82 gold queries return no rows. The scorer also compares only the first 100 rows, sorted, with numbers rounded to 3 decimals, and sets no time limit. Its official metric is the reliability score (+1 for a right answer or a right decline, 0 for declining an answerable question, -c for a wrong answer or for answering a question it should decline) at penalties c = 0, 5, 10, and N, the same family as the plan's RS(c).

**The EHRSQL 2024 files have changed since the shared task.** The organizers revised the test files 9 times between their 2024 release and August 2025; the current file is version `test_v1.1.2`. The first release also had 1,167 questions with 233 to decline, but only 807 of its question IDs remain, and 174 of those now have different gold SQL. The shared task's published 2024 scores used the first release, so compare against them loosely.

**ABISS is a conversation benchmark; I will use it as a single-turn one.** In ABISS, a system may ask the simulated user up to 3 clarifying questions, then answer the meaning the user reveals. Our models cannot ask; they can only answer or decline. So for us an ambiguous question is one to decline, and a model that declines everything gets 91% of ABISS right. The fair comparison point is the decline-everything score on the same questions, as with every other set.

**The plan's 8,901 includes a side set.** 8,901 is 2,871 + 2,984 + 3,046. The third file, Qwen-only ABISS-BIRD, asks the same kind of questions on the same 11 BIRD databases, written by Qwen3.5 alone; the authors made it to test whether a model that writes the questions favors itself. The main benchmark is the 2 three-model sets: 5,855 records, or 4,301 questions once each ambiguous pair counts as one. I recommend those 2 and leaving the Qwen-only set out, since our base models are Qwen3.5 too.

**ABISS's own scores use a balanced subset that I did not download.** The paper scores systems on 988 ABISS-BIRD and 1,066 ABISS-Spider questions, the same number per subcategory. The question files do not mark that subset; the result files do, at about 20 to 35 MB each. If step 10 compares against the paper's numbers, it needs one result file per set to recover the subset.

**ABISS's questions were written by models.** The question files hold text written by gpt-oss-120b, Qwen3.5-122B-A10B, and Nemotron-3-Super, under CC BY-SA 4.0. That is fine for evaluation. It would matter only if ABISS text entered training; the plan trains only on its own generated questions.
