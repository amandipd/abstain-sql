# Is the method sound, and what should the 4B train on?

22 December 2026. I asked whether training on TrustSQL is a good idea, whether another benchmark is better, and whether I am overfitting. 4 research agents worked in parallel: training sets, benchmarks with questions to decline, evidence on generalization, and a hostile review of this repo. I reran the review's main finding myself and checked the sources marked below.

## The short answer

- **The idea is sound.** Reward training on executed SQL is standard in 2025 and 2026 papers.
- **My test is not.** On my own questions, a word-spotter that never sees the database makes the untrained 4B score as well as the trained one. My dev split cannot show that the 4B learned to judge answerability.
- **Do not train on TrustSQL.** It has no usable training data for declining, and 3 of its 4 parts use the same database for training and testing. Its value is as a test nothing of mine has touched.
- **If more training is earned, train on BIRD's databases** and make my own declines there, each paired with an answerable twin.

## The word-spotter

`eval/wording_baseline.py`, built on 14 December, puts a word counter in front of an untrained model. The counter reads only the question's words. If they look like a question to decline, it declines; otherwise the untrained model answers. I built it to catch this problem and then never put its score beside a trained model's. Now I have (`eval/wording_gap.py`), on the 2,240 dev questions at c = 1 (a wrong answer costs 1 point):

| Model | Untrained | Word-spotter + untrained | Best trained |
|---|---:|---:|---:|
| 2B | −19.2 | 28.3 | 57.4 |
| 4B | 64.4 | 85.0 | 87.0 |
| 9B | 87.0 | 94.9 | 87.2 |

- **4B: a tie.** The best run leads by 2.0, with a 95% interval (the range the true gap very likely falls in) of −0.6 to +4.6. Round 0 trails by 0.7 (−3.3 to +2.0).
- **2B: a real gain at c = 1.** It leads by 29.1 (+25.1 to +33.1), partly because training also raised its right answers from 887 to 1,190 of 1,600. At c = 4 it falls behind the word-spotter by 23.7.
- **9B: training loses.** The untrained 9B with a word-spotter beats every model I trained, at every penalty.

One part of the 4B's gain is not word-spotting. When I hide a needed column, the question reads like any answerable one: the word counter catches 2% of those (`data/check_shortcuts.py`). Training took the 4B from 73 to 96 of 107, and the 2B from 2 to 96. They learned to check the schema for a missing column.

## Does TrustSQL have the same problem?

Yes, inside itself, which is another reason not to train on it. I trained the same word counter on TrustSQL's test questions, leaving its official 1,524-question subset unread. 50% is guessing.

| Trained on | Tested on | Declines told from answerable |
|---|---|---:|
| my questions | my dev split | 86% |
| TrustSQL flights, courses or hospital | the same part, unseen templates | 91% to 92% |
| TrustSQL mixed topics (Spider) | the same part | 75% |
| the other 3 parts | Spider | 52% |
| my questions | TrustSQL | 48% |

The last row is the useful one. The word cues in my questions are worth nothing on TrustSQL, so if my trained 4B beats the untrained 4B there, the gain is a skill and not my phrasing.

**A correction.** I said TrustSQL's 2,460 validation declines could be practice material. They cannot. They are chat lines labelled "small talk", such as "I have nothing against it, I just don't enjoy."

## What other papers train on

| Paper | Trained on | Tested on |
|---|---|---|
| [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) | BIRD, Spider and Gretel, filtered | BIRD, Spider and 4 others |
| [Think2SQL](https://arxiv.org/html/2504.15077v3) (checked) | BIRD train | BIRD, Spider and variants, EHRSQL |
| [SQL-R1](https://arxiv.org/html/2504.08600v5) | SynSQL, synthetic | BIRD, Spider and variants |
| [Reasoning-SQL](https://arxiv.org/html/2503.23157v2) | BIRD train, filtered | BIRD, Spider and variants |

Training on a benchmark's training half and testing on its test half is normal, because BIRD and Spider keep the databases apart. The better papers also test somewhere they never trained. Gains shrink there but survive: Think2SQL trained the untuned Qwen3-4B on BIRD and it rose 10.6 points on BIRD, 5.1 on Spider and 4.5 on hospital questions.

## Candidates to train on

| Set | Size | For | Against |
|---|---|---|---|
| [BIRD train, filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered) (checked) | 6,601 questions, 69 databases | real databases, the standard choice | no declines; 61% of a sample of unfiltered BIRD train had [some labelling error](https://arxiv.org/html/2603.20004v4) (checked), and nobody has measured the filtered set |
| [SynSQL-2.5M](https://arxiv.org/abs/2503.02240) | 2.5M questions, 16,583 databases | far more variety | machine-written, about 14% not fully correct |
| [TriageSQL](https://github.com/yszh8/TriageSQL) | 434,000 questions | has declines; TrustSQL's authors used it | rule-made labels, built partly from Spider, which TrustSQL also uses |
| TrustSQL | 13,958 questions | none | no declines; shared databases |

My pick is BIRD's filtered set, with declines I make by hiding a needed column and an answerable twin for each. That is the kind of decline where wording gives nothing away and where training already worked.

## What else the evidence says

- **Reusing templates hides overfitting.** In [Finegan-Dollak et al. 2018](https://aclanthology.org/P18-1033.pdf), a model fell from 70% to 0% on one dataset when the test used SQL patterns it had not seen. My dev and test splits reuse every training template.
- **This shortcut has fooled a benchmark before.** On the first EHRSQL, a phrase filter raised one system's score at spotting unanswerable questions [from 22 to 93](https://arxiv.org/html/2405.01588) (checked). On a version with the cue removed, it added about 2 points.
- **Learned declining carries over sometimes, and usually less.** Abstain-R1 raised right refusals on an unseen set from [30% to 40%](https://arxiv.org/html/2604.17073v1).

## What changes

1. Test the models I already have on TrustSQL and on ABISS before any more training. ABISS is a second outside set, already downloaded, with ambiguous questions.
2. Report the word-spotter beside every score from now on.
3. Never train on TrustSQL. Keep its official 1,524-question subset unread until the end.
4. Pair every training round with an equal-steps control, as before.
5. Fix the frontier target now: within 3 points of a named model, at c = 1 and c = 10.

The revised plan is in [results/new_plan.md](../plan.md).

## Limits

I checked the sources marked "checked"; the agents read the rest. TrustSQL's Spider part is public, so any model, mine or a frontier one, may have seen it during its original training. I changed the main test after my models failed the earlier frontier gate, and the write-up has to say so.
