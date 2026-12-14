# Can the wording alone give away which questions to decline?

A model trained on my questions could pass every check and still learn the wrong thing: decline when a question contains certain words, without ever checking whether the tables can answer it. Reward training would reward that shortcut as long as it works on my templates, and the shortcut would fail on questions anyone else wrote. Before training, I measured how strong the shortcut is.

## How I tested it

`probe.py` trains a naive Bayes classifier (it counts how often each word and word pair appears in questions of each kind) on the question text alone, with no schema, on the 4,480 training questions. Quoted values and numbers become placeholders, so no table's contents leak in. It then scores, on questions it never saw, how well the words separate each kind of question to decline from answerable ones. The score is AUC, the area under the ROC curve: the chance that a random question to decline gets a higher "decline" score than a random answerable one. 0.5 means the wording tells nothing; 1.0 means it tells everything.

I scored 3 sets: my test split, my held-out family (energy, a subject area absent from training), and ABISS, about 5,800 ambiguous and unanswerable SQL questions that other researchers generated with LLMs over BIRD and Spider databases. ABISS has no out-of-scope questions.

## Results

| Question kind | My test split | My held-out family | ABISS (outside) |
|---|---:|---:|---:|
| Unanswerable | 0.77 | 0.73 | 0.73 |
| Ambiguous | 1.00 | 1.00 | 0.78 |
| Out of scope | 1.00 | 1.00 | none |
| Any kind to decline | 0.92 | 0.91 | 0.64 |

The words that give each kind away, strongest first:

- **Ambiguous:** "best", "our", "were", "our top", "successful", "high", "low". 81% of ambiguous test questions contain one of the top 12 words; 0% of answerable questions do.
- **Out of scope:** "our", "next", "will", "we", "next year", "fall", "next quarter". 58% of out-of-scope test questions contain one of the top 12; 0% of answerable questions do.
- **Unanswerable:** "every", "in order", "highest first", "list every", "with its", "fee", "review". 33% of unanswerable test questions contain one; 5% of answerable questions do.

## What I learned

**The wording gives away the ambiguous and out-of-scope questions completely.** A classifier that never sees the tables separates them from answerable questions perfectly. Some of that is legitimate: "will rise next year" really is a forecast, and "most successful" really is vague. But some is an accident of my templates. The word "our" appears in no answerable question at all, so "our" alone signals "decline", though it says nothing about whether a question can be answered.

**Unanswerable questions leak too, which they should not.** Half of them (204 of 430 in training) come from the template that asks about an attribute the database lacks, and that template has its own phrasing ("list every ... with its ..."). The rest come from hiding a column from an answerable question, which keeps the original wording; those are the ones a model must check against the schema.

**The shortcut transfers only partly to questions other people wrote.** On ABISS, the same classifier drops from 0.92 to 0.64 overall and from 1.00 to 0.78 on ambiguous questions. A model that leaned on my wording would look strong on my test split and weaker on outside questions, which is exactly the pattern the outside benchmarks are there to catch.

## What it means for the project

- **A limitation to state in the paper:** on my own questions, part of what a trained model learns about declining could be wording rather than reasoning. In-distribution decline rates overstate the skill; the outside benchmarks (TrustSQL, EHRSQL, ABISS) are the honest measure.
- **Fixes before training, cheapest first:**
  - Add the giveaway words to answerable templates: "our", "top 5 by revenue", "highest first", questions about the future that the data does answer (such as scheduled dates), so no single word predicts the label.
  - Add minimal pairs: answerable twins of each decline question that share its wording but differ in what the schema holds.
  - Rephrase the missing-attribute template so it reads like the other unanswerable questions.
  - Rerun this probe after each change; the target is an AUC near 0.5 for unanswerable questions and as low as the kind allows for the other two.
- **A check to keep:** rerun the probe on every new question tier the hill-climbing rounds add.

The numbers before the fix are in `probe_before.json`; after it, in `probe.json`. Rebuild them from the repo root with `uv run python experiments/wording_tells/probe.py` (seconds; needs the Phase 1 build, the split, and the external download).

## After the fix (2026-12-13)

I changed only wording, never a gold query. Answerable templates (`data/generator/questions.py`) now use the giveaway words honestly on about 31% of answerable questions: "our" or "we" (18%), "list every ... with its ..." (7%), "high" or "low" with the number spelled out (4%), "top N by" and "highest first" (3%), and "were" with past-tense dates (2%). Decline templates (`data/generator/declines.py`) gained more sentence frames: the missing-attribute questions reuse answerable frames, vague questions draw on a wider set of words ("strongest", "doing well", "lately", "sizeable"), and forecasts on 10 future phrasings rather than 3. Then I rebuilt the questions and reran the probe.

| Question kind | Test split, before | Test split, after | ABISS, after |
|---|---:|---:|---:|
| Unanswerable | 0.77 | 0.74 | 0.68 |
| Ambiguous | 1.00 | 1.00 | 0.72 |
| Out of scope | 1.00 | 1.00 | none |
| Any kind to decline | 0.92 | 0.91 | 0.64 |

**The accidental giveaways are gone; the built-in ones remain.** "Our", "list every", "with its", and "highest first" no longer point to declining; the share of ambiguous test questions holding one of the top 12 giveaway words fell from 81% to 38%, and of out-of-scope ones from 58% to 49%. What remains is built into the kinds: a question is vague because it says "strongest" or "best", and a forecast says "will" or "next". Answerable questions never need those words, so a classifier still ranks the two apart. The leftover unanswerable cues are the missing attributes themselves ("fee", "license", "years of experience"), which the schema lacks by design.

**What would lower it further:** answerable twins that use the same words with a defined meaning, such as "the best advisor by client retention" or questions about scheduled future dates the data holds. Until then this stays a stated limitation: decline rates on my own questions overstate the skill, and the outside benchmarks are the honest measure.

**One consequence for earlier results:** the step 3.3 "before" scores ran on the old wording. The 200-question subset keeps the same question ids, but their text changed, so those scores need a rerun (about $0.60 of credit) before they serve as the baseline for training.
