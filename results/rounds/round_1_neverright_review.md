# Round 1: hand review of the questions the model never got right

The round-1 difficulty filter dropped 976 answerable questions that the round-0 trained 2B got wrong on all 8 tries. A question nobody gets right is either hard, which is fine, or broken: a wrong gold query, a question with 2 fair readings, or a grader that rejects a right answer. Broken questions come from templates, so one bad template would also taint the questions of it that passed the filter. I checked a sample to find out which.

## How I checked

I drew 73 of the 976 at random, up to 7 from every template, and split them between 2 reviewers working independently. For each question a reviewer read the schema and the question, wrote their own query before looking at the gold, then ran both on database copies 1 to 5 and compared. They also read up to 3 of the model's tries that were not cut off, and judged whether any was right under a fair reading but graded wrong.

## What I found

No gold query is wrong and no question has 2 fair readings: 0 of 73. 59 are fine and 14 are clumsily worded with a right gold; separately, in 1 of the fine ones the grader rejected a right answer. With 0 wrong golds in 73, the true rate of wrong golds in these templates is likely below about 4% (the rule of three: 0 errors in n items puts the rate below about 3/n).

| Template | Reviewed | Fine | Clumsy wording | Grader wrong |
|---|---:|---:|---:|---:|
| r1_twin_count | 7 | 1 | 6 | 0 |
| r1_not_exists | 7 | 3 | 4 | 0 |
| r1_where_and_having | 7 | 5 | 2 | 0 |
| r1_group_by_parent | 7 | 5 | 2 | 0 |
| r1_top1_per_group | 7 | 7 | 0 | 1 |
| 9 other templates | 38 | 38 | 0 | 0 |

The model, not the data, causes nearly every failure. Of the 584 tries on these 73 questions, 219 were cut off at the 512-token cap (38%) and 156 declined a question that had an answer (27%); the rest were wrong logic, SQL errors and unreadable replies. Over all 976 never-right questions, cut-offs run from 26% to 52% of tries depending on the template.

## The 4 problems, by template

**1. The grader misses the extra-column rule on "top 1 in each group" questions.** Rule 3 (2026-12-17) lets an answer carry an extra column holding the value the gold ranks by. `checker/testsuite.py`'s `support_sql` finds that value only in the gold's outer ORDER BY, GROUP BY and HAVING. The top-1 gold ranks inside a subquery instead (`WHERE min_amount = (SELECT MAX(peer.min_amount) ... )`), so `support_sql` returns nothing and the strict rule applies. I reproduced it: `SELECT product_name, loan_type, MAX(min_amount) FROM loan_products GROUP BY loan_type` returns the right pairs on all 5 copies and is graded a mismatch; without the third column it matches. This shape covers 190 round-1 candidates (53 in the training file), 126 dev-probe questions, and 186 round-0 questions, 32 of them in the 2,240-question dev split.

**2. r1_twin_count says "each X once".** 71 questions read "Count the securities with at least one daily price ..., each security once." The trailing clause sounds like an instruction about rows, and the model listed the securities instead of counting them in 4 of 6 reviewed items. The template's other wording, "How many securities have at least one ...?", is clear.

**3. r1_not_exists says "counting" in list questions.** "List the names of ..., counting units that have no rooms at all" reads like a request for a count. The template's other wording, "including any unit with no rooms at all", is clear.

**4. Smaller wording slips.** r1_where_and_having opens 38 questions with "Counting only ..." when the group filter is an average or a sum, not a count. r1_group_by_parent's "Leave out any insurance type with none" reads like a type named "None"; the model filtered `research_area != 'None'` in 1 item.

## What the model does wrong

- **Repeated rows.** On EXISTS questions, and on twin "which" questions, it joins parent to child without DISTINCT, so each parent appears once per matching child row (32 rows instead of 17). That is a real skill gap; those questions are worth training on.
- **Declining questions that say exactly what they mean.** It declines fully stated questions, claiming a column is missing that the schema shows. It seems to have learned from the paired questions to decline that dates, cutoffs or "no rows at all" mean decline.
- **Running out of room.** It reasons in prose before its answer and hits the 512-token cap on about a third of tries.

## What I recommend

- Fix problem 1 in the grader: extend `support_sql` to recognise a gold that ranks with `= (SELECT MAX(...))` or `MIN(...)`, then regrade every saved run so all scores use the same rule. Scoring is offline and costs nothing.
- Fix problems 2 to 4 in the templates for round 2. The round-1 training run already in progress keeps its questions: every gold is right, so the wording costs some signal but teaches nothing false.

The per-item verdicts are in the reviewers' working files, not kept in the repo.
