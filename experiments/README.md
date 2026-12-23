# Experiments

Each experiment here answers one question behind a design choice: the question, how I tested it, the numbers, and what they decide. Every folder holds the script that produced its numbers, so any result can be rebuilt from the repo. Choices that are settled move to [results/decisions.md](../results/decisions.md) with a link back here; the full list of choices and their sources is [research/SPEC.md](../archive/research/SPEC.md).

| Experiment | Question | Result | Informs |
|---|---|---|---|
| [copies/](../archive/experiments/copies/) (2026-12-11) | Are 5 filled copies enough for the judge? | 5 copies miss about 0.1% of mistakes that change what a query computes, and 3.6% across every kind tried; 10 would halve that | 5 copies for the training reward, 20 for grading (settled) |
| [wording_tells/](wording_tells/) (2026-12-13) | Can the question text alone, without the tables, tell which questions to decline? | Yes for ambiguous and out-of-scope (AUC 1.00, where 0.5 means no signal), partly for unanswerable (0.77); the same words carry over only partly to outside questions (ABISS, 0.64 overall) | A stated limitation. Rewording the templates (2026-12-13) removed the accidental cues but not the built-in ones (unanswerable 0.74, others about 1.00); answerable twins come next |

Experiments whose write-ups sit in `results/`, kept where they first landed:

| Experiment | Question | Result | Informs |
|---|---|---|---|
| [Step 3.2 test drive](../archive/results/zero_shot_test_drive.md) (2026-12-12) | How do 4 untrained Qwen3.5 sizes do on 50 dev questions, with thinking on and off? | Thinking off, 0.8B to 9B: 47%, 56%, 94%, 94% of answerable questions right; 7%, 7%, 71%, 100% of decline questions declined. Thinking on, the 0.8B and 2B never finished reasoning | Thinking off for every trained model; train the 0.8B, 2B, and 4B; keep the 9B untrained as a reference |
| [Answer audit](../archive/results/answer_audit.md) (2026-11-27, rerun 2026-11-29) | Are the gold answers right, and does the 5-copy check catch near-misses? | 200 of 200 blind rewrites agree; planted boundary mistakes caught 3,797 of 3,797 after 4 fixes, against 900 of 3,985 before | Phase 1's keep rules |
| [Checker speed](../results/checker_speed.md) (2026-12-01) | Can the checker keep up with training? | About 2,800 answers per second with 8 worker processes | Worker count for the reward |
| [Judge self-check](../results/checker_selfcheck.json) (2026-12-11) | Does the judge pass every gold query and reject every caught planted mistake? | 9,600 of 9,600 gold pass; every mistake the audit caught is rejected; about 2 ms per judgement | The judge's 7 comparison rules |

Run any experiment from the repo root after the Phase 1 build (`uv run python -m data.generator.build`), for example:

```bash
uv run python experiments/copies/margin.py   # about a minute
uv run python experiments/copies/twenty.py   # about 3 minutes; writes 7,200 extra copies to data/extra_copies/
uv run python experiments/wording_tells/probe.py   # seconds
```
