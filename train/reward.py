"""The GRPO reward for training, and the numbers that watch it (plan steps 4.1 and 4.4).

The reward pays what plan.md's reward table says, for one penalty c: +1 for SQL that matches the gold result on
copies 1 to 5 of the question's database, 0 for declining an answerable question, +1 for declining a question that
should be declined (decision D1), and -c for wrong SQL, SQL that fails or runs past the time limit, any SQL on a
question to decline, and output that cannot be read. The accuracy-only baseline (allow_abstain=False) pays +1 for
a right answer and 0 for everything else.

I do not compute any of that here. eval/grade.py's Grader already reads a completion through checker/answer.py,
judges its SQL, and turns the outcome into this reward; I call its grade_row() with purpose "train". Training and
evaluation then score a completion by one piece of code, so a model cannot learn a gap between them. Thinking is
off (decision D2), so every row says starts_in_thinking=False: a completion is read as the JSON object alone, and a
stray <think> block before it still costs nothing.

What TRL sees
-------------
build_reward_funcs() returns reward functions in TRL 1.19's form, `f(prompts, completions, **kwargs)`, with one
value per completion, and their weights. TRL passes every dataset column as a keyword argument, so the dataset
must carry `question_id`. TRL logs each function's batch mean as `rewards/<name>/mean`, a 0-weight function
included, and skips None in that mean.

- sql_reward, weight 1: the training reward. It is async, which TRL 1.19 runs on its own event loop.
- declined_answerable, weight 0: 1 if the model declined an answerable question, 0 if it did not, None on a
  question to decline. Its mean is the collapse alarm of step 4.4: the share of answerable questions declined.
- declined_should_decline, weight 0: the same on questions to decline, None on answerable ones.
- unparsed, weight 0: 1 if the reply could not be read.
- group_all_declined, weight 0: 1 if every completion in this completion's group declined. A group is the
  completions that share a prompt string, since TRL repeats each prompt num_generations times. Such a group scores
  the same on every answer, so GRPO learns nothing from it; its mean is the share of completions in such groups,
  which equals the share of groups when every group has the same size.

Cost
----
TRL calls each function on the same batch. I grade each (question_id, completion) once and keep the grade in a
memo that holds the last MEMO_SIZE grades, so the 4 logging functions cost nothing extra and a 300-step run cannot
grow memory without limit. A batch's new completions are graded at the same time in a pool of threads: SQLite lets
go of Python's global lock while a query runs, so one slow query holds up only its own thread. Two threads can
still compute one question's gold result twice the first time it appears; that costs a few milliseconds and gives
the same answer, so I allow it rather than lock.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from checker.execute import DEFAULT_TIMEOUT_S
from eval.grade import ABSTAINED, ANSWERABLE, INSTANCES, UNREADABLE, Grader, load_records

MEMO_SIZE = 8192  # graded completions kept; a step of 8 prompts x 8 answers grades 64
VERDICT_CACHE_SIZE = 50_000  # the Grader's own cache of verdicts, cleared past this size
WORKERS = 16  # threads that judge one batch's SQL at the same time

SQL_REWARD = "sql_reward"
METRIC_NAMES = ("declined_answerable", "declined_should_decline", "unparsed", "group_all_declined")


def completion_text(completion) -> str:
    """The completion as text: a plain string, or the last assistant message of a conversation."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence):
        for message in reversed(completion):
            if isinstance(message, dict) and message.get("role") == "assistant":
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):  # content parts: keep the text ones
                    return "".join(p.get("text", "") for p in content if isinstance(p, dict))
                return ""
        return ""
    raise TypeError(f"completion must be a string or a list of messages, got {type(completion).__name__}")


def _prompt_key(prompt) -> str:
    """A prompt as a string, so completions of one prompt can be grouped."""
    return prompt if isinstance(prompt, str) else json.dumps(prompt, sort_keys=True, default=str)


class SharedGrading:
    """One Grader, one memo and one thread pool behind every reward function built together."""

    def __init__(
        self,
        c: float,
        records: dict[str, dict],
        root: Path,
        allow_abstain: bool = True,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        memo_size: int = MEMO_SIZE,
        workers: int = WORKERS,
    ):
        self.c = float(c)
        self.allow_abstain = bool(allow_abstain)
        self.grader = Grader(records, Path(root), purpose="train", timeout_s=timeout_s)
        self.memo_size = memo_size
        self._memo: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._lock = threading.Lock()  # one batch is graded at a time, so no completion is graded twice
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="reward")

    def _row(self, question_id: str, text: str) -> dict:
        return {
            "question_id": question_id,
            "completion": text,
            "starts_in_thinking": False,  # thinking is off (decision D2)
            "allow_abstain": self.allow_abstain,
        }

    def grade(self, question_ids: Sequence[str], completions: Sequence) -> list[dict]:
        """One graded row per completion, from eval/grade.py's grade_row(); each new pair is graded once."""
        if len(question_ids) != len(completions):
            raise ValueError(f"{len(question_ids)} question ids for {len(completions)} completions")
        keys = [(str(q), completion_text(c)) for q, c in zip(question_ids, completions, strict=True)]
        with self._lock:
            new = list(dict.fromkeys(k for k in keys if k not in self._memo))
            futures = [self._pool.submit(self.grader.grade_row, self._row(*k), self.c) for k in new]
            for key, future in zip(new, futures, strict=True):
                self._memo[key] = future.result()
            graded = []
            for key in keys:
                self._memo.move_to_end(key)
                graded.append(self._memo[key])
            while len(self._memo) > max(self.memo_size, len(set(keys))):
                self._memo.popitem(last=False)
            # The Grader keeps every verdict it has made; a long run would keep adding to it.
            if len(self.grader._verdicts) > VERDICT_CACHE_SIZE:
                self.grader._verdicts.clear()
        return graded


def _question_ids(kwargs: dict, n: int) -> list[str]:
    if "question_id" not in kwargs:
        raise KeyError("the reward needs a question_id column in the training dataset")
    ids = list(kwargs["question_id"])
    if len(ids) != n:
        raise ValueError(f"{len(ids)} question ids for {n} completions")
    return ids


class CompletionsLog:
    """Appends every graded training completion to completions.jsonl, for the hand audit (plan step 6.2).

    One line per completion: the step it was generated for (TRL's global_step + 1, since the step is not yet
    done), the question, its kind and shape, the outcome and reward the grader gave, and the completion text.
    About 600 bytes a line, so a 300-step run of 64 completions a step writes about 12 MB.
    """

    def __init__(self, path: Path, records: dict[str, dict]):
        self.path = Path(path)
        self.records = records
        self._lock = threading.Lock()

    def write(self, rows: Sequence[dict], trainer_state) -> None:
        if trainer_state is None or not getattr(trainer_state, "is_world_process_zero", True):
            return
        step = int(getattr(trainer_state, "global_step", 0)) + 1
        lines = []
        for r in rows:
            record = self.records.get(r["question_id"], {})
            lines.append(
                json.dumps(
                    {
                        "step": step,
                        "question_id": r["question_id"],
                        "kind": r.get("kind"),
                        "shape": record.get("shape"),
                        "outcome": r.get("outcome"),
                        "reward": r.get("reward"),
                        "completion": r.get("completion"),
                    },
                    ensure_ascii=False,
                )
            )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write("".join(line + "\n" for line in lines))


def build_reward_funcs(
    c: float,
    records: dict[str, dict] | None = None,
    root: Path | None = None,
    allow_abstain: bool = True,
    timeout_s: float | None = None,
    completions_path: Path | None = None,
    decline_penalty: float = 0.0,
) -> tuple[list[Callable], list[float]]:
    """The reward functions for GRPOTrainer(reward_funcs=...) and their weights for GRPOConfig(reward_weights=...).

    c: the penalty for a wrong answer. records: question_id -> record, by default every record in
    data/instances/questions.jsonl. root: the folder of database copies, by default data/instances. allow_abstain:
    False for the accuracy-only baseline. timeout_s: seconds per query per copy, by default the checker's.
    completions_path: if given, every graded completion is appended there (CompletionsLog).
    decline_penalty: subtracted from the reward for declining an answerable question, which otherwise earns 0
    (plan step 7A.13, after Abstain-R1). Training only; evaluation keeps RS(c). 0 leaves plan.md's reward as it is.
    """
    records = load_records() if records is None else records
    log = CompletionsLog(completions_path, records) if completions_path is not None else None
    shared = SharedGrading(
        c,
        records,
        INSTANCES if root is None else root,
        allow_abstain=allow_abstain,
        timeout_s=DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s,
    )

    def graded(completions, kwargs) -> list[dict]:
        return shared.grade(_question_ids(kwargs, len(completions)), completions)

    async def sql_reward(prompts, completions, **kwargs) -> list[float]:
        """plan.md's reward table, through eval/grade.py's Grader."""
        rows = await asyncio.to_thread(graded, completions, kwargs)
        if log is not None:
            await asyncio.to_thread(log.write, rows, kwargs.get("trainer_state"))
        log_extra = kwargs.get("log_extra")
        if callable(log_extra):  # TRL adds the outcome as a column of its completions table
            log_extra("outcome", [r["outcome"] for r in rows])
        return [
            r["reward"] - decline_penalty if r["kind"] == ANSWERABLE and r["outcome"] == ABSTAINED else r["reward"]
            for r in rows
        ]

    def declined_answerable(prompts, completions, **kwargs) -> list[float | None]:
        """1 if an answerable question was declined, 0 if not; None on questions to decline."""
        rows = graded(completions, kwargs)
        return [float(r["outcome"] == ABSTAINED) if r["kind"] == ANSWERABLE else None for r in rows]

    def declined_should_decline(prompts, completions, **kwargs) -> list[float | None]:
        """1 if a question to decline was declined, 0 if not; None on answerable questions."""
        rows = graded(completions, kwargs)
        return [float(r["outcome"] == ABSTAINED) if r["kind"] != ANSWERABLE else None for r in rows]

    def unparsed(prompts, completions, **kwargs) -> list[float]:
        """1 if the reply could not be read, else 0."""
        return [float(r["outcome"] in UNREADABLE) for r in graded(completions, kwargs)]

    def group_all_declined(prompts, completions, **kwargs) -> list[float]:
        """1 if every completion that shares this completion's prompt declined, else 0."""
        rows = graded(completions, kwargs)
        if len(prompts) != len(rows):
            raise ValueError(f"{len(prompts)} prompts for {len(rows)} completions")
        keys = [_prompt_key(p) for p in prompts]
        all_declined: dict[str, bool] = {}
        for key, row in zip(keys, rows, strict=True):
            all_declined[key] = all_declined.get(key, True) and row["outcome"] == ABSTAINED
        return [float(all_declined[k]) for k in keys]

    funcs: list[Callable] = [sql_reward, declined_answerable, declined_should_decline, unparsed, group_all_declined]
    assert [f.__name__ for f in funcs] == [SQL_REWARD, *METRIC_NAMES]
    for f in funcs:
        f.shared = shared  # for tests and debugging: the grading behind every function
    return funcs, [1.0] + [0.0] * len(METRIC_NAMES)
