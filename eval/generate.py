"""Run a model on a set of questions with vLLM and save every raw output (plan steps 3.2, 3.3, and 7.4).

The zero-shot spike and baseline (steps 3.2 and 3.3) run a base model with no
training; step 7.4 reruns the same script on each trained checkpoint, either a
merged model path or a base model plus a LoRA adapter (`--lora`). Generation
happens once: grading, the confidence signals, and calibration read these files
rather than the model.

Every prompt comes from data/generator/prompt.py, the one frozen prompt, built
through the tokenizer's chat template with the thinking switch set explicitly.
`--no-abstain` gives the accuracy-only baseline's prompt, which drops the option
to abstain. vLLM returns the log-probability of each token it picked, so every
row carries the sequence log-probability, summed and averaged over the output's
tokens: the model's own confidence in what it wrote, one candidate signal for
step 8.1.

The output is JSONL, one row per (question, sample), with exactly these fields:

    question_id, model, lora, thinking, allow_abstain, sample, completion,
    completion_tokens, finish_reason ("stop" or "length"), logprob_sum,
    logprob_mean, seconds

`seconds` is the row's share of the batch's wall time, in proportion to its
output tokens: vLLM runs every request in one batch, so no request has a time
of its own. A `<out>.meta.json` file beside it records the settings, library
versions, question count, wall time, and tokens per second.

Needs a GPU and the `train` extra (vLLM ships Linux wheels only); the module
itself imports without vLLM, so the pure parts are tested on the laptop. Run
from the repo root:

    uv run python -m eval.generate --model Qwen/Qwen3.5-2B --split dev --n 50 --thinking off
    uv run python -m eval.generate --model Qwen/Qwen3.5-2B --lora runs/c1/final --split calibration \\
        --samples 5 --thinking off --out runs/eval/c1__calibration.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from data import make_splits
from data.generator import prompt

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "instances"
OUT_DIR = ROOT / "runs" / "zero_shot"

FIELDS = (
    "question_id",
    "model",
    "lora",
    "thinking",
    "allow_abstain",
    "sample",
    "completion",
    "completion_tokens",
    "finish_reason",
    "logprob_sum",
    "logprob_mean",
    "seconds",
    "starts_in_thinking",
)
FINISH_REASONS = ("stop", "length")
LIBRARIES = ("vllm", "torch", "transformers")


def sample_questions(records: Sequence[dict], n: int, seed: int = 0) -> list[dict]:
    """A seeded sample of n records with each `kind` in proportion, kept in input order.

    Each kind gets n times its share, rounded down; the seats left over go to
    the kinds with the largest remainders (ties by kind name). n at or above
    len(records) returns every record.
    """
    if n < 0:
        raise ValueError(f"n must be 0 or more, got {n}")
    if n >= len(records):
        return list(records)
    by_kind: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_kind[r["kind"]].append(i)
    total = len(records)
    quota = {k: n * len(ix) // total for k, ix in by_kind.items()}
    leftover = n - sum(quota.values())
    by_remainder = sorted(by_kind, key=lambda k: (-(n * len(by_kind[k]) % total), k))
    for k in by_remainder[:leftover]:
        quota[k] += 1
    keep: list[int] = []
    for k in sorted(by_kind):
        keep += random.Random(f"{seed}:{k}").sample(by_kind[k], quota[k])
    return [records[i] for i in sorted(keep)]


def slug(name: str) -> str:
    """A file-name-safe tag for a model id or path: its last 2 parts joined by "--".

    "Qwen/Qwen3.5-2B" -> "Qwen--Qwen3.5-2B"; "/ckpt/c1/final/" -> "c1--final".
    """
    parts = [p for p in re.split(r"[\\/]+", name) if p and p != "."]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "--".join(parts[-2:])) or "model"


def default_out(
    model: str, thinking: bool, lora: str | None = None, allow_abstain: bool = True, samples: int = 1
) -> Path:
    """runs/zero_shot/<model-slug>__think-<on|off>.jsonl, tagged further for a LoRA, the baseline, or samples."""
    name = slug(model)
    if lora:
        name += f"__lora-{slug(lora)}"
    name += f"__think-{'on' if thinking else 'off'}"
    if not allow_abstain:
        name += "__no-abstain"
    if samples > 1:
        name += f"__samples-{samples}"
    return OUT_DIR / f"{name}.jsonl"


def load_schema(data_root: Path, schema_id: str, cache: dict | None = None) -> dict:
    """data_root/<schema_id>/schema.json, read once per schema when a cache dict is given."""
    if cache is not None and schema_id in cache:
        return cache[schema_id]
    schema = json.loads((data_root / schema_id / "schema.json").read_text(encoding="utf-8"))
    if cache is not None:
        cache[schema_id] = schema
    return schema


def build_prompt(tokenizer, schema: dict | None, record: dict, thinking: bool, allow_abstain: bool = True) -> str:
    """The prompt text for one question: the frozen messages through the chat template, thinking set explicitly."""
    return tokenizer.apply_chat_template(
        prompt.build_messages(schema, record, allow_abstain=allow_abstain),
        tokenize=False,
        add_generation_prompt=True,
        **prompt.chat_template_kwargs(thinking),
    )


def opens_thinking(prompt_text: str) -> bool:
    """True when the rendered prompt itself ends inside an open thinking block, so the output starts mid-reasoning."""
    return prompt_text.rstrip().endswith("<think>")


def request_seed(seed: int, question_id: str, sample: int) -> int:
    """The sampling seed of one (question, sample): fixed by its identity, not by its place in the batch."""
    return zlib.crc32(f"{seed}:{question_id}:{sample}".encode()) & 0x7FFFFFFF


def _logprob_value(entry) -> float:
    """A float from vLLM's Logprob object, or from a bare number."""
    return float(entry.logprob if hasattr(entry, "logprob") else entry)


def logprob_stats(token_ids: Sequence[int], logprobs) -> tuple[float | None, float | None]:
    """(sum, mean) of the log-probabilities of the tokens the model picked.

    logprobs follows vLLM's CompletionOutput.logprobs: one {token_id: Logprob}
    dict per output position, holding at least the picked token. None (not
    requested) or an empty output gives (None, None).
    """
    if logprobs is None or len(token_ids) == 0:
        return None, None
    if len(logprobs) != len(token_ids):
        raise ValueError(f"{len(logprobs)} logprob positions for {len(token_ids)} tokens")
    total = 0.0
    for position, (token, options) in enumerate(zip(token_ids, logprobs, strict=True)):
        if token not in options:
            raise ValueError(f"position {position}: picked token {token} has no logprob")
        total += _logprob_value(options[token])
    if not math.isfinite(total):
        return None, None
    return total, total / len(token_ids)


def make_row(
    question_id: str,
    output,
    *,
    model: str,
    lora: str | None,
    thinking: bool,
    allow_abstain: bool,
    sample: int,
    seconds: float,
    starts_in_thinking: bool = False,
) -> dict:
    """One output row from a vLLM-like CompletionOutput (.text, .token_ids, .finish_reason, .logprobs).

    A finish_reason other than "stop" or "length" (such as "abort") is kept as it is rather than raised, so one odd
    output cannot throw away a whole paid run; the grader treats only "length" as hitting the cap.
    """
    token_ids = list(output.token_ids)
    total, mean = logprob_stats(token_ids, output.logprobs)
    return {
        "question_id": question_id,
        "model": model,
        "lora": lora,
        "thinking": thinking,
        "allow_abstain": allow_abstain,
        "sample": sample,
        "completion": output.text,
        "completion_tokens": len(token_ids),
        "finish_reason": output.finish_reason,
        "logprob_sum": total,
        "logprob_mean": mean,
        "seconds": seconds,
        "starts_in_thinking": starts_in_thinking,
    }


def token_shares(wall: float, token_counts: Sequence[int]) -> list[float]:
    """Split wall seconds across rows in proportion to their output tokens (evenly if all are 0)."""
    total = sum(token_counts)
    if total == 0:
        return [wall / len(token_counts)] * len(token_counts) if token_counts else []
    return [wall * k / total for k in token_counts]


def library_versions(names: Sequence[str] = LIBRARIES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def resolve_temperature(temperature: float | None, samples: int) -> float:
    """The given temperature, else greedy (0) for 1 sample and 1.0 for several."""
    if temperature is not None:
        return temperature
    return 0.0 if samples == 1 else 1.0


def load_records(split: str | None, questions: Path | None, data_root: Path) -> list[dict]:
    """A split's records (from data_root/questions.jsonl) or every record of a questions file."""
    if split is not None:
        return make_splits.load_split(split, questions_path=data_root / "questions.jsonl")
    return make_splits.read_questions(questions)


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def meta_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".jsonl") + ".meta.json")


def run(args: argparse.Namespace) -> dict:
    """Load the questions and the model, generate, and write the rows and the meta file. Returns the meta dict."""
    # Imported here so the module loads on a laptop without vLLM.
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    thinking = args.thinking == "on"
    allow_abstain = not args.no_abstain
    temperature = resolve_temperature(args.temperature, args.samples)
    out = args.out or default_out(args.model, thinking, args.lora, allow_abstain, args.samples)

    records = load_records(args.split, args.questions, args.data_root)
    records = sample_questions(records, len(records) if args.n is None else args.n, args.sample_seed)
    if not records:
        raise SystemExit("no questions to run")

    # Prompts are built and tokenized before the model loads, so a prompt error costs no GPU time.
    # add_special_tokens=False: the chat template already holds every special token it wants.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    schemas: dict = {}
    prompt_texts = []
    for r in records:
        # A question from an outside benchmark (data/outside/) carries its own layout.
        schema = None if r.get("schema_text") else load_schema(args.data_root, r["schema_id"], schemas)
        prompt_texts.append(build_prompt(tokenizer, schema, r, thinking, allow_abstain))
    prompt_ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in prompt_texts]
    opens = {r["question_id"]: opens_thinking(t) for r, t in zip(records, prompt_texts, strict=True)}

    llm_kwargs = {
        "model": args.model,
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
    }
    lora_request = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        llm_kwargs |= {"enable_lora": True, "max_lora_rank": args.max_lora_rank}
        lora_request = LoRARequest(slug(args.lora), 1, args.lora)
    llm = LLM(**llm_kwargs)

    # One request per (question, sample), each with its own seed, so a sample does not depend on the batch.
    keys = [(r["question_id"], s) for r in records for s in range(args.samples)]
    by_id = dict(zip((r["question_id"] for r in records), prompt_ids, strict=True))
    params = [
        SamplingParams(
            temperature=temperature,
            max_tokens=args.max_tokens,
            seed=request_seed(args.seed, qid, s),
            logprobs=0,  # 0 extra candidates: only the picked token's log-probability
        )
        for qid, s in keys
    ]
    started = time.perf_counter()
    results = llm.generate(
        [{"prompt_token_ids": by_id[qid]} for qid, _ in keys], params, lora_request=lora_request, use_tqdm=True
    )
    wall = time.perf_counter() - started

    completions = [res.outputs[0] for res in results]
    seconds = token_shares(wall, [len(c.token_ids) for c in completions])
    rows = [
        make_row(
            qid,
            c,
            model=args.model,
            lora=args.lora,
            thinking=thinking,
            allow_abstain=allow_abstain,
            sample=s,
            seconds=sec,
            starts_in_thinking=opens[qid],
        )
        for (qid, s), c, sec in zip(keys, completions, seconds, strict=True)
    ]
    write_jsonl(out, rows)

    out_tokens = sum(r["completion_tokens"] for r in rows)
    meta = {
        "settings": {
            "model": args.model,
            "lora": args.lora,
            "thinking": thinking,
            "allow_abstain": allow_abstain,
            "samples": args.samples,
            "temperature": temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_lora_rank": args.max_lora_rank if args.lora else None,
            "split": args.split,
            "questions": str(args.questions) if args.questions else None,
            "n": args.n,
            "sample_seed": args.sample_seed,
            "data_root": str(args.data_root),
        },
        "versions": library_versions(),
        "system_prompt": prompt.SYSTEM_PROMPT if allow_abstain else prompt.BASELINE_SYSTEM_PROMPT,
        "questions": len(records),
        "questions_by_kind": dict(sorted(Counter(r["kind"] for r in records).items())),
        "rows": len(rows),
        "prompt_tokens": sum(len(p) for p in prompt_ids) * args.samples,
        "completion_tokens": out_tokens,
        "hit_length_cap": sum(r["finish_reason"] == "length" for r in rows),
        "wall_seconds": wall,
        "tokens_per_second": out_tokens / wall if wall > 0 else None,
        "out": str(out),
    }
    meta_path(out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows, {out_tokens:,} output tokens in {wall:.1f} s; wrote {out}")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hugging Face id or local path, e.g. Qwen/Qwen3.5-2B")
    ap.add_argument("--lora", default=None, help="LoRA adapter directory to apply to --model")
    ap.add_argument("--max-lora-rank", type=int, default=16, help="must be at least the adapter's rank (plan: r=16)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="output token cap per answer")
    ap.add_argument("--temperature", type=float, default=None, help="default 0 for 1 sample, 1.0 for several")
    ap.add_argument("--samples", type=int, default=1, help="outputs per question")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=8192, help="prompt plus output tokens")
    ap.add_argument("--thinking", choices=("on", "off"), required=True, help="the chat template's thinking switch")
    ap.add_argument("--no-abstain", action="store_true", help="the accuracy-only baseline's prompt")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=make_splits.SPLITS, help="a split from data/splits/splits.json")
    source.add_argument("--questions", type=Path, help="a questions JSONL file")
    ap.add_argument("--n", type=int, default=None, help="sample this many questions, in proportion by kind")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed for --n")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT, help="holds questions.jsonl and <schema_id>/")
    ap.add_argument("--out", type=Path, default=None, help="default runs/zero_shot/<model>__think-<on|off>.jsonl")
    args = ap.parse_args(argv)
    if args.samples < 1:
        ap.error("--samples must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
