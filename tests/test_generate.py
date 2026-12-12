"""Tests for the generation script (plan steps 3.2 and 7.4), with fakes standing in for vLLM and the tokenizer."""

from __future__ import annotations

import json
import math
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import generate as g

QUESTIONS = g.DATA_ROOT / "questions.jsonl"
SPLITS_FILE = g.ROOT / "data" / "splits" / "splits.json"
needs_data = pytest.mark.skipif(not QUESTIONS.exists(), reason="data/instances/questions.jsonl not generated")
QWEN_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-2B"

TINY = {
    "schema_id": "tiny",
    "tables": [
        {
            "name": "stores",
            "primary_key": "store_id",
            "columns": [
                {"name": "store_id", "type": "integer", "role": "id"},
                {"name": "city", "type": "text", "role": "category", "values": ["Austin", "Boston"]},
            ],
        }
    ],
}


def records(counts: dict[str, int]) -> list[dict]:
    out = []
    for kind, k in counts.items():
        out += [{"question_id": f"{kind}{i}", "kind": kind} for i in range(k)]
    # Interleave kinds, so "input order" is not the same as "grouped by kind".
    return sorted(out, key=lambda r: (int(r["question_id"].lstrip("abcdefghijklmnopqrstuvwxyz_")), r["kind"]))


def completion(text="ok", token_ids=(5, 6), finish_reason="stop", logprobs="auto"):
    if logprobs == "auto":
        logprobs = [{t: SimpleNamespace(logprob=-0.5)} for t in token_ids]
    return SimpleNamespace(text=text, token_ids=list(token_ids), finish_reason=finish_reason, logprobs=logprobs)


# --- sample_questions ---


def test_sample_is_proportional_by_kind():
    recs = records({"answerable": 70, "unanswerable": 10, "ambiguous": 10, "out_of_scope": 10})
    picked = g.sample_questions(recs, 20, seed=0)
    assert Counter(r["kind"] for r in picked) == {
        "answerable": 14,
        "unanswerable": 2,
        "ambiguous": 2,
        "out_of_scope": 2,
    }


def test_sample_gives_leftover_seats_to_largest_remainders():
    # Shares of 10 seats: a 5.0, b 3.33, c 1.67 -> floors 5, 3, 1, and the 1 seat left goes to c.
    recs = records({"a": 30, "b": 20, "c": 10})
    picked = g.sample_questions(recs, 10, seed=1)
    assert Counter(r["kind"] for r in picked) == {"a": 5, "b": 3, "c": 2}


def test_sample_is_deterministic_and_seeded():
    recs = records({"answerable": 50, "unanswerable": 50})
    first = g.sample_questions(recs, 10, seed=3)
    assert first == g.sample_questions(recs, 10, seed=3)
    assert first != g.sample_questions(recs, 10, seed=4)


def test_sample_keeps_input_order():
    recs = records({"answerable": 40, "unanswerable": 40})
    picked = g.sample_questions(recs, 12, seed=0)
    position = {id(r): i for i, r in enumerate(recs)}
    assert [position[id(r)] for r in picked] == sorted(position[id(r)] for r in picked)


@pytest.mark.parametrize("n", [5, 6])
def test_sample_n_at_or_above_size_returns_all_in_order(n):
    recs = records({"answerable": 3, "unanswerable": 2})
    assert g.sample_questions(recs, n, seed=0) == recs


def test_sample_rejects_negative_n():
    with pytest.raises(ValueError):
        g.sample_questions(records({"a": 3}), -1)


# --- names and seeds ---


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Qwen/Qwen3.5-0.8B", "Qwen--Qwen3.5-0.8B"),
        ("Qwen/Qwen3.5-9B", "Qwen--Qwen3.5-9B"),
        ("/workspace/runs/c1/final/", "c1--final"),
        ("C:\\ckpt\\c0.5 run\\step-200", "c0.5_run--step-200"),
        ("merged", "merged"),
    ],
)
def test_slug(name, expected):
    assert g.slug(name) == expected


def test_default_out_names():
    assert g.default_out("Qwen/Qwen3.5-2B", True) == g.OUT_DIR / "Qwen--Qwen3.5-2B__think-on.jsonl"
    assert g.default_out("Qwen/Qwen3.5-2B", False) == g.OUT_DIR / "Qwen--Qwen3.5-2B__think-off.jsonl"
    tagged = g.default_out("Qwen/Qwen3.5-2B", False, lora="runs/c1/final", allow_abstain=False, samples=5)
    assert tagged.name == "Qwen--Qwen3.5-2B__lora-c1--final__think-off__no-abstain__samples-5.jsonl"
    assert g.OUT_DIR == g.ROOT / "runs" / "zero_shot"


def test_meta_path_sits_beside_the_rows():
    assert g.meta_path(Path("runs/x/a.b.jsonl")) == Path("runs/x/a.b.meta.json")


def test_request_seed_depends_on_identity_only():
    a = g.request_seed(0, "q1", 0)
    assert a == g.request_seed(0, "q1", 0)
    assert len({a, g.request_seed(0, "q1", 1), g.request_seed(0, "q2", 0), g.request_seed(1, "q1", 0)}) == 4
    assert 0 <= a < 2**31


@pytest.mark.parametrize(("given", "samples", "expected"), [(None, 1, 0.0), (None, 5, 1.0), (0.7, 1, 0.7)])
def test_resolve_temperature(given, samples, expected):
    assert g.resolve_temperature(given, samples) == expected


def test_token_shares():
    assert g.token_shares(10.0, [1, 3, 6]) == pytest.approx([1.0, 3.0, 6.0])
    assert g.token_shares(4.0, [0, 0]) == [2.0, 2.0]
    assert g.token_shares(4.0, []) == []


# --- log-probabilities ---


def test_logprob_stats_sums_the_picked_tokens_only():
    logprobs = [
        {7: SimpleNamespace(logprob=-0.25), 99: SimpleNamespace(logprob=-0.01)},
        {8: SimpleNamespace(logprob=-1.0)},
    ]
    assert g.logprob_stats([7, 8], logprobs) == (pytest.approx(-1.25), pytest.approx(-0.625))


def test_logprob_stats_accepts_bare_floats():
    assert g.logprob_stats([1], [{1: -2.0}]) == (-2.0, -2.0)


def test_logprob_stats_none_when_missing_or_empty():
    assert g.logprob_stats([1, 2], None) == (None, None)
    assert g.logprob_stats([], []) == (None, None)


def test_logprob_stats_none_when_not_finite():
    assert g.logprob_stats([1], [{1: SimpleNamespace(logprob=-math.inf)}]) == (None, None)


def test_logprob_stats_rejects_mismatches():
    with pytest.raises(ValueError):
        g.logprob_stats([1, 2], [{1: -0.1}])
    with pytest.raises(ValueError):
        g.logprob_stats([1], [{2: -0.1}])


# --- rows ---

ROW_SETTINGS = {"model": "Qwen/Qwen3.5-2B", "lora": None, "thinking": False, "allow_abstain": True}


def test_make_row_has_exactly_the_agreed_fields():
    row = g.make_row("q1", completion("SELECT 1", (5, 6, 7)), sample=2, seconds=0.5, **ROW_SETTINGS)
    assert tuple(row) == g.FIELDS
    assert row == {
        "question_id": "q1",
        "model": "Qwen/Qwen3.5-2B",
        "lora": None,
        "thinking": False,
        "allow_abstain": True,
        "sample": 2,
        "completion": "SELECT 1",
        "completion_tokens": 3,
        "finish_reason": "stop",
        "logprob_sum": pytest.approx(-1.5),
        "logprob_mean": pytest.approx(-0.5),
        "seconds": 0.5,
        "starts_in_thinking": False,
    }
    json.dumps(row)


def test_make_row_keeps_length_cap_and_missing_logprobs():
    row = g.make_row("q1", completion(finish_reason="length", logprobs=None), sample=0, seconds=0.0, **ROW_SETTINGS)
    assert row["finish_reason"] == "length"
    assert row["logprob_sum"] is None and row["logprob_mean"] is None


def test_make_row_keeps_other_finish_reasons_instead_of_raising():
    row = g.make_row("q1", completion(finish_reason="abort"), sample=0, seconds=0.0, **ROW_SETTINGS)
    assert row["finish_reason"] == "abort"


@pytest.mark.parametrize(
    ("text", "opens"),
    [
        ("<|im_start|>assistant\n<think>\n", True),
        ("<|im_start|>assistant\n<think>\n\n</think>\n\n", False),
        ("x", False),
    ],
)
def test_opens_thinking(text, opens):
    assert g.opens_thinking(text) is opens


# --- prompts ---


class FakeTokenizer:
    """Records the chat template call and renders messages as plain text."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        think = "THINK" if kwargs["enable_thinking"] else "NOTHINK"
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + f"<assistant>{think}"

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [ord(ch) % 50 for ch in text[:8]]}


def test_build_prompt_uses_frozen_prompt_and_explicit_thinking():
    tok = FakeTokenizer()
    record = {"question": "How many stores are in Austin?", "hidden_columns": []}
    text = g.build_prompt(tok, TINY, record, thinking=True)
    messages, kwargs = tok.calls[0]
    assert messages == g.prompt.build_messages(TINY, record, allow_abstain=True)
    assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
    assert text.endswith("THINK") and "How many stores are in Austin?" in text


def test_build_prompt_no_abstain_gives_baseline_prompt():
    tok = FakeTokenizer()
    g.build_prompt(tok, TINY, {"question": "Q?"}, thinking=False, allow_abstain=False)
    messages, kwargs = tok.calls[0]
    assert messages[0]["content"] == g.prompt.BASELINE_SYSTEM_PROMPT
    assert kwargs["enable_thinking"] is False


def test_build_prompt_rejects_non_bool_thinking():
    with pytest.raises(TypeError):
        g.build_prompt(FakeTokenizer(), TINY, {"question": "Q?"}, thinking=None)


def test_load_schema_reads_once_with_cache(tmp_path):
    (tmp_path / "tiny").mkdir()
    (tmp_path / "tiny" / "schema.json").write_text(json.dumps(TINY), encoding="utf-8")
    cache = {}
    assert g.load_schema(tmp_path, "tiny", cache) == TINY
    (tmp_path / "tiny" / "schema.json").unlink()
    assert g.load_schema(tmp_path, "tiny", cache) == TINY


# --- CLI ---


def test_parse_args_defaults():
    args = g.parse_args(["--model", "Qwen/Qwen3.5-4B", "--split", "dev", "--thinking", "off"])
    assert (args.max_tokens, args.samples, args.temperature, args.n, args.lora) == (1024, 1, None, None, None)
    assert args.data_root == g.DATA_ROOT and args.no_abstain is False and args.out is None


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "m", "--thinking", "off"],  # no question source
        ["--model", "m", "--thinking", "off", "--split", "dev", "--questions", "q.jsonl"],  # both sources
        ["--model", "m", "--split", "dev"],  # thinking left to the model's default
        ["--model", "m", "--thinking", "off", "--split", "nope"],
        ["--model", "m", "--thinking", "off", "--split", "dev", "--samples", "0"],
    ],
)
def test_parse_args_rejects(argv):
    with pytest.raises(SystemExit):
        g.parse_args(argv)


# --- the whole run, with vLLM and the tokenizer faked ---


class FakeLLM:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.generate_calls = []
        FakeLLM.instances.append(self)

    def generate(self, prompts, params, lora_request=None, use_tqdm=True):
        self.generate_calls.append((prompts, params, lora_request))
        outs = []
        for i, p in enumerate(prompts):
            ids = [1, 2, 3] if i % 2 == 0 else [4]
            reason = "stop" if i % 3 else "length"
            outs.append(SimpleNamespace(outputs=[completion(f"out{i}", ids, reason)], prompt_token_ids=p))
        return outs


@pytest.fixture
def fake_stack(monkeypatch):
    """Fake vllm, vllm.lora.request, and transformers modules, so run() needs no GPU or download."""
    FakeLLM.instances = []
    vllm = types.ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    lora_mod = types.ModuleType("vllm.lora.request")
    lora_mod.LoRARequest = lambda name, idx, path: SimpleNamespace(name=name, idx=idx, path=path)
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", lora_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return FakeLLM


def tiny_data(root: Path, n: int = 4) -> Path:
    (root / "tiny").mkdir(parents=True)
    (root / "tiny" / "schema.json").write_text(json.dumps(TINY), encoding="utf-8")
    kinds = ["answerable", "unanswerable"]
    lines = [
        json.dumps({"question_id": f"tiny__a{i}", "schema_id": "tiny", "kind": kinds[i % 2], "question": f"Q{i}?"})
        for i in range(n)
    ]
    path = root / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_writes_rows_and_meta(tmp_path, fake_stack):
    questions = tiny_data(tmp_path / "data")
    out = tmp_path / "out" / "rows.jsonl"
    argv = ["--model", "Qwen/Qwen3.5-2B", "--questions", str(questions), "--data-root", str(tmp_path / "data")]
    meta = g.run(g.parse_args([*argv, "--thinking", "on", "--samples", "2", "--out", str(out)]))

    rows = read_rows(out)
    assert [(r["question_id"], r["sample"]) for r in rows] == [(f"tiny__a{i}", s) for i in range(4) for s in (0, 1)]
    assert all(tuple(r) == g.FIELDS for r in rows)
    assert all(r["thinking"] is True and r["allow_abstain"] is True and r["lora"] is None for r in rows)
    assert {r["finish_reason"] for r in rows} == {"stop", "length"}
    assert sum(r["seconds"] for r in rows) == pytest.approx(meta["wall_seconds"])

    llm = fake_stack.instances[0]
    assert "enable_lora" not in llm.kwargs and llm.kwargs["max_model_len"] == 8192
    prompts, params, lora = llm.generate_calls[0]
    assert lora is None and all(set(p) == {"prompt_token_ids"} for p in prompts)
    assert {p.temperature for p in params} == {1.0}  # several samples default to 1.0
    assert {p.logprobs for p in params} == {0} and {p.max_tokens for p in params} == {1024}
    assert len({p.seed for p in params}) == len(params)

    on_disk = json.loads(g.meta_path(out).read_text(encoding="utf-8"))
    assert on_disk == meta
    assert meta["questions"] == 4 and meta["rows"] == 8
    assert meta["completion_tokens"] == sum(r["completion_tokens"] for r in rows)
    assert meta["hit_length_cap"] == sum(r["finish_reason"] == "length" for r in rows)
    assert meta["settings"]["temperature"] == 1.0 and meta["settings"]["thinking"] is True
    assert set(meta["versions"]) >= {"python", "vllm", "torch", "transformers"}


def test_run_with_lora_no_abstain_and_n(tmp_path, fake_stack):
    questions = tiny_data(tmp_path / "data", n=10)
    out = tmp_path / "rows.jsonl"
    argv = ["--model", "Qwen/Qwen3.5-2B", "--questions", str(questions), "--data-root", str(tmp_path / "data")]
    argv += ["--lora", "/ckpt/c1/final", "--no-abstain", "--n", "4", "--thinking", "off", "--out", str(out)]
    meta = g.run(g.parse_args(argv))

    rows = read_rows(out)
    assert len(rows) == 4 and Counter(meta["questions_by_kind"]) == {"answerable": 2, "unanswerable": 2}
    assert all(r["lora"] == "/ckpt/c1/final" and r["allow_abstain"] is False and r["sample"] == 0 for r in rows)
    llm = fake_stack.instances[0]
    assert llm.kwargs["enable_lora"] is True and llm.kwargs["max_lora_rank"] == 16
    _, params, lora = llm.generate_calls[0]
    assert lora.path == "/ckpt/c1/final" and lora.idx == 1
    assert {p.temperature for p in params} == {0.0}  # 1 sample defaults to greedy
    assert meta["system_prompt"] == g.prompt.BASELINE_SYSTEM_PROMPT


# --- real data ---


@needs_data
@pytest.mark.skipif(not SPLITS_FILE.exists(), reason="data/splits/splits.json missing")
def test_real_dev_sample_is_proportional():
    dev = g.load_records("dev", None, g.DATA_ROOT)
    picked = g.sample_questions(dev, 50, seed=0)
    assert len(picked) == 50
    total, kinds = Counter(r["kind"] for r in dev), Counter(r["kind"] for r in picked)
    for kind, k in total.items():
        assert abs(kinds[kind] - 50 * k / len(dev)) < 1


@needs_data
@pytest.mark.skipif(not SPLITS_FILE.exists(), reason="data/splits/splits.json missing")
def test_real_split_runs_end_to_end_with_fakes(tmp_path, fake_stack):
    out = tmp_path / "rows.jsonl"
    argv = ["--model", "Qwen/Qwen3.5-2B", "--split", "dev", "--n", "12", "--thinking", "off", "--out", str(out)]
    meta = g.run(g.parse_args(argv))
    assert meta["questions"] == 12 and len(read_rows(out)) == 12


@needs_data
@pytest.mark.skipif(not QWEN_CACHE.exists(), reason="Qwen3.5-2B tokenizer not in the Hugging Face cache")
def test_real_qwen_template_sets_thinking(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    record = g.make_splits.read_questions(QUESTIONS)[0]
    schema = g.load_schema(g.DATA_ROOT, record["schema_id"])
    on = g.build_prompt(tok, schema, record, thinking=True)
    off = g.build_prompt(tok, schema, record, thinking=False)
    assert on.endswith("<|im_start|>assistant\n<think>\n")
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert record["question"] in on and on.startswith("<|im_start|>system\n" + g.prompt.SYSTEM_PROMPT)
