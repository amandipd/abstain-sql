"""Tests for the training script (plan steps 4.3, 4.4, 4.5), without TRL: the laptop cannot import it."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from eval import generate
from train import grpo_train as gt

CONFIG_DIRS = (gt.ROOT / "train" / "configs", gt.ROOT / "archive" / "train" / "configs")  # finished runs moved
CONFIGS = sorted(p for folder in CONFIG_DIRS for p in folder.glob("*.yaml"))
SITE = gt.ROOT / ".venv" / "Lib" / "site-packages"
QUESTIONS = generate.DATA_ROOT / "questions.jsonl"
SPLITS_FILE = gt.ROOT / "data" / "splits" / "splits.json"
needs_data = pytest.mark.skipif(
    not (QUESTIONS.exists() and SPLITS_FILE.exists()), reason="data/instances or data/splits not generated"
)
QWEN_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-2B"

MINIMAL = {
    "run_name": "t",
    "model": "Qwen/Qwen3.5-2B",
    "enable_thinking": False,
    "c": 1.0,
    "seed": 0,
    "round": 0,
    "max_steps": 10,
    "train_questions": "split:train",
}


def cfg(**changes) -> dict:
    return gt.resolve_config({**MINIMAL, **changes})


# --- the config ---


def test_defaults_carry_the_plan_settings():
    c = cfg()
    assert c["loss_type"] == "dr_grpo" and c["scale_rewards"] is False and c["beta"] == 0.0
    assert c["num_generations"] == 8 and c["learning_rate"] == 1e-6 and c["epsilon"] == 0.2
    assert c["mask_truncated_completions"] is True and c["max_completion_length"] == 512
    assert c["lora_r"] == 16 and c["use_vllm"] is True and c["vllm_mode"] == "colocate"
    assert c["vllm_gpu_memory_utilization"] == 0.3 and c["save_steps"] == 25 and c["logging_steps"] == 1
    assert c["collapse_threshold"] == 0.5 and c["collapse_window"] == 25
    assert c["init_checkpoint"] is None and c["allow_abstain"] is True and c["num_questions"] is None


def test_defaults_are_not_shared_between_configs():
    a = cfg()
    a["lora_target_modules"].append("lm_head")
    assert "lm_head" not in cfg()["lora_target_modules"]


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown config keys.*lr"):
        cfg(lr=1e-5)


def test_missing_key_is_rejected():
    raw = dict(MINIMAL)
    del raw["c"]
    with pytest.raises(ValueError, match="missing config keys"):
        gt.resolve_config(raw)


@pytest.mark.parametrize(
    "changes",
    [
        {"learning_rate": "1e-6"},  # what YAML makes of a bare 1e-6
        {"enable_thinking": True},  # decision D2
        {"max_steps": True},
        {"max_steps": 0},
        {"c": -1},
        {"seed": 1.5},
        {"allow_abstain": "yes"},
        {"train_questions": "split:dev"},
        {"train_questions": "split:test"},
        {"train_questions": "questions.csv"},
        {"loss_type": "ppo"},
        {"scale_rewards": "maybe"},
        {"num_generations": 1},
        {"vllm_gpu_memory_utilization": 1.5},
        {"lora_target_modules": []},
        {"run_name": "a b"},
        {"num_questions": 0},
    ],
)
def test_bad_values_are_rejected(changes):
    with pytest.raises(ValueError):
        cfg(**changes)


def test_yaml_bare_exponent_is_a_string_and_is_caught(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(MINIMAL) + "learning_rate: 1e-6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learning_rate"):
        gt.load_config(path)


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_every_config_loads(path):
    c = gt.load_config(path)
    assert c["enable_thinking"] is False
    assert c["learning_rate"] == 1e-6
    assert c["run_name"] == path.stem


def test_the_three_configs_exist_with_their_plan_settings():
    by_name = {p.stem: gt.load_config(p) for p in CONFIGS}
    smoke, round0, dry = by_name["smoke_2b_c1"], by_name["round0_2b_c1"], by_name["dryrun_0p8b"]
    assert smoke["model"] == "Qwen/Qwen3.5-2B" and smoke["c"] == 1 and smoke["max_steps"] == 20
    assert smoke["train_questions"] == "split:train" and smoke["save_steps"] < smoke["max_steps"]
    assert round0["max_steps"] == 300 and round0["c"] == 1 and round0["save_steps"] == 25
    assert dry["model"] == "Qwen/Qwen3.5-0.8B" and dry["max_steps"] == 2 and dry["num_questions"] == 4
    assert dry["num_generations"] == 4 and dry["max_completion_length"] == 128 and dry["save_steps"] == 1
    for c in (smoke, round0):
        assert gt.batch_layout(c) == {"completions_per_step": 64, "questions_per_step": 8}


def test_the_round0_baseline_matches_the_abstention_run_but_cannot_decline():
    by_name = {p.stem: gt.load_config(p) for p in CONFIGS}
    acc, abst = by_name["round0_2b_acc"], by_name["round0_2b_c1"]
    assert acc["allow_abstain"] is False and abst["allow_abstain"] is True
    same = {k for k in abst if k not in ("run_name", "allow_abstain")}
    assert {k: acc[k] for k in same} == {k: abst[k] for k in same}
    assert acc["log_completions"] is True and abst["log_completions"] is True


def test_trim_also_cuts_the_completions_log_past_a_checkpoint(tmp_path):
    path = tmp_path / gt.COMPLETIONS_FILE
    path.write_text("".join(f'{{"step": {s}, "completion": "x"}}\n' for s in (24, 25, 25, 26, 27)), encoding="utf-8")
    assert gt.trim_metrics(path, 25) == 2
    assert [json.loads(line)["step"] for line in path.read_text(encoding="utf-8").splitlines()] == [24, 25, 25]


# --- the GRPOConfig keywords against TRL 1.19's source ---


def _dataclass_fields(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
    raise AssertionError(f"{class_name} not found in {path}")


@pytest.fixture(scope="module")
def grpo_config_fields() -> set[str]:
    trl_dir = SITE / "trl" / "trainer"
    if not (trl_dir / "grpo_config.py").exists():
        pytest.skip("TRL is not installed in .venv")
    version = next(SITE.glob("trl-*.dist-info")).name
    assert version == "trl-1.19.0.dist-info", version
    # GRPOConfig extends TRL's _BaseConfig, which extends transformers' TrainingArguments.
    return (
        _dataclass_fields(trl_dir / "grpo_config.py", "GRPOConfig")
        | _dataclass_fields(trl_dir / "base_config.py", "_BaseConfig")
        | _dataclass_fields(SITE / "transformers" / "training_args.py", "TrainingArguments")
    )


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
@pytest.mark.parametrize("model_loaded", [False, True])
def test_grpo_keywords_exist_in_trl_1_19(grpo_config_fields, path, model_loaded):
    kwargs = gt.grpo_kwargs(gt.load_config(path), "out", [1.0, 0, 0, 0, 0], model_loaded=model_loaded)
    assert set(kwargs) <= grpo_config_fields, sorted(set(kwargs) - grpo_config_fields)


def test_grpo_keywords_carry_the_plan_values():
    kwargs = gt.grpo_kwargs(cfg(), "out", [1.0, 0.0])
    assert kwargs["loss_type"] == "dr_grpo" and kwargs["scale_rewards"] == "none" and kwargs["beta"] == 0.0
    assert kwargs["epsilon"] == 0.2 and kwargs["mask_truncated_completions"] is True
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    assert kwargs["reward_weights"] == [1.0, 0.0] and kwargs["remove_unused_columns"] is False
    assert kwargs["save_only_model"] is False and kwargs["model_init_kwargs"] == {"dtype": "bfloat16"}
    assert gt.grpo_kwargs(cfg(scale_rewards=True), "out", [1.0])["scale_rewards"] == "group"
    assert gt.grpo_kwargs(cfg(), "out", [1.0], model_loaded=True)["model_init_kwargs"] is None


# --- batch arithmetic ---


def test_batch_rule():
    assert gt.batch_layout(cfg(per_device_train_batch_size=4, gradient_accumulation_steps=2, num_generations=4)) == {
        "completions_per_step": 8,
        "questions_per_step": 2,
    }
    with pytest.raises(ValueError, match="divisible by num_generations"):
        cfg(per_device_train_batch_size=3, gradient_accumulation_steps=2, num_generations=4)
    with pytest.raises(ValueError, match="questions each step draws"):
        cfg(num_questions=7)  # 8 questions per step by default


# --- the collapse alarm ---


def rising(start: float, n: int, step: float = 0.01) -> list[float]:
    return [start + i * step for i in range(n)]


def test_alarm_fires_on_a_rising_series_above_the_threshold():
    assert gt.collapse_alarm(rising(0.55, 25), 0.5, 25)
    assert gt.collapse_alarm([0.1] * 40 + rising(0.6, 25), 0.5, 25)


@pytest.mark.parametrize(
    "series",
    [
        rising(0.25, 25),  # rising but below the threshold
        rising(0.9, 25, -0.01),  # above but falling
        [0.7] * 25,  # above but flat
        rising(0.55, 24),  # too short to judge
        rising(0.45, 25),  # starts below: the window must sit wholly above
    ],
)
def test_alarm_stays_quiet(series):
    assert not gt.collapse_alarm(series, 0.5, 25)


def test_alarm_skips_missing_values():
    series = rising(0.55, 25)
    series[3:3] = [None, float("nan")]
    assert gt.collapse_alarm(series, 0.5, 25)


def test_alarm_tolerates_noise_on_a_rising_trend():
    noisy = [0.6 + 0.01 * i + (0.03 if i % 2 else -0.03) for i in range(25)]
    assert gt.collapse_alarm(noisy, 0.5, 25)


def test_recorder_writes_metrics_and_the_alarm_once(tmp_path):
    ticks = iter(range(0, 1000, 2))
    rec = gt.MetricsRecorder(tmp_path, threshold=0.5, window=3, clock=lambda: float(next(ticks)))
    for step, value in enumerate([0.1, 0.6, 0.7, 0.8, 0.9], start=1):
        rec.record(step, {gt.ALARM_KEY: value, "frac_reward_zero_std": 0.25, "odd": float("nan")}, {"x": 1})
    rows = [json.loads(line) for line in (tmp_path / gt.METRICS_FILE).read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[1]["seconds_per_step"] == 2.0 and rows[0]["odd"] is None and rows[0]["x"] == 1
    alarm = (tmp_path / gt.ALARM_FILE).read_text().splitlines()
    assert len(alarm) == 1 and "step 4:" in alarm[0]  # fires when the 3-step window first sits above 0.5


def test_recorder_carries_history_across_a_resume(tmp_path):
    rec = gt.MetricsRecorder(tmp_path, threshold=0.5, window=3)
    rec.record(1, {gt.ALARM_KEY: 0.6})
    rec.record(2, {gt.ALARM_KEY: 0.7})
    assert not (tmp_path / gt.ALARM_FILE).exists()
    again = gt.MetricsRecorder(tmp_path, threshold=0.5, window=3)
    again.record(3, {gt.ALARM_KEY: 0.8})
    assert (tmp_path / gt.ALARM_FILE).exists()


# --- checkpoints and resume ---


def make_checkpoint(root: Path, step: int, complete: bool = True) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    if complete:
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return path


def test_resume_auto_picks_the_latest_complete_checkpoint(tmp_path):
    make_checkpoint(tmp_path, 1)
    three = make_checkpoint(tmp_path, 3)
    make_checkpoint(tmp_path, 10, complete=False)  # a save cut off mid-write
    (tmp_path / "checkpoint-x").mkdir()
    (tmp_path / "final").mkdir()
    assert [s for s, _ in gt.checkpoints(tmp_path)] == [1, 3]
    assert gt.resolve_resume("auto", tmp_path) == three
    assert gt.checkpoint_step(three) == 3


def test_resume_auto_without_checkpoints_starts_fresh(tmp_path):
    assert gt.resolve_resume("auto", tmp_path) is None
    assert gt.resolve_resume("auto", tmp_path / "missing") is None


def test_resume_none_and_explicit_path(tmp_path):
    one = make_checkpoint(tmp_path, 1)
    make_checkpoint(tmp_path, 3)
    assert gt.resolve_resume("none", tmp_path) is None
    assert gt.resolve_resume(str(one), tmp_path) == one
    with pytest.raises(FileNotFoundError):
        gt.resolve_resume(str(tmp_path / "checkpoint-9"), tmp_path)


def test_trim_metrics_drops_steps_past_the_checkpoint(tmp_path):
    path = tmp_path / gt.METRICS_FILE
    path.write_text("".join(json.dumps({"step": s}) + "\n" for s in (1, 2, 3, 4)))
    assert gt.trim_metrics(path, 2) == 2
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [1, 2]
    assert gt.trim_metrics(tmp_path / "missing.jsonl", 2) == 0


# --- the training questions and their prompts ---


class StubTokenizer:
    """Records apply_chat_template's keyword arguments and renders the messages as plain text."""

    def __init__(self):
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        think = "<think>\n" if kwargs.get("enable_thinking") else "<think>\n\n</think>\n\n"
        body = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return body + "<assistant>\n" + think

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([0] if add_special_tokens else []) + [ord(ch) for ch in text]}


@needs_data
@pytest.mark.parametrize("allow_abstain", [True, False])
def test_examples_match_eval_prompts_with_thinking_off(allow_abstain):
    records = gt.select_records(cfg(num_questions=8, allow_abstain=allow_abstain))[:3]
    tok = StubTokenizer()
    rows = gt.build_examples(records, tok, generate.DATA_ROOT, allow_abstain=allow_abstain)
    assert [r["question_id"] for r in rows] == [r["question_id"] for r in records]
    assert all(set(r) == {"prompt", "question_id"} for r in rows)
    assert all(call["enable_thinking"] is False and call["tokenize"] is False for call in tok.calls)
    assert all(call["add_generation_prompt"] is True for call in tok.calls)
    for row, record in zip(rows, records, strict=True):
        schema = generate.load_schema(generate.DATA_ROOT, record["schema_id"])
        expected = generate.build_prompt(StubTokenizer(), schema, record, thinking=False, allow_abstain=allow_abstain)
        assert row["prompt"] == expected
        assert record["question"] in row["prompt"]
        assert row["prompt"].endswith("</think>\n\n")


@needs_data
def test_a_template_that_ignores_the_switch_is_refused():
    class AlwaysThinks(StubTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return super().apply_chat_template(messages, **(kwargs | {"enable_thinking": True}))

    records = gt.select_records(cfg(num_questions=8))[:1]
    with pytest.raises(ValueError, match="thinking block"):
        gt.build_examples(records, AlwaysThinks(), generate.DATA_ROOT, allow_abstain=True)


@needs_data
def test_baseline_keeps_only_answerable_questions():
    records = gt.select_records(cfg(allow_abstain=False))
    assert records and {r["kind"] for r in records} == {"answerable"}
    full = gt.select_records(cfg())
    assert {r["kind"] for r in full} > {"answerable"}


@needs_data
def test_sample_is_seeded_and_proportional():
    a = gt.select_records(cfg(num_questions=40, seed=1))
    b = gt.select_records(cfg(num_questions=40, seed=1))
    c = gt.select_records(cfg(num_questions=40, seed=2))
    assert [r["question_id"] for r in a] == [r["question_id"] for r in b] != [r["question_id"] for r in c]
    assert len(a) == 40 and sum(r["kind"] == "answerable" for r in a) >= 25


def test_records_from_a_jsonl_file(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"question_id": "q1", "kind": "answerable", "schema_id": "s"},
        {"question_id": "q2", "kind": "ambiguous", "schema_id": "s"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [r["question_id"] for r in gt.select_records(cfg(train_questions=str(path)))] == ["q1", "q2"]
    assert [r["question_id"] for r in gt.select_records(cfg(train_questions=str(path), allow_abstain=False))] == ["q1"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:1]))
    with pytest.raises(ValueError, match="repeat"):
        gt.select_records(cfg(train_questions=str(path)))


def test_tokenization_check_catches_added_special_tokens():
    with pytest.raises(RuntimeError, match="special tokens"):
        gt.check_tokenization(StubTokenizer(), "hello")


@needs_data
@pytest.mark.skipif(not QWEN_CACHE.exists(), reason="Qwen3.5-2B tokenizer not in the Hugging Face cache")
def test_real_qwen_prompts_have_thinking_off(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", padding_side="left", truncation_side="left")
    records = gt.select_records(cfg(num_questions=8))[:3]
    rows = gt.build_examples(records, tok, generate.DATA_ROOT, allow_abstain=True)
    for row, record in zip(rows, records, strict=True):
        schema = generate.load_schema(generate.DATA_ROOT, record["schema_id"])
        assert row["prompt"] == generate.build_prompt(tok, schema, record, thinking=False)
        assert row["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        gt.check_tokenization(tok, row["prompt"])  # TRL's add_special_tokens=True adds nothing for Qwen


# --- the module stays importable without the GPU stack ---


def test_import_pulls_in_no_training_library():
    code = (
        "import sys, train.grpo_train; "
        "bad = [m for m in ('trl', 'peft', 'transformers', 'datasets', 'torch', 'vllm') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], cwd=gt.ROOT, check=True)


def test_cli_arguments():
    args = gt.parse_args(["--config", "train/configs/dryrun_0p8b.yaml", "--max-steps", "1", "--output-dir", "o"])
    assert args.resume == "auto" and args.max_steps == 1 and args.output_dir == Path("o")
    assert gt.parse_args(["--config", "x.yaml", "--resume", "none"]).resume == "none"
