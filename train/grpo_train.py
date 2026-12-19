"""Train one GRPO run from one YAML config: TRL GRPOTrainer, vLLM colocate, LoRA (plan steps 4.3, 4.4, 4.5).

Every run reads one file from train/configs/ and nothing else decides its settings. Run it from the repo root:

    python -m train.grpo_train --config train/configs/smoke_2b_c1.yaml
    python -m train.grpo_train --config train/configs/dryrun_0p8b.yaml --output-dir /outputs/dryrun --max-steps 1
    python -m train.grpo_train --config train/configs/dryrun_0p8b.yaml --output-dir /outputs/dryrun --resume auto

What the run writes to its output folder:

    run_config.json       the resolved config, the GRPOConfig keywords, library versions, the question count
    metrics.jsonl         one line per TRL log: the step, wall time, seconds per step, peak GPU memory, and
                          every number TRL logged (rewards/<name>/mean, frac_reward_zero_std, completions/...)
    ALARM.txt             only if the collapse alarm fired (step 4.4); the run keeps going
    checkpoint-N/         the LoRA adapter plus optimizer state every save_steps steps, the newest few kept
    final/                the last adapter, the one evaluation merges into the base model (step 7.4)

Prompts. I build every prompt with eval/generate.py's build_prompt(), the function evaluation uses, so a training
prompt is byte-identical to the evaluation prompt for the same question. Thinking is off (decision D2): the config
must say enable_thinking: false, build_prompt passes it to the chat template, and GRPOConfig.chat_template_kwargs
carries it too. TRL 1.19 never templates a plain-string prompt (GRPOTrainer._tokenize_prompts tokenizes it with
processing_class(text=...)), so that second switch is a backstop rather than the mechanism.

The reward comes from train/reward.py: sql_reward with weight 1, and 4 logging metrics with weight 0.

TRL, PEFT, transformers and datasets are imported only inside train(): on the laptop, Windows Application Control
blocks a pyarrow DLL that `import trl` loads, and every other function here is tested there without them.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from data import make_splits
from data.generator import prompt
from eval import generate

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs" / "train"

logger = logging.getLogger("grpo_train")

ANSWERABLE = "answerable"
SPLIT_PREFIX = "split:"
TRAIN_SPLIT = "train"  # training reads only the train split: dev, calibration, test and held_out stay unseen
METRICS_FILE = "metrics.jsonl"
COMPLETIONS_FILE = "completions.jsonl"  # every graded completion, for the step 6.2 hand audit
ALARM_FILE = "ALARM.txt"
RUN_CONFIG_FILE = "run_config.json"
FINAL_DIR = "final"
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
ALARM_KEY = "rewards/declined_answerable/mean"  # share of answerable questions declined, from train/reward.py
LIBRARIES = ("trl", "peft", "transformers", "datasets", "accelerate", "vllm", "torch")

# Training runs on 1 GPU. The batch rule below counts processes, and train/reward.py's group_all_declined
# assumes it sees a whole generation batch in one call, which holds only with 1 process.
NUM_PROCESSES = 1

# TRL 1.19's loss types (GRPOConfig.loss_type help text, trl/trainer/grpo_config.py line 819).
LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")
# scale_rewards: False divides by nothing (Dr. GRPO); True divides by the group's spread (the one check run).
SCALE_REWARDS = {False: "none", True: "group", "none": "none", "group": "group", "batch": "batch"}

# Linear layers of Qwen3.5's text model (transformers/models/qwen3_5/modeling_qwen3_5.py): q/k/v/o_proj in the
# full-attention layers, in_proj_qkv/in_proj_z/out_proj in the linear-attention layers (3 of every 4), and the MLP.
# Listing names rather than "all-linear" keeps LoRA off the vision tower, whose layers are qkv, proj, linear_fc1/2.
QWEN35_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

REQUIRED = ("run_name", "model", "enable_thinking", "c", "seed", "round", "max_steps", "train_questions")
DEFAULTS: dict = {
    # What the run is
    "init_checkpoint": None,  # a LoRA adapter folder to start from (decision D10), or null for a fresh adapter
    "allow_abstain": True,  # False: the accuracy-only baseline's prompt and reward, answerable questions only
    "decline_penalty": 0.0,  # subtracted for declining an answerable question (plan step 7A.13); 0 is plan.md's reward
    "num_questions": None,  # null: every question; else a seeded sample, in proportion by kind
    "log_completions": True,  # append every graded completion to completions.jsonl (plan step 6.2's audit)
    "data_root": "data/instances",  # holds questions.jsonl and <schema_id>/schema.json and the database copies
    "dtype": "bfloat16",  # the base model's weights; TRL's own default is float32
    # GRPO (plan "Decisions already made", Loss settings)
    "num_generations": 8,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-6,
    "lr_scheduler_type": "linear",  # the transformers default, named so it can change
    "max_completion_length": 512,
    "temperature": 1.0,
    "loss_type": "dr_grpo",
    "scale_rewards": False,
    "beta": 0.0,
    "epsilon": 0.2,
    "mask_truncated_completions": True,
    # LoRA
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,  # dropout would make the trained log-probabilities differ from vLLM's sampling ones
    "lora_target_modules": list(QWEN35_TARGETS),
    # vLLM
    "use_vllm": True,
    "vllm_mode": "colocate",
    "vllm_gpu_memory_utilization": 0.3,
    "vllm_max_model_length": 4096,  # prompts average about 560 tokens; without a cap vLLM sizes for 262,144
    # Checkpoints and logs
    "save_steps": 25,
    "save_total_limit": 4,
    "logging_steps": 1,
    "report_to": "none",
    "output_dir": None,  # null: runs/train/<run_name>; --output-dir overrides
    # The collapse alarm (step 4.4)
    "collapse_threshold": 0.5,
    "collapse_window": 25,
}
KEYS = (*REQUIRED, *DEFAULTS)


# --- the config ---


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _check(cfg: dict, key: str, ok: bool, want: str) -> None:
    if not ok:
        raise ValueError(f"config key {key!r} must be {want}, got {cfg[key]!r}")


def batch_layout(cfg: dict, num_processes: int = NUM_PROCESSES) -> dict:
    """The completions and questions per optimizer step, checked against TRL 1.19's batch rule.

    GRPOConfig.__post_init__ (trl/trainer/grpo_config.py, lines 1150-1194): with neither generation_batch_size
    nor steps_per_generation set, steps_per_generation = gradient_accumulation_steps and generation_batch_size =
    per_device_train_batch_size * num_processes * steps_per_generation, which must divide by num_generations
    (num_generations at least 2). One generation then feeds exactly one optimizer step.
    """
    g = cfg["num_generations"]
    completions = cfg["per_device_train_batch_size"] * num_processes * cfg["gradient_accumulation_steps"]
    if g < 2:
        raise ValueError(f"num_generations must be at least 2, got {g}")
    if completions % g:
        raise ValueError(
            f"per_device_train_batch_size x processes x gradient_accumulation_steps = {completions} completions per "
            f"step, which TRL 1.19 needs divisible by num_generations ({g})"
        )
    return {"completions_per_step": completions, "questions_per_step": completions // g}


def resolve_config(raw: dict) -> dict:
    """Defaults filled in and every value checked. Unknown or missing keys are an error."""
    if not isinstance(raw, dict):
        raise ValueError(f"a config must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(KEYS))
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    cfg = copy.deepcopy({**DEFAULTS, **raw})

    for key in ("run_name", "model", "loss_type", "vllm_mode", "lr_scheduler_type", "data_root", "dtype"):
        _check(cfg, key, isinstance(cfg[key], str) and cfg[key] != "", "a non-empty string")
    _check(cfg, "run_name", re.fullmatch(r"[A-Za-z0-9._-]+", cfg["run_name"]) is not None, "letters, digits, . _ -")
    _check(cfg, "enable_thinking", cfg["enable_thinking"] is False, "false (decision D2: thinking is off)")
    for key in ("allow_abstain", "use_vllm", "mask_truncated_completions", "log_completions"):
        _check(cfg, key, isinstance(cfg[key], bool), "true or false")
    for key, low in (
        ("seed", 0),
        ("round", 0),
        ("max_steps", 1),
        ("num_generations", 2),
        ("per_device_train_batch_size", 1),
        ("gradient_accumulation_steps", 1),
        ("max_completion_length", 1),
        ("lora_r", 1),
        ("save_steps", 1),
        ("logging_steps", 1),
        ("collapse_window", 2),
        ("vllm_max_model_length", 1),
    ):
        _check(cfg, key, _is_int(cfg[key]) and cfg[key] >= low, f"an integer of at least {low}")
    for key in ("num_questions", "save_total_limit"):
        _check(cfg, key, cfg[key] is None or (_is_int(cfg[key]) and cfg[key] >= 1), "null or a positive integer")
    for key, test, want in (
        ("c", lambda v: v >= 0, "a number of at least 0"),
        ("decline_penalty", lambda v: v >= 0, "a number of at least 0"),
        ("learning_rate", lambda v: v > 0, "a positive number (write 1.0e-6, not 1e-6, so YAML reads a number)"),
        ("temperature", lambda v: v > 0, "a positive number"),
        ("beta", lambda v: v >= 0, "a number of at least 0"),
        ("epsilon", lambda v: v > 0, "a positive number"),
        ("lora_alpha", lambda v: v > 0, "a positive number"),
        ("lora_dropout", lambda v: 0 <= v < 1, "a number in [0, 1)"),
        ("vllm_gpu_memory_utilization", lambda v: 0 < v <= 1, "a number in (0, 1]"),
        ("collapse_threshold", lambda v: 0 <= v <= 1, "a number in [0, 1]"),
    ):
        _check(cfg, key, _is_num(cfg[key]) and test(cfg[key]), want)
    _check(cfg, "loss_type", cfg["loss_type"] in LOSS_TYPES, f"one of {LOSS_TYPES}")
    _check(cfg, "scale_rewards", cfg["scale_rewards"] in SCALE_REWARDS, "true, false, 'group', 'batch' or 'none'")
    _check(cfg, "vllm_mode", cfg["vllm_mode"] in ("colocate", "server"), "'colocate' or 'server'")
    _check(cfg, "dtype", cfg["dtype"] in ("bfloat16", "float16", "float32"), "bfloat16, float16 or float32")
    targets = cfg["lora_target_modules"]
    _check(
        cfg,
        "lora_target_modules",
        targets == "all-linear" or (isinstance(targets, list) and targets and all(isinstance(t, str) for t in targets)),
        "a non-empty list of module names, or 'all-linear'",
    )
    for key in ("init_checkpoint", "output_dir"):
        _check(cfg, key, cfg[key] is None or (isinstance(cfg[key], str) and cfg[key] != ""), "null or a path")
    _check(
        cfg,
        "report_to",
        isinstance(cfg["report_to"], str) or (isinstance(cfg["report_to"], list) and cfg["report_to"]),
        "a string or a list of strings",
    )
    source = cfg["train_questions"]
    _check(
        cfg,
        "train_questions",
        isinstance(source, str) and (source == SPLIT_PREFIX + TRAIN_SPLIT or source.endswith(".jsonl")),
        f"'{SPLIT_PREFIX}{TRAIN_SPLIT}' or a .jsonl path (training never reads another split)",
    )
    layout = batch_layout(cfg)
    if cfg["num_questions"] is not None and cfg["num_questions"] < layout["questions_per_step"]:
        raise ValueError(
            f"num_questions ({cfg['num_questions']}) is below the "
            f"{layout['questions_per_step']} questions each step draws"
        )
    return cfg


def load_config(path: Path | str) -> dict:
    """One YAML config from train/configs/, resolved and checked."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return resolve_config(raw if raw is not None else {})


def repo_path(value: str) -> Path:
    """A config path: absolute as given, else relative to the repo root (not the working directory)."""
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def grpo_kwargs(cfg: dict, output_dir: Path | str, reward_weights: Sequence[float], model_loaded: bool = False) -> dict:
    """The keyword arguments for trl.GRPOConfig (TRL 1.19.0 names), from a resolved config.

    model_loaded: True when the trainer gets a model object (init_checkpoint), which ignores model_init_kwargs.
    """
    return {
        # Where and what
        "output_dir": str(output_dir),
        "run_name": cfg["run_name"],
        "seed": cfg["seed"],
        "data_seed": cfg["seed"],
        "max_steps": cfg["max_steps"],
        "report_to": cfg["report_to"],
        "model_init_kwargs": None if model_loaded else {"dtype": cfg["dtype"]},
        # Batch: one generation of questions_per_step x num_generations completions per optimizer step
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "num_generations": cfg["num_generations"],
        "shuffle_dataset": True,
        "remove_unused_columns": False,  # keep question_id: the reward reads it
        # Optimizer
        "learning_rate": cfg["learning_rate"],
        "lr_scheduler_type": cfg["lr_scheduler_type"],
        # Generation
        "max_completion_length": cfg["max_completion_length"],
        "temperature": cfg["temperature"],
        "chat_template_kwargs": prompt.chat_template_kwargs(cfg["enable_thinking"]),
        # Loss
        "loss_type": cfg["loss_type"],
        "scale_rewards": SCALE_REWARDS[cfg["scale_rewards"]],
        "beta": cfg["beta"],
        "epsilon": cfg["epsilon"],
        "mask_truncated_completions": cfg["mask_truncated_completions"],
        "reward_weights": list(reward_weights),
        # vLLM
        "use_vllm": cfg["use_vllm"],
        "vllm_mode": cfg["vllm_mode"],
        "vllm_gpu_memory_utilization": cfg["vllm_gpu_memory_utilization"],
        "vllm_max_model_length": cfg["vllm_max_model_length"],
        # Checkpoints and logs
        "save_strategy": "steps",
        "save_steps": cfg["save_steps"],
        "save_total_limit": cfg["save_total_limit"],
        "save_only_model": False,  # resume needs the optimizer and scheduler state
        "logging_steps": cfg["logging_steps"],
        "log_completions": False,
    }


# --- the training questions ---


def select_records(cfg: dict) -> list[dict]:
    """The config's training questions: the train split or a .jsonl file, answerable only for the baseline, sampled."""
    data_root = repo_path(cfg["data_root"])
    source = cfg["train_questions"]
    if source.startswith(SPLIT_PREFIX):
        records = make_splits.load_split(
            source.removeprefix(SPLIT_PREFIX), questions_path=data_root / "questions.jsonl"
        )
    else:
        records = make_splits.read_questions(repo_path(source))
    if not cfg["allow_abstain"]:
        # The baseline has no way to decline, so a question to decline scores 0 on every answer: no signal.
        records = [r for r in records if r["kind"] == ANSWERABLE]
    ids = [r["question_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("the training questions repeat a question_id")
    if cfg["num_questions"] is not None:
        records = generate.sample_questions(records, cfg["num_questions"], seed=cfg["seed"])
    if not records:
        raise ValueError(f"no training questions in {source}")
    return records


def build_examples(
    records: Sequence[dict], tokenizer, data_root: Path, allow_abstain: bool, thinking: bool = False
) -> list[dict]:
    """One dataset row per question: the templated prompt string and its question_id, through eval's build_prompt."""
    schemas: dict = {}
    rows = []
    for r in records:
        text = generate.build_prompt(
            tokenizer, generate.load_schema(data_root, r["schema_id"], schemas), r, thinking, allow_abstain
        )
        if not thinking and generate.opens_thinking(text):
            raise ValueError(f"{r['question_id']}: the prompt opens a thinking block although thinking is off")
        rows.append({"prompt": text, "question_id": r["question_id"]})
    return rows


def check_tokenization(tokenizer, text: str) -> None:
    """TRL tokenizes a string prompt with special tokens on; eval/generate.py turns them off. They must agree."""
    with_special = tokenizer(text)["input_ids"]
    without = tokenizer(text, add_special_tokens=False)["input_ids"]
    if list(with_special) != list(without):
        raise RuntimeError(
            "the tokenizer adds special tokens to a plain prompt, so training would see tokens evaluation does not"
        )


# --- checkpoints and resume (step 4.5) ---


def checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """(step, folder) of every complete checkpoint-N in output_dir, oldest first.

    A folder without trainer_state.json is a save that was cut off, and is skipped.
    """
    if not output_dir.is_dir():
        return []
    found = []
    for p in output_dir.iterdir():
        m = CHECKPOINT_RE.match(p.name)
        if m and p.is_dir() and (p / "trainer_state.json").is_file():
            found.append((int(m.group(1)), p))
    return sorted(found)


def resolve_resume(resume: str, output_dir: Path) -> Path | None:
    """'none': start fresh. 'auto': the latest checkpoint in output_dir, if any. Anything else: that checkpoint."""
    if resume == "none":
        return None
    if resume == "auto":
        found = checkpoints(output_dir)
        return found[-1][1] if found else None
    path = Path(resume)
    if not (path / "trainer_state.json").is_file():
        raise FileNotFoundError(f"{path} is not a checkpoint folder (no trainer_state.json)")
    return path


def checkpoint_step(checkpoint: Path) -> int:
    """The global step a checkpoint saved, from its trainer_state.json."""
    return int(json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))["global_step"])


def trim_metrics(path: Path, step: int) -> int:
    """Drop metric rows past `step`: a resumed run redoes those steps. Returns how many rows went."""
    if not path.is_file():
        return 0
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [ln for ln in lines if json.loads(ln).get("step", 0) <= step]
    path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
    return len(lines) - len(keep)


# --- logging and the collapse alarm (step 4.4) ---


def collapse_alarm(values: Sequence[float | None], threshold: float, window: int) -> bool:
    """True when the last `window` logged values all sit above threshold and their trend is rising.

    plan.md step 4.4: flag a run whose abstention on answerable questions passes 50% and keeps climbing for 25
    steps. One step's value is noisy, so "climbing" is a positive least-squares slope over the window rather
    than a rise at every step. None (a step with no answerable question) is skipped.
    """
    series = [float(v) for v in values if v is not None and math.isfinite(v)]
    if len(series) < window:
        return False
    tail = series[-window:]
    if min(tail) <= threshold:
        return False
    mean_x, mean_y = (window - 1) / 2, sum(tail) / window
    slope = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(tail))
    return slope > 0


def _clean(value):
    """A value JSON can hold: non-finite floats become None, unknown objects their text."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return str(value)


class MetricsRecorder:
    """Appends every log to metrics.jsonl and watches ALARM_KEY for collapse. Pure Python, so it tests anywhere."""

    def __init__(
        self,
        output_dir: Path,
        threshold: float,
        window: int,
        key: str = ALARM_KEY,
        clock: Callable[[], float] = time.time,
    ):
        self.output_dir = Path(output_dir)
        self.path = self.output_dir / METRICS_FILE
        self.alarm_path = self.output_dir / ALARM_FILE
        self.threshold, self.window, self.key, self.clock = threshold, window, key, clock
        self.started = clock()
        self.last: tuple[int, float] | None = None
        self.alarmed = False
        # A resumed run carries on from the history already on disk.
        self.series: list[float | None] = []
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if self.key in row:
                        self.series.append(row[self.key])

    def record(self, step: int, logs: dict, extra: dict | None = None) -> dict:
        now = self.clock()
        row = {"step": step, "time": now, "wall_seconds": now - self.started}
        if self.last is not None and step > self.last[0]:
            row["seconds_per_step"] = (now - self.last[1]) / (step - self.last[0])
        self.last = (step, now)
        row |= extra or {}
        row |= {k: _clean(v) for k, v in logs.items()}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if self.key in logs:
            self.series.append(row[self.key])
            firing = collapse_alarm(self.series, self.threshold, self.window)
            if firing and not self.alarmed:
                message = (
                    f"step {step}: {self.key} has stayed above {self.threshold} and risen over the last "
                    f"{self.window} logged steps (now {row[self.key]:.3f}); the model may be collapsing to declining"
                )
                with self.alarm_path.open("a", encoding="utf-8") as f:
                    f.write(f"{datetime.datetime.now(datetime.UTC).isoformat()} {message}\n")
                logger.warning("COLLAPSE ALARM: %s", message)
            self.alarmed = firing
        return row


def make_callback(recorder: MetricsRecorder):
    """A transformers TrainerCallback that feeds every log to the recorder, from the main process only."""
    import torch
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            extra = {}
            if torch.cuda.is_available():
                extra["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
            recorder.record(state.global_step, logs, extra)

    return MetricsCallback()


# --- the run ---


def default_output_dir(cfg: dict) -> Path:
    return repo_path(cfg["output_dir"]) if cfg["output_dir"] else RUNS_DIR / cfg["run_name"]


def write_run_config(output_dir: Path, info: dict) -> Path:
    path = output_dir / RUN_CONFIG_FILE
    path.write_text(json.dumps(_clean(info), indent=2) + "\n", encoding="utf-8")
    return path


def train(cfg: dict, output_dir: Path, resume: str = "auto") -> Path:
    """Run one GRPO training job and return the final adapter's folder. Needs a GPU and the train extra."""
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from trl.trainer.utils import create_model_from_path, get_callable_name

    from train.reward import build_reward_funcs

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    transformers.set_seed(cfg["seed"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_from = resolve_resume(resume, output_dir)
    data_root = repo_path(cfg["data_root"])

    # Prompts are built before the model loads, so a data error costs no GPU time.
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left", truncation_side="left")
    records = select_records(cfg)
    examples = build_examples(records, tokenizer, data_root, cfg["allow_abstain"], cfg["enable_thinking"])
    check_tokenization(tokenizer, examples[0]["prompt"])
    dataset = Dataset.from_list(examples)

    completions_path = output_dir / COMPLETIONS_FILE if cfg["log_completions"] else None
    funcs, weights = build_reward_funcs(
        c=cfg["c"],
        records={r["question_id"]: r for r in records},
        root=data_root,
        allow_abstain=cfg["allow_abstain"],
        completions_path=completions_path,
        decline_penalty=cfg["decline_penalty"],
    )

    init = repo_path(cfg["init_checkpoint"]) if cfg["init_checkpoint"] else None
    kwargs = grpo_kwargs(cfg, output_dir, weights, model_loaded=init is not None)
    args = GRPOConfig(**kwargs)
    if init is not None:
        # Start from an earlier round's adapter (decision D10). TRL's own loader picks the same model class it
        # would pick for a model id, so vLLM's weight sync sees the same parameter names either way.
        base = create_model_from_path(cfg["model"], dtype=cfg["dtype"])
        model = PeftModel.from_pretrained(base, str(init), is_trainable=True)
        peft_config = None
    else:
        model = cfg["model"]
        peft_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["lora_target_modules"],
        )

    metrics_path = output_dir / METRICS_FILE
    completions_file = output_dir / COMPLETIONS_FILE
    if resume_from is not None:
        dropped = trim_metrics(metrics_path, checkpoint_step(resume_from))
        logger.info("resuming from %s; dropped %d metric rows past it", resume_from, dropped)
        # The resumed run regenerates the steps after the checkpoint, so their old completions go too.
        trim_metrics(completions_file, checkpoint_step(resume_from))
    else:
        for path in (metrics_path, completions_file):
            if path.exists():
                path.unlink()  # a fresh start in a used folder: the old curve and completions would mislead
    recorder = MetricsRecorder(output_dir, cfg["collapse_threshold"], cfg["collapse_window"])

    write_run_config(
        output_dir,
        {
            "config": cfg,
            "output_dir": str(output_dir),
            "resume_from": str(resume_from) if resume_from else None,
            "started": datetime.datetime.now(datetime.UTC).isoformat(),
            "argv": sys.argv,
            "versions": generate.library_versions(LIBRARIES),
            "grpo_config": kwargs,
            "batch": batch_layout(cfg),
            "reward_funcs": [get_callable_name(f) for f in funcs],
            "reward_weights": weights,
            "questions": len(records),
            "questions_by_kind": dict(sorted(Counter(r["kind"] for r in records).items())),
            "system_prompt": prompt.SYSTEM_PROMPT if cfg["allow_abstain"] else prompt.BASELINE_SYSTEM_PROMPT,
        },
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=funcs,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[make_callback(recorder)],
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    final = output_dir / FINAL_DIR
    trainer.save_model(str(final))
    logger.info("wrote the final adapter to %s", final)
    return final


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True, help="a YAML file from train/configs/")
    ap.add_argument(
        "--output-dir", type=Path, default=None, help="default: the config's output_dir, else runs/train/<run_name>"
    )
    ap.add_argument(
        "--resume",
        default="auto",
        help="auto (latest checkpoint-N in the output folder, if any), none, or a checkpoint folder",
    )
    ap.add_argument("--max-steps", type=int, default=None, help="override the config's max_steps")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with args.config.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if args.max_steps is not None:
        raw["max_steps"] = args.max_steps
    cfg = resolve_config(raw)
    train(cfg, args.output_dir or default_output_dir(cfg), args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
