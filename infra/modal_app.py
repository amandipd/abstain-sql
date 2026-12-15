"""Run the repo's GPU jobs on Modal and copy the outputs back to the laptop (plan steps 3.2 and 4.6).

The zero-shot spike, from the repo root:

    modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking both --n 50 --split dev

That builds a small upload bundle (the repo's Python packages plus the questions, the split manifest and
every schema.json, never a .sqlite copy), starts one GPU container, runs `python -m eval.generate` once per
thinking setting, and writes each output JSONL and its meta file to runs/zero_shot/. It prints an estimated
cost at the end; the spend log in results/spend.md is filled in by hand.

With --lora, the container first merges the adapter into the base model (train/merge.py) and generates from the
merged copy: vLLM 0.32.0 silently ignores a LoRA adapter on dense Qwen3.5 models (vLLM issue #49354).

Training (plan step 4.6) reuses the same image, volumes and `run_jobs` function:

    modal run infra/modal_app.py::train --config train/configs/smoke_2b_c1.yaml --gpu A100-80GB --max-steps 20

That bundle also carries database copies 1 to 5 of every schema the config's questions use, which the reward
judges on. Checkpoints stay on the outputs volume under /outputs/train/<run_name>/, so a later launch with
--resume auto continues; the small files come back to runs/train/<run_name>/.

Modal is imported lazily, so the pure helpers below import and test on a machine without modal installed.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:  # the laptop's test environment and CI do not install modal
    modal = None

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "abstain-sql"
PYTHON_VERSION = "3.12"  # pyproject.toml: requires-python = "==3.12.*"
UV_VERSION = "0.12.23"  # the uv that wrote uv.lock (same pin as .github/workflows/ci.yml)

# Paths inside the container.
REMOTE_ROOT = "/root/abstain-sql"  # the uploaded bundle, laid out like the repo
CACHE_DIR = "/cache"  # Hugging Face and vLLM caches, on a volume so re-runs skip the download
OUTPUTS_DIR = "/outputs"  # run outputs, on a volume so they survive the container

HF_CACHE_VOLUME = "abstain-sql-hf-cache"
OUTPUTS_VOLUME = "abstain-sql-outputs"
HF_SECRET_ENV = "ABSTAIN_SQL_HF_SECRET"  # optional: name of a Modal secret that holds HF_TOKEN

# Where the bundle is staged on the laptop before upload; runs/ is gitignored.
BUNDLE_DIR = REPO_ROOT / "runs" / "_modal_bundle"

# The repo's Python packages, uploaded whole apart from the exclusions below.
CODE_PACKAGES = ("data", "checker", "eval", "train", "calib")
CODE_FILES = ("pyproject.toml", "uv.lock")
# Folders that hold data rather than code: large, regenerable, or added separately as the data bundle.
EXCLUDED_DIRS = ("data/instances", "data/external", "data/extra_copies", "data/splits")
EXCLUDED_DIR_NAMES = ("__pycache__", ".pytest_cache", ".ruff_cache")
EXCLUDED_SUFFIXES = (".sqlite", ".pyc", ".gguf", ".safetensors", ".bin", ".pt")
# The data the generator reads. Grading runs on the laptop, so no filled copy is uploaded.
DATA_FILES = (
    "data/instances/questions.jsonl",
    "data/instances/schemas.json",
    "data/instances/build_summary.json",
    "data/splits/splits.json",
)
SCHEMA_GLOB = "data/instances/*/schema.json"

# GPU choice. A 2B model in bf16 needs about 5 GB for weights, so any 24 GB card fits it with room for the
# KV cache (the memory vLLM keeps for tokens already generated). The L4 is the cheapest 24 GB card Modal
# lists that supports bf16; the T4 is cheaper but has 16 GB and no bf16 support.
DEFAULT_GPU = "L4"
DEFAULT_TIMEOUT_MINUTES = 60
CPU_CORES = 2.0
MEMORY_MIB = 16384

# Modal list prices in US dollars per second, from https://modal.com/pricing, read 2026-12-11.
# The page lists the A10 as "A10"; Modal's gpu argument has historically been "A10G", so both keys map to it.
GPU_USD_PER_SECOND = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10G": 0.000275,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222

THINKING_CHOICES = ("on", "off")

# Evaluating an adapter: merged into its base model first, on the container's own disk (it is rebuilt every run).
MERGED_ROOT = "/tmp/merged"

# Training (plan step 4.6). The reward judges answers on copies 1 to 5 of each schema (eval/grade.py, purpose
# "train"; data/generator/copies.py question_paths), so the training bundle carries exactly those files for the
# schemas the config's questions use: about 45 MB for the train split, against about 540 MB for data/instances.
TRAIN_GPUS = ("L4", "L40S", "A100-80GB", "H100")
DEFAULT_TRAIN_GPU = "A100-80GB"  # the plan's smoke test and cost estimates assume an A100
DEFAULT_TRAIN_TIMEOUT_MINUTES = 60
INSTANCES_DIR = "data/instances"
TRAIN_COPIES = 5
TRAIN_SCHEMA_FILES = ("copies.json",)  # small per-schema files sent beside the copies; schema.json is always sent
SPLIT_PREFIX = "split:"  # train/grpo_train.py: train_questions is "split:train" or a .jsonl path
RESUME_CHOICES = ("auto", "none")
# What comes back to runs/train/<run_name>/: the logs, the latest checkpoint's trainer state, the final adapter.
# Checkpoints themselves (adapter plus optimizer state) stay on the volume for --resume.
TRAIN_LOG_FILES = ("metrics.jsonl", "completions.jsonl", "run_config.json", "ALARM.txt")
FINAL_ADAPTER_DIR = "final"  # train/grpo_train.py FINAL_DIR
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")
# TRL's vLLM colocate mode runs vLLM inside the training process through torch.distributed, which needs these even
# for 1 GPU when the script is started with plain `python` rather than `accelerate launch`.
TRAIN_ENV = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "localhost", "MASTER_PORT": "29500"}
# Commit the outputs volume this often while a job runs, so a container killed at the timeout keeps its checkpoints.
COMMIT_EVERY_SECONDS = 300


# ---------------------------------------------------------------------------
# Pure helpers: no modal, no network. tests/test_infra.py covers these.
# ---------------------------------------------------------------------------


def _is_excluded(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDED_DIR_NAMES for p in parts):
        return True
    posix = rel.as_posix()
    if any(posix == d or posix.startswith(d + "/") for d in EXCLUDED_DIRS):
        return True
    return rel.suffix.lower() in EXCLUDED_SUFFIXES


def repo_relative(path: str | Path, repo_root: Path = REPO_ROOT) -> str:
    """A path given on the command line, as a POSIX path relative to the repo root. Raises if it is outside."""
    repo_root = Path(repo_root).resolve()
    p = Path(path)
    full = (p if p.is_absolute() else repo_root / p).resolve()
    try:
        return full.relative_to(repo_root).as_posix()
    except ValueError:
        raise ValueError(f"{path} is outside the repo; the cloud bundle only carries files from the repo") from None


def read_train_config(config: str | Path, repo_root: Path = REPO_ROOT) -> dict:
    """The training YAML, read on the laptop. A relative path is taken from the repo root."""
    import yaml

    p = Path(config)
    p = p if p.is_absolute() else Path(repo_root) / p
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{config} is not a YAML mapping")
    return cfg


def run_name_of(cfg: dict) -> str:
    """The config's run_name, which names the run's folder on the volume and on the laptop."""
    name = cfg.get("run_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in {".", ".."}:
        raise ValueError(f"run_name must be letters, digits, '.', '_' or '-', not {name!r}")
    return name


def train_question_records(cfg: dict, repo_root: Path = REPO_ROOT) -> list[dict]:
    """The question records the config can train on: the train split, or its .jsonl file.

    This is the superset train/grpo_train.py samples from (num_questions, the baseline's answerable-only filter),
    so the copies sent for it cover every question the run can draw.
    """
    from data import make_splits

    repo_root = Path(repo_root)
    source = cfg.get("train_questions")
    if not isinstance(source, str) or not source:
        raise ValueError("the config has no train_questions ('split:train' or a .jsonl path)")
    if source.startswith(SPLIT_PREFIX):
        return make_splits.load_split(
            source.removeprefix(SPLIT_PREFIX),
            manifest_path=repo_root / "data" / "splits" / "splits.json",
            questions_path=repo_root / INSTANCES_DIR / "questions.jsonl",
        )
    if not source.endswith(".jsonl"):
        raise ValueError(f"train_questions must be 'split:train' or a .jsonl path, not {source!r}")
    path = repo_root / repo_relative(source, repo_root)
    if not path.is_file():
        raise FileNotFoundError(f"the config's train_questions file {source} does not exist; build it before training")
    return make_splits.read_questions(path)


def train_schema_ids(cfg: dict, repo_root: Path = REPO_ROOT) -> list[str]:
    """The schemas the config's questions use, sorted."""
    ids = sorted({r["schema_id"] for r in train_question_records(cfg, repo_root)})
    if not ids:
        raise ValueError(f"the config's train_questions ({cfg.get('train_questions')}) hold no questions")
    return ids


def select_train_copies(schema_ids: list[str], repo_root: Path = REPO_ROOT) -> list[Path]:
    """Copies 1 to 5 of each schema and its small per-schema files, repo-relative. Raises if one is missing."""
    repo_root = Path(repo_root)
    files = []
    for sid in schema_ids:
        names = [f"copy_{k}.sqlite" for k in range(1, TRAIN_COPIES + 1)] + list(TRAIN_SCHEMA_FILES)
        for name in names:
            rel = Path(INSTANCES_DIR) / sid / name
            if not (repo_root / rel).is_file():
                raise FileNotFoundError(f"{rel.as_posix()} is missing; training judges on copies 1 to {TRAIN_COPIES}")
            files.append(rel)
    return files


def train_bundle_extras(train_config: str | Path, repo_root: Path = REPO_ROOT) -> list[Path]:
    """What a training bundle adds to the generation bundle: the config, its questions file, and the copies."""
    repo_root = Path(repo_root)
    cfg = read_train_config(train_config, repo_root)
    data_root = cfg.get("data_root") or INSTANCES_DIR
    if repo_relative(data_root, repo_root) != INSTANCES_DIR:
        raise ValueError(
            f"data_root must be {INSTANCES_DIR} for a cloud run (the bundle carries no other), not {data_root}"
        )
    extras = [Path(repo_relative(train_config, repo_root))]
    source = cfg.get("train_questions", "")
    if isinstance(source, str) and source.endswith(".jsonl"):
        extras.append(Path(repo_relative(source, repo_root)))
    return extras + select_train_copies(train_schema_ids(cfg, repo_root), repo_root)


def files_size(files: list[Path], repo_root: Path = REPO_ROOT) -> int:
    return sum((Path(repo_root) / p).stat().st_size for p in files)


def train_config_from_argv(argv: list[str]) -> str | None:
    """The --config of a `modal run infra/modal_app.py::train ...` command line, else None.

    Modal builds the image, and so the upload bundle, when it imports this file, before it parses the entrypoint's
    options. Reading the command line here is how the bundle learns which schemas' copies to carry.
    """
    if not any(a.endswith("::train") for a in argv):
        return None
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return None


def select_bundle_files(repo_root: Path = REPO_ROOT, train_config: str | Path | None = None) -> list[Path]:
    """Every file to upload, as paths relative to the repo root, sorted.

    Code: every file under CODE_PACKAGES and CODE_FILES, minus caches and data folders.
    Data: DATA_FILES and each schema's schema.json. A missing data file raises, since the generator needs it.
    With train_config: also the config, its questions file, and copies 1 to 5 of the schemas its questions use
    (train_bundle_extras). Nothing else from data/instances, and never data/external.
    """
    repo_root = Path(repo_root)
    selected: set[Path] = set()
    for name in CODE_FILES:
        if (repo_root / name).is_file():
            selected.add(Path(name))
    for pkg in CODE_PACKAGES:
        base = repo_root / pkg
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            here = Path(dirpath).relative_to(repo_root)
            # Prune excluded folders before walking into them: data/external alone is about 3 GB.
            dirnames[:] = [d for d in dirnames if not _is_excluded(here / d)]
            for f in filenames:
                rel = here / f
                if not _is_excluded(rel):
                    selected.add(rel)
    for name in DATA_FILES:
        if not (repo_root / name).is_file():
            raise FileNotFoundError(f"{name} is missing; build the data first (plan Phases 1 and 3)")
        selected.add(Path(name))
    schemas = sorted(repo_root.glob(SCHEMA_GLOB))
    if not schemas:
        raise FileNotFoundError(f"no files match {SCHEMA_GLOB}; build the data first")
    selected.update(p.relative_to(repo_root) for p in schemas)
    if train_config is not None:
        selected.update(train_bundle_extras(train_config, repo_root))
    return sorted(selected, key=lambda p: p.as_posix())


def build_bundle(
    repo_root: Path = REPO_ROOT, dest: Path = BUNDLE_DIR, train_config: str | Path | None = None
) -> tuple[int, int]:
    """Copy the selected files into dest, laid out like the repo. Returns (file count, total bytes)."""
    repo_root, dest = Path(repo_root), Path(dest)
    files = select_bundle_files(repo_root, train_config)
    if dest.exists():
        shutil.rmtree(dest)
    total = 0
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / rel, target)
        total += target.stat().st_size
    return len(files), total


def thinking_modes(thinking: str) -> list[str]:
    """'on', 'off', or 'both' -> the settings to run, in order."""
    if thinking == "both":
        return list(THINKING_CHOICES)
    if thinking in THINKING_CHOICES:
        return [thinking]
    raise ValueError(f"--thinking must be on, off or both, not {thinking!r}")


def model_slug(model: str) -> str:
    """'Qwen/Qwen3.5-2B' -> 'Qwen3.5-2B'; a local path keeps only its last part."""
    return model.rstrip("/").split("/")[-1]


def adapter_tag(adapter: str) -> str:
    """A file-name-safe tag for an adapter path: its last 2 parts joined by '--'.

    '/outputs/train/smoke_2b_c1/final' -> 'smoke_2b_c1--final'. Runs of underscores collapse to one, so the tag
    never holds '__', the separator results/dashboard splits output names on.
    """
    parts = [p for p in re.split(r"[\\/]+", adapter) if p and p != "."]
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", "--".join(parts[-2:]))
    tag = re.sub(r"_{2,}", "_", tag)
    if not tag:
        raise ValueError(f"cannot name an adapter from {adapter!r}")
    return tag


def zero_shot_name(model: str, split: str, n: int, thinking: str, adapter: str | None = None) -> str:
    """The output file name. Split and count are in it, so a dev spike never overwrites a full test run.

    An adapter adds '+<adapter tag>' to the model part, so a trained model's answers never overwrite the base
    model's on the same questions; step 7.4 compares exactly those 2 files.
    """
    count = f"-n{n}" if n else ""
    model_part = model_slug(model) + (f"+{adapter_tag(adapter)}" if adapter else "")
    return f"{model_part}__{split}{count}__think-{thinking}.jsonl"


def merged_model_dir(adapter: str) -> str:
    """Where the container writes the merged model for one adapter."""
    return f"{MERGED_ROOT}/{adapter_tag(adapter)}"


def build_merge_argv(base: str, adapter: str, out: str) -> list[str]:
    """The `python -m train.merge` command that folds an adapter into its base model."""
    return ["python", "-m", "train.merge", "--base", base, "--adapter", adapter, "--out", out]


def meta_file_for(out: str) -> str:
    """The meta file eval/generate.py writes beside its output: <out without .jsonl>.meta.json."""
    stem = out[: -len(".jsonl")] if out.endswith(".jsonl") else out
    return stem + ".meta.json"


def annotate_meta(meta: dict, merged: dict) -> dict:
    """The generator's meta, plus a record of the adapter the run's model was merged from."""
    return {**meta, "merged_adapter": merged}


def plan_zero_shot_jobs(
    *,
    model: str,
    split: str,
    n: int,
    thinking: str,
    lora: str | None = None,
    remote_questions: str | None = None,
    source: str | None = None,
    inputs: dict | None = None,
    **generate_options,
) -> list[dict]:
    """The jobs for one zero_shot launch: a merge first if there is an adapter, then one generation per setting.

    With an adapter, generation runs on the merged model, never with vLLM's --lora, and each generation job carries
    a meta_patch: run_jobs adds the adapter, the base and merge_info.json to the run's meta file after it finishes.
    The merge is required: if it fails, nothing else runs.
    """
    inputs = inputs or {}
    source = source or split
    jobs: list[dict] = []
    generate_model = model
    merged = None
    if lora:
        merged = merged_model_dir(lora)
        jobs.append({"argv": build_merge_argv(model, lora, merged), "collect": [], "required": True})
        generate_model = merged
    for mode in thinking_modes(thinking):
        name = zero_shot_name(model, source, n, mode, adapter=lora)
        out = f"{OUTPUTS_DIR}/zero_shot/{name}"
        argv = build_generate_argv(
            model=generate_model,
            split=split,
            n=n,
            thinking=mode,
            out=out,
            questions=remote_questions,
            **generate_options,
        )
        job = {"argv": argv, "collect": [("zero_shot", name)], "inputs": inputs}
        if merged:
            job["meta_patch"] = {
                "meta": meta_file_for(out),
                "merge_info": f"{merged}/merge_info.json",
                "record": {"adapter": lora, "base_model": model, "merged_dir": merged},
            }
        jobs.append(job)
    return jobs


def check_train_gpu(gpu: str) -> str:
    if gpu not in TRAIN_GPUS:
        raise ValueError(f"--gpu must be one of {', '.join(TRAIN_GPUS)} for training, not {gpu!r}")
    return gpu


def container_path(path: str) -> str:
    """Undo Git Bash's path rewriting for a path inside the container.

    On Windows, Git Bash turns an argument like /outputs/train/x into C:/Program Files/Git/outputs/train/x before
    Modal sees it (it happened on 2026-12-14). A path that holds /outputs/ after a drive prefix is cut back to start
    at /outputs/; any other path is returned unchanged.
    """
    marker = OUTPUTS_DIR + "/"
    if path and not path.startswith(marker) and marker in path and ":" in path.split(marker, 1)[0]:
        return path[path.index(marker) :]
    return path


def check_resume(resume: str) -> str:
    """'auto', 'none', or a checkpoint folder inside the container (an absolute path on the outputs volume)."""
    if resume in RESUME_CHOICES:
        return resume
    resume = container_path(resume)
    if not resume.startswith(OUTPUTS_DIR + "/"):
        raise ValueError(
            f"--resume must be auto, none, or a checkpoint folder under {OUTPUTS_DIR}/ "
            f"(e.g. {OUTPUTS_DIR}/train/<run_name>/checkpoint-25), not {resume!r}"
        )
    return resume


def train_output_dir(run_name: str) -> str:
    return f"{OUTPUTS_DIR}/train/{run_name}"


def build_train_argv(config: str, output_dir: str, resume: str = "auto", max_steps: int | None = None) -> list[str]:
    """The `python -m train.grpo_train` command. config is repo-relative; max_steps None keeps the config's."""
    argv = ["python", "-m", "train.grpo_train", "--config", config, "--output-dir", output_dir]
    argv += ["--resume", check_resume(resume)]
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError(f"--max-steps must be at least 1, not {max_steps}")
        argv += ["--max-steps", str(max_steps)]
    return argv


def select_train_back_files(rel_paths: list[str]) -> list[str]:
    """Which files of a run's folder come back to the laptop, from its file list (POSIX paths relative to it).

    The logs at the top (metrics.jsonl, run_config.json, ALARM.txt when the alarm fired), trainer_state.json of the
    newest checkpoint-N, and the final adapter's 2 files. A run stopped before the end has no final/ yet.
    """
    present = set(rel_paths)
    chosen = [name for name in TRAIN_LOG_FILES if name in present]
    steps = {}
    for p in rel_paths:
        head, _, rest = p.partition("/")
        m = CHECKPOINT_RE.fullmatch(head)
        if m and rest == "trainer_state.json":
            steps[int(m.group(1))] = p
    if steps:
        chosen.append(steps[max(steps)])
    chosen += [f"{FINAL_ADAPTER_DIR}/{name}" for name in ADAPTER_FILES if f"{FINAL_ADAPTER_DIR}/{name}" in present]
    return chosen


def plan_train_job(config_rel: str, run_name: str, resume: str = "auto", max_steps: int | None = None) -> dict:
    """The one job a train launch runs: the training command, its env, and the folder to collect from."""
    output_dir = train_output_dir(run_name)
    return {
        "argv": build_train_argv(config_rel, output_dir, resume, max_steps),
        "collect": [],
        "collect_tree": f"train/{run_name}",
        "env": dict(TRAIN_ENV),
    }


def build_generate_argv(
    *,
    model: str,
    split: str,
    n: int,
    thinking: str,
    out: str,
    max_tokens: int = 1024,
    samples: int = 1,
    questions: str | None = None,
    lora: str | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """The `python -m eval.generate` command. Options left as None are not passed, so the generator's defaults hold.

    The generator takes either --split or --questions, never both; a questions file wins.
    """
    if thinking not in THINKING_CHOICES:
        raise ValueError(f"thinking must be on or off, not {thinking!r}")
    argv = ["python", "-m", "eval.generate", "--model", model]
    argv += ["--questions", questions] if questions else ["--split", split]
    if n:
        argv += ["--n", str(n)]
    argv += ["--thinking", thinking, "--max-tokens", str(max_tokens), "--samples", str(samples), "--out", out]
    optional = (
        ("--lora", lora),
        ("--temperature", temperature),
        ("--seed", seed),
        ("--gpu-memory-utilization", gpu_memory_utilization),
        ("--max-model-len", max_model_len),
    )
    for flag, value in optional:
        if value is not None and value != "":
            argv += [flag, str(value)]
    return argv + list(extra or [])


def related_outputs(out_name: str, names: list[str]) -> list[str]:
    """The files a run wrote: its JSONL and any sidecar such as <out>.meta.json or <stem>.meta.json."""
    stem = out_name[: -len(".jsonl")] if out_name.endswith(".jsonl") else out_name
    return sorted(n for n in names if n == out_name or n.startswith(stem + "."))


def list_tree(root: Path) -> list[str]:
    """Every file under root, as sorted POSIX paths relative to it. A missing root lists nothing."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def apply_meta_patch(patch: dict) -> bool:
    """Add the merged-adapter record (and merge_info.json, if it exists) to a run's meta file. False if no meta."""
    meta_path = Path(patch["meta"])
    if not meta_path.is_file():
        return False
    record = dict(patch["record"])
    info_path = Path(patch["merge_info"])
    record["merge_info"] = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(annotate_meta(meta, record), indent=2) + "\n", encoding="utf-8")
    return True


def run_with_commits(argv: list[str], cwd: str, env: dict, commit, every: float = COMMIT_EVERY_SECONDS) -> int:
    """Run a command and call commit() every `every` seconds while it runs. Returns its exit code."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env)
    while True:
        try:
            return proc.wait(timeout=every)
        except subprocess.TimeoutExpired:
            commit()


def local_path_for(rel: str, runs_dir: Path = REPO_ROOT / "runs") -> Path:
    """Map a path relative to the outputs volume (e.g. 'zero_shot/x.jsonl') to runs/ on the laptop."""
    p = Path(rel)
    if p.is_absolute() or rel.startswith(("/", "\\")) or ".." in p.parts:
        raise ValueError(f"refusing to write outside runs/: {rel!r}")
    return Path(runs_dir) / p


def save_files(files: dict[str, bytes], runs_dir: Path = REPO_ROOT / "runs") -> list[Path]:
    """Write downloaded files under runs/. Returns the paths written."""
    written = []
    for rel, data in sorted(files.items()):
        target = local_path_for(rel, runs_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written.append(target)
    return written


def gpu_price_per_second(gpu: str) -> float | None:
    """List price for one GPU of this type; 'L4:2' counts 2. None when the type is not in the table."""
    name, _, count = gpu.upper().partition(":")
    price = GPU_USD_PER_SECOND.get(name)
    if price is None:
        return None
    return price * (int(count) if count else 1)


def estimate_cost(gpu: str, seconds: float, cpu: float = CPU_CORES, memory_mib: int = MEMORY_MIB) -> dict:
    """Estimated list-price cost of a container that ran for `seconds`: GPU, plus the CPU and memory it reserved."""
    gpu_rate = gpu_price_per_second(gpu)
    cpu_usd = cpu * CPU_USD_PER_CORE_SECOND * seconds
    memory_usd = (memory_mib / 1024) * MEMORY_USD_PER_GIB_SECOND * seconds
    gpu_usd = None if gpu_rate is None else gpu_rate * seconds
    total = None if gpu_usd is None else gpu_usd + cpu_usd + memory_usd
    return {"seconds": seconds, "gpu_usd": gpu_usd, "cpu_usd": cpu_usd, "memory_usd": memory_usd, "total_usd": total}


def format_cost(gpu: str, remote_seconds: float, wall_seconds: float) -> str:
    """The cost lines printed at the end of a run."""
    low = estimate_cost(gpu, remote_seconds)
    high = estimate_cost(gpu, wall_seconds)
    if low["total_usd"] is None:
        return f"No list price for GPU {gpu!r} in GPU_USD_PER_SECOND; check https://modal.com/pricing."
    hourly = estimate_cost(gpu, 3600)["total_usd"]
    return "\n".join(
        [
            f"GPU {gpu}: about ${hourly:.2f} per hour at list price (GPU, {CPU_CORES:g} CPU cores, "
            f"{MEMORY_MIB // 1024} GiB memory).",
            f"Time inside the container: {remote_seconds / 60:.1f} min, about ${low['total_usd']:.3f}.",
            f"Wall clock for the whole call, including container start: {wall_seconds / 60:.1f} min, "
            f"about ${high['total_usd']:.3f} (an upper bound).",
            "This is an estimate. Read the real figure on the Modal dashboard and log it in results/spend.md by hand.",
        ]
    )


def _optional_number(value: str, kind: type) -> int | float | None:
    return kind(value) if value.strip() else None


# ---------------------------------------------------------------------------
# The Modal app. Defined only where modal is installed.
# ---------------------------------------------------------------------------

# infra/ssh_runner.py imports the helpers above without wanting a Modal app, whose import builds an upload bundle.
if modal is not None and not os.environ.get("ABSTAIN_SQL_SKIP_MODAL_APP"):
    app = modal.App(APP_NAME)

    if modal.is_local():
        # Build the upload bundle on the laptop. Inside the container these paths point at the uploaded
        # bundle instead, which has pyproject.toml and uv.lock in it, so the image definition resolves there too.
        # Each launch stages its own copy: launches running side by side once shared one folder, and each one's
        # clean-up deleted files another was still reading (2026-12-11). The copy is removed when the launch exits.
        import atexit

        # A train launch names its config on the command line; the bundle then carries that config's copies.
        _train_config = train_config_from_argv(sys.argv)
        _bundle_train_config = repo_relative(_train_config) if _train_config else None
        _bundle_src = BUNDLE_DIR.with_name(f"{BUNDLE_DIR.name}_{os.getpid()}")
        atexit.register(shutil.rmtree, _bundle_src, ignore_errors=True)
        _count, _bytes = build_bundle(dest=_bundle_src, train_config=_train_config)
        print(f"Upload bundle: {_count} files, {_bytes / 1e6:.1f} MB, staged in {_bundle_src}", file=sys.stderr)
        if _train_config:
            _copies = [p for p in train_bundle_extras(_train_config) if p.suffix == ".sqlite"]
            print(
                f"  of which training copies 1 to {TRAIN_COPIES}: {len(_copies)} files, "
                f"{files_size(_copies) / 1e6:.1f} MB, for {len(_copies) // TRAIN_COPIES} schemas",
                file=sys.stderr,
            )
    else:
        _bundle_src = Path(REMOTE_ROOT)
        _bundle_train_config = None

    # The pinned stack comes straight from uv.lock, installed with --frozen (see the note on run_commands
    # below), so the cloud gets exactly the versions the laptop locked. UV_PROJECT_ENVIRONMENT
    # points uv at the image's system Python; --inexact keeps the packages Modal's own client needs.
    # gcc and g++ are there because Triton compiles small C helpers the first time a GPU kernel runs.
    image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .apt_install("gcc", "g++")
        .pip_install(f"uv=={UV_VERSION}")
        .add_local_file(str(_bundle_src / "pyproject.toml"), "/build/pyproject.toml", copy=True)
        .add_local_file(str(_bundle_src / "uv.lock"), "/build/uv.lock", copy=True)
        # --frozen installs exactly the versions in uv.lock without re-resolving. --locked failed here on
        # 2026-12-11 ("lockfile needs to be updated") although `uv lock --check` passes on the laptop: Modal's base
        # image points package installers at its own mirror, so the check sees a different index. The pins are the
        # same either way; tests/test_infra.py checks the lock matches pyproject before a run can use it.
        .run_commands(
            "cd /build && env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL "
            "UV_PROJECT_ENVIRONMENT=/usr/local uv sync --frozen --inexact --extra train "
            "--no-dev --no-install-project --compile-bytecode"
        )
        .env(
            {
                "HF_HOME": f"{CACHE_DIR}/huggingface",
                "VLLM_CACHE_ROOT": f"{CACHE_DIR}/vllm",
                "PYTHONUNBUFFERED": "1",
                # Logs and JSON carry non-ASCII text (model output, questions); never fall back to another codec.
                "PYTHONIOENCODING": "utf-8",
                # FlashInfer's sampler compiles a CUDA kernel on first use, and this slim image has no nvcc. vLLM
                # 0.32.0 warns that FlashInfer is disabled yet still called its sampler during warm-up, which crashed
                # the first 0.8B run (2026-12-11). This keeps vLLM on its own PyTorch sampler.
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "PYTHONPATH": REMOTE_ROOT,
            }
        )
        # Added at container start rather than baked in, so a code change does not rebuild the image.
        .add_local_dir(str(_bundle_src), REMOTE_ROOT)
    )

    hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True)
    outputs = modal.Volume.from_name(OUTPUTS_VOLUME, create_if_missing=True)
    _secret_name = os.environ.get(HF_SECRET_ENV, "").strip()
    _secrets = [modal.Secret.from_name(_secret_name)] if _secret_name else []

    @app.function(
        image=image,
        gpu=DEFAULT_GPU,
        cpu=CPU_CORES,
        memory=MEMORY_MIB,
        timeout=DEFAULT_TIMEOUT_MINUTES * 60,
        volumes={CACHE_DIR: hf_cache, OUTPUTS_DIR: outputs},
        secrets=_secrets,
    )
    def run_jobs(jobs: list[dict]) -> dict:
        """Run each job's command in the bundle, then return the files it asked for.

        A job is {"argv": [...], "collect": [(folder under /outputs, file name), ...], "inputs": {path: bytes}},
        with optional keys:
        - "env": extra environment variables for the command;
        - "required": True stops the remaining jobs if this one fails (the merge before an evaluation);
        - "meta_patch": a record added to the run's meta file afterwards (apply_meta_patch);
        - "collect_tree": a folder under /outputs whose small files come back (select_train_back_files).
        Inputs are written before the command runs, for files that are not in the bundle (a custom question set).
        The outputs volume is committed every few minutes while a command runs, so a timeout keeps the checkpoints.
        """
        start = time.monotonic()
        results = []
        stopped = False
        for job in jobs:
            if stopped:
                results.append({"argv": job["argv"], "returncode": None, "seconds": 0.0})
                continue
            for path, data in job.get("inputs", {}).items():
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(data)
            for folder, _ in job["collect"]:
                Path(OUTPUTS_DIR, folder).mkdir(parents=True, exist_ok=True)
            print("+ " + shlex.join(job["argv"]), flush=True)
            t0 = time.monotonic()
            env = {**os.environ, **job.get("env", {})}
            code = run_with_commits(job["argv"], REMOTE_ROOT, env, outputs.commit)
            results.append({"argv": job["argv"], "returncode": code, "seconds": time.monotonic() - t0})
            if code == 0 and job.get("meta_patch"):
                if not apply_meta_patch(job["meta_patch"]):
                    print(f"warning: no meta file at {job['meta_patch']['meta']} to record the adapter in", flush=True)
            if code != 0 and job.get("required"):
                print(f"stopping: a required step failed (exit {code})", flush=True)
                stopped = True
        outputs.commit()
        hf_cache.commit()
        files: dict[str, bytes] = {}
        for job in jobs:
            for folder, name in job["collect"]:
                remote_dir = Path(OUTPUTS_DIR, folder)
                names = [p.name for p in remote_dir.iterdir() if p.is_file()]
                for match in related_outputs(name, names):
                    files[f"{folder}/{match}"] = (remote_dir / match).read_bytes()
            if job.get("collect_tree"):
                folder = job["collect_tree"]
                remote_dir = Path(OUTPUTS_DIR, folder)
                for rel in select_train_back_files(list_tree(remote_dir)):
                    files[f"{folder}/{rel}"] = (remote_dir / rel).read_bytes()
        return {"jobs": results, "files": files, "seconds": time.monotonic() - start}

    def _report(result: dict, gpu: str, wall: float) -> bool:
        """Save the returned files under runs/, print each job's status and the cost. True if every job passed."""
        for path in save_files(result["files"]):
            print(f"Saved {path.relative_to(REPO_ROOT)} ({path.stat().st_size / 1e3:.1f} kB)")
        ok = True
        for j in result["jobs"]:
            if j["returncode"] is None:
                status, ok = "SKIPPED", False
            elif j["returncode"] == 0:
                status = "ok"
            else:
                status, ok = f"FAILED (exit {j['returncode']})", False
            print(f"{status}, {j['seconds'] / 60:.1f} min: {shlex.join(j['argv'])}")
        print(format_cost(gpu, result["seconds"], wall))
        return ok

    @app.local_entrypoint()
    def zero_shot(
        model: str = "Qwen/Qwen3.5-2B",
        split: str = "dev",
        n: int = 50,
        thinking: str = "both",
        max_tokens: int = 1024,
        samples: int = 1,
        questions: str = "",
        lora: str = "",
        temperature: str = "",
        seed: str = "",
        gpu_memory_utilization: str = "",
        max_model_len: str = "",
        extra: str = "",
        gpu: str = DEFAULT_GPU,
        timeout_minutes: int = DEFAULT_TIMEOUT_MINUTES,
    ):
        """Zero-shot generation (plan step 3.2). Empty strings mean "use the generator's default".

        --thinking both runs on then off in one container. --questions takes a local file, which is uploaded.
        --lora takes an adapter folder inside the container, such as /outputs/train/<run_name>/final. The container
        merges it into --model first (train/merge.py) and generates from the merged copy; the output name gains
        '+<adapter tag>' and its meta file a "merged_adapter" record.
        --extra passes further generator flags through, e.g. --extra "--data-root data".
        """
        inputs = {}
        remote_questions = None
        if questions:
            local_q = Path(questions)
            remote_questions = f"/tmp/inputs/{local_q.name}"
            inputs[remote_questions] = local_q.read_bytes()
        jobs = plan_zero_shot_jobs(
            model=model,
            split=split,
            n=n,
            thinking=thinking,
            lora=container_path(lora) or None,
            remote_questions=remote_questions,
            source=Path(questions).stem if questions else split,
            inputs=inputs,
            max_tokens=max_tokens,
            samples=samples,
            temperature=_optional_number(temperature, float),
            seed=_optional_number(seed, int),
            gpu_memory_utilization=_optional_number(gpu_memory_utilization, float),
            max_model_len=_optional_number(max_model_len, int),
            extra=shlex.split(extra),
        )

        print(f"Running {len(jobs)} job(s) on {gpu}, timeout {timeout_minutes} min.")
        wall_start = time.monotonic()
        result = run_jobs.with_options(gpu=gpu, timeout=timeout_minutes * 60).remote(jobs)
        wall = time.monotonic() - wall_start
        if not _report(result, gpu, wall):
            sys.exit(1)

    @app.local_entrypoint()
    def train(
        config: str,
        gpu: str = DEFAULT_TRAIN_GPU,
        timeout_minutes: int = DEFAULT_TRAIN_TIMEOUT_MINUTES,
        resume: str = "auto",
        max_steps: int = 0,
    ):
        """One GRPO training run (plan steps 4.6 and 5.2) from a YAML config in the repo.

        Runs `python -m train.grpo_train` with --output-dir /outputs/train/<run_name>, on the outputs volume, so its
        checkpoints outlive the container and a later launch with --resume auto continues from the newest one.
        --resume none starts fresh; a path such as /outputs/train/<run_name>/checkpoint-25 resumes from that one.
        --max-steps 0 keeps the config's max_steps. The logs, the newest checkpoint's trainer_state.json and the
        final adapter come back to runs/train/<run_name>/.
        """
        check_train_gpu(gpu)
        config_rel = repo_relative(config)
        if config_rel != _bundle_train_config:
            sys.exit(
                f"The upload bundle was built for {_bundle_train_config!r}, not {config_rel!r}. Pass the config as "
                "`--config <path>` right after `infra/modal_app.py::train` so the bundle carries its copies."
            )
        run_name = run_name_of(read_train_config(config_rel))
        job = plan_train_job(config_rel, run_name, resume, max_steps or None)

        print(f"Training {run_name} from {config_rel} on {gpu}, timeout {timeout_minutes} min.")
        print(f"Checkpoints: volume {OUTPUTS_VOLUME}, {train_output_dir(run_name)}/")
        wall_start = time.monotonic()
        try:
            result = run_jobs.with_options(gpu=gpu, timeout=timeout_minutes * 60).remote([job])
        except Exception as e:  # a timeout or a lost container returns nothing; the volume keeps the checkpoints
            wall = time.monotonic() - wall_start
            print(f"The training call ended without a result: {type(e).__name__}: {e}")
            print(
                f"Checkpoints committed so far stay under {train_output_dir(run_name)}/; relaunch with --resume auto."
            )
            print(format_cost(gpu, wall, wall))
            sys.exit(1)
        wall = time.monotonic() - wall_start
        ok = _report(result, gpu, wall)
        if not any(name.endswith(f"{FINAL_ADAPTER_DIR}/adapter_model.safetensors") for name in result["files"]):
            print(
                f"No final adapter yet. The checkpoints stay on the volume; relaunch with --resume auto to continue "
                f"from the newest under {train_output_dir(run_name)}/."
            )
        if not ok:
            sys.exit(1)
