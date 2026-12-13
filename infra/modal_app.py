"""Run the repo's GPU jobs on Modal and copy the outputs back to the laptop (plan steps 3.2 and 4.6).

The zero-shot spike, from the repo root:

    modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking both --n 50 --split dev

That builds a small upload bundle (the repo's Python packages plus the questions, the split manifest and
every schema.json, never a .sqlite copy), starts one GPU container, runs `python -m eval.generate` once per
thinking setting, and writes each output JSONL and its meta file to runs/zero_shot/. It prints an estimated
cost at the end; the spend log in results/spend.md is filled in by hand.

Training (plan step 4.6) reuses the same image, volumes and `run_jobs` function: a train entrypoint only has
to build a different command and download a different output folder.

Modal is imported lazily, so the pure helpers below import and test on a machine without modal installed.
"""

import os
import shlex
import shutil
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


def select_bundle_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Every file to upload, as paths relative to the repo root, sorted.

    Code: every file under CODE_PACKAGES and CODE_FILES, minus caches and data folders.
    Data: DATA_FILES and each schema's schema.json. A missing data file raises, since the generator needs it.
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
    return sorted(selected, key=lambda p: p.as_posix())


def build_bundle(repo_root: Path = REPO_ROOT, dest: Path = BUNDLE_DIR) -> tuple[int, int]:
    """Copy the selected files into dest, laid out like the repo. Returns (file count, total bytes)."""
    repo_root, dest = Path(repo_root), Path(dest)
    files = select_bundle_files(repo_root)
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


def zero_shot_name(model: str, split: str, n: int, thinking: str) -> str:
    """The output file name. Split and count are in it, so a dev spike never overwrites a full test run."""
    count = f"-n{n}" if n else ""
    return f"{model_slug(model)}__{split}{count}__think-{thinking}.jsonl"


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

if modal is not None:
    app = modal.App(APP_NAME)

    if modal.is_local():
        # Build the upload bundle on the laptop. Inside the container these paths point at the uploaded
        # bundle instead, which has pyproject.toml and uv.lock in it, so the image definition resolves there too.
        # Each launch stages its own copy: launches running side by side once shared one folder, and each one's
        # clean-up deleted files another was still reading (2026-12-11). The copy is removed when the launch exits.
        import atexit

        _bundle_src = BUNDLE_DIR.with_name(f"{BUNDLE_DIR.name}_{os.getpid()}")
        _count, _bytes = build_bundle(dest=_bundle_src)
        atexit.register(shutil.rmtree, _bundle_src, ignore_errors=True)
        print(f"Upload bundle: {_count} files, {_bytes / 1e6:.1f} MB, staged in {_bundle_src}", file=sys.stderr)
    else:
        _bundle_src = Path(REMOTE_ROOT)

    # The pinned stack comes straight from uv.lock: `uv sync --locked` refuses to run if the lock and
    # pyproject.toml disagree, so the cloud gets exactly the versions the laptop locked. UV_PROJECT_ENVIRONMENT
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

        A job is {"argv": [...], "collect": [(folder under /outputs, file name), ...], "inputs": {path: bytes}}.
        Inputs are written before the command runs, for files that are not in the bundle (a custom question set).
        """
        import subprocess

        start = time.monotonic()
        results = []
        for job in jobs:
            for path, data in job.get("inputs", {}).items():
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(data)
            for folder, _ in job["collect"]:
                Path(OUTPUTS_DIR, folder).mkdir(parents=True, exist_ok=True)
            print("+ " + shlex.join(job["argv"]), flush=True)
            t0 = time.monotonic()
            code = subprocess.run(job["argv"], cwd=REMOTE_ROOT, check=False).returncode
            results.append({"argv": job["argv"], "returncode": code, "seconds": time.monotonic() - t0})
        outputs.commit()
        hf_cache.commit()
        files: dict[str, bytes] = {}
        for job in jobs:
            for folder, name in job["collect"]:
                remote_dir = Path(OUTPUTS_DIR, folder)
                names = [p.name for p in remote_dir.iterdir() if p.is_file()]
                for match in related_outputs(name, names):
                    files[f"{folder}/{match}"] = (remote_dir / match).read_bytes()
        return {"jobs": results, "files": files, "seconds": time.monotonic() - start}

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
        --lora takes a path inside the container, such as a checkpoint on the outputs volume.
        --extra passes further generator flags through, e.g. --extra "--data-root data".
        """
        inputs = {}
        remote_questions = None
        if questions:
            local_q = Path(questions)
            remote_questions = f"/tmp/inputs/{local_q.name}"
            inputs[remote_questions] = local_q.read_bytes()
        jobs = []
        source = Path(questions).stem if questions else split
        for mode in thinking_modes(thinking):
            name = zero_shot_name(model, source, n, mode)
            argv = build_generate_argv(
                model=model,
                split=split,
                n=n,
                thinking=mode,
                out=f"{OUTPUTS_DIR}/zero_shot/{name}",
                max_tokens=max_tokens,
                samples=samples,
                questions=remote_questions,
                lora=lora or None,
                temperature=_optional_number(temperature, float),
                seed=_optional_number(seed, int),
                gpu_memory_utilization=_optional_number(gpu_memory_utilization, float),
                max_model_len=_optional_number(max_model_len, int),
                extra=shlex.split(extra),
            )
            jobs.append({"argv": argv, "collect": [("zero_shot", name)], "inputs": inputs})

        print(f"Running {len(jobs)} job(s) on {gpu}, timeout {timeout_minutes} min.")
        wall_start = time.monotonic()
        result = run_jobs.with_options(gpu=gpu, timeout=timeout_minutes * 60).remote(jobs)
        wall = time.monotonic() - wall_start

        for path in save_files(result["files"]):
            print(f"Saved {path.relative_to(REPO_ROOT)} ({path.stat().st_size / 1e3:.1f} kB)")
        failed = [j for j in result["jobs"] if j["returncode"] != 0]
        for j in result["jobs"]:
            status = "ok" if j["returncode"] == 0 else f"FAILED (exit {j['returncode']})"
            print(f"{status}, {j['seconds'] / 60:.1f} min: {shlex.join(j['argv'])}")
        print(format_cost(gpu, result["seconds"], wall))
        if failed:
            sys.exit(1)
