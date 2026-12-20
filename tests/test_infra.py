"""The Modal runner's pure helpers: bundle selection, command construction, local paths, cost.

Nothing here imports modal or touches the network, so it runs on the laptop and in CI.
"""

import json
import os
import re
import sys
from pathlib import Path

import pytest

from infra import modal_app as m

REAL_DATA = (m.REPO_ROOT / "data" / "instances" / "questions.jsonl").is_file() and (
    m.REPO_ROOT / "data" / "splits" / "splits.json"
).is_file()


def _touch(root: Path, rel: str, text: str = "x") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.fixture
def fake_repo(tmp_path):
    for rel in [
        "pyproject.toml",
        "uv.lock",
        "plan.md",
        "data/__init__.py",
        "data/make_splits.py",
        "data/generator/prompt.py",
        "data/generator/families.yaml",
        "data/generator/__pycache__/prompt.cpython-312.pyc",
        "data/instances/questions.jsonl",
        "data/instances/schemas.json",
        "data/instances/build_summary.json",
        "data/instances/topic__a__01/schema.json",
        "data/instances/topic__a__01/schema.sql",
        "data/instances/topic__a__01/copies.json",
        "data/instances/topic__a__01/copy_1.sqlite",
        "data/instances/topic__b__02/schema.json",
        "data/instances/topic__b__02/copy_20.sqlite",
        "data/splits/splits.json",
        "data/external/bird/dev.sqlite",
        "data/external/bird/dev.json",
        "data/extra_copies/x/copy_30.sqlite",
        "checker/execute.py",
        "eval/generate.py",
        "train/configs/smoke.yaml",
        "calib/ltt.py",
        "results/spend.md",
        "runs/zero_shot/old.jsonl",
    ]:
        _touch(tmp_path, rel)
    return tmp_path


def test_bundle_selects_code_and_generator_data(fake_repo):
    got = {p.as_posix() for p in m.select_bundle_files(fake_repo)}
    assert got == {
        "pyproject.toml",
        "uv.lock",
        "data/__init__.py",
        "data/make_splits.py",
        "data/generator/prompt.py",
        "data/generator/families.yaml",
        "data/instances/questions.jsonl",
        "data/instances/schemas.json",
        "data/instances/build_summary.json",
        "data/instances/topic__a__01/schema.json",
        "data/instances/topic__b__02/schema.json",
        "data/splits/splits.json",
        "checker/execute.py",
        "eval/generate.py",
        "train/configs/smoke.yaml",
        "calib/ltt.py",
    }


def test_bundle_never_uploads_sqlite_or_caches(fake_repo):
    for p in m.select_bundle_files(fake_repo):
        assert p.suffix not in {".sqlite", ".pyc"}
        assert "__pycache__" not in p.parts
        assert not p.as_posix().startswith(("data/external/", "data/extra_copies/", "runs/"))


def test_bundle_requires_the_data(fake_repo):
    (fake_repo / "data" / "splits" / "splits.json").unlink()
    with pytest.raises(FileNotFoundError, match="splits.json"):
        m.select_bundle_files(fake_repo)


def test_build_bundle_copies_with_repo_layout(fake_repo, tmp_path):
    dest = tmp_path / "staged"
    _touch(dest, "stale.txt")  # a leftover from an earlier build is removed
    count, size = m.build_bundle(fake_repo, dest)
    assert count == len(m.select_bundle_files(fake_repo))
    assert size == sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    assert (dest / "data/instances/topic__a__01/schema.json").is_file()
    assert not (dest / "stale.txt").exists()
    assert not list(dest.rglob("*.sqlite"))


@pytest.mark.skipif(not REAL_DATA, reason="needs the generated data in data/instances and data/splits")
def test_real_bundle_is_small_and_complete():
    files = m.select_bundle_files()
    posix = {p.as_posix() for p in files}
    assert "data/instances/questions.jsonl" in posix
    assert "eval/generate.py" in posix
    assert not any(p.endswith(".sqlite") for p in posix)
    n_schemas = sum(1 for p in posix if p.endswith("/schema.json"))
    assert n_schemas == len(list(m.REPO_ROOT.glob(m.SCHEMA_GLOB)))
    total = sum((m.REPO_ROOT / p).stat().st_size for p in files)
    # Tens of MB at most; the .sqlite copies alone are hundreds. The round question files under data/rounds
    # ride along as code and add about 7 MB a round (about 54 MB after the 9B repair), hence 75 MB.
    assert total < 75e6


def test_thinking_modes():
    assert m.thinking_modes("both") == ["on", "off"]
    assert m.thinking_modes("off") == ["off"]
    with pytest.raises(ValueError):
        m.thinking_modes("maybe")


def test_output_names():
    assert m.model_slug("Qwen/Qwen3.5-2B") == "Qwen3.5-2B"
    assert m.model_slug("/outputs/train/run1/") == "run1"
    assert m.zero_shot_name("Qwen/Qwen3.5-2B", "dev", 50, "on") == "Qwen3.5-2B__dev-n50__think-on.jsonl"
    assert m.zero_shot_name("Qwen/Qwen3.5-2B", "test", 0, "off") == "Qwen3.5-2B__test__think-off.jsonl"


def test_generate_argv_minimal():
    argv = m.build_generate_argv(model="Qwen/Qwen3.5-2B", split="dev", n=50, thinking="on", out="/outputs/x.jsonl")
    assert argv == [
        "python",
        "-m",
        "eval.generate",
        "--model",
        "Qwen/Qwen3.5-2B",
        "--split",
        "dev",
        "--n",
        "50",
        "--thinking",
        "on",
        "--max-tokens",
        "1024",
        "--samples",
        "1",
        "--out",
        "/outputs/x.jsonl",
    ]


def test_generate_argv_optional_flags():
    argv = m.build_generate_argv(
        model="m",
        split="calibration",
        n=0,
        thinking="off",
        out="o.jsonl",
        samples=5,
        questions="/tmp/inputs/q.jsonl",
        lora="/outputs/train/c1/checkpoint-300",
        temperature=0.7,
        seed=3,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        extra=["--data-root", "data"],
    )
    assert "--n" not in argv  # n = 0 means the whole split
    assert "--split" not in argv  # the generator takes --split or --questions, never both
    pairs = dict(zip(argv[3::2], argv[4::2], strict=False))
    assert pairs["--samples"] == "5"
    assert pairs["--questions"] == "/tmp/inputs/q.jsonl"
    assert pairs["--lora"] == "/outputs/train/c1/checkpoint-300"
    assert pairs["--temperature"] == "0.7"
    assert pairs["--seed"] == "3"
    assert pairs["--gpu-memory-utilization"] == "0.85"
    assert pairs["--max-model-len"] == "4096"
    assert argv[-2:] == ["--data-root", "data"]


def test_generate_argv_omits_unset_and_rejects_both():
    argv = m.build_generate_argv(model="m", split="dev", n=5, thinking="on", out="o", seed=None, lora="")
    assert "--seed" not in argv and "--lora" not in argv
    with pytest.raises(ValueError):
        m.build_generate_argv(model="m", split="dev", n=5, thinking="both", out="o")


def test_related_outputs_finds_both_meta_spellings():
    names = [
        "Q__dev-n50__think-on.jsonl",
        "Q__dev-n50__think-on.jsonl.meta.json",
        "Q__dev-n50__think-on.meta.json",
        "Q__dev-n50__think-off.jsonl",
        "Q__dev-n50__think-onward.jsonl",
    ]
    assert m.related_outputs("Q__dev-n50__think-on.jsonl", names) == [
        "Q__dev-n50__think-on.jsonl",
        "Q__dev-n50__think-on.jsonl.meta.json",
        "Q__dev-n50__think-on.meta.json",
    ]


def test_local_paths_stay_in_runs(tmp_path):
    assert m.local_path_for("zero_shot/a.jsonl", tmp_path) == tmp_path / "zero_shot" / "a.jsonl"
    for bad in ["../plan.md", "/etc/passwd", "zero_shot/../../x"]:
        with pytest.raises(ValueError):
            m.local_path_for(bad, tmp_path)


def test_save_files(tmp_path):
    written = m.save_files({"zero_shot/a.jsonl": b'{"id": 1}\n', "zero_shot/a.jsonl.meta.json": b"{}"}, tmp_path)
    assert [p.name for p in written] == ["a.jsonl", "a.jsonl.meta.json"]
    assert (tmp_path / "zero_shot" / "a.jsonl").read_bytes() == b'{"id": 1}\n'


def test_cost_estimate():
    one_hour = m.estimate_cost("L4", 3600, cpu=0, memory_mib=0)
    assert one_hour["total_usd"] == pytest.approx(0.000206 * 3600)
    assert m.gpu_price_per_second("l4:2") == pytest.approx(2 * 0.000206)
    assert m.estimate_cost("B9000", 60)["total_usd"] is None
    full = m.estimate_cost("L4", 3600)
    assert full["total_usd"] > one_hour["total_usd"]  # CPU and memory add to the GPU price
    assert "No list price" in m.format_cost("B9000", 1, 2)
    assert "results/spend.md" in m.format_cost("L4", 60, 120)


def test_default_gpu_has_a_price():
    assert m.gpu_price_per_second(m.DEFAULT_GPU) is not None


def test_lock_matches_pyproject():
    """The cloud image installs uv.lock with --frozen, so the lock must agree with pyproject.toml here."""
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not on PATH")
    result = subprocess.run([uv, "lock", "--check"], cwd=Path(__file__).resolve().parent.parent, capture_output=True)
    assert result.returncode == 0, result.stderr.decode(errors="replace")


# ---------------------------------------------------------------------------
# Evaluating an adapter: merge first, then generate from the merged model (plan steps 4.0 and 7.4).
# ---------------------------------------------------------------------------


def test_adapter_tag_and_name():
    assert m.adapter_tag("/outputs/train/smoke_2b_c1/final") == "smoke_2b_c1--final"
    assert m.adapter_tag("/outputs/train/a__b/checkpoint-25/") == "a_b--checkpoint-25"  # never '__'
    assert m.zero_shot_name("Qwen/Qwen3.5-2B", "dev", 20, "off", adapter="/outputs/train/r/final") == (
        "Qwen3.5-2B+r--final__dev-n20__think-off.jsonl"
    )
    # Without an adapter the name is unchanged, so earlier outputs keep their names.
    assert m.zero_shot_name("Qwen/Qwen3.5-2B", "dev", 20, "off") == "Qwen3.5-2B__dev-n20__think-off.jsonl"
    assert m.meta_file_for("/outputs/zero_shot/x.jsonl") == "/outputs/zero_shot/x.meta.json"


def test_lora_eval_merges_first():
    jobs = m.plan_zero_shot_jobs(
        model="Qwen/Qwen3.5-2B", split="dev", n=20, thinking="both", lora="/outputs/train/r/final", max_tokens=512
    )
    assert len(jobs) == 3
    merge, *gens = jobs
    assert merge["argv"] == [
        "python",
        "-m",
        "train.merge",
        "--base",
        "Qwen/Qwen3.5-2B",
        "--adapter",
        "/outputs/train/r/final",
        "--out",
        "/tmp/merged/r--final",
    ]
    assert merge["required"] is True and merge["collect"] == []
    for job, mode in zip(gens, ["on", "off"], strict=True):
        pairs = dict(zip(job["argv"][3::2], job["argv"][4::2], strict=False))
        assert pairs["--model"] == "/tmp/merged/r--final"  # generation sees the merged weights
        assert "--lora" not in job["argv"]  # never vLLM's LoRA path (vLLM issue 49354)
        name = f"Qwen3.5-2B+r--final__dev-n20__think-{mode}.jsonl"
        assert job["collect"] == [("zero_shot", name)]
        patch = job["meta_patch"]
        assert patch["meta"] == f"/outputs/zero_shot/Qwen3.5-2B+r--final__dev-n20__think-{mode}.meta.json"
        assert patch["merge_info"] == "/tmp/merged/r--final/merge_info.json"
        assert patch["record"] == {
            "adapter": "/outputs/train/r/final",
            "base_model": "Qwen/Qwen3.5-2B",
            "merged_dir": "/tmp/merged/r--final",
        }


def test_plain_eval_has_no_merge():
    jobs = m.plan_zero_shot_jobs(model="Qwen/Qwen3.5-2B", split="dev", n=50, thinking="off")
    assert len(jobs) == 1
    assert jobs[0]["argv"][:5] == ["python", "-m", "eval.generate", "--model", "Qwen/Qwen3.5-2B"]
    assert "meta_patch" not in jobs[0] and not jobs[0].get("required")
    assert jobs[0]["collect"] == [("zero_shot", "Qwen3.5-2B__dev-n50__think-off.jsonl")]


def test_apply_meta_patch(tmp_path):
    meta = tmp_path / "x.meta.json"
    info = tmp_path / "merged" / "merge_info.json"
    patch = {"meta": str(meta), "merge_info": str(info), "record": {"adapter": "/a", "base_model": "b"}}
    assert m.apply_meta_patch(patch) is False  # no meta file yet
    meta.write_text(json.dumps({"settings": {"model": "/tmp/merged/x"}}))
    info.parent.mkdir()
    info.write_text(json.dumps({"lora_modules_nonzero": 7}))
    assert m.apply_meta_patch(patch) is True
    got = json.loads(meta.read_text())
    assert got["settings"] == {"model": "/tmp/merged/x"}
    assert got["merged_adapter"] == {"adapter": "/a", "base_model": "b", "merge_info": {"lora_modules_nonzero": 7}}


def test_run_with_commits_commits_while_running():
    commits = []
    code = m.run_with_commits(
        [sys.executable, "-c", "import time; time.sleep(0.5)"],
        ".",
        dict(os.environ),
        lambda: commits.append(1),
        every=0.1,
    )
    assert code == 0 and len(commits) >= 2


# ---------------------------------------------------------------------------
# Training (plan step 4.6).
# ---------------------------------------------------------------------------


def _record(qid: str, schema_id: str, family: str, topic: str) -> dict:
    return {"question_id": qid, "schema_id": schema_id, "family": family, "topic": topic, "kind": "answerable"}


@pytest.fixture
def train_repo(fake_repo):
    """fake_repo plus real-shaped questions, a split manifest, 20 copies per schema, and 2 configs."""
    records = [
        _record("q1", "fam__a__01", "fam", "a"),
        _record("q2", "fam__a__02", "fam", "a"),
        _record("q3", "fam__b__01", "fam", "b"),  # dev topic: its copies must stay out
    ]
    _touch(fake_repo, "data/instances/questions.jsonl", "\n".join(json.dumps(r) for r in records) + "\n")
    manifest = {"splits": {"train": {"fam": ["a"]}, "dev": {"fam": ["b"]}}}
    _touch(fake_repo, "data/splits/splits.json", json.dumps(manifest))
    for sid in ("fam__a__01", "fam__a__02", "fam__b__01"):
        for rel in ("schema.json", "schema.sql", "copies.json"):
            _touch(fake_repo, f"data/instances/{sid}/{rel}")
        for k in range(1, 21):
            _touch(fake_repo, f"data/instances/{sid}/copy_{k}.sqlite")
    _touch(fake_repo, "train/configs/split.yaml", "run_name: smoke_x\ntrain_questions: split:train\n")
    _touch(fake_repo, "data/rounds/round_0/train.jsonl", json.dumps(records[2]) + "\n")
    _touch(fake_repo, "train/configs/file.yaml", "run_name: r0\ntrain_questions: data/rounds/round_0/train.jsonl\n")
    return fake_repo


def test_run_name_from_yaml(train_repo):
    assert m.run_name_of(m.read_train_config("train/configs/split.yaml", train_repo)) == "smoke_x"
    for bad in [{}, {"run_name": "../x"}, {"run_name": "a/b"}, {"run_name": ".."}]:
        with pytest.raises(ValueError):
            m.run_name_of(bad)


def test_train_bundle_carries_copies_1_to_5_of_the_split_schemas(train_repo):
    files = {p.as_posix() for p in m.select_bundle_files(train_repo, "train/configs/split.yaml")}
    instance_files = {f for f in files if f.startswith("data/instances/")}
    expected = {"data/instances/questions.jsonl", "data/instances/schemas.json", "data/instances/build_summary.json"}
    expected |= {f"data/instances/{s}/schema.json" for s in ("fam__a__01", "fam__a__02", "fam__b__01")}
    expected |= {"data/instances/topic__a__01/schema.json", "data/instances/topic__b__02/schema.json"}
    for sid in ("fam__a__01", "fam__a__02"):
        expected |= {f"data/instances/{sid}/copy_{k}.sqlite" for k in range(1, 6)}
        expected.add(f"data/instances/{sid}/copies.json")
    assert instance_files == expected  # no copy 6 to 20, no dev schema's copies, no schema.sql
    assert "train/configs/split.yaml" in files
    assert not any(f.startswith(("data/external/", "data/extra_copies/")) for f in files)
    # Without a config, the bundle is the generation bundle: still no .sqlite at all.
    assert not any(p.suffix == ".sqlite" for p in m.select_bundle_files(train_repo))


def test_train_bundle_from_a_questions_file(train_repo):
    extras = {p.as_posix() for p in m.train_bundle_extras("train/configs/file.yaml", train_repo)}
    assert "data/rounds/round_0/train.jsonl" in extras
    copies = {p for p in extras if p.endswith(".sqlite")}
    assert copies == {f"data/instances/fam__b__01/copy_{k}.sqlite" for k in range(1, 6)}


def test_train_bundle_fails_clearly(train_repo):
    (train_repo / "data/rounds/round_0/train.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="round_0/train.jsonl"):
        m.train_bundle_extras("train/configs/file.yaml", train_repo)
    (train_repo / "data/instances/fam__a__02/copy_3.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="copy_3.sqlite"):
        m.train_bundle_extras("train/configs/split.yaml", train_repo)
    _touch(train_repo, "train/configs/elsewhere.yaml", "run_name: x\ntrain_questions: split:train\ndata_root: data/x\n")
    with pytest.raises(ValueError, match="data_root"):
        m.train_bundle_extras("train/configs/elsewhere.yaml", train_repo)


def test_train_config_from_argv():
    cmd = ["modal/__main__.py", "run", "infra/modal_app.py::train"]
    assert m.train_config_from_argv([*cmd, "--config", "train/configs/a.yaml", "--gpu", "L4"]) == "train/configs/a.yaml"
    assert m.train_config_from_argv([*cmd, "--config=train/configs/a.yaml"]) == "train/configs/a.yaml"
    assert m.train_config_from_argv(["x", "run", "infra/modal_app.py::zero_shot", "--config", "a.yaml"]) is None
    assert m.train_config_from_argv(["pytest", "tests/test_infra.py"]) is None


def test_repo_relative(tmp_path):
    assert m.repo_relative("train/configs/a.yaml", tmp_path) == "train/configs/a.yaml"
    assert m.repo_relative(tmp_path / "train" / "a.yaml", tmp_path) == "train/a.yaml"
    with pytest.raises(ValueError, match="outside the repo"):
        m.repo_relative("../a.yaml", tmp_path)


def test_train_argv():
    assert m.build_train_argv("train/configs/smoke_2b_c1.yaml", "/outputs/train/smoke_2b_c1") == [
        "python",
        "-m",
        "train.grpo_train",
        "--config",
        "train/configs/smoke_2b_c1.yaml",
        "--output-dir",
        "/outputs/train/smoke_2b_c1",
        "--resume",
        "auto",
    ]
    argv = m.build_train_argv("c.yaml", "/outputs/train/r", "/outputs/train/r/checkpoint-25", max_steps=1)
    assert argv[argv.index("--resume") + 1] == "/outputs/train/r/checkpoint-25"
    assert argv[argv.index("--max-steps") + 1] == "1"
    assert m.build_train_argv("c.yaml", "/o", "none")[-1] == "none"
    for bad in ["latest", "runs/train/r/checkpoint-25", "C:/x"]:
        with pytest.raises(ValueError):
            m.build_train_argv("c.yaml", "/o", bad)
    with pytest.raises(ValueError):
        m.build_train_argv("c.yaml", "/o", max_steps=0)


def test_train_job():
    job = m.plan_train_job("train/configs/smoke_2b_c1.yaml", "smoke_2b_c1", "auto", None)
    assert job["argv"][job["argv"].index("--output-dir") + 1] == "/outputs/train/smoke_2b_c1"
    assert "--max-steps" not in job["argv"]
    assert job["collect_tree"] == "train/smoke_2b_c1"
    assert job["env"]["WORLD_SIZE"] == "1"
    with pytest.raises(ValueError):
        m.check_train_gpu("T4")
    for gpu in m.TRAIN_GPUS:
        assert m.gpu_price_per_second(gpu) is not None


def test_files_copied_back_from_a_training_run():
    listing = [
        "ALARM.txt",
        "metrics.jsonl",
        "run_config.json",
        "checkpoint-25/adapter_model.safetensors",
        "checkpoint-25/optimizer.pt",
        "checkpoint-25/trainer_state.json",
        "checkpoint-100/trainer_state.json",
        "checkpoint-100/adapter_model.safetensors",
        "checkpoint-75/trainer_state.json",
        "final/adapter_config.json",
        "final/adapter_model.safetensors",
        "final/tokenizer.json",
    ]
    assert m.select_train_back_files(listing) == [
        "metrics.jsonl",
        "run_config.json",
        "ALARM.txt",
        "checkpoint-100/trainer_state.json",  # the newest by step number, not by text order
        "final/adapter_config.json",
        "final/adapter_model.safetensors",
    ]
    # A run stopped early: no alarm, no final adapter.
    assert m.select_train_back_files(["metrics.jsonl", "checkpoint-25/trainer_state.json"]) == [
        "metrics.jsonl",
        "checkpoint-25/trainer_state.json",
    ]
    assert m.select_train_back_files([]) == []


def test_list_tree(tmp_path):
    _touch(tmp_path, "run/metrics.jsonl")
    _touch(tmp_path, "run/checkpoint-5/trainer_state.json")
    assert m.list_tree(tmp_path / "run") == ["checkpoint-5/trainer_state.json", "metrics.jsonl"]
    assert m.list_tree(tmp_path / "missing") == []


@pytest.mark.skipif(not REAL_DATA, reason="needs the generated data in data/instances and data/splits")
def test_real_train_bundle_is_tens_of_mb():
    extras = m.train_bundle_extras("train/configs/smoke_2b_c1.yaml")
    copies = [p for p in extras if p.suffix == ".sqlite"]
    assert copies and all(int(p.stem.split("_")[1]) <= 5 for p in copies)
    assert 10e6 < m.files_size(copies) < 100e6


def test_training_dependencies_are_in_the_train_extra():
    import tomllib

    pyproject = tomllib.loads((m.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["train"]
    names = {re.split(r"[=<>;\s]", spec, maxsplit=1)[0] for spec in extra}
    assert {"trl", "peft", "accelerate", "datasets", "vllm", "torch", "transformers"} <= names
    assert any(spec.startswith("vllm") and "linux" in spec for spec in extra)
    assert "pyyaml" in " ".join(pyproject["project"]["dependencies"])  # the config reader


def test_container_path_undoes_git_bash_rewriting():
    git = "C:/Program Files/Git"
    assert m.container_path(git + "/outputs/train/x/final") == "/outputs/train/x/final"
    assert m.container_path("/outputs/train/x/final") == "/outputs/train/x/final"
    assert m.container_path("runs/outputs/x") == "runs/outputs/x"
    assert m.container_path("") == ""
    assert m.check_resume(git + "/outputs/train/x/checkpoint-2") == "/outputs/train/x/checkpoint-2"
