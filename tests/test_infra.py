"""The Modal runner's pure helpers: bundle selection, command construction, local paths, cost.

Nothing here imports modal or touches the network, so it runs on the laptop and in CI.
"""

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
    assert total < 50e6  # tens of MB at most; the .sqlite copies alone are hundreds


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
