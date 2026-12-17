"""The SSH runner's pure helpers (infra/ssh_runner.py) and the job runner it starts remotely (infra/remote_jobs.py).

Nothing here opens a connection: the commands are checked as strings and argv lists, and run_jobs runs tiny local
Python commands in place of the GPU jobs.
"""

import io
import json
import os
import re
import shlex
import sys
import tarfile
import time
from pathlib import Path

import pytest

from infra import remote_jobs as rj
from infra import ssh_runner as s

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="process groups (os.killpg) are POSIX-only")
COMMON = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30"]
COMMON += ["-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none"]


def _touch(root: Path, rel: str, text: str = "x") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


# ---------------------------------------------------------------------------
# Host: the ssh and scp command lines.
# ---------------------------------------------------------------------------


def test_ssh_argv_plain():
    assert s.Host("ubuntu@203.0.113.7").ssh_argv("ls") == ["ssh", *COMMON, "ubuntu@203.0.113.7", "ls"]


def test_ssh_argv_with_port_and_identity():
    host = s.Host("ubuntu@203.0.113.7", port=22022, identity="~/.ssh/thunder")
    key = str(Path("~/.ssh/thunder").expanduser())
    assert host.ssh_argv("ls") == ["ssh", *COMMON, "-i", key, "-p", "22022", "ubuntu@203.0.113.7", "ls"]
    assert "~" not in key  # the key path is expanded on the laptop


def test_scp_argv_uses_capital_p_and_strips_home():
    host = s.Host("box", port=2222, identity="k")
    argv = host.scp_argv(Path("local.tar.gz"), "$HOME/abstain-sql-bundle.tar.gz")
    assert argv == [
        "scp",
        *COMMON,
        "-i",
        str(Path("k").expanduser()),
        "-P",
        "2222",
        "local.tar.gz",
        "box:abstain-sql-bundle.tar.gz",
    ]
    assert "-p" not in argv  # scp's -p means "preserve times", not the port
    assert s.Host("box").scp_argv("q.jsonl", "/tmp/inputs/q.jsonl") == [
        "scp",
        *COMMON,
        "q.jsonl",
        "box:/tmp/inputs/q.jsonl",
    ]
    # Only a leading $HOME/ is stripped.
    assert s.Host("box").scp_argv("a", "/x/$HOME/y")[-1] == "box:/x/$HOME/y"


@pytest.mark.parametrize("bad", ["", "-oProxyCommand=evil", "-p"])
def test_host_rejects_empty_and_option_like_destinations(bad):
    with pytest.raises(ValueError, match="--host"):
        s.Host(bad)


# ---------------------------------------------------------------------------
# Job ids and the remote command strings.
# ---------------------------------------------------------------------------


def test_job_id_is_sortable_utc():
    assert s.job_id("smoke_2b_c1", now=0) == "19700101-000000_smoke_2b_c1"
    early, late = s.job_id("b", now=1_800_000_000), s.job_id("a", now=1_800_000_001)
    assert early < late  # the time stamp sorts before the name does
    assert re.fullmatch(r"\d{8}-\d{6}_x", s.job_id("x"))


def test_job_id_replaces_unsafe_characters_and_caps_length():
    assert s.job_id("zero shot/Qwen:3.5-2B", now=0) == "19700101-000000_zero_shot_Qwen_3.5-2B"
    assert "/" not in s.job_id("../../etc", now=0)
    long_id = s.job_id("a" * 100, now=0)
    assert long_id == "19700101-000000_" + "a" * 60
    assert s.job_id("", now=0) == "19700101-000000_job"


def test_env_prefix_quotes_values():
    assert s.env_prefix({"A": "1", "B": "x y"}) == "env A=1 B='x y'"


def test_unpack_command_keeps_venv_and_runs_setup():
    cmd = s.unpack_command()
    assert "find . -mindepth 1 -maxdepth 1 ! -name .venv -exec rm -rf {} +" in cmd
    assert f'tar xzf "{s.REMOTE_TARBALL}"' in cmd
    assert cmd.endswith("bash infra/remote_setup.sh")
    # Each step runs only if the one before it worked: the rm never runs outside the code folder.
    assert cmd.index(f'cd "{s.REMOTE_CODE}" &&') < cmd.index("find .")


def test_launch_command_detaches_with_the_venv_first():
    cmd = s.launch_command("20261215-041200_r")
    tokens = shlex.split(cmd)
    job_dir = "$HOME/jobs/20261215-041200_r"
    assert tokens[:3] == ["cd", "$HOME/abstain-sql", "&&"]
    assert "VLLM_USE_FLASHINFER_SAMPLER=0" in tokens
    assert "PYTHONPATH=$HOME/abstain-sql" in tokens
    path = [t for t in tokens if t.startswith("PATH=")]
    assert path == ["PATH=$HOME/abstain-sql/.venv/bin:$PATH"]
    # The environment is set before setsid, so the detached python sees it.
    start = tokens.index("setsid")
    assert tokens.index(path[0]) < start
    assert tokens[start : start + 5] == ["setsid", "nohup", "python", "-m", "infra.remote_jobs"]
    assert tokens[start + 5] == job_dir
    assert tokens[start + 6 : start + 8] == [">", f"{job_dir}/run.log"]
    assert "2>&1" in tokens and "/dev/null" in tokens
    assert cmd.endswith("& echo started")


def test_poll_command_quotes_its_paths():
    tokens = shlex.split(s.poll_command("J"))
    assert "$HOME/jobs/J/DONE" in tokens
    assert "$HOME/jobs/J/run.log" in tokens


def test_fetch_command_quotes_each_path():
    cmd = s.fetch_command(["zero_shot/a b.jsonl", "train/r/x; rm -rf ~", "-weird"])
    assert shlex.split(cmd) == [
        "cd",
        "/outputs",
        "&&",
        "tar",
        "czf",
        "-",
        "--",  # a name that starts with "-" is not read as an option
        "zero_shot/a b.jsonl",
        "train/r/x; rm -rf ~",
        "-weird",
    ]


def test_format_cost():
    text = s.format_cost(3600, 1.09)
    assert "60.0 min" in text and "$1.090" in text and "results/spend.md" in text


# ---------------------------------------------------------------------------
# Bringing files back.
# ---------------------------------------------------------------------------


def _archive(members: dict[str, bytes], dirs: tuple[str, ...] = ()) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in dirs:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_outputs_writes_under_runs(tmp_path):
    archive = _archive(
        {"zero_shot/a.jsonl": b'{"id": 1}\n', "./train/r/metrics.jsonl": b"{}\n"}, dirs=("zero_shot", "./train")
    )
    written = s.extract_outputs(archive, ["zero_shot/a.jsonl", "train/r/metrics.jsonl"], tmp_path)
    assert written == [tmp_path / "zero_shot" / "a.jsonl", tmp_path / "train" / "r" / "metrics.jsonl"]
    assert (tmp_path / "zero_shot" / "a.jsonl").read_bytes() == b'{"id": 1}\n'
    assert (tmp_path / "train" / "r" / "metrics.jsonl").read_bytes() == b"{}\n"


def test_extract_outputs_refuses_files_not_asked_for(tmp_path):
    archive = _archive({"zero_shot/a.jsonl": b"1", "zero_shot/extra.jsonl": b"2"})
    with pytest.raises(ValueError, match="not asked for"):
        s.extract_outputs(archive, ["zero_shot/a.jsonl"], tmp_path / "runs")


def test_extract_outputs_refuses_escapes_even_when_asked_for(tmp_path):
    runs = tmp_path / "runs"
    archive = _archive({"../escaped.txt": b"x"})
    with pytest.raises(ValueError, match="outside runs"):
        s.extract_outputs(archive, ["../escaped.txt"], runs)
    assert not (tmp_path / "escaped.txt").exists()


# ---------------------------------------------------------------------------
# The upload bundle.
# ---------------------------------------------------------------------------


def test_stage_bundle_packs_the_runner_files(tmp_path):
    dest = tmp_path / "bundle"
    try:
        tarball = s.stage_bundle(None, dest)
    except FileNotFoundError as e:
        pytest.skip(f"the real bundle needs the generated data: {e}")
    assert tarball == tmp_path / "bundle.tar.gz"
    with tarfile.open(tarball, "r:gz") as tar:
        names = set(tar.getnames())
    for rel in ("infra/remote_jobs.py", "infra/remote_setup.sh", "infra/modal_app.py", "pyproject.toml", "uv.lock"):
        assert rel in names
    assert "infra/ssh_runner.py" not in names  # the laptop side stays on the laptop
    assert not any(n.endswith(".sqlite") for n in names)
    assert not any(n.startswith(("/", "./", "../")) or "\\" in n for n in names)  # POSIX paths relative to the root


# ---------------------------------------------------------------------------
# remote_jobs: what to collect, and running the jobs.
# ---------------------------------------------------------------------------


@pytest.fixture
def outputs(tmp_path):
    root = tmp_path / "outputs"
    for rel in [
        "zero_shot/x.jsonl",
        "zero_shot/x.meta.json",
        "zero_shot/x.jsonl.meta.json",
        "zero_shot/xy.jsonl",
        "zero_shot/other.jsonl",
        "train/r/metrics.jsonl",
        "train/r/run_config.json",
        "train/r/checkpoint-5/trainer_state.json",
        "train/r/checkpoint-10/trainer_state.json",
        "train/r/checkpoint-10/optimizer.pt",
        "train/r/final/adapter_config.json",
        "train/r/final/adapter_model.safetensors",
        "train/r/final/tokenizer.json",
    ]:
        _touch(root, rel)
    return root


def test_files_to_collect_picks_related_outputs(outputs):
    jobs = [{"argv": ["x"], "collect": [("zero_shot", "x.jsonl"), ("missing_folder", "y.jsonl")]}]
    assert rj.files_to_collect(jobs, outputs) == [
        "zero_shot/x.jsonl",
        "zero_shot/x.jsonl.meta.json",
        "zero_shot/x.meta.json",
    ]


def test_files_to_collect_from_a_training_tree(outputs):
    jobs = [{"argv": ["x"], "collect": [], "collect_tree": "train/r"}]
    assert rj.files_to_collect(jobs, outputs) == [
        "train/r/checkpoint-10/trainer_state.json",  # the newest checkpoint only, never the optimizer state
        "train/r/final/adapter_config.json",
        "train/r/final/adapter_model.safetensors",
        "train/r/metrics.jsonl",
        "train/r/run_config.json",
    ]
    assert rj.files_to_collect([{"argv": ["x"], "collect_tree": "train/none"}], outputs) == []


def test_run_jobs_success(tmp_path):
    out = tmp_path / "outputs"
    write = "import pathlib; pathlib.Path('outputs/zero_shot/a.jsonl').write_text('{}')"
    jobs = [
        {"argv": _py(write), "collect": [("zero_shot", "a.jsonl")]},
        {"argv": _py("import os, sys; sys.exit(0 if os.environ['FLAG'] == 'set' else 5)"), "env": {"FLAG": "set"}},
    ]
    result = rj.run_jobs(jobs, cwd=tmp_path, outputs_dir=out)
    assert [j["returncode"] for j in result["jobs"]] == [0, 0]
    assert [j["argv"] for j in result["jobs"]] == [job["argv"] for job in jobs]
    assert all(j["seconds"] >= 0 for j in result["jobs"]) and result["seconds"] >= 0
    assert result["files"] == ["zero_shot/a.jsonl"]  # the collect folder was created before the job ran


def test_run_jobs_failed_required_job_skips_the_rest(tmp_path):
    jobs = [
        {"argv": _py("import sys; sys.exit(3)"), "required": True},
        {"argv": _py("pass")},
        {"argv": _py("pass")},
    ]
    result = rj.run_jobs(jobs, cwd=tmp_path, outputs_dir=tmp_path)
    assert [j["returncode"] for j in result["jobs"]] == [3, None, None]
    assert result["jobs"][1]["seconds"] == 0.0


def test_run_jobs_failed_optional_job_does_not_stop(tmp_path):
    jobs = [{"argv": _py("import sys; sys.exit(2)")}, {"argv": _py("pass")}]
    result = rj.run_jobs(jobs, cwd=tmp_path, outputs_dir=tmp_path)
    assert [j["returncode"] for j in result["jobs"]] == [2, 0]


@POSIX_ONLY
def test_run_jobs_timeout_stops_and_skips_the_rest(tmp_path):
    jobs = [{"argv": _py("import time; time.sleep(60)")}, {"argv": _py("pass")}]
    t0 = time.monotonic()
    result = rj.run_jobs(jobs, cwd=tmp_path, outputs_dir=tmp_path, timeout_seconds=1)
    assert [j["returncode"] for j in result["jobs"]] == [rj.TIMED_OUT, None]
    assert rj.TIMED_OUT == 124
    assert time.monotonic() - t0 < 30


@POSIX_ONLY
def test_timeout_stops_the_whole_process_group(tmp_path):
    pid_file = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
        "time.sleep(60)"
    )
    rc = rj.run_command(_py(code), tmp_path, dict(os.environ), time.monotonic() + 2)
    assert rc == rj.TIMED_OUT
    child = int(pid_file.read_text())
    for _ in range(50):  # the orphaned grandchild is reaped by init shortly after it exits
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the grandchild process outlived the timeout")


# ---------------------------------------------------------------------------
# remote_jobs.main: result.json and DONE.
# ---------------------------------------------------------------------------


def test_main_writes_result_and_done(tmp_path):
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": [{"argv": _py("pass")}], "timeout_seconds": 60}))
    assert rj.main([str(tmp_path)]) == 0
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert [j["returncode"] for j in result["jobs"]] == [0]
    assert "error" not in result
    assert (tmp_path / "DONE").is_file()


def test_main_reports_a_failed_job(tmp_path):
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": [{"argv": _py("import sys; sys.exit(4)")}]}))
    assert rj.main([str(tmp_path)]) == 1
    assert json.loads((tmp_path / "result.json").read_text())["jobs"][0]["returncode"] == 4
    assert (tmp_path / "DONE").is_file()


@pytest.mark.parametrize("spec", [{"timeout_seconds": 60}, {"jobs": "not a list"}, {"jobs": [{"no_argv": 1}]}])
def test_main_still_writes_done_when_the_jobs_are_malformed(tmp_path, spec):
    (tmp_path / "jobs.json").write_text(json.dumps(spec))
    assert rj.main([str(tmp_path)]) == 1
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["error"] and result["jobs"] == [] and result["files"] == []
    assert (tmp_path / "DONE").is_file()


def test_main_still_writes_done_when_jobs_json_is_not_json(tmp_path):
    (tmp_path / "jobs.json").write_text("{not json")
    assert rj.main([str(tmp_path)]) == 1
    assert (tmp_path / "DONE").is_file()


def test_main_usage():
    assert rj.main([]) == 2
    assert rj.main(["a", "b"]) == 2


# ---------------------------------------------------------------------------
# The command line.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [["train"], ["train", "--host", "u@h"], ["train", "--config", "train/configs/smoke_2b_c1.yaml"]],
)
def test_train_needs_config_and_host(argv):
    with pytest.raises(SystemExit):
        s.build_parser().parse_args(argv)


def test_train_defaults():
    args = s.build_parser().parse_args(["train", "--host", "u@h", "--config", "c.yaml"])
    assert args.func is s.cmd_train
    assert (args.resume, args.max_steps, args.detach, args.port) == ("auto", 0, False, None)
    assert args.usd_per_hour == s.DEFAULT_USD_PER_HOUR


def test_zero_shot_defaults():
    args = s.build_parser().parse_args(["zero-shot", "--host", "u@h"])
    assert args.func is s.cmd_zero_shot
    assert args.thinking == "off" and args.split == "dev"
    assert (args.model, args.n, args.lora, args.questions) == ("Qwen/Qwen3.5-2B", 50, "", "")
    with pytest.raises(SystemExit):
        s.build_parser().parse_args(["zero-shot", "--host", "u@h", "--thinking", "maybe"])


def test_poll_command_reports_a_lost_runner():
    cmd = s.poll_command("20261215-000000_x")
    assert "echo DONE" in cmd and "echo RUNNING" in cmd and "echo LOST" in cmd
    assert "pgrep -f" in cmd and "20261215-000000_x" in cmd
