"""Run the repo's GPU jobs on any rented Linux GPU machine reachable over SSH, and copy the outputs back.

Modal costs about $2.91 an hour for an A100 80 GB; renting the same card by the hour elsewhere costs about $0.87 to
$1.09 (results/compute_options.md). This runner does what infra/modal_app.py does, on a machine I rent myself:
Thunder Compute, Vast.ai, RunPod, Jarvislabs, or anything else with SSH, an NVIDIA GPU and Ubuntu. It reuses
modal_app.py's bundle builder and job planners, so the commands, the paths inside the jobs, and the files that come
back are the same as on Modal.

    python -m infra.ssh_runner train --host ubuntu@203.0.113.7 --port 22022 --identity ~/.ssh/thunder \\
        --config train/configs/smoke_2b_c1.yaml --max-steps 5
    python -m infra.ssh_runner zero-shot --host ... --model Qwen/Qwen3.5-2B \\
        --lora /outputs/train/smoke_2b_c1/final --thinking off --split dev --n 20
    python -m infra.ssh_runner attach --host ... --job 20261215-0412_smoke_2b_c1
    python -m infra.ssh_runner gpu-check --host ...

Each launch:
1. builds the upload bundle (modal_app.build_bundle, plus this folder's 3 files) and sends it as one tar.gz;
2. unpacks it into ~/abstain-sql on the machine, keeping the .venv, and runs infra/remote_setup.sh, which installs
   exactly the packages in uv.lock (a no-op once they are there) and creates /outputs and /cache;
3. writes the jobs to ~/jobs/<job id>/jobs.json and starts infra/remote_jobs.py detached, so a dropped connection
   or a closed laptop does not stop the run;
4. checks every 30 seconds until the job folder holds DONE, printing the log's last line;
5. streams the requested files back as one tar archive into runs/, and prints the minutes and an estimated cost.

If the laptop loses the connection during step 4, `attach` with the job id picks up at step 4. Checkpoints stay
under /outputs/train/<run_name>/ on the machine's disk, so `train --resume auto` continues a stopped run on the
same machine. The machine bills while it is on: stop it, or snapshot and delete it, when the work is done.

Nothing here reads a secret. Unauthenticated Hugging Face downloads work for the Qwen3.5 models.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("ABSTAIN_SQL_SKIP_MODAL_APP", "1")  # only modal_app's helpers, not its Modal app

from infra.modal_app import (  # noqa: E402
    DEFAULT_TIMEOUT_MINUTES,
    DEFAULT_TRAIN_TIMEOUT_MINUTES,
    OUTPUTS_DIR,
    REPO_ROOT,
    build_bundle,
    container_path,
    local_path_for,
    plan_train_job,
    plan_zero_shot_jobs,
    read_train_config,
    repo_relative,
    run_name_of,
    train_output_dir,
)

REMOTE_CODE = "$HOME/abstain-sql"  # unpacked bundle and its .venv; expanded by the remote shell
REMOTE_JOBS = "$HOME/jobs"
REMOTE_TARBALL = "$HOME/abstain-sql-bundle.tar.gz"
RUNNER_FILES = ("infra/modal_app.py", "infra/remote_jobs.py", "infra/remote_setup.sh")
STAGE_DIR = REPO_ROOT / "runs" / "_ssh_bundle"
POLL_SECONDS = 30
DEFAULT_USD_PER_HOUR = 1.09  # Thunder Compute's A100 80 GB, read 2026-12-14 (results/compute_options.md)

# The same environment the Modal image sets (infra/modal_app.py), plus the venv first on PATH so a job's "python"
# is the locked one. HF_HOME and VLLM_CACHE_ROOT sit under /cache, so the next run skips the weight download.
REMOTE_ENV = {
    "HF_HOME": "/cache/huggingface",
    "VLLM_CACHE_ROOT": "/cache/vllm",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


# ---------------------------------------------------------------------------
# Pure helpers: no network. tests/test_ssh_runner.py covers these.
# ---------------------------------------------------------------------------


class Host:
    """How to reach the machine: an ssh destination (user@ip, or an alias from ~/.ssh/config), port and key."""

    def __init__(self, dest: str, port: int | None = None, identity: str | None = None):
        if not dest or dest.startswith("-"):
            raise ValueError(f"--host must be user@address or an ssh alias, not {dest!r}")
        self.dest, self.port, self.identity = dest, port, identity

    def _common(self) -> list[str]:
        opts = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30"]
        opts += [
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "IdentityAgent=none",
        ]  # only the key given, as Thunder's own command does
        if self.identity:
            opts += ["-i", str(Path(self.identity).expanduser())]
        return opts

    def ssh_argv(self, command: str) -> list[str]:
        """ssh running one command string in the remote login shell."""
        port = ["-p", str(self.port)] if self.port else []
        return ["ssh", *self._common(), *port, self.dest, command]

    def scp_argv(self, local: str | Path, remote: str) -> list[str]:
        """scp one local file to a remote path.

        OpenSSH 9 and later copy over SFTP, which does not expand $HOME, so a leading "$HOME/" becomes a path
        relative to the login directory, which SFTP starts in.
        """
        port = ["-P", str(self.port)] if self.port else []
        remote = remote[len("$HOME/") :] if remote.startswith("$HOME/") else remote
        return ["scp", *self._common(), *port, str(local), f"{self.dest}:{remote}"]


def job_id(name: str, now: float | None = None) -> str:
    """A sortable, file-name-safe job id: <UTC date-time>_<name>."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:60] or "job"
    return f"{stamp}_{safe}"


def env_prefix(env: dict[str, str]) -> str:
    """`env A=1 B=2` for a remote command line, each value quoted."""
    return "env " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())


def unpack_command() -> str:
    """Replace the code on the machine with the uploaded bundle, keeping the .venv, then run the setup script."""
    return (
        f'mkdir -p "{REMOTE_CODE}" && cd "{REMOTE_CODE}" && '
        "find . -mindepth 1 -maxdepth 1 ! -name .venv -exec rm -rf {} + && "
        f'tar xzf "{REMOTE_TARBALL}" && rm -f "{REMOTE_TARBALL}" && bash infra/remote_setup.sh'
    )


def launch_command(jid: str) -> str:
    """Start infra/remote_jobs.py for one job folder, detached from the SSH session (setsid, nohup, no stdin)."""
    job_dir = f"{REMOTE_JOBS}/{jid}"
    env = {**REMOTE_ENV, "PYTHONPATH": REMOTE_CODE}
    env_str = " ".join(f'{k}="{v}"' if "$" in v else f"{k}={shlex.quote(v)}" for k, v in env.items())
    return (
        f'cd "{REMOTE_CODE}" && {env_str} PATH="{REMOTE_CODE}/.venv/bin:$PATH" '
        f'setsid nohup python -m infra.remote_jobs "{job_dir}" > "{job_dir}/run.log" 2>&1 < /dev/null & echo started'
    )


def poll_command(jid: str) -> str:
    """Print DONE if the job finished, RUNNING if its runner is alive, else LOST; then the log's last non-empty line.

    LOST means the runner died without writing DONE (the machine restarted, or the process was killed), so the
    laptop stops waiting instead of polling forever while the machine bills.
    """
    job_dir = f"{REMOTE_JOBS}/{jid}"
    return (
        f'if test -f "{job_dir}/DONE" ; then echo DONE ; '
        # "[i]nfra" matches "infra" but not itself, so pgrep never finds the shell that runs this very command.
        f"elif pgrep -f {shlex.quote('[i]nfra.remote_jobs .*' + jid)} > /dev/null; then echo RUNNING; "
        "else echo LOST; fi; "
        f"tr '\\r' '\\n' 2>/dev/null < \"{job_dir}/run.log\" | grep -v '^[[:space:]]*$' | tail -n 1"
    )


def fetch_command(rel_paths: list[str]) -> str:
    """Write the listed files under /outputs to stdout as one gzipped tar archive."""
    return f"cd {OUTPUTS_DIR} && tar czf - -- " + " ".join(shlex.quote(p) for p in rel_paths)


def extract_outputs(archive: bytes, wanted: list[str], runs_dir: Path = REPO_ROOT / "runs") -> list[Path]:
    """Write the archive's files under runs/, refusing any member that is not one of the files asked for."""
    wanted_set = set(wanted)
    written = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = member.name[2:] if member.name.startswith("./") else member.name
            if name not in wanted_set:
                raise ValueError(f"the archive holds a file that was not asked for: {member.name!r}")
            target = local_path_for(name, runs_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = tar.extractfile(member)
            target.write_bytes(data.read() if data else b"")
            written.append(target)
    return written


def stage_bundle(train_config: str | None, dest: Path) -> Path:
    """Build the bundle into dest plus this runner's remote files, and pack it as dest.tar.gz. Returns the tarball."""
    count, size = build_bundle(dest=dest, train_config=train_config)
    for rel in RUNNER_FILES:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
    tarball = dest.with_suffix(".tar.gz")
    with tarfile.open(tarball, "w:gz") as tar:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(dest).as_posix())
    print(
        f"Upload bundle: {count + len(RUNNER_FILES)} files, {size / 1e6:.1f} MB, packed to "
        f"{tarball.stat().st_size / 1e6:.1f} MB",
        file=sys.stderr,
    )
    return tarball


def format_cost(seconds: float, usd_per_hour: float) -> str:
    return (
        f"Job time: {seconds / 60:.1f} min, about ${seconds / 3600 * usd_per_hour:.3f} at ${usd_per_hour:.2f}/hour. "
        "The machine bills for every minute it is on, including setup and idle time: check the provider's bill, log "
        "it in results/spend.md, and stop or delete the machine when the work is done."
    )


# ---------------------------------------------------------------------------
# Network steps.
# ---------------------------------------------------------------------------


def _run(argv: list[str], *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=capture, check=check)


def upload_and_setup(host: Host, train_config: str | None) -> None:
    # The process id keeps 2 launches in the same second (one per machine) from sharing a folder.
    stage = STAGE_DIR.with_name(f"{STAGE_DIR.name}_{int(time.time())}_{os.getpid()}")
    try:
        tarball = stage_bundle(train_config, stage)
        _run(host.scp_argv(tarball, REMOTE_TARBALL))
        print("Unpacking and checking the environment (the first run installs about 10 GB of packages)...")
        _run(host.ssh_argv(unpack_command()))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        stage.with_suffix(".tar.gz").unlink(missing_ok=True)


def upload_inputs(host: Host, inputs: dict[str, Path]) -> None:
    """Send local files the jobs read (a custom question set) to their paths on the machine."""
    for remote, local in inputs.items():
        _run(host.ssh_argv(f"mkdir -p {shlex.quote(str(Path(remote).parent.as_posix()))}"))
        _run(host.scp_argv(local, remote))


def start_jobs(host: Host, jobs: list[dict], name: str, timeout_minutes: int) -> str:
    jid = job_id(name)
    spec = {"jobs": jobs, "timeout_seconds": timeout_minutes * 60}
    local = STAGE_DIR.with_name(f"_ssh_jobs_{jid}.json")
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    try:
        _run(host.ssh_argv(f'mkdir -p "{REMOTE_JOBS}/{jid}"'))
        _run(host.scp_argv(local, f"{REMOTE_JOBS}/{jid}/jobs.json"))
    finally:
        local.unlink(missing_ok=True)
    _run(host.ssh_argv(launch_command(jid)))
    print(
        f"Started job {jid}. If this window closes, continue with: python -m infra.ssh_runner attach "
        f"--host {host.dest}{f' --port {host.port}' if host.port else ''} --job {jid}"
    )
    return jid


def wait_and_fetch(host: Host, jid: str, usd_per_hour: float) -> bool:
    """Wait for DONE, bring the files back, print each job's status. True if every job passed."""
    last = None
    while True:
        out = _run(host.ssh_argv(poll_command(jid)), capture=True, check=False)
        lines = out.stdout.decode("utf-8", "replace").splitlines()
        if lines and lines[0] == "DONE":
            break
        if lines and lines[0] == "LOST":
            print(f"The job runner on the machine stopped without finishing. Its log: {REMOTE_JOBS}/{jid}/run.log")
            print("Checkpoints saved so far stay on the machine; relaunch train with --resume auto.")
            return False
        tail = lines[1][:200] if len(lines) > 1 else ""
        if tail and tail != last:
            print(f"[{time.strftime('%H:%M:%S')}] {tail}", flush=True)
            last = tail
        time.sleep(POLL_SECONDS)
    raw = _run(host.ssh_argv(f'cat "{REMOTE_JOBS}/{jid}/result.json"'), capture=True).stdout
    result = json.loads(raw.decode("utf-8"))
    if result.get("error"):
        print(f"The job runner failed: {result['error']}. See {REMOTE_JOBS}/{jid}/run.log on the machine.")
    files = result.get("files", [])
    if files:
        archive = _run(host.ssh_argv(fetch_command(files)), capture=True).stdout
        for path in extract_outputs(archive, files):
            print(f"Saved {path.relative_to(REPO_ROOT)} ({path.stat().st_size / 1e3:.1f} kB)")
    ok = not result.get("error")
    for j in result.get("jobs", []):
        code = j["returncode"]
        status = "SKIPPED" if code is None else "ok" if code == 0 else f"FAILED (exit {code})"
        ok = ok and code == 0
        print(f"{status}, {j['seconds'] / 60:.1f} min: {shlex.join(j['argv'])}")
    print(format_cost(result.get("seconds", 0.0), usd_per_hour))
    return ok


# ---------------------------------------------------------------------------
# Command line.
# ---------------------------------------------------------------------------


def _host(args) -> Host:
    return Host(args.host, args.port, args.identity)


def cmd_train(args) -> int:
    config_rel = repo_relative(args.config)
    run_name = run_name_of(read_train_config(config_rel))
    job = plan_train_job(config_rel, run_name, container_path(args.resume), args.max_steps or None)
    host = _host(args)
    upload_and_setup(host, config_rel)
    print(f"Training {run_name} from {config_rel}; checkpoints in {train_output_dir(run_name)}/ on the machine.")
    jid = start_jobs(host, [job], run_name, args.timeout_minutes)
    if args.detach:
        return 0
    ok = wait_and_fetch(host, jid, args.usd_per_hour)
    if not (REPO_ROOT / "runs" / "train" / run_name / "final" / "adapter_model.safetensors").is_file():
        print("No final adapter came back. Relaunch with --resume auto to continue from the newest checkpoint.")
    return 0 if ok else 1


def cmd_zero_shot(args) -> int:
    inputs: dict[str, Path] = {}
    remote_questions = None
    if args.questions:
        local_q = Path(args.questions)
        remote_questions = f"/tmp/inputs/{local_q.name}"
        inputs[remote_questions] = local_q
    jobs = plan_zero_shot_jobs(
        model=args.model,
        split=args.split,
        n=args.n,
        thinking=args.thinking,
        lora=container_path(args.lora) or None,
        remote_questions=remote_questions,
        source=Path(args.questions).stem if args.questions else args.split,
        max_tokens=args.max_tokens,
        samples=args.samples,
        extra=["--no-abstain"] if args.no_abstain else None,
    )
    host = _host(args)
    upload_and_setup(host, None)
    upload_inputs(host, inputs)
    jid = start_jobs(host, jobs, f"zero_shot_{args.model.split('/')[-1]}", args.timeout_minutes)
    if args.detach:
        return 0
    return 0 if wait_and_fetch(host, jid, args.usd_per_hour) else 1


def cmd_attach(args) -> int:
    return 0 if wait_and_fetch(_host(args), args.job, args.usd_per_hour) else 1


def cmd_gpu_check(args) -> int:
    """Install the environment and check that vLLM can start on this machine's GPU, without training."""
    host = _host(args)
    upload_and_setup(host, None)
    check = (
        "from vllm import LLM, SamplingParams; "
        "llm = LLM('Qwen/Qwen3.5-0.8B', gpu_memory_utilization=0.3, max_model_len=2048); "
        "print(llm.generate(['SELECT 1 + 1 returns'], SamplingParams(max_tokens=8))[0].outputs[0].text)"
    )
    env = {**REMOTE_ENV, "PYTHONPATH": "."}
    return _run(
        host.ssh_argv(f'cd "{REMOTE_CODE}" && {env_prefix(env)} .venv/bin/python -c {shlex.quote(check)}'), check=False
    ).returncode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m infra.ssh_runner", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--host", required=True, help="user@address, or an alias from ~/.ssh/config")
        p.add_argument("--port", type=int, default=None, help="SSH port (Thunder Compute gives each machine its own)")
        p.add_argument("--identity", default=None, help="the private key file for this machine")
        p.add_argument("--usd-per-hour", type=float, default=DEFAULT_USD_PER_HOUR, help="for the cost estimate")

    t = sub.add_parser("train", help="one GRPO training run from a YAML config")
    common(t)
    t.add_argument("--config", required=True)
    t.add_argument("--resume", default="auto", help="auto, none, or a checkpoint folder under /outputs/")
    t.add_argument("--max-steps", type=int, default=0, help="0 keeps the config's max_steps")
    t.add_argument("--timeout-minutes", type=int, default=DEFAULT_TRAIN_TIMEOUT_MINUTES)
    t.add_argument("--detach", action="store_true", help="start the run and return; use attach later")
    t.set_defaults(func=cmd_train)

    z = sub.add_parser("zero-shot", help="answer questions with a base or merged model (eval/generate.py)")
    common(z)
    z.add_argument("--model", default="Qwen/Qwen3.5-2B")
    z.add_argument("--lora", default="", help="an adapter folder on the machine, merged in first")
    z.add_argument("--split", default="dev")
    z.add_argument("--n", type=int, default=50)
    z.add_argument("--thinking", default="off", choices=("on", "off", "both"))
    z.add_argument("--questions", default="", help="a local .jsonl of questions, uploaded; replaces --split")
    z.add_argument("--max-tokens", type=int, default=1024)
    z.add_argument("--samples", type=int, default=1)
    z.add_argument("--no-abstain", action="store_true", help="the accuracy-only baseline prompt")
    z.add_argument("--timeout-minutes", type=int, default=DEFAULT_TIMEOUT_MINUTES)
    z.add_argument("--detach", action="store_true")
    z.set_defaults(func=cmd_zero_shot)

    a = sub.add_parser("attach", help="wait for a started job and bring its files back")
    common(a)
    a.add_argument("--job", required=True)
    a.set_defaults(func=cmd_attach)

    g = sub.add_parser("gpu-check", help="install the environment and start vLLM once, to test a new machine")
    common(g)
    g.set_defaults(func=cmd_gpu_check)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except subprocess.CalledProcessError as e:
        print(f"A remote step failed (exit {e.returncode}): {shlex.join(map(str, e.cmd))[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
