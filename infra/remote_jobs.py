"""Run a list of jobs on a rented GPU machine, the way infra/modal_app.py's run_jobs does inside a Modal container.

infra/ssh_runner.py uploads a jobs file and starts this script on the machine, detached from the SSH session, so a
dropped connection or a closed laptop does not stop a training run:

    .venv/bin/python -m infra.remote_jobs ~/jobs/<job id>

The folder holds jobs.json on the way in: {"jobs": [...], "timeout_seconds": N}. This script writes, beside it:
- result.json: each job's exit code and seconds, and the files to bring back (paths relative to the outputs folder);
- DONE: written last, so its presence means result.json is complete.
The output of every command goes to the log that ssh_runner.py starts this script with (run.log).

A job is the same dict modal_app.py's planners build: {"argv": [...], "collect": [(folder, file name), ...]} with the
optional keys "env", "required", "meta_patch", "collect_tree" and "inputs" (here, paths to files already uploaded).
Paths inside the jobs (/outputs/..., /tmp/merged/...) are the same as in the Modal container, so the planners are
reused unchanged; infra/remote_setup.sh creates /outputs and /cache and hands them to the login user.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from infra.modal_app import (
    OUTPUTS_DIR,
    apply_meta_patch,
    list_tree,
    related_outputs,
    select_train_back_files,
)

RESULT_FILE = "result.json"
DONE_FILE = "DONE"
JOBS_FILE = "jobs.json"
TIMED_OUT = 124  # the exit code GNU timeout uses


def files_to_collect(jobs: list[dict], outputs_dir: str | Path = OUTPUTS_DIR) -> list[str]:
    """Paths relative to the outputs folder of every file the jobs asked to bring back, as run_jobs collects them."""
    outputs_dir = Path(outputs_dir)
    chosen: list[str] = []
    for job in jobs:
        for folder, name in job.get("collect", []):
            remote_dir = outputs_dir / folder
            names = [p.name for p in remote_dir.iterdir() if p.is_file()] if remote_dir.is_dir() else []
            chosen += [f"{folder}/{match}" for match in related_outputs(name, names)]
        if job.get("collect_tree"):
            folder = job["collect_tree"]
            chosen += [f"{folder}/{rel}" for rel in select_train_back_files(list_tree(outputs_dir / folder))]
    return sorted(set(chosen))


def run_command(argv: list[str], cwd: str | Path, env: dict, deadline: float | None) -> int:
    """Run one command in its own process group; past the deadline (a time.monotonic() value), stop the whole group.

    Training starts vLLM workers as child processes, so stopping only the top process would leave the GPU busy and
    the meter running. A stopped command returns TIMED_OUT.
    """
    proc = subprocess.Popen(argv, cwd=str(cwd), env=env, start_new_session=True)
    try:
        return proc.wait(timeout=None if deadline is None else max(deadline - time.monotonic(), 0))
    except subprocess.TimeoutExpired:
        print("stopping: the job ran past its time limit", flush=True)
        for sig, grace in ((signal.SIGINT, 60), (signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                continue
        return TIMED_OUT


def run_jobs(
    jobs: list[dict], cwd: str | Path, outputs_dir: str | Path = OUTPUTS_DIR, timeout_seconds: float | None = None
) -> dict:
    """Run each job in turn; a failed "required" job skips the rest. Returns what result.json holds.

    timeout_seconds caps all the jobs together, as the Modal container's timeout does; None means no cap.
    """
    start = time.monotonic()
    deadline = None if timeout_seconds is None else start + timeout_seconds
    results = []
    stopped = False
    for job in jobs:
        if stopped:
            results.append({"argv": job["argv"], "returncode": None, "seconds": 0.0})
            continue
        for folder, _ in job.get("collect", []):
            Path(outputs_dir, folder).mkdir(parents=True, exist_ok=True)
        print("+ " + shlex.join(job["argv"]), flush=True)
        t0 = time.monotonic()
        env = {**os.environ, **job.get("env", {})}
        code = run_command(job["argv"], cwd, env, deadline)
        results.append({"argv": job["argv"], "returncode": code, "seconds": time.monotonic() - t0})
        if code == 0 and job.get("meta_patch") and not apply_meta_patch(job["meta_patch"]):
            print(f"warning: no meta file at {job['meta_patch']['meta']} to record the adapter in", flush=True)
        if code == TIMED_OUT or (code != 0 and job.get("required")):
            print(f"stopping the remaining jobs (exit {code})", flush=True)
            stopped = True
    return {
        "jobs": results,
        "files": files_to_collect(jobs, outputs_dir),
        "seconds": time.monotonic() - start,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m infra.remote_jobs <job folder holding jobs.json>", file=sys.stderr)
        return 2
    job_dir = Path(args[0]).expanduser()
    cwd = Path(__file__).resolve().parent.parent
    try:
        spec = json.loads((job_dir / JOBS_FILE).read_text(encoding="utf-8"))
        result = run_jobs(spec["jobs"], cwd, timeout_seconds=spec.get("timeout_seconds"))
    except Exception as e:  # still write DONE, so the laptop stops waiting and shows the error
        result = {"jobs": [], "files": [], "seconds": 0.0, "error": f"{type(e).__name__}: {e}"}
    (job_dir / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (job_dir / DONE_FILE).write_text("done\n", encoding="utf-8")
    ok = "error" not in result and all(j["returncode"] == 0 for j in result["jobs"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
