"""
Runs one (dataset, competitor, seed) job in its own subprocess with a hard
wall-clock timeout and a memory cap, so one crashing or runaway job can't take
the rest of the suite down with it. bench/run.py calls run_isolated() once
per job and always gets a result back — success or a classified failure.
"""
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RSS_POLL_INTERVAL_S = 0.5


@dataclass
class IsolatedResult:
    status: str                 # success | crash | timeout | invalid_output (bench/schema.py's status vocabulary)
    failure_category: str | None  # set here when the isolation layer itself detects the cause (timeout, oom);
                                   # otherwise left None for run.py to take from the worker's own response
    response: dict | None       # parsed JSON the worker wrote, if any
    wall_clock_seconds: float
    peak_rss_mb: float
    stderr_tail: str


def _tree_rss_mb(proc: psutil.Process) -> float:
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
        for p in procs:
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except psutil.NoSuchProcess:
        return 0.0
    return total / (1024 * 1024)


def run_isolated(request: dict, timeout_s: float, memory_mb: float, python_exe: str = sys.executable) -> IsolatedResult:
    request_dir = Path(tempfile.mkdtemp(prefix="bench_job_"))
    request_path = request_dir / "request.json"
    response_path = request_dir / "response.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")

    cmd = [python_exe, "-m", "bench.worker", str(request_path), str(response_path)]
    start = time.time()
    # stdout -> DEVNULL: the worker's actual result comes back via response.json,
    # not stdout, so there's nothing to lose by not piping it — and piping it
    # would risk a deadlock if a chatty child (the agent competitor shells out
    # to the training subprocess itself) fills the OS pipe buffer while this
    # loop is only polling, not draining.
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    ps_proc = psutil.Process(proc.pid)

    peak_rss_mb = 0.0
    timed_out = False
    oom_killed = False

    while True:
        ret = proc.poll()
        peak_rss_mb = max(peak_rss_mb, _tree_rss_mb(ps_proc))
        elapsed = time.time() - start

        if ret is not None:
            break
        if elapsed > timeout_s:
            timed_out = True
            _kill_tree(ps_proc)
            proc.wait(timeout=10)
            break
        if peak_rss_mb > memory_mb:
            oom_killed = True
            _kill_tree(ps_proc)
            proc.wait(timeout=10)
            break
        time.sleep(RSS_POLL_INTERVAL_S)

    wall_clock = time.time() - start
    # The process has already exited (naturally, or via _kill_tree + wait()
    # above) by this point, so communicate() just drains the remaining stderr
    # buffer and closes the pipe — it does not block on a live process.
    _, stderr = proc.communicate(timeout=5)

    response = None
    if response_path.exists():
        try:
            response = json.loads(response_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            response = None

    # Status vocabulary is exactly {success, crash, timeout, invalid_output}
    # (bench/schema.py). "oom" is a failure_category (bench/taxonomy.py),
    # not a status — a memory-cap kill is still a crash.
    failure_category = None
    if timed_out:
        status = "timeout"
        failure_category = "timeout"
    elif oom_killed:
        status = "crash"
        failure_category = "oom"
    elif response is not None and response.get("status") == "success":
        status = "success"
    elif response is not None and response.get("status") == "failure":
        status = "crash"
    else:
        # Process exited without ever writing a valid response.json — e.g. a
        # segfault, an uncaught exception before the worker's own try/except
        # was even reachable, or a corrupted write.
        status = "invalid_output"

    return IsolatedResult(
        status=status, failure_category=failure_category, response=response,
        wall_clock_seconds=wall_clock, peak_rss_mb=peak_rss_mb, stderr_tail=(stderr or "")[-4000:],
    )


def _kill_tree(ps_proc: psutil.Process):
    try:
        children = ps_proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in children:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        ps_proc.kill()
    except psutil.NoSuchProcess:
        pass
