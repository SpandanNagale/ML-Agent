"""
Benchmark orchestrator: `python -m bench.run [options]`

Runs every requested (dataset, competitor, seed) job in its own isolated
subprocess (bench/isolation.py), appends one row per run to bench/results.db
(bench/schema.py), and never overwrites — --resume just skips triples that
already have a row.

AutoGluon and FLAML get "the same wall-clock budget as the agent" (per the
brief) by construction: for each dataset, the agent competitor's jobs run
first, its measured wall-clock is averaged across successful seeds, and that
average becomes time_budget_s for every autogluon/flaml job on that dataset.
If the agent never succeeds on a dataset (or wasn't requested this run and no
prior agent rows exist for it), --default-budget-s is used instead and the
run is annotated with time_budget_s so this is visible in results.csv.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.data import load_registry
from bench.isolation import run_isolated
from bench.schema import DB_PATH, RunRow, completed_keys, connect, git_sha, insert_run

ALL_COMPETITORS = ["dumb_baseline", "sensible_baseline", "autogluon", "flaml", "agent"]
BUDGETED_COMPETITORS = {"autogluon", "flaml"}
DEFAULT_SEEDS = [1, 2, 3]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ML Agent benchmark suite")
    p.add_argument("--datasets", type=str, default=None,
                    help="Comma-separated dataset keys (default: all 15 in bench/datasets.yaml)")
    p.add_argument("--competitors", type=str, default=None,
                    help=f"Comma-separated competitor names (default: all of {ALL_COMPETITORS})")
    p.add_argument("--seeds", type=str, default=None,
                    help=f"Comma-separated integer seeds (default: {DEFAULT_SEEDS})")
    p.add_argument("--resume", action="store_true",
                    help="Skip (dataset, competitor, seed) triples that already have a row in results.db")
    p.add_argument("--timeout", type=float, default=1800.0, help="Per-job hard timeout in seconds (default: 1800)")
    p.add_argument("--memory-mb", type=float, default=32000.0,
                    help="Per-job RSS cap in MB before the job is killed and recorded as an oom crash (default: 32000)")
    p.add_argument("--default-budget-s", type=float, default=300.0,
                    help="time_budget_s for autogluon/flaml when no agent runtime is available yet for a dataset")
    p.add_argument("--db", type=str, default=str(DB_PATH), help="Path to results.db")
    return p.parse_args(argv)


def resolve_time_budget(db_path: Path, dataset_key: str, default_budget_s: float) -> tuple[float, bool]:
    """Returns (budget_seconds, was_measured_from_agent)."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT wall_clock_seconds FROM runs WHERE dataset_key=? AND competitor='agent' "
            "AND status='success' AND wall_clock_seconds IS NOT NULL", (dataset_key,),
        ).fetchall()
    values = [r[0] for r in rows]
    if values:
        return statistics.mean(values), True
    return default_budget_s, False


def run_job(dataset_key: str, task_type: str, openml_task_id: int, competitor: str, seed: int,
            time_budget_s: float | None, args, sha: str, run_ts: str) -> RunRow:
    request = {"dataset_key": dataset_key, "competitor": competitor, "seed": seed, "time_budget_s": time_budget_s}
    result = run_isolated(request, timeout_s=args.timeout, memory_mb=args.memory_mb)

    row_kwargs = dict(
        run_timestamp=run_ts, git_sha=sha, dataset_key=dataset_key, openml_task_id=openml_task_id,
        task_type=task_type, competitor=competitor, seed=seed, status=result.status,
        wall_clock_seconds=result.wall_clock_seconds, peak_rss_mb=result.peak_rss_mb,
        time_budget_s=time_budget_s,
    )

    if result.status == "success" and result.response is not None:
        r = result.response
        row_kwargs.update(
            metric_name=r.get("metric_name"), metric_value=r.get("metric_value"),
            metric_ci_low=r.get("metric_ci_low"), metric_ci_high=r.get("metric_ci_high"),
            prompt_tokens=r.get("prompt_tokens", 0), completion_tokens=r.get("completion_tokens", 0),
            usd_cost=r.get("usd_cost", 0.0), extra_json=json.dumps(r.get("extra", {}), default=str),
        )
    else:
        failure_category = result.failure_category
        traceback_str = result.stderr_tail
        if result.response is not None:
            failure_category = failure_category or result.response.get("failure_category")
            traceback_str = result.response.get("traceback") or traceback_str
        row_kwargs.update(failure_category=failure_category or "unknown", traceback=traceback_str)

    return RunRow(**row_kwargs)


def main(argv=None):
    args = parse_args(argv)
    db_path = Path(args.db)
    sha = git_sha(Path(__file__).resolve().parent.parent)

    registry = load_registry()
    dataset_keys = args.datasets.split(",") if args.datasets else [d["key"] for d in registry]
    competitors = args.competitors.split(",") if args.competitors else list(ALL_COMPETITORS)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(DEFAULT_SEEDS)

    entries_by_key = {d["key"]: d for d in registry}
    for k in dataset_keys:
        if k not in entries_by_key:
            print(f"Unknown dataset key: {k!r} (see bench/datasets.yaml)", file=sys.stderr)
            return 2
    for c in competitors:
        if c not in ALL_COMPETITORS:
            print(f"Unknown competitor: {c!r} (choices: {ALL_COMPETITORS})", file=sys.stderr)
            return 2

    done = completed_keys(db_path) if args.resume else set()

    # Build the schedule: for each dataset, 'agent' jobs (if requested) come
    # first so their measured wall-clock can budget autogluon/flaml.
    schedule: list[tuple[str, str, int]] = []
    for key in dataset_keys:
        ordered = sorted(competitors, key=lambda c: 0 if c == "agent" else 1)
        for competitor in ordered:
            for seed in seeds:
                triple = (key, competitor, seed)
                if triple in done:
                    continue
                schedule.append(triple)

    total = len(schedule)
    if total == 0:
        print("Nothing to run — everything requested is already in results.db (use without --resume to redo).")
        return 0

    print(f"Benchmark: {len(dataset_keys)} datasets x {len(competitors)} competitors x {len(seeds)} seeds "
          f"= {len(dataset_keys) * len(competitors) * len(seeds)} jobs total, {total} pending"
          f"{' (--resume)' if args.resume else ''}.")
    print(f"git SHA: {sha}  |  results.db: {db_path}\n")

    run_ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    budget_cache: dict[str, float] = {}
    start_time = time.time()
    completed = 0

    try:
        for key, competitor, seed in schedule:
            entry = entries_by_key[key]
            time_budget_s = None
            if competitor in BUDGETED_COMPETITORS:
                if key not in budget_cache:
                    budget, measured = resolve_time_budget(db_path, key, args.default_budget_s)
                    budget_cache[key] = budget
                    tag = "measured from agent" if measured else "default (no agent runtime yet)"
                    print(f"  [{key}] time_budget_s={budget:.0f}s ({tag})")
                time_budget_s = budget_cache[key]

            job_start = time.time()
            row = run_job(key, entry["task_type"], entry["task_id"], competitor, seed,
                           time_budget_s, args, sha, run_ts)
            insert_run(row, db_path)
            job_elapsed = time.time() - job_start
            completed += 1

            # Agent jobs change the budget for this dataset's autogluon/flaml
            # runs, so drop the cache entry to force a re-resolve next time
            # a budgeted competitor for this dataset is scheduled.
            if competitor == "agent":
                budget_cache.pop(key, None)

            avg = (time.time() - start_time) / completed
            eta_s = avg * (total - completed)
            status_tag = row.status if row.status == "success" else f"{row.status}/{row.failure_category}"
            metric_tag = f"{row.metric_name}={row.metric_value:.4f}" if row.metric_value is not None else "-"
            print(f"[{completed}/{total}] {key:24s} {competitor:18s} seed={seed}  "
                  f"{status_tag:24s} {metric_tag:20s} {job_elapsed:7.1f}s  "
                  f"(ETA {eta_s/60:6.1f} min)")
    except KeyboardInterrupt:
        print(f"\nInterrupted after {completed}/{total} pending jobs. "
              f"Progress is saved in {db_path} — re-run with --resume to continue.")
        return 130

    print(f"\nDone. {completed}/{total} jobs run in {(time.time() - start_time)/60:.1f} min. "
          f"Results in {db_path}. Generate the report with: python -m bench.report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
