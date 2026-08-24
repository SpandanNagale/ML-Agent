"""
Runs exactly one (dataset, competitor, seed) job. Always invoked as a fresh
subprocess by bench/isolation.py:

    python -m bench.worker <request_json_path> <response_json_path>

request.json: {"dataset_key": str, "competitor": str, "seed": int, "time_budget_s": float|null}
response.json (written no matter what, success or failure):
    success -> {"status": "success", "metric_name", "metric_value", "metric_ci_low",
                "metric_ci_high", "prompt_tokens", "completion_tokens", "usd_cost", "extra"}
    failure -> {"status": "failure", "failure_category", "traceback"}

Never assume this process's cwd is the repo root by the time it does real
work: it chdir's into a fresh temp directory first, so a competitor that
writes relative-path files (the agent competitor does, heavily — see
bench/competitors/agent_competitor.py) can't collide with another job running
concurrently, or with the real outputs/ directory a human is using this repo
for at the same time.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.model_selection import train_test_split

from bench.data import load_dataset
from bench.metrics import bootstrap_ci, metric_name_for
from bench.taxonomy import classify


def _write_response(path: Path, payload: dict):
    path.write_text(json.dumps(payload, default=str), encoding="utf-8")


def main(request_path: str, response_path: str):
    response_path = Path(response_path)
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))

    work_dir = tempfile.mkdtemp(prefix="bench_worker_cwd_")
    os.chdir(work_dir)

    try:
        payload = _run(request)
        _write_response(response_path, payload)
    except Exception as e:  # noqa: BLE001 — this is the top-level failure boundary by design
        category, tb_str = classify(e)
        _write_response(response_path, {
            "status": "failure",
            "failure_category": category,
            "traceback": tb_str,
        })


def _run(request: dict) -> dict:
    from bench.competitors import REGISTRY

    dataset = load_dataset(request["dataset_key"])
    seed = request["seed"]
    competitor_name = request["competitor"]
    time_budget_s = request.get("time_budget_s")

    stratify = dataset.y if dataset.task_type != "regression" else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X, dataset.y, test_size=0.2, random_state=seed, stratify=stratify,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X, dataset.y, test_size=0.2, random_state=seed,
        )

    dataset_meta = {
        "key": dataset.key, "name": dataset.name, "target": dataset.target,
        "task_type": dataset.task_type, "n_rows": len(dataset.X), "n_features": dataset.X.shape[1],
    }

    competitor_fn = REGISTRY[competitor_name]
    result = competitor_fn(X_train, y_train, X_test, dataset.task_type, seed, time_budget_s, dataset_meta)

    metric_name = metric_name_for(dataset.task_type)
    if dataset.task_type == "binary_classification":
        classes = sorted(y_train.unique())
        positive_label = classes[1]
        y_true = (y_test == positive_label).astype(int).to_numpy()
        y_pred = (np.asarray(result.y_pred) == positive_label).astype(int)
        y_proba = np.asarray(result.y_proba) if result.y_proba is not None else y_pred.astype(float)
    else:
        y_true = y_test.to_numpy()
        y_pred = np.asarray(result.y_pred)
        y_proba = None

    point, lo, hi = bootstrap_ci(dataset.task_type, y_true, y_pred, y_proba, n_boot=1000, seed=seed)

    return {
        "status": "success",
        "metric_name": metric_name,
        "metric_value": point,
        "metric_ci_low": lo,
        "metric_ci_high": hi,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "usd_cost": result.usd_cost,
        "extra": result.extra,
    }


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
