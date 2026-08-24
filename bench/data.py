"""
Dataset loading for the benchmark: fetches OpenML tasks, verifies each
download against the content_hash pinned in datasets.yaml, and caches the
result to disk so repeat runs don't hit the network.

Reproducibility note: OpenML datasets are versioned but not immutable in
practice (deactivations, quality recomputation, and rare corrections do
happen). Pinning content_hash here means a run either sees exactly the data
the suite was designed against, or fails loudly with DataIntegrityError
instead of silently benchmarking against different data than last time.
"""
import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BENCH_DIR = Path(__file__).resolve().parent
DATASETS_YAML = BENCH_DIR / "datasets.yaml"
CACHE_DIR = BENCH_DIR / "cache"

TASK_TYPES = ("binary_classification", "multiclass_classification", "regression")


class DataIntegrityError(RuntimeError):
    """Raised when a freshly downloaded dataset's content hash doesn't match
    the value pinned in datasets.yaml — OpenML changed underneath us."""


@dataclass
class Dataset:
    key: str                 # short slug, e.g. "credit_g"
    task_id: int
    dataset_id: int
    name: str
    task_type: str            # one of TASK_TYPES
    target: str
    source_suite: str         # "OpenML-CC18" or "OpenML-CTR23"
    content_hash: str
    X: pd.DataFrame
    y: pd.Series


def load_registry(path: Path = DATASETS_YAML) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        registry = yaml.safe_load(f)
    return registry["datasets"]


def get_entry(key: str, registry: list[dict] | None = None) -> dict:
    registry = registry or load_registry()
    for entry in registry:
        if entry["key"] == key:
            return entry
    raise KeyError(f"No dataset '{key}' in {DATASETS_YAML}")


def compute_content_hash(X: pd.DataFrame, y: pd.Series) -> str:
    """Deterministic hash of the feature matrix + target, independent of
    column ordering or the incidental dtypes OpenML/pandas happen to pick."""
    h = hashlib.sha256()
    h.update(",".join(sorted(X.columns)).encode("utf-8"))
    ordered = X[sorted(X.columns)]
    csv_bytes = ordered.to_csv(index=False, float_format="%.10g", na_rep="<NA>").encode("utf-8")
    h.update(csv_bytes)
    h.update(y.rename("target").to_csv(index=False, float_format="%.10g", na_rep="<NA>").encode("utf-8"))
    return h.hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.pkl"


def load_dataset(key: str, registry: list[dict] | None = None, cache_dir: Path = CACHE_DIR,
                  verify_hash: bool = True) -> Dataset:
    """Load one dataset by its bench/datasets.yaml key, using the on-disk
    cache when present. Raises DataIntegrityError if the content hash of a
    freshly downloaded dataset doesn't match the pinned value."""
    entry = get_entry(key, registry)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(key)

    if cache_file.exists():
        with open(cache_file, "rb") as f:
            X, y = pickle.load(f)
    else:
        import openml
        task = openml.tasks.get_task(entry["task_id"], download_splits=False,
                                      download_data=True, download_qualities=False)
        X, y = task.get_X_and_y(dataset_format="dataframe")
        with open(cache_file, "wb") as f:
            pickle.dump((X, y), f)

    if verify_hash:
        actual_hash = compute_content_hash(X, y)
        if actual_hash != entry["content_hash"]:
            raise DataIntegrityError(
                f"Dataset '{key}' (OpenML task {entry['task_id']}) content hash mismatch: "
                f"expected {entry['content_hash']}, got {actual_hash}. OpenML data changed, or "
                f"the cache at {cache_file} is stale/corrupt — delete it and re-run to re-download."
            )

    return Dataset(
        key=key, task_id=entry["task_id"], dataset_id=entry["dataset_id"], name=entry["name"],
        task_type=entry["task_type"], target=entry["target"], source_suite=entry["source_suite"],
        content_hash=entry["content_hash"], X=X, y=y,
    )


def infer_task_type(y: pd.Series, declared: str) -> str:
    """Sanity-check helper: what load_dataset's caller SHOULD see given the
    declared task_type, used by tests/smoke checks rather than at load time."""
    if declared == "regression":
        return "regression"
    n_classes = y.nunique(dropna=True)
    return "binary_classification" if n_classes == 2 else "multiclass_classification"


if __name__ == "__main__":
    # Small manual smoke check: `python -m bench.data <key>`
    import sys
    ds = load_dataset(sys.argv[1] if len(sys.argv) > 1 else "credit_g")
    print(f"{ds.name}: X={ds.X.shape}, y={ds.y.shape}, task_type={ds.task_type}, hash={ds.content_hash[:12]}...")
