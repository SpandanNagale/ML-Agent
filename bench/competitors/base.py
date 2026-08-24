"""
Shared contract every competitor implements.

def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult

X_train/X_test are raw pandas DataFrames straight off bench.data.load_dataset
(mixed dtypes, nulls, categoricals as object columns) — each competitor is
responsible for its own preprocessing, since that's part of what's being
compared. y_train is a pandas Series. task_type is one of
bench.data.TASK_TYPES. The competitor must NOT look at y_test — bench/worker.py
never passes it in.

Returned y_pred: predicted labels (classification) or values (regression),
aligned to X_test's row order. y_proba, when task_type is
binary_classification, is P(class == the second class in sorted(y.unique()))
— bench/worker.py encodes y_true the same way before scoring, so this
convention just needs to be consistent, not tied to any particular label
value.
"""
from dataclasses import dataclass, field

import numpy as np

from bench.taxonomy import BenchFailure  # re-exported for convenience

__all__ = ["CompetitorResult", "BenchFailure"]


@dataclass
class CompetitorResult:
    y_pred: np.ndarray
    y_proba: np.ndarray | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd_cost: float = 0.0
    extra: dict = field(default_factory=dict)
