"""Competitor 1: majority class / median. The non-negotiable floor — any
competitor that can't beat this on a held-out set is worse than doing
nothing."""
import numpy as np

from bench.competitors.base import CompetitorResult


def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult:
    n = len(X_test)

    if task_type == "regression":
        pred_value = float(y_train.median())
        return CompetitorResult(y_pred=np.full(n, pred_value))

    majority = y_train.mode().iloc[0]
    y_pred = np.full(n, majority, dtype=object)

    y_proba = None
    if task_type == "binary_classification":
        classes = sorted(y_train.unique())
        positive_rate = float((y_train == classes[1]).mean())
        y_proba = np.full(n, positive_rate)

    return CompetitorResult(y_pred=y_pred, y_proba=y_proba)
