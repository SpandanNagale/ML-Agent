"""
Competitor 3: AutoGluon TabularPredictor, preset "medium_quality", given the
same wall-clock budget as the agent (bench/run.py measures the agent's actual
runtime per dataset and passes it in as time_budget_s).

Optional heavy dependency — `pip install autogluon.tabular`. If it isn't
installed, that's not really any of the nine failure categories (it fails
before any data touches a model), so it's reported as "unknown" with a
traceback that says exactly what's missing, rather than forced into a
category that would misrepresent it.
"""
import numpy as np
import pandas as pd

from bench.competitors.base import BenchFailure, CompetitorResult

AG_PROBLEM_TYPE = {
    "binary_classification": "binary",
    "multiclass_classification": "multiclass",
    "regression": "regression",
}


def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult:
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as e:
        raise RuntimeError(
            "autogluon.tabular is not installed (pip install autogluon.tabular) — "
            "this is an environment gap, not a modeling failure, so it isn't mapped "
            "into the failure taxonomy's nine categories."
        ) from e

    target = "__target__"
    train_df = X_train.copy()
    train_df[target] = y_train.values

    try:
        predictor = TabularPredictor(
            label=target,
            problem_type=AG_PROBLEM_TYPE[task_type],
            eval_metric="roc_auc" if task_type == "binary_classification"
            else ("accuracy" if task_type == "multiclass_classification" else "root_mean_squared_error"),
            verbosity=0,
            path=None,  # AutoGluon defaults to a temp-ish AutogluonModels/ dir under cwd; bench/worker.py chdir's per-run
        ).fit(train_df, presets="medium_quality", time_limit=time_budget_s, random_state=seed)
    except Exception as e:
        raise BenchFailure("model_fit", f"AutoGluon fit failed: {e}") from e

    try:
        if task_type == "regression":
            y_pred = predictor.predict(X_test).to_numpy()
            return CompetitorResult(y_pred=y_pred, extra={"leaderboard_best": predictor.model_best})

        y_pred = predictor.predict(X_test).to_numpy()
        y_proba = None
        if task_type == "binary_classification":
            proba_df = predictor.predict_proba(X_test)
            classes = sorted(y_train.unique())
            y_proba = proba_df[classes[1]].to_numpy()
        return CompetitorResult(y_pred=y_pred, y_proba=y_proba, extra={"leaderboard_best": predictor.model_best})
    except Exception as e:
        raise BenchFailure("model_fit", f"AutoGluon predict failed: {e}") from e
