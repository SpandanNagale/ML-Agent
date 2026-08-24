"""
Competitor 4: FLAML AutoML, given the same wall-clock budget as the agent
(bench/run.py measures the agent's actual runtime per dataset and passes it
in as time_budget_s).

Optional dependency — `pip install flaml[automl]`. Missing-package handling
mirrors autogluon_competitor.py: reported as "unknown", not forced into one
of the nine real failure categories.
"""
import numpy as np

from bench.competitors.base import BenchFailure, CompetitorResult

FLAML_TASK = {
    "binary_classification": "classification",
    "multiclass_classification": "classification",
    "regression": "regression",
}


def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult:
    try:
        from flaml import AutoML
    except ImportError as e:
        raise RuntimeError(
            "flaml is not installed (pip install flaml[automl]) — an environment gap, "
            "not a modeling failure, so it isn't mapped into the failure taxonomy's nine categories."
        ) from e

    automl = AutoML()
    metric = "roc_auc" if task_type == "binary_classification" else (
        "accuracy" if task_type == "multiclass_classification" else "rmse"
    )

    try:
        automl.fit(
            X_train=X_train, y_train=y_train,
            task=FLAML_TASK[task_type], metric=metric,
            time_budget=time_budget_s, seed=seed, verbose=0,
        )
    except Exception as e:
        raise BenchFailure("model_fit", f"FLAML fit failed: {e}") from e

    try:
        y_pred = np.asarray(automl.predict(X_test))
        y_proba = None
        if task_type == "binary_classification":
            proba = automl.predict_proba(X_test)
            classes = list(automl.classes_)
            positive_label = sorted(y_train.unique())[1]
            y_proba = proba[:, classes.index(positive_label)]
        return CompetitorResult(y_pred=y_pred, y_proba=y_proba, extra={"best_estimator": automl.best_estimator})
    except Exception as e:
        raise BenchFailure("model_fit", f"FLAML predict failed: {e}") from e
