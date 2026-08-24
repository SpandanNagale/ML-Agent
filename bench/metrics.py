"""
Primary metric selection and bootstrap confidence intervals.

Metric per task type (fixed, not tuned per dataset — comparing competitors
on a metric a human hand-picked per dataset would bias the comparison):
  binary_classification     -> ROC-AUC (needs predicted probabilities)
  multiclass_classification -> accuracy
  regression                 -> RMSE (lower is better)

DIRECTION records whether higher or lower is better, since win/loss and
cost-per-point calculations in bench/report.py need to know which side of
the CI counts as "better."
"""
import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

DIRECTION = {
    "roc_auc": "higher",
    "accuracy": "higher",
    "rmse": "lower",
}


def metric_name_for(task_type: str) -> str:
    return {
        "binary_classification": "roc_auc",
        "multiclass_classification": "accuracy",
        "regression": "rmse",
    }[task_type]


def compute_metric(task_type: str, y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray | None = None) -> float:
    name = metric_name_for(task_type)
    if name == "roc_auc":
        if y_proba is None:
            raise ValueError("roc_auc requires y_proba (P(class=1))")
        return float(roc_auc_score(y_true, y_proba))
    if name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if name == "rmse":
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    raise ValueError(name)


def bootstrap_ci(task_type: str, y_true: np.ndarray, y_pred: np.ndarray,
                  y_proba: np.ndarray | None = None, n_boot: int = 1000,
                  seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Returns (point_estimate, ci_low, ci_high) via a 1000-sample (default)
    row-resampled bootstrap over the held-out predictions."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    point = compute_metric(task_type, y_true, y_pred, y_proba)

    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_proba[idx] if y_proba is not None else None
        try:
            values[i] = compute_metric(task_type, yt, yp, ypr)
        except ValueError:
            # e.g. a bootstrap resample with only one class present for roc_auc
            values[i] = np.nan

    values = values[~np.isnan(values)]
    if len(values) == 0:
        return point, point, point
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)
