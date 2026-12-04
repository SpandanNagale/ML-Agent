"""Text columns must not crash the model-based leakage checks (pandas 3 'str' dtype)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from auditor.checks import _detect_datetime_columns, single_feature_sweep


def test_sweep_runs_with_text_columns_and_flags_a_leak():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.random(n) < 0.3
    df = pd.DataFrame({
        "department": pd.array(rng.choice(["Sales", "Support", "Ops"], n), dtype="str"),
        "noise": rng.random(n),
        "leak": y.copy(),  # filled in after the outcome, like an exit interview
    })
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.25, random_state=42, stratify=y)
    f = single_feature_sweep(Xtr, Xte, ytr, yte, {"problem_type": "classification", "config": {}})
    assert f.severity == "critical"
    assert [x["feature"] for x in f.evidence["flagged_features"]] == ["leak"]


def test_text_date_columns_are_detected():
    df = pd.DataFrame({"when": pd.array(["2024-01-02", "2024-02-03", "2024-03-04"], dtype="str")})
    assert _detect_datetime_columns(df) == ["when"]



def test_single_feature_matching_a_weak_model_is_not_leakage():
    # plan predicts y 70% of the time and is the only signal, so the full model scores the
    # same as plan alone: within tolerance, but far from the near-perfect score of a leak.
    import pandas as pd

    plan = [0, 1] * 20
    y = pd.Series([p if i % 10 >= 3 else 1 - p for i, p in enumerate(plan)])
    X = pd.DataFrame({"plan": plan, "const": [1] * 40})
    meta = {"problem_type": "classification", "config": {}}
    f = single_feature_sweep(X[:30], X[30:], y[:30], y[30:], meta)
    assert f.evidence["baseline_score"] < 0.9
    assert f.severity == "clean"
    meta["config"] = {"single_feature_sweep": {"min_score": 0}}
    assert single_feature_sweep(X[:30], X[30:], y[:30], y[30:], meta).severity == "critical"
