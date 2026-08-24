"""
Tests for the five deterministic leakage checks in auditor/checks.py.

Each test builds a synthetic dataset engineered to trip exactly one check,
calls that check directly (no LLM, no orchestrator), and asserts on the
resulting Finding.severity. Where a leaked column is, by construction, both
an almost-perfect single-feature predictor AND almost-perfectly correlated
with the target, single_feature_sweep and target_correlation_scan can both
legitimately fire — that overlap is expected (they're two statistical views
of the same leak), so those tests assert only on the check under test.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from auditor.checks import (
    adversarial_validation,
    near_duplicate_rows,
    single_feature_sweep,
    target_correlation_scan,
    temporal_split_check,
)
from auditor.config import load_config

RNG_SEED = 42


def _meta(problem_type="classification", **config_overrides):
    config = load_config(None)
    for section, values in config_overrides.items():
        config.setdefault(section, {}).update(values)
    return {"problem_type": problem_type, "primary_metric": "accuracy", "config": config, "is_temporal_split": False}


# ---------------------------------------------------------------------------
# 1. single_feature_sweep — a column that IS the target plus tiny noise
# ---------------------------------------------------------------------------

def test_single_feature_sweep_flags_target_copy_as_critical():
    rng = np.random.RandomState(RNG_SEED)
    n = 300
    y = pd.Series(rng.randint(0, 2, size=n), name="y")

    df = pd.DataFrame({
        "leak": y.values + rng.normal(0, 0.001, size=n),   # near-exact copy of the target
        "noise_a": rng.normal(0, 1, size=n),
        "noise_b": rng.normal(0, 1, size=n),
        "noise_c": rng.normal(0, 1, size=n),
    })

    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=RNG_SEED, stratify=y)

    finding = single_feature_sweep(X_train, X_test, y_train, y_test, _meta())

    assert finding.severity == "critical"
    flagged_names = {f["feature"] for f in finding.evidence["flagged_features"]}
    assert "leak" in flagged_names


# ---------------------------------------------------------------------------
# 2. adversarial_validation — test set drawn from a shifted distribution
# ---------------------------------------------------------------------------

def test_adversarial_validation_flags_distribution_shift_as_critical():
    rng = np.random.RandomState(RNG_SEED)
    cols = ["f1", "f2", "f3", "f4", "f5"]

    X_train = pd.DataFrame(rng.normal(0, 1, size=(150, 5)), columns=cols)
    X_test = pd.DataFrame(rng.normal(6, 1, size=(50, 5)), columns=cols)  # large mean shift
    y_train = pd.Series(rng.randint(0, 2, size=150))
    y_test = pd.Series(rng.randint(0, 2, size=50))

    finding = adversarial_validation(X_train, X_test, y_train, y_test, _meta())

    assert finding.severity == "critical"
    assert finding.evidence["roc_auc"] > 0.75
    assert "top_features_by_gain" in finding.evidence


# ---------------------------------------------------------------------------
# 3. near_duplicate_rows — rows deliberately copied across the split
# ---------------------------------------------------------------------------

def test_near_duplicate_rows_flags_cross_split_copies_as_critical():
    rng = np.random.RandomState(RNG_SEED)
    X_train = pd.DataFrame({
        "num": rng.uniform(0, 100, size=100),
        "cat": rng.choice(["a", "b", "c", "d"], size=100),
    })
    X_test = pd.DataFrame({
        "num": rng.uniform(0, 100, size=30),
        "cat": rng.choice(["a", "b", "c", "d"], size=30),
    })
    # Plant exact duplicates of five train rows into the test set.
    X_test.iloc[0:5] = X_train.iloc[0:5].values

    y_train = pd.Series(rng.randint(0, 2, size=100))
    y_test = pd.Series(rng.randint(0, 2, size=30))

    finding = near_duplicate_rows(X_train, X_test, y_train, y_test, _meta())

    assert finding.severity == "critical"
    assert finding.evidence["exact_cross_split_matches"] >= 5
    assert finding.evidence["total_test_rows_affected"] >= 5


# ---------------------------------------------------------------------------
# 4. temporal_split_check — drifting time series, split randomly
# ---------------------------------------------------------------------------

def test_temporal_split_check_flags_random_split_optimism_gap_as_critical():
    rng = np.random.RandomState(RNG_SEED)
    n = 200
    timestamps = pd.date_range("2023-01-01", periods=n, freq="D")
    trend = np.linspace(0, 20, n)  # smooth, monotonically increasing signal
    x1 = trend + rng.normal(0, 0.2, size=n)
    y = trend * 2 + rng.normal(0, 0.2, size=n)  # boosted trees can't extrapolate this past training range

    df = pd.DataFrame({"timestamp": timestamps, "x1": x1})
    y = pd.Series(y)

    # A RANDOM split scatters test points throughout the time range, so the
    # model only ever has to interpolate — this is the leak under test.
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=RNG_SEED, shuffle=True)

    finding = temporal_split_check(X_train, X_test, y_train, y_test, _meta(problem_type="regression"))

    assert finding.severity == "critical"
    assert finding.evidence["time_column_used"] == "timestamp"
    assert finding.evidence["optimism_gap"] > 0.05
    assert finding.evidence["random_split_score"] > finding.evidence["time_split_score"]


# ---------------------------------------------------------------------------
# 5. Clean, well-behaved dataset — all five checks return "clean"
# ---------------------------------------------------------------------------

def test_clean_dataset_all_checks_report_clean():
    rng = np.random.RandomState(RNG_SEED)
    n = 500
    f1 = rng.uniform(-1, 1, size=n)
    f2 = rng.uniform(-1, 1, size=n)
    f3 = rng.normal(0, 1, size=n)
    f4 = rng.normal(0, 1, size=n)
    f5 = rng.normal(0, 1, size=n)
    # XOR of signs: needs both features jointly, so no single feature (and no
    # simple correlation) gives it away — but a real model can still learn it.
    y = ((f1 > 0) != (f2 > 0)).astype(int)

    df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "f4": f4, "f5": f5})
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=RNG_SEED, stratify=y)
    meta = _meta()

    results = {
        "adversarial_validation": adversarial_validation(X_train, X_test, y_train, y_test, meta),
        "single_feature_sweep": single_feature_sweep(X_train, X_test, y_train, y_test, meta),
        "near_duplicate_rows": near_duplicate_rows(X_train, X_test, y_train, y_test, meta),
        "temporal_split_check": temporal_split_check(X_train, X_test, y_train, y_test, meta),
        "target_correlation_scan": target_correlation_scan(X_train, X_test, y_train, y_test, meta),
    }

    for name, finding in results.items():
        assert finding.severity == "clean", f"{name} unexpectedly reported '{finding.severity}': {finding.evidence}"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
