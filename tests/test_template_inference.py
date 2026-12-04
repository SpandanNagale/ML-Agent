"""Offline: fill the classification/regression templates with a small local CSV,
run them through ExecutorValidatorAgent, then predict on held-out raw rows
(NaNs and a category never seen in training) via inference_pipeline.joblib."""
import joblib
import numpy as np
import pandas as pd
import pytest

from agents.executor_validator import ExecutorValidatorAgent
from pipeline_templates import TEMPLATE_CLASSIFICATION, TEMPLATE_REGRESSION
from template_filler import fill_template


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "num1": rng.normal(0, 1, n),
        "num2": rng.normal(0, 1, n),
        "color": rng.choice(["red", "green", "blue"], n),
    })
    score = df["num1"] + np.where(df["color"] == "red", 2.0, 0.0)
    df["label"] = np.where(score > 1, "yes", "no")
    df["price"] = 3 * df["num1"] + np.where(df["color"] == "red", 5.0, 0.0)
    return df


@pytest.mark.parametrize("problem_type,template,model_class,target", [
    ("classification", TEMPLATE_CLASSIFICATION, "RandomForestClassifier", "label"),
    ("regression", TEMPLATE_REGRESSION, "RandomForestRegressor", "price"),
], ids=["classification", "regression"])
def test_template_saves_raw_row_inference_path(tmp_path, problem_type, template, model_class, target):
    other = "price" if target == "label" else "label"
    train = _frame(300, seed=0).drop(columns=[other])
    train.loc[::17, "num2"] = np.nan
    train.loc[::23, "color"] = np.nan
    train.to_csv(tmp_path / "dataset.csv", index=False)

    script = fill_template(template, {
        "data_url": "", "target_column": target, "model_class": model_class,
        "hyperparams": {"n_estimators": 50, "random_state": 0}, "problem_type": problem_type,
    })
    pipeline_path = tmp_path / "train_pipeline.py"
    pipeline_path.write_text(script, encoding="utf-8")

    result = ExecutorValidatorAgent().execute({"pipeline": str(pipeline_path)}, output_dir=str(tmp_path))
    assert result.success, result.output[-2000:]
    assert result.checks["template_validation_passed"]
    assert result.checks["model_file_loadable"] and result.checks["model_predict_works"]

    # Held-out raw rows, as a caller would read them from a fresh CSV.
    holdout = _frame(100, seed=1)
    truth = holdout[target]
    raw = holdout.drop(columns=["label", "price"])
    raw.to_csv(tmp_path / "holdout.csv", index=False)
    raw = pd.read_csv(tmp_path / "holdout.csv")

    bundle = joblib.load(tmp_path / "inference_pipeline.joblib")
    pred = bundle["pipeline"].predict(raw)
    if bundle["target_encoder"] is not None:
        pred = bundle["target_encoder"].inverse_transform(pred.astype(int))

    if problem_type == "classification":
        assert set(pred) <= {"yes", "no"}
        assert (pred == truth.to_numpy()).mean() >= 0.85
    else:
        assert np.abs(pred - truth.to_numpy()).mean() < 1.0

    # Unseen category and missing values in raw rows must still predict.
    odd = raw.head(3).copy()
    odd.loc[odd.index[0], "color"] = "purple"
    odd.loc[odd.index[1], "num1"] = np.nan
    odd.loc[odd.index[2], "color"] = np.nan
    assert len(bundle["pipeline"].predict(odd)) == 3
