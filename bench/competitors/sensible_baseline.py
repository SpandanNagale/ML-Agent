"""
Competitor 2: the bar that actually matters. Median/mode impute, one-hot for
low-cardinality categoricals, smoothed target-encoding for high-cardinality
ones, LightGBM with fixed default hyperparameters — no tuning, no search. If
the agent can't beat a few lines of boilerplate feature engineering plus an
out-of-the-box gradient booster, its complexity isn't earning its keep.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from bench.competitors.base import BenchFailure, CompetitorResult

HIGH_CARDINALITY_THRESHOLD = 15
TARGET_ENCODING_SMOOTHING = 10.0

# Fixed, not tuned. Same for every dataset and every seed.
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=-1, verbosity=-1)


def _impute(X_train: pd.DataFrame, X_test: pd.DataFrame, numeric_cols, categorical_cols):
    X_train, X_test = X_train.copy(), X_test.copy()
    for c in numeric_cols:
        median = X_train[c].median()
        X_train[c] = X_train[c].fillna(median)
        X_test[c] = X_test[c].fillna(median)
    for c in categorical_cols:
        mode_vals = X_train[c].mode()
        fill = mode_vals.iloc[0] if len(mode_vals) else "missing"
        X_train[c] = X_train[c].fillna(fill)
        X_test[c] = X_test[c].fillna(fill)
    return X_train, X_test


def _target_encode(X_train, X_test, col, y_numeric):
    global_mean = float(np.mean(y_numeric))
    df = pd.DataFrame({col: X_train[col].values, "_y": y_numeric})
    stats = df.groupby(col)["_y"].agg(["mean", "count"])
    smoothed = (stats["count"] * stats["mean"] + TARGET_ENCODING_SMOOTHING * global_mean) / (
        stats["count"] + TARGET_ENCODING_SMOOTHING
    )
    mapping = smoothed.to_dict()
    train_enc = X_train[col].map(mapping).fillna(global_mean)
    test_enc = X_test[col].map(mapping).fillna(global_mean)
    return train_enc, test_enc


def _encode_features(X_train: pd.DataFrame, X_test: pd.DataFrame, y_numeric: np.ndarray):
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    X_train, X_test = _impute(X_train, X_test, numeric_cols, categorical_cols)

    low_card = [c for c in categorical_cols if X_train[c].nunique() <= HIGH_CARDINALITY_THRESHOLD]
    high_card = [c for c in categorical_cols if c not in low_card]

    for c in high_card:
        X_train[c], X_test[c] = _target_encode(X_train, X_test, c, y_numeric)

    if low_card:
        train_dummies = pd.get_dummies(X_train[low_card].astype(str), columns=low_card, dummy_na=False)
        test_dummies = pd.get_dummies(X_test[low_card].astype(str), columns=low_card, dummy_na=False)
        test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0)
        X_train = pd.concat([X_train.drop(columns=low_card), train_dummies], axis=1)
        X_test = pd.concat([X_test.drop(columns=low_card), test_dummies], axis=1)

    return X_train, X_test


def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult:
    try:
        if task_type == "regression":
            y_numeric = y_train.to_numpy(dtype=float)
        else:
            classes = sorted(y_train.unique())
            class_to_ord = {c: i for i, c in enumerate(classes)}
            y_numeric = y_train.map(class_to_ord).to_numpy()

        Xtr, Xte = _encode_features(X_train, X_test, y_numeric)
    except Exception as e:
        raise BenchFailure("feature_engineering", f"sensible_baseline feature encoding failed: {e}") from e

    try:
        if task_type == "regression":
            model = lgb.LGBMRegressor(random_state=seed, **LGBM_PARAMS)
            model.fit(Xtr, y_numeric)
            y_pred = model.predict(Xte)
            return CompetitorResult(y_pred=y_pred)

        model = lgb.LGBMClassifier(random_state=seed, **LGBM_PARAMS)
        model.fit(Xtr, y_numeric)
        y_pred_ord = model.predict(Xte)
        y_pred = np.array([classes[i] for i in y_pred_ord], dtype=object)

        y_proba = None
        if task_type == "binary_classification":
            proba = model.predict_proba(Xte)
            positive_ord = class_to_ord[classes[1]]
            y_proba = proba[:, list(model.classes_).index(positive_ord)]

        return CompetitorResult(y_pred=y_pred, y_proba=y_proba)
    except BenchFailure:
        raise
    except Exception as e:
        raise BenchFailure("model_fit", f"sensible_baseline LightGBM fit/predict failed: {e}") from e
