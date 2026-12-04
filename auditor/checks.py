"""
Deterministic leakage-detection checks for LeakageAuditorAgent.

Each check is a pure function: (X_train, X_test, y_train, y_test, meta) -> Finding.
No LLM calls, no network calls — statistics only, fully reproducible given the
same inputs and config.

`meta` is a dict with:
  problem_type: "classification" | "regression"
  primary_metric: str (informational, carried into the report)
  config: dict loaded from auditor.yaml (see auditor/config.py)
  is_temporal_split: bool — whether X_train/X_test were already split chronologically
"""
import hashlib
import random
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, normalized_mutual_info_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from auditor.finding import Finding

_MERSENNE_PRIME = (1 << 61) - 1


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _common_columns(X_train: pd.DataFrame, X_test: pd.DataFrame) -> list:
    return [c for c in X_train.columns if c in X_test.columns]


def _is_text(s: pd.Series) -> bool:
    """Text column under any pandas version. pandas 3 stores strings as the 'str' dtype,
    not object, so `dtype == object` alone misses them (and crashed the model-based checks)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _lgb_ready(df: pd.DataFrame) -> pd.DataFrame:
    """LightGBM handles pandas 'category' dtype natively; cast objects to it."""
    df = df.copy()
    for c in df.columns:
        if _is_text(df[c]):
            df[c] = df[c].astype("category")
    return df


def _to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Encode for sklearn trees, which need numeric input (no native categoricals)."""
    df = df.copy()
    for c in df.columns:
        if _is_text(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = pd.Categorical(df[c]).codes
    df = df.apply(lambda s: s.fillna(s.median()) if pd.api.types.is_numeric_dtype(s) else s)
    return df.astype(float)


def _score(problem_type: str, y_true, y_pred) -> float:
    if problem_type == "classification":
        return float(accuracy_score(y_true, y_pred))
    return float(r2_score(y_true, y_pred))


def _fit_score(model_cls_clf, model_cls_reg, X_train, X_test, y_train, y_test, problem_type, **kw) -> float:
    model = model_cls_clf(**kw) if problem_type == "classification" else model_cls_reg(**kw)
    model.fit(_to_numeric(X_train), y_train)
    preds = model.predict(_to_numeric(X_test))
    return _score(problem_type, y_test, preds)


def _fit_score_baseline(X_train, X_test, y_train, y_test, problem_type) -> float:
    return _fit_score(GradientBoostingClassifier, GradientBoostingRegressor,
                       X_train, X_test, y_train, y_test, problem_type,
                       n_estimators=100, max_depth=3, random_state=42)


def _fit_score_single_feature(X_train, X_test, y_train, y_test, problem_type) -> float:
    return _fit_score(DecisionTreeClassifier, DecisionTreeRegressor,
                       X_train, X_test, y_train, y_test, problem_type,
                       max_depth=3, random_state=42)


# ---------------------------------------------------------------------------
# 1. Adversarial validation
# ---------------------------------------------------------------------------

def adversarial_validation(X_train, X_test, y_train, y_test, meta) -> Finding:
    cfg = meta.get("config", {}).get("adversarial_validation", {})
    warn_auc = cfg.get("warn_auc", 0.60)
    critical_auc = cfg.get("critical_auc", 0.75)
    n_folds = cfg.get("cv_folds", 5)

    import lightgbm as lgb

    cols = _common_columns(X_train, X_test)
    combined = pd.concat([_lgb_ready(X_train[cols]), _lgb_ready(X_test[cols])], axis=0, ignore_index=True)
    labels = np.concatenate([np.zeros(len(X_train)), np.ones(len(X_test))])

    n_folds = max(2, min(n_folds, int(labels.sum()), int((1 - labels).sum())))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    aucs = []
    gains = np.zeros(combined.shape[1])
    for train_idx, val_idx in cv.split(combined, labels):
        model = lgb.LGBMClassifier(n_estimators=100, max_depth=5, verbosity=-1, random_state=42)
        model.fit(combined.iloc[train_idx], labels[train_idx])
        proba = model.predict_proba(combined.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(labels[val_idx], proba))
        gains += model.booster_.feature_importance(importance_type="gain")

    mean_auc = float(np.mean(aucs))

    if mean_auc <= warn_auc:
        severity = "clean"
    elif mean_auc <= critical_auc:
        severity = "warn"
    else:
        severity = "critical"

    evidence = {"roc_auc": round(mean_auc, 4), "cv_folds": n_folds}
    if severity in ("warn", "critical"):
        ranking = sorted(zip(combined.columns, gains), key=lambda kv: -kv[1])[:10]
        evidence["top_features_by_gain"] = [{"feature": str(f), "gain": round(float(g), 2)} for f, g in ranking]

    if severity == "clean":
        explanation = f"Adversarial validation AUC={mean_auc:.3f} — train and test rows are statistically indistinguishable; no distribution shift detected."
    elif severity == "warn":
        explanation = f"Adversarial validation AUC={mean_auc:.3f} — a classifier can partially tell train and test rows apart, suggesting a mild distribution shift worth reviewing."
    else:
        explanation = (
            f"Adversarial validation AUC={mean_auc:.3f} — a classifier can reliably tell train rows from "
            "test rows, meaning the split is not exchangeable. This usually points to leakage: a feature "
            "that encodes row order, collection batch, or an identifier rather than a genuine predictor. "
            "The columns in `top_features_by_gain` are the ones driving that separation."
        )

    return Finding(severity=severity, check_name="adversarial_validation", evidence=evidence, explanation=explanation)


# ---------------------------------------------------------------------------
# 2. Single-feature sweep
# ---------------------------------------------------------------------------

def single_feature_sweep(X_train, X_test, y_train, y_test, meta) -> Finding:
    cfg = meta.get("config", {}).get("single_feature_sweep", {})
    tolerance = cfg.get("tolerance", 0.02)
    # Matching a weak full model (0.6 accuracy on a tiny file) is not leakage: a leak makes
    # the single feature near-perfect, so it must also clear an absolute bar.
    min_score = cfg.get("min_score", 0.9)
    max_columns = cfg.get("max_columns", 200)
    problem_type = meta.get("problem_type", "classification")

    cols = _common_columns(X_train, X_test)
    Xtr, Xte = X_train[cols], X_test[cols]

    note = None
    if len(cols) > max_columns:
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        mi_func = mutual_info_classif if problem_type == "classification" else mutual_info_regression
        mi = mi_func(_to_numeric(Xtr), y_train, random_state=42)
        cols = [c for c, _ in sorted(zip(cols, mi), key=lambda kv: -kv[1])][:max_columns]
        Xtr, Xte = X_train[cols], X_test[cols]
        note = f"Dataset has {len(_common_columns(X_train, X_test))} columns (> {max_columns}); subsampled to top {max_columns} by mutual information."

    baseline_score = _fit_score_baseline(Xtr, Xte, y_train, y_test, problem_type)

    flagged = []
    for c in cols:
        score = _fit_score_single_feature(Xtr[[c]], Xte[[c]], y_train, y_test, problem_type)
        if score >= min_score and abs(score - baseline_score) <= tolerance:
            flagged.append({"feature": c, "score": round(score, 4)})

    severity = "critical" if flagged else "clean"
    evidence = {
        "baseline_score": round(baseline_score, 4),
        "tolerance": tolerance,
        "columns_checked": len(cols),
        "flagged_features": flagged,
    }
    if note:
        evidence["note"] = note

    if severity == "clean":
        explanation = f"No single feature alone reaches within {tolerance} of the full-model baseline score ({baseline_score:.3f}) — no obvious single-column target leakage."
    else:
        names = ", ".join(f["feature"] for f in flagged)
        explanation = (
            f"{len(flagged)} feature(s) alone predict the target almost as well as the full model "
            f"(baseline={baseline_score:.3f}): {names}. A single feature should not be this predictive "
            "on its own — it is likely the target itself, a near-copy of it, or a value computed after "
            "the outcome is known."
        )

    return Finding(severity=severity, check_name="single_feature_sweep", evidence=evidence, explanation=explanation)


# ---------------------------------------------------------------------------
# 3. Near-duplicate rows
# ---------------------------------------------------------------------------

def _row_tokens(row: pd.Series) -> frozenset:
    tokens = set()
    for col, val in row.items():
        if pd.isna(val):
            tokens.add(f"{col}=<NA>")
        elif isinstance(val, (bool, np.bool_)):
            tokens.add(f"{col}={val}")
        elif isinstance(val, (int, np.integer)):
            tokens.add(f"{col}={int(val)}")
        elif isinstance(val, (float, np.floating)):
            tokens.add(f"{col}={round(float(val), 6)}")
        else:
            tokens.add(f"{col}={str(val).strip().lower()}")
    return frozenset(tokens)


def _row_hash(tokens: frozenset) -> str:
    canonical = "|".join(sorted(tokens))
    return hashlib.md5(canonical.encode("utf-8")).hexdigest()


def _minhash_signature(tokens: frozenset, num_hashes: int, seed: int = 42) -> tuple:
    # Pure-Python ints on purpose: the (a * token_hash) product below can reach
    # ~2**122, which overflows even 64-bit numpy integers.
    rnd = random.Random(seed)
    coeffs = [(rnd.randrange(1, _MERSENNE_PRIME - 1), rnd.randrange(0, _MERSENNE_PRIME - 1))
              for _ in range(num_hashes)]
    if not tokens:
        return tuple([0] * num_hashes)
    token_hashes = [int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16) % _MERSENNE_PRIME for t in tokens]
    return tuple(min((a * th + b) % _MERSENNE_PRIME for th in token_hashes) for a, b in coeffs)


def _minhash_near_duplicates(train_rows: list, test_rows: list, candidate_indices: list,
                              jaccard_threshold: float, num_hashes: int, bands: int = 16) -> list:
    """LSH banding to find candidate pairs, then exact Jaccard to confirm."""
    bands = min(bands, num_hashes)
    rows_per_band = max(1, num_hashes // bands)

    buckets: dict = {}
    train_sigs = [_minhash_signature(r, num_hashes) for r in train_rows]
    for i, sig in enumerate(train_sigs):
        for b in range(bands):
            key = (b, sig[b * rows_per_band:(b + 1) * rows_per_band])
            buckets.setdefault(key, []).append(i)

    matches = []
    for j in candidate_indices:
        sig = _minhash_signature(test_rows[j], num_hashes)
        candidates = set()
        for b in range(bands):
            key = (b, sig[b * rows_per_band:(b + 1) * rows_per_band])
            candidates.update(buckets.get(key, []))
        for i in candidates:
            union = len(train_rows[i] | test_rows[j])
            jac = len(train_rows[i] & test_rows[j]) / union if union else 0.0
            if jac >= jaccard_threshold:
                matches.append(j)
                break
    return matches


def near_duplicate_rows(X_train, X_test, y_train, y_test, meta) -> Finding:
    cfg = meta.get("config", {}).get("near_duplicate_rows", {})
    jaccard_threshold = cfg.get("jaccard_threshold", 0.95)
    num_hashes = cfg.get("minhash_permutations", 64)

    cols = _common_columns(X_train, X_test)
    train_tokens = [_row_tokens(row) for _, row in X_train[cols].iterrows()]
    test_tokens = [_row_tokens(row) for _, row in X_test[cols].iterrows()]

    train_hashes = {_row_hash(t) for t in train_tokens}
    exact_matches = [j for j, t in enumerate(test_tokens) if _row_hash(t) in train_hashes]

    remaining = [j for j in range(len(test_tokens)) if j not in exact_matches]
    near_matches = _minhash_near_duplicates(train_tokens, test_tokens, remaining, jaccard_threshold, num_hashes)

    affected = set(exact_matches) | set(near_matches)
    fraction = len(affected) / len(test_tokens) if test_tokens else 0.0

    severity = "critical" if affected else "clean"
    evidence = {
        "exact_cross_split_matches": len(exact_matches),
        "near_duplicate_matches": len(near_matches),
        "total_test_rows_affected": len(affected),
        "fraction_of_test_affected": round(fraction, 4),
    }

    if severity == "clean":
        explanation = "No train rows reappear — exactly or near-identically — in the test set."
    else:
        explanation = (
            f"{len(affected)} test row(s) ({fraction:.1%}) are exact or near-duplicates (Jaccard >= "
            f"{jaccard_threshold}) of training rows. The model can memorize these rows, which inflates "
            "test performance beyond what it would achieve on genuinely unseen data."
        )

    return Finding(severity=severity, check_name="near_duplicate_rows", evidence=evidence, explanation=explanation)


# ---------------------------------------------------------------------------
# 4. Temporal split check
# ---------------------------------------------------------------------------

def _detect_datetime_columns(df: pd.DataFrame) -> list:
    found = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(c)
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        if _is_text(s):
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.95:
                found.append(c)
            continue
        if pd.api.types.is_integer_dtype(s):
            vals = non_null.astype(np.int64)
            is_epoch_s = vals.between(946684800, 2051222400).mean() >= 0.95        # ~2000-2035
            is_epoch_ms = vals.between(946684800000, 2051222400000).mean() >= 0.95
            month_day = vals % 10000
            is_yyyymmdd = (
                vals.between(19000101, 21001231).mean() >= 0.95
                and (month_day <= 1231).mean() >= 0.9
            )
            if is_epoch_s or is_epoch_ms or is_yyyymmdd:
                found.append(c)
    return found


def _parse_datetime_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_integer_dtype(series):
        sample = series.dropna().astype(np.int64)
        if not sample.empty and sample.between(19000101, 21001231).mean() >= 0.95:
            return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
        if not sample.empty and sample.between(946684800000, 2051222400000).mean() >= 0.95:
            return pd.to_datetime(series, unit="ms", errors="coerce")
        return pd.to_datetime(series, unit="s", errors="coerce")
    return pd.to_datetime(series, errors="coerce", format="mixed")


def temporal_split_check(X_train, X_test, y_train, y_test, meta) -> Finding:
    cfg = meta.get("config", {}).get("temporal_split_check", {})
    critical_gap = cfg.get("critical_gap", 0.05)
    problem_type = meta.get("problem_type", "classification")
    is_temporal_split = meta.get("is_temporal_split", False)

    cols = _common_columns(X_train, X_test)
    combined_X = pd.concat([X_train[cols], X_test[cols]], axis=0, ignore_index=True)
    datetime_cols = _detect_datetime_columns(combined_X)

    if not datetime_cols:
        return Finding(
            severity="clean", check_name="temporal_split_check",
            evidence={"datetime_columns_found": []},
            explanation="No datetime-like columns were detected; a chronological re-split is not applicable.",
        )

    if is_temporal_split:
        return Finding(
            severity="clean", check_name="temporal_split_check",
            evidence={"datetime_columns_found": datetime_cols, "split_is_already_temporal": True},
            explanation="Datetime-like columns were found, but the split is already chronological, so there is no random-vs-time optimism gap to measure.",
        )

    time_col = datetime_cols[0]
    combined_y = pd.concat([pd.Series(y_train).reset_index(drop=True), pd.Series(y_test).reset_index(drop=True)],
                            axis=0, ignore_index=True)
    feature_cols = [c for c in cols if c != time_col]

    random_score = _fit_score_baseline(X_train[feature_cols], X_test[feature_cols], y_train, y_test, problem_type)

    parsed_time = _parse_datetime_column(combined_X[time_col])
    order = parsed_time.sort_values(kind="stable").index
    split_at = len(X_train)
    time_train_idx, time_test_idx = order[:split_at], order[split_at:]

    Xt_train = combined_X.loc[time_train_idx, feature_cols]
    Xt_test = combined_X.loc[time_test_idx, feature_cols]
    yt_train = combined_y.loc[time_train_idx]
    yt_test = combined_y.loc[time_test_idx]

    if problem_type == "classification" and (yt_train.nunique() < 2 or yt_test.nunique() < 2):
        return Finding(
            severity="warn", check_name="temporal_split_check",
            evidence={"datetime_columns_found": datetime_cols, "time_column_used": time_col},
            explanation="Datetime-like column(s) were found, but a chronological re-split leaves only one class on one side, so the optimism gap could not be computed.",
        )

    time_score = _fit_score_baseline(Xt_train, Xt_test, yt_train, yt_test, problem_type)
    optimism_gap = random_score - time_score
    severity = "critical" if optimism_gap > critical_gap else "clean"

    evidence = {
        "datetime_columns_found": datetime_cols,
        "time_column_used": time_col,
        "random_split_score": round(random_score, 4),
        "time_split_score": round(time_score, 4),
        "optimism_gap": round(optimism_gap, 4),
    }

    if severity == "clean":
        explanation = (
            f"Re-splitting chronologically by `{time_col}` gives a score of {time_score:.3f} versus "
            f"{random_score:.3f} for the random split — a gap of {optimism_gap:.3f}, within tolerance. "
            "The random split isn't leaking future information into training."
        )
    else:
        explanation = (
            f"Re-splitting chronologically by `{time_col}` drops the score from {random_score:.3f} "
            f"(random split) to {time_score:.3f} (time-ordered split) — an optimism gap of "
            f"{optimism_gap:.3f}. The random split lets the model see rows that happen after the test "
            "period during training, inflating reported performance; a real deployment only ever sees "
            "the past."
        )

    return Finding(severity=severity, check_name="temporal_split_check", evidence=evidence, explanation=explanation)


# ---------------------------------------------------------------------------
# 5. Target correlation scan
# ---------------------------------------------------------------------------

DEFAULT_SUSPICIOUS_REGEX = r"target|label|outcome|score|result|is_|_flag|y_true|prediction"


def target_correlation_scan(X_train, X_test, y_train, y_test, meta) -> Finding:
    cfg = meta.get("config", {}).get("target_correlation_scan", {})
    critical_threshold = cfg.get("critical_threshold", 0.95)
    suspicious_regex = cfg.get("suspicious_name_regex", DEFAULT_SUSPICIOUS_REGEX)
    problem_type = meta.get("problem_type", "classification")

    cols = _common_columns(X_train, X_test)
    combined_X = pd.concat([X_train[cols], X_test[cols]], axis=0, ignore_index=True)
    combined_y = pd.concat([pd.Series(y_train).reset_index(drop=True), pd.Series(y_test).reset_index(drop=True)],
                            axis=0, ignore_index=True)
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(combined_X[c])]

    correlated = []
    if problem_type == "classification":
        y_codes = pd.Categorical(combined_y).codes
        for c in numeric_cols:
            col = combined_X[c].fillna(combined_X[c].median())
            try:
                bins = min(20, max(2, col.nunique()))
                binned = pd.qcut(col, q=bins, duplicates="drop", labels=False)
            except ValueError:
                binned = col
            nmi = normalized_mutual_info_score(y_codes, binned)
            if nmi > critical_threshold:
                correlated.append({"feature": c, "normalized_mutual_info": round(float(nmi), 4)})
    else:
        for c in numeric_cols:
            col = combined_X[c].fillna(combined_X[c].median())
            rho, _ = spearmanr(col, combined_y)
            if rho == rho and abs(rho) > critical_threshold:  # NaN-safe
                correlated.append({"feature": c, "spearman": round(float(rho), 4)})

    pattern = re.compile(suspicious_regex, re.IGNORECASE)
    name_matches = [c for c in cols if pattern.search(c)]

    if correlated:
        severity = "critical"
    elif name_matches:
        severity = "warn"
    else:
        severity = "clean"

    evidence = {
        "correlated_features": correlated,
        "suspicious_name_matches": name_matches,
        "threshold": critical_threshold,
    }

    if severity == "critical":
        names = ", ".join(f["feature"] for f in correlated)
        explanation = (
            f"{len(correlated)} feature(s) are almost perfectly correlated with the target: {names}. "
            "That level of correlation is far beyond what a genuine predictor should show and usually "
            "means the column was derived from the target after the fact."
        )
    elif severity == "warn":
        explanation = (
            f"No feature is statistically over-correlated with the target, but {len(name_matches)} "
            f"column name(s) match common leakage-suspect patterns: {', '.join(name_matches)}. "
            "Worth a manual look even though the statistics are clean."
        )
    else:
        explanation = "No feature is over-correlated with the target and no column names match common leakage-suspect patterns."

    return Finding(severity=severity, check_name="target_correlation_scan", evidence=evidence, explanation=explanation)
