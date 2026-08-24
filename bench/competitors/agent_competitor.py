"""
Competitor 5: this repo's own multi-agent pipeline, invoked exactly the way
main.py drives it for a user-supplied CSV — OrchestratorAgent's stage methods
called in sequence, the same order/skip-logic main.py uses (there is no
single "run this end to end on my own CSV" entrypoint; main.py's manual
sequencing over set_user_dataset() IS the public entrypoint for that case).
skip_leakage_audit() is called instead of run_leakage_audit() because a
CRITICAL finding blocks the run pending human approval (agents/orchestrator.py
run_model_selection()), and there is no human in an automated benchmark loop
— equivalent to a real user running `python main.py --skip-audit`.

READ THIS BEFORE CHANGING THE SCORING LOGIC BELOW:
pipeline_templates.py trains a model, evaluates it against an INTERNAL 80/20
split the generated script creates itself (hardcoded random_state=42 — not
parameterized by our seed), saves only the fitted model (trained_model.joblib),
and never emits prediction/inference code (CodeGeneratorAgent always leaves
generated_code["prediction_code"] == "" in template mode). So there is no
public surface in this repo for scoring the trained model against an
EXTERNALLY held-out test set on the identical split/seed the other four
competitors use — the only way to do that is to reproduce, exactly, the
(deterministic, hardcoded, non-LLM) preprocessing recipe in the PREPROCESSING
section shared by TEMPLATE_CLASSIFICATION and TEMPLATE_REGRESSION, fit on the
same training rows the agent received, and apply it to our test rows.
_replicate_template_preprocessing() below does that. This is a real,
load-bearing limitation of the agent under benchmark (no inference path
ships with a trained model) — it is surfaced in RESULTS.md, not hidden here.
"""
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from agents.orchestrator import OrchestratorAgent
from bench.competitors.base import BenchFailure, CompetitorResult

# agents/executor_validator.py ExecutionResult.error_category values -> our taxonomy
ERROR_CATEGORY_MAP = {
    "URL_FAILURE": "data_loading",
    "MISSING_FILE": "data_loading",
    "ENCODING_ERROR": "data_loading",
    "MISSING_COLUMN": "feature_engineering",
    "SHAPE_MISMATCH": "feature_engineering",
    "IMPORT_ERROR": "model_fit",
    "SYNTAX_ERROR": "llm_malformed_output",
    "TIMEOUT": "timeout",
    "UNKNOWN": "unknown",
}

TASK_TYPE_PHRASE = {
    "binary_classification": "a binary classification problem",
    "multiclass_classification": "a multiclass classification problem",
    "regression": "a regression problem",
}

SUB_AGENTS = (
    "problem_analyst", "dataset_hunter", "schema_inspector", "preprocessing_planner",
    "leakage_auditor", "model_selector", "code_generator", "executor_validator",
    "debugger", "report_agent",
)


def _sum_tokens(orchestrator: OrchestratorAgent) -> tuple[int, int]:
    prompt = orchestrator.total_prompt_tokens
    completion = orchestrator.total_completion_tokens
    for name in SUB_AGENTS:
        agent = getattr(orchestrator, name, None)
        if agent is not None:
            prompt += agent.total_prompt_tokens
            completion += agent.total_completion_tokens
    return prompt, completion


def _replicate_template_preprocessing(train_csv_path: str, X_test: pd.DataFrame, target: str, problem_type: str):
    """Mirrors pipeline_templates.py's `# === SECTION: PREPROCESSING ===` block
    (identical in TEMPLATE_CLASSIFICATION and TEMPLATE_REGRESSION), fit on the
    training data the agent actually received, applied to our held-out test
    rows. Returns (X_test_transformed, target_encoder_or_None) where
    target_encoder is the fitted LabelEncoder used on the target for
    classification, or None for regression (target isn't encoded there).
    """
    # Read the training CSV back exactly like the generated script does, so
    # dtype inference matches (pd.DataFrame kept in memory can differ subtly
    # from a CSV round-trip, e.g. int64 columns with no NaNs vs floats).
    df = pd.read_csv(train_csv_path, encoding="utf-8", on_bad_lines="skip")

    null_pct = df.isnull().mean()
    cols_to_drop = null_pct[null_pct > 0.60].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    X_test = X_test.drop(columns=[c for c in cols_to_drop if c in X_test.columns], errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if target in categorical_cols:
        categorical_cols.remove(target)

    for c in numeric_cols:
        median = df[c].median()
        if df[c].isnull().any():
            df[c] = df[c].fillna(median)
        if c in X_test.columns:
            X_test[c] = pd.to_numeric(X_test[c], errors="coerce").fillna(median)

    for c in categorical_cols:
        mode_vals = df[c].mode()
        fill = mode_vals.iloc[0] if len(mode_vals) else "missing"
        if df[c].isnull().any():
            df[c] = df[c].fillna(fill)
        if c in X_test.columns:
            X_test[c] = X_test[c].fillna(fill)

    for c in categorical_cols:
        le = LabelEncoder()
        train_str = df[c].astype(str)
        le.fit(train_str)
        df[c] = le.transform(train_str)
        if c in X_test.columns:
            test_str = X_test[c].astype(str)
            known = set(le.classes_)
            # Unseen-at-train-time categories in our external test split fall
            # back to the most frequent training category — the generated
            # pipeline has no defined behavior for this at all (no inference
            # path exists), so this is bench's policy, not the agent's.
            fallback = df[c].mode().iloc[0] if len(df[c].mode()) else 0
            codes = test_str.map(lambda v: le.transform([v])[0] if v in known else fallback)
            X_test[c] = codes

    target_encoder = None
    if problem_type == "classification" and not pd.api.types.is_numeric_dtype(df[target]):
        target_encoder = LabelEncoder()
        target_encoder.fit(df[target].astype(str))

    # Match the template's column order: X = df.drop(columns=[target])
    feature_order = [c for c in df.columns if c != target]
    X_test = X_test.reindex(columns=feature_order)
    if X_test.isnull().any().any():
        X_test = X_test.fillna(0)  # last-resort guard; see module docstring

    return X_test, target_encoder


def _predict_proba_positive(model, X, positive_index: int) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        idx = positive_index if positive_index < proba.shape[1] else -1
        return proba[:, idx]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1 / (1 + np.exp(-scores))  # logistic squash so it still reads as a probability
    return None


def run(X_train, y_train, X_test, task_type, seed, time_budget_s, dataset_meta) -> CompetitorResult:
    work_dir = Path(tempfile.mkdtemp(prefix="agent_bench_"))
    train_csv = work_dir / "agent_train_input.csv"

    train_df = X_train.copy()
    target = dataset_meta["target"]
    train_df[target] = y_train.values
    train_df.to_csv(train_csv, index=False)

    problem_statement = (
        f"Build a model to predict the '{target}' column from the provided tabular dataset "
        f"'{dataset_meta['name']}'. This is {TASK_TYPE_PHRASE[task_type]}."
    )

    orchestrator = OrchestratorAgent()
    orchestrator.set_user_dataset(str(train_csv))
    orchestrator.state.selected_dataset["target_column"] = target

    orchestrator.run_problem_analysis(problem_statement)

    orchestrator.run_schema_inspection()
    if not orchestrator.state.dataset_schema.is_valid:
        raise BenchFailure("schema_inference",
                            f"SchemaInspectorAgent: {orchestrator.state.dataset_schema.validation_errors}")

    orchestrator.run_preprocessing_planning()

    # No human is present to approve a "blocked" leakage-audit verdict in an
    # automated benchmark loop — equivalent to running with --skip-audit.
    orchestrator.skip_leakage_audit()

    orchestrator.run_model_selection()
    orchestrator.run_code_generation()

    exec_result_dict = orchestrator.run_execution()
    while not orchestrator.state.execution_result.success:
        if orchestrator.state.fix_attempts >= orchestrator.state.max_fix_attempts:
            break
        if not orchestrator.run_debug_cycle():
            break
        orchestrator.run_execution()

        esc = orchestrator.state.escalation_target
        if esc == "SchemaInspectorAgent" and not orchestrator.state.execution_result.success:
            orchestrator.run_schema_inspection()
            orchestrator.run_preprocessing_planning()
            orchestrator.run_code_generation()
            orchestrator.state.fix_attempts = 0
            orchestrator.state.error_history = []
            orchestrator.run_execution()

    exec_result = orchestrator.state.execution_result
    prompt_tokens, completion_tokens = _sum_tokens(orchestrator)

    if not exec_result.success:
        category = ERROR_CATEGORY_MAP.get(exec_result.error_category, "unknown")
        raise BenchFailure(category, exec_result.output[-4000:] or "Pipeline execution failed with no captured output.")

    selected_vars = (orchestrator.state.generated_code or {}).get("selected_variables", {})
    agent_problem_type = selected_vars.get("problem_type", "classification" if task_type != "regression" else "regression")
    if agent_problem_type not in ("classification", "regression"):
        raise BenchFailure("schema_inference",
                            f"Agent selected the '{agent_problem_type}' template for a plain tabular dataset "
                            f"(expected classification or regression) — no scoring adapter exists for it.")

    if not exec_result.model_files:
        raise BenchFailure("serialization", "Execution reported success but no model file was found.")

    try:
        model = joblib.load(exec_result.model_files[0])
    except Exception as e:
        raise BenchFailure("serialization", f"Could not load {exec_result.model_files[0]}: {e}") from e

    try:
        X_test_t, target_encoder = _replicate_template_preprocessing(str(train_csv), X_test.copy(), target, agent_problem_type)
    except Exception as e:
        raise BenchFailure("feature_engineering", f"Held-out preprocessing replication failed: {e}") from e

    try:
        y_pred_raw = model.predict(X_test_t)
    except Exception as e:
        raise BenchFailure("model_fit", f"Trained model failed to predict on the held-out test set: {e}") from e

    y_proba = None
    if task_type == "binary_classification":
        classes = sorted(y_train.unique())
        positive_label = classes[1]
        if target_encoder is not None:
            known = set(target_encoder.classes_)
            if str(positive_label) not in known:
                raise BenchFailure("feature_engineering",
                                    "Positive class label not seen in the agent's training split.")
            positive_code = target_encoder.transform([str(positive_label)])[0]
            y_proba = _predict_proba_positive(model, X_test_t, positive_code)
            y_pred = target_encoder.inverse_transform(y_pred_raw.astype(int))
        else:
            y_proba = _predict_proba_positive(model, X_test_t, 1)
            y_pred = y_pred_raw
    elif task_type == "multiclass_classification":
        y_pred = target_encoder.inverse_transform(y_pred_raw.astype(int)) if target_encoder is not None else y_pred_raw
    else:
        y_pred = y_pred_raw

    return CompetitorResult(
        y_pred=np.asarray(y_pred), y_proba=y_proba,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        usd_cost=0.0,  # local Ollama — no per-token billing
        extra={
            "model_class": selected_vars.get("model_class"),
            "fix_attempts": orchestrator.state.fix_attempts,
            "train_csv": str(train_csv),
        },
    )
