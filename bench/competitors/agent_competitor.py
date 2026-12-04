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

Scoring: TEMPLATE_CLASSIFICATION and TEMPLATE_REGRESSION save, next to
trained_model.joblib, an inference_pipeline.joblib bundle
{"pipeline": preprocessing+model, "target_encoder": LabelEncoder or None}
that predicts on raw rows (unseen categories encode as -1). We score that
artifact directly on our externally held-out test rows, so the bench measures
exactly what the agent ships.
"""
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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

    bundle_path = os.path.join(os.path.dirname(exec_result.model_files[0]), "inference_pipeline.joblib")
    try:
        bundle = joblib.load(bundle_path)
        model, target_encoder = bundle["pipeline"], bundle["target_encoder"]
    except Exception as e:
        raise BenchFailure("serialization", f"Could not load {bundle_path}: {e}") from e

    # CSV round-trip so dtypes match what the generated script inferred at training time.
    test_csv = work_dir / "agent_test_input.csv"
    X_test.to_csv(test_csv, index=False)
    X_test_t = pd.read_csv(test_csv, encoding="utf-8", on_bad_lines="skip")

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
