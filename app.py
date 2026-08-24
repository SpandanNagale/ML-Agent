"""
ML Pipeline Agent — Flask Web Application (Multi-Agent Architecture)
Provides a web UI for the multi-agent ML Pipeline system with real-time log streaming.
"""
import os, sys, json, time, threading, shutil
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252), which
# raises UnicodeEncodeError on any print() containing emoji/unicode symbols —
# and such text can come from LLM output or scraped dataset names/titles that
# we don't control. Force UTF-8 stdout/stderr so those never crash a pipeline
# thread (print() is monkey-patched below to also stream to the browser).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents.orchestrator import OrchestratorAgent

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join('outputs', 'uploads')

# Global state
orchestrator = None
pipeline_state = {
    "stage": "idle",
    "analysis": None,
    "datasets": [],
    "selected_dataset": None,
    "preprocessing": None,
    "model_selection": None,
    "selected_model": None,
    "code_result": None,
    "saved_files": None,
    "training_result": None,
    "error": None,
    "uploaded_dataset": None,
    "report": None,
    "audit_findings": [],
    "audit_verdict": "clean",
    "audit_report_path": None,
}

log_history = []
log_event = threading.Event()
state_lock = threading.Lock()


def emit_log(message: str, log_type: str = "info"):
    entry = {"message": message, "type": log_type, "timestamp": time.time()}
    log_history.append(entry)
    log_event.set()
    log_event.clear()


def reset_state():
    global orchestrator, pipeline_state, log_history
    orchestrator = OrchestratorAgent()
    pipeline_state = {
        "stage": "idle", "analysis": None, "datasets": [],
        "selected_dataset": None, "preprocessing": None,
        "model_selection": None, "selected_model": None,
        "code_result": None, "saved_files": None,
        "training_result": None, "error": None,
        "uploaded_dataset": None, "report": None,
        "audit_findings": [], "audit_verdict": "clean", "audit_report_path": None,
    }
    log_history.clear()


# Monkey-patch print for log streaming
import builtins
_original_print = builtins.print


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    with state_lock:
        safe = {
            "stage": pipeline_state["stage"],
            "analysis": pipeline_state["analysis"],
            "datasets": pipeline_state["datasets"],
            "selected_dataset": pipeline_state["selected_dataset"],
            "preprocessing": pipeline_state["preprocessing"],
            "model_selection": pipeline_state["model_selection"],
            "selected_model": pipeline_state["selected_model"],
            "training_result": {
                "success": pipeline_state["training_result"].get("success") if pipeline_state["training_result"] else None,
                "accuracy": pipeline_state["training_result"].get("accuracy") if pipeline_state["training_result"] else None,
                "model_files": [os.path.basename(f) for f in (pipeline_state["training_result"].get("model_files") or [])] if pipeline_state["training_result"] else [],
                "checks": pipeline_state["training_result"].get("checks", {}) if pipeline_state["training_result"] else {},
            } if pipeline_state["training_result"] else None,
            "error": pipeline_state["error"],
            "uploaded_dataset": pipeline_state["uploaded_dataset"],
            "report": pipeline_state["report"],
            "audit_findings": pipeline_state["audit_findings"],
            "audit_verdict": pipeline_state["audit_verdict"],
            "audit_report_path": pipeline_state["audit_report_path"],
        }
    return jsonify(safe)


@app.route("/api/reset", methods=["POST"])
def api_reset():
    reset_state()
    return jsonify({"ok": True})


@app.route("/api/upload-dataset", methods=["POST"])
def api_upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(save_path)
    import pandas as pd
    try:
        df_peek = pd.read_csv(save_path, nrows=5, encoding='utf-8', on_bad_lines='skip')
        columns = list(df_peek.columns)
        with open(save_path, 'r', encoding='utf-8', errors='replace') as fh:
            rows = sum(1 for _ in fh) - 1
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400
    with state_lock:
        pipeline_state["uploaded_dataset"] = {
            "filename": filename, "path": os.path.abspath(save_path),
            "columns": columns, "rows": rows,
        }
    emit_log(f"Dataset uploaded: {filename} ({rows} rows, {len(columns)} columns)", "success")
    return jsonify({"ok": True, "filename": filename, "columns": columns, "rows": rows})


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True)
    problem = data.get("problem", "").strip()
    if not problem:
        return jsonify({"error": "Problem statement is required"}), 400
    reset_state()
    emit_log("Starting new ML pipeline (Multi-Agent Architecture)...", "info")
    emit_log("Agents: ProblemAnalyst → DatasetHunter → SchemaInspector → PreprocessingPlanner → ModelSelector → CodeGenerator → ExecutorValidator → Debugger → Report", "info")

    def run():
        builtins.print = lambda *a, **k: (_original_print(*a, **k), emit_log(" ".join(str(x) for x in a).rstrip(), "pipeline"))
        try:
            # Stage 1
            with state_lock: pipeline_state["stage"] = "analyzing"
            emit_log("[Stage 1] ProblemAnalystAgent (gemma4) analyzing...", "stage")
            analysis = orchestrator.run_problem_analysis(problem)
            with state_lock: pipeline_state["analysis"] = orchestrator.state.problem_spec.to_dict()
            emit_log(f"Type: {orchestrator.state.problem_spec.problem_type}", "success")
            emit_log(f"Domain: {orchestrator.state.problem_spec.domain}", "success")
            emit_log(f"Metric: {orchestrator.state.problem_spec.primary_metric}", "success")

            # Stage 2
            emit_log("[Stage 2] DatasetHunterAgent (gemma4) searching...", "stage")
            with state_lock: pipeline_state["stage"] = "finding_datasets"
            kaggle_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle.json")
            if not os.path.exists(kaggle_path): kaggle_path = None
            datasets = orchestrator.run_dataset_hunting(kaggle_json_path=kaggle_path)
            with state_lock:
                pipeline_state["datasets"] = datasets
                pipeline_state["stage"] = "datasets_ready"
            for i, ds in enumerate(datasets, 1):
                emit_log(f"[{i}] {ds.get('name')} — {ds.get('description', '')}", "dataset")
            emit_log("Select a dataset to continue.", "prompt")
        except Exception as e:
            with state_lock:
                pipeline_state["stage"] = "error"
                pipeline_state["error"] = str(e)
            emit_log(f"Error: {e}", "error")
        finally:
            builtins.print = _original_print

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/select-dataset", methods=["POST"])
def api_select_dataset():
    data = request.get_json(force=True)
    use_uploaded = data.get("use_uploaded", False)
    target_column = data.get("target_column", "")

    if use_uploaded:
        ud = pipeline_state.get("uploaded_dataset")
        if not ud:
            return jsonify({"error": "No dataset uploaded"}), 400
        orchestrator.set_user_dataset(ud["path"])
        if target_column:
            orchestrator.state.selected_dataset["target_column"] = target_column
    else:
        idx = data.get("index", 0)
        ds_list = pipeline_state.get("datasets", [])
        if idx < 0 or idx >= len(ds_list):
            return jsonify({"error": "Invalid dataset index"}), 400
        orchestrator.select_dataset(ds_list[idx])

    def run():
        builtins.print = lambda *a, **k: (_original_print(*a, **k), emit_log(" ".join(str(x) for x in a).rstrip(), "pipeline"))
        try:
            selected = orchestrator.state.selected_dataset
            with state_lock:
                pipeline_state["selected_dataset"] = selected
                pipeline_state["stage"] = "schema_inspection"
            emit_log(f"Selected: {selected.get('name')}", "success")

            # Stage 3
            emit_log("[Stage 3] SchemaInspectorAgent (qwen-coder) probing dataset...", "stage")
            orchestrator.run_schema_inspection()
            schema = orchestrator.state.dataset_schema
            emit_log(f"Schema: {len(schema.columns)} columns, {schema.total_rows} rows, target={schema.target_column}", "success")

            # Stage 4
            emit_log("[Stage 4] PreprocessingPlannerAgent (gemma4) designing pipeline...", "stage")
            with state_lock: pipeline_state["stage"] = "preprocessing"
            preproc = orchestrator.run_preprocessing_planning()
            with state_lock: pipeline_state["preprocessing"] = preproc

            # Stage 4.5
            emit_log("[Stage 4.5] LeakageAuditorAgent (gemma4) auditing for leakage...", "stage")
            with state_lock: pipeline_state["stage"] = "leakage_audit"
            audit = orchestrator.run_leakage_audit()
            with state_lock:
                pipeline_state["audit_findings"] = audit["findings"]
                pipeline_state["audit_verdict"] = audit["verdict"]
                pipeline_state["audit_report_path"] = audit["report_path"]
            for f in audit["findings"]:
                emit_log(f"[{f['severity'].upper()}] {f['check_name']}: {f['explanation'][:140]}",
                          "error" if f["severity"] == "critical" else ("warning" if f["severity"] == "warn" else "success"))

            if audit["verdict"] == "blocked":
                with state_lock: pipeline_state["stage"] = "leakage_blocked"
                emit_log("Leakage audit found a CRITICAL issue. Review the findings and approve to continue.", "prompt")
                return

            _run_from_model_selection()

        except Exception as e:
            with state_lock:
                pipeline_state["stage"] = "error"
                pipeline_state["error"] = str(e)
            emit_log(f"Error: {e}", "error")
        finally:
            builtins.print = _original_print

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"ok": True})


def _run_from_model_selection():
    """Stage 5 onward — shared by the normal flow and /api/approve-audit's resume."""
    # Stage 5
    emit_log("[Stage 5] ModelSelectorAgent (gemma4) selecting model...", "stage")
    with state_lock: pipeline_state["stage"] = "finding_models"
    selection = orchestrator.run_model_selection()
    with state_lock:
        pipeline_state["model_selection"] = selection
        pipeline_state["stage"] = "models_ready"
    primary = selection.get("primary_model", {})
    emit_log(f"Selected: {primary.get('name')} ({primary.get('library')})", "model")
    emit_log(f"Params: {primary.get('hyperparameters', {})}", "info")
    emit_log(f"Fallback: {selection.get('fallback_model', {}).get('name', 'N/A')}", "info")
    emit_log("Proceeding to code generation and training...", "prompt")

    # Stage 6
    emit_log("[Stage 6] CodeGeneratorAgent (qwen-coder) writing code...", "stage")
    with state_lock: pipeline_state["stage"] = "generating"
    saved = orchestrator.run_code_generation()

    # Stage 7
    emit_log("[Stage 7] ExecutorValidatorAgent (qwen-coder) training...", "stage")
    with state_lock: pipeline_state["stage"] = "training"
    orchestrator.run_execution()

    # Stage 8 (debug loop)
    while not orchestrator.state.execution_result.success:
        if orchestrator.state.fix_attempts >= orchestrator.state.max_fix_attempts:
            break
        emit_log(f"[Stage 8] DebuggerAgent (qwen-coder) fixing...", "stage")
        if orchestrator.run_debug_cycle():
            orchestrator.run_execution()
        else:
            break

    result = orchestrator.state.execution_result
    with state_lock:
        pipeline_state["training_result"] = result.to_dict()
        pipeline_state["stage"] = "done" if result.success else "failed"

    if result.success:
        emit_log("=" * 50, "success")
        emit_log("ALL DONE! Pipeline trained successfully!", "success")
        emit_log("=" * 50, "success")
        if result.accuracy:
            emit_log(f"Model Accuracy: {result.accuracy}", "success")
        for mf in result.model_files:
            emit_log(f"Model: {os.path.basename(mf)}", "success")

        # Stage 9
        emit_log("[Stage 9] ReportAgent (gemma4) generating summary...", "stage")
        try:
            report = orchestrator.run_report()
            with state_lock: pipeline_state["report"] = report
            emit_log("Report generated!", "success")
        except Exception as e:
            emit_log(f"Report generation failed: {e}", "warning")
    else:
        emit_log("Training failed after all attempts.", "error")


@app.route("/api/approve-audit", methods=["POST"])
def api_approve_audit():
    if orchestrator is None or orchestrator.state.audit_verdict != "blocked":
        return jsonify({"error": "No blocked leakage audit to approve"}), 400

    orchestrator.approve_audit()
    emit_log("Human approved continuing past the CRITICAL leakage finding(s).", "warning")

    def run():
        builtins.print = lambda *a, **k: (_original_print(*a, **k), emit_log(" ".join(str(x) for x in a).rstrip(), "pipeline"))
        try:
            _run_from_model_selection()
        except Exception as e:
            with state_lock:
                pipeline_state["stage"] = "error"
                pipeline_state["error"] = str(e)
            emit_log(f"Error: {e}", "error")
        finally:
            builtins.print = _original_print

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/stream-logs")
def api_stream_logs():
    def generate():
        idx = 0
        while True:
            while idx < len(log_history):
                entry = log_history[idx]
                idx += 1
                yield f"data: {json.dumps(entry)}\n\n"
            log_event.wait(timeout=25)
            if idx >= len(log_history):
                yield ": keepalive\n\n"
    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    os.makedirs("outputs/uploads", exist_ok=True)
    app.run(debug=False, port=5000, threaded=True)
