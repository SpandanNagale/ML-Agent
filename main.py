"""
ML Pipeline Agent — CLI Entry Point
Uses the multi-agent orchestrated architecture with 9 specialized agents.
"""
import argparse
import sys
import os

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252), which
# raises UnicodeEncodeError on any print() containing emoji/unicode symbols —
# and such text can come from LLM output or scraped dataset names/titles that
# we don't control. Force UTF-8 stdout/stderr so those never crash the pipeline.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.orchestrator import OrchestratorAgent
from web_searcher import download_kaggle_dataset


def main():
    parser = argparse.ArgumentParser(description="ML Pipeline Architect — Multi-Agent System")
    parser.add_argument("--skip-audit", action="store_true",
                         help="Skip the LeakageAuditorAgent stage (recorded in the run manifest).")
    args = parser.parse_args()

    print("=" * 60)
    print("  ML Pipeline Architect — Multi-Agent System")
    print("  Orchestrator: gemma4 | Coder: qwen2.5-coder:14b")
    print("=" * 60)

    orchestrator = OrchestratorAgent()

    # Detect Kaggle credentials
    kaggle_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle.json")
    if not os.path.exists(kaggle_json_path):
        kaggle_json_path = None
    else:
        print(f"[OK] Kaggle credentials found: {kaggle_json_path}")

    # Check models
    print("\nChecking Ollama models...")
    ok, msg = orchestrator.check_all_models()
    if not ok:
        print(f"[ERROR] {msg}")
        print("Make sure Ollama is running and both models are pulled:")
        print("  ollama pull gemma3:27b")
        print("  ollama pull qwen2.5-coder:14b")
        return
    print(f"[OK] {msg}")

    # --- Stage 0: User Dataset Input ---
    print("\n" + "-" * 60)
    user_data_input = input(
        "\nDo you have your own dataset? Enter a local file path or direct download URL,\n"
        "or press Enter to let the agents find one.\n> "
    ).strip().strip('"').strip("'")

    skip_dataset_stage = False
    if user_data_input:
        if os.path.exists(user_data_input):
            print(f"  [OK] Local file found: {user_data_input}")
            orchestrator.set_user_dataset(user_data_input)
            skip_dataset_stage = True
            print("  Dataset set. Skipping dataset hunting stage.")
        elif user_data_input.startswith(("http://", "https://")):
            print(f"  Validating URL: {user_data_input}...")
            from agents.dataset_hunter import DatasetHunterAgent
            hunter = DatasetHunterAgent()
            if hunter._validate_url(user_data_input):
                print("  [OK] URL is reachable.")
                orchestrator.state.selected_dataset = {
                    "name": "User Provided Dataset",
                    "source": "URL",
                    "url": user_data_input,
                    "download_url": user_data_input,
                    "description": "User-provided remote dataset",
                    "target_column": "",
                    "features": [],
                }
                skip_dataset_stage = True
            else:
                print("  [WARN] URL not reachable. Falling back to agent search.")
        else:
            print("  [WARN] Not a valid path or URL. Falling back to agent search.")

    # --- Stage 1: Problem Analysis ---
    print("\n" + "-" * 60)
    problem_statement = input(
        "\nDescribe your ML problem (e.g., 'create a model for cyber threat detection'):\n> "
    )
    if not problem_statement.strip():
        print("Problem statement cannot be empty.")
        return

    try:
        orchestrator.run_problem_analysis(problem_statement)
    except Exception as e:
        print(f"Error during problem analysis: {e}")
        return

    # --- Stage 2: Dataset Hunting ---
    if skip_dataset_stage:
        print("\n" + "-" * 60)
        print("\n[Stage 2] Skipped — using user-provided dataset.")
        selected_dataset = orchestrator.state.selected_dataset
    else:
        print("\n" + "-" * 60)
        try:
            datasets = orchestrator.run_dataset_hunting(kaggle_json_path=kaggle_json_path)
            if not datasets:
                print("No datasets found. Exiting.")
                return

            for i, ds in enumerate(datasets, 1):
                print(f"\n[{i}] {ds.get('name')}")
                print(f"    Source: {ds.get('source')}")
                print(f"    Description: {ds.get('description')}")
                print(f"    Download URL: {ds.get('download_url', ds.get('url', 'N/A'))}")
                print(f"    Target Column: {ds.get('target_column', 'N/A')}")

            if len(datasets) == 1:
                selected_dataset = datasets[0]
                print(f"\n  Auto-selected: {selected_dataset.get('name')}")
            else:
                while True:
                    try:
                        choice = int(input(f"\nSelect a dataset [1-{len(datasets)}]: "))
                        if 1 <= choice <= len(datasets):
                            selected_dataset = datasets[choice - 1]
                            break
                    except ValueError:
                        pass
                    print("Invalid choice, try again.")

            orchestrator.select_dataset(selected_dataset)

            # Handle Kaggle datasets
            if selected_dataset.get('source', '').lower() == 'kaggle' and selected_dataset.get('kaggle_ref'):
                print(f"\n  [Kaggle] Pre-downloading with API credentials...")
                csv_path = download_kaggle_dataset(
                    selected_dataset['kaggle_ref'],
                    output_dir="outputs",
                    kaggle_json_path=kaggle_json_path,
                )
                if csv_path and os.path.exists(csv_path):
                    print(f"  [Kaggle] Dataset ready at: {csv_path}")
                    orchestrator.state.user_provided_dataset = True
                else:
                    print("  [Kaggle] Download failed. Will try URL in pipeline.")

        except Exception as e:
            print(f"Error finding datasets: {e}")
            return

    # --- Stage 3: Schema Inspection ---
    print("\n" + "-" * 60)
    try:
        schema_result = orchestrator.run_schema_inspection()
        if not orchestrator.state.dataset_schema.is_valid:
            print("Schema inspection failed. Check dataset and try again.")
            return
    except Exception as e:
        print(f"Error during schema inspection: {e}")
        return

    # --- Stage 4: Preprocessing Planning ---
    print("\n" + "-" * 60)
    try:
        orchestrator.run_preprocessing_planning()
    except Exception as e:
        print(f"Error planning preprocessing: {e}")
        return

    # --- Stage 4.5: Leakage Audit ---
    print("\n" + "-" * 60)
    if args.skip_audit:
        orchestrator.skip_leakage_audit()
    else:
        try:
            orchestrator.run_leakage_audit()
        except Exception as e:
            print(f"Error during leakage audit: {e}")
            return

        if orchestrator.state.audit_verdict == "blocked":
            print("\n" + "=" * 60)
            print("  LEAKAGE AUDIT BLOCKED THIS RUN")
            print("=" * 60)
            for f in orchestrator.state.audit_findings:
                if f["severity"] == "critical":
                    print(f"\n  [CRITICAL] {f['check_name']}")
                    print(f"    {f['explanation']}")
            print(f"\n  Full report: {orchestrator.state.audit_report_path}")
            confirm = input(
                "\n  Type YES to continue anyway, or anything else to abort: "
            ).strip()
            if confirm != "YES":
                print("  Aborted. Generated code was not produced.")
                return
            orchestrator.approve_audit()
            print("  Continuing — human approval recorded.")

    # --- Stage 5: Model Selection ---
    print("\n" + "-" * 60)
    try:
        orchestrator.run_model_selection()
    except Exception as e:
        print(f"Error selecting model: {e}")
        return

    # --- Stage 6: Code Generation ---
    print("\n" + "-" * 60)
    try:
        orchestrator.run_code_generation()
    except Exception as e:
        import traceback
        print(f"Error generating code: {e}")
        traceback.print_exc()
        return

    # --- Stage 6b: Template Selection Display + User Confirmation ---
    # Show the user what the agent decided before training starts
    generated = orchestrator.state.generated_code or {}
    selected_vars = generated.get("selected_variables", {})

    print("\n" + "=" * 60)
    print("  TEMPLATE SELECTION SUMMARY")
    print("=" * 60)
    if selected_vars:
        pt = selected_vars.get("problem_type", "classification").upper()
        print(f"  Template selected  : {pt}")
        print(f"  Target column      : {selected_vars.get('target_column', 'N/A')}")
        print(f"  Model              : {selected_vars.get('model_class', 'N/A')}")
        print(f"  Hyperparameters    : {selected_vars.get('hyperparams', {})}")
        data_url = selected_vars.get("data_url", "")
        if data_url:
            print(f"  Data URL           : {data_url}")
        else:
            print("  Data URL           : (using local dataset.csv)")
    else:
        print("  (Template variables not available — legacy code generation used)")

    print("-" * 60)
    confirm = input("Proceed with these settings? [Y/n]: ").strip().lower()

    if confirm == "n":
        new_target = input("Enter the correct target column name: ").strip()
        if new_target and selected_vars:
            # Re-fill the template with the corrected target column
            import sys as _sys
            import os as _os
            _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
            try:
                from pipeline_templates import (
                    TEMPLATE_CLASSIFICATION, TEMPLATE_REGRESSION,
                    TEMPLATE_NLP, TEMPLATE_TIMESERIES,
                )
                from template_filler import fill_template

                corrected_vars = dict(selected_vars)
                corrected_vars["target_column"] = new_target

                pt_lower = corrected_vars.get("problem_type", "classification").lower()
                _tmpl_map = {
                    "nlp": TEMPLATE_NLP,
                    "timeseries": TEMPLATE_TIMESERIES,
                    "regression": TEMPLATE_REGRESSION,
                }
                template = _tmpl_map.get(pt_lower, TEMPLATE_CLASSIFICATION)

                corrected_script = fill_template(template, corrected_vars)

                # Overwrite the saved pipeline file
                pipeline_path = orchestrator.state.saved_files.get("pipeline", "")
                if pipeline_path and os.path.exists(pipeline_path):
                    import shutil
                    shutil.copy2(pipeline_path, pipeline_path + ".before_correction.bak")
                    with open(pipeline_path, "w", encoding="utf-8") as _f:
                        _f.write(corrected_script)
                    print(f"\n  Pipeline re-generated with corrected target column: '{new_target}'")
                    print(f"  Saved to: {pipeline_path}")
                    # Update state so the debugger sees the corrected variables
                    orchestrator.state.generated_code["selected_variables"] = corrected_vars
                else:
                    print("  [WARN] Could not find saved pipeline file to overwrite.")
            except Exception as _e:
                print(f"  [WARN] Could not re-generate pipeline: {_e}")
                print("  Proceeding with original generated code.")
        elif new_target:
            print("  [WARN] No template variables found; cannot re-fill. Proceeding with original code.")
        else:
            print("  No target column entered. Proceeding with original settings.")


    # --- Stage 7: Execution + Stage 8: Debug Loop ---
    print("\n" + "-" * 60)
    try:
        orchestrator.run_execution()

        while not orchestrator.state.execution_result.success:
            if orchestrator.state.fix_attempts >= orchestrator.state.max_fix_attempts:
                # Check for escalation
                esc = orchestrator.state.escalation_target
                if esc == "DatasetHunterAgent":
                    print("\n[ESCALATION] Re-running dataset search...")
                    datasets = orchestrator.run_dataset_hunting(kaggle_json_path)
                    if datasets:
                        orchestrator.select_dataset(datasets[0])
                        orchestrator.run_schema_inspection()
                        orchestrator.run_preprocessing_planning()
                        orchestrator.run_code_generation()
                        orchestrator.state.fix_attempts = 0
                        orchestrator.state.error_history = []
                        orchestrator.run_execution()
                        continue
                elif esc == "SchemaInspectorAgent":
                    print("\n[ESCALATION] Re-running schema inspection...")
                    orchestrator.run_schema_inspection()
                    orchestrator.run_preprocessing_planning()
                    orchestrator.run_code_generation()
                    orchestrator.state.fix_attempts = 0
                    orchestrator.state.error_history = []
                    orchestrator.run_execution()
                    continue

                print(f"\n  Training failed after {orchestrator.state.max_fix_attempts} fix attempts.")
                if orchestrator.state.error_history:
                    print("  Error history:")
                    for err in orchestrator.state.error_history:
                        print(f"    Attempt {err['attempt']}: {err['diagnosis']}")
                        print(f"      Fix: {err['fix']}")
                print("\n  You can inspect the generated code in the 'outputs/' directory.")
                break

            if not orchestrator.run_debug_cycle():
                print("  Could not produce fix. Stopping.")
                break
            orchestrator.run_execution()

    except Exception as e:
        print(f"\nError during execution: {e}")
        print("Generated code saved in 'outputs/' directory.")

    # --- Stage 9: Report ---
    if orchestrator.state.execution_result.success:
        print("\n" + "=" * 60)
        print("  ALL DONE! Your ML pipeline has been built and trained.")
        print("=" * 60)

        if orchestrator.state.execution_result.accuracy:
            print(f"\n  >>> Model Accuracy: {orchestrator.state.execution_result.accuracy} <<<")
        if orchestrator.state.execution_result.model_files:
            print(f"\n  Trained model saved at:")
            for mf in orchestrator.state.execution_result.model_files:
                print(f"    {mf}")

        # Validation checks
        checks = orchestrator.state.execution_result.checks
        if checks:
            print(f"\n  Validation Checks:")
            for check, passed in checks.items():
                icon = "✓" if passed else "✗"
                print(f"    {icon} {check}")

        if orchestrator.state.fix_attempts > 0:
            print(f"\n  [Self-Healed] Fixed after {orchestrator.state.fix_attempts} auto-correction(s).")

        print(f"\n  All output files are in the 'outputs/' directory.")

        # Generate report
        try:
            report = orchestrator.run_report()
            report_path = os.path.join("outputs", "pipeline_report.md")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)
            print(f"\n  Pipeline report saved to: {report_path}")
        except Exception as e:
            print(f"  Report generation failed: {e}")


if __name__ == "__main__":
    main()
