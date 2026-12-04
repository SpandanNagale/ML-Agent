"""
OrchestratorAgent — gemma4
The brain that coordinates everything. Receives the user's problem statement,
decides which agent to call next, passes outputs between agents, and decides
when to retry or escalate. Maintains the shared PipelineState.
"""
import os, re, json, shutil
from agents.base_agent import BaseAgent, GEMMA4
from agents.problem_analyst import ProblemAnalystAgent
from agents.dataset_hunter import DatasetHunterAgent
from agents.schema_inspector import SchemaInspectorAgent
from agents.preprocessing_planner import PreprocessingPlannerAgent
from agents.leakage_auditor import LeakageAuditorAgent
from agents.model_selector import ModelSelectorAgent
from agents.code_generator import CodeGeneratorAgent
from agents.executor_validator import ExecutorValidatorAgent
from agents.debugger import DebuggerAgent
from agents.report import ReportAgent
from models.pipeline_state import PipelineState

# Utility imports
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _save_pipeline_files(generated: dict, output_dir: str = "outputs", audit_info: dict = None) -> dict:
    """Save generated pipeline code to files."""
    from datetime import datetime
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved = {}
    if generated.get("pipeline_code"):
        p = os.path.join(output_dir, f"train_pipeline_{timestamp}.py")
        with open(p, "w", encoding="utf-8") as f: f.write(generated["pipeline_code"])
        saved["pipeline"] = p
    if generated.get("prediction_code"):
        p = os.path.join(output_dir, f"predict_{timestamp}.py")
        with open(p, "w", encoding="utf-8") as f: f.write(generated["prediction_code"])
        saved["predictor"] = p
    if generated.get("requirements"):
        p = os.path.join(output_dir, f"requirements_{timestamp}.txt")
        with open(p, "w", encoding="utf-8") as f: f.write("\n".join(generated["requirements"]))
        saved["requirements"] = p
    meta = {"timestamp": timestamp, "files": saved, "leakage_audit": audit_info or {}}
    mp = os.path.join(output_dir, f"metadata_{timestamp}.json")
    with open(mp, "w", encoding="utf-8") as f: json.dump(meta, f, indent=2)
    saved["metadata"] = mp
    return saved


def _rewrite_pipeline(path: str, code: str) -> bool:
    """Overwrite pipeline file with backup."""
    if not code.strip(): return False
    try:
        if os.path.exists(path):
            shutil.copy2(path, path + ".bak")
        with open(path, "w", encoding="utf-8") as f: f.write(code)
        return True
    except Exception as e:
        print(f"    Error writing: {e}")
        return False


class OrchestratorAgent(BaseAgent):
    agent_name = "OrchestratorAgent"
    model = GEMMA4
    system_prompt = """You are the ML Pipeline Orchestrator. You coordinate specialized agents 
to build complete ML pipelines. You make decisions about agent sequencing, retry logic, 
and escalation. You are the ONLY agent that communicates with the user."""

    def __init__(self, ollama_url=None):
        super().__init__(ollama_url or "http://localhost:11434")
        self.state = PipelineState()

        # Initialize all sub-agents
        self.problem_analyst = ProblemAnalystAgent(self.ollama_url)
        self.dataset_hunter = DatasetHunterAgent(self.ollama_url)
        self.schema_inspector = SchemaInspectorAgent(self.ollama_url)
        self.preprocessing_planner = PreprocessingPlannerAgent(self.ollama_url)
        self.leakage_auditor = LeakageAuditorAgent(self.ollama_url)
        self.model_selector = ModelSelectorAgent(self.ollama_url)
        self.code_generator = CodeGeneratorAgent(self.ollama_url)
        self.executor_validator = ExecutorValidatorAgent(self.ollama_url)
        self.debugger = DebuggerAgent(self.ollama_url)
        self.report_agent = ReportAgent(self.ollama_url)

    def check_all_models(self) -> tuple[bool, str]:
        """Check that both required models are available."""
        agents_to_check = [
            self.problem_analyst,  # gemma4
            self.code_generator,   # qwen-coder
        ]
        for agent in agents_to_check:
            ok, msg = agent.check_model_available()
            if not ok:
                return False, msg
        return True, "All models available"

    # =========================================================================
    # STAGE 1: Problem Analysis
    # =========================================================================
    def run_problem_analysis(self, problem_statement: str) -> dict:
        """Stage 1: Analyze the problem statement."""
        print("\n[Stage 1] ProblemAnalystAgent analyzing problem...")
        self.state.stage = "problem_analysis"

        spec = self.problem_analyst.analyze(problem_statement)
        self.state.problem_spec = spec

        print(f"  Type: {spec.problem_type}")
        print(f"  Domain: {spec.domain}")
        print(f"  Primary Metric: {spec.primary_metric}")
        print(f"  Min Performance: {spec.minimum_acceptable_performance}")
        print(f"  Class Imbalance: {spec.likely_class_imbalance} ({spec.imbalance_severity})")
        print(f"  Approach: {spec.recommended_approach}")
        print(f"  Explanation: {spec.explanation}")
        return spec.to_dict()

    # =========================================================================
    # STAGE 2: Dataset Hunting
    # =========================================================================
    def run_dataset_hunting(self, kaggle_json_path: str = None) -> list[dict]:
        """Stage 2: Find suitable datasets."""
        print("\n[Stage 2] DatasetHunterAgent searching for datasets...")
        self.state.stage = "dataset_hunting"
        self.state.kaggle_json_path = kaggle_json_path or ""

        datasets = self.dataset_hunter.hunt(
            self.state.problem_spec,
            kaggle_json_path=kaggle_json_path,
        )
        self.state.dataset_options = datasets
        return datasets

    def select_dataset(self, dataset: dict):
        """Record the user's dataset selection."""
        self.state.selected_dataset = dataset

    def set_user_dataset(self, file_path: str):
        """Handle user-provided dataset."""
        os.makedirs("outputs", exist_ok=True)
        dest = os.path.join("outputs", "dataset.csv")
        shutil.copy2(file_path, dest)
        self.state.user_provided_dataset = True
        self.state.selected_dataset = {
            "name": "User Provided Dataset",
            "source": "Local",
            "url": file_path,
            "download_url": file_path,
            "description": "User-provided local dataset",
            "target_column": "",
            "features": [],
        }
        self.state.dataset_local_path = dest

    # =========================================================================
    # STAGE 3: Schema Inspection
    # =========================================================================
    def _target_from_problem(self) -> str:
        """For a user-provided CSV there is no target hint, and the inspector would fall back
        to the lowest-cardinality column (in an HR file: a leaky boolean, not the label).
        Prefer a column the analysed target names, then one the problem statement names."""
        path = self.state.dataset_local_path
        if not path or not os.path.exists(path):
            return ""
        try:
            import pandas as pd
            columns = [str(c) for c in pd.read_csv(path, nrows=0).columns]
        except Exception:
            return ""
        spec = self.state.problem_spec
        for text in (spec.target_variable, spec.problem_statement):
            text = (text or "").lower()
            named = [c for c in columns if re.search(rf"(?<![\w]){re.escape(c.lower())}(?![\w])", text)]
            if named:
                return max(named, key=len)  # the most specific name mentioned
        return ""

    def run_schema_inspection(self) -> dict:
        """Stage 3: Download and inspect the dataset schema."""
        print("\n[Stage 3] SchemaInspectorAgent inspecting dataset...")
        self.state.stage = "schema_inspection"

        target_hint = self.state.selected_dataset.get("target_column", "") or self._target_from_problem()
        schema = self.schema_inspector.inspect(
            self.state.selected_dataset,
            output_dir="outputs",
            target_column_hint=target_hint,
            kaggle_json_path=self.state.kaggle_json_path if hasattr(self.state, 'kaggle_json_path') else None,
        )
        self.state.dataset_schema = schema

        if not schema.is_valid:
            print(f"  [ERROR] Schema inspection failed: {schema.validation_errors}")
            return schema.to_dict()

        print(f"  Columns: {len(schema.columns)}")
        print(f"  Rows: {schema.total_rows}")
        print(f"  Target: {schema.target_column}")
        print(f"  Numeric: {len(schema.numeric_columns)}")
        print(f"  Categoricals: {len(schema.low_cardinality_categoricals) + len(schema.high_cardinality_categoricals)}")
        print(f"  ID columns (to drop): {schema.suspected_id_columns}")
        print(f"  Text columns: {schema.suspected_text_columns}")
        print(f"  Constant columns: {schema.constant_columns}")
        print(f"  Format: {schema.file_format}, Encoding: {schema.encoding}")

        # Update target column
        if schema.target_column:
            self.state.selected_dataset["target_column"] = schema.target_column

        if len(schema.columns) > 30:
            print(f"  [NOTE] High-dimensional dataset ({len(schema.columns)} features)")

        return schema.to_dict()

    # =========================================================================
    # STAGE 4: Preprocessing Planning
    # =========================================================================
    def run_preprocessing_planning(self) -> dict:
        """Stage 4: Design the preprocessing pipeline."""
        print("\n[Stage 4] PreprocessingPlannerAgent designing preprocessing...")
        self.state.stage = "preprocessing_planning"

        plan = self.preprocessing_planner.plan(
            self.state.problem_spec,
            self.state.dataset_schema,
        )
        self.state.preprocessing_plan = plan

        steps = plan.get("preprocessing_steps_ordered", [])
        for i, s in enumerate(steps, 1):
            print(f"  Step {i}: {s.get('step', '')} — {s.get('description', '')}")
        print(f"  Columns to drop: {plan.get('columns_to_drop', [])}")
        print(f"  Imbalance handling: {plan.get('class_imbalance_handling', 'none')}")
        return plan

    # =========================================================================
    # STAGE 4.5: Leakage Audit
    # =========================================================================
    def run_leakage_audit(self, config_path: str = "auditor.yaml") -> dict:
        """Stage 4.5: Audit for train/test leakage before model selection.
        Any CRITICAL finding sets audit_verdict to 'blocked' — the caller must
        check that and get human approval (approve_audit()) before proceeding
        to run_model_selection()."""
        print("\n[Stage 4.5] LeakageAuditorAgent auditing for leakage...")
        self.state.stage = "leakage_audit"
        self.state.audit_approved = False

        dataset_path = self.state.dataset_local_path or os.path.join("outputs", "dataset.csv")
        result = self.leakage_auditor.audit(
            self.state.problem_spec, self.state.dataset_schema, dataset_path, config_path=config_path,
        )
        self.state.audit_findings = result["findings"]
        self.state.audit_verdict = result["verdict"]
        self.state.audit_report_path = result["report_path"]
        self.state.audit_findings_path = result["findings_path"]

        for f in result["findings"]:
            print(f"  [{f['severity'].upper()}] {f['check_name']}: {f['explanation'][:120]}")
        print(f"  Verdict: {self.state.audit_verdict.upper()} (report: {self.state.audit_report_path})")
        return result

    def skip_leakage_audit(self):
        """Record that --skip-audit was used, for the run manifest."""
        self.state.audit_skipped = True
        self.state.audit_verdict = "clean"
        self.state.audit_approved = True
        print("\n[Stage 4.5] LeakageAuditorAgent skipped (--skip-audit). Recorded in run manifest.")

    def approve_audit(self):
        """Human explicitly approved continuing past a 'blocked' audit verdict."""
        self.state.audit_approved = True

    # =========================================================================
    # STAGE 5: Model Selection
    # =========================================================================
    def run_model_selection(self) -> dict:
        """Stage 5: Select the best model."""
        if self.state.audit_verdict == "blocked" and not self.state.audit_approved:
            raise RuntimeError(
                "LeakageAuditorAgent blocked this run (CRITICAL finding). "
                f"Review {self.state.audit_report_path} and call approve_audit() to continue."
            )
        print("\n[Stage 5] ModelSelectorAgent selecting model...")
        self.state.stage = "model_selection"

        selection = self.model_selector.select(
            self.state.problem_spec,
            self.state.dataset_schema,
            self.state.preprocessing_plan,
        )
        self.state.model_selection = selection
        self.state.fallback_model = selection.get("fallback_model", {})

        primary = selection.get("primary_model", {})
        print(f"  Primary: {primary.get('name', '?')} ({primary.get('library', '?')})")
        print(f"  Hyperparameters: {primary.get('hyperparameters', {})}")
        print(f"  Justification: {primary.get('justification', '')}")

        fallback = selection.get("fallback_model", {})
        print(f"  Fallback: {fallback.get('name', '?')} ({fallback.get('library', '?')})")

        return selection

    # =========================================================================
    # STAGE 6: Code Generation
    # =========================================================================
    def run_code_generation(self) -> dict:
        """Stage 6: Generate the pipeline code."""
        print("\n[Stage 6] CodeGeneratorAgent writing pipeline...")
        self.state.stage = "code_generation"

        code_result = self.code_generator.generate(
            self.state.problem_spec,
            self.state.dataset_schema,
            self.state.preprocessing_plan,
            self.state.model_selection,
            user_provided=self.state.user_provided_dataset,
        )

        # Inject download URL into generated code if needed
        if not self.state.user_provided_dataset:
            url = self.state.selected_dataset.get('download_url', '')
            if url and code_result.get("pipeline_code"):
                code = code_result["pipeline_code"]
                if "DATA_URL" in code and url:
                    import re
                    code = re.sub(r'DATA_URL\s*=\s*["\'].*?["\']',
                                  f'DATA_URL = "{url}"', code)
                    code_result["pipeline_code"] = code

        audit_info = {
            "skipped": self.state.audit_skipped,
            "verdict": self.state.audit_verdict,
            "approved": self.state.audit_approved,
            "report_path": self.state.audit_report_path,
            "findings_path": self.state.audit_findings_path,
        }
        saved = _save_pipeline_files(code_result, audit_info=audit_info)
        self.state.generated_code = code_result
        self.state.saved_files = saved

        print("  Pipeline code generated and saved!")
        for key, path in saved.items():
            print(f"    {key}: {path}")
        return saved

    # =========================================================================
    # STAGE 7: Execution & Validation
    # =========================================================================
    def run_execution(self) -> dict:
        """Stage 7: Execute and validate the pipeline."""
        print("\n[Stage 7] ExecutorValidatorAgent running pipeline...")
        self.state.stage = "execution"

        result = self.executor_validator.execute(self.state.saved_files)
        self.state.execution_result = result
        return result.to_dict()

    # =========================================================================
    # STAGE 8: Debugging (if needed)
    # =========================================================================
    def run_debug_cycle(self) -> bool:
        """Stage 8: Debug and fix failed pipeline. Returns True if fixed."""
        if self.state.fix_attempts >= self.state.max_fix_attempts:
            return False

        self.state.fix_attempts += 1
        self.state.stage = "debugging"
        print(f"\n[Stage 8] DebuggerAgent fix attempt {self.state.fix_attempts}/{self.state.max_fix_attempts}...")

        pipeline_path = self.state.saved_files.get("pipeline", "")
        try:
            with open(pipeline_path, "r", encoding="utf-8") as f:
                current_code = f.read()
        except Exception as e:
            print(f"  Could not read pipeline: {e}")
            return False

        fix_result = self.debugger.fix(
            error_output=self.state.execution_result.output,
            pipeline_code=current_code,
            attempt=self.state.fix_attempts,
            problem_spec_dict=self.state.problem_spec.to_dict(),
            model_info=self.state.model_selection.get("primary_model", {}),
            dataset_info=self.state.selected_dataset,
            schema_dict=self.state.dataset_schema.to_dict(),
            error_history=self.state.error_history,
        )

        print(f"  Diagnosis: {fix_result.get('diagnosis', 'N/A')}")
        print(f"  Error Category: {fix_result.get('error_category', 'N/A')}")
        print(f"  Fix: {fix_result.get('fix_description', 'N/A')}")
        print(f"  Confidence: {fix_result.get('confidence', 'N/A')}")

        # Track in error history
        self.state.error_history.append({
            "attempt": self.state.fix_attempts,
            "diagnosis": fix_result.get("diagnosis", ""),
            "fix": fix_result.get("fix_description", ""),
            "confidence": fix_result.get("confidence", ""),
            "error_category": fix_result.get("error_category", ""),
            "diff": fix_result.get("diff", ""),
        })

        # Check for escalation
        escalation = fix_result.get("escalation_target", "")
        if escalation:
            print(f"  [ESCALATION] Debugger recommends re-running: {escalation}")
            self.state.escalation_target = escalation

        corrected = fix_result.get("corrected_code", "")
        if not corrected.strip():
            print("  LLM could not produce corrected code.")
            return False

        if _rewrite_pipeline(pipeline_path, corrected):
            print(f"  Corrected code written. Backup at {pipeline_path}.bak")

            # Update requirements if needed
            updated_reqs = fix_result.get("updated_requirements", [])
            req_path = self.state.saved_files.get("requirements", "")
            if updated_reqs and req_path:
                existing = set()
                if os.path.exists(req_path):
                    with open(req_path, "r") as f:
                        existing = {l.strip() for l in f if l.strip() and not l.startswith("#")}
                merged = existing | set(updated_reqs)
                with open(req_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(sorted(merged)))

            return True
        return False

    # =========================================================================
    # STAGE 9: Report Generation
    # =========================================================================
    def run_report(self) -> str:
        """Stage 9: Generate final report."""
        print("\n[Stage 9] ReportAgent generating summary...")
        self.state.stage = "reporting"

        report = self.report_agent.generate_report(self.state)
        self.state.final_report = report
        self.state.stage = "done"
        return report

    # =========================================================================
    # FULL AUTO PIPELINE
    # =========================================================================
    def run_full_pipeline_auto(self, problem_statement: str,
                                dataset_choice: int = 0,
                                kaggle_json_path: str = None,
                                skip_audit: bool = False) -> PipelineState:
        """Run the entire pipeline automatically (for programmatic use).
        A CRITICAL leakage finding halts the run here (no human is available
        to approve in this fully-automatic path) unless skip_audit is set."""
        # Stage 1
        self.run_problem_analysis(problem_statement)

        # Stage 2
        datasets = self.run_dataset_hunting(kaggle_json_path)
        if not datasets:
            print("  No datasets found. Aborting.")
            return self.state
        idx = min(dataset_choice, len(datasets) - 1)
        self.select_dataset(datasets[idx])

        # Stage 3
        schema_result = self.run_schema_inspection()
        if not self.state.dataset_schema.is_valid:
            print("  Schema inspection failed. Aborting.")
            return self.state

        # Stage 4
        self.run_preprocessing_planning()

        # Stage 4.5
        if skip_audit:
            self.skip_leakage_audit()
        else:
            self.run_leakage_audit()
            if self.state.audit_verdict == "blocked":
                print("  [HALTED] Leakage audit found a CRITICAL issue and no human is available "
                      "to approve in this automatic path. Aborting.")
                return self.state

        # Stage 5
        self.run_model_selection()

        # Stage 6
        self.run_code_generation()

        # Stage 7 + 8 (execution with debug loop)
        exec_result = self.run_execution()
        while not self.state.execution_result.success and self.state.fix_attempts < self.state.max_fix_attempts:
            if self.run_debug_cycle():
                self.run_execution()
            else:
                break

        # Stage 9
        if self.state.execution_result.success:
            self.run_report()

        return self.state

    def reset(self):
        """Reset all agents and state."""
        self.state = PipelineState()
        for agent in [self.problem_analyst, self.dataset_hunter, self.schema_inspector,
                      self.preprocessing_planner, self.leakage_auditor, self.model_selector,
                      self.code_generator, self.executor_validator, self.debugger, self.report_agent]:
            agent.reset()
        super().reset()
