"""
PipelineState — Shared mutable state passed between all agents via the Orchestrator.
"""

from dataclasses import dataclass, field
from models.problem_spec import ProblemSpec
from models.dataset_schema import DatasetSchema
from models.execution_result import ExecutionResult


@dataclass
class PipelineState:
    """Tracks the current state of the ML pipeline being built.
    
    This is the single source of truth passed through the orchestrator.
    Each agent reads from and writes to specific fields.
    """

    # Stage tracking
    stage: str = "init"
    # Stages: init → problem_analysis → dataset_hunting → schema_inspection
    #       → preprocessing_planning → leakage_audit → model_selection → code_generation
    #       → execution → debugging → reporting → done

    # Agent 1 output
    problem_spec: ProblemSpec = field(default_factory=ProblemSpec)

    # Agent 2 output
    dataset_options: list = field(default_factory=list)
    selected_dataset: dict = field(default_factory=dict)

    # Agent 3 output
    dataset_schema: DatasetSchema = field(default_factory=DatasetSchema)
    dataset_local_path: str = ""  # where the CSV was downloaded to

    # Agent 4 output
    preprocessing_plan: dict = field(default_factory=dict)

    # Agent 4.5 output (LeakageAuditorAgent)
    audit_findings: list = field(default_factory=list)
    audit_verdict: str = "clean"  # clean, warn, blocked
    audit_approved: bool = False  # human explicitly approved continuing past a "blocked" verdict
    audit_skipped: bool = False  # --skip-audit was used; recorded in the run manifest
    audit_report_path: str = ""
    audit_findings_path: str = ""

    # Agent 5 output
    model_selection: dict = field(default_factory=dict)
    fallback_model: dict = field(default_factory=dict)

    # Agent 6 output
    generated_code: dict = field(default_factory=dict)
    saved_files: dict = field(default_factory=dict)

    # Agent 7 output
    execution_result: ExecutionResult = field(default_factory=ExecutionResult)

    # Agent 8 state
    error_history: list = field(default_factory=list)
    fix_attempts: int = 0
    max_fix_attempts: int = 3
    escalation_target: str = ""  # which agent to re-run if debugger escalates

    # Agent 9 output
    final_report: str = ""

    # User-provided data
    user_provided_dataset: bool = False
    kaggle_json_path: str = ""

    def to_summary(self) -> dict:
        """Return a lightweight summary for the orchestrator's decision-making."""
        return {
            "stage": self.stage,
            "problem_type": self.problem_spec.problem_type,
            "domain": self.problem_spec.domain,
            "has_dataset": bool(self.selected_dataset),
            "has_schema": bool(self.dataset_schema.columns),
            "has_preprocessing_plan": bool(self.preprocessing_plan),
            "audit_verdict": self.audit_verdict,
            "audit_approved": self.audit_approved,
            "audit_skipped": self.audit_skipped,
            "has_model_selection": bool(self.model_selection),
            "has_generated_code": bool(self.generated_code),
            "execution_success": self.execution_result.success,
            "fix_attempts": self.fix_attempts,
            "max_fix_attempts": self.max_fix_attempts,
            "escalation_target": self.escalation_target,
            "user_provided_dataset": self.user_provided_dataset,
        }
