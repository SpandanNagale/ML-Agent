"""
ExecutionResult — Structured result from ExecutorValidatorAgent.
Contains pass/fail per check, not just exit code.
"""

from dataclasses import dataclass, field


@dataclass
class ExecutionResult:
    """Structured result of pipeline execution and validation."""

    # Execution basics
    success: bool = False
    return_code: int = -1
    output: str = ""
    pipeline_path: str = ""

    # Model artifacts
    model_files: list = field(default_factory=list)
    model_file_sizes: dict = field(default_factory=dict)  # filename -> size in bytes

    # Metrics
    accuracy: str = ""
    metrics_summary: str = ""

    # Validation checks (pass/fail per check)
    checks: dict = field(default_factory=dict)
    # Example checks:
    # {
    #   "exit_code_zero": True,
    #   "model_file_exists": True,
    #   "model_file_loadable": True,
    #   "model_predict_works": True,
    #   "accuracy_above_threshold": True,
    #   "model_file_size_ok": True,
    # }

    # Error info (if failed)
    error_category: str = ""  # URL_FAILURE, MISSING_COLUMN, IMPORT_ERROR, etc.
    error_section: str = ""  # which section header the error is in
    error_line: int = 0

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "return_code": self.return_code,
            "output": self.output,
            "pipeline_path": self.pipeline_path,
            "model_files": self.model_files,
            "model_file_sizes": self.model_file_sizes,
            "accuracy": self.accuracy,
            "metrics_summary": self.metrics_summary,
            "checks": self.checks,
            "error_category": self.error_category,
            "error_section": self.error_section,
            "error_line": self.error_line,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExecutionResult":
        result = cls()
        for key, value in data.items():
            if hasattr(result, key):
                setattr(result, key, value)
        return result

    @property
    def all_checks_passed(self) -> bool:
        return all(self.checks.values()) if self.checks else False

    @property
    def failed_checks(self) -> list:
        return [k for k, v in self.checks.items() if not v]
