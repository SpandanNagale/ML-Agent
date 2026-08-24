"""
Finding — Structured result from a single leakage-detection check.
Mirrors the to_dict/from_dict convention used by models/*.py.
"""

from dataclasses import dataclass, field


@dataclass
class Finding:
    """Result of one deterministic leakage check."""

    severity: str = "clean"  # "clean", "warn", "critical"
    check_name: str = ""
    evidence: dict = field(default_factory=dict)
    explanation: str = ""

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "check_name": self.check_name,
            "evidence": self.evidence,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Finding":
        finding = cls()
        for key, value in data.items():
            if hasattr(finding, key):
                setattr(finding, key, value)
        return finding
