"""
ProblemSpec — Rich problem specification produced by ProblemAnalystAgent.
All downstream agents use this as their north star.
"""

from dataclasses import dataclass, field


@dataclass
class ProblemSpec:
    """Rich specification of the ML problem to solve."""

    # Core classification
    problem_statement: str = ""
    problem_type: str = ""  # classification, regression, clustering, nlp, anomaly_detection, time_series, computer_vision
    domain: str = ""  # cybersecurity, healthcare, finance, etc.

    # Target details
    target_variable: str = ""  # what we are trying to predict/detect
    target_type: str = ""  # binary, multiclass, continuous, count

    # Data expectations
    expected_data_volume: str = ""  # small (<1K), medium (1K-100K), large (100K+)
    expected_feature_types: list = field(default_factory=list)  # numeric, categorical, text, image, time
    likely_class_imbalance: bool = False
    imbalance_severity: str = ""  # none, mild, moderate, severe

    # Evaluation
    primary_metric: str = ""  # accuracy, f1, auc, rmse, mae, silhouette
    secondary_metrics: list = field(default_factory=list)
    minimum_acceptable_performance: float = 0.0  # e.g. 0.70 for 70% accuracy

    # Complexity
    complexity: str = ""  # low, medium, high
    recommended_approach: str = ""  # ML, DL, Both
    key_features: list = field(default_factory=list)
    challenges: list = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict:
        return {
            "problem_statement": self.problem_statement,
            "problem_type": self.problem_type,
            "domain": self.domain,
            "target_variable": self.target_variable,
            "target_type": self.target_type,
            "expected_data_volume": self.expected_data_volume,
            "expected_feature_types": self.expected_feature_types,
            "likely_class_imbalance": self.likely_class_imbalance,
            "imbalance_severity": self.imbalance_severity,
            "primary_metric": self.primary_metric,
            "secondary_metrics": self.secondary_metrics,
            "minimum_acceptable_performance": self.minimum_acceptable_performance,
            "complexity": self.complexity,
            "recommended_approach": self.recommended_approach,
            "key_features": self.key_features,
            "challenges": self.challenges,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProblemSpec":
        spec = cls()
        for key, value in data.items():
            if hasattr(spec, key):
                setattr(spec, key, value)
        return spec
