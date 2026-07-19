"""
Agent 1: ProblemAnalystAgent — gemma4
Single responsibility: Deeply understand the user's problem statement.
Outputs a rich ProblemSpec object that all downstream agents use.
"""

from agents.base_agent import BaseAgent, GEMMA4
from models.problem_spec import ProblemSpec


class ProblemAnalystAgent(BaseAgent):
    agent_name = "ProblemAnalystAgent"
    model = GEMMA4
    system_prompt = """You are an expert ML Problem Analyst. Your ONLY job is to deeply understand 
a user's problem statement and produce a comprehensive problem specification.

You analyze:
1. The ML problem type (classification, regression, clustering, NLP, anomaly detection, time series, computer vision)
2. The specific domain (cybersecurity, healthcare, finance, etc.)
3. Expected data characteristics (volume, feature types, class imbalance)
4. The best evaluation metric for this problem
5. Minimum acceptable model performance
6. Key challenges and complexity

You do NOT generate code. You do NOT search for datasets. You ONLY analyze problems.
Always respond with valid JSON."""

    def analyze(self, problem_statement: str) -> ProblemSpec:
        """Deeply analyze a problem statement and return a rich ProblemSpec."""
        prompt = f"""Analyze this ML problem statement in extreme detail.

Problem: "{problem_statement}"

Return JSON with this EXACT structure:
{{
  "problem_type": "classification|regression|clustering|nlp|anomaly_detection|time_series|computer_vision",
  "domain": "the specific domain (e.g., cybersecurity, healthcare, finance)",
  "target_variable": "what we are trying to predict/detect",
  "target_type": "binary|multiclass|continuous|count",
  "expected_data_volume": "small|medium|large",
  "expected_feature_types": ["numeric", "categorical", "text", "image", "time"],
  "likely_class_imbalance": true|false,
  "imbalance_severity": "none|mild|moderate|severe",
  "primary_metric": "accuracy|f1|f1_macro|auc|rmse|mae|silhouette|precision|recall",
  "secondary_metrics": ["metric1", "metric2"],
  "minimum_acceptable_performance": 0.70,
  "complexity": "low|medium|high",
  "recommended_approach": "ML|DL|Both",
  "key_features": ["feature1", "feature2", "feature3"],
  "challenges": ["challenge1", "challenge2"],
  "explanation": "3-4 sentences explaining your full analysis, including WHY you chose this metric and approach"
}}

Be specific and practical. Think about what real-world data for this problem would look like."""

        result = self._get_json_response(prompt)

        spec = ProblemSpec(
            problem_statement=problem_statement,
            problem_type=result.get("problem_type", "classification"),
            domain=result.get("domain", "general"),
            target_variable=result.get("target_variable", ""),
            target_type=result.get("target_type", "binary"),
            expected_data_volume=result.get("expected_data_volume", "medium"),
            expected_feature_types=result.get("expected_feature_types", ["numeric"]),
            likely_class_imbalance=result.get("likely_class_imbalance", False),
            imbalance_severity=result.get("imbalance_severity", "none"),
            primary_metric=result.get("primary_metric", "accuracy"),
            secondary_metrics=result.get("secondary_metrics", []),
            minimum_acceptable_performance=result.get("minimum_acceptable_performance", 0.70),
            complexity=result.get("complexity", "medium"),
            recommended_approach=result.get("recommended_approach", "ML"),
            key_features=result.get("key_features", []),
            challenges=result.get("challenges", []),
            explanation=result.get("explanation", ""),
        )

        return spec
