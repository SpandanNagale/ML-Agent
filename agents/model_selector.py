"""
Agent 5: ModelSelectorAgent — gemma4
Picks the right model with full justification and exact hyperparameters.
"""
import json
from agents.base_agent import BaseAgent, GEMMA4
from models.problem_spec import ProblemSpec
from models.dataset_schema import DatasetSchema

class ModelSelectorAgent(BaseAgent):
    agent_name = "ModelSelectorAgent"
    model = GEMMA4
    system_prompt = """You are an expert ML Model Selector. Your ONLY job is to pick the single 
best model for a given problem, with FULL justification and EXACT hyperparameters.

You don't just say "RandomForest" — you specify:
- RandomForestClassifier with n_estimators=200, max_depth=10, class_weight='balanced'
- WHY: because the dataset has 15% class imbalance and 8 features

You also always specify a fallback model in case the primary fails.
You do NOT generate code. Always respond with valid JSON."""

    def select(self, problem_spec: ProblemSpec, schema: DatasetSchema,
               preprocessing_plan: dict) -> dict:
        """Select the best model with exact hyperparameters."""
        prompt = f"""Select the single BEST model for this ML problem. Be very specific.

=== CONTEXT ===
Problem: {problem_spec.problem_statement}
Type: {problem_spec.problem_type}
Domain: {problem_spec.domain}
Primary Metric: {problem_spec.primary_metric}
Min Acceptable Performance: {problem_spec.minimum_acceptable_performance}
Class Imbalance: {problem_spec.likely_class_imbalance} ({problem_spec.imbalance_severity})
Approach: {problem_spec.recommended_approach}
Complexity: {problem_spec.complexity}

=== DATASET INFO ===
Total Rows: {schema.total_rows}
Features Count: {len(schema.columns)}
Numeric Features: {len(schema.numeric_columns)}
Categorical Features: {len(schema.low_cardinality_categoricals) + len(schema.high_cardinality_categoricals)}
Target Column: {schema.target_column}
Target Unique Values: {schema.unique_counts.get(schema.target_column, 'N/A')}

=== PREPROCESSING PLAN ===
Imbalance Handling: {preprocessing_plan.get('class_imbalance_handling', 'none')}
Final Feature Count: {len(preprocessing_plan.get('final_feature_columns', []))}

Return JSON:
{{
  "primary_model": {{
    "name": "exact sklearn/xgboost/lightgbm class name (e.g. RandomForestClassifier)",
    "library": "sklearn|xgboost|lightgbm",
    "import_path": "from sklearn.ensemble import RandomForestClassifier",
    "hyperparameters": {{
      "n_estimators": 200,
      "max_depth": 10,
      "class_weight": "balanced",
      "random_state": 42
    }},
    "justification": "Detailed explanation of WHY this model with THESE hyperparameters",
    "expected_performance": "high|medium|low",
    "training_time": "fast|medium|slow",
    "pros": ["pro1", "pro2"],
    "cons": ["con1"]
  }},
  "fallback_model": {{
    "name": "fallback model class name",
    "library": "sklearn|xgboost|lightgbm",
    "import_path": "from sklearn.linear_model import LogisticRegression",
    "hyperparameters": {{
      "max_iter": 1000,
      "random_state": 42
    }},
    "justification": "Why this is a good fallback"
  }},
  "recommendation_summary": "2-3 sentence summary of your recommendation"
}}"""
        return self._get_json_response(prompt)
