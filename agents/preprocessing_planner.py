"""
Agent 4: PreprocessingPlannerAgent — gemma4
Designs exact preprocessing pipeline based on real schema + problem spec.
"""
import json
from agents.base_agent import BaseAgent, GEMMA4
from models.problem_spec import ProblemSpec
from models.dataset_schema import DatasetSchema

class PreprocessingPlannerAgent(BaseAgent):
    agent_name = "PreprocessingPlannerAgent"
    model = GEMMA4
    system_prompt = """You are an expert ML Preprocessing Planner. Your ONLY job is to design 
the exact preprocessing pipeline for a dataset, given its real schema and the problem specification.

You specify:
1. Which exact columns to drop (ID columns, high-null columns, constant columns)
2. Which exact columns need label encoding vs one-hot encoding
3. Which columns need scaling (StandardScaler vs MinMaxScaler)
4. Missing value strategy PER COLUMN (mean, median, mode, drop, constant)
5. Whether SMOTE or class weighting is needed
6. What the final feature matrix X and target vector y will look like

You NEVER guess column names — you use ONLY the columns from the provided schema.
You do NOT generate code. You design the plan. Always respond with valid JSON."""

    def plan(self, problem_spec: ProblemSpec, schema: DatasetSchema) -> dict:
        """Design preprocessing pipeline from real schema and problem spec."""
        prompt = f"""Design the EXACT preprocessing pipeline for this ML problem.

=== PROBLEM ===
Problem: {problem_spec.problem_statement}
Type: {problem_spec.problem_type}
Domain: {problem_spec.domain}
Primary Metric: {problem_spec.primary_metric}
Class Imbalance Expected: {problem_spec.likely_class_imbalance}
Imbalance Severity: {problem_spec.imbalance_severity}

=== DATASET SCHEMA (REAL — from actual CSV probe) ===
Columns: {json.dumps(schema.columns)}
Dtypes: {json.dumps(schema.dtypes)}
Target Column: {schema.target_column}
Null Percentages: {json.dumps(schema.null_percentages)}
Unique Counts: {json.dumps(schema.unique_counts)}
ID Columns (to drop): {json.dumps(schema.suspected_id_columns)}
Text Columns: {json.dumps(schema.suspected_text_columns)}
Constant Columns (to drop): {json.dumps(schema.constant_columns)}
Numeric Columns: {json.dumps(schema.numeric_columns)}
Low Cardinality Categoricals: {json.dumps(schema.low_cardinality_categoricals)}
High Cardinality Categoricals: {json.dumps(schema.high_cardinality_categoricals)}
Timestamp Columns: {json.dumps(schema.timestamp_columns)}
Total Rows: {schema.total_rows}
Rows Sampled: {schema.rows_sampled}

IMPORTANT: Use ONLY column names from the schema above. Never guess.

Return JSON:
{{
  "columns_to_drop": ["col1", "col2"],
  "drop_reasons": {{"col1": "ID column", "col2": "95% null"}},
  "target_column": "exact_target_name",
  "missing_value_strategy": {{
    "col_name": "mean|median|mode|drop|constant_0|ffill"
  }},
  "encoding_plan": {{
    "label_encode": ["col_a", "col_b"],
    "one_hot_encode": ["col_c"],
    "ordinal_encode": []
  }},
  "scaling_plan": {{
    "standard_scale": ["num_col1", "num_col2"],
    "minmax_scale": [],
    "no_scale": []
  }},
  "feature_engineering": ["idea1", "idea2"],
  "class_imbalance_handling": "none|SMOTE|class_weight_balanced|undersampling",
  "high_dimensional_handling": "none|select_k_best_20|pca_95|feature_importance_top_30",
  "sampling_strategy": "none|sample_50000|sample_10000",
  "final_feature_columns": ["list of columns that will be in X after preprocessing"],
  "preprocessing_steps_ordered": [
    {{"step": "step_name", "description": "what it does", "rationale": "why needed"}}
  ]
}}"""
        return self._get_json_response(prompt)
