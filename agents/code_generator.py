"""
Agent 6: CodeGeneratorAgent — qwen2.5-coder:14b
Generates train_pipeline.py by asking the LLM for ONLY five JSON variables,
then filling a hardcoded, proven Python template with those variables.

The LLM no longer writes pipeline code. It only decides:
  - data_url        : direct download URL for the dataset CSV
  - target_column   : exact column name to predict
  - model_class     : one of 10 allowed sklearn/xgboost class names
  - hyperparams     : dict of hyperparameters for the chosen model
  - problem_type    : "classification" | "regression" | "nlp" | "timeseries"
"""
import re, json, sys, os, traceback
from agents.base_agent import BaseAgent, QWEN_CODER
from models.problem_spec import ProblemSpec
from models.dataset_schema import DatasetSchema

# Add project root so we can import pipeline_templates and template_filler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline_templates import (
    TEMPLATE_CLASSIFICATION,
    TEMPLATE_REGRESSION,
    TEMPLATE_NLP,
    TEMPLATE_TIMESERIES,
)
from template_filler import fill_template, ALLOWED_MODEL_CLASSES

SECTION_HEADERS = [
    "# === SECTION: IMPORTS ===",
    "# === SECTION: CONSTANTS ===",
    "# === SECTION: DATA DOWNLOAD ===",
    "# === SECTION: DATA LOADING ===",
    "# === SECTION: PREPROCESSING ===",
    "# === SECTION: TRAIN TEST SPLIT ===",
    "# === SECTION: MODEL TRAINING ===",
    "# === SECTION: EVALUATION ===",
    "# === SECTION: SAVE MODEL ===",
]


class CodeGeneratorAgent(BaseAgent):
    agent_name = "CodeGeneratorAgent"
    model = QWEN_CODER
    system_prompt = """You are an expert ML Pipeline Configuration Agent.
Your ONLY job is to analyse a machine learning problem specification and return a
JSON object with exactly five configuration keys.  You do NOT write Python code.
You do NOT provide explanations. You output ONLY a valid JSON object."""

    # -------------------------------------------------------------------------
    # Public API (called by OrchestratorAgent — signature unchanged)
    # -------------------------------------------------------------------------
    def generate(self, problem_spec: ProblemSpec, schema: DatasetSchema,
                 preprocessing_plan: dict, model_selection: dict,
                 user_provided: bool = False) -> dict:
        """Generate complete pipeline code by filling a template with LLM-chosen variables."""
        if not isinstance(model_selection, dict):
            model_selection = {}
        model_info = model_selection.get("primary_model", {})
        if not isinstance(model_info, dict):
            model_info = {}

        # Collect what we know
        safe_columns = [str(c) for c in (schema.columns or [])]
        safe_dtypes  = {str(k): str(v) for k, v in (schema.dtypes or {}).items()}
        safe_target  = str(schema.target_column or "")
        download_url = ""  # populated below or left blank for user-provided

        if not user_provided:
            # Will be filled by orchestrator's URL injection (kept for compatibility)
            # but we also embed it directly in the prompt so the LLM can reason about it.
            download_url = ""  # orchestrator injects it after via regex patch if needed

        # Build the variable-selection prompt
        variables = self._ask_llm_for_variables(
            problem_spec=problem_spec,
            schema=schema,
            model_info=model_info,
            user_provided=user_provided,
            safe_columns=safe_columns,
            safe_dtypes=safe_dtypes,
            safe_target=safe_target,
        )

        # Store the selected variables on the instance for main.py to read
        self.last_variables = variables

        # Pick the right template
        template = self._pick_template(variables["problem_type"])

        # Fill template
        script = fill_template(template, variables)

        # Validate Python syntax
        try:
            compile(script, "<generated_pipeline>", "exec")
        except SyntaxError as e:
            raise RuntimeError(
                f"CodeGeneratorAgent: generated pipeline has a syntax error: {e}. "
                "This should never happen with a hardcoded template."
            )

        # Build requirements from model class
        requirements = self._requirements_for_model(variables["model_class"])

        return {
            "pipeline_code": script,
            "prediction_code": "",   # not generated in template mode
            "requirements": requirements,
            "usage_instructions": [
                f"Template: {variables['problem_type'].upper()}",
                f"Target column: {variables['target_column']}",
                f"Model: {variables['model_class']}",
                f"Hyperparameters: {variables['hyperparams']}",
            ],
            # Expose selected variables so orchestrator / main.py can display them
            "selected_variables": variables,
        }

    # -------------------------------------------------------------------------
    # Private: ask LLM for the five configuration variables
    # -------------------------------------------------------------------------
    def _ask_llm_for_variables(self, problem_spec: ProblemSpec, schema: DatasetSchema,
                                model_info: dict, user_provided: bool,
                                safe_columns: list, safe_dtypes: dict,
                                safe_target: str) -> dict:
        """Call LLM and return a validated variables dict."""
        allowed_models_str = ", ".join(sorted(ALLOWED_MODEL_CLASSES))
        columns_str = json.dumps(safe_columns)
        dtypes_str  = json.dumps(safe_dtypes)

        data_url_instruction = (
            "data_url: leave as an empty string \"\" because the dataset is already present locally."
            if user_provided
            else
            "data_url: the DIRECT download URL for a CSV dataset suitable for this problem "
            "(must be a URL that returns a raw CSV file, not an HTML page)."
        )

        # Build suggested model + hyperparams from model_selection
        suggested_model = self._to_str(model_info.get("name", "RandomForestClassifier"))
        # Snap to allowed list (model_selector may return names not in our template set)
        suggested_model = self._snap_model_class(
            suggested_model, problem_spec.problem_type
        )
        raw_hp = model_info.get("hyperparameters", {})
        if not isinstance(raw_hp, dict):
            raw_hp = {}
        safe_hp = {str(k): v for k, v in raw_hp.items()
                   if isinstance(v, (str, int, float, bool, type(None)))}

        prompt = f"""Analyse this ML problem and return ONLY a JSON object with exactly five keys.
Do NOT write any Python code. Do NOT add any explanation before or after the JSON.

=== PROBLEM ===
Statement : {problem_spec.problem_statement}
Type      : {problem_spec.problem_type}
Domain    : {problem_spec.domain}

=== DATASET SCHEMA ===
Columns      : {columns_str}
Column types : {dtypes_str}
Total rows   : {schema.total_rows}
Suggested target column from schema inspection: "{safe_target}"

=== SUGGESTED MODEL (from model selector) ===
Model class  : {suggested_model}
Hyperparams  : {json.dumps(safe_hp)}

=== YOUR TASK ===
Return ONLY a JSON object with these EXACT five keys:

{{
  "data_url"       : <string — {data_url_instruction}>,
  "target_column"  : <string — MUST be one of these exact column names: {columns_str}>,
  "model_class"    : <string — MUST be one of: {allowed_models_str}>,
  "hyperparams"    : <dict   — hyperparameters for the chosen model_class; use {{}} for defaults>,
  "problem_type"   : <string — one of: "classification", "regression", "nlp", "timeseries">
}}

RULES:
1. target_column MUST be chosen from the exact column names listed above.
2. model_class MUST be one of the ten allowed values listed above.
3. problem_type MUST be exactly one of the four allowed strings.
4. hyperparams must be a JSON object (dict), not a string.
5. Do NOT output anything except the JSON object.
"""
        raw = self._get_json_response(prompt, max_retries=3)

        # Normalise and validate
        return self._normalise_variables(raw, safe_columns, safe_target,
                                         suggested_model, safe_hp,
                                         problem_spec.problem_type,
                                         user_provided)

    def _normalise_variables(self, raw: dict, safe_columns: list, safe_target: str,
                              suggested_model: str, safe_hp: dict,
                              problem_type_hint: str, user_provided: bool) -> dict:
        """Validate and normalise the LLM-returned JSON into a clean variables dict."""
        # --- target_column ---
        target_col = str(raw.get("target_column", safe_target)).strip()
        if target_col not in safe_columns and safe_columns:
            # Fall back to schema-detected target
            print(f"  [WARN] LLM returned target_column '{target_col}' not in schema. "
                  f"Falling back to schema target: '{safe_target}'")
            target_col = safe_target if safe_target in safe_columns else safe_columns[-1]

        # --- model_class ---
        model_class = str(raw.get("model_class", suggested_model)).strip()
        if model_class not in ALLOWED_MODEL_CLASSES:
            model_class = suggested_model

        # --- hyperparams ---
        hyperparams = raw.get("hyperparams", safe_hp)
        if not isinstance(hyperparams, dict):
            try:
                hyperparams = json.loads(str(hyperparams))
            except Exception:
                hyperparams = {}

        # --- problem_type ---
        raw_pt = str(raw.get("problem_type", problem_type_hint)).lower().strip()
        allowed_pts = {"classification", "regression", "nlp", "timeseries"}
        if raw_pt not in allowed_pts:
            # Map common aliases
            if "classif" in raw_pt:
                raw_pt = "classification"
            elif "regress" in raw_pt:
                raw_pt = "regression"
            elif "nlp" in raw_pt or "text" in raw_pt or "sentiment" in raw_pt:
                raw_pt = "nlp"
            elif "time" in raw_pt or "series" in raw_pt or "forecast" in raw_pt:
                raw_pt = "timeseries"
            else:
                raw_pt = problem_type_hint.lower() if problem_type_hint.lower() in allowed_pts else "classification"

        # --- data_url ---
        data_url = str(raw.get("data_url", "")).strip()
        if user_provided:
            data_url = ""

        return {
            "data_url":      data_url,
            "target_column": target_col,
            "model_class":   model_class,
            "hyperparams":   hyperparams,
            "problem_type":  raw_pt,
        }

    # -------------------------------------------------------------------------
    # Private: template selection
    # -------------------------------------------------------------------------
    def _pick_template(self, problem_type: str) -> str:
        """Return the appropriate template string for the given problem type."""
        pt = problem_type.lower().strip()
        if pt == "nlp":
            return TEMPLATE_NLP
        if pt == "timeseries":
            return TEMPLATE_TIMESERIES
        if pt == "regression":
            return TEMPLATE_REGRESSION
        # Default: classification
        return TEMPLATE_CLASSIFICATION

    # -------------------------------------------------------------------------
    # Private: model class snapping + requirements
    # -------------------------------------------------------------------------
    @staticmethod
    def _snap_model_class(model_name: str, problem_type: str) -> str:
        """Map arbitrary model names to the nearest allowed model class."""
        name_lower = model_name.lower()
        is_regression = "regress" in problem_type.lower()

        mapping = {
            "randomforest":         "RandomForestRegressor" if is_regression else "RandomForestClassifier",
            "gradientboosting":     "GradientBoostingRegressor" if is_regression else "GradientBoostingClassifier",
            "xgboost":              "XGBRegressor" if is_regression else "XGBClassifier",
            "xgb":                  "XGBRegressor" if is_regression else "XGBClassifier",
            "logisticregression":   "LogisticRegression",
            "linearregression":     "LinearRegression",
            "svm":                  "SVR" if is_regression else "SVC",
            "svc":                  "SVC",
            "svr":                  "SVR",
        }
        for key, cls in mapping.items():
            if key in name_lower.replace(" ", "").replace("_", ""):
                return cls

        # Already in allowed set — return as-is
        if model_name in ALLOWED_MODEL_CLASSES:
            return model_name

        # Final fallback
        return "RandomForestRegressor" if is_regression else "RandomForestClassifier"

    @staticmethod
    def _requirements_for_model(model_class: str) -> list:
        """Return pip package list for the chosen model class."""
        base = ["scikit-learn", "pandas", "numpy", "joblib"]
        if model_class.startswith("XGB"):
            base.append("xgboost")
        return base

    # -------------------------------------------------------------------------
    # Compatibility helpers (kept for any callers that still reference them)
    # -------------------------------------------------------------------------
    @staticmethod
    def _to_str(val) -> str:
        """Safely convert any value (including nested dicts/lists) to a plain string."""
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            for key in ("method", "name", "column", "strategy", "value"):
                if key in val:
                    return str(val[key])
            return json.dumps(val)
        return str(val)

    @staticmethod
    def _safe_list_of_strings(lst) -> list:
        """Convert any list (possibly containing dicts) to a list of plain strings."""
        if not isinstance(lst, list):
            return []
        result = []
        for item in lst:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                for key in ("column", "name", "col", "feature"):
                    if key in item:
                        result.append(str(item[key]))
                        break
                else:
                    result.append(json.dumps(item))
            else:
                result.append(str(item))
        return result

    def _extract_requirements(self, code: str) -> list:
        """Auto-detect requirements from import statements."""
        import_to_pip = {
            "sklearn": "scikit-learn", "pd": "pandas", "np": "numpy",
            "pandas": "pandas", "numpy": "numpy", "joblib": "joblib",
            "xgboost": "xgboost", "lightgbm": "lightgbm",
            "tensorflow": "tensorflow", "keras": "keras", "torch": "torch",
        }
        stdlib = {
            "os","sys","json","pickle","re","math","datetime","csv","collections",
            "itertools","functools","pathlib","io","time","argparse","logging",
            "warnings","zipfile","gzip","urllib","shutil","subprocess","ast","ssl",
            "random","typing","copy","hashlib","http","string",
        }
        found = set()
        for line in code.split("\n"):
            line = line.strip()
            m = re.match(r'^(?:from|import)\s+([\w.]+)', line)
            if m:
                top = m.group(1).split(".")[0]
                if top not in stdlib:
                    found.add(import_to_pip.get(top, top))
        return list(found)
