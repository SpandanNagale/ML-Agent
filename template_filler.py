"""
template_filler.py
Fills the five pipeline template placeholders and returns a ready-to-run script.

Placeholders replaced (via str.replace, NOT str.format):
  __DATA_URL__      → data_url       (string)
  __TARGET_COLUMN__ → target_column  (string)
  __MODEL_CLASS__   → model_class    (string, must be in ALLOWED_MODEL_CLASSES)
  __HYPERPARAMS__   → hyperparams    (dict or dict-literal string)
  __PROBLEM_TYPE__  → problem_type   (string)
"""

import ast

# Ten allowed model class names
ALLOWED_MODEL_CLASSES = {
    "RandomForestClassifier",
    "RandomForestRegressor",
    "LogisticRegression",
    "LinearRegression",
    "XGBClassifier",
    "XGBRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "SVC",
    "SVR",
}


def fill_template(template_str: str, variables_dict: dict) -> str:
    """Fill a pipeline template with the five required variables.

    Args:
        template_str: A template string from pipeline_templates.py containing
                      __DATA_URL__, __TARGET_COLUMN__, __MODEL_CLASS__,
                      __HYPERPARAMS__, and __PROBLEM_TYPE__ placeholders.
        variables_dict: A dict with exactly these five keys:
                        data_url, target_column, model_class, hyperparams, problem_type.
                        'hyperparams' may be a dict or a valid Python dict-literal string.

    Returns:
        A complete, ready-to-run Python script as a string.

    Raises:
        ValueError: If any required variable is missing/empty, or model_class is invalid.
    """
    REQUIRED_KEYS = ["data_url", "target_column", "model_class", "hyperparams", "problem_type"]

    # --- Validate: no missing or empty values ---
    # Note: data_url is allowed to be empty for user-provided (local) datasets.
    REQUIRED_NON_EMPTY = ["target_column", "model_class", "problem_type"]
    missing = []
    for key in REQUIRED_KEYS:
        val = variables_dict.get(key)
        if val is None:
            missing.append(key)
        elif key in REQUIRED_NON_EMPTY and isinstance(val, str) and val.strip() == "":
            missing.append(key)
    if missing:
        raise ValueError(
            f"fill_template(): the following required variables are missing or empty: "
            f"{', '.join(missing)}. All five keys must be provided."
        )

    # --- Validate: model_class must be in the allowed set ---
    model_class = str(variables_dict["model_class"]).strip()
    if model_class not in ALLOWED_MODEL_CLASSES:
        raise ValueError(
            f"fill_template(): model_class '{model_class}' is not in the allowed set.\n"
            f"Allowed values: {sorted(ALLOWED_MODEL_CLASSES)}"
        )

    # --- Convert hyperparams to a Python dict-literal string ---
    hyperparams = variables_dict["hyperparams"]
    if isinstance(hyperparams, dict):
        # repr() (not json.dumps) so None/True/False render as Python literals,
        # not JSON's null/true/false — those are undefined names in Python and
        # raise NameError when the template is executed.
        hyperparams_str = repr(hyperparams)
    elif isinstance(hyperparams, str):
        hyperparams_str = hyperparams.strip()
        # Basic safety: try to parse it as a Python literal to catch obvious garbage
        try:
            ast.literal_eval(hyperparams_str)
        except (ValueError, SyntaxError) as e:
            raise ValueError(
                f"fill_template(): hyperparams string is not a valid Python literal: {e}\n"
                f"Got: {hyperparams_str!r}"
            )
    else:
        raise ValueError(
            f"fill_template(): hyperparams must be a dict or a dict-literal string, "
            f"got {type(hyperparams).__name__}."
        )

    data_url       = str(variables_dict["data_url"]).strip()
    target_column  = str(variables_dict["target_column"]).strip()
    problem_type   = str(variables_dict["problem_type"]).strip()

    # --- Perform substitution (order matters for safety) ---
    script = template_str
    script = script.replace("__DATA_URL__",      data_url)
    script = script.replace("__TARGET_COLUMN__", target_column)
    script = script.replace("__MODEL_CLASS__",   model_class)
    script = script.replace("__HYPERPARAMS__",   hyperparams_str)
    script = script.replace("__PROBLEM_TYPE__",  problem_type)

    # --- Sanity check: no unfilled placeholders remain ---
    for placeholder in ("__DATA_URL__", "__TARGET_COLUMN__", "__MODEL_CLASS__",
                         "__HYPERPARAMS__", "__PROBLEM_TYPE__"):
        if placeholder in script:
            raise RuntimeError(
                f"fill_template(): placeholder '{placeholder}' was not replaced. "
                "This indicates a bug in the substitution logic."
            )

    return script
