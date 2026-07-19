"""
Agent 8: DebuggerAgent — qwen2.5-coder:14b
Fixes broken code with escalation awareness.
Template-aware: when the pipeline is template-based, only corrects the five
configuration variables rather than rewriting the whole script.
"""
import re, json, difflib, sys, os
from agents.base_agent import BaseAgent, QWEN_CODER

# Import template machinery (project root is on sys.path via orchestrator)
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline_templates import (
        TEMPLATE_CLASSIFICATION, TEMPLATE_REGRESSION,
        TEMPLATE_NLP, TEMPLATE_TIMESERIES,
    )
    from template_filler import fill_template, ALLOWED_MODEL_CLASSES
    _TEMPLATES_AVAILABLE = True
except ImportError:
    _TEMPLATES_AVAILABLE = False

# ---------------------------------------------------------------------------
# Deterministic pattern-based fixes applied BEFORE the LLM is called.
# Each entry: (error_pattern, code_fix_fn, diagnosis, fix_description)
# code_fix_fn receives (code: str) -> str
# ---------------------------------------------------------------------------
def _fix_sparse_param(code: str) -> str:
    """sklearn >=1.2: OneHotEncoder(sparse=...) → sparse_output=..."""
    return re.sub(
        r'OneHotEncoder\(([^)]*)\bsparse\s*=\s*(True|False)([^)]*)\)',
        lambda m: f'OneHotEncoder({m.group(1)}sparse_output={m.group(2)}{m.group(3)})',
        code
    )

def _fix_smote_non_numeric(code: str) -> str:
    """
    SMOTE needs a fully numeric X.  If X still contains object-dtype
    columns at the point of SMOTE, encode them first.
    Insert a guard that label-encodes any remaining string columns
    immediately before the SMOTE block.
    """
    # Only patch if SMOTE is present and the guard isn't already there
    if 'fit_resample' not in code:
        return code
    guard = (
        "# --- Auto-fix: encode any remaining object columns before SMOTE ---\n"
        "from sklearn.preprocessing import LabelEncoder as _LE\n"
        "for _col in X_train.select_dtypes(include='object').columns:\n"
        "    X_train[_col] = _LE().fit_transform(X_train[_col].astype(str))\n"
        "for _col in X_test.select_dtypes(include='object').columns:\n"
        "    X_test[_col]  = _LE().fit_transform(X_test[_col].astype(str))\n"
    )
    # Insert guard before the first smote.fit_resample call
    code = re.sub(
        r'(smote\.fit_resample|SMOTE\(.*?\)\.fit_resample)',
        guard + r'\1',
        code,
        count=1
    )
    return code

def _fix_fillna_inplace(code: str) -> str:
    """pandas 2.x removed inplace= on fillna for chained ops; replace with assignment."""
    # df['col'].fillna(val, inplace=True)  →  df['col'] = df['col'].fillna(val)
    def _repl(m):
        lhs = m.group(1)   # e.g.  X['Age']
        val = m.group(2)   # e.g.  X['Age'].mean()
        return f'{lhs} = {lhs}.fillna({val})'
    return re.sub(
        r"(\w+\['[^']+?'\])\.fillna\((.+?),\s*inplace=True\)",
        _repl,
        code
    )

def _fix_sparse_matrix(code: str) -> str:
    """scipy/sklearn sparse matrices: use .toarray() before passing to pandas."""
    # If the code does pd.DataFrame(some_sparse) without .toarray(), add it
    code = re.sub(
        r'pd\.DataFrame\(([^)]+\.toarray\(\))',
        r'pd.DataFrame(\1',
        code
    )
    return code

def _fix_target_col_dropped(code: str) -> str:
    """
    Detect when the target column is being preprocessed/dropped BEFORE it is
    separated into y.  The safe pattern is:
      1. Separate y = df[target]  early (right after loading)
      2. Drop / encode only X columns
    This fix rewrites the TRAIN TEST SPLIT section to extract y directly from
    the raw dataframe column instead of relying on it surviving preprocessing.
    """
    # Find the target column by looking for the y= assignment in TRAIN TEST SPLIT
    m_y = re.search(
        r'y\s*=\s*df\[\[?[\'"]([^\'"]+)[\'"]\]?\]',
        code
    )
    if not m_y:
        return code  # can't determine target — leave to LLM
    target = m_y.group(1)

    # Check if target is being dropped or encoded BEFORE the split section
    split_pos = code.find('# === SECTION: TRAIN TEST SPLIT ===')
    if split_pos == -1:
        return code
    preproc_code = code[:split_pos]

    # Is the target being dropped or encoded before the split?
    drop_pattern = re.search(
        rf"drop.*['\"]?{re.escape(target)}['\"]?",
        preproc_code, re.IGNORECASE
    )
    encode_pattern = re.search(
        rf"(?:LabelEncoder|get_dummies|OneHotEncoder)[^\n]*\n[^\n]*['\"]?{re.escape(target)}['\"]?"
        rf"|['\"]?{re.escape(target)}['\"]?[^\n]*(?:LabelEncoder|get_dummies|OneHotEncoder)",
        preproc_code, re.IGNORECASE
    )
    if not (drop_pattern or encode_pattern):
        return code  # target looks safe

    # Build a guard: save y BEFORE preprocessing, remove it from preprocessing
    guard = (
        f"# --- Auto-fix: extract target BEFORE preprocessing to avoid accidental drop ---\n"
        f"_y_series = df['{target}'].copy()\n"
    )
    # Insert guard right after data loading section ends (after the read_csv block)
    loading_end = code.find('# === SECTION: PREPROCESSING ===')
    if loading_end == -1:
        return code
    code = code[:loading_end] + guard + "\n" + code[loading_end:]

    # Replace y = df[[target]] or y = df[target] in TRAIN TEST SPLIT with _y_series
    code = re.sub(
        rf"y\s*=\s*df\[\[?['\"]?{re.escape(target)}['\"]?\]?\]",
        "y = _y_series",
        code
    )
    return code


def _fix_smote_shape_mismatch(code: str) -> str:
    """
    SMOTE shape mismatch: X_train and y_train have different sample counts.
    This usually happens because X had rows dropped (NaN drop or index reset issues)
    while y did not, or vice-versa.  Fix: force a shared index reset after split.
    """
    if 'fit_resample' not in code:
        return code
    guard = (
        "# --- Auto-fix: align X/y indices after split to prevent SMOTE mismatch ---\n"
        "X_train = X_train.reset_index(drop=True)\n"
        "X_test  = X_test.reset_index(drop=True)\n"
        "y_train = y_train.reset_index(drop=True) if hasattr(y_train, 'reset_index') else y_train\n"
        "y_test  = y_test.reset_index(drop=True)  if hasattr(y_test,  'reset_index') else y_test\n"
    )
    # Insert just before the first smote.fit_resample call
    code = re.sub(
        r'(smote\.fit_resample|SMOTE\(.*?\)\.fit_resample)',
        guard + r'\1',
        code,
        count=1,
        flags=re.DOTALL
    )
    return code


PATTERN_FIXES = [
    (
        r"unexpected keyword argument 'sparse'",
        _fix_sparse_param,
        "sklearn >=1.2 renamed OneHotEncoder(sparse=) to sparse_output=",
        "Replaced sparse= with sparse_output= in all OneHotEncoder calls",
    ),
    (
        r"could not convert string to float",
        _fix_smote_non_numeric,
        "String columns not encoded before SMOTE — X still has object dtype",
        "Added LabelEncoder guard for remaining object columns before SMOTE",
    ),
    (
        r"fillna.*inplace.*pandas|FutureWarning.*inplace",
        _fix_fillna_inplace,
        "pandas 2.x deprecated inplace= on chained fillna",
        "Replaced chained .fillna(inplace=True) with direct assignment",
    ),
    (
        r"not found in axis|KeyError.*drop",
        _fix_target_col_dropped,
        "Target column dropped or encoded before being used as y",
        "Extracted y from raw dataframe before preprocessing to prevent accidental drop",
    ),
    (
        r"inconsistent numbers of samples",
        _fix_smote_shape_mismatch,
        "X_train and y_train have different sample counts going into SMOTE",
        "Added index reset for X_train/X_test/y_train/y_test before SMOTE call",
    ),
]

class DebuggerAgent(BaseAgent):
    agent_name = "DebuggerAgent"
    model = QWEN_CODER
    system_prompt = """You are an expert ML Pipeline Debugger. Your ONLY job is to fix broken
training pipeline code. You analyze error output, identify the exact failing section,
and produce corrected, complete code. You are aware of modern library versions:
- scikit-learn 1.x: OneHotEncoder uses sparse_output= not sparse=
- pandas 2.x: no inplace= on chained indexing; use direct assignment
- SMOTE requires fully numeric X — encode all object columns first
- Use sys.exit(1) for all errors, never bare exit()"""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fix(self, error_output: str, pipeline_code: str, attempt: int,
            problem_spec_dict: dict, model_info: dict, dataset_info: dict,
            schema_dict: dict, error_history: list) -> dict:
        """Analyze error and produce fix.

        Strategy:
          1. Deterministic pattern-based fixes (fastest, highest confidence).
          2. Template-aware JSON-variable fix — if the pipeline is template-based
             and templates are available, ask the LLM for only corrected JSON
             variables and regenerate via fill_template().
          3. Legacy LLM full-script-rewrite fallback.

        Returns:
            dict with: diagnosis, fix_description, corrected_code, confidence,
                      updated_requirements, error_category, escalation_target
        """
        # ── Step 1: deterministic pattern-based fixes ──────────────────
        for error_pattern, fix_fn, diag, fix_desc in PATTERN_FIXES:
            if re.search(error_pattern, error_output, re.IGNORECASE):
                patched = fix_fn(pipeline_code)
                if patched != pipeline_code:
                    diff_lines = list(difflib.unified_diff(
                        pipeline_code.splitlines(keepends=True),
                        patched.splitlines(keepends=True),
                        fromfile='before.py', tofile='after.py', lineterm=''
                    ))
                    return {
                        "diagnosis": diag,
                        "fix_description": fix_desc,
                        "corrected_code": patched,
                        "confidence": "high",
                        "updated_requirements": [],
                        "error_category": "API_CHANGE",
                        "escalation_target": "",
                        "diff": '\n'.join(diff_lines[:100]),
                    }

        error_category = self._classify_error(error_output)

        # ── Step 2: template-aware variable-only fix ───────────────────
        if _TEMPLATES_AVAILABLE and self._is_template_pipeline(pipeline_code):
            return self._fix_template_pipeline(
                error_output=error_output,
                pipeline_code=pipeline_code,
                attempt=attempt,
                error_category=error_category,
                schema_dict=schema_dict,
                dataset_info=dataset_info,
                problem_spec_dict=problem_spec_dict,
                error_history=error_history,
            )

        # ── Step 3: legacy LLM full-script-rewrite ─────────────────────
        return self._fix_legacy(
            error_output=error_output,
            pipeline_code=pipeline_code,
            attempt=attempt,
            error_category=error_category,
            schema_dict=schema_dict,
            dataset_info=dataset_info,
            model_info=model_info,
            problem_spec_dict=problem_spec_dict,
            error_history=error_history,
        )

    # ------------------------------------------------------------------
    # Template-aware fix path
    # ------------------------------------------------------------------
    def _is_template_pipeline(self, code: str) -> bool:
        """Return True if this pipeline was generated from a template."""
        return (
            "# === SECTION: CONSTANTS ===" in code
            and "DATA_URL" in code
            and "MODEL_PATH   = \"trained_model.joblib\"" in code
        )

    def _extract_current_variables(self, code: str) -> dict:
        """Parse the five current template variable values from the pipeline code."""
        variables = {}

        # data_url
        m = re.search(r'DATA_URL\s*=\s*["\']([^"\']*)["\']', code)
        variables["data_url"] = m.group(1) if m else ""

        # target_column
        m = re.search(r'TARGET_COLUMN\s*=\s*["\']([^"\']+)["\']', code)
        variables["target_column"] = m.group(1) if m else ""

        # problem_type
        m = re.search(r'PROBLEM_TYPE\s*=\s*["\']([^"\']+)["\']', code)
        variables["problem_type"] = m.group(1) if m else "classification"

        # model_class — from MODEL TRAINING section: model = ClassName(**...)
        m = re.search(r'model\s*=\s*(\w+)\(\*\*', code)
        variables["model_class"] = m.group(1) if m else "RandomForestClassifier"

        # hyperparams — the dict literal passed to the model constructor
        m = re.search(r'model\s*=\s*\w+\(\*\*({[^}]*})\)', code, re.DOTALL)
        if m:
            try:
                import ast
                variables["hyperparams"] = ast.literal_eval(m.group(1))
            except Exception:
                variables["hyperparams"] = {}
        else:
            variables["hyperparams"] = {}

        return variables

    def _auto_detect_target_column(self, schema_dict: dict) -> str:
        """Pick the best target column from schema: fewest unique values, not an ID column."""
        ID_NAMES = {"id", "ID", "index", "Index", "idx", "row_id", "row_number"}
        columns    = schema_dict.get("columns", [])
        value_counts = schema_dict.get("unique_value_counts", {})
        cardinality  = schema_dict.get("cardinality", {})

        # Prefer whatever is already set as target in schema
        existing_target = schema_dict.get("target_column", "")
        if existing_target and existing_target in columns:
            return existing_target

        # Filter out ID columns
        candidates = [
            col for col in columns
            if col not in ID_NAMES
            and not col.lower().startswith(("id_", "_id"))
        ]
        if not candidates:
            return columns[-1] if columns else ""

        # Sort by ascending unique value count (fewest uniques = most likely label)
        def _unique_count(col):
            if col in value_counts:
                return int(value_counts[col])
            if col in cardinality:
                return int(cardinality[col])
            return 9999

        candidates_sorted = sorted(candidates, key=_unique_count)
        return candidates_sorted[0]

    def _fix_template_pipeline(self, error_output: str, pipeline_code: str,
                                attempt: int, error_category: str,
                                schema_dict: dict, dataset_info: dict,
                                problem_spec_dict: dict, error_history: list) -> dict:
        """Template-aware fix: extract current five variables, patch them, regenerate."""
        current_vars = self._extract_current_variables(pipeline_code)
        corrected_vars = dict(current_vars)

        # --- Special case: MISSING_COLUMN — auto-fix target_column in Python ---
        if error_category == "MISSING_COLUMN" and schema_dict.get("columns"):
            auto_target = self._auto_detect_target_column(schema_dict)
            if auto_target and auto_target != corrected_vars.get("target_column"):
                print(f"  [Auto-fix] MISSING_COLUMN: overriding target_column with '{auto_target}'")
                corrected_vars["target_column"] = auto_target
                diag = f"Column '{corrected_vars.get('target_column', '?')}' not found. Auto-selected '{auto_target}' from schema."
                fix_desc = f"Changed target_column to '{auto_target}' (lowest-cardinality non-ID column from schema)."

                # Regenerate immediately without LLM
                template = self._pick_template(corrected_vars["problem_type"])
                try:
                    corrected_code = fill_template(template, corrected_vars)
                except Exception as e:
                    corrected_code = ""
                    fix_desc += f" (fill_template failed: {e})"

                diff_lines = list(difflib.unified_diff(
                    pipeline_code.splitlines(keepends=True),
                    corrected_code.splitlines(keepends=True),
                    fromfile='before.py', tofile='after.py', lineterm=''
                ))
                return {
                    "diagnosis": diag,
                    "fix_description": fix_desc,
                    "corrected_code": corrected_code,
                    "confidence": "high",
                    "updated_requirements": [],
                    "error_category": error_category,
                    "escalation_target": "",
                    "diff": '\n'.join(diff_lines[:100]),
                }

        # --- General case: ask LLM for corrected JSON variables only ---
        trimmed_error = error_output[-2000:] if len(error_output) > 2000 else error_output
        allowed_models_str = ", ".join(sorted(ALLOWED_MODEL_CLASSES))
        schema_cols = json.dumps(schema_dict.get("columns", []))

        prev_info = ""
        if error_history:
            prev_info = "\nPrevious fix attempts (do NOT repeat same changes):\n"
            for e in error_history[-2:]:
                prev_info += f"  Attempt {e['attempt']}: {e.get('diagnosis', '')} — {e.get('fix', '')}\n"

        prompt = f"""A template-based ML pipeline failed on attempt {attempt}.
Your job is to return ONLY a corrected JSON with the same five configuration keys.
Do NOT write any Python code. Do NOT explain anything.

Current configuration:
  data_url      : "{corrected_vars.get('data_url', '')}"
  target_column : "{corrected_vars.get('target_column', '')}"
  model_class   : "{corrected_vars.get('model_class', '')}"
  hyperparams   : {json.dumps(corrected_vars.get('hyperparams', {}))}
  problem_type  : "{corrected_vars.get('problem_type', '')}"

Error category: {error_category}
Error output (last 2000 chars):
{trimmed_error}

Schema columns available: {schema_cols}
Allowed model classes: {allowed_models_str}{prev_info}

Return ONLY a JSON object with these five keys:
{{
  "data_url"      : "<corrected or same url>",
  "target_column" : "<MUST be from schema columns list above>",
  "model_class"   : "<MUST be from allowed list above>",
  "hyperparams"   : {{"key": "value", ...}},
  "problem_type"  : "classification|regression|nlp|timeseries"
}}"""

        try:
            raw = self._get_json_response(prompt, max_retries=2)
        except Exception as e:
            return self._empty_fix(f"LLM JSON parse failed: {e}", error_category)

        # Merge LLM corrections over current values
        for key in ("data_url", "target_column", "model_class", "hyperparams", "problem_type"):
            if key in raw and raw[key] is not None:
                corrected_vars[key] = raw[key]

        # Validate target_column is in schema
        schema_columns = schema_dict.get("columns", [])
        if schema_columns and corrected_vars.get("target_column") not in schema_columns:
            corrected_vars["target_column"] = self._auto_detect_target_column(schema_dict)

        # Validate model_class
        if corrected_vars.get("model_class") not in ALLOWED_MODEL_CLASSES:
            corrected_vars["model_class"] = current_vars.get("model_class", "RandomForestClassifier")

        # Regenerate pipeline
        template = self._pick_template(corrected_vars["problem_type"])
        try:
            corrected_code = fill_template(template, corrected_vars)
        except Exception as e:
            return self._empty_fix(f"fill_template() failed: {e}", error_category)

        diff_lines = list(difflib.unified_diff(
            pipeline_code.splitlines(keepends=True),
            corrected_code.splitlines(keepends=True),
            fromfile='before.py', tofile='after.py', lineterm=''
        ))

        diag  = f"Template variable correction (category: {error_category})."
        fix_d = (f"Corrected variables: target_column='{corrected_vars['target_column']}', "
                 f"model_class='{corrected_vars['model_class']}', "
                 f"problem_type='{corrected_vars['problem_type']}'.")

        return {
            "diagnosis": diag,
            "fix_description": fix_d,
            "corrected_code": corrected_code,
            "confidence": "medium",
            "updated_requirements": [],
            "error_category": error_category,
            "escalation_target": "DatasetHunterAgent" if error_category == "URL_FAILURE" else "",
            "diff": '\n'.join(diff_lines[:100]),
        }

    @staticmethod
    def _pick_template(problem_type: str) -> str:
        """Return the template string for the given problem type."""
        pt = str(problem_type).lower().strip()
        if pt == "nlp":         return TEMPLATE_NLP
        if pt == "timeseries":  return TEMPLATE_TIMESERIES
        if pt == "regression":  return TEMPLATE_REGRESSION
        return TEMPLATE_CLASSIFICATION

    @staticmethod
    def _empty_fix(reason: str, error_category: str) -> dict:
        """Return an empty fix result with a reason."""
        return {
            "diagnosis": reason,
            "fix_description": "Could not produce a fix.",
            "corrected_code": "",
            "confidence": "low",
            "updated_requirements": [],
            "error_category": error_category,
            "escalation_target": "",
            "diff": "",
        }

    # ------------------------------------------------------------------
    # Legacy full-script-rewrite fix path (non-template pipelines)
    # ------------------------------------------------------------------
    def _fix_legacy(self, error_output: str, pipeline_code: str, attempt: int,
                    error_category: str, schema_dict: dict, dataset_info: dict,
                    model_info: dict, problem_spec_dict: dict, error_history: list) -> dict:
        """Original LLM-rewrites-whole-script approach, kept for backwards compatibility."""
        error_section = self._find_error_section(pipeline_code, error_output)
        trimmed_error = error_output[-3000:] if len(error_output) > 3000 else error_output

        cat_instructions = {
            "URL_FAILURE": "Dataset URL is broken. Replace with a working direct-download URL for a SIMILAR dataset.",
            "MISSING_COLUMN": f"Column name is wrong. Actual columns: {json.dumps(schema_dict.get('columns', []))}. Fix ALL column references.",
            "IMPORT_ERROR": "Package import failed. Use only: pandas, numpy, scikit-learn, joblib, xgboost, lightgbm, imbalanced-learn.",
            "API_CHANGE": "Library API changed. Use sklearn 1.x APIs: sparse_output= not sparse=; pandas 2.x direct assignment not inplace=; encode ALL columns to numeric before SMOTE.",
            "TYPE_ERROR": "TypeError: check for deprecated API arguments (e.g. sparse= → sparse_output=) or wrong data types passed to functions.",
            "SHAPE_MISMATCH": "Shape/dimension mismatch. Check X and y have compatible shapes after preprocessing. Ensure all columns are numeric.",
            "ENCODING_ERROR": "Encoding error. Use encoding='utf-8', errors='replace' in all file operations.",
            "MISSING_FILE": "File not found. Ensure dataset downloads before reading. Use correct filename.",
            "SYNTAX_ERROR": "Python syntax error. Fix syntax issues.",
            "TIMEOUT": "Pipeline stalled. Add print() statements. Reduce dataset if too large.",
            "UNKNOWN": "Analyze carefully. Check for deprecated API arguments, non-numeric columns before SMOTE, and wrong column names.",
        }
        specific = cat_instructions.get(error_category, cat_instructions["UNKNOWN"])

        escalation = ""
        if error_category == "URL_FAILURE":
            escalation = "DatasetHunterAgent"
        elif error_category == "MISSING_COLUMN" and schema_dict.get("columns"):
            escalation = ""
        elif error_category == "MISSING_COLUMN":
            escalation = "SchemaInspectorAgent"

        prev_diffs = ""
        if error_history:
            parts = []
            for e in error_history[-3:]:
                if e.get("diff"):
                    parts.append(f"--- Attempt {e['attempt']} ({e.get('error_category','?')}) ---\n{e['diff']}")
            if parts:
                prev_diffs = "\n\nPREVIOUS FIXES (do NOT repeat — they failed):\n" + "\n".join(parts)

        section_info = f"\nERROR LOCATION: {error_section}" if error_section else ""

        prompt = f"""Debug this failed ML pipeline (attempt {attempt}).

Error Category: {error_category}
INSTRUCTION: {specific}{section_info}

=== CONTEXT (DO NOT CHANGE MODEL OR DATASET) ===
Problem: {problem_spec_dict.get('problem_statement', '')}
Type: {problem_spec_dict.get('problem_type', '')}
Model: {model_info.get('name', 'Unknown')}
Library: {model_info.get('library', 'sklearn')}
Dataset: {dataset_info.get('name', 'Unknown')}
Target: {dataset_info.get('target_column', schema_dict.get('target_column', 'label'))}
Schema Columns: {json.dumps(schema_dict.get('columns', []))}
==={prev_diffs}

CURRENT CODE:
```python
{pipeline_code}
```

ERROR OUTPUT:
```
{trimmed_error}
```

RULES:
1. Return COMPLETE corrected script
2. Keep ALL section headers
3. Use EXACT model: {model_info.get('name', 'Unknown')}
4. NEVER use requests library
5. Flat linear script only — NO functions/classes
6. ALWAYS use encoding='utf-8', on_bad_lines='skip'
7. Use sys.exit(1) for errors, never bare exit()

Return format:
DIAGNOSIS: <one-line root cause>
FIX: <one-line what you changed>
CONFIDENCE: high|medium|low
REQUIREMENTS: <comma-separated pip packages>

```python
<complete corrected script>
```"""

        response = self._call_llm(prompt, expect_json=False)

        diagnosis = ""
        fix_desc = ""
        confidence = "medium"

        m = re.search(r'DIAGNOSIS:\s*(.+)', response)
        if m: diagnosis = m.group(1).strip()
        m = re.search(r'FIX:\s*(.+)', response)
        if m: fix_desc = m.group(1).strip()
        m = re.search(r'CONFIDENCE:\s*(high|medium|low)', response, re.IGNORECASE)
        if m: confidence = m.group(1).lower()

        code_blocks = re.findall(r'```python\s+(.*?)\s+```', response, re.DOTALL | re.IGNORECASE)
        corrected = code_blocks[0].strip() if code_blocks else ""

        updated_reqs = []
        m = re.search(r'REQUIREMENTS:\s*(.+)', response)
        if m: updated_reqs = [r.strip() for r in m.group(1).split(',') if r.strip()]

        diff_lines = list(difflib.unified_diff(
            pipeline_code.splitlines(keepends=True),
            corrected.splitlines(keepends=True),
            fromfile='before.py', tofile='after.py', lineterm=''
        ))
        diff_text = '\n'.join(diff_lines[:100])

        return {
            "diagnosis": diagnosis,
            "fix_description": fix_desc,
            "corrected_code": corrected,
            "confidence": confidence,
            "updated_requirements": updated_reqs,
            "error_category": error_category,
            "escalation_target": escalation,
            "diff": diff_text,
        }

    def _classify_error(self, error_output):
        lower = error_output.lower()
        if any(x in lower for x in ['404','urlopen','urlerror','httperror','urlretrieve']): return "URL_FAILURE"
        # KeyError from pandas drop() when column was already removed
        if any(x in lower for x in ['keyerror','not in index','not found in axis']): return "MISSING_COLUMN"
        if 'modulenotfounderror' in lower or 'no module named' in lower: return "IMPORT_ERROR"
        if 'unexpected keyword argument' in lower or 'got an unexpected' in lower: return "API_CHANGE"
        # SMOTE/sklearn shape mismatch — X and y sample counts differ
        if 'inconsistent numbers of samples' in lower: return "SHAPE_MISMATCH"
        if 'typeerror' in lower: return "TYPE_ERROR"
        if any(x in lower for x in ['could not convert string','non-numeric']): return "TYPE_ERROR"
        if any(x in lower for x in ['valueerror']): return "SHAPE_MISMATCH"
        if any(x in lower for x in ['shape mismatch','incompatible','could not broadcast']): return "SHAPE_MISMATCH"
        if any(x in lower for x in ['charmap','encoding','codec']): return "ENCODING_ERROR"
        if 'filenotfounderror' in lower: return "MISSING_FILE"
        if 'syntaxerror' in lower: return "SYNTAX_ERROR"
        if 'timeout' in lower or 'no output for' in lower: return "TIMEOUT"
        return "UNKNOWN"

    def _find_error_section(self, code, error_output):
        m = re.search(r'line (\d+)', error_output)
        if not m: return None
        err_line = int(m.group(1))
        lines = code.split('\n')
        sections = []
        for i, line in enumerate(lines, 1):
            if '# === SECTION:' in line:
                sections.append((line.strip(), i))
        if not sections: return None
        current = sections[0][0]
        for header, start in sections:
            if start <= err_line: current = header
            else: break
        return current
