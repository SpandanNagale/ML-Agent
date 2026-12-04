"""
pipeline_templates.py
Four hardcoded, proven Python pipeline templates for the ML Pipeline Agent.

Placeholders (filled by template_filler.py via str.replace):
  __DATA_URL__       — direct download URL for the dataset CSV
  __TARGET_COLUMN__  — exact column name to predict
  __MODEL_CLASS__    — e.g. RandomForestClassifier
  __HYPERPARAMS__    — Python dict literal, e.g. {"n_estimators": 100}
  __PROBLEM_TYPE__   — "classification" | "regression" | "nlp" | "timeseries"
"""

# =============================================================================
# CLASSIFICATION TEMPLATE
# =============================================================================
TEMPLATE_CLASSIFICATION = '''# === SECTION: IMPORTS ===
import sys
import os
import ssl
import urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Optional — only imported if the model class needs it
try:
    from xgboost import XGBClassifier
except ImportError:
    pass

ssl._create_default_https_context = ssl._create_unverified_context

print("Imports loaded.")

# === SECTION: CONSTANTS ===
DATA_URL     = "__DATA_URL__"
DATA_FILE    = "dataset.csv"
MODEL_PATH   = "trained_model.joblib"
# Raw-row inference: joblib.load(INFERENCE_PATH) -> {"pipeline", "target_encoder"};
# labels = target_encoder.inverse_transform(pipeline.predict(raw_df)) if target_encoder else pipeline.predict(raw_df)
INFERENCE_PATH = "inference_pipeline.joblib"
TARGET_COLUMN = "__TARGET_COLUMN__"
PROBLEM_TYPE  = "__PROBLEM_TYPE__"

# === SECTION: DATA DOWNLOAD ===
print("Checking dataset...")
if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATA_URL} ...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Download complete.")
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        sys.exit(1)
else:
    print(f"Dataset already present: {DATA_FILE}")

# === SECTION: DATA LOADING ===
print("Loading dataset...")
df = None
try:
    df = pd.read_csv(DATA_FILE, encoding="utf-8", on_bad_lines="skip")
    print(f"Loaded with utf-8. Shape: {df.shape}")
except Exception:
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin-1", on_bad_lines="skip")
        print(f"Loaded with latin-1. Shape: {df.shape}")
    except Exception:
        try:
            df = pd.read_csv(DATA_FILE, sep="\\t", encoding="utf-8", on_bad_lines="skip")
            print(f"Loaded with tab separator. Shape: {df.shape}")
        except Exception as e:
            print(f"ERROR: Could not load dataset: {e}")
            sys.exit(1)

if df is None or df.empty:
    print("ERROR: Dataset is empty after loading.")
    sys.exit(1)

# === SECTION: PREPROCESSING ===
print("Preprocessing data...")

# (a) Drop columns where null percentage exceeds 60%
null_pct = df.isnull().mean()
cols_to_drop = null_pct[null_pct > 0.60].index.tolist()
if cols_to_drop:
    print(f"  Dropping high-null columns (>60%): {cols_to_drop}")
    df = df.drop(columns=cols_to_drop)

# (b) Drop rows with a missing target
before_drop = len(df)
df = df.dropna(subset=[TARGET_COLUMN])
print(f"  Dropped {before_drop - len(df)} rows with missing target.")

# (c) Split features: numeric vs everything else (str/object/category/bool)
feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_cols if c not in numeric_cols]

# (d) Imputation + encoding as one fitted object, reused for raw-row inference.
#     Numeric nulls -> median, categorical nulls -> mode, categories -> ordinal
#     codes; categories unseen during training encode as -1.
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_cols),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ]), categorical_cols),
])

# (e) For classification: LabelEncoder on target column (decoded at inference)
target_encoder = None
if PROBLEM_TYPE == "classification":
    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        target_encoder = LabelEncoder()
        df[TARGET_COLUMN] = target_encoder.fit_transform(df[TARGET_COLUMN].astype(str))

# (f) Report shape after preprocessing
print(f"  Rows after preprocessing: {df.shape[0]}, Columns: {df.shape[1]}")

if df.shape[0] < 10:
    print("ERROR: Too few rows after preprocessing. Cannot train.")
    sys.exit(1)

# === SECTION: TRAIN TEST SPLIT ===
print("Splitting data...")

# Large-dataset guard
if len(df) > 100000:
    print(f"  WARNING: Large dataset ({len(df)} rows). Sampling down to 50000 rows.")
    df = df.sample(n=50000, random_state=42).reset_index(drop=True)

X = df[feature_cols]
y = df[TARGET_COLUMN]

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Preprocessing statistics come from training rows only
X_train = preprocessor.fit_transform(X_train_raw)
X_test = preprocessor.transform(X_test_raw)
print(f"  Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# === SECTION: MODEL TRAINING ===
print("Training started...")
model = __MODEL_CLASS__(**__HYPERPARAMS__)
model.fit(X_train, y_train)
print("Training complete!")

# === SECTION: EVALUATION ===
print("Evaluating model...")
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\\nClassification Report:")
print(classification_report(y_test, y_pred))

# === SECTION: SAVE MODEL ===
print(f"Saving model to {MODEL_PATH} ...")
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")
joblib.dump({"pipeline": Pipeline([("preprocess", preprocessor), ("model", model)]),
             "target_encoder": target_encoder}, INFERENCE_PATH)
print(f"Inference pipeline saved: {INFERENCE_PATH}")

# Validation probe: load back and predict on dummy row, then on raw rows
try:
    _loaded = joblib.load(MODEL_PATH)
    _n_features = X_train.shape[1]
    _dummy = np.zeros((1, _n_features))
    _loaded.predict(_dummy)
    _bundle = joblib.load(INFERENCE_PATH)
    _bundle["pipeline"].predict(X_test_raw.head(5))
    print("Model validation passed!")
except Exception as e:
    print(f"ERROR: Model validation failed: {e}")
    sys.exit(1)
'''


# =============================================================================
# REGRESSION TEMPLATE
# =============================================================================
TEMPLATE_REGRESSION = '''# === SECTION: IMPORTS ===
import sys
import os
import ssl
import urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

# Optional — only imported if the model class needs it
try:
    from xgboost import XGBRegressor
except ImportError:
    pass

ssl._create_default_https_context = ssl._create_unverified_context

print("Imports loaded.")

# === SECTION: CONSTANTS ===
DATA_URL     = "__DATA_URL__"
DATA_FILE    = "dataset.csv"
MODEL_PATH   = "trained_model.joblib"
# Raw-row inference: joblib.load(INFERENCE_PATH)["pipeline"].predict(raw_df)
# ("target_encoder" is always None for regression)
INFERENCE_PATH = "inference_pipeline.joblib"
TARGET_COLUMN = "__TARGET_COLUMN__"
PROBLEM_TYPE  = "__PROBLEM_TYPE__"

# === SECTION: DATA DOWNLOAD ===
print("Checking dataset...")
if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATA_URL} ...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Download complete.")
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        sys.exit(1)
else:
    print(f"Dataset already present: {DATA_FILE}")

# === SECTION: DATA LOADING ===
print("Loading dataset...")
df = None
try:
    df = pd.read_csv(DATA_FILE, encoding="utf-8", on_bad_lines="skip")
    print(f"Loaded with utf-8. Shape: {df.shape}")
except Exception:
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin-1", on_bad_lines="skip")
        print(f"Loaded with latin-1. Shape: {df.shape}")
    except Exception:
        try:
            df = pd.read_csv(DATA_FILE, sep="\\t", encoding="utf-8", on_bad_lines="skip")
            print(f"Loaded with tab separator. Shape: {df.shape}")
        except Exception as e:
            print(f"ERROR: Could not load dataset: {e}")
            sys.exit(1)

if df is None or df.empty:
    print("ERROR: Dataset is empty after loading.")
    sys.exit(1)

# === SECTION: PREPROCESSING ===
print("Preprocessing data...")

# (a) Drop columns where null percentage exceeds 60%
null_pct = df.isnull().mean()
cols_to_drop = null_pct[null_pct > 0.60].index.tolist()
if cols_to_drop:
    print(f"  Dropping high-null columns (>60%): {cols_to_drop}")
    df = df.drop(columns=cols_to_drop)

# (b) Drop rows with a missing target
before_drop = len(df)
df = df.dropna(subset=[TARGET_COLUMN])
print(f"  Dropped {before_drop - len(df)} rows with missing target.")

# (c) Split features: numeric vs everything else (str/object/category/bool)
feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_cols if c not in numeric_cols]

# (d) Imputation + encoding as one fitted object, reused for raw-row inference.
#     Numeric nulls -> median, categorical nulls -> mode, categories -> ordinal
#     codes; categories unseen during training encode as -1.
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_cols),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ]), categorical_cols),
])

# (f) Report shape after preprocessing
print(f"  Rows after preprocessing: {df.shape[0]}, Columns: {df.shape[1]}")

if df.shape[0] < 10:
    print("ERROR: Too few rows after preprocessing. Cannot train.")
    sys.exit(1)

# === SECTION: TRAIN TEST SPLIT ===
print("Splitting data...")

# Large-dataset guard
if len(df) > 100000:
    print(f"  WARNING: Large dataset ({len(df)} rows). Sampling down to 50000 rows.")
    df = df.sample(n=50000, random_state=42).reset_index(drop=True)

X = df[feature_cols]
y = df[TARGET_COLUMN]

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Preprocessing statistics come from training rows only
X_train = preprocessor.fit_transform(X_train_raw)
X_test = preprocessor.transform(X_test_raw)
print(f"  Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# === SECTION: MODEL TRAINING ===
print("Training started...")
model = __MODEL_CLASS__(**__HYPERPARAMS__)
model.fit(X_train, y_train)
print("Training complete!")

# === SECTION: EVALUATION ===
print("Evaluating model...")
y_pred = model.predict(X_test)
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.4f}")

# === SECTION: SAVE MODEL ===
print(f"Saving model to {MODEL_PATH} ...")
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")
joblib.dump({"pipeline": Pipeline([("preprocess", preprocessor), ("model", model)]),
             "target_encoder": None}, INFERENCE_PATH)
print(f"Inference pipeline saved: {INFERENCE_PATH}")

# Validation probe: load back and predict on dummy row, then on raw rows
try:
    _loaded = joblib.load(MODEL_PATH)
    _n_features = X_train.shape[1]
    _dummy = np.zeros((1, _n_features))
    _loaded.predict(_dummy)
    _bundle = joblib.load(INFERENCE_PATH)
    _bundle["pipeline"].predict(X_test_raw.head(5))
    print("Model validation passed!")
except Exception as e:
    print(f"ERROR: Model validation failed: {e}")
    sys.exit(1)
'''


# =============================================================================
# NLP TEMPLATE (Classification + TF-IDF auto-detection)
# =============================================================================
TEMPLATE_NLP = '''# === SECTION: IMPORTS ===
import sys
import os
import ssl
import urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Optional — only imported if the model class needs it
try:
    from xgboost import XGBClassifier
except ImportError:
    pass

ssl._create_default_https_context = ssl._create_unverified_context

print("Imports loaded.")

# === SECTION: CONSTANTS ===
DATA_URL     = "__DATA_URL__"
DATA_FILE    = "dataset.csv"
MODEL_PATH   = "trained_model.joblib"
TARGET_COLUMN = "__TARGET_COLUMN__"
PROBLEM_TYPE  = "__PROBLEM_TYPE__"

# === SECTION: DATA DOWNLOAD ===
print("Checking dataset...")
if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATA_URL} ...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Download complete.")
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        sys.exit(1)
else:
    print(f"Dataset already present: {DATA_FILE}")

# === SECTION: DATA LOADING ===
print("Loading dataset...")
df = None
try:
    df = pd.read_csv(DATA_FILE, encoding="utf-8", on_bad_lines="skip")
    print(f"Loaded with utf-8. Shape: {df.shape}")
except Exception:
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin-1", on_bad_lines="skip")
        print(f"Loaded with latin-1. Shape: {df.shape}")
    except Exception:
        try:
            df = pd.read_csv(DATA_FILE, sep="\\t", encoding="utf-8", on_bad_lines="skip")
            print(f"Loaded with tab separator. Shape: {df.shape}")
        except Exception as e:
            print(f"ERROR: Could not load dataset: {e}")
            sys.exit(1)

if df is None or df.empty:
    print("ERROR: Dataset is empty after loading.")
    sys.exit(1)

# === SECTION: TF-IDF VECTORIZATION ===
print("Auto-detecting text column for TF-IDF...")
_text_col = None
_max_avg_len = 0
for _col in df.select_dtypes(include=["object"]).columns:
    if _col == TARGET_COLUMN:
        continue
    _avg_len = df[_col].dropna().astype(str).apply(len).mean()
    if _avg_len > _max_avg_len:
        _max_avg_len = _avg_len
        _text_col = _col

if _text_col is None:
    print("WARNING: No text column detected. Proceeding without TF-IDF.")
else:
    print(f"  Text column detected: '{_text_col}' (avg length: {_max_avg_len:.1f})")
    df[_text_col] = df[_text_col].fillna("").astype(str)
    _tfidf = TfidfVectorizer(max_features=5000)
    _tfidf_matrix = _tfidf.fit_transform(df[_text_col])
    _tfidf_cols = [f"tfidf_{i}" for i in range(_tfidf_matrix.shape[1])]
    _tfidf_df = pd.DataFrame(_tfidf_matrix.toarray(), columns=_tfidf_cols, index=df.index)
    df = df.drop(columns=[_text_col])
    df = pd.concat([df, _tfidf_df], axis=1)
    print(f"  TF-IDF applied. New shape: {df.shape}")

# === SECTION: PREPROCESSING ===
print("Preprocessing data...")

# (a) Drop columns where null percentage exceeds 60%
null_pct = df.isnull().mean()
cols_to_drop = null_pct[null_pct > 0.60].index.tolist()
if cols_to_drop:
    print(f"  Dropping high-null columns (>60%): {cols_to_drop}")
    df = df.drop(columns=cols_to_drop)

# (b) Auto-detect numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COLUMN in numeric_cols:
    numeric_cols.remove(TARGET_COLUMN)

# (c) Auto-detect categorical columns (exclude target)
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
if TARGET_COLUMN in categorical_cols:
    categorical_cols.remove(TARGET_COLUMN)

# (d) Fill numeric nulls with median
for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# (e) Fill categorical nulls with mode
for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()
        if len(mode_val) > 0:
            df[col] = df[col].fillna(mode_val[0])

# (f) Apply LabelEncoder to each categorical column individually
_le = LabelEncoder()
for col in categorical_cols:
    df[col] = _le.fit_transform(df[col].astype(str))

# (g) For classification: LabelEncoder on target column too
if PROBLEM_TYPE in ("classification", "nlp"):
    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        df[TARGET_COLUMN] = _le.fit_transform(df[TARGET_COLUMN].astype(str))

# (h) Drop any remaining NaN rows
before_drop = len(df)
df = df.dropna()
print(f"  Dropped {before_drop - len(df)} rows with remaining NaNs.")

# (i) Report shape after preprocessing
print(f"  Rows after preprocessing: {df.shape[0]}, Columns: {df.shape[1]}")

if df.shape[0] < 10:
    print("ERROR: Too few rows after preprocessing. Cannot train.")
    sys.exit(1)

# === SECTION: TRAIN TEST SPLIT ===
print("Splitting data...")

# Large-dataset guard
if len(df) > 100000:
    print(f"  WARNING: Large dataset ({len(df)} rows). Sampling down to 50000 rows.")
    df = df.sample(n=50000, random_state=42).reset_index(drop=True)

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# === SECTION: MODEL TRAINING ===
print("Training started...")
model = __MODEL_CLASS__(**__HYPERPARAMS__)
model.fit(X_train, y_train)
print("Training complete!")

# === SECTION: EVALUATION ===
print("Evaluating model...")
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\\nClassification Report:")
print(classification_report(y_test, y_pred))

# === SECTION: SAVE MODEL ===
print(f"Saving model to {MODEL_PATH} ...")
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")

# Validation probe: load back and predict on dummy row
try:
    _loaded = joblib.load(MODEL_PATH)
    _n_features = X_train.shape[1]
    _dummy = np.zeros((1, _n_features))
    _loaded.predict(_dummy)
    print("Model validation passed!")
except Exception as e:
    print(f"ERROR: Model validation failed: {e}")
    sys.exit(1)
'''


# =============================================================================
# TIMESERIES TEMPLATE (Regression + lag features)
# =============================================================================
TEMPLATE_TIMESERIES = '''# === SECTION: IMPORTS ===
import sys
import os
import ssl
import urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

# Optional — only imported if the model class needs it
try:
    from xgboost import XGBRegressor
except ImportError:
    pass

ssl._create_default_https_context = ssl._create_unverified_context

print("Imports loaded.")

# === SECTION: CONSTANTS ===
DATA_URL     = "__DATA_URL__"
DATA_FILE    = "dataset.csv"
MODEL_PATH   = "trained_model.joblib"
TARGET_COLUMN = "__TARGET_COLUMN__"
PROBLEM_TYPE  = "__PROBLEM_TYPE__"

# === SECTION: DATA DOWNLOAD ===
print("Checking dataset...")
if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATA_URL} ...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Download complete.")
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        sys.exit(1)
else:
    print(f"Dataset already present: {DATA_FILE}")

# === SECTION: DATA LOADING ===
print("Loading dataset...")
df = None
try:
    df = pd.read_csv(DATA_FILE, encoding="utf-8", on_bad_lines="skip")
    print(f"Loaded with utf-8. Shape: {df.shape}")
except Exception:
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin-1", on_bad_lines="skip")
        print(f"Loaded with latin-1. Shape: {df.shape}")
    except Exception:
        try:
            df = pd.read_csv(DATA_FILE, sep="\\t", encoding="utf-8", on_bad_lines="skip")
            print(f"Loaded with tab separator. Shape: {df.shape}")
        except Exception as e:
            print(f"ERROR: Could not load dataset: {e}")
            sys.exit(1)

if df is None or df.empty:
    print("ERROR: Dataset is empty after loading.")
    sys.exit(1)

# === SECTION: LAG FEATURE GENERATION ===
print("Generating lag features for time series...")
if TARGET_COLUMN not in df.columns:
    print(f"ERROR: Target column '{TARGET_COLUMN}' not found in dataset.")
    sys.exit(1)

for _lag in [1, 2, 3, 7]:
    df[f"lag_{_lag}"] = df[TARGET_COLUMN].shift(_lag)

_before_lag_drop = len(df)
df = df.dropna()  # Drop NaN rows created by lagging
print(f"  Dropped {_before_lag_drop - len(df)} rows after lag generation (NaN from shift).")
print(f"  Shape after lag features: {df.shape}")

# === SECTION: PREPROCESSING ===
print("Preprocessing data...")

# (a) Drop columns where null percentage exceeds 60%
null_pct = df.isnull().mean()
cols_to_drop = null_pct[null_pct > 0.60].index.tolist()
if cols_to_drop:
    print(f"  Dropping high-null columns (>60%): {cols_to_drop}")
    df = df.drop(columns=cols_to_drop)

# (b) Auto-detect numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COLUMN in numeric_cols:
    numeric_cols.remove(TARGET_COLUMN)

# (c) Auto-detect categorical columns (exclude target)
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
if TARGET_COLUMN in categorical_cols:
    categorical_cols.remove(TARGET_COLUMN)

# (d) Fill numeric nulls with median
for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# (e) Fill categorical nulls with mode
for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()
        if len(mode_val) > 0:
            df[col] = df[col].fillna(mode_val[0])

# (f) Apply LabelEncoder to each categorical column individually
_le = LabelEncoder()
for col in categorical_cols:
    df[col] = _le.fit_transform(df[col].astype(str))

# (h) Drop any remaining NaN rows
before_drop = len(df)
df = df.dropna()
print(f"  Dropped {before_drop - len(df)} rows with remaining NaNs.")

# (i) Report shape after preprocessing
print(f"  Rows after preprocessing: {df.shape[0]}, Columns: {df.shape[1]}")

if df.shape[0] < 10:
    print("ERROR: Too few rows after preprocessing. Cannot train.")
    sys.exit(1)

# === SECTION: TRAIN TEST SPLIT ===
print("Splitting data...")

# Large-dataset guard
if len(df) > 100000:
    print(f"  WARNING: Large dataset ({len(df)} rows). Sampling down to 50000 rows.")
    df = df.sample(n=50000, random_state=42).reset_index(drop=True)

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# === SECTION: MODEL TRAINING ===
print("Training started...")
model = __MODEL_CLASS__(**__HYPERPARAMS__)
model.fit(X_train, y_train)
print("Training complete!")

# === SECTION: EVALUATION ===
print("Evaluating model...")
y_pred = model.predict(X_test)
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.4f}")

# === SECTION: SAVE MODEL ===
print(f"Saving model to {MODEL_PATH} ...")
joblib.dump(model, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")

# Validation probe: load back and predict on dummy row
try:
    _loaded = joblib.load(MODEL_PATH)
    _n_features = X_train.shape[1]
    _dummy = np.zeros((1, _n_features))
    _loaded.predict(_dummy)
    print("Model validation passed!")
except Exception as e:
    print(f"ERROR: Model validation failed: {e}")
    sys.exit(1)
'''
