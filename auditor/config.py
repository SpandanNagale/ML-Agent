"""
Loads auditor.yaml — thresholds for LeakageAuditorAgent's checks.
Missing keys fall back to DEFAULT_CONFIG so a partial or absent auditor.yaml
never breaks the audit stage.
"""
import os
import yaml

DEFAULT_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "adversarial_validation": {
        "warn_auc": 0.60,
        "critical_auc": 0.75,
        "cv_folds": 5,
    },
    "single_feature_sweep": {
        "tolerance": 0.02,
        "min_score": 0.9,
        "max_columns": 200,
    },
    "near_duplicate_rows": {
        "jaccard_threshold": 0.95,
        "minhash_permutations": 64,
    },
    "temporal_split_check": {
        "critical_gap": 0.05,
    },
    "target_correlation_scan": {
        "critical_threshold": 0.95,
        "suspicious_name_regex": r"target|label|outcome|score|result|is_|_flag|y_true|prediction",
    },
}


def load_config(path: str = "auditor.yaml") -> dict:
    """Load auditor.yaml, merging over DEFAULT_CONFIG so partial files are fine."""
    config = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        for key, value in user_config.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    return config
