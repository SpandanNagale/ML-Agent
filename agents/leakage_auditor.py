"""
Agent 4.5: LeakageAuditorAgent — gemma4
Runs after PreprocessingPlannerAgent and before ModelSelectorAgent. Creates its
own train/test split of the dataset and runs five deterministic statistical
checks (auditor/checks.py) — no LLM, no network calls. Any CRITICAL finding
sets the pipeline's audit_verdict to "blocked", which halts the orchestrator
until a human explicitly approves continuing.

The LLM's only role here is rewriting each finding's explanation as reader
-friendly prose for the report; if that call fails, the deterministic
explanation each check already produced is used instead, so the evidence and
verdict are never dependent on the LLM.
"""
import json
import os
from datetime import datetime

import pandas as pd
from sklearn.model_selection import train_test_split

from agents.base_agent import BaseAgent, GEMMA4
from auditor.checks import (
    adversarial_validation,
    near_duplicate_rows,
    single_feature_sweep,
    target_correlation_scan,
    temporal_split_check,
)
from auditor.config import load_config
from auditor.finding import Finding

CHECKS = [
    adversarial_validation,
    single_feature_sweep,
    near_duplicate_rows,
    temporal_split_check,
    target_correlation_scan,
]


class LeakageAuditorAgent(BaseAgent):
    agent_name = "LeakageAuditorAgent"
    model = GEMMA4
    system_prompt = (
        "You are a Leakage Audit Reporter. You are given the raw, already-computed evidence "
        "from deterministic statistical leakage checks and must rewrite each finding's explanation "
        "as short, plain-English prose describing what it means for the reported model performance. "
        "You do not recompute anything, and you must not change any numbers or severities."
    )

    def audit(self, problem_spec, dataset_schema, dataset_path: str,
              config_path: str = "auditor.yaml", output_dir: str = "outputs") -> dict:
        """Run all five leakage checks and return {findings, verdict, report_path, findings_path}."""
        config = load_config(config_path)

        if not dataset_path or not os.path.exists(dataset_path):
            findings = [Finding(
                severity="warn", check_name="leakage_audit_setup", evidence={},
                explanation=f"Dataset file not found at '{dataset_path}'; leakage checks were skipped.",
            )]
            return self._finalize(findings, output_dir)

        df = pd.read_csv(
            dataset_path,
            encoding=dataset_schema.encoding or "utf-8",
            sep=dataset_schema.separator or ",",
            on_bad_lines="skip",
        )

        target = dataset_schema.target_column
        if not target or target not in df.columns:
            findings = [Finding(
                severity="warn", check_name="leakage_audit_setup", evidence={},
                explanation="No valid target column was available; leakage checks were skipped.",
            )]
            return self._finalize(findings, output_dir)

        df = df.dropna(subset=[target])
        X = df.drop(columns=[target])
        y = df[target]

        problem_type = "regression" if (
            pd.api.types.is_numeric_dtype(y) and y.nunique() > 20 and problem_spec.problem_type == "regression"
        ) else "classification"

        stratify = y if problem_type == "classification" and y.value_counts().min() >= 2 else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=config.get("test_size", 0.2),
                random_state=config.get("random_state", 42), stratify=stratify,
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=config.get("test_size", 0.2),
                random_state=config.get("random_state", 42),
            )

        meta = {
            "problem_type": problem_type,
            "primary_metric": problem_spec.primary_metric,
            "config": config,
            "is_temporal_split": False,
        }

        print("\n[Stage 4.5] LeakageAuditorAgent running deterministic checks...")
        findings = []
        for check_fn in CHECKS:
            try:
                finding = check_fn(X_train, X_test, y_train, y_test, meta)
            except Exception as e:
                finding = Finding(
                    severity="warn", check_name=check_fn.__name__, evidence={"error": str(e)},
                    explanation=f"Check could not run: {e}",
                )
            findings.append(finding)
            print(f"  [{finding.severity.upper()}] {finding.check_name}")

        findings = self._narrate(findings)
        return self._finalize(findings, output_dir)

    def _narrate(self, findings: list) -> list:
        """Ask the LLM to rewrite explanations as report prose. Evidence/severity are
        already final; on any failure, keep each check's own deterministic explanation."""
        try:
            prompt = (
                "Rewrite each finding's `explanation` as a short, plain-English paragraph suitable "
                "for a report read by someone who isn't a statistician. Do not change any numbers, "
                "feature names, or severities — only the prose.\n\n"
                f"Findings:\n{json.dumps([f.to_dict() for f in findings], indent=2)}\n\n"
                'Respond as JSON: {"narratives": {"<check_name>": "<paragraph>"}}'
            )
            response = self._get_json_response(prompt)
            narratives = response.get("narratives", {})
            for f in findings:
                text = narratives.get(f.check_name, "")
                if isinstance(text, str) and text.strip():
                    f.explanation = text.strip()
        except Exception as e:
            print(f"  [LeakageAuditorAgent] LLM narration unavailable ({e}); using deterministic explanations.")
        return findings

    def _finalize(self, findings: list, output_dir: str) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        verdict = self._verdict(findings)
        report_path = self._write_report(findings, verdict, output_dir)
        findings_path = self._persist_findings(findings, verdict, output_dir)
        return {
            "findings": [f.to_dict() for f in findings],
            "verdict": verdict,
            "report_path": report_path,
            "findings_path": findings_path,
        }

    @staticmethod
    def _verdict(findings: list) -> str:
        severities = {f.severity for f in findings}
        if "critical" in severities:
            return "blocked"
        if "warn" in severities:
            return "warn"
        return "clean"

    def _write_report(self, findings: list, verdict: str, output_dir: str) -> str:
        lines = ["# Leakage Audit Report", "", f"**Verdict: {verdict.upper()}**", ""]
        for f in findings:
            lines.append(f"## {f.check_name} — {f.severity.upper()}")
            lines.append("")
            lines.append(f.explanation)
            lines.append("")
            if f.evidence:
                lines.append("| Key | Value |")
                lines.append("|---|---|")
                for k, v in f.evidence.items():
                    lines.append(f"| {k} | {v} |")
                lines.append("")
        path = os.path.join(output_dir, "leakage_report.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        return path

    def _persist_findings(self, findings: list, verdict: str, output_dir: str) -> str:
        # This repo has no SQLite checkpoint store — findings are persisted as JSON
        # alongside the other run artifacts in outputs/, same pattern as metadata_<ts>.json.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(output_dir, f"leakage_findings_{timestamp}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"verdict": verdict, "findings": [f.to_dict() for f in findings]}, fh, indent=2)
        return path
