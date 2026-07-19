"""
Agent 9: ReportAgent — gemma4
Summarizes the entire pipeline run for the user.
"""
import os
from agents.base_agent import BaseAgent, GEMMA4
from models.pipeline_state import PipelineState

class ReportAgent(BaseAgent):
    agent_name = "ReportAgent"
    model = GEMMA4
    system_prompt = """You are an expert ML Pipeline Reporter. You produce clear, human-readable 
summaries of completed ML pipeline runs. You highlight what worked, what didn't, and what 
the user should know. You flag warnings when appropriate."""

    def generate_report(self, state: PipelineState) -> str:
        """Generate a human-readable summary of the pipeline run."""
        exec_result = state.execution_result
        schema = state.dataset_schema
        spec = state.problem_spec
        model_info = state.model_selection.get("primary_model", {})
        preproc = state.preprocessing_plan

        prompt = f"""Generate a clear, human-readable summary of this ML pipeline run.

=== PROBLEM ===
Statement: {spec.problem_statement}
Type: {spec.problem_type}
Domain: {spec.domain}
Primary Metric: {spec.primary_metric}

=== DATASET ===
Name: {state.selected_dataset.get('name', 'Unknown')}
Source: {state.selected_dataset.get('source', 'Unknown')}
Total Rows: {schema.total_rows}
Columns: {len(schema.columns)}
Target Column: {schema.target_column}
User Provided: {state.user_provided_dataset}

=== PREPROCESSING ===
Columns Dropped: {preproc.get('columns_to_drop', [])}
Encoding: {preproc.get('encoding_plan', {})}
Imbalance Handling: {preproc.get('class_imbalance_handling', 'none')}

=== MODEL ===
Model: {model_info.get('name', 'Unknown')}
Library: {model_info.get('library', 'Unknown')}
Hyperparameters: {model_info.get('hyperparameters', {})}
Justification: {model_info.get('justification', '')}

=== RESULTS ===
Success: {exec_result.success}
Accuracy: {exec_result.accuracy or 'N/A'}
Model Files: {[os.path.basename(f) for f in exec_result.model_files] if exec_result.model_files else []}
Validation Checks: {exec_result.checks}
Fix Attempts Required: {state.fix_attempts}

=== INSTRUCTIONS ===
Generate a report with these sections:
1. **Summary** — What was built and the key result (2-3 sentences)
2. **Dataset** — What data was used and its characteristics
3. **Preprocessing** — What transformations were applied and why
4. **Model & Performance** — What model was trained and how it performed
5. **Output Files** — Where the model and scripts are saved
6. **How to Use** — Brief instructions for using the predict script
7. **Warnings** — Any flags (synthetic data, low accuracy, etc.)

Write in markdown format. Be concise but informative."""

        response = self._call_llm(prompt, expect_json=False)
        return response
