"""A user CSV has no target hint; the problem text should name the target, not the
lowest-cardinality column (a leaky boolean in this HR-style file)."""
from agents.orchestrator import OrchestratorAgent


def test_target_comes_from_the_problem_statement(tmp_path):
    csv = tmp_path / "hr.csv"
    csv.write_text("employee_id,tenure_years,exit_interview_completed,attrited\n1,2.0,False,False\n")
    orch = OrchestratorAgent()
    orch.state.dataset_local_path = str(csv)
    orch.state.problem_spec.target_variable = "employee attrition"
    orch.state.problem_spec.problem_statement = "Predict whether an employee leaves (the attrited column)."
    assert orch._target_from_problem() == "attrited"

    orch.state.problem_spec.target_variable = "attrited"
    orch.state.problem_spec.problem_statement = ""
    assert orch._target_from_problem() == "attrited"

    orch.state.problem_spec.target_variable = "churn"
    assert orch._target_from_problem() == ""
