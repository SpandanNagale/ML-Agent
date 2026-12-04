"""ML-Agent as an MCP server (stdio), so other agents can hand it an ML problem.

Run from the repo root:  venv/Scripts/python.exe mcp_server.py

The pipeline prints progress and spawns Python subprocesses. Both would break the MCP
protocol on stdio (prints corrupt stdout; on Windows a child that inherits the protocol's
stdin pipe hangs), so the protocol gets private copies of stdin/stdout and fds 0/1 are
pointed at devnull/stderr before anything else runs.
"""
from __future__ import annotations

import io
import os
import sys
import threading

_proto_in = io.TextIOWrapper(os.fdopen(os.dup(0), "rb"), encoding="utf-8")
_proto_out = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8", write_through=True)
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)
sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 - lives for the process
sys.stdout = sys.stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anyio  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402

from agents.orchestrator import OrchestratorAgent  # noqa: E402

server = FastMCP("ml-agent")
_KAGGLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle.json")


_ONE_AT_A_TIME = threading.Lock()
_STALE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "dataset.csv")


def _run(problem: str, dataset_path: str) -> str:
    # The pipeline works in fixed paths (outputs/dataset.csv, ...): two runs at once would
    # overwrite each other, and a run that finds no dataset would silently reuse the last
    # run's file. ponytail: one run at a time; per-run output dirs if parallel runs matter.
    with _ONE_AT_A_TIME:
        if os.path.exists(_STALE):
            os.remove(_STALE)
        return _run_pipeline(problem, dataset_path)


def _run_pipeline(problem: str, dataset_path: str) -> str:
    orch = OrchestratorAgent()
    ok, msg = orch.check_all_models()
    if not ok:
        raise RuntimeError(f"Ollama models missing: {msg}")
    kaggle = _KAGGLE if os.path.exists(_KAGGLE) else None

    if not dataset_path:
        state = orch.run_full_pipeline_auto(problem, kaggle_json_path=kaggle)
    else:
        # Same stages as run_full_pipeline_auto, with the user's file instead of hunting.
        if not os.path.isfile(dataset_path):
            raise ValueError(f"dataset not found: {dataset_path}")
        orch.run_problem_analysis(problem)
        orch.set_user_dataset(dataset_path)
        state = orch.state
        orch.run_schema_inspection()
        if state.dataset_schema.is_valid:
            orch.run_preprocessing_planning()
            orch.run_leakage_audit()
            if state.audit_verdict != "blocked":
                orch.run_model_selection()
                orch.run_code_generation()
                orch.run_execution()
                while (
                    not state.execution_result.success
                    and state.fix_attempts < state.max_fix_attempts
                    and orch.run_debug_cycle()
                ):
                    orch.run_execution()
                if state.execution_result.success:
                    orch.run_report()
    return _render(state)


def _render(state) -> str:
    ex = state.execution_result
    lines = [f"Stage reached: {state.stage}"]
    if state.selected_dataset:
        lines.append(f"Dataset: {state.selected_dataset.get('name')} ({state.selected_dataset.get('url', '')})")
    lines.append(f"Leakage audit: {state.audit_verdict}")
    for f in state.audit_findings:
        if f.get("severity") in ("critical", "warn"):
            lines.append(f"  [{f['severity']}] {f.get('check_name')}: {f.get('explanation', '')[:300]}")
    if state.audit_verdict == "blocked":
        lines.append("Stopped: a critical leakage finding blocks automatic runs. Fix the data or features first.")
    if ex.pipeline_path:
        lines.append(f"Pipeline script: {os.path.abspath(ex.pipeline_path)}")
    lines.append(f"Execution succeeded: {ex.success} (debug attempts: {state.fix_attempts})")
    if not ex.success and ex.output:
        lines.append("Last output:\n" + ex.output[-1500:])
    if state.final_report:
        lines += ["", state.final_report]
    return "\n".join(lines)


@server.tool()
async def build_ml_pipeline(problem_statement: str, dataset_path: str = "") -> str:
    """Build, train and evaluate a machine-learning pipeline for a problem statement, finding a public dataset unless dataset_path (a local CSV) is given, and return the metrics, the leakage audit and the path of the generated script. Do not use for simple statistics or questions about an existing dataset; it trains models with local LLM agents and takes many minutes."""
    return await anyio.to_thread.run_sync(_run, problem_statement, dataset_path)


async def _main() -> None:
    async with stdio_server(anyio.wrap_file(_proto_in), anyio.wrap_file(_proto_out)) as (read, write):
        await server._mcp_server.run(read, write, server._mcp_server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(_main)
