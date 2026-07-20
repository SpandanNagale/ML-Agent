# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Behavioral Guidelines

Behavioral guidelines to reduce common LLM coding mistakes. These apply on top of the project-specific instructions below.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## What this is

A multi-agent system that turns a plain-English ML problem statement into a trained model. Nine agents (in `agents/`) run in a fixed pipeline, coordinated by `agents/orchestrator.py`, driving two local Ollama models. There is no cloud LLM dependency — everything runs against a local Ollama server at `http://localhost:11434`.

## Running the app

```bash
# Web dashboard (primary interface)
python app.py            # serves http://localhost:5000

# CLI (interactive prompts)
python main.py
```

Prerequisites: Ollama must be running locally with both models pulled:
```bash
ollama pull gemma4:latest        # orchestration/analysis agents
ollama pull qwen2.5-coder:14b    # code-gen/execution/debug agents
```

Dependencies: `pip install -r requirements.txt` into `venv/` (already present in this repo — reuse it, don't create a second venv). There is no lint or test suite configured in this repo.

Optional: drop a Kaggle API token at `kaggle.json` in the project root (gitignored) to enable Kaggle dataset downloads.

## Architecture

### The pipeline (state machine)

`OrchestratorAgent` (`agents/orchestrator.py`) owns a single `PipelineState` (`models/pipeline_state.py`) that is threaded through every stage. Stages run strictly in order, each mutating one section of state:

```
ProblemAnalyst → DatasetHunter → SchemaInspector → PreprocessingPlanner
→ ModelSelector → CodeGenerator → ExecutorValidator ⇄ Debugger → Report
```

`main.py` (CLI) and `app.py` (Flask, runs each stage in a background thread per HTTP request) are both thin drivers over `OrchestratorAgent` — the actual stage logic lives only in `orchestrator.py` and the individual agent classes. If you change stage behavior, `orchestrator.py` is the one place to edit; `main.py`/`app.py` just call `run_problem_analysis`, `run_dataset_hunting`, `run_schema_inspection`, etc. in sequence and render/print the results.

### Agent model assignment

Every agent subclasses `BaseAgent` (`agents/base_agent.py`), which wraps Ollama's `/api/chat` endpoint, manages per-agent conversation history (auto-pruned past 8 messages), and provides `_get_json_response()` for structured (JSON-mode) outputs with retry-on-malformed-JSON. Agents are pinned to one of two models by role:

- `GEMMA4` ("gemma4:latest") — reasoning/analysis: `ProblemAnalystAgent`, `DatasetHunterAgent`, `PreprocessingPlannerAgent`, `ModelSelectorAgent`, `ReportAgent`, `OrchestratorAgent`
- `QWEN_CODER` ("qwen2.5-coder:14b") — code/execution: `SchemaInspectorAgent`, `CodeGeneratorAgent`, `ExecutorValidatorAgent`, `DebuggerAgent`

### Code generation is template-based, not free-form

`CodeGeneratorAgent` does **not** let the LLM write Python. It asks the LLM for exactly five JSON fields (`data_url`, `target_column`, `model_class`, `hyperparams`, `problem_type`), validates them, then fills a hardcoded template from `pipeline_templates.py` via `template_filler.fill_template()`. `model_class` is restricted to a fixed allow-list of 10 sklearn/xgboost class names (`template_filler.ALLOWED_MODEL_CLASSES`); anything else gets snapped to the nearest allowed class by `CodeGeneratorAgent._snap_model_class`. This is a deliberate safety/reliability constraint — do not bypass it by having agents emit arbitrary code strings.

Four templates exist (`TEMPLATE_CLASSIFICATION`, `TEMPLATE_REGRESSION`, `TEMPLATE_NLP`, `TEMPLATE_TIMESERIES` in `pipeline_templates.py`), each split into fixed section markers (`# === SECTION: ... ===`) that `DebuggerAgent` uses to locate and patch failing code regions.

### Self-correcting execution loop

`ExecutorValidatorAgent` runs the generated script as a subprocess **using the project's own `venv` interpreter** (found by walking up from `agents/` — see `execute()`), not a fresh sandbox. It validates success via multiple independent checks (exit code, model file exists/loadable/predicts, no real tracebacks, accuracy threshold) rather than trusting exit code alone — see `ExecutionResult.checks` in `models/execution_result.py`.

On failure, `OrchestratorAgent.run_debug_cycle()` hands the traceback to `DebuggerAgent`, which returns a full corrected script (with a `.bak` backup written before overwrite) plus an optional `escalation_target` (`DatasetHunterAgent` or `SchemaInspectorAgent`) if the bug isn't fixable at the code level — e.g. a bad dataset URL or wrong schema assumption. The orchestrator re-runs that earlier stage and resets `fix_attempts`/`error_history` when escalation fires. Retry count is capped by `PipelineState.max_fix_attempts` (default 3).

### Shared state model classes (`models/`)

Each stage's output is a typed dataclass with `to_dict()`/`from_dict()`: `ProblemSpec`, `DatasetSchema`, `ExecutionResult`, all composed into `PipelineState`. When adding a new field that an agent should produce, add it to the relevant dataclass first — agents generally construct these from LLM JSON output via `from_dict`-style field copying, so keep dataclass field names in sync with the JSON keys agents are prompted to return.

### Dataset acquisition (`agents/dataset_hunter.py`, `web_searcher.py`, `fallback_datasets.py`)

`DatasetHunterAgent` searches DuckDuckGo, UCI, HuggingFace, and Kaggle (via `web_searcher.search_all_sources`), validates every candidate URL is actually reachable/downloadable, and retries with reformulated queries up to 5 times. If web search fails entirely, `fallback_datasets.py` provides hardcoded known-good dataset URLs by problem type/domain as a last resort. A user can also supply their own local CSV or direct URL, which skips this stage entirely (`orchestrator.set_user_dataset`).

### Web app specifics (`app.py`)

Uses a global (non-per-session) `orchestrator` + `pipeline_state` dict guarded by a single `threading.Lock`, with each pipeline stage run in a daemon thread and progress streamed to the browser via Server-Sent Events (`/api/stream-logs`), fed by monkey-patching `builtins.print` during each run. This means the web app supports exactly one concurrent pipeline run at a time — `POST /api/start` calls `reset_state()` unconditionally.

### Outputs

Generated scripts, trained models, requirements, and metadata are written to `outputs/` (gitignored), timestamped per run (`train_pipeline_<ts>.py`, `metadata_<ts>.json`, etc.) by `orchestrator._save_pipeline_files`.