# 🤖 ML Pipeline Architect — Multi-Agent System

An end-to-end autonomous Machine Learning engineering agent framework powered by local LLMs via Ollama. This project orchestrates a team of **9 specialized agents** to analyze problems, hunt down datasets, clean schemas, plan preprocessing, select models, generate python pipelines, run validation code, auto-debug errors, and compile comprehensive evaluation reports—all from a sleek, real-time web dashboard or a CLI.

---

## 🚀 Key Features

*   **Multi-Agent Collaborative Architecture**: Uses **Ollama** locally to drive communication between specialized roles using optimal models (e.g., `gemma4:latest` for analytical orchestrations and `qwen2.5-coder:14b` for robust code gen).
*   **Intelligent Dataset Hunting**: Searches the web dynamically (DuckDuckGo, HuggingFace, UCI Repository) or fetches relevant datasets from Kaggle using credentials. Supports direct local CSV upload or URLs.
*   **Automatic Schema Profiling & Preprocessing**: Infers columns, checks target balance, and designs standard scaler/encoder/imputation strategies automatically.
*   **Self-Correction Code Debugger Loop**: If the generated machine learning training script crashes, the *DebuggerAgent* captures the traceback and rewrites the script iteratively (up to a custom maximum retry count).
*   **Interactive Web UI & Real-Time Log Streaming**: A premium dashboard built with Flask and Vanilla CSS/JS featuring smooth animations, live logs, progress timelines, and final model evaluation reports.
*   **CLI Mode**: Full-featured programmatic CLI terminal interface for head-less pipeline executions.

---

## 🗺️ System Workflow

The project utilizes a state-machine design directed by an **Orchestrator** agent to transition between pipeline stages:

```mermaid
graph TD
    User[User Problem Statement] --> Analyst[ProblemAnalystAgent]
    Analyst --> Hunter[DatasetHunterAgent]
    Hunter --> Inspector[SchemaInspectorAgent]
    Inspector --> Planner[PreprocessingPlannerAgent]
    Planner --> Selector[ModelSelectorAgent]
    Selector --> Generator[CodeGeneratorAgent]
    Generator --> Executor[ExecutorValidatorAgent]
    Executor -- Failure / Traceback --> Debugger[DebuggerAgent]
    Debugger -- Self-Correction / Rewrites --> Executor
    Executor -- Success / Metrics Generated --> Reporter[ReportAgent]
    Reporter --> Report[Final HTML/Markdown Report & Artifacts]
```

---

## 🛠️ Prerequisites & Setup

### 1. Install & Configure Ollama
Ensure you have [Ollama](https://ollama.com) installed and running locally.

Pull the required models used by the agents:
```bash
# General analysis, orchestration & reporting
ollama pull gemma4:latest

# Code generation & debugging
ollama pull qwen2.5-coder:14b
```

### 2. Python Environment Setup
Clone or download this repository, navigate to the folder, and run:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate

# Activate virtual environment (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Kaggle API Key Configuration (Optional)
To enable automated Kaggle dataset downloads during dataset hunting:
1. Go to your Kaggle Account Settings.
2. Click **Create New API Token** to download `kaggle.json`.
3. Place the `kaggle.json` file in the root folder of this project.

---

## 💻 How to Run

### Option A: The Web Dashboard (Recommended)
Launch the Flask development server:
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000) in your web browser. You'll be greeted by an interactive UI to describe your ML task, upload a dataset, and follow the multi-agent execution timeline with live streamed logs.

### Option B: The CLI Interface
For a text-based terminal pipeline execution:
```bash
python main.py
```
Follow the interactive prompts to define your ML problem and view raw log dumps of each agent's execution.

---

## 📂 Project Structure

```text
├── agents/                      # Specialized agent prompt templates & class implementations
│   ├── base_agent.py            # Base agent wrapping Ollama requests and JSON parsing logic
│   ├── orchestrator.py          # State machine and controller driving the agent pipeline
│   ├── problem_analyst.py       # Determines problem domain and ML objective
│   ├── dataset_hunter.py        # Searches UCI, Kaggle, and Web for data
│   ├── schema_inspector.py      # Profiles columns, missing ratios, and class balance
│   ├── preprocessing_planner.py  # Outlines transformation, scaling, and encoding rules
│   ├── model_selector.py        # Selects appropriate target models (e.g., XGBoost, RandomForest)
│   ├── code_generator.py        # Generates clean training and prediction code
│   ├── executor_validator.py    # Runs pipeline scripts safely and monitors logs
│   ├── debugger.py              # Debugs execution failure tracebacks
│   └── report.py                # Generates final evaluation artifacts
├── models/                      # Typed schemas and data structures for serialization
├── static/                      # Styling and Javascript front-end logic for the dashboard
├── templates/                   # Jinja HTML UI templates
├── outputs/                     # Generated training/prediction scripts, metrics, and models
├── app.py                       # Flask entrypoint server
├── main.py                      # CLI entrypoint script
├── requirements.txt             # Project requirements list
└── README.md                    # This document
```

---

## 📊 Benchmark

`bench/` measures this agent end-to-end against real baselines on 15 datasets pinned from OpenML (`python -m bench.run`, then `python -m bench.report`): a majority/median floor, a hand-built LightGBM baseline (standard encoding, no tuning), AutoGluon (`medium_quality`), and FLAML — all on identical splits and seeds, each run isolated in its own subprocess with a timeout and memory cap. Every run appends to `bench/results.db` with a timestamp and git SHA, so nothing is overwritten and regressions are traceable across commits. `bench/RESULTS.md` reports win/tie/loss by non-overlapping bootstrap confidence intervals (never point estimates alone), per-dataset metrics, cost per point of improvement, and a full failure-mode taxonomy.

**Limitations, stated plainly**: 15 datasets is a small sample — read results as directional, not definitive. 12 of the 15 come from OpenML-CC18, which is clean, pre-curated tabular data, not representative of the messy, real-world datasets this agent will actually meet. AutoGluon's `medium_quality` preset trades accuracy for speed; `best_quality` would likely close some of the gap shown here. Classification and regression pipelines save `inference_pipeline.joblib` (preprocessing + model, plus the target label encoder), and the bench scores that artifact directly on held-out raw rows — see `bench/competitors/agent_competitor.py`. Results recorded before this change used an external replica of the preprocessing instead.

---

## ⚠️ Notes & Best Practices

*   **Ollama Speed**: Execution speed depends heavily on your hardware capabilities (especially CPU/GPU memory). Ensure Ollama has enough resources allocated to avoid connection timeouts.
*   **Output Location**: Code, trained model weights, evaluation plots, and metadata are saved inside the dynamically created `outputs/` folder inside the workspace directory.

## Use it from another agent (MCP)

`mcp_server.py` exposes the pipeline as one MCP tool over stdio,
`build_ml_pipeline(problem_statement, dataset_path="")`. It runs every stage automatically
(hunting a public dataset unless you give a local CSV) and returns the metrics, the leakage
audit and the path of the generated training script. A critical leakage finding stops the
run, since no human is there to approve it.

```bash
venv/Scripts/python.exe mcp_server.py   # run from the repo root; stdout is the MCP channel
```

[Task-Agent](https://github.com/SpandanNagale/Task-Agent) registers it in `config/mcp.yaml`
(group `ml`). It writes and runs code on this machine, so Task-Agent asks before each call.
