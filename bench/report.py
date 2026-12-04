"""
`python -m bench.report` — reads bench/results.db and produces:
  bench/RESULTS.md              headline report
  bench/results.csv             full run history, one row per run
  bench/figures/agent_vs_sensible_delta.png

Methodology note (also printed at the top of RESULTS.md): results.db is
append-only, so a dataset/competitor/seed triple can have several rows across
commits or resumed sessions. This report uses the LATEST row per triple (by
insertion order) as "current state" — that's what every table and the win/
loss verdict are computed from. The full history, including every superseded
attempt, is still in results.db / results.csv for commit-over-commit
regression tracking; nothing is deleted.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bench.data import load_registry
from bench.metrics import DIRECTION
from bench.schema import DB_PATH, fetch_all

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_MD = BENCH_DIR / "RESULTS.md"
RESULTS_CSV = BENCH_DIR / "results.csv"
FIGURES_DIR = BENCH_DIR / "figures"

COMPETITOR_ORDER = ["dumb_baseline", "sensible_baseline", "autogluon", "flaml", "agent"]
COMPARE_AGAINST = ["dumb_baseline", "sensible_baseline", "autogluon", "flaml"]


def latest_per_triple(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values("id").groupby(["dataset_key", "competitor", "seed"], as_index=False).tail(1)


def aggregate_over_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset_key, competitor): point/CI averaged across the
    (up to 3) seeds that succeeded; status is 'success' only if at least one
    seed succeeded (n_success/n_seeds recorded either way)."""
    rows = []
    for (dataset_key, competitor), g in df.groupby(["dataset_key", "competitor"]):
        n_seeds = len(g)
        succ = g[g["status"] == "success"]
        n_success = len(succ)
        if n_success == 0:
            rows.append({
                "dataset_key": dataset_key, "competitor": competitor,
                "task_type": g["task_type"].iloc[0], "n_seeds": n_seeds, "n_success": 0,
                "metric_name": None, "metric_value": None, "ci_low": None, "ci_high": None,
                "wall_clock_seconds": g["wall_clock_seconds"].mean(), "usd_cost": g["usd_cost"].mean(),
                "prompt_tokens": g["prompt_tokens"].mean(), "completion_tokens": g["completion_tokens"].mean(),
            })
            continue
        rows.append({
            "dataset_key": dataset_key, "competitor": competitor,
            "task_type": g["task_type"].iloc[0], "n_seeds": n_seeds, "n_success": n_success,
            "metric_name": succ["metric_name"].iloc[0],
            "metric_value": succ["metric_value"].mean(),
            "ci_low": succ["metric_ci_low"].mean(),
            "ci_high": succ["metric_ci_high"].mean(),
            "wall_clock_seconds": succ["wall_clock_seconds"].mean(),
            "usd_cost": succ["usd_cost"].mean(),
            "prompt_tokens": succ["prompt_tokens"].mean(),
            "completion_tokens": succ["completion_tokens"].mean(),
        })
    return pd.DataFrame(rows)


def verdict(agent_row, comp_row, direction: str) -> str:
    if agent_row is None or comp_row is None or agent_row["n_success"] == 0 or comp_row["n_success"] == 0:
        return "n/a"
    a_lo, a_hi, c_lo, c_hi = agent_row["ci_low"], agent_row["ci_high"], comp_row["ci_low"], comp_row["ci_high"]
    overlap = not (a_hi < c_lo or c_hi < a_lo)
    if overlap:
        return "tie"
    if direction == "higher":
        return "win" if a_lo > c_hi else "loss"
    return "win" if a_hi < c_lo else "loss"


def fmt_ci(row) -> str:
    if row is None or row.get("n_success", 0) == 0:
        return "—"
    return f"{row['metric_value']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"


def loss_hypothesis(dataset_entry: dict, agent_agg_row, sensible_agg_row) -> str:
    if agent_agg_row is None or agent_agg_row["n_success"] == 0:
        return "agent never produced a working model on this dataset (see failure taxonomy) — sensible_baseline's fixed pipeline had nothing to beat."
    mix = dataset_entry.get("feature_mix", "mixed")
    n_rows = dataset_entry.get("n_rows", 0)
    n_features = dataset_entry.get("n_features", 0)
    hints = []
    if mix == "categorical_only":
        hints.append("dataset is entirely categorical — the agent's generated pipeline label-encodes each "
                      "column independently, which can lose ordering/interaction information one-hot encoding "
                      "or target-encoding would preserve")
    elif mix == "mixed" and n_features >= 15:
        hints.append("many mixed-type columns — sensible_baseline's cardinality-based one-hot/target-encoding "
                      "split is more deliberate than the agent's uniform per-column ordinal encoding")
    if n_rows >= 20000:
        hints.append("large dataset — the agent's LLM-selected hyperparameters aren't tuned for scale the way "
                      "LightGBM's defaults, battle-tested at this row count, are")
    if not hints:
        hints.append("no specific structural signal stands out; likely just model/hyperparameter choice variance "
                      "between the agent's pick and LightGBM defaults")
    return "; ".join(hints) + "."


def make_figure(agg: pd.DataFrame, registry_by_key: dict, out_path: Path):
    rows = []
    for key, entry in registry_by_key.items():
        direction = DIRECTION[
            {"binary_classification": "roc_auc", "multiclass_classification": "accuracy", "regression": "rmse"}[entry["task_type"]]
        ]
        a = agg[(agg.dataset_key == key) & (agg.competitor == "agent")]
        s = agg[(agg.dataset_key == key) & (agg.competitor == "sensible_baseline")]
        if a.empty or s.empty or a.iloc[0]["n_success"] == 0 or s.iloc[0]["n_success"] == 0:
            continue
        a, s = a.iloc[0], s.iloc[0]
        sign = 1.0 if direction == "higher" else -1.0
        delta = sign * (a["metric_value"] - s["metric_value"])
        a_half = (a["ci_high"] - a["ci_low"]) / 2
        s_half = (s["ci_high"] - s["ci_low"]) / 2
        err = float(np.sqrt(a_half ** 2 + s_half ** 2))
        rows.append({"dataset": entry["name"], "delta": delta, "err": err})

    if not rows:
        return False

    plot_df = pd.DataFrame(rows).sort_values("delta")
    colors = ["#2ca02c" if d > 0 else "#d62728" for d in plot_df["delta"]]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(plot_df))))
    ax.barh(plot_df["dataset"], plot_df["delta"], xerr=plot_df["err"], color=colors, capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("metric delta vs sensible_baseline (positive = agent better; error bars = combined bootstrap CI half-widths)")
    ax.set_title("Agent vs sensible_baseline, per dataset")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def build_report():
    df = fetch_all(DB_PATH)
    registry = load_registry()
    registry_by_key = {d["key"]: d for d in registry}

    if df.empty:
        RESULTS_MD.write_text("# Benchmark Results\n\nNo runs recorded yet — run `python -m bench.run` first.\n")
        print("No data in results.db yet.")
        return

    df.to_csv(RESULTS_CSV, index=False)

    latest = latest_per_triple(df)
    agg = aggregate_over_seeds(latest)

    lines = []
    lines.append("# Benchmark Results\n")
    lines.append(
        "Methodology: every (dataset, competitor, seed) triple is run in an isolated subprocess with a hard "
        "timeout and memory cap (bench/isolation.py). This report uses the **latest** row per triple as current "
        "state, averaged across up to 3 seeds per (dataset, competitor) pair. A **win** requires the agent's "
        "bootstrapped 95% CI and the competitor's CI to be entirely non-overlapping, with the agent's side "
        "better; any CI overlap is scored a **tie**, regardless of which point estimate is higher — point "
        "estimates alone are never used to declare a winner. Full history (every superseded run, every commit) "
        "is preserved in `bench/results.db` / `bench/results.csv`.\n"
    )

    # ---- Win/tie/loss table ----
    lines.append("## Win / Tie / Loss — agent vs each competitor\n")
    lines.append("| Competitor | Wins | Ties | Losses | N/A (missing data) |")
    lines.append("|---|---|---|---|---|")
    for comp in COMPARE_AGAINST:
        counts = {"win": 0, "tie": 0, "loss": 0, "n/a": 0}
        for key, entry in registry_by_key.items():
            direction = DIRECTION[
                {"binary_classification": "roc_auc", "multiclass_classification": "accuracy", "regression": "rmse"}[entry["task_type"]]
            ]
            a = agg[(agg.dataset_key == key) & (agg.competitor == "agent")]
            c = agg[(agg.dataset_key == key) & (agg.competitor == comp)]
            v = verdict(a.iloc[0] if not a.empty else None, c.iloc[0] if not c.empty else None, direction)
            counts[v] += 1
        lines.append(f"| {comp} | {counts['win']} | {counts['tie']} | {counts['loss']} | {counts['n/a']} |")
    lines.append("")

    # ---- Per-dataset table ----
    lines.append("## Per-dataset results\n")
    lines.append("Metric ± 95% bootstrap CI (averaged across seeds), best point estimate **bolded** per row.\n")
    header = "| Dataset | Task | Metric | " + " | ".join(COMPETITOR_ORDER) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (3 + len(COMPETITOR_ORDER)))
    for key, entry in registry_by_key.items():
        metric_name = {"binary_classification": "roc_auc", "multiclass_classification": "accuracy", "regression": "rmse"}[entry["task_type"]]
        direction = DIRECTION[metric_name]
        cells = []
        best_val, best_comp = None, None
        for comp in COMPETITOR_ORDER:
            r = agg[(agg.dataset_key == key) & (agg.competitor == comp)]
            row = r.iloc[0] if not r.empty else None
            if row is not None and row["n_success"] > 0:
                val = row["metric_value"]
                if best_val is None or (direction == "higher" and val > best_val) or (direction == "lower" and val < best_val):
                    best_val, best_comp = val, comp
            cells.append((comp, row))
        formatted = []
        for comp, row in cells:
            text = fmt_ci(row)
            formatted.append(f"**{text}**" if comp == best_comp else text)
        lines.append(f"| {entry['name']} | {entry['task_type']} | {metric_name} | " + " | ".join(formatted) + " |")
    lines.append("")

    # ---- Cost-per-point-of-improvement ----
    lines.append("## Cost per point of improvement (agent vs sensible_baseline)\n")
    lines.append(
        "(agent cost − sensible_baseline cost) / (agent metric − sensible_baseline metric), direction-corrected "
        "so a positive denominator always means \"the agent did better.\" Marked N/A when the agent and "
        "sensible_baseline CIs overlap (same tie rule as the win/loss table — a metric delta smaller than the "
        "noise isn't a real denominator), when the agent underperforms, or when the denominator is ~0. "
        "**USD cost is $0 for both** — the agent runs against a local, unbilled Ollama server, so the USD ratio "
        "is always 0 or undefined here; wall-clock seconds is the only cost axis that actually differentiates "
        "them for this repo, shown alongside the literal USD figure.\n"
    )
    lines.append("| Dataset | USD $/point | Seconds/point | Note |")
    lines.append("|---|---|---|---|")
    for key, entry in registry_by_key.items():
        metric_name = {"binary_classification": "roc_auc", "multiclass_classification": "accuracy", "regression": "rmse"}[entry["task_type"]]
        direction = DIRECTION[metric_name]
        a = agg[(agg.dataset_key == key) & (agg.competitor == "agent")]
        s = agg[(agg.dataset_key == key) & (agg.competitor == "sensible_baseline")]
        if a.empty or s.empty or a.iloc[0]["n_success"] == 0 or s.iloc[0]["n_success"] == 0:
            lines.append(f"| {entry['name']} | — | — | missing agent or sensible_baseline data |")
            continue
        a, s = a.iloc[0], s.iloc[0]
        sign = 1.0 if direction == "higher" else -1.0
        denom = sign * (a["metric_value"] - s["metric_value"])
        v = verdict(a, s, direction)
        note = ""
        if v == "tie":
            usd_txt = sec_txt = "N/A"
            note = "agent and sensible_baseline CIs overlap — the metric delta is noise, not signal, so the ratio isn't meaningful"
        elif denom < 0:
            usd_txt = sec_txt = "N/A"
            note = "agent underperforms sensible_baseline — cost ratio is not meaningful"
        elif abs(denom) < 1e-6:
            usd_txt = sec_txt = "N/A"
            note = "metrics ~equal — denominator ~0, ratio undefined"
        else:
            usd_txt = f"${(a['usd_cost'] - s['usd_cost']) / denom:.2f}"
            sec_txt = f"{(a['wall_clock_seconds'] - s['wall_clock_seconds']) / denom:.1f}"
        lines.append(f"| {entry['name']} | {usd_txt} | {sec_txt} | {note} |")
    lines.append("")

    # ---- Failure taxonomy ----
    lines.append("## Failure taxonomy\n")
    failures = latest[latest["status"] != "success"]
    if failures.empty:
        lines.append("No failures recorded.\n")
    else:
        counts = failures.groupby(["competitor", "failure_category"]).size().reset_index(name="count")
        lines.append("| Competitor | Failure category | Count |")
        lines.append("|---|---|---|")
        for _, r in counts.sort_values(["competitor", "count"], ascending=[True, False]).iterrows():
            lines.append(f"| {r['competitor']} | {r['failure_category']} | {r['count']} |")
    lines.append("")

    # ---- Where the agent loses ----
    lines.append("## Where the agent loses\n")
    lines.append("Every dataset where the agent lost to sensible_baseline (non-overlapping CIs, sensible_baseline "
                  "better), with a one-line hypothesis. Not omitted even when the list is long.\n")
    any_loss = False
    for key, entry in registry_by_key.items():
        metric_name = {"binary_classification": "roc_auc", "multiclass_classification": "accuracy", "regression": "rmse"}[entry["task_type"]]
        direction = DIRECTION[metric_name]
        a = agg[(agg.dataset_key == key) & (agg.competitor == "agent")]
        s = agg[(agg.dataset_key == key) & (agg.competitor == "sensible_baseline")]
        a_row = a.iloc[0] if not a.empty else None
        s_row = s.iloc[0] if not s.empty else None
        v = verdict(a_row, s_row, direction)
        if v == "loss":
            any_loss = True
            lines.append(f"- **{entry['name']}**: {loss_hypothesis(entry, a_row, s_row)}")
    if not any_loss:
        lines.append("(none recorded — either the agent hasn't lost to sensible_baseline yet, or not enough data has been run)")
    lines.append("")

    # ---- Figure ----
    fig_path = FIGURES_DIR / "agent_vs_sensible_delta.png"
    made = make_figure(agg, registry_by_key, fig_path)
    lines.append("## Figure\n")
    if made:
        lines.append(f"![Agent vs sensible_baseline delta per dataset](figures/{fig_path.name})\n")
    else:
        lines.append("(not enough agent + sensible_baseline data yet to plot)\n")

    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {RESULTS_MD}")
    print(f"Wrote {RESULTS_CSV}")
    if made:
        print(f"Wrote {fig_path}")


if __name__ == "__main__":
    build_report()
