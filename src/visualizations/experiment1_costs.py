"""Measured computational costs of Experiment 1 foundation and reference models."""

import json
import os
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from src.data.dataset_names import display_name as dataset_name, sort_key
from src.methods.method_names import display_name
from src.utils.paths import PROJECT_ROOT, experiment_results_dir, staging_root
from src.utils.result_summary import _native_timing
from src.visualizations.experiment_plots import _save, _unmeasured_time_figure


def timing_input_roots(analysis_root):
    """Read the revision measurements selected for this snapshot, including on read-only storage."""
    snapshot = Path(analysis_root)
    override = os.environ.get("TABPFN_TIMING_ROOT")
    if override:
        root = Path(override)
        if not root.is_dir():
            raise FileNotFoundError(root)
        return [root, snapshot]
    manifest = snapshot / "revision_sources.json"
    if manifest.exists():
        selected = json.loads(manifest.read_text(encoding="utf-8")).get("new")
        return [Path(selected), snapshot] if selected and Path(selected).is_dir() else [snapshot]
    stage = staging_root()
    default = stage / "results" if stage else PROJECT_ROOT / "output"
    return [Path(os.environ.get("TABPFN_RESULTS_ROOT", default)), snapshot]


def load_cost_panel(task, datasets, roots, *, expected_folds=5):
    """Read complete native timing records, taking the first eligible copy of each result."""
    config = PROJECT_ROOT / "config" / "experiment1"
    roster = yaml.safe_load((config / "timing_sources.yaml").read_text())["experiment1"]["methods"]
    available = yaml.safe_load((config / "methods.yaml").read_text())["methods"][task]
    methods = sorted(set(roster) & set(available), key=display_name)
    datasets = sorted(set(datasets), key=sort_key)
    columns = ["dataset", "method", "fold_id", "hardware", "used_hpo", "timing_source",
               "fit_time", "predict_time", "hpo_time", "seconds_per_1000", "metric.AUC", "metric.R2"]
    data = []
    for dataset in datasets:
        for method in methods:
            for root in dict.fromkeys(map(Path, roots)):
                # The headline configuration is tuned where applicable. Frozen models
                # have the same five folds in their default and HPO-named copies.
                path = experiment_results_dir(root, "experiment1") / task / dataset / (method + "__HPO.json")
                if not path.is_file():
                    continue
                folds = json.loads(path.read_text(encoding="utf-8")).get("folds", {})
                if set(folds) != {str(i) for i in range(1, expected_folds + 1)}:
                    continue
                rows = []
                for fold_id, fold in folds.items():
                    phases = _native_timing(fold)
                    if phases["fit_time"] is None or phases["predict_time"] is None:
                        break
                    seeds = fold["measurements"]["seeds"]
                    devices = {s.get("cuda_device_name") or s.get("configured_device") or "unknown" for s in seeds}
                    sizes = {s.get("query_rows") for s in seeds}
                    query_rows = sizes.pop() if len(sizes) == 1 else None
                    rows.append({
                        **phases, "dataset": dataset, "method": method, "fold_id": int(fold_id),
                        "hardware": " / ".join(sorted(devices)), "used_hpo": fold.get("used_hpo"),
                        "seconds_per_1000": phases["predict_time"] * 1000 / query_rows if query_rows else None,
                        **{"metric." + k: v for k, v in fold["metrics"].items() if k in ("AUC", "R2")},
                    })
                if len(rows) == expected_folds:
                    data.extend(rows)
                    break
    panel = pd.DataFrame(data, columns=columns)
    grouped = panel.groupby("method")
    coverage = pd.DataFrame(index=pd.Index(methods, name="method"))
    coverage["Timed datasets"] = grouped.dataset.nunique().reindex(methods, fill_value=0)
    coverage["Eligible datasets"] = len(datasets)
    coverage["Folds with measured HPO"] = grouped.hpo_time.count().reindex(methods, fill_value=0)
    coverage["Hardware"] = grouped.hardware.agg(lambda x: ", ".join(sorted(set(x)))).reindex(methods).fillna("—")
    return panel, coverage.rename(index=display_name)


def common_cost_panel(panel, metric):
    """Keep the same datasets for every available method in the cost–quality comparison."""
    if panel.empty:
        return panel
    valid = (panel["used_hpo"].eq(False) | panel["hpo_time"].notna()) & panel["metric." + metric].notna()
    complete = valid.groupby([panel["method"], panel["dataset"]]).all().unstack(fill_value=False)
    return panel[panel["dataset"].isin(complete.columns[complete.all(axis=0)])]


def inference_cost_heatmap(panel, task_name, out_dir):
    """Show observed batch prediction cost per 1,000 rows, with equal weight per dataset."""
    stem = task_name.lower() + "_inference_per_1000"
    table = panel.pivot_table(index="method", columns="dataset", values="seconds_per_1000", aggfunc="median")
    if table.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    table = table.loc[table.median(axis=1).sort_values().index, sorted(table.columns, key=sort_key)]
    # Vertical, lightly wrapped dataset labels: at 40 degrees a three-line name
    # such as "Loan Default Prediction - Imperial College London" runs into its
    # neighbour, which no font size fixes.
    table = table.rename(index=display_name, columns=lambda d: fill(dataset_name(d), 26, break_long_words=False))
    fig, ax = plt.subplots(figsize=(max(7, .76 * len(table.columns) + 2.8), max(3, .43 * len(table) + 2)))
    values = table.to_numpy(dtype=float)
    positive = values[values > 0]
    norm = LogNorm(positive.min(), positive.max()) if positive.size and positive.max() > positive.min() and np.nanmin(values) > 0 else None
    ax.set_facecolor("#eeeeee")
    sns.heatmap(table, cmap="YlGnBu", norm=norm, annot=True, fmt=".2g", linewidths=.5,
                annot_kws={"fontsize": 8}, cbar_kws={"label": "Seconds / 1,000 rows"}, ax=ax)
    ax.set(title=f"{task_name}: held-out inference per 1,000 test rows", xlabel="", ylabel="")
    ax.tick_params(axis="y", rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="top", fontsize=9)
    fig.tight_layout()
    return _save(fig, out_dir, stem)


# ---------------------------------------------------------------------------
#  Where does a deployment's compute budget actually go?
# ---------------------------------------------------------------------------
# Reviewer 1 asked for an explicit account of computational cost: the practical
# counterweight to the accuracy ranking. Three quantities decide feasibility and
# they live on very different scales, so they are shown twice -- once in absolute
# seconds on a shared logarithmic axis (how long does each stage take?) and once
# as a composition (which stage dominates this model's budget?).

#: One colour per cost stage, reused by every cost figure in the project.
PHASE_COLORS = {
    "hpo_time": "#577946",      # hyperparameter search
    "fit_time": "#416c83",      # final fit / in-context setup
    "predict_time": "#a85b20",  # held-out inference
}
PHASE_LABELS = {
    "hpo_time": "Hyperparameter search",
    "fit_time": "Final fit / context setup",
    "predict_time": "Held-out inference",
}
PHASE_ORDER = ("hpo_time", "fit_time", "predict_time")


def _phase_means(panel):
    """Mean seconds per fold for each stage, ordered cheapest total first.

    A method that never ran a search contributes a genuine zero (there is no
    search to pay for); a method whose search simply was not instrumented keeps
    a missing value, so the two cases stay distinguishable in the figures.
    """
    work = panel.copy()
    if "used_hpo" in work:
        no_search = work["used_hpo"].eq(False) & work["hpo_time"].isna()
        work.loc[no_search, "hpo_time"] = 0.0
    means = work.groupby("method")[list(PHASE_ORDER)].mean()
    totals = means.sum(axis=1, min_count=3).where(
        work[list(PHASE_ORDER)].notna().all(axis=1).groupby(work["method"]).all()
    )
    return means.loc[totals.sort_values().index], totals


def _cpu_methods(panel):
    """Methods whose measurements come only from CPU runs.

    The comparison mixes hardware by design -- the reference baselines are CPU
    models and the foundation models need a GPU -- so every cost figure marks
    which rows were measured on CPU rather than silently putting them on one
    scale.
    """
    hardware = panel.groupby("method")["hardware"].agg(lambda x: " ".join(sorted(set(x))).lower())
    return set(hardware[hardware.str.contains("cpu") & ~hardware.str.contains("nvidia")].index)


HARDWARE_NOTE = ("Reference baselines were measured on CPU (hatched); "
                 "foundation models on one NVIDIA H100 GPU.")


def _fmt_seconds(value):
    """Compact label for a duration in seconds, readable at publication size."""
    if not np.isfinite(value):
        return ""
    if value == 0:
        return "none"
    if value < 1:
        return f"{value:.2f} s"
    if value < 600:
        return f"{value:.0f} s"
    return f"{value / 60:.0f} min"


def cost_phase_bars(panel, task_name, out_dir):
    """Mean seconds per fold for search, final fit and inference, per method."""
    stem = f"{task_name.lower()}_cost_by_phase"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    means, totals = _phase_means(panel)
    methods = list(means.index)
    cpu = _cpu_methods(panel)
    hatches = ["//" if m in cpu else "" for m in methods]
    positions = np.arange(len(methods))[::-1]          # cheapest method on top
    height = .19
    means = means.assign(total=totals)

    fig, (ax, key) = plt.subplots(2, 1, figsize=(10, max(5, .78 * len(methods) + 2.8)),
                                  height_ratios=(max(3, .78 * len(methods)), .8),
                                  layout="constrained")
    positive = means.to_numpy(dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    floor = max(positive.min() / 3.0, 1e-4) if positive.size else 1e-3
    for offset, phase in zip((1.5 * height, .5 * height, -.5 * height, -1.5 * height),
                             (*PHASE_ORDER, "total"), strict=True):
        values = means[phase].to_numpy(dtype=float)
        drawn = np.where(np.isfinite(values) & (values > 0), values, floor)
        bars = ax.barh(positions + offset, drawn - floor, left=floor, height=height,
                       color=PHASE_COLORS.get(phase, "#29384a"), edgecolor="black", linewidth=0.6,
                       label=PHASE_LABELS.get(phase, "Total"), zorder=3)
        for bar, hatch in zip(bars, hatches, strict=True):
            bar.set_hatch(hatch)
        for y, raw, shown in zip(positions + offset, values, drawn, strict=True):
            text = _fmt_seconds(raw) if np.isfinite(raw) else "not measured"
            ax.text(shown * 1.12, y, text, va="center", ha="left",
                    fontsize=9, color="0.25")
    ax.set_xscale("log")
    ax.set_xlim(left=floor)
    ax.set_yticks(positions, [display_name(m) for m in methods])
    ax.set_xlabel("Mean seconds per evaluation fold (log scale)", fontweight="bold")
    fig.supxlabel(HARDWARE_NOTE, fontsize=9, color="0.35", fontweight="normal")
    ax.set_title(f"{task_name} · Time per fold by stage and in total")
    ax.grid(True, axis="x", which="both", alpha=0.25, zorder=0)
    ax.grid(False, axis="y")
    key.set_axis_off()
    key.legend(*ax.get_legend_handles_labels(), loc="center", ncol=2, frameon=False, fontsize=11)
    ax.margins(x=0.18)
    return _save(fig, out_dir, stem)


def cost_composition_bars(panel, task_name, out_dir):
    """Share of each method's measured budget spent on search, fit and inference."""
    stem = f"{task_name.lower()}_cost_composition"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    means, totals = _phase_means(panel)
    # div() would re-sort the index; keep the cheapest-first order of the
    # companion stage figure so the two read as one pair.
    shares = (means.div(totals.replace(0.0, np.nan), axis=0) * 100
              ).reindex(means.index)
    methods = list(shares.index)
    cpu = _cpu_methods(panel)
    positions = np.arange(len(methods))[::-1]

    fig, (ax, key) = plt.subplots(2, 1, figsize=(10, max(4.5, .45 * len(methods) + 2.8)),
                                  height_ratios=(max(2.5, .45 * len(methods)), .8),
                                  layout="constrained")
    left = np.zeros(len(methods))
    for phase in PHASE_ORDER:
        values = shares[phase].to_numpy(dtype=float)
        bars = ax.barh(positions, values, left=left, height=0.62,
                       color=PHASE_COLORS.get(phase, "#29384a"), edgecolor="black", linewidth=0.6,
                       label=PHASE_LABELS.get(phase, "Total"), zorder=3)
        for bar, method in zip(bars, methods, strict=True):
            bar.set_hatch("//" if method in cpu else "")
        for y, value, start in zip(positions, values, left, strict=True):
            if value >= 9:
                ax.text(start + value / 2, y, f"{value:.0f}%", va="center",
                        ha="center", fontsize=10, color="white", fontweight="bold")
        left = left + values
    for y, method in zip(positions, methods, strict=True):
        ax.text(101.5, y, _fmt_seconds(totals[method]), va="center", ha="left",
                fontsize=10, color="0.25")
    ax.set_xlim(0, 100)
    ax.set_yticks(positions, [display_name(m) for m in methods])
    ax.set_xlabel("Share of the measured per-fold budget (%)", fontweight="bold")
    fig.supxlabel(HARDWARE_NOTE, fontsize=9, color="0.35", fontweight="normal")
    ax.set_title(f"{task_name}: where the compute budget goes "
                 "(total per fold at the right)", fontweight="bold", pad=26)
    ax.grid(False)
    key.set_axis_off()
    key.legend(*ax.get_legend_handles_labels(), loc="center", ncol=2, frameon=False, fontsize=11)
    ax.margins(x=0.14)
    return _save(fig, out_dir, stem)
