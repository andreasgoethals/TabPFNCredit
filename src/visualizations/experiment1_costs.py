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
from src.visualizations.experiment_plots import PHASE_ORDER, _fold_costs, _save, _unmeasured_time_figure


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
    "hpo_time": "#E69F00",
    "fit_time": "#0072B2",
    "predict_time": "#009E73",
    "total": "#343C46",
}
PHASE_LABELS = {
    "hpo_time": "Hyperparameter search",
    "fit_time": "Final fit / context setup",
    "predict_time": "Held-out inference",
}


def phase_summary(panel, statistic):
    """Summarize measured folds per method, including the total only when every phase is known."""
    costs = _fold_costs(panel)
    grouped = costs.groupby(panel["method"])
    values = grouped.agg(statistic)
    return values.where(grouped.count().eq(grouped.size(), axis="index"))


def pooled_phase_budget(panel):
    """Pool stage seconds over the same fully measured folds for each method."""
    costs = _fold_costs(panel)
    complete = costs.loc[costs["total"].notna()].groupby(panel["method"])
    seconds = complete[list(PHASE_ORDER)].sum()
    totals = seconds.sum(axis=1)
    shares = seconds.div(totals.where(totals.gt(0)), axis="index") * 100
    counts = complete.size()
    return shares, totals.div(counts), counts


def _cpu_methods(panel):
    """Methods whose measurements come only from CPU runs.

    The comparison mixes hardware by design -- the reference baselines are CPU
    models and the foundation models need a GPU -- so every cost figure marks
    which rows were measured on CPU rather than silently putting them on one
    scale.
    """
    hardware = panel.groupby("method")["hardware"].agg(lambda x: " ".join(sorted(set(x))).lower())
    return set(hardware[hardware.str.contains("cpu") & ~hardware.str.contains("nvidia")].index)


def _fmt_seconds(value):
    """Compact label for a duration in seconds, readable at publication size."""
    if not np.isfinite(value):
        return ""
    if value == 0:
        return "0 s"
    if value < .001:
        return f"{value * 1e6:,.1f} µs"
    if value < .1:
        return f"{value * 1e3:.1f} ms"
    if value < 1:
        return f"{value:.2f} s"
    if value < 10:
        return f"{value:.1f} s"
    if value < 600:
        return f"{value:.0f} s"
    return f"{value / 60:.0f} min"


def cost_phase_bars(panel, task_name, out_dir):
    """Median stage times and median of the within-fold totals."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator
    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = f"{task_name.lower()}_cost_by_phase"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    medians = phase_summary(panel, "median").sort_values("total")
    methods = medians.index.tolist()
    cpu = _cpu_methods(panel)
    search_flags = panel.get("used_hpo", pd.Series(None, index=panel.index, dtype=object))
    skipped = search_flags.eq(False).fillna(False).groupby(panel["method"]).all()
    positions = np.arange(len(methods))[::-1]
    fig, ax = plt.subplots(layout="constrained", figsize=(8.5, max(4.5, .77 * len(methods) + 1.5)))
    values = medians.to_numpy(dtype=float)
    positive = values[np.isfinite(values) & (values > 0)]
    floor = positive.min() / 2.5 if positive.size else .001
    ceiling = positive.max() * 5 if positive.size else 1
    ax.set_xscale("log")
    ax.set_xlim(floor, ceiling)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", color="#aebbc4", lw=.65)
    ax.grid(axis="x", which="minor", color="#dce2e6", lw=.4)
    for phase, offset in zip((*PHASE_ORDER, "total"), (.29, .095, -.095, -.29)):
        raw = medians[phase].to_numpy(dtype=float)
        end = np.where(np.isfinite(raw) & (raw > 0), raw, floor)
        bars = ax.barh(positions + offset, end - floor, left=floor, height=.15,
                       color=PHASE_COLORS[phase], edgecolor="white", linewidth=.3, zorder=2)
        for y, item, x, method, bar in zip(positions + offset, raw, end, methods, bars):
            if method in cpu:
                bar.set_hatch("///")
            label = _fmt_seconds(item) if np.isfinite(item) else "unavailable"
            if phase == "hpo_time" and item == 0 and skipped[method]:
                label = "none"
            ax.annotate(label, (x, y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#263544")
    ax.set_yticks(positions, methods)
    _color_foundation_ticks(ax, axis="y")
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{task_name} · Median fold time by stage and in total", fontweight="bold")
    ax.set_xlabel("Seconds per fold (log scale)", fontsize=10)
    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS.get(p, "Total"))
               for p in (*PHASE_ORDER, "total")]
    if cpu:
        baseline_names = " and ".join(display_name(m) for m in methods if m in cpu)
        handles.append(Patch(facecolor="white", edgecolor="#404850", hatch="///",
                             label=f"CPU ({baseline_names})"))
    if set(methods) - cpu:
        handles.append(Patch(facecolor="#a2acb3", edgecolor="white", label="GPU (solid fill)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    return _save(fig, out_dir, stem)


def cost_composition_bars(panel, task_name, out_dir):
    """Stage shares of pooled wall time, alongside the mean total and fold count."""
    from matplotlib.patches import Patch
    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = f"{task_name.lower()}_cost_composition"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    shares, mean_total, counts = pooled_phase_budget(panel)
    if shares.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    median_total = phase_summary(panel, "median").loc[shares.index, "total"]
    shares = shares.loc[median_total.sort_values().index]
    methods = list(shares.index)
    cpu = _cpu_methods(panel)
    positions = np.arange(len(methods))[::-1]

    fig, (ax, detail) = plt.subplots(1, 2, sharey=True, width_ratios=(5, 1.35),
                                    figsize=(9.2, max(3.5, .4 * len(methods) + 1.75)),
                                    layout="constrained")
    left = np.zeros(len(methods))
    for phase in PHASE_ORDER:
        values = shares[phase].to_numpy(dtype=float)
        bars = ax.barh(positions, np.nan_to_num(values), left=left, height=0.62,
                       color=PHASE_COLORS[phase], edgecolor="white", linewidth=0.5,
                       label=PHASE_LABELS.get(phase, "Total"), zorder=3)
        for bar, method in zip(bars, methods, strict=True):
            bar.set_hatch("//" if method in cpu else "")
        for y, value, start, method in zip(positions, values, left, methods, strict=True):
            if value >= 9:
                ax.text(start + value / 2, y, f"{value:.0f}%", va="center",
                        ha="center", fontsize=9, color="white" if phase == "fit_time" else "#14292b",
                        fontweight="bold", bbox=dict(facecolor=PHASE_COLORS[phase], edgecolor="none", pad=1)
                        if method in cpu else None)
        left += np.nan_to_num(values)
    detail.set_axis_off()
    detail.set_xlim(0, 1)
    detail.set_title("Mean time / fold     Folds", fontsize=9, pad=5)
    for y, method in zip(positions, methods, strict=True):
        if mean_total[method] == 0:
            ax.text(50, y, "Zero measured time", va="center", ha="center", fontsize=9)
        detail.text(.32, y, _fmt_seconds(mean_total[method]), va="center", ha="center", fontsize=9)
        detail.text(.88, y, str(counts[method]), va="center", ha="center", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_yticks(positions, methods)
    _color_foundation_ticks(ax, axis="y")
    ax.set_xlabel("Share of total time across fully measured folds (%)", fontsize=10)
    fig.suptitle(f"{task_name} · Where the compute goes", fontweight="bold")
    ax.grid(False)
    handles = [Patch(facecolor=PHASE_COLORS[phase]) for phase in PHASE_ORDER]
    labels = [PHASE_LABELS[phase] for phase in PHASE_ORDER]
    if cpu:
        handles.append(Patch(facecolor="white", edgecolor="#404850", hatch="//"))
        labels.append("CPU baseline (hatched)")
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    return _save(fig, out_dir, stem)
