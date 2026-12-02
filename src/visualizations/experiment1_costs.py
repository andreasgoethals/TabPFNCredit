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


def _phase_means(panel):
    values = phase_summary(panel, "mean").sort_values("total")
    return values[list(PHASE_ORDER)], values["total"]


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
        return "0 s"
    if value < 1:
        return f"{value:.2f} s"
    if value < 600:
        return f"{value:.0f} s"
    return f"{value / 60:.0f} min"


def cost_phase_bars(panel, task_name, out_dir):
    """Paired panels on a common scale, with totals formed within each fold."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator
    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = f"{task_name.lower()}_cost_by_phase"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    means = phase_summary(panel, "mean").sort_values("total")
    medians = phase_summary(panel, "median").reindex(means.index)
    methods = means.index.tolist()
    cpu = _cpu_methods(panel)
    positions = np.arange(len(methods))[::-1]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, layout="constrained",
                             figsize=(12, max(4.5, .76 * len(methods) + 1.8)))
    values = np.r_[means.to_numpy().ravel(), medians.to_numpy().ravel()]
    positive = values[np.isfinite(values) & (values > 0)]
    floor = positive.min() / 2.5 if positive.size else .001
    ceiling = positive.max() * 5 if positive.size else 1
    for ax, summary, title in zip(axes, (means, medians), ("Mean fold time", "Median fold time")):
        ax.set_xscale("log")
        ax.set_xlim(floor, ceiling)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        ax.set_axisbelow(True)
        ax.grid(axis="x", which="major", color="#aebbc4", lw=.65)
        ax.grid(axis="x", which="minor", color="#dce2e6", lw=.4)
        for phase, offset in zip((*PHASE_ORDER, "total"), (.29, .095, -.095, -.29)):
            raw = summary[phase].to_numpy(dtype=float)
            end = np.where(np.isfinite(raw) & (raw > 0), raw, floor)
            bars = ax.barh(positions + offset, end - floor, left=floor, height=.15,
                           color=PHASE_COLORS[phase], edgecolor="white", linewidth=.3, zorder=2)
            for y, item, x, method, bar in zip(positions + offset, raw, end, methods, bars):
                if method in cpu:
                    bar.set_hatch("///")
                label = _fmt_seconds(item) if np.isfinite(item) else "unavailable"
                if phase == "hpo_time" and item == 0:
                    label = "none"
                ax.annotate(label, (x, y), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=8, color="#263544")
        ax.set_title(title, fontsize=12)
        ax.set_yticks(positions, methods)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", visible=False)
    _color_foundation_ticks(axes[0], axis="y")
    fig.suptitle(f"{task_name} · Time per fold by stage and in total", fontweight="bold")
    for ax in axes:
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
