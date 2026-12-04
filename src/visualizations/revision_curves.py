"""Learning-curve designs and measured performance across comparable datasets."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter

from src.data.dataset_names import display_name as dataset_name, sort_datasets
from src.methods.method_names import FOUNDATION, display_name, method_class
from src.utils.config_reader import load_config
from src.utils.paths import analysis_results_root, archive_summary_dir
from src.utils.curve_results import curve_plans, load_revision_scores
from src.visualizations.experiment_plots import _save, _sweep_colors, ranked_foundation_methods

__all__ = ["curve_plans", "load_revision_scores", "selected_curve_scores", "plot_sampling_design", "plot_performance", "performance_report"]


def selected_curve_scores(protocol, task, *, plans):
    """Report the current Experiment 1 leaders, using confirmed slots in a curves-only checkout."""
    roster = load_config("Experiment2")
    tfms = roster["foundation_models"][task]
    if archive_summary_dir(analysis_results_root()) is None:
        tfms = ranked_foundation_methods(task) or tfms
    baselines = [name for name in roster["methods"][task] if method_class(name) != FOUNDATION]
    return load_revision_scores(protocol, task, plans=plans, methods=[*tfms, *baselines])


def plot_sampling_design(protocol, task, plans, *, out_dir):
    """Draw the sampling schedule from saved rows, independently of model completion."""
    if not plans:
        return "The row plans are not available in the selected results."
    plan = next(iter(plans.values()))
    settings = plan["settings"]
    teal, blue = "#00796B", "#386A90"
    fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
    if protocol == "fixed_context":
        repeats = plan["repeats"]
        ax.step(settings, repeats, where="mid", color=blue, lw=2)
        ax.scatter(settings, repeats, color=teal, s=12, zorder=3)
        ax.set_xscale("log")
        # Label the first and last size at each change in replication.
        ticks = [settings[0], *settings[:-1][np.diff(repeats) != 0], settings[-1]]
        if ticks[-1] / ticks[-2] < 1.3:
            ticks.pop(-2)
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
        ax.tick_params(which="minor", bottom=False)
        ax.set_yticks(sorted(set(repeats)))
        ax.set_ylim(0, max(repeats) + 1)
        ax.set_xlabel("Labelled training rows (log scale)")
        ax.set_ylabel("Training draws per fold")
        ax.set_title(f"{task.upper()} · More training draws at small sample sizes", loc="left")
        test = plan["panels"][0]
        report = (f"{len(plans)} datasets, {len(settings)} training sizes from {settings[0]:,} to "
                  f"{settings[-1]:,} rows. Each of {plan['folds']} folds has a fixed test panel of {test:,} rows.")
    else:
        order = sorted(plans, key=lambda d: plans[d]["defaults"][0].mean())
        counts = [plans[d]["defaults"][0] for d in order]
        lows, highs = np.array([(c.min(), c.max()) for c in counts]).T
        y = np.arange(len(order))
        ax.barh(y, [c.mean() for c in counts], height=.54, color=blue)
        for i, (low, high) in enumerate(zip(lows, highs)):
            ax.annotate(str(low) if low == high else f"{low}–{high}", (high, i),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_yticks(y, [dataset_name(d) for d in order])
        ax.set_xlim(0, max(highs) * 1.15)
        ax.set_xlabel("Defaults in one held-out fold")
        ax.set_title(f"Test defaults at {settings[0]:.2%} target prevalence", loc="left")
        ax.grid(axis="y", visible=False)
        report = (f"{len(plans)} datasets, {len(settings)} prevalence settings from {settings[0]:.2%} to "
                  f"{settings[-1]:.0%}. At the lowest rate the individual test folds contain "
                  f"{min(lows)} to {max(highs)} defaults.")
    _save(fig, out_dir, f"{task}_{protocol}_design")
    return report


def _axis(ax, protocol, *, log=False):
    if protocol == "fixed_context":
        if log:
            ax.set_xscale("log")
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def plot_performance(protocol, task, plans, scores, *, out_dir, view):
    """Draw only completed settings. Missing measurements interrupt a curve."""
    if view not in ("average", "relative", "datasets"):
        raise ValueError(f"Unknown curve view: {view}")
    if scores.empty or not plans:
        return
    metric = "AUC" if task == "pd" else "R²"
    context = protocol == "fixed_context"
    settings = next(iter(plans.values()))["settings"]
    datasets = sort_datasets(plans)
    methods = sorted(scores.method.unique())
    colours = _sweep_colors(methods)
    panels = view == "datasets"
    if panels:
        ncol = 2 if len(datasets) == 4 else min(3, len(datasets))
        nrow = math.ceil(len(datasets) / ncol)
        frames = [scores.loc[scores.dataset.eq(d)].pivot(index="setting", columns="method", values="score")
                  for d in datasets]
        titles = [dataset_name(d) for d in datasets]
    else:
        # Compare equally weighted datasets on the same roster at every setting.
        from src.utils.config_reader import get_config_dir
        import yaml

        config = get_config_dir("Experiment2" if context else "Experiment3")
        filename = "context.yaml" if context else "training.yaml"
        design = yaml.safe_load((config / filename).read_text())
        expected = design[task]["expected_datasets"] if context else design["expected_datasets"]
        if len(plans) != expected:
            return
        grouped = scores.groupby(["setting", "method"]).score
        frame = grouped.mean().where(grouped.count().eq(len(datasets))).unstack().reindex(settings)
        if view == "relative":
            # A method's own observed maximum is meaningful only on a finished curve.
            frame = frame.dropna(axis=1)
            peaks = frame.max()
            frame = frame.loc[:, peaks.gt(0)].div(peaks[peaks.gt(0)]) * 100
        if frame.dropna(how="all").empty:
            return
        nrow = ncol = 1
        frames, titles = [frame], [""]
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, sharex=panels, sharey=True,
                            figsize=(4.0*ncol+.8, 2.45*nrow+1.15) if panels else (8, 4.3),
                            layout="constrained")
    if panels:
        fig.get_layout_engine().set(w_pad=.10, h_pad=.06, wspace=.06)
    legend = {}
    for ax, frame, title in zip(axes.flat, frames, titles):
        frame = frame.reindex(settings)
        for method in frame.columns:
            if frame[method].notna().any():
                line, = ax.plot(settings, frame[method], color=colours[method], lw=1.35,
                                marker="o", markersize=2.2, markeredgewidth=0, label=display_name(method))
                legend[method] = line
        if panels and frame.dropna(how="all").empty:
            ax.text(.5, .5, "Awaiting fits", ha="center", transform=ax.transAxes, fontsize=9, color=".4")
        _axis(ax, protocol, log=context and not panels)
        ax.set_xlim(settings[0], settings[-1])
        if context and not panels:
            ticks = [s for s in (50, 100, 200, 400, 800, 1600, 3200, 6400, 12800) if s < settings[-1] / 1.18]
            ax.set_xticks([*ticks, settings[-1]])
        else:
            # Include the observed endpoints, especially the rarest default rate.
            ax.set_xticks([settings[0], settings[-1] / 3, 2 * settings[-1] / 3, settings[-1]])
        if panels:
            ax.set_title(title, fontsize=11)
    for ax in list(axes.flat)[len(frames):]:
        ax.set_visible(False)
    comparison = {"datasets": "by dataset", "relative": "relative to each method’s peak",
                  "average": "across datasets"}[view]
    fig.suptitle(f"{task.upper()} · {metric} {comparison}", fontweight="bold")
    fig.supxlabel(("Labelled training rows" + (" (log scale)" if not panels else "")) if context
                  else "Target default rate in training and testing", fontsize=11)
    fig.supylabel(f"Percentage of peak mean {metric}" if view == "relative" else f"Mean held-out {metric}",
                  fontsize=11)
    fig.legend(handles=[legend[m] for m in methods if m in legend], loc="outside upper center",
               bbox_to_anchor=(.5, 0), ncol=min(4, len(legend)), frameon=False, fontsize=10)
    _save(fig, out_dir, f"{task}_{protocol}_{view}")


def performance_report(scores, plans):
    if scores.empty:
        return "No method has completed all five folds and scheduled draws at a setting."
    total = sum(len(plan["settings"]) for plan in plans.values())
    counts = scores.groupby("method").size()
    return "\n".join(f"{display_name(m)}: {n:,} of {total:,} dataset settings complete."
                      for m, n in counts.items())
