"""Dataset-level comparisons for the Experiment 1 statistical notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from src.methods.method_names import (
    FOUNDATION, METHOD_CLASS_COLORS, METHOD_CLASS_ORDER, METHOD_DISPLAY_NAMES,
    display_name, method_class, method_class_color,
)
from src.visualizations.experiment_plots import _pretty_metric, _save


def paired_differences(scores, reference, metric, task, folder):
    """Show the distribution of paired dataset differences for each method."""
    if reference not in scores:
        return
    differences = scores.drop(columns=reference).sub(scores[reference], axis=0).dropna(axis=1, how="all")
    medians = differences.median().sort_values()
    if medians.empty:
        return
    fig, ax = plt.subplots(figsize=(10, max(4, .31 * len(medians) + 2.2)), layout="constrained")
    reference_count = scores[reference].count()
    for y, method in enumerate(medians.index):
        values = differences[method].dropna()
        ax.scatter(values, np.full(len(values), y), s=18, alpha=.7, color=method_class_color(method))
        ax.scatter(medians[method], y, color="#263746", marker="D", s=32)
        if len(values) < reference_count:
            ax.text(1.01, y, f"n = {len(values)}/{reference_count}", transform=ax.get_yaxis_transform(),
                    va="center", color="0.35", fontsize=9)
    ax.axvline(0, color="0.4", lw=1, ls="--")
    ax.set_yticks(range(len(medians)), [display_name(m) for m in medians.index])
    ax.set_xlabel(f"Paired difference in {_pretty_metric(metric)} (method minus {display_name(reference)})")
    ax.set_title(f"{task} · Dataset-level differences from {display_name(reference)}")
    ax.grid(axis="y", visible=False)
    families = {method_class(m) for m in medians.index}
    handles = [Line2D([], [], linestyle="", marker="o", color=METHOD_CLASS_COLORS[family],
                      label=family) for family in METHOD_CLASS_ORDER if family in families]
    handles.append(Line2D([], [], linestyle="", marker="D", color="#263746", label="Dataset median"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)),
               frameon=False, fontsize=9)
    return _save(fig, folder, f"{task.lower()}_stat_effects")


def p_values(values, title, stem, folder, *, one_row=False):
    """Plot unrounded probabilities on a log scale, with the testing threshold."""
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return
    floor = min(.001, max(1e-300, values[values > 0].min())) if (values > 0).any() else 1e-16
    if one_row:
        fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
        x = np.arange(len(values))
        plotted = values.clip(lower=floor)
        ax.scatter(x, plotted, s=54, color="#24718b", zorder=3)
        for pos, value, shown in zip(x, values, plotted):
            ax.annotate(f"{value:.2g}" if value else "below numerical precision",
                        (pos, shown), xytext=(0, 7), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9)
        ax.axhline(.05, color=".40", linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_ylim(min(float(plotted.min()), .05) / 5, max(1, float(plotted.max()) * 4))
        ax.set_xlim(-.48, len(values) - .52)
        ax.set_xticks(x, values.index)
        ax.set_ylabel("p-value (log scale)")
        ax.set_title(title + "\nDashed line marks p = 0.05", fontsize=13, fontweight="bold")
        ax.grid(axis="x", visible=False)
        return _save(fig, folder, stem)
    fig, ax = plt.subplots(figsize=(9, max(3.2, .5 * len(values) + 2)), layout="constrained")
    for y, value in enumerate(values):
        x = max(value, floor)
        ax.scatter(x, y, s=60, color="#0072B2", marker="o" if value else "<")
        ax.annotate(f"{value:.2g}" if value else "below numerical precision", (x, y),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    ax.axvline(.05, color="0.4", ls="--", label="5% threshold")
    ax.set_xscale("log")
    ax.set_yticks(range(len(values)), values.index)
    ax.set_ylim(len(values) - .45, -.7)
    ax.set_xlabel("p-value (log scale)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", frameon=False)
    return _save(fig, folder, stem)


def holm_comparisons(tables, task, metric, folder):
    """Count all tested method pairs below the threshold before and after adjustment."""
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    y = np.arange(len(tables))
    for offset, key, label, colour in ((-.17, "p_unadjusted", "Unadjusted", "#9abac9"),
                                       (.17, "p_holm", "Holm-adjusted", "#0072B2")):
        counts = [int(t[key].le(.05).sum()) for t in tables.values()]
        bars = ax.barh(y + offset, counts, height=.28, color=colour, label=label)
        ax.bar_label(bars, padding=4)
    ax.set_yticks(y, tables.keys())
    ax.set_xlim(0, max(1, max(len(t) for t in tables.values())) * 1.08)
    ax.set_xlabel("Method pairs with p ≤ 0.05")
    ax.set_title(f"{task} · Pairwise tests of {_pretty_metric(metric)} ({len(next(iter(tables.values())))} pairs)")
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    return _save(fig, folder, f"{task.lower()}_stat_holm")


def probability_regions(rows, task, metric, folder, *, samples=None):
    """Probability simplex for each signed-rank comparison, with a common density scale."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon

    if not rows:
        return None
    h = np.sqrt(3) / 2
    vertices = np.array([[0, 0], [.5, h], [1, 0]])
    centre = vertices.mean(axis=0)
    ncols = min(3, len(rows))
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, layout="constrained",
                             figsize=(3.25 * ncols + .55, 2.85 * nrows + 1.16))
    samples = samples or {}
    norm = LogNorm(1, max(2, max((len(draws) for draws in samples.values()), default=0)))
    foundation_names = {name for method, name in METHOD_DISPLAY_NAMES.items()
                        if method_class(method) == FOUNDATION}
    density = None
    for ax, (pair, result) in zip(axes.flat, rows.items()):
        first, second = pair.split(" vs ", 1)
        means = np.array([result["P_right"], result["P_rope"], result["P_left"]])
        outline = Polygon(vertices, closed=True, facecolor="#f4f7f8", edgecolor="#486574", lw=1.1)
        ax.add_patch(outline)
        if pair in samples:
            xy = samples[pair] @ vertices
            density = ax.hexbin(xy[:, 0], xy[:, 1], gridsize=37, extent=(0, 1, 0, h),
                                mincnt=1, cmap="Blues", norm=norm, linewidths=0, zorder=2)
            density.set_clip_path(outline)
        for midpoint in (vertices + np.roll(vertices, 1, axis=0)) / 2:
            ax.plot([centre[0], midpoint[0]], [centre[1], midpoint[1]], "--",
                    color="#82929d", lw=.7, zorder=3)
        ax.scatter(*(means @ vertices), marker="D", s=38, facecolor="white", edgecolor="#172d40",
                   linewidth=1.15, zorder=4, clip_on=False)
        for x, name, share, align in ((0, first, means[0], "left"), (1, second, means[2], "right")):
            ax.text(x, -.045, name, va="top", ha=align, fontsize=9,
                    color="crimson" if name in foundation_names else "#243544",
                    fontweight="bold" if name in foundation_names else "normal")
            ax.text(x, -.12, f"{share:.1%}", va="top", ha=align, fontsize=9)
        ax.text(.5, h+.035, f"Practical tie (±{result['rope']:g})\n{means[1]:.1%}", va="bottom",
                ha="center", fontsize=9)
        ax.set(xlim=(-.045, 1.045), ylim=(-.20, h+.16), aspect="equal")
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    fig.suptitle(f"{task} · Bayesian signed-rank comparisons of {_pretty_metric(metric)}",
                 fontweight="bold", fontsize=15)
    mean_key = Line2D([], [], marker="D", ls="", mfc="white", mec="#172d40", ms=6)
    fig.legend([mean_key], ["Posterior mean"], loc="outside lower center", frameon=False, fontsize=9)
    if density is not None:
        cb = fig.colorbar(density, ax=list(axes.flat[:len(rows)]), location="bottom",
                          shrink=.47, aspect=40, pad=.025)
        cb.set_label("Posterior draws per bin (log scale)", fontsize=9)
        cb.ax.tick_params(labelsize=8)
    return _save(fig, folder, f"{task.lower()}_stat_probability")
