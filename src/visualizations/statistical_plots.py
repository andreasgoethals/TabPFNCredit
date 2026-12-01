"""Dataset-level comparisons for the Experiment 1 statistical notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.methods.method_names import display_name, method_class_color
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
        ax.scatter(values, np.full(len(values), y), s=18, alpha=.7, color=method_class_color(method),
                   label="Dataset" if y == 0 else None)
        ax.scatter(medians[method], y, color="#263746", marker="D", s=32,
                   label="Median" if y == 0 else None)
        if len(values) < reference_count:
            ax.text(1.01, y, f"n = {len(values)}/{reference_count}", transform=ax.get_yaxis_transform(),
                    va="center", color="0.35", fontsize=9)
    ax.axvline(0, color="0.4", lw=1, ls="--")
    ax.set_yticks(range(len(medians)), [display_name(m) for m in medians.index])
    ax.set_xlabel(f"Paired difference in {_pretty_metric(metric)} (method minus {display_name(reference)})")
    ax.set_title(f"{task} · Dataset-level differences from {display_name(reference)}")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    return _save(fig, folder, f"{task.lower()}_stat_effects")


def p_values(values, title, stem, folder):
    """Plot unrounded probabilities on a log scale, with the testing threshold."""
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.2, .5 * len(values) + 2)), layout="constrained")
    # Keep underflowed values visible and label them explicitly at the display floor.
    floor = min(.001, max(1e-300, values[values > 0].min())) if (values > 0).any() else 1e-16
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


def probability_regions(rows, task, metric, folder):
    """Posterior mass of each practical-difference region for each comparison."""
    if not rows:
        return
    frame = pd.DataFrame.from_dict(rows, orient="index")
    fig, ax = plt.subplots(figsize=(10, max(3.6, .48 * len(frame) + 2.3)), layout="constrained")
    left = np.zeros(len(frame))
    for key, label, colour in (("P_right", "First model above margin", "#0072B2"),
                               ("P_rope", "Within margin", "#c5cbd0"),
                               ("P_left", "Second model above margin", "#D55E00")):
        percent = frame[key].to_numpy() * 100
        ax.barh(frame.index, percent, left=left, color=colour, height=.56, label=label)
        for y, (start, width) in enumerate(zip(left, percent)):
            if width >= 10:
                ax.text(start + width / 2, y, f"{width:.0f}%", ha="center", va="center",
                        color="#233343" if key == "P_rope" else "white")
        left += percent
    ax.set_xlim(0, 100)
    ax.set_xlabel("Posterior mean signed-rank mass (%)")
    ax.set_title(f"{task} · Practical differences in {_pretty_metric(metric)} (equivalence ±{frame.rope.iloc[0]:g})")
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    ax.grid(False)
    return _save(fig, folder, f"{task.lower()}_stat_probability")
