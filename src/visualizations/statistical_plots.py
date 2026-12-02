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
    """Show omnibus p-values in a compact strip or individual comparisons on a log scale."""
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return
    floor = min(.001, max(1e-300, values[values > 0].min())) if (values > 0).any() else 1e-16
    if one_row:
        from matplotlib.patches import Rectangle

        fig, ax = plt.subplots(figsize=(8, 1.35), layout="constrained")
        ax.set(xlim=(0, len(values)), ylim=(0, 1))
        ax.axis("off")
        for i, (name, value) in enumerate(values.items()):
            significant = value <= .05
            ax.add_patch(Rectangle((i+.025, .06), .95, .76,
                                   facecolor="#e2eef3" if significant else "#f2f3f4",
                                   edgecolor="none"))
            ax.text(i+.5, .61, name, ha="center", va="center", fontsize=9.5)
            shown = f"{value:.2g}" if value else "< machine precision"
            ax.text(i+.5, .29, shown, ha="center", va="center", fontsize=12,
                    fontweight="bold", color="#174e66" if significant else "#414b50")
        ax.set_title(title + " · p-values", fontsize=12, fontweight="bold", loc="left")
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
    """Draw signed-rank posteriors on the probability simplex, including mass on its edges."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    if not rows:
        return None
    h = np.sqrt(3) / 2
    vertices = np.array([[0, 0], [.5, h], [1, 0]])
    centre = vertices.mean(axis=0)
    mid = (vertices + np.roll(vertices, -1, axis=0)) / 2
    ncols = min(3, len(rows))
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, layout="constrained",
                             figsize=(3.45*ncols, 2.85*nrows + .75))
    samples = samples or {}
    foundation_names = {name for method, name in METHOD_DISPLAY_NAMES.items()
                        if method_class(method) == FOUNDATION}
    for ax, (pair, result) in zip(axes.flat, rows.items()):
        first, second = pair.split(" vs ", 1)
        for j, fill in enumerate(("#edf3f7", "#f7f4e9", "#eff5f0")):
            ax.add_patch(Polygon([vertices[j], mid[j], centre, mid[j-1]],
                                 facecolor=fill, edgecolor="none"))
        for middle in mid:
            ax.plot([centre[0], middle[0]], [centre[1], middle[1]], "--",
                    color="#82929d", lw=.65)
        ax.add_patch(Polygon(vertices, fill=False, edgecolor="#586b76", lw=1))
        if pair in samples:
            draw = samples[pair]
            positions = np.linspace(0, len(draw)-1, min(len(draw), 4000), dtype=int)
            xy = draw[positions] @ vertices
            ax.scatter(xy[:, 0], xy[:, 1], s=3, color="#126187", alpha=.13,
                       edgecolors="none", rasterized=True, zorder=3)
            # Draws on an edge have an exactly zero third component. Use the same
            # line-width scale across panels so concentrated draws stay visible.
            steps = np.linspace(0, 1, 21)
            for outside in range(3):
                start, end = (outside + 1) % 3, (outside + 2) % 3
                on_edge = np.isclose(draw[:, outside], 0, atol=1e-14, rtol=0)
                if not on_edge.any():
                    continue
                bins = np.histogram(np.clip(draw[on_edge, end], 0, 1), bins=steps)[0]
                coords = vertices[start] + steps[:, None] * (vertices[end] - vertices[start])
                segments = np.stack((coords[:-1], coords[1:]), axis=1)
                ax.add_collection(LineCollection(segments[bins > 0], color="#126187",
                                  linewidths=14 * np.sqrt(bins[bins > 0] / len(draw)), zorder=4))
        for j, (name, key) in enumerate(((first, "P_right_is_max"),
                                         (f"Practical tie (±{result['rope']:g})", "P_rope_is_max"),
                                         (second, "P_left_is_max"))):
            x, y = vertices[j]
            above = j == 1
            align = ("left", "center", "right")[j]
            probability = result[key]
            label = (f"{probability:.1%}" if probability in (0, 1) or .001 <= probability <= .999
                     else "<0.1%" if probability < .001 else ">99.9%")
            ax.text(x, y + (.045 if above else -.052),
                    f"{name}\n{label}", va="bottom" if above else "top",
                    ha=align, fontsize=9, linespacing=1.2,
                    color="crimson" if name in foundation_names else "#243544",
                    fontweight="bold" if name in foundation_names else "normal")
        ax.set(xlim=(-.045, 1.045), ylim=(-.22, h+.21), aspect="equal")
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    fig.supxlabel("Thicker edge segments contain more posterior draws.", fontsize=9, color="#344c5b")
    fig.suptitle(f"{task} · Bayesian signed-rank comparisons of {_pretty_metric(metric)}",
                 fontweight="bold", fontsize=14)
    return _save(fig, folder, f"{task.lower()}_stat_probability")
