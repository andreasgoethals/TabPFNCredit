"""Plots for the paired Vehicle Loan and HMEQ checks in the PD notebook."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.vehicle_context import HEAD_START, OUTPUT, SIZES
from src.visualizations.experiment_plots import _save


def vehicle_results(folder=OUTPUT):
    records = []
    for fold in range(1, 6):
        fixed_test = None
        for size in SIZES:
            base = None
            for method, bonus, label in (
                ("tabpfn_v2", False, "TabPFNv2"),
                ("tabpfn_real", False, "Real-TabPFN"),
                ("tabpfn_v2", True, "TabPFNv2 + extra labels"),
            ):
                p = Path(folder) / f"fold{fold}-{size}-{method}{'-headstart' if bonus else ''}.npz"
                if not p.is_file():
                    return pd.DataFrame()
                with np.load(p) as run:
                    test = run["test"]
                    if fixed_test is None:
                        fixed_test = test
                    if not np.array_equal(test, fixed_test):
                        raise ValueError("Vehicle Loan test panels differ")
                    support = run["support"]
                    if len(support) != size + (HEAD_START if bonus else 0):
                        raise ValueError("Unexpected labelled context size")
                    if base is not None and not np.array_equal(support[:size], base):
                        raise ValueError("Models did not share the same base context")
                    base = support[:size]
                    records.append(
                        {"fold": fold, "context": size, "model": label, "auc": float(run["auc"])}
                    )
    return pd.DataFrame(records)


def plot_vehicle(frame, out_dir):
    """Show the effect of extra labels and a change of checkpoint in absolute AUC."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    wide = frame.pivot(index=["fold", "context"], columns="model", values="auc")
    means = wide.groupby("context").mean()
    changes = wide.sub(wide["TabPFNv2"], axis=0).groupby("context").mean()
    baseline = means["TabPFNv2"]
    positions = np.arange(len(means))
    reference_color = "#43494c"
    panels = [
        ("Keep TabPFN v2 and add 96 labelled loans",
         "Both scores come from the same model.", "TabPFNv2 + extra labels",
         "Before", "After 96 more loans", "o", "#247286",
         [f"{n:,} → {n + HEAD_START:,}" for n in means.index]),
        ("Keep the labelled loans and switch models",
         "Real-TabPFN saw Vehicle Loan during pretraining.", "Real-TabPFN",
         "TabPFN v2", "Real-TabPFN", "D", "#9d4957",
         [f"{n:,} each" for n in means.index]),
    ]
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(10.8, 4.65))
    fig.subplots_adjust(left=.117, right=.9, bottom=.16, top=.59, wspace=.66)
    fig.suptitle("Vehicle Loan · What helps when labelled loans are scarce?",
                 y=.97, fontsize=15, fontweight="bold")
    fig.text(.5, .86, "Mean AUC across five folds. Both predictions use the same 1,024 held-out loans in each fold. Higher is better.",
             ha="center", fontsize=10)
    low, high = means.min().min(), means.max().max()
    padding = max(.004, (high - low) * .10)
    for ax, (title, subtitle, model, before, after, end_marker, color, row_labels) in zip(
        axes, panels, strict=True
    ):
        ax.text(0, 1.43, title, transform=ax.transAxes, ha="left", fontsize=11, fontweight="bold")
        ax.text(0, 1.30, subtitle, transform=ax.transAxes, ha="left", fontsize=9, color=".26")
        ax.legend(handles=[
            Line2D([], [], marker="o", mfc="white", mec=reference_color, ls="", label=before),
            Line2D([], [], marker=end_marker, color=color, ls="", label=after),
        ], loc="lower left", bbox_to_anchor=(-.025, 1.05), ncol=2, frameon=False,
           borderaxespad=0, columnspacing=.9, handletextpad=.25, fontsize=9)
        ax.text(-.04, 1.005, "Labelled loans", transform=ax.transAxes, ha="right", fontsize=8.5)
        ax.text(1.05, 1.005, "AUC gain", transform=ax.transAxes, ha="left", fontsize=8.5)
        for pos, n in zip(positions, means.index, strict=True):
            a, b = baseline.loc[n], means.loc[n, model]
            ax.plot([a, b], [pos - .10, pos + .10], lw=1.6, color=color, zorder=2)
            ax.scatter(a, pos - .10, marker="o", facecolor="white", edgecolor=reference_color,
                       linewidth=1.2, s=40, zorder=3)
            ax.scatter(b, pos + .10, marker=end_marker, color=color, s=34, zorder=3)
            ax.text(1.05, pos, f"{changes.loc[n, model]:+.4f}".replace("-", "−"),
                    transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=color)
        ax.set_yticks(positions, labels=row_labels, fontsize=9.5)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_ylim(len(positions) - .55, -.5)
        ax.set_xlim(low - padding, high + padding)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="x", color=".86", linewidth=.6)
        ax.grid(axis="y", visible=False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("Mean test AUC", fontsize=10)
    _save(fig, out_dir, "pd_vehicle_context_checks")
    return means.join(changes[["Real-TabPFN", "TabPFNv2 + extra labels"]].add_prefix("Difference: "))


def add_hmeq_ablation(frame, folder):
    protocol = folder / "protocol.json"
    if not protocol.is_file():
        return frame
    if json.loads(protocol.read_bytes()).get("method") != "tabpfn_v3_5":
        raise ValueError("The HMEQ refits must use TabPFN-3.5.")
    rows = []
    for fold in range(1, 6):
        target = None
        for variant, name in (
            ("all", "TabPFN-3.5 refit: all features"),
            ("without_debtinc", "TabPFN-3.5 refit: without DEBTINC"),
        ):
            path = folder / f"{fold}-{variant}.npz"
            if not path.is_file():
                return frame
            with np.load(path) as rec:
                if target is None:
                    target = rec["y"]
                elif not np.array_equal(target, rec["y"]):
                    raise ValueError("HMEQ ablation test panels differ")
                rows.append({"fold": fold, "model": name, "auc": float(rec["auc"])})
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def plot_hmeq(scores, out_dir):
    """Distinguish model comparisons, held-out restrictions and genuine refits."""
    groups = [
        ("Benchmark predictions", [
            ("tabpfn_v3_5", "TabPFN-3.5"), ("catboost", "CatBoost"), ("LogReg", "Logistic regression")]),
        ("Same TabPFN-3.5, different test rows", [
            ("TabPFN-3.5: near matches excluded", "Near matches excluded"),
            ("TabPFN-3.5: DEBTINC present", "Debt-to-income recorded"),
            ("TabPFN-3.5: DEBTINC missing", "Debt-to-income missing")]),
        ("Feature and label controls", [
            ("Boosting: All features", "Boosting · all features"),
            ("Boosting: Without DEBTINC", "Boosting · omit debt-to-income"),
            ("Boosting: Missingness only", "Boosting · missingness flags only"),
            ("DEBTINC missing indicator", "Debt-to-income missing flag alone"),
            ("Boosting: Shuffled training labels", "Boosting · shuffle training labels")]),
        ("Paired TabPFN-3.5 refits", [
            ("TabPFN-3.5 refit: all features", "Fit with all features"),
            ("TabPFN-3.5 refit: without DEBTINC", "Refit without debt-to-income")]),
    ]
    entries = [(heading, [(model, label) for model, label in items if model in set(scores.model)])
               for heading, items in groups]
    entries = [(heading, items) for heading, items in entries if items]
    if not entries:
        return
    fig, axes = plt.subplots(len(entries), 1, sharex=True, figsize=(8.6, 1.1 + .43 * len(set(scores.model))
                                                                   + .68 * len(entries)),
                             height_ratios=[len(items) for _, items in entries], layout="constrained")
    for ax, (heading, items) in zip(np.atleast_1d(axes), entries):
        for y, (model, label) in enumerate(items):
            vals = scores.loc[scores.model.eq(model), "auc"].dropna()
            ax.scatter(vals, y + np.linspace(-.12, .12, len(vals)), s=21, facecolor="white",
                       edgecolor="#277686", lw=.8, zorder=3)
            ax.scatter(vals.mean(), y, s=32, marker="D", color="#283f52", zorder=4)
            ax.text(1.015, y, f"{vals.mean():.4f}", va="center", fontsize=9,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(items)), labels=[label for _, label in items])
        ax.set_ylim(len(items)-.45, -.55)
        ax.set_title(heading, loc="left", fontsize=10, fontweight="bold")
        ax.axvline(.5, ls="--", lw=.8, color=".45")
        ax.grid(axis="y", visible=False)
    fig.suptitle("HMEQ · Can near matches or missing values explain the high AUC?", fontweight="bold")
    axes[-1].set_xlabel("Held-out AUC (0.5 = chance)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], ls="", marker="o", mec="#277686", mfc="white", label="One fold"),
                        Line2D([], [], ls="", marker="D", color="#283f52", label="Mean across folds")],
               loc="outside lower center", ncol=2, frameon=False)
    _save(fig, out_dir, "pd_hmeq_audit")
