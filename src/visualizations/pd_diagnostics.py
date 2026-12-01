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
    wide = frame.pivot(index=["fold", "context"], columns="model", values="auc")
    fig, (ax, delta) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    means = wide.groupby("context").mean()
    differences = wide.sub(wide["TabPFNv2"], axis=0).groupby("context").mean()
    for name, style, color in (
        ("TabPFNv2", "o-", "#0072B2"),
        ("Real-TabPFN", "s--", "#D55E00"),
        ("TabPFNv2 + extra labels", "^:", "#009E73"),
    ):
        ax.plot(means.index, means[name], style, color=color, label=name)
        if name != "TabPFNv2":
            delta.plot(differences.index, differences[name], style, color=color)
    delta.axhline(0, color="0.5", lw=0.8)
    for panel in (ax, delta):
        panel.set_xscale("log", base=2)
        panel.set_xticks(SIZES, labels=SIZES)
        panel.set_xlabel("Base labelled context (rows)")
    ax.set_ylabel("Mean held-out AUC")
    delta.set_ylabel("AUC gain over TabPFNv2")
    ax.set_title("Held-out discrimination")
    delta.set_title("Paired change in AUC")
    fig.suptitle("Vehicle Loan · Effect of labelled context", fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    _save(fig, out_dir, "pd_vehicle_context_checks")
    return means.join(
        differences[["Real-TabPFN", "TabPFNv2 + extra labels"]].add_prefix("Difference: ")
    )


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
    fig, ax = plt.subplots(figsize=(10, max(5, .47 * scores.model.nunique() + 2.2)), layout="constrained")
    names = {
        "tabpfn_v3_5": "TabPFN-3.5",
        "LogReg": "Logistic regression",
        "catboost": "CatBoost",
    }
    for i, (_, values) in enumerate(scores.groupby("model", sort=False).auc):
        ax.scatter(values, i + np.linspace(-.13, .13, len(values)), s=35, color="#0072B2",
                   alpha=.72, label="Outer fold" if i == 0 else None)
        ax.scatter(values.mean(), i, s=48, marker="D", color="#233343", label="Fold mean" if i == 0 else None)
    ax.set_yticks(
        range(scores.model.nunique()), labels=[names.get(m, m) for m in scores.model.unique()]
    )
    ax.invert_yaxis()
    ax.set_title("HMEQ · Held-out discrimination under the feature checks")
    ax.set_xlabel("Held-out AUC")
    ax.axvline(.5, ls="--", lw=1, color="0.4", label="Chance (0.5)")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    _save(fig, out_dir, "pd_hmeq_audit")
