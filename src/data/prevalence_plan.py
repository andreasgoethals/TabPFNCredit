"""Nested default-prevalence panels within five fixed outer folds."""

from decimal import Decimal
from pathlib import Path

import numpy as np

from src.data.curve_partitions import borrower_groups, outer_partitions, save_row_plan
from src.utils.config_reader import load_config
from src.utils.paths import find_processed_dir


def prevalence_plan(y, targets_bps, *, folds, seed, groups=None):
    """Keep every nondefault and assign defaults one reproducible order per panel."""
    y = np.asarray(y).reshape(-1)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("The prevalence sweep requires binary labels coded 0 and 1.")
    targets = np.asarray(targets_bps)
    if (targets.ndim != 1 or not len(targets) or not np.issubdtype(targets.dtype, np.integer)
            or np.any((targets <= 0) | (targets >= 10000)) or np.any(np.diff(targets) <= 0)):
        raise ValueError("Prevalence targets must increase in whole basis points between 0 and 10000.")
    membership = np.empty(len(y), dtype=np.int16)
    priority = np.full(len(y), -1, dtype=np.int32)
    quotas = np.empty((len(targets), folds), dtype=np.int32)
    for fold, (_, panel) in enumerate(outer_partitions(y, folds=folds, seed=seed, labels=y, groups=groups)):
        membership[panel] = fold + 1
        positives = panel[y[panel] == 1]
        rng = np.random.default_rng([seed, fold + 1, 1])
        priority[rng.permutation(positives)] = np.arange(len(positives))
        negatives = len(panel) - len(positives)
        counts = np.rint(negatives * (targets / (10000 - targets))).astype(int)
        if not negatives or counts[0] < 2 or counts[-1] > len(positives):
            raise ValueError("The panel cannot support the requested default counts.")
        quotas[:, fold] = counts
    return {"outer_fold": membership, "default_priority": priority, "target_bps": targets,
            "default_counts": quotas, "row_order": np.random.default_rng([seed, 0]).permutation(len(y))}


def prevalence_rows(plan, fold, target_bps):
    positions = np.flatnonzero(plan["target_bps"] == target_bps)
    counts = plan["default_counts"]
    if len(positions) != 1 or not 1 <= fold <= counts.shape[1]:
        raise ValueError("Choose a saved prevalence setting and outer fold.")
    membership = plan["outer_fold"]
    priority = plan["default_priority"]
    order = plan["row_order"]
    selected = order[(priority < counts[positions[0], membership - 1])[order]]
    return selected[membership[selected] != fold], selected[membership[selected] == fold]


def write_prevalence_plans(out_dir: Path):
    from src.methods.method_runner import _fold_inputs

    config = load_config("Experiment3")
    split, curve = config["split"], config["imbalance"]
    def basis_points(key):
        value = Decimal(str(curve[key])) * 10000
        if value != int(value):
            raise ValueError("Prevalence values must be representable in whole basis points.")
        return int(value)
    low, high, step = (basis_points(key) for key in ("minority_proportion_min", "minority_proportion_max", "minority_proportion_step"))
    if step <= 0 or low > high or (high - low) % step:
        raise ValueError("Prevalence steps must reach both endpoints.")
    targets = np.arange(low, high + 1, step)
    for dataset in sorted(config["datasets"]["pd"]):
        processed = find_processed_dir("pd", dataset)
        if processed is None:
            raise FileNotFoundError(f"Processed inputs missing for pd/{dataset}.")
        y = np.load(processed / "y.npy", allow_pickle=False, mmap_mode="r")
        groups = borrower_groups("pd", dataset, processed, y)
        rows = prevalence_plan(y, targets, folds=split["cv_splits"], seed=split["seed"], groups=groups)
        metadata = {"version": 1, "protocol": "fixed_prevalence", "task": "pd", "dataset": dataset,
                    "seed": split["seed"], "folds": split["cv_splits"], "grouped_by_customer": groups is not None,
                    "inputs": dict(_fold_inputs(processed))}
        yield save_row_plan(out_dir / "pd" / (dataset + ".npz"), rows, metadata)
