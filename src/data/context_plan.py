"""Reproducible row selections for the Experiment 2 labelled-context curves."""

from pathlib import Path

import numpy as np
import yaml

from src.data.curve_partitions import borrower_groups, outer_partitions, save_row_plan
from src.utils.config_reader import get_config_dir, load_config
from src.utils.paths import find_processed_dir


def context_sizes(first: int, maximum: int, steps: int) -> list[int]:
    """Include the common endpoint once, even when it falls between grid points."""
    if not 0 < steps <= first <= maximum or first % steps:
        raise ValueError("The first context must allow equally spaced integer steps.")
    sizes = [first]
    start = first
    while start < maximum:
        end = min(start * 2, maximum)
        sizes.extend(range(start + start // steps, end + 1, start // steps))
        start *= 2
    if sizes[-1] != maximum:
        sizes.append(maximum)
    return sizes


def _nested_rows(rows, sizes, labels, rng):
    """Build shared prefixes, stratifying each requested PD size to its fold rate."""
    if sizes[-1] > len(rows):
        raise ValueError(f"Requested {sizes[-1]} rows from a pool of {len(rows)}.")
    if labels is None:
        return rng.choice(rows, size=sizes[-1], replace=False)

    positive = labels[rows] == 1
    n_pos = int(positive.sum())
    n_neg = len(rows) - n_pos
    if min(n_pos, n_neg) == 0 or sizes[0] < 2:
        raise ValueError("Each PD sample needs both outcomes.")
    sizes = np.asarray(sizes)
    pos_counts = np.clip(np.rint(sizes * (n_pos / len(rows))).astype(int),
                         np.maximum(1, sizes - n_neg), np.minimum(n_pos, sizes - 1))
    neg_counts = sizes - pos_counts
    positives = rng.choice(rows[positive], size=pos_counts[-1], replace=False)
    negatives = rng.choice(rows[~positive], size=neg_counts[-1], replace=False)
    ordered = np.empty(sizes[-1], dtype=rows.dtype)
    start = pos_start = neg_start = 0
    for stop, pos_stop, neg_stop in zip(sizes, pos_counts, neg_counts):
        block = ordered[start:stop]
        cut = pos_stop - pos_start
        block[:cut] = positives[pos_start:pos_stop]
        block[cut:] = negatives[neg_start:neg_stop]
        rng.shuffle(block)
        start, pos_start, neg_start = stop, pos_stop, neg_stop
    return ordered


def context_plan(y, task, settings, *, folds, seed, groups=None, sampling_capacity=None):
    """Return original row positions. Draws share the same held-out panel in each fold."""
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or task not in ("pd", "lgd"):
        raise ValueError("A PD or LGD plan requires one target per row.")
    opts = settings[task]
    sizes = context_sizes(settings["first_context"], opts["max_context"],
                          settings["steps_per_doubling"])
    # JSON stores these row-count keys as strings in saved plans.
    rules = sorted((int(last), n) for last, n in settings["draws_through"].items())
    draws = [next((n for last, n in rules if size <= last), 1) for size in sizes]
    if min(draws) < 1 or draws != sorted(draws, reverse=True):
        raise ValueError("The number of context draws must be positive and non-increasing.")

    labels = y if task == "pd" else None
    if labels is not None:
        classes, counts = np.unique(labels, return_counts=True)
        if not np.array_equal(classes, [0, 1]) or counts.min() < folds:
            raise ValueError("Each PD outer fold requires defaults and non-defaults.")
    splits = outer_partitions(y, folds=folds, seed=seed, labels=labels, groups=groups)
    membership = np.empty(len(y), dtype=np.int32)
    plan = {"outer_fold": membership, "context_sizes": np.array(sizes),
            "draws_per_size": np.array(draws)}
    for fold, (development, held_out) in enumerate(splits, 1):
        membership[held_out] = fold
        test_rng = np.random.default_rng([seed, fold, 0])
        test = _nested_rows(held_out, [opts["test_rows"]], labels, test_rng)
        plan[f"test_{fold}"] = np.sort(test)
        for draw in range(1, draws[0] + 1):
            requested = [size for size, n in zip(sizes, draws) if n >= draw]
            rng = np.random.default_rng([seed, fold, draw])
            if task == "lgd" and draw == 1 and sampling_capacity is not None:
                # A shorter plotted endpoint must preserve every previously drawn prefix.
                order = _nested_rows(development, [sampling_capacity], None, rng)
                if len(order) < requested[-1]:
                    raise ValueError("The grid exceeds the common training capacity")
                order = order[:requested[-1]]
            else:
                order = _nested_rows(development, requested, labels, rng)
            plan[f"train_{fold}_{draw}"] = order
    return plan


def write_context_plans(out_dir: Path, task: str | None = None):
    """Save each panel and nested context order with its processed-input fingerprints."""
    from src.methods.method_runner import _fold_inputs

    if task not in (None, "pd", "lgd"):
        raise ValueError("Select pd or lgd.")
    config = load_config("Experiment2")
    settings = yaml.safe_load((get_config_dir("Experiment2") / "context.yaml").read_text())
    split = config["split"]
    for track in ((task,) if task else ("pd", "lgd")):
        datasets = config["datasets"][track]
        if len(datasets) != settings[track]["expected_datasets"]:
            raise ValueError(f"Check the Experiment 2 dataset selection for {track}.")
        sources = {}
        for dataset in sorted(datasets):
            processed = find_processed_dir(track, dataset)
            if processed is None:
                raise FileNotFoundError(f"Processed inputs missing for {track}/{dataset}.")
            sources[dataset] = processed
        folds = split["cv_splits"]
        capacity = None
        if track == "lgd":
            lengths = [len(np.load(p / "y.npy", mmap_mode="r")) for p in sources.values()]
            capacity = min(n - (n + folds - 1) // folds for n in lengths)
        for dataset, processed in sources.items():
            y = np.load(processed / "y.npy", allow_pickle=False, mmap_mode="r")
            groups = borrower_groups(track, dataset, processed, y)
            rows = context_plan(y, track, settings, folds=folds, seed=split["seed"],
                                groups=groups, sampling_capacity=capacity)
            task_settings = {k: v for k, v in settings.items() if k not in ("pd", "lgd") or k == track}
            metadata = {"version": 2, "protocol": "fixed_context", "task": track, "dataset": dataset,
                        "seed": split["seed"], "folds": folds, "settings": task_settings,
                        "sampling_capacity": capacity, "grouped_by_customer": groups is not None,
                        "inputs": dict(_fold_inputs(processed))}
            yield save_row_plan(out_dir / track / (dataset + ".npz"), rows, metadata)
