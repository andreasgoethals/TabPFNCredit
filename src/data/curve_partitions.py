"""Outer partitions and immutable row manifests for the revised learning curves."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.utils.paths import find_raw_path, raw_file_for, writable_results


def borrower_groups(task, dataset, processed, y):
    """Align Bank Loan Status customer groups to the processed observations."""
    if (task, dataset) != ("pd", "0009.bank_status"):
        return None
    import pandas as pd

    stem = find_raw_path(task, dataset)
    if stem is None:
        raise FileNotFoundError("Bank Loan Status requires the original customer grouping.")
    raw = pd.read_csv(raw_file_for(stem, ".csv"), usecols=["Customer ID", "Loan Status", "Current Credit Balance"])
    raw = raw.dropna(subset=["Loan Status"])
    labels = raw["Loan Status"].map({"Fully Paid": 0, "Charged Off": 1})
    columns = json.loads((processed / "info.json").read_text())["numerical_cols"]
    balance = np.load(processed / "N.npy", mmap_mode="r")[:, columns.index("Current Credit Balance")]
    if (raw["Customer ID"].isna().any() or not np.array_equal(labels, np.asarray(y).reshape(-1))
            or not np.array_equal(raw["Current Credit Balance"].to_numpy(dtype=balance.dtype), balance, equal_nan=True)):
        raise ValueError("Bank Loan Status IDs do not align with the processed rows.")
    return pd.factorize(raw["Customer ID"], sort=False)[0]


def outer_partitions(y, *, folds, seed, labels=None, groups=None):
    if groups is not None:
        from sklearn.model_selection import StratifiedGroupKFold

        yield from StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(y, labels, groups)
        return
    from TALENT.benchmark import iter_shuffled_fold_indices

    for development, _, test in iter_shuffled_fold_indices(
        len(y), cv=folds, val_fraction=0, seed=seed, stratify=labels,
    ):
        # Stable source order before applying the experiment's independent draw seed.
        yield np.sort(development), test


def save_row_plan(target: Path, rows, metadata):
    """Publish a complete file once and reject an incompatible existing manifest."""
    target = writable_results(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {**rows, "metadata": json.dumps(metadata, sort_keys=True)}
    with NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as pending:
        path = Path(pending.name)
    try:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        try:
            os.link(path, target)
        except FileExistsError:
            with np.load(target, allow_pickle=False) as existing:
                if set(existing.files) != arrays.keys() or any(
                    not np.array_equal(existing[key], value) for key, value in arrays.items()
                ):
                    raise FileExistsError(f"Different row plan exists at {target}. Choose a new output directory.")
    finally:
        path.unlink(missing_ok=True)
    return target
