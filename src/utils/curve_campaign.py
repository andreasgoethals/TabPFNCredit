"""Freeze train-only curve work and distribute its points across independent workers."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.methods.runtime_profile import get_profile
from src.utils.config_reader import load_config
from src.utils.file_hash import file_hash
from src.utils.paths import writable_results


PROTOCOLS = {"Experiment2": ("fixed_context", "context"), "Experiment3": ("fixed_prevalence", "prevalence")}


def plan_campaign(experiment, root, *, task=None, dataset=None, method=None):
    """Describe work from immutable row plans. Count an undecided roster without freezing it."""
    from TALENT.model.method_registry import get_method_spec
    from src.methods.method_names import FOUNDATION, method_class

    protocol, name = PROTOCOLS[experiment]
    config = load_config(experiment)
    if task not in (None, "pd", "lgd") or task == "lgd" and experiment == "Experiment3":
        raise ValueError(f"Unknown track for {experiment}: {task}")
    folder = Path(root) / experiment.lower() / "manifests" / name
    entries, pending = [], []
    for track in ("pd", "lgd"):
        if (task and task != track) or (track == "lgd" and experiment == "Experiment3"):
            continue
        models = list(config["methods"][track])
        tfms = [m for m in models if method_class(m) == FOUNDATION]
        if len(tfms) not in (0, 2):
            raise ValueError(f"Select two distinct Experiment 1 foundation models for {track}.")
        if method and method not in models:
            continue
        for ds in sorted(config["datasets"][track]):
            if dataset and ds != dataset:
                continue
            path = folder / track / (ds + ".npz")
            with np.load(path, allow_pickle=False) as rows:
                meta = json.loads(rows["metadata"].item())
                if (meta["protocol"], meta["task"], meta["dataset"], meta["folds"]) != (protocol, track, ds, 5):
                    raise ValueError(f"Unexpected sampling plan at {path}")
                if name == "context":
                    settings = rows["context_sizes"].tolist()
                    draws = rows["draws_per_size"].tolist()
                    largest = max(settings)
                else:
                    settings = rows["target_bps"].tolist()
                    draws = [1] * len(settings)
                    membership = rows["outer_fold"]
                    negatives = np.bincount(membership[rows["default_priority"] < 0], minlength=6)[1:]
                    panels = negatives + rows["default_counts"][-1]
                    largest = int(panels.sum() - panels.min())
            fingerprint = file_hash(path)
            for m in ([method] if method else models):
                spec = get_method_spec(m)
                if not (spec.supports_classification if track == "pd" else spec.supports_regression):
                    raise ValueError(f"{m} does not support {track}.")
                if spec.train_row_limit and spec.train_row_limit < largest:
                    raise ValueError(f"{m} accepts {spec.train_row_limit:,} training rows; {ds} requires {largest:,}.")
                entries.append(dict(task=track, dataset=ds, method=m, plan=path.relative_to(root).as_posix(),
                                    fingerprint=fingerprint, settings=settings, draws=draws, folds=meta["folds"],
                                    device="gpu" if get_profile(m).prefers_gpu else "cpu"))
            if not tfms and not method:
                pending.append(dict(task=track, dataset=ds, fits=2 * meta["folds"] * sum(draws)))
    if not entries:
        raise ValueError("No matching dataset and enabled method in this curve experiment.")
    return dict(version=1, experiment=experiment, protocol=protocol, entries=entries, pending=pending)


def write_campaign(plan, root):
    if plan["pending"]:
        raise ValueError("The two foundation models per track must be selected before the full campaign can run.")
    data = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    folder = writable_results(Path(root) / plan["experiment"].lower() / "manifests" / "campaigns")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (hashlib.sha256(data).hexdigest() + ".json")
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        f.write(data)
        tmp = Path(f.name)
    try:
        try:
            os.link(tmp, target)
        except FileExistsError:
            if target.read_bytes() != data:
                raise ValueError(f"Conflicting campaign file at {target}")
    finally:
        tmp.unlink(missing_ok=True)
    return target


def run_worker(manifest, root, device, index, workers):
    """Worker i runs positions i, i + workers, ... in its device-specific schedule."""
    from src.methods.curve_runner import run_curve_point

    if workers < 1 or not 0 <= index < workers or device not in ("cpu", "gpu"):
        raise ValueError("Select cpu or gpu and a zero-based worker index below the worker count.")
    manifest = Path(manifest)
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.stem:
        raise ValueError("The frozen campaign changed.")
    campaign = json.loads(data)
    if campaign["version"] != 1 or campaign["pending"]:
        raise ValueError("Unsupported or incomplete campaign.")
    key = "context" if campaign["protocol"] == "fixed_context" else "prevalence_bps"
    offset = completed = 0
    for item in campaign["entries"]:
        if item["device"] != device:
            continue
        path = Path(root) / item["plan"]
        if file_hash(path) != item["fingerprint"]:
            raise ValueError(f"Row plan changed: {path.name}")
        for value, draws in zip(item["settings"], item["draws"], strict=True):
            count = draws * item["folds"]
            for position in range((index - offset) % workers, count, workers):
                fold, draw = divmod(position, draws)
                run_curve_point(path, item["method"], fold + 1, draw=draw + 1,
                                output_root=root, **{key: value})
                completed += 1
            offset += count
    return completed
