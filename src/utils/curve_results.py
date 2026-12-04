"""Read completed train-only curve measurements separately from the original sweeps."""

import json
import math
import warnings
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from src.utils.paths import analysis_results_root, experiment_results_dir, results_root
from src.utils.file_hash import file_hash


_PROTOCOLS = {
    "fixed_context": ("experiment2", "context_rows"),
    "fixed_prevalence": ("experiment3", "default_prevalence"),
}
_COLUMNS = ["dataset", "method", "setting", "score"]


def _source(root):
    if root is not None:
        return Path(root)
    selected = analysis_results_root()
    if (selected / "revision_sources.json").is_file():
        return selected
    return results_root() if selected.name == "results" and selected.parent.name == "archive" else selected


def curve_plans(protocol, task, *, root=None):
    """Read the predeclared settings, repeat counts and test-panel sizes."""
    experiment, _ = _PROTOCOLS[protocol]
    name = "context" if protocol == "fixed_context" else "prevalence"
    folder = _source(root) / experiment / "manifests" / name / task
    plans = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["metadata"].item())
            if (meta["protocol"], meta["task"], meta["dataset"]) != (protocol, task, path.stem):
                raise ValueError(f"Misidentified row plan: {path.name}")
            if name == "context":
                settings = arrays["context_sizes"]
                repeats = arrays["draws_per_size"]
                panels = [len(arrays[f"test_{f}"]) for f in range(1, meta["folds"] + 1)]
                if len(set(panels)) != 1:
                    raise ValueError(f"Inconsistent test-panel sizes in {path.name}")
                counts = None
            else:
                settings = arrays["target_bps"] / 10000
                repeats = np.ones(len(settings), dtype=int)
                counts = arrays["default_counts"]
                panels = None
        plans[path.stem] = dict(settings=settings, repeats=repeats, panels=panels,
                                defaults=counts, folds=meta["folds"], fingerprint=file_hash(path))
    if plans:
        first = next(iter(plans.values()))
        if any(not np.array_equal(p["settings"], first["settings"]) or
               not np.array_equal(p["repeats"], first["repeats"]) or p["folds"] != first["folds"]
               for p in plans.values()):
            raise ValueError("The datasets do not share the planned grid and repeat schedule.")
    return plans


def _read_point(path, protocol, task, axis, metric):
    with np.load(path, allow_pickle=False) as archive:
        if "predictions" not in archive.files:
            raise ValueError("Missing test predictions.")
        point = json.loads(archive["metadata"].item())
    dataset, method = path.parent.parent.name, path.parent.name
    if point["validation_rows"] != 0:
        raise ValueError("A curve receipt must have zero validation rows.")
    if (point["protocol"], point["task"], point["dataset"], point["method"]) != (protocol, task, dataset, method):
        raise ValueError("Result identity disagrees with its directory.")
    manifest = point["manifest_sha256"]
    if not isinstance(manifest, str) or not manifest.strip():
        raise ValueError("Missing row-plan fingerprint.")
    setting = point[axis]
    if protocol == "fixed_context":
        if type(setting) is not int or setting < 1:
            raise ValueError("Invalid labelled-context size.")
        name = f"context-{setting}"
    elif type(setting) not in (int, float) or not 0 < setting < 1:
        raise ValueError("Invalid default prevalence.")
    else:
        bps = round(setting * 10000)
        if setting != bps / 10000:
            raise ValueError("Prevalence must match the saved basis-point setting.")
        name = f"prevalence-bps-{bps}"
    fold, draw, folds, draws = (point[key] for key in ("outer_fold", "draw", "n_folds", "planned_draws"))
    if not all(type(v) is int for v in (fold, draw, folds, draws)) or not (1 <= fold <= folds and 1 <= draw <= draws):
        raise ValueError("Invalid fold or draw index.")
    if path.stem != f"{name}-fold-{fold}-draw-{draw}":
        raise ValueError("Result identity disagrees with its filename.")
    score = point["metrics"].get(metric)
    if type(score) not in (int, float) or not math.isfinite(score):
        score = np.nan
    return dataset, method, setting, score, fold, draw, folds, draws, manifest, point["model_signature"]


def curve_observations(protocol, task, *, root=None, methods=None):
    """Read each individual receipt once and retain the identities of unreadable files."""
    experiment, axis = _PROTOCOLS[protocol]
    if task not in ("pd", "lgd") or (protocol == "fixed_prevalence" and task != "pd"):
        raise ValueError(f"Unknown track for {protocol}: {task!r}")
    folder = experiment_results_dir(_source(root), experiment) / protocol / task
    rows = []
    unreadable = []
    pattern = "context" if protocol == "fixed_context" else "prevalence-bps"
    selected = None if methods is None else set(methods)
    for path in folder.glob(f"*/*/{pattern}-*-fold-*-draw-*.npz"):
        if selected is not None and path.parent.name not in selected:
            continue
        try:
            rows.append(_read_point(path, protocol, task, axis, "AUC" if task == "pd" else "R2"))
        except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, AttributeError):
            unreadable.append(path)
    columns = [*_COLUMNS, "fold", "draw", "folds", "draws", "manifest", "model_signature"]
    return pd.DataFrame(rows, columns=columns), unreadable


def curve_fold_scores(protocol, task, *, root=None, plans=None, methods=None):
    """Keep complete method/setting means from a single row plan per dataset."""
    plans = curve_plans(protocol, task, root=root) if plans is None else plans
    points, unreadable = curve_observations(protocol, task, root=root, methods=methods)
    if unreadable:
        warnings.warn(f"Skipped {len(unreadable)} unreadable or misidentified point files.", stacklevel=2)
    if points.empty:
        return pd.DataFrame(columns=[*_COLUMNS, "fold", "draws"])
    if points.groupby("method").model_signature.nunique().gt(1).any():
        raise ValueError("Method settings or software differ across curve points. Select a single campaign.")
    mixed = points.groupby("dataset").manifest.transform("nunique").gt(1)
    if mixed.any():
        warnings.warn("Omitted datasets with conflicting revision row plans.", stacklevel=2)

    complete = []
    for key, group in points.loc[~mixed].groupby(["dataset", "method", "setting"]):
        dataset, _, setting = key
        plan = plans.get(dataset)
        if plan is None or group.manifest.iloc[0] != plan["fingerprint"]:
            raise ValueError(f"Missing or different row plan for {dataset}")
        index = np.flatnonzero(plan["settings"] == setting)
        if (len(index) != 1 or group.folds.iloc[0] != plan["folds"]
                or group.draws.iloc[0] != plan["repeats"][index[0]]):
            raise ValueError(f"Receipt schedule disagrees with the row plan for {dataset}")
        if (group.folds.nunique() != 1 or group.draws.nunique() != 1
                or len(group) != group.folds.iloc[0] * group.draws.iloc[0]
                or group.duplicated(["fold", "draw"]).any() or group.score.isna().any()):
            continue
        for fold, score in group.groupby("fold").score.mean().items():
            complete.append((*key, score, fold, int(plan["repeats"][index[0]])))
    return pd.DataFrame(complete, columns=[*_COLUMNS, "fold", "draws"])


def load_revision_scores(protocol, task, *, root=None, plans=None, methods=None):
    """Average equally across outer folds after averaging the draws within each fold."""
    folds = curve_fold_scores(protocol, task, root=root, plans=plans, methods=methods)
    return folds.groupby(["dataset", "method", "setting"], as_index=False).score.mean()


def selected_curve_protocol(base, experiment):
    exp = experiment.lower()
    if exp not in ("experiment2", "experiment3"):
        return None
    protocol, name = ("fixed_context", "context") if exp == "experiment2" else ("fixed_prevalence", "prevalence")
    manifest = base / "revision_sources.json"
    if manifest.is_file():
        rule = json.loads(manifest.read_bytes()).get("policy", {}).get(exp, {})
        if rule.get("protocol") == protocol:
            return protocol
    if (base / exp / "manifests" / name).is_dir():
        return protocol
    return None
