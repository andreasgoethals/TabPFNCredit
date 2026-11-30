"""Result storage: one JSON + one .npz per (experiment, task, dataset, method[, sweep_point]).

Layout
------
Experiment 0 and 1 store fold metrics alongside predictions, for example::

    output/experiment1/results/pd/0001.gmsc/xgboost.json
    output/experiment1/results/pd/0001.gmsc/xgboost.npz
    output/experiment1/results/pd/0001.gmsc/xgboost__HPO.json
    output/experiment1/results/pd/0001.gmsc/xgboost__HPO.npz

Experiment 2 and 3 pack sweep points inside method JSON files or job-specific
shards. A point keeps its row-budget or minority-fraction suffix, for example
``tabpfn_v3__row20000``. Readers also accept archived result directories
with the layout ``<base>/<experiment>/<task>/<dataset>/``.

Use :func:`build_method_name` to construct the right suffix.

Rationale
---------
Each method publishes a JSON record and, when available, a prediction archive.
Concurrent writers serialize the final replacements for each result. The JSON
record marks completion after predictions have been published.

Public API
----------
* :func:`save_method` -- write the JSON + npz for one (dataset, method[, sweep_point]).
* :func:`load_method` -- inverse: returns ``{fold_id: fold_dict}``.
* :func:`has_complete_result` -- skip helper for resumable re-runs.
* :func:`scan_results` -- yield ``(experiment, task, dataset, method, payload)``
  tuples for every result file under a results root.
* :func:`build_method_name` -- ``(method, sweep_axis, sweep_value)`` -> filename stem.
* :func:`parse_method_name` -- inverse: split ``"xgboost__row20000"`` into parts.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from src.utils.paths import experiment_results_dir, writable_results
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

from filelock import FileLock
import numpy as np

logger = logging.getLogger(__name__)


_ARRAY_KEYS = ("y_true", "y_prob", "y_pred", "val_y_true", "val_y_prob")
_SCALAR_KEYS_PER_FOLD = (
    "metrics", "fit_time", "predict_time", "hpo_time", "fit_role", "parameter_training_time",
    "device", "threshold",
    "used_hpo", "hpo_n_trials", "hpo_config", "measurements", "provenance",
    "n_clipped_below", "n_clipped_above",
)


def _canonical_fold(fold: Mapping[str, Any]) -> dict:
    result = dict(fold)
    if "train_time" in result:
        legacy = result.pop("train_time")
        if "fit_time" in result and result["fit_time"] != legacy:
            raise ValueError("Conflicting fit_time and train_time in a fold")
        result["fit_time"] = legacy
    return result


def _fold_scalars(fold: Mapping[str, Any]) -> dict:
    fold = _canonical_fold(fold)
    return {k: _to_jsonable(fold.get(k)) for k in _SCALAR_KEYS_PER_FOLD}


def _result_paths(
    base: Path, experiment: str, task: str, dataset: str, method: str
) -> Tuple[Path, Path]:
    out_dir = experiment_results_dir(base, experiment) / task.lower() / dataset
    return out_dir / f"{method}.json", out_dir / f"{method}.npz"


def save_method(
    method_results: Mapping[int, Mapping[str, Any]],
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method: str,
) -> Tuple[Path, Path]:
    """Persist all folds of one ``(dataset, method)`` in one JSON + one npz.

    ``method_results`` is the dict returned by
    :func:`src.methods.method_runner.run_talent_method`
    (``{fold_id: fold_dict}``). Existing files are overwritten atomically.
    """
    writable_results(base)
    if not method_results:
        raise ValueError(f"save_method called with empty results for {method}")

    json_path, npz_path = _result_paths(base, experiment, task, dataset, method)

    json_path.parent.mkdir(parents=True, exist_ok=True)

    # ------ JSON (scalars only) -----------------------------------------
    payload: Dict[str, Any] = {
        "experiment": experiment.lower(),
        "task": task.lower(),
        "dataset": dataset,
        "method": method,
        "folds": {},
    }
    for fold_id, fold in sorted(method_results.items()):
        payload["folds"][str(fold_id)] = _fold_scalars(fold)
    payload["info"] = _to_jsonable(next(iter(method_results.values())).get("info", {}))
    payload["aggregates"] = _aggregate(payload["folds"])
    payload["n_folds"] = len(payload["folds"])

    arrays: Dict[str, np.ndarray] = {}
    for fold_id, fold in method_results.items():
        for k in _ARRAY_KEYS:
            v = fold.get(k)
            if v is None:
                continue
            arrays[f"fold_{fold_id}_{k}"] = np.asarray(v)
    # Prepare both files before retiring an existing completion marker. Replicas
    # may finish together; publish their pairs under a single dataset lock.
    with TemporaryDirectory(dir=json_path.parent, prefix=".publish-") as temp:
        scalar = Path(temp) / "result.json"
        predictions = Path(temp) / "result.npz"
        scalar.write_text(json.dumps(payload, indent=2))
        if arrays:
            np.savez_compressed(predictions, **arrays)
        with FileLock(json_path.parent / ".publish.lock"):
            json_path.unlink(missing_ok=True)
            if arrays:
                os.replace(predictions, npz_path)
            else:
                npz_path.unlink(missing_ok=True)
            os.replace(scalar, json_path)
    return json_path, npz_path


def load_method(
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method: str,
) -> Dict[int, Dict[str, Any]]:
    """Inverse of :func:`save_method` -- returns ``{fold_id: fold_dict}``."""
    json_path, npz_path = _result_paths(base, experiment, task, dataset, method)
    if not json_path.exists():
        raise FileNotFoundError(json_path)

    payload = json.loads(json_path.read_text())
    arrays: Dict[str, np.ndarray] = {}
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}

    out: Dict[int, Dict[str, Any]] = {}
    for fold_id_str, fold in payload["folds"].items():
        fold_id = int(fold_id_str)
        fold_dict = _canonical_fold(fold)
        fold_dict["fold_id"] = fold_id
        fold_dict["info"] = payload.get("info", {})
        fold_dict["method"] = method
        fold_dict["dataset"] = dataset
        fold_dict["task"] = task
        for k in _ARRAY_KEYS:
            key = f"fold_{fold_id}_{k}"
            if key in arrays:
                fold_dict[k] = arrays[key]
        out[fold_id] = fold_dict
    return out


def scan_results(base: Path) -> Iterator[Tuple[str, str, str, str, Dict[str, Any]]]:
    """Walk every JSON result file and yield ``(experiment, task, dataset, method, payload)``.

    Packed files (Experiment 2/3 -- one ``<method>.json`` holding many sweep
    points under ``payload["points"]``) are expanded: each point is yielded as
    its own logical result, with ``method`` set to the point name and a payload
    carrying that point's ``folds`` / ``aggregates``.
    """
    if not base.exists():
        return
    for json_path in base.rglob("*.json"):
        # Path: results/<experiment>/<task>/<dataset>/<method>.json
        parts = json_path.relative_to(base).parts
        if len(parts) == 5 and parts[1] == "results":
            parts = (parts[0], *parts[2:])
        if len(parts) != 4 or parts[1] not in ("pd", "lgd"):
            continue  # not our layout (e.g. summaries/)
        experiment, task, dataset, method_file = parts
        method = method_file[:-5]  # strip .json
        try:
            payload = json.loads(json_path.read_text())
        except json.JSONDecodeError:
            logger.warning(f"Skipping malformed JSON: {json_path}")
            continue
        if isinstance(payload, dict) and "points" in payload:
            info = payload.get("info", {})
            for point_name, entry in (payload.get("points") or {}).items():
                point_payload = dict(entry)
                point_payload["folds"] = {k: _canonical_fold(v) for k, v in entry["folds"].items()}
                point_payload.setdefault("info", info)
                yield experiment, task, dataset, point_name, point_payload
        else:
            if "folds" in payload:
                payload["folds"] = {k: _canonical_fold(v) for k, v in payload["folds"].items()}
            yield experiment, task, dataset, method, payload


# ============================================================================
#  Helpers
# ============================================================================

def _aggregate(folds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Mean / std for every numeric metric across folds."""
    metric_names: set = set()
    for fold in folds.values():
        m = fold.get("metrics") or {}
        metric_names.update(m.keys())
    out: Dict[str, Dict[str, float]] = {}
    for name in sorted(metric_names):
        values = []
        for fold in folds.values():
            v = (fold.get("metrics") or {}).get(name)
            if v is None:
                continue
            try:
                fv = float(v)
                if fv != fv:  # NaN
                    continue
                values.append(fv)
            except (TypeError, ValueError):
                continue
        if values:
            out[name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "n": len(values),
            }
    return out


def _to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def has_complete_result(
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method: str,
    expected_folds: int,
    require_predictions: bool = False,
) -> bool:
    """Return True iff a ``<method>.json`` with ``expected_folds`` folds exists.

    Used by every experiment driver to **skip** (dataset, method) cells that
    already have complete results -- so re-running an experiment over a
    partial sweep is safe.
    """
    json_path, npz_path = _result_paths(base, experiment, task, dataset, method)
    if not json_path.exists():
        return False
    try:
        payload = json.loads(json_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    folds = payload.get("folds") or {}
    if not isinstance(folds, dict) or any(not isinstance(fold, dict) for fold in folds.values()):
        return False
    if not require_predictions:
        return len(folds) >= int(expected_folds)
    if not folds or len(folds) != expected_folds:
        return False
    first = 0 if "0" in folds else 1
    if set(folds) != {str(i) for i in range(first, first + expected_folds)}:
        return False
    try:
        with ZipFile(npz_path) as predictions:
            names = set(predictions.namelist())
    except (FileNotFoundError, BadZipFile):
        return False
    return all(f"fold_{i}_{key}.npy" in names for i in folds for key in ("y_true", "y_pred"))


# ============================================================================
#  Packed results (Experiment 2 / 3) -- many sweep points in ONE file
# ============================================================================
#
# Experiments 2 & 3 sweep over many points per (dataset, method) cell. Writing
# one ``<method>__<suffix>.{json,npz}`` per point creates tens of thousands of
# tiny files and exhausts the project-storage inode quota (~150k inodes/TB).
# Instead we PACK every point of a cell into a single ``<method>.json``:
#
#     {"experiment","task","dataset","method","packed":true,
#      "points": {"<method>__rowN": {"folds":{...},"aggregates":{...},"n_folds":k}, ...},
#      "info": {...}}
#
# No npz is written (predictions are dropped for these experiments). The SLURM
# generator keeps all of a cell's points in ONE array task, so the
# read-modify-write below is a safe single writer -- no file lock needed.

def _scalars_payload(method_results: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    """Build the metrics-only ``{folds, aggregates, n_folds}`` block for a result."""
    folds = {
        str(fid): _fold_scalars(fold)
        for fid, fold in sorted(method_results.items())
    }
    return {"folds": folds, "aggregates": _aggregate(folds), "n_folds": len(folds)}


def _packed_stem(method_base: str, shard: Optional[str]) -> str:
    """Filename stem for a cell's packed file: unsharded, or a per-task shard."""
    return method_base if shard in (None, "") else f"{method_base}__shard_{shard}"


def _packed_shard_paths(out_dir: Path, method_base: str) -> list[Path]:
    """Every packed JSON for a cell: the unsharded file PLUS per-task shards.

    Experiment 2/3 split a single cell's sweep points across MANY array tasks
    so they run in parallel; each task writes its OWN ``<method>__shard_<id>.json``
    (sole writer, no lock). Skip-checks, resubmit gap-scans and the summariser
    therefore read the UNION across these shard files plus any legacy unsharded
    ``<method>.json`` (older runs / local single-process runs).
    """
    paths: list[Path] = []
    base_path = out_dir / f"{method_base}.json"
    if base_path.exists():
        paths.append(base_path)
    paths.extend(sorted(out_dir.glob(f"{method_base}__shard_*.json")))
    return paths


def save_packed_point(
    method_results: Mapping[int, Mapping[str, Any]],
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method_base: str,
    point_name: str,
    shard: Optional[str] = None,
) -> Path:
    """Add/overwrite ONE sweep point inside the cell's packed file.

    Metrics only (no npz). When ``shard`` is given (the running array task's
    unique id) the point is written to a per-task ``<method_base>__shard_<id>.json``
    so MANY tasks can each own a disjoint subset of a cell's sweep points and
    run in parallel -- each shard file has a single writer, so this
    read-modify-write never races another writer. ``shard=None`` writes the
    legacy single ``<method_base>.json`` (local single-process runs). Written
    atomically. Skip / summarise / resubmit all read the union across shards.
    """
    writable_results(base)
    if not method_results:
        raise ValueError(f"save_packed_point called with empty results for {point_name}")
    out_dir = experiment_results_dir(base, experiment) / task.lower() / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{_packed_stem(method_base, shard)}.json"

    payload: Optional[Dict[str, Any]] = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text())
        except json.JSONDecodeError:
            payload = None  # truncated by an earlier kill -> start fresh
    if not isinstance(payload, dict) or "points" not in payload:
        payload = {
            "experiment": experiment.lower(), "task": task.lower(),
            "dataset": dataset, "method": method_base, "packed": True, "points": {},
        }

    payload["points"][point_name] = _scalars_payload(method_results)
    payload["n_points"] = len(payload["points"])
    if "info" not in payload:
        payload["info"] = _to_jsonable(next(iter(method_results.values())).get("info", {}))

    with TemporaryDirectory(dir=out_dir, prefix=".publish-") as temp:
        tmp = Path(temp) / "shard.json"
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, json_path)
    return json_path


def has_complete_packed_point(
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method_base: str,
    point_name: str,
    expected_folds: int,
) -> bool:
    """True iff ANY shard of the cell holds ``point_name`` with all folds.

    Unions over ``<method_base>.json`` and every ``<method_base>__shard_*.json``
    so a point computed by any array task (this submission or a previous one)
    counts as done -- the basis of resumable, parallel sweeps.
    """
    out_dir = experiment_results_dir(base, experiment) / task.lower() / dataset
    if not out_dir.exists():
        return False
    for json_path in _packed_shard_paths(out_dir, method_base):
        try:
            payload = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        point = (payload.get("points") or {}).get(point_name)
        if point and len(point.get("folds") or {}) >= int(expected_folds):
            return True
    return False


def complete_packed_points(
    *,
    base: Path,
    experiment: str,
    task: str,
    dataset: str,
    method_base: str,
    expected_folds: int,
) -> set:
    """Set of point names complete (``>= expected_folds``) across ALL the cell's shards.

    Parses each shard file ONCE (cheap), so the resubmit gap-scan can check
    thousands of sweep points per cell without re-reading per point.
    """
    out_dir = experiment_results_dir(base, experiment) / task.lower() / dataset
    done: set = set()
    if not out_dir.exists():
        return done
    for json_path in _packed_shard_paths(out_dir, method_base):
        try:
            payload = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for pname, entry in (payload.get("points") or {}).items():
            if len(entry.get("folds") or {}) >= int(expected_folds):
                done.add(pname)
    return done


# ============================================================================
#  Sweep-suffix helpers (Experiment 1 HPO mode / Exp 2 row_limit / Exp 3 minority_proportion)
# ============================================================================
#
# We keep the "one file per (dataset, method) cell" invariant by encoding any
# sweep axis as a suffix on the method name. Two suffixes can be combined
# (e.g. `xgboost__HPO__row20000`) when an experiment varies BOTH HPO and a
# sweep axis, but typically only one applies at a time.

_SWEEP_SEPARATOR = "__"


def _format_sweep_value(axis: str, value: Any) -> str:
    """Encode a sweep-point value into a filename-safe suffix.

    Rules:
      * Integers and bools render as themselves (`row20000`, `HPO`).
      * Floats render with the decimal replaced by ``p`` and four significant
        digits (`min0p1500`, `min0p0025`) so ordering is intuitive.
      * Strings render as-is.
    """
    if isinstance(value, bool):
        return f"{axis}{int(value)}"
    if isinstance(value, int):
        return f"{axis}{value}"
    if isinstance(value, float):
        # 4 sig figs, decimal -> 'p' (filesystem-safe)
        return f"{axis}{value:.4f}".replace(".", "p").rstrip("0").rstrip("p") + (
            "" if value != int(value) else "p0"
        )
    return f"{axis}{value}"


def build_method_name(method: str, sweep: Optional[Mapping[str, Any]] = None) -> str:
    """Compose a filename stem from ``method`` and an optional sweep dict.

    Example::

        >>> build_method_name("xgboost", {"row": 20000})
        'xgboost__row20000'
        >>> build_method_name("tabicl_v2", {"min": 0.0025})
        'tabicl_v2__min0p0025'
        >>> build_method_name("xgboost", {"HPO": True})
        'xgboost__HPO1'
    """
    if not sweep:
        return method
    suffixes = []
    for axis in sorted(sweep):
        value = sweep[axis]
        if axis.upper() == "HPO" and value is True:
            suffixes.append("HPO")
        elif axis.upper() == "HPO" and value is False:
            continue  # NO_HPO is the default; no suffix
        else:
            suffixes.append(_format_sweep_value(axis, value))
    if not suffixes:
        return method
    return method + _SWEEP_SEPARATOR + _SWEEP_SEPARATOR.join(suffixes)


def parse_method_name(filename_stem: str) -> Dict[str, Any]:
    """Inverse of :func:`build_method_name`.

    Returns ``{"method": <base>, "sweep": {axis: value, ...}}``. Unknown
    suffixes are returned verbatim as strings (the summariser keeps them).
    """
    parts = filename_stem.split(_SWEEP_SEPARATOR)
    base = parts[0]
    sweep: Dict[str, Any] = {}
    for piece in parts[1:]:
        if piece == "HPO":
            sweep["HPO"] = True
            continue
        # axisNNN or axisNpMMM -- split on first digit
        for i, ch in enumerate(piece):
            if ch.isdigit():
                axis = piece[:i]
                rest = piece[i:]
                try:
                    if "p" in rest:
                        sweep[axis] = float(rest.replace("p", "."))
                    else:
                        sweep[axis] = int(rest)
                except ValueError:
                    sweep[axis] = rest
                break
        else:
            sweep[piece] = True
    return {"method": base, "sweep": sweep}


__all__ = [
    "save_method", "load_method", "scan_results", "has_complete_result",
    "save_packed_point", "has_complete_packed_point", "complete_packed_points",
    "build_method_name", "parse_method_name",
]
