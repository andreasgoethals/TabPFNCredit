"""Polars-backed result aggregator.

Walks the JSON+npz layout produced by
:func:`src.utils.result_io.save_method` and emits two flat CSVs:

* ``<experiment>_per_fold.csv``   -- one row per (dataset, method, fold)
* ``<experiment>_per_method.csv`` -- one row per (dataset, method) with
  mean / std / median across folds.

Reads ``output/<experiment>/results/<task>/<dataset>/`` and the historical
``<base>/<experiment>/<task>/<dataset>/`` layout. Experiment 1 may append
``__HPO`` to a method name. Experiments 2 and 3 may store several sweep points
inside one packed JSON file or shard. The resulting table includes a method,
sweep axis and sweep value so readers can select the intended comparison.
Prediction arrays are kept separately and are not needed for these summaries.

Falls back to pandas if ``polars`` is not installed (warns once).
"""

from __future__ import annotations

import json
import logging
import math
from statistics import mean
import warnings
from pathlib import Path

from src.utils.paths import experiment_results_dir
from typing import Any, Dict, Iterable, List

logger = logging.getLogger(__name__)

try:
    import polars as pl
    _HAS_POLARS = True
except ImportError:  # pragma: no cover
    pl = None  # type: ignore
    _HAS_POLARS = False


def _iter_method_files(base: Path, experiment: str) -> Iterable[Path]:
    """Yield every ``<method>.json`` under ``<base>/<experiment>/<task>/<dataset>/``.

    The layout has exactly four path components below ``base``
    (``<experiment>/<task>/<dataset>/<method>.json``). Anything deeper
    (e.g. ``summaries/`` or ``.checkpoints/``) is ignored.
    """
    root = experiment_results_dir(base, experiment)
    if not root.exists():
        return
    for path in root.glob("*/*/*.json"):
        rel = path.relative_to(root).parts
        # Expect: (<experiment>, <task>, <dataset>, "<method>.json")
        if rel[0] not in ("pd", "lgd"):
            continue
        if experiment.lower() == "experiment1" and not path.stem.endswith("__HPO") and path.with_name(path.stem + "__HPO.json").is_file():
            continue
        yield path


def _split_sweep_suffix(method_stem: str):
    """Parse a (possibly multi-axis) method stem into its sweep components.

    Delegates to :func:`src.utils.result_io.parse_method_name`, which is the
    canonical inverse of ``build_method_name`` and handles MULTIPLE suffixes
    (e.g. ``xgboost__HPO__row5000`` -> base ``xgboost`` + ``{HPO: True,
    row: 5000}``). Returns ``(bare_method, hpo_mode, sweep_axis, sweep_value)``
    where ``sweep_axis``/``sweep_value`` describe the first NON-HPO axis
    (None for a plain or HPO-only method), and ``hpo_mode`` is "HPO" or
    "NO_HPO".
    """
    from src.utils.result_io import parse_method_name

    parsed = parse_method_name(method_stem)
    base = parsed["method"]
    sweep = parsed["sweep"]  # {axis: value, ...}; HPO -> True

    hpo_mode = "HPO" if sweep.get("HPO") is True else "NO_HPO"
    # The primary (non-HPO) sweep axis, mapped to a readable name.
    _axis_names = {"row": "row_limit", "min": "minority_proportion"}
    sweep_axis = None
    sweep_value = None
    for axis, value in sweep.items():
        if axis == "HPO":
            continue
        sweep_axis = _axis_names.get(axis, axis)
        sweep_value = value
        break
    return base, hpo_mode, sweep_axis, sweep_value


def _native_timing(fold: dict) -> dict:
    """Summarize the synchronized TALENT timers. Older adapter times are incomparable."""
    phases = {"fit_time": None, "predict_time": None, "hpo_time": None,
              "fit_role": None, "parameter_training_time": None, "timing_source": None}
    measurements = fold.get("measurements") or {}
    seeds = measurements.get("seeds") if isinstance(measurements, dict) else None
    if not isinstance(seeds, list) or not seeds or "hpo_time" not in fold:
        return phases

    def seconds(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0

    for column, field in (("fit_time", "fit_seconds"), ("predict_time", "predict_seconds")):
        values = [seed.get(field) for seed in seeds if isinstance(seed, dict)]
        if len(values) == len(seeds) and all(seconds(value) for value in values):
            phases[column] = mean(values)
    # A reused configuration reports zero elapsed search time and has no
    # receipt for the original search. Only a positive native timer measures it.
    search = fold.get("hpo_time")
    if fold.get("used_hpo") and seconds(search) and search > 0:
        phases["hpo_time"] = search
    phases["fit_role"] = fold.get("fit_role")
    parameter_time = fold.get("parameter_training_time")
    if seconds(parameter_time):
        phases["parameter_training_time"] = parameter_time
    phases["timing_source"] = "talent_phases"
    return phases


_IDENTITY_FIELDS = ("model_version", "backend_distribution", "backend_version",
                    "checkpoint_repo", "checkpoint_revision", "checkpoint_sha256")


def _fold_identity(fold):
    """Expose recorded release information only when the available seed records agree."""
    summary = fold.get("provenance")
    summary = summary if isinstance(summary, dict) else {}
    measurements = fold.get("measurements")
    seeds = measurements.get("seeds") if isinstance(measurements, dict) else None
    seeds = seeds if isinstance(seeds, list) else []
    identity = {}
    for field in _IDENTITY_FIELDS:
        recorded = {seed.get(field) if isinstance(seed, dict) and isinstance(seed.get(field), str)
                    else None for seed in seeds}
        if isinstance(summary.get(field), str):
            recorded.add(summary[field])
        identity[field] = recorded.pop() if len(recorded) == 1 else None
    return identity


def _rows_from_point(method_stem: str, point: Dict[str, Any], task: str, dataset: str
                     ) -> Iterable[Dict[str, Any]]:
    """Yield one row per fold for a single logical result (``method_stem`` + folds)."""
    bare_method, hpo_mode, sweep_axis, sweep_value = _split_sweep_suffix(method_stem)
    folds = point.get("folds") or {}
    for fold_id_str, fold in folds.items():
        try:
            fold_id = int(fold_id_str)
        except ValueError:
            continue
        row: Dict[str, Any] = {
            "task": task,
            "dataset": dataset,
            "method": bare_method,
            "method_full": method_stem,  # incl. sweep suffix
            "sweep_axis": sweep_axis,
            "sweep_value": sweep_value,
            "hpo_mode": hpo_mode,
            "fold_id": fold_id,
            **_native_timing(fold),
            **_fold_identity(fold),
            "device": fold.get("device"),
            "threshold": fold.get("threshold"),
            "used_hpo": fold.get("used_hpo"),
        }
        metrics = fold.get("metrics") or {}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[f"metric.{k}"] = float(v)
        yield row


def _rows_from_method_file(path: Path, base: Path) -> Iterable[Dict[str, Any]]:
    """Yield one row per fold inside ``<method>.json``.

    Handles both layouts: a plain single result (top-level ``folds``) and a
    PACKED file (Experiment 2/3 -- many sweep points under ``points``), in
    which case each point's name carries its own sweep suffix.
    """
    task, dataset, method_file = path.parts[-3:]
    method_stem = method_file[:-5]  # strip ".json"

    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("Skipping malformed JSON: %s", path)
        return

    if isinstance(payload, dict) and "points" in payload:
        for point_name, entry in (payload.get("points") or {}).items():
            yield from _rows_from_point(point_name, entry, task, dataset)
    else:
        yield from _rows_from_point(method_stem, payload, task, dataset)


def collect_fold_results(base: Path, experiment: str):
    """Scan disk and return a polars (or pandas) DataFrame, one row per fold."""
    rows: List[Dict[str, Any]] = []
    protocol = None
    if experiment.lower() in ("experiment2", "experiment3"):
        from src.utils.curve_results import curve_fold_scores, selected_curve_protocol
        protocol = selected_curve_protocol(base, experiment)
    if protocol:
        axis = "context_rows" if protocol == "fixed_context" else "default_prevalence"
        for task in (("pd", "lgd") if protocol == "fixed_context" else ("pd",)):
            for entry in curve_fold_scores(protocol, task, root=base).itertuples(index=False):
                metric = "metric.AUC" if task == "pd" else "metric.R2"
                rows.append(dict(task=task, dataset=entry.dataset, method=entry.method,
                                 method_full=f"{entry.method}__{axis}{entry.setting:g}", fold_id=entry.fold,
                                 draws=entry.draws, used_hpo=False, sweep_axis=axis,
                                 sweep_value=entry.setting, result_source="new", **{metric: entry.score}))
    else:
        manifest = base / "revision_sources.json"
        origins = json.loads(manifest.read_bytes()).get("cells", {}) if manifest.is_file() else {}
        default = "archive" if base.parent.name == "archive" else ("new" if base.name == "output" else None)
        for path in _iter_method_files(base, experiment):
            origin = origins.get(path.relative_to(base).as_posix(), default)
            for row in _rows_from_method_file(path, base):
                row["result_source"] = origin
                rows.append(row)
    # A sweep point normally lives in exactly one packed shard, but replicated
    # runs (TABPFN_REPLICATE_PARTITIONS) or overlapping resubmissions can write
    # it to more than one shard file. Dedupe on (task, dataset, method_full,
    # fold) -- last writer wins -- so a duplicated point doesn't inflate fold
    # counts or skew the per-method aggregates.
    if rows:
        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for r in rows:
            key = (r.get("task"), r.get("dataset"), r.get("method_full"), r.get("fold_id"))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(r)
        rows = deduped
    if not rows:
        logger.warning("No fold results found under %s", base / experiment)
    if _HAS_POLARS:
        # ``infer_schema_length=None`` lets polars look at every row when
        # inferring nullable columns, so methods that emit a metric only
        # sometimes do not get silently dropped.
        return pl.DataFrame(rows, infer_schema_length=None)
    import pandas as pd
    warnings.warn("polars not installed; falling back to pandas DataFrame.")
    return pd.DataFrame(rows)


def dataset_fold_means(frame, columns, *, expected_folds=5):
    """Average each metric over distinct folds of an Experiment 1 dataset and method."""
    folds = (frame.groupby(["dataset", "method", "fold_id"])[list(columns)].mean()
             .replace([float("inf"), -float("inf")], float("nan")))
    groups = folds.groupby(level=["dataset", "method"])
    scores = groups.mean()
    if expected_folds is not None:
        scores = scores.where(groups.count().eq(expected_folds))
        scores = scores.where(groups.size().eq(expected_folds), axis="index")
    return scores


def aggregate_by_method(
    df,
    *,
    group_by: tuple = ("task", "dataset", "method", "hpo_mode", "sweep_axis", "sweep_value"),
):
    """Mean / std / median for every metric column, grouped by ``group_by``."""
    group_by_list = [g for g in group_by if g in df.columns]
    if not _HAS_POLARS:
        # pandas path
        if "hpo_time" in df:
            df = df.assign(hpo_time=df["hpo_time"].where(df["hpo_time"] > 0))
        metric_cols = [c for c in df.columns if c.startswith("metric.")]
        if not metric_cols:
            return df
        agg = df.groupby(group_by_list, dropna=False)[metric_cols].agg(["mean", "std", "median"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        grouped = df.groupby(group_by_list, dropna=False)
        for name in ("fit_time", "predict_time", "hpo_time", "parameter_training_time"):
            if name in df:
                # The score covers every fold. Keep a phase comparable to that
                # score only if every contributing fold supplies its duration.
                agg[f"{name}_mean"] = grouped[name].mean().where(grouped[name].count() == grouped.size())
        for name in ("timing_source", "fit_role", "used_hpo", *_IDENTITY_FIELDS):
            if name in df:
                agg[name] = grouped[name].first().where(grouped[name].nunique(dropna=False) == 1)
        agg["n_folds"] = grouped.size()
        return agg.reset_index()

    metric_cols = [c for c in df.columns if c.startswith("metric.")]
    if not metric_cols:
        return df

    agg_exprs = []
    for c in metric_cols:
        agg_exprs.append(pl.col(c).mean().alias(f"{c}_mean"))
        agg_exprs.append(pl.col(c).std().alias(f"{c}_std"))
        agg_exprs.append(pl.col(c).median().alias(f"{c}_median"))
    for name in ("fit_time", "predict_time", "hpo_time", "parameter_training_time"):
        if name in df.columns:
            col = pl.col(name).cast(pl.Float64)
            if name == "hpo_time":
                col = pl.when(col > 0).then(col)
            agg_exprs.append(pl.when(col.is_not_null().all()).then(col.mean()).alias(f"{name}_mean"))
    for name in ("timing_source", "fit_role", "used_hpo", *_IDENTITY_FIELDS):
        if name in df.columns:
            col = pl.col(name)
            agg_exprs.append(pl.when(col.n_unique() == 1).then(col.first()).alias(name))
    agg_exprs.append(pl.len().alias("n_folds"))

    return df.group_by(group_by_list).agg(agg_exprs).sort(group_by_list)


def summarize_to_csv(
    base: Path,
    experiment: str,
    out_dir: Path,
) -> List[Path]:
    """End-to-end: scan + aggregate + write two CSVs (per-fold, per-method).

    Returns the paths of the two written CSVs.
    """
    from src.utils.paths import archive_summary_dir, writable_results
    archived = archive_summary_dir(base)
    destination = out_dir.resolve()
    if archived is not None and destination.is_relative_to(base.resolve().parent):
        supported = ("experiment0", "experiment1", "experiment2", "experiment3")
        if destination != archived or experiment not in supported:
            raise ValueError(f"Only derived summaries may be written within the archive: {out_dir}")
    else:
        writable_results(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_path = out_dir / f"{experiment}_per_fold.csv"
    per_method_path = out_dir / f"{experiment}_per_method.csv"
    # Delete the old summaries FIRST so a stale CSV can never survive (e.g. a
    # removed method must vanish, not linger), then rebuild from the result tree.
    for _stale in (per_fold_path, per_method_path):
        _stale.unlink(missing_ok=True)

    df = collect_fold_results(base, experiment)

    if _HAS_POLARS:
        df.write_csv(per_fold_path)
        aggregate_by_method(df).write_csv(per_method_path)
    else:
        df.to_csv(per_fold_path, index=False)
        aggregate_by_method(df).to_csv(per_method_path)

    return [per_fold_path, per_method_path]


__all__ = ["collect_fold_results", "aggregate_by_method", "summarize_to_csv"]
