"""Fit a single fixed-context or fixed-prevalence point from a saved row plan."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import TALENT
from TALENT.model.method_registry import get_method_spec

from src.data.data_feeder import DataFeeder
from src.data.prevalence_plan import prevalence_rows
from src.methods.method_metrics import enrich_lgd_metrics
from src.methods.method_runner import _build_talent_args, _file_digest, _fold_inputs
from src.methods.runtime_profile import get_profile
from src.utils.config_reader import get_config_dir, load_config
from src.utils.file_hash import curve_source_identity
from src.utils.paths import find_processed_dir, writable_results


def _digest(path):
    stat = path.stat()
    return _file_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=1)
def _row_plan(path, fingerprint):
    """A worker revisits the same compressed row vectors at successive settings."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


@lru_cache(maxsize=2)
def _curve_config(experiment, file_fingerprints):
    """Reuse the dataset inventory between fits in a worker with the same configuration."""
    return load_config(experiment)


@lru_cache(maxsize=1)
def _campaign_models(image_sha):
    if not image_sha:
        return {}
    path = Path(__file__).resolve().parents[2] / "config/vsc/curve-runtime.json"
    release = json.loads(path.read_text())
    return release["models"] if image_sha == release["sha256"] else {}


def _select_rows(plan, meta, fold, draw, context, prevalence_bps):
    if not 1 <= fold <= meta["folds"]:
        raise ValueError("Choose an outer fold in the saved plan.")
    if meta["protocol"] == "fixed_context":
        matches = np.flatnonzero(plan["context_sizes"] == context)
        if prevalence_bps is not None or len(matches) != 1:
            raise ValueError("Choose a saved context size for Experiment 2.")
        draws = int(plan["draws_per_size"][matches[0]])
        if not 1 <= draw <= draws:
            raise ValueError(f"This context size has {draws} planned draws.")
        return plan[f"train_{fold}_{draw}"][:context], plan[f"test_{fold}"], draws
    if meta["protocol"] == "fixed_prevalence" and context is None and draw == 1:
        train, test = prevalence_rows(plan, fold, prevalence_bps)
        return train, test, 1
    raise ValueError("Choose a saved prevalence and draw 1 for Experiment 3.")


def _prepare(processed, meta, train, test, fold):
    feeder = DataFeeder(meta["task"], meta["dataset"], test_size=0.2, val_size=0,
                        cv_splits=meta["folds"], seed=meta["seed"], remove_outliers=False)
    def take(name):
        path = processed / (name + ".npy")
        if not path.is_file():
            return None, None
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        return values[train], values[test]

    nt, nq = take("N")
    ct, cq = take("C")
    yt, yq = take("y")
    if ct is not None:
        # PCA can use category codes as numerical coordinates. Derive their ordering
        # only from this context, and treat unseen query levels as missing (-1).
        import pandas as pd

        for column in range(ct.shape[1]):
            observed = ct[:, column]
            levels = pd.Index(pd.unique(observed[observed >= 0]))
            ct[:, column] = levels.get_indexer(observed)
            cq[:, column] = levels.get_indexer(cq[:, column])
    nt, _, nq, ct, _, cq, yt = feeder._apply_post_split_preprocessing(
        nt, None, nq, ct, None, cq, yt, fold_id=fold)
    if len(yt) != len(train) or len(yq) != len(test):
        raise ValueError("Preprocessing changed the number of labelled rows.")
    info = {"task_type": feeder.task_type, "n_num_features": 0 if nt is None else nt.shape[1],
            "n_cat_features": 0 if ct is None else ct.shape[1]}
    def partition(key, arrays):
        return tuple(None if a is None else {key: a} for a in arrays)
    return partition("train", (nt, ct, yt)), partition("test", (nq, cq, yq)), info


def _stored_point(path, identity):
    with np.load(path, allow_pickle=False) as receipt:
        record = json.loads(str(receipt["metadata"]))
        prediction = receipt["predictions"]
        if (record.get("identity") != identity or not record.get("metrics")
                or not all(np.isfinite(v) for v in record["metrics"].values())
                or len(prediction) != record["test_rows"] or not np.isfinite(prediction).all()):
            raise ValueError(f"Existing point has different inputs or is incomplete: {path}")
    return path


def run_curve_point(plan_path, method, fold, *, draw=1, context=None, prevalence_bps=None, output_root):
    """Run a predeclared point. The output root is the project's output directory."""
    if not isinstance(method, str) or Path(method).name != method:
        raise ValueError("Choose a registered TALENT method.")
    spec = get_method_spec(method)
    if not getattr(spec.get_class(), "supports_train_only", False):
        raise ValueError("This adapter or installed TALENT version requires a validation set.")
    plan_path = Path(plan_path)
    fingerprint = _digest(plan_path)
    plan = _row_plan(plan_path, fingerprint)
    meta = json.loads(str(plan["metadata"]))
    train, test, draws = _select_rows(plan, meta, fold, draw, context, prevalence_bps)
    if meta["protocol"] == "fixed_prevalence":
        priority = plan["default_priority"]
        quotas = plan["default_counts"][np.flatnonzero(plan["target_bps"] == prevalence_bps)[0]]
    membership = plan["outer_fold"]
    if membership.ndim != 1 or (membership < 1).any() or (membership > meta["folds"]).any():
        raise ValueError("Invalid outer-fold membership.")
    for rows in (train, test):
        if (rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or not len(rows)
                or rows.min() < 0 or rows.max() >= len(membership) or len(np.unique(rows)) != len(rows)):
            raise ValueError("Row plans must contain distinct, in-bounds indices.")
    if np.any(membership[train] == fold) or not np.all(membership[test] == fold):
        raise ValueError("Training and test rows must belong to their designated outer partitions.")
    if context is not None and (len(train) != context or
            len(test) != meta["settings"][meta["task"]]["test_rows"]):
        raise ValueError("Row counts differ from the planned context or test panel size.")
    task, dataset, protocol = (meta[k] for k in ("task", "dataset", "protocol"))
    experiment = "experiment2" if protocol == "fixed_context" else "experiment3"
    name = experiment.capitalize()
    files = sorted(get_config_dir(name).glob("*.yaml"))
    if name == "Experiment3":
        files.append(get_config_dir("Experiment2") / "methods.yaml")
    config = _curve_config(name, tuple(_digest(f) for f in files))
    if task not in ("pd", "lgd") or dataset not in config["datasets"][task]:
        raise ValueError("Dataset is outside this experiment's planned roster.")
    processed = find_processed_dir(task, dataset)
    if processed is None or dict(_fold_inputs(processed)) != meta["inputs"]:
        raise ValueError("Processed inputs or preprocessing changed since the row plan was saved.")
    labels = np.load(processed / "y.npy", mmap_mode="r").reshape(-1)
    if len(membership) != len(labels):
        raise ValueError("Outer-fold membership does not cover the processed dataset.")
    if protocol == "fixed_prevalence":
        if not np.array_equal(priority == -1, labels == 0) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Saved default priorities disagree with the source labels.")
        n_negative = np.bincount(membership[labels == 0], minlength=meta["folds"] + 1)[1:]
        expected = np.rint(n_negative * (prevalence_bps / (10000 - prevalence_bps))).astype(int)
        selected = np.concatenate((train, test))
        actual = np.bincount(membership[selected[labels[selected] == 1]], minlength=meta["folds"] + 1)[1:]
        if (not np.array_equal(actual, expected) or not np.array_equal(quotas, expected)
                or np.count_nonzero(labels[selected] == 0) != n_negative.sum()):
            raise ValueError("The prevalence panel must retain all nondefaults and its planned default counts.")
    if spec.train_row_limit is not None and len(train) > spec.train_row_limit:
        raise ValueError(f"{method} accepts {spec.train_row_limit} training rows; this point requires {len(train)}.")
    metric = "AUC" if task == "pd" else "R2"
    seed = meta["seed"]
    setting = f"context-{context}" if context is not None else f"prevalence-bps-{prevalence_bps}"
    target = writable_results(Path(output_root) / experiment / "results" / protocol / task / dataset / method /
                              f"{setting}-fold-{fold}-draw-{draw}.npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    import inspect
    import torch

    uses_gpu = get_profile(method).prefers_gpu
    if uses_gpu and not torch.cuda.is_available():
        raise RuntimeError(f"{method} is assigned to a GPU worker.")
    hardware = torch.cuda.get_device_name() if uses_gpu else "CPU"
    expected_gpu = os.environ.get("TABPFN_CURVE_GPU")
    if uses_gpu and expected_gpu and expected_gpu.lower() not in hardware.lower():
        raise RuntimeError(f"The campaign requested {expected_gpu}, but the worker found {hardware}.")
    training = config["training"]
    record = {"protocol": protocol, "task": task, "dataset": dataset, "method": method,
              "outer_fold": fold, "n_folds": meta["folds"], "draw": draw, "planned_draws": draws,
              "context_rows": len(train), "test_rows": len(test), "validation_rows": 0,
              "default_prevalence": None if prevalence_bps is None else prevalence_bps / 10000,
              "split_seed": seed, "model_seed": seed, "manifest_sha256": fingerprint}
    with TemporaryDirectory(prefix="creditrisktfmbench-curve-") as work:
        args = _build_talent_args(
            method=method, seed=seed, is_regression=task == "lgd", save_path=Path(work),
            tune=False, n_trials=1, max_epoch=training["max_epochs"], batch_size=training["batch_size"],
            early_stopping=False, early_stopping_patience=training["early_stopping_patience"],
            evaluate_option="best-val", user_overrides={}, seed_num=1)
        if method == "catboost" and "SLURM_CPUS_PER_TASK" in os.environ:
            args.config["model"]["thread_count"] = int(os.environ["SLURM_CPUS_PER_TASK"])
        files = [Path(__file__), Path(inspect.getfile(_build_talent_args)), Path(inspect.getfile(TALENT.run)),
                 Path(inspect.getfile(spec.get_class()))]
        model = {"code_sha256": [curve_source_identity(_digest(f)) for f in files], "config": args.config,
                 "backend_version": spec.backend_version(), "device": str(args.device),
                 "hardware": hardware, "torch": str(torch.__version__),
                 "runtime_image": os.environ.get("TABPFN_CURVE_IMAGE_SHA256")}
        record.update(hardware=hardware, runtime_image=model["runtime_image"])
        release = _campaign_models(model["runtime_image"]).get(method)
        if release:
            record["campaign_model_release"] = release
        record["model_signature"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
        record["identity"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        if target.exists():
            return _stored_point(target, record["identity"])
        train_data, test_data, info = _prepare(processed, meta, train, test, fold)
        run = TALENT.run(method, train_data, test_data, info, args=args, tune=False, tune_threshold=False,
                         seed=seed, seed_num=1, measure=True)
        measured = run.measurements["seeds"][0]
        if (measured["train_rows"], measured["validation_rows"], measured["query_rows"]) != (len(train), 0, len(test)):
            raise RuntimeError("The adapter received different partition sizes from the saved plan.")
        truth = np.asarray(test_data[2]["test"]).reshape(-1)
        if task == "pd":
            prediction = np.asarray(run.predict_proba)[:, 1]
            score = dict(zip(run.metric_names, run.metrics))["AUC"]
            record.update(train_defaults=int(np.sum(train_data[2]["train"])), test_defaults=int(truth.sum()))
        else:
            prediction = np.clip(np.asarray(run.predictions).reshape(-1), 0.0, 1.0)
            score = enrich_lgd_metrics(run, truth)["R2"]
        if not np.isfinite(score) or len(prediction) != len(test) or not np.isfinite(prediction).all():
            raise ValueError("The adapter did not return a finite score and predictions for the whole panel.")
        record.update(metrics={metric: float(score)}, fit_time=run.fit_time, predict_time=run.predict_time,
                      hpo_time=run.hpo_time, fit_role=run.fit_role, effective_config=run.config,
                      model_provenance=run.provenance, support_rows=measured.get("support_rows"),
                      context_rows_per_query=measured.get("context_rows_per_query"))
    with NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as file:
        staging = Path(file.name)
    try:
        with staging.open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(record, sort_keys=True, allow_nan=False),
                                predictions=prediction)
        try:
            os.link(staging, target)
        except FileExistsError:
            return _stored_point(target, record["identity"])
    finally:
        staging.unlink(missing_ok=True)
    return _stored_point(target, record["identity"])
