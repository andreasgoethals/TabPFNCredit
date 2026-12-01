"""Check HMEQ feature provenance and reproduce its held-out PD comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.data.data_feeder import DataFeeder
from src.utils.paths import experiment_results_dir, find_processed_dir, raw_task_dirs

DATASET = "0013.hmeq"


def audit_hmeq(results_root):
    processed = find_processed_dir("pd", DATASET)
    raw_path = next(
        root / f"{DATASET}.csv"
        for root in raw_task_dirs("pd")
        if (root / f"{DATASET}.csv").is_file()
    )
    raw = pd.read_csv(raw_path)
    info = json.loads((processed / "info.json").read_text())
    numeric, categorical = info["numerical_cols"], info["categorical_cols"]
    n, c, y = (np.load(processed / (k + ".npy"), allow_pickle=True) for k in ("N", "C", "y"))
    y = y.ravel()
    if set(numeric + categorical) != set(raw.columns) - {"BAD"} or not np.array_equal(y, raw.BAD):
        raise ValueError("HMEQ input schema or row alignment changed")
    if not np.allclose(n, raw[numeric], equal_nan=True):
        raise ValueError("HMEQ numerical inputs differ from the corresponding raw features")
    for i, k in enumerate(categorical):
        pairs = pd.DataFrame({"raw": raw[k].fillna("<missing>"), "code": c[:, i]}).drop_duplicates()
        if pairs.raw.duplicated().any() or pairs.code.duplicated().any():
            raise ValueError(f"HMEQ categorical mapping is not one-to-one for {k}")
    x = raw[numeric + categorical]
    hashes = pd.util.hash_pandas_object(x, index=False).to_numpy()
    quality = {
        "rows": len(x),
        "raw_features": len(x.columns),
        "duplicate_rows": int(x.duplicated(keep=False).sum()),
        "test_rows_matching_training_features": 0,
        "max_split_row_overlap": 0,
    }
    for present, group in raw.groupby(raw.DEBTINC.notna()):
        label = "observed" if present else "missing"
        quality[label + "_debtinc_rows"] = len(group)
        quality[label + "_debtinc_default_rate"] = group.BAD.mean()
    result_dir = experiment_results_dir(Path(results_root), "experiment1") / "pd" / DATASET
    partial_hashes = [
        pd.util.hash_pandas_object(x.drop(columns=key), index=False).to_numpy() for key in x
    ]
    quality["test_rows_matching_training_on_11_of_12"] = 0
    scores = []
    single_feature_scores = {key: [] for key in numeric + categorical}
    feeder = DataFeeder("pd", DATASET, 0.2, 0.2, 5, 42)
    missing = x.isna().astype(float).to_numpy()
    all_features = np.column_stack([n, c]).astype(float)
    debt_idx = numeric.index("DEBTINC")
    folds = list(feeder._iter_fold_indices(y))
    if not np.array_equal(np.sort(np.concatenate([te for _, _, te in folds])), np.arange(len(y))):
        raise ValueError("HMEQ outer test folds do not partition the dataset")
    with threadpool_limits(limits=2):
        for fold, (tr, va, te) in enumerate(folds, 1):
            quality["max_split_row_overlap"] = max(
                quality["max_split_row_overlap"],
                len(np.intersect1d(tr, te)),
                len(np.intersect1d(va, te)),
                len(np.intersect1d(tr, va)),
            )
            quality["test_rows_matching_training_features"] += int(
                np.isin(hashes[te], hashes[tr]).sum()
            )
            near = np.logical_or.reduce([np.isin(h[te], h[tr]) for h in partial_hashes])
            quality["test_rows_matching_training_on_11_of_12"] += int(near.sum())

            def record(model, values, fold=fold, te=te):
                scores.append({"fold": fold, "model": model, "auc": roc_auc_score(y[te], values)})

            for method in ("tabpfn_v3_5", "LogReg", "catboost"):
                predictions = result_dir / f"{method}__HPO.npz"
                if not predictions.is_file():
                    continue
                with np.load(predictions) as arr:
                    prefix = f"fold_{fold}_"
                    if not np.array_equal(arr[prefix + "y_true"].ravel(), y[te]):
                        raise ValueError(f"HMEQ held-out target mismatch for {method}, fold {fold}")
                    p = arr[prefix + "y_prob"].reshape(len(te), -1)[:, -1]
                    record(method, p)
                    if method == "tabpfn_v3_5":
                        for label, subset in (
                            ("DEBTINC present", ~np.isnan(n[te, debt_idx])),
                            ("DEBTINC missing", np.isnan(n[te, debt_idx])),
                            ("near matches excluded", ~near),
                        ):
                            scores.append(
                                {
                                    "fold": fold,
                                    "model": f"TabPFN-3.5: {label}",
                                    "auc": roc_auc_score(y[te][subset], p[subset]),
                                }
                            )
            record("DEBTINC missing indicator", missing[te, debt_idx])
            for col, key in enumerate(numeric + categorical):
                single = HistGradientBoostingClassifier(
                    max_iter=80,
                    max_leaf_nodes=7,
                    early_stopping=False,
                    categorical_features=[0] if key in categorical else None,
                    random_state=42,
                )
                feature = all_features[:, [col]]
                single.fit(feature[tr], y[tr])
                single_feature_scores[key].append(
                    roc_auc_score(y[te], single.predict_proba(feature[te])[:, 1])
                )

            for label, matrix in (
                ("All features", all_features),
                ("Without DEBTINC", np.delete(all_features, debt_idx, axis=1)),
                ("Missingness only", missing),
                ("Shuffled training labels", all_features),
            ):
                cats = (
                    None
                    if label == "Missingness only"
                    else list(range(matrix.shape[1] - len(categorical), matrix.shape[1]))
                )
                model = HistGradientBoostingClassifier(
                    max_iter=150, early_stopping=False, categorical_features=cats, random_state=42
                )
                labels = (
                    np.random.default_rng(42 + fold).permutation(y[tr])
                    if label == "Shuffled training labels"
                    else y[tr]
                )
                model.fit(matrix[tr], labels)
                record("Boosting: " + label, model.predict_proba(matrix[te])[:, 1])
    quality["single_feature_mean_auc"] = {
        key: round(float(np.mean(values)), 4) for key, values in single_feature_scores.items()
    }
    return quality, pd.DataFrame(scores)


def portfolio_sensitivity(per_fold):
    """Compare mean ranks on the same complete method and dataset panel."""
    means = (
        per_fold.groupby(["dataset", "method"])
        .agg(auc=("metric.AUC", "mean"), folds=("fold_id", "nunique"))
        .reset_index()
    )
    table = (
        means.pivot(index="dataset", columns="method", values="auc")
        .where(means.pivot(index="dataset", columns="method", values="folds").eq(5))
        .dropna(axis=1)
    )
    hmeq = [d for d in table.index if "hmeq" in str(d).lower()]
    if not hmeq or len(table.index) < 2:
        return pd.DataFrame(columns=["all_portfolios", "without_HMEQ"])
    if len(hmeq) != 1:
        raise ValueError("Multiple HMEQ datasets in the PD summary")
    ranks = table.rank(axis=1, ascending=False)
    return pd.DataFrame(
        {"all_portfolios": ranks.mean(), "without_HMEQ": ranks.drop(hmeq).mean()}
    ).sort_values("all_portfolios")


def run_tabpfn_ablation(output, checkpoint=None, device="cuda"):
    """Refit on the original five folds with or without debt-to-income."""
    import os
    from importlib.metadata import version
    from tempfile import TemporaryDirectory

    import TALENT
    import torch
    from TALENT import api

    from src.utils.vehicle_context import digest

    method = "tabpfn_v3_5"
    if checkpoint is not None:
        if checkpoint.name != "tabpfn-v3-classifier-v3_default.ckpt":
            raise ValueError("Use the version-pinned backend for 3.5 or the original v3 checkpoint for a historical refit.")
        method = "tabpfn_v3"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation is required.")
    data = find_processed_dir("pd", DATASET)
    names = json.loads((data / "info.json").read_text())["numerical_cols"]
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "method": method,
        "checkpoint": digest(checkpoint) if checkpoint else None,
        "tabpfn": version("tabpfn"),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "implementation": digest(Path(__file__)),
        "talent_api_sha256": digest(Path(api.__file__)),
        "ensembles": 4,
        "split_seed": 42,
        "inputs": {k: digest(data / k) for k in ("N.npy", "C.npy", "y.npy", "info.json")},
    }
    manifest = output / "protocol.json"
    encoded = json.dumps(protocol, indent=2)
    if manifest.is_file() and manifest.read_text() != encoded:
        raise ValueError("Choose a new output directory for this HMEQ ablation.")
    manifest.write_text(encoded)
    feeder = DataFeeder("pd", DATASET, 0.2, 0.2, 5, 42)
    for fold, ((numeric, categories, labels), info) in feeder.prepare().items():
        if numeric["train"].shape[1] != len(names):
            raise ValueError("The HMEQ transformation changed the feature map")
        for variant in ("all", "without_debtinc"):
            receipt = output / f"{fold}-{variant}.npz"
            if receipt.exists():
                continue
            cols = (
                numeric
                if variant == "all"
                else {k: np.delete(v, names.index("DEBTINC"), axis=1) for k, v in numeric.items()}
            )
            parts = (cols, categories, labels)
            train = tuple({k: v[k] for k in ("train", "val")} for v in parts)
            test = tuple({"test": v["test"]} for v in parts)
            with TemporaryDirectory() as path:
                args = TALENT.build_args(method, save_path=path, device=device, seed_num=1)
                args.config.setdefault("general", {})["n_estimators"] = 4
                if checkpoint is not None:
                    args.config["general"]["model_path"] = str(checkpoint.resolve())
                r = TALENT.run(
                    method,
                    train,
                    test,
                    dict(info, n_num_features=cols["train"].shape[1]),
                    args=args,
                    seed=42 + fold,
                    tune=False,
                    tune_threshold=False,
                    measure=True,
                )
            p = np.asarray(r.predict_proba)[:, 1]
            tmp = receipt.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                fold=fold,
                variant=variant,
                prob=p,
                y=labels["test"],
                auc=roc_auc_score(labels["test"], p),
                fit_time=r.fit_time,
                predict_time=r.predict_time,
            )
            os.replace(tmp, receipt)
            print(receipt.name, flush=True)


if __name__ == "__main__":
    import argparse

    from src.utils.paths import PROJECT_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Override the model-specific diagnostics directory."
    )
    parser.add_argument("--checkpoint", type=Path, help="Original TabPFN v3 checkpoint for a historical refit.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    method = "tabpfn_v3" if args.checkpoint else "tabpfn_v3_5"
    output = args.output or PROJECT_ROOT / "output/experiment1/diagnostics/hmeq" / method
    run_tabpfn_ablation(output, args.checkpoint, args.device)
