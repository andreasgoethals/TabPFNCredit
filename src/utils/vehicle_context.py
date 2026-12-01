"""Paired small-context Vehicle Loan comparison for the Experiment 1 revision."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.data_feeder import DataFeeder
from src.utils.paths import PROJECT_ROOT, find_processed_dir

DATASET = "0003.vehicle_loan"
SIZES = (32, 128, 512, 1024)
HEAD_START = 96
PANEL = 1024
HASH_SEED = "42"
FILES = {
    "tabpfn_v2": (
        "tabpfn-v2-classifier.ckpt",
        "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f",
    ),
    "tabpfn_real": (
        "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
        "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
    ),
}
OUTPUT = PROJECT_ROOT / "output/experiment1/diagnostics/vehicle_loan"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def draw(rows, labels, size, seed):
    return train_test_split(rows, train_size=size, stratify=labels[rows], random_state=seed)


def panels(train, val, test, y, seed):
    test, _ = draw(test, y, PANEL, seed)
    val, _ = draw(val, y, 128, seed)
    extra, pool = draw(train, y, HEAD_START, seed)
    # Build each context by extending the previous one with a stratified draw.
    support = np.empty(0, dtype=int)
    for size in SIZES:
        added, pool = draw(pool, y, size - len(support), seed + size)
        support = np.concatenate((support, added))
        yield size, support, extra, val, test


def run(device, destination, weights):
    import TALENT
    import torch
    from TALENT.model.method_registry import download_from_hf_hub, resolve_bundled_path

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation is needed for --device cuda")
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        raise RuntimeError("Start the diagnostic with python -m src.utils.vehicle_context.")
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(weights.resolve())
    data = find_processed_dir("pd", DATASET)
    if data is None:
        raise FileNotFoundError(f"Missing processed dataset {DATASET}")
    hashes = {}
    for method, (name, expected) in FILES.items():
        path = resolve_bundled_path("model/models/models_tabpfn/" + name)
        if not path and method == "tabpfn_real":
            path = download_from_hf_hub("Prior-Labs/TabPFN-v2-clf", name)
        file = Path(path) if path else weights / name
        if digest(file) != expected:
            raise ValueError(f"Unexpected weights for {method} at {file}")
        hashes[method] = expected

    n, c, y = (np.load(data / (k + ".npy"), allow_pickle=True) for k in ("N", "C", "y"))
    y = y.ravel()
    feeder = DataFeeder("pd", DATASET, 0.2, 0.2, 5, 42, remove_outliers=False)
    from importlib import metadata

    from TALENT import api

    protocol = {
        "dataset": DATASET,
        "data_sha256": {k: digest(data / k) for k in ("N.npy", "C.npy", "y.npy")},
        "weights_sha256": hashes,
        "sizes": SIZES,
        "extra": HEAD_START,
        "query_rows": PANEL,
        "split_seed": 42,
        "python_hash_seed": HASH_SEED,
        "python": sys.version.split()[0],
        "folds": 5,
        "ensemble_members": 4,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "torch": str(torch.__version__),
        "sklearn": metadata.version("scikit-learn"),
        "talent_api_sha256": digest(Path(api.__file__)),
        "implementation_sha256": digest(Path(__file__)),
    }
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "protocol.json"
    encoded = json.dumps(protocol, indent=2)
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError("Use a separate destination for a different protocol or environment.")
    manifest.write_text(encoded)
    for fold, (tr, va, te) in enumerate(feeder._iter_fold_indices(y), 1):
        for size, base, extra, val, test in panels(tr, va, te, y, 42 + fold):
            for method, bonus in (
                ("tabpfn_v2", False),
                ("tabpfn_real", False),
                ("tabpfn_v2", True),
            ):
                path = (
                    destination / f"fold{fold}-{size}-{method}{'-headstart' if bonus else ''}.npz"
                )
                if path.is_file():
                    with np.load(path) as old:
                        if not np.array_equal(old["test"], test) or not np.array_equal(
                            old["support"], np.r_[base, extra] if bonus else base
                        ):
                            raise ValueError(f"Incompatible saved split at {path}")
                    continue
                support = np.r_[base, extra] if bonus else base
                if len(np.unique(np.r_[support, val, test])) != len(support) + len(val) + len(test):
                    raise ValueError("Context, validation and test rows overlap")
                a, b, d, e, f, g, labels = feeder._apply_post_split_preprocessing(
                    n[support], n[val], n[test], c[support], c[val], c[test], y[support], fold
                )
                train = (
                    {"train": a, "val": b},
                    {"train": e, "val": f},
                    {"train": labels, "val": y[val]},
                )
                held = ({"test": d}, {"test": g}, {"test": y[test]})
                info = {
                    "task_type": "binclass",
                    "n_num_features": a.shape[1],
                    "n_cat_features": e.shape[1],
                }
                with TemporaryDirectory() as folder:
                    result = TALENT.run(
                        method,
                        train,
                        held,
                        info,
                        config={"general": {"n_estimators": 4}},
                        device=device,
                        seed=42 + fold,
                        seed_num=1,
                        tune=False,
                        tune_threshold=False,
                        save_path=folder,
                        measure=True,
                    )
                prob = np.asarray(result.predict_proba)[:, 1]
                if len(prob) != len(test) or not np.isfinite(prob).all():
                    raise ValueError("Incomplete Vehicle Loan predictions")
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    fold=fold,
                    size=size,
                    method=method,
                    bonus=bonus,
                    support=support,
                    validation=val,
                    test=test,
                    y=y[test],
                    prob=prob,
                    auc=roc_auc_score(y[test], prob),
                    fit_time=result.fit_time,
                    predict_time=result.predict_time,
                )
                os.replace(tmp, path)
                print(path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "checkpoints/tabpfn")
    args = parser.parse_args()
    # The v2 row fingerprint uses Python's bytes hash, whose seed is set at process startup.
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        sys.exit(
            subprocess.call(
                [sys.executable, "-m", "src.utils.vehicle_context", *sys.argv[1:]],
                env={**os.environ, "PYTHONHASHSEED": HASH_SEED},
            )
        )
    run(args.device, args.output, args.weights)
