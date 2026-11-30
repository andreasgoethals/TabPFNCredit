"""Rename the historical fit timer in benchmark JSON and CSV summaries."""

import argparse
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path


def result_files(root):
    for experiment in ("experiment0", "experiment1", "experiment2", "experiment3"):
        for base in (root / experiment, root / experiment / "results"):
            for task in ("pd", "lgd"):
                yield from (base / task).glob("*/*.json")
    for folder in (root / "summaries", *root.glob("experiment[0-3]/results/summaries")):
        yield from folder.glob("experiment[0-3]_per_*.csv")


def migrate(path, root, backup):
    import json

    before = path.stat()
    with path.open("rb") as source:
        if path.suffix == ".csv":
            header = source.readline()
            updated = re.sub(rb'(?<=,)train_time(?=[_,\r\n])', b'fit_time', header)
            if updated == header:
                return False
            fields = updated.rstrip().split(b",")
            if len(fields) != len(set(fields)):
                raise ValueError(f"Conflicting CSV columns in {path}")
            old = header + source.read()
            new = updated + old[len(header):]
        else:
            old = source.read()
            if b'"train_time"' not in old:
                return False
            payload = json.loads(old)
            points = payload["points"].values() if "points" in payload else [payload]
            count = 0
            for point in points:
                for fold in point["folds"].values():
                    if "train_time" in fold:
                        if "fit_time" in fold:
                            raise ValueError(f"Ambiguous fit timers in {path}")
                        count += 1
            new, found = re.subn(rb'"train_time"(?=\s*:)', b'"fit_time"', old)
            if count != found:
                raise ValueError(f"Unexpected timing key outside a fold in {path}")
            if not count:
                return False
    if backup is None:
        return True
    original = backup / path.relative_to(root)
    original.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        try:
            os.link(path, original)
        except OSError:
            shutil.copy2(path, original)
    if original.read_bytes() != old:
        raise ValueError(f"Recovery copy differs for {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(new)
        shutil.copymode(path, temp)
        current = path.stat()
        if not os.path.samestat(before, current) or current.st_mtime_ns != before.st_mtime_ns:
            raise RuntimeError(f"Result changed during migration: {path}")
        for attempt in range(9):
            try:
                os.replace(temp, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 8:
                    raise
                time.sleep(min(0.1 * 2**attempt, 2.0))
                current = path.stat()
                if not os.path.samestat(before, current) or current.st_mtime_ns != before.st_mtime_ns:
                    raise RuntimeError(f"Result changed during migration: {path}") from error
    finally:
        temp.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Result tree or analysis snapshot to inspect")
    parser.add_argument("--backup", type=Path, help="Apply changes and keep originals in this directory")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    backup = args.backup.resolve() if args.backup else None
    if backup and (backup.is_relative_to(root) or root.is_relative_to(backup)):
        parser.error("Keep the recovery copy outside the results tree")
    counts = Counter()
    for path in result_files(root):
        if migrate(path, root, backup):
            counts[path.suffix] += 1
    print("Updated" if backup else "Would update", dict(counts), flush=True)
