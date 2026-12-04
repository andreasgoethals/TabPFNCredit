#!/bin/bash -l
set -euo pipefail

# Copy the frozen GPU working set from wICE PROJECT to Mindwell PROJECT in a transfer allocation.
umask 077
source_root=$(realpath -e "$1")
gpu_root=$(realpath -m "$2")
output=$(realpath -e "$3")
image=$(realpath -e "$4")
hf=$(realpath -e "$5")
profile=${6:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/config/vsc/curve-runtime.json}
[[ $source_root == "$(realpath -e "${VSC_PROJECT_LUSTRE1:?}")"/* ]]
[[ $gpu_root == "$(realpath -e "${VSC_PROJECT_GPFS1:?}")"/* && $gpu_root != "$source_root" ]]
[[ $output == "$source_root"/* && $image == "$source_root"/runtimes/*.sif && $hf == "$source_root"/checkpoints/* ]]
mkdir -p "$gpu_root"
files=$(mktemp "${TMPDIR:-/tmp}/tabpfncredit-stage.XXXXXXXX")
trap 'rm -f -- "$files"' EXIT
python3 - "$source_root" "$output" "$image" "$hf" "$profile" > "$files" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root, out, image, hf, profile = map(Path, sys.argv[1:])
releases = json.loads(profile.read_bytes())["models"]
selected = {image}
models = set()
for experiment in ("experiment2", "experiment3"):
    manifests = sorted((out / experiment / "manifests/campaigns").glob("*.json"))
    for path in manifests:
        if len(path.stem) != 64:
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != path.stem:
            raise ValueError(f"Invalid campaign fingerprint at {path}")
        plan = json.loads(data)
        for item in plan["entries"]:
            if item["device"] != "gpu":
                continue
            models.add(item["method"])
            selected.add(out / item["plan"])
            folder = root / "data/processed" / item["task"] / item["dataset"]
            selected.update(p for p in (folder / n for n in ("N.npy", "C.npy", "y.npy", "info.json")) if p.exists())
        selected.add(path)
for method in sorted(models):
    release = releases[method]
    if "cache_directory" in release:
        selected.update(root / release["cache_directory"] / name for name in release["weights"])
        continue
    directory = hf / "hub" / ("models--" + release["repository"].replace("/", "--"))
    if not (directory / "snapshots").is_dir():
        raise FileNotFoundError(directory)
    selected.update(p for p in directory.rglob("*") if p.is_file())
for p in sorted(selected):
    p.resolve(strict=True).relative_to(root)
    print(p.relative_to(root))
PY
rsync -rlt --files-from="$files" --ignore-existing -- "$source_root/" "$gpu_root/"
# Check data, weight blobs, links and the image before making the stage available.
changes=$(rsync -rcli --dry-run --files-from="$files" -- "$source_root/" "$gpu_root/")
[[ -z $changes ]] || { printf '%s\n' "$changes" >&2; exit 1; }
echo "Verified $(wc -l < "$files") staged files."
