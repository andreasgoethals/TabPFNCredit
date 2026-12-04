"""Submit a frozen learning-curve campaign from a DATA checkout using native Slurm."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.file_hash import file_hash


def submit(manifest, root, *, after=None, check=False):
    import fcntl

    repo = Path(__file__).resolve().parents[1]
    root = Path(root).resolve(strict=True)
    manifest = Path(manifest).resolve(strict=True)
    project = Path(os.environ["TABPFN_STAGING_ROOT"]).resolve(strict=True)
    image = Path(os.environ["TABPFN_CONTAINER_IMAGE"]).resolve(strict=True)
    if (not repo.is_relative_to(Path(os.environ["VSC_DATA"]).resolve(strict=True))
            or root == project or not root.is_relative_to(project) or root.is_relative_to(project / "archive")
            or not manifest.is_relative_to(root) or not image.is_relative_to(project)
            or image.suffix != ".sif"):
        raise ValueError("Use the DATA checkout, an immutable PROJECT image and a campaign under the active PROJECT output.")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.stem:
        raise ValueError("Campaign fingerprint mismatch.")
    image_sha = os.environ["TABPFN_CURVE_IMAGE_SHA256"]
    profile = json.loads((repo / "config/vsc/curve-runtime.json").read_text())
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=repo).strip():
        raise ValueError("Use a clean checkout for queued curve workers.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    plan = json.loads(content)
    if plan["pending"] or plan["experiment"] not in ("Experiment2", "Experiment3"):
        raise ValueError("Select the curve methods before submission.")
    folder = repo / "output" / plan["experiment"].lower() / "logs"
    folder.mkdir(exist_ok=True, parents=True)
    native_setting = os.environ.get("TABPFN_CURVE_MINDWELL_PROJECT") or os.environ["TABPFN_CURVE_GPU_PROJECT"]
    native = Path(native_setting).resolve(strict=True)
    if not native.is_relative_to(Path(os.environ["VSC_PROJECT_GPFS1"]).resolve(strict=True)):
        raise ValueError("Mindwell needs a staged project on GPFS.")
    native_root = native / root.relative_to(project)
    native_manifest = native / manifest.relative_to(project)
    native_image = native / image.relative_to(project)
    if file_hash(native_image) != image_sha or native_manifest.read_bytes() != content:
        raise ValueError("Staged campaign or runtime differs on Mindwell.")
    cluster = "mindwell"
    prepared = []
    for device, partition in (("cpu", "batch_graniterapids"), ("gpu", "gpu_b200")):
        count = sum(e["folds"] * sum(e["draws"]) for e in plan["entries"] if e["device"] == device)
        if not count:
            continue
        workers = min(count, int(os.environ.get(f"TABPFN_CURVE_{device.upper()}_WORKERS",
                                                 os.environ.get("TABPFN_CURVE_WORKERS", "160"))))
        if workers < 1:
            raise ValueError("TABPFN_CURVE_WORKERS must be positive.")
        name = f"creditrisktfmbench_{plan['experiment'].lower()}_{device}"
        for item in plan["entries"]:
            if item["device"] == device and file_hash(native_root / item["plan"]) != item["fingerprint"]:
                raise ValueError(f"Staged row plan differs on {cluster}: {item['plan']}")
        fingerprint = hashlib.sha256(f"{manifest.stem}/{revision}/{image_sha}/{device}/{workers}".encode()).hexdigest()
        tag = "creditrisktfmbench-curves-" + fingerprint
        prior_tag = "tabpfncredit-curves-" + fingerprint
        allocation = manifest.parent / f"{manifest.stem}-{device}.launch"
        if allocation.is_file() and allocation.read_text().strip() == prior_tag:
            tag = prior_tag
        done = native_manifest.parent / "workers" / fingerprint
        done.mkdir(parents=True, exist_ok=True)
        # The largest prevalence fits need more host memory than eight B200 host cores provide.
        large_gpu_fits = device == "gpu" and plan["experiment"] == "Experiment3"
        host_cpus = 24 if large_gpu_fits else 8
        command = ["sbatch", "--parsable", f"--clusters={cluster}", f"--partition={partition}",
                   f"--account={os.environ['TABPFN_SLURM_ACCOUNT']}", f"--job-name={name}",
                   f"--comment={tag}", f"--chdir={repo}", "--nodes=1", "--ntasks=1", f"--cpus-per-task={host_cpus}",
                   f"--time={os.environ.get('TABPFN_CURVE_WALLTIME', '24:00:00')}",
                   f"--output={folder}/%x-%A_%a.out", f"--error={folder}/%x-%A_%a.err"]
        if device == "gpu":
            command.append("--gpus-per-node=1")
        if large_gpu_fits:
            command.append("--mem-per-cpu=8000M")
        if after:
            command.append(f"--dependency=afterok:{after}")
        cache = Path(os.environ["TABPFN_HF_HOME"]).resolve().relative_to(project)
        if device == "gpu" and image_sha == profile["sha256"]:
            for method in {e["method"] for e in plan["entries"] if e["device"] == "gpu"}:
                release = profile["models"][method]
                if "cache_directory" in release:
                    directory = native / release["cache_directory"]
                else:
                    repository = "models--" + release["repository"].replace("/", "--")
                    directory = native / cache / "hub" / repository / "snapshots" / release["revision"]
                for filename, expected in release["weights"].items():
                    if file_hash(directory / filename) != expected:
                        raise ValueError(f"{cluster} has different weights for {method}: {filename}")
        elif device == "gpu" and not (native / cache / "hub").is_dir():
            raise ValueError("Missing staged offline checkpoint cache.")
        args = [str(repo / "scripts" / "curve_worker.sh"), str(repo), revision, str(native), str(native_image),
                str(native_root), str(native_manifest), device, str(workers), str(done), str(native / cache), image_sha]
        prepared.append((partition, device, workers, tag, done, command, args))

    # Serialize repeated launches and recover jobs accepted before a submission receipt could be written.
    with (folder / f"{manifest.stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for partition, device, workers, tag, done, command, args in prepared:
            queue = subprocess.check_output(["squeue", "-M", cluster, "--me", "-r", "-h", "-o", "%K|%k"], text=True)
            active = {int(slot) for line in queue.splitlines() if "|" in line
                      for slot, comment in [line.split("|", 1)] if comment == tag and slot.isdecimal()}
            missing = [i for i in range(workers) if i not in active and not (done / str(i)).is_file()]
            if not missing:
                print(f"{cluster}: every worker has finished or is already queued.", flush=True)
                continue
            slots = f"0-{workers - 1}" if len(missing) == workers else ",".join(map(str, missing))
            if check:
                subprocess.run(command + ["--test-only", f"--array={slots}"] + args, cwd=repo, check=True)
                continue
            allocation = manifest.parent / f"{manifest.stem}-{device}.launch"
            if allocation.exists() and allocation.read_text().strip() != tag:
                raise ValueError(f"{device} already uses a different checkout, image or worker count in this output.")
            if not allocation.exists():
                with allocation.open("x") as stream:
                    stream.write(tag + "\n")
            job = subprocess.check_output(command + [f"--array={slots}"] + args, cwd=repo, text=True).strip()
            if not re.fullmatch(r"\d+(?:;[\w-]+)?", job):
                raise RuntimeError(f"Unexpected Slurm submission response: {job!r}")
            receipt = manifest.parent / f"{manifest.stem}-{job.split(';')[0]}.receipt.json"
            receipt.write_text(json.dumps(dict(job=job, cluster=cluster, partition=partition,
                                               checkout=revision, device=device, workers=workers,
                                               array=slots, manifest=manifest.name, image_sha256=image_sha)))
            print(f"{job} ({len(missing)} {device} workers)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--after")
    parser.add_argument("--check", action="store_true", help="Ask Slurm to validate the arrays without submitting them")
    args = parser.parse_args()
    submit(args.manifest, args.output_root, after=args.after, check=args.check)
