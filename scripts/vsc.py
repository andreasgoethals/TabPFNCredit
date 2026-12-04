"""Host-side container launcher. Only standard-library dependencies are required."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.paths import discover_wice_project, project_in_allocation  # noqa: E402


def project_directory() -> Path:
    if "TABPFN_STAGING_ROOT" in os.environ:
        raw = os.environ["TABPFN_STAGING_ROOT"].strip()
    elif "TABPFN_PROJECT_ROOT" in os.environ or "VSC_PROJECT_ROOT" in os.environ:
        shared = os.environ.get("TABPFN_PROJECT_ROOT", os.environ.get("VSC_PROJECT_ROOT", "")).strip()
        if not shared:
            raise SystemExit("The shared PROJECT root cannot be empty")
        raw = str(project_in_allocation(Path(shared)))
    else:
        found = discover_wice_project()
        raw = str(found) if found else ""
    if not raw or not Path(raw).is_absolute():
        raise SystemExit("Set TABPFN_STAGING_ROOT to an existing absolute PROJECT directory")
    project = Path(raw).resolve(strict=True)
    if not project.is_dir():
        raise SystemExit("TABPFN_STAGING_ROOT must name a directory")
    return project


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments) or ["--help"]
    if arguments == ["--project-root"]:
        print(project_directory())
        return 0
    tfm_revision = arguments[0] == "--tfm-revision"
    timing = arguments[0] == "--timing"
    revision = arguments[0] == "--revision" or tfm_revision or timing
    if revision:
        arguments = arguments[1:] or ["--help"]
        if (tfm_revision or timing) and arguments[0] in ("experiment", "resubmit", "slurm-task") and any(
            arg.lower().split("=")[-1] == "experiment0" for arg in arguments
        ):
            raise SystemExit("Use the original revision profile for Experiment 0")
        if arguments[0] == "resubmit" and "--all" in arguments:
            raise SystemExit("Select Experiment0 or Experiment1 explicitly for revision resubmission")
        if arguments[0] in ("experiment", "resubmit", "slurm-task") and any(
            arg.lower().split("=")[-1] in ("experiment2", "experiment3") for arg in arguments
        ):
            raise SystemExit("This wICE image is for Experiments 0 and 1. Submit a train-only curve manifest with scripts/submit_curves.py.")
    repo = Path(__file__).resolve().parents[1]
    data = Path(os.environ["VSC_DATA"]).resolve(strict=True)
    if not repo.is_relative_to(data):
        raise SystemExit("The VSC checkout must reside on DATA")
    project = project_directory()
    image_name = "creditrisktfmbench-runtime-20261029-cli-fixed.sif"
    default_results = project / "results"
    if revision:
        lock_name = "tfm-runtime.json" if tfm_revision else "revision-runtime.json"
        lock = json.loads((repo / "config/vsc" / lock_name).read_text())
        image_name = lock["image"]
        default_results = project / lock.get("results_dir", "output")
        if timing:
            default_results = project / "revisions" / "paper-method-timing" / "output"
    previous_name = image_name.replace("creditrisktfmbench-", "tabpfncredit-", 1)
    image_path = Path(os.environ.get("TABPFN_CONTAINER_IMAGE", project / "runtimes" / image_name))
    if "TABPFN_CONTAINER_IMAGE" not in os.environ and not image_path.exists() and not image_path.is_symlink():
        previous_image = image_path.with_name(previous_name)
        if previous_image.is_file():
            image_path = previous_image
    image = image_path.resolve(strict=True)
    result_dir = Path(os.environ.get("TABPFN_RESULTS_ROOT", default_results)).resolve()
    if revision and (result_dir.is_relative_to(project / "archive")
                     or (project / "results").is_relative_to(result_dir)
                     or result_dir.is_relative_to(project / "results")):
        raise SystemExit("Choose a revision results directory outside archived results")
    if revision and image.name not in (image_name, previous_name):
        raise SystemExit("The revision profile requires its pinned TALENT image")
    if not image.is_file() or not image.is_relative_to(project):
        raise SystemExit("The versioned SIF must reside on PROJECT")
    scratch = Path(os.environ["VSC_SCRATCH"]).resolve(strict=True)
    native = Path(os.environ["VSC_SCRATCH_LUSTRE1"]).resolve(strict=True)
    if scratch != native:
        raise SystemExit("This deployment uses wICE and native Lustre scratch")
    parent = scratch / "creditrisktfmbench" / "launchers"
    if not parent.resolve().is_relative_to(scratch):
        raise SystemExit("Launcher workspace escapes scratch")
    parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="launch-", dir=parent))
    records = repo / "output" / "manifests" / "submissions"
    records.mkdir(parents=True, exist_ok=True)
    manifest = records / f"{uuid.uuid4().hex}.json"
    (workspace / "OWNER.json").write_text(json.dumps({"purpose": "container launcher",
        "pid": os.getpid(), "manifest": str(manifest), "checkout": str(repo)}))
    scheduling = arguments[0] in ("experiment", "resubmit")
    preview = "--no-submit" in arguments or "--help" in arguments or "-h" in arguments
    if scheduling:
        arguments = [arg for arg in arguments if arg not in ("--submit", "--no-submit")]
        arguments.append("--no-submit")
    env = {key: value for key, value in os.environ.items() if not key.startswith("APPTAINERENV_")}
    settings = {key: value for key, value in env.items() if key.startswith("TABPFN_")}
    settings.update({
        "TABPFN_VSC_PROFILE": "container", "TABPFN_STAGING_ROOT": str(project),
        "TABPFN_CONTAINER_IMAGE": str(image),
        "TABPFN_CONTAINER_PYTHON": os.environ.get("TABPFN_CONTAINER_PYTHON", "python"),
        "TABPFN_RESULTS_ROOT": str(result_dir),
        "TABPFN_CACHE_ROOT": str(workspace / "cache"), "TMPDIR": str(workspace / "tmp"),
        "VSC_DATA": str(data), "VSC_SCRATCH": str(scratch),
        "VSC_SCRATCH_LUSTRE1": str(native),
        "VSC_PROJECT_LUSTRE1": os.environ["VSC_PROJECT_LUSTRE1"],
        "VSC_HOME": os.environ.get("VSC_HOME", "VSC"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TABPFN_HOST_JOB_MANIFEST": str(manifest),
        "HF_HOME": str(project / "checkpoints" / "huggingface"),
        "TORCH_HOME": str(project / "checkpoints" / "torch"),
        "XDG_CACHE_HOME": str(workspace / "xdg"),
        "TRITON_CACHE_DIR": str(workspace / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(workspace / "inductor"),
        "TORCH_EXTENSIONS_DIR": str(workspace / "extensions"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TABPFN_MODEL_CACHE_DIR": str(project / "checkpoints" / "tabpfn"),
    })
    if revision:
        settings["TABPFN_REVISION"] = "1"
    if timing:
        settings["TABPFN_TIMING_COMPARISON"] = "1"
    if tfm_revision:
        hf_home = (project / lock["hf_home"]).resolve(strict=True)
        if not hf_home.is_relative_to(project / "checkpoints") or not (hf_home / "hub").is_dir():
            raise SystemExit("The TFM checkpoint cache must reside on PROJECT")
        settings.update({
            "TABPFN_HF_HOME": str(hf_home),
            "HF_HOME": str(hf_home),
            "HF_HUB_CACHE": str(hf_home / "hub"),
            "HUGGINGFACE_HUB_CACHE": str(hf_home / "hub"),
            "TABPFN_TFM_METHODS": ",".join(lock["validated_methods"]),
        })
    for name, value in settings.items():
        env[name] = value
        env["APPTAINERENV_" + name] = value
    for path in (workspace / "cache", workspace / "tmp", workspace / "apptainer"):
        path.mkdir()
    env["APPTAINER_CACHEDIR"] = str(workspace / "apptainer")
    env["APPTAINER_TMPDIR"] = str(workspace / "tmp")
    command = ["apptainer", "exec", "--cleanenv", "--pwd", str(repo)]
    for root in (data, project, scratch):
        command.extend(["--bind", f"{root}:{root}"])
    command += [str(image), settings["TABPFN_CONTAINER_PYTHON"], "-m", "src.utils.cli", *arguments]
    completed = subprocess.run(command, env=env)
    if completed.returncode:
        print(f"Retained failed launcher workspace: {workspace}", file=sys.stderr)
        return completed.returncode
    if manifest.exists():
        jobs = json.loads(manifest.read_text())
        if any(job["cluster"] != "wice" for job in jobs):
            raise SystemExit("Submission manifest contains a job outside wICE")
        if not preview:
            accepted = []
            receipt = manifest.with_suffix(".receipt.json")

            def record_receipt(value):
                temporary = receipt.with_suffix(".tmp")
                temporary.write_text(json.dumps(value, indent=2))
                temporary.replace(receipt)

            for job in jobs:
                script = Path(job["path"]).resolve(strict=True)
                if not script.is_relative_to(repo / "scripts") or script.suffix != ".slurm":
                    raise SystemExit("Invalid generated script in submission manifest")
                args = ["sbatch", "--parsable"]
                if job["dependency"]:
                    args.append("--dependency=" + job["dependency"])
                args.append(str(script))
                record_receipt({"accepted": accepted, "inflight": job, "status": "submitting"})
                result = subprocess.run(args, capture_output=True, text=True,
                                        env=dict(os.environ, SBATCH_CLUSTERS="wice", SLURM_CLUSTERS="wice"))
                raw = result.stdout.strip()
                identifier = raw.split(";", 1)[0]
                if result.returncode or not identifier.isdigit():
                    record_receipt({"accepted": accepted,
                        "uncertain": job, "stdout": result.stdout, "stderr": result.stderr})
                    raise SystemExit("Submission stopped; reconcile the receipt before retrying")
                accepted.append({**job, "id": identifier})
                record_receipt({"accepted": accepted, "status": "accepted"})
                print(f"submitted {script.name} -> {identifier}")
            chain = [job["id"] for job in accepted]
            print("Final job id (chain):", ":".join(chain) or "(none)")
    else:
        # Empty manifests add no recovery information for help/list/no-work scans.
        manifest.unlink(missing_ok=True)
    shutil.rmtree(workspace)
    try:
        parent.rmdir()
        parent.parent.rmdir()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
