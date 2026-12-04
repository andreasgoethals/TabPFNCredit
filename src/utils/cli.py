"""CreditRiskTFMBench command-line interface.

One entry point for everything that matters:

::

    creditrisktfmbench experiment Experiment1 [--task pd|lgd]
                                        [--dataset 0001.gmsc]
                                        [--method tabpfn_v3]
                                        [--no-submit]
                                        [--after <SLURM_JOB_ID>]

What `experiment` does
----------------------
1. Load the experiment's three YAML configs.
2. Filter the (dataset, method, task) cells by the optional
   ``--task`` / ``--dataset`` / ``--method`` flags.
3. Auto-preprocess missing data for execution. Explicit ``--no-submit`` only
   generates Slurm plans; it does not preprocess, train or submit work.
4. **Locally** (no ``$VSC_INSTITUTE_CLUSTER``): run each cell in-process,
   then summarize. No SLURM, no scratch directories.
5. **On the VSC** (``$VSC_INSTITUTE_CLUSTER`` set): write run-specific
   SLURM scripts under ``scripts/<Experiment>/_generated/`` and ``sbatch``
   them (unless ``--no-submit``). Summaries
   are NOT produced automatically: build the CSVs by opening the notebooks
   (they refresh on run) or with ``creditrisktfmbench summarize --experiment <name>``.

Helper commands
---------------
* ``resubmit`` -- scan results and submit ONLY the not-yet-done points
* ``summarize`` -- aggregate fold results into per-fold / per-method CSVs
* ``context-plan`` / ``prevalence-plan`` -- save the revised learning-curve panels
* ``curve-point`` -- evaluate a single saved learning-curve setting
* ``curve-worker`` -- run or resume a partition of a frozen curve campaign
* ``list``   -- enumerate registered methods + their runtime profile
* ``doctor`` -- environment / VSC sanity check

Internal command (you should rarely type this by hand; it is called by the
generated SLURM scripts):

* ``slurm-task`` -- workhorse for one array slot
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.utils.paths import experiment_results_dir
from typing import List, Optional, Sequence

import typer
from rich.console import Console
from rich.table import Table

# Path injection so `import src.*` works whether or not the package is editable-installed.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]   # src/utils/ -> repo root
sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset_inventory import list_datasets  # noqa: E402
from src.methods.method_config import (  # noqa: E402
    CLASSICAL_METHODS,
    DEEP_METHODS,
    FOUNDATION_METHODS,
    HPO_METHODS,
)
from src.methods.method_runner import run_talent_method  # noqa: E402
from src.methods.runtime_profile import get_profile  # noqa: E402
from src.utils.slurm_generator import (  # noqa: E402
    MAX_ARRAY_SLOTS,
    PARTITIONS,
    generate_scripts_for_experiment,
    load_plan,
    partition_for_method,
)
from src.utils.config_reader import load_config  # noqa: E402
from src.utils.paths import (  # noqa: E402
    describe as _describe_paths,
    results_root as _paths_results_root,
)
from src.utils.result_io import (  # noqa: E402
    build_method_name,
    has_complete_packed_point,
    has_complete_result,
    load_method,
    save_method,
    save_packed_point,
)
from src.utils.runtime_quiet import configure_quiet_runtime  # noqa: E402

app = typer.Typer(
    add_completion=False,
    help="CreditRiskTFMBench: credit-risk tabular benchmarking on top of TALENT.",
)
console = Console()
logger = logging.getLogger("creditrisktfmbench")


@app.command("curve-selection")
def cmd_curve_selection(
    summary_dir: Optional[Path] = typer.Option(None, help="Directory holding the Experiment 1 per-fold summary."),
):
    """Compare the current Experiment 1 top three with the frozen learning-curve roster."""
    from src.utils.config_reader import load_config
    from src.utils.result_summary import dataset_fold_means
    from src.visualizations.experiment_plots import load_summary, ranked_foundation_methods

    if summary_dir is None:
        summary_dir = _PROJECT_ROOT / "analysis/current/output/experiment1/results/summaries"
    if not (summary_dir / "experiment1_per_fold.csv").is_file():
        raise typer.BadParameter("Supply the assembled Experiment 1 summaries with --summary-dir.")
    confirmed = load_config("Experiment2")["foundation_models"]
    for task, metric, baseline in (("pd", "metric.AUC", "LogReg"), ("lgd", "metric.R2", "LinearRegression")):
        folds = load_summary(summary_dir, experiment="experiment1", task=task, aggregated=False,
                             auto_summarize=False, keep_methods=(baseline,))
        scores = dataset_fold_means(folds, [metric])[metric].unstack("method")
        ranked = ranked_foundation_methods(task, scores)
        console.print(f"{task.upper()} | Ranked: {', '.join(ranked) or 'awaiting results'}"
                      f" | Confirmed: {', '.join(confirmed[task]) or 'none'}")


@app.command("context-plan")
def cmd_context_plan(
    task: Optional[str] = typer.Option(None, help="Limit planning to pd or lgd."),
    out_dir: Optional[Path] = typer.Option(None, help="Directory for the per-dataset row plans."),
) -> None:
    """Prepare the labelled-context Experiment 2 samples without fitting any models."""
    from src.data.context_plan import write_context_plans
    destination = out_dir or _results_root() / "experiment2" / "manifests" / "context"
    for path in write_context_plans(destination, task):
        console.print(path)


@app.command("prevalence-plan")
def cmd_prevalence_plan(
    out_dir: Optional[Path] = typer.Option(None, help="Directory for the Experiment 3 row plans."),
) -> None:
    """Prepare nested default-prevalence panels in fixed outer folds."""
    from src.data.prevalence_plan import write_prevalence_plans
    destination = out_dir or _results_root() / "experiment3" / "manifests" / "prevalence"
    for path in write_prevalence_plans(destination):
        console.print(path)


@app.command("curve-point")
def cmd_curve_point(
    plan: Path = typer.Argument(..., exists=True, dir_okay=False, help="Saved context or prevalence row plan."),
    method: str = typer.Argument(..., help="TALENT method identifier."),
    fold: int = typer.Option(..., min=1),
    draw: int = typer.Option(1, min=1),
    context: Optional[int] = typer.Option(None, min=1, help="Experiment 2 training rows."),
    prevalence_bps: Optional[int] = typer.Option(None, min=1, help="Experiment 3 basis points (25 = 0.25%)."),
) -> None:
    """Fit one revised learning-curve point without a validation set."""
    from src.methods.curve_runner import run_curve_point
    from src.utils.paths import results_root

    console.print(run_curve_point(plan, method, fold, draw=draw, context=context,
                                  prevalence_bps=prevalence_bps, output_root=results_root()))


@app.command("curve-worker")
def cmd_curve_worker(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    device: str = typer.Option(..., help="cpu or gpu"),
    index: int = typer.Option(0, min=0),
    workers: int = typer.Option(1, min=1),
) -> None:
    """Run or resume one share of a frozen Experiment 2 or 3 campaign."""
    from src.utils.curve_campaign import run_worker

    console.print(f"{run_worker(manifest, _results_root(), device, index, workers):,} fits verified.")


def _run_curve_campaign(name, task, dataset, method, submit, after):
    from src.utils.curve_campaign import plan_campaign, run_worker, write_campaign

    root = _results_root()
    plan = plan_campaign(name, root, task=task, dataset=dataset, method=method)
    fits = sum(e["folds"] * sum(e["draws"]) for e in plan["entries"])
    undecided = sum(p["fits"] for p in plan["pending"])
    console.print(f"{name}: {fits + undecided:,} planned fits, including {undecided:,} awaiting model selection.")
    if plan["pending"] and submit is False:
        return
    manifest = write_campaign(plan, root)
    console.print(f"Frozen campaign: {manifest}")
    if submit is False:
        return
    if submit or _on_vsc():
        command = [sys.executable, str(_PROJECT_ROOT / "scripts" / "submit_curves.py"), str(manifest), str(root)]
        if after:
            command.extend(["--after", after])
        subprocess.run(command, check=True)
    else:
        for device in sorted({e["device"] for e in plan["entries"]}):
            run_worker(manifest, root, device, 0, 1)


# ============================================================================
#  Results-root resolution + VSC detection
# ============================================================================

def _results_root() -> Path:
    """Return the directory where result JSON/npz files live.

    Resolution (see :mod:`src.utils.paths`): ``$TABPFN_RESULTS_ROOT`` (set by
    the generated SLURM scripts to point at the shared project storage), else
    the project-storage ``results/`` when available, else ``<project>/results``
    for local runs. The directory is created if missing.
    """
    path = _paths_results_root()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _on_vsc() -> bool:
    """Best-effort detect whether we're running on a VSC cluster.

    Looks at ``$VSC_INSTITUTE_CLUSTER`` and
    ``$VSC_HOME``. Returns ``False`` on workstations.
    """
    return bool(
        os.environ.get("VSC_INSTITUTE_CLUSTER") or os.environ.get("VSC_HOME")
    )


def _have_sbatch() -> bool:
    """Return True iff ``sbatch`` is on the PATH (best-effort)."""
    return shutil.which("sbatch") is not None


# ============================================================================
#  Cell list helpers
# ============================================================================

def _enabled_methods_for_task(config: dict, task: str) -> List[str]:
    return sorted(config.get("methods", {}).get(task, {}).keys())


def _enabled_datasets_for_task(config: dict, task: str) -> List[str]:
    return list(config.get("datasets", {}).get(task, {}).keys())


def _build_task_list(
    config: dict,
    *,
    task_filter: Optional[str] = None,
    dataset_filter: Optional[str] = None,
    method_filter: Optional[str] = None,
) -> List[dict]:
    """All ``(dataset, method, task)`` cells in ``config``, optionally filtered."""
    tasks = ("pd", "lgd") if task_filter is None else (task_filter,)
    cells: List[dict] = []
    for task in tasks:
        for dataset in _enabled_datasets_for_task(config, task):
            if dataset_filter and dataset != dataset_filter:
                continue
            for method in _enabled_methods_for_task(config, task):
                if method_filter and method != method_filter:
                    continue
                cells.append({"dataset": dataset, "method": method, "task": task})
    return cells


def _check_tfm_runtime_methods(cells: Sequence[dict]) -> None:
    allowed = os.environ.get("TABPFN_TFM_METHODS")
    if allowed is None:
        return
    unavailable = sorted({cell["method"] for cell in cells} - set(allowed.split(",")))
    if unavailable:
        raise typer.BadParameter(f"Methods outside the validated TFM runtime: {', '.join(unavailable)}")


# ============================================================================
#  Preprocessing (auto-trigger if data/processed is missing)
# ============================================================================

def _preprocess_if_needed(cells: Sequence[dict]) -> set:
    """Ensure ``data/processed/<task>/<dataset>/y.npy`` exists for every cell.

    Calls :func:`src.data.preprocessing.preprocess_dataset` once per
    ``(task, dataset)`` tuple. Cached datasets are a no-op so calling this
    on every ``experiment`` invocation costs almost nothing.

    A dataset whose **raw** file is not present on this machine (common on
    a fresh cluster checkout -- ``data/`` is gitignored and must be copied
    separately) is skipped with a warning rather than crashing the whole
    sweep. Returns the set of ``(task, dataset)`` tuples that could not be
    made available, so the caller can drop their cells and run the rest.
    """
    from src.data.preprocessing import preprocess_dataset  # local import keeps startup snappy
    from src.utils.paths import find_processed_dir

    needed = sorted({(c["task"], c["dataset"]) for c in cells})
    to_make = [
        (task, dataset) for task, dataset in needed
        if find_processed_dir(task, dataset) is None
    ]

    unavailable: set = set()
    if not to_make:
        return unavailable

    console.print(f"[blue]Preprocessing {len(to_make)} dataset(s)...[/blue]")
    for task, dataset in to_make:
        try:
            preprocess_dataset(task, dataset)
            console.print(f"  [green]ok[/green]   {task}/{dataset}")
        except FileNotFoundError as exc:
            # The RAW file genuinely isn't on this machine -- the dataset
            # cannot run anywhere, so drop its cells (with a warning).
            msg = str(exc) or f"raw file not found under data/raw/{task}/ on this machine"
            console.print(
                f"  [yellow]skip[/yellow] {task}/{dataset} "
                f"-- {msg}"
            )
            logger.warning("Skipping %s/%s: %s", task, dataset, msg)
            unavailable.add((task, dataset))
        except Exception as exc:  # pragma: no cover -- defensive
            # The raw file EXISTS but preprocessing failed HERE -- typically a
            # login node running out of memory on a large dataset. Keep the
            # cell: a compute node (much more RAM) preprocesses it inside
            # DataFeeder at run time. preprocess_dataset writes atomically and
            # is idempotent, so concurrent compute-node preprocessing is safe.
            # Run with --verbose for the full traceback.
            console.print(
                f"  [yellow]defer[/yellow] {task}/{dataset} -- could not preprocess "
                f"here ({type(exc).__name__}); the compute node will do it at run time"
            )
            logger.debug("Login-node preprocessing deferred for %s/%s", task, dataset, exc_info=True)
    return unavailable


# ============================================================================
#  Sweep expansion -- one (dataset, method, task) cell -> N sweep points
# ============================================================================
#
# Experiment 1 yields one point per method and dataset. Experiments 2 and 3
# vary the dataset size and the minority-class proportion, respectively.

def _frange_desc(hi: float, lo: float, step: float) -> List[float]:
    """Inclusive descending range ``hi, hi-step, ..., >= lo`` (float-safe)."""
    out: List[float] = []
    v = float(hi)
    while v >= lo - 1e-9:
        out.append(round(v, 6))
        v -= step
    return out


def _sweep_points(experiment: str, config: dict, cell: dict, *, archived: bool = False) -> List[dict]:
    """Expand a cell into its sweep points.

    Each point is a dict with:
      * ``name``    -- result filename stem (method + sweep suffix)
      * ``tune``    -- HPO on/off for this point
      * ``row_limit`` / ``sampling`` -- per-point overrides for run_talent_method
    """
    method, task = cell["method"], cell["task"]
    exp = experiment.lower()
    base_row = config["split"].get("row_limit")
    base_sampling = config["split"].get("sampling")

    if exp == "experiment1" or (exp == "experiment0" and config.get("preflight")):
        # Keep the published headline filename so historical and new fits resume identically.
        points = [{"name": build_method_name(method, {"HPO": True}),
                   "tune": method in HPO_METHODS, "row_limit": base_row, "sampling": base_sampling}]
        if exp == "experiment1" and os.environ.get("TABPFN_REVISION") == "1":
            method_resources = config.get("execution", {}).get(task, {}).get(method, {})
            resources = {**method_resources.get("default", {}), **method_resources.get(cell["dataset"], {})}
            if "minutes" in resources:
                minutes = resources["minutes"]
                if type(minutes) is not int or not 1 <= minutes <= 4320:
                    raise ValueError("Execution minutes must be a whole number between 1 and 4320")
                points[0]["est_seconds"] = minutes * 60
            if "min_gpu_host_cpus" in resources:
                cores = resources["min_gpu_host_cpus"]
                if type(cores) is not int or cores < 1:
                    raise ValueError("Minimum GPU host cores must be a positive integer")
                points[0]["min_gpu_host_cpus"] = cores
            if "inference_batch_size" in resources:
                points[0]["inference_batch_size"] = resources["inference_batch_size"]
        return points

    tune = not archived and method in HPO_METHODS
    if exp == "experiment2":
        lc = (config.get("learning_curve") or {}).get(task) or {}
        rmax, rmin, rstep = lc.get("row_max"), lc.get("row_min"), lc.get("row_step")
        if not (rmax and rstep):
            return [{"name": build_method_name(method, {"HPO": tune}), "tune": tune, "row_limit": base_row, "sampling": base_sampling}]
        rows = [int(r) for r in _frange_desc(rmax, rmin or 0, rstep)]
        return [{"name": build_method_name(method, {"row": r, "HPO": tune}), "tune": tune,
                 "row_limit": r, "sampling": base_sampling} for r in rows]

    if exp == "experiment3":
        imb = config.get("imbalance") or {}
        pmax = imb.get("minority_proportion_max")
        pmin = imb.get("minority_proportion_min")
        pstep = imb.get("minority_proportion_step")
        if not (pmax and pstep):
            return [{"name": build_method_name(method, {"HPO": tune}), "tune": tune, "row_limit": base_row, "sampling": base_sampling}]
        props = _frange_desc(pmax, pmin or 0, pstep)
        # One point per minority proportion. The whole dataset (train, val AND
        # test) is subsampled to the target rate, so evaluation happens on the
        # subsampled distribution. Removal is nested across the sweep (see
        # DataFeeder._nested_minority_keep_mask): a lower target's kept minority
        # is a strict subset of any higher target's, so the only thing changing
        # between points is how many minority rows remain.
        return [{"name": build_method_name(method, {"min": p, "HPO": tune}), "tune": tune,
                 "row_limit": base_row, "sampling": p} for p in props]

    # Experiment 0 (and any unknown experiment): a single point, no sweep.
    return [{"name": build_method_name(method, {"HPO": tune}), "tune": tune, "row_limit": base_row, "sampling": base_sampling}]


def _run_one_point(
    experiment: str, config: dict, cell: dict, point: dict, results_root: Path,
    *, verbose: bool = False, shard: Optional[str] = None,
) -> str:
    """Run + save ONE sweep point. Returns 'skip' / 'done' / 'fail'.

    ``shard`` (the running array task's unique id) routes Experiment 2/3 packed
    writes to a per-task shard file so a cell's sweep points can be split across
    many parallel tasks. ``None`` (local runs) writes the legacy single file.
    """
    task, dataset, method = cell["task"], cell["dataset"], cell["method"]
    name = point["name"]
    cv = config["split"]["cv_splits"]
    revision = os.environ.get("TABPFN_REVISION") == "1"
    if revision:
        from src.utils.revision_results import verify_revision_inputs
        if experiment.lower() not in ("experiment0", "experiment1"):
            raise ValueError("Train-only curves use curve-worker; the packed runner reads historical plans.")
        verify_revision_inputs(results_root, experiment, task, dataset, config)
    # Experiments 2 & 3 PACK all of a cell's sweep points into one
    # <method>.json (metrics only), instead of one file per point — otherwise
    # the sweep exhausts the project-storage inode quota. The SLURM generator
    # keeps a cell's points in a single array task, so the packed file has a
    # single writer (no lock needed).
    packed = experiment.lower() in ("experiment2", "experiment3")
    if packed:
        already_done = has_complete_packed_point(
            base=results_root, experiment=experiment.lower(), task=task,
            dataset=dataset, method_base=method, point_name=name, expected_folds=cv,
        )
    else:
        already_done = has_complete_result(
            base=results_root, experiment=experiment.lower(),
            task=task, dataset=dataset, method=name, expected_folds=cv, require_predictions=revision,
        )
    if already_done:
        console.print(f"  [yellow]skip[/yellow] {task}/{dataset}/{name} (already done)")
        return "skip"

    # Frozen plans can publish a second filename for a previously completed fit.
    copy_from = point.get("copy_from")
    if copy_from:
        try:
            src_results = load_method(
                base=results_root, experiment=experiment.lower(),
                task=task, dataset=dataset, method=copy_from,
            )
        except FileNotFoundError:
            console.print(
                f"  [red]fail[/red] {task}/{dataset}/{name}: "
                f"NO_HPO source '{copy_from}' not found to copy"
            )
            return "fail"
        save_method(
            src_results, base=results_root, experiment=experiment.lower(),
            task=task, dataset=dataset, method=name,
        )
        console.print(
            f"  [bold]copy[/bold] {task}/{dataset}/{name} <- {copy_from} (method has no HPO)"
        )
        return "done"

    console.print(f"  [bold]run[/bold]  {task}/{dataset}/{name}")
    try:
        fold_results = run_talent_method(
            task=task, dataset=dataset, method=method,
            test_size=config["split"]["test_size"],
            val_size=config["split"]["val_size"],
            cv_splits=cv,
            seed=config["split"]["seed"],
            row_limit=point.get("row_limit"),
            sampling=point.get("sampling"),
            max_epoch=config["training"]["max_epochs"],
            batch_size=config["training"]["batch_size"],
            tune=point.get("tune", False),
            n_trials=config["tuning"]["n_trials"] if point.get("tune") else 1,
            early_stopping=config["training"]["early_stopping"],
            early_stopping_patience=config["training"]["early_stopping_patience"],
            seed_num=config["training"].get("seed_num", 1),
            inference_batch_size=point.get("inference_batch_size"),
            verbose=verbose,
        )
        if revision:
            verify_revision_inputs(results_root, experiment, task, dataset, config)
        if packed:
            # Metrics only: drop the per-fold prediction arrays (no npz) and
            # append this point into the cell's single packed <method>.json.
            for _fold in fold_results.values():
                for _k in ("y_true", "y_prob", "y_pred", "val_y_true", "val_y_prob"):
                    if _k in _fold:
                        _fold[_k] = None
            save_packed_point(
                fold_results, base=results_root, experiment=experiment.lower(),
                task=task, dataset=dataset, method_base=method, point_name=name,
                shard=shard,
            )
        else:
            # One file per (dataset, method) point (Experiment 0/1).
            save_method(
                fold_results, base=results_root, experiment=experiment.lower(),
                task=task, dataset=dataset, method=name,
            )
        return "done"
    except Exception as exc:  # pragma: no cover -- defensive
        console.print(f"  [red]fail[/red] {task}/{dataset}/{name}: {exc}")
        logger.exception("Cell %s point %s failed", cell, name)
        return "fail"


# ============================================================================
#  Local runner (no SLURM)
# ============================================================================

def _run_cells_locally(experiment: str, cells: Sequence[dict], config: dict) -> int:
    """Run every cell (expanded into its sweep points) in-process.

    Returns the number of failed sweep points.
    """
    results_root = _results_root()
    n_done = n_skipped = n_failed = 0

    for cell in cells:
        for point in _sweep_points(experiment, config, cell):
            status = _run_one_point(experiment, config, cell, point, results_root)
            n_done += status == "done"
            n_skipped += status == "skip"
            n_failed += status == "fail"

    console.print(
        f"\n[green]done {n_done}[/green]  "
        f"[yellow]skipped {n_skipped}[/yellow]  "
        f"[red]failed {n_failed}[/red]  "
        f"out of {len(cells)} cell(s)"
    )
    return n_failed


# ============================================================================
#  VSC runner (auto-sbatch)
# ============================================================================

def _sbatch(script: Path, *, dependency: Optional[str] = None) -> str:
    """Submit a wICE script and return its numeric ID for afterok dependencies."""
    cmd: List[str] = ["sbatch", "--clusters=wice", "--parsable"]
    if dependency:
        cmd.append(f"--dependency={dependency}")
    cmd.append(str(script))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    raw = out.stdout.strip()
    if not raw:
        raise RuntimeError(f"sbatch produced no job id: {' '.join(shlex.quote(c) for c in cmd)}")
    # Keep only the numeric job id, dropping any ``;cluster`` suffix.
    return raw.split(";", 1)[0]


def _record_host_jobs(jobs, *, after_job_id=None) -> None:
    """Export ready jobs to the host launcher; container never needs Slurm libraries."""
    target = os.environ.get("TABPFN_HOST_JOB_MANIFEST")
    if not target:
        return
    import json

    path = Path(target)
    records = json.loads(path.read_text()) if path.exists() else []
    records.extend({
        "path": str(job.path),
        "cluster": PARTITIONS[job.partition_key].cluster,
        "dependency": f"afterok:{after_job_id}"
        if after_job_id else None,
    } for job in jobs)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    temporary.replace(path)


def _run_experiment_vsc(
    experiment: str,
    cells: Sequence[dict],
    config: dict,
    *,
    submit: bool,
    after_job_id: Optional[str],
) -> Optional[str]:
    """Generate scripts under ``scripts/<exp>/_generated/`` and (optionally) submit.

    Returns a colon-separated dependency string of submitted primary array job
    IDs if anything was submitted, else ``None``.
    """
    out_dir = _PROJECT_ROOT / "scripts" / experiment / "_generated"

    # Generated plans must stay immutable while SLURM arrays are pending.
    # A unique suffix lets users submit two filtered runs for the same
    # experiment/partition without the second run overwriting the first plan.
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"

    from src.utils.resubmit_planner import find_missing_work_items

    cv = config["split"]["cv_splits"]
    revision = os.environ.get("TABPFN_REVISION") == "1"
    work_items, coverage = find_missing_work_items(
        experiment, cells=cells, config=config, skip_completed=revision)
    if not work_items:
        console.print(f"No outstanding points ({coverage['done']} already complete).")
        return None

    # 3) Emit per-partition .slurm + .json plans (one array slot = a balanced
    #    bundle of points, packed under the 72 h wall).
    jobs = generate_scripts_for_experiment(
        experiment=experiment,
        work_items=work_items,
        out_dir=out_dir,
        n_folds=cv,
        run_id=run_id,
    )
    if not jobs:
        console.print("[red]No SLURM scripts were generated (no cells).[/red]")
        return None

    table = Table(title=f"Generated {len(jobs)} SLURM script(s)")
    table.add_column("Script")
    table.add_column("Partition")
    table.add_column("Array slots")
    table.add_column("Walltime / slot")
    for j in jobs:
        table.add_row(str(j.path.name), j.partition_key, str(j.n_array_slots), j.walltime)
    console.print(table)
    console.print(f"Written under: [blue]{out_dir}[/blue]")
    console.print(
        "[dim]Summaries are NOT auto-generated. Build the CSVs by opening the "
        "notebooks (they refresh on run) or with "
        "`creditrisktfmbench summarize --experiment <name>`.[/dim]"
    )

    _record_host_jobs(jobs, after_job_id=after_job_id)
    if not submit:
        console.print("\n[bold]--no-submit[/bold]: not submitting. To submit:")
        for j in jobs:
            console.print(f"  sbatch {j.path}")
        return None

    if not _have_sbatch():
        console.print("[red]sbatch not found on PATH -- run this on the VSC.[/red]")
        return None

    array_dep = f"afterok:{after_job_id}" if after_job_id else None
    dep_ids = []
    for job in jobs:
        jid = _sbatch(job.path, dependency=array_dep)
        console.print(f"  [green]submitted[/green] {job.path.name} -> {jid}")
        dep_ids.append(jid)
    chain_ids = ":".join(dep_ids)
    console.print(f"\n[bold]Final job id (chain):[/bold] {chain_ids or '(none)'}")
    return chain_ids or None


# ============================================================================
#  `experiment` -- the only command most users need to know
# ============================================================================

@app.command("experiment")
def cmd_experiment(
    name: str = typer.Argument(..., help="e.g. 'Experiment0' .. 'Experiment3'."),
    task: Optional[str] = typer.Option(None, help="Run only 'pd' or 'lgd' cells."),
    dataset: Optional[str] = typer.Option(None, help="Run only cells for this dataset name."),
    method: Optional[str] = typer.Option(None, help="Run only cells for this method name."),
    submit: Optional[bool] = typer.Option(
        None,
        help="--no-submit generates Slurm plans only; --submit submits them. Default: VSC submission or local execution.",
    ),
    after: Optional[str] = typer.Option(
        None,
        help="SLURM job id to chain this experiment after (via --dependency=afterok:JOBID).",
    ),
    verbose: bool = typer.Option(False, help="DEBUG-level logs."),
) -> None:
    """Run one experiment end-to-end.

    Local runs summarize synchronously. VSC runs submit SLURM arrays and leave
    summary CSV generation to ``creditrisktfmbench summarize`` or the notebooks.
    """
    configure_quiet_runtime()
    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    if name in ("Experiment2", "Experiment3"):
        _run_curve_campaign(name, task, dataset, method, submit, after)
        return
    config = load_config(name)
    cells = _build_task_list(
        config, task_filter=task, dataset_filter=dataset, method_filter=method,
    )
    _check_tfm_runtime_methods(cells)
    if not cells:
        console.print(
            f"[red]No cells to run for {name} "
            f"(task={task}, dataset={dataset}, method={method}).[/red]"
        )
        if name == "Experiment1":
            console.print("Enable a method for the selected task in config/experiment1/methods.yaml.")
        raise typer.Exit(code=1)

    console.print(
        f"[bold]{name}[/bold]: {len(cells)} cell(s) to run "
        f"(filters: task={task or 'all'}, dataset={dataset or 'all'}, method={method or 'all'})"
    )

    # 1) Preprocess any missing dataset. Datasets whose raw file isn't on
    #    this machine are skipped (with a warning) and their cells dropped,
    #    so a missing dataset can't abort the whole sweep.
    unavailable = set() if submit is False else _preprocess_if_needed(cells)
    if unavailable:
        cells = [c for c in cells if (c["task"], c["dataset"]) not in unavailable]
        console.print(
            f"[yellow]Skipped {len(unavailable)} unavailable dataset(s); "
            f"{len(cells)} cell(s) remain.[/yellow]"
        )
    if not cells:
        console.print(
            "[red]No runnable cells remain -- every requested dataset is missing "
            "its raw file under data/raw/. Copy the data to this machine first.[/red]"
        )
        raise typer.Exit(code=1)

    # Explicit --no-submit is planning only, including on a login node.
    # Without either flag, preserve the existing local/VSC dispatch.
    use_slurm = submit is not None or _on_vsc()

    if use_slurm:
        _run_experiment_vsc(
            name, cells, config,
            submit=submit if submit is not None else True,
            after_job_id=after,
        )
    else:
        if after is not None:
            console.print("[yellow]--after is ignored when running locally.[/yellow]")
        failures = _run_cells_locally(name, cells, config)
        # Local: summarize right away (results are on disk).
        _summarize_now(name)
        if failures and os.environ.get("TABPFN_REVISION") == "1":
            raise typer.Exit(code=1)


def _summarize_now(experiment: str) -> None:
    """Run summarization synchronously (used at the end of a local run)."""
    from src.utils.result_summary import summarize_to_csv

    base = _results_root()
    out_dir = (experiment_results_dir(base, experiment) if base.name == "output" else base) / "summaries"
    try:
        paths = summarize_to_csv(
            base=_results_root(), experiment=experiment.lower(), out_dir=out_dir,
        )
    except Exception as exc:  # pragma: no cover -- defensive
        console.print(f"[red]summarize failed:[/red] {exc}")
        return
    for p in paths:
        console.print(f"[green]wrote[/green] {p}")


# ============================================================================
#  `resubmit` -- pack ONLY the not-yet-done points into fresh dense arrays
# ============================================================================

@app.command("resubmit")
def cmd_resubmit(
    names: Optional[List[str]] = typer.Argument(
        None, help="Experiment names (e.g. Experiment1 Experiment2). Omit with --all."
    ),
    all_experiments: bool = typer.Option(
        False, "--all", help="Scan and resubmit every experiment (0-3) at once."
    ),
    submit: Optional[bool] = typer.Option(
        None, help="Force on/off the auto-sbatch step. Default: on when on VSC, off locally.",
    ),
    verbose: bool = typer.Option(False, help="DEBUG-level logs."),
) -> None:
    """Scan results for missing (task, dataset, method[, sweep/HPO]) points and
    submit ONLY those.

    Unlike re-running ``experiment`` (which re-shards done + missing points and
    queues slots that have nothing left to do), this packs the missing points
    into the smallest possible dense array. Works locally (reports + writes
    scripts) and on the VSC (also submits). Generated plan/script filenames are
    unique per submission so pending arrays cannot read a later submission's
    plan.
    """
    configure_quiet_runtime()
    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    from src.utils.resubmit_planner import find_missing_work_items

    targets = (
        ["Experiment0", "Experiment1", "Experiment2", "Experiment3"]
        if all_experiments else list(names or [])
    )
    if not targets:
        console.print("[red]Pass experiment name(s) or --all.[/red]")
        raise typer.Exit(code=1)

    for curve in (target for target in targets if target in ("Experiment2", "Experiment3")):
        _run_curve_campaign(curve, None, None, None, submit if submit is not None else _on_vsc(), None)
    targets = [target for target in targets if target not in ("Experiment2", "Experiment3")]
    if not targets:
        return

    do_submit = submit if submit is not None else (_on_vsc() and _have_sbatch())
    # Share the historical 450-slot resubmit budget across experiments and partitions.
    _n_targets = max(1, len(targets))
    if os.environ.get("TABPFN_MAX_ARRAY_SLOTS"):
        resubmit_max_slots = int(os.environ["TABPFN_MAX_ARRAY_SLOTS"])
    else:
        resubmit_max_slots = max(MAX_ARRAY_SLOTS, 450 // (_n_targets * 3))
    console.print(
        f"[dim]Per-partition array cap this run: {resubmit_max_slots} "
        f"(targets={_n_targets}; override with TABPFN_MAX_ARRAY_SLOTS).[/dim]\n"
    )

    for exp in targets:
        console.print(f"[bold]== {exp} ==[/bold]")
        try:
            items, summary = find_missing_work_items(exp)
        except Exception as exc:
            console.print(f"[red]scan failed for {exp}: {exc}[/red]")
            raise typer.Exit(code=1) from exc
        _check_tfm_runtime_methods(items)
        console.print(
            f"expected {summary['expected']}  done {summary['done']}  "
            f"[bold]missing {summary['missing']}[/bold]  "
            f"(results root: {summary['results_root']})"
        )
        for m, n in summary["missing_by_method"].items():
            console.print(f"    {m}: {n}")

        out_dir = _PROJECT_ROOT / "scripts" / exp / "_generated"
        run_id = f"resubmit_{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
        if not items:
            console.print("  [green]nothing to do.[/green]\n")
            continue

        cv = load_config(exp)["split"]["cv_splits"]
        jobs = generate_scripts_for_experiment(
            experiment=exp, work_items=items, out_dir=out_dir, n_folds=cv,
            max_slots=resubmit_max_slots, run_id=run_id,
        )
        for j in jobs:
            console.print(
                f"  generated {j.path.name}  ({j.partition_key}, "
                f"{j.n_array_slots} slot(s), {j.walltime}/slot)"
            )

        _record_host_jobs(jobs)
        if not do_submit:
            console.print("  not submitting (local / --no-submit). To submit on the VSC:")
            for j in jobs:
                console.print(f"    sbatch {j.path.name}")
            console.print("")
            continue

        for job in jobs:
            jid = _sbatch(job.path)
            console.print(f"  [green]submitted[/green] {job.path.name} -> {jid}")
        console.print(
            f"  [dim]when finished: `creditrisktfmbench summarize --experiment {exp}` "
            f"(or just open the notebooks).[/dim]\n"
        )


# ============================================================================
#  `summarize` -- public helper
# ============================================================================

@app.command("summarize")
def cmd_summarize(
    experiment: str = typer.Option(..., help="e.g. 'Experiment1'."),
    out_dir: Optional[Path] = typer.Option(None, help="Where to write the CSVs."),
    results_root: Optional[Path] = typer.Option(
        None,
        help="Results root to read (e.g. a locally downloaded copy). "
             "Default: the auto-resolved root ($TABPFN_RESULTS_ROOT / project "
             "storage / ./results).",
    ),
) -> None:
    """Aggregate every fold result into per-fold and per-method CSVs.

    Safe to run at ANY time, including mid-run: it summarizes whatever result
    files exist right now, and the next invocation simply overwrites the two
    CSVs. Partial summaries are just missing the not-yet-finished rows --
    nothing breaks downstream (notebooks show fewer points).
    """
    from src.utils.paths import archive_summary_dir
    from src.utils.result_summary import summarize_to_csv

    base = Path(results_root) if results_root else _results_root()
    out_dir = out_dir or archive_summary_dir(base) or (base / "summaries")
    paths = summarize_to_csv(
        base=base,
        experiment=experiment.lower(),
        out_dir=out_dir,
    )
    for p in paths:
        console.print(f"[green]wrote[/green] {p}")


# ============================================================================
#  `slurm-task` -- workhorse called by the generated SLURM scripts
# ============================================================================

def _verify_publication(experiment, slot, config, base, plan_path, array_id):
    """Verify durable point coverage and publish a receipt before scratch retirement."""
    import hashlib
    import json
    import zipfile

    for item in slot:
        kwargs = dict(base=base, experiment=experiment.lower(), task=item["task"],
                      dataset=item["dataset"], expected_folds=config["split"]["cv_splits"])
        name = item.get("name") or item["method"]
        if experiment.lower() in ("experiment2", "experiment3"):
            complete = has_complete_packed_point(**kwargs, method_base=item["method"], point_name=name)
        else:
            complete = has_complete_result(**kwargs, method=name,
                                           require_predictions=os.environ.get("TABPFN_REVISION") == "1")
            arrays = experiment_results_dir(base, experiment) / item["task"] / item["dataset"] / (name + ".npz")
            if arrays.exists():
                with zipfile.ZipFile(arrays) as archive:
                    if archive.testzip() is not None:
                        raise RuntimeError(f"Corrupt prediction archive: {arrays}")
        if not complete:
            raise RuntimeError(f"Results are incomplete: {item['task']}/{item['dataset']}/{name}")
    job = os.environ["SLURM_JOB_ID"]
    path = _PROJECT_ROOT / "output" / experiment.lower() / "manifests/publications" / f"{job}_{array_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(status="published", points=len(slot), plan=str(plan_path),
                  partition=os.environ.get("SLURM_JOB_PARTITION"),
                  cpus_per_task=os.environ.get("SLURM_CPUS_PER_TASK"),
                  plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                  workspace=str(Path(os.environ["TMPDIR"]).parent),
                  image=os.environ.get("TABPFN_CONTAINER_IMAGE"), results=str(base))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)
    console.print(f"Verified publication: {path}")


@app.command("slurm-task", hidden=True)
def cmd_slurm_task(
    experiment: str = typer.Option(...),
    partition: str = typer.Option(..., help="Partition key, e.g. cpu / gpu_a100 / gpu_h100 (any key in slurm_generator.PARTITIONS)."),
    array_id: int = typer.Option(..., help="SLURM_ARRAY_TASK_ID."),
    plan_path: Optional[Path] = typer.Option(
        None,
        help="Path to the JSON plan file. Defaults to "
             "scripts/<exp>/_generated/<exp>_<partition>_plan.json",
    ),
    verbose: bool = typer.Option(False),
    verify_only: bool = typer.Option(False, help="Verify saved points and publish the completion receipt."),
) -> None:
    """Run the (dataset, method, task) cells for ONE array slot. (Internal.)"""
    if plan_path is None:
        plan_path = (
            _PROJECT_ROOT / "scripts" / experiment / "_generated"
            / f"{experiment.lower()}_{partition}_plan.json"
        )
    if not plan_path.exists():
        console.print(f"[red]plan file missing: {plan_path}[/red]")
        raise typer.Exit(code=1)
    slots = load_plan(plan_path)
    if not slots:
        console.print(f"[red]Empty plan for {experiment}/{partition}.[/red]")
        raise typer.Exit(code=1)
    if array_id < 0 or array_id >= len(slots):
        console.print(
            f"[red]array_id={array_id} out of range [0, {len(slots) - 1}].[/red]"
        )
        raise typer.Exit(code=2)

    slot = slots[array_id]
    console.print(f"[bold]Slot {array_id}/{len(slots) - 1}:[/bold] {len(slot)} point(s)")

    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    configure_quiet_runtime()
    # Packed Slurm plans predate the train-only curve worker.
    config = (load_config(experiment, paper_methods=True) if experiment in ("Experiment2", "Experiment3")
              else load_config(experiment))
    results_root = _results_root()

    if verify_only:
        _verify_publication(experiment, slot, config, results_root, plan_path, array_id)
        return

    # Unique-per-array-task shard id so Experiment 2/3 cells split across many
    # tasks each write their OWN packed shard file (sole writer, no lock). The
    # array job id namespaces it across partitions/resubmissions so replicated
    # or re-submitted tasks never collide on a file; skip / summarise read the
    # union across all shards.
    _job = (os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "").strip()
    shard = f"{_job}_{array_id}" if _job else str(array_id)

    # The plan already holds the exact sweep POINTS assigned to this slot
    # (the generator sharded each cell's points across slots so no slot blows
    # the 72 h wall). Run each point directly -- no re-expansion -- so a cell's
    # thousands of points really do run in parallel across array tasks. Each
    # point is saved under its own ``<method>__<suffix>`` file; skip-if-done
    # makes a re-submit resume any point a timed-out slot didn't finish.
    for item in slot:
        cell = {"dataset": item["dataset"], "method": item["method"], "task": item["task"]}
        point = {
            "name": item.get("name") or item["method"],
            "tune": item.get("tune", False),
            "row_limit": item.get("row_limit"),
            "sampling": item.get("sampling"),
            "copy_from": item.get("copy_from"),
            "inference_batch_size": item.get("inference_batch_size"),
        }
        _run_one_point(experiment, config, cell, point, results_root, verbose=verbose, shard=shard)


# ============================================================================
#  Helper commands
# ============================================================================

@app.command("list")
def cmd_list(
    architecture: Optional[str] = typer.Option(None, help="'deep' or 'classical'."),
    hardware: Optional[str] = typer.Option(None, help="'cpu' or 'gpu'."),
    show_profile: bool = typer.Option(False, help="Also show runtime tier + partition."),
) -> None:
    """List registered methods (optionally with runtime profile)."""
    pool = DEEP_METHODS | CLASSICAL_METHODS
    if architecture == "deep":
        pool &= DEEP_METHODS
    elif architecture == "classical":
        pool &= CLASSICAL_METHODS
    if hardware == "cpu":
        pool = {m for m in pool if not get_profile(m).prefers_gpu}
    elif hardware == "gpu":
        pool = {m for m in pool if get_profile(m).prefers_gpu}

    table = Table(title=f"{len(pool)} method(s)")
    table.add_column("Method")
    table.add_column("Arch")
    table.add_column("HW")
    table.add_column("Foundation")
    if show_profile:
        table.add_column("Tier")
        table.add_column("~sec/fold")
        table.add_column("Partition")
    for m in sorted(pool):
        row = [
            m,
            "deep" if m in DEEP_METHODS else "classical",
            "gpu" if get_profile(m).prefers_gpu else "cpu",
            "yes" if m in FOUNDATION_METHODS else "no",
        ]
        if show_profile:
            profile = get_profile(m)
            row.extend([
                profile.tier.value,
                f"{profile.seconds_per_fold_estimate}",
                partition_for_method(m),
            ])
        table.add_row(*row)
    console.print(table)


@app.command("doctor")
def cmd_doctor() -> None:
    """Quick environment / VSC sanity check."""
    table = Table(title="Environment")
    table.add_column("Key")
    table.add_column("Value")
    for key in ("VSC_HOME", "VSC_DATA", "VSC_SCRATCH", "VSC_INSTITUTE_CLUSTER",
                "TABPFN_VSC_PROFILE", "TABPFN_PROJECT_ROOT", "VSC_PROJECT_ROOT",
                "TABPFN_STAGING_ROOT", "TABPFN_RESULTS_ROOT", "TABPFN_CACHE_ROOT",
                "TABPFN_CONTAINER_IMAGE",
                "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "CUDA_VISIBLE_DEVICES"):
        table.add_row(key, os.environ.get(key, "(unset)"))
    console.print(table)

    try:
        import torch
        gpu_info = (
            f"cuda available: {torch.cuda.is_available()}; "
            f"device count: {torch.cuda.device_count()}"
        )
    except ImportError:
        gpu_info = "(torch not installed)"
    console.print(f"[bold]Torch[/bold]: {gpu_info}")
    console.print(f"[bold]On VSC?[/bold] {_on_vsc()}")
    console.print(f"[bold]sbatch?[/bold] {'yes' if _have_sbatch() else 'no'}")
    console.print("[bold]Resolved paths[/bold] (data/checkpoints = repo first, then project storage):")
    for k, v in _describe_paths().items():
        console.print(f"  {k}: {v}")
    for task in ("pd", "lgd"):
        console.print(f"[bold]Datasets available ({task})[/bold]: {len(list_datasets(task))}")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
