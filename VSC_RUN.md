# Running TabPFNCredit on wICE

The cluster checkout supplies the experiment code. Each job runs that code in a versioned Apptainer image and writes its numerical results to persistent storage. Use `main` on the workstation, GitHub and the cluster. Before updating the checkout with `git pull --ff-only`, check that it is clean and that running, queued or recoverable jobs have finished using the old source and plans. [Project instructions](AGENTS.md) · [Research repository template](https://github.com/andreasgoethals/0.-Template/blob/5bfd08215091b1e03f6c78a8ddfbbb1390afd9bd/docs/TEMPLATE.md)

## Access and storage

On Windows, renew the VSC SSH certificate in PowerShell with `step ssh login --context VSC` and approve KU Leuven Authenticator. Automated tools inspect the certificate's validity and reuse the native Windows SSH agent. Run a bounded batch-mode probe with `ssh.exe -F none -T`, strict host-key checking, and an LF-delimited script on stdin. Verify both output streams and deliberate exit status 7. On gateways that drop stderr, use remote Python to run Bash, capture stdout, stderr and status as JSON, and verify that the reported status matches SSH. Use the same strict route with `scp.exe` and verify file transfers by SHA-256. [Probe and diagnostics](https://github.com/andreasgoethals/0.-Template/blob/5bfd08215091b1e03f6c78a8ddfbbb1390afd9bd/docs/TEMPLATE.md#vsc-access-windows-and-agents)

| Storage | What belongs there |
|---|---|
| DATA, `$VSC_DATA/TabPFNCredit` | Git checkout, configurations, generated Slurm plans, job logs, submission and publication receipts. |
| Lustre PROJECT, project-specific `TabPFNCredit/` | Datasets, checkpoints, versioned SIFs under `runtimes/` and retained numerical results. Use `TABPFN_STAGING_ROOT` to select an allocation explicitly. |
| Native wICE scratch, `$VSC_SCRATCH_LUSTRE1/tabpfncredit/` | Job-owned workspaces and temporary caches. Failed jobs can retain evidence or recoverable work here. |

Check byte and file-count quotas with `myquota` before staging weights or results. Maintain a verified independent copy of irreplaceable assets. Use the login service for inspection and submission, and Slurm allocations for model runs and computational debugging. [VSC storage guide](https://docs.vscentrum.be/leuven/tier2_hardware/parallel_filesystems.html)

The host launcher uses `TABPFN_STAGING_ROOT` when set. Otherwise it accepts an explicit allocation root (see [Site overrides](#site-overrides)), or discovers the single existing `TabPFNCredit/` directory in the account's wICE PROJECT allocations. If several match, set the exact root. Set `TABPFN_SLURM_ACCOUNT` to charge a specific allocation. Otherwise Slurm uses `SBATCH_ACCOUNT` or the site's default account.

## Select the experiment environment

Run the following commands from the DATA checkout. The leading profile selects the container and result destination together.

| Use | Profile for `bash scripts/vsc.sh` | Runtime specification | Result directory on PROJECT |
|---|---|---|---|
| Historical paper deployment | No profile argument | [Paper lock](config/vsc/runtime.json) · [Installed packages](config/vsc/requirements.txt) | `results/` |
| Experiment 0 revision preflight and earlier revision methods | `--revision` | [Preflight runtime](config/vsc/revision-runtime.json) | `output/` |
| New Experiment 1 foundation models | `--tfm-revision` | [TFM runtime](config/vsc/tfm-runtime.json) · [Installed packages](config/vsc/tfm-requirements.txt) | `results_dir` in the TFM runtime lock |
| Timing reruns of earlier foundation models and baselines | `--timing` | [Timing image specification](config/vsc/revision-runtime.json) | `revisions/paper-method-timing/output/` |

The locks identify the deployed images and their hashes. Model access and checkpoints must be in place before offline compute jobs start. Keep weights and dependencies tied to the intended runtime. The `local` and `hpc` package extras describe installations, while the lock files record what ran. Historical installations that use `scripts/run_all_experiments.sh` or a writable environment have their own paths and runtime requirements.

### Validate the environment

```bash
bash scripts/vsc.sh --revision experiment Experiment0 --no-submit
```

The revision preflight selects one PD and one LGD dataset, at most 256 rows each, from the archived benchmark roster. It runs two folds and uses two Optuna trials for tunable methods. The two-epoch budget applies to methods that use it. Remove `--no-submit` when ready to launch. Check predictions, publication receipts and timing on the target hardware. A successful small run establishes that a method can load and predict at that size. The full dataset can require substantially more time and GPU memory.

### Run Experiment 1

```bash
bash scripts/vsc.sh --tfm-revision experiment Experiment1 --no-submit
```

Preview the generated scripts and the dataset, method and HPO entries in each plan. Compare with the existing queue and result files. Once the selection is final, repeat the command with `--submit`. Filters such as `--task pd --dataset 0008.german --method tabpfn_v3_5` narrow the run. The host submits jobs to wICE and records their IDs. Experiments 2 and 3 use their retained results during this revision. [Selected methods](config/experiment1/methods.yaml) · [Archive and revision analysis](README.md#analyse-archived-and-new-runs-together)

## Timing the paper methods

Use `bash scripts/vsc.sh --timing experiment Experiment1 --no-submit` to preview the [cost comparison](config/experiment1/timing_methods.yaml). The profile uses the revision image that completed the archived-method preflight and writes to `revisions/paper-method-timing/output` on PROJECT. The comparison uses the original task rosters, folds and trial budgets. New plans use one result per method and dataset. The frozen November timing plans still publish both historical variants for CatBoost and logistic regression. Linear regression and the frozen predictors have no search stage. The current Experiment 1 planner pins GPU tasks to H100 and keeps CPU reference methods on CPU. For frozen legacy planners, disable GPU spreading and pooling explicitly before submission.

Result files use TALENT's `fit_time`, `predict_time` and `hpo_time`, all in seconds. A fit may include model setup and context preparation. Historical records may lack a comparable phase measurement even after the field rename. To rename old result keys in a quiescent tree, preview with `python scripts/migrate_fit_time.py ROOT`, then supply `--backup DIRECTORY` to keep recoverable originals. Prediction arrays and scores keep their original values.

After collection, place complete JSON/NPZ pairs alongside the other revision methods in the local output tree. Use [the timing comparison source policy](config/experiment1/timing_sources.yaml) when building the new analysis snapshot. Collect the headline `__HPO.json` and `__HPO.npz` pair for each selected method. Previously submitted two-point plans still require both outputs for publication. The original analysis policy remains usable while jobs are pending.

To analyse the campaign before every replacement is available, assemble a fresh destination and select it for the notebook session:

```powershell
python -m src.utils.revision_results archive/results output analysis/current --policy config/experiment1/timing_sources.yaml --allow-pending
$env:TABPFN_ANALYSIS_ROOT = (Resolve-Path analysis/current).Path
```

In this view, an archived Experiment 1 result selected for replacement is absent until its refit is complete. The manifest lists these missing replacements. Omit `--allow-pending` when assembling the final comparison to require all replacements.

## Planning work on wICE

Use one independent Slurm array element per dataset and method when their durations vary widely. When resuming a frozen two-output plan, keep its fit and dependent copy in the same slot. The measured Experiment 1 campaign uses H100 for every GPU job. When using a legacy planner, set `TABPFN_GPU_SPREAD=0` and `TABPFN_WICE_GPU_POOL=0` for both the new models and timing reruns. CPU baselines use the CPU partition. A separate throughput experiment can opt into the A100/H100 pool. Request a walltime that covers **all five folds**, including validation, prediction and publication. A shorter request can improve backfill eligibility for a short job. It also stops a running job at that limit. [wICE resource and partition guide](https://docs.vscentrum.be/leuven/wice_quick_start.html)

| Setting | Effect |
|---|---|
| `TABPFN_WICE_GPU_POOL=1` | Allows eligible full-GPU jobs to use either A100 or H100. Use a common host-core count and check the host and device memory on both. |
| `TABPFN_MAX_CELLS_PER_SLOT=1` | Keeps a dataset–method combination in its own slot when the slot budget permits. |
| `TABPFN_SLOT_TARGET_MINUTES` | Target used for packing work. A long single fit can exceed the target. The revision default is 240 minutes. |
| `TABPFN_MAX_ARRAY_SLOTS` | Maximum planned slots per partition. A revision experiment defaults to 150. |
| `TABPFN_MAX_CONCURRENT` | Positive values cap simultaneous elements in each array. Zero allows Slurm to schedule all eligible elements. |
| `TABPFN_CPU_CORES_PER_TASK`, `TABPFN_GPU_CPUS_PER_TASK` | Host core counts. These jobs receive partition-default memory per core, so reducing cores also reduces host RAM. |

Check the difference between time waiting in the queue and time spent computing. Replace `JOB_ID` below with the array ID from the submission receipt.

```bash
squeue -M wice -u "$USER" -o '%i %j %T %P %M %l %R'
sacct -M wice -X -j JOB_ID --format=JobID,Partition,State,Submit,Start,End,Elapsed,Timelimit,ExitCode
```

Inspect CPU and MaxRSS for the job steps and GPU memory messages in worker stderr. A Slurm hold after a failed launch requires scheduler recovery. A timeout after a job starts calls for measuring progress through the folds. An allocation error during prediction calls for checking the model's inference memory requirements. For a retry, first identify any surviving writer for that same result and preserve its recovery evidence. Compare the revised plan with the list of missing outputs before submitting.

### Experiment 1 recovery settings

In the November 2026 sweep, the 140 completed slots waited a median of 31.1 hours from eligibility to start and ran for a median of 1 minute 55 seconds. The median hides the long tail: five LimiX-2 datasets reached the 3-hour-16-minute limit, and three of those jobs also logged GPU allocation failures. The elapsed times describe this submission. They are not a forecast for a later queue.

The [Experiment 1 settings](config/experiment1/training.yaml) record the targeted retries. LimiX-2 starts its memory fallback with batches of 4,096 query rows on HackerEarth, Home Credit and MicroFinance. TabLDM on HackerEarth processes its 64 ensemble candidates one at a time. These changes preserve the evaluation rows and the five folds. The time estimates are 45 minutes for Kumo on Bank Loan Status, eight hours for TabLDM on HackerEarth, and five to 48 hours for the LimiX-2 retries. The planner groups similar estimates, so the Slurm time request for an array reflects the longest element in its group.

The December timing retries illustrate two different resource limits. TabICL v2 exceeded 46,800 MiB of host memory on three PD datasets. The `min_gpu_host_cpus` setting reserves 16 H100 host cores for those jobs. A comparison configured for four model threads still computes on four cores. A throttled array shares its largest memory reservation to preserve the concurrency cap. TabDPT completed three, two and one folds before the old time limit on Give Me Some Credit, Vehicle Loan and HackerEarth respectively. Their five-fold estimates are now 8, 12 and 24 hours. [Experiment 1 resource settings](config/experiment1/training.yaml)

## Publication, collection and recovery

1. **Find the accepted job IDs.** Submission receipts are in `output/manifests/submissions/` on DATA. If a submission was interrupted, reconcile its receipt with Slurm before trying again.
2. **Check the result itself.** An Experiment 1 completion comprises a JSON record with all expected folds and an NPZ prediction archive. The revision worker checks expected prediction members and archive integrity before writing `output/<experiment>/manifests/publications/<job>_<array>.json` on DATA. This receipt records the plan hash, image, workspace and output location.
3. **Resume compatible work.** Reuse the same results directory for the same observations, splits, method settings and runtime. The directory identifies the experiment, task and dataset. The method filename retains the historical `__HPO` suffix for the headline result. The fold field `used_hpo` records whether a search actually ran. They do not encode every scientific setting. A different protocol needs a separate results directory. A completed method can be skipped, while an interrupted fit may need to restart its cross-validation.
4. **Collect the analysis inputs.** Download JSON and NPZ files together, preserving their relative paths and verifying hashes. Build the mixed-source snapshot and run the notebooks on the workstation. The [README](README.md#analyse-archived-and-new-runs-together) describes source selection and report locations.
5. **Retire only the failed attempt's artifacts.** Confirm job ownership, terminal state, other consumers, durable publication and recovery copies. Retain valid results and submission receipts. Remove only the identified job's disposable files and owned temporary workspace.

### Site overrides

`TABPFN_STAGING_ROOT` names the complete project-specific directory. Alternatively, `TABPFN_PROJECT_ROOT` or `VSC_PROJECT_ROOT` names an allocation root beneath which the launcher expects `TabPFNCredit/`. A revision `TABPFN_RESULTS_ROOT` must resolve to a suitable PROJECT path distinct from the paper results. The container profile binds the project inputs and model cache, uses a versioned PROJECT SIF and runs offline. `TABPFN_CONTAINER_PYTHON` and `TABPFN_APPTAINER_MODULE` select the image interpreter and site module when required. The historical `legacy` profile and `TABPFN_CACHE_ROOT` remain available for earlier deployments.

## Validation records

The October 2026 deployment checked the paper environment on CPU and A100 MIG and verified publication, resume and workspace cleanup. Its source revision and VSC Library pin are in the paper runtime lock. Local recovery records are under `archive/logs/maintenance/`.

The November 2026 TFM runtime lock records both the GPU model preflight and the later TALENT packaging checks. The GPU preflight exercised the image identified by `release_preflight_talent_commit`. The installed TALENT revision in the deployment is recorded separately in `talent_commit`. Use Experiment 1 publication receipts for evidence that a particular model completed all folds on a full dataset.
