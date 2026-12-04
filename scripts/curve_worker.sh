#!/bin/bash -l
set -euo pipefail
repo=$1 revision=$2 project=$3 image=$4 output=$5 manifest=$6 device=$7 workers=$8
done_dir=$9 hf_cache=${10}
image_sha=${11:-${TABPFN_CURVE_IMAGE_SHA256:?}}
[[ $image_sha =~ ^[a-f0-9]{64}$ ]]
cd "$repo"
[[ "$(git rev-parse HEAD)" == "$revision" && -z "$(git status --porcelain --untracked-files=normal)" ]]
gpu=()
case "$device" in
    gpu) [[ ${SLURM_CLUSTER_NAME:?} == mindwell && ${SLURM_JOB_PARTITION:?} == gpu_b200 ]]
         native=${VSC_SCRATCH_GPFS1:?}; project_fs=${VSC_PROJECT_GPFS1:?}; gpu=(--nv) ;;
    cpu) [[ ${SLURM_CLUSTER_NAME:?} == wice ]]; native=${VSC_SCRATCH_LUSTRE1:?}; project_fs=${VSC_PROJECT_LUSTRE1:?} ;;
    *) exit 2 ;;
esac
[[ "$(realpath "${VSC_SCRATCH:?}")" == "$(realpath "$native")" ]]
[[ "$(realpath -e "$project")" == "$(realpath -e "$project_fs")"/* ]]
[[ "$(realpath -e "$done_dir")" == "$(realpath -e "$output")"/* ]]
work=$(mktemp -d "$native/tabpfncredit-curve-${SLURM_ARRAY_JOB_ID:?}-${SLURM_ARRAY_TASK_ID:?}-XXXXXXXX")
mkdir -p "$work/tmp" "$work/cache" "$work/apptainer"
echo "Curve worker scratch: $work"
export APPTAINERENV_TABPFN_VSC_PROFILE=container APPTAINERENV_TABPFN_STAGING_ROOT="$project"
export APPTAINERENV_TABPFN_RESULTS_ROOT="$output" APPTAINERENV_TABPFN_CACHE_ROOT="$work/cache"
export APPTAINERENV_TABPFN_CURVE_IMAGE_SHA256="$image_sha"
export APPTAINERENV_VSC_SCRATCH="$native" APPTAINERENV_TMPDIR="$work/tmp"
export APPTAINERENV_HF_HOME="$hf_cache"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_TABPFN_MODEL_CACHE_DIR="$project/checkpoints/tabpfn"
export APPTAINERENV_TORCH_HOME="$project/checkpoints/torch" APPTAINERENV_XDG_CACHE_HOME="$work/cache"
export APPTAINER_CACHEDIR="$work/apptainer" APPTAINER_TMPDIR="$work/tmp"
export APPTAINERENV_TRITON_CACHE_DIR="$work/cache/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$work/cache/inductor"
export APPTAINERENV_TORCH_EXTENSIONS_DIR="$work/cache/extensions" APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" APPTAINERENV_MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
if [[ -n ${TABPFN_APPTAINER_MODULE:-} ]]; then module load "$TABPFN_APPTAINER_MODULE"; fi
if [[ "$device" == gpu ]]; then
    export APPTAINERENV_TABPFN_CURVE_GPU=B200
    if [[ -v CUDA_VISIBLE_DEVICES ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
else
    export APPTAINERENV_CUDA_VISIBLE_DEVICES=""
fi
apptainer exec --cleanenv "${gpu[@]}" --pwd "$repo" --bind "$repo,$project,$native" "$image" \
    "${TABPFN_CONTAINER_PYTHON:-python}" -m src.utils.cli curve-worker "$manifest" \
    --device "$device" --index "$SLURM_ARRAY_TASK_ID" --workers "$workers"
# The Python worker returns only after validating every assigned point on native PROJECT.
printf '%s\n' "$SLURM_JOB_ID" > "$done_dir/$SLURM_ARRAY_TASK_ID.$SLURM_JOB_ID.partial"
mv -- "$done_dir/$SLURM_ARRAY_TASK_ID.$SLURM_JOB_ID.partial" "$done_dir/$SLURM_ARRAY_TASK_ID"
# mktemp created this directory exclusively for the current task.
[[ "$work" == "$native"/tabpfncredit-curve-"$SLURM_ARRAY_JOB_ID"-"$SLURM_ARRAY_TASK_ID"-* ]] && rm -rf -- "$work"
