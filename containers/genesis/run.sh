#!/usr/bin/env bash
# Bind the live checkout, not a baked copy. No host Conda, tee, or pip install.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(realpath "${REPO:-$here/../..}")
IMAGE=${IMAGE:-$REPO/container_exports/genesis-hardpact-sph-v1.sif}
RUN_DIR=${RUN_DIR:-$REPO/diagnostics/genesis_container}
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
mode=${1:-check}; [[ $# == 0 ]] || shift
case "$mode" in
    check) script=containers/genesis/runtime.py; args=(--gpu --output /output/runtime.json "$@") ;;
    sph-smoke) script=containers/genesis/smoke_sph.py; args=(--output /output/sph.json "$@") ;;
    script) [[ $# -gt 0 ]] || { echo 'script requires a repo-relative Python path' >&2; exit 2; }
        script=$1; shift; args=("$@") ;;
    *) echo 'Usage: run.sh [--dry-run] {check|sph-smoke|script path.py [args]}' >&2; exit 2 ;;
esac
path=$(realpath "$REPO/$script")
[[ "$path" == "$REPO/"* && -f "$path" && "$path" == *.py ]] || { echo 'Script must be inside REPO' >&2; exit 2; }
[[ -f "$IMAGE" ]] || { echo "Missing image: $IMAGE" >&2; exit 2; }
visibility=${CUDA_VISIBLE_DEVICES-0}
[[ -n "$visibility" && "$visibility" != *,* ]] || { echo 'Select exactly one physical GPU (or preserve one Slurm GPU)' >&2; exit 2; }
RUN_DIR=$(realpath -m "$RUN_DIR")
runtime=$RUN_DIR/runtime
cmd=(apptainer exec --nv --cleanenv --containall --home "$runtime/home:/home/container"
    --bind "$REPO:/workspace/repo" --bind "$RUN_DIR:/output"
    --bind "$runtime:/runtime" --bind "$runtime/tmp:/tmp" --bind "$runtime/var-tmp:/var/tmp"
    --pwd /workspace/repo)
if [[ -n ${CHECKPOINT_DIR:-} ]]; then
    [[ -d "$CHECKPOINT_DIR" ]] || { echo 'Missing CHECKPOINT_DIR' >&2; exit 2; }
    cmd+=(--bind "$(realpath "$CHECKPOINT_DIR"):/checkpoints:ro")
fi
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    cmd+=(--bind /etc/vulkan/icd.d/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json:ro)
fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES=$visibility
export APPTAINERENV_SIMULATOR=${SIMULATOR:-genesis_pact}
export APPTAINERENV_OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export APPTAINERENV_TRAINING_GIT_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unavailable)
export APPTAINERENV_TRAINING_GIT_STATUS=$(git -C "$REPO" status --porcelain 2>/dev/null || true)
cmd+=("$IMAGE" /opt/env/bin/python "/workspace/repo/${path#"$REPO/"}" "${args[@]}")
printf 'Physical visibility: %s; inside the container use cuda:0\n' "$visibility"
printf '%q ' "${cmd[@]}"; printf '\n'
if ((dry)); then exit 0; fi
mkdir -p "$runtime"/{home,tmp,var-tmp,cache,matplotlib,numba,torch_extensions}
printf 'sha=%s\nvisibility=%s\nimage=%s\nrepo=%s\n' "$APPTAINERENV_TRAINING_GIT_SHA" "$visibility" "$IMAGE" "$REPO" > "$RUN_DIR/launch-metadata.txt"
exec "${cmd[@]}"
