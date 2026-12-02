#!/usr/bin/env bash
# Shared Job Composer dispatcher; no sbatch/srun submission occurs here.
set -euo pipefail
variant=${1:?Usage: launch_pilot_profile_finetune.sh VARIANT [training arguments]}
shift
# Only schedule durations may be forwarded. Identity, paths, device and budgets
# have one source of truth below; reject abbreviations/duplicates before Apptainer.
extra=(); seen=' '
while (( $# )); do
    option=${1%%=*}
    case "$option" in
        --freeze-updates|--mixture-updates|--sigma-updates) ;;
        *) echo "Argument managed by this launcher or unsupported: $1" >&2; exit 2 ;;
    esac
    [[ "$seen" != *" $option "* ]] || { echo "Duplicate argument: $option" >&2; exit 2; }
    seen+="$option "
    if [[ "$1" == *=* ]]; then value=${1#*=}; shift
    else
        [[ $# -ge 2 ]] || { echo "Missing value for $option" >&2; exit 2; }
        value=$2; shift 2
    fi
    [[ "$value" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "Invalid duration for $option" >&2; exit 2; }
    extra+=("$option" "$value")
done
[[ ${FINETUNE_SMOKE:-0} =~ ^[01]$ && ${PREFLIGHT_ONLY:-0} =~ ^[01]$ ]] || {
    echo "FINETUNE_SMOKE and PREFLIGHT_ONLY must be 0 or 1" >&2; exit 2;
}
if [[ ${FINETUNE_SMOKE:-0} == 1 ]]; then
    updates=${CONTINUATION_UPDATES-12}; environments=${NUM_ENVS-64}
else
    updates=${CONTINUATION_UPDATES-10000}; environments=${NUM_ENVS-10240}
fi
[[ "$updates" =~ ^[1-9][0-9]{0,8}$ && "$environments" =~ ^[1-9][0-9]{0,8}$ ]] || {
    echo "Positive integer continuation/environment budgets required" >&2; exit 2;
}
if [[ ${FINETUNE_SMOKE:-0} == 1 ]] && (( updates > 20 || environments < 64 || environments > 128 )); then
    echo "Smoke requires <=20 updates and 64--128 robots" >&2; exit 2
fi
if [[ ${FINETUNE_SMOKE:-0} != 1 ]]; then
    [[ "$updates" == 10000 && "$environments" == 10240 ]] || {
        echo "Production requires 10000 total continuation updates and 10240 saved environments; reductions require FINETUNE_SMOKE=1" >&2; exit 2;
    }
    for ((i=0; i<${#extra[@]}; i+=2)); do
        expected=1000
        [[ ${extra[i]} != --sigma-updates ]] || expected=1500
        [[ ${extra[i+1]} == "$expected" ]] || { echo "Production schedule must remain 1000/1000/1500" >&2; exit 2; }
    done
fi
PROJECT=${PROJECT:-/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training}
export IMAGE=${IMAGE:-$PROJECT/containers/isaaclab-hcr-v2.sif}
export REPO=${REPO:-$PROJECT/v02/HCR_Genesis_PACT_Development}
TOOLS="$REPO/containers/isaaclab"
manifest="$TOOLS/pilot_profile_finetune_manifest.json"
# Read the one manifest, rather than duplicating checkpoint paths in seven jobs.
relative=$(python3 - "$manifest" "$variant" <<'PY'
import json, pathlib, sys
m = json.loads(pathlib.Path(sys.argv[1]).read_text())
if m.get('version') != 1 or sys.argv[2] not in m['methods']:
    raise SystemExit('Unsupported fine-tuning manifest/variant')
p = pathlib.Path(m['methods'][sys.argv[2]]['checkpoint'])
if p.is_absolute() or '..' in p.parts:
    raise SystemExit('Invalid manifest checkpoint path')
print(p)
PY
)
source_checkpoint="${CHECKPOINT_ROOT:-$PROJECT/training_runs}/$relative"
[[ -f "$source_checkpoint" ]] || { echo "Missing source checkpoint: $source_checkpoint" >&2; exit 2; }
export PILOT_SOURCE_RUN
PILOT_SOURCE_RUN=$(realpath "$(dirname "$source_checkpoint")")
args=(--variant "$variant" --checkpoint "/pilot_source/$(basename "$PILOT_SOURCE_RUN")/$(basename "$source_checkpoint")"
      --iterations "$updates" --num-envs "$environments" --output-dir /output/continuation)
unset PILOT_RESUME_RUN APPTAINERENV_PILOT_RESUME_RUN
if [[ -n ${CONTINUATION_RESUME:-} ]]; then
    [[ -f "$CONTINUATION_RESUME" ]] || { echo "Missing continuation checkpoint: $CONTINUATION_RESUME" >&2; exit 2; }
    export PILOT_RESUME_RUN
    PILOT_RESUME_RUN=$(realpath "$(dirname "$CONTINUATION_RESUME")")
    args+=(--resume "/pilot_resume/$(basename "$PILOT_RESUME_RUN")/$(basename "$CONTINUATION_RESUME")")
fi
[[ ${FINETUNE_SMOKE:-0} != 1 ]] || args+=(--smoke)
[[ ${PREFLIGHT_ONLY:-0} != 1 ]] || args+=(--preflight-only)
export RUN_DIR=${RUN_DIR:-$PROJECT/training_runs/${SLURM_JOB_ID:?Set SLURM_JOB_ID or a unique RUN_DIR}_profile_ab${variant}}
[[ ! -e "$RUN_DIR" ]] || { echo "Use a new job-specific RUN_DIR: $RUN_DIR" >&2; exit 2; }
export RUNTIME_DIR=${RUNTIME_DIR:-${SLURM_TMPDIR:-/tmp}/hcr-isaaclab-${SLURM_JOB_ID:-local}-profile-ab${variant}}
export APPTAINER_CACHEDIR="$RUNTIME_DIR/apptainer-cache"
export APPTAINER_TMPDIR="$RUNTIME_DIR/apptainer-tmp"
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export OMNI_KIT_ACCEPT_EULA=YES
export SLURM_EXPORT_ENV=ALL
# run.sh validates every writable path before creating outputs or caches.
printf 'Variant=%s\nSource=%s\nResume=%s\nOutput=%s\n' "$variant" "$source_checkpoint" "${CONTINUATION_RESUME:-none}" "$RUN_DIR"
exec /bin/bash "$TOOLS/run.sh" script b1z1_pilot_profile_finetune_unity.sh "${args[@]}" "${extra[@]}"
