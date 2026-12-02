#!/bin/bash
# Method: b1z1-pact-ab15-no-channel-physics-isaaclab_v02
# Ablation ID 15: PILOT - No Role-Specific Regularization
#SBATCH --job-name=b1z1-pact-ab15-no-channel-physics-isaaclab_v02__ab15-pilot-no-role-specific-regularization__finetune
#SBATCH --partition=gpu-highvram
#SBATCH --constraint=l40s
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --chdir=/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training
#SBATCH --output=/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training/isaaclab-finetune-%j.out
#SBATCH --mail-user=oyoungquist@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync"

# Scratch workspace and the existing image/checkout; never copy the SIF.
export PROJECT=${PROJECT:-/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training}
export IMAGE=${IMAGE:-$PROJECT/containers/isaaclab-hcr-v2.sif}
export REPO=${REPO:-$PROJECT/v02/HCR_Genesis_PACT_Development}
TOOLS="$REPO/containers/isaaclab"

# Saved method-specific PPO/mechanics/seed settings are restored, not overridden.
# 10000 ADDITIONAL updates from the manifest source; resume finishes that budget.
export FINETUNE_SMOKE=${FINETUNE_SMOKE:-0}
if [[ "$FINETUNE_SMOKE" != 1 ]]; then
    export CONTINUATION_UPDATES=${CONTINUATION_UPDATES-10000}
    export NUM_ENVS=${NUM_ENVS-10240}
fi
# Explicit FINETUNE_SMOKE=1 uses shared defaults 12 updates / 64 robots.
# Optional: export CONTINUATION_RESUME="/scratch/.../continuation_002000.pt"
# Optional: export PREFLIGHT_ONLY=1 for CPU contract checks, no simulation.
VARIANT=15

# New, job-specific output. Do NOT mkdir here: the dispatcher requires it absent.
export RUN_DIR=${RUN_DIR:-$PROJECT/training_runs/${SLURM_JOB_ID:?Set SLURM_JOB_ID or RUN_DIR}_profile_ab15}
LOCAL_SCRATCH="${SLURM_TMPDIR:-/tmp}"
export RUNTIME_DIR=${RUNTIME_DIR:-$LOCAL_SCRATCH/hcr-isaaclab-${SLURM_JOB_ID:-local}-profile-ab15}
export APPTAINER_CACHEDIR="$RUNTIME_DIR/apptainer-cache"
export APPTAINER_TMPDIR="$RUNTIME_DIR/apptainer-tmp"
export APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export OMNI_KIT_ACCEPT_EULA=YES
export SLURM_EXPORT_ENV=ALL
module load apptainer/latest

# Shared run.sh first validates all writable paths and atomically creates RUN_DIR.
# It records hostname/date, ls/findmnt/df diagnostics, and nvidia-smi every 5 s.
# Its EXIT/INT/TERM traps clean up only this job's monitor and preserve training
# exit status. No monitoring files are opened before source/resume protection.
# srun preserves scheduler GPU visibility; the container uses cuda:0.
exec srun /bin/bash "$TOOLS/launch_pilot_profile_finetune.sh" "$VARIANT" "$@"
