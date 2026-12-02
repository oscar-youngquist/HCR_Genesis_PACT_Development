#!/bin/bash
#SBATCH --job-name=b1z1-profile-ab15-no_channel_physics
#SBATCH --partition=gpu-highvram
#SBATCH --constraint=l40s
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training
#SBATCH --output=/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training/isaaclab-profile-%j.out
# Job Composer: edit resource directives here (shell variables do not expand in #SBATCH).
# Runtime overrides: CONTINUATION_UPDATES, NUM_ENVS, CONTINUATION_RESUME, RUN_DIR.
set -euo pipefail
module load apptainer/latest
export PROJECT=${PROJECT:-/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training}
export REPO=${REPO:-$PROJECT/v02/HCR_Genesis_PACT_Development}
export SLURM_EXPORT_ENV=ALL
exec srun /bin/bash "$REPO/containers/isaaclab/launch_pilot_profile_finetune.sh" 15 "$@"
