#!/usr/bin/env bash
# Scheduler visibility is forwarded by run.sh; its one visible GPU is cuda:0.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SIMULATOR=isaaclab_b1z1_pact
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
exec python -u legged_gym/scripts/train_pilot_profile_finetune.py --gpu cuda:0 "$@"
