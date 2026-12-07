#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export SIMULATOR=isaaclab_b1z1_pact
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
# run.sh owns scheduler visibility; no checkpoint migration or hidden seed.
exec python -u legged_gym/scripts/train_b1z1_dico.py --gpu cuda:0 "$@"
