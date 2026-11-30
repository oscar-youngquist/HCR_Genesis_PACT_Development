#!/usr/bin/env bash
# Full-state transfer or resume; no training begins during packaging/testing.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo "Usage: $0 {start|resume} CHECKPOINT OUTPUT_DIRECTORY [liquid/training arguments]" >&2
  exit 2
fi
operation=$1
checkpoint=$(realpath "$2")
export RUN_DIR=$3
shift 3
export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export IMAGE=${IMAGE:-$REPO/../containers/isaaclab-hcr-v2.sif}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CHECKPOINT_DIR
CHECKPOINT_DIR=$(dirname "$checkpoint")
case "$operation" in
  start) load=(--load-operation stage_transfer --target-stage liquid) ;;
  resume) load=(--load-operation resume) ;;
  *) echo 'Choose start or resume' >&2; exit 2 ;;
esac
exec bash "$REPO/containers/isaaclab/run.sh" train go2_hardpact_finetune \
  --state-checkpoint "/checkpoints/$(basename "$checkpoint")" "${load[@]}" "$@"
