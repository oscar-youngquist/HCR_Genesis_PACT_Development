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
# Optional existing local Isaac Lab/cuPIQP environment. Container dispatch below
# stays unchanged; the Python training/transfer implementation is shared.
if [[ -n ${HARD_PACT_FINETUNE_PYTHON:-} ]]; then
  [[ -x "$HARD_PACT_FINETUNE_PYTHON" ]] || { echo 'Invalid HARD_PACT_FINETUNE_PYTHON' >&2; exit 2; }
  forward=(); dry_run=${HARD_PACT_DRY_RUN:-0}
  for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then dry_run=1; else forward+=("$arg"); fi
  done
  export SIMULATOR=isaaclab
  export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
  command=("$HARD_PACT_FINETUNE_PYTHON" -u "$REPO/legged_gym/scripts/train_hardpact_finetune.py"
    --task go2_hardpact_finetune --gpu cuda:0 --headless --state-checkpoint "$checkpoint"
    --checkpoint-log-root "$RUN_DIR/logs/hardpact_iclr/go2_hardpact_finetune"
    "${load[@]}" "${forward[@]}")
  if ((dry_run)); then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
  cd "$REPO"
  exec "${command[@]}"
fi
exec bash "$REPO/containers/isaaclab/run.sh" train go2_hardpact_finetune \
  --state-checkpoint "/checkpoints/$(basename "$checkpoint")" "${load[@]}" "$@"
