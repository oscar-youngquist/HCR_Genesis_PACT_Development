#!/usr/bin/env bash
# Live REPO bind, externally accessible RUN_DIR; scheduler visibility untouched.
# Copy shared scenario JSON and .noise.npz into RUN_DIR. Python owns the
# fixed 200-episode campaign and sharding by whole payload configuration.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dry=()
if [[ ${1:-} == --launcher-dry-run ]]; then dry=(--dry-run); shift; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-1}
if [[ ${#dry[@]} == 0 ]]; then
    image=${IMAGE:-$ROOT/container_exports/genesis-hardpact-sph-v1.sif}
    [[ -f "$image" ]] || { echo "Missing image: $image" >&2; exit 2; }
    APPTAINERENV_RSS_IMAGE_SHA256=$(sha256sum "$image")
    export APPTAINERENV_RSS_IMAGE_SHA256=${APPTAINERENV_RSS_IMAGE_SHA256%% *}
fi
exec bash "$ROOT/containers/genesis/run.sh" "${dry[@]}" script legged_gym/scripts/play_eval_liquid_sph.py --device cuda:0 "$@"
