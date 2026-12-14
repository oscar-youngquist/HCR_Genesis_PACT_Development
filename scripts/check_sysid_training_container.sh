#!/usr/bin/env bash
# Optional existing-container launcher. No hardware transport or RL invocation.
set -euo pipefail
: "${ISAACLAB_SIF:?Set ISAACLAB_SIF to an existing IsaacLab/IsaacSim >=5 image}"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${SYSID_RUNTIME_DIR:-/tmp/hcr-sysid-training-profile}
deps=${SYSID_DEPENDENCIES:-/tmp/hcr-sysid-deps}
mkdir -p "$runtime"/{home,kit-cache,kit-data,kit-logs}
kit=/opt/env/lib/python3.11/site-packages/isaacsim/kit
# Split manifests pin absolute recording paths. Preserve their host repository
# paths inside the container as well as the conventional /workspace/repo alias.
exec apptainer exec --nv --home "$runtime/home" \
  --bind "$repo:/workspace/repo" --bind "$repo:$repo" \
  --bind "$runtime:/runtime" --bind "$runtime:/output" \
  --bind "$runtime/kit-cache:$kit/cache" --bind "$runtime/kit-data:$kit/data" \
  --bind "$runtime/kit-logs:$kit/logs" \
  --env "PYTHONPATH=/workspace/repo:$deps" --env OMNI_KIT_ACCEPT_EULA=YES \
  --env SIMULATOR=isaaclab --env LD_PRELOAD=/opt/env/lib/libstdc++.so.6 --env ACCEPT_EULA=Y "$ISAACLAB_SIF" python -u /workspace/repo/scripts/check_sysid_training_profile.py "$@"
