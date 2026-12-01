#!/bin/bash
# Four sequential DACT/SPH demonstrations; no scheduler or training changes.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output="${1:?Usage: collect_targeted_liquid_media.sh OUTPUT_DIRECTORY [capture overrides]}"
shift
mkdir -p "$output"
failed=0
for litres in 6; do
  terrain_id=0
  for terrain in rough slope stairs obstacles; do
    success=0
    for attempt in 0 1; do
      target="$output/${litres}L-${terrain}-push-attempt${attempt}"
      if [[ -e "$target/manifest.json" ]]; then
        if grep -q '"status": "complete"' "$target/manifest.json"; then success=1; break; fi
        continue
      fi
      seed=$((3000 + litres*100 + terrain_id*10 + attempt))
      printf '%s Capturing %s\n' "$(date -Is)" "$target"
      if bash "$script_dir/visualize_liquid_collection.sh" \
        --capture "$target" --num-envs 1 --seed "$seed" --headless \
        --payload-litres "$litres" --capture-terrain "$terrain" \
        --camera-preset close --record-telemetry --fill-light 5 --fill-light-direction -.4 1 -.25 --ambient-light .25 --feature-platform 1.0 --terrain-difficulty .5 \
        --excitation torso_push --excitation-time 3 --push-force 30 --push-duration .2 \
        --duration 11 --settle-seconds 1 --fps 50 --event-png-period .2 \
        "$@" > "${target}.console.log" 2>&1; then success=1; break; fi
    done
    [[ "$success" == 1 ]] || failed=$((failed+1))
    terrain_id=$((terrain_id+1))
  done
done
"${PYTHON:-$HOME/.conda/envs/genesis_lr/bin/python}" -m liquid_collection.media "$output"
printf 'Incomplete combinations: %s\n' "$failed"
[[ "$failed" == 0 ]]
