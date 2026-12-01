#!/bin/bash
# Sequential source footage; existing visualizer owns simulation and policy loading.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output="${1:?Usage: collect_liquid_media.sh OUTPUT_DIRECTORY [visualizer overrides]}"
shift
mkdir -p "$output"
failed=0
for litres in 2 4 6; do
  for terrain in flat rough slope stairs; do
    for take in 0 1; do
      camera=wide
      [[ "$take" == 1 ]] && camera=oblique
      success=0
      for attempt in 0 1; do
        target="$output/${litres}L-${terrain}-take${take}-attempt${attempt}"
        # Never overwrite a failed or completed attempt.
        if [[ -e "$target/manifest.json" ]]; then
          if grep -q '"status": "complete"' "$target/manifest.json"; then success=1; break; fi
          continue
        fi
        seed=$((1000 + litres*100 + take*10 + attempt))
        printf '%s Capturing %s\n' "$(date -Is)" "$target"
        if bash "$script_dir/visualize_liquid_collection.sh" \
          --capture "$target" --num-envs 1 --seed "$seed" --headless \
          --payload-litres "$litres" --capture-terrain "$terrain" \
          --camera-preset "$camera" --duration 11 --settle-seconds 1 --fps 50 \
          "$@" > "${target}.console.log" 2>&1; then
          if grep -q '"status": "complete"' "$target/manifest.json"; then success=1; break; fi
        fi
      done
      [[ "$success" == 1 ]] || failed=$((failed+1))
    done
  done
done
"${PYTHON:-$HOME/.conda/envs/genesis_lr/bin/python}" -m liquid_collection.media "$output"
printf 'Incomplete matrix entries: %s\n' "$failed"
[[ "$failed" == 0 ]]
