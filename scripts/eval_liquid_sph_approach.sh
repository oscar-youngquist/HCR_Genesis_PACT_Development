#!/usr/bin/env bash
# Common local/Apptainer dispatch; all experiments use the same Python/YAML.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
approach=$1; shift
backend=lab
if [[ ${1:-} == --apptainer ]]; then backend=apptainer; shift; fi
dry=()
if [[ $backend == apptainer && ${1:-} == --launcher-dry-run ]]; then dry=(--launcher-dry-run); shift; fi
exec bash "$ROOT/scripts/eval_liquid_sph_${backend}.sh" "${dry[@]}" --approach "$approach" "$@"
