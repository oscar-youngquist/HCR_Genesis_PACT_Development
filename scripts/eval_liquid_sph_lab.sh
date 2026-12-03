#!/usr/bin/env bash
# No Conda mutation or training setup; use the audited Genesis+QP interpreter.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-$HOME/.conda/envs/genesis_hardpact_qp/bin/python}
[[ -x "$PYTHON_BIN" ]] || { echo 'Set PYTHON_BIN to the Genesis+cuPIQP environment Python' >&2; exit 2; }
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" legged_gym/scripts/play_eval_liquid_sph.py "$@"
