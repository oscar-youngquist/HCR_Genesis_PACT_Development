#!/usr/bin/env bash
# Explicit user launch only. Preparation never runs this script.
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
SETUP="${B1_FIT_SETUP:-$REPO/sysid/data/fitting/B1_001/pace_001pct_ready}"
export ISAACLAB_SIF="${ISAACLAB_SIF:-/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif}"
export SYSID_RUNTIME_DIR="${SYSID_RUNTIME_DIR:-/tmp/hcr-b1-001-fit-runtime}"
PYTHON="${SYSID_PYTHON:-/home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python}"
# Fail before opening Kit/GPU on unresolved contracts or missing split inputs.
"$PYTHON" -c 'import json,sys; from pathlib import Path; from sysid.config import load_config; from sysid.data import load_split
p=Path(sys.argv[1]); report=json.loads((p/"setup_report.json").read_text())
if report["status"]!="ready": raise SystemExit("Fit setup is BLOCKED:\n"+"\n".join(report["blockers"]))
c=load_config(p/"config.json"); load_split(p/"split.json",c,"fit")' "$SETUP"
if [[ -e "$SETUP/fit" ]]; then
    printf '%s\n' 'Fit output already exists; review it and use explicit compatible resume.' >&2
    exit 1
fi
exec bash scripts/run_sysid_isaaclab.sh --config "$SETUP/config.json" fit \
  --manifest "$SETUP/split.json" --out "$SETUP/fit" --device cuda:0 \
  --population 4096 --generations 200 --seed 0 --sigma 0.5 \
  --epsilon 0.0001 --velocity-weight 0 --velocity-scale 1
