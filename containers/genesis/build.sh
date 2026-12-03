#!/usr/bin/env bash
# Snapshot a working, locally patched environment. Never modify that environment.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
SOURCE_ENV=${SOURCE_ENV:?Set SOURCE_ENV to the working genesis_hardpact_qp prefix}
BUILD_DIR=${BUILD_DIR:-$repo/container_exports/genesis-sph-build}
IMAGE=${IMAGE:-$repo/container_exports/genesis-hardpact-sph-v1.sif}
[[ ! -e "$IMAGE" ]] || { echo "Refusing to overwrite $IMAGE" >&2; exit 2; }
mkdir -p "$BUILD_DIR"
if [[ -f "$BUILD_DIR/genesis-env.tar.gz" ]]; then
    [[ -f "$BUILD_DIR/source-manifest.json" ]] || { echo 'Existing archive requires its source-manifest.json' >&2; exit 2; }
    "$SOURCE_ENV/bin/python" "$here/runtime.py" --snapshot "$BUILD_DIR/current-manifest.json"
    cmp "$BUILD_DIR/source-manifest.json" "$BUILD_DIR/current-manifest.json"
else
    "$SOURCE_ENV/bin/python" "$here/runtime.py" --snapshot "$BUILD_DIR/source-manifest.json"
    python3 -m venv "$BUILD_DIR/pack-tools"
    "$BUILD_DIR/pack-tools/bin/python" -m pip install conda-pack==0.8.1
    "$BUILD_DIR/pack-tools/bin/conda-pack" -p "$SOURCE_ENV" \
        -o "$BUILD_DIR/genesis-env.tar.gz" --ignore-editable-packages
fi
cd "$BUILD_DIR"
apptainer build --fakeroot "$IMAGE" "$here/genesis.def"
(cd "$(dirname "$IMAGE")" && sha256sum "$(basename "$IMAGE")") > "$IMAGE.sha256"
printf 'Built: %s\n' "$IMAGE"
