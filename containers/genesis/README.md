# Genesis/SPH + HardPACT Apptainer runtime

This is a **separate image**, not a replacement for `isaaclab-hcr-v2.sif`.
It snapshots the working `genesis_hardpact_qp` environment, including its locally
modified Genesis package, BARD, Pinocchio, Warp, CuPy, cuPIQP and PyTorch.
No host Conda environment is needed to run the image.

## Live code and persistent outputs

`run.sh` binds the selected checkout to `/workspace/repo` and imports Python from
there. **Saved local edits, including uncommitted edits, are used at every launch.**
Nothing is copied over your checkout and no `pip install` is run at startup.
Dependency libraries (including patched Genesis itself) are frozen in the SIF;
changes to those libraries require a new image. Unsaved editor buffers cannot be
used. Do not edit a running experiment's source if reproducibility matters.

The writable host `RUN_DIR` is mounted at `/output`. Runtime caches and container
home live under `RUN_DIR/runtime`. Use `/output/...` for script output arguments.
There is no terminal-output redirection or `tee`; terminal output is printed only.
`launch-metadata.txt` records host Git identity, image path and GPU selection.
Scripts retain their own result/configuration manifests. Models are not baked
into the image. Optional `CHECKPOINT_DIR` is mounted read-only at `/checkpoints`.

## Build on the source machine

Requires Apptainer with fakeroot support, network access for Ubuntu/OS packages,
and ample temporary disk space (allow at least 40 GB). The source Conda environment
and the Isaac Lab image are not changed. The isolated packer is pinned to 0.8.1;
older 0.6.0 incorrectly handles Python 3.10 environment paths.

```bash
cd /path/to/HCR_HardPact
SOURCE_ENV=/home/oyoungquist/.conda/envs/genesis_hardpact_qp \
  bash containers/genesis/build.sh
```

Default artifact: `container_exports/genesis-hardpact-sph-v1.sif`, with `.sha256`
sidecar. Build inputs stay in ignored `container_exports/genesis-sph-build/`.
Use a **new BUILD_DIR and IMAGE** when dependencies change; do not reuse an old
environment tarball. The builder refuses to overwrite an image. Source Python
hashes and dependency versions are embedded in `/opt/hcr/source-manifest.json`;
`check` validates them. Full freeze and existing dependency warnings are in
`/opt/hcr/pip-freeze.txt` and `/opt/hcr/pip-check.txt`.

## Transfer to another machine

### RTX 50-series / Blackwell image

Use `genesis-hardpact-blackwell-v2.sif` on RTX 5070-class machines. The older
`genesis-hardpact-sph-v1.sif` contains Torch 2.8.0+cu126 without `sm_120` kernels
and fails on that GPU. The new image retains the patched Genesis installation
and uses Torch 2.8.0+cu128, torchvision 0.23.0+cu128 and torchaudio 2.8.0+cu128.
The host still needs a compatible NVIDIA driver; installing a host CUDA toolkit
is not necessary. Select this image explicitly (the legacy default is unchanged):

```bash
export IMAGE="$HOME/Research/containers/genesis-hardpact-blackwell-v2.sif"
cd "$HOME/Research/HCR_Genesis_PACT_Development"
export RUN_DIR="$PWD/diagnostics/genesis_blackwell_check"
CUDA_VISIBLE_DEVICES=0 bash containers/genesis/run.sh check
CUDA_VISIBLE_DEVICES=0 bash containers/genesis/run.sh sph-smoke
```

`check` reports Torch's compiled architectures and the actual GPU capability.
Run these checks on the destination machine before a campaign. Then use the
same `IMAGE` with the existing approach launchers. Use fresh result directories:
recordings made with a different native runtime are not interchangeable on resume.

To rebuild from the separately cloned environment, without replacing v1:

```bash
SOURCE_ENV=/home/oyoungquist/.conda/envs/genesis_hardpact_blackwell \
BUILD_DIR="$PWD/container_exports/genesis-blackwell-build" \
IMAGE="$PWD/container_exports/genesis-hardpact-blackwell-v2.sif" \
bash containers/genesis/build.sh
```

Copy the SIF plus checksum, the current repository including `resources/`, and
the selected checkpoint with its saved resolved configuration. The packed Conda
tarball/build tools are **not** required. Linux x86-64, Apptainer, a compatible
NVIDIA GPU/driver, and writable output/cache space are required. The host does not
need CUDA or Python packages. Runtime portability still requires a smoke check
on each new GPU/driver; no claim is made that every GPU is validated.
Run `sha256sum -c genesis-hardpact-sph-v1.sif.sha256` beside the transferred SIF
before first use.

```bash
export IMAGE="$HOME/Research/containers/genesis-hardpact-sph-v1.sif"
cd "$HOME/Research/HCR_Genesis_PACT_Development"
export RUN_DIR="$PWD/diagnostics/genesis_container_check"
CUDA_VISIBLE_DEVICES=0 bash containers/genesis/run.sh check
CUDA_VISIBLE_DEVICES=0 bash containers/genesis/run.sh sph-smoke
```

Only one GPU is exposed per run. Choose the physical GPU with
`CUDA_VISIBLE_DEVICES`; script arguments inside the container use **`cuda:0`**.
The launcher preserves an existing Slurm GPU assignment; do not replace it on
Unity. Add `--dry-run` before the mode to inspect the command without creating
outputs or starting Apptainer. No new environment or model is selected silently.

## Existing frozen HardPACT no-liquid smoke

```bash
export CHECKPOINT_DIR="$PWD/logs/hardpact_iclr/go2_hard_pact_rss_full/Nov26_11-50-42_hard_pact_rss_full_isaaclab"
export RUN_DIR="$PWD/diagnostics/genesis_container_policy"
CUDA_VISIBLE_DEVICES=0 bash containers/genesis/run.sh script \
  legged_gym/scripts/play_go2_hard_pact_genesis.py \
  --checkpoint /checkpoints/model_16000.pt \
  --config /checkpoints/hard_pact_resolved_config.json \
  --headless --gpu cuda:0 --num_envs 2 --steps 50 \
  --output /output/qp_smoke
```

Append `--video` for the existing offscreen recorder. The evaluation refuses an
existing output directory; choose a new name for each run. To run another current
repository script, use `script path/inside/repo.py ...`. For the data-collection
checkout, set `REPO=/path/to/that/checkout`; it must contain the intended scripts
and assets. Generic script dispatch is not a new training or SPH policy pipeline.

## Scope and limitations

The small SPH smoke tests gravity and rigid-floor interaction. The HardPACT smoke
tests a frozen policy and every-substep QP **without liquid**. These do not validate
a full coupled HardPACT+SPH transport experiment. See
[the existing integration boundary](../../docs/genesis_hardpact_smoke.rst).
The image preserves pre-existing NumPy requirement conflicts reported by qpth and
cmeel-boost rather than silently upgrading the validated simulator environment.
See [executed validation](VALIDATION.md) for actual checks and limitations.
