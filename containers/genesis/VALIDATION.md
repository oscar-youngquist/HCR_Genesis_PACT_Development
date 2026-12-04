# Blackwell image validation — 2026-12-03

New artifact: `container_exports/genesis-hardpact-blackwell-v2.sif` (~6.0 GiB).
SHA256: `fbd69045a5fa6381b1d3a4447feb08e74b66bd7324d616f5bac003009543ed83`.
Source environment: `/home/oyoungquist/.conda/envs/genesis_hardpact_blackwell`,
cloned from `genesis_hardpact_qp`; upgraded only Torch/vision/audio and their CUDA
dependencies to 2.8.0+cu128 / 0.23.0+cu128 / 2.8.0+cu128. All 718 non-bytecode
Genesis package files match the original byte-for-byte (including 208 Python
files). Original environment remains Torch 2.8.0+cu126; original SIF checksum
was rechecked and remains the v1 checksum below.

Executed on physical GPU 1, RTX 4090, driver 580.178.04, Apptainer 1.5.4,
logical cuda:0. Other GPU workloads were present. Base repository commit:
`946726c2577cdcbae29389b408eb4055dfeb5993`, plus runtime-report/documentation edits.

- Runtime check passed: embedded source identity, mounted checkout, Torch/CuPy
  arithmetic, Warp discovery, BARD/cuPIQP imports. Torch reports CUDA 12.8 and
  architectures including `sm_120`. **No RTX 5070 hardware test was performed.**
- Native SPH smoke passed: 163 particles, 50 steps, finite positions, gravity and
  floor support. Mean z 0.159909 → 0.002291 m; minimum z 0.000163 m.
- Actual RSS SPH launcher passed: two allocated environments, one assigned
  4 L water/slope episode, 20 control steps (0.4 s), timeout completion,
  zero failures/numerical-invalid samples/measured torque violations. Telemetry
  readback found 80 QP calls and execution alpha=1. Particle-derived mass
  3.928785 kg. Collection ~42 s; campaign ~150 s including initialization.
  These tiny shared-GPU timings are not throughput or performance benchmarks.
- Used YAML-selected liquid-finetuned `model_24000.pt`, SHA256
  `b43b581fc1e924723dce2ff79fa55f29c80d4d1ed1d3b84f76772c06c66784cf`.
- `tests/test_genesis_container.py`: **3 passed** in the cloned environment.
- Existing qpth/cmeel-boost NumPy requirement warnings and optional Genesis
  read-only SPH log warning remain; executed paths passed. No training occurred.

Host artifacts: `diagnostics/genesis_blackwell_validation/` (`runtime.json`,
`sph.json`, `rss_smoke/episodes.csv`, completion metadata and binary telemetry).
Commands executed from the worktree:

```bash
export IMAGE="$PWD/container_exports/genesis-hardpact-blackwell-v2.sif"
export RUN_DIR="$PWD/diagnostics/genesis_blackwell_validation"
CUDA_VISIBLE_DEVICES=1 bash containers/genesis/run.sh check
CUDA_VISIBLE_DEVICES=1 bash containers/genesis/run.sh sph-smoke
CUDA_VISIBLE_DEVICES=1 bash scripts/eval_liquid_sph_rss_full.sh --apptainer \
  --device cuda:0 --num-envs 2 --volumes-l 4 --terrain-families slope \
  --episode-repetitions 1 --episode-length-s 0.4 \
  --shards 2 --shard-index 0 --output /output/rss_smoke
```

Use a fresh output directory when repeating. Destination-machine checks remain
required; `sm_120` kernels address the observed Torch incompatibility but do not
prove all simulator/driver paths on an RTX 5070. No rendering or full campaign
was tested with this image. Existing v1 results must not be resumed under a
different native-runtime identity.

# Executed validation — 2026-12-02

Built in the `HCR_HardPact` worktree on `rescaled_qp_exps`, base commit
`6c82434a` plus the container/provenance changes in this patch. No simulator,
learning objective, training default, source environment, or Isaac Lab image was
changed. No training was launched.

Artifact: `container_exports/genesis-hardpact-sph-v1.sif` (~5.5 GiB).
SHA256: `433d69f98bf7a4845d15653c7135d02a97820661792086841871f86ce6e5d167`.

## Runtime checks actually executed

- Apptainer 1.5.4, Ubuntu 22.04 image; physical GPU 0, RTX 4090, exposed as
  logical `cuda:0`. Other GPU workloads were present; timings are not benchmarks.
- Python 3.10.19, Genesis 0.3.11 with local modifications, PyTorch 2.8.0+cu126,
  Warp 1.14.0, CuPy 14.2.0, cuPIQP 0.1.0, BARD 0.4.3, Pinocchio 3.9.0,
  GStaichi 4.6.0.
- `check`: all 208 Genesis Python-source hashes match the source environment;
  dependency imports, Torch/CuPy CUDA arithmetic and Warp CUDA discovery passed.
  Repository import resolved to `/workspace/repo/legged_gym/__init__.py`.
- `sph-smoke`: 163 liquid particles, 50 steps at 0.005 s, two physics substeps.
  Finite positions; mean height fell from 0.159909 to 0.002355 m; minimum height
  0.000135 m, above the rigid floor. Build 15.08 s; stepping 0.152 s. This small
  test does not establish production SPH accuracy or performance.
- Frozen Nov26 `model_16000.pt`: two environments, 20 control steps, four QP
  solves per non-reset control interval, zero resets, finite outputs, policy
  weights unchanged. Collection/check time 14.25 s excludes initial scene setup.
  No liquid was included in this policy smoke.
- Offscreen video: repeated the same two-environment/20-step QP smoke with
  `--video --output /output/qp_video_smoke`. Passed with zero resets and unchanged
  weights; recorded ten frames at 25 fps (0.4 s simulated time), with 24.35 s
  collection/check/render time. Video and non-video tracking values matched.

Checkpoint SHA256: `eebf6d35af14ccc89dabe46c02ab8aa8270bbf2e1b962b13a6ce49e2922491c4`.
Saved config SHA256: `44c3953ca955f26d3818395c48dadb8a408f8202e11c244111b9ed3975d7968d`.
Detailed results: `diagnostics/genesis_container_validation/{runtime.json,sph.json,qp_smoke/summary.json}`.
These are generated host-side results, not committed source.

## Focused checks

```bash
bash -n containers/genesis/build.sh containers/genesis/run.sh
NUMBA_CACHE_DIR=/tmp/hcr-genesis-container-numba SIMULATOR=genesis_pact \
  PYTHONPATH=. /home/oyoungquist/.conda/envs/genesis_hardpact_qp/bin/python \
  -m pytest -q -p no:cacheprovider \
  tests/test_genesis_container.py tests/test_hardpact_genesis_play.py
```

**7 passed**. An initial sandboxed attempt without the writable Numba cache
failed importing Genesis (source cache directory read-only); the explicit cache
rerun passed. Container cache directories are already writable.
Launcher checks cover argument forwarding, live source binding, no-write dry-run,
single-GPU visibility and rejection of scripts outside the checkout.

## Preserved warnings and unvalidated scope

- Existing qpth/NumPy and cmeel-boost/NumPy requirement conflicts remain in the
  source snapshot. The image records `pip check` output; it does not hide these
  warnings or upgrade the source packages. Tested paths passed despite them.
- Genesis's VolumeSampling helper warns that its optional log under read-only
  `genesis/ext/output` cannot be opened. Particle generation and the SPH check
  succeeded. This is not a captured terminal transcript.
- Existing URDF material/`dont_collapse`, reference-joint-limit and Pydantic
  warnings remain. No tolerance or model changes were made to suppress them.
- No full coupled HardPACT+SPH transport validation, long rollout, training,
  remote-machine/Unity execution, or cross-GPU portability claim is made.
  Validate on the destination machine before production experiments.
