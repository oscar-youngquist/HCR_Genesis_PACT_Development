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
