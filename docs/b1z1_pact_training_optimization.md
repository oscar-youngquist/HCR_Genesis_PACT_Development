# PACT Training Optimization (3079739)

No training hyperparameters, ablation switches, FiLM coordinates, mechanics,
sample counts, curricula, reference limits, or refinement iterations changed.
The normal `legged_gym/scripts/train.py` entry point remains the interface.

## Changes

- Minibatch scalar totals stay detached on GPU until the update boundary.
  Float64 accumulation preserves the previous Python-double summation.
  Actor diagnostic totals are also transferred together. Decision-making
  synchronization (KL, force gates, validity, optimizer) remains intact.
- The canonical training path replaces parameter hooks with batched finite
  checks on objective gradients before PCGrad and on merged gradients after
  PCGrad, plus direct PPO and diagnostic VJP boundaries. This is a count of
  nonfinite elements observed at boundaries, not unique parameters. Other
  users of PCGrad have no observer unless explicitly attached.
- Representation caches retain detached LU factors/pivots; actor caches retain
  detached Cholesky factors/status. Actor solves use two triangular solves:
  `cholesky_solve` was benchmarked and rejected as slower on this GPU.
  RHS gradients remain enabled. Representation singular systems still fail;
  non-positive actor systems remain excluded. Caches are never shared between
  actor and representation state packets.
- Pose attempts consume all original random proposals and scores but only
  check unresolved matched pairs. Fixed displacement candidates are hoisted.
  Targeted row indices are reused between estimator and interaction reporting,
  invalidated on every partial/full reset.
- `checkpoint_payload()` allows `pact_training` metadata to be added before
  one atomic write. CPU reload and the intermediate save are removed. Legacy
  metadata normalization on *load* and additional-update resume semantics stay.

Finite-travel refinement was inspected and left unchanged. In particular,
failed-row compaction, weighted DLS, FK/Jacobian recomputation, endpoint and
path tolerances, and all diagnostic meanings are unchanged. An attempted
redundant-probe cleanup was not retained without a compiled-path benefit.

## Measurements

RTX 4090, PyTorch 2.7.0+cu128, GPU 1. Kernel benchmarks use 5 warmups and 10
measured repeats at 10,240 **rows**, not 10,240 simulated robots. Values are
median milliseconds. See the accompanying machine-readable report.

[Machine-readable measurements](b1z1_pact_training_optimization_results.json)

| Workload | Before | After |
|---|---:|---:|
| Representation solve + RHS backward | 1.062 | 0.120 |
| Actor validation/solve + RHS backward | 1.268 | 0.154 |
| 32 metrics over 20 minibatches | 4.613 | 1.925 |
| Finite checks, 32 parameter tensors | 0.771 | 0.094 |
| Atomic checkpoint pipeline, 63.9 MB payload | 230.414 | 148.619 |
| Paired sampler reset, GPU, 10,240 rows | 11.650 | 8.061 |

Factor construction is additional: 0.899 ms LU / 0.223 ms Cholesky per
10,240 rows, amortized across repeated loss/backward evaluations. Added cache
storage is 2,604 bytes per representation row and 2,504 per actor row at
float32/25 coordinates (including pivot/status). At 10,240 robots x 24 steps
and actor fraction 0.2, about 728 MiB is added while both caches coexist.
Actor cache lifetime remains one sampled epoch; representation remains one
update. Inverse-only representation needs no solve factors. Kernel peak-memory
measurements include fixture tensors and are not full-training peak memory.

The sampler benchmark uses real spherical/box/ground displacement tests and
a deterministic collision-path stand-in, not simulation. Checked geometry
rows fell 48,960 -> 7,102; descriptors and CUDA RNG state were exactly equal.
CPU reset measurements at 10,240 rows were 451.906 -> 74.842 ms.

Canonical simulator smoke: 64 robots, seed 42, 12 updates, identical smoke
settings. Excluding the first two updates, medians were:

| Phase | Before (s) | Final (s) |
|---|---:|---:|
| Collection | 2.437 | 2.470 |
| Learning | 1.858 | 1.789 |

Learning improved about 3.7%; collection did not. The complete loops took
125.09 / 72.36 s, but these include different late compilation stalls and
**are not a computational speedup claim**. The smoke trajectories diverged
after numerical solve differences; targeted loaded samples were 39 / 0.
They therefore do not establish matched sustained-load performance. Identical
input output/loss/action/encoder-gradient parity is covered separately.

## Reproduction

Run from the repository in the existing Isaac Lab environment:

```bash
export SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=.:tests OMP_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1
python tests/benchmark_b1z1_training_optimization.py \
  --device cuda:1 --rows 10240 --repeats 10 \
  --checkpoint /tmp/pact_optimization_before/model_12.pt \
  --output /tmp/pact_optimization_components.json
python tests/benchmark_b1z1_sampler_optimization.py \
  --device cuda:1 --rows 10240 --repeats 10 --output /tmp/pact_sampler.json
python legged_gym/scripts/train.py --task b1z1_pact --pact_smoke \
  --max_iterations 12 --num_envs 64 --gpu cuda:1 --headless --seed 42 \
  --pact_output_dir /tmp/pact_optimization_new_run
python legged_gym/scripts/train.py --task b1z1_pact --pact_smoke \
  --resume --load_run /tmp/pact_optimization_before --ckpt 12 \
  --max_iterations 2 --num_envs 64 --gpu cuda:1 --headless --seed 42 \
  --pact_output_dir /tmp/pact_optimization_new_resume
```

Use a new output directory per run. For a fresh baseline, run the same smoke
command in a separate checkout of `3079739` with its normal assets/dependencies.
The paired sampler benchmark itself reads its baseline directly from that Git
commit. Add `--profile-geometry` to the kernel benchmark to profile the unchanged
finite-travel witness on synthetic 20 cm demands. This is not an IK certificate.

## Validation and Limits

220 focused CPU tests passed; 3 CUDA cases were skipped in the CPU-only suite.
Four additional actor-gradient cases passed with GPU 1 exposed (CPU/CUDA,
float32/float64).
Tests cover loss/action/encoder gradients, invalid matrices, exact fresh and
continuation sampler RNG/descriptors, reset index invalidation, checkpoint
round trips, schedules, FiLM modes, and ablation isolation. The separate GPU
simulator smokes completed with zero reported nonfinite gradient elements.

Strict resume of the **unoptimized** iteration-12 checkpoint completed two
additional updates and saved iteration 14, with zero nonfinite gradients.
Resolved training settings matched exactly; the only fresh-run environment
difference was the pre-existing randomly selected viewer indices.

Unchanged finite-travel refinement took 2.43 ms for 10,240 synthetic +X 20 cm
requests (all required and recovered through refinement, broad test limits).
Profiling identified batched matrix products and FK elementwise work as the
largest device operations. This is not a collision/IK certificate or a timing
of the full simulator reference path.

Six broader-suite failures reproduced on the unmodified starting commit:
`test_compact_epoch_cache_mapping_and_release` has an incomplete actor fixture;
five `test_b1z1_actor_rejection.py` cases assume older rejection/UniFP settings.
Those tests/settings were not weakened or changed.

Full 10,240-environment training, production peak GPU memory, and matched
sustained-load end-to-end throughput remain unmeasured. Compilation-dependent
latency and repeated FK/Jacobian/subset work remain collection bottlenecks.
No full training or policy-performance evaluation was launched.
