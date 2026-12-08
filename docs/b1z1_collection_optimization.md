# B1Z1 PACT collection optimization

This records the initial optimization round. The subsequent execution changes
and matched measurements are documented in [the follow-up](b1z1_collection_followup.md).

This is an execution-only change to compliance checking. Training settings,
randomization, sampling, physical forces, rewards, architectures, and the
reference/filter equations are unchanged. Zero loading does not bypass checks.

## Implementation

- Prefix clipping checks the full candidate once, then binds measured geometry
  for the initially rejected rows and performs the same four swept bisections.
  Initially safe rows retain their exact candidates.
- Recovery keeps the original four-anchor order and all geometric rejection
  diagnostics for recovering robots. Witness solves visit only unresolved,
  geometrically admissible recovering rows. A supplied witness is reused for
  its path check; it does not bypass that check.
- In this initial round, pure FK, Jacobian and weighted-DLS kernels were compiled
  separately from the bounded refinement loop (the follow-up fuses refinement).
  No witness is cached across different targets or
  configurations. The unused local probe is no longer evaluated when a finite
  travel witness has already been supplied.
- Small batches duplicate their last row and discard padded outputs. Kernels
  are row-independent. Contiguous layouts and consistent inference-tensor
  metadata avoid extra signatures. Single-direction handoff qualification and
  recovery clearance are prewarmed in initialization and rollout modes without
  advancing references or consuming randomness.
- The legacy `collision_compact_refinement` field remains unchanged in saved
  configurations. It selects the optional CUDA-graph predicate path; rejected-row
  prefix selection is now used with either setting.

The weighted DLS formula, three residual-improving refinements, 0.25-rad step
bound, 25-mm endpoint tolerance, margins, swept collision/workspace predicates,
4-cm recruitment probe, and filter/anti-windup behavior remain intact.

## Verification

Focused CPU suite:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=.:tests OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_b1z1_collection_optimization.py \
  tests/test_b1z1_collision_compaction.py tests/test_b1z1_compliance_review.py \
  tests/test_b1z1_travel_coordinates.py tests/test_b1z1_directional_compliance.py \
  tests/test_b1z1_torso_compliance.py tests/test_pilot_interactions.py

SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=.:tests OMP_NUM_THREADS=1 \
python tests/benchmark_b1z1_travel.py
```

CPU oracle replay covers loading, release, elevated poses, boundaries,
collisions and recovery. CUDA replay uses bounded saved real rollout packets,
requiring exact endpoint/path decisions and prefix targets. Compiled witness
joint corrections use `atol=2e-5, rtol=2e-5`; residuals use
`atol=2e-6, rtol=2e-5`. These are numerical comparison tolerances, not relaxed
feasibility thresholds. End-to-end PPO trajectories are not promised bitwise
identical after repeated floating-point dynamics and policy updates.

## Benchmark artifacts

`analysis/pact_collection_optimization_4096.zip` contains the report, commands,
raw per-update timings, CPU/CUDA-event component spans, logical row counts,
compiler counts, configurations, source provenance, and saved parity packets.
Large traces, checkpoints and TensorBoard files are excluded.

Benchmarks use the canonical `train.py` entry point through process-local
diagnostic hooks, physical cuda:1, 4096 environments, 24 rollout steps, seed 1,
and the same local `model_200.pt` as the earlier diagnosis. Each throughput
condition has five warmup and twenty measured updates. The active-load override
is diagnostic-only and writes the existing interaction buffer before its single
physical application. It is not a production curriculum change.

The saved checkpoint contract hashes reference source files. The benchmark
records an explicit, narrowly checked migration of the two changed provenance
hashes while retaining all other strict resume checks. Production validators
are untouched: an older-source checkpoint still requires explicit provenance
handling rather than silently becoming compatible. Original checkpoints are
never overwritten.

Component times are inclusive and overlap; CUDA-event spans include launch
gaps and are not kernel busy time. Kernel row counts may include padding at
outer witness boundaries; logical refinement rows exclude internal duplicate
padding. Results establish local implementation correctness and performance,
not improved learned control or a projected Unity speedup.
