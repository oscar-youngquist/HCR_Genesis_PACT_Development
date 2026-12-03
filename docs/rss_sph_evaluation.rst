Frozen RSS SPH transport evaluation
==================================

Entry point: ``legged_gym/scripts/play_eval_liquid_sph.py``. This is evaluation
only: no training runner, optimizer or backward graph is constructed. The two
small simulator hooks are inactive outside the explicit liquid mixin. Existing
training, liquid collection and TCN application are not changed.

Defaults and inference contracts
-------------------------------

* Five physical environments; **20 total assigned episodes**, ten seconds each.
  Failures and timeouts both consume an episode. Finished/unassigned rows remain
  simulated but are masked out; they cannot replace assigned episode IDs.
* Real SPH rigid reactions, no TCN forces and no additional mass representing the
  fluid. Four 5 ms physics intervals per control update, with 40 native SPH
  substeps per interval (0.125 ms), matching the collection native timestep.
  Incompatible control/native timing is rejected rather than silently rescaled.
* ``rss_pos_ppo``, ``rss_coupled_ppo``, ``rss_guided_no_qp``, ``rss_qp_no_post``,
  ``rss_qp_imitation``, ``rss_full``, ``rss_no_fk``, ``rss_no_ff``,
  ``rss_no_channels`` and ``rss_no_qp_wrench`` resolve the existing feature matrix.
  No-QP methods do not initialize cuPIQP. QP methods use every-substep, alpha=1
  execution, with saved objectives, correction caps, constraints and tolerances.
  No-QP-wrench still omits the decoder wrench through its original feature switch.
* ``br`` uses the native 45-D, SI, absolute-joint-position student inference path.
  ``mule`` uses native nominal/adaptive histories, deterministic latent context,
  saved adaptive alpha/phase and torque/Jacobian foot-force proxies. Neither
  receives true fluid labels or simulator GRFs as actor inputs. Action scale is
  applied once by the physical controller. Native observation clipping is kept.
* Observation noise is enabled. Canonical sensor draws are precomputed by
  episode seed and indexed by control timestamp, not observation-call count or
  reset order. Their hash is saved. Commands/heading targets are manifest tapes;
  the realized heading-based yaw command necessarily depends on trajectory.
* Passive joint friction/damping/stiffness/armature use the reference saved final
  ranges' midpoints, with simulator readback. Kp/Kd/motor multipliers are one;
  delay, added mass/CoM variation, pushes and synthetic wrenches default off.
  ``--joint-{friction,damping,stiffness,armature}``, ``--kp``, ``--kd``,
  ``--motor-strength``, ``--delay-steps``, ``--contact-friction`` and ``--no-noise``
  provide explicit overrides. Contact friction is Genesis's **friction ratio**.
* ``--randomization-config file.json`` applies an explicit allowlist of existing
  ``domain_rand`` settings last. Unknown keys, unordered/nonfinite ranges and
  passive curriculum endpoints differing from the initial range are rejected.
  See ``RANDOMIZATION_KEYS`` in ``rss_scenarios.py`` for supported toggles/ranges,
  including additional mass/CoM, pushes, persistent wrenches, gains and delay.
  These optional disturbances are not the default benchmark, and their native
  reset-dependent sampling is not claimed to remain matched after failures.

The saved checkpoint's semantic inputs and weights are not migrated or resized.
BR/MULE physical checkpoint adapters have CPU fixture coverage, but no locally
available trained BR/MULE checkpoints were found for a full SPH run. Their
cross-backend physical behavior remains unverified; do not call it validated
production evaluation. All named RSS variants dispatch through one adapter;
only full and qp_no_post have executed SPH smoke coverage so far.

Scenarios, geometry and terrain
-------------------------------

Generate one manifest using a saved RSS configuration, then copy it unchanged
to all machines/methods. Every episode has an immutable ID, slot, terrain family,
initial offset/yaw, command tape and randomization/noise seeds. Controller timing,
model input semantics and action scaling remain checkpoint-specific.

The four equal-width geometric-fill strata are [2,4), [4,6), [6,8), [8,10) L.
Episode counts, not cohort counts, are balanced. Payload properties are sampled
inside the original collection preset bounds, conditioned on safe clearance and
the selected volume stratum; no bounds are expanded or fills clamped. Geometry,
mount offsets and liquid material are constant within a scene cohort. At the
defaults this means **four distinct payload samples, five episodes per sample**,
not twenty independently constructed payloads. Cohort processes run sequentially
and amortize one scene build across their assigned environments.

Requested bin, requested/geometric fill, actual native particle count, particle
mass sum and rest-volume sum(m/rho) are separate fields. A preset's name is never
interpreted as measured liters. Container capacity/clearance are validated.

Terrain uses the saved geometry with a literal difficulty argument of 0.5,
not an assumed midpoint row. Current generation gives slope magnitude 0.2,
stairs of 0.145 m, obstacle amplitude 0.12 m and rough amplitude 0.06 m.
Terrain families are slopes, rough, stairs down/up and discrete obstacles;
recorded assignments and origins are authoritative. ``--terrain flat`` is an
explicit diagnostic alternative. Robot-only boundary teleport is disabled;
boundary detection and any configured boundary termination remain observable.

Impulse measurement and vectorization
-------------------------------------

The authoritative measurement is the **same native particle momentum jump as
data collection**::

    J_robot_plus_other = sum_particles m * (v_before_couple - v_after_couple)
    K_world_origin = sum_particles x_couple cross [m * (v_before - v_after)]

This is sampled immediately around the installed rigid-SPH ``couple()`` stage,
not from the particle velocity difference across the full integrator step.
Gravity/pressure integration is not mistaken for rigid contact impulse. Native
particle-major [P,B,3] arrays are reduced across particles in batched Torch
operations. There are no Python loops over particles or environments, CPU
transfers, scalar tensor reads or per-native-step allocations in the reduction.
``ParticleImpulseReduction`` and ``LinkImpulseAudit`` reuse owned buffers. The
time loop remains sequential because each coupling step depends on the last.

Genesis's own ``ti_to_torch(copy=False)`` interop supplies cached zero-copy views
where supported. Prior velocity and the audit's prior force/moment are copied
before the native stage mutates them. The audited stage does not change particle
position/mass. An owned-copy fallback is explicit for builds without zero-copy
interop; other fluid couplers/force fields fail closed.

The patched runtime's rigid buffers contain **negative** applied coupling forces,
with moments about ``links_state.root_COM``. Their differences times native dt
provide an independent force-closure audit and identify non-receiving links.
Robot and physically attached tank links are receivers; fluid-ground/other-body
impulses are excluded. Only excluded-link moments need origin conversion.
Moments accumulate about the world origin, then shift once to the **endpoint
base-link origin** and rotate into endpoint body axes. Saved reaction is summed
impulse divided by the explicitly recorded interval, not instantaneous force.
The estimator/QP never receives this diagnostic ground truth.

The separate full-interval particle momentum/gravity check is recorded too.
It is not assumed algebraically zero: operator splitting, pressure and solver
effects can differ from the measured coupling stage. A small receiving-buffer
closure alone is not a validation of all fluid dynamics.

Binary dataset and ownership
----------------------------

Each cohort has ``metadata.json``, ``physics/``, ``control/`` and an atomic
``complete.json``. Each stream has a versioned shape/dtype ``schema.json``,
hash-indexed compressed NPZ chunks and its own completion marker. Frame/unit
conventions are in field names and this guide:

* Physics: interval-start time, control/substep/episode IDs, owned before/after
  world pose (wxyz), world velocities, q/dq, targets, PD/FF/requested/executed
  torque, actuator-control readback and internal generalized-force readback
  separately, feet, GRFs, SPH mass/CoM/momentum/containment and reaction intervals.
* QP: nominal/candidate/executed torques, primary/recovery/fallback stage,
  optimized forces, slack, residuals, corrections/clipping, explicit estimates,
  held decoder inputs/prediction age and wrench frames. Active normalized
  objective costs/residuals and modeled execution feasibility reuse assembly
  maps; **execution predictions retain candidate GRFs**. No diagnostic QP solve.
* Control: endpoint time, actor observation/raw action, native MULE channels,
  commands, body velocity/rpy, contact truth, both uniform termination height
  and center-weighted estimator height, overlapping failure masks, joint/torque
  violations and terminal flags captured **before automatic reset**.
* A terminal interval is retained. Subsequent states of a finished slot have
  ``valid_episode=False``. Physical failure overrides simultaneous timeout.
  Reset-crossing derivatives of finished slots are not valid samples.
* Unavailable method-specific estimates use NaN and validity masks. The current
  QP result does not expose per-row solver iteration counts; their validity mask
  is false. Independent pose estimates and instantaneous SPH forces do not
  exist. Commanded-position FK is not recomputed solely for logging. This first
  implementation does not add particle dumps, full QP-matrix dumps or video.

GPU blocks are preallocated under an explicit memory cap. A separate CUDA stream
copies blocks to pinned host slots; the bounded writer waits on CUDA events,
compresses, fsyncs and atomically indexes chunks. It applies backpressure rather
than dropping essential rows. No per-field per-step NumPy/CSV conversion.
``--block-steps`` and ``--buffer-mb`` control storage, not physical fidelity.
Metadata includes source/effective configurations, checkpoint/config hashes,
Git SHA/dirty state, source hashes, image identity when launched through the
wrapper, versions, timing and memory scope.

Resume verifies checkpoint, manifest and physical/evaluation settings. Fully
durable terminal episodes are kept even in an interrupted cohort; only unfinished
slots restart. A completed episode requires both terminal control and physics
chunks to be durable. GPU-only tails are lost on a crash and treated as
interrupted, not claimed complete. Old attempts are retained under
``.interrupted-N`` with recovered-episode metadata. Merge rejects duplicate IDs
and mismatched provenance. This is episode restart, not exact simulator resume.

Commands
--------

Run from the **HCR_HardPact** worktree. A concrete pre-liquid checkpoint used for
debugging is::

    export CKPT="$PWD/logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_16000.pt"
    export PYTHON_BIN=/home/oyoungquist/.conda/envs/genesis_hardpact_qp/bin/python

Prepare a portable 20-episode manifest without starting physics::

    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" \
      --manifest diagnostics/rss_sph/scenarios.json --output diagnostics/rss_sph/full \
      --num-envs 5 --num-eps 20 --episode-length-s 10 --manifest-only

Local collection (not launched as part of implementation validation)::

    bash scripts/eval_liquid_sph_lab.sh --approach rss_full --checkpoint "$CKPT" \
      --manifest diagnostics/rss_sph/scenarios.json --output diagnostics/rss_sph/full \
      --device cuda:1 --num-envs 5 --num-eps 20 --episode-length-s 10

Add ``--resume`` for interrupted collection. Use ``--dry-run`` for validation
without files/physics. ``--load_run RUN --ckpt 16000`` aliases checkpoint selection.
For multiple methods, supply a JSON map of approach to checkpoint path with
``--checkpoint-map checkpoints.json --approach all`` and one shared manifest;
the wrapper dispatches methods sequentially into distinct output subdirectories.

Apptainer, preserving scheduler visibility and using logical cuda:0 inside::

    CUDA_VISIBLE_DEVICES=1 \
    IMAGE="$PWD/container_exports/genesis-hardpact-sph-v1.sif" \
    CHECKPOINT_DIR="$(dirname "$CKPT")" RUN_DIR="$PWD/diagnostics/rss_sph_container" \
    bash scripts/eval_liquid_sph_apptainer.sh \
      --checkpoint /checkpoints/model_16000.pt \
      --manifest /output/scenarios.json --output /output/full \
      --num-envs 5 --num-eps 20 --episode-length-s 10

Copy the prepared manifest to RUN_DIR/scenarios.json first. Container outputs
are on the host through RUN_DIR. Use ``--launcher-dry-run`` as the first wrapper
argument to inspect binds without starting Apptainer. In a Slurm allocation,
do not replace scheduler-assigned CUDA_VISIBLE_DEVICES.

Two-machine sharding uses the same manifest/checkpoints and distinct output roots::

    # Machine 1: add --shards 2 --shard-index 0 --output diagnostics/shard0
    # Machine 2: add --shards 2 --shard-index 1 --output diagnostics/shard1
    "$PYTHON_BIN" -m liquid_collection.rss_report --output diagnostics/merged \
      diagnostics/shard0 diagnostics/shard1

Whole cohorts are assigned modulo shard count; no duplicate scenario IDs.
Copy both shard directories back before merging. Offline summaries write
``episodes.csv``, ``episodes.json`` and ``summary.json``; raw binary data remains
available for more detailed analysis.

Executed validation and limits (2026-12-03)
------------------------------------------

Pinned full checkpoint SHA256:
``f8ccde1b164c4bfaf1ec2966d4132dfe592ba7b5ef6f03d025d3e18f053be544``.
All simulation checks used physical GPU 1 (RTX 4090), sequentially; GPU 0's
ongoing user training was not changed. No training/full campaign was run.

* Five-env 0.4 s contact smoke: 400 primary QP solves, all alpha 1; 5 timeouts,
  no failures. Selected-env reset left the other robot/particle positions and
  velocities bitwise unchanged. Native passive-property readback passed.
* 4567 particles/env, measured mass 4.657119 kg and rest volume 6.313421 L.
  Receiving-buffer/particle force-impulse closure max 1.01e-7 N s. Independent
  full-interval momentum/gravity discrepancy max 0.0132 N s remains visible;
  this transient smoke is not a static-load or long-horizon accuracy claim.
* That cold smoke: initialization 25.55 s; collection 30.51 s for 2 env-s;
  QP GPU events 2.30 s, SPH+impulse-capture GPU events 25.25 s. Writer compression
  total 0.028 s, enqueue 0.078 s, backpressure about 0.00003 s. Peak Torch
  allocation 40.1 MB **excludes Genesis/native memory**; total VRAM peak was not
  measured. These timings are not hardware deployment latency or steady-state
  throughput. Capture overhead is not isolated from SPH in the scene timer.
* Full and qp_no_post five-env two-control-step smokes passed. A real Apptainer
  full-policy five-env smoke, including reset isolation, also completed through
  the live-bind launcher. This was executed container training-free inference,
  not just a shell syntax check.
* Final local five-env 0.2 s smoke: 200 accepted primary solves, alpha=1,
  actuator control readback exactly equal to executed torque, maximum impulse
  closure 5.96e-8 N s and zero excluded-body impulse. Initialization 25.49 s,
  collection 15.83 s, policy inference GPU total 12.0 ms, QP total 1.40 s and
  SPH+capture total 12.53 s. Torch peak 38.98 MB (native memory excluded).
  Five terminal timeouts were recorded before reset; repeat ``--resume`` skipped
  the completed cohort with no simulation and no duplicate episodes.
* Reduction-only benchmark, 5 x 16,000 particles, 50 warmups/400 samples:
  collection reduction 0.07452 +/- 0.00236 ms; reusable vectorized reduction
  0.05158 +/- 0.00439 ms (about 31% lower). This excludes native field exports,
  simulation and serialization and is not an end-to-end speedup claim.
* Focused CPU suite: 43 passed at the last recorded checkpoint of development,
  including native BR/MULE inference fixtures, impulse sign/origin/parity,
  empty excluded-body sets, repeated-buffer ownership, partial binary blocks,
  durable terminal recovery, noise clipping and scenario accounting. A broader
  older MULE suite had five failures: four outdated latent/beta assumptions and
  one Isaac-Lab-registration assertion under a Genesis backend. MULE model and
  training code were not changed to make those unrelated assertions pass.

Artifacts: ``diagnostics/rss_sph_smoke_contact/``, ``rss_sph_smoke/qp_no_post/``,
``rss_sph_container_smoke/`` and ``rss_sph_final_smoke/``. Each cohort's own
metadata is authoritative for the exact code snapshot it executed.
The final resume/actuator-readback check is in ``diagnostics/rss_sph_validation/``.

Reproduce focused validation::

    NUMBA_CACHE_DIR=/tmp/rss_numba_cache SIMULATOR=genesis_pact PYTHONPATH=. \
      "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
      tests/test_rss_sph_recording.py tests/test_rss_sph_policies.py \
      tests/test_hardpact_genesis_play.py tests/test_liquid_terrain_sampling.py \
      tests/test_genesis_container.py tests/test_beyond_robustness.py
    "$PYTHON_BIN" scripts/benchmark_rss_sph_impulses.py --device cuda:1 \
      --output diagnostics/rss_sph_impulse_benchmark.json
    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" --device cuda:1 \
      --num-envs 5 --num-eps 5 --volume-bins 1 --episode-length-s 0.2 \
      --manifest diagnostics/new_sph_smoke/scenarios.json \
      --output diagnostics/new_sph_smoke/full --smoke-checks

Remaining validation: trained BR/MULE and other RSS ablation SPH runs, longer
multi-terrain survival, spill/ground-contact cases, multi-machine numerical
reproducibility, optional randomization overrides and total native memory.
Default five-env fidelity was not reduced to make the smoke pass.
