Frozen RSS SPH transport evaluation
==================================

Entry point: ``legged_gym/scripts/play_eval_liquid_sph.py``. This is evaluation
only: no training runner, optimizer or backward graph is constructed. The two
small simulator hooks are inactive outside the explicit liquid mixin. Existing
training, liquid collection and TCN application are not changed.

Defaults and inference contracts
-------------------------------

* Five physical environments; **20 total assigned episodes**, ten seconds each.
  Failures, timeouts, boundary censoring and numerical-invalid outcomes all
  consume an episode. Finished/unassigned rows remain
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
One payload per bin and one episode per terrain family are the defaults.
``--payloads-per-bin`` and ``--episode-repetitions`` are independent of
``--num-envs``. Total episodes = bins x payloads/bin x repetitions x families;
``--num-eps`` is an optional assertion of this total, not a sampling knob.
Payload properties are sampled
inside the original collection preset bounds, conditioned on safe clearance and
the selected volume stratum; no bounds are expanded or fills clamped. Geometry,
mount offsets and liquid material are constant within a scene cohort. At the
defaults this means **four distinct payload samples, five episodes per sample**,
not twenty independently constructed payloads. Cohort processes run sequentially
and amortize one scene build across their assigned environments. If capacity is
smaller than the assignments, sequential batch workers reuse the IDENTICAL
payload and scenario IDs. This deliberately trades extra scene startups for
isolated, reproducible resets; it never resamples payloads to fit capacity.
The worker stops as soon as all assigned episodes terminate. Change capacity
only in a fresh output directory, not halfway through resume.

``--volume-range``, ``--volume-bins``, ``--payload-bounds`` (JSON subset of
original rho/mu/gamma/offset/scale/mount bounds), ``--terrain-families``,
``--terrain-difficulty``, ``--initial-xy-range``, ``--initial-yaw-range``,
``--command-interval-s`` and the command ranges are explicit scenario controls.
Reusing a manifest rejects conflicting explicit values; omitted options use
the saved manifest values. Legacy v1 scenario files must be regenerated.

Common outcomes
---------------

The manifest owns termination terms, thresholds, body names, contact threshold,
consecutive-failure grace and boundary policy, copied from its reference RSS
configuration. ``--termination-config`` may explicitly override these at manifest
creation, identically for every method. Robot AND tank ground contacts are
checked; normal SPH support is not a rigid ground contact. Outcome precedence:
numerical invalid > physical failure > boundary censor > timeout. Original
overlapping trigger flags remain recorded. Invalid episodes remain in counts
and exposure; their tracking RMSE is unavailable, not the finite-prefix RMSE.
Nonfinite actions are recorded and replaced with a safe zero action solely to
reach terminal capture/reset; they are never counted as successful timeouts.

The default ``boundary_policy=censor`` ends an episode at its assigned tile
edge, not at the outer flat border. ``record`` permits continuation but marks
assigned-tile exposure separately and records the actual grid family (-1 for
border/outside). Leaving a tile is not an unreported terrain success.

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
* Unavailable method-specific estimates use NaN and validity masks. The existing
  opt-in solver snapshot hook exposes per-row backend iteration/status values
  for primary and recovery attempts, with padded rows discarded. Availability
  masks remain false for unsupported backends. Aggregate iteration sums/rows
  are also saved. Production acceptance/stage is separate from raw solver
  status. Independent pose estimates and instantaneous SPH forces do not
  exist. Commanded-position FK is computed OFFLINE using the archived, hashed
  robot URDF, named joints/feet and actual clipped/delayed position targets::

      python -m liquid_collection.rss_fk --cohort OUTPUT/cohort-0000-batch-0000

  Target FK uses the pre-substep base pose, with separate simultaneous and
  next-state measured-foot errors (no hidden time shift). This
  implementation does not add particle dumps, full QP-matrix dumps or video.

Ground-force and deployment-only semantics (v2)
-----------------------------------------------

The evaluation-specific simulator never creates a Pinocchio worker pool or
executes legacy CPU dynamics. Its state refresh remains GPU-resident, BARD QP
mechanics are retained, and unused training rewards/critic-label assembly are
bypassed. A Pinocchio model is constructed once by legacy asset initialization
for its existing joint maps, but no online dynamics call consumes it.

Genesis 0.3.11's installed ``func_update_contact_force`` writes total force in N
ON link B, negative on link A. The evaluator reads fixed native device buffers
after each rigid native solve (not ``get_contacts``, which synchronizes for its
maximum count). A Warp reduction selects ground/robot and ground/tank pairs,
projects each force onto its actual contact normal, and accumulates
``force * native_dt``. Divide ONCE by the completed physics interval. Self,
tank-to-robot and SPH contacts cannot enter these ground GRFs. Tangential force
is total minus normal; slopes and stair-face normals are not replaced by z.
Capacity exhaustion and native broad/narrow-phase overflow bits invalidate
the interval/episode rather than silently truncate labels.

The saved ``sim.grf.force_mode`` selects total or legacy normal_only. Existing
IntervalGRFProcessor deadband, clipping, contact gating, control averaging and
prediction_scale_n normalization are unchanged. Labels rotate with the
PRE-control yaw, exactly like HardPACT.step; EMA is separately recorded and
never substituted for the interval target. Raw normal/tangential/total,
processor stages, pre-control quaternion and normalized targets are saved.

Explicit/GRF/wrench predictions are captured even with QP disabled. Raw physical
decoder values are separate from sanitized QP references and optimized forces.
Predictions are held at their original control timestamp; no ground truth feeds
the models. PD/FF decomposition uses actual clipped/delayed targets, pre-substep
q/dq and effective gains. Raw pre-action-clipping requests remain a separate
diagnostic, never disguised as feedforward compensation.

Inactive particles (including NaN inactive positions/velocities) are masked
BEFORE CoM/momentum arithmetic. Active, contained, inactive and lost mass are
separate; lost means total rest mass minus currently contained active mass.
Zero-active-mass aggregates are unavailable, not invented CoMs.

Recording v2 validates schema version/hash, field shapes/dtypes, all physics AND
control chunk hashes, and terminal-interval completeness on resume/merge.
Evaluator/physics source hashes and native Genesis/Torch/Warp identities must
match; Git SHA alone is insufficient. Old recordings are not silently migrated.
Memory includes sampled whole-device NVML usage (other processes included)
and separate Torch peaks. GPU capture and buffer-copy timing and host writer/
backpressure timing are separate from the scene timer. Native impulse/contact
instrumentation remains inside the scene timer: these timings are not a claim
of a full instrumented-versus-uninstrumented throughput experiment.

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

Forty episodes with eight distinct payloads (two per volume bin)::

    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" --device cuda:1 \
      --payloads-per-bin 2 --num-eps 40 --num-envs 5 \
      --manifest diagnostics/rss_sph40/scenarios.json --output diagnostics/rss_sph40/full

Alternatively, forty episodes with four payloads and two repetitions per terrain::

    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" --device cuda:1 \
      --episode-repetitions 2 --num-eps 40 --num-envs 2 \
      --manifest diagnostics/rss_sph40_repeats/scenarios.json --output diagnostics/rss_sph40_repeats/full

The second example executes five two-environment batches per fixed payload;
changing ``--num-envs`` does not change its forty scenarios or four payloads.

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

    # Prepare the manifest once, copy it to both RUN_DIRs. On each machine,
    # use SHARD=0 or SHARD=1 and the scheduler-assigned GPU visibility.
    CUDA_VISIBLE_DEVICES=1 RUN_DIR="$PWD/diagnostics/shard$SHARD" \
    CHECKPOINT_DIR="$(dirname "$CKPT")" \
    bash scripts/eval_liquid_sph_apptainer.sh --checkpoint /checkpoints/model_16000.pt \
      --manifest /output/scenarios.json --output /output/full \
      --num-envs 5 --shards 2 --shard-index "$SHARD"
    "$PYTHON_BIN" -m liquid_collection.rss_report --output diagnostics/merged \
      diagnostics/shard0/full diagnostics/shard1/full

Whole cohorts are assigned modulo shard count; no duplicate scenario IDs.
Copy both shard directories back before merging. Offline summaries write
``episodes.csv``, ``episodes.json`` and ``summary.json``; raw binary data remains
available for more detailed analysis.

Original commit-77f76d3 validation (2026-12-03; NOT v2 validation)
--------------------------------------------------------------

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
      tests/test_rss_sph_recording.py tests/test_rss_sph_policies.py tests/test_rss_sph_cli.py \
      tests/test_hardpact_genesis_play.py tests/test_liquid_terrain_sampling.py \
      tests/test_genesis_container.py tests/test_beyond_robustness.py
    "$PYTHON_BIN" scripts/benchmark_rss_sph_impulses.py --device cuda:1 \
      --output diagnostics/rss_sph_impulse_benchmark.json
    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" --device cuda:1 \
      --num-envs 5 --num-eps 5 --volume-bins 1 --episode-length-s 0.2 \
      --manifest diagnostics/new_sph_smoke/scenarios.json \
      --output diagnostics/new_sph_smoke/full --smoke-checks

Refinement validation (2026-12-03)
--------------------------------

Executed in the HCR_HardPact worktree following 77f76d3, with the full
model_16000.pt above. Per-cohort source hashes record the uncommitted changes;
Git HEAD alone does not identify these runs. Genesis 0.3.11, Warp 1.14.0,
physical GPU 1 (RTX 4090); no training or full campaign. Artifacts are under
``diagnostics/rss_sph_refine/``; ``commands.txt`` records the actual commands.

* **53 CPU tests passed**, including cohort accounting independent of capacity,
  20/40-episode manifests, override rejection, common outcomes, inactive NaN
  particles, ground/normal/friction selection, native interval aggregation,
  slope/stair-face normals, overflow invalidation, reset isolation, solver-row
  ownership, no-QP decoder diagnostics and existing BR inference tests.
  Shell syntax and ``git diff --check`` also passed.
* ``duration_v2``: one complete **10-second rough-terrain standing episode**,
  fixed zero commands, difficulty 0.5, 2.274 kg liquid. One timeout, no physical
  failure, boundary departure or invalid interval. 2,000 accepted primary QPs;
  every physics interval retained full correction strength. After the initial
  two seconds, mean foot vertical support was **197.653 N**, versus realized
  robot + tank + liquid weight **197.638 N** (about 0.008%). This is a static
  support sanity check, not a walking-performance claim.
* ``failure``: five environments, deliberately raised height threshold and
  20 ms grace. All five physical failures terminated at 40 ms; no false timeouts
  or invalid outcomes. Forty real primary rows (padding excluded), terminal
  snapshots retained. Partial reset left untouched robots/particles bitwise
  unchanged. Offline pinned-URDF target FK successfully wrote derived chunks.
* ``container_v2/full``: actual Apptainer run, five environments x 0.4 seconds,
  400 primary solves, five timeouts, no failures/invalidity/boundary censoring.
  Partial-reset/readback checks passed. A second identical invocation with
  ``--resume`` verified both streams and **skipped the completed cohort**.
  This used physical visibility 1 and logical cuda:0, with live repository binds.
* For the clean local and container checks, reconstructed PD + equivalent FF
  matched executed torque exactly, actuator control readback matched exactly,
  control-interval GRF averaging error was 0 N, and normalized-label maximum
  error was below 8e-8. Local rough terrain produced 7,875 nonvertical-normal
  foot samples and nonzero tangential forces. Native contact-invalid count was
  zero. Solver snapshots exposed iterations 4--7 and status 0. No recovery was
  triggered physically; recovery row mapping has CPU coverage only.
* The evaluation overrides raise if legacy Pinocchio worker creation/dynamics
  is attempted; none was called during these runs. Initial model construction
  for joint maps remains. Native particle/receiver impulse audit is retained.

Measured timings (cold initialization; NOT deployment latency)::

                               local 1 env x 10 s    container 5 env x 0.4 s
    initialization wall s              26.00                   88.82
    collection wall s                 390.29                   37.57
    scene/SPH+native capture GPU s     282.50                   24.95
    QP GPU s                           45.67                    6.38
    actor inference GPU s               0.255                   0.040
    detached telemetry GPU s           16.73                    0.686
    recording buffer copy GPU s         2.87                    0.111
    D2H copy GPU ms                    65.66                    3.37
    writer/compression wall s            0.719                   0.043
    sampled whole-device peak GiB        1.877                   1.975
    Torch peak MB                      34.88                   41.31

NVML samples every 0.5 seconds and includes driver/other-process usage; this is
not allocation-exact native memory. GPU timers can overlap host work and must
not be summed as a wall-time decomposition. Native contact/impulse capture is
inside the scene timer; no instrumented/uninstrumented A/B slowdown is claimed.
The preliminary ``duration`` attempt completed physics but failed reporting
after a schema edit during development; ``duration_v2`` is the clean replacement.
Later metadata/source-contract tightening is covered by the final container run;
the local artifacts retain their own exact source hashes and are not silently
reclassified as current-source recordings.

Remaining validation: trained BR/MULE/no-QP SPH runs (no actual matching local
checkpoints found), moving multi-terrain episodes, real stair-face impacts,
spill/ground-contact cases, native overflow induction, multi-machine numerical
reproducibility and optional randomization overrides. CPU fixtures are not
substitutes for these physical checks. Default five-env fidelity was not reduced.
