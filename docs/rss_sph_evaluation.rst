Frozen RSS SPH transport evaluation
==================================

Entry point: ``legged_gym/scripts/play_eval_liquid_sph.py``. This is evaluation
only: no training runner, optimizer or backward graph is constructed. The two
small simulator hooks are inactive outside the explicit liquid mixin. Existing
training, liquid collection and TCN application are not changed.

Authoritative experiment YAML (current interface)
-------------------------------------------------

``liquid_collection/rss_experiment.yaml`` fully specifies experimental numbers.
All approach wrappers load it via the same entrypoint. Use
``--experiment-config path.yaml`` for an edited copy. It contains the exact
seed-1 accepted scales, fill insets and mounting offsets for all eight payloads;
launching never resamples those geometries. Material units are rho kg/m^3,
mu Pa*s, gamma N/m. Water is (1000, .005, .010); high-viscosity is
(766.2783459103483, .025, .008626903632435096). This is not viscosity isolation.

Explicit experimental CLI options override YAML defaults and are recorded in
the effective configuration. Legacy JSON override and binned-campaign options
have been removed. Operational controls remain CLI: checkpoint/run,
approach, campaign seed, GPU, concurrency, episode duration/repetitions/count,
shards, recording mode and resume. Defaults remain 5 envs, 10 seconds, 5
repetitions per terrain (200 episodes). ``--noise/--no-noise`` and
``--randomize [base_mass com_displacement friction pd_gain motor_strength
ctrl_delay joint_friction joint_damping joint_stiffness joint_armature pushes
persistent_wrench]`` control optional switches; an empty list disables extras.
The default YAML enables passive-joint and contact-friction application with
equal endpoints: frictionloss 0.1, damping 0.4, stiffness 0.01,
armature 0.0075 and friction ratio 1. Gain/motor and delay randomizations are
disabled: nominal multipliers are already 1 and delay is already 0.
These reproduce the agreed fixed evaluation values without stochastic variation.
Mass/CoM randomization, pushes and synthetic wrenches remain disabled.
Select enabled properties with YAML ``randomization.enabled`` or CLI ``--randomize``.
Enabled properties sample their configured ranges at initialization/reset;
equal endpoints specify fixed values. Disabled properties retain nominal
simulator/controller values; their configured ranges are not applied.

The reference checkpoint is Nov29/model_16000.pt. Final passive ranges are
friction [0,.2], damping [0,.8], stiffness [0,.02], armature [0,.015]. Units
follow native generalized joint properties (Nm, Nm*s/rad, Nm/rad, kg*m^2).
Kp/Kd/motor multipliers default 1; delay 0; contact friction ratio 1. Sensor
noise is enabled at level 1; component amplitudes and the source robot reset
pose are explicitly saved in YAML. Policy-specific observation normalization
is NOT replaced. Synthetic disturbances remain off. Optional disturbance and
gain/motor ranges are concrete copies of the reference configuration, not
an implicit request to start its curriculum.

Each output is named ``<approach>_<volume>L_<material>_seed<campaign-seed>/``,
for example ``rss_full_4L_water_seed1``. Sanitized-name collisions are rejected.
Episode seeds/IDs remain internal. YAML is archived at output root and per
payload; its effective experiment hash is embedded in the manifest and checked
on reuse/resume/merge. Checkpoint selection paths are excluded from the shared
experiment hash, but checkpoint hashes remain strictly method-specific.
Copy YAML, manifest JSON and its noise NPZ together. Older manifests lacking
this YAML contract require a fresh manifest/output; no silent migration.

Per-approach wrappers: ``scripts/eval_liquid_sph_<approach>.sh`` for all ten
RSS IDs listed below, plus ``br`` and ``mule``. Pass ``--apptainer`` FIRST for
container execution; otherwise local Python is used. Only rss_full has a
verified default checkpoint. Other YAML checkpoint selections are blank and
raise an explicit pre-start error until ``--checkpoint`` or ``--load_run`` /
``--ckpt`` is supplied. No checkpoint is silently borrowed from another method.

Defaults and inference contracts
-------------------------------

Latest YAML/review-fix validation (December 3, 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

68 focused CPU tests passed (RSS scenarios/CLI/recording/policies, Genesis
play/container, terrain sampling and BR regressions). Tests cover the actual
resume dispatcher with an interruption before the first control flush, empty
archive reporting, corruption rejection for retained episodes, three-view
command synchronization after deque rebuild/reassignment, and actual generated
12 cm stair heightfields in both directions. Shell syntax and all wrapper
selections were checked. Actual Apptainer **configuration dry-run** passed,
including YAML loading and physical GPU 1 -> logical cuda:0; this revision did
not run container physics or trained BR/MULE/baseline SPH rollouts.

Local physical GPU 1: pre-liquid Nov29/model_16000.pt, two environments, four
0.4-second episodes, water 4 L, stairs up/down, two rounds, commands changed
every 0.1 s. Four timeouts, no failure/invalid/boundary outcome, no duplicate or
missing IDs; all 320 valid QP rows primary accepted at alpha=1. Recorded actor
command channels matched issued commands exactly. All command/history checks,
fresh-state reset equivalence (atol 2e-5, rtol 1e-6), and initial untouched-row
isolation passed. Completed resume skipped the cohort and retained four IDs.
This is a plumbing smoke, not a stair-traversal performance result.

Startup to collection 27.93 s, scene.build 18.77 s, first control step 1.73 s,
collection 39.54 s. Sampled whole-GPU peak 1.91 GiB (includes driver/other
processes); async writer 0.066 s, D2H 6.01 ms, backpressure 0.046 ms.
No full campaign or training was launched. The first preflight revealed its
raw reset left stale initial history; switching that check to the ordinary
slot reset-and-refresh path fixed it. The failed attempt is retained separately.
Artifacts: ``diagnostics/rss_sph_yaml_20261203/``; successful run ``full_v2``.
The full 200-episode manifest was generated/validated only, not executed.

* Five physical environments; **200 total assigned episodes**, ten seconds each.
  Failures, timeouts, boundary censoring and numerical-invalid outcomes all
  consume an episode. Completed slots receive the next immutable assignment;
  surplus/unassigned rows are masked out. No outcome generates a replacement ID.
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
* Passive joint friction/damping/stiffness/armature are sampled only when enabled,
  with simulator readback. Nominal Kp/Kd/motor multipliers are one;
  delay, added mass/CoM variation, pushes and synthetic wrenches default off.
  Set equal range endpoints in YAML for fixed values and enable that property.
  Contact friction is Genesis's **friction ratio**.
* Unknown keys, unordered/nonfinite ranges and impossible fills are rejected.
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

Use ``liquid_collection/rss_experiment.yaml`` as the only experiment input.
It includes seed 1, five concurrent environments, 10-second episodes, five
repetitions per terrain, and the complete fixed payload/terrain/randomization
settings. Explicit CLI values override YAML defaults. For example::

    bash scripts/eval_liquid_sph_rss_full.sh --output diagnostics/rss_sph_yaml/full

No ``--manifest`` or supplemental configuration file is required. Scenario/noise
records are generated automatically under the output directory for auditing and
resume integrity; they are results, not another experiment configuration.
Every episode has an immutable ID, slot, terrain family,
initial offset/yaw, command tape and randomization/noise seeds. Controller timing,
model input semantics and action scaling remain checkpoint-specific.

The default **fixed** campaign has two material profiles, exact geometric fill
volumes **4, 6, 8, 10 L**, five terrain families at difficulty 0.5, and five
repetitions per terrain: **200 episodes, eight payload configurations, 25
episodes/configuration**. Water uses ten_liters_water_default material values
(rho=1000, mu=0.005, gamma=0.010). The high-viscosity profile uses the supported
upper viscosity bound (mu=0.025), with density and surface tension sampled ONCE
in the original seed-1 campaign and now pinned in YAML. Each material is fixed across volumes. This is
explicitly **not a viscosity-isolation experiment**.

Container scale/mount/inset are materialized from that accepted campaign.
YAML edits are validated against exact volume and supported bounds. Impossible/unsafe
geometry is rejected, never clamped or accommodated by expanded bounds.
Requested/geometric liters are NOT native particle rest liters or mass; all are
recorded separately. Particle discretization can make them appreciably different.

YAML materials/volumes/geometries and CLI ``--episode-repetitions`` control
the fixed design independently of concurrency. ``--num-eps`` asserts its total.
Each payload runs in its own process/scene, with an asynchronous episode queue:
completed slots are reassigned until all 25 IDs are consumed. There is **one
scene build per payload**, not per capacity batch. Changing ``--num-envs`` does
not change geometry, assignments or tapes. Use a fresh output directory when
changing capacity; resume retains the recorded capacity/shard plan.
Terrain geometry is generated using the immutable cohort seed, isolated from
capacity-dependent RNG consumption, and remains fixed through all its rounds.

YAML owns supported bounds, terrain, initial offsets, commands and timing.
The grid is three rows by five family columns: each 8 m tile continues into
two additional same-family tiles, giving a 24 m corridor. Episodes start in
row zero and may cross row boundaries without termination or teleportation.
Leaving the complete corridor still follows the configured boundary policy.
The three rows use the same configured difficulty, not a curriculum.
Column/tile counts and the internal terrain-generator selectors are derived,
not YAML settings. Material properties are specified once per named profile;
each payload entry contains only geometry and references that profile.
Resume rejects incompatible effective settings. Older scenario files require
a new output directory after this grid/configuration change.
Alongside the JSON, ``scenarios.noise.npz`` stores a hashed canonical sensor
tape, indexed by immutable episode ID and local control timestamp. These output
files are regenerated deterministically from YAML/seed on other machines; only
the YAML and checkpoint need to be supplied. Noise uses seeded NumPy PCG64, followed by
each checkpoint's existing channel scaling. Commands are stored in JSON;
yaw-rate commands remain heading/trajectory-dependent. New v3 tapes are not
claimed to be identical to older evaluator RNG streams.

Common outcomes
---------------

The manifest owns termination terms, thresholds, body names, contact threshold,
consecutive-failure grace and boundary policy, copied from its reference RSS
configuration, materialized in YAML and editable there before manifest creation,
identically for every method. Robot AND tank ground contacts are
checked; normal SPH support is not a rigid ground contact. Outcome precedence:
numerical invalid > physical failure > boundary censor > timeout. Original
overlapping ENABLED trigger flags remain recorded. Robot/tank contacts and
low-height/high-height triggers are separate; telemetry and CSV consume the
same threshold/grace-aware decisions, not a second robot-only 10 N classifier.
Invalid episodes remain in counts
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

Terrain uses explicit YAML physical parameters without a difficulty multiplier
or midpoint selector. Current generation gives slope magnitude 0.2,
stairs explicitly overridden to 0.12 m in BOTH directions with 0.40 m treads,
obstacle amplitude 0.12 m and rough amplitude 0.06 m.
Terrain families are slopes, rough, stairs down/up and discrete obstacles;
recorded assignments and origins are authoritative. CLI ``--terrain flat`` is an
explicit diagnostic alternative. Robot-only boundary teleport is disabled;
boundary detection and any configured boundary termination remain observable.

Terrain travel telemetry (control rate)
--------------------------------------

``terrain_row`` / ``terrain_column`` are zero-based generated-grid indices;
``actual_terrain_family`` equals the column, including rows two and three.
All three are -1 outside the generated grid (including the flat border).
``terrain_surface_height_m`` is world-Z at the recorded base XY, interpolated
from the existing heightfield's native Genesis triangle diagonal (00--11).
Coordinates include the negative border origin and horizontal/vertical scales;
this is terrain surface, not torso height or a downward contact query.
``terrain_surface_valid`` masks inactive, numerical-invalid and outside samples.
Raw base XY is available in ``position_world_m``.

``recording.terrain_travel`` configures ``window_s: 0.5``,
``height_deadband_m: 0.01`` and ``displacement_deadband_m: 0.02``.
The window rounds up to complete control intervals. Bounded GPU history records
endpoint ``terrain_window_height_change_m`` and net horizontal
``terrain_window_displacement_m``. ``terrain_travel_class`` codes are
-1 unavailable, 0 stationary, 1 level, 2 ascending, 3 descending.
Displacement at or below its deadband is stationary; moving trajectories use
the height deadband for level/ascent/descent. Every sample in the window must
be valid; ``terrain_travel_valid`` is false during initial/reset history fill
or after invalid samples. Internal tile crossings do not clear history.
This reports net observed travel, not the terrain family's nominal direction;
a reversal within the window can cancel displacement/height change.

Only reassigned slots lose history. No additional simulator queries, physics
steps, GPU-to-CPU synchronizations or QP solves are introduced.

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

Run-level ``experiment.yaml`` contains the effective configuration, including
CLI overrides. ``source_contract.json`` stores the dependency/native-runtime
hash inventory once. Cohorts reference these files by hash; keep the run root
with its cohort directories when copying or merging results. Episode assignments
and tapes remain in the scenario record, not duplicated in cohort metadata.
Full source/effective environment dumps and duplicate source-hash lists are no
longer stored; checkpoint identity, effective timing, realized-property checks,
and resume/merge verification remain. Control records omit repeated controller
parameter tensors and action-delay bookkeeping. Physics records retain actual
position targets and computed PD/feedforward/executed torques for performance
and offline FK analysis; their calculation still uses the effective controller.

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

      python -m liquid_collection.rss_fk --cohort OUTPUT/rss_full_4L_water_seed1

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

Prediction-frame v3 records control and pre-solve xyzw quaternions/timestamps.
``grf_prediction_at_control_world_N`` rotates raw yaw-frame values at the
control timestamp; ``grf_prediction_world_N`` uses the immediately PRE-solve
orientation. Neither uses the post-step quaternion. Actual QP references,
optimized forces and completed-interval forces remain separate. The control
row records the command issued for that interval, not its post-step update.

Inactive particles (including NaN inactive positions/velocities) are masked
BEFORE CoM/momentum arithmetic. Active, contained, inactive and lost mass are
separate; lost means total rest mass minus currently contained active mass.
Zero-active-mass aggregates are unavailable, not invented CoMs.

Recording v3 validates schema version/hash, field shapes/dtypes, all physics AND
control chunk hashes, and terminal-interval completeness on resume/merge.
Evaluator/physics source hashes and native Genesis/Torch/Warp identities must
match; Git SHA alone is insufficient. This includes Go2 URDF/mesh assets, BARD
implementation/model, terrain utilities, presets, application/configuration
helpers and native Genesis Python sources. Old recordings are not silently
migrated. IDs can change WITHIN chunks as slots are reused: use every row's ID.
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

Prepare a portable 200-episode manifest without starting physics::

    bash scripts/eval_liquid_sph_rss_full.sh --checkpoint "$CKPT" \
      --manifest diagnostics/rss_sph/scenarios.json --output diagnostics/rss_sph/full \
      --num-envs 5 --num-eps 200 --episode-length-s 10 --manifest-only

Local collection (not launched as part of implementation validation)::

    bash scripts/eval_liquid_sph_rss_full.sh --checkpoint "$CKPT" \
      --manifest diagnostics/rss_sph/scenarios.json --output diagnostics/rss_sph/full \
      --device cuda:1 --num-envs 5 --num-eps 200 --episode-length-s 10

Add ``--resume`` for interrupted collection. Use ``--dry-run`` for validation
without files/physics. ``--load_run RUN --ckpt 16000`` aliases checkpoint selection.
For multiple methods, supply a JSON map of approach to checkpoint path with
``--approach all`` uses the nonempty checkpoint entries in the YAML;
the wrapper dispatches methods sequentially into distinct output subdirectories.

Forty episodes, keeping all eight pinned payloads but one repetition per terrain::

    bash scripts/eval_liquid_sph_lab.sh --checkpoint "$CKPT" --device cuda:1 \
      --episode-repetitions 1 --num-eps 40 --num-envs 2 \
      --manifest diagnostics/rss_sph40_repeats/scenarios.json --output diagnostics/rss_sph40_repeats/full

The second example reuses two environments inside each fixed-payload scene;
changing ``--num-envs`` does not change its forty scenarios or eight payloads.

Apptainer, preserving scheduler visibility and using logical cuda:0 inside::

    CUDA_VISIBLE_DEVICES=1 \
    IMAGE="$PWD/container_exports/genesis-hardpact-sph-v1.sif" \
    CHECKPOINT_DIR="$(dirname "$CKPT")" RUN_DIR="$PWD/diagnostics/rss_sph_container" \
    bash scripts/eval_liquid_sph_rss_full.sh --apptainer \
      --checkpoint /checkpoints/model_16000.pt \
      --manifest /output/scenarios.json --output /output/full \
      --num-envs 5 --num-eps 200 --episode-length-s 10

Copy JSON AND scenarios.noise.npz to RUN_DIR first. Container outputs
are on the host through RUN_DIR. Use ``--launcher-dry-run`` as the first wrapper
argument AFTER ``--apptainer`` to inspect binds without starting Apptainer. In a Slurm allocation,
do not replace scheduler-assigned CUDA_VISIBLE_DEVICES.

Two-machine sharding uses the same manifest/checkpoints and distinct output roots::

    # Prepare JSON + noise NPZ once, copy both to both RUN_DIRs. On each machine,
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

Fixed-campaign v3 validation (2026-12-03)
---------------------------------------

Artifacts: ``diagnostics/rss_sph_campaign_v3/``. The full 200-episode JSON and
noise sidecar were generated/validated ONLY; the campaign was not launched.
All simulation used physical GPU 1 and the pre-liquid model_16000.pt, SHA256
``f8ccde1b164c4bfaf1ec2966d4132dfe592ba7b5ef6f03d025d3e18f053be544``.
Starting HEAD was a5fe3138; per-cohort dependency hashes identify the actual
working changes, not merely that commit. No training, optimizer or production
configuration was changed.

* 60 focused/BR/Genesis regression tests passed (5 dependency warnings).
  Coverage includes exact volumes/material invariance, capacity-independent
  assignments, asynchronous queue ownership, noise integrity, shared contact
  thresholds/tank-only contact, enabled low/high height reasons, changing IDs
  inside chunks, force-frame timing, and dependency mismatch rejection.
* ``smoke``: three 0.1-second episodes in one two-env scene, two rounds.
  All IDs completed once. Resume skipped the completed scene.
* ``failure``: ten induced low-height failures in one five-env scene, two
  rounds, 40 ms per episode. Exactly ten failures, no timeouts or numerical
  invalidity; terminal snapshots and low-height summaries agreed. Eighty
  valid full-strength primary QP rows. No duplicate/missing IDs.
* ``moving``: three 2-second rough-terrain episodes in one two-env scene.
  Actual planar displacements 0.647 / 0.691 / 0.674 m at command 0.5 m/s.
  Three timeouts, no failure/boundary/invalid outcome; 1,200 valid primary QP
  rows, alpha=1, no recovery/fallback. Per-episode clocks were contiguous and
  physics/control counts matched. Pre-solve quaternion matched captured
  pre-state exactly; offline force rotation error was below 1e-6 N.
* Reset audits compare the just-completed scenario with its saved fresh reset
  state (absolute tolerance 2e-5 m/rad or velocity units, relative 1e-6).
  Untouched physical states and histories are bitwise unchanged. These are
  reset-state checks, not a claim of bitwise future-trajectory equivalence.
  Final container audits additionally include tank positions and contact
  buffers. Local tests retain their original source hashes.
* Actual live-bind Apptainer water smoke used two environments with three
  episodes in one scene, logical cuda:0 under CUDA_VISIBLE_DEVICES=1. All
  three timed out normally; 60 valid primary solves. Final-source resume
  verified both recording streams/dependencies and skipped the completed
  cohort. Native sampler logging into the read-only image emitted a warning;
  evaluator recording under /output remained writable and complete.
* A second sequential container worker executed the high-viscosity shard
  (rho=766.27835, mu=0.025, gamma=0.00862690), three more 0.1-second episodes
  with reset audits. Both shards merged successfully: six unique IDs, six
  timeouts, no invalidity/failure, 120 valid primary solves. This verifies
  the two material paths and shard integrity, not sustained viscous transport.

Moving smoke wall-time profile from WORKER PROCESS entry: imports/CLI 2.22 s,
checkpoint load 0.025 s, gs.init 0.263 s, terrain/scene creation 5.07 s,
liquid/tank assets 0.158 s, scene.build 18.81 s, other assets/rest validation
0.274 s. Time to collection 27.64 s; first control including lazy compilation
1.595 s, remaining collection 188.80 s. These scopes are not all additive:
``assets_build_and_rest_validation_s`` includes build and liquid assets.
The steady collection includes reset audits in this debug invocation.
Native fidelity stayed at 40 x 0.125 ms substeps per 5 ms physics interval.
SPH/native capture GPU time 147.63 s, QP 18.08 s, actor 0.114 s; detached
telemetry 6.54 s, buffer copies 1.10 s, D2H 28.84 ms, host compression/writing
0.322 s. Sampled whole-device peak 1.91 GiB includes native/driver/other usage.
This is not an inference-latency benchmark or an A/B instrumentation slowdown.

Limitations: no matching trained BR/MULE/no-QP checkpoint was found locally
(CPU adapter fixtures passed); no full 200-episode, multi-machine numerical
equivalence, sustained high-viscosity transport, recovery-QP or physical
tank-contact/high-height induction campaign was run. Tank-only and high-height
classification have focused synthetic tests; real induced failures were low
height. Existing v2 recordings cannot be resumed/merged as v3 recordings.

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

The historical binned smoke CLI used for the measurements above is retired.
For new bounded checks, select a small explicit payload set in a YAML copy
and pass ``--experiment-config``; do not run the full default campaign as a smoke.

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

Water mass calibration (2026-12-03)
-----------------------------------

Water offsets now target native particle mass rather than exact geometric box
volume. ``volume_l`` remains the requested water-equivalent target/filename;
the optional row-level ``geometric_fill_volume_l`` explicitly declares the
actual larger box fill and is checked against its dimensions. Rows without
that field retain the exact-geometric-volume requirement. Native rest volume
and mass are still read back independently. High-viscosity calibration is listed
below; its density is unchanged.

The installed Linux PBS-32 sampler and 12 mm SPH particles give::

    target kg   original kg   revised kg    offset m              geometric L
       4          3.106253      3.928781     0.056746636220420615    4.996705326
       6          4.631040      6.136475     0.07291922480225743     7.535679922
       8          6.483456      7.943272     0.062375367444868254    9.871278528
      10          8.011008      9.403086     0.029000000100000003   11.961379669

Original masses were calculated from native sampled particle counts and the
installed solver's rest volume; revised masses were additionally verified by
reading the built native SPH mass buffers on physical GPU 1. No dynamics or
training was run for this calibration. The solver assigns each particle
``0.8 * particle_size**3 * rho`` kg; PBS count changes are discrete and not
strictly monotonic with offset. Density, resolution, container scales, mounts,
and wall/lid clearance were not changed.

The first three targets satisfy the requested 0.2 kg tolerance. The 10 kg target
does not: a safe-offset search from 0.028 to 0.036 m in 1 mm increments found
9.403086 kg as the closest result. This is not a proof of a global maximum.
Do not label this case as an achieved 10 kg load. A larger container or a
different fill parameterization would require a separate approved change.

Calibration is specific to this native sampler/runtime and cache. Continue
using recorded particle readback on other machines. Updated configuration and
source hashes intentionally prevent merging/resuming the older geometric-fill
campaign as though it used these calibrated offsets. Use a fresh output path.

High-viscosity rest-volume calibration (2026-12-03)
--------------------------------------------------

The same installed native PBS sampler and built SPH mass-buffer check were
used for high-viscosity fills. The target is rest volume ``1000 * sum(m/rho)``
in litres, not mass in kg. Density remains 766.2783459103483 kg/m^3, with all
other material properties, container dimensions, mounts, particle resolution,
and clearance rules unchanged::

    target L   original rest L   revised rest L   mass kg    offset m
       4           3.191962          4.057344       3.109055   0.05166143450322706
       6           4.788634          5.902848       4.523225   0.04418803272205667
       8           6.234624          7.957094       6.097349   0.043295300847805085
      10           8.004096          9.895219       7.582492   0.04328007672480032

All four meet the 0.2 L tolerance. Geometric fill volumes are separately
declared as 5.012591630, 7.517802156, 10.036738367, and 12.493603275 L.
This was an initialization/readback check on physical GPU 1, not a dynamics
rollout or stability test. Sampler/runtime/cache portability limitations from
the water calibration apply equally here.

Terminal progress
-----------------

All launchers print ``CAMPAIGN`` messages for payload initialization, verified
episode counts (including resumed episodes), and final report location.
During collection, ``PROGRESS`` lines show a 24-character bar, completed
episodes, control count, actual simulated environment-seconds, elapsed time,
and approximate remaining time for the current payload cohort. Set
``--progress-interval-s 30`` for less frequent output (default: 10 wall seconds).
Interactive terminals overwrite one progress line, ending it when the payload
completes. Long lines are shortened to fit the terminal width without wrapping.
Redirected/non-interactive output uses ordinary flushed lines for readable job logs.
No additional terminal log file is created.

Progress credits completed episodes, including early failures, plus elapsed
fractions of active episodes. ETA extrapolates that rate and excludes scene
startup; early failures and uneven slot completion can change it. It is not a
success rate or a whole-campaign ETA. Episode exposure is counted independently.
