Standalone liquid-TCN experiment preparation and smoke checks
============================================================

These scripts do not call a training runner, modify the Isaac Lab fine-tuning
implementation, or replace its original single-checkpoint bundle. Selected
ablation models are extracted into a separate diagnostic directory, verified
against the archive manifest, and exported without optimizer/RNG pickle state.
Exported weights and normalization must match their selected source exactly.

Planned campaign: ten independent 20-second-limit SPH episodes evaluated by
all twelve models; then ten matched scenarios per model (120 Isaac Lab
episodes and 120 prescribed-container SPH replays). Retain early failures.
Model-training seeds and scenario seeds are separate.

Experiment 1 is independent of replay validation
------------------------------------------------

Bounded-mass, long-terrain recollection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``collect_long.py`` creates a separate ten-episode campaign with liquid mass
2–8 kg, verified using the installed PBS particle sampler and actual runtime
SPH mass readback. It rejection-samples liquid properties/geometry rather than
changing density or mass after initialization. The dry tank is not part of
the 2–8 kg liquid-mass limit. Sampling is not uniform in mass.

The terrain is an 8x8 array of the existing 8 m random terrain tiles (64 m
square), with central starting cells. Base/head/thigh contact termination,
boundary resets, and automatic boundary teleporting are disabled only for
this opt-in collection. Tilt/height rules remain active: 20 seconds is still
a time limit, not guaranteed survival. Boundary crossings and physical versus
timeout termination are recorded. No episode fragments are joined together.

SPH uses 16 subdivisions of the unchanged 2 ms physics step (0.125 ms native)
and checks the installed viscosity stability criterion for every selected
liquid. This is finer than the original collection, not a convergence proof.
Policy and saved-label frequencies remain 100 and 200 Hz. Old recordings are
never overwritten; the different numerical/termination protocol is explicit.

Launch sequentially on physical GPU 1::

  CUDA_VISIBLE_DEVICES=1 NUMBA_CACHE_DIR=/tmp/liquid-numba \
    ~/.conda/envs/genesis_lr/bin/python scripts/liquid_tcn_experiments/collect_long.py \
    --output diagnostics/tcn_exp1_long_mass2to8_20261202 --mass-bounds-kg 2 8

Use ``--prepare-only`` for particle-mass preflight, or ``--resume`` to skip
verified completed recordings. Assessment uses ``experiment1.py`` with
``--output diagnostics/tcn_exp1_long_mass2to8_20261202 --assessment-only``;
the original ``--experiment`` still identifies the same twelve frozen models.

``experiment1.py`` runs/resumes the established ten-round Go2/SPH collector
and then sequentially assesses all twelve selected models using the existing
TCN full-episode evaluator. It never checks Experiment 2 readiness. Each round
has a distinct collector-derived random seed, a newly sampled liquid, and a
20-second episode limit; early failures remain in the dataset. Actual seeds
are saved in ``collection/campaign.json`` and ``assessment_identity.json``;
they are not the model-training seeds or the preparation manifest's proposed
scenario-seed placeholders.

Use ``--assessment-only`` if collection was launched separately. Incomplete
collection blocks assessment, but no replay/convergence result does. Example::

  CUDA_VISIBLE_DEVICES=1 ~/.conda/envs/genesis_lr/bin/python \
    scripts/liquid_tcn_experiments/experiment1.py \
    --experiment diagnostics/tcn_ablation_10episodes_20261201 \
    --tcn-repo /home/oyoungquist/Research/TCN_Liquid_Surrogate \
    --tcn-python /home/oyoungquist/.conda/envs/liquid-tcn/bin/python --resume

The assessment uses the selected checkpoints' original normalization without
refitting, real-history warmup, and unique chronological interval errors.
Full and cached streaming predictions, original short/long conservation
metrics, SPH closure floors, coverage and per-episode errors are retained.
Immutable source/model/collection hashes guard assessment reuse. The separate
fine-tuning bundle is untouched. Collector timestep warnings and invalid
particle/target masks remain relevant numerical limitations, not evidence
that a replay failure invalidates this independent collection.

Smoke stages
------------

* ``prepare.py`` verifies all twelve selections and freezes the ten scenario
  seeds. It refuses different artifacts at existing destinations.
* ``smoke_models.py`` checks strict loading, finite warm-context inference and
  exact cache-reset reproducibility, with no optimizer construction.
* ``export_inference.py`` strips unused training state into separate exports.
  This avoids NumPy-2 RNG pickle dependencies in the NumPy-1 Isaac Lab runtime.
* ``smoke_isaac.py`` uses the original Go2 DACT checkpoint and the current PACT
  Isaac Lab adapter via read-only imports. It captures pre-step base-origin
  pose/twist, TCN inputs/predictions and applied world wrench. The test uses
  one environment, flat mesh terrain by default or the exact archived heightfield
  with ``--scenario``, fixed midpoint joint properties and no sensor noise.
  It stops at the first terminal and never joins episodes.
  Real-history warmup applies zero TCN force until a complete context exists.
* ``smoke_sph_replay.py`` prescribes the recorded motion to six attached fluid
  contact planes. It uses the patched Genesis collection backend, verifies
  realized particle mass, and records coupler reaction impulses. This is not
  a robot/SPH feedback simulation. Cubic Hermite position and rotation-spline
  interpolation are offline replay operations, not causal model inputs.
* ``report_smoke.py`` retains the older prototype report and can read new
  endpoint labels without shifting them twice. ``validate_replay.py`` checks
  current coarse/refined replays, static support, matched initial conditions,
  fixed network state, carrier pose/twist readback, and momentum closure.
  ``assess_replay.py`` compares all five heads and original short/long discrete
  consistency, with independent SPH closure floors. It distinguishes retrospective
  predictions from held loads applied to the next interval.

Sequential campaign
-------------------

``run_sequential.py`` completes/resumes the ten bounded-mass Exp1 recordings,
then all twelve full-episode assessments, before starting Exp2. It does not
block Exp1 on replay readiness. Before Exp2 it requires a passed, source-hash-
matched ``validate_replay.py`` report. Workers run sequentially on physical
GPU 1; no CPU-only fallback or hidden GPU 0 worker is allowed. Each attempt has
a separate log and immutable completion hashes. Interrupted attempts remain
on disk; resume creates a new attempt instead of treating partial data as valid.

Example (from the collection checkout)::

  CUDA_VISIBLE_DEVICES=1 ~/.conda/envs/genesis_lr/bin/python \
    scripts/liquid_tcn_experiments/run_sequential.py \
    --experiment diagnostics/tcn_ablation_10episodes_20261201 \
    --exp1 diagnostics/tcn_exp1_long_mass2to8_20261202 \
    --output diagnostics/tcn_closed_loop_replay_20261202 \
    --validation diagnostics/tcn_replay_validation_20261202/validation.json \
    --backend-repo /home/oyoungquist/Research/Genesis_Development/HCR_HardPact \
    --tcn-repo /home/oyoungquist/Research/TCN_Liquid_Surrogate \
    --genesis-python /home/oyoungquist/.conda/envs/genesis_lr/bin/python \
    --isaac-python /home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python \
    --tcn-python /home/oyoungquist/.conda/envs/liquid-tcn/bin/python

Use the same command to resume. Do not edit source files or selected models
under an active campaign: identity mismatch is deliberately an error.
``status.json``, ``episodes.csv``, ``summaries.json`` and per-worker logs expose
completed work. Only verified complete Exp1 episodes define Exp2 scenarios.
All 12 models use each scenario's seed, archived terrain, initial robot state,
24 intact physical properties and independently seeded command tape. The
driver verifies initial-state/command/terrain hashes before assessing a pair.
Heading-derived yaw commands and subsequent trajectories can differ under
feedback; this is not a claim of identical closed-loop states.

For the reduced campaign, add ``--episodes-per-model 3`` and use a new output
directory. This selects predeclared scenarios 0, 1 and 2 for every model:
4 variants x 3 training seeds x 3 scenarios = 36 robot/replay pairs. Experiment 1
still collects and scores all ten shared episodes. No selection uses survival
or prediction errors. ``--wait-for-existing-collection`` allows a replacement
controller to wait on an existing Exp1 collector without killing its episode.

Physical and statistical scope
------------------------------

The dry tank's six boxes are combined with the Isaac Lab torso using the
parallel-axis theorem; its mass, CoM and complete inertia tensor are read back.
Liquid mass is NOT added to the robot: only the TCN reaction is applied. PhysX's
tensor API reports inertia at CoM in body-prim axes, not principal axes;
``set_inertias`` determines the principal orientation. Additional dry-tank
terrain-collision shapes are omitted and this limitation is recorded.

The robot has 5 ms rigid steps, 100 Hz DACT control, 200 Hz TCN updates and
20 ms causal acceleration updates. Noise and artificial disturbances are off,
joint passive settings fixed at their saved training midpoints. This is an
explicit Exp2 protocol, not a change to production finetuning. The TCN uses
real history: no applied liquid load until its receptive field is full; no
invented history, application fade or force clipping. An early failure before
warmup remains an episode with zero eligible prediction samples, not zero error.

SPH replay uses the recorded base-origin poses, Hermite position interpolation
with measured linear velocities, and an SO(3) orientation spline. The spline's
angular velocity is reported against measured angular velocity; they are not
assumed identical. Carrier pose/twist readback is checked. Native coupling
impulses are summed in world axes/about the world origin, then shifted and
rotated ONCE to the label endpoint base origin. Momentum closure is computed
independently from particle momentum changes. Reported closure moments are
shifted to the base origin to avoid confusing long-terrain lever arms with
local error. Invalid/escaped particles invalidate subsequent assessment data.

This is TCN-driven robot motion followed by a prescribed-motion SPH replay,
NOT an independent SPH liquid simultaneously feeding back into that robot.
The TCN predicts the preceding interval average at time t; its actual applied
load is a zero-order hold over the next interval. Those two errors are reported
separately. All five heads retain their original physical units; consistency
uses original normalizers and non-overlapping 200 ms windows. Episodes, model
training seeds and scenario seeds remain separate in the tables; timesteps
are not independent experimental repeats.

The legacy prototype compared coarse/refined replays after shifting impulses
to a common endpoint base origin and frame. It distinguishes retrospective
interval prediction from the force driving the subsequent robot interval.

Smoke outputs remain separate from campaign data. Finite outputs alone do not
approve replay: the validation report records static-support bias, independent
closure and timestep sensitivity. Its bounded tolerances are engineering checks,
not a convergence proof for all sampled liquids. Physics timestep warnings and
per-episode invalidity/closure evidence remain visible in results.

Use a separate process for each simulator, physical GPU 1 via
``CUDA_VISIBLE_DEVICES=1``, and local ``cuda:0``. Example paths and the actual
executed commands are retained in diagnostic JSON reports. The original
fine-tuning model selection is never used as an output destination.
