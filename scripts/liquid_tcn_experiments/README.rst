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
  one environment, flat mesh terrain, fixed midpoint joint properties and no
  sensor noise. It stops at the first terminal and never joins episodes.
  Real-history warmup applies zero TCN force until a complete context exists.
* ``smoke_sph_replay.py`` prescribes the recorded motion to six attached fluid
  contact planes. It uses the patched Genesis collection backend, verifies
  realized particle mass, and records coupler reaction impulses. This is not
  a robot/SPH feedback simulation. Cubic Hermite position and rotation-spline
  interpolation are offline replay operations, not causal model inputs.
* ``report_smoke.py`` compares coarse/refined replays after shifting impulses
  to a common endpoint base origin and frame. It distinguishes retrospective
  interval prediction from the force driving the subsequent robot interval.

Current replay smoke outputs are not paper-ready campaign data. Before launching
Experiment 2, match dry-container inertia in Isaac Lab, validate interpolation and
conservation, choose a verified SPH timestep, and complete full-episode/all-head
assessment and resumable orchestration. Finite outputs alone are not a physics
accuracy test. Physics timestep warnings must not be silently ignored.

Use a separate process for each simulator, physical GPU 1 via
``CUDA_VISIBLE_DEVICES=1``, and local ``cuda:0``. Example paths and the actual
executed commands are retained in diagnostic JSON reports. The original
fine-tuning model selection is never used as an output destination.
