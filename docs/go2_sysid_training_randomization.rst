SysID-centered Go2 HardPACT joint randomization
==============================================

Scope and evidence
------------------

The registered Go2 HardPACT IsaacLab experiments use ``sysid_family_v1``.
Its nominal is the evaluated generation-85 ``top_01`` from
``sysid/data/fitting/unitre_go2_edu_02/deployment_only_longer/fit/fit.json``.
The configuration retains the full-precision parameter vector; fit-source
and descriptive metadata are kept out of the runtime profile. The rounded values in the request are not rounded again
when applying them to PhysX.

The independent uniform +/-20% distributions are **engineering robustness
margins**, not statistically validated confidence intervals or a correlated
experimental uncertainty ensemble. Identification evidence applies only to
the tested fixed-base in-air conditions. It does not establish ground-contact
or hardware-policy fidelity. The completed offline physics comparison is
reported in ``docs/go2_sysid_offline_physics.rst``. Training keeps 5 ms physics,
TGS solver iterations 4/0 (including scene caps), and 20 ms control (50 Hz).
No additional SysID delay is added: the identified ~35 us is below this
physics resolution. Existing control-delay randomization remains intact.

Configuration and resolved ranges
---------------------------------

``GO2HardPACTCfg.domain_rand.sysid_joint_dynamics_profile`` in
``legged_gym/envs/go2/go2_hard_pact/go2_hard_pact_config.py`` defines the Go2-only
nominals, family order, full-match joint-name patterns, units,
initial/final relative width, stiffness range and reference. ``sysid_profile.py``
is only a compatibility import; it no longer owns configuration. Shared sampling and mapping
code has no joint-count, leg-count or anatomy assumptions. For each physical
parameter, family bounds are computed as ``nominal * (1 +/- relative_width)``.
At the default width of 0.20:

.. list-table:: Bounds, ordered hip / thigh / calf
   :header-rows: 1

   * - Parameter (units)
     - Hip
     - Thigh
     - Calf
   * - Armature (kg m²)
     - [9.555737885e-8, 1.433360683e-7]
     - [0.005507219671, 0.008260829507]
     - [0.01931126766, 0.02896690148]
   * - Viscous friction (N m s/rad)
     - [0.08358899274, 0.1253834891]
     - [0.1948082422, 0.2922123634]
     - [0.1914976760, 0.2872465140]
   * - Coulomb friction (N m)
     - [0.2035300220, 0.3052950330]
     - [0.1308640322, 0.1962960484]
     - [0.4587067755, 0.6880601633]

Sampling is vectorized and independent across environment, parameter and
family. A family's value is shared across its four legs. Each environment
retains samples for 25 completed episodes; partial resets update only the
selected environments. Existing changed-range cadence behavior is retained.
The existing ``joint_dynamics`` curriculum expands all nine physical ranges
around their unchanged nominals. Its width is
``relative_width_start + progress * (relative_width - relative_width_start)``:
default endpoints are 0.0 and 0.20, so progress 0.5 gives +/-10%.
The existing gates, warmup, step interval and ``joint_dynamics_progress_delta``
control advancement. Checkpoint restore republishes the attained width to the
sampler. Changed family bounds invalidate held samples on the next reset using
the existing cadence machinery; unchanged ranges retain the 25-episode hold.
Other curriculum phases and randomizations are unchanged.

Set ``use_joint_dynamics_curriculum=True`` in the same config to enable this
expansion. With it disabled, ``disabled_curriculum_use_final_bounds=True`` uses
the final +/-20%; ``False`` holds the initial width (nominal-only by default).
These endpoints apply before the first sample, including during simulator
construction. The existing defaults remain disabled plus final-bounds enabled.
The separate passive stiffness stays in [0, 0.005] throughout. Per-family curriculum reports are authoritative;
legacy scalar summary keys report only the outer envelope across families.

The registry explicitly selects this profile for
``go2_hard_pact_isaaclab``, its named IsaacLab ablations, and
``go2_hard_pact_rss_*_isaaclab``. It does not change Genesis, ordinary PACT,
HardPACTPos pretraining, BR or MULE profiles. The generic factory defaults to
legacy for unrelated callers. To construct a configuration explicitly::

    from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs

    EnvCfg, TrainCfg = make_hard_pact_backend_configs("isaaclab", joint_profile="sysid")
    cfg = EnvCfg()
    cfg.domain_rand.joint_dynamics_profile["relative_width_start"] = 0.0
    cfg.domain_rand.joint_dynamics_profile["relative_width"] = 0.20
    cfg.domain_rand.use_joint_dynamics_curriculum = True
    cfg.domain_rand.disabled_curriculum_use_final_bounds = True
    cfg.domain_rand.joint_dynamics_profile["stiffness_range"] = [0.0, 0.005]

For legacy behavior and legacy critic dimensions, construct with
``joint_profile="legacy"`` (also accepted by
``make_rss_hard_pact_configs(variant, joint_profile="legacy")``). Select the factory profile before constructing the
environment/runner; do not merely remove the profile dictionary after allocating
critic buffers. Setting a physical ``randomize_joint_*`` flag false holds that
parameter at the identified nominal in the new profile. To reproduce the exact
SysID native parameter mapping::

    cfg.domain_rand.joint_dynamics_profile["relative_width"] = 0.0
    cfg.domain_rand.randomize_joint_stiffness = False

PD gain, motor-strength, control-delay, contact-friction, payload and disturbance
settings remain separately configured. Zero-width joint randomization does not
disable these other sources of variation.

Native application and passive elasticity
-----------------------------------------

Both replay and training call ``sysid.adapters.isaaclab.apply_parameters``.
The writer supports arbitrary joint ordering and selected environment IDs.
Armature uses native joint armature; equal static/dynamic Coulomb friction and
viscous friction use the Isaac Sim >=5 native friction properties in SI units.
Unsupported older APIs fail explicitly. Native drive damping is always zero.
Explicit actuator-internal stiffness and damping must also be zero. The
existing explicit PD+feedforward command, gain/strength scaling and DC motor
saturation are unchanged; no Python friction/damping torque is added.

The optional native spring is separate, uniform [0, 0.005] N m/rad, one scalar
per environment shared across joints, retaining the existing stiffness sampling
structure and cadence. Its reference is explicitly **zero radians**, configurable
through ``stiffness_reference_rad``. It is neither the default standing pose nor
the moving action target. Its torque is ``k * (q_reference - q)``. The explicit
actuator writes only motor effort; the adapter installs the native PhysX
position target directly. Therefore the spring acts in parallel with saturated
motor effort. Native stiffness and target readback, plus an isolated airborne
spring-response probe, verify this mapping. An implicit actuator is rejected
because it would overwrite the reference and duplicate control.

Replay clears both drive gains by default. Training initializes native stiffness
to zero, installs the separate spring when enabled, then uses
``clear_stiffness=False`` on physical-parameter writes. Viscosity resampling
therefore cannot erase the spring. Nominal link inertias remain unchanged.

Critic, logging and checkpoints
-------------------------------

The critic replaces three scalar inputs with nine values in this order::

    armature: hip thigh calf
    friction: hip thigh calf
    damping:  hip thigh calf

Each input is ``realized / identified_nominal - 1`` (nominal=0, default range
[-0.2, 0.2]). Dividing by nominal rather than range width is well defined at
zero width, including the very small hip armature. Actor observations/history,
policy architecture, QP dynamics/objective/constraints and motor control are
unchanged. The critic frame grows by six values, and its five-frame stack by
30 (327 per frame, 1635 stacked; actor remains 57). Raw SI simulator/transition tensors retain shape [environments, families];
the rollout storage already allocates these fields from their runtime shapes.
For optional BARD realized-physics losses, a narrow input adapter expands the
family tensors into canonical joint order and supplies the actual passive spring
reference. This does not change deployment/QP dynamics inputs or equations;
legacy contexts retain their previous spring-reference behavior.

``hard_pact_run_metadata.json`` includes the profile, resolved family bounds,
units and transition family ordering. Critic encoding is documented above. Standard resolved
configuration exports and the training environment checkpoint contract retain
the profile too. Curriculum checkpoints explicitly compare it. Checkpoint
preflight rejects legacy scalar critics and differing profile normalization
before loading any learning tensors, including weights-only loads. No implicit
critic/optimizer migration is attempted. Use the legacy factory selection to
continue a legacy run; use a new run for the new profile. Matching new-profile
checkpoints retain the existing continuation semantics (fresh simulator episodes,
not bit-exact PhysX state restoration).

Reproducible checks (no training)
--------------------------------

With the existing IsaacLab Python environment and this repository on PYTHONPATH::

    SIMULATOR=isaaclab python -m pytest -q \
      tests/test_sysid_training_profile.py \
      tests/test_go2_hard_pact_domain_rand_curriculum.py \
      tests/test_isaaclab_pact_torque_limits.py \
      tests/test_hard_pact_clean_critic.py \
      tests/test_hard_pact_reset_randomization_cadence.py \
      tests/test_training_state_transfer.py

    SIMULATOR=isaaclab python scripts/check_sysid_training_profile.py \
      --task go2_hard_pact_isaaclab --gpu cuda:0 --num_envs 4 --headless

For the installed Apptainer image::

    export ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif
    bash scripts/check_sysid_training_container.sh \
      --task go2_hard_pact_isaaclab --gpu cuda:0 --num_envs 4 --headless

The smoke builds the actual registered environment with a small terrain and
four bodies, checks native readback/partial updates/zero-width equivalence,
steps three zero-action control intervals, validates observation assembly and
probes the native spring with identical airborne initial states. It constructs
no policy, QP, optimizer or training runner. The final spring probe temporarily
removes native friction/damping to avoid Coulomb sticking masking its effect.
Test-local settings do not modify production configuration defaults.

Implementation files
--------------------

* ``legged_gym/envs/go2/go2_hard_pact/go2_hard_pact_config.py``: Go2 nominal,
  family definitions and initial/final robustness settings.
  ``sysid_profile.py`` retains a compatibility import.
* ``legged_gym/simulator/joint_dynamics_profile.py``: validated generic family
  mapping, bounds, sampling and nominal-relative critic normalization.
* ``sysid/adapters/isaaclab.py`` and
  ``legged_gym/simulator/isaaclab_simulator_pact.py``: shared native writer,
  partial updates, family buffers, cadence integration and passive spring.
* ``legged_gym/envs/__init__.py`` and
  ``legged_gym/envs/go2/go2_hard_pact/ablation_configs.py``: explicit task
  selection, critic dimensions and legacy profile selection.
* ``legged_gym/envs/go2/go2_hard_pact/domain_rand_curriculum.py``: exact
  family ranges, reporting and checkpoint profile compatibility.
* ``legged_gym/envs/go2/go2_pact/go2_pact.py``: optional family critic block;
  legacy simulator inputs retain their original behavior.
* ``rsl_rl/runners/pact_runner.py`` and
  ``rsl_rl/utils/training_checkpoint.py``: metadata export, realized-physics
  input mapping and strict checkpoint normalization compatibility.
* ``rsl_rl/algorithms/ppo_hard_pact.py``,
  ``legged_gym/dynamics/bard_go2_dynamics.py`` and
  ``legged_gym/dynamics/pinocchio_go2_dynamics.py``: compact-family to per-joint
  conversion only for optional realized-physics losses, with the explicit
  spring reference. Deployment/QP contexts retain their original inputs.
* ``scripts/check_sysid_training_profile.py`` and
  ``scripts/check_sysid_training_container.sh``: bounded native checks.
* ``tests/test_sysid_training_profile.py`` and
  ``tests/test_hard_pact_reset_randomization_cadence.py``: focused regressions;
  the latter corrects a stale assertion of 100 episodes to the existing
  HardPACT setting of 25 (Pos remains 100).
* This document and ``docs/go2_sysid_phase1.rst``: integration documentation.

Pre-existing local changes, including the user's estimator/decoder layer
configuration and the completed offline physics experiment, are preserved.

Executed checks (2026-12-14)
----------------------------

**235 tests passed, 1 skipped** across the focused profile, curriculum,
critic, motor saturation, cadence, checkpoint, RSS/legacy-isolation and SysID
replay suites. The skipped test is the unrelated cuPIQP CUDA check in the CPU
pytest invocation. The new profile-specific tests all passed. Compilation and
``git diff --check`` passed. Existing package deprecation and explicit legacy
checkpoint warnings remain visible.

The four-environment headless IsaacLab 0.54.2 / Isaac Sim 5.1 smoke on CUDA:0
passed. Native readback used zero absolute tolerance for the tiny hip armature;
all physical fields matched, static/dynamic Coulomb were equal, and drive and
actuator-internal damping were zero. It confirmed unchanged 5 ms physics,
4/0 articulation requests and scene caps, TGS, 20 ms control, actor width 57,
critic frame width 327 and stacked width 1635. Selected-environment updates
left all other native properties unchanged. Zero-width/no-spring application
was exactly equal to the SysID writer. Resampling viscosity retained stiffness;
PhysX spring targets stayed at zero after explicit-effort stepping. The isolated
k=0 versus k=0.005 probe produced a maximum velocity difference of
0.0016455 rad/s after one 5 ms step, confirming physical spring application.

Machine-readable results, full logs, resolved ranges and implementation SHA256s
are saved under ``sysid/data/training_profile_check_20261214/`` (ignored data):
``results.json``, ``unit-tests.log`` and ``smoke.log``. These are simulator
implementation checks, not hardware validation. No RL training, hardware
motion or real-data CMA-ES fit was run.

Curriculum follow-up (2026-12-14): the profile now resides directly in
``go2_hard_pact_config.py`` and expands through the existing joint-dynamics
phase. **56 focused tests passed**, including actual curriculum advancement,
both disabled endpoints, checkpoint-restored width, every-reset and 25-episode
cadences. The four-body native smoke also passed midpoint (+/-10%) and final
(+/-20%) sampling with unchanged native mappings and observation dimensions.
Follow-up logs/results are in
``sysid/data/training_profile_curriculum_check_20261214/``. No training or
hardware motion was executed. The original disabled/final-enabled configuration
flags were preserved; set ``use_joint_dynamics_curriculum=True`` to enable the
ramp.
