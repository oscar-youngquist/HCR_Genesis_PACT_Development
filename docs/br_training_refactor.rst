BR training contract (rescaled_qp_exps)
======================================

Scope and compatibility
-----------------------

This change is BR-only. HardPACT, Go2PACT, MULE and their ablation source files
are unchanged. ``rsl_rl/br_training/`` contains BR-owned copies of audited
reset/command/terrain/range and reward operations, plus numerical and evidence
utilities. The two BR branches in the shared checkpoint dispatcher now include
the independent critic optimizer and restrict fine-tuning LR overrides to policy
owners. The container smoke launcher changes only its BR budget.

Reward formulas, coefficients, cosine reward curricula, torque-limit penalty,
seven-dimensional physical load objective, action clipping/scaling, entropy/std,
PPO epoch count, physical randomization ranges and payload physics are retained.
Sensor noise remains cached; physical observations and labels remain unscaled.
Finite observation clipping now belongs at the network boundary.

Optimizer and input contracts
-----------------------------

Production defaults: Adam, actor LR 1e-4, policy bounds [1e-5, 3e-4], fixed critic
LR 3.3333333333333335e-5. Named actor/std/privileged-encoder/history-encoder groups
retain moments across phase switches; inactive encoders have no gradients and
receive no optimizer updates. Std and active encoder LR multipliers are 1.
Critic and policy have separate clipping budgets, each inherited max_grad_norm.
Auxiliary learning rate and epochs remain inherited. The history matching
optimizer steps only in teacher mode; PPO owns history adaptation in student mode.
Critic inputs always detach the latent. Load estimates are detached actor inputs.

Analytic KL(old || new) is checked before the importance ratio. desired_kl is
0.01; a minibatch mean above 0.02 stops further policy updates in that rollout.
Critic updates continue. No rollback is claimed. First-minibatch LR adaptation
is skipped before any policy step; numerical-zero KL never raises the LR.
The fixed diagnostic subset is at most 256 rollout rows. Diagnostics include
post-PPO and post-auxiliary KL, action disagreement, per-role LRs/norms, clip
fraction and actual update/skip counts. Float64 Gaussian log-probability arithmetic
and storage avoid the supported-runtime 3.8e-6 replay discrepancy without relaxing
tolerances; samples, networks and simulator actions remain float32.

The checkpointed version-1 affine transform uses live nominal joint angles,
angular/joint/command/linear-velocity scales, torque scale dof_tau, GRF scale,
and height scale/0.5 m centering with +/-1 m height-offset clipping.
Joint acceleration scale is control_dt * dof_vel_scale. Fixed gain references
come from the configured nominal PD gains; link/tray mass references are 1 kg,
base mass reference 6 kg, CoM magnitude 0.1 m. Load-feature scales are
[2, 2, 2, 1, 1, 1, 0.2] (position in m, velocity in m/s, mass in kg).
These fixed references never normalize away a randomized environment's values.
Network features are clipped at the configured observation limit (100).
Load predictions and their weighted supervised loss remain in physical units.

History storage includes an explicit boolean validity mask. Padding becomes zero
*after* transformation, so subtracting the nominal pose does not invent history.
Deployment calls ``policy(observations, raw_history, history_valid)`` and requires
no simulator, privileged state, or ground-truth load. Omitting the mask is allowed
only for wholly available, nonzero history frames; ambiguous zero frames raise.

Production phases and survival gate
-----------------------------------

The live production total is 16,000 iterations: teacher [0, 14,000), student
[14,000, 16,000). The student budget is 2,000. Fresh-run max_iterations resolves
the absolute switch once; an explicit valid switch overrides it. Resume retains
that switch when extending the total. ``--phase-recipe teacher_only`` and
``--phase-recipe student_only`` provide explicit diagnostic modes. The low-level
Config API retains an unscheduled teacher diagnostic default; the production
factory and launcher explicitly select the complete two-phase recipe.

The switch occurs after an update and before the next collection. A teacher-stage
checkpoint and readiness JSON preserve the preceding performance summary; this
is a clock-based schedule, not proof of teacher convergence. Weights and optimizer
moments persist. Student mode freezes payload/domain progress, command expansion,
and terrain promotion/demotion by default. Resets and property sampling within
those frozen ranges continue. Reward curricula still use absolute iteration.
Phase-local update counters, completed student updates, physical stage identity,
gate state and freeze state are saved. ``two_phase_complete`` is false unless at
least one student update completed and the total budget was reached.

BR readiness latches at iteration zero, with no QP dependency and zero settling.
The inherited push warmup and step interval still apply. The survival gate uses
complete windows (currently 200 iterations), at least 1,000 environment-seconds,
the inherited tracking floor/recovery ratio, survival ratio 2 and absolute
failure allowance 0 failures/environment-second. Tracking references only improve;
best failure rates never worsen. Failure events are counted once per terminated
environment, including payload loss, excluding timeouts/non-failure resets.
Exposure is valid control transitions times control_dt. Missing, partial,
nonfinite or discontinuous evidence holds progression. Duplicate iterations do
not advance. Zero-failure windows correctly establish a zero reference.
New bounds affect subsequent collection/reset sampling, never active payload
bodies or reset cadence. Metrics include evidence, thresholds, gate state and a
readable hold reason.

Numerical failures and resume
-----------------------------

Fail-fast checks cover consumed raw/transformed inputs, distributions, stored
values/rewards, selected timeout and final bootstrap values, returns/advantages,
losses, gradients and updated parameters. Unused terminal rows are not evaluated.
A failed update cannot save a final checkpoint. Resume from the preceding valid
checkpoint; no recovery-through-NaN strategy is implemented.

Core checkpoint version 3, runner version 2 and physical curriculum version 6
are required. Transform semantics/buffers, critic detach contract, named optimizer
layout, phase schedule and gate state are validated before mutation. Legacy raw
input/flat-optimizer full resume and weights-only loading are rejected. No legacy
converter is supplied: start a fresh BR run. Production resume resets physics;
it does not claim exact PhysX solver/contact continuation. Exact synthetic resume
remains tested where the environment supports it.

Commands
--------

From the repository root, the installed local container route is::

    export IMAGE=/home/oscaryoungquist/Research/containers/isaaclab-hcr-v2.sif
    export REPO="$PWD"
    export OMNI_KIT_ACCEPT_EULA=YES
    export CUDA_VISIBLE_DEVICES=0

Resolve the actual configuration without constructing a simulator (unlike the
shell-only ``--dry-run`` preview)::

    RUN_DIR="$PWD/runs/br-config" bash containers/isaaclab/comparisons.sh br train --config-dry-run

Bounded two-phase smoke: two environments, four control steps per rollout,
one teacher update and one student update, default 1 kg payload::

    RUN_DIR="$PWD/runs/br-smoke" bash containers/isaaclab/comparisons.sh br smoke

Fresh production (not executed during implementation)::

    RUN_DIR="$PWD/runs/br-production" bash containers/isaaclab/comparisons.sh br train

New-format resume uses a new destination; mount the directory containing the
checkpoint and supply its path inside the container::

    CHECKPOINT_DIR=/absolute/path/to/checkpoint-directory \
    RUN_DIR="$PWD/runs/br-resumed" \
      bash containers/isaaclab/comparisons.sh br train \
      --checkpoint /checkpoints/model_1000.pt --max-iterations 16000

The corresponding native lab environment (already configured with Isaac Lab) is::

    bash legged_gym/scripts/go2_beyond_robustness_lab.sh --config-dry-run
    bash legged_gym/scripts/go2_beyond_robustness_lab.sh --smoke --num-envs 2
    bash legged_gym/scripts/go2_beyond_robustness_lab.sh --headless
    bash legged_gym/scripts/go2_beyond_robustness_lab.sh --headless --checkpoint /absolute/path/model_1000.pt --max-iterations 16000

For an existing Unity GPU allocation, retain scheduler CUDA_VISIBLE_DEVICES
(do not export a physical GPU index). With IMAGE, REPO, RUN_DIR and accepted EULA
set, the existing launcher is::

    bash containers/isaaclab/run.sh script go2_beyond_robustness_unity.sh

Append ``--config-dry-run``, ``--smoke --num-envs 2``, or the same mounted-checkpoint
arguments as above. No Slurm submission is needed or performed by these commands.
All additional settings use the existing configuration factory through
``--training-overrides '{"policy_kl_stop":0.02}'`` and
``--environment-overrides '{"domain_rand.br_gate_ready_iteration":0}'``;
these overrides are fresh-run only and recorded in the resolved manifest.

Validation and limits
---------------------

The implementation validates real gradients/parameter changes, replay likelihood
in both phases, mask-aware preprocessing, LR bounds/KL stopping, phase scheduling,
resume, connected survival progression, freezing, and fail-fast boundaries.
HardPACT/MULE and checkpoint/launcher regressions are run without changing their
training code. A real RTX 3090 / installed Isaac Lab SIF smoke completed 16
transitions in two phases. A separate fresh-physics resume from its teacher-stage
checkpoint completed the student update at the saved switch. Payload masses in
the smoke were 0.20549 and 0.37805 kg. These are bounded integration checks, not
evidence of long-run learning or robustness. Production training was not started;
no scheduler jobs or remote changes were published.

Final validation record
-----------------------

189 focused regression cases were validated: 188 passed in the combined run,
and the remaining terrain-copy assertion passed after being updated to permit
only BR's explicit freeze guard (AST equality for the rest of the copied body).
A final 64-case checkpoint/core/runner regression run also passed after stricter
preflight checks. No likelihood tolerance was increased.

Final smoke artifacts are under ``/tmp/br-two-phase-final``; a separate
student continuation under ``/tmp/br-final-student-resume`` completed iteration
2 -> 3 while retaining student_start=1, frozen ranges and student counters.
The teacher-boundary resume artifacts are under ``/tmp/br-two-phase-resume-1``.
Test logs: ``/tmp/br-final-tests2.log``, ``/tmp/br-terrain-final-test.log`` and
``/tmp/br-checkpoint-final-tests.log``. Parser validation is recorded in
``/tmp/br-parser-validation.log``. GPU smoke/resume logs are
``/tmp/br-two-phase-final.log`` and ``/tmp/br-final-student-resume.log``.

Review order: BR-owned helper copies and explicit reward state first; then
``br_input_transform.py`` and history/model contracts; then BR config/PPO/runner,
physical adapter/gate and checkpoint dispatch; finally launchers and tests.
All changes are left local and uncommitted for review.


Configuration precedence for fresh launches
------------------------------------------

Standard lab, Unity and Apptainer launchers resolve shared training settings from
live HardPACT, then apply explicit method-file overrides, then CLI overrides.
Do not use the earlier shell helper that exported every dataclass default through
--training-overrides: that defeats inheritance.

Each training config class has a hardpact_override_fields tuple. For a shared
setting, add its name to that tuple and edit its existing field default in the
same class. Removing the name restores HardPACT inheritance. Unlisted shared
field defaults are for low-level standalone construction, not production overrides.
Method-owned settings (BR student budget, MULE adaptive std and ramp) already come
from their method config and need no tuple entry. Environment sizing, observation
schema and control settings continue through their existing environment resolver.

BR explicitly selects learning_rate, desired_kl, entropy_coef and
adaptive_ent_bounds. This preserves its 1e-4 actor LR, 0.01 desired KL, and the
edited entropy coefficient 0.005 / adaptive bounds [0.001, 0.01]. MULE currently
selects no shared training overrides; nominal std/entropy remain inherited.
Neither method overrides the shared 16,000 iteration budget. BR resolves a 14,000
teacher / 2,000 student recipe. To override the total in a file, add
max_iterations to that method's hardpact_override_fields and edit its field value.

Resolved manifests and --config-dry-run include file_training_overrides. Ordinary
resume uses the saved configuration; edits only affect fresh runs, not running
jobs or checkpoint contracts. No HardPACT config is mutated by these overrides.
