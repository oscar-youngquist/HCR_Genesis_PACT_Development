# Differential-Compliance PILOT Deployment Handoff

This package replaces the pre-compliance 81-observation export. It is a frozen,
deterministic **inference integration artifact**, not a validated robot controller.
The selected checkpoint, iteration, SHA256, saved contract and export revision
are in `metadata.json`. Read the filename iteration and saved next-update counter
separately; older runs may differ by one. Export does not fine-tune, migrate
parameters, or certify the selected checkpoint as a production policy.

New exports record `settings.film_ee_error_coordinates`, spherical observation
scales, Cartesian multipliers, and `film_input_features` (40 or 52). Spherical
is the legacy default. Cartesian FiLM changes only the internal nominal EE-error
calculation, not sensor inputs, spherical command/estimator interfaces, or the
caller-owned `[N,5,6]` history shape. Never reuse a live history across models
with different coordinate conventions. The traced artifact includes the selected
conversion and optional 12 profile inputs. Original exports are unchanged.

## Contents and Quick Check

- `policy_traced.pt`: actual JIT-traced neural core, including encoder, posterior
  mean, explicit/load estimators, FiLM and both action heads. No critic or PINN.
- `deployment.pt`: scripted validation/state/controller adapter containing that
  traced core. Recommended integration entry point; live checks/reset branches
  are scripted rather than frozen by tracing.
- `metadata.json`, `saved_contract.json`: resolved scales, joint ordering,
  impedance/profile conventions, training mechanics and provenance.
- `golden_vectors.npz`, `verify_package.py`: portable CPU numerical checks.
- `example_inference.py`: sensor-shaped dry run, never sends robot commands.
- Source copies, export command, validation results and SHA256 manifest.
- `robot_kinematics.urdf`: original joint transforms/limits and TCP definition;
  referenced meshes are NOT bundled. This is not a complete simulator asset.

```bash
python verify_package.py .
python example_inference.py
# Optional on a deployment GPU; not part of the CPU export validation:
python verify_package.py . --device cuda:0
```

Only PyTorch, NumPy and Python are needed to verify; only PyTorch is needed for
inference. See `requirements.txt` for tested versions. LibTorch may load these
TorchScript files, but C++/GPU version compatibility must be checked locally.
Source copies document export provenance; re-export requires the trusted source
checkpoint and repository. They are not required to load the artifacts.
The Python examples initialize NumPy before PyTorch to avoid an MKL/OpenMP
import-order conflict in the tested Conda environment; this is unrelated to
policy inputs or the TorchScript API.

## Synthesis Integration Changes

1. Replace the old model and reject an 81-D observation / 2592-D history contract.
   This policy uses **93 observations, 2976 history values, 34 actions**.
2. Add twelve unscaled signed compliance coefficients immediately BEFORE the six
   nominal commands. Do not append them after commands: FiLM reads the last six.
3. Keep a continuous 0.64 s clock, even while standing. Reset only on an episode
   or deliberate session reset. Do not reset phase on zero velocity commands.
4. Retain coupled position plus feedforward torque execution, encoder estimates,
   five-frame FiLM state and 32-frame sensor history. Do not use a position-only
   driver or replace estimated state/force inputs with privileged measurements.
5. Continue commanding the NOMINAL trajectory. Do not send force-shifted or
   accepted compliant references to the policy or externally add another
   compliance controller. The learned response already encodes its training.
6. Audit actual joint mapping, robot TCP/frame conventions, motor limits, command
   interpolation, latency and reset timing before any hardware actuation.

The Synthesis source checkout was not available during export, so this package
does not claim a tested patch to that stack. Do not automatically actuate when
loading the package. Establish a watchdog, finite checks, hardware limits and
emergency stop in the deployment driver. Training's action clip of 50 is NOT a
safe hardware position or torque envelope.

## Tensor API

All floating tensors are contiguous float32 on the model's device. `N` is the
number of independent robots (usually 1). No state is hidden or advanced by reads.

```python
m = torch.jit.load('deployment.pt', map_location='cpu').eval()
history, film, previous_issued = m.initial_state(N)
obs = m.build_observation(roll_pitch, omega_body, q, qd, phase,
                          previous_issued, profiles, nominal_commands)
raw, issued, q_target, tau_ff, history, film, z, explicit, loads = \
    m.step(obs, history, film, is_init)
```

`build_observation` inputs:

| Input | Shape | Definition |
|---|---|---|
| roll_pitch | N,2 | Base roll/pitch radians, ZYX yaw-pitch-roll convention; NOT gravity |
| omega_body | N,3 | Body-frame angular velocity rad/s |
| q / qd | N,19 | Joint radians / rad/s, exact metadata order |
| phase | N | Cycle fraction [0,1), initial 0 |
| previous_issued | N,34 | Previous clipped policy action, BEFORE delay, not executed torques |
| profiles | N,12 | EE six, then base six, each [0,1] |
| nominal_commands | N,6 | Heading vx,vy (m/s), yaw rate (rad/s), EE r/elevation/azimuth (m,rad,rad) |

Observation indices (end exclusive): 0:2 roll/pitch; 2:5 angular velocity *0.25;
5:22 first 17 q-default; 22:39 first 17 qd *0.05; 39:41 sin/cos phase;
41:75 previous issued actions; 75:87 profiles; 87:93 nominal commands scaled by
[2,2,0.25,0.5,1,1.3]. No running-stat normalization or extra deployment noise.

`step` appends the current **unclipped** observation to history, then clips the
single actor observation to +/-100. History is oldest first, 32 frames including
current. FiLM is oldest first [N,5,6], storing nominal-minus-estimated errors in
observation-scaled base/EE coordinates. It advances once per `step`. The 40-D
preprocessing uses separate soft-L1 base/EE normalization and two tanh magnitudes
per frame. Profiles enter the actor observation, NOT newly added FiLM columns;
this checkpoint predates the 52-input profile fine-tuning migration.

Reset `is_init` is bool [N]. `step` zero-pads histories only for reset rows. Before
building a reset observation, caller must also clear previous action, phase and
delay queue for those rows. A reset means a real new episode/session, not every
command change. Profiles were held per episode in training; arbitrary online
profile switching has not been validated. Never call `step` twice for one sensor
frame. Inspect its returned estimates instead of advancing inference again.

Outputs: raw and issued [N,34], target and FF [N,19], new history [N,2976], new
FiLM history [N,5,6], unmodulated latent [N,64], explicit [N,14], loads [N,9].
Explicit order: scaled vx,vy,yaw rate,r,elevation,azimuth; contact probabilities
FR/FL/RR/RL; four foot heights in meters. Loads are heading-frame torso force XYZ,
torso moment XYZ, EE force XYZ in training-scaled units (divide by 0.01 for N or
Nm). These are predictions, not safety-certified force measurements. GRF decoding
is not required for action inference and is not exported.

The explicit velocity estimator's training labels are body-frame vx/vy and body
angular-z, not a full world-frame velocity. Heading-relative command semantics
and these body-frame labels coincide only for a level base; do not silently
reinterpret estimated values as a world twist.

Low-level `m(obs, history, film)` and `policy_traced.pt` take CURRENT-inclusive
history and PREVIOUS FiLM state, return `(raw,new_film,z,explicit,loads)`. They do
not append history. The bare trace has no input validation. Do not mix this API
with `step` on the same frame.

LibTorch tuple access follows the same API (illustrative, not compiled here):

```cpp
auto model = torch::jit::load("deployment.pt");
model.eval();
torch::NoGradGuard guard;
auto state = model.get_method("initial_state")({int64_t(1)}).toTuple();
auto history = state->elements()[0].toTensor();
auto film = state->elements()[1].toTensor();
// obs is the synchronized 93-D packet; reset is bool [1].
auto out = model.get_method("step")({obs, history, film, reset}).toTuple();
auto issued = out->elements()[1].toTensor();
history = out->elements()[4].toTensor();
film = out->elements()[5].toTensor();
```

## Timing and Actuation

Policy period is 0.020 s (50 Hz), gait period 0.64 s. Call
`phase = m.advance_phase(phase, reset_mask)` once after each completed interval.
The B1Z1 Isaac Lab adapter uses four 0.005 s PD substeps; the saved generic
`sim.dt=0.002` is overridden and is NOT this task's effective timestep.

First 17 actions are joint-position offsets: q_target=q_default+0.25*a_position.
Next 17 are FF torque: 30 Nm/unit for 12 leg joints, 10 Nm/unit for five arm joints.
Last two physical joints (wrist rotate, gripper) retain their default PD targets
and zero FF. Joint names, defaults, per-joint Kp/Kd are in metadata. Leg Kp/Kd
are 100/5; arm values vary. Preserve commanded units; do not apply scaling twice.

`action_targets(issued)` returns targets and unweighted FF. If using delayed
execution, call `apply_delay(issued, queue, delay_steps, is_init)` first and derive
targets from the returned executed action. Queue is [N,L,34], newest first;
delay_steps is int64 [N]. No synthetic delay is enabled automatically. Store the
ISSUED action in observations even when execution uses a delayed one.

`controller(executed_action,q,qd,kp_scale,kd_scale,motor_strength,
feedback_weight,feedforward_weight,execution_limits)` returns effective requested
PD, effective requested FF, their sum, and clipped executed sum, all [N,19] Nm.
Use broadcast-compatible [N,19] multipliers/limits or [N,1] weights. Nominal
deployment multipliers and both branch weights are 1, not randomized. Formula:

```text
PD = motor * feedback_weight * (Kp*kp_scale*(target-q) - Kd*kd_scale*qd)
FF = motor * feedforward_weight * tau_ff
executed = clamp(PD + FF, -execution_limits, execution_limits)
```

Recompute PD from fresh joint state each low-level tick; hold the policy action
for the 20 ms interval. Never send summed torque AND an independent PD command
to a motor controller that adds PD again. Training clipped total torque at 1.1
times simulator rated limits. Hardware execution limits must be supplied
explicitly and independently reviewed; the adapter does not declare safe limits.
Passive friction, damping and armature are physical mechanics, not extra terms
to add blindly to these commanded torques.

## Differential-Compliance and Command Frames

Profiles: EE [-x,+x,-y,+y,-z,+z], base [-x,+x,-y,+y,-yaw,+yaw]. Values are
nonnegative directional compliance, never signed stiffness. X/Y follow base
heading; Z is world vertical, independent of EE orientation. Base yaw controls
yaw RATE, not heading. Zero base coefficients request nominal base motion but
do not mechanically immobilize the robot.

Training uses EE equilibrium offsets 0.005 m/N * sign-selected coefficient *
actual force, critically damped omega=6 rad/s, zeta=1, constrained by workspace,
EE geometry and 0.30 m displacement norm. Base gains are [0.060,0.040,0.015],
with a 0.4 s filter and configured total-command velocity limits. Direct torso
loading bypasses EE recruitment gates; gated EE loading contributes its planar
force and yaw lever moment. These targets are training supervision. Their cap
does NOT guarantee that the physical robot stays within 30 cm. No force sensor,
reference generator, gate calculation or extra physical wrench is required as
an actor input. Do not feed accepted compliant targets into nominal commands.

EE nominal spherical position is relative to a heading-aligned center:
center_xy=base_xy+Rz(yaw)*[0.3,0] and center_z=local terrain datum+0.6985 m.
Cartesian spherical conversion is [r cos(e)cos(a), r cos(e)sin(a), r sin(e)].
Nominal world position is center+Rz(yaw)*that vector. Do not replace center height
with base height. Use a consistent calibrated floor/terrain datum on hardware.
Existing trajectories interpolate spherical coordinates with quintic
10u^3-15u^4+6u^5; supply the instantaneous nominal command, not the final endpoint.
Saved sampling bounds/timing and collision exclusions are in `saved_contract.json`.
Do not silently add arm pitch or TCP offsets to compensate for old mesh rotations;
see `z1_frame_conventions.md` and the URDF's `ee_gripper_link` transform.

## Validation and Limits

CPU validation compares the strict-loaded native actor to traced/scripted exports
over batches 1/3/7, sequences, partial resets, latent/explicit/force estimates,
both action heads and FiLM state. The standalone verifier checks hashes, numerical
vectors, dynamic batches and phase semantics after reload. Source checkpoint
hash is checked before and after. No simulator, training or robot is initialized.

This does not establish real-robot safety, learned performance, real-recording
parity, GPU/LibTorch parity or compatibility with unseen Synthesis code. Verify
those separately. Keep the previous artifact and its contract as a rollback;
never relabel the old 81-D model as differential-compliance capable.
