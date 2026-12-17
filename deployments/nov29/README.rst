Nov29 HardPACT native deployment handoff
======================================

Scope and identity
------------------

Start with ``manifest.json``, ``SHA256.json``, ``validation.json`` and
``qp_settings.json`` in the generated handoff. These identify the pinned
``Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_14000.pt`` (latest numbered
checkpoint when selected). Its stored next-update index is 14001. Checkpoint
SHA256 is ``54d2ae78c344d71b04c15fb57c44ae7819a68aaee5f3fbd71cd48a2bf0fe5025``.
The model is frozen; no training, simulator rollout or hardware test is part
of this export. The full optimizer checkpoint is not needed or included.

``policy.pt`` is a self-contained TorchScript module, not a Python pickle.
It contains the deterministic history encoder, explicit estimator, both actor
heads, GRF decoder and wrench decoder, and stateless controller helpers.
It deliberately excludes the critic, training reconstruction decoder, optimizer,
BARD and QP solver. **A C++ dynamics implementation and QP solver are still
required.** The reference source, nominal URDF, numerical fixtures and equations
below specify that integration; loading the neural module alone is not the
full HardPACT controller. Use LibTorch matching the Torch version recorded in manifest.json.

The exported policy's native dimensions are observation 57, history 1140
(20 frames), latent 32, explicit 12, action 24. No privileged input is required.
All neural tensors are contiguous float32 [batch,width], on one device.
The artifact supports dynamic batch size; batch one is the robot case.
Do not sample the training action distribution or latent distribution.

API and input semantics
-----------------------

``forward(obs, history) -> (action, latent, explicit)``
  obs [B,57], history [B,1140]; outputs [B,24], [B,32], [B,12]. Action is
  raw/unclipped. First 12 are position actions, last 12 feedforward actions.
  Explicit is [scaled body linear velocity XYZ (3), contact probabilities
  FR/FL/RR/RL (4), foot clearances FR/FL/RR/RL (4), terrain-relative torso
  height (1)]. Contact is epsilon-bounded sigmoid with epsilon .01. Height is
  absolute relative height, NOT height error. Explicit velocity scale is 1.

``observation(command, gravity_body, omega_body, q, qd, previous_issued_action)``
  Inputs [B,3], [B,3], [B,3], [B,12], [B,12], [B,24]. Command is physical
  body vx/vy [m/s], body angular wz [rad/s], AFTER heading-to-yaw-rate conversion.
  Gravity is a unit downward vector rotated world-to-body, not m/s².
  Omega is body angular velocity, not Euler derivatives. q/qd are rad/rad/s.
  Previous action is the most recently ISSUED clipped actor action, not delayed
  action, QP torque, or reconstructed FF. Returns (clipped_obs, raw_obs).

  Packing (half-open slices): [0:3] command*(1,1,.25); [3:6] gravity;
  [6:9] omega*.25; [9:21] (q-default_q)*1; [21:33] qd*.05;
  [33:45] previous position action; [45:57] previous FF action.
  Current observation clip is +/-100. Training adds sensor noise before clipping
  and appends the pre-clip observation to history; this helper adds no artificial
  noise. Real sensor preprocessing must be calibrated, not resampled per query.

``append_history(history, raw_obs) -> new_history``
  Drops oldest 57 entries, appends current pre-clip observation exactly once
  per 20 ms policy timestamp, BEFORE forward. History is oldest-to-newest and
  includes the current observation. Repeated inference must not append again.
  Reset history/action/torque/delay queues to zero; then append the first real
  observation. Do not fill the entire history with the first frame.

``physics(latent, explicit, previous_executed_total_nm, current_nominal_total_nm)``
  Third input [B,12] is the detached total torque actually executed at the LAST
  COMPLETED physics substep before this policy update: PD+FF, all motor gains,
  clipping, QP/fallback included. Zero on reset. It is neither current nominal
  torque nor a future/control-interval average. Both decoders share this input.
  Fourth input [B,12] is bounded nominal PD+FF torque in Nm from the
  delay-selected command and initial control-interval joint state. Only the GRF
  head consumes this fourth input. Hold both torque inputs across substeps.
  Returns raw GRF [B,4,3] in N, raw wrench [B,6] in N/Nm, clipped QP wrench
  [B,6]. All use yaw-local axes (world-up Z, body heading X), not fully tilted
  body axes. Wrench ordering is Fx,Fy,Fz,Mx,My,Mz about the base-link origin.
  Force output scales are checkpoint buffers (100 N per GRF coordinate).
  Wrench scales are [100,100,100,25,25,25]; QP clips [150,150,150,40,40,40].
  The raw wrench is not clipped for supervision. Do not apply observation force
  scales (.01) to these outputs. GRFs are not clamped; stance masking happens
  in QP construction. Do not use simulator contacts for deployment stance.

``world_inputs(quaternion_xyzw, grf_yaw, wrench_yaw)``
  Inputs [B,4], [B,4,3], [B,6]; returns world [B,4,3], [B,6]. Rotate XYZ
  by Rz(yaw) for each force/moment, without translating the wrench origin.
  Quaternion must be normalized, body-to-world, fresh at each solve.

``height_state(explicit, quaternion_xyzw)``
  Returns height [B,1] and estimated linear world velocity [B,3] for height
  damping: full body-to-world rotation of explicit[:3]/lin_vel_scale.

``action_commands(action) -> (clipped_action, absolute_q_target, ff_command)``
  Clip +/-50, q_target=default_q+.25*position_action, ff=10*FF_action.
  Default joints (FR,FL,RR,RL; hip,thigh,calf):
  [-.1,.8,-1.5, .1,.8,-1.5, -.1,.8,-1.5, .1,.8,-1.5].
  Apply the command-delay queue OUTSIDE the module, before obtaining the
  executed target/FF pair. Saved training randomizes delay 0 or 1 CONTROL
  interval (0/20 ms), not physics steps. Hardware uses its measured latency;
  do not randomly change real deployment latency. Preserve issued-action history.

``nominal(target, ff, q, qd, kp, kd, motor, feedback_weight, ff_weight, limits)``
  Returns physical PD, unbounded requested total, bounded nominal total, all Nm.
  target is absolute and already delay-selected; ff is scaled command units.
  Each gain can be [B,12]; limits can broadcast [12].
  PD=motor*feedback_weight*(kp*(target-q)-kd*qd);
  requested=PD+motor*ff_weight*ff. Nominal gains 30/.75, motor and branch
  multipliers 1 are a deployment choice, not an assertion that training gains
  were fixed. Saved randomization/config is included. Use actual controller gains.

``execution(base, candidate_or_fallback, accepted, alpha, caps, limits)``
  accepted bool [B], alpha [B]; returns selected total physical Nm. Full-substep
  deployment uses alpha=1 on every solve and caps [12,12,18] repeated per leg.
  Accepted primary AND recovery: clamp_actuator(base+clamp(alpha*(candidate-base),
  -caps,caps)). Rejected rows retain deterministic fallback, unblended.
  base is sanitized bounded nominal at THIS measured state, not prior correction.

``feedforward_command(selected, physical_pd, motor, ff_weight)``
  Returns (ff_command, physical_ff, available_mask).
  physical_ff=selected-current_PD; command=physical_ff/(motor*ff_weight), exactly
  once. Target position/gains remain unchanged. Zero FF gain returns zero command
  and false availability: the adapter must use DIRECT selected total torque on
  those coordinates or explicitly reject unsupported actuation. Never pretend
  zero FF gain reconstructed selected torque. No allocation into position targets.

These helpers have no persistent history, delay queue, simulator or solver state.
The host owns/reset-clears all of those. Validate finite sensor/command inputs
before actuation and provide an independent safety/stop/watchdog layer.

Timing and full-substep integration
----------------------------------

Policy interval 20 ms; physics/controller/QP interval 5 ms; four QPs per interval.
At each policy timestamp: snapshot last executed total torque, construct obs and
append history, run forward ONCE, issue/delay-select the action pair, calculate
initial bounded nominal torque, then run physics ONCE with both torque inputs.
Hold latent, explicit/contact, raw yaw-local GRF and clipped yaw-local wrench
through all four solves. Do not recondition decoders on the preceding QP torque
inside the interval. At each substep 0/1/2/3:

1. Read fresh q, qd, live base orientation, root linear/angular velocity. Training
   and simulator play supply root velocity from simulator state for mechanics
   and planar/yaw tracking, whereas HEIGHT damping uses held explicit estimated
   velocity rotated with fresh orientation. A physical stack needs its own
   timestamped base-velocity estimate: using explicit[:3] is available but held
   at 50 Hz, and is NOT identical to the training fresh-state input. Validate
   this deployment gap explicitly rather than claiming all inputs are measured.
2. Recompute current physical PD and nominal total from the same delayed pair.
3. Rebuild nominal full floating-base mechanics and Jacobians at this state.
   Rotate held yaw-local forces AND moments to world using current yaw.
4. Assemble/solve/certify primary QP; only failed rows attempt recovery. If both
   fail use deterministic actuator fallback. Blend/cap only accepted candidates.
5. Reconstruct FF against current physical PD; replace the previous correction.
   Apply one selected actuator command and record the ACTUAL saturated total.

No QP correction accumulates; no correction is held as a nominal reference. At
four-solve frequency every substep is selected. Baseline/extra grouping no longer
changes alpha: saved intervention progress=1 and strength=1. PPO's one-anchor
sampling and training gradients have no role in deployment. Do not run curricula.

QP mathematical contract
------------------------

Source of truth: archived ``hard_pact_qp.py`` (_build, _soft_joint_problem,
_certificate, solve), ``hard_pact_qp_tensor_ops.py``, BARD adapter and control
helpers, together with ``qp_settings.json``. Saved run contract is included
verbatim for provenance, but has stale prose about nominal-torque GRF input and
68-row shape. The current implementation and this document supersede that prose.

Canonical joints/feet: FR,FL,RR,RL, hip/thigh/calf. q=[world xyz, body-to-world
xyzw,12 joints]. Generalized v=[body root linear,body root angular,12 qd]; a is
the time derivative of those components. The BARD adapter accepts WORLD root
twist then converts/reorders. Matrices are canonical after URDF-order permutation.
Do not equate a[:3] with classical world linear acceleration:
a_world=R*(a_body_linear+omega_body cross v_body). Jb is world-aligned spatial
Jacobian at base-link origin, linear first; Jc are world foot linear Jacobians.
Use complete floating-base mass matrix, Coriolis/gravity bias and moving-leg
coupling from the supplied NOMINAL URDF. No randomized mass/CoM or actuator
armature is added in deployment QP mechanics. Real actuator gains still determine
PD and endpoint prediction. Physical parameter mismatch is not oracle-corrected.

Dynamics and eliminated acceleration::

  M a + h = S^T tau + Jc^T f + Jb^T W
  stance_i = (predicted_contact_i >= .5)
  Dm = diag(repeat_each(stance,3))
  x = [tau(12), tilde_f(12)], f = Dm tilde_f
  A = solve(M, [S^T, Jc^T Dm])
  b = solve(M, Jb^T W - h)
  a(x) = A x + b

W is applied external load only, about base origin. For a force at p and a pure
couple M_requested: M_base=M_requested+(p-base_origin) cross F. Do not shift a
decoder moment again: it ALREADY contains this lever arm. Do not add randomized
gravity/inertial mismatch to W. The corrected Isaac Lab application preserves
the explicit moment and adds the lever arm once; see archived backend helper.

Primary objective (sum of squared residual components, NOT mean)::

  15   * ||(tau-tau_nom)/40||²
  .5   * ||(tilde_f-Dm*f_prediction)/250||²
  .05  * ||Dm*(Jc*a+foot_acceleration_bias)/50||²
  .02  * ||(R_yaw_world_xy*Jb_angular*a - desired_tilt_accel)/20||²
  .02  * ((Jb_z*a + (omega_world cross estimated_v_world)_z
           - desired_height_accel)/20)²
  7    * ||(v_body_xy + .02*a[0:2] - cmd_xy)/1||²
  5    * ((omega_body_z + .02*a[5] - cmd_yaw)/1)²
  + .5 * 1e-7 * ||z||²

desired_tilt_accel=-20*tilt_yaw_xy-5*omega_yaw_xy,
tilt_yaw_xy=R_yaw_world_xy*(world_z cross body_up_world).
desired_height_accel=20*(.38-height_estimate)-5*estimated_v_world_z.
These are physical acceleration residuals, not Euler-angle second derivatives.
Height estimate uses base_z minus Gaussian-center-weighted terrain patch mean,
sigma=.20 m, existing sample XY positions. No terrain map is required at inference:
the height is inferred by the explicit network. Reward/termination uniform-patch
height is DIFFERENT and must not be substituted. Patch geometry is in saved config.

The .02 s velocity objective is constant-derivative extrapolation; constraints
use .005 s. There is NO two-step closed-loop/internal-midpoint predictor here.
No continuous-time feasibility guarantee follows from these sampled constraints.

Hard primary constraints
------------------------

Let dt=.005, beta=1 (semi-implicit constant-a convention), limits from
``joint_limits.json``. At solve state tau0=tau; predicted joints:
qdH=qd+dt*a_joint; qH=q+dt*qd+beta*dt²*a_joint.

Derived acceleration envelope (not independent configured acceleration limits)::

  alo=max((-vmax-qd)/dt, (qmin-q-dt*qd)/(beta*dt²))
  ahi=min(( vmax-qd)/dt, (qmax-q-dt*qd)/(beta*dt²))
  alo <= a_joint(x) <= ahi
  -T <= tau <= T
  fz>=0; +/-fx <= .4*fz; +/-fy <= .4*fz   (each stance foot)
  tauH = tau - K_eff*dt*qd - (K_eff*beta*dt²+D_eff*dt)*a_joint
  -T <= tauH <= T

K_eff=motor*feedback_weight*kp, D_eff likewise kd. All forces and friction axes
are WORLD axes, not terrain-normal cones. Swing columns are removed from dynamics
by Dm, their friction rows become 0<=1, their positive tracking curvature drives
unused tilde_f to zero; returned physical swing forces are explicitly zeroed.
There is no hard stance-acceleration equality. Initial joint violations are not
immutable initial-state constraints; the one-step envelope may be infeasible.
Torque-rate constraints are DISABLED (weight zero); no rate slack is active.

Canonical primary row layout, zero-based half-open::

  0:12    +tau <= T
  12:24   -tau <= T
  24:36   +A_joint*x <= ahi-b_joint
  36:48   -A_joint*x <= b_joint-alo
  48:68   four feet, each [-fz, fx-.4fz, -fx-.4fz, fy-.4fz, -fy-.4fz]
  68:80   +tauH <= T
  80:92   -tauH <= T

24 variables, 92 canonical inequalities, zero equalities. Do not reproduce stale
68-row metadata without the endpoint rows.

Scaling, solver and recovery
----------------------------

Use x=D*z, D=diag([40]*12+[250]*12). For each weighted affine residual Cx+e,
physical Q +=2*w*C^T*C and p +=2*w*C^T*e. Tracking diagonals are 2*w/scale² and
p=-diagonal*target. Convert Qz=D*Q*D, symmetrize, add 1e-7*I; pz=D*p.
Native objective is **.5*z^T*Qz*z+pz^T*z** (constants omitted).
For each inequality first form g=physical_G*D, then
s=max(||g||_2,abs(physical_h),1); G=g/s, h=physical_h/s. Scale equalities the same
way, though none exist. Do not normalize every residual by its dimension.

cuPIQP packs first 24 torque rows as native lower/upper bounds on z[:12].
General rows are 24:92 (68 rows). Unbounded coordinates use +/-infinity.
The full canonical matrices remain available for certification.
Rollout/deployment: dense cuPIQP, CUDA float32 (auto), eps_abs=eps_rel=1e-4,
max_iter=20, normalized feasibility tolerance=.001. Gap abs/relative=.001 are
REPORTED, not required for rollout acceptance. PPO uses max_iter=30 and requires
its gap check; do not mistakenly deploy that numerical profile. Backend package
defaults are archived where used. Pooling/chunks change capacity, not real rows.
Padding never enters acceptance/output; no CUDA graph is enabled.

Before acceptance, convert z to physical x, clamp tau to hard actuator bounds,
zero physical swing forces, then re-evaluate ALL normalized constraints on this
modified candidate. Require finite original solution and residual <=.001.
Solver return status alone is not acceptance. Ill-conditioned/nonfinite mechanics,
empty hard envelopes or failed certification send the row to recovery/fallback.

Recovery uses 36 variables [tau12,tilde_f12,s12], s>=0 in rad/s². Subtract the
same slack coordinate from BOTH upper and lower joint-envelope rows. All torque,
endpoint torque and friction constraints remain hard. Original objective retained;
add 200*||s/100||² plus .5*1e-7*||s/100||². Recovery scale D appends [100]*12.
Its Q top-left stays the primary scaled Q. Recompute all row scaling after adding
slack columns. Append 12 -s<=0 rows: 104 canonical rows, 36 variables; pack torque
and slack nonnegativity as native bounds, retain 68 general rows. Recovery gets
the rollout numerical profile too. Stage codes: 0 primary, 1 recovery, 2 fallback.
Recovery success is NOT hard joint-limit feasibility. Actor Huber/budget penalties
do not change this INTERNAL quadratic recovery objective and are absent at runtime.

Fallback: sanitize nominal tau NaN/Inf to zero, clamp to actuator bounds. Rate
intersection is disabled in this checkpoint. No learned derivatives, joint or
contact certificate; zero fallback force output is a diagnostic placeholder, not
an instruction to the world. Preserve recovery acceptance separately from primary.

Post-solve execution and certificates
------------------------------------

Apply ``execution`` and ``feedforward_command`` above only AFTER candidate
selection. Even alpha=1 can be changed by the 12/12/18 Nm correction cap.
Such execution does NOT inherit the candidate's joint/endpoint certificate.
For diagnostic execution prediction, reuse candidate GRFs and W and replace only
tau: a_exec=a_candidate+M^-1*S^T*(tau_exec-tau_candidate). This assumption is a
model check, not measured contact-force equality. Do not multiply acceleration
by alpha. On hardware actual measured torque can differ from requested; maintain
a clearly timestamped record and do not double-apply PD/motor scaling.

Numerical fixtures and port validation
-------------------------------------

``neural_vectors.npz`` contains batch-1/8 obs/history/previous torque and exact
expected network/decoder outputs. ``qp_vectors.npz`` contains four deterministic
synthetic nominal-model states (not recorded robot motion), input M/h/J/Jdotv,
commands, estimates, gains, full primary/recovery matrices/scales/native packing,
selected torque/forces/acceleration/slack/stage, scaled selected solutions,
objective values and post-cap torque. A separate nonfinite-input case verifies
fallback. Row 3 is constructed from a synthetic standing observation through
the actual checkpoint actor/decoders and nominal controller; its sensor/network
inputs are also included. Other rows isolate assembly/recovery mechanics with
explicit references. See fixture_cases.json. Recovery selected_z values on primary rows and vice versa are NOT
valid solutions: use each ``selected_valid`` mask. Feasibility uses normalized
rows; large physical errors cannot be interpreted using .001 physical units.

``array_index.json`` plus ``arrays/*.bin`` supplies every vector in contiguous
C/row-major, explicitly typed, little-endian layout without pickle/NPZ libraries.
Never transpose Eigen column-major storage accidentally. Shapes include batch
dimension. Native-bound arrays contain infinities intentionally.

Recommended port sequence:

1. Verify SHA256; CPU LibTorch forward/physics against neural vectors (atol/rtol
   2e-6 for same CPU build; separately measure other-device differences).
2. Rebuild BARD-equivalent M/h/J in the canonical frame from source_q/velocity
   and URDF, compare mechanics before the QP. Do not match only diagonal mass.
3. Feed supplied mechanics to your assembly; compare Q,p,G,h,D and native bounds
   (float32 approximately 1e-5 relative, investigate cancellation differences).
4. Feed supplied matrices to native solver; compare objective, selected torques,
   forces, stages and normalized feasibility. Do not demand bit-identical IPM
   trajectories across libraries. Report differences rather than loosen production
   acceptance silently. Weakly penalized coordinates can vary more than torques.
5. Check recovery hard torque and softened joints, deterministic failure, then
   post-cap reconstruction with nonunit/zero gains. Replay full control timing.
6. Validate closed-loop in MuJoCo before constrained, supervised hardware trials.
   These fixtures are conformance examples, not proof of 200 Hz worst-case latency,
   stability, safety, or physical robot performance.

Run ``python verify.py PATH_TO_HANDOFF`` for standalone CPU neural/matrix checks.
The optional C++ example illustrates LibTorch loading; it is not a hardware loop.
Typical C++ build with a matching LibTorch distribution::

  cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
  cmake --build build -j2
  ./build/policy_example policy.pt

GPU LibTorch CMake packages require a discoverable matching CUDA toolkit even
when the example runs on CPU; a CPU LibTorch build avoids that build dependency.
At runtime use ``get_method("physics")`` and the other named methods as in the
example. No Python interpreter is involved. A minimal Python API call is::

  m = torch.jit.load("policy.pt").eval()
  action, latent, explicit = m(obs, history)
  grf_yaw, wrench_raw, wrench_qp = m.physics(latent, explicit, previous_total_nm, current_initial_nominal_nm)
  grf_world, wrench_world = m.world_inputs(live_xyzw, grf_yaw, wrench_qp)

For regenerating the pinned bundle from this repository::

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" \
    /home/oyoungquist/.conda/envs/genesis_hardpact_qp/bin/python \
    deployments/nov29/export.py \
    --checkpoint logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_14000.pt \
    --output deployments/nov29/NEW_HANDOFF_DIRECTORY --device cuda:0

Output directories must be new; export never overwrites an earlier bundle.
Generated artifacts are gitignored; export/verification sources are tracked.

GRF input v3 requires the bounded nominal PD+FF torque from the delay-selected
command and the initial control-interval q/dq. Compute it before the first QP
solve and hold both torque inputs and the prediction for all substeps. The
wrench head still uses only previous executed torque. Old scripted v2 policies
retain their old API; re-export migrated/retrained v3 weights and update callers
together. Measured interval swing masks are training labels only.
