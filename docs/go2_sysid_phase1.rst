Go2 in-air system identification: Phase 1
========================================

Scope and status
----------------

This is a standalone, policy-free pipeline on ``go2_sys_id``, implemented over
reviewed ``rescaled_qp_exps`` commit ``e7f0dc3``, refining Stage 1 from ``882e713``. It collects fixed-torso Go2
in-air excitation and fits/refines passive joint parameters in IsaacLab.
It does not execute hardware as part of implementation/testing, refine ground
policies, implement other robots, or train RL. No training default is changed.

**No physical Go2 has been identified or validated by this change.** Dry-run
records are kinematic fixtures, not simulated dynamics. IsaacLab-generated
records are explicitly synthetic. An identified vector remains unvalidated
until assessed on held-out physical recordings. Even a successful in-air
comparison says nothing about contact, feet, terrain or ground locomotion.

The paper is https://arxiv.org/abs/2509.06342 (method reviewed from v1). PACE is
pinned to ``7ad0f45db5ed01103543ddc25a812fef61a998ab``. Its five requested files,
Apache-2.0 LICENSE and NOTICE are retained under ``third_party/pace``. Read
``third_party/pace/README.rst`` for component-level reuse/adaptations and
``SOURCE_MANIFEST.json`` for vendored hashes. This pipeline intentionally fixes
PACE's mean/trajectory mismatch, zero-velocity reset, index-based timing, and
inconsistent prose about encoder-bias sign.

Layout and old-entry-point review
--------------------------------

``sysid/config.py`` and ``configs/go2.json`` validate robot contracts and explicit
parameter-sharing groups. ``data.py`` owns recordings and complete-group splits;
``protocol.py`` paired session specifications; ``trajectory.py`` independent position/FF excitation and deployment processing; ``collection.py`` guards
and recording; ``replay.py`` timestamp orchestration and objectives; ``optim.py``
CMA-ES/checkpoints; ``analysis.py`` bootstrap, condition refits, sensitivity,
selection, correlated ensembles and final test; ``plot.py`` plots. Narrow
``adapters/go2_transport.py`` and ``adapters/isaaclab.py`` own DDS and simulator APIs.

``legged_gym/scripts/sysid/run_go2_sysid.py`` redirects to the standalone CLI
without importing ``legged_gym.envs`` or Genesis. The old GO2SysID class and
configuration are explicit tombstones. Registration remains deliberately absent:
system identification is not an RL task. The undefined ``gs_rand_float``, obsolete
``self.robot/self.scene`` architecture, default-pose resets, hardcoded CSV columns
and friction-as-stiffness code are removed rather than reactivated.

Reviewed ``isaaclab_simulator.py`` uses a zero-gain explicit DC actuator and
external task PD, but its legacy randomizer writes ``joint_damping`` as drive
damping. The new pipeline never calls that randomizer. Reviewed
``isaaclab_simulator_pact.py`` preserves newer PACT semantics; neither simulator
was changed. ``resources/robots/go2/go2_lab_cfg.py`` supplies the DC torque/speed
limits mirrored here. Its training defaults are unchanged.

Deployment contract and configuration
-------------------------------------

The actual local DDS path inspected is ``LearningWBIC/go2sim2sim/go2_deploy``:
``RobotController::ControlStep`` updates at 20 ms, ``StartSendCmd`` publishes
``LowCmd`` at 2 ms, ``set_cmd`` copies q/dq/Kp/Kd/tau and computes CRC, and
``BasicRobotInterface::SetState`` receives the Go2 motor/IMU values.
``simple_rl_config.yaml`` sets Kp=20 Nm/rad and Kd=0.5 Nm s/rad;
``CtrlCallback`` sets desired velocity and feedforward to zero. There is no
command smoothing in that path. The source directory has no Git metadata; its exact file hashes are
in ``docs/sysid/deployment_audit.json``. The separately inspected Python Go2
policy deployment also uses SDK2 and zero desired velocity but publishes at
50 Hz; it is not silently conflated with the C++ 500 Hz publisher. The Nov29
HardPACT policy export in this repository is not itself a DDS transport.

The audited 20/0.5 settings are retained as ``reference_20``. The requested
**deployment profile is now 30/0.75**, named ``deployment_30``. This is an explicit
Stage-1 protocol choice, not a claim that the previously inspected external YAML
changed. No training or deployment policy configuration is modified. Gain-profile
values may be scalars (broadcast to configured joint names) or per-joint arrays;
positive Kp and Kd are mandatory. Global ``kp``/``kd`` config fields are rejected.

The adapter reuses these DDS message types, field conventions, CRC and topics
through SDK2 Python; it does not import a policy/controller. Hardware interface,
robot serial and operator confirmation are explicit inputs. The remote **select**
button (bit 3), SIGINT, an estop file, and watchdogs stop collection. No robot
service is automatically disabled: arrange exclusive low-level ownership using
the established deployment procedure before collection. Adapter behavior has
only been inspected/tested with mocks; it has not been exercised on hardware.

Go2 config contains URDF asset path/model version, canonical FR/FL/RR/RL motor
order, explicit joint names, motor IDs, signs/offsets, SI units, normalized WXYZ
fixture orientation, home pose, PD gains, three periods, filter alpha, limits,
chirp amplitude/frequency/phase, and physical parameter groups/bounds. The default
reduced fit has hip/thigh/calf groups for armature/damping/friction and one delay
group. These anatomical labels occur only in configuration. Optional ``bias``
uses the same group schema with unit ``rad`` and signed bounds. Per-joint fits
use singleton groups. Every parameter kind must partition all joints exactly.

Shared algorithms derive dimensions and permutations from names, not robot
anatomy or motor indices. A compatible all-revolute, torque-controlled robot
with the same interfaces requires a config; a different transport requires a
small adapter and a reviewed entry in ``adapters/__init__.py``. The validated
``transport.adapter=go2_sdk2`` selects the only implemented transport; arbitrary
module paths and unknown adapters are rejected before SDK import. Future B1/Z1
configuration/transport work belongs at these boundaries, not in shared loops.
Neither robot is implemented. No other physical robot config or adapter is included. Fit every
physical robot serial separately. Declared gain profiles are known inputs to one
shared fit. Filtering/timing conventions remain strict compatibility requirements.
The transmitted gains in every packet must match that trial's declared profile;
gains are never optimized or inferred from the mode label.
The default bounds are broad engineering priors, not measured Go2 uncertainty.

Collection procedure
--------------------

The Go2 config sets ``physical_limits_source="urdf"``. Loading resolves physical
limits by joint name directly from ``resources/robots/go2/urdf/go2.urdf``:

* Hip position: [-1.0472, 1.0472] radians.
* Front thigh position: [-1.5708, 3.4907] radians.
* Rear thigh position: [-0.5236, 4.5379] radians.
* Calf position: [-2.7227, -0.83776] radians.
* Hip/thigh velocity: 30.1 rad/s; calf velocity: 15.7 rad/s.
* Hip/thigh effort: 23.7 Nm; calf effort: 45.43 Nm.

``q_min``, ``q_max``, ``velocity_limit``, ``motor_velocity_limit``, ``effort_limit``
and ``ff_limit`` are resolved into the recording's immutable config. Explicit
values disagreeing with the URDF are rejected, rather than silently overriding
the physical contract. Limits are canonical model coordinates; the raw-motor
sign/offset transform is not applied again. This replaces both the old 4 rad/s
collection cap and the previously operator-supplied angle ranges. Startup,
command position/slew, measured position/speed, feedforward torque ceilings,
predicted PD+FF torque and replay motor limits use these same resolved values.
The URDF and encoder mapping are unchanged. Joint bounds alone do not establish
collision-free motion; fixture clearance must cover startup, return and release.

Position excitation supports a per-joint ``excitation_center_offset`` (default
zero), also available as protocol ``position.center_offset``. During excitation,
the target is ``home + envelope * (center_offset + amplitude * sin(phase))`` for
selected joints. The offset fades in/out with the same smooth envelope and is
an experimental target offset, not an encoder-bias parameter. Startup and return
are unchanged. Offset plus amplitude is checked against URDF limits; selected-out
joints stay at home. Metadata retains both values, and offline replay uses the
actual published commands. The offset is excluded from the immutable robot
contract, like amplitude, allowing comparisons with earlier symmetric sessions.

The default Go2 protocol uses hip amplitude 0.18 rad and calf amplitude 0.42 rad
with zero offsets. Thigh amplitude is 0.405 rad with offsets -0.045 rad for front
legs and +0.045 rad for rear legs. Thus front thighs range from 0.35 to 1.16 rad,
and rear thighs from 0.44 to 1.25 rad at full envelope: the preferred excursion is
0.45 rad, 25% larger than the previous 0.36 rad, while the opposite excursion stays
0.36 rad. With the URDF's +Y thigh axis, this extends the front forward swing and
rear backward swing. URDF FK at the ideal swing extremes predicts approximately
12 mm and 20 mm additional foot height respectively, not measured hardware tracking.
Frequencies, phases, duration and home pose are unchanged. Preview checks joint
limits, not geometric clearance between limbs and the fixture.
The default paired protocol retains its 0.5 Nm requested FF amplitude;
its waveform slew settings are experiment design, not
hardware limits. Single-trial ``--feedforward`` is a fraction of ``ff_limit`` and
therefore now scales against the URDF effort ceiling. Watchdog timing, fixture
rotation and startup tracking tolerances are separate operational checks, not
URDF joint limits.

Startup accepts a measured pose outside the chirp envelope if it is inside these
hardware bounds. All joints move with a zero-feedforward, three-second quintic
ramp to ``home``: hip 0, thigh 0.8, calf -1.5 radians on each leg (the nominal
standing configuration, with the torso still fixed in air). After one second of
settling, every measured joint must be within ``startup_position_tolerance_rad``
(default 0.15 radians) of home before excitation starts. Otherwise the session
aborts and sends passive stop. This check runs before each trial's excitation;
startup/settling commands remain in the recording for timestamped replay.
The existing return to the measured session starting pose and the chirp amplitudes
are unchanged. Recordings made with the older bounds have a different compatibility
contract and must not be silently combined with this configuration.

1. Bolt/clamp the torso rigidly to a suitable fixture. A loose suspension that
   allows swinging invalidates fixed-base replay. Keep a physical power-cut
   available; software/DDS watchdogs cannot guarantee safety on OS/network failure.
2. Verify motor mapping/sign, fixture orientation and clearance throughout the
   ENTIRE combined trajectory, including startup/return, settling and passive
   shutdown. Underbody support is allowed only outside the full limb swept volume;
   it must not obstruct or contact any moving limb, including a freely dropping leg. Joint bounds do not
   prove foot/limb self-clearance. Replay has no ground and disables self-contact;
   recordings with any fixture/limb/ground contact are out of scope.
3. Start with small amplitudes and selected joints; then coordinated phases and
   varied bandwidth/amplitude, both motion directions, temperatures and voltages.
   Record repeated independent sessions. Every session must include all FOUR
   gain/excitation configurations below, with stabilizing PD active throughout.
   Automatic session allocation supplies consecutive schedule indices.
   Single-trial collection remains a diagnostic tool,
   and cannot alone form a Stage-1 split.
4. Preview with default dry-run, then IsaacLab. Commands use quintic startup,
   excitation envelope and return to the measured starting pose. Selected-joint
   excitation still brings every joint to the configured safe home pose first.
   The session uses one transport/publisher/watchdog; it does not passively stop
   between trials. Gains switch at a zero-FF, held-position boundary after return
   and final settling, with the next packet checked against its known profile
   and predicted effort. Only final completion or a fault sends passive stop.
5. For a separately authorized future hardware session, set the serial, fixture
   confirmation, interface and stop-file path. Keep an operator at the physical
   stop. An independent watchdog checks fresh state, command-production and
   publication timestamps, finite q/dq, fixture rotation, position/speed, predicted
   PD+FF torque and asynchronous logging progress. The publisher also checks
   safety immediately before transmission. Any error
   latches zero-effort stop and retains a partial JSONL journal, not a fit-ready
   recording. Stop packets release motor torque; the rigid fixture must carry
   the torso and allow passive leg motion. Never use this shutdown on a standing
   unsupported robot.

The low-pass filter is an EMA updated only at command rate, initialized from
measured q. Default alpha=1 matches the inspected deployment's lack of filtering.
The Go2 watchdog allows 150 ms without fresh state, 250 ms without command
production/publication, and 500 ms without logging progress. These are adjustable
operational timeouts, not PACE-derived or hard-real-time guarantees. They tolerate
more Jetson scheduling jitter than the previous 50/80/100 ms limits, at the cost of
later stale-data/stall detection. Command updates remain nominally 20 ms and DDS
publication 2 ms; widening a watchdog does not improve the achieved sample rate.
The recording validator uses the same state/publication gap limits. Keep the
recorded timing diagnostics when assessing data quality for offline fitting.

Trajectory generation runs in the calling thread. DDS publication, disk logging
and watchdog checks run in separate ``sysid-publisher``, ``sysid-journal`` and
``sysid-watchdog`` threads; emergency shutdown is dispatched in ``sysid-stop``.
The bounded logging queue avoids waiting for disk in the command path. These
Python threads still share the GIL. Collection runs cyclic garbage collection
before opening DDS, defers automatic cyclic GC during the active loop, and
restores the caller's GC setting after shutdown on both success and failure.
Reference counting remains active; cyclic garbage can accumulate until shutdown.
This avoids long scans of growing recording buffers during motion but does not
guarantee real-time scheduling. Gains/limits are resolved once per guard/processor
and FF interpolation shares one time-grid lookup across joints; these changes
preserve the existing numerical checks and trajectory specification.

Desired velocity remains zero, even for a moving target (do not substitute the
trajectory derivative). Publication repeats processed commands at its own rate.
Safety rejection precedes serialization; float32 transport fields are read back
and logged in canonical units only after successful publication. DDS acceptance
is not firmware acknowledgement. State timestamps are host receive time and
command timestamps are host dispatch time on one monotonic clock. Effective
identified delay includes transport/firmware and state-receipt latency; it is not
an independent estimate of firmware latency.

Four-condition session protocol
-------------------------------

``sysid/configs/go2_paired.json`` is now a version-2 protocol, selected by
``default_protocol`` in the Go2 config. A normal ``collect`` invocation without
``--trial`` runs a complete session. One matched coordinated chirp block expands
into four separate recordings:

===================  ========  ========  =================  ====================
Gain profile         Kp        Kd        Excitation         Feedforward
===================  ========  ========  =================  ====================
reference_20         20        0.5       position_only      exactly zero
reference_20         20        0.5       position_ff        independent bounded FF
deployment_30        30        0.75      position_only      exactly zero
deployment_30        30        0.75      position_ff        independent bounded FF
===================  ========  ========  =================  ====================

Kp units are Nm/rad and Kd units Nm s/rad. Each ``pairs`` entry defines a matched
waveform block: ID, sine/chirp kind, optional selected joint names (omitted =
coordinated excitation), optional operating condition, position settings and FF
settings. Expansion crosses its specification with declared ``gain_profiles`` and
both modes. Trial IDs are ``ID-PROFILE-MODE``. To add individual-joint excitation,
add a block with ``joints`` listing configured names; that block also expands
across all four conditions. No anatomy or joint-count assumptions enter scheduling.

All four trials share the same position settings. Both FF trials share their
independently generated, reproducible FF waveform/seed, so changing PD gains does
not change the intended excitation. Gains remain constant within each trial.
The session's initial measured q anchors startup and return targets continuously
between trials; each replay still initializes from its own measured initial q/dq.

Normal collection allocates ``--session`` and ``--session-index`` automatically.
The default Go2 protocol now uses ``order="random"`` and ``order_seed=2302``.
Each session shuffles the four gain/excitation combinations without replacement;
every combination still appears exactly once per waveform block. A dedicated
PCG64 generator is seeded through NumPy SeedSequence with ``[order_seed,
session_index]``. Order is reproducible for a session, including previews and
concurrent allocation; the final reserved index determines the actual order.
Metadata records the method, seed, RNG, index, ordinal and complete condition
order. This RNG is independent of the feedforward waveform seed and does not
change gains, waveforms, or durations. Random orders can repeat by chance and do
not guarantee balance across a short sequence of sessions. Keep the same protocol
seed and dataset root to reproduce the sequence; no CLI changes are needed.

For deterministic counterbalancing, use ``order="williams"`` and omit
``order_seed`` in a protocol copy. For indices 0,1,2,3,
the Williams design uses orders [0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1], with
conditions numbered by the protocol's profile order and position_only/position_ff.
Across this four-session cycle, each condition occupies every ordinal position
and every directed adjacent pair occurs once. Continue with index 4 (cycle repeats),
5, etc. automatically; do not reset the counter for every new session. Metadata records the index,
ordinal position and full condition order. Prefer complete cycles when practical.
The scheduler supports other configured condition counts without robot assumptions.

Position settings may override f0/f1 (Hz), duration/ramp_s/settle_s (seconds),
amplitude (rad per joint) and phase (rad per joint). Each trial smoothly approaches
home from measured q, settles, ramps excitation on/off, settles, and smoothly
returns to the session's initial target, then settles again with PD active.
The default active excitation is **30 seconds** in both ``go2.json`` and
``go2_paired.json``. Startup and return remain 3 seconds each, and the three
settling intervals remain 1 second each: **39 seconds per trial**, approximately
**156 seconds (2 minutes 36 seconds) per four-trial session**, plus command-history
initialization, transport setup and saving. The excitation envelope is included
within those 30 active seconds. Twelve sessions total about **31 minutes 12
seconds of scheduled motion/settling**, before setup, inspections and breaks.
Preview reports the exact synthetic timestamp span (39.044 seconds per default
trial including delay history); hardware prehistory is currently 0.060 seconds.
Protocol overrides still take precedence over the base configuration's duration.
Fixture restraint is required through all stages.
FF independently specifies amplitude (Nm), f0/f1 (Hz), phase (rad), seed and
slew_limit (Nm/s); scalars broadcast to the configured joint count. Seeded phase
is independent of the position waveform. An envelope-weighted DC component is
removed before scaling the whole waveform to its amplitude AND slew limits.
Linear interpolation preserves a zero continuous torque integral and zero
endpoints. Choose active duration as an integer multiple of command_dt for
zero-mean ideal update holds. Real scheduling/publication jitter can perturb the
transmitted mean; preview reports the ideal publication integral and hardware
records the actual published integral. Replay always uses those actual packets.

Each recording includes the full protocol/hash, resolved trial specification,
gain profile and resolved gain arrays, mode, pair ID, counterbalance schedule,
seed, realized FF phases/scales/grid and startup target q. FF is
not proportional to the position wave, and changing position frequency/phase
leaves the FF realization unchanged. Position-only trials contain exactly zero
FF. Within a gain profile, known PD gains remain identical in both modes.

Recording schema v3
-------------------

NPZ contains JSON ``metadata`` and numeric arrays, never pickled data:

* ``state_t`` [S], ``state_seq`` [S], measured ``q``/``dq`` [S,J].
* ``command_t`` [C], publication ``command_seq`` [C], producer
  ``command_update_seq`` [C], producer ``command_update_t`` and DDS
  ``command_write_end_t`` timestamps [C], actual ``q_des``, ``dq_des``, ``kp``, ``kd``,
  ``tau_ff`` [C,J]. State and command lengths need not match.
* Available source tick, base quaternion/gyro/acceleration, temperatures,
  voltage and estimated torque are independent state-stream telemetry.
* Metadata preserves serial/session/trial, source label, joint order, complete
  config/hash, separate compatibility contract/hash (including asset SHA256),
  model version, units, timing/filter conventions, fixture orientation, complete
  trial specification, gain profile, expected gains, excitation mode and schedule,
  operating condition, dropped-sequence counts,
  duplicate/tick-gap/publication diagnostics.

Recording config hashes are checked against their own immutable embedded config,
not the fitting trial configuration. Excitation bandwidth/amplitude/phase, FF
settings, active declared gain profile, parameter priors, objective weights and
logging settings may differ. The header, trial specification, embedded config and
ALL actual transmitted Kp/Kd samples are checked against the analysis config's
registry for that profile. Editing a profile definition under the same name is
rejected when its gains disagree with a recording. Profile arrays follow the
configured joint order, with explicit stream permutation by joint names.
Robot identity, units, canonical ordering/mapping, assets, command convention,
filtering, timing, fixture declaration and limits must remain compatible. Stream
joint order may be permuted explicitly by names; its joint set must match exactly.
Fitting configuration, objective and input-file hashes remain pinned for resume.
Older artifacts that lack declared profile metadata cannot be silently treated
as four-condition data. Original files/hashes remain untouched; this change does
not automatically rewrite or relabel legacy recordings.

A bounded queue hands copied callback/publication packets to a daemon JSONL
writer. Only that writer opens/writes/flushes/closes the journal; no disk operation
holds the shared state/command lock. The writer batches at most 64 packets with
up to 10 ms of intentional batching latency (less for shorter configured timeouts),
then serializes, writes and flushes once per batch. Original packet order and
timestamps are preserved. The oldest unwritten packet remains watchdog-visible
throughout all stages; batching does not reset its timeout. Timeout messages report
queue depth, writer stage and progress, and successful NPZ metadata includes
batch counts and maximum enqueue-to-flush age. A process crash can lose an
unflushed batch; partial journals remain invalid for fitting.
Queue overflow, write failure, blocked writes
or drain timeout invalidate the entire session and latch stop. The watchdog dispatches stop
independently of disk, trajectory production and DDS publication. Shutdown joins
are bounded; a blocked OS/transport still requires the physical power cut.
Metadata journals are marked ``fit_ready=false`` throughout, including complete
trials. They preserve raw zero-effort stop packets when logging remains healthy.
One shared journal (named after the first scheduled output) retains all session
packets plus per-trial specifications. Publications carry trial indices and gain
profiles. Each NPZ segment starts with its own actual new-profile command
prehistory, and only states with sufficient prehistory are scored. Every segment
is validated before any fit-ready NPZ is written. Only fully drained, fault-free
streams become validated output. Complete NPZ output
is exclusive-create. Partial journals require manual investigation and are never
automatically converted into fit data. Old CSV files lack the required timestamps,
velocities, gain and publication history and are deliberately not auto-imported.

Prehistory must cover the maximum configured delay before the first scored state.
The first replay state is measured q/dq at its true timestamp. No row index is
used as time. Duplicate/nonmonotonic timestamps, missing identities, unknown joint
sets, nonfinite data, stale state/command gaps, missing publication packets, gain/convention mismatch and insufficient
command prehistory fail clearly. State sequence gaps are counted; timestamps, not
sequence numbering, drive integration. Preserve the untouched original recordings.

IsaacLab semantics and timing
----------------------------

Requires Isaac Sim >=5 with IsaacLab native joint-friction methods. The active
host Python lacks IsaacLab, but the local existing 5.1 container is usable. The
adapter launches AppLauncher before Kit imports and explicitly enables the URDF
importer. Local IsaacLab source is newer than its 5.1 importer; a narrow converter
subclass sets supported options explicitly. It imports nominal inertia tensors,
merges fixed links WITHOUT ignoring their inertia, and checks total imported mass
against the URDF. This prevents massless sensor links acquiring auto-generated
masses. Unsupported importer settings fail; installed libraries are not patched.

Native parameter mapping (all revolute joints):

=================  ============  ===============================================
Parameter          Unit          Backend meaning
=================  ============  ===============================================
armature           kg m^2        Reflected joint inertia, write_joint_armature
physical damping   Nm s/rad       Native viscous friction; NOT drive damping/Kd
friction           Nm            Equal native static/dynamic Coulomb effort
command delay      s             Causal delay of all published packet fields
encoder bias       rad           q_physical = q_encoder + bias
=================  ============  ===============================================

``write_joint_friction_coefficient_to_sim`` atomically sets static, dynamic and
viscous friction in the Sim >=5 API. Older PhysX friction is load-dependent and
dimensionless, and older viscous setters may merely warn and return: these
mappings are rejected. Ground friction is unrelated. ``write_joint_stiffness``
and ``write_joint_damping`` are both set to zero; explicit encoder-frame PD is
computed once and clipped using the same DC motor torque-speed envelope as the
repository Go2 actuator config. Native PhysX passive losses act once. Armature
and passive friction are not fitted by varying controller gains or link inertias.
Native PhysX property readback (not just IsaacLab cache values) and API audit accompany the simulator smoke result.

At reset: physical q=measured encoder q+bias, dq=measured dq, root orientation is
the recorded fixed-base WXYZ quaternion. PD feedback and reported simulated q use
physical q-bias. Delay histories use actual logged prehistory, not zero commands.
Already filtered published targets are never filtered again during replay.

Physics dt defaults to 2 ms, command updates to 20 ms, publication to 2 ms.
At physics time t, each joint selects the latest publication at or before t-delay.
A command edge between steps takes effect at the next physics step: causal
quantization is less than one dt; delay resolution is consequently step-limited.
Delay is exported in seconds, never in policy steps. Simulated observations are
interpolated onto measured state timestamps; command holds are not interpolated.
No cross-correlation realignment, initial pose reset or timestamp origin shift is
used to improve the loss. Timing-mismatch lags are reported separately only. A positive lag means looking
further ahead in the simulated velocity trace to match the measured trace; it
is a diagnostic, not a replacement for the fitted command delay.

The objective is the integral of summed squared encoder-position errors divided
by trial duration, as PACE's position objective generalized to irregular timestamps.
Trials are equally averaged WITHIN each gain-profile × excitation-mode cell,
then the cell means are combined using the product of positive ``mode_weights``
and ``gain_profile_weights`` (all default to 1). Thus all four cells have equal
influence regardless of unequal counts or repeated trials. One shared physical
parameter vector fits all four jointly for each physical robot. Every replay
uses actual recorded gains/commands/timestamps, its measured initial q/dq and
fixed-base orientation; gains and nominal link inertias are never fitted. Optional
``--velocity-weight w --velocity-scale s`` adds w*sum(MSE_dq/s^2); defaults are
w=0, s=1 rad/s. Always report position RMSE (rad) and velocity RMSE (rad/s)
separately and by mode. This velocity term and within-cell trial aggregation are explicit extensions
to PACE. Use identical objective settings for fit and bootstrap.

Splitting, reproducibility and uncertainty
-----------------------------------------

Create the immutable manifest BEFORE fitting. Default splitting is complete
sessions; trial-level splitting is rejected. Every session and every split must
contain all four gain/mode cells, and every declared waveform block must be complete. The manifest reserves at least one group each for validation and
untouched final test, rejects duplicate trial identities and mixed robot serials,
and hashes every recording. Fitting opens only fit recordings; selection opens
only validation, and final test is read only after a model has been frozen.

Incomplete datasets require ``--allow-incomplete`` explicitly at EACH of split,
fit, bootstrap, freeze and validate. The API defaults are also strict. Overrides
emit warnings, retain required/observed/missing coverage by session, block and
split, and mark frozen/exported results INCOMPLETE. Missing conditions are not
imputed or counted as validated; objective weights are renormalized over observed
cells. Incomplete evidence cannot pass the uncertainty sufficiency gate. Manifest
coverage is recomputed and checked on load; the manifest does not silently
authorize later commands. Single-trial replay/plot remain diagnostic operations.

Bounded normalized CMA-ES uses cmaes 0.12.0, parallel articulation candidates and
serial complete trials. Defaults now match the reviewed PACE implementation:
4,096 candidates/articulations, 200 generations, normalized initial mean zero,
sigma 0.5, seed 0 and relative population-score spread epsilon 0.01. These values
come from the pinned upstream environment configuration and optimizer, not an
assumption that the paper's runtime transfers to this dataset. Each candidate is
ONE physical model evaluated across all fit trials and all four conditions;
4,096 does not mean 4,096 independent experiments. Configured parameter sharing
is retained. Gains and nominal link inertias remain fixed known inputs.

As in PACE, residuals accumulate during parallel simulation. The new scorer
retains two physics snapshots and per-candidate/per-joint sums on the GPU rather
than copying every physics step to the CPU or saving the whole population's
trajectories. Timestamped command holds, measured q/dq initialization, bias signs,
condition balancing and irregular-time quadrature remain intact. Unlike PACE's
uniform sample average, this preserves the measured timestamp integral. Optional
normalized velocity residuals still default to zero weight. Only the evaluated
best candidate is replayed for trajectory export, with its score checked against
the optimization score; an unevaluated CMA mean is never exported as the winner.

``--epsilon 0`` disables PACE's early stop. Otherwise a generation whose
(max_score-min_score)/min_score is below epsilon ends the run (a 1e-15 denominator
floor defines the perfect-zero case). This is a search stop, not an uncertainty
claim. A spread-stopped run remains stopped on resume; choose epsilon zero from
the start if a longer fixed-budget convergence study is needed. Default fit and
bootstrap budgets can be expensive for many full-length trials. Use an explicit
smaller ``--population`` for resource-limited experiments; the value also sets
the number of parallel articulations. No automatic reduction silently changes
the search settings.

Every completed generation checkpoints the optimizer, its separately preserved
RNG, Python/NumPy/Torch/CUDA RNGs, scores, progress and evaluated champions.
Trajectory arrays are exported once at completion, not stored in every checkpoint.
Provenance includes full config, split/data hashes, implementation/assets/mesh
hashes, package versions and loaded IsaacLab source hashes. Resume rejects
provenance/objective changes. Generations are a total target: resuming a
budget-limited 200-generation run with --generations 400 runs 200 more.
Checkpoints are trusted local pickle files; do not load an untrusted checkpoint.
Exact GPU bitwise reproducibility is not promised across hardware/PhysX versions.

Persistent diagnostics are written inside the fit directory:

* ``fit.log``: UTC-stamped trial/time progress, generation statistics, best
  parameters, completion and interruption messages; appended on resume.
* ``progress.jsonl``: one row per completed generation, including min/mean/max
  score, best score, relative spread, elapsed time and parameter summaries.
* ``fit.json``: atomic current result/provenance snapshot after each generation.
  ``trajectory_export=pending`` means the best trajectory has not yet been
  regenerated; ``complete`` confirms the matching export exists.
* ``tensorboard/``: live score scalars, best parameters and search-population
  histograms. Install the sysid extra for TensorBoard, or explicitly disable it
  with ``--no-tensorboard``. Missing TensorBoard warns and keeps text/JSON logging.
* ``--save-optimization-process`` additionally writes each generation's actual
  physical/normalized candidates and scores to ``generations/000001.npz`` etc.
  Search histograms/covariance are never interpreted as physical uncertainty.

JSON progress is rebuilt from the authoritative checkpoint on resume, preventing
duplicate generations after an interrupted write. Monitor with, for example::

    tail -f results/fit/fit.log
    tensorboard --logdir results/fit/tensorboard

The importer can generate dangling references for merged fixed links without
visual geometry. During conversion only, ``omni.usd`` warnings are muted (errors
remain visible); the missing visual references are then removed from generated
USD layers before cloning. The prior channel level is restored before simulation.
Physics layers and valid visual references are unchanged. This addresses the
repeated unresolved-visual-reference startup warnings without globally hiding
simulator warnings/errors.

Bootstrap resamples whole fit sessions (including all four gain/mode cells) WITH replacement and runs a new
complete fit for every sample. It records group draws, seeds and optimizer
provenance, and separately refits each operating-condition subset. Compare those
condition estimates and held-out errors. One session is not sufficient for
session uncertainty; more optimizer seeds cannot repair this. Use at least five
independent fit groups and at least twenty bootstrap refits for even the basic
evidence gate (these counts are not a statistical coverage guarantee).
Every fit/refit reports minimum-budget, recent relative improvement and positive
CMA function/step-size termination diagnostics; divergence termination is not
convergence. Diagnostics inspect a copy so eigendecomposition cannot change
checkpoint/resume behavior. Default gate: >=30 generations, last 10 generations
improve <=0.001 relatively, and positive optimizer termination. Budget-limited
refits are explicitly unresolved search error, not experimental variability.
Resume them with a larger total generation target before interpreting their
spread. Even this local convergence assessment cannot certify a global optimum;
condition refits and the main fit must also pass before the evidence gate opens.

Finite differences build a residual sensitivity Jacobian in normalized parameter
coordinates; delay perturbations span at least one physics step. Singular values,
right singular vectors, weak rank, residual-column cosines and boundary hits expose
weak identifiability and tradeoffs. Freeze also evaluates whole-vector profiles
along these directions toward the prior boundaries. Validation selects an evaluated
vector from generation champions, nominal, bootstrap/condition refits and profiles.
The plausible ensemble retains full vectors passing declared fit/validation score
tolerances. There is NO exemption for the validation winner. Nominal selection
occurs only within the intersection. An empty intersection fails explicitly;
no frozen model is written. Investigate inconsistent fit/validation evidence or
revise predeclared criteria in a new experiment before opening final test.
This is a practical model-plausibility set, not a Bayesian posterior or confidence
region. Repeated optimizer seeds/covariance are never labelled parameter uncertainty.

The sampler chooses COMPLETE ensemble rows, preserving correlations. It does not
sample marginal bounds independently. Marginal bounds remain the full configured
prior, even when the finite ensemble is narrower. Insufficient sessions, bootstrap
replicates, optimizer convergence, rank, boundary behavior or ensemble diversity keeps an explicit
``insufficient evidence`` label; the sampler then requires exploratory opt-in.
Finite profiles can still miss nonlinear/disconnected plausible regions. Gather
more excitation/operating-condition evidence instead of claiming narrow bounds.

Freeze saves an integrity-hashed model and its matching evaluated validation
trajectories. BOTH identified nominal and entire ensemble are frozen before test.
Final test compares the original nominal, identified nominal and EVERY frozen
ensemble member per joint/trial/session/operating-condition/gain/mode, with
position/velocity RMSE and timing-mismatch diagnostics. Condition-balanced
aggregate summaries use the same weights as fitting. ``grouped_metrics`` includes
``gain_excitation`` (all four cells), ``gain_profile``, ``excitation_mode`` and a
prominent ``deployment`` entry for 30/0.75; missing deployment data are flagged.
Inspect that deployment section as well as the overall aggregate. Ensemble predictive 5–95% ranges and sample coverage are empirical,
uncalibrated diagnostics. Test results never select or prune members. Export
includes complete vectors, their empirical covariance/correlation (null for
constant coordinates), provenance, evidence status, tested conditions, SI units,
simulator mappings, metrics, empirical bounds AND separate unchanged prior bounds.
Empirical bounds are not confidence intervals. Synthetic data never establish
hardware validation.
Final-test reports cannot overwrite an existing report. The software cannot stop
an operator repeatedly creating new directories to tune on test results; doing so
invalidates the experimental protocol. Export includes both the immutable model
and matching final-test report, but does not manufacture a binary validation claim.

Commands
--------

From the repository root, Python >=3.10 (tested host 3.11), install the optional
optimizer dependencies into your chosen environment::

    python -m pip install -e '.[sysid]'
    python -m sysid --help
    python legged_gym/scripts/sysid/run_go2_sysid.py --help

Reusable basic command (default dry-run; exactly one four-condition session per
invocation)::

    python -m sysid collect --out /tmp/go2-stage1

Run that identical command again for the next independent session. No session name
or index needs editing. To collect 12 synthetic sessions, invoke it 12 times::

    for run in $(seq 1 12); do
      python -m sysid collect --out /tmp/go2-stage1 || break
    done

This is twelve separate invocations, each producing four recordings. It is not a
hardware unattended-motion procedure: independently verify the fixture, clearance,
operator stop and robot condition before every authorized physical session.
The command prints the resolved session ID, index, ordered trial IDs and output
directory before collection starts. Default directories are ``session_0000``,
``session_0001``, etc. beneath::

    DATASET_ROOT/SOURCE/robot_ROBOT-SLUG-SHA256/session_NNNN/

``SOURCE`` is ``dry-run``, ``isaaclab`` or ``hardware``. The robot namespace uses a
readable sanitized identity plus its full SHA256, so distinct physical identities
cannot accidentally share a counter through filename sanitization. The exact
counter/status ledger is ``DATASET_ROOT/SOURCE/robot_ROBOT-SLUG-SHA256/.sessions.json``;
``.sessions.lock`` in that directory serializes allocations and status updates.
Keep the dataset root and ``--robot-id`` unchanged across repeated sessions of the
same physical robot. Dry-run and IsaacLab datasets each have their own counters;
neither advances the hardware index. Recordings retain session ID/index, the full
resolved condition schedule and a reference to this ledger in their metadata.

The ledger records ``reserved``, ``completed`` or ``aborted`` for each invocation.
An index is durably reserved before recording or transport begins and is never
recycled, even if collection fails or is interrupted. Ctrl-C and handled failures
record ``aborted``; a killed process, power loss or unavailable disk can leave
``reserved``, which means incomplete, never successful. Retain partial data for
diagnosis and exclude the entire incomplete session from fitting. Do not delete
or reset counters to fill gaps. Use a local POSIX filesystem supporting ``flock``,
atomic rename and fsync; network/object-store mounts are not supported for
allocation. Concurrent processes get distinct indices/directories, but this is
not authorization to control the same physical robot concurrently.

Argument, waveform/recording preflight and hardware authorization checks precede
reservation. Preview/help do not consume indices; a preview's proposed index is
nonbinding because another process may reserve it afterward. Preview and IsaacLab
collection commands::

    python -m sysid collect --out /tmp/go2-stage1 --preview
    python -m sysid collect --mode isaaclab --robot-id synthetic \
      --out /tmp/go2-stage1
    python -m sysid collect --protocol sysid/configs/go2_paired.json \
      --out /tmp/go2-stage1 --preview

To retain the original explicit layout, supply **both** overrides. In this mode
``--out`` is the session directory itself, the automatic counter is untouched,
and completion/abort status is stored in ``--out/session_status.json``::

    python -m sysid collect --session operator-session-07 --session-index 7 \
      --out /tmp/explicit-session-07

Use fresh IDs, correct counterbalance indices and new directories when operating
manually; repeated explicit outputs are rejected. Supplying just one override
is rejected before reservation to avoid silently mixing manual and automatic
identity schemes. Both ``legged_gym/scripts/sysid/run_go2_sysid.py`` and the
existing ``scripts/run_sysid_isaaclab.sh`` wrapper forward to this same CLI and
inherit automatic allocation; neither runs extra sessions.

A single diagnostic trial must be requested explicitly. This is not a complete
Stage-1 dataset::

    python -m sysid collect --trial diagnostic --gain-profile deployment_30 \
      --session diagnostic --joints FR_thigh_joint --kind sine \
      --out /tmp/go2-diagnostic.npz

Preview writes ``preview.json`` with resolved specifications, duration, q ranges,
FF peaks and ideal published torque integrals. It never opens a transport, even
if ``--mode hardware`` is supplied. Protocol collection writes separate NPZ files
for each paired trial under the resolved session directory. Edit a copy of the
protocol for different bandwidth, amplitude, phases, seeds or joint selections; keep the robot/controller
contract fixed. Preview every changed protocol and inspect clearance separately.

Future hardware procedure (NOT executed or hardware-validated here)::

    python -m sysid collect --mode hardware --enable-hardware \
      --protocol sysid/configs/go2_paired.json \
      --fixture-confirmed --interface eth0 --robot-id GO2-SERIAL-REPLACE \
      --condition cold-28V \
      --estop-file /tmp/go2-sysid-stop --out data/go2-stage1
    # In another terminal, touch /tmp/go2-sysid-stop to latch a stop.

Repeat independently across sessions/conditions. Put paths to only one physical
robot's complete recordings in a split manifest; do not fit dry-run fixtures as
physical evidence::

    python -m sysid split \
      data/go2-stage1/hardware/robot_GO2-SERIAL-REPLACE-*/session_*/*.npz \
      --out results/split.json --seed 17
    python -m sysid fit --manifest results/split.json --out results/fit \
      --population 4096 --generations 200 --seed 0
    python -m sysid fit --manifest results/split.json --out results/fit \
      --population 4096 --generations 400 --seed 0 --resume
    python -m sysid bootstrap --manifest results/split.json --out results/bootstrap \
      --population 4096 --generations 200 --repeats 20 --seed 31
    python -m sysid bootstrap --manifest results/split.json --out results/bootstrap \
      --population 4096 --generations 400 --repeats 20 --seed 31 --resume
    python -m sysid freeze --manifest results/split.json --fit-dir results/fit \
      --bootstrap results/bootstrap/bootstrap.json --out results/model.json \
      --tolerance 0.25 --absolute-tolerance 0.00001
    python -m sysid validate --manifest results/split.json --model results/model.json \
      --out results/final_test.json
    python -m sysid export --model results/model.json --report results/final_test.json \
      --out results/export.json
    python -m sysid replay --recording data/go2-stage1/hardware/robot_GO2-SERIAL-REPLACE-*/session_0000/coordinated-deployment_30-position_ff.npz \
      --model results/model.json --out results/replay.npz
    python -m sysid plot --recording data/go2-stage1/hardware/robot_GO2-SERIAL-REPLACE-*/session_0000/coordinated-deployment_30-position_ff.npz \
      --trajectory results/replay.npz --out results/plots

Pass ``--config my_config.json`` BEFORE the subcommand for another configuration.
Choose plausibility tolerances before viewing final test. Plotting accepts explicit
single-recording ``replay`` outputs; frozen multi-trial arrays carry numbered keys.

The optional existing-container launcher sets writable Kit caches and needs an
image with the repository's IsaacLab dependencies and cmaes installed (or set
``SYSID_DEPENDENCIES`` to a host directory containing the cmaes package).
The launcher preloads its bundled libstdc++ to satisfy the installed Matplotlib
ABI. Kit fast shutdown is called only on success; failures flush their traceback
and exit nonzero explicitly, since graceful extension teardown can crash and
fast shutdown in a finally block can hide Python failures::

    export ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif
    bash scripts/run_sysid_isaaclab.sh smoke --population 4 --out /tmp/sysid-smoke-new

The smoke command uses five short synthetic Go2 sessions with BOTH profiles and
BOTH modes (twenty trials), using the same counterbalanced protocol expansion.
Recordings are generated from known passive parameters/delay with measured nonzero
initial velocities. The check uses a four-candidate CMA-ES population, bootstrap/condition refits,
validation selection, diagnostics/profiles and final testing of the nominal AND
ensemble. This tiny optimization budget tests execution, not recovery accuracy
or uncertainty coverage; it must retain an insufficient-evidence label. It runs no hardware
and no RL. It creates its short-duration config alongside results. This command
must fail clearly when IsaacLab is unavailable; no other simulator is substituted.

Prepared imported hardware dataset
----------------------------------

The local ``sysid/data/go2_sysid_sessions_no_journals_20261209_062802`` import
contains 64 recordings for ``unitre go2 edu 02`` from 16 completed sessions.
Four aborted sessions in its ledger are excluded. The prepared experiment lives
at ``sysid/data/fitting/unitre_go2_edu_02`` (the entire ``sysid/data/`` tree,
including archives, configurations, manifests and results, is ignored by Git).
Its ``config.json`` preserves the first recording's embedded configuration;
collection limits and watchdog settings differ from the repository defaults.
Do not substitute the default config or rewrite the original recordings.

The immutable ``split.json`` uses seed 17 and complete sessions: 10 fit sessions
(40 trials), 3 validation sessions (12 trials), and 3 final-test sessions
(12 trials). All four gain/excitation conditions are present in every split.
``preflight.json`` records configuration/manifest/ledger provenance and coverage.
All recordings passed schema, config/asset compatibility, timing and gain checks;
this is data-integrity preflight, not identified-model validation.

The collector's ``excitation_center_offset`` is a trial trajectory setting,
excluded from the robot/model compatibility contract like amplitude and phase.
Its full embedded configuration remains hash-checked. Replay already uses actual
published q_des, so it must not add this offset to commands a second time.

From the repository root, start the offline fit on GPU 0::

    ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif \
      bash scripts/run_sysid_isaaclab.sh \
      --config sysid/data/fitting/unitre_go2_edu_02/config.json fit \
      --manifest sysid/data/fitting/unitre_go2_edu_02/split.json \
      --out sysid/data/fitting/unitre_go2_edu_02/fit_pace \
      --device cuda:0 --population 4096 --generations 200 --seed 0

The launcher binds the repository at both its host absolute path and
``/workspace/repo`` so manifest paths remain readable in the container. The
existing image contains IsaacLab 0.54.2 / IsaacSim 5.1.0; the existing default
``SYSID_DEPENDENCIES=/tmp/hcr-sysid-deps`` supplies cmaes 0.12.0. No policy,
hardware transport or RL task is launched. Fitting has not been started as part
of preparing this dataset. Two hundred generations is a maximum search budget,
not a convergence or uncertainty guarantee; epsilon may stop the search earlier.
Use the fresh ``fit_pace`` output directory: checkpoints from the earlier
16-candidate implementation cannot be resumed under changed code/settings.
Existing runs and results are not overwritten. Follow this run with::

    tail -f sysid/data/fitting/unitre_go2_edu_02/fit_pace/fit.log
    tensorboard --logdir sysid/data/fitting/unitre_go2_edu_02/fit_pace/tensorboard

For an interrupted run, repeat the same command with ``--resume``. To extend the
budget, also increase ``--generations`` (for example to 400); that value is the
total generation target, not an additional generation count. Keep config, split,
code and runtime fixed for reproducible checkpoint resume. Bootstrap, freeze,
final validation and export remain separate commands described above; pass this
experiment's ``--config`` and manifest to those stages, and reserve final-test
recordings for the frozen model and ensemble.


Eight-trial exploratory subset of the imported dataset
------------------------------------------------------

``sysid/data/fitting/unitre_go2_edu_02/split_8trials.json`` retains two complete
sessions from the original fit split: ``session_0011`` and ``session_0014``.
Selection uses NumPy default_rng seed 17, choosing two entries without replacement
from sorted original fitting session IDs. It does not use fit scores or held-out
measurements. Each gain/excitation condition has exactly two trials. All 12
validation and all 12 final-test manifest entries remain unchanged. The parent
manifest hash, selection method and excluded sessions are recorded in the subset
manifest; ``subset_8trials_preflight.json`` records the eight recording checks.
Raw recordings and the original split are unchanged.

Launch this as a NEW fit after stopping the old fit if it is still using the GPU::

    ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif \
      bash scripts/run_sysid_isaaclab.sh \
      --config sysid/data/fitting/unitre_go2_edu_02/config.json fit \
      --manifest sysid/data/fitting/unitre_go2_edu_02/split_8trials.json \
      --out sysid/data/fitting/unitre_go2_edu_02/fit_pace_8trials \
      --device cuda:0 --population 4096 --generations 200 --seed 0

The changed dataset cannot resume the original 40-trial checkpoint. Subsequent
bootstrap/freeze/validate stages must use this same subset manifest. TensorBoard
logs go to ``fit_pace_8trials/tensorboard`` and live progress to
``fit_pace_8trials/fit.log``. At the observed 65.6 seconds per trial, estimate
8.7 minutes per generation, subject to actual runtime variation. Two independent
fit sessions cannot satisfy the existing experimental-uncertainty evidence gate;
this subset is for faster exploratory fitting, not a sufficiently supported
narrow randomization distribution. The full dataset remains available.


Deployment-gain experiment (20 fitting trials)
----------------------------------------------

The prepared experiment under
``sysid/data/fitting/unitre_go2_edu_02/deployment_only/`` contains ``config.json``,
``split.json``, ``preflight.json`` and ``README.rst`` with exact launch/resume and
monitoring commands. It selects both excitation modes at Kp=30, Kd=0.75 from all
ten original fitting sessions: 20 trials, equally weighted across modes. It
retains the original held-out session assignments, selecting six deployment-gain
validation trials and six deployment-gain final-test trials. Original data and
four-condition manifests remain unchanged.

This explicit fit-only configuration declares only the deployment gain profile;
coverage is complete for its two excitation conditions, without relaxing the
standard four-condition default or command validation. The provided command uses
``--epsilon 0`` for the requested full 200-generation budget (approximately 70
hours at the previous measured throughput). Omitting that option at initial
launch restores PACE's default early stopping. Do not change it on resume. The
prepared run has not been launched. Its fitted-model evidence will apply only to
the tested deployment-gain in-air conditions. See the experiment README for
provenance, preflight checks and the unchanged uncertainty requirements.

Opt-in integration example
--------------------------

``sysid/training_example.py::IdentifiedActuation`` uses the SAME parameter
application and PD function as replay. To integrate in a future task, explicitly
replace its torque path with this helper, use zero-gain explicit effort actuators,
disable legacy passive-parameter randomizers, draw correlated model rows at reset,
initialize physical q/encoder bias and measured dq, seed histories, publish processed
commands at the configured publication rate, and call ``effort(t)`` each physics
step. Write those efforts to ``robot.set_joint_effort_target(..., joint_ids=ids)``.
Do not add the helper on top of another PD/DC actuator path. The example supports
full-batch resets; asynchronous reset cohorts need per-environment timestamp
histories. No RL environment or default training config imports this helper.

Checks and remaining limitations
--------------------------------

Run the focused suite with the sysid extra installed (or prefix the command with
``PYTHONPATH=/tmp/hcr-sysid-deps:.`` when using the temporary dependency directory)::

    python -m pytest -q tests/test_sysid.py tests/test_sysid_sessions.py

Session regressions cover both 30-second defaults and protocol overrides,
persistent/concurrent allocation, aborted and unfinished sessions, no overwrite,
preview/help, source/robot/dataset separation, explicit overrides, diagnostic
behavior, wrapper collection and schedule/metadata consistency. The existing tests
cover permutations/non-12 dimensions, timestamp holds,
delay prehistory, measured nonzero dq, bias signs, native parameter mappings,
controller saturation, checkpoint/RNG resume, split leakage, grouped uncertainty,
correlated sampling and hardware guards. Regressions include compatible trial
variations versus immutable contracts, independent zero-mean FF and slew limits,
mode weighting, paired session isolation, empty acceptance sets, frozen ensemble
testing, and fault injection for blocked/overflowing/failed logging, stale data,
stalled command production, failed/stalled transport and emergency stop. Parameter ordering is deterministic across sorted-JSON round trips. A subprocess
regression checks that simulated failures cannot be hidden by Kit shutdown.
Four-condition regressions verify balanced ordinal/carryover scheduling, matched
waveforms across profiles, per-trial gain validation and replay, nonuniform gains
under joint permutation, joint four-condition CMA resume, count-balanced metrics,
whole-session isolation, explicit incomplete-data reporting, and one persistent
PD-active hardware-session loop exercised only through an in-memory fake transport.
The tiny rotor test fixture checks only
orchestration and is not a substitute for IsaacLab. Exact results and runtime
versions are recorded in ``docs/sysid/validation.rst``.

Limitations: no physical data or hardware trials; SDK calls lack a hard real-time
execution guarantee; host arrival timestamps include measurement transport delay;
firmware filtering and saturation are only an effective model; the default safe
motion box cannot prove geometric clearance; fixed-base orientation assumes the
IMU frame matches the configured torso frame; equal static/dynamic friction is a
restricted model; URDF inertias are assumed nominal, not identified; quantized
delay can be weakly identifiable; ensemble coverage is not guaranteed; final-test
protocol discipline is partly organizational; no ground-contact fidelity claim.

Controlled replay at HardPACT numerical settings
------------------------------------------------

See ``docs/go2_sysid_offline_physics.rst`` for the fixed-vector 2/5 ms by 8/4 versus
4/0 solver experiment, its provenance controls, phase-specific diagnostics and
reproducible commands. This offline comparison does not modify training defaults
or rerun CMA-ES.

SysID-centered HardPACT training profile
----------------------------------------

The selectable Go2 joint-family profile, native physical mappings, engineering
+/-20% bounds, critic/checkpoint schema and no-training smoke commands are
specified in ``docs/go2_sysid_training_randomization.rst``. These margins are
not experimentally validated confidence intervals.
