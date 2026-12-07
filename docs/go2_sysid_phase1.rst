Go2 in-air system identification: Phase 1
========================================

Scope and status
----------------

This is a standalone, policy-free pipeline on ``go2_sys_id``, implemented over
reviewed ``rescaled_qp_exps`` commit ``e7f0dc3``. It collects fixed-torso Go2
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
``trajectory.py`` excitation and deployment processing; ``collection.py`` guards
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
small adapter. No other physical robot config or adapter is included. Fit every
physical robot serial separately. Different gain/filter/timing profiles require
a separate config and fit; known gains are checked against every recording.
The default bounds are broad engineering priors, not measured Go2 uncertainty.

Collection procedure
--------------------

1. Bolt/clamp the torso rigidly to a suitable fixture. A loose suspension that
   allows swinging invalidates fixed-base replay. Keep a physical power-cut
   available; software/DDS watchdogs cannot guarantee safety on OS/network failure.
2. Verify motor mapping/sign, fixture orientation and clearance throughout the
   ENTIRE combined trajectory, including startup/return. Joint bounds do not
   prove foot/limb self-clearance. Replay has no ground and disables self-contact;
   recordings with any fixture/limb/ground contact are out of scope.
3. Start with small amplitudes and selected joints; then coordinated phases and
   varied bandwidth/amplitude, both motion directions, temperatures and voltages.
   Record repeated independent sessions. Keep PD active for optional feedforward;
   the FF fraction is in [0,1] of configured per-joint limits, default zero.
4. Preview with default dry-run, then IsaacLab. Commands use quintic startup,
   excitation envelope and return to the measured starting pose. Selected-joint
   excitation still brings every joint to the configured safe home pose first.
5. For a separately authorized future hardware session, set the serial, fixture
   confirmation, interface and stop-file path. Keep an operator at the physical
   stop. A publisher thread independently checks fresh state and command-producer
   timestamps, finite q/dq, fixture rotation, position/speed and predicted PD+FF torque. Any error
   latches zero-effort stop and retains a partial JSONL journal, not a fit-ready
   recording. Stop packets release motor torque; the rigid fixture must carry
   the torso and allow passive leg motion. Never use this shutdown on a standing
   unsupported robot.

The low-pass filter is an EMA updated only at command rate, initialized from
measured q. Default alpha=1 matches the inspected deployment's lack of filtering.
Desired velocity remains zero, even for a moving target (do not substitute the
trajectory derivative). Publication repeats processed commands at its own rate.
Safety rejection precedes serialization; float32 transport fields are read back
and logged in canonical units only after successful publication. DDS acceptance
is not firmware acknowledgement. State timestamps are host receive time and
command timestamps are host dispatch time on one monotonic clock. Effective
identified delay includes transport/firmware and state-receipt latency; it is not
an independent estimate of firmware latency.

Recording schema v1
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
  config/hash, model version, units, timing/filter conventions, fixture orientation,
  condition, dropped-sequence counts, duplicate/tick-gap/publication diagnostics.

A flushed JSONL journal retains hardware metadata and actual callback/publication
packets during collection, including raw zero-effort stop packets and
partial/aborted sessions. Complete NPZ output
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
by trial duration, then equally averaged across complete trials, as PACE's
position objective generalized to irregular timestamps. Optional
``--velocity-weight w --velocity-scale s`` adds w*sum(MSE_dq/s^2); defaults are
w=0, s=1 rad/s. Always report position RMSE (rad) and velocity RMSE (rad/s)
separately. This velocity term and equal-trial aggregation are explicit extensions
to PACE. Use identical objective settings for fit and bootstrap.

Splitting, reproducibility and uncertainty
-----------------------------------------

Create the immutable manifest BEFORE fitting. Default splitting is complete
sessions; optional complete-trial splits are only appropriate when trials are
independent. The manifest reserves at least one group each for validation and
untouched final test, rejects duplicate trial identities and mixed robot serials,
and hashes every recording. Fitting opens only fit recordings; selection opens
only validation, and final test is read only after a model has been frozen.

Bounded normalized CMA-ES uses cmaes 0.12.0, parallel articulation candidates and
serial complete trials. Every generation checkpoint stores full optimizer state,
its separately preserved RNG, Python/NumPy/Torch/CUDA RNGs, progress, evaluated
champions and matching trajectories. Provenance includes full config, split/data
hashes, implementation/assets/mesh hashes, package versions and loaded IsaacLab
source hashes. Resume rejects provenance/objective changes. Generations are a
total target, so resuming from 10 with --generations 30 runs 20 more. Checkpoints
are trusted local pickle files; do not load an untrusted checkpoint. Exact GPU
bitwise reproducibility is not promised across hardware/PhysX versions.

Bootstrap resamples whole fit sessions/trials WITH replacement and runs a new
complete fit for every sample. It records group draws, seeds and optimizer
provenance, and separately refits each operating-condition subset. Compare those
condition estimates and held-out errors. One session is not sufficient for
session uncertainty; more optimizer seeds cannot repair this. Use at least five
independent fit groups and at least twenty bootstrap refits for even the basic
evidence gate (these counts are not a statistical coverage guarantee).

Finite differences build a residual sensitivity Jacobian in normalized parameter
coordinates; delay perturbations span at least one physics step. Singular values,
right singular vectors, weak rank, residual-column cosines and boundary hits expose
weak identifiability and tradeoffs. Freeze also evaluates whole-vector profiles
along these directions toward the prior boundaries. Validation selects an evaluated
vector from generation champions, nominal, bootstrap/condition refits and profiles.
The plausible ensemble retains full vectors passing declared fit/validation score
tolerances; the selected vector is retained even when those criteria disagree.
This is a practical model-plausibility set, not a Bayesian posterior or confidence
region. Repeated optimizer seeds/covariance are never labelled parameter uncertainty.

The sampler chooses COMPLETE ensemble rows, preserving correlations. It does not
sample marginal bounds independently. Marginal bounds remain the full configured
prior, even when the finite ensemble is narrower. Insufficient sessions, bootstrap
replicates, rank, boundary behavior or ensemble diversity keeps an explicit
``insufficient evidence`` label; the sampler then requires exploratory opt-in.
Finite profiles can still miss nonlinear/disconnected plausible regions. Gather
more excitation/operating-condition evidence instead of claiming narrow bounds.

Freeze saves an integrity-hashed model and its matching evaluated validation
trajectories. Final test compares original nominal vs frozen identified parameters
per joint/trial/condition, with timing-mismatch diagnostics and no refitting.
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

Default dry-run and an IsaacLab synthetic recording::

    python -m sysid collect --out /tmp/go2-dry.npz --session preview --trial chirp
    python -m sysid collect --mode isaaclab --out /tmp/go2-sim.npz \
      --robot-id synthetic --session sim1 --trial selected \
      --joints FR_hip_joint FR_thigh_joint --feedforward 0.2

Future hardware procedure (NOT executed or hardware-validated here)::

    python -m sysid collect --mode hardware --enable-hardware \
      --fixture-confirmed --interface eth0 --robot-id GO2-SERIAL-REPLACE \
      --session cold-session-01 --trial chirp-01 --condition cold-28V \
      --estop-file /tmp/go2-sysid-stop --out data/serial/cold01.npz
    # In another terminal, touch /tmp/go2-sysid-stop to latch a stop.

Repeat independently across sessions/conditions. Put paths to only one physical
robot's complete recordings in a split manifest; do not fit dry-run fixtures as
physical evidence::

    python -m sysid split data/serial/*.npz --out results/split.json --seed 17
    python -m sysid fit --manifest results/split.json --out results/fit \
      --population 16 --generations 30 --seed 3
    python -m sysid fit --manifest results/split.json --out results/fit \
      --population 16 --generations 60 --seed 3 --resume
    python -m sysid bootstrap --manifest results/split.json --out results/bootstrap \
      --population 16 --generations 60 --repeats 20 --seed 31
    python -m sysid freeze --manifest results/split.json --fit-dir results/fit \
      --bootstrap results/bootstrap/bootstrap.json --out results/model.json \
      --tolerance 0.25 --absolute-tolerance 0.00001
    python -m sysid validate --manifest results/split.json --model results/model.json \
      --out results/final_test.json
    python -m sysid export --model results/model.json --report results/final_test.json \
      --out results/export.json
    python -m sysid replay --recording data/serial/cold01.npz \
      --model results/model.json --out results/replay.npz
    python -m sysid plot --recording data/serial/cold01.npz \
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

The smoke command uses five short synthetic Go2 sessions, measured nonzero initial
velocities, a four-candidate CMA-ES population, bootstrap/condition refits,
validation selection, diagnostics/profiles and final test. It runs no hardware
and no RL. It creates its short-duration config alongside results. This command
must fail clearly when IsaacLab is unavailable; no other simulator is substituted.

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

Run ``PYTHONPATH=/tmp/hcr-sysid-deps:. python -m pytest -q tests/test_sysid.py``
when using the temporary dependency directory, or simply pytest with the sysid
extra installed. The tests cover permutations/non-12 dimensions, timestamp holds,
delay prehistory, measured nonzero dq, bias signs, native parameter mappings,
controller saturation, checkpoint/RNG resume, split leakage, grouped uncertainty,
correlated sampling and hardware guards. Parameter ordering is deterministic across sorted-JSON round trips. A subprocess
regression checks that simulated failures cannot be hidden by Kit shutdown.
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
