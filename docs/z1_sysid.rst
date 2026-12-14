Z1 collection and PACE fitting
==============================

Default session
---------------

Collection and fitting now match PACT's 20 ms command updates and 5 ms
publication/physics steps. Solver, torque, legacy-recording and firmware caveats
are documented in ``docs/b1z1_sysid_alignment.rst``.

Preview the actual paired position-command sequence without hardware::

    python legged_gym/scripts/sysid/preview_z1_sysid.py --fps 15 \
      --out analysis/z1_sysid_motion_preview

This CPU-only, 29.5-second kinematic video uses the Z1 asset and configured
six-joint excursions (waist +/-0.40 rad, shoulder/elbow +/-0.30 rad,
wrists +/-0.12 rad). Both conditions share position
targets; feedforward-induced deviations are not simulated. The arm base and
gripper are fixed. This is not a dynamics or hardware safety validation.
Optional dependencies match the B1 preview: pybullet 3.2.7, trimesh/pycollada,
Pillow, imageio and imageio-ffmpeg. Joint targets and provenance accompany the MP4.

``legged_gym/scripts/sysid/run_z1_sysid.py`` selects ``sysid/configs/z1.json``
and ``z1_paired.json``. Each session contains exactly two trials:

* Deployment PD gains with position excitation and zero feedforward torque.
* Identical gains/position excitation plus independent feedforward perturbations.

Each trial is **29.5 seconds including ramps and settling**: a 24-second chirp
(2-second amplitude fade-in, 20 seconds full amplitude, 2-second fade-out),
two separate 2-second startup/return ramps, and three 0.5-second holds.
Total scheduled session time is 59 seconds. Delay prehistory adds 50 ms per dry-run trial and at least 60 ms
per hardware trial; handshake/cleanup add wall time. The existing ledger
randomizes order reproducibly and retains failed/aborted sessions.

Canonical joints: waist, shoulder, elbow, wrist angle, forearm roll, wrist
rotation, mapped to SDK motor indices 0..5. The attached gripper is held at
0 rad with no payload, and is not fitted. Its measured position must remain
within 0.03 rad of the fixed model. A different gripper/tool needs a different
inertial contract. These are NOT spare B1 motor slots.

Known deployment gains snapshot local PACT arm settings:
Kp=[40,60,40,40,40,40] N m/rad; Kd=[0.8,1.4,0.8,0.8,0.8,0.8] N m s/rad.
Gripper gains are 40/0.8. No learned policy or inverse-dynamics FF is loaded.
Home=[0,1.48,-0.63,-0.84,0,1.57] rad. Chirp amplitudes are
[0.40,0.30,0.30,0.12,0.12,0.12] rad at the original 0.1--1.0 Hz.
Waist rotates about vertical (side-to-side); shoulder rotates about its local
y axis (up/down). Only waist excursion was increased for wider lateral motion.
The larger motion ranges approach Go2's angular excursions without equating
arm and leg mechanics. Excursions apply to both collection conditions; gains,
command/publication rates and feedforward frequency/amplitude settings are
unchanged. The feedforward waveform shares the longer active window and is
regenerated with its existing slew/zero-integral checks. Joint-limit checks alone do not
establish fixture/self-collision clearance or torque-driven tracking safety.
The FF chirp is bounded by 0.5 N m and 3 N m/s slew; zero-integral/slew
processing may reduce its peak. Inspect processed extrema in the preview.
These settings have not been commissioned on physical hardware.

SDK transport and safety
------------------------

Sources inspected:

* https://github.com/unitreerobotics/z1_sdk/tree/f1af2b42f2a39a5010946e049ad3fe324e2e6f06
  (arm_common.h, low-level examples, CtrlComponents).
* https://github.com/unitreerobotics/z1_controller/tree/639bb773bd11b0e8495faf40eadc9e8eb8bc8400
  (main.cpp, sim/IOROS.cpp and supplied x86_64 library).

The adapter targets the existing controller's SDK port: 127.0.0.1:8071, client
8072. Run on its host with ``--interface lo`` and exclusive SDK control.
It does not start the controller, stop services, move a B1, or send SDK packets
to motor port 8881. Configure the controller in SDK mode separately.

Stock Python SDK bindings omit gains and receive-success status. This adapter
encodes the same packed little-endian SDK packets directly with sockets/struct.
An independent C++ check against the pinned header verifies 147-byte commands,
208-byte states, offsets, LOWCMD=16 and byte-identical commands. The stale .pyi
enum is not used. Binary inspection confirms FE FF headers and LOWCMD forwarding
of commanded q/dq/tau/gains; no inverse-dynamics term is added by the adapter.

Legacy controller gain units are explicit: Kp_SI=25.6*KP_native and
Kd_SI=0.0128*KW_native, matching IOROS.cpp. Commands divide by these factors;
recordings retain float32-roundtripped SI gains for replay. Newer ROS/SI
interfaces are not interchangeable. **Verify the deployed controller/firmware
gain response before use**; physical calibration was not performed here.

Startup acknowledges PASSIVE then LOWCMD with zero commanded gains/efforts,
without calibration or automatic home motion. The common collector then checks
the measured initial posture and ramps to home. Stop sends zero LOWCMD followed
by PASSIVE, which may apply damping and is not a gravity-support controller.
Secure the arm base, support moving links during zero-effort phases, ensure
full excursion clearance, and provide an independent physical stop. Supports
must not load moving links during fitted motion. Joint limits do not certify
self-collision/fixture clearance. Preserve the individual-serial, fixture,
explicit-hardware-enable, stop-file and watchdog requirements. Fault bits,
disconnections, nonfinite telemetry and overtemperature latch a stop.

The SDK has no firmware timestamp/sequence counter. Host datagram receipt is
not motor execution time. The pinned controller's motor loop runs at 250 Hz
and SDK exchange at 200 Hz; motor samples can repeat. Receive timeouts never
generate fresh samples, but a controller forwarding stale motor data cannot
be fully detected. There is no arm IMU: fixture orientation is configured and
explicitly marked ``configured_unmeasured``, not fabricated sensor data.
Python watchdogs cannot guarantee stop delivery after network/process failure.

Commands
--------

Preview without hardware or a reserved session::

    python legged_gym/scripts/sysid/run_z1_sysid.py collect \
      --preview --robot-id Z1_SERIAL --out analysis/z1_preview

Complete kinematic dry-run (not physical validation)::

    python legged_gym/scripts/sysid/run_z1_sysid.py collect \
      --mode dry-run --robot-id Z1_SERIAL --out analysis/z1_dryrun

On the controller host, only after fixture/mapping/gain checks::

    python legged_gym/scripts/sysid/run_z1_sysid.py collect \
      --mode hardware --enable-hardware --fixture-confirmed \
      --robot-id Z1_ACTUAL_SERIAL --interface lo \
      --estop-file /tmp/z1-sysid.stop --out /path/to/z1_dataset

Override config before the subcommand: ``run_z1_sysid.py --config custom.json
collect ...``. Full config, commands, gains, timestamps, gripper telemetry and
transport diagnostics are retained in session NPZ/journals. Hardware was not run.

Fitting
-------

The shared pipeline fits per-joint armature, passive viscous damping and
Coulomb friction plus one shared delay (19 parameters). Search bounds are
priors, not identified values. Known gains are not optimized. The arm-only
URDF preserves corrected B1Z1 inertias/transforms and fixed gripper geometry;
``sysid.z1_asset.asset_text()`` reproduces it. No mobile-base coupling is modeled.

Collect several complete sessions for fit/validation/test groups. Use the same
config and an existing compatible Isaac Sim >=5 / IsaacLab environment with
cmaes 0.12.0::

    python legged_gym/scripts/sysid/run_z1_sysid.py split \
      /path/to/z1_dataset/hardware/robot_*/session_*/*.npz \
      --out analysis/z1_split.json
    python legged_gym/scripts/sysid/run_z1_sysid.py fit \
      --manifest analysis/z1_split.json --device cuda:1 --population 16 \
      --out analysis/z1_fit

Bootstrap, freeze, validate, replay and export use the same CLI (``--help``).
Do not treat kinematic dry-runs as hardware identification. The backend retains
native PhysX friction/readbacks and imported-mass checks. DC effort-speed
saturation, controller timing/hold, friction and nominal inertia accuracy
remain hardware-validation limitations. A good fit is not proof of physical
parameter identifiability.

Verification
------------

    python -m pytest -q tests/test_z1_sysid.py tests/test_b1_sysid.py \
      tests/test_sysid.py tests/test_sysid_sessions.py

    python legged_gym/scripts/sysid/check_z1_sdk_abi.py \
      --sdk-root /path/to/pinned/z1_sdk --out /tmp/z1_abi.json

See ``docs/sysid/z1_validation.json``. Mock fitting verifies orchestration and
resume, not arm dynamics accuracy. Both GPUs had active jobs, so no real
IsaacLab Z1 import/replay was attempted. B1/Go2 defaults and RL policies remain
unchanged. Physical Z1 commissioning and measured-data fitting remain pending.
