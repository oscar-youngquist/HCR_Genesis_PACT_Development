B1 PACE-based system-ID sessions
===============================

Scope and provenance
--------------------

Ported from HCR_HardPact branch ``go2_sys_id`` at
``75537b68`` (see ``sysid/b1_port_provenance.json`` for the full revision and
file hashes). The destination is HCR_legged_manip, branch ``b1z1_sys_id``,
starting at ``e4fe894e0759888fba76f5cc85b9f4b5de2dab39``. The subsequent v2 model update also changes training asset paths.
See ``docs/b1z1_sysid_alignment.rst``. Source Go2 recordings
and fitted parameters are NOT copied or applied to B1.

The port retains paired position-only / position-plus-feedforward sessions,
known gain profiles, durable session indices, independent state/command
timestamps, asynchronous journaling/watchdogs, grouped parameters, timestamped
IsaacLab replay, streaming CMA-ES fitting, bootstrap/held-out validation, plots,
and export. PACE attribution, license, and pinned reference sources remain under
``third_party/pace``. Historical Go2 validation is not B1 validation.

B1 model and protocol
---------------------

``sysid/configs/b1.json`` uses the v2 bare-B1 URDF, with a rigidly fixed
torso, no floor/contact, and all 12 leg joints. Order is FR/FL/RR/RL, each
hip/thigh/calf; motor IDs are verified by name, not simulator ordering. Signs
default to +1 and offsets to zero. Record/calibrate these per physical robot.
Physical position/effort/speed limits come from the URDF and are hashed with
the contract; the angle limits also match the inspected B1 SDK constants.

Default home angles and the ``pact_100`` gain profile (100 N m/rad, 5 N m s/rad)
are explicit snapshots of local PACT leg settings, not a live dependency on RL
configuration. Only this deployment gain profile is used by default. Default
chirp amplitudes match Go2 at 0.18/0.405/0.42 rad for hip/thigh/calf.
Thigh centers shift by -0.045 rad in front and +0.045 rad in back at full
envelope. The linear 0.1--1.5 Hz sweep lasts 30 s and spans 24 cycles.
Two 3 s ramps and three 1 s holds bring the trial to 39 s. The independent
0.7--2.3 Hz feedforward chirp reaches 5 N m peak on each joint in the
dry run. B1 uses a 67.2 N m/s waveform slew limit. The current seed and
envelope require approximately 67.143 N m/s at 50 Hz. The publisher repeats
targets at 200 Hz. This limit applies to the generated waveform and does
not bound the instantaneous motor torque rate. Review clearance again for
the larger motion, including single-joint diagnostics using these defaults.

Target updates are 50 Hz; publication and fitting physics are 200 Hz, matching
B1Z1 PACT's 20 ms control interval and four 5 ms physics substeps. Desired
velocity is zero and filtering is identity. Initial armature/damping/friction
search bounds are inherited configurable PACE-port priors, NOT identified B1
parameters. Replay uses the Go2/PACE speed-dependent DC torque envelope, without
PACT's constant 1.1-times-effort override. Agreement with physical B1 motor
firmware remains to be measured. See ``docs/b1z1_sysid_alignment.rst``.
Fit a separate model
for each physical robot identity; do not pool Go2 and B1 sessions.

Each default session has two trials: deployment gains with position excitation
alone, and the same gains/position excitation with feedforward perturbations.
Total scheduled duration is 78 s. Delay-history pre-roll adds approximately
50 ms per dry-run trial and at least 60 ms per hardware trial; initialization,
inter-trial scheduling, and cleanup add wall time. Matched trials share position
and FF waveform definitions.
Order uses the existing deterministic seed plus reserved session index. The
ledger distinguishes hardware, dry-run, and IsaacLab sessions. Failed/aborted
sessions retain their indices and journals; reruns do not overwrite them.

Commands (from repository root)
-------------------------------

Offline tools require NumPy; fitting additionally requires cmaes 0.12.0.
Optional project dependencies are available via ``pip install -e '.[sysid]'``.
Do not upgrade the robot SDK runtime or simulator merely to run collection.
The B1 SDK's published Python binaries target CPython 3.8; a Python 3.11
IsaacLab environment cannot load that binary. Use a matching SDK environment
for hardware, then transfer NPZ/journal/session files for fitting.

Preview without reserving a session or opening hardware::

    python legged_gym/scripts/sysid/run_b1_sysid.py collect \
      --preview --robot-id B1_SERIAL --out analysis/b1_sysid

Collect a complete kinematic dry-run session (not physical validation)::

    python legged_gym/scripts/sysid/run_b1_sysid.py collect \
      --mode dry-run --robot-id B1_SERIAL --out analysis/b1_sysid

The generic equivalent is ``python -m sysid --config sysid/configs/b1.json ...``.
Go2 retains its existing default config/entry point. Config precedes the
subcommand; override protocol explicitly with ``collect --protocol FILE``.

B1 hardware collection
----------------------

For a CPU-rendered, fixed-torso preview of the prescribed joint positions::

    python legged_gym/scripts/sysid/preview_b1_sysid.py \
      --out analysis/b1_sysid_motion_preview

Optional preview dependencies are pybullet 3.2.7, trimesh/pycollada, Pillow,
imageio and imageio-ffmpeg. The MP4 shows the complete 39-second motion at real
time, using the actual processed position targets shared by both conditions.
It starts at configured home, not a measured hardware startup pose. This is
kinematic visualization, not simulated PD/FF dynamics, collision certification,
or evidence that hardware will track the targets. It uses no GPU or hardware.
Metadata and compressed joint targets accompany the video.

For a reduced calf excursion (0.24 rad instead of 0.42 rad), with unchanged
hip/thigh targets and collection defaults, use a separate preview output::

    python legged_gym/scripts/sysid/preview_b1_sysid.py --fps 15 \
      --calf-amplitude 0.24 --out analysis/b1_sysid_motion_preview_calf_024

This override is checked against configured joint limits and recorded in the
preview metadata; it does not update the hardware collection configuration.

Use Unitree's B1-only SDK v3.8.3, inspected at
``bf3af88f0cb3e61a39a968578ab1a4e78a240b62``:

* https://github.com/unitreerobotics/unitree_legged_sdk/releases/tag/v3.8.3
* ``example_py/example_position.py`` and ``include/unitree_legged_sdk/comm.h``
* ``udp.h``, ``quadruped.h``, ``b1_const.h`` at that revision.

The adapter uses ``robot_interface`` LowCmd/LowState, Kp/Kd/tau, motor mode 10,
SDK SetSend/Send and Recv/GetRecv. The SDK owns serialization and CRC. B1 source
tick units are microseconds (unlike this port's Go2 SDK2 milliseconds). Canonical
encoder positions are ``sign*(raw-offset)``; velocities/efforts use the same sign.
Recorded transmitted targets/gains/FF include float32 conversion. Host receipt
and pre-send timestamps are NOT motor execution timestamps. Fit timestamped
delay instead of treating packet indices as execution time.

Do not use a Go1 SDK library or Go2 SDK2. The adapter checks B1 enum/packet API,
but operators must supply the pinned B1 binary: API names alone do not establish
binary/firmware compatibility. Defaults are robot IP 192.168.123.10, target port
8007, local port 8080. Set these explicitly in a copied config if needed. The SDK
does not bind by interface; the adapter checks ``ip -j route get`` against the
requested interface before opening UDP. It does not modify host networking.

Before execution, rigidly support the torso with all feet clear and adequate
joint/fixture clearance, arrange exclusive low-level command ownership, and
have a physical emergency stop. Collection does not disable robot services or
transition the robot into a fixture pose automatically. Inspect the preview and robot-specific mapping.
Start near home and verify clearance for all 12 joints during the ramp and
return, even for a single-joint chirp. The obsolete
``startup_position_tolerance_rad`` is ignored, including null in older recordings,
without rewriting saved metadata or hashes. Initial, post-ramp and continuous
checks use the lateral hip and signed thigh/calf entries from page 5 of the
`B1 Software Manual <https://static.generation-robots.com/media/unitree-robotics-b1-software-manual.pdf#page=6>`_
with one degree beyond each endpoint. The manual lists multiple angle
conventions. The selected entries follow the model's negative calf convention.
Effective measured ranges for every leg are hip [-46, 46], thigh [-39, 171]
and calf [-157, -47] degrees. Some endpoints are stricter than the URDF.
These are collector acceptance limits, not verified mechanical travel.

Commands retain the URDF limits. If a measured start is accepted but outside
the URDF, the first hold and return target use the nearest URDF endpoint.
This can immediately apply PD effort before the ramp, including on joints
outside the excitation selection. For example, a hip at -0.800118 rad will
target -0.75 rad, about 5.01 Nm at zero velocity with Kp 100.
The trial spec preserves
both ``measured_initial_q`` and the bounded ``initial_q``. Post-ramp home error is journaled and
no longer independently blocks excitation. Velocity and predicted effort guards still
apply. The RL hip URDF interval is [-0.75, 0.75] rad.

B1 waits up to 15 s for the first state after the zero-effort handshake.
Journal writes have 2 s and final drain has 10 s. Queue overflow and write
errors still invalidate the trial. During motion, feedback older than 150 ms
or commands/publications older than 250 ms trigger a stop. These are the
Go2 collection thresholds from a2859dc. Use each recording's own saved
configuration for historical data because the timing and startup changes
alter the compatibility hash.

Example command, NOT executed during this port::

    PYTHONPATH=/path/to/B1_SDK/lib/python/amd64:. \
      python legged_gym/scripts/sysid/run_b1_sysid.py collect \
      --mode hardware --enable-hardware --fixture-confirmed \
      --robot-id B1_ACTUAL_SERIAL --interface eth0 \
      --estop-file /tmp/b1-sysid.stop --out /path/to/b1-dataset

Select by host architecture. Use ``amd64`` on x86_64 and ``arm64`` on aarch64.
See ``docs/b1_onboard.rst`` for the x86_64 onboard setup. A zero-effort handshake
starts the UDP connection before any motion command; it is journaled separately.
Remote Select (mask 8), the stop file, Ctrl-C, stale telemetry/commands, moved
fixture, bounds, or journal failure stop collection. Stop means zero commanded
gains/efforts on a supported in-air robot, not a stand/balance controller. Native
SDK/OS hangs and loss of connectivity can prevent a stop packet reaching the
robot; Python watchdogs do not replace an independent physical stop.

IsaacLab replay/fitting
----------------------

Run only in an existing Isaac Sim >=5 / compatible IsaacLab environment::

    python -m sysid --config sysid/configs/b1.json collect --mode isaaclab \
      --device cuda:1 --robot-id B1-synthetic --out analysis/b1_sysid_sim

    python -m sysid --config sysid/configs/b1.json split \
      /path/to/dataset/hardware/robot_*/session_*/*.npz --out analysis/b1_split.json
    python -m sysid --config sysid/configs/b1.json fit \
      --manifest analysis/b1_split.json --out analysis/b1_fit --device cuda:1

Use enough complete sessions for fit/validation/final-test splits. Synthetic
records are labeled as such and cannot establish hardware identification. The
shared backend fixes the torso, maps all joints by name, preserves URDF mass,
and reads back native armature/static/dynamic/viscous friction. No robot policy
or training randomization is loaded. Existing ``scripts/run_sysid_isaaclab.sh``
can run these commands in an existing container; no image is built/downloaded.

Z1 extension boundary
---------------------

The session, waveform, recording and optimizer code is joint-count independent;
parameter groups and known gains may be per joint. B1 UDP deliberately rejects
Z1/B1Z1 or partial B1 motor mappings. It must never send arm commands into spare
B1 motor slots. Z1 now has a separate controller-SDK adapter and fixed-base
arm model, with two 30-second trials. See ``docs/z1_sysid.rst`` for configuration,
gain-unit conventions, hardware precautions, fitting and validation status.
Mobile B1Z1 identification is not implemented; do not pool separate B1 and Z1
sessions or assume that an attached/moving arm is absent from B1 dynamics.

Validation
----------

Run the imported Go2 regressions plus B1-specific checks::

    python -m pytest -q tests/test_sysid.py tests/test_sysid_sessions.py tests/test_b1_sysid.py
    bash -n scripts/run_sysid_isaaclab.sh

``docs/sysid/b1_validation.json`` records executed checks and unavailable ones.
Tests cover URDF/name contracts, session persistence and paired commands, B1 SDK
packet mapping, sign/offset/float32 conversion, duplicate/reversed ticks, remote
stop, zero-effort stop packets, route checking and failures. Mock SDK tests send
no UDP. Dry-run is kinematic, not robot dynamics. No hardware commands, fitting
of real B1 data, RL training or Unity jobs were run. Both GPUs were occupied at
inspection; real B1 IsaacLab import/replay remains an explicit pending check.
