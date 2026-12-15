B1/Z1 collection, fitting and PACT alignment
==========================================

Scope and provenance
--------------------

Ported the numerical-settings, native solver audit, selective parameter writer,
and replay endpoint-scoring corrections from HCR_HardPact/go2_sys_id at
75537b68, including its uncommitted sysid changes. Target checkout is
HCR_legged_manip/b1z1_sys_id, base revision
0ae8db24a6a2b64e3ec78ad699f425600b950085. No Go2 fit values, training
randomization profiles, policy changes, or hardware commands were imported.

New B1 and Z1 defaults
---------------------

* Command generation: 0.020 s (50 Hz), matching PACT control.dt.
* Hardware host publication: 0.005 s (200 Hz).
* Fitting/synthetic physics: 0.005 s, matching control.dt / decimation (4).
* TGS, 4 position / 0 velocity iterations; scene maxima also 4/0,
  minima 1/0, matching the B1Z1 IsaacLab adapter.
* B1 Kp/Kd: 100/5 for all twelve joints.
* Z1 Kp: [40,60,40,40,40,40]; Kd: [0.8,1.4,0.8,0.8,0.8,0.8].
* Replay requested-effort saturation: the Go2/PACE speed-dependent DC envelope.
  The temporary PACT constant-clamp override and 1.1 multiplier were removed
  at user request. Timing, solver settings and gains remain as listed above.

Both protocols use two deployment-gain trials, signed/name-mapped SI
commands, zero desired velocity, identity filtering and 50 ms dry-run
prehistory. B1 uses the Go2 chirps with 30 s of active excitation
(24 cycles) and 39 s scheduled per trial. Z1 retains 30 s scheduled per
trial and excursions of [0.08,0.08,0.08,0.05,0.05,0.05] rad.

Host publication at 200 Hz does not set Unitree's internal servo or telemetry
rate. Collection retains real send/receipt timestamps, missed-slot diagnostics,
and repeated/stale-packet checks. Replay holds those published commands causally
and integrates with the declared physics step; it never fabricates regularly
spaced hardware measurements. Gripper is held for standalone Z1 fitting; wrist
rotation is excited although it is held rather than learned in PACT's 17-action
interface. No normalized policy actions are replayed as raw joint torques.

Version 2 training and identification assets
--------------------------------------------

The B1 UniFP and B1Z1 PACT, PACT position and UniFP configurations now
select the Unitree-derived assets. See ``third_party/unitree_ros/README.md``
for the pinned sources, retained project geometry and regeneration steps.
The bare model totals 62.580 kg. The combined model totals 67.802 kg with
the gripper. These are authored values before simulator import or training
randomization. The B1 measured-angle allowance applies only to collection.

The standalone Z1 model shares its six joint limits and arm inertias with
the training models. Its gripper stays fixed. The upstream arm velocity
limit is 3.1415 rad/s on every axis. The old model used 10 rad/s. Joint
limits can affect training observations, actions and speed-dependent torque.
Revalidate policies before deploying with the changed dynamics.

Keep v1 recordings and fitted parameters separate from v2. Use the matching
saved configuration and old asset path when reading earlier sessions.

Compatibility and readbacks
--------------------------

Numerical settings and controller semantics are part of each new recording's
immutable compatibility contract. Old configurations without these fields retain
8/4 solver defaults, their original timestep, and the DC envelope. New configs
must not be substituted into an old dataset or optimizer checkpoint: existing
hash/source checks reject that mismatch. Use its saved configuration to inspect
legacy data; no checks were bypassed to migrate an old fit.

Configurations containing the removed ``controller`` override fail explicitly;
do not remove that field from existing recordings/fits to bypass compatibility.
Use their source revision for reproduction. New configs use the DC envelope.

The backend checks live authored timestep, TGS/PGS type, scene caps, and every
articulation's requested/effective iteration counts. These are configuration
readbacks, not measurements of iterations inside PhysX. Synthetic records retain
the audit, and fitting exports backend_audit.json. Streaming scoring now includes
the last measurement when floating-point time-grid rounding falls one ULP short,
matching full replay interpolation. Command timing is unchanged by this fix.

Limitations
-----------

Fixed-base, no-contact identification is not a validation of the mobile B1Z1,
fixture safety, or physical motor saturation. Training's native drive damping
and legacy friction parameterization are not silently replaced by fitted native
SI viscous/Coulomb friction. No B1/Z1 physical fit is available to justify that
change. Training randomization, motor strength and branch-weight randomization
are intentionally absent from the known deployment-gain identification trials.
Alignment concerns nominal command/timing/solver settings, not identical torque
saturation or mechanics
or a claim that firmware saturates like the training simulator.

Validation and reproduction
---------------------------

CPU suite (no robot communication)::

    PYTHONPATH=.:/tmp/hcr-sysid-deps python -m pytest -q \
      tests/test_b1z1_sysid_alignment.py tests/test_sysid.py \
      tests/test_sysid_sessions.py tests/test_b1_sysid.py \
      tests/test_z1_sysid.py tests/test_b1_sysid_preview.py

Historical result before the B1 chirp update: 194 passed in 19.28 seconds. CLI dry-run collection also passed
for both robots (two trials each, 6011 timestamped publications per trial with
5 ms spacing). See ``docs/sysid/b1z1_alignment_validation.json``. These are
kinematic/mock checks, not native simulation or measured hardware timing.

Optional native smoke, only on an available GPU, with a new output directory::

    export ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif
    bash scripts/run_sysid_isaaclab.sh --config sysid/configs/b1.json \
      smoke --device cuda:1 --out /output/b1_alignment_smoke
    bash scripts/run_sysid_isaaclab.sh --config sysid/configs/z1.json \
      smoke --device cuda:1 --out /output/z1_alignment_smoke

No native smoke was run for this port: both GPUs had active workloads. No hardware
session, real-data fitting, training run, or job submission was performed.
