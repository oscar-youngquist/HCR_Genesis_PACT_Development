Frozen-fit motor speed-limit diagnostic
======================================

The 2026-12-14 native IsaacLab replay found **no motor torque clipping** with
the generation-85 top_01 deployment-only fit. The speed-dependent envelope
changed commanded torque by exactly **0 Nm** on every observed physics step.
This provides no reason to refit these parameters on account of saturation.

Coverage and results
--------------------

The replay used 20 fitting recordings from 10 sessions and six validation
recordings from three sessions. Both position-only and position-plus-feedforward
modes used recorded Kp=30, Kd=0.75 commands. Test recordings were not opened.

* Full recordings: 0 / 6,086,124 joint-step samples clipped (0%).
* Active excitation: 0 / 4,680,000 joint-step samples clipped (0%).
* Extra speed-dependent torque change: mean absolute, RMS and maximum all 0 Nm.
* Constant torque-limit clipping: also zero.
* Every joint, session, excitation mode and split had zero activations.
* Maximum absolute requested torque across all recordings: 3.834953 Nm.
* Validation position RMSE: 0.3827013403 degrees.
* Validation velocity RMSE: 0.1409567862 rad/s.

The validation values reproduce the original baseline. Motor effort limits
were 23.7 Nm for hip/thigh and 45.43 Nm for calf; speed limits were respectively
30.1 and 15.7 rad/s. Maximum observed simulated joint speed was 4.204912 rad/s.

Interpretation
--------------

At this frozen fit, the speed-dependent envelope has no effect on the simulated
motion or objective for these recordings. It was therefore not an active factor
in explaining the recorded motion with the discovered parameters. This check
does not reconstruct saturation for every rejected CMA-ES candidate or prove
that an optimizer run with different limits would follow the same search path.
It also does not establish anything about saturation during ground locomotion.

Method
------

The observer uses simulated pre-step q/dq, encoder bias, and the causally held
serialized command fields. It compares the existing speed-limited PD+FF effort
with the same requested effort clipped only to the constant torque bounds.
An activation requires an incremental difference greater than 1e-6 Nm. A
reduced available envelope alone is not counted as an activation. Torque
statistics are before native passive joint losses. The observer does not write
commands; the original backend remains the sole effort writer.

Replay retains fixed-base initialization from measured q/dq and orientation,
original timestamps, fitted delay, native friction/damping/armature, and the
original 2 ms, 8/4 iteration settings. Completed recordings' batch padding is
excluded from statistics. Active phase labels inherit the documented approximate
collection-start convention; full-recording statistics do not depend on it.

Original input hashes, recording validation, runtime/asset provenance and the
allowlisted source audit remain enforced. An AST comparison verifies that the
motor envelope function is unchanged from the archived fit-time implementation.
The diagnostic stores its own source ledger rather than changing the previous
physics experiment ledger or recording metadata.

Reproduction
------------

From the repository root, with the existing IsaacLab image::

  python -m pytest tests/test_sysid_speed_limit.py tests/test_sysid_offline.py -q

  ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif \
    bash scripts/run_sysid_speed_limit.sh \
    --plan sysid/data/fitting/unitre_go2_edu_02/offline_physics_20261214_verified/plan.json \
    --out sysid/data/fitting/unitre_go2_edu_02/speed_limit_check_repeat \
    --device cuda:0

Use a new output directory for each invocation. The completed run is in
``sysid/data/fitting/unitre_go2_edu_02/speed_limit_check_20261214/``.
``results.json`` contains per-joint accumulators for each trial, split, session
and mode; ``provenance.json`` and ``source_changes.diff`` record the audit.
The command ran successfully on GPU 0. All 12 focused tests passed. No fitting,
hardware motion or RL training was performed.
