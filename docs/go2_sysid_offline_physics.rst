Controlled offline timestep / solver experiment
==============================================

This experiment asks whether the existing fixed-base, deployment-gain Go2 fit
transfers numerically to HardPACT's physics settings. It never fits parameters,
opens final-test recordings, starts a policy/QP, or runs hardware or RL training.
Physical conclusions are limited to the tested in-air conditions.

Inputs and controls
-------------------

The frozen vector is ``top_01``, generation 85 (zero-based), from
``deployment_only_longer/fit/fit.json``. The original deployment-only configuration
and session manifest remain immutable. Both position-only and position+FF trials
at Kp=30, Kd=0.75 are retained: 20 fitting recordings from ten sessions and six
validation recordings from three sessions. Final-test files are not opened.

The four cases are::

    Case   physics dt   articulation iterations   scene maxima
    A      0.002 s      8 position / 4 velocity    255 / 255 (original sys-id)
    B      0.005 s      8 position / 4 velocity    255 / 255
    C      0.002 s      4 position / 0 velocity      4 /   0 (HardPACT)
    D      0.005 s      4 position / 0 velocity      4 /   0

All use TGS, with scene minima 1 position / 0 velocity. Scene maxima matter:
PhysX clips the island's requested counts to those bounds. Isolated fixed-base
articulations have identical requests, so A/B are effectively 8/4 and C/D 4/0.
The backend reads back the live physics timestep, USD PhysX scene solver/caps,
and all articulation solver requests, and fails on mismatches or clamping.
The readback is the authored live PhysX configuration, not an instrumented count
of iterations performed inside each native solver invocation.

HardPACT's normal IsaacLab task adapter inherits ``LeggedRobotCfg.sim.physx``
(4/0, TGS). ``GO2HardPACTCfg.control.dt=0.02`` and ``decimation=4`` give 5 ms.
``IsaacLabSimulator._create_sim`` sets scene maxima to those inherited counts;
``_create_envs`` also requests them on the articulation. The task-adapter,
configuration, simulator and installed-runtime source hashes are retained.
No training configuration is changed. This is not a ground-contact experiment.

Implementation and provenance
-----------------------------

``sysid/simulation_settings.py`` defines validated offline numerical overrides.
``IsaacLabBackend(..., simulation=...)`` consumes them separately from the
recording configuration. Ordinary calls retain their previous defaults.
``replay`` and streaming scoring use the backend timestep when available;
commands still use their original float64 publication timestamps and causal
zero-order holds. A delayed command takes effect at the first physics tick at or
after arrival; changing dt therefore also changes that numerical quantization.
The 50 Hz producer and approximately 500 Hz publisher are never resampled into a
new command stream. PD+FF is recomputed once per physics tick against current
state, with the existing torque-speed envelope. Native SI Coulomb friction,
viscous friction and armature, nominal link inertias, fixed base, initial q/dq,
fixture orientation and encoder conventions are unchanged. Simulated states are
interpolated to the original measurement timestamps solely for residual scoring.

``offline_replay.replay_recordings`` batches independent recordings, one per
articulation, with each recording's own absolute clock origin and initial state.
Terminal padding is never observed or scored. Host tests and short native A/D
checks compare this implementation to the existing serial replay, including
nonzero initial velocities and different absolute clock origins.

``offline_experiment prepare`` verifies original config/manifest hashes and
recordings through the existing strict loader, verifies archived fit-time Python
sources against the fit's original hashes, and requires every asset to match.
Only the explicit backend/replay edits and new offline modules are allowed;
other source changes fail. It records a source diff and the exact new source
hashes separately. Each run checks this ledger and all original runtime versions
and runtime-source hashes. This is an explicit numerical experiment derived from
the original fit, not a provenance bypass or a modified fit checkpoint.
The preparation also pins the inspected training files, including local changes.
If implementation changes, prepare a new experiment directory; do not rewrite
an existing experiment's ledger.

Metrics and interpretation
--------------------------

Position and velocity residuals use trapezoidal integration at all original
measurement times. Aggregation gives the two excitation modes equal weight.
Per-joint, per-recording, session and excitation-mode results are retained.
Timing mismatch is the existing +/-40 ms velocity-residual lag diagnostic on a
2 ms grid, not an estimated physical delay; it never realigns the RMSE.
Absolute and percentage changes use A as baseline (percentage is undefined when
A is zero). RMSE contrasts separate timestep B-A, solver C-A, and interaction
D-B-C+A; also reported are timestep D-C and solver D-B at the other factor level.
These are descriptive factorial contrasts, not ANOVA significance tests.

Full-recording, startup, active-excitation, post-excitation and return-ramp metrics
are provided. These legacy recordings lack an exact persisted trajectory-start
event and were imported without their journals. Phase labeling estimates the
origin from the first published command's update timestamp plus the configured
delay-prehistory interval. Active excitation is the subsequent 30-second window
after startup ramp and settling. The +/-20 ms inner/outer variants assess phase
boundary sensitivity; replay timestamps and commands are never shifted.
Session_0005 front-hip return overlays are retained explicitly rather than
excluding that session or allowing its return error to obscure active behavior.

Session variability uses paired A/D changes while resampling whole sessions with
both modes together (10,000 draws, seed 17). Only three validation sessions exist;
these descriptive intervals are not evidence of physical parameter uncertainty
or a guarantee about the broader robot population. No optimizer covariance is
used. A practical degradation flag is a position increase greater than both 5%
and 0.02 degrees, or a velocity increase greater than both 5% and 0.01 rad/s,
considered alongside mode/joint/session consistency and the return discrepancy.
These thresholds are engineering screening values, not measurement-derived
statistical limits. No automatic optimizer launch is attached to the decision.

Reproducible commands
---------------------

Run from the repository root. Use a new ``OUT`` directory when preparing another
experiment. The archived source must belong to the specified frozen fit::

    BASE=sysid/data/fitting/unitre_go2_edu_02
    OUT=$BASE/offline_physics_20261214_verified
    export ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif
    export SYSID_RUNTIME_DIR=/tmp/hcr-sysid-offline-runtime

    PYTHONPATH="$PWD:/tmp/hcr-sysid-deps" pytest -q \
      tests/test_sysid_offline.py tests/test_sysid.py tests/test_sysid_sessions.py

    python -m sysid.offline_experiment prepare \
      --fit "$BASE/deployment_only_longer/fit/fit.json" \
      --config "$BASE/deployment_only/config.json" \
      --manifest "$BASE/deployment_only/split.json" \
      --frozen "$BASE/deployment_only_longer/fit/evaluation_20261214/frozen_models.json" \
      --fit-source "$BASE/deployment_only_longer/fit/evaluation_20261214/fit_time_source.tar.gz" \
      --out "$OUT"

    bash scripts/run_sysid_offline.sh run --out "$OUT" --case A --check --device cuda:0
    bash scripts/run_sysid_offline.sh run --out "$OUT" --case D --check --device cuda:0
    for CASE in A B C D; do
      bash scripts/run_sysid_offline.sh run --out "$OUT" --case "$CASE" --device cuda:0 \
        > "$OUT/replay_${CASE}.log" 2>&1 || break
    done
    MPLCONFIGDIR=/tmp/go2-offline-mpl python -m sysid.offline_experiment report --out "$OUT"

A must reproduce validation RMSE approximately 0.3827 degrees and 0.1410 rad/s
(within 0.0001 in each reported unit) before B/C/D may run. A and D native checks
must pass first. Existing result directories are never overwritten. The report
contains native effective-setting audits, all per-joint/per-trial CSVs, grouped
JSONs, factorial effects, session variability, raw trajectories, representative
overlays and a compact HTML entry point. Source records and plots can be archived
without raw trajectories when a compact bundle is desired.

For grouped absolute/percentage changes, all grouped factorial contrasts and the
predeclared engineering screens, supplement the report with::

    MPLCONFIGDIR=/tmp/go2-offline-mpl PYTHONPATH="$PWD" \
      python scripts/summarize_sysid_physics.py --out "$OUT"

This adds ``group_changes_vs_A.csv``, ``group_factorial_effects.csv``,
``practical_screen.json`` and ``session_comparison.png``. It reads only the
already-computed fit/validation metrics and launches no optimizer.

Results: 2026-12-14 verified experiment
--------------------------------------

Artifacts are in
``sysid/data/fitting/unitre_go2_edu_02/offline_physics_20261214_verified/``.
The earlier ``offline_physics_20261214/`` folder is explicitly superseded: an
additional synthetic streaming-score test exposed an endpoint rounding edge
case. Its partial artifacts were retained; all four final cases were rerun from
a fresh source ledger. Full replay was unaffected. The scorer now includes a
last observation one floating-point unit beyond its computed grid, matching
``np.interp`` endpoint clamping. The final test suite passed 155 tests; three
host-only TensorBoard-availability warnings were expected.

Native short checks passed at A and D, with maximum serial-versus-batched
position differences below 1.5e-7 rad and velocity differences below 3.4e-6 rad/s.
All 104 full recording replays passed provenance and effective-setting checks.
Independent reconstruction of all position/velocity RMSEs in seven windows
matched the exported numbers exactly; original timestamps, measured initial
states, and the frozen physical vector were verified. No final-test file was
opened. Source archives, all native logs and an explicit source delta are saved.

Full-recording condition-balanced errors::

                  Fit                       Validation
    Case   position deg   velocity rad/s   position deg   velocity rad/s
    A      0.314051       0.140514          0.382701       0.140957
    B      0.318184       0.142887          0.386538       0.143639
    C      0.314549       0.140484          0.383275       0.140927
    D      0.319775       0.142718          0.388260       0.143468

A reproduces the earlier approximately 0.3827-degree / 0.1410-rad/s validation
baseline. D-A is +0.005558 degrees (+1.45%) and +0.002511 rad/s (+1.78%) on
validation; on fitting data it is +0.005724 degrees (+1.82%) and +0.002204 rad/s
(+1.57%). Median absolute full-recording timing mismatch is 0 ms for every case
in both splits. This coarse 2 ms-grid median does not establish zero physical
latency; signed and absolute per-joint/per-trial diagnostics remain available.

Active-excitation validation errors::

    Case   position deg   velocity rad/s
    A      0.273966       0.156655
    B      0.279475       0.159777
    C      0.274078       0.156620
    D      0.280029       0.159577

D-A during excitation is +0.006063 degrees (+2.21%) and +0.002923 rad/s (+1.87%).
The position increase is similar in position+FF (+2.19%) and position-only
(+2.23%) trials. Active velocity increases are +1.85% and +1.89%, respectively.
Median absolute active timing mismatch remains 0 ms on validation. On fit
recordings it changes from 2 ms in A/C to 0 ms in B/D, even as RMSE increases;
this illustrates why the lag diagnostic must not replace unaligned residuals.

Validation position RMSE decomposition (degrees)::

    Window       timestep B-A    solver C-A    interaction D-B-C+A    total D-A
    Full         +0.003837       +0.000573     +0.001149              +0.005558
    Active       +0.005509       +0.000112     +0.000442              +0.006063

Thus most of the effect comes from the timestep. For full validation velocity,
the corresponding contributions are +0.002682, -0.000030 and -0.000141 rad/s,
net +0.002511 rad/s. All other metric/window/group contrasts are exported.
The mean command-arrival rounding delay increases from 0.997 ms at 2 ms steps
to 2.495 ms at 5 ms steps, with the fitted delay and original 50 Hz command stream
unchanged. These are numerical application delays, not new fitted parameters.

Consistency and practical significance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

D increases aggregate position and velocity error in all ten fitting sessions
and all three validation sessions. On validation, position worsens in 11/12
joints and velocity in 12/12, for both full and active windows. The largest
active position increase is RR thigh: 0.18967 to 0.20449 degrees (+0.01481 degrees,
+7.81%). Other relative increases above 5% include FR calf, FL thigh and RL thigh;
these should not be hidden by the aggregate. The largest active velocity change
is RR calf, +0.00557 rad/s (+3.28%).

The effect is small but systematic, not indistinguishable from noise. Validation
active session-position SD under A is only 0.00115 degrees, whereas paired D-A
session increases are 0.00479--0.00688 degrees. The paired whole-session bootstrap
mean-change interval is the same range with only three sessions. For full
recordings, A's session SD is 0.13279 degrees, dominated by session_0005's return
anomaly, and paired changes are 0.00539--0.00651 degrees. Full-recording variability
must not be used to dismiss the consistent active-excitation effect. The analogous
active velocity changes are 0.00279--0.00302 rad/s against an A session SD of
0.000080 rad/s. These are descriptive intervals over observed sessions only.

Neither split/window exceeds the predeclared aggregate engineering screens
(both 5% and 0.02 degrees for position; both 5% and 0.01 rad/s for velocity).
The +/-20 ms phase-label sensitivity variants retain the same conclusion.

Session_0005 return investigation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The position-only recording ends with FR/FL hip measurements approximately
6.20/5.76 degrees short of their transmitted final targets. The paired FF
recording ends within 0.03/0.04 degrees of those targets. Temperatures recorded
for the two hips are the same in the paired trials (33/32 degrees C). Measured
base-orientation changes relative to trial start are below 0.71 degrees; this
telemetry does not identify the cause of the discrepancy.

All four simulations complete the return and overlap closely while measured
position-only hips plateau. Under A, FR/FL return-ramp RMSE is 3.138/3.086 degrees;
under D it is 3.137/3.085 degrees. Active-excitation errors in that recording are
only 0.204/0.197 degrees under A and 0.209/0.206 degrees under D. The numerical
settings do not explain the large return discrepancy. A trial-specific physical
constraint, fixture interaction, actuator/state issue, or other unmodeled effect
requires investigation; these recordings alone cannot establish which cause is
responsible. No trial or phase was removed from the full metrics.

Recommendation
~~~~~~~~~~~~~~

Retain the current fitted vector; this experiment does not justify another
CMA-ES run solely to switch to configuration D. There is a measurable numerical
penalty, predominantly from the timestep, but its absolute magnitude is small
and below the stated practical screens across both excitation modes. Using D
for future identification would remove this avoidable numerical mismatch if
later requirements demand improvements on the order of 0.006 degrees aggregate
or 0.015 degrees in the worst affected joint. That is an accuracy tradeoff,
not evidence that the current physical fit is invalid.

Investigate the front-hip return plateau before interpreting it as model error
or repeating collection; refitting the solver settings will not explain that
trial-specific discrepancy. This recommendation uses fit and validation only,
does not validate contact fidelity, and does not change the existing limitations
on empirical parameter uncertainty. No real-data optimizer was run.
