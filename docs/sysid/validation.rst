Phase-1 implementation checks (2026-12-07)
========================================

These are synthetic software checks, NOT physical Go2 validation. No hardware,
policy inference, ground refinement or RL training was executed.

Focused tests
-------------

Command::

    PYTHONPATH=/tmp/hcr-sysid-deps:. python -m pytest -q tests/test_sysid.py

Result: **79 passed** (four-condition Stage-1 workflow, preserving the prior local refinement of ``882e713``). Coverage includes two-joint non-robot fixtures; joint
permutation; deterministic parameter order across sorted JSON; invalid
configs; nominal Go2 URDF names/limits; timestamps/hold intervals; delay prehistory;
nonzero initial velocity; encoder-bias sign; irregular-time objective; independent
publication/update periods; passive-vs-drive parameter mapping; DC saturation;
filtering; smooth/selected/FF excitation; record round trips; split leakage and
robot identity; never opening final test during fit; whole-group bootstrap refits;
condition refits; complete-vector correlated sampling; frozen-model integrity;
checkpoint/RNG resume and matching evaluated trajectory; hardware authorization,
stale-state/command and motion/effort/fixture guards; serialized float32 packet
readback and stop; simulator exceptions returning nonzero despite Kit shutdown.
New regressions cover independent zero-mean/slew-bounded FF, paired protocol
preview/default dry-run, compatible excitation variations versus strict immutable
contracts, both-mode split requirements, mode-weighted objectives, exact CMA resume
jointly across both modes, rejected validation winners that fail fit criteria,
empty acceptable sets, frozen ensemble testing, convergence gating and adapter
selection. Threaded in-memory transport fault injection covers blocked/overflowing/
failed logging, stale states, stalled producers, failed/stalled publication and
emergency stop. Successful asynchronous collection verifies measured initial dq,
telemetry and journal/NPZ equality of the actual serialized packets. No test
opens DDS or a physical transport. New four-condition regressions verify
Williams order/adjacency balance, matched position and FF commands across gains,
strict profile headers/config/packet agreement, per-joint profile permutations,
replay with actual gains, joint four-condition CMA resume, condition-balanced
aggregation, whole-session isolation, explicit incomplete-data override/reporting,
and default four-trial CLI collection. A fake-transport session confirms one
publisher/watchdog/transport across all four trials, positive PD throughout and
exactly one passive stop at final completion.

``python -m compileall -q sysid``, ``bash -n scripts/run_sysid_isaaclab.sh``,
``git diff --check``, TOML parsing, legacy-entry-point help, default dry-run
collection, export and plotting CLIs passed. A fresh-process replay loaded the
saved JSON config/model, reproduced the frozen parameter vector exactly, and
matched both q and dq arrays with maximum absolute difference 0.0. Twelve
per-joint position/velocity plots were generated under the local artifact directory. Existing RL tests were not run: the new
package does not modify their controller or simulator implementations.

IsaacLab end-to-end
-------------------

Command::

    ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif \
      bash scripts/run_sysid_isaaclab.sh smoke --population 4 \
      --out /tmp/hcr-sysid-four-check

Result: **completed with exit status 0** and ``smoke.json`` reporting PASS.
The run generated twenty short synthetic trials across five complete sessions:
20/0.5 and 30/0.75, each with position-only and independent bounded FF excitation.
It used measured nonzero initial velocities and repeat-replay assertions. Known
shared truth: armature 0.012 kg m^2, physical damping 0.3 Nm s/rad, dry friction
0.3 Nm and delay 0.006 s. Gains and nominal inertias stayed fixed.

Two CMA generations jointly fit all four conditions. Two whole-session bootstrap
refits and three operating-condition refits ran, followed by sensitivity/profiles,
strict fit-and-validation selection, freezing and untouched final testing of the
nominal and every retained ensemble member. Coverage was complete in each session
and each split. No substitute simulator, hardware or RL was used.

Runtime: IsaacLab 0.54.2, Isaac Sim 5.1.0.0, Torch 2.7.0+cu128, NumPy 1.26.0,
cmaes 0.12.0; NVIDIA GeForce RTX 4090, driver 580.196.07; physics dt 0.002 s.
Imported mass was 16.086999893 kg in every candidate, versus URDF total 16.087 kg.
Native PhysX armature and static/dynamic/viscous friction were read back and checked
against the applied candidate tensors. Repeat replay tolerances were 2e-5 rad
and 2e-4 rad/s (plus small relative tolerances).

Mean across per-joint RMSEs on the tiny synthetic final test:

===============  ==============  ===========  ============  ============  =============
Profile          Mode            Nominal q    Identified q  Nominal dq    Identified dq
===============  ==============  ===========  ============  ============  =============
deployment_30    position_only   0.00727432   0.00142800    0.09141593    0.01523075
deployment_30    position_ff     0.00722029   0.00142276    0.09600701    0.01585434
reference_20     position_only   0.01157864   0.00166769    0.13261411    0.01766248
reference_20     position_ff     0.01148442   0.00175665    0.13683671    0.01857602
===============  ==============  ===========  ============  ============  =============

Position units are rad; velocity units rad/s. These are synthetic execution
checks, not Go2 hardware accuracy estimates. One model passed the fit/validation
intersection; two weak sensitivity directions remain. The main fit and all
refits have unresolved optimizer error from the tiny budget. The export correctly
retains **insufficient evidence**, full prior bounds, and blocks default ensemble
sampling. This run cannot establish experimental uncertainty or ground fidelity.

Evidence and artifacts
----------------------

``four_condition_synthetic_check.json`` records the four-condition runtime/API audit,
implementation hashes, frozen model/manifest/ensemble hashes, selection thresholds,
convergence status, per-mode/per-joint final-test metrics, ensemble predictive
diagnostics, artifact/log hashes and fresh-process replay differences.
The historical ``synthetic_check.json`` from ``882e713`` and the prior local
``paired_synthetic_check.json`` are preserved separately; neither is evidence
for the current four-condition pipeline. Full local artifacts
are under ``/tmp/hcr-sysid-four-check`` and the log is
``/tmp/hcr-sysid-four-check.log``. Temporary artifacts are not installed models.
``deployment_audit.json`` identifies the inspected local DDS source files by SHA256;
all four hashes were rechecked unchanged for this refinement;
that external deployment directory had no Git revision metadata.

The container's extension resolver emits a URDF-version constraint diagnostic
while continuing with its loaded importer. Empty visual-reference and renamed
material-path warnings remain. The native parameter, mass and repeat-replay checks
pass; rendering quality was not assessed. The optional launcher preloads the
container's libstdc++ to avoid an unrelated Matplotlib CXXABI import failure.

Earlier attempts exposed an importer API mismatch (adapted without modifying
installed libraries), massless fixed-link auto-inertia (fixed by preserving
inertias while merging fixed links), headless STOP-loop shutdown (unsubscribed),
and a graceful native extension teardown segfault. The final CLI uses Kit's
normal fast shutdown only on successful completion. Failures print/flush the
traceback and explicitly exit 1 before native shutdown can mask them. A dedicated
subprocess regression verifies this behavior. No validation claim is based on
an exit code alone; the final run includes the completed evidence artifacts.

Known limits
------------

No physical recordings were supplied, so hardware/transport timing, geometric
clearance, estimator bias, friction-model adequacy and physical uncertainty remain
unvalidated. SDK2 Python is best-effort, not hard real-time. The bootstrap/profile
ensemble is empirical, not a confidence region; new independent sessions and
operating conditions are required. Ground-contact fidelity is outside scope.
The opt-in training helper supports full-batch resets and has not trained a policy.

Changed-file inventory for the refinement
-----------------------------------------

Existing implementation changes: ``sysid/{cli,config,data,trajectory,collection,
replay,optim,analysis}.py``, ``sysid/configs/go2.json``,
``sysid/adapters/{__init__,go2_transport}.py``, and ``tests/test_sysid.py``.
New implementation/configuration: ``sysid/protocol.py`` and
``sysid/configs/go2_paired.json``.

Documentation/evidence: ``docs/go2_sysid_phase1.rst``, this file and new
``docs/sysid/four_condition_synthetic_check.json``. PACE sources, LICENSE, NOTICE and pinned
revision remain byte-identical (all manifest hashes verified). The IsaacLab backend and training defaults are unchanged. The same physical
parameters are shared across all controller/excitation conditions. Full current implementation hashes
match the native check's recorded provenance.
