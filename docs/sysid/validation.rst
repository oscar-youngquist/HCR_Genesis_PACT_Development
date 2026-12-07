Phase-1 implementation checks (2026-12-07)
========================================

These are synthetic software checks, NOT physical Go2 validation. No hardware,
policy inference, ground refinement or RL training was executed.

Focused tests
-------------

Command::

    PYTHONPATH=/tmp/hcr-sysid-deps:. python -m pytest -q tests/test_sysid.py

Result: **46 passed**. Coverage includes two-joint non-robot fixtures; joint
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
      --out /tmp/hcr-sysid-verified

Result: **completed with exit status 0** and ``smoke.json`` reporting PASS.
The check generated five short fixed-base Go2 sessions in IsaacLab, used measured
nonzero initial velocities, asserted repeat replay agreement, fit two CMA-ES
generations, ran two whole-group bootstrap refits plus three operating-condition
refits, evaluated sensitivity/profile directions, selected/froze on validation,
and compared nominal vs identified on an untouched synthetic final-test session.
No substitute simulator was used for this check.

Runtime: IsaacLab 0.54.2, Isaac Sim 5.1.0.0, Torch 2.7.0+cu128, NumPy 1.26.0,
cmaes 0.12.0; NVIDIA GeForce RTX 4090, driver 580.196.07; physics dt 0.002 s.
Imported mass was 16.086999893 kg in every candidate, versus URDF total 16.087 kg.
Native PhysX armature and static/dynamic/viscous friction were read back and checked
against the applied candidate tensors. Repeat replay tolerances were 2e-5 rad
and 2e-4 rad/s (plus small relative tolerances).

Mean across per-joint RMSEs on the tiny synthetic final test:

================  ====================  ========================
Model             Position RMSE (rad)   Velocity RMSE (rad/s)
================  ====================  ========================
original nominal  0.01186887            0.14185578
identified        0.00164352            0.01862429
================  ====================  ========================

These are not Go2 hardware accuracy estimates. There were two weak sensitivity
directions and just one retained plausible model; the exported result correctly
states **insufficient evidence**, retains full prior marginal bounds and blocks
default ensemble sampling. Two tiny bootstrap replicates cannot support parameter
uncertainty. This smoke checks plumbing, not statistical recovery or coverage.

Evidence and artifacts
----------------------

``synthetic_check.json`` commits the runtime/API audit, source/assets hashes,
model identity, final-test per-joint metrics, and log hash. Full local artifacts
are under ``/tmp/hcr-sysid-verified`` and the log is
``/tmp/hcr-sysid-verified.log``. Temporary artifacts are not installed models.
``deployment_audit.json`` identifies the inspected local DDS source files by SHA256;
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

Changed-file inventory
----------------------

Existing files changed: ``.gitignore``, ``pyproject.toml``,
``legged_gym/envs/__init__.py``,
``legged_gym/envs/go2/go2_sysid/go2_sysid.py``,
``legged_gym/envs/go2/go2_sysid/go2_sysid_config.py``, and
``legged_gym/scripts/sysid/run_go2_sysid.py``.

New implementation: ``sysid/{__init__,__main__,cli,config,data,trajectory,collection,
replay,optim,analysis,plot,training_example}.py``, ``sysid/configs/go2.json``,
``sysid/adapters/{__init__,go2_transport,isaaclab}.py``,
``scripts/run_sysid_isaaclab.sh``, and ``tests/test_sysid.py``.

New documentation/evidence: ``docs/go2_sysid_phase1.rst``, this file,
``docs/sysid/deployment_audit.json``, and ``docs/sysid/synthetic_check.json``.

New attribution/reference files: ``third_party/pace/{LICENSE,NOTICE,README.rst,
SOURCE_MANIFEST.json}``, ``third_party/pace/scripts/pace/{data_collection,fit,
plot_trajectory}.py``, and ``third_party/pace/source/pace_sim2real/pace_sim2real/
{optim/cma_es,utils/pace_actuator}.py``.
