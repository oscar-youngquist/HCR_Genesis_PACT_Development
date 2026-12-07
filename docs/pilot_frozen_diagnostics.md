# Frozen PILOT diagnostic comparisons

This is evaluation only. No weights, controller, reference equations, training
settings, simulator implementation, or original results are changed.

## Mechanics and inference

`eval_b1z1_pilot_compliance.py` now fixes joint mechanics in **all** modes.
Saved final ranges apply to this checkpoint because its domain-randomization
curriculum is disabled. Singleton ranges are installed before environment
construction: armature 0.015, static friction 0.10, passive damping 0.40,
Kp/Kd and motor multipliers 1. Passive stiffness stays disabled/zero.
Unrelated mass/contact/delay settings are not midpointed. The current backend
supports common scalar ranges; structured unsupported ranges fail explicitly.
Joint order is mapped from PhysX to configured DOF names for readback.
Isaac Sim 5 friction is read using `get_dof_friction_properties()[...,0]`,
the same array written by Isaac Lab, not the deprecated coefficient getter.
Dynamic/viscous friction components are also recorded, not overwritten.

Readbacks are asserted after construction, each manual batch reset, and final
automatic resets. Missing backend read APIs are explicitly marked unavailable.
Separate actor copies verify deterministic native/helper parity through seven
history advances and a partial reset. Stochastic playback uses an independent
Torch generator and a detached clamp of learned standard deviations; it does
not modify checkpoint parameters or advance FiLM twice.

## Protocols

- `original-controls`: P1--P4 unloaded, previous geometry-selected pose and
  16-second timing, three predefined initial states. Compare the old ZIP.
- `native`: 32 fresh complete episodes per sampling mode. Restore saved global
  iteration, force/reward/command curricula and native scenario sampler. Keep
  saved noise, non-joint randomization and actuation settings; fixed joint
  midpoints are an intentional departure from randomized training. No runner,
  optimizer or PINN backend is constructed.
- `matrix`: two specified spherical poses, base compliance zero or planar 0.5,
  X-only, Z-only and protected EE profiles; four loaded and three matched
  unloaded cases per pose/base setting, each with three initializations.
  Load onset 8 s, 0.5 s ramps, 2 s plateau, 5 s recovery. Four-second plateau
  repeats extend the horizon by two seconds, preserving recovery duration.

Native RNG is reseeded identically for each batch across modes; policy draws
have a separate generator. Initial states/commands/profiles are exported.
After behavior-dependent resets, native streams need not remain paired.
These repetitions are **not independent training seeds**.

The bounded suite triggers intermediate latent/action modes when EE L1 differs
by both >0.02 m and >20%, or failure fractions differ by >=0.1. It repeats the
lowest/highest compliant-axis plateau-RMSE conditions with the longer hold
(lexical ties). This selects diagnostic examples, never excludes population
results. Native-environment scripted checks trigger when native mean EE L1
<0.15 m with <10% failures and a controlled compliant-axis RMSE exceeds 0.15 m.
Thresholds are diagnostic routing rules, not policy-success claims.
`--sampling-factorial` explicitly collects both intermediate modes even below
that trigger. This supplemental option was chosen after observing a roughly
23% relative A/B difference below the 2 cm absolute threshold; it adds evidence
without changing any completed trial, force, pose, checkpoint or controller.
`--environment-comparison` similarly requests the non-joint follow-up even below
the conservative automatic 0.15 m threshold. It was selected because the higher
pose's +X error was about 0.14 m on a 0.20 m request. Scripted forces remain the
only disturbances; native observation noise, mass/CoM, contact friction and
execution delay settings are restored, not unrelated pushes or branch bias.

## Recording conventions

`interval_start` timestamps actor predictions, observations and FiLM histories.
`time` timestamps successor measurements and accepted endpoint references.
`explicit_labels_at_action` is the native measured estimator target at the
input boundary, not the newly imposed next-interval force. Predictions retain
native normalization, with scaling vectors in metadata. No privileged fields
are passed to the actor. Position actions precede feedforward actions; joint
ordering and action scaling are in the resolved environment configuration.
EE task coordinates are heading-relative/base-relative XY and absolute world Z.
EE velocities include mixed-frame transport; forces act ON the robot.
Canonical world EE velocity is `ee_link_velocity_world`, at the gripper-link
origin. The initially collected `ee_velocity_world` used Lab's legacy
`body_lin_vel_w` alias, which is the body's **CoM** velocity; that raw field is
preserved, not relabeled as an origin measurement. `report/link_velocity/`
supplements every trajectory by inverting its recorded mixed-coordinate
velocity with measured base xy velocity and yaw transport (world-z velocity
was already retained directly). New recordings additionally capture the origin
velocity directly; the inverse conversion is checked against those samples.

Only valid pre-failure samples contribute tracking statistics. Terminal
successors and failure reasons are captured before reset. Native timeouts are
completed episodes, not falls. Counts/durations accompany conditional results;
empty measurements remain unavailable. Raw/intermediate reference stages are
recorded directly rather than inferred from legacy aliases.

## Commands

From the worktree, with the existing Isaac Lab conda environment active:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_pilot_frozen_diagnostics.py \
  tests/test_pilot_targeted_eval.py tests/test_pilot_compliance_eval.py \
  tests/test_pilot_reference_diagnostics.py

python legged_gym/scripts/run_pilot_frozen_diagnostics.py \
  --gpu cuda:1 --num-envs 8 --native-episodes 32 \
  --sampling-factorial --environment-comparison \
  --output-dir analysis/pilot_frozen_diagnostics/study

MPLBACKEND=Agg python legged_gym/scripts/analyze_pilot_frozen_diagnostics.py \
  --root analysis/pilot_frozen_diagnostics --zip
```

The launcher preserves completed directories and stops on incomplete attempts.
It never stops other jobs. Choose a new directory for a deliberate rerun.
The single-evaluation CLI also accepts `--diagnostic-mode`, `--scenario-names`,
`--plateau-s`, `--latent`, `--actions`, and `--native-environment`.
The checkpoint must hash-match `pilot_targeted_nov26_results.zip`, or be a
validated full-PILOT profile-FiLM continuation whose saved source SHA256 matches
that bundle. Continuation filenames must be selected explicitly; automatic
latest-model selection still excludes continuation/smoke checkpoints.

## Fine-Tuned Checkpoint Rerun

The downloaded `continuation_009750.pt` has 9,750 completed continuation updates,
next global iteration 32,951, and 52-input profile FiLM. Its saved contract's
initial sigma is 1.0; evaluation explicitly restores checkpoint-time sigma 0.5
from the validated continuation schedule. Native playback uses the saved 60%
targeted overlay, while controlled protocols disable scenario sampling. New
targeted family IDs are 5--9; IDs 0--4 retain their native meanings. Configuration,
checkpoint ancestry and source checks are not bypassed.

```bash
python legged_gym/scripts/run_pilot_frozen_diagnostics.py \
  --run logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved \
  --checkpoint continuation_009750.pt --gpu cuda:1 --num-envs 8 \
  --native-episodes 32 --sampling-factorial --environment-comparison \
  --reference-study analysis/pilot_frozen_diagnostics/study \
  --output-dir analysis/pilot_finetuned_009750_diagnostics/study
```

`--reference-study` fixes the longer-hold/native-environment follow-up conditions
to the previous selection instead of selecting new cases based on new results.
Add `--preflight-only` with a separate output directory for CPU-only strict-load,
saved-contract and deterministic inference checks across all three protocols.
Preflight does not collect episodes or certify simulator mechanics readbacks.

On 2026-12-04 these three preflights passed with zero maximum inference error.
The first attempt was blocked by mismatched NVIDIA kernel/library versions.
After GPU access was restored (driver 580.196.07), the unloaded physical smoke
completed with verified joint readbacks, exact inference parity, unchanged
weights and once-per-interval references. The complete suite is recorded under
`analysis/pilot_finetuned_009750_diagnostics`; `RUN.sh` reproduces the commands.
The report compares controlled outcomes against the corrected pre-finetuning
study, not against its earlier incorrect mechanics. Native before/after playback
has different sampler distributions and does not isolate changes in weights.
See the execution ledger and validation reports for completed checks; no driver
changes, job interruption or training was performed by this evaluation.

The completed rerun passed 65 CPU tests and collected all 236 diagnostic trials
plus the smoke. All recording/mechanics/inference checks passed. Two native
sampled-action episodes terminated on roll; all 108 scripted trials completed.
The elevated-pose +X plateau RMSE remains about 12.8 cm. Controlled matrix mean
episode world EE L1 error increased from 3.42 to 5.17 cm; validation success must
not be read as improved task performance. Native initial states/commands match,
but only 75/96 cross-mode pairs also match profiles after sampling streams
diverge. Detailed limitations and outputs are in the bundle's README.txt and
report/FINDINGS.md. Suite subprocess wall time was 1,453 s on an RTX 4090,
excluding the smoke (203 s), analysis and packaging.

## Executed validation (2026-12-01)

The complete study collected 236 trials: 12 original unloaded controls, four
32-episode native sampling modes, 84 matrix trials, six longer-hold trials,
and six native-environment comparisons. No study trial terminated in failure.
One earlier infrastructure smoke stopped at the friction readback assertion;
it is preserved separately and is not a policy outcome. The corrected one-trial
smoke completed. All 78 focused/regression CPU tests passed (two plotting
deprecation warnings). Readback, frozen-weight, force alignment, once-per-step
reference advancement and deterministic inference checks passed. The 128 native
episodes have exactly matched initial states/commands/profiles across modes.

The bundle contains raw NPZs, scenario/configuration metadata, command/execution
ledgers, tests, compact plots, per-trial/axis and condition summaries, and code.
Use `report/FINDINGS.md` for measured results; these are repeated evaluations of
one checkpoint, not evidence of improved training or broad robustness.
