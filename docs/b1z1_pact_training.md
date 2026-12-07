# B1Z1 PACT Training

The differential-compliance formulation is the default for IsaacLab B1Z1 PACT training
entry points on `legged_manip_diff_comp`. `train.py --task=b1z1_pact` and registered
PACT ablation/position-baseline tasks select it automatically; no `--variant` or
special OnDemand script is required. Existing evaluation, continuation-only,
UniFP and FACET entry points remain unchanged. The legacy `b1z1_pact_pos`
implementation and non-B1Z1 simulator paths are not redirected. No full training
run was launched for validation.

## Configuration

`B1Z1PACTCfg.tracking_curriculum` in `b1z1_pact_config.py` owns all three linked
schedule bounds. `b1z1_pact/training_curriculum.py` consumes the resolved section;
there are no independent defaults or bound overrides in the CLI. The seven
trained variants 6/7/8/9/10/11/15 and
recruitment variants 13/14 preserve their action and physics switches. Variants
4/5 keep unconditioned/concatenation architectures rather than being made FiLM.

| Setting | Fresh behavior |
| --- | --- |
| FiLM V02 input | 40 preprocessed tracking-history features + 12 current profile coefficients, from initialization |
| Migration/freezing | None; all intended parameters train from update zero |
| Observation/history | Existing 93-D signed-profile layout and history order |
| Environment count | Registered default, currently 10,240; explicit CLI override supported |
| Control timing | 50 Hz (`control.dt=.02`), four physics substeps; the B1Z1 adapter overrides generic `sim.dt` |
| Gait/air-time | Continuous 0.64 s clock, compliant-reference walking activation; weights unchanged |
| Compliance | EE .005 m/N; planar base [.060,.040] (m/s)/N; yaw .015 unchanged; offset norm cap .30 m |
| Mechanics | Original full randomized joint mechanics from the first update, no diagnostic midpoints |
| PPO | Original 24 steps, 5 epochs, 4 minibatches, optimizer/LR/entropy settings |
| Budget/cadence | Registered defaults, currently 27,500 updates and saves every 100 |
| Tracking sigma | Configured by `tracking_curriculum.sigma_initial/final` (currently 1.0 to .25); reward coefficient unchanged |
| FK deadband | .025 to .010 m per coordinate; set `tracking_curriculum.fk_final = .005` for sensitivity testing |

The sigma/deadband/mixture progress uses a .05 EMA of unloaded nominal EE
tracking quality, `exp(-2 * sum(abs(task_position - nominal_position)))`, measured
before terminal reset. Default quality thresholds are .50/.85. These are
configurable initial choices, not validated optimal thresholds. Unloaded means
actual EE/base force norms below .5 N. No observation or privileged actor input
is added. No nominal tracking reward is introduced.

The target fraction grows to .60 with that progress. The remaining fraction uses
the native random interaction/profile distribution, without layering the old
fixed +X restricted episode sampler beneath it. This preserves native physical
force magnitudes and its curriculum. Targeted plateaus are 3--5 s, ramps remain
.5 s, and recovery is at least 3 s before the held nominal goal can change.
Production readiness requires arrival at the nominal goal (8 cm tolerance) after
the interpolated approach. Timeout/rejected setups receive no targeted force.

## Coverage And Feasibility

Targeted family proportions remain .30 yielding, .30 matched protected, .20
recruitment, .10 mixed, .10 unloaded. Pairs share pose, force and magnitude and
are accepted/rejected together. Force onset remains independently readiness
qualified, so realized loaded exposure need not match proposed episode counts.
Intermediate coefficients span .4--1.0. Force resultants remain 40--50 N.

Directions include six axes and all twelve signed XY/XZ/YZ diagonals, each with
unit norm. Mixed profiles protect one of the two loaded axes. Base-off/on profiles
are crossed with every family. Nominal proposals are uniform within 3 elevation
by 2 radius bins, with original yaw bounds. Loaded exposure feeds bounded inverse
square-root proposal weighting for bins, directions and base profiles. This
corrects sampling imbalance but does **not** guarantee equal feasible exposure.
Rejected and missing strata remain visible in the exported counts.

Immediately before loading, realized joint, workspace and collision probes are
checked separately. Ample requires each local gate below .1 and a finite-travel
witness; restricted requires at least one gate above .5. Protected setups use
their paired counterfactual coefficient when checking headroom. Recruitment
cases with workspace/collision restrictions are combined restrictions, not
claims of isolated joint-limit recruitment. Unavailable realized setups are
skipped, never relabeled as successfully loaded trials.

The local 4 cm recruitment probe is unchanged. A separate weighted DLS solve,
joint-margin clamp, and FK endpoint check tests the full candidate displacement.
Up to three bounded failed-candidate refinements recompute FK, Jacobian, and
directional headroom; the endpoint tolerance remains .025 m. Existing fixed-count configuration probes
and swept EE sphere/box/capsule checks still apply. The accepted target is shortened
through the existing path limiter, with the existing filter-state correction and
base antiwindup. Raw demand remains available to recruitment. Recovery anchors
also require this finite-travel witness.

This is a bounded numerical witness search, **not** a global IK solver, full-arm
collision certification, or proof that the learned robot can execute the reference. It can
reject reachable targets. Incompatible recovery still terminates the affected
robot through existing failure handling; no failure masks or bounds are relaxed.

## Physics Supervision

The fresh privileged dynamics packet appends eight 19-joint blocks: armature,
passive damping/stiffness, drive position/velocity targets, static/dynamic friction
efforts, and viscous friction. They are in configured joint order and never enter
the actor. Device-side IsaacLab buffers are checked against PhysX property
readbacks at initialization and after the smoke run.

Inspection used the installed IsaacLab `articulation.py` and PhysX tensor API
107.3.26, with Isaac Sim 5.1. These APIs distinguish friction efforts from a
dimensionless contact coefficient. Older, unverified simulator semantics fail
explicitly on this fresh path; no simulator was upgraded.

BARD adds armature to joint-space inertia and passive drive/slip/viscous terms
to its bias. Representation rollout, actor rollout, and both feedforward teachers
share the corrected mechanics. The existing interval-averaged executed PD/FF
torque remains on the RHS exactly once; force/GRF timing and gradients through
frozen GRF decoders are unchanged. Legacy 180-D packets retain legacy mechanics.

Static friction at rest is set-valued and is **not** replaced by
`static_coefficient * sign(velocity)`. Its near-rest fraction is logged. The
continuous-time model does not exactly reproduce PhysX's implicit stiction,
drive/contact solver, or foot contact-point moments. Oracle results below measure
the residual rather than claiming exact simulator parity.

## Diagnostics And Resume

`report.json` includes accepted and actually loaded counts/seconds in
family/pose-bin/direction/base-profile strata, setup failures, pre-load gate
components, loading/recovery tracking statistics, accepted offsets and base
requests/motion. Estimator errors are measured at the matching pre-state, using
existing normalized labels converted back to physical units. Controlled arm
joints and held wrist/gripper rollout errors are logged separately. Counts are
robot-control intervals, not independent policy replicates.

Fresh checkpoints store configuration/optimizer/curriculum state through the
existing strict runner contract, plus tracking-quality and exposure counters.
Aggregate diagnostics are also persisted. Resume restores the saved visualization
indices before strict comparison: these otherwise depend on import-time randomness,
not the training seed. No physics/optimization contract checks are bypassed.
`--resume` accepts only matching PACT training checkpoints. `--max_iterations` retains
the original train.py meaning: updates in this invocation, additional on resume.
Global curriculum counters are restored, not restarted. Physical episodes restart;
this is not bitwise simulator replay. Old 40-input or migrated continuation
checkpoints are not silently accepted.

## Commands

Optional FiLM Cartesian error coordinates, checkpoint compatibility, and the
finite-travel correction are documented in [the focused validation note](b1z1_travel_film_coordinates.md).
Spherical conditioning remains the default; no separate training script is needed.

From the repository root, with the existing Isaac Lab environment activated:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
python -u legged_gym/scripts/train.py \
  --task b1z1_pact --seed 1 --gpu cuda:1 --headless \
  --num_envs 10240 --max_iterations 27500
```

Existing local/Unity task-specific launchers work unchanged. They select the
method through `--task`, preserve underscore-style CLI options and the original
`logs/b1z1/<experiment>/<timestamp>_<run-name>` output namespace. Fresh runs need
no checkpoint. There is no separate training launcher. Internal training support
lives in `legged_gym/envs/b1z1/b1z1_pact/training.py`. New checkpoints use
`pact_training` metadata and the `tracking_curriculum` config section; TensorBoard
uses `PACT/`. The earlier development keys are renamed on read only, without
altering weights, optimizer state, numerical settings or source hashes. All other
contract checks still apply and can reject an incompatible checkpoint.

Inside the established Unity allocation (IMAGE, REPO, RUN_DIR, RUNTIME_DIR,
scheduler CUDA visibility and EULA environment as in the existing launchers):

```bash
module load apptainer/latest
export SLURM_EXPORT_ENV=ALL
srun /bin/bash "$REPO/containers/isaaclab/run.sh" script b1z1_pact_unity.sh \
  --seed=1 --num_envs=10240 --max_iterations=27500
```

The script uses container `cuda:0` without changing scheduler visibility. No
source checkpoint is needed. Jobs were not submitted during this work.
For an ablation, keep its existing task-specific Unity script. Ordinary
`--resume --load_run ... --ckpt ...` resolves the source in that task's original
namespace, then applies the strict PACT contract. Old pre-profile checkpoints
are rejected, not silently migrated or restarted. The removed opt-in launcher used
a total-budget interpretation on resume; the unified interface deliberately
retains the original train.py additional-update interpretation instead.

Bounded validation commands (new output directories required):

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -u legged_gym/scripts/train.py --task b1z1_pact --pact_smoke --max_iterations 20 \
  --num_envs 64 --gpu cuda:1 --headless --pact_output_dir analysis/pact_smoke

SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -u legged_gym/scripts/train.py --task b1z1_pact --pact_smoke --pact_oracle_only \
  --num_envs 64 --gpu cuda:1 --headless --pact_output_dir analysis/pact_oracle
```

Smoke mode compresses only the progression/force/PINN schedules and approach
duration, not mechanics ranges or readiness/geometry checks. A fresh untrained
policy may never qualify for loading. Do not loosen those checks to manufacture
smoke coverage. Deterministic tests separately exercise successful readiness,
plateau and release transitions.

`--pact_preflight_only` writes resolved configuration without initializing the
simulator. Change `tracking_curriculum.fk_final` in `b1z1_pact_config.py` for the
optional tighter sensitivity setting; there is no CLI override.
None of these test switches is needed by normal local/Unity launches. Historical
validation reports retain their original commands from before consolidation.

## Validation

- Config ownership/module consolidation: 182 tests passed, including custom
  bounds propagating from PACT config into full/position/ablated training,
  removal of the bound CLI flag, nonmutating checkpoint-key normalization,
  existing evaluation regressions and all applicable mocked Unity launchers.
  The numerical defaults are unchanged. No GPU training was rerun for this
  configuration/naming change.
- Training-entry consolidation: 164 focused and launcher tests passed, including
  all task configurations, real CLI parsing, task routing, isolation, resume
  rejection and mocked existing Unity dispatch for every applicable script.
  An additional PINN-CLI suite passed 16 checks; two pre-existing Go1/Go2
  default-weight assertions failed identically using the unchanged HEAD parser.
  Shell syntax and diff-whitespace checks passed. This consolidation did not
  rerun GPU training or execute Unity jobs.
- Focused CPU/regression suite and separate GPU regressions are recorded in
  `pact_training_validation.json`, including historical commands and skipped checks.
- Final 64-environment, 20-update CUDA smoke: 82.97 seconds for the reported
  training interval, finite gradients, and accepted setups in all five families.
  Only one yielding episode qualified for 0.58 robot-seconds of loading; no
  targeted recovery samples were reached. This does not establish balanced actual
  loading or sustained recruitment. Earlier failed/less-complete runs are retained.
- Strict continuation restored update 20 and completed two more updates without
  restarting the schedule (20.14 seconds). A separate 17-action variant-7 smoke
  completed two updates (19.97 seconds). Both had finite gradients and zero valid
  references beyond the 30 cm cap. These short timings include warmup effects and
  are not throughput estimates for 10,240 environments.
- Infeasible recovery placeholders are explicitly invalid/terminal, not valid
  accepted references. The final 20-update run recorded 59 invalid samples beyond
  30 cm. The subsequent resume distinguished 22 such samples from zero valid cap
  violations, and recorded 26 terminal recovery failures. Do not hide these events
  or interpret their placeholder offsets as permitted yielding.
- Realized joint-mechanics packets matched PhysX property readbacks before/after
  training. Full randomized ranges remained enabled in both action modes.
- Oracle comparison: 1,536 valid transitions at each low/mid/high joint-mechanics
  setting; no resets. Controlled-arm RMSE (rad/s): midpoint 1.1553 to .3153,
  high endpoint 1.0017 to .1840. Low endpoint unchanged (3.7147). Held wrist/gripper:
  midpoint 3.6159 to .3154; high 3.0324 to .1414.
- Raw reports/configuration/diffs are under `analysis/dico_fresh_validation`.
  Each report identifies the tested source revision/working-tree changes; the
  compact report is `docs/pact_training_validation.json`.

These checks establish parts of the training machinery, not improved learned
compliance. Loaded coverage and sustained recruitment still need validation with
a policy that can reach the prescribed setups. No full training or Unity job was run.
