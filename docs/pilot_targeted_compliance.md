# Targeted Frozen PILOT XYZ Evaluation

This opt-in study extends the existing compliance evaluator without changing
training, production references, controller execution, or policy architecture.
It restores the saved production contract, requires matching source hashes, and
rejects `--candidate`. The default run is
`Nov26_10-36-04_b1z1_pact_improved`; numeric checkpoint selection remains explicit
or highest numeric `model_<iteration>.pt` in that exact run.

## Reproduction

From the HCR worktree, with `lr_lab_cupiqp` activated:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
TORCHINDUCTOR_COMPILE_THREADS=1 \
python -u legged_gym/scripts/eval_b1z1_pilot_compliance.py \
  --targeted --checkpoint 23200 --gpu cuda:1 --headless \
  --num-envs 4 --repetitions 3 \
  --output-dir analysis/pilot_targeted_nov26/results

python legged_gym/scripts/plot_b1z1_pilot_compliance.py \
  analysis/pilot_targeted_nov26/results
```

Use a new output directory for a new run. `--validate-only` performs checkpoint,
configuration, geometry and strict CPU inference checks without a simulator.
`--force-n` defaults to 40 N resultant, `--compliant-coefficient` to 1, and the
CLI environment default remains 64. Four environments reduce peak memory and
run the same 78 trials in 20 batches. No optimizer or training runner is created.

## Protocol

Explicit scenario records contain the profile, force vector, common nominal
pose and ramp/hold schedule. Coefficients are EE `[-x,+x,-y,+y,-z,+z]`, followed
by base `[-x,+x,-y,+y,-yaw,+yaw]`. P1 is `[1,1,1,1,0,0]`, P2
`[0,0,0,0,0,1]`, P3 `[0,1,0,0,0,0]`, and P4 `[1,0,0,1,0,0]`.
P1-P3 each receive six axial loads; P4 receives four normalized XY diagonals.
One unloaded control per profile gives 26 conditions. All base coefficients
and nominal base commands are zero. The robot base remains physically free.

Three predefined initializations (zero and small symmetric yaw/XY/joint
perturbations) are repeated across every condition. Actual root/joint states
are checked across pairs, not inferred from matching RNG seeds. These are
fixed evaluation repetitions of ONE trained policy, not training seeds or a
randomized robustness sample. Shared RNG seed is 0. Stochastic observations,
domain randomization, unrelated pushes and torso loads are disabled.

The common nominal pose is chosen before rollouts from a finite FK grid by
worst-direction local capability, EE clearance and radius preference. All
requested offset paths must satisfy spherical, forbidden-box, ground and
swept EE checks. This frozen-link/local-probe certificate is not a full-arm
IK certificate. The robot starts at its native pose, not the FK witness, and
uses the existing smooth 3 s nominal approach. The nominal goal then stays fixed.

Each trial lasts 16 s unless native failure occurs: settle through 5 s, ramp
5-6, hold 6-10, ramp down 10-11, recovery 11-16. Actual ON-robot force is rotated
from current heading to world at the interval start and held for that interval.
The same force enters the existing physical application and reference paths.
Vertical is world-z. The .005 m/N gain requests 20 cm axially or 14.14 cm in each
compliant diagonal component. Restrictions are recorded, never removed to make
the policy succeed. Base recruitment gates can activate while zero base gains
still request exactly zero base motion.

## Data And Statistics

`metadata.json` contains checkpoint SHA256, source revision/hashes, resolved
configuration, geometry evidence, control/physics timesteps, frames and commands.
`trial_manifest.json` contains all planned initializations and scenarios.
Each `seed_0/<condition>/trial_####.npz` retains native-resolution numeric
transitions through the terminal sample; its JSON records outcome and actual
initial state. No post-failure samples are substituted or rerun as successes.

`time` is successor time; `interval_start` is action/force time. Accepted mixed
task references are matched to the physical successor before reset. EE task
XY is base-relative and heading-aligned; Z is world height (meters). Reference
and measured velocities are mixed-coordinate derivatives (m/s). Base velocity
is heading XY (m/s), yaw rate rad/s; root quaternions are XYZW. Root world
positions include environment origins. Joint positions/velocities/torques are
rad, rad/s, N m in resolved `asset.dof_names` order. Raw actions retain native
network units; controller scaling/gains are in metadata. The stored actual
initial-state vector is `[q, qd, root_position-minus-environment-origin, quat]`.

`reference_stage_*` are detached snapshots of the single production reference
update: raw signed request; capped, workspace-bounded and combined-geometry
equilibria; filtered candidate; accepted endpoint. Subtract their corresponding
diagnostic nominal position when computing offsets. A combined restriction is
not attributed uniquely to collision versus joint geometry. Legacy offset and
clipping aliases are not used. Stored `clipped` comes from compliance.target.
Its frequency is a whole-vector indicator repeated across XYZ rows; the
stage-to-stage changed fractions and signed differences are componentwise.

`per_axis.csv` reports signed baseline-corrected displacement, peak absolute
excursion, MAE/RMSE to the accepted reference, absolute nominal error, base
motion and restriction stages separately for X/Y/Z. Baseline is (4,5], settled
plateau (7,10], late recovery (14,16]; ramps, full loading, plateau and recovery
are also exported. Baseline correction uses each trial's own measured/reference
baseline, not an unloaded control subtraction. Missing/incomplete windows are
flagged; missing quantities are null, never zero. Terminal/failure samples are
preserved but excluded from tracking means. Setup tracking failure is reported
separately using the existing 0.15 m preload threshold, never used to discard
a trial. Every attempted failure stays in outcome denominators.

`per_trial.csv`, `aggregate.csv` and `summary.json` preserve counts and equal
trial means/sample SD within each condition. Time samples are not independent
replicates. `validation.json` independently audits saved forces, timestamps,
raw demand, paired states, zero base/torso inputs and frozen weights. Plots are
regenerable from these files without inference. Times New Roman is preferred,
with DejaVu Serif fallback; PDF text is embedded as TrueType.

## Shared ZIP

After unpacking, plots and the independent trajectory audit can be regenerated
without this repository, a checkpoint, CUDA or Isaac Lab. From the package root:

```bash
MPLBACKEND=Agg python code/legged_gym/scripts/plot_b1z1_pilot_compliance.py results
```

Only NumPy and Matplotlib are needed for this command. `dependencies.json`
records the original package versions; `provenance.json` inventories files and
hashes. The included collection entry point still requires the original repo
and checkpoint to repeat the physical evaluation. No checkpoints, observation
histories, training logs or TensorBoard files are included.
