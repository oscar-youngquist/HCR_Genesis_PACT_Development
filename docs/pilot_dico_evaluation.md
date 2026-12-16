# Frozen Differential Compliance And Recruitment

This evaluation-only extension uses `eval_b1z1_pilot_compliance.py`, the existing
targeted-window statistics, native resets, force path and deterministic inference.
It does not change training, rewards, controller behavior or reference dynamics.

## Protocol

`--diagnostic-mode dico --manifest PATH` creates a geometry-selected manifest if
PATH is absent, or validates/replays it unchanged if present. Create it once and
reuse the identical file across checkpoints. Defaults: 40 N resultant, evaluation
seeds 0/1/2, three trials per condition, 64 parallel environments. Loaded and
unloaded controls share initial states and profiles; yielding/protected pairs
share forces and poses, differing only in the selected signed coefficient.

There are 160 conditions (1,440 trials at defaults):

- Response: three pose bands, six signed axial loads, yielding/protected profiles,
  and a separate unloaded control for each (72 conditions).
- Asymmetric XY: three pose bands, four normalized diagonal loads with profile
  `[0,1,1,0,0,0]`, plus matched unloaded controls (24 conditions).
- Recruitment: four planar directions, ample/restricted capability, yielding/
  protected EE profile, base off/on, and matched unloaded controls (64 conditions).

The pose bands are lower, elevated and lateral. Nominal poses are selected for
each direction within those bands to provide directional headroom; they are not
identical across different force directions. Contrasting profiles always share
the exact same pose. The finite FK grid checks spherical bounds, forbidden box,
ground and swept EE geometry, plus local DLS joint probes. Restricted witnesses
prefer joint gate >0.6 and workspace/collision gates <0.15; ample witnesses require
all three <0.15 and a feasible full compliant-offset path. Inadequate witness
searches are flagged, not silently discarded or replaced using policy outcomes.
Witness joints are NEVER used to reset the robot into an IK solution.

Nominal base commands are zero. Base-on uses `[.5,.5,.5,.5,0,0]`. Actual EE force
is rotated from the interval-start heading frame into world; it acts ON the
robot. The body is physically free. No torso disturbances or unrelated pushes
are applied. The shared saved physical contract and actual midpoint readbacks
are checked; mismatches fail explicitly. Method-specific controller gains and
action scaling remain saved values, reported in resolved metadata rather than
silently replaced. Non-joint randomization/noise and delay are disabled.

Timing: approach during 0-3 s, settle until 8 s; ramp 8-8.5 s, hold 8.5-10.5 s,
ramp down 10.5-11 s, recover 11-16 s. Baseline: 7-8 s; settled plateau: 9-10.5 s;
late recovery: 14-16 s. Terminal successor samples are captured before native
reset, retained, and excluded from valid pre-failure tracking statistics.

## Checkpoints And Actions

`--method` is a registered task name, not a plot label. Saved variant, action,
conditioning and physics flags are checked against the registered feature matrix.
The 17-action methods instantiate `B1Z1PPOPos`, not the legacy PACTPos class.
Coupled methods retain their 34-action interface. The frozen actor is strict-loaded
using saved architecture settings; no policy runner, optimizer, BARD or training
backend is created. Profile-FiLM continuation counters/contracts are validated.
Unsupported contracts, source changes or missing fields fail rather than falling
back to full PILOT. Actual checkpoints for other methods must be available to
certify their full simulator execution; synthetic interface tests do not do that.

## Commands

From this worktree with `lr_lab_cupiqp` activated:

```bash
export SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=.
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
python legged_gym/scripts/eval_b1z1_pilot_compliance.py \
  --diagnostic-mode dico --method b1z1_pact \
  --manifest analysis/pilot_dico_009750/scenarios.json \
  --run logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved \
  --checkpoint continuation_009750.pt --gpu cuda:1 --num-envs 64 --headless \
  --seeds 0 1 2 --trials-per-condition 3 --force-n 40 \
  --output-dir analysis/pilot_dico_009750/full

python legged_gym/scripts/analyze_pilot_dico.py \
  --runs analysis/pilot_dico_009750/full --zip
```

Use a new output directory for reruns. Add `--validate-only` to validate contract,
manifest and inference without simulation. Use `--scenario-names` for a smoke
subset; it does not rewrite or weaken the shared manifest. Seeds/count/force must
match the manifest; use another manifest file for a genuinely different protocol.

Run an ablation using its actual checkpoint and registered task, for example:

```bash
python legged_gym/scripts/eval_b1z1_pilot_compliance.py \
  --diagnostic-mode dico --method b1z1_pact_ab7_position_full \
  --manifest analysis/pilot_dico_009750/scenarios.json \
  --run /path/to/ab7/run --checkpoint continuation_009750.pt \
  --gpu cuda:1 --num-envs 64 --headless --seeds 0 1 2 \
  --trials-per-condition 3 --force-n 40 --output-dir analysis/dico_ab7

python legged_gym/scripts/analyze_pilot_dico.py \
  --runs analysis/pilot_dico_009750/full analysis/dico_ab7 \
  --output-dir analysis/dico_comparison
```

Other task names: `b1z1_pact_ab6_position_film`, `b1z1_pact_ab8_coupled_film`,
`b1z1_pact_ab9_representation`, `b1z1_pact_ab10_actor`,
`b1z1_pact_ab13_workspace`, `b1z1_pact_ab14_no_ee_recruitment`,
`b1z1_pact_ab15_no_channel_physics`. Select the exact downloaded filename, including
`model_<iteration>.pt` for original checkpoints. The implementation also accepts
registered none/concat conditioning if the strict saved contract/source checks
pass; it never changes their architecture to FiLM.

## Metrics And Limits

`dico_report/matched_per_trial.csv` retains signed XYZ task/world displacement,
same-profile unloaded adjustments, yielding-minus-protected contrasts, compliant
reference RMSE, protected loaded-axis deflection, unloaded-axis leakage, reference
stages, ratios, individual gates, recruited force/wrench, requested/accepted/
achieved base velocities, clipping, late-recovery absolute speed and counts.
Ratios use signed window means and require |denominator| >1e-4 m; they are not
clamped to [0,1]. Protected zero-reference ratios remain unavailable.

Actual pre-load joint/workspace/collision probes are read-only computations during
7-8 s. They do not call/advance the reference generator. Setup adequacy combines
nominal geometric eligibility, complete preload tracking and, for recruitment,
actual low/high capability gates. It is reported, never used to remove failures.
Loaded gates are the actual enabled recruitment contributions. An EE-only probe
does not certify full articulated collision freedom or IK feasibility.

`per_seed.csv` averages trials within evaluation seeds; `per_condition.csv` reports
equal-seed means and sample SD. These are repeated evaluations, not independently
trained seeds. Baseline-adjusted task-relative XY differs from world travel when
the base moves. The base `z` channel means yaw rate, not vertical velocity.
No unique compensation decomposition or aggregate method ranking is claimed.

The comparison command rejects different manifest hashes/scenario subsets/actual
non-joint physics and exports checkpoint-labeled per-condition rows without
pooling checkpoints. Resolved configuration comparisons remain accessible.
Representative traces are lexical, not selected for successful tracking.

The analyzer recomputes axis-specific preload probes from the recorded vector
fields and refreshes both collector and report CSVs. The original collector in
this run repeated the primary loaded-axis preload summary. This reporting
correction does not alter raw measurements or require recollecting trajectories.

Raw NPZ units: positions/reference stages are meters, velocities m/s, joint
positions/margins radians, joint velocities rad/s, executed torques N m, forces
N, and times seconds. Raw policy actions are dimensionless; saved control scales
and joint ordering are in `metadata.json`. The planar wrench order is
`[Fx,Fy,Mz]` (N, N, N m), and base vectors are `[vx,vy,yaw_rate]`.
Profiles, gates and phase fractions are dimensionless. Preload probe vectors
are meaningful only during 7-8 s and are zero placeholders outside that window.
Reference equilibrium/filter/accepted fields are positions, except explicitly
named `raw_displacement`, which is an offset from the recorded nominal position.
Workspace, cap and geometry stage differences are not interchangeable.

The ZIP contains raw compressed trial trajectories, manifest/configuration,
validation, commands, per-trial/seed/condition results, plots and code, but no
checkpoint or TensorBoard binaries. Plot font uses Times New Roman when installed,
otherwise DejaVu Serif; the choice is recorded.

## Response-Only Checkpoint Comparisons

Use `--scenario-groups response diagonal` to retain all 96 response/diagonal
conditions and their matched unloaded controls (864 trials at three seeds and
three repetitions), without editing the frozen manifest or running recruitment.
The evaluator restores the saved FiLM coordinate convention and supplies the
saved observation scales to the strict actor constructor. Legacy spherical
checkpoints must not inherit fresh-training Cartesian semantics.

After the usual `analyze_pilot_dico.py --runs NEW_OUTPUT` validation, compare
against a previously validated full run without rewriting its results:

```bash
python legged_gym/scripts/compare_pilot_response.py \
  --old analysis/pilot_dico_009750/full \
  --new analysis/pilot_dec09_comparison/full \
  --output-dir analysis/pilot_dec09_comparison/package
```

This requires the exact same manifest, attempted identities, midpoint mechanics,
actual nonjoint parameters and initial states (1e-5 absolute tolerance). It retains
all attempted trials in the overall tables. The additional matched-feasible
sensitivity requires both checkpoints and the matched controls/opposing axial
profile to pass existing setup checks, complete the window and avoid failure.
It is outcome-conditioned and must not replace the overall results. Empty
cohorts are unavailable, not zero. Summaries weight evaluation seeds equally;
these are not independent training seeds.

Signed axis responses, force-aligned separation, accepted-reference changes and
reference RMSE are exported separately. This compares trained systems with their
own saved references, not an isolated causal effect of policy weights. Paired
EE/force estimator accuracy is unavailable when the old DiCo trajectories omit
estimator outputs. Representative traces are chosen lexically by pose, not by
successful tracking. The comparison script writes compact tables and PDF/PNG
plots; it never runs simulation, training or changes the baseline recordings.
