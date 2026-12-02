# Seven-Method Profile-FiLM Continuation

Opt-in only. No ordinary task defaults, physics losses, reward weights, controller
settings, or production jobs are changed. The initial manifest is
`containers/isaaclab/pilot_profile_finetune_manifest.json`. Each run records the
checkpoint SHA256 and resolved settings; an unavailable or mismatched checkpoint
fails rather than falling back to another run.

## Method Contracts

| ID | Job Composer File (under containers/isaaclab) | Actions | Representation / Actor PINN |
| --- | --- | --- | --- |
| 6 | profile_finetune_ab6_pos_nopinn.sbatch | 17 position | off / off |
| 7 | profile_finetune_ab7_pos_pinn.sbatch | 17 position | on / on |
| 8 | profile_finetune_ab8_coupled_nopinn.sbatch | 34 coupled | off / off |
| 9 | profile_finetune_ab9_representation.sbatch | 34 coupled | on / off |
| 10 | profile_finetune_ab10_actor.sbatch | 34 coupled | off / on |
| 11 | profile_finetune_ab11_pilot.sbatch | 34 coupled | on / on |
| 15 | profile_finetune_ab15_no_channel_physics.sbatch | 34 coupled | on / on; FK and FF role losses off |

IDs 6/7 use the registered `B1Z1PPOPos`, **not** `B1Z1PACTPos`. They retain
the 93-D PACT observation bookkeeping and 17 learned joint-position actions.
The padding used by physical execution is not a learned torque head. All seven
retain supervised estimator heads even with representation physics disabled.
Saved per-method loss weights and switches are restored without replacing them
with full PILOT values. ID15's master FF enable remains false for either teacher.

All seven use the same function-preserving 40-to-52 FiLM input migration and
zero-padded Adam moments. Existing observations/history do not grow. Relative
updates 0--999 freeze new columns; 1000--1999 ramp targeted episodes to 60%;
2000--3499 reduce EE sigma from 1 to 0.5; 3500+ consolidate. Full mechanics
randomization remains enabled. Checkpoints save every 250 relative updates,
at stage boundaries and completion. There are no mid-training evaluations.

## Launch On Unity

Sync these files to the selected checkout before using Job Composer. Default
paths match the supplied scratch workspace, v02 checkout and existing
`isaaclab-hcr-v2.sif`; the image is never copied. Resource directives at the top
of each `.sbatch` file are editable in Job Composer. Shell variables do not
expand inside `#SBATCH`. Current request: one L40S, eight CPUs, 64 GB, one day;
adjust the time request to your measured runtime and continuation budget.

Each `.sbatch` loads `apptainer/latest`, exports `SLURM_EXPORT_ENV=ALL`, and
executes the shared dispatcher through `srun`. The dispatcher is
`launch_pilot_profile_finetune.sh`; it calls existing `run.sh` script mode and
`b1z1_pilot_profile_finetune_unity.sh`. Scheduler
`CUDA_VISIBLE_DEVICES` is preserved. Python uses the one visible `cuda:0`.
The complete source run directory, including saved configuration files, is
bound read-only at `/pilot_source/<run-name>`. Resume runs receive a separate
read-only `/pilot_resume/<run-name>` bind. New outputs go to
`$PROJECT/training_runs/${SLURM_JOB_ID}_profile_ab<ID>/continuation`.
An existing `RUN_DIR` is rejected. Output/runtime/cache paths (including existing
symlinks) are checked for overlap with source/resume runs before directories are
created. Stale inherited resume-mount variables are cleared. No source run is
overwritten; Kit, Apptainer and temporary caches remain on job-local storage.

Set the following in Job Composer **before** the final shared-launch command:

```bash
# Production continuation: defaults, editable total relative budget.
export CONTINUATION_UPDATES=5000
export NUM_ENVS=4096
# Optional: resume a migrated checkpoint, never the original source here.
# export CONTINUATION_RESUME="/scratch/.../previous-job/continuation/continuation_002000.pt"
```

To check configuration/weights/Adam state without simulator initialization:

```bash
export PREFLIGHT_ONLY=1
export CONTINUATION_UPDATES=5000 NUM_ENVS=4096
# Use any of the seven scripts, or inside an existing one-GPU allocation:
module load apptainer/latest
export SLURM_EXPORT_ENV=ALL
srun /bin/bash "$REPO/containers/isaaclab/launch_pilot_profile_finetune.sh" 7
```

Bounded machinery smoke inside an existing one-GPU allocation:

```bash
module load apptainer/latest
export REPO=/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training/v02/HCR_Genesis_PACT_Development
export FINETUNE_SMOKE=1 SLURM_EXPORT_ENV=ALL
unset PREFLIGHT_ONLY CONTINUATION_RESUME CONTINUATION_UPDATES NUM_ENVS
# Unset budgets default to 12 updates / 64 robots in smoke mode.
srun /bin/bash "$REPO/containers/isaaclab/launch_pilot_profile_finetune.sh" 7
```

For production, use the corresponding Job Composer file with `FINETUNE_SMOKE`
and `PREFLIGHT_ONLY` unset. Equivalent submission command, **not executed here**:

```bash
sbatch --export=ALL,CONTINUATION_UPDATES=5000,NUM_ENVS=4096 \
  "$REPO/containers/isaaclab/profile_finetune_ab7_pos_pinn.sbatch"
```

`CONTINUATION_UPDATES` is a total relative budget, not additional updates on
resume. A resumed schedule is restored; conflicting duration overrides fail.
Smoke uses compressed 1/2/2-update phases and the existing smoke-only timing/
reset overrides. Smoke checkpoints cannot become production continuations.
Smoke budgets must be positive, at most 20 updates, and 64--128 robots; invalid
budgets fail before container launch. Empty budget variables are invalid, not
defaults. Production defaults remain 5000 updates / 4096 robots.

Set managed choices through the documented environment variables, not extra CLI
arguments. Only `--freeze-updates`, `--mixture-updates`, and `--sigma-updates` may
be passed through the dispatcher (once each). Duplicate/abbreviated method,
checkpoint, resume, output, device or budget flags are rejected. The Python
launcher also rejects duplicate value flags, aliases included, and disables
argparse abbreviation. All prior checkpoint mappings are unchanged.
For local ablations, pass `--variant ID --checkpoint /local/<exact-run>/model_N.pt`
to `train_pilot_profile_finetune.py`; Unity directory prefixes need not exist
locally, but run name, numeric iteration, saved identity and model must agree.

## Validation And Limits

Tests use synthetic trained-weight/Adam fixtures for all seven variants,
including stochastic migration parity, stored-log-probability replay, partial
resets, frozen/released columns, resume counters, physics flags, registry
isolation and malformed-contract rejection. Mocked Apptainer dispatch executes
the real shell chain and argument parser, checks read-only mounts, paths with
spaces, GPU visibility and missing-file failure. It is not actual Unity execution.

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_pilot_finetune_variants.py \
  tests/test_pilot_finetune_hardening.py tests/test_pilot_profile_finetune.py \
  tests/test_b1z1_pact_ablations.py \
  tests/test_b1z1_training_checkpoint.py tests/test_isaaclab_container_launcher.py \
  tests/test_b1z1_facet_launchers.py
```

The six Unity ablation checkpoints are unavailable in this worktree. Real
position-only continuation, Unity file availability and actual Apptainer GPU
execution must therefore be checked on Unity. Do not replace them with converted
full-PILOT weights. The full-state loader still performs its strict live contract,
optimizer and curriculum checks before the first training update. Simulator
episodes, action delays and FiLM histories restart; exact physical replay is not
claimed. See the [validation report](pilot_profile_finetune_validation.md) for
executed local checks.
