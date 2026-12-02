# Seven-Method Profile-FiLM Continuation

Opt-in only. No ordinary task defaults, physics losses, reward weights, controller
settings, or production jobs are changed. The initial manifest is
`containers/isaaclab/pilot_profile_finetune_manifest.json`. Each run records the
checkpoint SHA256 and resolved settings; an unavailable or mismatched checkpoint
fails rather than falling back to another run.

## Method Contracts

| ID | Job Composer File (under containers/isaaclab) | Actions | Representation / Actor PINN |
| --- | --- | --- | --- |
| 6 | [b1z1-pact-pos-nopinn-isaaclab_v02__ab6-position-actions-no-pinn__finetune.sbatch](../containers/isaaclab/b1z1-pact-pos-nopinn-isaaclab_v02__ab6-position-actions-no-pinn__finetune.sbatch) | 17 position | off / off |
| 7 | [b1z1-pact-pos-pinn-isaaclab_v02__ab7-position-actions-representation-and-action-pinn__finetune.sbatch](../containers/isaaclab/b1z1-pact-pos-pinn-isaaclab_v02__ab7-position-actions-representation-and-action-pinn__finetune.sbatch) | 17 position | on / on |
| 8 | [b1z1-pact-nopinn-isaaclab_v02__ab8-coupled-actions-no-pinn__finetune.sbatch](../containers/isaaclab/b1z1-pact-nopinn-isaaclab_v02__ab8-coupled-actions-no-pinn__finetune.sbatch) | 34 coupled | off / off |
| 9 | [b1z1-pact_encpinn-isaaclab_v02__ab9-coupled-actions-representation-pinn-only__finetune.sbatch](../containers/isaaclab/b1z1-pact_encpinn-isaaclab_v02__ab9-coupled-actions-representation-pinn-only__finetune.sbatch) | 34 coupled | on / off |
| 10 | [b1z1-pact-actpinn-isaaclab_v02__ab10-coupled-actions-action-pinn-only__finetune.sbatch](../containers/isaaclab/b1z1-pact-actpinn-isaaclab_v02__ab10-coupled-actions-action-pinn-only__finetune.sbatch) | 34 coupled | off / on |
| 11 | [b1z1-pact-isaaclab_v02__ab11-full-pilot__finetune.sbatch](../containers/isaaclab/b1z1-pact-isaaclab_v02__ab11-full-pilot__finetune.sbatch) | 34 coupled | on / on |
| 15 | [b1z1-pact-ab15-no-channel-physics-isaaclab_v02__ab15-pilot-no-role-specific-regularization__finetune.sbatch](../containers/isaaclab/b1z1-pact-ab15-no-channel-physics-isaaclab_v02__ab15-pilot-no-role-specific-regularization__finetune.sbatch) | 34 coupled | on / on; FK and FF role losses off |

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

Production uses **10,240 environments and 10,000 additional PPO updates** from
the selected source, not a new absolute training iteration 10,000. Resume keeps
the original continuation origin and completes only `10000 - completed_updates`.
The persisted budget is checked on resume. Old continuation metadata without a
budget uses this explicit 10,000-update production contract; it must still match
the original count and schedule. Reduced-count or compressed production
continuations are rejected, not silently expanded or relabeled as smoke.

### Source Mapping (Unchanged)

All paths below are relative to
`/scratch/workspace/oyoungquist_umass_edu-hcr-b1z1-pact-training/training_runs`:

| ID | Checkpoint |
| --- | --- |
| 6 | `2294663/logs/b1z1/b1z1_pact_ab6_position_film/Nov26_14-02-16_b1z1_pact_ab6_position_film/model_22000.pt` |
| 7 | `2294651/logs/b1z1/b1z1_pact_ab7_position_full/Nov26_11-36-20_b1z1_pact_ab7_position_full/model_22000.pt` |
| 8 | `2294661/logs/b1z1/b1z1_pact_ab8_coupled_film/Nov26_14-02-10_b1z1_pact_ab8_coupled_film/model_22000.pt` |
| 9 | `2294657/logs/b1z1/b1z1_pact_ab9_representation/Nov26_13-52-53_b1z1_pact_ab9_representation/model_22000.pt` |
| 10 | `2294660/logs/b1z1/b1z1_pact_ab10_actor/Nov26_13-52-46_b1z1_pact_ab10_actor/model_22000.pt` |
| 11 | `2294643/logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved/model_23200.pt` |
| 15 | `2294652/logs/b1z1/b1z1_pact_ab15_no_channel_physics/Nov26_13-25-00_b1z1_pact_ab15_no_channel_physics/model_22000.pt` |

## Launch On Unity

Sync these files to the selected checkout before using Job Composer. Default
paths match the supplied scratch workspace, v02 checkout and existing
`isaaclab-hcr-v2.sif`; the image is never copied. Resource directives at the top
of each `.sbatch` file are editable in Job Composer. Shell variables do not
expand inside `#SBATCH`. Original resources: one L40S, eight CPUs, 64 GB, five
days; BEGIN/END/FAIL mail to `oyoungquist@umass.edu`. Names/comments include the
full original method name, ID and readable title. Old short filenames are removed.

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
The `.sbatch` files intentionally do not pre-create output directories. After
validation, `run.sh` atomically reserves the new output directory, records
hostname/date/ls/findmnt/df diagnostics, then starts five-second GPU monitoring.
Its cleanup traps stop only its own monitor (and child training process on
interruption), and return the training exit status, including failures. This
shared setup avoids seven divergent copies and preserves the absent-RUN_DIR rule.

Set the following in Job Composer **before** the final shared-launch command:

```bash
# Production contract (also the defaults).
export CONTINUATION_UPDATES=10000
export NUM_ENVS=10240
# Optional: resume a migrated checkpoint, never the original source here.
# export CONTINUATION_RESUME="/scratch/.../previous-job/continuation/continuation_002000.pt"
```

To check configuration/weights/Adam state without simulator initialization:

```bash
export PREFLIGHT_ONLY=1
export CONTINUATION_UPDATES=10000 NUM_ENVS=10240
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
sbatch --export=ALL,CONTINUATION_UPDATES=10000,NUM_ENVS=10240 \
  "$REPO/containers/isaaclab/b1z1-pact-pos-pinn-isaaclab_v02__ab7-position-actions-representation-and-action-pinn__finetune.sbatch"
```

`CONTINUATION_UPDATES` is a total relative budget, not additional updates on
resume. A resumed schedule is restored; conflicting duration overrides fail.
Smoke uses compressed 1/2/2-update phases and the existing smoke-only timing/
reset overrides. Smoke checkpoints cannot become production continuations.
Smoke budgets must be positive, at most 20 updates, and 64--128 robots; invalid
budgets fail before container launch. Empty budget variables are invalid, not
defaults. Production requires 10000 updates / 10240 robots and the saved count
must agree before simulation is initialized. Reduced counts and compressed
schedules are permitted only with explicit smoke mode.

Set managed choices through the documented environment variables, not extra CLI
arguments. Only `--freeze-updates`, `--mixture-updates`, and `--sigma-updates` may
be passed through the dispatcher (once each; production must retain
1000/1000/1500). Duplicate/abbreviated method,
checkpoint, resume, output, device or budget flags are rejected. The Python
launcher also rejects duplicate value flags, aliases included, and disables
argparse abbreviation. All prior checkpoint mappings are unchanged.
For local ablations, pass `--variant ID --checkpoint /local/<exact-run>/model_N.pt`
to `train_pilot_profile_finetune.py`; Unity directory prefixes need not exist
locally, but run name, numeric iteration, saved identity and model must agree.

## Validation And Limits

The supplied original ablation-9 Slurm script uses 10,240 robots, as does the
documented original command in `pilot_interaction_training.md`. The local full
PILOT checkpoint independently records 10,240. The old fine-tuning defaults
(4096/5000) were therefore incorrect and have been replaced. The repository's
original per-method Unity wrappers forward `--num_envs` rather than hardcode it;
current generic examples/defaults are not evidence of a source run's batch size.
The six remote checkpoint counts remain unverified locally. A mismatch now fails
preflight instead of resizing production progress state.

Each preflight exports `configuration_comparison.json`. Local PILOT production
preflight found only two resolved changes: the opt-in targeted-sampler section
and profile-FiLM enable flag. PPO, 24 rollout steps, 5 epochs, 4 minibatches,
randomization, rewards, gains, action semantics and all saved physics weights are
identical. Runtime-only changes are output identity, the additional-update
ceiling, full-state continuation and 250-relative-update checkpoint cadence.
The agreed sigma ramp is applied at runtime; its weight is unchanged.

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
