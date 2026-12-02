# Seven-Method Continuation Validation

## Original-Scale Unity Launchers (2026-12-01)

Base HEAD `07d4c442b5eb912fba15a17a483bd70894a9556f`, plus the current working
changes. **170 focused tests passed**, including bash syntax for all seven
renamed Job Composer scripts, complete mocked production/smoke dispatch,
read-only source/resume mounts, scheduler GPU visibility, early path rejection,
five-second monitor cleanup, and propagation of simulated training exit code 37.
No production jobs submitted and no new GPU training launched in this revision.

The user-supplied original ablation-9 Slurm script confirms 10,240 robots,
five-day walltime, and BEGIN/END/FAIL email to `oyoungquist@umass.edu`.
The documented original launch command also uses 10,240. The actual local PILOT
checkpoint agrees; the prior fine-tuning defaults 4096/5000 did not. All new
production scripts request 10240/10000, and saved-count mismatches fail preflight.
The six remote ablation checkpoints cannot be inspected locally. Their source
paths are unchanged; all seven architectures/loss configurations are checked by
synthetic migration tests, not claimed as real remote-checkpoint verification.

Real PILOT **CPU-only production preflight** completed with the unchanged source
SHA256 `1936f7beea095a77704297a38877b7589b140ae8e93eaf3a3b875ac438ac43f4`.
Files: `analysis/pilot_profile_finetune/unity_10000_preflight/report.json`,
`resolved_environment.json`, `resolved_training.json`, and
`configuration_comparison.json`. No simulator was initialized.

| Contract Item | Saved Source vs Production Continuation |
| --- | --- |
| Environments | 10240 -> 10240; no progress-row downsampling |
| PPO / optimization | Identical saved settings, including 24 steps, 5 epochs, 4 minibatches; saved optimizer/LR state remains authoritative |
| Mechanics / controls | Identical full randomization, PD/action settings, gait clock and compliance bounds |
| Physics / regularization | Identical per-method flags and weights; no loss re-enablement |
| Network | Approved 40 -> 52 FiLM input with zero new columns/moments; action dimensions and all other weights retained |
| Sampler | Only approved opt-in profile-finetune section added; families/bins and paired rejection unchanged |
| Reward | Only agreed runtime sigma ramp, same reward weight |
| Budget | 10000 additional updates from persisted origin; resume subtracts completed continuation updates |
| Schedule | 1000 recovery / 1000 mixture ramp / 1500 sigma ramp / 6500 consolidation |
| Runtime metadata | Separate output identity; next-update ceiling 33201 for PILOT; relative saves every 250 updates and boundaries; fresh simulator episodes on resume |

The resolved configuration diff contains exactly `.environment.profile_finetune`
and `.training.policy.film_profile_conditioning`. Original checkpoint fields are
compared before simulation; runtime contract checks and optimizer-state checks
remain in place. New continuation metadata stores the total budget explicitly.
Missing budget metadata in older compatible continuations uses the documented
10000-update contract; saved count/schedule/mode checks are not bypassed.

Reproduce validation (no simulator):

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_pilot_finetune_variants.py \
  tests/test_pilot_finetune_hardening.py tests/test_pilot_profile_finetune.py \
  tests/test_isaaclab_container_launcher.py tests/test_b1z1_facet_launchers.py

SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python legged_gym/scripts/train_pilot_profile_finetune.py --variant 11 \
  --iterations 10000 --num-envs 10240 --preflight-only \
  --output-dir analysis/pilot_profile_finetune/unity_10000_preflight_new
```

The JUnit report and console log are retained under
`analysis/pilot_profile_finetune/unity_10000_preflight/`. Real Slurm/Apptainer
execution remains untested here. See the [launch instructions and full method/
checkpoint table](pilot_profile_finetune_unity.md) for the renamed scripts.

## Launcher/Sampling/Resume Review (2026-12-01)

Reviewed HEAD `eb3db87a54ea00ddba54f258f45a43fbdec4867c`, with the working
changes described in [launch instructions](pilot_profile_finetune_unity.md).
The original seven mappings, action interfaces, loss flags, mechanics and
1000/1000/1500 production schedule are unchanged. No production jobs submitted.

- **143 focused checks passed**, including all seven complete mocked
  `.sbatch -> module/srun -> dispatcher -> run.sh -> Unity script -> argparse`
  chains, shell syntax, GPU visibility, read-only mounts, paths with spaces,
  smoke defaults/early rejection, managed-argument rejection, stale resume
  handling, and output/runtime/symlink protection before directory creation.
- Paired pose acceptance is atomic across retries. Regression fixtures force
  opposite member failures on consecutive attempts. Mixed profiles test their
  actual permitted paths against spherical, thin-box and ground restrictions.
  Settling onset stays independent; episode exposure uses accepted-pose
  denominators and null for empty family/bin groups.
- Strict optimizer ownership, finite schedules, integer counters, FiLM contract
  checks and direct projected-gradient writes are tested. Frozen columns and
  moments remain zero; existing weights update and new columns learn on release.
- **Related regressions: 86 passed, 1 known unchanged failure** in
  `test_basic_ppo_matches_position_pact_with_unifp_gains` (standalone Pos ID 12
  versus expected ID 6). The protected test and configurations were not edited.
- Real Isaac Lab: **12 updates, 64 robots, cuda:1 / RTX 4090**, then a separate
  two-update fresh-process resume from relative update 3 to 5. Saved optimizer,
  full mechanics randomization and force beta 1 were restored. All exported
  scalar values and final model parameters finite; zero nonfinite gradient
  elements and recorded invalid references. All five sampler families present;
  19/30 family/bin cells covered. No setup rejections or settling timeouts in this
  small sample; adversarial CPU tests exercise these failure paths.
- Accepted counts: yielding 12, protected 12, recruitment 8, mixed 2, unloaded 4.
  Loaded episode counts: 12/12/8/2/0. All force-eligible accepted episodes loaded;
  unloaded controls intentionally did not. This is conditional smoke coverage,
  not a measured task-success rate or complete workspace validation.
- Update-1 checkpoint's added columns/moments are exactly zero; final maximum
  new weight magnitude is `0.002789879683405161`. Estimators updated. Resume
  retained LR `1e-5`, fraction 0.6 and advanced sigma 1.0 to 0.75 with no live
  contract differences. Source SHA256 remains the value recorded below.
- First update 21.56 s; subsequent mean 6.17 s (5.90--6.69 s). Two unrelated GPU
  jobs remained running. This is not a full-batch or isolated throughput test.

New local artifacts: `analysis/pilot_profile_finetune/review_smoke/`,
`review_resume/`, and `review_validation/` (JUnit and console logs). The compact
tracked [JSON report](pilot_profile_finetune_review_results.json) identifies
the tested revision and limitations. Reproduce with the commands below,
substituting `review_smoke_new` / `review_resume_new` for the output directories;
include `tests/test_pilot_finetune_hardening.py` in the focused test command.
The last additional ownership/conditioning rejection guards were also checked
against the actual frozen, released and resumed smoke checkpoints on CPU.

The six remote ablation checkpoints and real Unity/Apptainer execution remain
unavailable locally. Position-only migration/replay is tested with synthetic
checkpoints, not claimed as a real position-only GPU continuation.

## Original Seven-Method Validation

Date: 2026-12-01. Branch: `legged_manip_diff_comp`; base HEAD
`c3e8dbc6eb8d1354014c4308cabac998c8968b73` plus this working diff.
No production jobs submitted. Existing GPU jobs were not stopped or modified.

## Executed Checks

- **60 focused tests passed**, covering all seven registered variants, FiLM
  migration and Adam padding, freeze/release, action/log-probability replay,
  partial resets, resume, configuration isolation, strict identity rejection,
  shell syntax and mocked complete container dispatch.
- **Combined regression run: 146 passed, 1 existing failure.**
  `test_basic_ppo_matches_position_pact_with_unifp_gains` expects standalone
  Pos to have ablation ID 6; its current configuration has ID 12. The compared
  environment dictionaries otherwise agree after the intended gain adjustment.
  Neither that test nor its configurations were changed. One hppfcl deprecation
  warning remains.
- Full PILOT's real checkpoint passed strict CPU network/optimizer preflight.
- Real Isaac Lab smoke: **12 PPO updates, 64 robots, cuda:1 (RTX 4090)**.
  Compressed schedule exercised all four phases. Full saved mechanics
  randomization and original LR `5.0625e-5` / force beta `1.0` were restored.
  No nonfinite gradient elements or recorded invalid reference samples.
  All final actor parameters finite; encoder, explicit estimator and physics
  decoder parameters changed. New columns exactly zero at update 1; nonzero
  after release (final max absolute weight `0.002789879683405161`).
- Accepted targeted episodes: yielding 12, protected 12, recruitment 8, mixed 2,
  unloaded 4. Nineteen of thirty family/bin cells covered; zero setup rejections
  or settling timeouts. Maximum reference offset `0.2432716190814972` m.
  Short smoke exposure is not a convergence or policy-performance result.
- Fresh-process resume: **relative update 3 to 5**, same 64 robots/GPU.
  No live contract differences; LR `1e-5`, force beta `1.0` retained.
  Target fraction remained `0.6`; update sigma progressed `1.0` to `0.75`,
  rather than restarting. Zero nonfinite gradient elements.
- First smoke update 21.34 s; subsequent updates mean 6.16 s, range 5.76--6.57 s.
  Two unrelated training jobs were active; these are not full-batch benchmarks.
- Source checkpoint remained unchanged: SHA256
  `1936f7beea095a77704297a38877b7589b140ae8e93eaf3a3b875ac438ac43f4`.

## Artifacts And Reproduction

Local outputs under `analysis/pilot_profile_finetune/`:
`seven_methods_smoke/`, `seven_methods_resume/`, and `seven_methods_validation/`.
They include resolved configurations, hashes, method identity, source snapshots/
diffs, scalar logs, mechanics readbacks, reports and bounded smoke checkpoints.
The validation directory contains pytest XML and simulator console logs.

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
python -u legged_gym/scripts/train_pilot_profile_finetune.py \
  --variant 11 --iterations 12 --num-envs 64 --gpu cuda:1 --smoke \
  --output-dir analysis/pilot_profile_finetune/seven_methods_smoke_new

SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
python -u legged_gym/scripts/train_pilot_profile_finetune.py --variant 11 \
  --resume analysis/pilot_profile_finetune/seven_methods_smoke/continuation_000003.pt \
  --iterations 5 --num-envs 64 --gpu cuda:1 --smoke \
  --output-dir analysis/pilot_profile_finetune/seven_methods_resume_new
```

See [Unity instructions](pilot_profile_finetune_unity.md) for seven Job Composer
files, preflight/smoke/production commands, overrides and read-only mounts.

## Unavailable Checks

The six specified Unity ablation checkpoints are absent from the local worktree
and main checkout. Their actual checkpoint compatibility, position-only GPU
continuation and Unity/Apptainer execution were **not** tested. All seven paths
were tested with synthetic weights/contracts and mocked dispatch, not replacement
trained policies. Unity must run its checkpoint preflight and bounded position/
coupled smoke before production. No learned-performance conclusions are drawn.
