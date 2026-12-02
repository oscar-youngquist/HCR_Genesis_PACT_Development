# Isolated PILOT Profile-FiLM Fine-Tuning

This launcher opts in to a new checkpoint contract. Ordinary PILOT, ablations,
UniFP and FACET defaults are unchanged. It does not use diagnostic midpoint
mechanics, train a replacement controller, or perform mid-training evaluations.

## Migration And State

Source: `Nov26_10-36-04_b1z1_pact_improved/model_23200.pt`, SHA256
`1936f7beea095a77704297a38877b7589b140ae8e93eaf3a3b875ac438ac43f4`.
Its next PPO update is 23201. The mature force curriculum has beta=1 and the
saved adaptive learning rate is approximately 5.0625e-5.

This original source is now manifest entry 11, not a hard-coded filename/hash
restriction. Entries 6, 7, 8, 9, 10 and 15 support the same continuation. See
[Unity launch and validation instructions](pilot_profile_finetune_unity.md).
Each saved contract must match its explicit entry; source and resume hashes are
recorded. Configurations are independently materialized from the task registry,
then restored from the saved resolved contract. Archived Python files are copied
for provenance, not executed to select the environment.

`policy.film_profile_conditioning=True` appends the current 12 coefficients
from observation slots `[-18:-6]` after the existing five-frame tracking
preprocessing. The first FiLM linear changes from 64x40 to 64x52. Observations
remain 93-D, ordinary history remains 32 frames, and error history remains five
frames. Profile order is EE `[-x,+x,-y,+y,-z,+z]`, then base
`[-x,+x,-y,+y,-yaw,+yaw]`. Coefficients are neither normalized nor historized
again. Stored observations provide the matching profile during shuffled PPO
and delayed-action replay; no environment state is read in the actor.

Migration copies every original parameter and Adam moment, padding only the new
columns with zero. Adam's shared parameter step remains the saved step (there
is no independent per-column Adam age). While frozen, gradient masking plus
optimizer pre/post hooks keep new weights and moments exactly zero even with
PCGrad/weight decay. Existing parameters remain trainable.

Ownership validation checks every optimizer group and parameter before migration:
no truncated lists, duplicate names/IDs, orphan state, or FiLM weight owned by
another optimizer. Resume requires nonnegative integer counters, a finite saved
schedule and consistent 52-column FiLM metadata. Frozen checkpoint columns and
their moments must already be zero; corrupt state is rejected, not repaired.

The standard full-state loader restores all three optimizers, LR, entropy/KL
controllers, force/physics gates, curriculum/progress counters, RNG and model
buffers. Observation normalization uses saved scales, not a running normalizer.
Reduced environment counts deterministically select progress rows using
`floor(i*old_count/new_count)`. Physics, episodes, action delays and FiLM histories
restart; this is learning-state continuation, not bitwise simulation replay.
Saved full mechanics randomization is used immediately, including mass/CoM,
contact friction, joint properties, PD/motor multipliers and delay settings.

## Schedule

The persisted counter counts completed continuation PPO updates:

| Update | New Columns | Targeted Episodes | EE Sigma |
| --- | --- | --- | --- |
| 0--999 | frozen | 0% | 1.0 |
| 1000--1999 | trainable | linear 0 to 60% | 1.0 |
| 2000--3499 | trainable | 60% | linear 1.0 to 0.5 |
| 3500+ | trainable | 60% | 0.5 |

At update 2000 the mixture reaches exactly 60%; at 3500 sigma reaches exactly
0.5. Reward weights, loss schedules, stochastic latent/actions and production
force strengths/gains/bounds/clock are retained. Original schedules continue
on the original global counter. Full checkpoints are saved every 250 relative
updates, at stage boundaries, and at the final requested budget.

## Targeted Sampling

Within the new portion: 30% yielding, 30% protected, 20% recruitment, 10% mixed
axes, 10% unloaded. Unselected episodes still use the saved interaction sampler.
Three equal-width elevation bands times two radius bands span saved command
ranges; yaw retains its saved range. Reset-time counters cycle bins independently
within families. Yield/protected pairs share pose, force, timing and base profile;
recruitment pairs share those descriptors and contrast base enabled/disabled.
Mixed-axis pairs apply a normalized two-axis force and swap which loaded axis
is compliant versus protected, rather than assigning the same gain to both.
Physical randomization is retained, not artificially paired.

Eight bounded batched attempts check existing nominal spherical interpolation
collision rejection and directional geometric headroom. Ample cases need room
for the requested displacement; recruitment cases select an outward restricted
direction. These checks do not certify articulated IK reachability or future
collision avoidance. Existing reference guards remain authoritative.
Both members accept or reject a pose/direction candidate together, including
their nominal approach checks. Mixed pairs check each member's actual signed,
permitted displacement, not the full diagonal force vector. Spherical/ground
probes and an analytic forbidden-box segment check cover that requested path.
Failed setup bins are recorded and not force-loaded; their old safe command is
retained explicitly as unavailable targeted exposure, not called a successful
zero-elevation substitute. Consequently actual loaded proportions can differ
from requested proportions; both are reported.

Settling-triggered onset remains independent for each robot. Per-family/bin
`loaded_episodes` counts a pose-accepted episode once when actual EE force exceeds
0.5 N; `loaded_episode_fraction_of_pose_accepted` divides by pose-accepted episodes,
including later settling timeouts. Empty cells are null, unloaded controls have
zero force exposure by design. These are feasibility-conditioned coverage, not
unconditional robustness or task-success rates.

Loading waits for completed smooth approach and EE error below 8 cm, no earlier
than the saved 8 s onset. At 10 s an unsettled setup is marked failed and left
unloaded. Accepted setups keep saved force ranges, ramps and plateaus, with at
least three seconds recovery and no further goal/pulse during that episode.
No reference or force-generator equations are changed.

## Commands

Activate the existing Isaac Lab environment and run from this worktree:

```bash
CONTINUATION_UPDATES=10000
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
TORCHINDUCTOR_COMPILE_THREADS=1 \
python -u legged_gym/scripts/train_pilot_profile_finetune.py \
  --checkpoint logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved/model_23200.pt \
  --iterations "$CONTINUATION_UPDATES" --num-envs 10240 --gpu cuda:1 \
  --output-dir "logs/pilot_profile_finetune_$(date +%Y%m%d_%H%M%S)"
```

Production retains 10,240 saved environments and the 1000/1000/1500 schedule.
Reduced counts and compressed schedules require explicit `--smoke`. To resume,
replace `--checkpoint` with
`--resume RUN/continuation_002000.pt`; use a new output directory and the desired
**total** continuation budget of 10,000 updates. The saved schedule and completed counter are
restored; conflicting explicit schedule overrides are rejected.

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -u legged_gym/scripts/train_pilot_profile_finetune.py \
  --iterations 20 --num-envs 64 --gpu cuda:1 --smoke \
  --output-dir analysis/pilot_profile_finetune/smoke_new
```

Smoke-only settings: schedule durations 1/2/2 updates; targeted approach 1.25 s,
earliest onset 1.5 s, settling timeout 2.5 s, and one normal timeout/reset at the
full-mixture boundary. Force amplitude, 0.5 s ramps, 1.5--2 s plateaus, mechanics
and reference equations remain unchanged. These time/boundary overrides exercise
machinery within 20 updates; they are not production settings or performance
evidence. Smoke checkpoints cannot be resumed as production checkpoints.

Each output contains full checkpoints, resolved configuration, mechanics
readbacks, `report.json`, scalar logs and source snapshots. Tests:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=. OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_pilot_profile_finetune.py \
  tests/test_b1z1_film_v02.py tests/test_b1z1_training_checkpoint.py \
  tests/test_pilot_interactions.py tests/test_pilot_continuation.py
```

## Measured Smoke Results (2026-12-01)

`analysis/pilot_profile_finetune/final_smoke_64/` completed 20 updates on RTX
4090 GPU 1. There were also 20 bring-up updates and a separate two-update
fresh-process resume check (relative update 3 to 5); no full run or evaluations.
The two pre-existing training jobs remained running.

- 64 CPU tests passed, including real-checkpoint migration and atomic publication of continuation metadata; the same migration
  parity test also passed on cuda:1 with identical stochastic draws.
- All five families were accepted: 12 yielding, 12 protected, 8 recruitment,
  2 mixed-axis, 4 unloaded. Nineteen of thirty family/bin cells had coverage;
  empty bins remain visible, not claimed as tested.
- Loaded samples by family: 1617, 1617, 1082, 258, 0. Recovery samples:
  2354, 2364, 1548, 406, 766 (control dt 0.02 s).
- No sampled setup rejection, settling timeout, recorded invalid reference,
  or nonfinite actor/estimator gradient elements. All final actor/critic and
  privileged-decoder parameters were finite. This is not an exhaustive safety test.
- New columns and Adam moments were exactly zero in the first boundary
  checkpoint. They became nonzero after release. Encoder, explicit estimator
  and physics-decoder weights changed.
- Initial readbacks ranged over armature 0.00042--0.02876, joint friction
  0.00726--0.19895, passive damping 0.02695--0.79705, PD multipliers about
  0.8001--1.1998, motor strength 0.8500--1.1499. Final readbacks also passed.
- Maximum reference offset across all smoke rows was 0.26482 m, below the
  unchanged 0.30 m cap. This maximum includes native and overlaid episodes.
- First PPO iteration: 21.09 s; mean of subsequent iterations: 6.18 s
  (5.85--6.75 s), with other jobs active. These are not full-batch benchmarks.

The base checkpoint contract retains sigma=1 as the schedule's initial value;
effective sigma is derived from the persisted relative update and was 0.5 at
the end. `FineTune/profile_gradient_norm` is the *unmasked* gradient diagnostic;
it can be nonzero while the new weights/moments remain frozen at zero.
Legacy interaction group counters include overlaid cases and are labeled as
such; use the dedicated target-family/bin tables for targeted coverage.

The fresh-process resume preserved LR=1e-5 from its three-update checkpoint,
continued at phase 2/fraction 0.6, and advanced sigma 1.0 to 0.75. Physical
episodes restart deliberately; no exact simulator replay is claimed. The
source checkpoint SHA256 remained unchanged. A production fine-tune's eventual
tracking quality and complete bin exposure are unverified.
