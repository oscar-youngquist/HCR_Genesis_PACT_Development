# Frozen TCN liquid finetuning

Task: `go2_hardpact_finetune`, branch `rescaled_qp_exps`. Supports RSS full HardPACT
and every RSS ablation, preserving the supplied checkpoint’s feature switches.
Existing tasks and the
HardPACT algorithm are unchanged. The new task subclasses the shared HardPACT environment and
composes the TCN load through its existing pre-substep application/label path.

## Model and property distribution

The three completed full-physics selections were compared by their existing
**entire-validation normalized all-head MSE**, without test data or retraining:

| Seed | Update | MSE |
|---|---:|---:|
| 1 | 39000 | 0.011953037892339048 |
| **2** | **39000** | **0.011703278558626217** |
| 3 | 39000 | 0.011921672423724943 |

Seed 2 is exported unchanged. Five blocks, dilations 1/2/4/8/16, sparse-pyramid
single-query attention, FiLM, 249 inputs / 1.24 s history. Normalization, property
ordering, model weights and all five heads are retained. Runtime consumes force,
moment, CoM and CoM velocity; only force/moment drive simulation. No averaging.

The bank contains 1,240 intact Go2 **training** episode property rows in 2–8 kg,
retaining empirical multiplicities and all 24 correlated properties. At each
reset it samples uniformly from the permitted rows. The lightest supported
row is 2.0676245689 kg, so this is used for the nominal 2 kg warmup cap. No new
2 kg row is fabricated. Payload mass/density/rest volume are consistent in m³;
fill geometry and container capacity are checked. Actual support may not
include the exact nominal upper bound. Properties stay fixed until reset.

## Timing, application and labels

At each 5 ms pre-physics callback, live root-link world velocity and orientation
provide base gravity/velocity/angular velocity. Acceleration is finite-differenced
only at **completed 20 ms control intervals**, held in world axes, then rotated
at each physics substep. Reset anchors use measured reset velocity and zero
held acceleration. No derivative crosses a reset.

The export predicts completed-interval loads at the observed endpoint. The
adapter causally holds this prediction over the next simulator interval; no
future motion is available or synthesized. Both force and moment rotate to
world axes. The model already predicts liquid-on-robot moment about base origin;
no lever arm or gravity correction is added. Isaac Lab replaces the prior load
rather than accumulating it. Existing HardPACT interval averages label the
actual gated/scaled load. Its active mask is the OR of active substeps. Neither
policy observation schema nor learned-decoder-to-QP path gains privileged TCN
features; existing training labels/privileged critic channels retain their role.

Each reset backfills R−1 copies of the actual reset motion with sampled payload
properties. The first observed real sample is processed once. A separate real
step counter holds the applied load at zero for 0.75 s, then fades it in over
0.15 s. Cache validity therefore does not shorten the physical warmup. Resetting
one environment preserves others' cached history, age and shared ring cursor.
Invalid/nonfinite predictions apply zero load and increment rejection counts.

## Curriculum and checkpoint semantics

Defaults: 500 warmup iterations at gain 0.1 and the minimum supported mass;
3,000 ramp iterations to gain 1 and mass caps stepped by 1 kg every 500 iterations;
5,000 total iterations, with the remainder settling at full gain and 2–8 kg.
The iteration index is local to this liquid stage. It is independent of the
per-episode 0.75 s startup gate. Gains change globally by iteration; mass changes
only on genuine episode resets. Added rigid base mass/CoM randomization,
synthetic velocity pushes and persistent synthetic wrenches are disabled.

The start command loads the source's saved architecture, optimizer configuration,
observation conventions and training settings, then changes only the named
external-load flags and liquid config. Normal complete-checkpoint validation
still checks model, optimizer ownership, shared settings and semantics. The
stage-transfer adapter checks every remaining environment setting. Full HardPACT retains its learned-decoder QP; coupled-only and other ablations
retain their respective enabled/disabled components. No QP is added to an ablation.
The source must have a complete training envelope, not a legacy weights-only file.
QP/command/reward progress and optimizer state are restored. Stage-local liquid
progress starts at zero. Resume validates model/property identities and liquid
schedule, restores progress/sampling RNG, then starts **fresh physical episodes**
and warmup. Neither exact PhysX continuation nor exact episode continuation is
claimed. Changing the bundle's location is allowed; changing its contents is not.

## Prepare and launch

The generated bundle lives at
`container_exports/go2_hardpact_finetune_tcn_bundle.zip`. Its contents are already
extracted alongside it. On another checkout:

```bash
mkdir -p container_exports/go2_hardpact_finetune_tcn_bundle
unzip /path/to/go2_hardpact_finetune_tcn_bundle.zip -d container_exports/go2_hardpact_finetune_tcn_bundle
```

The adapter loads the bundled inference source; no source-machine checkout or
absolute path is required. `requirements-runtime.txt` pins the tested runtime;
`export-environment.txt` separately records export versions. The bundle includes
the original MIT license, exact architecture/normalization/schema, selection
record, property bank and SHA-256 inventory. The model is frozen and uses
`liquid_tcn.inference.load_export` / `streaming.CachedInference` directly.

```bash
cd /home/robo/Research/HCR_Genesis_PACT_Development
export OMNI_KIT_ACCEPT_EULA=YES
export IMAGE=/home/robo/Research/containers/isaaclab-hcr-v2.sif
export CUDA_VISIBLE_DEVICES=0
bash legged_gym/scripts/go2_hardpact_finetune.sh start \
  /path/to/pretrained_rss_checkpoint.pt \
  /home/robo/Research/hardpact_runs/liquid_finetune_1
```

The checkpoint path identifies the intended pretrained RSS full or ablated policy.
All model and feature switches are recovered from that checkpoint.
The destination contains `logs/hardpact_iclr/go2_hardpact_finetune/<timestamp>/`.

```bash
bash legged_gym/scripts/go2_hardpact_finetune.sh resume \
  /path/to/liquid_finetune_run/model_500.pt \
  /home/robo/Research/hardpact_runs/liquid_finetune_1_resume
```

Resume automatically reconstructs saved liquid settings and trains the remaining
stage iterations, not another full stage. Use a new output directory. Optional
start flags include `--liquid-warmup-iterations`, `--liquid-ramp-iterations`,
`--liquid-total-iterations`, `--liquid-mass-step-iterations`,
`--liquid-mass-increment-kg`, `--liquid-warmup-gain`, `--tcn-warmup-seconds`
(0.5–1.0), `--liquid-fade-seconds`, and `--liquid-bundle` (container-visible path).
Normal HardPACT `--finetune-learning-rate` is an explicit optimizer override;
by default the saved optimizer/LR are retained. Keep source environment count
and shared mechanics settings for a full-state transfer/resume.

## Validation

`tests/test_liquid_surrogate.py` checks frame/sign and explicit-moment rotation,
real cached/batched startup agreement, asynchronous reset isolation, timing,
frozen parameters, joint property constraints, curriculum boundaries and saved
sampling state. The test-only `--liquid-smoke` entry uses two environments and
an accelerated curriculum, real coupled-only PPO/estimator updates, a synthetic source
checkpoint for full-state transfer, resumed learning, and actual Isaac Lab
application/label comparisons. This fixture is not a trained-policy evaluation.
Smoke results and limitations are in the packaged `smoke.json`.

```bash
IMAGE="$IMAGE" REPO="$PWD" RUN_DIR=/tmp/liquid_smoke \
  CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES \
  bash containers/isaaclab/run.sh smoke go2_hardpact_finetune
```

Configuration restoration was checked for all ten RSS variants: pos_ppo,
coupled_ppo, guided_no_qp, qp_no_post, qp_imitation, full, no_fk, no_ff,
no_channels and no_qp_wrench. The actual local coupled-PPO update-16000
checkpoint also passed configuration preservation checks. Physics smoke used
coupled-only, as requested; QP-enabled variants were configuration-tested but
not run through separate simulator-training smokes.

The passing coupled-only headless smoke took 9.86 s after setup and used a peak
163.8 MiB of PyTorch allocations (174 MiB reserved; excludes PhysX/Kit).
All 195 probed control intervals had valid cache outputs. Maximum absolute
applied force components were [13.16, 20.07, 53.28] N and moment components
[3.67, 3.19, 0.95] Nm. These are component maxima, not vector RMS or accuracy
metrics. Applied-command versus averaged-label error was exactly zero. Two
PPO/estimator updates had finite losses. Separate start/resume CLI invocations
also each completed one tiny update. No full finetuning was launched.

The local coupled-only starting checkpoint is:
`/home/robo/Research/hardpact_runs/coupled_ppo_20261129_082351/logs/hardpact_iclr/go2_hard_pact_rss_coupled_ppo/Nov29_08-24-20_hard_pact_rss_coupled_ppo_isaaclab/model_16000.pt`.
Supply an RSS full or another ablation checkpoint instead to retain that model’s
feature switches; the task name remains `go2_hardpact_finetune`.
