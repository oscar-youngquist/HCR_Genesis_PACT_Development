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

At training startup (stage transfer or fresh-physics resume), initial **timeout
ages** are randomized once in `[0, max_episode_length)` just as in fresh baseline
HardPACT training. TCN ages/history remain fresh: load is still zero for 0.75 s
of actual physics and then fades in for 0.15 s. An early initial timeout may
therefore occur before a load is applied. Each environment's subsequent resets
use ordinary zero episode age and normal TCN warmup; they are not rerandomized.
This produces measured episode statistics early without placeholder values.
The initial truncated episodes are not full-length survival measurements.
Use `--no-liquid-randomize-initial-episode-age` to restore all-zero startup ages.
This runtime choice is recorded in `liquid_episode_startup.json`; learning,
optimizer and curriculum checkpoints/contracts are unchanged. Resume repeats
the one-time startup for its fresh physical episodes, not for restored histories.

## Curriculum and checkpoint semantics

### Reset inference optimization

`LiquidSurrogate` defaults to tracked `rsl_rl/liquid_tcn_reset.py` for reset
prefill. It processes the same R−1 repeated reset-motion samples through causal
convolutions in parallel, writes convolution-input and post-FiLM attention rings
at the existing cursor, and skips attention fusion/output heads during prefill.
It does not skip the initial padding transients or synthesize real history.
Property-bank embeddings/FiLM coefficients are encoded once; resets gather only
selected rows. Input staging is reused and temporary sequence activations are
bounded to 64 environments per chunk. Unselected cache rows/cursor remain intact.

The exported bundle, weights, normalizations, real-step burn-in/fade, sampling RNG,
checkpoint contracts and ordinary streaming inference are unchanged. This is
mathematical/numerical parity, not bitwise float32 equivalence: sequence and
streaming kernels use different reduction orders. Tests cover strict float64
parity (1e-10), float32 physical-output bounds through a complete history flush,
partial resets, different ring positions, frozen-model mutation rejection and
unchanged sampling. A measured GPU fixture had maximum force/moment differences
of 0.0233 N / 0.00282 Nm. Production precision settings are not changed.
For a reference comparison, construct `LiquidSurrogate(..., fast_reset=False)`;
`reset_chunk_size=64` is a performance-only constructor argument, not a training
or payload contract change. Existing processes need a restart to use the code.

Executed on physical GPU 0, RTX 4090 / Torch 2.7.0+cu128, with 4,096 environment
cache rows, 2 warmups and 5 measured resets per size:

| Reset environments | Sequential median | Batched median |
|---:|---:|---:|
| 4 | 230.80 ms | 1.11 ms |
| 16 | 226.60 ms | 1.09 ms |
| 64 | 233.97 ms | 1.16 ms |

These are synchronized **reset-only** wall times, not measured collection/PPO
speedups. No simulator or training run was started. The device also serves the
desktop, so timings are not isolated hardware latency. Persistent Torch
allocation increased by about 13.3 MiB for cached conditioning/staging; transient
reset allocation was 1.43 MiB for four rows (formerly 16.3 MiB). Full simulator
VRAM is not included. Results: `diagnostics/liquid_reset_optimization/reset_benchmark.json`.
CPU regression run: 37 passed, 1 CUDA-dependent skip. GPU parity/warmup run:
18 passed. Initial stricter float32 checks exposed reduction-order differences;
the explicit physical tolerances and separate float64 checks document those
differences rather than claiming exact float32 parity.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  /home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python \
  scripts/benchmark_liquid_reset.py --device cuda:0 --num-envs 4096 \
  --reset-counts 4 16 64 --warmup 2 --repeats 5 \
  --output diagnostics/liquid_reset_optimization/reset_benchmark.json
SIMULATOR=isaaclab PYTHONPATH="$PWD" \
  /home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python -m pytest -q \
  -p no:cacheprovider tests/test_liquid_tcn_reset.py tests/test_liquid_surrogate.py
```

### Liquid schedule

Defaults: 500 warmup iterations at gain 0.1 and the minimum supported mass;
3,000 ramp iterations to gain 1 and mass caps stepped by 1 kg every 500 iterations;
8,000 total iterations: 500 warmup + 3,000 ramp + 4,500 settling at full gain and 2–8 kg.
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
  /home/robo/Research/hardpact_runs/liquid_finetune_1 \
  --liquid-total-iterations 8000
```

The checkpoint path identifies the intended pretrained RSS full or ablated policy.
All model and feature switches are recovered from that checkpoint.
The destination contains `logs/hardpact_iclr/go2_hardpact_finetune/<timestamp>/`.

```bash
bash legged_gym/scripts/go2_hardpact_finetune.sh resume \
  /path/to/liquid_finetune_run/model_500.pt \
  /home/robo/Research/hardpact_runs/liquid_finetune_1_resume \
  --liquid-total-iterations 8000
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

## Terminal and TensorBoard logging

Finetuning uses the **same `PACTRunner.log()`** as ordinary HardPACT, with the
checkpoint's console flags, enabled losses and diagnostic intervals unchanged.
This retains episode reward terms, returns/lengths, losses (including actor
FK/support/projection/velocity losses), action-channel usage, policy std, QP
health, timing and curriculum logs. `Liquid/*` is additional, not a replacement.
Disabled losses and expensive diagnostics remain gated exactly as in HardPACT;
no duplicate legacy tabs or extra forward passes are introduced.

Terminal reward lines and `Episode/*` tags contain completed-episode statistics;
the randomized startup timeout ages normally make these available in the first
update, as in baseline training. No placeholder rewards are emitted. Periodic
diagnostics retain their original absolute-iteration cadence. A two-update smoke
does not exercise all reporting intervals.

Both local and container launcher paths display stdout/stderr live without
automatically saving a terminal transcript. Training/container failures still
return a nonzero exit code. TensorBoard events remain under the existing run's `logs/` directory;
the finetuning entrypoint flushes/closes its writer on normal completion and
Python exceptions/keyboard interrupts (not an uncatchable SIGKILL).

### Full RSS checkpoint selected on 2026-12-02

Source: `logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_16000.pt`.
All 33 complete checkpoint envelopes in that run were inspected by stored next
update, not filename ordering. Selected next update: **16,000**; SHA256:
`f8ccde1b164c4bfaf1ec2966d4132dfe592ba7b5ef6f03d025d3e18f053be544`.
It has `rss_full`, all three named optimizers, no unavailable envelope fields,
and completed intervention progress 1.0. Transfer needs **no QP override**.
The startup assertion checks four 5 ms solves, baseline alpha=1 and additional
alpha=1 using the restored schedule, and writes `liquid_qp_execution.json`.
Incomplete QP ramps fail clearly rather than being silently restarted/overridden.
This assertion is scoped to full RSS; other ablations keep their switches.

Saved inner weights (torque/GRF/stance/attitude/height/planar/yaw) remain
**15 / 0.5 / 0.05 / 0.02 / 0.02 / 7 / 5**, not older evaluation presets.
Saved actor optimizer group LRs are `1e-5, 1e-4, 3e-4`; encoder and decoder
groups retain `2e-4`. Outer weights, clipping, solver settings, replay sampling,
terrain difficulty and command/reward progress are not overridden.

For this source the absolute budget ends at next update **24,000**. Liquid-local
0–499 is warmup, 500–3499 loading, 3500–7999 settling. The nominal upper mass
cap becomes 3/4/5/6/7/8 kg at local 1000/1500/2000/2500/3000/3500.
Resume computes remaining updates from the authoritative next-update counter
minus the saved liquid origin, not the last schedule snapshot. Old liquid runs
retain their saved total; attempting to change a saved 5,000-stage contract to
8,000 is rejected by the ordinary strict resume validation (no implicit migration).

`--liquid-validate-updates 2` on the same start command requests **bounded full
configuration** validation instead of the long run. It checks unchanged weights,
named optimizer moments and shared progress before updating; counts actual QP
rollout rows and differentiated calls, audits finite gradients, frozen TCN,
applied-load labels, then saves and strictly reloads into fresh episodes. It does
not reduce environment count, rollout, epochs, terrain or solver settings.
`--liquid-smoke` remains the separate two-environment, reduced-terrain/epoch
fixture and must not be described as production transfer validation.

#### Validated local launcher (physical GPU 0)

The same launcher accepts `HARD_PACT_FINETUNE_PYTHON` to use an existing local
Isaac Lab/cuPIQP environment without activating Conda. Omit it to retain the
existing Apptainer path. All learning logic remains in the same Python entrypoint.
The selected source contains NumPy-2 RNG serialization; the local tested
`lr_lab_cupiqp` environment has NumPy 2.4.6. The existing SIF has NumPy 1.26;
that original source is **not validated for direct loading in that image**.
Use the local command below, or supply a compatible image; do not discard RNG
or convert to weights-only to bypass full-state compatibility.

```bash
cd /home/oyoungquist/Research/Genesis_Development/HCR_HardPact
export CUDA_VISIBLE_DEVICES=0
export HARD_PACT_FINETUNE_PYTHON=/home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python
SOURCE=logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_16000.pt
bash legged_gym/scripts/go2_hardpact_finetune.sh start "$SOURCE" \
  "$PWD/logs/liquid_full_8000" --liquid-total-iterations 8000

# Later, select the latest COMPLETE liquid checkpoint, using a new output root:
bash legged_gym/scripts/go2_hardpact_finetune.sh resume \
  /absolute/path/to/liquid_run/model_N.pt \
  "$PWD/logs/liquid_full_8000_resume" --liquid-total-iterations 8000
```

Append `--dry-run` to inspect the command without training. Append
`--liquid-validate-updates 2` with a separate output root for bounded validation,
not the full run. Do not resume from the test fixtures for the real experiment.

### GPU validation on 2026-12-02

The two-environment reduced smoke restored the actual source networks and
optimizers, exercised 65 control steps and one finite PPO/estimator update;
TCN stayed frozen and interval-average applied-wrench/label error was zero.
This is distinct from the following strict full-configuration validation.

Two production-sized updates (4096 environments, 24 rollout steps, unchanged
5 epochs/4 minibatches and QP row sampling) passed strict stage transfer,
pre-update network/optimizer equality and terrain/command/reward progress checks.
Actual rollout solve rows: **786,432**, exactly 4 per environment/control interval.
PPO: **196,608** rows over 40 differentiated calls, with 5,400 finite gradient
hook observations. Every rollout execution alpha was 1. Applied-wrench/label
maximum difference was 0; 45,056 environment/control intervals had nonzero load.
The unchanged TCN remains frozen. Strict save/reload preserved learned state,
cleared reset warmup, and reported 7,998 remaining updates at next iteration 16,002.

Collection: 8.773 / 8.271 s; learning: 3.945 / 3.864 s. Peak PyTorch allocation
8,587,769,856 bytes (~8.00 GiB); reserved ~8.98 GiB. One-second `nvidia-smi`
sampling peaked at **18,030 MiB total GPU-0 memory**, including desktop/background
allocations (~2 GiB), PhysX/Kit and solver memory. Sampling may miss shorter peaks;
two startup updates are not a steady-state throughput benchmark or evidence of
long-run/strong-load stability. GPU 1 carried independent workloads.

Artifacts: `logs/hardpact_iclr/go2_hardpact_finetune/Dec02_10-47-36_go2_hardpact_finetune/production_validation.json`
and `liquid_qp_execution.json`; source/model/property hashes are included.
Consolidated reports/logs/configuration are in `diagnostics/liquid_full_finetune_20261202/`.
A separate invocation through the local launcher resumed `model_16002.pt`,
completed two more 4096-environment updates (12.35 / 12.33 s), passed the same
audits and retained 7,996 remaining updates at next iteration 16,004.

Focused regressions: **171 passed, 2 CUDA skips** in the CPU/sandbox invocation;
the correction-strength suite then ran on GPU 0 with **17 passed**, including
both formerly skipped checks. All ten RSS configuration reconstructions and
the actual source checkpoint passed; bundle validation and both launcher dry
runs passed. Commands:

```bash
SIMULATOR=isaaclab PYTHONPATH="$PWD" "$HARD_PACT_FINETUNE_PYTHON" -m pytest -q \
  tests/test_liquid_surrogate.py tests/test_training_state_transfer.py \
  tests/test_hard_pact_intervention_curriculum.py tests/test_hard_pact_applied_wrench.py \
  tests/test_hard_pact_extra_strength.py
SIMULATOR=isaaclab PYTHONPATH="$PWD" LIQUID_TEST_SOURCE="$SOURCE" \
  "$HARD_PACT_FINETUNE_PYTHON" tests/test_finetune_variants.py
```

No full stage was launched and no TCN weights were trained. Tests cover schedule
boundaries/resume; the bounded simulator checks do not cover thousands of
iterations or the full-strength 8 kg regime. Kit emitted file-watch-limit warnings
on this host; these did not prevent the checks from completing.

## Earlier coupled-only validation (historical)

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
