MULE adaptive introduction and disturbance readiness
==================================================

Production defaults (resolved from rescaled_qp_exps)
--------------------------------------------------

The total training budget remains 16,000 updates with 4,096 environments and
five PPO epochs. Nominal exploration, rewards, reward curricula, action scales,
physical ranges, payload physics and auxiliary objectives retain their settings.

* Nominal warmup: 6,000 completed updates, independently configurable through
  nominal_warmup_iterations. Shared disturbance push_warmup remains 9,500.
* Adaptive ramp: 2,000 completed updates, configurable adaptive_ramp_iterations.
* Blend disturbance severity: 0.20, configurable with --adaptive-blend-severity
  or curriculum_overrides.adaptive_blend_severity. Applies once at ramp onset.
* Applied alpha = 0.5 * (1 - cos(pi * completed_ramp_updates / ramp_iterations)),
  with progress bounded to [0,1]. Zero duration explicitly requests immediate
  introduction for diagnostics. Full alpha first collects rollout index 8,000.
* Adaptive mean output: final two linear layers use normal weights with standard
  deviation 0.001 and zero biases at fresh model creation only. Saved weights
  are restored unchanged on resume; adaptive exploration std is independent.
  Adaptive std: initial 0.10, minimum 0.02, maximum 0.30, independently configurable
  per channel or through scalar CLI overrides. Nominal std remains inherited.
* Settling: 1,000 updates at full adaptive strength and fixed disturbance bounds.
* Evidence windows: 200 completed iterations and at least 1,000 environment-seconds.
* Tracking: floor 0.50 and 0.90 times the nondecreasing reference (existing EMA
  and quantile convention). Failure rate: at most 2.0 times the best reference,
  plus an explicit allowance of 0 failures/environment-second by default.
* Existing disturbance step interval: 10 updates; increment: 0.0025.

These are distinct stages controlling permission to advance the disturbance
curriculum, not independent disturbance ramps. With fresh production settings,
nominal warmup occupies updates 0--5,999; introduction occupies 6,000--7,999;
settling finishes around 9,000 completed updates. The separate disturbance
warmup floor still prevents advancement through index 9,500, even if evidence
passes sooner. A clock transition is not proof of convergence. A zero-failure
reference and zero allowance require zero failures in subsequent accepted windows.

Fresh production severity is zero through nominal warmup. At ramp onset it rises
to 0.20, then holds through blending, settling and the remaining disturbance
warmup. Payloads activate at eligible resets; active bodies and cadence are not
changed mid-episode. Push bounds also use disturbance progress 0.20, without the
nominal-only 1% reduction. Gated progression continues from 0.20 afterward.
This is 20% interpolation between initial and final ranges, not 20% of each final
physical value. Existing higher severity is never reduced. Explicit fixed-severity
experiments (curriculum following disabled) retain their configured severity. Both branches learn during positive-alpha ramp
updates; at alpha zero the adaptive optimizer and entropy scheduler remain idle,
including existing Adam moments. Nominal PPO and context learning continue.
The automatic start depends on warmup, never on payload activation or QP.
Command expansion and terrain promotion/demotion keep their existing behavior.

The environment receives raw tracking sums/counts, failed-environment counts
(one per transition, including lost payload), and exposure in environment-seconds.
Pure timeouts and explicit non-failure resets do not count as failures; a physical
failure coincident with a time limit still counts as a failure. Incomplete,
nonfinite, discontinuous or insufficient evidence holds advancement. Duplicate
iterations cannot advance twice. Difficulty decisions affect subsequent collection
and eligible reset sampling; no active payload body or sampling cadence is changed.

Action and checkpoint contract
------------------------------

Raw Gaussian nominal/adaptive samples, their original likelihoods and applied
alpha are stored. The executed command is nominal_raw + alpha * adaptive_raw,
then existing clipping and position scaling. Thus exploration noise is also
attenuated. Alpha is fixed throughout collection and its entire PPO update.
Already-composed targets and source IDs travel through the existing delay queue;
current alpha is never retroactively applied to an older delayed target.
Inference returns the saved alpha, and model.compose_actions uses it.

Model contract v3, algorithm state v2, runner v3 and curriculum state v3 persist
independent std contracts, ramp start/progress/applied alpha/completion, settling,
full gate evidence/references and optimizer state. Ordinary Isaac resume starts
fresh PhysX episodes with restored training/difficulty state. It is not bitwise
physical continuation. Budget extension does not restart the schedule. Legacy
abrupt-action checkpoints are explicitly rejected, including incompatible
weights-only loads; no converter is supplied. The legacy permission flag does
not bypass the new action contract.

The generic BR readiness/survival implementation now lives in
rsl_rl/utils/curriculum_evidence.py, with a compatibility re-export at its former
BR location. BR semantics and HardPACT's QP wrapper are unchanged. Shared checkpoint
service changes are confined to its MULE branch. A MULE-specific sensor-cache
adapter restores clipping after noise, which was lost when BR moved clipping to
its network boundary; BR's raw cache remains unchanged.

Diagnostics include applied alpha, ramp progress, raw/effective adaptive std,
effective correction RMS, branch KL/clip fraction, requested/realized payload
severity, raw evidence, thresholds and gate state. TensorBoard records a readable
Curriculum/disturbance_hold_reason; numeric pause reasons remain available to
existing scalar consumers. Checkpoints keep the full settling and evidence state.

Commands (repository root)
--------------------------

Local Apptainer runtime; each real run should use a new RUN_DIR::

    export IMAGE=/home/oscaryoungquist/Research/containers/isaaclab-hcr-v2.sif
    export OMNI_KIT_ACCEPT_EULA=YES

    # Resolve production settings and validate arguments; no simulator.
    RUN_DIR=/tmp/mule-config bash containers/isaaclab/comparisons.sh mule train \
      --config-dry-run

    # Two environments, four steps/update, eight updates, accelerated test-only gates.
    RUN_DIR=/tmp/mule-introduction-smoke bash containers/isaaclab/comparisons.sh mule smoke \
      --smoke-curriculum --save-interval 1 --log-dir /output/training

    # Fresh production; command provided, not executed as part of this change.
    RUN_DIR="$PWD/runs/mule-production" bash containers/isaaclab/comparisons.sh mule train \
      --seed 1 --log-dir /output/training

    # Resume the new-format smoke checkpoint for exactly one additional update.
    CHECKPOINT_DIR=/tmp/mule-introduction-smoke/training \
      RUN_DIR=/tmp/mule-introduction-resume \
      bash containers/isaaclab/comparisons.sh mule train \
      --checkpoint /checkpoints/model_8.pt --additional-iterations 1 --log-dir /output/training

For a production continuation, point CHECKPOINT_DIR to that run's training
directory and supply its model filename. Omit --additional-iterations to finish
its saved total budget, or supply the explicit additional budget desired.
Source directories are protected; continuation requires a distinct output path.
Use --config-dry-run for Python configuration validation; the shell's --dry-run
only prints dispatch. Ramp/std CLI switches are fresh-run overrides; resume
restores them from the checkpoint. The blend-severity setting is saved in the
physical contract. Earlier saved configurations without it retain their original
zero-severity blend, including when resumed before introduction; they do not
silently acquire the new 0.20 default.

Existing native lab/Unity wrappers use the same parser and defaults::

    bash legged_gym/scripts/go2_mule_lab.sh --headless --seed 1 --config-dry-run
    bash legged_gym/scripts/go2_mule_lab.sh --headless --seed 1
    # Within an existing Unity GPU allocation/container, with assigned visibility:
    bash legged_gym/scripts/go2_mule_unity.sh --seed 1

Validation performed
--------------------

266 affected CPU tests passed inside the installed Isaac Lab SIF (PyTorch 2.7.0,
Python 3.11). Coverage includes MULE learning, payloads, sensors, collection,
terrain inheritance, launchers, shared checkpoint transfer, BR readiness gate and
HardPACT curriculum regressions. Two existing dependency/legacy-migration warnings
were emitted. Strict existing likelihood tolerances were retained. The added
per-rollout replay test uses collection-sized batches: reshaping float32 GEMM
batches produced a 3.8e-6 log-probability rounding difference; collection-sized
replay passed the 2e-6 tolerance and existing shuffled PPO semantic checks passed.

On the RTX 3090, the final real Isaac Lab smoke ran two environments, four control
steps/update and eight updates (64 transitions), reached alpha 1 and requested
severity 1 under deliberately accelerated test gates, activated payloads and
recorded four periodic mass-change events. Result:
/tmp/mule-ramp-final-smoke/training/result.json.

A final three-update continuation from model_2.pt exercised restored mid-ramp
state, completion, settling and the first gated advancement. It ended at update 5,
alpha 1 and requested severity 0.25. Result:
/tmp/mule-ramp-final-resume/training/result.json.
An earlier one-update continuation from update 8 to 9 also passed.
Production configuration resolution reported simulator_initialized=false.
No production training, scheduler submission or publication was performed.

These checks do not establish long-run learning performance or suitability of
production thresholds. The optional standalone payload physical-check script
was updated for the new schedule but its full physical-probe mode was not rerun.

20% blend-severity follow-up
---------------------------

41 focused introduction, curriculum, production and payload tests passed.
The eight-update/two-environment Isaac Lab smoke in
/tmp/mule-blend-severity-smoke/training passed. Checkpoint inspection confirmed
requested progress [0, .20, .20, .20, .45, .70, .95, 1] under the accelerated
schedule, with both environments physically realizing .20 during blend/settling.
The larger post-settling increments here are smoke-only (production remains
.0025). Resume configuration preserved .20 and rejected an override. Existing
higher severity, explicit fixed-severity experiments and saved legacy settings
without the new field are covered by focused tests.


Configuration precedence for fresh launches
------------------------------------------

Standard lab, Unity and Apptainer launchers resolve shared training settings from
live HardPACT, then apply explicit method-file overrides, then CLI overrides.
Do not use the earlier shell helper that exported every dataclass default through
--training-overrides: that defeats inheritance.

Each training config class has a hardpact_override_fields tuple. For a shared
setting, add its name to that tuple and edit its existing field default in the
same class. Removing the name restores HardPACT inheritance. Unlisted shared
field defaults are for low-level standalone construction, not production overrides.
Method-owned settings (BR student budget, MULE adaptive std and ramp) already come
from their method config and need no tuple entry. Environment sizing, observation
schema and control settings continue through their existing environment resolver.

BR explicitly selects learning_rate, desired_kl, entropy_coef and
adaptive_ent_bounds. This preserves its 1e-4 actor LR, 0.01 desired KL, and the
edited entropy coefficient 0.005 / adaptive bounds [0.001, 0.01]. MULE currently
selects no shared training overrides; nominal std/entropy remain inherited.
Neither method overrides the shared 16,000 iteration budget. BR resolves a 14,000
teacher / 2,000 student recipe. To override the total in a file, add
max_iterations to that method's hardpact_override_fields and edit its field value.

Resolved manifests and --config-dry-run include file_training_overrides. Ordinary
resume uses the saved configuration; edits only affect fresh runs, not running
jobs or checkpoint contracts. No HardPACT config is mutated by these overrides.
