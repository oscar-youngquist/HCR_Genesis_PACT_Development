Go2 RSS full deployment package — December 17
============================================

Pinned artifact
---------------

``archive/go2_rss_full_17500.zip`` contains the deployable inference checkpoint
``policy.pt``, API and integration documentation, the saved deployment contract,
resolved configuration, nominal Go2 URDF, reference dynamics/QP source,
CPU/GPU conformance results and standalone verification fixtures.

Source: ``Dec14_19-42-33_hard_pact_rss_full_isaaclab/model_17500.pt``;
stored next-update index: 17501. This was the latest saved checkpoint from the
active 4096-environment RSS-full run when selected. The running job was neither
stopped nor modified. Subsequent checkpoints are not automatically repackaged.
Checkpoint SHA256:
``9dc19b0a39a0502c0f358add0037cf2d8228969ab2f1957e35244cfcad3fd3ae``.

The optimizer, critic and reconstruction decoder are omitted from the portable
artifact. This is an inference package, not a resumable training checkpoint.

Compatibility and relevant changes
----------------------------------

This checkpoint has deployment schema 20 and physics input semantics v3.
Its shared explicit MLP is [128,128,64,32] -> 12, with 88 deterministic encoder
features. It does NOT contain the later independent explicit heads,
current-state explicit label alignment, or measured-GRF-regularized FF support
allocator. Editing source files does not update an already-running process.
The checkpoint's recorded Git hash identifies source metadata at save time;
its state-dict shapes/markers and saved contract determine the actual model.
No weights were migrated, padded, retrained or silently discarded.

Included v3 changes require the GRF decoder to receive BOTH the previous
executed post-QP torque and the current initial bounded pre-QP torque. Its
input width is 68 (32 latent + 12 explicit + 12 previous + 12 current).
The external-wrench decoder remains width 56 and ignores current nominal
torque. The measured interval-wide swing mask is a training target only;
deployment retains predicted-contact gating at probability 0.5. No measured
contact labels are required by inference.

The exporter now has an explicit ``--legacy-shared-explicit`` switch, guarded
by schema 20 and checkpoint markers, to preserve this model's shared estimator.
Normal modern training/checkpoint compatibility checks remain unchanged.
The legacy implementation is archived in ``legacy_explicit.py`` from commit
``0d6f019b``. Reference source otherwise reflects the export-time repository;
it is not a claim that the running process loaded every current source change.

API essentials
--------------

All inputs are float32 batched tensors on the same device. See ``api.json``
for exact TorchScript method schemas, and ``README.rst`` for all units,
normalizations, frame conventions, QP equations and reset handling.

* ``forward(obs[B,57], history[B,1140])`` returns action[B,24], latent[B,32],
  explicit[B,12]. Use deterministic inference; no exploration sampling.
* Explicit order: scaled body velocity XYZ, four contact probabilities,
  four clearances, terrain-relative torso height. Foot order is FR/FL/RR/RL.
* Joint order: FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf,
  RL hip/thigh/calf. Joint angles and velocities are radians and rad/s.
* ``physics(latent, explicit, previous_executed_total_nm[B,12],
  current_nominal_total_nm[B,12])`` returns yaw-frame GRF[B,4,3] in N,
  raw wrench[B,6] and clipped QP wrench[B,6] in N/Nm, ordered Fx,Fy,Fz,Mx,My,Mz.
* Previous torque means the LAST completed physics substep's total applied
  torque, not its control-interval average. Reset it to zero.
* Current torque is bounded PD+FF from the delay-selected command and initial
  control-interval q/dq. Compute it after action/delay selection and before
  physics decoding. Hold both torque-conditioning inputs and predictions for
  the entire 20 ms control interval; do not refresh them at each QP substep.
* Use 50 Hz policy/decoder updates, 5 ms mechanics/QP steps (four per interval).
  Gains are Kp=30, Kd=0.75; position action scale is 0.25 rad and FF scale
  is 10 Nm. Maintain action clipping, physical torque saturation, delay queue,
  predicted contact gates, QP recovery and fallback as specified in README.

The scripted module does not implement a transport, watchdog, full dynamics
engine or QP solver. Integrate it with the existing native controller using
the supplied contract and fixtures. Loading policy.pt alone is not a complete
hardware controller. No hardware motion or closed-loop rollout was performed.

Verification and regeneration
-----------------------------

From an extracted package, with NumPy and PyTorch installed::

  python verify.py .

The standalone verifier checks every packaged SHA256, batch-1/8 neural vectors,
QP matrix scaling, selected primary/recovery certificates and accelerations.
The exporter additionally exercised actual BARD/cuPIQP primary, recovery and
fallback paths on physical GPU 1. CPU policy parity was exact for both batches.
GPU inference comparisons use 1e-5 absolute tolerance for neural outputs and
1e-3 N/Nm for physically scaled decoder outputs (relative tolerance 2e-5).
An initial unscaled 2e-5 physical tolerance failed at 2.93e-5 N; this rounding
result and a stricter 2e-6 neural check failure (3.55e-6 difference) are
retained in ``gpu_inference_validation.json``. Maximum final discrepancies
were 7.75e-7 action units, 3.55e-6 latent units and 2.93e-5 N GRF. This is synthetic
conformance validation, not physical deployment validation.

To regenerate from this repository into a NEW directory::

  CUDA_VISIBLE_DEVICES=1 SIMULATOR=isaaclab \
  LD_PRELOAD=/home/oyoungquist/.conda/envs/lr_lab_cupiqp/lib/libstdc++.so.6 \
  /home/oyoungquist/.conda/envs/lr_lab_cupiqp/bin/python deployments/nov29/export.py \
    --checkpoint logs/hardpact_iclr/go2_hard_pact_rss_full/Dec14_19-42-33_hard_pact_rss_full_isaaclab/model_17500.pt \
    --output deployments/dec17/archive/NEW_PACKAGE --device cuda:0 \
    --legacy-shared-explicit

This command exports the policy and core conformance files. PACKAGE_NOTES.rst,
api.json and GPU inference validation were added to this handoff after export;
SHA256.json was regenerated before standalone verification and ZIP creation.
