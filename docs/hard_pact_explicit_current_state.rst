HardPACT current-state explicit estimation
=========================================

The estimator predicts the state represented by the current observation history,
not the state after executing the action. Both HardPACT rollout runners snapshot
``explicit_labels_buf`` immediately before ``env.step()``. This detached 12-value
snapshot survives in-place environment updates, resets and timeout handling and
uses the existing transition storage and minibatch permutation. Existing invalid
transition masks remain unchanged. The next rollout step captures the reset
state's labels alongside its reset observation history.

Only explicit supervision moves to the pre-step boundary. Privileged
reconstruction, interval-average GRF and external-wrench targets remain
forward-looking. GRF conditioning still uses the stored previous executed and
current initial nominal torques; complete-swing supervision still uses the
measured interval-wide mask. No estimator evaluation or privileged input is added
to inference, and the 50 Hz estimator/QP execution schedule is unchanged.

Architecture and configuration
------------------------------

The existing deterministic context features feed a shared ELU trunk configured
by ``policy.cenet_explicit_layers = [128, 128]``. Each independent nonlinear ELU
head defaults to ``[64, 32]`` followed by a linear output::

    cenet_explicit_head_layers = {
        'velocity': [64, 32], 'contact': [64, 32],
        'clearance': [64, 32], 'height': [64, 32],
    }

The concatenated interface is unchanged: body linear velocity (3), contact
probabilities (4), foot clearance (4), terrain-relative torso height (1). Contact
logits are transformed exactly once with the existing epsilon-scaled sigmoid.
Linear initialization and gradient ownership follow the former explicit
network; the shared context encoder and stochastic latent are unchanged. Each
head can train independently while sharing trunk gradients. Physics-head
explicit conditioning remains detached.

Explicit-estimator parameter counts (context encoder excluded):

==================== ============ ============ ===========
Configuration        Previous     New          Increase
==================== ============ ============ ===========
Go2 HardPACT         38,636        69,644        31,008
Go2 HardPACTPos      25,356        65,548        40,192
==================== ============ ============ ===========

These counts use the existing respective 88-D and 56-D deterministic features.
The previous torque+position decoder used [128, 128, 64, 32]; the previous
position-only decoder used [128, 128]. The latent widths are not changed.

Independent loss weights
------------------------

``algorithm.explicit_loss_weight`` remains the common multiplier. Within it:

* ``explicit_velocity_loss_weight``: 1.0 by default.
* ``contact_probability_loss_weight``: existing default 0.2 (HardPACT),
  0.1 (HardPACTPos).
* ``explicit_clearance_loss_weight``: 1.0 by default.
* ``explicit_height_loss_weight``: existing default 2.0 (HardPACT),
  4.0 (HardPACTPos).

For per-component means V (velocity MSE), C (contact BCE with logits),
F (clearance MSE), and H (height MSE), the loss inside the common multiplier is::

    (3 * velocity_weight * V + 4 * clearance_weight * F
       + height_weight * H) / 8 + contact_weight * C

This preserves the original eight-continuous-value denominator and four-foot
BCE reduction, including the previous default gradients. Masked rows are removed
before arithmetic. Each raw component is reported through existing auxiliary
logging; for RSS-full the TensorBoard tags are
``Loss/auxiliary_explicit_base_linear_velocity``,
``Loss/auxiliary_explicit_contact_probabilities``,
``Loss/auxiliary_explicit_foot_clearance``, and
``Loss/auxiliary_explicit_height``.

Checkpoint and deployment contract
----------------------------------

The checkpoint marker ``explicit_estimator.current_state_head_semantics`` and
new branch keys reject the former shared, post-action estimator even with
``strict=False``. There is no lossless migration of its learned next-state
semantics to the new heads; start fresh training. The external 12-D output
interface alone does not imply checkpoint compatibility.

Deployment schema 21 records current-state target timing, shared trunk, and
independent head widths. Portable TorchScript exports reuse the same raw-output
network and contact conversion. Evaluation, collection and export constructors
forward the head configuration. Old contracts require retraining/re-export,
not a metadata version edit.

Validation (2026-12-16)
-----------------------

Focused tests exercise the actual runner capture/step/submission statements
with in-place resets and timeouts, shuffled storage pairing for both variants,
per-head gradient isolation, default loss and gradient equivalence, empty/NaN
mask handling, checkpoint rejection, and deterministic portable inference
parity. Existing auxiliary, replay, GRF, height, QP and ablation tests were also
run together with the current contract suite: 125 passed, 19 subtests passed,
and one CUDA-only unit case skipped in the CPU test process. Output:
``/tmp/hardpact-contract-cleanup-tests.log``.

The obsolete ``test_go2_hard_pact_parity.py`` suite was removed: HardPACT is no
longer a configuration-identical legacy PACT alias, and full/position-only
models need not share history lengths, latent widths, rewards or curricula.
``test_go2_hard_pact_contracts.py`` retains registration, per-variant observation
validation, configured-model checkpoint round-trips and 50 Hz timing coverage.
Detailed replay, estimator and physics regressions remain in their dedicated
suites. No incompatible cross-variant weight transfer is assumed.

A native headless IsaacLab RSS-full smoke completed eight environments, 24
control steps and one PPO/QP update (192 transitions). All four explicit loss
components were present and finite in TensorBoard. No long training, hardware
execution, or SysID fitting was performed. Reproduce the smoke with::

    LD_PRELOAD="$HOME/.conda/envs/lr_lab_cupiqp/lib/libstdc++.so.6" \
      bash legged_gym/scripts/go2_hard_pact_rss_full_lab.sh \
      --smoke --headless --gpu cuda:0 --seed 1 --num_envs 8

Smoke log: ``/tmp/explicit-current-smoke.log``.
Run artifacts:
``logs/hardpact_iclr/go2_hard_pact_rss_full/Dec16_14-56-03_hard_pact_rss_full_isaaclab/``.

Run the new focused regressions with::

    SIMULATOR=isaaclab PYTHONPATH=.:tests \
      "$HOME/.conda/envs/lr_lab_cupiqp/bin/python" -m pytest \
      tests/test_hard_pact_explicit_current.py -q
