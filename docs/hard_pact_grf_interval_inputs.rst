HardPACT interval-conditioned GRF decoder
========================================

The GRF decoder input is now ordered as::

    [latent sample, detached explicit estimates,
     detached previous executed post-QP torque (12),
     detached current initial-state nominal pre-QP torque (12)]

Its width is ``latent_dim + explicit_dim + 24`` (52 with the current 16-D
latent and 12-D explicit estimates). The external-wrench decoder retains
``latent_dim + explicit_dim + 12`` and uses only previous executed torque.
Actor inputs, QP matrices/objectives/weights, action-delay selection, saturation,
training schedules, interval-average GRF regression labels and normalization
are unchanged.

The current nominal comes from the existing bounded PD+feedforward conversion
of the delay-selected command at the initial control-step joint state. It is
stored in the existing ``nominal_torque`` transition field, including compact
and no-QP variants. A single GRF prediction is made before physics substepping
and held in yaw-local coordinates; world rotation can still refresh per solve.

Supervised training, PINNs, sampled PPO-QP replay and diagnostics use that
stored initial-state nominal, alongside the matching previous executed torque.
The QP's actuator input still recomputes nominal torque at its sampled physics
substep and retains its existing policy gradient. Decoder torque inputs carry
no gradient to either action channel. The latent and GRF decoder keep their
existing gradient routes. HardPACTPos has zero feedforward in its nominal and
uses the same decoder contract and matched transition labels.

Measured complete-swing supervision
-----------------------------------

``IntervalGRFProcessor.interval_loaded`` accumulates a Boolean OR per foot:
measured contact OR any nonzero deadbanded/clipped GRF, over every substep.
The auxiliary zero-force target applies only to the complement, provided an
interval has measured samples. This catches brief touchdown/liftoff as well
as sub-contact-threshold conditioned forces; cancellation in the average
cannot create a false complete-swing label.

``interval_swing_mask`` is captured before reset, copied with its PPO
transition, and reset with the processor. The auxiliary also excludes reset,
timeout, teleport and push-invalid intervals using the existing
``physics_valid_mask``. This validity restriction is specific to the new
auxiliary; existing regression-loss validity is preserved. The existing
coefficient and normalized squared-force loss are retained. Its dedicated
forward detaches latent, explicit estimates and both torques, so only GRF
head parameters receive this additional gradient.

Inference continues to use predicted contact probabilities for QP stance and
force gating. Measured swing labels never enter a decoder input or exported
policy. Swing-loss metrics refer to measured complete swing; removed-force
diagnostics still describe predicted-contact gating.

Checkpoint and export compatibility
-----------------------------------

The model's ``physics_input_semantics`` is 3 and deployment schema is 20.
Strict and weights-only model loads reject previous contracts rather than
silently changing their meaning. A v2 model can be explicitly migrated::

    from rsl_rl.modules.hard_pact_physics import migrate_grf_v2_state_dict

    migrated = migrate_grf_v2_state_dict(old_checkpoint["model_state_dict"])
    new_actor.load_state_dict(migrated, strict=True)

This appends 12 zero columns to the GRF head's first linear layer, preserving
its initial prediction exactly regardless of the new torque input. All wrench
weights remain untouched. Start with fresh optimizer state and generate a new
training/deployment envelope; do not relabel an old full checkpoint or reuse
incompatible optimizer moments. Older, pre-v2 semantics are deliberately not
migrated by this helper.

The current portable exporter in ``deployments/nov29`` exposes::

    grf, raw_wrench, qp_wrench = policy.physics(
        latent, explicit, previous_executed_total_nm, current_nominal_total_nm)

Compute ``current_nominal_total_nm`` after command-delay selection, before the
first QP solve, using initial q/dq. Hold both torque snapshots and the prediction
through the interval. Update host callers and exported policies together.
Archived older policy bundles retain their original interfaces; they are not
silently reinterpreted. Python export/verification, the C++ API example, frozen
evaluation and RSS shadow diagnostics follow the new contract. Frozen sampled
evaluation also uses two equivalent clamp operations to support the existing
per-channel tensor standard-deviation lower bounds on current PyTorch.

Validation
----------

Focused tests cover input/rollout/replay/export parity, detached torque and
explicit inputs, latent gradients, GRF-only auxiliary gradients, partial contact,
cancelling forces, invalid rows, reset snapshots, Pos transition pairing and
explicit zero-column migration. The four-environment native IsaacLab smoke
runs four control intervals with a partial reset and decoder forward/backward
checks. It creates no PPO training run and performs no hardware motion.

Run the native smoke with the existing image::

    ISAACLAB_SIF=/home/oyoungquist/isaaclab-apptainer-build/isaaclab-hcr-v2.sif \
      bash scripts/check_hard_pact_grf_container.sh \
      --task go2_hard_pact_isaaclab --gpu cuda:0 --num_envs 4 --headless

Run the focused unit checks in an environment with PyTorch and dependencies::

    SIMULATOR=isaaclab PYTHONPATH=.:tests python -m pytest -q \
      tests/test_hard_pact_grf_interval_inputs.py \
      tests/test_hard_pact_causal_physics.py \
      tests/test_hard_pact_swing_grf.py \
      tests/test_hard_pact_auxiliary.py \
      tests/test_hard_pact_pos_auxiliary.py \
      tests/test_hard_pact_qp_modes.py \
      tests/test_hard_pact_action_replay.py \
      tests/test_go2_hard_pact_grf.py \
      tests/test_go2_hard_pact_physics_heads.py \
      tests/test_hard_pact_ppo_latent_replay.py \
      tests/test_hard_pact_contact_indexing_and_inverse_gate.py \
      tests/test_rss_sph_policies.py \
      tests/test_eval_hard_pact_frozen.py

Completed validation: 129 tests passed, 15 subtests passed, two CUDA-QP tests
skipped in the CPU container invocation. The four-environment, four-interval
IsaacLab CUDA smoke passed, including partial resets and decoder gradients.
No long training run was started. Logs are saved in
``diagnostics/grf_interval_v3_20261214/``.
