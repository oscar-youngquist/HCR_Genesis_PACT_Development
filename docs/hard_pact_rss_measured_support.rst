RSS measured-GRF feedforward guidance
====================================

RSS variants with FF guidance select ``actor_regularizers.load_allocator =
'measured_grf'`` in ``ablation_configs.py``. The unrelated non-RSS path retains
its selectable ``'exact'`` allocator. Disabled FF-guidance ablations still have
``lambda_load = 0``. Configuration values are:

* ``load_allocation_regularization = 0.05`` (dimensionless lambda).
* ``load_force_scale_n = 50.0`` and ``load_moment_scale_nm = 25.0``.
* ``lambda_load = 0.10``; the existing actor warmup is unchanged.

The exact allocator's balance tolerances do not apply to measured-GRF guidance.
Set ``load_allocator`` on the resolved RSS ``algorithm.actor_regularizers``
configuration to choose either implementation; the RSS factory enables the new
one by default. No execution-QP settings are changed.

Allocation
----------

Use the existing pre-transition joint/base pose and contact Jacobians, realized
robot mass/CoM gravity g(q), and the full interval-average applied external
6-DoF wrench W about the base origin. Neither W nor gravity is estimated by the
policy or clipped by QP deployment limits. There are no acceleration, Coriolis,
or passive-dynamics terms in the target.

Measured stance comes from the current-state binary contact labels already in
rollout storage, aligned to the pre-transition geometry. Positive measured
interval-average vertical GRFs give relative loading among these stance feet.
The existing GRF supervision target includes the established deadband/clipping;
its normalization is undone for this calculation. Its yaw-frame z component is
also world vertical. No new per-transition measured-force tensor is stored.
Swing measurements are excluded from the reference normalization and swing
force columns and output forces are zeroed.

With b = (g - J_b^T W)[:6], F_required = b[:3], and weights from normalized
positive measured vertical forces, f_ref,i = w_i F_required. The objective is::

    ||D (A f - b)||² + lambda ||(f - f_ref)/F_scale||²

Let H = D A F_scale and x_ref = f_ref/F_scale. The detached batched solution is::

    y = solve_ex(H H^T + lambda I_6, D b - H x_ref)
    f = F_scale (x_ref + H^T y)
    tau_FF_target = (g - J_b^T W - J_c^T f)[6:]

There is no exact-equilibrium eligibility threshold. One/two-foot stance may
produce feasible partial wrench compensation. Finite values, solver success,
loaded measured stance, nonnegative normal force, and the existing friction
pyramid remain required. Transition/delay validity and nonzero actuator FF
authority remain required by the loss. This is an unconstrained regularized
allocation followed by feasibility rejection, not an extra QP.

Sampling, gradients and caching
-------------------------------

Per the updated request, guidance uses the **sampled** delay-selected FF command,
not the policy mean. Existing action clipping, command scaling, motor strength,
and feedforward gains map it to physical FF torque. The normalized Huber
reduction and stance-joint mask are unchanged. An actor-owned VJP excludes
exploration standard deviation explicitly while preserving the sampled forward
value. Targets, measured GRFs, encoder, PD output branch, physics heads and QP
receive no guidance gradients. Shared actor trunk weights can affect both action
channels after an update, as before.

Storage exposes views of existing measured labels to the support builder. A
per-update minibatch cache holds only detached targets, feasibility and scalar
diagnostics. The storage generator samples one fixed permutation before all
PPO epochs, so a minibatch ordinal identifies unchanged target inputs. The cache
is reset for each new rollout/update; stochastic policy FF is recomputed by the
existing PPO replay. Changing storage to reshuffle each epoch would require
keying this cache by transition IDs instead.

Diagnostics and checks
----------------------

Existing ``physics/actor_regularizers/load/`` logging includes
``valid_target_fraction``, ``valid_fraction``, nonfinite/solver/unilateral/
friction/transition/delay-source/authority rejection fractions, unloaded and
empty-stance fractions, and ``balance_residual`` (the normalized wrench residual
norm). Rejection categories can overlap. ``target_magnitude_nm``, ``error_nm``
and ``sampled_ff_mae_nm`` report physical magnitudes. ``zero_ff_mae_nm`` and
``improvement_over_zero_nm`` compare FF against a zero-output baseline; positive
improvement means lower MAE. Allocator diagnostics precede transition and
actuator-authority filtering; ``valid_fraction`` is the final loss eligibility.

Focused tests cover agreement with a direct primal regularized solve, static
and asymmetric six-axis loading, partial one/two-foot support, swing masking,
unloaded/nonfinite/friction rejection, sampled-versus-mean loss differences,
std/PD/encoder gradient isolation, target cache reuse, and RSS ablation updates.
Run them with::

    SIMULATOR=isaaclab PYTHONPATH=.:tests \
      "$HOME/.conda/envs/lr_lab_cupiqp/bin/python" -m pytest \
      tests/test_hard_pact_actor_regularizers.py \
      tests/test_hard_pact_rss.py tests/test_hard_pact_action_replay.py -q

CPU result: 67 passed, 7 CUDA-only cases skipped. Output:
``/tmp/rss-measured-tests.log``.

Native validation (2026-12-16): the four-environment/four-control-step RSS-full
IsaacLab smoke completed one PPO update, 32 rollout QP rows and 16 PPO QP rows,
with no solver exception. Its initial intervals had zero eligible support loss;
nonzero guidance and partial-support behavior are exercised by the focused
synthetic tests. Log: ``/tmp/rss-measured-support-small-smoke.log``. An earlier
8-environment run completed but reported a cuBLAS allocation failure on the
busy GPU; it is not counted as a clean QP smoke.

Reproduce the small smoke after activating ``lr_lab_cupiqp``::

    LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6" SIMULATOR=isaaclab PYTHONPATH=. \
      python tests/smoke_hard_pact_rss.py \
      --task go2_hard_pact_rss_full_isaaclab --headless --gpu cuda:0 --num_envs 4

No long training, hardware execution, or SysID fitting was performed.

GPU validation (2026-12-17)
---------------------------

Physical GPU 1 (RTX 4090) was isolated with ``CUDA_VISIBLE_DEVICES=1``; it is
therefore logical ``cuda:0`` inside the validation processes. The focused suite
passed **80 tests, no skips**, including all previously skipped CUDA tests,
cuPIQP/PPO checks, explicit GPU measured-allocation and sampled-FF VJP tests,
and float32 CPU/GPU parity. The only pytest warning was the existing hppfcl
import deprecation. Command::

    CUDA_VISIBLE_DEVICES=1 SIMULATOR=isaaclab PYTHONPATH=.:tests \
      "$HOME/.conda/envs/lr_lab_cupiqp/bin/python" -m pytest \
      tests/test_hard_pact_actor_regularizers.py \
      tests/test_hard_pact_rss.py tests/test_hard_pact_action_replay.py -q

Two validation-only issues were corrected: a stale expected diagnostic-key set
omitted ``recovery_budget/quadratic_weighted``, and CPU/GPU parity depended on
TF32 being enabled by preceding tests. The parity regression now tests IEEE
float32 and TF32 independently, restoring the original global setting afterward.
The TF32 fixture differed by about 0.0023 Nm; its allowed absolute error is
0.005 Nm, versus 0.0002 Nm for IEEE float32 (both with rtol 2e-5). Both require
identical eligibility decisions. No production precision setting was changed.

The native headless IsaacLab RSS-full smoke on the same GPU completed eight
environments, 24 control steps and one PPO update (192 transitions), with no
cuBLAS allocation error or solver exception. It is a startup/update smoke,
not evidence of learned performance. Command::

    CUDA_VISIBLE_DEVICES=1 \
      LD_PRELOAD="$HOME/.conda/envs/lr_lab_cupiqp/lib/libstdc++.so.6" \
      bash legged_gym/scripts/go2_hard_pact_rss_full_lab.sh \
      --smoke --headless --gpu cuda:0 --seed 1 --num_envs 8

Logs: ``/tmp/rss-support-cuda1-pytest.log`` and
``/tmp/rss-support-cuda1-isaaclab.log``. Native run artifacts:
``logs/hardpact_iclr/go2_hard_pact_rss_full/Dec17_13-00-02_hard_pact_rss_full_isaaclab/``.
