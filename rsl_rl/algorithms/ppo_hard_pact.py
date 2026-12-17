# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import os
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from rsl_rl.modules.hard_pact_control import bounded_nominal_torque, effective_feedback_gains, requested_torque_components
from .hard_pact_actor_regularizers import (
    ActorRegularizerConfig, fk_consistency_loss, compensation_demand, load_compensation_loss,
    nominal_support_gravity, detached_torque_imitation,
)
from rsl_rl.modules.hard_pact_physics import (
    explicit_supervision_loss,
    log_qp_swing_grf, GRFSwingMetricsAccumulator,
)
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
import random

from rsl_rl.utils import print_class_attributes

from rsl_rl.storage import RolloutStoragePACT
from rsl_rl.modules.hard_pact_physics import (
    GRFDecoderMetricsAccumulator,
    ContactEstimatorMetricsAccumulator,
    contact_estimator_metrics,
    normalized_grf_huber_loss,
    normalized_wrench_huber_loss,
    sanitize_and_clip_wrench_for_qp,
    wrench_regression_metrics,
)

from legged_gym.dynamics import (
    create_go2_dynamics,
    fixed_mechanics_forward_dynamics,
)
from rsl_rl.hard_pact_ablations import resolve_hard_pact_features

from .pc_grad import PCGrad
from .vae_kl_schedule import cosine_vae_beta
from .hard_pact_boot_statistics import ValidBootStatistics
from .hard_pact_bard import corrected_bard_inverse_dynamics_loss
from .hard_pact_bard import differentiable_bard_rollout_loss
from .hard_pact_bard import measured_contact_generalized_force
from .hard_pact_latent_diagnostics import (
    LatentDiagnosticsAccumulator, deterministic_subsample,
    diagonal_gaussian_kl, latent_ablation_metrics,
    policy_distribution_without_side_effects,
)
from .hard_pact_qp import (
    HardPACTDifferentiableQP,
    HardPACTQPConfig,
    projection_loss,
    recovery_projection_loss,
)


@dataclass(frozen=True)
class _DetachedMechanicsCache:
    """Flat, rollout-indexed mechanics with no autograd ownership.

    ``actual`` caches realized randomized mechanics for PINN supervision.
    ``deployment`` caches nominal mechanics at the selected QP substep.  The
    two instances are deliberately distinct so a projection can never obtain
    privileged mass, CoM, armature, or passive parameters by accident.
    """

    kind: str
    mass_matrix: torch.Tensor
    bias: torch.Tensor
    foot_jacobians: torch.Tensor
    base_jacobian: torch.Tensor
    pre_v_canonical: torch.Tensor | None = None
    post_v_canonical: torch.Tensor | None = None
    mass_com_wrench_world: torch.Tensor | None = None
    foot_acceleration_bias: torch.Tensor | None = None

    def index(self, indices):
        return _DetachedMechanicsCache(
            kind=self.kind,
            mass_matrix=self.mass_matrix[indices],
            bias=self.bias[indices],
            foot_jacobians=self.foot_jacobians[indices],
            base_jacobian=self.base_jacobian[indices],
            pre_v_canonical=(None if self.pre_v_canonical is None
                             else self.pre_v_canonical[indices]),
            post_v_canonical=(None if self.post_v_canonical is None
                              else self.post_v_canonical[indices]),
            mass_com_wrench_world=(
                None if self.mass_com_wrench_world is None
                else self.mass_com_wrench_world[indices]
            ),
            foot_acceleration_bias=(
                None if self.foot_acceleration_bias is None
                else self.foot_acceleration_bias[indices]
            ),
        )

    def as_context(self, dynamics):
        """Expose the small interface consumed by the rollout loss."""
        from types import SimpleNamespace
        return SimpleNamespace(
            dynamics=dynamics,
            mass_matrix=self.mass_matrix,
            bias=self.bias,
            foot_jacobians=self.foot_jacobians,
            base_jacobian=self.base_jacobian,
            pre_v_canonical=self.pre_v_canonical,
            post_v_canonical=self.post_v_canonical,
            mass_com_wrench_world=self.mass_com_wrench_world,
            forward_dynamics=lambda generalized_force:
                fixed_mechanics_forward_dynamics(
                    self.mass_matrix, self.bias, generalized_force
                ),
        )

def _yaw_local_to_world(values, quaternion_xyzw):
    """Rotate batched ``[..., xyz]`` vectors by base yaw only."""
    x, y, z, w = quaternion_xyzw.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    result = values.clone()
    result[..., 0] = cosine[:, None] * values[..., 0] - sine[:, None] * values[..., 1]
    result[..., 1] = sine[:, None] * values[..., 0] + cosine[:, None] * values[..., 1]
    return result


def _body_point_to_world(point_body, q_xyzw):
    """Rotate a body-frame point offset into world-aligned coordinates."""
    x, y, z, w = q_xyzw[:, 3:7].unbind(-1)
    rotation = torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(-1, 3, 3)
    return torch.einsum("bij,bj->bi", rotation, point_body)


def replay_qp_torques(desired_position, feedforward_torque, packet, feedback):
    """Live nominal actuator path plus the held decoder's causal torque snapshot."""
    if "sampled_qp_grf_conditioning_torque" not in packet:
        raise ValueError("QP replay lacks previous-executed decoder conditioning snapshot")
    def nominal(q, v):
        if "control_kp" in packet:
            return bounded_nominal_torque(desired_position,feedforward_torque,q.detach(),v.detach(),packet)
        if feedback is None:
            raise ValueError("QP replay requires the physical PD conversion")
        return feedforward_torque+feedback(desired_position,q.detach(),v.detach())
    return (nominal(packet["sampled_qp_q"][:,7:],packet["sampled_qp_v"][:,6:]),
            packet['sampled_qp_grf_conditioning_torque'].detach())


def disjoint_qp_epoch_mask(
    rollout_indices,
    anchor_indices,
    *,
    epoch,
    num_epochs,
    passes_per_iteration=1,
    shard_percentage=None,
    stratify_by_anchor=True,
    seed=1,
    iteration=0,
):
    """Return a deterministic, exactly covered PPO-QP shard.

    Every row is assigned a reproducible base epoch from its flat rollout
    index, run seed, and iteration.  Independent ranking within each stored
    physics anchor keeps every epoch approximately balanced over anchors.
    Selecting ``passes_per_iteration`` consecutive cyclic epochs gives every
    row exactly that many evaluations; the default one pass is a true
    disjoint partition.
    """
    if not 0 <= int(epoch) < int(num_epochs):
        raise ValueError("epoch must lie in [0, num_epochs)")
    if not 1 <= int(passes_per_iteration) <= int(num_epochs):
        raise ValueError("passes_per_iteration must lie in [1, num_epochs]")
    expected_percentage = 100.0 * int(passes_per_iteration) / int(num_epochs)
    if (
        shard_percentage is not None
        and abs(float(shard_percentage) - expected_percentage) > 1.0e-6
    ):
        raise ValueError(
            "exact disjoint QP coverage requires shard_percentage == "
            "100 * passes_per_iteration / num_epochs"
        )
    rollout_indices = rollout_indices.reshape(-1).to(torch.int64)
    anchors = anchor_indices.reshape(-1).to(
        device=rollout_indices.device, dtype=torch.int64
    )
    if anchors.numel() != rollout_indices.numel():
        raise ValueError("rollout and anchor index counts must match")
    selected = torch.zeros_like(rollout_indices, dtype=torch.bool)
    groups = (0, 1, 2, 3) if stratify_by_anchor else (None,)
    # Fixed integer hashing avoids mutable RNG state, making resume at the
    # same iteration exactly reproducible without enlarging checkpoints.
    salt = int(seed) + 104729 * int(iteration)
    for anchor in groups:
        rows = torch.arange(
            rollout_indices.numel(), device=rollout_indices.device
        )
        if anchor is not None:
            rows = rows[anchors == anchor]
        if rows.numel() == 0:
            continue
        keys = torch.remainder(
            rollout_indices[rows] * 1103515245 + salt, 2147483647
        )
        order = torch.argsort(keys, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel(), device=order.device)
        base_epoch = torch.remainder(rank, int(num_epochs))
        cyclic_distance = torch.remainder(int(epoch) - base_epoch, int(num_epochs))
        selected[rows] = cyclic_distance < int(passes_per_iteration)
    return selected

class PPO_HardPACT:
    r"""Self-contained PACT PPO for the HardPACT aliases.

    The legacy PPO rollout, clipped surrogate/value losses, entropy schedule,
    bootstrapping decision, spectral clipping, and checkpoint-facing optimizer
    attributes are retained locally. Three disjoint PCGrad/AdamW optimizers
    use one parameter snapshot per minibatch:

    1. Actor/critic: PPO plus QP projection, never PINNs or VAE losses.
    2. Encoder/explicit branch: auxiliary reconstruction/KL plus PINNs and QP
       projection. Decoder weights are frozen for auxiliary/PINN forwards.
    3. Privileged/GRF/wrench decoders: auxiliary reconstruction plus PINNs and
       QP projection, using detached auxiliary encoder samples.

    The supervised auxiliary objective retains

       ``L_aux = lambda_priv L_priv + beta L_KL + lambda_e L_e``
       ``        + lambda_F L_F + lambda_Wa L_W_active``
       ``        + lambda_Wn L_W_neutral``.

    One QP graph supplies isolated owned VJPs to all three optimizers. All
    gradients are computed before any parameter step, so no stale QP gradient
    is reused. Multiple encoder epochs are averaged auxiliary passes at this
    snapshot. PINNs reuse detached actor commands and cached actual mechanics.
    """
    actor_critic: nn.Module
    decoder_network: nn.Module
    def __init__(self,
                 actor_critic,
                 decoder_network,
                 num_priv_obs,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.99,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 use_spo=False,
                 pinn_lambda=0.001,
                 pinn_encoder_weight=0.05,
                 pinn_warmup=1000,
                 pinn_init_steps=500,
                 num_encoder_epochs=1, # number of epochs for hybrid encoder via supervised learning
                 vae_kld_weight=2.0,   # weight of KL divergence loss in VAE
                 vae_kl_initial_weight=0.0,
                 vae_kl_warmup_start=0,
                 vae_kl_warmup_iterations=0,
                 use_adaptive_entropy=True,
                 adaptive_ent_bounds=[0.01, 0.001],
                 adaptive_ent_lin_threshold=0.75,
                 adaptive_ent_ang_threshold=0.35,
                 adaptive_ent_ter_threshold=5.0,
                 adaptive_ent_softmax_temp=2.0,
                 reconstruction_indices=None,
                 auxiliary_learning_rate=2.0e-4,
                 privileged_loss_weight=1.0,
                 explicit_loss_weight=1.0,
                 contact_probability_loss_weight=1.0,
                 ppo_latent_diagnostics_enabled=False,
                 action_channel_usage_enabled=False,
                 action_channel_usage_interval=100,
                 action_channel_usage_sample_count=256,
                 ppo_latent_diagnostics_interval=100,
                 ppo_latent_diagnostics_sample_count=256,
                 latent_active_unit_variance_threshold=1.0e-2,
                 grf_loss_weight=1.0,
                 active_wrench_loss_weight=1.0,
                 explicit_height_loss_weight=1.0,
                 explicit_velocity_loss_weight=1.0,
                 explicit_clearance_loss_weight=1.0,
                 torso_force_loss_weights=(1.,1.,2.),
                 grf_axis_loss_weights=(1.,1.,2.),
                 neutral_wrench_loss_weight=0.25,
                 force_decoder_diagnostics_enabled=False,
                 bard_enabled=True,
                 bard_randomize_base_inertia=True,
                 bard_scale_rotational_inertia=True,
                 bard_urdf_path="resources/robots/go2/urdf/go2.urdf",
                 bard_batch_capacity=4096,
                 dynamics_backend="bard",
                 pinocchio_num_workers=None,
                 bard_inverse_enabled=True,
                 bard_rollout_enabled=True,
                 lambda_inverse=1.0,
                 lambda_rollout=1.0,
                 lambda_projection=1.0e-3,
                 lambda_qp_velocity_xy=None,
                 lambda_qp_velocity_yaw=None,
                 actor_physics_warmup_iterations=0,
                 actor_regularizers=None,
                 lambda_soft_constraint=1.0e-3,
                 profile_bard_timing=False,
                 console_debug=False,
                 pcgrad_diagnostics_enabled=False,
                 pcgrad_diagnostics_start_iteration=0,
                 pcgrad_diagnostics_interval=50,
                 pinn_projection_mode="legacy",
                 pinn_projection_norm_balance=True,
                 cache_rollout_mechanics=True,
                 ppo_qp_sampling="disjoint_epoch_partition",
                 ppo_qp_passes_per_iteration=1,
                 ppo_qp_shard_percentage=None,
                 ppo_qp_stratify_by_anchor=True,
                 ppo_qp_sampling_seed=1,
                 ppo_qp_sampling_logging_enabled=True,
                 ablation_variant=None,
                 hard_pact_qp=None,
                 action_clip=100.0,
                 ):
        
        self.device = device

        self.num_priv_obs = num_priv_obs
        self.reconstruction_indices = reconstruction_indices

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        self.num_enc_epochs = num_encoder_epochs
        self.vae_beta = float(vae_kld_weight)  # final KL weight
        self.vae_kl_initial_weight = float(vae_kl_initial_weight)
        self.vae_kl_warmup_start = int(vae_kl_warmup_start)
        self.vae_kl_warmup_iterations = int(vae_kl_warmup_iterations)
        if self.vae_kl_warmup_iterations < 0:
            raise ValueError("vae_kl_warmup_iterations must be nonnegative")
        self.current_vae_beta = self.vae_beta
        self.privileged_loss_weight = float(privileged_loss_weight)
        self.explicit_loss_weight = float(explicit_loss_weight)
        self.contact_probability_loss_weight = float(
            contact_probability_loss_weight
        )
        if self.contact_probability_loss_weight < 0.0:
            raise ValueError(
                "contact_probability_loss_weight must be nonnegative"
            )
        self.ppo_latent_diagnostics_enabled = bool(ppo_latent_diagnostics_enabled)
        self.action_channel_usage_enabled = bool(action_channel_usage_enabled)
        self.action_channel_usage_interval = int(action_channel_usage_interval)
        self.action_channel_usage_sample_count = int(action_channel_usage_sample_count)
        if self.action_channel_usage_interval <= 0 or self.action_channel_usage_sample_count <= 0:
            raise ValueError('Action channel usage interval and sample count must be positive')
        self.last_action_channel_usage = {}
        self.ppo_latent_diagnostics_interval = int(ppo_latent_diagnostics_interval)
        self.ppo_latent_diagnostics_sample_count = int(ppo_latent_diagnostics_sample_count)
        self.latent_active_unit_variance_threshold = float(latent_active_unit_variance_threshold)
        if self.ppo_latent_diagnostics_interval <= 0:
            raise ValueError("ppo_latent_diagnostics_interval must be positive")
        if self.ppo_latent_diagnostics_sample_count <= 0:
            raise ValueError("ppo_latent_diagnostics_sample_count must be positive")
        if self.latent_active_unit_variance_threshold < 0.0:
            raise ValueError("latent active-unit threshold must be nonnegative")
        self.last_latent_diagnostics = {}
        self._latent_diagnostics_due = False
        self.grf_loss_weight = float(grf_loss_weight)
        self.active_wrench_loss_weight = float(active_wrench_loss_weight)
        self.explicit_velocity_loss_weight = float(explicit_velocity_loss_weight)
        self.explicit_clearance_loss_weight = float(explicit_clearance_loss_weight)
        if any(not math.isfinite(w) or w < 0 for w in (
                self.explicit_velocity_loss_weight, self.explicit_clearance_loss_weight)):
            raise ValueError("explicit component weights must be finite and nonnegative")
        self.explicit_height_loss_weight=float(explicit_height_loss_weight)
        self.torso_force_loss_weights=tuple(torso_force_loss_weights)
        self.grf_axis_loss_weights=tuple(grf_axis_loss_weights)
        if (not math.isfinite(self.explicit_height_loss_weight) or self.explicit_height_loss_weight<0
                or any(len(w)!=3 or any(not math.isfinite(x) or x<0 for x in w)
                       for w in (self.torso_force_loss_weights,self.grf_axis_loss_weights))):
            raise ValueError('Height/XYZ supervision weights must be finite nonnegative (XYZ length 3)')
        self.neutral_wrench_loss_weight = float(neutral_wrench_loss_weight)
        self.force_decoder_diagnostics_enabled = bool(
            force_decoder_diagnostics_enabled
        )
        self._grf_diagnostics = None
        self._contact_diagnostics = None

        # ``pinn_encoder_weight`` remains in the constructor solely so legacy
        # configs instantiate unchanged. B1Z1 PCGrad replaced that historical
        # manual gradient-injection mechanism.

        # Adaptive entropy coefficent algorithm values
        self.use_adaptive_entropy = use_adaptive_entropy
        self.entropy_coef_bounds = adaptive_ent_bounds
        self.ent_linvelo_threshold = adaptive_ent_lin_threshold
        self.ent_angvelo_threshold = adaptive_ent_ang_threshold
        self.ent_terrain_threshold = adaptive_ent_ter_threshold
        self.ent_softmax_temperature = adaptive_ent_softmax_temp
        
        self.current_entropy_coef = entropy_coef
        self.entropy_coef = entropy_coef

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later

        # Disjoint actor, encoder and decoder ownership; retain the B1Z1
        # primary/physics PCGrad projection rule, not overlapping optimizers.
        actor_groups, context_groups = actor_critic.get_optim_groups()
        decoder_group = {
            "params": list(decoder_network.parameters()),
            "weight_decay": context_groups[0].get("weight_decay", 0.0),
            "name": "privileged_decoder",
        }
        shared_groups = [*context_groups, decoder_group]
        auxiliary_groups = [
            {**group, "params": list(group["params"]), "name": f"auxiliary_{group['name']}"}
            for group in shared_groups
        ]
        self.act_optimizer = PCGrad(
            optim.AdamW(actor_groups, lr=learning_rate),
            reduction="sum", owned_only=True,
        )
        self.transition = RolloutStoragePACT.Transition()

        # # We want to reduce the LR of the critic
        for param_group in self.act_optimizer.optimizer.param_groups:
            # specifically modifies the learning rate of the crtic specific parameters
            if "name" in param_group.keys():
                if "critic" in param_group["name"]:
                    param_group['lr'] = (learning_rate / 3.0)

        self.decoder = decoder_network

        self.ppo_parameters = list(dict.fromkeys(
            parameter for group in self.act_optimizer.optimizer.param_groups
            for parameter in group["params"]
        ))
        self.auxiliary_parameters = list(dict.fromkeys(
            parameter for group in auxiliary_groups
            for parameter in group["params"]
        ))
        self.auxiliary_decoder_parameters = list(dict.fromkeys(
            parameter for module in (
                self.decoder,
                self.actor_critic.physics_estimator.grf_head,
                self.actor_critic.physics_estimator.wrench_head,
            ) for parameter in module.parameters()
        ))
        decoder_parameter_ids = {id(p) for p in self.auxiliary_decoder_parameters}
        self.auxiliary_encoder_parameters = [
            p for p in self.auxiliary_parameters if id(p) not in decoder_parameter_ids
        ]
        # Separate Adam moments and PCGrad ownership for the two auxiliary
        # phases. No parameter belongs to more than one optimizer.
        self._old_auxiliary_groups = auxiliary_groups
        def owned_groups(decoders):
            return [{**g, "params": selected} for g in auxiliary_groups
                    if (selected := [p for p in g["params"]
                        if (id(p) in decoder_parameter_ids) == decoders])]
        self.enc_optimizer = optim.AdamW(owned_groups(False), lr=auxiliary_learning_rate)
        self.decoder_optimizer = optim.AdamW(owned_groups(True), lr=auxiliary_learning_rate)
        self.encoder_pcgrad = PCGrad(self.enc_optimizer, reduction="sum", owned_only=True)
        self.decoder_pcgrad = PCGrad(self.decoder_optimizer, reduction="sum", owned_only=True)
        # Retain the old encoder-facing attribute for external callers.
        self.auxiliary_optimizer = self.enc_optimizer

        self.boot_mult = 1.0
        self.use_boot = False

        self.pinn_weight_final = pinn_lambda
        self.pinn_weight = 0.0
        self.pinn_warmup_steps = pinn_warmup
        self.pinn_init = pinn_init_steps

        self.num_pinn_updates = 0

        self.hard_pact_features = resolve_hard_pact_features(
            ablation_variant, inverse_enabled=bard_inverse_enabled,
            rollout_enabled=bard_rollout_enabled)
        # Named ablations override switches; only the unselected base task
        # uses configurable representation losses. QP mechanics stay independent.
        self.bard_enabled = self.hard_pact_features.needs_bard
        self.bard_inverse_enabled = self.hard_pact_features.inverse_loss
        self.bard_rollout_enabled = self.hard_pact_features.rollout_loss
        self.lambda_inverse = float(lambda_inverse)
        self.lambda_rollout = float(lambda_rollout)
        self.lambda_projection = float(lambda_projection)
        self.lambda_qp_velocity_xy = float(lambda_projection if lambda_qp_velocity_xy is None else lambda_qp_velocity_xy)
        self.lambda_qp_velocity_yaw = float(lambda_projection if lambda_qp_velocity_yaw is None else lambda_qp_velocity_yaw)
        if (not math.isfinite(actor_physics_warmup_iterations)
                or actor_physics_warmup_iterations < 0
                or int(actor_physics_warmup_iterations) != actor_physics_warmup_iterations):
            raise ValueError("actor_physics_warmup_iterations must be a nonnegative integer")
        self.actor_physics_warmup_iterations = int(actor_physics_warmup_iterations)
        self.actor_physics_warmup_factor = 1.0
        if not all(math.isfinite(w) and w >= 0 for w in
                   (self.lambda_qp_velocity_xy,self.lambda_qp_velocity_yaw)):
            raise ValueError("QP velocity loss weights must be finite and nonnegative")
        self._actor_qp_velocity_loss = None
        self.actor_regularizers = ActorRegularizerConfig(**(actor_regularizers or {}))
        self._actor_load_loss = None
        self.last_actor_regularizer_metrics = {}
        self.last_actor_loss_metrics = {}
        self._actor_loss_sums = None
        self.lambda_soft_constraint = float(lambda_soft_constraint)
        # Opt-in benchmark instrumentation. CUDA events avoid synchronizing
        # between the shared-context inverse and rollout calculations; one
        # synchronization at the end of update materializes all durations.
        self.profile_bard_timing = bool(profile_bard_timing)
        self.console_debug = bool(console_debug)
        self.pcgrad_diagnostics_enabled = bool(pcgrad_diagnostics_enabled)
        self.pcgrad_diagnostics_start_iteration = int(
            pcgrad_diagnostics_start_iteration
        )
        self.pcgrad_diagnostics_interval = int(pcgrad_diagnostics_interval)
        if pinn_projection_mode not in ("legacy", "conflict_only"):
            raise ValueError("pinn_projection_mode must be legacy or conflict_only")
        self.pinn_projection_mode = pinn_projection_mode
        self.pinn_projection_norm_balance = bool(pinn_projection_norm_balance)
        self.cache_rollout_mechanics = bool(cache_rollout_mechanics)
        self.ppo_qp_sampling = str(ppo_qp_sampling)
        self.ppo_qp_passes_per_iteration = int(
            ppo_qp_passes_per_iteration
        )
        self.ppo_qp_shard_percentage = (
            None if ppo_qp_shard_percentage is None
            else float(ppo_qp_shard_percentage)
        )
        self.ppo_qp_stratify_by_anchor = bool(ppo_qp_stratify_by_anchor)
        self.ppo_qp_sampling_seed = int(
            1 if ppo_qp_sampling_seed is None else ppo_qp_sampling_seed
        )
        self.ppo_qp_sampling_logging_enabled = bool(
            ppo_qp_sampling_logging_enabled
        )
        if self.ppo_qp_sampling not in ("all", "disjoint_epoch_partition"):
            raise ValueError(
                "ppo_qp_sampling must be 'all' or "
                "'disjoint_epoch_partition'"
            )
        configured_learning_epochs = int(num_learning_epochs)
        if not 1 <= self.ppo_qp_passes_per_iteration <= configured_learning_epochs:
            raise ValueError(
                "ppo_qp_passes_per_iteration must be in [1, num_learning_epochs]"
            )
        expected_percentage = (
            100.0 * self.ppo_qp_passes_per_iteration
            / configured_learning_epochs
        )
        if self.ppo_qp_shard_percentage is None:
            self.ppo_qp_shard_percentage = expected_percentage
        if (
            self.ppo_qp_sampling == "disjoint_epoch_partition"
            and abs(self.ppo_qp_shard_percentage - expected_percentage) > 1.0e-6
        ):
            raise ValueError(
                "exact disjoint QP coverage requires "
                "ppo_qp_shard_percentage == "
                "100 * ppo_qp_passes_per_iteration / num_learning_epochs"
            )
        if self.pcgrad_diagnostics_interval < 1:
            raise ValueError("pcgrad_diagnostics_interval must be positive")
        self._rollout_actual_mechanics = None
        self._rollout_deployment_qp_mechanics = None
        self._pcgrad_audit_ran = False
        self._bard_timing_records = {
            "inverse": [], "rollout": [], "dynamics": [],
            "auxiliary": [], "pcgrad": [],
        }
        if min(
            self.lambda_inverse, self.lambda_rollout, self.lambda_projection,
            self.lambda_soft_constraint,
        ) < 0.0:
            raise ValueError(
                "physics loss weights must be nonnegative"
            )
        self.qp_config = replace(
            HardPACTQPConfig.from_dict(hard_pact_qp or {}),
            enabled=self.hard_pact_features.execution_qp,
            velocity_tracking_replay_enabled=(self.lambda_qp_velocity_xy>0 or self.lambda_qp_velocity_yaw>0),
        )
        self.hard_pact_qp = None
        from .hard_pact_recovery_budget import RecoveryLossBudget
        self.recovery_loss_budget = RecoveryLossBudget(self.qp_config, self.device)
        self._qp_training_iteration = 0
        self.last_qp_metrics = {}
        self._qp_full_audit_inputs = None
        self.action_clip = float(action_clip)
        if self.action_clip <= 0.0:
            raise ValueError("action_clip must be positive")
        self.last_inverse_dynamics_metrics = {}
        self.last_rollout_dynamics_metrics = {}
        self.last_physics_gradient_metrics = {}
        self.last_auxiliary_metrics = {}
        self.last_physics_loss_metrics = {}
        # Reporting keeps the configured inverse/rollout/soft composition but
        # intentionally excludes the outer PINN curriculum weight.  The
        # optimization objective remains unchanged.
        self.last_unweighted_pinn_loss = torch.zeros((), device=self.device)
        self.dynamics_backend = str(dynamics_backend).lower()
        if self.dynamics_backend not in ("bard", "pinocchio"):
            raise ValueError("dynamics_backend must be 'bard' or 'pinocchio'")
        self.physics_dynamics = None
        if self.actor_regularizers.lambda_fk > 0 and self.dynamics_backend != 'bard':
            raise ValueError('Actor FK regularization currently requires dynamics_backend="bard"')
        if self.bard_enabled or self.actor_regularizers.lambda_fk > 0 or self.actor_regularizers.lambda_load > 0:
            # Configuration paths are repository-relative, while launchers run
            # from legged_gym/scripts. Resolve relative URDFs against the repo
            # root derived from this source file so training is cwd-independent.
            resolved_bard_urdf_path = bard_urdf_path
            if not os.path.isabs(resolved_bard_urdf_path):
                repository_root = os.path.abspath(os.path.join(
                    os.path.dirname(__file__), "..", ".."
                ))
                resolved_bard_urdf_path = os.path.join(
                    repository_root, resolved_bard_urdf_path
                )
            backend_kwargs = {}
            if self.dynamics_backend == "pinocchio":
                backend_kwargs.update(
                    num_workers=pinocchio_num_workers,
                    profile_timing=self.profile_bard_timing,
                )
            self.physics_dynamics = create_go2_dynamics(
                self.dynamics_backend,
                os.path.abspath(resolved_bard_urdf_path),
                device=self.device,
                batch_capacity=bard_batch_capacity,
                randomize_base_inertia=bard_randomize_base_inertia,
                scale_rotational_inertia=bard_scale_rotational_inertia,
                **backend_kwargs,
            )
        # Compatibility alias for older runners and test fixtures. It points
        # to the selected implementation and never creates a second model.
        self.bard_dynamics = self.physics_dynamics

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        if self.console_debug:
            print_class_attributes(self)

    def configure_hard_pact_qp(
        self, torque_limits, position_limits, velocity_limits
    ):
        """Bind backend hard limits once without copying them per transition."""
        position_limits = torch.as_tensor(position_limits)
        # Genesis returns [num_envs, 2, 12], whereas Isaac-style backends use
        # [12, 2]. Limits are identical across environments, so retain one
        # table and normalize both layouts to canonical [12, lower/upper].
        if position_limits.ndim == 3:
            position_limits = position_limits[0]
        if position_limits.shape == (2, 12):
            position_limits = position_limits.transpose(0, 1)
        if position_limits.shape != (12, 2):
            raise ValueError(
                "HardPACT position limits must resolve to [12,2], got "
                f"{tuple(position_limits.shape)}"
            )
        velocity_limits = torch.as_tensor(velocity_limits).reshape(-1)
        if velocity_limits.numel() == 0:
            # Genesis has no velocity-limit query and legacy PACT intentionally
            # leaves its asset list empty. Keep the alias configuration exact
            # and bind the repository's calibrated Go2 URDF limits only to the
            # HardPACT QP backend object.
            velocity_limits = position_limits.new_tensor(
                [30.1, 30.1, 15.7] * 4
            )
        if velocity_limits.numel() < 12:
            raise ValueError("HardPACT requires 12 joint velocity limits")
        self.hard_pact_qp = HardPACTDifferentiableQP(
            self.qp_config,
            torch.as_tensor(torque_limits).reshape(-1)[:12],
            position_limits[:12, 0],
            position_limits[:12, 1],
            velocity_limits[:12],
        )

    def _actor_physics_weight_at_iteration(self, iteration):
        """Resume-exact cosine ramp from QP activation; zero duration disables it.

        Only the actor's combined secondary PCGrad objective is scaled, after
        its individual weights. Encoder/decoder PINNs and execution are unchanged.
        """
        return cosine_vae_beta(iteration, 0.0, 1.0,
                               self.qp_config.warmup_iterations,
                               self.actor_physics_warmup_iterations)

    def _warmup_actor_losses(self, losses):
        # Keep PPO untouched and avoid even a multiply when warmup is disabled.
        if len(losses) > 1 and self.actor_physics_warmup_factor != 1.0:
            return [losses[0], losses[1] * self.actor_physics_warmup_factor]
        return losses

    def qp_enabled_at_iteration(self, iteration=None):
        """One gate for rollout, deployment mechanics, sampling, and replay.

        QP warmup is independent of the PINN weight and immutable ablation
        flags. The runner sets the absolute iteration before collecting data;
        update() also records it for direct algorithm callers/tests.
        """
        if not self.hard_pact_features.execution_qp or self.hard_pact_qp is None:
            return False
        if iteration is None:
            iteration = getattr(self, "_qp_training_iteration", 0)
        warmup = getattr(getattr(self, "qp_config", None), "warmup_iterations", 0)
        return int(iteration) >= warmup
        
        
    @property
    def compact_coupled_ppo(self):
        """Compact path shared by unguided position-only and coupled RSS PPO.

        Keep the existing flag name for callers; neither baseline needs an
        action/physics replay graph or encoder gradients from the PPO loss.
        """
        return (
            self.hard_pact_features.variant_id in ("rss_pos_ppo", "rss_coupled_ppo")
            and not self.hard_pact_features.needs_bard
            and not self.hard_pact_features.soft_constraint_penalty
            and self.actor_regularizers.lambda_fk == 0
            and self.actor_regularizers.lambda_load == 0
        )

    @property
    def compact_no_qp(self):
        """RSS paths whose auxiliary objectives have independent graphs."""
        return self.compact_coupled_ppo or (
            self.hard_pact_features.variant_id == "rss_guided_no_qp"
            and not self.hard_pact_features.needs_bard
            and not self.hard_pact_features.soft_constraint_penalty
        )

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, priv_obs_shape, obs_hist_shape, action_shape, torso_velo_shape, grf_shape, wb_shape):
        self.storage = RolloutStoragePACT(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, priv_obs_shape, obs_hist_shape, \
                                              action_shape, torso_velo_shape, grf_shape, wb_shape, self.device,
                                              store_legacy_pinn_dynamics=False,
                                              # HardPACT consumes canonical named mechanics and
                                              # current history; legacy PINN buffers are unused.
                                              store_legacy_history=False,
                                              latent_noise_dim=(
                                                  self.actor_critic.context_encoder.ce_out_mean.out_features
                                              ))

    def test_mode(self):
        self.actor_critic.test()

    def _set_std_clip_lwr(self, clip_val=0.1):
        self.actor_critic._set_std_clip_lwr(clip_val)

    def set_entropy_coef(self, coef=1e-3):
        if self.use_adaptive_entropy: 
            self.current_entropy_coef = coef
        else:
            self.entropy_coef = coef        
        
    def update_adaptive_entropy_coef(self, performance_metrics):
        from rsl_rl.utils.adaptive_entropy import performance_gap_entropy
        self.current_entropy_coef = performance_gap_entropy(
            performance_metrics, self.entropy_coef_bounds,
            (self.ent_linvelo_threshold, self.ent_angvelo_threshold, self.ent_terrain_threshold),
            self.ent_softmax_temperature)
        return self.current_entropy_coef
    
    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs, obs_history, prev_obs, prev_obs_hist, pprev_obs, pprev_obs_hist):
        # Replay data is required for PPO even when optional diagnostics are off.
        latent_noise = torch.randn(
            obs.shape[0], self.actor_critic.context_encoder.ce_out_mean.out_features,
            device=obs.device, dtype=obs.dtype,
        )
        if self.use_boot:
            all_actions = self.actor_critic.act(obs, obs_history, latent_noise=latent_noise).detach()
        else:
            all_actions = self.actor_critic.act_bootmask(obs, obs_history, latent_noise=latent_noise).detach()
        self.transition.latent_noise = latent_noise
        self.transition.latent_boot_mask = torch.full(
            (obs.shape[0], 1), self.use_boot, device=obs.device, dtype=torch.bool
        )

        # Compute the actions and values
        #  - Position Control
        self.transition.actions =  all_actions
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # Save the standardized draw, not a reparameterized tensor. During
        # PPO, a_current = mu_current + sigma_current * epsilon_stored gives a
        # differentiable stochastic replay while log probability continues to
        # use the original raw sample in `transition.actions`.
        if not self.compact_coupled_ppo:
            self.transition.action_noise = (
                (all_actions - self.transition.action_mean)
                / self.transition.action_sigma.clamp_min(1.0e-8)
            ).detach()

        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.observation_history = obs_history
        self.transition.critic_observations = critic_obs

        # PINN stuff
        self.transition.prev_obs      = prev_obs
        self.transition.prev_obs_hist = prev_obs_hist
        self.transition.pprev_obs      = pprev_obs
        self.transition.pprev_obs_hist = pprev_obs_hist
        
        return all_actions
    
    def process_env_step(self, rewards, dones, infos, grf_labels, obs_labels, explicit_labels, gt_forces, mass_mats, bias_vecs, torso_acc):
        self.transition.rewards = rewards.clone()
        
        self.transition.dones = dones
        # Values from the next-time step used as labels for the decoder network
        self.transition.grf_targets = grf_labels

        # This is now the stack of critic observations, we want to prune off the last one
        reconstruction_target = obs_labels[:, -self.num_priv_obs:]
        if self.reconstruction_indices is not None:
            reconstruction_target = reconstruction_target[:, self.reconstruction_indices]
        self.transition.obs_targets = reconstruction_target

        # HardPACT runners supply the pre-step current-state snapshot here.
        self.transition.explicit_labels = explicit_labels
        self.transition.hard_pact = infos.get("hard_pact_transition")
        if self.compact_no_qp and self.transition.hard_pact is not None:
            required = {
                "previous_executed_torque", "nominal_torque", "interval_swing_mask", "total_external_wrench_label_yaw_normalized",
                "sustained_wrench_active_mask", "push_event_mask", "reset_mask",
                "timeout_mask", "teleport_mask", "physics_valid_mask",
            }
            if self.action_channel_usage_enabled:
                required.update(("pre_q", "pre_v", "control_kp", "control_kd",
                                 "control_motor_strength", "control_feedback_weight",
                                 "control_feedforward_weight"))
            if not self.compact_coupled_ppo:
                required.update((
                    "sampled_action_delay", "delayed_action_source_valid",
                    "pre_q", "pre_v", "actor_fk_stance", "actor_fk_next_feet_body",
                    "total_external_wrench_label_world", "realized_added_mass",
                    "realized_com_shift_body", "control_kp", "control_kd",
                    "control_motor_strength", "control_feedback_weight",
                    "control_feedforward_weight", "control_torque_limits",
                ))
            self.transition.hard_pact = {
                name: value for name, value in self.transition.hard_pact.items()
                if name in required
            }
        
        if (self.transition.hard_pact is not None
                and not (self.bard_inverse_enabled or self.bard_rollout_enabled)):
            # Only representation PINNs consume post-step velocity and actual
            # passive-joint mechanics. QP replay uses nominal/sample mechanics.
            unused = {"post_v", "joint_armature", "joint_friction",
                      "joint_stiffness", "joint_damping", "interval_executed_torque"}
            self.transition.hard_pact = {
                name: value for name, value in self.transition.hard_pact.items()
                if name not in unused
            }

        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # PINN stuff
        self.transition.wb_contact_forces = gt_forces
        self.transition.wb_mass_mat = mass_mats
        self.transition.wb_bias_vec = bias_vecs
        self.transition.torso_acc = torso_acc
        
        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)


    def spectral_normalization(
        self,
        model: nn.Module,
        sigma_max: float = 1.0,
        n_power_iters: int = 1,
    ):
        """
        Spectral-norm clip all Linear layers except selected output layers.

        Args:
            model: network to normalize in-place
            sigma_max: maximum allowed spectral norm
            n_power_iters: number of power iterations for sigma estimate
        """

        whitelist = (nn.Linear,)

        # lazily create persistent power-iteration vectors
        if not hasattr(self, "_spec_u"):
            self._spec_u = {}

        for module_name, module in model.named_modules():
            if not isinstance(module, whitelist):
                continue

            # skip known output layers
            if module_name.endswith("out") or module_name.endswith("mean") or module_name.endswith("var") or "critic" in module_name:
                continue

            for param_name, param in module.named_parameters(recurse=False):
                if param_name != "weight" or param.ndim != 2:
                    continue

                full_name = f"{module_name}.{param_name}" if module_name else param_name
                W = param.data  # [out_dim, in_dim]

                # initialize persistent u vector once per parameter
                if full_name not in self._spec_u or self._spec_u[full_name].shape[0] != W.shape[0]:
                    u = torch.randn(W.shape[0], device=W.device, dtype=W.dtype)
                    u = u / (u.norm() + 1e-12)
                    self._spec_u[full_name] = u

                u = self._spec_u[full_name]

                with torch.no_grad():
                    # power iteration
                    for _ in range(n_power_iters):
                        v = W.t().mv(u)
                        v = v / (v.norm() + 1e-12)

                        u = W.mv(v)
                        u = u / (u.norm() + 1e-12)

                    # sigma ~= u^T W v
                    sigma = torch.dot(u, W.mv(v))

                    # save updated u for next call
                    self._spec_u[full_name] = u

                    # clip only if above threshold
                    if sigma > sigma_max:
                        param.data.mul_(sigma_max / (sigma + 1e-12))
    
    def compute_returns(self, last_critic_obs):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)  

    @staticmethod
    def _flat_fields(fields):
        return {
            name: value.flatten(0, 1) for name, value in fields.items()
        }

    def _materialize_mechanics_cache(
        self, *, kind, q, v, parameters, post_v=None,
        mass_com_wrench_world=None, need_qp=False,
    ):
        """Evaluate detached backend mechanics once in bounded chunks."""
        family_indices = getattr(self, 'actual_joint_parameter_family_indices', None)
        if kind == 'actual' and family_indices is not None:
            # Representation conversion only: the optional realized-physics
            # losses consume per-joint SI values, while transition logs retain
            # three compact family values. Never change deployment/QP inputs.
            parameters = dict(parameters)
            for name in ('joint_armature', 'joint_friction', 'joint_damping'):
                parameters[name] = parameters[name].index_select(-1, family_indices)
            parameters['joint_stiffness_reference'] = q.new_full(
                (len(q), 1), self.actual_joint_stiffness_reference)
        names = ["mass_matrix", "bias", "foot_jacobians", "base_jacobian"]
        if need_qp:
            names.append("foot_acceleration_bias")
        values = {name: [] for name in names}
        pre_velocity, post_velocity = [], []
        capacity = self.physics_dynamics.batch_capacity
        for start in range(0, q.shape[0], capacity):
            stop = min(start + capacity, q.shape[0])
            sl = slice(start, stop)
            context = self.physics_dynamics.build_context(
                q[sl], v[sl],
                parameters={name: value[sl] for name, value in parameters.items()},
                post_v_world=None if post_v is None else post_v[sl],
                mass_com_wrench_world=(
                    None if mass_com_wrench_world is None
                    else mass_com_wrench_world[sl]
                ),
                need_jacobians=True,
                need_qp=need_qp,
                need_forward_dynamics=not need_qp,
            )
            for name in names:
                values[name].append(getattr(context, name).detach())
            if not need_qp:
                pre_velocity.append(context.pre_v_canonical.detach())
                post_velocity.append(context.post_v_canonical.detach())
        merged = {
            name: torch.cat(chunks, dim=0) for name, chunks in values.items()
        }
        return _DetachedMechanicsCache(
            kind=kind,
            **merged,
            pre_v_canonical=(
                None if need_qp else torch.cat(pre_velocity, dim=0)
            ),
            post_v_canonical=(
                None if need_qp else torch.cat(post_velocity, dim=0)
            ),
            mass_com_wrench_world=(
                None if mass_com_wrench_world is None
                else mass_com_wrench_world.detach()
            ),
        )

    def _prepare_rollout_mechanics_cache(
        self, default_pose, *, need_actual=True, need_qp=True
    ):
        """Create actual and deployment caches for exactly one PPO update."""
        self._rollout_actual_mechanics = None
        self._rollout_deployment_qp_mechanics = None
        fields = self.storage.hard_pact_fields
        if fields is None or self.physics_dynamics is None:
            return
        flat = self._flat_fields(fields)
        self.physics_dynamics.default_joint_position = torch.as_tensor(
            default_pose, device=flat["pre_q"].device,
            dtype=flat["pre_q"].dtype,
        ).detach()
        if need_actual and (self.bard_inverse_enabled or self.bard_rollout_enabled):
            actual = {
                "added_base_mass": flat["realized_added_mass"].detach(),
                "base_com_shift": flat["realized_com_shift_body"].detach(),
                "joint_armature": flat["joint_armature"].detach(),
                "joint_friction": flat["joint_friction"].detach(),
                "joint_stiffness": flat["joint_stiffness"].detach(),
                "joint_damping": flat["joint_damping"].detach(),
            }
            self._rollout_actual_mechanics = self._materialize_mechanics_cache(
                kind="actual",
                q=flat["pre_q"], v=flat["pre_v"], parameters=actual,
                post_v=flat["post_v"],
            )
        qp_ready = self.qp_enabled_at_iteration()
        if need_qp and qp_ready:
            sample_q = flat.get("sampled_qp_q", flat["pre_q"])
            sample_v = flat.get("sampled_qp_v", flat["pre_v"])
            # The deployed projection has no access to realized randomization.
            # Empty parameters mean nominal URDF inertia and zero passive
            # deltas in both BARD and Pinocchio adapters.
            self._rollout_deployment_qp_mechanics = self._deployment_replay_mechanics(sample_q, sample_v, flat)

    def _deployment_replay_mechanics(self, q, v, fields):
        from .hard_pact_qp_mechanics_cache import read_mechanics
        cached = (read_mechanics(fields, q) if getattr(getattr(self,'qp_config',None),
                  'cache_rollout_qp_mechanics',True) else None)
        if cached is None:
            return self._materialize_mechanics_cache(kind='deployment', q=q, v=v,
                parameters={}, need_qp=True)
        values, valid = cached
        missing = (~valid).nonzero(as_tuple=True)[0]
        if missing.numel():
            fresh = self._materialize_mechanics_cache(kind='deployment', q=q[missing], v=v[missing],
                parameters={}, need_qp=True)
            # Do not overwrite the rollout storage or its other minibatch views.
            values = {k: value.index_copy(0,missing,getattr(fresh,k)) for k,value in values.items()}
        return _DetachedMechanicsCache(kind='deployment', **values)

    def _clear_rollout_mechanics_cache(self):
        self._rollout_actual_mechanics = None
        self._rollout_deployment_qp_mechanics = None

    def _qp_rows_for_epoch(self, epoch, iteration):
        """Select QP-only rows without changing the full PPO/BARD batch."""
        batch = self.storage.current_hard_pact_batch
        if (
            not self.qp_enabled_at_iteration(iteration)
            or batch is None
        ):
            return None
        count = next(iter(batch.values())).shape[0]
        if self.ppo_qp_sampling == "all":
            return torch.arange(count, device=self.device)
        anchors = batch["sampled_qp_substep_index"].reshape(-1)
        mask = disjoint_qp_epoch_mask(
            self.storage.current_batch_indices,
            anchors,
            epoch=epoch,
            num_epochs=self.num_learning_epochs,
            passes_per_iteration=self.ppo_qp_passes_per_iteration,
            shard_percentage=self.ppo_qp_shard_percentage,
            stratify_by_anchor=self.ppo_qp_stratify_by_anchor,
            seed=self.ppo_qp_sampling_seed,
            iteration=iteration,
        )
        rows = mask.nonzero(as_tuple=False).flatten()
        if rows.numel() == 0:
            raise RuntimeError(
                "PPO QP shard is empty; increase minibatch size or disable "
                "anchor stratification"
            )
        return rows

    def _pcgrad_diagnostics_due(self, iteration):
        return (
            self.pcgrad_diagnostics_enabled
            and iteration >= self.pcgrad_diagnostics_start_iteration
            and (
                (iteration - self.pcgrad_diagnostics_start_iteration)
                % self.pcgrad_diagnostics_interval == 0
            )
        )

    def _update_pinn_weight_for_iteration(self, iteration):
        """Apply the one shared PINN warm-up schedule for every ablation.

        Feature selection determines which terms are inside the physics
        objective, never when that objective starts. Keeping this schedule in
        one variant-independent helper prevents ``soft`` and ``full`` from
        drifting when their expensive paths differ.
        """
        if (
            iteration > self.pinn_init
            and self.num_pinn_updates < self.pinn_warmup_steps + 1
        ):
            if self.pinn_weight_final < 0:
                self.pinn_weight = 1.0
            else:
                self.pinn_weight = (
                    float(self.num_pinn_updates)
                    / float(self.pinn_warmup_steps)
                ) * self.pinn_weight_final
            if self.console_debug:
                print(self.pinn_weight)
        return self.pinn_weight

    def update(self, action_func, fb_func, dt, itr, default_pose, qvel_scale):
        self.last_action_channel_usage = {}
        action_usage = None
        if (self.action_channel_usage_enabled
                and itr % self.action_channel_usage_interval == 0 and self.storage.step > 0):
            from .hard_pact_action_channel_diagnostics import ActionChannelUsage
            action_usage = ActionChannelUsage(self.actor_critic, self.storage,
                action_func, self.action_clip, self.action_channel_usage_sample_count)
        cfg=self.actor_regularizers
        self._actor_regularizer_diagnostics_due = (
            (cfg.lambda_fk > 0 or cfg.lambda_load > 0)
            and self.qp_config.tensorboard_diagnostics_enabled
            and self.qp_config.tensorboard_diagnostics_interval > 0
            and itr % self.qp_config.tensorboard_diagnostics_interval == 0)
        self._rss_support_target_cache = {}  # One immutable rollout; cleared before each update.
        self._actor_regularizer_sums = {}
        self.last_actor_regularizer_metrics = {}
        self._actor_loss_sums = {}
        self._recovery_diagnostics_due = (self.qp_config.tensorboard_diagnostics_enabled
            and self.qp_config.tensorboard_diagnostics_interval > 0
            and itr % self.qp_config.tensorboard_diagnostics_interval == 0)
        if self.qp_config.recovery_loss_budget_enabled:
            self.recovery_loss_budget.begin(itr)
        self._qp_training_iteration = int(itr)
        self.actor_physics_warmup_factor = self._actor_physics_weight_at_iteration(itr)
        valid_boot_statistics = ValidBootStatistics()
        metric_zero = torch.zeros((), device=self.device)
        mean_value_loss = metric_zero.clone()
        mean_surrogate_loss = metric_zero.clone()
        mean_autoenc_loss = metric_zero.clone()
        mean_vel_loss = metric_zero.clone()
        mean_recon_loss = metric_zero.clone()
        mean_kld_loss = metric_zero.clone()
        mean_decoder_loss = metric_zero.clone()
        mean_pinn_loss = metric_zero.clone()
        self._latent_diagnostics_due = (
            self.ppo_latent_diagnostics_enabled
            and int(itr) % self.ppo_latent_diagnostics_interval == 0
        )
        latent_diagnostics = (
            LatentDiagnosticsAccumulator(self.latent_active_unit_variance_threshold)
            if self._latent_diagnostics_due else None
        )
        latent_ablation_ran = False
        swing_config = self.actor_critic.physics_estimator.grf_swing
        self._grf_swing_metrics = (
            GRFSwingMetricsAccumulator(swing_config) if swing_config.active else None
        )
        self._grf_diagnostics = (
            GRFDecoderMetricsAccumulator(
                self.actor_critic.physics_estimator.grf_scale_n
            ) if self.force_decoder_diagnostics_enabled else None
        )
        self._contact_diagnostics = ContactEstimatorMetricsAccumulator(
            self.actor_critic.explicit_estimator.contact_epsilon
        )
        self._bard_timing_records = {
            "inverse": [], "rollout": [], "dynamics": [],
            "auxiliary": [], "pcgrad": [],
        }

        self._update_pinn_weight_for_iteration(itr)
        # Absolute iteration gives resume-exact beta, constant across all
        # minibatches/passes. This does not alter PPO's policy desired_kl.
        self.current_vae_beta = self._vae_beta_for_iteration(itr)

        qp_iteration_ready = self.qp_enabled_at_iteration()
        if self.hard_pact_qp is not None and hasattr(self.hard_pact_qp, "begin_iteration_diagnostics"):
            self.hard_pact_qp.begin_iteration_diagnostics("ppo")
        if not qp_iteration_ready:
            # Do not report stale solves or retain diagnostic gradient inputs
            # during warmup. Other losses and their optimizers still run.
            self.last_qp_metrics = {}
            self._qp_full_audit_inputs = None
        pinn_iteration_ready = self.pinn_weight > 0.0 and (
            self.bard_inverse_enabled
            or self.bard_rollout_enabled
            or self.hard_pact_features.soft_constraint_penalty
        )
        if (
            (pinn_iteration_ready or qp_iteration_ready)
            and self.cache_rollout_mechanics
        ):
            dynamics_timing = self._start_bard_timing(
                "dynamics", self.storage.observations
            )
            self._prepare_rollout_mechanics_cache(
                default_pose,
                need_actual=pinn_iteration_ready,
                # Legacy "all" reuses every transition across epochs. The
                # disjoint mode instead constructs mechanics only after its
                # rows are sliced, so unsampled rows never enter QP work.
                need_qp=(
                    qp_iteration_ready and self.ppo_qp_sampling == "all"
                ),
            )
            self._stop_bard_timing("dynamics", dynamics_timing)

        self._pcgrad_audit_ran = self._pcgrad_diagnostics_due(itr)

        qp_sampled_count = torch.zeros((), device=self.device)
        qp_full_count = torch.zeros((), device=self.device)
        qp_target_count = torch.zeros((), device=self.device)
        qp_valid_count = torch.zeros((), device=self.device)
        qp_anchor_zero_count = torch.zeros((), device=self.device)
        qp_anchor_one_count = torch.zeros((), device=self.device)
        qp_anchor_two_count = torch.zeros((), device=self.device)
        qp_anchor_three_count = torch.zeros((), device=self.device)
        qp_gradient_square_sum = torch.zeros((), device=self.device)
        self._qp_sampling_gradient_inputs = None

        self.storage.direct_qp_mechanics_gather = bool(self.hard_pact_qp is not None and
            getattr(self.hard_pact_qp.cfg,"direct_qp_mechanics_gather",True))
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch_number, (terminated_batch, obs_batch, critic_obs_batch, obs_hist_batch, explicit_labels_batch, \
            grf_target, obs_target, actions_batch, target_values_batch, \
            advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, \
            old_sigma_batch, _prev_obs_batch, _prev_obs_hist_batch, _gt_forces_batch, _mass_mat_batch, \
            _bias_vec_batch, _torso_accs_batch, _pprev_obs_batch, _pprev_obs_hist_batch) in enumerate(generator):
            ppo_epoch = batch_number // self.num_mini_batches
            
            self.actor_critic.train()
            self.act_optimizer.zero_grad()

            # Owned PCGrad computes PPO VJPs only for actor/critic parameters.
            # Keep the live features/action graph for the shared QP, so its
            # encoder VJP follows the latent without another policy evaluation
            # or a different noise draw; decoder torque snapshots are detached.
            ppo_loss, surrogate_loss, value_loss, current_actions, policy_features = self._compute_rl_loss(obs_batch, obs_hist_batch, actions_batch,
                                                                                          critic_obs_batch, old_sigma_batch, old_mu_batch,
                                                                                          old_actions_log_prob_batch,
                                                                                          advantages_batch, target_values_batch, returns_batch,
                                                                                          latent_noise=self.storage.current_latent_noise_batch,
                                                                                          latent_boot_mask=self.storage.current_latent_boot_mask_batch)
            if latent_diagnostics is not None:
                latent_diagnostics.add_ppo(self._ppo_log_ratio, self.clip_param)

            # Rebuild the same stochastic action path under the current
            # policy, then select the source chosen by the rollout's exact
            # delay. This live nominal drives QP actuation; GRF conditioning
            # instead uses the stored initial-state interval snapshot.
            replay = None if self.compact_coupled_ppo else self._replay_action_path(
                current_actions, obs_batch,
                self.storage.current_hard_pact_batch,
                action_func, fb_func, default_pose, qvel_scale,
            )

            
            # BARD retains its independent schedule. Projection starts after
            # the configurable QP warmup and receives only this epoch's shard.
            qp_rows = self._qp_rows_for_epoch(ppo_epoch, itr)
            self._qp_sampling_gradient_inputs = None
            if self.ppo_qp_sampling_logging_enabled and qp_rows is not None:
                qp_batch = self.storage.current_hard_pact_batch
                anchors = qp_batch["sampled_qp_substep_index"][qp_rows].reshape(-1)
                valid_qp = ~(
                    qp_batch["push_event_mask"][qp_rows].bool()
                    | qp_batch["reset_mask"][qp_rows].bool()
                    | qp_batch["timeout_mask"][qp_rows].bool()
                    | qp_batch["teleport_mask"][qp_rows].bool()
                )
                qp_sampled_count.add_(float(qp_rows.numel()))
                qp_valid_count.add_(valid_qp.float().sum())
                qp_anchor_zero_count.add_((anchors == 0).float().sum())
                qp_anchor_one_count.add_((anchors == 1).float().sum())
                qp_anchor_two_count.add_((anchors == 2).float().sum())
                qp_anchor_three_count.add_((anchors == 3).float().sum())
                if ppo_epoch == 0:
                    full = float(obs_batch.shape[0])
                    qp_full_count.add_(full)
                    expected = (
                        self.num_learning_epochs
                        if self.ppo_qp_sampling == "all"
                        else self.ppo_qp_passes_per_iteration
                    )
                    qp_target_count.add_(full * expected)
            pinn_loss = None
            self._actor_qp_velocity_loss = None
            self._actor_recovery_loss = None
            self._actor_load_loss = None
            if qp_rows is not None:
                # One QP graph shared by the three owned VJPs, using the exact
                # stored-noise policy features from the existing PPO forward.
                pinn_loss = self._compute_bard_loss(
                        replay["nominal_torque"], obs_batch, obs_hist_batch,
                        grf_target, default_pose,
                        replay["desired_position"], replay["feedforward_torque"],
                        fb_func, policy_features=policy_features,
                        qp_rows=qp_rows, compute_pinn=False,
                    )
            optimize_physics = (
                (
                    qp_rows is not None
                    and self.hard_pact_features.projection_loss
                )
            )
            ppo_losses = (
                [ppo_loss, pinn_loss + (self._actor_qp_velocity_loss
                                       if self._actor_qp_velocity_loss is not None else 0)]
                if optimize_physics and pinn_loss is not None
                else [ppo_loss]
            )
            # Optional actor-only terms share the existing secondary PCGrad
            # objective; no new optimizer, backward owner, or QP solve.
            actor_regularization = self._actor_load_loss
            if self.hard_pact_features.variant_id.startswith('rss_') and self.actor_regularizers.lambda_load > 0:
                actor_regularization = self._compute_rss_support_loss(
                    replay, self.storage.current_hard_pact_batch, policy_features,
                    cache_key=batch_number % self.num_mini_batches)
            if self.actor_regularizers.lambda_fk > 0:
                fk = self._compute_actor_fk_loss(replay, self.storage.current_hard_pact_batch)
                actor_regularization = fk if actor_regularization is None else actor_regularization+fk
            if actor_regularization is not None:
                if len(ppo_losses) == 1:
                    ppo_losses.append(actor_regularization)
                else:
                    ppo_losses[1] = ppo_losses[1]+actor_regularization
            if self.qp_config.recovery_loss_budget_enabled and len(ppo_losses) > 1:
                recovery = (self._actor_recovery_loss if optimize_physics
                            and self._actor_recovery_loss is not None else ppo_losses[1]*0.)
                ppo_losses[1], budget_metrics = self.recovery_loss_budget.apply(
                    ppo_losses[1], recovery, obs_batch.shape[0])
                if self._recovery_diagnostics_due:
                    for name, value in budget_metrics.items():
                        self._record_actor_loss('recovery_budget/'+name, value, obs_batch.shape[0])
            # Cheap detached scalar accounting, independent of diagnostic cadence.
            # Totals reflect the actual weighted objective before PCGrad, not
            # gradient norms; each component retains its own valid denominator.
            actor_total = ppo_losses[1] if len(ppo_losses) > 1 else ppo_loss.detach()*0
            self._record_actor_loss('total_weighted', actor_total, obs_batch.shape[0])
            self._record_actor_loss('total_warmed', actor_total*self.actor_physics_warmup_factor,
                                    obs_batch.shape[0])
            # Full diagnostics measure the real PCGrad backward containing
            # qpth's implicit KKT derivative. qpth does not expose a timer for
            # its backward alone, so this metric is named accordingly. No
            # synchronization or memory reset occurs at other levels.
            qp_audit_inputs = self._qp_full_audit_inputs
            qp_backward_start = None
            qp_backward_memory_start = None
            if qp_audit_inputs is not None:
                audit_device = next(iter(qp_audit_inputs.values())).device
                if audit_device.type == "cuda":
                    torch.cuda.synchronize(audit_device)
                    torch.cuda.reset_peak_memory_stats(audit_device)
                    qp_backward_memory_start = torch.cuda.memory_allocated(
                        audit_device
                    )
                qp_backward_start = time.perf_counter()

            # Actor PCGrad uses reward as primary and QP projection as physics;
            # PINNs are evaluated only in the encoder and decoder phases.
            pcgrad_timing = self._start_bard_timing("pcgrad", obs_batch)
            self._physics_pcgrad_backward(self.act_optimizer, self._warmup_actor_losses(ppo_losses))
            self._stop_bard_timing("pcgrad", pcgrad_timing)
            if (
                self.ppo_qp_sampling_logging_enabled
                and self._qp_sampling_gradient_inputs is not None
            ):
                for value in self._qp_sampling_gradient_inputs:
                    if value.grad is not None:
                        qp_gradient_square_sum.add_(
                            value.grad.detach().float().square().sum()
                        )
            if self.hard_pact_qp is not None:
                self.last_qp_metrics.update(
                    self.hard_pact_qp._last_gradient_metrics
                )
            if qp_audit_inputs is not None:
                audit_device = next(iter(qp_audit_inputs.values())).device
                if audit_device.type == "cuda":
                    torch.cuda.synchronize(audit_device)
                self.last_qp_metrics["qp/full/pcgrad_backward_time_ms"] = (
                    torch.tensor(
                        (time.perf_counter() - qp_backward_start) * 1000.0,
                        device=audit_device, dtype=torch.float32,
                    )
                )
                if audit_device.type == "cuda":
                    peak = (
                        torch.cuda.max_memory_allocated(audit_device)
                        - qp_backward_memory_start
                    ) / (1024.0 ** 2)
                    self.last_qp_metrics[
                        "qp/full/pcgrad_backward_peak_cuda_mib"
                    ] = torch.tensor(
                        peak, device=audit_device, dtype=torch.float32
                    )
                for name, value in qp_audit_inputs.items():
                    gradient = value.grad
                    if gradient is None:
                        norm = value.new_zeros((), dtype=torch.float32)
                        finite_fraction = value.new_ones((), dtype=torch.float32)
                    else:
                        finite = torch.isfinite(gradient)
                        norm = torch.linalg.vector_norm(
                            torch.where(finite, gradient, torch.zeros_like(gradient))
                        ).detach().float()
                        finite_fraction = finite.float().mean().detach()
                    self.last_qp_metrics[f"qp/full/gradient_norm/{name}"] = norm
                    self.last_qp_metrics[
                        f"qp/full/gradient_finite_fraction/{name}"
                    ] = finite_fraction
                self._qp_full_audit_inputs = None
            if len(ppo_losses) == 2 and self._pcgrad_audit_ran:
                reward_gradient, physics_gradient = (
                    self.act_optimizer.last_objective_grads
                )
                finite = torch.isfinite(physics_gradient)
                reward_finite = torch.isfinite(reward_gradient)
                safe_reward = torch.where(
                    reward_finite, reward_gradient, torch.zeros_like(reward_gradient)
                )
                safe_physics = torch.where(
                    finite, physics_gradient, torch.zeros_like(physics_gradient)
                )
                cosine = torch.dot(safe_reward, safe_physics) / (
                    safe_reward.norm() * safe_physics.norm()
                ).clamp_min(1.0e-12)
                self.last_physics_gradient_metrics = {
                    "physics_gradient/finite_fraction": finite.float().mean().detach(),
                    "physics_gradient/nonfinite_count": (~finite).sum().detach(),
                    "physics_gradient/finite_norm": safe_physics.norm().detach(),
                    "grad/objective/ppo_norm": safe_reward.norm().detach(),
                    "grad/objective/physics_norm": safe_physics.norm().detach(),
                    "grad/objective/physics_zero_fraction": (
                        safe_physics == 0
                    ).float().mean().detach(),
                    "grad/pcgrad/cosine": cosine.detach(),
                    "grad/pcgrad/conflict_fraction": (
                        cosine < 0
                    ).float().detach(),
                }
            else:
                nan = torch.full((), float("nan"), device=obs_batch.device)
                self.last_physics_gradient_metrics = {
                    "grad/pcgrad/audit_ran": torch.zeros(
                        (), device=obs_batch.device
                    ),
                    "grad/pcgrad/cosine": nan,
                    "grad/pcgrad/conflict_fraction": nan,
                }

            # Module/group norms are computed from the merged gradients that
            # will actually be stepped. They are reductions on-device; only
            # the scalar norms reach TensorBoard.
            for group in (
                self.act_optimizer.optimizer.param_groups
                if self._pcgrad_audit_ran else ()
            ):
                gradients = [
                    parameter.grad.reshape(-1) for parameter in group["params"]
                    if parameter.grad is not None
                ]
                if gradients:
                    flat = torch.cat(gradients)
                    finite = torch.isfinite(flat)
                    name = group.get("name", "unnamed").replace("/", "_")
                    self.last_physics_gradient_metrics[
                        f"grad/module/{name}_norm"
                    ] = torch.where(finite, flat, torch.zeros_like(flat)).norm().detach()
                    self.last_physics_gradient_metrics[
                        f"grad/module/{name}_nonfinite_fraction"
                    ] = (~finite).float().mean().detach()
            if self._pcgrad_audit_ran:
                self.last_physics_gradient_metrics[
                    "grad/pcgrad/audit_ran"
                ] = torch.ones((), device=obs_batch.device)
            
            nn.utils.clip_grad_norm_(self.ppo_parameters, self.max_grad_norm)

            # Perform some logging
            mean_value_loss += value_loss.detach()
            mean_surrogate_loss += surrogate_loss.detach()


            if self.compact_no_qp:
                replay = None
                actor_regularization = None
                fk = None
                actor_total = None
                del ppo_loss, surrogate_loss, value_loss, current_actions, policy_features
                ppo_losses.clear()
                self.actor_critic.distribution = None
                self.actor_critic.mean_pos = None
                self.actor_critic.mean_tau = None

            # Auxiliary adaptation follows Pos's two-stage routine: train the
            # encoder through frozen decoders, then train the three decoders
            # using detached copies of that same stochastic encoder output.
            auxiliary_indices = terminated_batch.reshape(-1).bool().nonzero(as_tuple=False).flatten()
            encoder_gradients = [None]*len(self.auxiliary_encoder_parameters)
            decoder_gradients = [None]*len(self.auxiliary_decoder_parameters)
            for enc_epoch in range(self.num_enc_epochs):
                if auxiliary_indices.numel() == 0:
                    # A zero gradient still lets Adam momentum/weight decay
                    # move shared parameters. Skip the entire supervised
                    # phase, including optional forwards and boot statistics.
                    self.last_auxiliary_metrics = {
                        name: obs_batch.new_zeros(()) for name in (
                            "privileged", "kl", "explicit", "explicit_height",
                            "explicit_base_linear_velocity", "explicit_contact_probabilities", "explicit_foot_clearance", "grf",
                            "wrench_active", "wrench_neutral",
                        )
                    }
                    continue
                self.actor_critic.train()
                self.decoder.train()

                auxiliary_timing = self._start_bard_timing(
                    "auxiliary", obs_batch
                )
                diagnostic_indices = None
                pre_aux = None
                if latent_diagnostics is not None:
                    diagnostic_indices = auxiliary_indices[deterministic_subsample(
                        auxiliary_indices, self.ppo_latent_diagnostics_sample_count
                    )]
                    with torch.no_grad():
                        pre_aux = policy_distribution_without_side_effects(
                            self.actor_critic, obs_batch[diagnostic_indices],
                            obs_hist_batch[diagnostic_indices],
                            self.storage.current_latent_noise_batch[diagnostic_indices],
                            self.storage.current_latent_boot_mask_batch[diagnostic_indices],
                        )
                        pre_kl = diagonal_gaussian_kl(
                            old_mu_batch[diagnostic_indices], old_sigma_batch[diagnostic_indices],
                            pre_aux[0], pre_aux[1],
                        )
                        latent_diagnostics.add("ppo/policy_kl_pre_aux", pre_kl[:, None])
                        if not latent_ablation_ran:
                            latent_diagnostics.add_latent(pre_aux[2], pre_aux[3])
                            self.last_latent_diagnostics = latent_ablation_metrics(
                                self.actor_critic, self.decoder,
                                obs_batch[diagnostic_indices], obs_hist_batch[diagnostic_indices],
                                obs_target[diagnostic_indices],
                                self.storage.current_hard_pact_batch["previous_executed_torque"][diagnostic_indices],
                                self.storage.current_hard_pact_batch["nominal_torque"][diagnostic_indices],
                            )
                            latent_ablation_ran = True
                self.encoder_pcgrad.zero_grad()
                self.decoder_pcgrad.zero_grad()
                with self._frozen_auxiliary_decoders():
                    aux = self._compute_auxiliary_loss(
                        obs_hist_batch, obs_target, explicit_labels_batch, grf_target,
                        terminated_batch, self.storage.current_hard_pact_batch["previous_executed_torque"].detach(),
                        self.storage.current_hard_pact_batch,
                        return_decoder_inputs=True,
                    )
                    features = aux.pop("pinn_features")
                    encoder_pinn = self._auxiliary_pinn_loss(
                        features, auxiliary_indices, replay["nominal_torque"],
                        obs_batch, obs_hist_batch, grf_target, default_pose,
                        phase="encoder",
                    ) if pinn_iteration_ready else None
                    encoder_physics = self._auxiliary_physics_objective(encoder_pinn,pinn_loss,optimize_physics)
                    # Decoders must be trainable for their already-built QP
                    # graph; the supervised/PINN graph was built frozen.
                self._auxiliary_pcgrad_step(self.encoder_pcgrad,
                        self.auxiliary_encoder_parameters, aux["loss"], encoder_physics)
                self._accumulate_auxiliary_gradients(encoder_gradients,self.auxiliary_encoder_parameters)
                del features, encoder_pinn
                # Train decoders on the same detached sample. Encoder merged
                # gradients are stored separately until every VJP is complete.
                self.encoder_pcgrad.zero_grad()
                self.decoder_pcgrad.zero_grad()
                decoder_inputs = aux.pop("decoder_inputs")
                if self.compact_no_qp:
                    aux = {name: value.detach() for name, value in aux.items()}
                decoder_aux = self._compute_auxiliary_decoder_loss(
                    **decoder_inputs
                )
                decoder_pinn = self._auxiliary_pinn_loss(
                    (decoder_inputs["sample"], decoder_inputs["explicit"]),
                    auxiliary_indices, replay["nominal_torque"], obs_batch,
                    obs_hist_batch, grf_target, default_pose,
                    phase="decoder",
                ) if pinn_iteration_ready else None
                decoder_physics = self._auxiliary_physics_objective(decoder_pinn,pinn_loss,optimize_physics)
                self._auxiliary_pcgrad_step(self.decoder_pcgrad,
                    self.auxiliary_decoder_parameters, decoder_aux["loss"], decoder_physics)
                self._accumulate_auxiliary_gradients(decoder_gradients,self.auxiliary_decoder_parameters)
                self._stop_bard_timing("auxiliary", auxiliary_timing)
                vae_loss, kl_div = aux["loss"], aux["kl"]
                recon_error, vel_pred_error = aux["privileged"], aux["explicit"]
                dec_loss = decoder_aux["privileged"]
                decode_targets, recons = obs_target, aux["reconstruction"]
                self.last_auxiliary_metrics = {
                    name: value.detach() for name, value in aux.items()
                    if name not in ("loss", "reconstruction")
                }
                if pinn_iteration_ready:
                    self.last_auxiliary_metrics.update(self._auxiliary_pinn_metrics)
                if pinn_iteration_ready:
                    mean_pinn_loss += (self._auxiliary_pinn_metrics["encoder_pinn_unweighted"]
                        + self._auxiliary_pinn_metrics["decoder_pinn_unweighted"])/(2*self.num_enc_epochs)

                valid_boot_statistics.add(
                    decode_targets[auxiliary_indices], recons,
                    terminated_batch[auxiliary_indices],
                )

                # Log losses
                mean_autoenc_loss += vae_loss.detach()
                mean_vel_loss += vel_pred_error.detach()
                mean_recon_loss += recon_error.detach()
                mean_kld_loss += kl_div.detach()
                mean_decoder_loss += dec_loss.detach()

            # All gradients (including QP VJPs) now refer to the same parameter
            # snapshot. Multiple auxiliary passes average their merged grads;
            # no optimizer mutates a parameter while the QP graph is in use.
            if auxiliary_indices.numel():
                for optimizer,parameters,gradients in (
                    (self.enc_optimizer,self.auxiliary_encoder_parameters,encoder_gradients),
                    (self.decoder_optimizer,self.auxiliary_decoder_parameters,decoder_gradients)):
                    self.encoder_pcgrad.zero_grad()
                    self.decoder_pcgrad.zero_grad()
                    for parameter,gradient in zip(parameters,gradients):
                        parameter.grad=gradient
                    nn.utils.clip_grad_norm_(parameters,self.max_grad_norm)
                    optimizer.step()
                if latent_diagnostics is not None:
                    with torch.no_grad():
                        post_aux = policy_distribution_without_side_effects(
                            self.actor_critic, obs_batch[diagnostic_indices],
                            obs_hist_batch[diagnostic_indices],
                            self.storage.current_latent_noise_batch[diagnostic_indices],
                            self.storage.current_latent_boot_mask_batch[diagnostic_indices])
                        post_kl = diagonal_gaussian_kl(old_mu_batch[diagnostic_indices],
                            old_sigma_batch[diagnostic_indices],post_aux[0],post_aux[1])
                        latent_diagnostics.add("ppo/policy_kl_post_aux",post_kl[:,None])
                        latent_diagnostics.add("ppo/policy_kl_aux_only",
                            diagonal_gaussian_kl(pre_aux[0],pre_aux[1],post_aux[0],post_aux[1])[:,None])
                        latent_diagnostics.add("ppo/policy_kl_aux_delta",(post_kl-pre_kl)[:,None])
            self.act_optimizer.step()
            # Release the shared solver lease before the next minibatch solve.
            # No autograd graph is used after these three parameter steps.
            del ppo_losses, pinn_loss
            if auxiliary_indices.numel():
                del aux, decoder_aux, encoder_physics, decoder_physics, decoder_pinn
            # Keeps the interaction of incoming data with layer wieghts below the threashold that 
            #     saturates the tanh activation function.
            self.spectral_normalization(self.actor_critic, sigma_max=6.0)

        if itr > self.pinn_init:
            self.num_pinn_updates += 1

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_pinn_loss /= num_updates

        mean_autoenc_loss /= (num_updates * self.num_enc_epochs)
        mean_decoder_loss /= (num_updates * self.num_enc_epochs)
        mean_kld_loss /= (num_updates * self.num_enc_epochs)
        mean_vel_loss /= (num_updates * self.num_enc_epochs)
        mean_recon_loss /= (num_updates * self.num_enc_epochs)

        if self._grf_diagnostics is not None:
            self.last_auxiliary_metrics.update(self._grf_diagnostics.finalize())
        self._grf_diagnostics = None
        if self._grf_swing_metrics is not None:
            self.last_auxiliary_metrics.update(self._grf_swing_metrics.finalize())
        self._grf_swing_metrics = None
        self.last_auxiliary_metrics.update(self._contact_diagnostics.finalize())
        self._contact_diagnostics = None
        if latent_diagnostics is not None:
            self.last_latent_diagnostics.update(latent_diagnostics.finalize())
        else:
            self.last_latent_diagnostics = {}

        if self.profile_bard_timing:
            self._finalize_bard_timing(num_updates)

        if self.ppo_qp_sampling_logging_enabled:
            sampled_denominator = qp_sampled_count.clamp_min(1.0)
            self.last_qp_metrics.update({
                "qp/minimal/sampling/mode_disjoint": metric_zero.new_tensor(
                    float(self.ppo_qp_sampling == "disjoint_epoch_partition")
                ),
                "qp/minimal/sampling/mode_all": metric_zero.new_tensor(
                    float(self.ppo_qp_sampling == "all")
                ),
                "qp/minimal/sampling/shard_percentage": metric_zero.new_tensor(
                    self.ppo_qp_shard_percentage
                ),
                "qp/minimal/sampling/passes_per_iteration": metric_zero.new_tensor(
                    float(self.ppo_qp_passes_per_iteration)
                ),
                "qp/minimal/sampling/sampled_count": qp_sampled_count,
                "qp/minimal/sampling/full_count": qp_full_count,
                "qp/minimal/sampling/coverage": (
                    qp_sampled_count / qp_target_count.clamp_min(1.0)
                ),
                "qp/minimal/sampling/anchor_0_fraction": (
                    qp_anchor_zero_count / sampled_denominator
                ),
                "qp/minimal/sampling/anchor_2_fraction": (
                    qp_anchor_two_count / sampled_denominator
                ),
                "qp/minimal/sampling/anchor_1_fraction": qp_anchor_one_count / sampled_denominator,
                "qp/minimal/sampling/anchor_3_fraction": qp_anchor_three_count / sampled_denominator,
                "qp/minimal/sampling/valid_fraction": (
                    qp_valid_count / sampled_denominator
                ),
                "qp/minimal/sampling/gradient_norm": (
                    qp_gradient_square_sum.sqrt()
                ),
            })

        valid_boot_statistics.update_boot(self)
        if self.console_debug:
            print("Use bootstrapped Encoder Dynamics: ", self.use_boot)

        self._clear_rollout_mechanics_cache()
        if action_usage is not None:
            self.last_action_channel_usage = action_usage.finish(self.actor_critic)
        self.storage.clear()
        # Periodic checkpoints must resume at the next uncollected iteration,
        # not restart a configured QP warmup from an old runner counter.
        self._last_completed_iteration = int(itr)
        if self.qp_config.recovery_loss_budget_enabled:
            self.recovery_loss_budget.finish()
        self.last_qp_metrics.update({
            "qp/minimal/warmup/qp_enabled": metric_zero.new_tensor(float(qp_iteration_ready)),
            "qp/minimal/warmup/remaining_iterations": metric_zero.new_tensor(
                max(0, self.qp_config.warmup_iterations - int(itr))
            ),
        })
        self._finish_actor_loss_logging(metric_zero)
        results = torch.stack((
            mean_value_loss, mean_surrogate_loss, mean_autoenc_loss,
            mean_decoder_loss, mean_vel_loss, mean_recon_loss,
            mean_kld_loss, mean_pinn_loss,
        )).detach().cpu().tolist()
        return tuple(results)

    def _compute_rl_loss(self, obs_batch, obs_hist_batch,
                         actions_batch, critic_obs_batch,
                         old_sigma_batch, old_mu_batch,
                         old_actions_log_prob_batch,
                         advantages_batch, target_values_batch, returns_batch,
                         latent_noise=None, latent_boot_mask=None):
        if latent_noise is None or latent_boot_mask is None:
            raise RuntimeError("HardPACT PPO replay requires stored latent noise and boot mask")
        # Freeze only the draw: current mu/logvar retain their encoder graph.
        self.actor_critic.act(
            obs_batch, obs_hist_batch, latent_noise=latent_noise.detach(),
            latent_boot_mask=latent_boot_mask,
            feature_grad_enabled=not self.compact_no_qp,
        )

        # Pull out the current actions for use later
        current_actions = torch.cat([self.actor_critic.mean_pos, self.actor_critic.mean_tau], dim=-1)

        # PPO stuff
        #    - Position Control
        actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
        value_batch            = self.actor_critic.evaluate(critic_obs_batch)
        mu_batch               = self.actor_critic.action_mean
        sigma_batch            = self.actor_critic.action_std
        entropy_batch          = self.actor_critic.entropy

        # Now calculate the PPO/SPO losses
        # KL
        if self.desired_kl != None and self.schedule == 'adaptive':
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                kl_mean = torch.mean(kl)

                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                
                for param_group in self.act_optimizer.optimizer.param_groups:
                    # specifically modifies the learning rate of the actor-control specific parameters
                    if "name" in param_group.keys():
                        if "actor" in param_group["name"]:
                            param_group['lr'] = self.learning_rate

        # PPO Surrogate loss
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        if self._latent_diagnostics_due:
            self._ppo_log_ratio = (
                actions_log_prob_batch - old_actions_log_prob_batch.reshape(-1)
            ).detach()
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

        # PPO stuff
        # Value function loss
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns_batch - value_batch).pow(2).mean()

        if self.use_adaptive_entropy: 
            ppo_loss = surrogate_loss + self.value_loss_coef * value_loss - self.current_entropy_coef * entropy_batch.mean()
        else:
            ppo_loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()        

        policy_features = (
            self.actor_critic.cenet_z,
            self.actor_critic.cenet_torso_velo,
        )
        return (
            ppo_loss, surrogate_loss, value_loss, current_actions,
            policy_features,
        )

    @staticmethod
    def _masked_mse(prediction, target, mask):
        rows = mask.reshape(-1).bool()
        error = prediction[rows] - target[rows]
        # Select before arithmetic: NaN * 0 is not a valid masked loss.
        return error.square().sum() / max(error.numel(), 1)

    @staticmethod
    def _masked_explicit_loss(
        prediction, contact_logits, target, valid,
        contact_probability_loss_weight=1.0, explicit_height_loss_weight=1.0,
        explicit_velocity_loss_weight=1.0, explicit_clearance_loss_weight=1.0,
    ):
        return explicit_supervision_loss(
            prediction, contact_logits, target, valid,
            contact_probability_loss_weight, explicit_height_loss_weight,
            explicit_velocity_loss_weight, explicit_clearance_loss_weight,
        )[0]

    def _start_bard_timing(self, name, reference):
        """Start one asynchronous forward-only PINN-loss measurement."""
        if not self.profile_bard_timing:
            return None
        if reference.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            return start, end
        return time.perf_counter()

    def _stop_bard_timing(self, name, token):
        if token is None:
            return
        if isinstance(token, tuple):
            token[1].record()
        else:
            token = (time.perf_counter() - token) * 1000.0
        self._bard_timing_records[name].append(token)

    def _finalize_bard_timing(self, num_updates):
        """Publish summed and per-minibatch timings after one synchronization."""
        device = torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for name, records in self._bard_timing_records.items():
            total_ms = 0.0
            for token in records:
                if isinstance(token, tuple):
                    total_ms += token[0].elapsed_time(token[1])
                else:
                    total_ms += token
            value = torch.tensor(total_ms, device=self.device, dtype=torch.float32)
            self.last_physics_loss_metrics[
                f"physics/timing/{name}_forward_ms_per_update"
            ] = value
            self.last_physics_loss_metrics[
                f"physics/timing/{name}_forward_ms_per_minibatch"
            ] = value / max(int(num_updates), 1)
            self.last_physics_loss_metrics[
                f"physics/timing/{name}_chunk_count"
            ] = torch.tensor(
                len(records), device=self.device, dtype=torch.float32
            )
        dynamics_total = self.last_physics_loss_metrics.get(
            "physics/timing/dynamics_forward_ms_per_update",
            torch.zeros((), device=self.device),
        )
        transfer_total = 0.0
        if self.physics_dynamics is not None and hasattr(
            self.physics_dynamics, "timing_metrics"
        ):
            backend = self.physics_dynamics.timing_metrics(reset=True)
            dynamics_total = backend["dynamics_ms"]
            transfer_total = backend["transfer_ms"]
            self.last_physics_loss_metrics[
                "physics/timing/dynamics_call_count"
            ] = torch.tensor(
                backend["calls"], device=self.device, dtype=torch.float32
            )
        self.last_physics_loss_metrics[
            "physics/timing/dynamics_total_ms_per_update"
        ] = torch.as_tensor(
            dynamics_total, device=self.device, dtype=torch.float32
        )
        self.last_physics_loss_metrics[
            "physics/timing/pinocchio_transfer_ms_per_update"
        ] = torch.as_tensor(
            transfer_total, device=self.device, dtype=torch.float32
        )

    def load_actor_optimizer_state(self, saved):
        """Drop obsolete encoder/decoder Adam groups from old PPO checkpoints."""
        groups = [g for g in saved["param_groups"] if not g.get("name","").startswith("ppo_")]
        ids = {key for group in groups for key in group["params"]}
        self.act_optimizer.optimizer.load_state_dict({"param_groups":groups,
            "state":{key:value for key,value in saved["state"].items() if key in ids}})

    def load_auxiliary_optimizer_states(self, encoder_state, decoder_state):
        """Restore separate optimizers, or split the old shared AdamW state.

        Old checkpoints stored the same optimizer under both keys. Parameter
        order within each named group is unchanged, so moments can be selected
        by ownership rather than discarded. Policy weights are unaffected.
        """
        for optimizer, saved in ((self.enc_optimizer, encoder_state),
                                 (self.decoder_optimizer, decoder_state)):
            current = optimizer.state_dict()["param_groups"]
            if [(g["name"],len(g["params"])) for g in saved["param_groups"]] == [
                    (g["name"],len(g["params"])) for g in current]:
                optimizer.load_state_dict(saved)
                continue
            old_groups = self._old_auxiliary_groups
            if [(g["name"],len(g["params"])) for g in saved["param_groups"]] != [
                    (g["name"],len(g["params"])) for g in old_groups]:
                raise ValueError("Unrecognized HardPACT auxiliary optimizer layout")
            owned = {id(p) for g in optimizer.param_groups for p in g["params"]}
            selected_groups = []
            for old, group in zip(old_groups, saved["param_groups"]):
                ids = [key for p,key in zip(old["params"],group["params"]) if id(p) in owned]
                if ids:
                    selected_groups.append({**group,"params":ids})
            ids = {key for group in selected_groups for key in group["params"]}
            optimizer.load_state_dict({"param_groups":selected_groups,
                "state":{key:value for key,value in saved["state"].items() if key in ids}})

    def _auxiliary_pcgrad_step(self, optimizer, parameters, supervised, pinn):
        """Same primary/physics projection rule and norm balancing as PPO.

        Each phase owns only its encoder or decoder parameters. Only compute
        merged gradients here; the caller delays all steps until QP VJPs end.
        """
        losses = [supervised] if pinn is None else [supervised,pinn]
        self._physics_pcgrad_backward(optimizer, losses)

    def _physics_pcgrad_backward(self, optimizer, losses):
        """One-way projection of already-weighted physics for all three owners.

        Reference-only steps bypass physics. Missing selectors preserve legacy
        callers; new task configs select conflict-only independent of weight sign.
        Loss magnitudes, warmup schedules and optimizer ownership stay unchanged.
        """
        optimizer.retain_graph = not self.compact_no_qp
        audit = getattr(self,"_pcgrad_audit_ran",False)
        mode = getattr(self, "pinn_projection_mode", "legacy")
        if mode not in ("legacy", "conflict_only"):
            raise ValueError("pinn_projection_mode must be legacy or conflict_only")
        if len(losses) == 1 and (self.compact_no_qp or not audit):
            optimizer.zero_grad()
            parameters = [p for group in optimizer.optimizer.param_groups
                          for p in group["params"] if p.requires_grad]
            # QP owners can share this graph with subsequent encoder and
            # decoder VJPs. Preserve their original graph lifetime.
            gradients = torch.autograd.grad(
                losses[0], parameters, allow_unused=True,
                retain_graph=not self.compact_no_qp,
            )
            optimizer.last_objective_grads = None
            optimizer.last_merged_grad = None
            optimizer.last_has_grads = None
            for parameter, gradient in zip(parameters, gradients):
                parameter.grad = gradient
        elif len(losses) == 1:
            optimizer.pc_backward(losses,record_diagnostics=audit)
        elif mode == "conflict_only":
            optimizer.pc_backward_pinn_conflict_only(
                losses, norm_balance=getattr(self, "pinn_projection_norm_balance", True),
                record_diagnostics=audit,
            )
        elif self.pinn_weight_final >= 0:
            optimizer.pc_backward_pinn(losses,record_diagnostics=audit)
        else:
            optimizer.pc_backward_ppgrad(losses,record_diagnostics=audit)

    @staticmethod
    def _auxiliary_physics_objective(pinn, projection, optimize_projection):
        if not optimize_projection:
            return pinn
        return projection if pinn is None else pinn+projection

    @staticmethod
    def _actor_only_torque_vjp(loss, nominal, actor_parameters, branch=None):
        """Reuse the solver graph, isolating its *direct* nominal-input partial.

        GRF conditioning is a sibling nominal conversion, not a descendant of
        sampled_nominal. The first VJP therefore holds head references fixed.
        The second VJP ends at actor-owned weights: no encoder/head surrogate
        edges, no .grad accumulation, no solver re-forward or optimizer step.
        Separate existing PCGrad backwards consume this first-order surrogate.
        """
        if not loss.requires_grad or not nominal.requires_grad:
            return loss.detach()
        gradient = torch.autograd.grad(loss,nominal,retain_graph=True,allow_unused=True)[0]
        if gradient is None:
            return loss.detach()
        if branch is not None:
            # Isolate a single command channel before reaching shared actor
            # weights; the sibling command and estimator paths stay frozen.
            gradient = torch.autograd.grad(nominal,branch,grad_outputs=gradient.detach(),
                retain_graph=True,allow_unused=True)[0]
            if gradient is None:
                return loss.detach()
            nominal = branch
        params = tuple(p for p in actor_parameters if p.requires_grad)
        grads = torch.autograd.grad(nominal,params,grad_outputs=gradient.detach(),
                                    retain_graph=True,allow_unused=True)
        surrogate = loss.detach()
        for p,g in zip(params,grads):
            if g is not None:
                surrogate = surrogate + ((p-p.detach())*g.detach()).sum()
        return surrogate

    def _record_actor_loss(self, name, value, count):
        """Accumulate existing scalar losses on-device; no graphs or host reads."""
        sums = getattr(self, '_actor_loss_sums', None)
        if sums is None:
            return
        value = value.detach()
        count = torch.as_tensor(count, device=value.device, dtype=value.dtype).detach()
        numerator, denominator = sums.get(name, (value.new_zeros(()), value.new_zeros(())))
        sums[name] = (numerator + torch.where(count > 0, value, 0.)*count,
                      denominator + count)

    def _finish_actor_loss_logging(self, zero):
        # Disabled/not-evaluated/empty losses are documented zeros, never stale.
        # Projection includes existing stance/recovery coefficients but excludes
        # lambda_projection. FK/load/velocity are before their outer coefficients.
        names = ('projection_primary', 'projection_recovery', 'velocity_xy',
                 'velocity_yaw', 'fk', 'load', 'total_weighted', 'total_warmed')
        self.last_actor_loss_metrics = {}
        for name in dict.fromkeys((*names,*self._actor_loss_sums)):
            numerator, denominator = self._actor_loss_sums.get(name, (zero, zero))
            self.last_actor_loss_metrics['Loss/actor_pinn/'+name] = numerator/denominator.clamp_min(1)
        self._actor_loss_sums = None

    def _record_actor_regularizer(self, name, metrics, valid_count, total_count):
        self._record_actor_loss(name, metrics['loss'], valid_count)
        physical_key = 'error_m' if name=='fk' else 'error_nm'
        if physical_key in metrics:
            self._record_actor_loss(name+'/'+physical_key,metrics[physical_key],valid_count)
        if not getattr(self, '_actor_regularizer_diagnostics_due', False):
            return
        # Count-weighted across minibatches; only scalar tensors leave GPU.
        for key,value in metrics.items():
            if key=='valid_joint_count':
                continue
            count=total_count if key.endswith('fraction') or key=='balance_residual' else valid_count
            tag=f'physics/actor_regularizers/{name}/{key}'
            numerator,denominator=self._actor_regularizer_sums.get(tag,(value.new_zeros(()),value.new_zeros(())))
            numerator=numerator+value.detach()*count
            denominator=denominator+count
            self._actor_regularizer_sums[tag]=(numerator,denominator)
            self.last_actor_regularizer_metrics[tag]=numerator/denominator.clamp_min(1)

    def _compute_actor_fk_loss(self, replay, batch):
        cfg=self.actor_regularizers
        command=replay['desired_position']
        valid=batch['physics_valid_mask'].reshape(-1).bool() & batch['delayed_action_source_valid'].reshape(-1).bool()
        stance=batch['actor_fk_stance'].detach().bool()
        target=batch['actor_fk_next_feet_body'].detach()
        valid &= torch.isfinite(command.detach()).all(-1)&torch.isfinite(target).flatten(1).all(-1)
        rows=(valid&stance.any(-1)).nonzero(as_tuple=True)[0]
        if rows.numel()==0:
            zero=command[:0].sum()*0
            self._record_actor_regularizer('fk',dict(loss=zero.detach(),valid_fraction=zero.detach(),error_m=zero.detach()),0,stance.numel())
            return zero
        # No FK on invalid/NaN commands or reset-boundary delay entries.
        predicted=self.physics_dynamics.foot_positions_body(command[rows])
        loss,metrics=fk_consistency_loss(predicted,target[rows],stance[rows],valid[rows],cfg)
        count=stance[rows].sum()
        metrics['valid_fraction']=count.to(command.dtype)/max(stance.numel(),1)
        self._record_actor_regularizer('fk',metrics,count,stance.numel())
        return self._actor_only_torque_vjp(cfg.lambda_fk*loss,command,self.ppo_parameters)

    def _compute_rss_support_loss(self, replay, batch, policy_features, cache_key=None):
        """RSS channel guidance: same pre-transition geometry for every variant.

        Eligibility is physics-valid + delay-source-valid + feasible stance
        support, NOT QP acceptance/activation. Targets are entirely detached;
        only sampled physical FF and actor-owned weights receive derivatives.
        Storage uses one fixed minibatch permutation for all PPO epochs, so
        cache_key identifies the same immutable measured inputs throughout update.
        Applied base-origin W is retained even for the QP-wrench ablation.
        """
        cfg = self.actor_regularizers
        q, v = batch['pre_q'].detach(), batch['pre_v'].detach()
        with torch.no_grad():
            stance = batch["support_measured_stance"].detach().bool()
            valid = (batch['physics_valid_mask'].reshape(-1).bool()
                     & batch['delayed_action_source_valid'].reshape(-1).bool())
            valid &= torch.isfinite(q).all(-1) & torch.isfinite(v).all(-1)
            # Invalid states never enter kinematics. Fixed nominal state avoids
            # NaN contamination; validity still excludes those targets.
            safe_q = torch.where(valid[:, None], q, torch.zeros_like(q))
            safe_q[:, 6] = torch.where(valid, safe_q[:, 6], torch.ones_like(safe_q[:, 6]))  # canonical xyzw
            safe_v = torch.where(valid[:, None], v, torch.zeros_like(v))
            # Supervised target uses actual applied loading, already about the
            # base origin. Do not clip it with the deployment-QP wrench limits.
            wrench = batch['total_external_wrench_label_world'].detach()
            cache = getattr(self, '_rss_support_target_cache', {})
            cached = cache.get(cache_key) if cache_key is not None else None
            if cached is None:
                demands, feasibility = [], []
                target_metrics = {}
                measured_fz = batch["support_normalized_vertical_grf"] * self.actor_critic.physics_estimator.grf_scale_n[2::3]
                # Bounded mechanics workspace; no solver or autograd graph.
                capacity = min(self.qp_config.ppo_chunk_size, self.physics_dynamics.batch_capacity)
                for start in range(0, q.shape[0], capacity):
                    sl = slice(start, start + capacity)
                    ctx = self.physics_dynamics.build_context(safe_q[sl], safe_v[sl], parameters={}, need_jacobians=True)
                    gravity = nominal_support_gravity(self.physics_dynamics, safe_q[sl], parameters={
                        'added_base_mass': batch['realized_added_mass'][sl],
                        'base_com_shift': batch['realized_com_shift_body'][sl]})
                    chunk_metrics = {}
                    demand, feasible = compensation_demand(ctx.foot_jacobians, ctx.base_jacobian,
                        wrench[sl], gravity, stance[sl], cfg, self.qp_config.friction_coefficient,
                        diagnostics=chunk_metrics if getattr(self, "_actor_regularizer_diagnostics_due", False) else None,
                        measured_vertical_grf=measured_fz[sl])
                    for key, value in chunk_metrics.items():
                        target_metrics[key] = target_metrics.get(key, 0.) + value * demand.shape[0] / q.shape[0]
                    demands.append(demand); feasibility.append(feasible)
                demand, feasible = torch.cat(demands), torch.cat(feasibility)
                if cache_key is not None:
                    cache[cache_key] = (demand, feasible, target_metrics)
            else:
                demand, feasible, target_metrics = cached
            ff_gain = batch['control_motor_strength'] * batch['control_feedforward_weight']
            valid &= ((ff_gain != 0).expand(-1, 12) | ~stance.repeat_interleave(3, -1)).all(-1)
        ff_command = replay['feedforward_torque']
        physical_ff = ff_gain.detach() * ff_command
        loss, metrics = load_compensation_loss(physical_ff, demand,
            batch['control_torque_limits'].detach(), stance, valid, feasible, cfg)
        metrics.update(target_metrics)
        metrics['invalid_transition_fraction'] = (~batch['physics_valid_mask'].reshape(-1).bool()).float().mean()
        metrics['invalid_delay_source_fraction'] = (~batch['delayed_action_source_valid'].reshape(-1).bool()).float().mean()
        metrics['invalid_authority_fraction'] = ((ff_gain == 0).expand_as(physical_ff) & stance.repeat_interleave(3, -1)).any(-1).float().mean()
        self._record_actor_regularizer('load', metrics, metrics['valid_joint_count'], q.shape[0])
        # Keep the realized sampled FF value, but guidance cannot optimize
        # exploration std. PPO retains its unchanged sampling/entropy gradients.
        actor_weights = [p for p in self.ppo_parameters if p is not self.actor_critic.std]
        return self._actor_only_torque_vjp(cfg.lambda_load * loss, ff_command, actor_weights)

    def _actor_velocity_objective(self, xy, yaw, nominal, differentiable):
        if not differentiable or not self.hard_pact_features.projection_loss:
            return None  # stopgrad is metric-only, including these new terms
        return self._actor_only_torque_vjp(
            self.lambda_qp_velocity_xy*xy+self.lambda_qp_velocity_yaw*yaw,
            nominal,self.ppo_parameters)

    def _accumulate_auxiliary_gradients(self, accumulated, parameters):
        # Retain only one owned gradient vector, not graphs from auxiliary
        # epochs. Average passes before the single shared-snapshot update.
        for i,parameter in enumerate(parameters):
            if parameter.grad is not None:
                value=parameter.grad.detach()/self.num_enc_epochs
                accumulated[i]=value if accumulated[i] is None else accumulated[i]+value

    def _auxiliary_pinn_loss(self, features, rows, nominal, obs, history, grf,
                             default_pose, *, phase):
        """Re-evaluate PINNs on valid auxiliary rows, never replay a QP here.

        Encoder phase passes live sampled features through frozen heads;
        decoder phase passes those same samples detached into trainable heads.
        Reuse actor torque values detached and index the existing mechanics
        cache. Neither phase creates an actor actuation gradient or changes
        the rollout/PPO likelihood, transition masks, or PINN schedule.
        """
        names = ("last_qp_metrics", "_qp_sampling_gradient_inputs", "_qp_full_audit_inputs")
        saved = {name:getattr(self,name,None) for name in names}
        try:
            batch = {name:value[rows] for name,value in self.storage.current_hard_pact_batch.items()}
            indices = self.storage.current_batch_indices
            loss = self._compute_bard_loss(nominal.detach()[rows],obs[rows],history[rows],
                grf[rows],default_pose,policy_features=features,qp_rows=None,
                transition_batch=batch,
                transition_indices=None if indices is None else indices[rows])
            if not hasattr(self,"_auxiliary_pinn_metrics"):
                self._auxiliary_pinn_metrics = {}
            self._auxiliary_pinn_metrics[phase+"_pinn_unweighted"] = self.last_unweighted_pinn_loss
            return loss
        finally:
            for name,value in saved.items():
                setattr(self,name,value)

    @contextmanager
    def _frozen_parameters(self, parameters):
        """Freeze weights, not input gradients; restore flags even on failure."""
        requires_grad = [p.requires_grad for p in parameters]
        try:
            for parameter in parameters:
                parameter.requires_grad_(False)
            yield
        finally:
            for parameter, enabled in zip(parameters, requires_grad):
                parameter.requires_grad_(enabled)

    def _frozen_auxiliary_decoders(self):
        return self._frozen_parameters(self.auxiliary_decoder_parameters)

    def _compute_auxiliary_decoder_loss(
        self, sample, explicit, nominal_torque, privileged_target, grf_target,
        wrench_target, valid, active_mask, neutral_mask, current_nominal_torque, interval_swing_mask, swing_valid_mask,
    ):
        """Train all three decoders on the encoder phase's valid, fixed inputs.

        Like Pos's decoder-only update, reuse its sampled z rather than drawing
        new noise or recomputing the encoder after its step. Only decoder
        weights receive gradients; targets, explicit estimates, and torque are
        detached. The existing normalized losses and coefficients are retained.
        """
        valid, active_mask, neutral_mask = (
            mask.detach() for mask in (valid, active_mask, neutral_mask)
        )
        reconstruction = self.decoder(torch.cat((sample.detach(), explicit.detach()), dim=-1))
        heads = self.actor_critic.physics_heads(
            sample.detach(), explicit.detach(), nominal_torque.detach(), current_nominal_torque.detach()
        )
        privileged = self._masked_mse(reconstruction, privileged_target.detach(), valid)
        grf = normalized_grf_huber_loss(heads.grf_normalized, grf_target.detach(), valid, axis_weights=self.grf_axis_loss_weights)
        wrench_active = normalized_wrench_huber_loss(
            heads.wrench_raw_normalized, wrench_target.detach(), active_mask, axis_weights=self.torso_force_loss_weights
        )
        wrench_neutral = normalized_wrench_huber_loss(
            heads.wrench_raw_normalized, wrench_target.detach(), neutral_mask, axis_weights=self.torso_force_loss_weights
        )
        result = {
            "loss": (
                self.privileged_loss_weight * privileged
                + self.grf_loss_weight * grf
                + self.active_wrench_loss_weight * wrench_active
                + self.neutral_wrench_loss_weight * wrench_neutral
            ),
            "privileged": privileged,
            "grf": grf,
            "wrench_active": wrench_active,
            "wrench_neutral": wrench_neutral,
        }
        physics = self.actor_critic.physics_estimator
        if physics.grf_swing.active:
            # Only the decoder phase includes this extra objective. Its
            # dedicated forward detaches every input, including z and torque.
            swing_loss, statistics = physics.swing_grf_auxiliary(
                sample, explicit, nominal_torque, heads.grf_normalized, valid.bool() & swing_valid_mask.bool(),
                current_nominal_torque, interval_swing_mask,
            )
            result["loss"] = result["loss"] + swing_loss
            result["grf_swing_consistency_loss"] = swing_loss
            accumulator = getattr(self, "_grf_swing_metrics", None)
            if accumulator is not None:
                accumulator.add(statistics)
        return result

    def _compute_auxiliary_loss(
        self, history, privileged_target, explicit_target, grf_target,
        valid, nominal_torque, transition, *, return_decoder_inputs=False,
    ):
        r"""Compute every decoder term on one shared stochastic VAE graph.

        During training the policy, privileged reconstruction, and deployment
        heads share ``z = mu + exp(logvar/2) eps``.  The explicit estimate is
        the third encoder branch ``e = D_e(h)`` beside ``mu(h)`` and
        ``logvar(h)``. The physics heads stop gradients through ``e`` while
        retaining gradients through ``z``. Both torque snapshots are detached. Runtime inference remains deterministic on ``mu``.
        """
        # Match HardPACTPos: invalid transitions must not enter a decoder or
        # any loss arithmetic. This also makes the VAE sample stream invariant
        # to appended invalid rows. Keep the existing validity definition.
        rows = valid.reshape(-1).bool()
        history = history[rows]
        privileged_target = privileged_target.detach()[rows]
        explicit_target = explicit_target.detach()[rows]
        grf_target = grf_target.detach()[rows]
        nominal_torque = nominal_torque[rows]
        valid = valid.reshape(-1, 1)[rows]
        if history.shape[0] == 0:
            return {
                **{name: privileged_target.new_zeros(()) for name in (
                    "loss", "privileged", "kl", "explicit", "grf",
                    "wrench_active", "wrench_neutral",
                )},
                "reconstruction": privileged_target,
            }
        mean, logvar, features = (
            self.actor_critic.context_encoder.encode_with_features(history)
        )
        sample = self.actor_critic.context_encoder.reparameterization_trick(
            mean, logvar
        )
        estimator = self.actor_critic.explicit_estimator(features)
        explicit = estimator.explicit_for_policy
        reconstruction = self.decoder(torch.cat((sample, explicit), dim=-1))
        current_nominal_torque = transition["nominal_torque"].detach()[rows]
        interval_swing_mask = transition["interval_swing_mask"].detach()[rows]
        heads = self.actor_critic.physics_heads(sample, explicit, nominal_torque, current_nominal_torque)

        privileged = self._masked_mse(
            reconstruction, privileged_target.detach(), valid
        )
        explicit_loss, explicit_components = explicit_supervision_loss(
            explicit, estimator.contact_logits, explicit_target.detach(), valid,
            self.contact_probability_loss_weight,
            self.explicit_height_loss_weight,
            self.explicit_velocity_loss_weight, self.explicit_clearance_loss_weight,
        )
        per_sample_kl = -0.5 * torch.sum(
            1 + logvar - mean.square() - logvar.exp(), dim=-1
        )
        weights = valid.reshape(-1).to(per_sample_kl.dtype)
        kl = (per_sample_kl * weights).sum() / weights.sum().clamp_min(1.0)

        grf = normalized_grf_huber_loss(
            heads.grf_normalized, grf_target.detach(), valid, axis_weights=self.grf_axis_loss_weights,
        )
        if self._grf_diagnostics is not None:
            self._grf_diagnostics.update(
                heads.grf_normalized,
                grf_target,
                explicit_target[:, 3:7],
                valid,
            )
        if transition is None:
            wrench_target = heads.wrench_raw_normalized.detach().new_zeros(
                heads.wrench_raw_normalized.shape
            )
            active = torch.zeros_like(valid, dtype=torch.bool)
        else:
            wrench_target = transition[
                "total_external_wrench_label_yaw_normalized"
            ].detach()[rows]
            active = transition["sustained_wrench_active_mask"].reshape(-1, 1).bool()[rows]
        active_mask = valid.bool() & active
        neutral_mask = valid.bool() & ~active
        wrench_active = normalized_wrench_huber_loss(
            heads.wrench_raw_normalized, wrench_target, active_mask, axis_weights=self.torso_force_loss_weights,
        )
        wrench_neutral = normalized_wrench_huber_loss(
            heads.wrench_raw_normalized, wrench_target, neutral_mask, axis_weights=self.torso_force_loss_weights,
        )
        loss = (
            self.privileged_loss_weight * privileged
            + self.current_vae_beta * kl
            + self.explicit_loss_weight * explicit_loss
            + self.grf_loss_weight * grf
            + self.active_wrench_loss_weight * wrench_active
            + self.neutral_wrench_loss_weight * wrench_neutral
        )
        metrics = {
            "loss": loss,
            "privileged": privileged,
            "kl": kl,
            "explicit": explicit_loss,
            **explicit_components,
            "grf": grf,
            "wrench_active": wrench_active,
            "wrench_neutral": wrench_neutral,
            "reconstruction": reconstruction,
        }
        if return_decoder_inputs:
            metrics["pinn_features"] = (sample, explicit)
            # These are already compacted to valid rows. Detach without copying
            # or retaining the encoder graph, preserving Pos's sampled inputs.
            metrics["decoder_inputs"] = {
                "sample": sample.detach(), "explicit": explicit.detach(),
                "nominal_torque": nominal_torque.detach(),
                "current_nominal_torque": current_nominal_torque,
                "interval_swing_mask": interval_swing_mask,
                "swing_valid_mask": transition["physics_valid_mask"].detach()[rows],
                "privileged_target": privileged_target,
                "grf_target": grf_target, "wrench_target": wrench_target,
                "valid": valid, "active_mask": active_mask,
                "neutral_mask": neutral_mask,
            }
        if self._contact_diagnostics is None:
            metrics.update(contact_estimator_metrics(
                estimator, explicit_target[:, 3:7],
                self.actor_critic.explicit_estimator.contact_epsilon, valid,
            ))
        else:
            self._contact_diagnostics.update(
                estimator, explicit_target[:, 3:7], valid
            )
        if self.force_decoder_diagnostics_enabled:
            metrics.update(wrench_regression_metrics(
                heads.wrench_raw_normalized, wrench_target, valid,
                self.actor_critic.physics_estimator.wrench_scale,
                self.actor_critic.physics_estimator.wrench_qp_clip,
            ))
            active_diagnostics = wrench_regression_metrics(
                heads.wrench_raw_normalized, wrench_target, active_mask,
                self.actor_critic.physics_estimator.wrench_scale,
                self.actor_critic.physics_estimator.wrench_qp_clip,
            )
            neutral_diagnostics = wrench_regression_metrics(
                heads.wrench_raw_normalized, wrench_target, neutral_mask,
                self.actor_critic.physics_estimator.wrench_scale,
                self.actor_critic.physics_estimator.wrench_qp_clip,
            )
            metrics["wrench_active_mae_physical"] = active_diagnostics[
                "wrench_raw_mae_physical"
            ]
            metrics["wrench_active_rmse_physical"] = active_diagnostics[
                "wrench_raw_rmse_physical"
            ]
            metrics["wrench_neutral_mae_physical"] = neutral_diagnostics[
                "wrench_raw_mae_physical"
            ]
            metrics["wrench_neutral_rmse_physical"] = neutral_diagnostics[
                "wrench_raw_rmse_physical"
            ]
        return metrics

    @staticmethod
    def _nominal_torque(actions, observations, action_func, fb_func,
                        default_pose, qvel_scale):
        desired_position, feedforward_torque = action_func(actions)
        joint_position = observations[:, 9:21] + default_pose
        joint_velocity = observations[:, 21:33] / qvel_scale
        return feedforward_torque + fb_func(
            desired_position, joint_position, joint_velocity
        )

    def _vae_beta_for_iteration(self, iteration):
        return cosine_vae_beta(iteration,self.vae_kl_initial_weight,self.vae_beta,
                               self.vae_kl_warmup_start,self.vae_kl_warmup_iterations)

    def _unweighted_pinn_loss(
        self, inverse_loss, rollout_loss, soft_constraint_loss=None,
    ):
        """Compose PINN terms without the outer curriculum/training weight."""
        if soft_constraint_loss is None:
            soft_constraint_loss = inverse_loss * 0.0
        return (
            self.lambda_inverse * inverse_loss
            + self.lambda_rollout * rollout_loss
            + self.lambda_soft_constraint * soft_constraint_loss
        )

    def _combine_bard_losses(
        self, inverse_loss, rollout_loss, projection_loss_value=None,
        soft_constraint_loss=None, pinn_weight=1.0,
    ):
        r"""Apply the PINN schedule only to soft dynamics objectives.

        ``L_phys = w_PINN*(lambda_ID L_ID + lambda_roll L_roll
        + lambda_soft L_soft) + lambda_proj L_proj``.  In particular, the
        projection objective is active from iteration zero independently of
        the legacy PINN warmup.
        """
        if projection_loss_value is None:
            projection_loss_value = inverse_loss * 0.0
        if soft_constraint_loss is None:
            soft_constraint_loss = inverse_loss * 0.0
        return (
            float(pinn_weight) * self._unweighted_pinn_loss(
                inverse_loss, rollout_loss, soft_constraint_loss
            )
            + self.lambda_projection * projection_loss_value
        )

    def _soft_constraint_loss(self, grf_world):
        """Cheap differentiable force-cone penalty used only by its ablation.

        This path intentionally does not build BARD state or a QP.  It softly
        enforces ``fz >= 0`` and the same fixed-normal friction pyramid
        ``|fx|,|fy| <= mu*fz`` used by the hard projection.
        """
        mu = float(self.qp_config.friction_coefficient)
        normal = grf_world[..., 2]
        violations = torch.stack((
            F.relu(-normal),
            F.relu(grf_world[..., 0].abs() - mu * normal),
            F.relu(grf_world[..., 1].abs() - mu * normal),
        ), dim=-1)
        return (violations / float(self.qp_config.force_scale_n)).square().mean()

    def _policy_raw_action_from_noise(
        self, observation, history, noise, latent_noise, latent_boot_mask,
    ):
        """Replay both stored draws and the source transition's boot gate.

        Freeze epsilon_z and epsilon_a, not the current encoder/actor. The
        delayed source may precede this rollout and have a different boot
        gate from the current transition (or the algorithm's current flag).
        """
        if latent_noise is None or latent_boot_mask is None:
            raise RuntimeError("Delayed HardPACT replay requires stored latent noise and boot mask")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.compact_no_qp):
            mean, logvar, features = (
                self.actor_critic.context_encoder.encode_with_features(history)
            )
            latent = self.actor_critic.context_encoder.reparameterization_trick(
                mean, logvar, latent_noise.detach()
            )
            explicit = self.actor_critic.explicit_estimator(
                features
            ).explicit_for_policy
        context = torch.cat((latent, explicit), dim=-1)
        conditioning = torch.cat((observation, torch.where(
            latent_boot_mask.bool(), context, torch.zeros_like(context),
        )), dim=-1)
        mean_position, mean_torque = self.actor_critic.actor_forward(conditioning)
        mean = torch.cat((mean_position, mean_torque), dim=-1)
        return mean + self.actor_critic.std.unsqueeze(0) * noise.detach()

    def _replay_action_path(
        self, current_mean, observation, transition,
        action_func, fb_func, default_pose, qvel_scale,
    ):
        r"""Replay sampling, clipping, discrete delay, and nominal torque.

        The raw current draw is ``mu_current + sigma_current * epsilon_t``.
        The delayed source is reconstructed from the source observation/history
        resolved by rollout storage and its own stored noise. Both are clipped
        exactly as in the environment before the stored delay choice is
        applied. Invalid reset/boundary queue entries replay as constant zeros.
        """
        if transition is None:
            raise RuntimeError("HardPACT action replay requires named fields")
        current_raw = (
            current_mean
            + self.actor_critic.std.unsqueeze(0)
            * transition["standardized_action_noise"].detach()
        )
        # Delay zero points at the policy evaluation already performed for
        # PPO, so reuse that exact graph. Only delayed rows require a second
        # history/actor evaluation; the max-delay-zero task avoids it wholly.
        configured_delay = getattr(
            getattr(self, "storage", None), "max_action_delay", None
        )
        if configured_delay == 0:
            source_raw = current_raw
        else:
            sampled_delay = transition.get("sampled_action_delay")
            delayed_rows = (
                torch.ones(
                    current_raw.shape[0], device=current_raw.device,
                    dtype=torch.bool,
                )
                if sampled_delay is None else sampled_delay.reshape(-1).ne(0)
            )
            delayed_rows &= transition["delayed_action_source_valid"].reshape(-1).bool()
            source_latent_noise = transition.get("delayed_source_latent_noise")
            source_boot_mask = transition.get("delayed_source_boot_mask")
            if source_latent_noise is None or source_boot_mask is None:
                raise RuntimeError("Delayed HardPACT replay requires stored latent noise and boot mask")
            source_raw = current_raw.clone()
            source_raw[delayed_rows] = self._policy_raw_action_from_noise(
                transition["delayed_source_observation"][delayed_rows].detach(),
                transition["delayed_source_history"][delayed_rows].detach(),
                transition["delayed_source_noise"][delayed_rows],
                source_latent_noise[delayed_rows],
                source_boot_mask[delayed_rows],
            )
        current_transformed = torch.clamp(
            current_raw, -self.action_clip, self.action_clip
        )
        source_transformed = torch.clamp(
            source_raw, -self.action_clip, self.action_clip
        )
        source_valid = transition["delayed_action_source_valid"].bool()
        delayed_action = torch.where(
            source_valid, source_transformed,
            torch.zeros_like(source_transformed),
        )
        desired_position, feedforward_torque = action_func(delayed_action)
        if feedforward_torque.shape[-1] == 0:
            feedforward_torque = torch.zeros_like(desired_position)
        if "control_kp" in transition:
            # Reuse the measured pre-step state and that transition's actuator
            # sample, not noisy/clipped observations or the live reset gains.
            nominal_torque = bounded_nominal_torque(
                desired_position, feedforward_torque,
                transition["pre_q"].detach()[:, 7:],
                transition["pre_v"].detach()[:, 6:], transition,
            )
        else:  # Direct legacy/synthetic callers without HardPACT control fields.
            joint_position = observation.detach()[:, 9:21] + default_pose
            joint_velocity = observation.detach()[:, 21:33] / qvel_scale
            nominal_torque = feedforward_torque + fb_func(
                desired_position, joint_position, joint_velocity
            )
        return {
            "raw_action": current_raw,
            "transformed_action": current_transformed,
            "delayed_action": delayed_action,
            "desired_position": desired_position,
            "feedforward_torque": feedforward_torque,
            "nominal_torque": nominal_torque,
        }

    def _compute_bard_loss(
        self, nominal_torque, obs_batch, obs_hist_batch,
        measured_grf_normalized, default_pose,
        desired_position=None, feedforward_torque=None, fb_func=None,
        policy_features=None, qp_rows=None, compute_pinn=True,
        transition_batch=None, transition_indices=None,
    ):
        r"""Evaluate interval BARD losses and one sampled substep projection.

        Simulator states are first mapped to canonical BARD coordinates.  The
        same context installs realized randomized dynamics, updates kinematics,
        and computes Jacobians exactly once for both PINN objectives.  The
        inverse objective observes

            vdot_obs = (v_{t+1}^BARD - v_t^BARD) / Delta t.

        BARD then evaluates RNEA with the realized inertial/passive parameters.
        With actuation ``tau_a=[0_6,tau_exec]``, learned contact force ``F``
        and predicted applied external wrench ``W_applied``, the residual is

            r_ID = RNEA(q_t,v_t,vdot_obs;theta_rand)
                   - tau_a - J_f^T F - J_b^T W_applied.

        Measured quantities and BARD terms are detached; gradients reach only
        the learned GRF and applied-wrench outputs.

        The rollout objective instead forms

            g = S^T tau_control + J_f^T F_hat + J_b^T W_hat_applied,
            M_eff = CRBA(q_t;theta_rand) + D_armature,
            b = RNEA(q_t,v_t,0;theta_rand),
            Delta v_hat = Delta t * M_eff^{-1}(g-b),
            Delta v_obs = v_{t+1} - v_t.

        Its base-linear, base-angular, and joint residual blocks are normalized
        by ``Delta t * [10,20,100]``. Each block contributes its residual RMS
        divided by ``1 + stopgrad(observed-motion RMS)``, and the three block
        scores are averaged so the 12 joint coordinates cannot dominate only
        because that block is wider.

        Executed ``tau_control`` is detached; gradients enter physics heads.
        The detached 18x18 solve uses an RHS-only custom VJP; official BARD
        ABA remains a test/reference path. Before minibatch iteration, one
        detached actual-mechanics cache materializes ``M,h,J_f,J_b`` at every
        control transition. A distinct nominal/deployment cache materializes
        the selected substep QP mechanics. Shuffled PPO epochs only index these
        tensors; no BARD/Pinocchio work or autograd graph is repeated. The QP
        itself is still solved exactly once per sampled minibatch transition.
        """
        if not (self.bard_enabled or self.hard_pact_features.soft_constraint_penalty):
            zero = nominal_torque.sum() * 0.0
            self.last_unweighted_pinn_loss = zero.detach()
            return zero
        qp_ready = self.qp_enabled_at_iteration() and qp_rows is not None
        if not ((compute_pinn and (
                self.bard_inverse_enabled or self.bard_rollout_enabled)) or qp_ready
                or self.hard_pact_features.soft_constraint_penalty):
            zero = nominal_torque.sum() * 0.0
            self.last_unweighted_pinn_loss = zero.detach()
            return zero
        batch = self.storage.current_hard_pact_batch if transition_batch is None else transition_batch
        if batch is None:
            raise RuntimeError("HardPACT BARD loss requires named transition fields")
        control_dt = batch["control_dt"].detach().clamp_min(1.0e-8)
        zero = nominal_torque.sum() * 0.0
        if policy_features is None:
            _, _, latent, explicit = self.actor_critic.cenet_enc_forward(
                obs_hist_batch
            )
        else:
            latent, explicit = policy_features
        grf_world = None
        rollout_control_torque = None
        applied_at_base = None
        wrench_yaw = None

        def world_wrench(q, wrench_prediction):
            total = torch.cat((
                _yaw_local_to_world(wrench_prediction[:, :3].unsqueeze(1), q[:, 3:7]).squeeze(1),
                _yaw_local_to_world(wrench_prediction[:, 3:].unsqueeze(1), q[:, 3:7]).squeeze(1),
            ), dim=-1)
            # Prediction already contains the application-offset moment about
            # the base origin. Rotate axes only; another r x F double-counts it.
            return total

        def pinn_grf():
            # Both PINNs may train the GRF decoder and its latent encoder,
            # but neither may reach the actor through torque conditioning.
            # The explicit estimate is separately detached inside the head.
            grf_normalized = self.actor_critic.physics_estimator.predict_grf(
                latent, explicit, batch['previous_executed_torque'].detach(),
                batch['nominal_torque'].detach()
            ).reshape(-1, 4, 3)
            return _yaw_local_to_world(
                self.actor_critic.physics_estimator.grf_to_physical(
                    grf_normalized
                ),
                batch["pre_q"][:, 3:7],
            )

        if compute_pinn:
            if (self.bard_inverse_enabled or self.bard_rollout_enabled
                    or self.hard_pact_features.soft_constraint_penalty):
                # Both PINNs condition on the preceding executed torque,
                # never the future interval-average execution label. Reuse one
                # prediction/encoder graph for the two dynamics objectives.
                grf_world = pinn_grf()
            if self.bard_rollout_enabled:
                # Measured interval-average actuation is a fixed dynamics input,
                # including execution-curriculum blending and final QP/fallback/
                # actuator projection. Never substitute the full replay QP
                # candidate here: that remains exclusive to projection loss.
                # No straight-
                # through actor or QP edge; GRF/wrench/encoder edges stay live.
                rollout_control_torque = batch["interval_executed_torque"].detach()
            if self.bard_inverse_enabled or self.bard_rollout_enabled:
                wrench_yaw = self.actor_critic.physics_estimator.wrench_to_physical(
                    self.actor_critic.physics_estimator.predict_wrench(
                        latent, explicit, batch['previous_executed_torque'].detach()
                    )
                )
                applied_at_base = world_wrench(
                    batch["pre_q"], wrench_yaw,
                )

        # BARD uses logged interval-average executed torque as a constant;
        # only predicted GRF/wrench inputs carry a trainable graph.
        inverse_loss = zero
        rollout_loss = zero
        measured_grf_world = None
        if compute_pinn and self.bard_inverse_enabled:
            # The rollout stores the measured conditioned interval average
            # as F_yaw / decoder_scale. Undo that normalization exactly once
            # and the pre-step yaw rotation used by env.step(). Do not use
            # critic observation scaling, EMA, learned forces, or the unused
            # legacy 18-D simulator buffer to weight the inverse residual.
            with torch.no_grad():
                measured_grf_world = _yaw_local_to_world(
                    self.actor_critic.physics_estimator.grf_to_physical(
                        measured_grf_normalized.detach()
                    ).reshape(-1, 4, 3),
                    batch["pre_q"][:, 3:7].detach(),
                )
        self.last_inverse_dynamics_metrics = {}
        self.last_rollout_dynamics_metrics = {}
        if compute_pinn and (
            self.bard_inverse_enabled or self.bard_rollout_enabled
        ):
            flat_indices = self.storage.current_batch_indices if transition_indices is None else transition_indices
            if self._rollout_actual_mechanics is None:
                # Direct unit-test/compatibility calls may bypass update().
                # Production update() always materializes the full cache once.
                actual_parameters = {
                    "added_base_mass": batch["realized_added_mass"].detach(),
                    "base_com_shift": batch["realized_com_shift_body"].detach(),
                    "joint_armature": batch["joint_armature"].detach(),
                    "joint_friction": batch["joint_friction"].detach(),
                    "joint_stiffness": batch["joint_stiffness"].detach(),
                    "joint_damping": batch["joint_damping"].detach(),
                }
                dynamics_timing = self._start_bard_timing(
                    "dynamics", nominal_torque
                )
                mechanics_root = self._materialize_mechanics_cache(
                    kind="actual", q=batch["pre_q"], v=batch["pre_v"],
                    parameters=actual_parameters, post_v=batch["post_v"],
                )
                self._stop_bard_timing("dynamics", dynamics_timing)
                mechanics_indices = None
            else:
                mechanics_root = self._rollout_actual_mechanics
                mechanics_indices = flat_indices
            valid_all = ~(
                batch["push_event_mask"].bool() | batch["reset_mask"].bool()
                | batch["timeout_mask"].bool() | batch["teleport_mask"].bool()
            )
            valid_total = valid_all.reshape(-1).sum().to(control_dt.dtype)
            inverse_numerator = zero
            rollout_numerator = zero
            inverse_metric_sums = {}
            rollout_metric_sums = {}
            capacity = self.physics_dynamics.batch_capacity
            for start in range(0, nominal_torque.shape[0], capacity):
                stop = min(start + capacity, nominal_torque.shape[0])
                sl = slice(start, stop)
                chunk = mechanics_root.index(
                    sl if mechanics_indices is None else mechanics_indices[sl]
                )
                context = chunk.as_context(self.physics_dynamics)
                count = valid_all[sl].reshape(-1).sum().to(control_dt.dtype)
                if self.bard_inverse_enabled:
                    observed_acceleration = (
                        chunk.post_v_canonical - chunk.pre_v_canonical
                    ) / control_dt[sl]
                    timing = self._start_bard_timing("inverse", nominal_torque)
                    # RNEA(q,v,a)=M_eff(q)*a+h(q,v) for fixed realized
                    # mechanics. M_eff already includes armature and h already
                    # includes the configured passive joint forces.
                    required_force = (
                        torch.einsum(
                            "bij,bj->bi", chunk.mass_matrix,
                            observed_acceleration,
                        ) + chunk.bias
                    )
                    inverse = corrected_bard_inverse_dynamics_loss(
                        required_generalized_force=required_force,
                        foot_jacobians=context.foot_jacobians,
                        base_jacobian=context.base_jacobian,
                        interval_executed_torque=batch["interval_executed_torque"][sl],
                        interval_grf_world=grf_world[sl],
                        total_wrench_world=applied_at_base[sl],
                        measured_generalized_contact_force=measured_contact_generalized_force(
                            context.foot_jacobians, measured_grf_world[sl]
                        ),
                        push_event_mask=batch["push_event_mask"][sl],
                        reset_mask=batch["reset_mask"][sl],
                        timeout_mask=batch["timeout_mask"][sl],
                        teleport_mask=batch["teleport_mask"][sl],
                    )
                    self._stop_bard_timing("inverse", timing)
                    inverse_numerator = inverse_numerator + inverse.loss * count
                    for name, value in inverse.metrics.items():
                        inverse_metric_sums[name] = (
                            inverse_metric_sums.get(name, zero) + value * count
                        )
                if self.bard_rollout_enabled:
                    timing = self._start_bard_timing("rollout", nominal_torque)
                    rollout = differentiable_bard_rollout_loss(
                        context=context,
                        control_torque=rollout_control_torque[sl],
                        interval_grf_world=grf_world[sl],
                        applied_wrench_world=applied_at_base[sl],
                        control_dt=control_dt[sl],
                        push_event_mask=batch["push_event_mask"][sl],
                        reset_mask=batch["reset_mask"][sl],
                        timeout_mask=batch["timeout_mask"][sl],
                        teleport_mask=batch["teleport_mask"][sl],
                    )
                    self._stop_bard_timing("rollout", timing)
                    rollout_numerator = rollout_numerator + rollout.loss * count
                    for name, value in rollout.metrics.items():
                        rollout_metric_sums[name] = (
                            rollout_metric_sums.get(name, zero) + value * count
                        )
            denominator = valid_total.clamp_min(1.0)
            if self.bard_inverse_enabled:
                inverse_loss = inverse_numerator / denominator
                self.last_inverse_dynamics_metrics = {
                    name: value / denominator
                    for name, value in inverse_metric_sums.items()
                }
            if self.bard_rollout_enabled:
                rollout_loss = rollout_numerator / denominator
                self.last_rollout_dynamics_metrics = {
                    name: value / denominator
                    for name, value in rollout_metric_sums.items()
                }

        soft_constraint_loss = zero
        if compute_pinn and self.hard_pact_features.soft_constraint_penalty:
            soft_constraint_loss = self._soft_constraint_loss(grf_world)

        # ---------------- sampled differentiable substep QP ---------------
        # Rollout solved its selected substeps under no_grad. PPO stores one compact
        # stratified-uniform sample per environment and rebuilds only that
        # sample's detached BARD matrices.  No [T,D,M,J] tensors are retained,
        # which is the principal VRAM saving.  Since P(k)=1/D, its normalized
        # correction-plus-stance-acceleration value estimates mean_k L_proj,k.
        qp_loss = zero
        if qp_ready:
            # Slice before every QP-only head/mechanics operation. PPO, BARD,
            # and auxiliary objectives above continue to use the full batch.
            qp_batch = {name: value[qp_rows] for name, value in batch.items()}
            qp_latent = latent[qp_rows]
            qp_explicit = explicit[qp_rows]
            # q_K and v_K are rollout measurements at the selected substep K;
            # detaching makes them constants in the implicit QP derivative.
            sample_q = qp_batch.get("sampled_qp_q", qp_batch["pre_q"]).detach()
            sample_v = qp_batch.get("sampled_qp_v", qp_batch["pre_v"]).detach()
            # All hard rate/integration constraints use physics Delta t.
            sample_dt = qp_batch.get(
                "physics_dt", control_dt[qp_rows]
            ).detach()
            if desired_position is None or feedforward_torque is None:
                raise ValueError("QP replay requires delayed physical actions")
            qp_desired_position=desired_position[qp_rows]
            qp_feedforward=feedforward_torque[qp_rows]
            sampled_nominal, grf_nominal = replay_qp_torques(
                qp_desired_position,qp_feedforward,qp_batch,fb_func)
            sample_grf_normalized = self.actor_critic.physics_estimator.predict_grf(
                qp_latent, qp_explicit, grf_nominal, qp_batch["nominal_torque"].detach()
            ).reshape(-1, 4, 3)
            # Reconstruct physical Newtons exactly once, then rotate from the
            # normalized decoder's yaw-local frame into sampled J_f's world frame.
            sample_grf_physical = self.actor_critic.physics_estimator.grf_to_physical(sample_grf_normalized)
            # Stance/reference gating occurs once in the shared 24-D builder.
            sample_grf_world = _yaw_local_to_world(sample_grf_physical, sample_q[:, 3:7])
            # Projection is a deployment operation: nominal mechanics and the
            # predicted applied wrench are the only quantities available on the
            # robot. In particular, neither realized randomization nor its
            # diagnostic mass/CoM wrench enters this path.
            qp_wrench_yaw = (
                sanitize_and_clip_wrench_for_qp(
                    wrench_yaw[qp_rows],
                    self.actor_critic.physics_estimator.wrench_qp_clip,
                )
                if wrench_yaw is not None
                else self.actor_critic.physics_estimator.wrench_to_qp_physical(
                    self.actor_critic.physics_estimator.predict_wrench(
                        qp_latent, qp_explicit, qp_batch['sampled_qp_grf_conditioning_torque'].detach()
                    )
                )
            )
            sample_applied = torch.cat((
                _yaw_local_to_world(
                    qp_wrench_yaw[:, :3].unsqueeze(1), sample_q[:, 3:7]
                ).squeeze(1),
                _yaw_local_to_world(
                    qp_wrench_yaw[:, 3:].unsqueeze(1), sample_q[:, 3:7]
                ).squeeze(1),
            ), dim=-1)
            if not self.qp_config.use_external_wrench:
                sample_applied = torch.zeros_like(sample_applied)
            flat_indices = (self.storage.current_batch_indices if transition_indices is None else transition_indices)[qp_rows]
            if self._rollout_deployment_qp_mechanics is None:
                if getattr(self.hard_pact_qp.cfg,"direct_qp_mechanics_gather",True):
                    # Only chosen global rows: never materialize these large fields
                    # for a full PPO minibatch. Owned storage remains detached.
                    from .hard_pact_qp_mechanics_cache import gather_mechanics
                    qp_batch.update(gather_mechanics(self.storage.hard_pact_fields,flat_indices))
                sampled_mechanics = self._deployment_replay_mechanics(sample_q, sample_v, qp_batch)
            else:
                sampled_mechanics = (
                    self._rollout_deployment_qp_mechanics.index(flat_indices)
                )
            # qpth solves
            #   min_x 1/2*x^TQx+p^Tx,  Gx<=h, Ax=b,
            #   x=[tau_safe_12,f_world_12].
            # Gradients enter through sampled_nominal, sample_grf_world, and
            # sample_applied; all state/mechanics/rate-center tensors detach.
            sample_contact_probability = qp_explicit[:, 3:7]
            log_qp_swing_grf(
                getattr(self.hard_pact_qp, "iteration_diagnostics", {}).get("ppo"),
                sample_grf_physical, sample_contact_probability,
                self.actor_critic.physics_estimator.grf_swing,
            )
            differentiate_qp = self.hard_pact_features.differentiable_qp
            qp_arguments = dict(
                # Equality coefficient M_K.
                base_quaternion=sample_q[:,3:7],
                base_angular_velocity_world=sample_v[:,3:6],
                mass_matrix=sampled_mechanics.mass_matrix,
                # Equality RHS contribution -b_K.
                bias=sampled_mechanics.bias,
                # Dynamics -J_f,K^T and contact-acceleration J_f,K blocks.
                foot_jacobians=sampled_mechanics.foot_jacobians,
                # Wrench generalized force J_b,K^T*W_hat_applied.
                base_jacobian=sampled_mechanics.base_jacobian,
                # Known affine contact acceleration Jdot_f,K*v_K.
                foot_acceleration_bias=sampled_mechanics.foot_acceleration_bias,
                # Differentiable torque tracking center.
                tau_nom=(sampled_nominal if differentiate_qp else sampled_nominal.detach()),
                # Differentiable force tracking center in world Newtons.
                force_pred_world=(sample_grf_world if differentiate_qp else sample_grf_world.detach()),
                # Differentiable world [force,moment] equality input.
                wrench_pred_world=(sample_applied if differentiate_qp else sample_applied.detach()),
                # The estimator already applied the eps-bounded sigmoid; the
                # QP consumes the shared policy probability unchanged.
                contact_probability=(sample_contact_probability if differentiate_qp else sample_contact_probability.detach()),
                # Exact rollout tau_safe,K-1 reproduces the sampled rate box.
                # Select lazily: RSS without PINNs intentionally omits the
                # interval-average label. dict.get defaults are eager and would
                # read that missing label even when the sampled snapshot exists.
                previous_torque=(
                    qp_batch["sampled_qp_previous_torque"]
                    if "sampled_qp_previous_torque" in qp_batch else
                    qp_batch["previous_executed_torque"]
                    if "previous_executed_torque" in qp_batch else
                    qp_batch["interval_executed_torque"]
                ),
                # Sampled joint state defines hard one-step q/qdot boxes.
                joint_position=sample_q[:, 7:], joint_velocity=sample_v[:, 6:],
                dt=sample_dt,
            )
            if self.hard_pact_qp.cfg.endpoint_torque_constraints:
                qp_arguments.update(effective_feedback_gains(qp_batch))
            if self.hard_pact_qp.cfg.height_weight > 0:
                from rsl_rl.modules.hard_pact_physics import estimated_qp_height_inputs
                qp_arguments.update(estimated_qp_height_inputs(
                    qp_explicit,sample_q[:,3:7],self.hard_pact_qp.cfg.height_velocity_obs_scale))
            if (self.hard_pact_qp.velocity_tracking_inputs_required()
                    or self.lambda_qp_velocity_xy>0 or self.lambda_qp_velocity_yaw>0):
                if "sampled_qp_velocity_command" not in qp_batch:
                    raise ValueError("QP tracking enabled but replay lacks sampled physical velocity commands")
                qp_arguments.update(velocity_command=qp_batch["sampled_qp_velocity_command"].detach(),
                                    base_linear_velocity_world=sample_v[:,:3].detach())
            execution_arguments = {}
            if (((self.qp_config.qp_update_mode == 'curriculum_substeps'
                    and self.qp_config.intervention_extra_strength_enabled) or self.qp_config.execution_correction_clip_enabled)
                    and (self.lambda_qp_velocity_xy>0 or self.lambda_qp_velocity_yaw>0)):
                from .hard_pact_qp import project_nominal_torque
                if 'sampled_qp_execution_alpha' not in qp_batch or 'sampled_qp_base_rate_clip' not in qp_batch:
                    raise ValueError('Extra intervention strength requires captured replay alpha/base clipping')
                limits = self.hard_pact_qp.torque_limits.to(sampled_nominal)
                base = torch.nan_to_num(sampled_nominal).clamp(-limits,limits)
                clipped = project_nominal_torque(sampled_nominal,qp_arguments['previous_torque'],
                    limits,self.qp_config.torque_rate_limit_nm_s,sample_dt)
                base = torch.where(qp_batch['sampled_qp_base_rate_clip'].bool(),clipped,base)
                execution_arguments = dict(execution_base=base,
                    execution_alpha=qp_batch['sampled_qp_execution_alpha'].detach())
            if differentiate_qp:
                qp_result = self.hard_pact_qp.solve(
                    differentiable=True, diagnostics_phase="ppo", **execution_arguments, **qp_arguments
                )
            else:
                # stopgrad pays only for the required forward metric. It does
                # not retain qpth's KKT graph or any physics-head activation.
                with torch.no_grad():
                    qp_result = self.hard_pact_qp.solve(
                        # RSS controls autograd separately from numerical mode:
                        # use the same PPO solver/tolerances/capacity as full.
                        differentiable=self.hard_pact_features.variant_id.startswith('rss_'),
                        diagnostics_phase="ppo", **execution_arguments, **qp_arguments
                    )
            # m_physics=not(push or reset or timeout or teleport). Sustained
            # wrench and randomized-mass transitions deliberately remain valid.
            valid = ~(
                qp_batch["push_event_mask"].bool()
                | qp_batch["reset_mask"].bool()
                | qp_batch["timeout_mask"].bool()
                | qp_batch["teleport_mask"].bool()
            )
            valid = valid & qp_batch["sampled_qp_valid"].bool()
            # Normalize correction by the same backend torque limits used by G.
            torque_limits = self.hard_pact_qp.torque_limits.to(
                sampled_nominal.device, sampled_nominal.dtype
            )
            # For K~Uniform{0,...,D-1}, this direct sampled loss satisfies
            # E[L_K]=(1/D)sum_k L_k. There is no decimation multiplier.
            # Stage-2 rows are excluded because they have no qpth KKT graph.
            projection_components = {} if getattr(self.hard_pact_qp,'diagnostics_scheduled',True) else None
            qp_loss, projection_per_row = projection_loss(
                qp_result.tau_safe, sampled_nominal, torque_limits, valid,
                qp_result.differentiated_mask,
                qdd=qp_result.qdd,
                foot_jacobians=sampled_mechanics.foot_jacobians,
                foot_acceleration_bias=sampled_mechanics.foot_acceleration_bias,
                stance_mask=sample_contact_probability.detach() >= self.hard_pact_qp.cfg.contact_threshold,
                contact_weight=self.hard_pact_qp.cfg.projection_contact_acceleration_weight,
                contact_scale=self.hard_pact_qp.cfg.contact_acceleration_scale_m_s2,
                return_per_row=True,
                component_log=projection_components,
            )
            if projection_components is not None:
                aggregate = self.hard_pact_qp.iteration_diagnostics['ppo']
                for name,value in projection_components.items():
                    coefficient = (1. if name=='torque' else self.hard_pact_qp.cfg.projection_contact_acceleration_weight)
                    aggregate.add_values('projection_components/'+name+'_unweighted',value)
                    aggregate.add_values('projection_components/'+name+'_weighted',value*coefficient*self.lambda_projection)
            recovery_loss, recovery_per_row = recovery_projection_loss(
                qp_result, sampled_nominal, torque_limits, valid, self.hard_pact_qp.cfg,
            )
            if getattr(self, '_recovery_diagnostics_due', False) and not compute_pinn:
                with torch.no_grad():
                    quadratic, _ = recovery_projection_loss(qp_result, sampled_nominal,
                        torque_limits, valid, self.hard_pact_qp.cfg, quadratic=True)
                self._record_actor_loss('recovery_budget/quadratic_weighted',
                    quadratic*self.lambda_projection,
                    (valid.reshape(-1) & qp_result.recovery_mask.reshape(-1)).sum())
            if self.hard_pact_features.post_qp == 'imitation':
                # Full stance/slack values above remain diagnostic-only.
                # Loss/* reports only the actual optimized torque-target terms.
                qp_loss, recovery_loss = detached_torque_imitation(qp_result, sampled_nominal,
                    torque_limits, valid, self.hard_pact_qp.cfg.recovery_projection_weight, components=True)
            self._record_actor_loss('projection_primary', qp_loss,
                (valid.reshape(-1) & qp_result.differentiated_mask.reshape(-1)).sum())
            self._record_actor_loss('projection_recovery', recovery_loss,
                (valid.reshape(-1) & qp_result.recovery_mask.reshape(-1)).sum())
            # Detached, physical full-candidate diagnostics, NOT measured or
            # blended execution errors. Discard invalid/failed rows first.
            with torch.no_grad():
                for owner,accepted in (('projection_primary',qp_result.differentiated_mask),
                                       ('projection_recovery',qp_result.recovery_mask)):
                    mask=valid.reshape(-1).bool() & accepted.reshape(-1).bool()
                    count=mask.sum()
                    correction=(qp_result.tau_safe[mask]-sampled_nominal[mask]).abs()
                    self._record_actor_loss(owner+'/torque_correction_mae_nm',
                        correction.sum()/(count*12).clamp_min(1),count)
                    if owner=='projection_primary':
                        stance=sample_contact_probability.detach()[mask]>=self.hard_pact_qp.cfg.contact_threshold
                        acceleration=(torch.einsum('bfkn,bn->bfk',sampled_mechanics.foot_jacobians[mask],
                            qp_result.qdd[mask])+sampled_mechanics.foot_acceleration_bias[mask])
                        feet=stance.sum()
                        self._record_actor_loss(owner+'/stance_acceleration_error_m_s2',
                            acceleration[stance].norm(dim=-1).sum()/feet.clamp_min(1),feet)
                    else:
                        self._record_actor_loss(owner+'/joint_slack_rad_s2',
                            qp_result.recovery_slack[mask].abs().sum()/(count*12).clamp_min(1),count)
                        if self.hard_pact_qp.cfg.torque_rate_constraint_weight>0:
                            self._record_actor_loss(owner+'/rate_slack_nm',
                                qp_result.recovery_rate_slack[mask].abs().sum()/(count*12).clamp_min(1),count)
            if (self.qp_config.recovery_loss_budget_enabled and not compute_pinn
                    and self.hard_pact_features.projection_loss):
                self._actor_recovery_loss = self.lambda_projection * recovery_loss
            else:
                qp_loss = qp_loss + recovery_loss
            # stopgrad deliberately computes and reports exactly this metric,
            # but neither it nor any QP output participates in optimization.
            if not self.hard_pact_features.projection_loss:
                qp_loss = qp_loss.detach()
            if (
                self.ppo_qp_sampling_logging_enabled
                and differentiate_qp
                and self.hard_pact_features.projection_loss
            ):
                self._qp_sampling_gradient_inputs = (
                    sampled_nominal, sample_grf_world,
                    sample_applied, sample_contact_probability,
                )
                for value in self._qp_sampling_gradient_inputs:
                    if value.requires_grad:
                        value.retain_grad()
            # Log only the newly recomputed sampled solve, whose status can
            # differ from rollout after policy/head parameters update.
            self.last_qp_metrics = dict(qp_result.metrics or {})
            self.last_qp_metrics["qp/minimal/projection_loss"] = (
                qp_loss + recovery_loss if self.qp_config.recovery_loss_budget_enabled
                and not compute_pinn and self.hard_pact_features.projection_loss else qp_loss).detach()
            if self.actor_regularizers.lambda_load > 0 and not self.hard_pact_features.variant_id.startswith('rss_'):
                cfg=self.actor_regularizers
                accepted=qp_result.differentiated_mask | qp_result.recovery_mask
                load_valid=valid.reshape(-1)&accepted
                load_valid &= qp_batch['delayed_action_source_valid'].reshape(-1).bool()
                stance=sample_contact_probability.detach()>=self.hard_pact_qp.cfg.contact_threshold
                ff_gain=qp_batch['control_motor_strength'].detach()*qp_batch['control_feedforward_weight'].detach()
                load_valid &= ((ff_gain!=0).expand(-1,12)|~stance.repeat_interleave(3,dim=-1)).all(-1)
                # Realized ROBOT gravity + applied external loading: distinct
                # contributions. No desired acceleration or passive-spring target.
                # Recompute: contact predictions/geometry may change across epochs.
                gravity=nominal_support_gravity(self.physics_dynamics,sample_q,parameters={
                    'added_base_mass': qp_batch['realized_added_mass'],
                    'base_com_shift': qp_batch['realized_com_shift_body']})
                target_metrics={} if self._actor_regularizer_diagnostics_due else None
                demand,feasible=compensation_demand(sampled_mechanics.foot_jacobians,
                    sampled_mechanics.base_jacobian,qp_batch['total_external_wrench_label_world'].detach(),
                    gravity,stance,cfg,self.hard_pact_qp.cfg.friction_coefficient,
                    diagnostics=target_metrics)
                _,_,physical_ff,_=requested_torque_components(qp_desired_position,
                    qp_feedforward,sample_q[:,7:],sample_v[:,6:],qp_batch)
                # Nominal physical FF before QP; no candidate/PD subtraction.
                load,metrics=load_compensation_loss(physical_ff,demand,torque_limits,
                    stance,load_valid,feasible,cfg)
                if target_metrics is not None:
                    metrics.update(target_metrics)
                self._record_actor_regularizer('load',metrics,
                    metrics['valid_joint_count'],physical_ff.shape[0])
                if differentiate_qp and self.hard_pact_features.projection_loss:
                    self._actor_load_loss=self._actor_only_torque_vjp(
                        cfg.lambda_load*load,qp_feedforward,self.ppo_parameters)
            if self.lambda_qp_velocity_xy>0 or self.lambda_qp_velocity_yaw>0:
                accepted = qp_result.differentiated_mask | qp_result.recovery_mask
                velocity_qdd = qp_result.qdd
                if ((self.qp_config.qp_update_mode == 'curriculum_substeps'
                        and self.qp_config.intervention_extra_strength_enabled) or self.qp_config.execution_correction_clip_enabled):
                    velocity_qdd = qp_result.execution_qdd
                physical_metrics={}
                xy,yaw,count = self.hard_pact_qp.velocity_tracking_losses(
                    velocity_qdd,qp_arguments,valid,accepted,physical_metrics=physical_metrics)
                for name,value in physical_metrics.items():
                    self._record_actor_loss(name+('/error_m_s' if name=='velocity_xy' else '/error_rad_s'),value,count)
                self._record_actor_loss('velocity_xy', xy, count)
                self._record_actor_loss('velocity_yaw', yaw, count)
                self._actor_qp_velocity_loss = self._actor_velocity_objective(
                    xy,yaw,sampled_nominal,differentiate_qp)
                aggregate = self.hard_pact_qp.iteration_diagnostics["ppo"]
                for name,value in (("xy",xy),("yaw",yaw)):
                    aggregate.add_sum("velocity_loss_"+name+"_sum",value.detach()*count)
                aggregate.add_sum("velocity_loss_rows",valid.new_tensor(count,dtype=torch.long))
                aggregate.add_values("lambda_qp_velocity_xy",xy.new_tensor(self.lambda_qp_velocity_xy))
                aggregate.add_values("lambda_qp_velocity_yaw",yaw.new_tensor(self.lambda_qp_velocity_yaw))
                self.last_qp_metrics["qp/minimal/velocity_loss_xy"] = xy.detach()
                self.last_qp_metrics["qp/minimal/velocity_loss_yaw"] = yaw.detach()
            correction = (qp_result.tau_safe - sampled_nominal).detach()
            intervention = correction.abs().amax(dim=-1) > 1.0e-6
            if hasattr(self.hard_pact_qp, "iteration_diagnostics"):
                aggregate = self.hard_pact_qp.iteration_diagnostics["ppo"]
                supervised = valid.reshape(-1) & qp_result.differentiated_mask.reshape(-1)
                aggregate.add_values("projection_loss", projection_per_row.detach(), supervised)
                recovery_supervised = valid.reshape(-1) & qp_result.recovery_mask
                aggregate.add_values("recovery_projection_loss", recovery_per_row.detach(), recovery_supervised)
                aggregate.add_values("intervention_fraction", intervention.float())
            self.last_qp_metrics["qp/minimal/intervention_fraction"] = (
                intervention.float().mean()
            )
            intervention_weights = intervention.to(correction.dtype)
            self.last_qp_metrics[
                "qp/minimal/intervention_torque_correction_rms"
            ] = (
                correction.square().mean(dim=-1).mul(intervention_weights).sum()
                / intervention_weights.sum().clamp_min(1.0)
            ).sqrt()
            audit_ran = differentiate_qp and any(
                key.startswith("full/audit/") for key in qp_result.diagnostics
            )
            if audit_ran:
                # Retain only four compact learned QP inputs, and only on a
                # periodic full audit. This exposes actual autograd routing
                # without retaining additional matrices during normal runs.
                self._qp_full_audit_inputs = {
                    "tau_nom": sampled_nominal,
                    "grf": sample_grf_world,
                    "wrench": sample_applied,
                    "contact": sample_contact_probability,
                }
                for value in self._qp_full_audit_inputs.values():
                    if value.requires_grad:
                        value.retain_grad()
        else:
            self.last_qp_metrics = {}
        # One weighted physics objective enters the existing PCGrad path:
        # L_phys=w_PINN*(lambda_ID*L_ID+lambda_roll*L_roll)
        #        +lambda_proj*L_proj (plus the existing soft ablation term).
        unweighted_pinn_loss = self._unweighted_pinn_loss(
            inverse_loss, rollout_loss, soft_constraint_loss
        )
        self.last_unweighted_pinn_loss = unweighted_pinn_loss.detach()
        self.last_physics_loss_metrics = {
            "physics/loss/inverse": inverse_loss.detach(),
            "physics/loss/rollout": rollout_loss.detach(),
            "physics/loss/soft_constraint": soft_constraint_loss.detach(),
            "physics/loss/pinn_unweighted": self.last_unweighted_pinn_loss,
            # This scalar makes it explicit whether the transition mask—not
            # a disabled objective—is responsible for a zero physics loss.
            "physics/valid_fraction": (
                valid_all.float().mean().detach()
                if compute_pinn and (
                    self.bard_inverse_enabled or self.bard_rollout_enabled
                )
                else zero.detach()
            ),
        }
        return self._combine_bard_losses(
            inverse_loss, rollout_loss,
            qp_loss if self.hard_pact_features.projection_loss else zero,
            soft_constraint_loss,
            pinn_weight=self.pinn_weight,
        )
