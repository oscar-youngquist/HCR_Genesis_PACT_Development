"""Coupled position/torque actor-critic for the standalone B1/Z1 PACT task."""

from __future__ import annotations

from typing import Iterable, Sequence
import math

import torch
import torch.nn as nn
from torch.distributions import Normal
from .module_utils import init_weights
from .b1z1_physics_decoders import B1Z1PhysicsDecoders, decode_context
from rsl_rl.b1z1_tracking_coordinates import EETrackingError

def _activation(name: str) -> nn.Module:
    return {
        "elu": nn.ELU(), "relu": nn.ReLU(), "tanh": nn.Tanh(), "swish": nn.SiLU(),
    }.get(name, nn.ELU())


def _mlp(in_dim: int, widths: Sequence[int], out_dim: int, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for width in widths:
        layers.extend((nn.Linear(last, width), _activation(activation)))
        last = width
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class B1Z1PACTContextEncoder(nn.Module):
    """Shared deterministic history features with a separate stochastic latent."""

    def __init__(self, input_dim: int, latent_dim: int, hidden: Sequence[int], activation: str):
        super().__init__()
        trunk_dim = hidden[-1]
        self.feature_dim = trunk_dim
        
        self.trunk = nn.Sequential(_mlp(input_dim, hidden[:-1], trunk_dim, activation),
                                   _activation(activation))
        # HardPACT: independent feature-width hidden layers before each projection.
        self.mean_hidden = nn.Sequential(nn.Linear(trunk_dim, trunk_dim), _activation(activation))
        self.logvar_hidden = nn.Sequential(nn.Linear(trunk_dim, trunk_dim), _activation(activation))
        self.latent_mean = nn.Linear(trunk_dim, latent_dim)
        self.latent_logvar = nn.Sequential(
            nn.Linear(trunk_dim, latent_dim), nn.Hardtanh(-5.0, 5.0)
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Xavier initialization for shared features and both latent branches."""
        self.trunk.apply(init_weights)
        self.mean_hidden.apply(init_weights)
        self.logvar_hidden.apply(init_weights)
        self.latent_logvar.apply(init_weights)
        self.latent_mean.apply(init_weights)


    def forward(self, history: torch.Tensor, sample: bool = True, latent_noise=None) -> dict[str, torch.Tensor]:
        feature = self.trunk(history)
        mean = self.latent_mean(self.mean_hidden(feature))
        logvar = self.latent_logvar(self.logvar_hidden(feature))
        noise = latent_noise if latent_noise is not None else (torch.randn_like(mean) if sample else torch.zeros_like(mean))
        z = mean + torch.exp(0.5 * logvar) * noise
        return {"mean": mean, "logvar": logvar, "z": z, "latent_noise": noise, "features": feature}

    def forward_inf(self, history: torch.Tensor):
        # Deployment uses the posterior mean; training retains sampled latents.
        return self.forward(history, sample=False)


def prepare_tracking_condition(condition, base_soft_scale=0.10, ee_soft_scale=0.05, frame_dim=6):
    """Oldest-first observation-scaled errors -> soft directions and bounded L1 magnitudes.

    Shared by latent FiLM and concat; detach at collection/replay boundaries, not
    here, so existing FiLM diagnostic derivatives keep their original semantics.
    """
    base, ee = condition.reshape(len(condition), -1, frame_dim).chunk(2, dim=-1)
    base_l1 = base.abs().sum(dim=-1, keepdim=True)
    ee_l1 = ee.abs().sum(dim=-1, keepdim=True)
    return torch.cat((base / (base_l1 + base_soft_scale), ee / (ee_l1 + ee_soft_scale),
                      base_l1.tanh(), ee_l1.tanh()), dim=-1).flatten(1)


class FiLM(nn.Module):
    """Near-identity DreamFLEX-style modulation of the shared actor state."""

    def __init__(self, condition_dim: int, feature_dim: int, hidden_dim: int, activation: str, normalize_dim=None,
                 base_error_soft_scale: float = 0.10, ee_error_soft_scale: float = 0.05, profile_dim: int = 0):
        super().__init__()
        self.normalize_dim = normalize_dim
        if normalize_dim and normalize_dim % 2:
            raise ValueError("FiLM tracking condition must split into base and EE groups")
        self.base_error_soft_scale = float(base_error_soft_scale)
        self.ee_error_soft_scale = float(ee_error_soft_scale)
        if normalize_dim and any(not math.isfinite(s) or s <= 0 for s in
                                 (self.base_error_soft_scale, self.ee_error_soft_scale)):
            raise ValueError("FiLM soft scales must be finite and positive")
        # V02 normalizes base/EE errors independently and appends their two magnitudes.
        network_condition_dim = condition_dim + 2 * (condition_dim // normalize_dim) if normalize_dim else condition_dim
        self.profile_dim = profile_dim
        self.network = _mlp(network_condition_dim + profile_dim, [hidden_dim, hidden_dim], 2 * feature_dim, activation)
        if normalize_dim:
            # Normalize V02 hidden features, not the explicit direction/magnitude inputs.
            self.network.insert(1, nn.LayerNorm(hidden_dim))

        self.network.apply(init_weights)

        final = self.network[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def prepare_condition(self, condition: torch.Tensor) -> torch.Tensor:
        if self.normalize_dim:
            condition = prepare_tracking_condition(condition, self.base_error_soft_scale,
                                                   self.ee_error_soft_scale, self.normalize_dim)
        return condition

    def forward(self, features: torch.Tensor, condition: torch.Tensor, profile=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        condition = self.prepare_condition(condition)
        if self.profile_dim:
            if profile is None or profile.shape != (len(condition), self.profile_dim):
                raise ValueError("Profile-conditioned FiLM requires the current 12 coefficients")
            # Current deployable profile, after tracking preprocessing, not a new history.
            condition = torch.cat((condition, profile.detach()), dim=-1)
        gamma, beta = self.network(condition).chunk(2, dim=-1)
        # gamma=0 and beta=0 are exactly the identity feature transform.
        identity_deviation = gamma.square().mean(dim=-1) + beta.square().mean(dim=-1)
        return features * (1.0 + gamma) + beta, gamma.abs().mean(dim=-1), identity_deviation


class B1Z1PACTDecoder(nn.Module):
    """MLP decoder used for explicit or privileged-state reconstruction."""

    def __init__(self, input_dim: int, output_dim: int, hidden=(128, 256, 128), activation: str = "elu"):
        super().__init__()
        self.network = _mlp(input_dim, hidden, output_dim, activation)
        self.network.apply(init_weights)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.network(condition)


class ActorCriticB1Z1PACT(nn.Module):
    """PACT actor with 17 position and 17 feedforward-torque outputs."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        history_dim: int,
        latent_dim: int = 16,
        actor_layers=(512, 256, 128),
        critic_layers=(1024, 256, 128),
        context_layers=(512, 256, 128),
        explicit_decoder_layers=(128, 128),
        explicit_dim: int = 23,
        film_hidden_dim: int = 64,
        force_decoder_layers=(128, 128),
        grf_decoder_layers=(128, 128),
        grf_torque_scale: float = 100.0,
        activation: str = "elu",
        init_noise_std: float | Sequence[float] = 0.65,
        min_noise_std: float | Sequence[float] = 0.20,
        max_noise_std: float | Sequence[float] = 5.0,
        action_mode: str = "coupled",
        conditioning_mode: str = "film",
        concat_conditioning_version: int = 2,
        film_v02_enabled: bool = False,
        film_history_steps: int = 5,
        film_base_error_soft_scale: float = 0.10,
        film_ee_error_soft_scale: float = 0.05,
        film_profile_conditioning: bool = False,
        film_ee_error_coordinates: str = "spherical",
        film_ee_spherical_scale=(1., 1., 1.),
        film_ee_cartesian_scale=(1., 1., 1.),
    ):
        super().__init__()
        self.num_actions = num_actions
        if action_mode not in ("position", "coupled") or conditioning_mode not in ("none", "concat", "film"):
            raise ValueError("Invalid B1Z1 action or conditioning mode")
        self.action_mode, self.conditioning_mode = action_mode, conditioning_mode
        # Non-FiLM comparators retain their existing input semantics.
        self.ee_tracking_error = EETrackingError(
            film_ee_error_coordinates if conditioning_mode == "film" else "spherical",
            film_ee_spherical_scale, film_ee_cartesian_scale)
        if self.ee_tracking_error.mode == "cartesian":
            self.register_buffer("_film_coordinates_contract", torch.cat((torch.tensor([1.]),
                self.ee_tracking_error.spherical_scale, self.ee_tracking_error.cartesian_scale)))
        if concat_conditioning_version not in (1, 2):
            raise ValueError("concat_conditioning_version must be 2 (matched history) or explicit legacy 1")
        self.concat_conditioning_version = concat_conditioning_version
        self.film_v02_enabled = bool(film_v02_enabled and conditioning_mode == "film")
        self.film_profile_conditioning = bool(film_profile_conditioning)
        if self.film_profile_conditioning and (not self.film_v02_enabled or num_actor_obs != 93):
            raise ValueError("Profile FiLM requires the V02 93-D differential-compliance observation contract")
        if film_history_steps < 1 or int(film_history_steps) != film_history_steps:
            raise ValueError("film_history_steps must be a positive integer")
        self.film_history_steps = int(film_history_steps)
        self.tracking_history_enabled = self.film_v02_enabled or (conditioning_mode == "concat" and concat_conditioning_version == 2)
        self.film_history_dim = self.film_history_steps * 6 if self.tracking_history_enabled else 0
        self.base_error_soft_scale, self.ee_error_soft_scale = float(film_base_error_soft_scale), float(film_ee_error_soft_scale)
        if self.tracking_history_enabled and any(not math.isfinite(s) or s <= 0 for s in
                                                (self.base_error_soft_scale, self.ee_error_soft_scale)):
            raise ValueError("Tracking soft scales must be finite and positive")
        if conditioning_mode == "concat" and concat_conditioning_version == 2:
            # Only the new concat contract adds checkpoint keys; existing FiLM
            # and explicit legacy concat state_dicts keep their exact layout.
            self.register_buffer("_concat_contract", torch.tensor([2, self.film_history_steps]))
        self._film_history = None  # Per-environment episode state, not checkpoint parameters.
        self.context_encoder = B1Z1PACTContextEncoder(history_dim, latent_dim, context_layers, activation)
        # HardPACT: explicit estimates bypass latent sampling and the KL bottleneck.
        self.explicit_decoder = B1Z1PACTDecoder(
            self.context_encoder.feature_dim, 14, hidden=explicit_decoder_layers, activation=activation
        )
        self.physics_decoder = B1Z1PhysicsDecoders(
            latent_dim, force_decoder_layers, grf_decoder_layers, grf_torque_scale,
            type(_activation(activation)),
        )
        # The actor consumes estimated contact probabilities and foot heights;
        # FiLM intentionally receives neither terrain/contact signal.
        actor_input = num_actor_obs + latent_dim + 3 + 3 + 6 + 3 + 4 + 4
        condition_dim = 3 + 3  # Base-velocity and spherical EE-position errors only.
        if conditioning_mode == "concat":
            actor_input += self.film_history_steps * 8 if concat_conditioning_version == 2 else 6 + 3 + condition_dim
        self.actor_trunk = nn.Sequential(_mlp(actor_input, actor_layers[:-1], actor_layers[-1], activation),
                                         _activation(activation))


        # Disturbances remain actor inputs; FiLM sees only command errors.
        self.film = FiLM(self.film_history_dim or condition_dim,
                         latent_dim if self.film_v02_enabled else actor_layers[-1],
                         film_hidden_dim, activation, condition_dim if self.film_v02_enabled else None,
                         film_base_error_soft_scale, film_ee_error_soft_scale,
                         12 if self.film_profile_conditioning else 0) if conditioning_mode == "film" else None

        self.position_head = nn.Linear(actor_layers[-1], num_actions)
        self.torque_head = nn.Linear(actor_layers[-1], num_actions) if action_mode == "coupled" else None
        if self.torque_head is not None:
            nn.init.uniform_(self.torque_head.weight, -1.0e-6, 1.0e-6)
            nn.init.zeros_(self.torque_head.bias)

        self.critic = _mlp(num_critic_obs, critic_layers, 1, activation)

        action_dim = num_actions * (2 if action_mode == "coupled" else 1)
        # Keep the inherited position-head exploration profile, without copying it.
        if action_mode == "position":
            init_noise_std, min_noise_std, max_noise_std = (
                value[:num_actions] if torch.as_tensor(value).ndim else value
                for value in (init_noise_std, min_noise_std, max_noise_std))
        self.std = nn.Parameter(self._std_config_tensor(init_noise_std, action_dim, "init_noise_std"))
        self.register_buffer(
            "_std_clip_lwr",
            self._std_config_tensor(min_noise_std, action_dim, "min_noise_std"),
        )
        self.register_buffer(
            "_std_clip_upr",
            self._std_config_tensor(max_noise_std, action_dim, "max_noise_std"),
        )

        self.distribution: Normal | None = None

        self.last_context: dict[str, torch.Tensor] | None = None
        self.last_position_mean: torch.Tensor | None = None
        self.last_torque_mean: torch.Tensor | None = None

        self.last_film_magnitude: torch.Tensor | None = None
        self.last_film_identity_deviation: torch.Tensor | None = None
        self.last_tracking_error_sq: torch.Tensor | None = None

        Normal.set_default_validate_args = False

    def decode_context(self, context):
        return decode_context(self, context)

    def predict_grf(self, context, nominal_torque):
        return self.physics_decoder.predict_grf(context["z"], context["explicit_condition"], nominal_torque)

    @staticmethod
    def explicit_vector(context: dict[str, torch.Tensor]) -> torch.Tensor:
        """Assemble the normalized semantic explicit state consumed by the actor."""
        return torch.cat((
            context["base_velocity"], context["ee_position"],
            context["base_wrench"], context["ee_force"],
            context["explicit_condition"][:, 6:10], context["foot_height"],
        ), dim=-1)

    @staticmethod
    def _std_config_tensor(value, action_dim: int, name: str) -> torch.Tensor:
        """Expand a scalar or validate a per-action exploration profile."""
        tensor = torch.as_tensor(value, dtype=torch.float)
        if tensor.ndim == 0:
            return tensor.repeat(action_dim)
        if tensor.ndim != 1 or tensor.numel() != action_dim:
            raise ValueError(
                f"{name} must be a scalar or a flat list of {action_dim} values; "
                f"got shape {tuple(tensor.shape)}"
            )
        return tensor.clone()

    def _actor_inputs(
        self,
        obs: torch.Tensor,
        actor_context: dict[str, torch.Tensor],
        film_context: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build predicted actor input and independently conditioned FiLM input."""
        film_context = actor_context if film_context is None else film_context
        # Actor observation ends with [vx, vy, yaw_rate, radius, pitch, yaw].
        command = obs[:, -6:]
        # Both terms are component-wise normalized as [vx*lin, vy*lin,
        # yaw_rate*ang], so FiLM never compares unlike physical scales.
        base_error = command[:, :3] - film_context["base_velocity"].detach()
        # Command and prediction share UniFP's scaled spherical representation.
        ee_error = self.ee_tracking_error(command[:, 3:6], film_context["ee_position"].detach())
        # Retain the six-dimensional tracking error used by FiLM so PPO can
        # regularize modulation strength as a function of tracking quality.
        self.last_tracking_error_sq = torch.cat((base_error, ee_error), dim=-1).square().mean(dim=-1)
        contact_probability = actor_context["explicit_condition"][:, 6:10].detach()
        actor_input = torch.cat(
            (
                obs, actor_context["z"], actor_context["base_velocity"], actor_context["ee_position"],
                actor_context["base_wrench"], actor_context["ee_force"],
                contact_probability, actor_context["foot_height"],
            ),
            dim=-1,
        )
        film_condition = torch.cat((base_error, ee_error), dim=-1)
        return actor_input, film_condition

    def actor_forward(
        self,
        obs: torch.Tensor,
        actor_context: dict[str, torch.Tensor],
        film_context: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        actor_input, film_condition = self._actor_inputs(obs, actor_context, film_context)
        if self.film_v02_enabled:
            # Only the policy sees modulated z; never mutate decoder/auxiliary context.
            history = actor_context["film_tracking_history"].detach()
            z, magnitude, identity_deviation = self.film(actor_context["z"], history,
                obs[:, -18:-6] if self.film_profile_conditioning else None)
            actor_input, _ = self._actor_inputs(obs, {**actor_context, "z": z}, film_context)
        if self.conditioning_mode == "concat":
            if self.concat_conditioning_version == 2:
                condition = prepare_tracking_condition(actor_context["film_tracking_history"].detach(),
                    self.base_error_soft_scale, self.ee_error_soft_scale)
                actor_input = torch.cat((actor_input, condition), dim=-1)
            else:
                condition_context = actor_context if film_context is None else film_context
                actor_input = torch.cat((actor_input, condition_context["base_wrench"].detach(),
                                        condition_context["ee_force"].detach(), film_condition.detach()), dim=-1)
        features = self.actor_trunk(actor_input)
        if self.conditioning_mode == "film" and not self.film_v02_enabled:
            features, magnitude, identity_deviation = self.film(features, film_condition)
        elif self.conditioning_mode != "film":
            magnitude = identity_deviation = features.new_zeros(len(features))
        self.last_film_magnitude = magnitude
        self.last_film_identity_deviation = identity_deviation
        position = self.position_head(features)
        return position, self.torque_head(features) if self.torque_head is not None else torch.zeros_like(position)

    def update_distribution(
        self,
        obs: torch.Tensor,
        history: torch.Tensor,
        sample_context: bool = True,
        latent_noise=None,
        detach_context=False,
        film_tracking_history=None,
        advance_film_history=False,
    ) -> None:
        context = self.decode_context(self.context_encoder(history, sample=sample_context, latent_noise=latent_noise))
        if detach_context:
            # PPO cannot train auxiliary modules through actor conditioning.
            context = {name: value.detach() for name, value in context.items()}
        self._condition_history(obs, context, film_tracking_history, advance_film_history)
        # Boot masking is intentionally disabled: training and deployment
        # always condition on latent z and every predicted explicit output.
        position, torque = self.actor_forward(obs, context, context)
        self.last_position_mean = position
        self.last_torque_mean = torque
        mean = torch.cat((position, torque), dim=-1) if self.action_mode == "coupled" else position
        self.std.data.copy_(
            torch.maximum(torch.minimum(self.std.data, self._std_clip_upr), self._std_clip_lwr)
        )
        self.distribution = Normal(mean, mean * 0.0 + self.std)
        self.last_context = context

    def act(
        self, obs: torch.Tensor, history: torch.Tensor,
    ) -> torch.Tensor:
        # PPO stores this latent draw and replays it when reconstructing likelihoods.
        self.update_distribution(obs, history, sample_context=True, advance_film_history=True)
        return self.distribution.sample()

    def act_inference(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        context = self.decode_context(self.context_encoder.forward_inf(history))
        self._condition_history(obs, context, None, True)
        position, torque = self.actor_forward(obs, context, context)
        self.last_position_mean = position
        self.last_torque_mean = torque
        self.last_context = context
        actions = torch.cat((position, torque), dim=-1) if self.action_mode == "coupled" else position
        return actions

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs)

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def _condition_history(self, obs, context, stored, advance):
        if not self.tracking_history_enabled:
            return
        if stored is None:
            if not advance:
                raise ValueError("Tracking-conditioned PPO reconstruction requires stored film_tracking_history")
            # Oldest -> newest; missing pre-reset samples are zero, not another episode.
            error = self._actor_inputs(obs, context)[1].detach()
            with torch.inference_mode(False):
                shape = (len(obs), self.film_history_steps, error.shape[-1])
                if self._film_history is None or self._film_history.shape != shape:
                    self._film_history = torch.zeros(shape, device=obs.device, dtype=obs.dtype)
                self._film_history = torch.cat((self._film_history[:, 1:], error[:, None]), 1).detach().clone()
            stored = self._film_history.flatten(1).clone()
        if stored.shape != (len(obs), self.film_history_dim):
            raise ValueError("Invalid FiLM tracking-history shape")
        context["film_tracking_history"] = stored.detach()

    def reset(self, dones=None) -> None:
        if self._film_history is not None:
            if dones is None:
                self._film_history = None
            else:
                self._film_history[dones.flatten().bool()] = 0

    def load_state_dict(self, state_dict, strict=True, assign=False):
        saved_coordinates = state_dict.get("_film_coordinates_contract")
        expected_coordinates = getattr(self, "_film_coordinates_contract", None)
        if ((saved_coordinates is None) != (expected_coordinates is None) or
                (saved_coordinates is not None and not torch.equal(saved_coordinates.cpu(), expected_coordinates.cpu()))):
            raise ValueError("Incompatible FiLM EE coordinates/scales; legacy checkpoints are spherical. "
                             "Cartesian conditioning requires a matched checkpoint or fresh training.")
        if self.conditioning_mode == "concat":
            saved = state_dict.get("_concat_contract")
            expected = getattr(self, "_concat_contract", None)
            if ((saved is None) != (expected is None) or
                    (saved is not None and not torch.equal(saved.cpu(), expected.cpu()))):
                raise ValueError("Incompatible concat conditioning contract: corrected #5 requires fresh training. "
                                 "For old checkpoints explicitly set policy.concat_conditioning_version=1 "
                                 "(legacy loading only), retaining the original observation contract.")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def get_optim_groups(self, weight_decay: float = 1e-6, strong_decay: float = 1e-1):
        """Return disjoint AdamW groups for this B1/Z1 actor-critic.

        The legacy PACT implementation recognized actor tensors by an ``act``
        substring. This model instead names them ``actor_trunk``, ``film``,
        ``position_head``, and ``torque_head``. Group by the real top-level
        ownership so callers can safely reuse the encoder groups in a shared
        context/decoder optimizer.
        """
        groups = {
            "actor": [], "actor_no_decay": [], "film": [],
            "critic": [], "critic_no_decay": [],
            "encoder": [], "encoder_no_decay": [],
        }
        for name, parameter in self.named_parameters():
            if name.startswith(("context_encoder.", "explicit_decoder.", "physics_decoder.")):
                owner = "encoder"
            elif name.startswith("critic."):
                owner = "critic"
            else:
                owner = "actor"
            # Do not decay biases or the learned Gaussian exploration scale.
            if name == "std":
                groups[f"{owner}_no_decay"].append(parameter)
            elif name.startswith("film."):
                groups["film"].append(parameter)
            else:
                groups[owner].append(parameter)

        def group(parameters, decay, name):
            return {"params": parameters, "weight_decay": decay, "name": name}

        actor_groups = [
            group(groups["actor"], weight_decay, "actor"),
            group(groups["film"], weight_decay, "film"),
            group(groups["critic"], weight_decay, "critic"),
            group(groups["actor_no_decay"] + groups["critic_no_decay"], 0.0, "actor_critic_no_decay"),
        ]
        encoder_groups = [
            group(groups["encoder"], weight_decay, "encoder"),
            group(groups["encoder_no_decay"], 0.0, "encoder_no_decay"),
        ]
        # Empty groups confuse some PyTorch versions and indicate no missing
        # parameters only when they are filtered here, not silently ignored.
        return [item for item in actor_groups if item["params"]], [item for item in encoder_groups if item["params"]]
