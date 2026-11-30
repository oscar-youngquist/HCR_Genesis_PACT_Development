"""BR III-B/D MLPs. No inheritance from HardPACT, VAE, or physics heads.

o: 45 = omega_B(3), gravity_B(3), command_B(3), q(12), dq(12), previous action(12).
s: o plus linear velocity, configured terrain heights, torques, accelerations, foot forces.
p: declared realized randomization fields. Widths come from the versioned schema.
load: [CoM position_B(3) m, relative velocity_B(3) m/s, mass(1) kg], no friction.
The critic sees s,p,load truth and the phase's latent. Actors NEVER receive load truth.
"""
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from rsl_rl.beyond_robustness_config import BeyondRobustnessConfig, PHASES
from .hard_pact_action_std import initialize_action_std
from .br_input_transform import BRInputTransform
from rsl_rl.br_training.network_contracts import finite


class ReplayNormal(Normal):
    def log_prob(self,value):
        # Sum log likelihood in float64 to avoid float32 reduction noise across
        # collection/replay batch sizes. Sampling and network weights stay float32.
        return Normal(self.loc.double(),self.scale.double()).log_prob(value.double())


def _mlp(width, hidden, output):
    layers = []
    for size in hidden:
        layers.extend((nn.Linear(width, size), nn.ELU()))
        width = size
    return nn.Sequential(*layers, nn.Linear(width, output))


class ActorCriticBeyondRobustness(nn.Module):
    is_recurrent = False
    latent_dim, load_dim, num_actions = 32, 7, 12

    def __init__(self, config=None):
        super().__init__()
        self.config = config or BeyondRobustnessConfig()
        self.schema = self.config.input_schema
        self.observation_dim = self.schema.observation_dim
        self.state_dim, self.parameter_dim = self.schema.state_dim, self.schema.parameter_dim
        self.history_dim = self.observation_dim * self.config.history_length
        self.transform = BRInputTransform(self.schema,self.config.input_transform)
        hidden = (512, 256, 128)
        self.privileged_encoder = _mlp(self.state_dim + self.parameter_dim, hidden, 32)
        self.history_encoder = _mlp(self.history_dim, hidden, 32)
        self.load_estimator = _mlp(self.history_dim, (512, 256, 64), 7)
        self.actor = _mlp(self.observation_dim + self.latent_dim + self.load_dim, hidden, self.num_actions)
        self.critic = _mlp(self.schema.privileged_dim + self.latent_dim + self.load_dim, hidden, 1)
        initialize_action_std(self, 12, self.config.init_noise_std,
                              self.config.min_noise_std, self.config.max_noise_std)

    def teacher_latent(self, state, parameters):
        return F.normalize(self.privileged_encoder(torch.cat((self.transform.state(state), self.transform.parameters_input(parameters)), -1)), dim=-1)

    def latent(self, history, phase, state=None, parameters=None, history_valid=None):
        if phase not in PHASES:
            raise ValueError(f"Unknown training_phase {phase!r}")
        if phase == "teacher_student":
            if state is None or parameters is None:
                raise ValueError("Teacher mode requires s_t and p_t")
            return self.teacher_latent(state, parameters)
        # Only the teacher is normalized explicitly in the paper. Student learns its scale.
        return self.history_encoder(self.transform.history(history,history_valid))

    def distribution(self, observations, history, phase, state=None, parameters=None, latent=None, history_valid=None):
        z = self.latent(history, phase, state, parameters,history_valid) if latent is None else latent
        # Supervised estimator ownership: PPO may adapt to its estimates, not train it.
        with torch.no_grad():
            load = self.estimate_load(history,history_valid)
        mean = self.actor(finite(torch.cat((self.transform.observations(observations), z, self.transform.load(load)), -1),"actor input"))
        finite(mean,"policy mean"); finite(self.std,"policy std")
        std = self.std.clamp(min=self._std_clip_lwr, max=self._std_clip_upr)
        return ReplayNormal(mean, std.expand_as(mean))

    def evaluate(self, state, parameters, load_labels, latent):
        return finite(self.critic(finite(torch.cat((self.transform.state(state), self.transform.parameters_input(parameters),
            self.transform.load(load_labels), latent.detach()), -1),"critic input")),"critic value")

    def evaluate_batch(self, batch, phase):
        z = self.latent(batch["history"], phase, batch["state"], batch["parameters"],batch.get("history_valid"))
        dist = self.distribution(batch["observations"], batch["history"], phase, latent=z,history_valid=batch.get("history_valid"))
        value = self.evaluate(batch["state"], batch["parameters"], batch["load_labels"], z)
        return dist, value

    @torch.no_grad()
    def act_inference(self, observations, history, history_valid=None):
        """Deployable deterministic student: no privileged/load-label arguments or caches."""
        return self.distribution(observations, history, "student_reinforcement",history_valid=history_valid).mean

    def estimate_load(self,history,history_valid=None):
        return finite(self.load_estimator(self.transform.history(history,history_valid)),"estimated physical load")

    def input_contract(self):
        """Versioned semantic boundary, independent of simulator and learning phase.

        The schema declares scalar packing instead of borrowing a HardPACT vector.
        History includes the current frame,
        resolving the paper's ambiguous inclusive H notation explicitly.
        """
        return dict(schema=self.schema.contract(),input_transform=self.config.input_transform,
                    critic_latent="detached",gradient_contract_version=1,
                    history_length=self.config.history_length, history_order="oldest_to_current_zero_reset_padding",
                    actor_load="estimated_detached", critic_load="ground_truth",
                    latent_dim=32, teacher_latent_normalized=True, student_latent_normalized=False,
                    action_dim=12, action_type="gaussian_position", likelihood="raw_sample")
