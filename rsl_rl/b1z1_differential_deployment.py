"""Tensor-only differential-compliance PILOT inference; no simulator imports.

The neural core is traced. The checked adapter is scripted so reset/validation
branches remain live. All temporal state belongs to the caller.
"""
from copy import deepcopy

import torch
from torch import nn


class DifferentialPACTCore(nn.Module):
    def __init__(self, actor, settings):
        super().__init__()
        for name, source in {
            'encoder': actor.context_encoder.trunk,
            'mean_hidden': actor.context_encoder.mean_hidden,
            'mean': actor.context_encoder.latent_mean,
            'explicit': actor.explicit_decoder.network,
            'force': actor.physics_decoder.force,
            'film': actor.film.network,
            'actor': actor.actor_trunk,
            'position': actor.position_head,
            'torque': actor.torque_head,
        }.items():
            setattr(self, name, deepcopy(source))
        self.base_soft = float(settings['base_soft'])
        self.ee_soft = float(settings['ee_soft'])
        self.clip_obs = float(settings['clip_obs'])
        self.ee_tracking_error = deepcopy(actor.ee_tracking_error)
        self.profile_conditioning = actor.film_profile_conditioning

    def forward(self, obs, history, tracking_history):
        obs = obs.clamp(-self.clip_obs, self.clip_obs)
        features = self.encoder(history)
        z = self.mean(self.mean_hidden(features))
        raw = self.explicit(features)
        explicit = torch.cat((raw[:, :6], .01 + .98*raw[:, 6:10].sigmoid(), raw[:, 10:14]), -1)
        forces = self.force(torch.cat((z, explicit), -1))
        error = torch.cat((obs[:, -6:-3] - explicit[:, :3],
                           self.ee_tracking_error(obs[:, -3:], explicit[:, 3:6])), -1)
        updated = torch.cat((tracking_history[:, 1:], error.unsqueeze(1)), 1)
        base, ee = updated[:, :, :3], updated[:, :, 3:]
        bm, em = base.abs().sum(-1, keepdim=True), ee.abs().sum(-1, keepdim=True)
        condition = torch.cat((base/(bm+self.base_soft), ee/(em+self.ee_soft),
                               bm.tanh(), em.tanh()), -1).flatten(1)
        if self.profile_conditioning:
            condition = torch.cat((condition, obs[:, -18:-6]), -1)
        gamma, beta = self.film(condition).chunk(2, -1)
        inputs = torch.cat((obs, z*(1+gamma)+beta, explicit[:, :6], forces, explicit[:, 6:]), -1)
        features = self.actor(inputs)
        return torch.cat((self.position(features), self.torque(features)), -1), updated, z, explicit, forces


class DifferentialPACTDeployment(nn.Module):
    def __init__(self, traced_core, settings):
        super().__init__()
        self.core = traced_core
        for name in ('clip_action', 'position_scale', 'angular_scale', 'q_scale', 'qd_scale', 'dt', 'cycle'):
            setattr(self, name, float(settings[name]))
        for name in ('q_default', 'kp', 'kd', 'ff_scale', 'command_scale'):
            self.register_buffer(name, torch.tensor(settings[name], dtype=torch.float32))

    def forward(self, obs: torch.Tensor, history: torch.Tensor, tracking_history: torch.Tensor):
        """Low-level API: history already includes current observation; no history append."""
        n = obs.size(0)
        torch._assert(obs.dim() == 2 and obs.size(1) == 93, 'Expected observation [N,93]')
        torch._assert(history.dim() == 2 and history.size(0) == n and history.size(1) == 2976, 'Expected history [N,2976]')
        torch._assert(tracking_history.dim() == 3 and tracking_history.size(0) == n and tracking_history.size(1) == 5 and tracking_history.size(2) == 6, 'Expected previous FiLM errors [N,5,6]')
        torch._assert(bool(torch.isfinite(obs).all()) and bool(torch.isfinite(history).all()) and bool(torch.isfinite(tracking_history).all()), 'Nonfinite policy input')
        torch._assert(bool(((obs[:,75:87] >= 0) & (obs[:,75:87] <= 1)).all()), 'Profiles must be in [0,1]')
        return self.core(obs, history, tracking_history)

    @torch.jit.export
    def initial_state(self, batch_size: int):
        return (self.q_default.new_zeros((batch_size, 2976)),
                self.q_default.new_zeros((batch_size, 5, 6)),
                self.q_default.new_zeros((batch_size, 34)))

    @torch.jit.export
    def build_observation(self, roll_pitch: torch.Tensor, omega_body: torch.Tensor,
                          q: torch.Tensor, qd: torch.Tensor, phase: torch.Tensor,
                          previous_issued_action: torch.Tensor, profiles: torch.Tensor,
                          commands: torch.Tensor):
        """SI inputs; nominal spherical EE commands, never accepted compliant targets."""
        n = q.size(0)
        torch._assert(q.dim() == 2 and q.size(1) == 19 and qd.size() == q.size(), 'Use all 19 joints in metadata order')
        torch._assert(roll_pitch.dim() == 2 and roll_pitch.size(0) == n and roll_pitch.size(1) == 2, 'Expected roll/pitch [N,2]')
        torch._assert(omega_body.dim() == 2 and omega_body.size(0) == n and omega_body.size(1) == 3, 'Expected body angular velocity [N,3]')
        torch._assert(commands.dim() == 2 and commands.size(0) == n and commands.size(1) == 6, 'Expected nominal commands [N,6]')
        torch._assert(profiles.dim() == 2 and profiles.size(0) == n and profiles.size(1) == 12, 'Expected EE/base signed profiles [N,12]')
        torch._assert(previous_issued_action.dim() == 2 and previous_issued_action.size(0) == n and previous_issued_action.size(1) == 34, 'Expected previous issued action [N,34]')
        torch._assert(phase.dim() == 1 and phase.size(0) == n, 'Expected phase [N]')
        angle = phase.unsqueeze(-1) * (2*torch.pi)
        return torch.cat((roll_pitch, omega_body*self.angular_scale,
            (q[:, :17]-self.q_default[:17])*self.q_scale, qd[:, :17]*self.qd_scale,
            angle.sin(), angle.cos(), previous_issued_action, profiles, commands*self.command_scale), -1)

    @torch.jit.export
    def step(self, observation: torch.Tensor, history: torch.Tensor,
             tracking_history: torch.Tensor, is_init: torch.Tensor):
        """ONE call per control boundary; observation contains zero previous action on reset."""
        torch._assert(is_init.dim() == 1 and is_init.size(0) == observation.size(0) and is_init.dtype == torch.bool, 'Expected bool reset mask [N]')
        reset = is_init.unsqueeze(-1)
        history = torch.where(reset, torch.zeros_like(history), history)
        tracking_history = torch.where(reset.unsqueeze(-1), torch.zeros_like(tracking_history), tracking_history)
        # Native FIFO contains pre-clipped observations, including the current frame.
        history = torch.cat((history[:, 93:], observation), -1)
        raw, tracking, z, explicit, forces = self.forward(observation, history, tracking_history)
        torch._assert(bool(torch.isfinite(raw).all()), 'Nonfinite policy action')
        issued = raw.clamp(-self.clip_action, self.clip_action)
        target, ff = self.action_targets(issued)
        return raw, issued, target, ff, history, tracking, z, explicit, forces

    @torch.jit.export
    def advance_phase(self, phase: torch.Tensor, is_init: torch.Tensor):
        """Call after each completed 20 ms interval, including standing; reset to zero."""
        return torch.where(is_init, torch.zeros_like(phase), torch.remainder(phase+self.dt/self.cycle, 1.))

    @torch.jit.export
    def action_targets(self, issued: torch.Tensor):
        torch._assert(issued.dim() == 2 and issued.size(1) == 34, 'Expected 17 position + 17 feedforward actions')
        issued = issued.clamp(-self.clip_action, self.clip_action)
        zeros = issued.new_zeros((issued.size(0), 2))
        return (self.q_default + torch.cat((issued[:, :17]*self.position_scale, zeros), -1),
                torch.cat((issued[:, 17:]*self.ff_scale, zeros), -1))

    @torch.jit.export
    def apply_delay(self, issued: torch.Tensor, queue: torch.Tensor,
                    delay_steps: torch.Tensor, is_init: torch.Tensor):
        """Optional newest-first issued-action FIFO; no synthetic delay is enabled by default."""
        torch._assert(queue.dim() == 3 and queue.size(2) == 34, 'Expected action FIFO [N,L,34]')
        torch._assert(bool((delay_steps >= 0).all()) and bool((delay_steps < queue.size(1)).all()), 'Delay outside queue')
        queue = torch.where(is_init.reshape(-1, 1, 1), torch.zeros_like(queue), queue)
        queue = torch.cat((issued.unsqueeze(1), queue[:, :-1]), 1)
        return queue.gather(1, delay_steps.reshape(-1, 1, 1).expand(-1, 1, 34)).squeeze(1), queue

    @torch.jit.export
    def controller(self, executed_action: torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
                   kp_scale: torch.Tensor, kd_scale: torch.Tensor, motor_strength: torch.Tensor,
                   feedback_weight: torch.Tensor, feedforward_weight: torch.Tensor,
                   execution_limits: torch.Tensor):
        """PD and FF are requested contributions; only their SUM is clipped to supplied limits."""
        torch._assert(bool((execution_limits >= 0).all()) and bool(torch.isfinite(execution_limits).all()), 'Finite nonnegative execution limits required')
        target, ff = self.action_targets(executed_action)
        pd = (self.kp*kp_scale*(target-q)-self.kd*kd_scale*qd)*feedback_weight*motor_strength
        ff = ff*feedforward_weight*motor_strength
        requested = pd+ff
        return pd, ff, requested, torch.maximum(torch.minimum(requested, execution_limits), -execution_limits)
