"""Stateless TorchScript boundary: no simulator, BARD or solver import."""
import copy
import torch
from torch import Tensor, nn


class Policy(nn.Module):
    def __init__(self, actor, env):
        super().__init__()
        c = actor.context_encoder
        self.features = nn.Sequential(copy.deepcopy(c.ce_in), copy.deepcopy(c.activation),
            copy.deepcopy(c.ce_h1), copy.deepcopy(c.activation), copy.deepcopy(c.ce_h2), copy.deepcopy(c.activation))
        self.mean = nn.Sequential(copy.deepcopy(c.ce_latmean_h), copy.deepcopy(c.activation), copy.deepcopy(c.ce_out_mean))
        for name, module in [('explicit', actor.explicit_estimator.network),
            ('trunk', actor.act_trunk), ('position', actor.act_pos_out), ('feedforward', actor.act_tau_out),
            ('grf', actor.physics_estimator.grf_head), ('wrench', actor.physics_estimator.wrench_head)]:
            setattr(self, name, copy.deepcopy(module))
        for name, value in [('grf_scale', actor.physics_estimator.grf_scale_n),
            ('wrench_scale', actor.physics_estimator.wrench_scale), ('wrench_clip', actor.physics_estimator.wrench_qp_clip)]:
            self.register_buffer(name, value.detach().clone())
        self.register_buffer('default_q', torch.tensor([env['init_state']['default_joint_angles'][n] for n in env['asset']['dof_names']]))
        self.obs_dim = int(env['env']['num_observations'])
        self.history_dim = self.obs_dim * int(env['env']['num_obs_hist'])
        self.epsilon = float(actor.explicit_estimator.contact_epsilon)
        self.clip_obs = float(env['normalization']['clip_observations'])
        self.clip_actions = float(env['normalization']['clip_actions'])
        self.position_scale = float(env['control']['action_scale'])
        self.torque_scale = float(env['control']['torque_scale'])
        s = env['normalization']['obs_scales']
        self.lin_scale, self.ang_scale = float(s['lin_vel']), float(s['ang_vel'])
        self.q_scale, self.v_scale = float(s['dof_pos']), float(s['dof_vel'])

    def forward(self, obs: Tensor, history: Tensor):
        torch._assert(obs.dim() == 2 and obs.size(1) == self.obs_dim, 'invalid observation width')
        torch._assert(history.dim() == 2 and history.size(1) == self.history_dim, 'invalid history width')
        feature = self.features(history)
        latent = self.mean(feature)
        raw = self.explicit(feature)
        explicit = torch.cat((raw[:, :3], self.epsilon + (1 - 2*self.epsilon)*raw[:, 3:7].sigmoid(), raw[:, 7:]), -1)
        h = self.trunk(torch.cat((obs, latent, explicit), -1))
        return torch.cat((self.position(h), self.feedforward(h)), -1), latent, explicit

    @torch.jit.export
    def physics(self, latent: Tensor, explicit: Tensor, previous_executed_total_nm: Tensor, current_nominal_total_nm: Tensor):
        inputs = torch.cat((latent, explicit.detach(), previous_executed_total_nm.detach()), -1)
        grf = self.grf(torch.cat((inputs, current_nominal_total_nm.detach()), -1)) * self.grf_scale
        raw_wrench = self.wrench(inputs) * self.wrench_scale
        qp_wrench = torch.nan_to_num(raw_wrench).clamp(-self.wrench_clip, self.wrench_clip)
        return grf.reshape(-1, 4, 3), raw_wrench, qp_wrench

    @torch.jit.export
    def observation(self, command: Tensor, gravity_body: Tensor, omega_body: Tensor,
                    q: Tensor, v: Tensor, previous_issued_action: Tensor):
        raw = torch.cat((command[:, :2]*self.lin_scale, command[:, 2:3]*self.ang_scale,
            gravity_body, omega_body*self.ang_scale, (q-self.default_q)*self.q_scale,
            v*self.v_scale, previous_issued_action), -1)
        return raw.clamp(-self.clip_obs, self.clip_obs), raw

    @torch.jit.export
    def append_history(self, history: Tensor, raw_observation: Tensor):
        return torch.cat((history[:, self.obs_dim:], raw_observation), -1)

    @torch.jit.export
    def world_inputs(self, quaternion_xyzw: Tensor, grf_yaw: Tensor, wrench_yaw: Tensor):
        q=quaternion_xyzw
        yaw=torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1].square()+q[:,2].square()))
        values=torch.cat((grf_yaw,wrench_yaw.reshape(-1,2,3)),1)
        c,s=yaw.cos()[:,None],yaw.sin()[:,None]
        result=torch.stack((c*values[:,:,0]-s*values[:,:,1],s*values[:,:,0]+c*values[:,:,1],values[:,:,2]),-1)
        return result[:,:4],result[:,4:].reshape(-1,6)

    @torch.jit.export
    def height_state(self, explicit: Tensor, quaternion_xyzw: Tensor):
        v=explicit[:,:3]/self.lin_scale
        q=quaternion_xyzw
        cross=2*torch.cross(q[:,:3],v,dim=-1)
        world=v+q[:,3:]*cross+torch.cross(q[:,:3],cross,dim=-1)
        return explicit[:,11:12],world

    @torch.jit.export
    def action_commands(self, action: Tensor):
        clipped = action.clamp(-self.clip_actions, self.clip_actions)
        return clipped, self.default_q + self.position_scale*clipped[:, :12], self.torque_scale*clipped[:, 12:]

    @torch.jit.export
    def nominal(self, target: Tensor, ff: Tensor, q: Tensor, v: Tensor,
                kp: Tensor, kd: Tensor, motor: Tensor, feedback_weight: Tensor,
                feedforward_weight: Tensor, limits: Tensor):
        pd = motor*feedback_weight*(kp*(target-q)-kd*v)
        requested = pd + motor*feedforward_weight*ff
        return pd, requested, requested.clamp(-limits, limits)

    @torch.jit.export
    def execution(self, base: Tensor, candidate_or_fallback: Tensor, accepted: Tensor,
                  alpha: Tensor, caps: Tensor, limits: Tensor):
        changed = (base + (alpha.reshape(-1, 1)*(candidate_or_fallback-base)).clamp(-caps, caps)).clamp(-limits, limits)
        return torch.where(accepted.reshape(-1, 1), changed, candidate_or_fallback)

    @torch.jit.export
    def feedforward_command(self, selected: Tensor, physical_pd: Tensor, motor: Tensor, ff_weight: Tensor):
        gain = motor*ff_weight
        available = gain != 0
        physical = selected-physical_pd
        command = torch.where(available, physical/torch.where(available, gain, torch.ones_like(gain)), torch.zeros_like(gain))
        return command, physical, available
