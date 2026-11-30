"""BR-owned simulator-neutral operations, copied from the audited Go2 helpers. Callers supply explicit state attributes.

Copies retain audited formulas; no changes to HardPACT or its ablations.
"""
import math
import torch
import numpy as np
from legged_gym.utils.math_utils import *

class LocomotionServices:
    """BR task interface: cfg, simulator, commands/command_ranges, device,
    num_actions, init_done, dt/max_episode_length_s, forward_vec, iteration and
    domain_rand_curriculum. Reset methods write through simulator.reset_*;
    curriculum methods publish ranges, never model/optimizer or payload bodies.
    Persistent-wrench methods retain the disabled legacy call contract only.
    """
    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        if getattr(self,"curricula_frozen",False): return
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        distance = torch.norm(
            self.simulator.base_pos[env_ids, :2] - self.simulator.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terains
        move_up = distance > self.simulator._terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        added_mass = self.simulator._added_base_mass[env_ids].view(-1)
        total_mass = self.simulator._robot_mass + torch.clamp(added_mass, min=0.0)
        scales = self.simulator._robot_mass / total_mass

        # Masses below the DreamWaQ threshold are not scaled.
        dream_idx = added_mass <= 2.0
        scales = torch.where(dream_idx, torch.ones_like(scales), scales) * 2.0
        scales = torch.clamp(scales, max=1.0)

        move_down = (distance < scales * torch.norm(
            self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up

        # Optional HardPACT promotion gate, after unchanged demotion logic.
        if hasattr(self, "_filter_terrain_move_up"):
            move_up = self._filter_terrain_move_up(move_up)
        self.simulator.update_terrain_curriculum(env_ids, move_up, move_down)
    def _reset_dofs(self, env_ids):
        dof_pos = torch.zeros((len(env_ids), self.num_actions), dtype=torch.float, 
                              device=self.device, requires_grad=False)
        dof_vel = torch.zeros((len(env_ids), self.num_actions), dtype=torch.float, 
                              device=self.device, requires_grad=False)
        dof_pos[:, :] = self.simulator.default_dof_pos[:] + \
            torch_rand_float(-0.3, 0.3, (len(env_ids), self.num_actions), self.device)        

        self.simulator.reset_dofs(env_ids, dof_pos, dof_vel)
    def _reset_root_states(self, env_ids):
        # base pos
        if self.simulator.custom_origins:
            base_pos = self.simulator.base_init_pos.reshape(1, -1).repeat(len(env_ids), 1)
            base_pos += self.simulator.env_origins[env_ids]
            base_pos[:, :2] += torch_rand_float(-0.5, 0.5, (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            base_pos = self.simulator.base_init_pos.reshape(1, -1).repeat(len(env_ids), 1)
            base_pos += self.simulator.env_origins[env_ids]
        # base quat
        base_quat = self.simulator.base_init_quat.reshape(1, -1).repeat(len(env_ids), 1)
        # base lin vel
        base_lin_vel = torch_rand_float(-0.5, 0.5, (len(env_ids), 3), self.device)
        # base ang vel
        base_ang_vel = torch_rand_float(-0.5, 0.5, (len(env_ids), 3), self.device)
        
        self.simulator.reset_root_states(env_ids, base_pos, base_quat, base_lin_vel, base_ang_vel)
    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids),1), self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids),1), self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        
        # set small commands to zero
        self.commands[env_ids, :3] *= (torch.norm(
            self.commands[env_ids, :3], dim=1) > 0.2).unsqueeze(1)
    def _filter_terrain_move_up(self, move_up):
        """Delay promotions only; retain the legacy demotion decision.

        The runner supplies the absolute iteration before rollout collection,
        including after resume. Initial resets default to iteration zero.
        This is deliberately independent of domain-randomization scheduling.
        """
        delay = int(self.cfg.terrain.curriculum_upward_delay_iterations)
        if delay < 0:
            raise ValueError("curriculum_upward_delay_iterations must be nonnegative")
        if getattr(self, "_terrain_curriculum_iteration", 0) < delay:
            return torch.zeros_like(move_up)
        return move_up
    def _apply_domain_rand_curriculum_state(self):
        """Publish neutral effective ranges to the backend's reset samplers."""
        ranges = self.domain_rand_curriculum.effective_ranges()
        sim = self.simulator
        notify = getattr(sim, "set_reset_randomization_ranges", None)
        if notify is not None:
            notify(ranges)
        sim.domain_rand_joint_dynamics_progress = self.domain_rand_curriculum.progress["joint_dynamics"]
        sim.domain_rand_mass_com_progress = self.domain_rand_curriculum.progress["mass_com"]
        sim.domain_rand_disturbance_progress = self.domain_rand_curriculum.progress["disturbance"]
        # Keep the legacy reporting attributes populated for the inherited
        # reset/logging code; progression itself remains owned by the neutral
        # controller above.
        sim.domain_rand_phase = self.domain_rand_curriculum.phase
        sim.domain_rand_reward_ema = self.domain_rand_curriculum.reward_ema
        sim.required_reward = self.domain_rand_curriculum.required_reward
        sim.mass_max_value = ranges["added_base_mass"][1]
        sim.com_delta_x_value = max(abs(v) for v in ranges["base_com_x"])
        sim.com_delta_y_value = max(abs(v) for v in ranges["base_com_y"])
        sim.com_delta_z_value = max(abs(v) for v in ranges["base_com_z"])
        sim.com_delta_z_val_bounds = list(ranges["base_com_z"])
        sim.joint_friction_bound_current = list(ranges["joint_friction"])
        sim.joint_stiffness_bound_current = list(ranges["joint_stiffness"])
        sim.joint_damping_bound_current = list(ranges["joint_damping"])
        sim.push_value = max(abs(v) for v in ranges["push_xy"])
        sim.vert_value = abs(ranges["push_z"][0])
        sim.angular_push_value = max(abs(v) for v in ranges["push_angular"])
    def _expand_command_curriculum_ranges(self):
        for key in ('lin_vel_x','lin_vel_y','ang_vel_yaw'):
            cap = getattr(self.cfg.commands,'max_curriculum_'+key,None)
            cap = float(self.cfg.commands.max_curriculum if cap is None else cap)
            if not math.isfinite(cap) or cap < 0:
                raise ValueError('Command curriculum caps must be finite and nonnegative')
            lo,hi = self.command_ranges[key]
            self.command_ranges[key] = [max(-cap,min(0.,lo-.5)),min(cap,max(0.,hi+.5))]
    def _update_curriculum_heading_command(self):
        if (self.cfg.commands.heading_command and
                getattr(self.cfg.commands,'max_curriculum_ang_vel_yaw',None) is not None):
            from legged_gym.utils.math_utils import quat_apply, wrap_to_pi
            forward = quat_apply(self.simulator.base_quat,self.forward_vec)
            heading = torch.atan2(forward[:,1],forward[:,0])
            self.commands[:,2] = (0.5*wrap_to_pi(self.commands[:,3]-heading)).clamp(
                *self.command_ranges['ang_vel_yaw'])
    def _persistent_component_settings(self, component):
        """Sample each XYZ component within the current disturbance envelope.

        The schema interpolates the *maximum absolute magnitude*,
        m(p) = m_initial + p * (m_final - m_initial), p in [0, 1].
        Read the authoritative checkpointed curriculum, not a backend's
        reporting copy. New force events use a planar disk of radius m(p)
        and an independent downward vertical cap; torques remain symmetric.
        Active events retain
        their sampled target and existing ramp/hold/ramp-down waveform.
        """
        cfg = self.cfg.domain_rand
        curriculum = self.domain_rand_curriculum
        name = "persistent_force" if component == 0 else "persistent_torque"
        magnitude = curriculum.schema[name].range_at(
            curriculum.progress["disturbance"]
        )[1]
        if component == 0:
            return (
                float(cfg.persistent_force_probability),
                cfg.persistent_force_interval_range_s,
                cfg.persistent_force_duration_range_s,
                magnitude,
                slice(0, 3),
            )
        return (
            float(cfg.persistent_torque_probability),
            cfg.persistent_torque_interval_range_s,
            cfg.persistent_torque_duration_range_s,
            magnitude,
            slice(3, 6),
        )
    def _sample_step_range(self, seconds_range, count):
        low = max(1, int(round(float(seconds_range[0]) / self.dt)))
        high = max(low, int(round(float(seconds_range[1]) / self.dt)))
        return torch.randint(low, high + 1, (count,), device=self.device)
    def _schedule_next_persistent_event(self, env_ids, component, control_step):
        if env_ids.numel() == 0:
            return
        interval = self._persistent_component_settings(component)[1]
        self._persistent_next_event_step[env_ids, component] = (
            control_step + self._sample_step_range(interval, env_ids.numel())
        )
    def _start_due_persistent_events(self, component, control_step):
        probability, _, duration_range, magnitude, values = (
            self._persistent_component_settings(component)
        )
        due = torch.nonzero(
            (~self._persistent_component_active[:, component])
            & (self._persistent_next_event_step[:, component] <= control_step),
            as_tuple=False,
        ).flatten()
        self._schedule_next_persistent_event(due, component, control_step)
        vertical_magnitude = (-self.domain_rand_curriculum.schema["persistent_vertical_force"].range_at(
            self.domain_rand_curriculum.progress["disturbance"])[0] if component == 0 else 0.)
        yaw_magnitude = (self.domain_rand_curriculum.schema["persistent_yaw_torque"].range_at(
            self.domain_rand_curriculum.progress["disturbance"])[1] if component == 1 else 0.)
        if due.numel() == 0 or max(magnitude, vertical_magnitude, yaw_magnitude) <= 0.0:
            return
        selected = due[
            torch.rand(due.numel(), device=self.device) < probability
        ]
        if selected.numel() == 0:
            return
        duration = self._sample_step_range(duration_range, selected.numel())
        self._persistent_component_active[selected, component] = True
        self._persistent_start_step[selected, component] = control_step
        self._persistent_duration_steps[selected, component] = duration
        self._persistent_end_step[selected, component] = control_step + duration
        sampled = (
            torch.empty(selected.numel(), 3, device=self.device).uniform_(
                -1., 1.
            )
        )
        if component == 0:
            # Uniform disk: theta~U[-pi,pi], radius=R*sqrt(U[0,1]).
            # The cap bounds the XY VECTOR norm, not each axis independently.
            angle = sampled[:, 0] * math.pi
            radius = magnitude * ((sampled[:, 1]+1.)*.5).sqrt()
            sampled[:, 0] = radius * angle.cos()
            sampled[:, 1] = radius * angle.sin()
            sampled[:, 2] = -vertical_magnitude * sampled[:, 2].abs()
        else:
            # World-Z yaw has its own cap, with the same curriculum and waveform.
            sampled[:, :2] *= magnitude
            sampled[:, 2] *= yaw_magnitude
        self._persistent_wrench_target_world[selected, values] = sampled
    def _update_persistent_wrench(self, control_step):
        self._current_sustained_wrench_world.zero_()
        cfg = self.cfg.domain_rand
        if not bool(cfg.persistent_disturbance):
            self._persistent_component_active.zero_()
            self._current_sustained_active_mask.zero_()
            return
        for component in range(2):
            self._start_due_persistent_events(component, control_step)
            values = slice(component * 3, component * 3 + 3)
            active = self._persistent_component_active[:, component]
            elapsed = control_step - self._persistent_start_step[:, component]
            remaining = self._persistent_end_step[:, component] - control_step
            duration = self._persistent_duration_steps[:, component].clamp_min(1)
            ramp_steps = (
                duration.float() * float(cfg.persistent_ramp_fraction)
            ).clamp_min(1.0)
            amplitude = torch.minimum(
                elapsed.float() / ramp_steps,
                remaining.float() / ramp_steps,
            ).clamp_(0.0, 1.0)
            self._current_sustained_wrench_world[:, values] = torch.where(
                active.unsqueeze(-1),
                self._persistent_wrench_target_world[:, values]
                * amplitude.unsqueeze(-1),
                torch.zeros_like(self._persistent_wrench_target_world[:, values]),
            )
            finished = active & (
                control_step >= self._persistent_end_step[:, component]
            )
            if finished.any():
                self._persistent_component_active[finished, component] = False
                self._persistent_wrench_target_world[finished, values] = 0
                self._current_sustained_wrench_world[finished, values] = 0
        self._current_sustained_active_mask.copy_(
            self._persistent_component_active.any(dim=-1, keepdim=True)
        )
