"""BR-owned simulator-neutral operations, copied from the audited Go2 helpers. Callers supply explicit state attributes.

Copies retain audited formulas; no changes to HardPACT or its ablations.
"""
import math
import torch
import numpy as np
from legged_gym.utils.math_utils import *

class LocomotionRewards:
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.simulator.base_lin_vel[:, 2])
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.simulator.base_ang_vel[:, :2]), dim=1)
    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.simulator.projected_gravity[:, :2]), dim=1)
    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self.simulator.base_pos[:, 2].unsqueeze(
            1) - self.simulator.measured_heights, dim=1)
        # print(f"base height: {base_height}")
        rew = torch.square(base_height - self.cfg.rewards.base_height_target)
        return rew
    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.simulator.torques), dim=1)
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.simulator.last_dof_vel - 
                                       self.simulator.dof_vel) / self.dt), dim=1)
    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    def _reward_action_smoothness(self):
        '''Penalize action smoothness'''
        action_smoothness_cost = torch.sum(torch.square(
            self.actions - 2*self.last_actions + self.llast_actions), dim=-1)
        return action_smoothness_cost
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        # print(f"contacts: {(torch.norm(self.simulator.link_contact_forces[0, self.simulator.penalized_contact_indices, :], dim=-1) > 0.1)}")
        rew = torch.sum(1.*(torch.norm(
            self.simulator.link_contact_forces[:, self.simulator.penalized_contact_indices, :], 
            dim=-1) > 0.1), dim=1)
        # print(f"collision reward: {rew[0]}")
        return rew
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf * ~self.non_failure_reset_buf
    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        # return torch.sum((torch.abs(self.simulator.torques) - self.simulator.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
        return torch.sum((torch.abs(self.simulator._unweighted_torques) - self.simulator.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
    def _reward_dof_act_limits(self):
        pos_actions = self.actions[:,0:12]
        # actions_scaled = pos_actions * self.cfg.control.action_scale
        actions_scaled = pos_actions * self.cfg.control.action_scale + self.simulator.default_dof_pos
        
        # Penalize dof positions too close to the limit
        out_of_limits = -(actions_scaled - self.simulator.dof_pos_limits_hard[:, 0]).clip(max=0.)  # lower limit
        out_of_limits += (actions_scaled - \
                          self.simulator.dof_pos_limits_hard[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)
    def _reward_joint_power(self):
        # penalize large amounts of motor power
        return torch.sum(torch.abs(self.simulator.dof_vel * self.simulator.torques), dim=1)
    def _reward_joint_power_dist(self):
        # Penalize uneven distributions of motor power
        return torch.var(self.simulator.torques*self.simulator.dof_vel, dim=1)
    def _reward_foot_slip(self):
        # penalize feet that are in-contact for any movement in the x/y direction
        contact = self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2] > 1.
        return  torch.sum(torch.square(contact * torch.sum(self.simulator.feet_vel[:,:,:2], dim=-1)), dim=-1)
    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)
    def _reward_feet_near_edge(self):
        return torch.sum(self._feet_near_edge_mask() & self._feet_contact_mask(), dim=-1).float()
    def _reward_edge_swing_clearance(self):
        swing = ~self._feet_contact_mask()
        target_z = self.simulator._max_height_ahead_feet + self.cfg.rewards.edge_swing_clearance_margin
        clearance_error = torch.relu(target_z - self.simulator.feet_pos[:, :, 2])
        mask = (self._feet_near_edge_mask() & swing).float()
        return torch.sum(mask * torch.square(clearance_error), dim=-1)
    def _reward_swing_foot_collision_edge(self):
        swing = ~self._feet_contact_mask()
        foot_vel_xy = self.simulator.feet_vel[:, :, :2]
        normals = self.simulator._normal_vector_around_feet.view(-1, 4, 3)
        normal_xy = normals[:, :, :2]
        normal_xy_norm = torch.linalg.norm(normal_xy, dim=-1, keepdim=True)
        normal_xy_dir = normal_xy / normal_xy_norm.clamp_min(1e-6)
        into_face_speed = torch.relu(
            torch.sum(foot_vel_xy * normal_xy_dir, dim=-1) - self.cfg.rewards.swing_collision_min_speed
        )
        mask = (
            self._feet_near_edge_mask()
            & swing
            & (normals[:, :, 2] < self.cfg.rewards.swing_collision_max_normal_z)
            & (normal_xy_norm.squeeze(-1) > 1e-4)
        ).float()
        return torch.sum(mask * torch.square(into_face_speed), dim=-1)
    def _reward_feet_regulation(self):
        base_height = torch.mean(
            self.simulator.base_pos[:, 2].unsqueeze(1) - self.simulator.measured_heights,
            dim=1,
        )
        delta_feet = self.simulator.feet_pos - self.simulator.base_pos.unsqueeze(1)
        feet_to_base_height = (delta_feet * self.simulator.projected_gravity.unsqueeze(1)).sum(-1)
        feet_height = torch.clamp(base_height.unsqueeze(1) - feet_to_base_height, min=0.0)
        feet_xy_speed_sq = self.simulator.feet_vel[:, :, :2].pow(2).sum(-1)
        return (feet_xy_speed_sq * torch.exp(
            -feet_height / (0.025 * self.cfg.rewards.base_height_target)
        )).sum(-1)
    def _reward_feet_air_time(self):
        # Reward long steps
        contact = self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1)  # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    def _reward_dof_vel_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.simulator.dof_vel), dim=1) * (torch.norm(self.commands[:, :3], dim=1) < 0.1)
    def _reward_dof_pos_stand_still(self):
        # Penalize position deviation at zero commands
        return torch.sum(torch.square(self.simulator.dof_pos - self.simulator.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :3], dim=1) < 0.1)
    def _reward_stand_still_contact(self):
        # Encourage feet contact with the ground at zero commands
        contacts = self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2] > 0.1
        full_contact = torch.sum(1.*contacts, dim=1)==len(self.simulator.feet_indices)
        return 1.0*full_contact * (torch.norm(self.commands[:, :3], dim=1) < 0.1)
    def _reward_dof_close_to_default(self):
        # Penalize dof position deviation from default
        return torch.sum(torch.square(self.simulator.dof_pos - self.simulator.default_dof_pos), dim=1)        
    def _reward_alive_bonus(self):
        return ~self.reset_buf
    def _reward_foot_clearance_terrain_aware(self):
        """
        Encourage swing feet to reach a terrain-aware desired height,
        while softly discouraging excessive swing height.

        Assumes:
            self.simulator.feet_pos           : (N, 4, 3)
            self.simulator.feet_vel           : (N, 4, 3)
            self.simulator._height_around_feet: (N, 4, 3, 3) or (N, 4, 9)

        Uses:
            - terrain-aware target height
            - horizontal foot velocity weighting (same style as original reward)
            - excess-height penalty to prevent over-swinging
        """

        feet_z = self.simulator.feet_pos[:, :, 2]                       # (N,4)
        foot_vel_xy_norm = torch.norm(self.simulator.feet_vel[:, :, :2], dim=-1)  # (N,4)

        # Flatten 3x3 terrain patch if needed, then take local max height near each foot
        h_patch = self.simulator._height_around_feet
        if h_patch.ndim == 4:   # (N,4,3,3)
            h_patch = h_patch.view(h_patch.shape[0], h_patch.shape[1], -1)  # (N,4,9)

        local_terrain_h = torch.max(h_patch, dim=-1)[0]                # (N,4)

        # Terrain-aware desired foot height
        z_des = (
            self.cfg.rewards.foot_clearance_target
            + self.cfg.rewards.foot_height_offset
            + local_terrain_h
        )                                                               # (N,4)

        # Main tracking error: encourage feet to reach desired terrain-aware height
        track_err = torch.square(feet_z - z_des)                        # (N,4)

        # Soft over-swing penalty: only penalize when foot goes too far above desired height
        # Margin gives some freedom to overshoot a little during learning
        excess_margin = 0.04  # [m], tune: 0.03 - 0.06
        excess = torch.relu(feet_z - (z_des + excess_margin))           # (N,4)
        # excess = F.softplus(feet_z - (z_des + excess_margin))           # (N,4)
        excess_err = torch.square(excess)

        # Weight excess penalty less than main tracking term
        excess_weight = 0.25  # tune: 0.1 - 0.5

        total_err = torch.sum(
            foot_vel_xy_norm * (track_err + excess_weight * excess_err),
            dim=-1
        )                                                               # (N,)

        return torch.exp(-total_err / self.cfg.rewards.foot_clearance_tracking_sigma)
    def _reward_front_foot_overreach(self):
        # Assumed order is FR/L, FL/R....
        front_1 = quat_rotate_inverse(
            self.simulator.base_quat,
            self.simulator.feet_pos[:, 0, :] - self.simulator.base_pos
        )  # (N,3)

        front_2 = quat_rotate_inverse(
            self.simulator.base_quat,
            self.simulator.feet_pos[:, 1, :] - self.simulator.base_pos
        )  # (N,3)

        front_x_1 = front_1[:, 0]   # (N,)
        front_x_2 = front_2[:, 0]   # (N,)

        front_x = torch.stack([front_x_1, front_x_2], dim=1)   # (N,2)

        
        overreach = torch.relu(front_x - self.cfg.rewards.overreach_x_max)
        
        # stance/contact gating
        contact = (
            self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices[:2], 2] > 5.0
        ).float()

        penalty = torch.sum(contact * overreach ** 2, dim=1)

        total_mass = self.simulator._robot_mass + torch.clamp(self.simulator._added_base_mass, min=0.0)
        _scales = (self.simulator._robot_mass / total_mass).squeeze(-1)
        
        scales = 1.0 - 0.5 * _scales

        return scales * penalty
    def _reward_dof_tracking(self):
        # control_type = 'P'
        # Pull out the position control actions
        pos_actions = self.actions[:,0:12]

        # Scale the position actions
        actions_ = pos_actions * self.cfg.control.action_scale + self.simulator.default_dof_pos
        error = torch.sum(torch.square(actions_ - self.simulator.dof_pos), dim=-1)
        return torch.exp(-4.0*error)
    def _reward_hip_pos(self):
        """ Reward for the hip joint position close to default position
        """
        hip_joint_indices = [0, 3, 6, 9]
        dof_pos_error = torch.sum(torch.square(
            self.simulator.dof_pos[:, hip_joint_indices] - 
            self.simulator.default_dof_pos[:, hip_joint_indices]), dim=-1)
        return dof_pos_error
    def _reward_support_polygon(self):
        """
        Positive support-region stability reward that supports:
        - 4/3 stance feet: polygon-like support using stance-center distance
        - 2 stance feet: line-segment support using distance to support line
        - <2 stance feet: reward = 0

        Assumptions:
            self.simulator.base_pos:            (N, 3)
            self.simulator.feet_pos:            (N, 4, 3)
            self.simulator.link_contact_forces: (N, n_links, 3)
            self.simulator.feet_contact_indices: 4 contact-sensor foot ids
            self.cfg.rewards.support_polygon_sigma: float
        """
        fz_thr = 5.0
        sigma = self.cfg.rewards.support_polygon_sigma

        base_xy = self.simulator.base_pos[:, :2]                      # (N,2)
        feet_xy = self.simulator.feet_pos[:, :, :2]                  # (N,4,2)

        contact = (
            self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2] > fz_thr
        ).float()                                                    # (N,4)

        n_stance = torch.sum(contact, dim=1)                         # (N,)

        rew = torch.zeros(base_xy.shape[0], device=base_xy.device)

        # ------------------------------------------------------------------
        # Case 1: 3 or more stance feet -> center/radius approximation
        # ------------------------------------------------------------------
        mask_poly = n_stance >= 3
        if torch.any(mask_poly):
            contact_poly = contact[mask_poly]
            feet_poly = feet_xy[mask_poly]
            base_poly = base_xy[mask_poly]

            stance_center = torch.sum(contact_poly.unsqueeze(-1) * feet_poly, dim=1) / (
                n_stance[mask_poly].unsqueeze(-1) + 1e-6
            )                                                        # (M,2)

            center_dist = torch.norm(base_poly - stance_center, dim=1)  # (M,)

            support_radius = torch.sum(
                contact_poly * torch.norm(feet_poly - stance_center.unsqueeze(1), dim=-1),
                dim=1
            ) / (n_stance[mask_poly] + 1e-6)                        # (M,)

            margin_frac = 0.60
            desired_dist = margin_frac * support_radius
            excess = torch.relu(center_dist - desired_dist)

            rew[mask_poly] = torch.exp(-(excess ** 2) / (sigma + 1e-6))

        # ------------------------------------------------------------------
        # Case 2: exactly 2 stance feet -> distance to support line segment
        # ------------------------------------------------------------------
        mask_line = n_stance == 2
        if torch.any(mask_line):
            contact_line = contact[mask_line]                       # (K,4)
            feet_line = feet_xy[mask_line]                         # (K,4,2)
            base_line = base_xy[mask_line]                         # (K,2)

            # indices of the two stance feet for each env
            idx = torch.nonzero(contact_line, as_tuple=False)      # (2K,2): [env_idx, foot_idx]
            foot_ids = idx[:, 1].view(-1, 2)                       # (K,2)

            batch_ids = torch.arange(feet_line.shape[0], device=feet_line.device)
            p1 = feet_line[batch_ids, foot_ids[:, 0]]              # (K,2)
            p2 = feet_line[batch_ids, foot_ids[:, 1]]              # (K,2)

            seg = p2 - p1                                          # (K,2)
            seg_len_sq = torch.sum(seg ** 2, dim=1, keepdim=True)  # (K,1)

            # projection of base onto line segment
            t = torch.sum((base_line - p1) * seg, dim=1, keepdim=True) / (seg_len_sq + 1e-6)
            t = torch.clamp(t, 0.0, 1.0)

            proj = p1 + t * seg                                    # (K,2)
            line_dist = torch.norm(base_line - proj, dim=1)        # (K,)

            # allow some lateral deviation relative to segment length
            seg_len = torch.sqrt(seg_len_sq.squeeze(-1) + 1e-6)    # (K,)
            desired_dist = 0.30 * seg_len
            excess = torch.relu(line_dist - desired_dist)

            rew[mask_line] = torch.exp(-(excess ** 2) / (sigma + 1e-6))

        # <2 stance feet -> reward stays 0
        return rew
    def _compute_vhip_angle(self):
        com_pos = self.simulator.base_pos[:,0:3]  # B x 3

        foot_contact_forces = self.simulator._link_contact_forces[:, self.simulator.feet_contact_indices, :]    # B, num_feet, 3
        foot_positions = self.simulator.feet_pos

        normal_forces = foot_contact_forces[:,:,2:3]  # B. num_feet, 1

        total_force = torch.sum(normal_forces, dim=1).clamp(min=1e-6)  # B x 1  

        cop_pos =  torch.sum(foot_positions * normal_forces, dim=1) / total_force  # B x 3
        pendulum_length = torch.norm(com_pos - cop_pos, dim=1).clamp(min=1e-6)  # B x 1

        com_z = com_pos[:,2]   # B x 1
        cos_theta = torch.clamp(com_z / pendulum_length, -1.0, 1.0)
        theta = torch.acos(cos_theta)

        return theta
    def _compute_vhip_acceleration(self):
        theta = self._compute_vhip_angle()
        
        com_pos = self.simulator.base_pos[:,0:3]  # B x 3

        foot_contact_forces = self.simulator._link_contact_forces[:, self.simulator.feet_contact_indices, :]    # B, num_feet, 3
        foot_positions = self.simulator.feet_pos

        normal_forces = foot_contact_forces[:,:,2:3]  # B. num_feet, 1

        total_force = torch.sum(normal_forces, dim=1).clamp(min=1e-6)  # B x 1  

        cop_pos =  torch.sum(foot_positions * normal_forces, dim=1) / total_force  # B x 3

        pendulum_length = torch.norm(com_pos - cop_pos, dim=1).clamp(min=1e-6)  # B x 1

        g = 9.81

        theta_ddot = -(g / pendulum_length) * torch.sin(theta)

        return theta_ddot
    def _reward_vhip_angle(self):
        theta = self._compute_vhip_angle()

        angle_error = torch.abs(theta) - 0.1

        angle_rew = torch.clamp(angle_error, min=0)

        return angle_rew
    def _reward_vhip_angular_acc(self):
        theta_ddot = self._compute_vhip_acceleration()

        acc_error = torch.abs(theta_ddot) - 0.001

        acc_rew = torch.clamp(acc_error, min=0.0)

        return acc_rew
    def _reward_rear_foot_overreach(self):
        """
        Penalize rear feet for being too far from their nominal rear-foot x location
        in the base frame, in either direction.

        Penalizes:
        - rear foot too far forward
        - rear foot too far backward

        Assumed foot order: FR, FL, RR, RL
        """

        # Rear feet in base frame
        rear_1 = quat_rotate_inverse(
            self.simulator.base_quat,
            self.simulator.feet_pos[:, 2, :] - self.simulator.base_pos
        )  # RR, (N,3)

        rear_2 = quat_rotate_inverse(
            self.simulator.base_quat,
            self.simulator.feet_pos[:, 3, :] - self.simulator.base_pos
        )  # RL, (N,3)

        rear_x = torch.stack([rear_1[:, 0], rear_2[:, 0]], dim=1)  # (N,2)

        # Nominal rear-foot x location in base frame.
        # This should usually be negative, e.g. -0.20 to -0.25 m.
        rear_x_nominal = self.cfg.rewards.rear_foot_x_nominal

        # Allowed deviation around nominal rear-foot x location.
        # Example: 0.08 m allows rear_x in [nominal - 0.08, nominal + 0.08].
        rear_x_margin = self.cfg.rewards.rear_foot_x_margin

        # Penalize both too far forward and too far backward relative to nominal.
        x_error = torch.abs(rear_x - rear_x_nominal)
        overreach = torch.relu(x_error - rear_x_margin)

        # Contact gate rear feet only: feet_indices[2:4], not [:2]
        contact = (
            self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices[2:4], 2] > 5.0
        ).float()  # (N,2)

        penalty = torch.sum(contact * overreach ** 2, dim=1)

        return penalty
    def _reward_stumble(self):
        """
        Penalize feet colliding with vertical surfaces / obstacles during swing.
        """

        contact_forces = self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, :]  # (N,4,3)

        horizontal_force = torch.norm(contact_forces[:, :, :2], dim=2)
        vertical_force = torch.abs(contact_forces[:, :, 2])

        contact = vertical_force > 1.0
        swing = (~contact).float()

        stumble = (horizontal_force > 4.0 * vertical_force) & (horizontal_force > 5.0)

        return torch.sum(swing * stumble.float(), dim=1)
