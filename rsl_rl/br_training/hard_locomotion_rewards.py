"""BR-owned simulator-neutral operations, copied from the audited Go2 helpers. Callers supply explicit state attributes.

Copies retain audited formulas; no changes to HardPACT or its ablations.
"""
import math
import torch
import numpy as np
from legged_gym.utils.math_utils import *

class HardLocomotionRewards:
    def _reward_dof_vel_limits(self):
        """Sum soft speed-limit excess (rad/s), capped at 1 rad/s per joint.

        Asset limits and simulator velocities use the canonical joint order.
        This is a reward only; it does not clip velocity or alter QP limits.
        """
        velocity = self.simulator.dof_vel
        limits = getattr(self, "_reward_velocity_limits", None)
        if limits is None:
            limits = torch.as_tensor(
                self.cfg.asset.dof_vel_limits, device=velocity.device,
                dtype=velocity.dtype,
            )
            if limits.shape != velocity.shape[1:]:
                raise ValueError("asset.dof_vel_limits must contain one limit per joint")
            self._reward_velocity_limits = limits
        excess = velocity.abs() - limits * self.cfg.rewards.soft_dof_vel_limit
        return excess.clamp(min=0., max=1.).sum(dim=1)
    def _reward_foot_clearance_terrain_aware(self):
        """Track local-terrain clearance on swing feet, as in B1Z1 PACT."""
        feet_z = self.simulator.feet_pos[:, :, 2]
        # HardPACT's conditioned contact state is backend-neutral and already
        # uses the configured GRF deadband/threshold at every physics substep.
        contacts = self.grf_processor.contacts
        swing = ~contacts

        height_patch = self.simulator._height_around_feet
        if height_patch.ndim == 4:
            height_patch = height_patch.reshape(
                height_patch.shape[0], height_patch.shape[1], -1
            )
        local_terrain_height = height_patch.amax(dim=-1)
        desired_height = (
            float(self.cfg.rewards.foot_clearance_target)
            + float(self.cfg.rewards.foot_height_offset)
            + local_terrain_height
        )
        tracking_error = (feet_z - desired_height).square()
        excess = torch.relu(
            feet_z
            - desired_height
            - float(self.cfg.rewards.foot_clearance_excess_margin)
        )
        total_error = (
            swing
            * (
                tracking_error
                + float(self.cfg.rewards.foot_clearance_excess_weight)
                * excess.square()
            )
        ).sum(dim=-1)
        return torch.exp(
            -total_error
            / float(self.cfg.rewards.foot_clearance_tracking_sigma)
        )
    def _reward_front_foot_overreach(self):
        # Assumed order is FR/L, RL/R....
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

        # Penalize stance feet on either side of the optimized nominal x
        # location, rather than only limiting excessive forward extension.
        front_x_nominal = self.cfg.rewards.front_foot_x_nominal
        front_x_margin = self.cfg.rewards.foot_x_margin
        x_error = torch.abs(front_x - front_x_nominal)
        overreach = torch.relu(x_error - front_x_margin)

        # stance/contact gating
        contact = (
            self.simulator.link_contact_forces[
                :, self.simulator.feet_contact_indices[:2], 2
            ] > 5.0
        ).float()

        penalty = torch.sum(contact * overreach ** 2, dim=1)

        return penalty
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
        rear_x_margin = self.cfg.rewards.foot_x_margin

        # Penalize both too far forward and too far backward relative to nominal.
        x_error = torch.abs(rear_x - rear_x_nominal)
        overreach = torch.relu(x_error - rear_x_margin)

        # Contact sensors have their own indexing, distinct from articulation
        # body indices on Isaac Lab. Both lists are canonical FR, FL, RR, RL.
        contact = (
            self.simulator.link_contact_forces[
                :, self.simulator.feet_contact_indices[2:4], 2
            ] > 5.0
        ).float()  # (N,2)

        penalty = torch.sum(contact * overreach ** 2, dim=1)

        return penalty
