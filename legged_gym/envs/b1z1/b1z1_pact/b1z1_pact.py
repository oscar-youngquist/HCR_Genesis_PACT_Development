from collections import deque
import math

import numpy as np
import torch

from legged_gym.envs.b1z1.force_task_utils import (
    accumulate_ee_force_target_diagnostics,
    get_force_adjusted_ee_target,
    init_ee_force_target_diagnostics,
    init_staged_force_curriculum,
    invalidate_force_adjusted_ee_target_cache,
    reset_ee_force_target_diagnostics,
    strict_standing_mask,
    summarize_accumulated_ee_force_target_diagnostics,
)

from legged_gym.envs.base.base_task import BaseTask
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.helpers import class_to_dict
from legged_gym.utils.math_utils import (
    quat_apply,
    quat_apply_yaw,
    quat_from_euler_xyz,
    quat_mul,
    quat_rotate_inverse,
    torch_rand_float,
    wrap_to_pi,
)

from .b1z1_reward_helpers import _eig_desc, _geom_mean, _interval_reward, _safe_inv, _safe_normalize, _safe_pinv, _sanitize_tensor, _skew, _upper_reward, _rot_x, _rot_y, _rot_z


from rsl_rl.b1z1_tracking_coordinates import sphere2cart


def cart2sphere(cart_coords):
    radius = torch.norm(cart_coords, dim=-1).clamp_min(1.0e-6)
    pitch = torch.asin((cart_coords[:, 2] / radius).clamp(-1.0, 1.0))
    yaw = torch.atan2(cart_coords[:, 1], cart_coords[:, 0])
    return torch.stack((radius, pitch, yaw), dim=-1)


class B1Z1PACT(LeggedRobot):
    """Standalone B1/Z1 PACT task with coupled position and torque actions.

    UniFP convention inside PACT training: EE commands remain yaw-aligned
    spherical trajectories around the Z1 waist and external forces retain the
    original per-environment triangular event profiles. Unlike UniFP, force is
    never a command and never shifts the position target.
    """

    def __init__(self, cfg, sim_params, sim_device, headless):
        from legged_gym.envs.b1z1.compliance_task import configure, enabled, ComplianceTask
        from legged_gym.envs.b1z1.pilot_interactions import configure as configure_interactions
        configure_interactions(cfg)
        configure(cfg)
        self.cfg = cfg
        self.init_done = False
        self._parse_cfg(cfg, sim_device)
        # We inherit only the base LeggedRobot task contract. Its generic
        # initializer cannot construct this task's stacked PACT observations,
        # so initialize the shared BaseTask state directly.
        BaseTask.__init__(self, cfg, sim_params, sim_device, headless)
        self._init_buffers()
        self.compliance = ComplianceTask(self) if enabled(cfg) else None
        self.interactions = None
        if getattr(getattr(cfg,'pilot_interactions',None),'enabled',False):
            from legged_gym.envs.b1z1.pilot_interactions import Interactions
            self.interactions = Interactions(self)
        self._prepare_reward_function()
        self.init_done = True

    def get_observations(self):
        return self.obs_buf, self.obs_history, self.privileged_obs_buf, self.explicit_labels_buf

    def reset(self):
        """Reset all robots."""
        self.reset_idx(self.all_env_ids)
        obs, privileged_obs, _, _, _, _, _, _ = self.step(
            torch.zeros(
                self.num_envs,
                self.cfg.env.num_policy_actions,
                device=self.device,
                requires_grad=False,
            )
        )
        return obs, privileged_obs

    def step(self, actions):
        """Apply actions, simulate, and return the PACT-style env tuple."""
        if getattr(self,'interactions',None) is not None and self.interactions.cfg.diagnostics:
            self.candidate_eta_start=self.compliance.reference.eta.clone()
            self.candidate_command_start=self.commands[:,:3].clone()
        invalidate_force_adjusted_ee_target_cache(self)
        actions = self._pre_sim_step(actions)

        if actions.shape[-1] != 2 * self.num_actions:
            raise RuntimeError(
                f"B1Z1 PACT expects {2 * self.num_actions} coupled actions, got {actions.shape[-1]}"
            )
        rollout_timer = getattr(self, "_rollout_phase_timer", None)
        force_start = rollout_timer.start("force_events") if rollout_timer is not None else None
        # External events run from iteration zero. Their sampled range follows
        # the iteration-based curriculum returned by external_force_scale.
        if self.cfg.commands.push_gripper_stators:
            self._push_gripper(self.all_env_ids)
        if self.cfg.commands.push_robot_base:
            self._push_robot_base(self.all_env_ids)
        if rollout_timer is not None:
            rollout_timer.stop("force_events", force_start)

        if "tracking_arm_feedforward" in self.reward_scales:
            from .arm_feedforward_reward import capture
            capture(self, actions)
        if getattr(self,"compliance",None) is not None:
            # Actual ramped/gated force has just been published; apply it only
            # through the existing simulator path. Targets advance once here.
            self.compliance.begin()
            if hasattr(self.interactions,'capture_load_phase'):
                self.interactions.capture_load_phase()
        sim_start = rollout_timer.start("simulator") if rollout_timer is not None else None
        self.simulator.step(actions)
        if rollout_timer is not None:
            rollout_timer.stop("simulator", sim_start)
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return (
            self.obs_buf,
            self.privileged_obs_buf,
            self.obs_history,
            self.explicit_labels_buf,
            self.rew_buf,
            self.reset_buf,
            self.extras,
            self.simulator._grfs_buf * self.obs_scales.grf,
        )

    def get_failure_idx(self):
        return self.reset_buf * ~self.time_out_buf

    def get_prev_obs(self):
        return self.last_obs_buf, self.last_obs_hist, self.llast_obs_buf, self.llast_obs_hist

    def get_pact_dynamics_state(self):
        """Package the *post-action* physical state consumed by the PINN loss.

        The runner calls this after ``env.step(action_t)``. Therefore it stores
        the transition endpoint ``x_(t+1)`` and the simulator's cached pre-step
        velocity ``v_t``. PPO later forms ``vdot_(t+1) ~= (v_(t+1)-v_t)/dt``
        and pairs it with the action that generated this transition. This is
        the action-observation alignment part of the consistency objective.

        Layout (180 values):
          [base position(3), base quaternion(4), q(19), v_(t+1)(25),
           v_t(25), foot GRFs(12), EE force(3), base wrench(6), motor(19),
           Kp(19), Kd(19), branch weights(2), default q(19), base dm(1),
           base COM shift(3), gripper dm(1)].

        Forces use world/LWA coordinates, matching Pinocchio's
        ``LOCAL_WORLD_ALIGNED`` Jacobians. The last five values reproduce the
        Genesis inertial randomization in the Pinocchio model before ``M`` and
        ``h`` are evaluated.
        """
        simulator = self.simulator
        # Store *effective* randomized gains and branch weights. Reconstructing
        # tau from nominal gains would make the physics residual disagree with
        # the torque actually sent to Genesis.
        kp = simulator._kp_scale * simulator._p_gains
        kd = simulator._kd_scale * simulator._d_gains
        base_wrench = torch.cat((self.base_force_ext_world, self.base_torque_ext_world), dim=-1)
        current_velocity = torch.cat((simulator._base_world_lin_vel, simulator._base_world_ang_vel, simulator.dof_vel), dim=-1)
        previous_velocity = torch.cat((simulator._last_base_world_lin_vel, simulator._last_base_world_ang_vel, simulator.last_dof_vel), dim=-1)
        return torch.cat((
            simulator.base_pos, simulator.base_quat, simulator.dof_pos,
            current_velocity, previous_velocity, simulator._grfs_buf,
            self.ee_force_ext_world, base_wrench, simulator._motor_strength,
            kp, kd, simulator.feedback_tau_weight, simulator.feedforward_tau_weight,
            simulator.default_dof_pos.expand(self.num_envs, -1), simulator._added_base_mass,
            simulator._base_com_bias, simulator._added_gripper_mass,
        ), dim=-1)

    def get_pact_rollout_initial_state(self):
        """Capture q_t and v_t before action_t is stepped for BARD ABA."""
        simulator = self.simulator
        velocity = torch.cat((
            simulator._base_world_lin_vel,
            simulator._base_world_ang_vel,
            simulator.dof_vel,
        ), dim=-1)
        return torch.cat((
            simulator.base_pos,
            simulator.base_quat,
            simulator.dof_pos,
            velocity,
        ), dim=-1)

    def get_privileged_force_observation(self):
        """Return [GRFs, base wrench, EE force], matching PACT-Pos pretraining."""
        base_yaw_quat = self._get_base_yaw_quat()
        grfs_local = quat_rotate_inverse(
            base_yaw_quat[:, None, :].expand(-1, 4, -1).reshape(-1, 4),
            self.simulator._grfs_buf.reshape(-1, 3),
        ).reshape(self.num_envs, 12)
        ee_force_local = quat_rotate_inverse(base_yaw_quat, self.ee_force_ext_world)
        base_wrench_local = torch.cat((
            quat_rotate_inverse(base_yaw_quat, self.base_force_ext_world),
            quat_rotate_inverse(base_yaw_quat, self.base_torque_ext_world),
        ), dim=-1)
        # Only applied disturbances are labels; randomized gravity stays in M/h.
        target = torch.cat((
            grfs_local * self.obs_scales.grf,
            base_wrench_local * self.base_wrench_scale,
            ee_force_local * self.obs_scales.ee_force,
        ), dim=-1)
        if target.shape != (self.num_envs, 21):
            raise RuntimeError(f"PACT privileged force block must be ({self.num_envs}, 21), got {tuple(target.shape)}")
        return target

    @property
    def force_randomization_active(self):
        return self.external_force_scale > 0.0

    @property
    def external_force_scale(self):
        """Scale all physical disturbances after the performance gate latches."""
        return self._staged_force_curriculum.external_scale(self.training_iteration)

    def post_physics_step(self):
        # Match the Isaac-Gym UniFP order: refresh simulator state, resample
        # commands/goals, terminate, reward, reset, then build next observations.
        self.episode_length_buf += 1
        self.common_step_counter += 1
        rollout_timer = getattr(self, "_rollout_phase_timer", None)
        post_start = rollout_timer.start("post_physics") if rollout_timer is not None else None
        self.simulator.post_physics_step()
        self._post_physics_step_callback()
        # Accumulate target diagnostics once; all target consumers stay stateless.
        accumulate_ee_force_target_diagnostics(self)

        # These Jacobians only support optional manipulability rewards; avoid
        # their per-step cost when the corresponding reward is disabled.
        if "torso_force_wrench_ellipsoid" in self.reward_names:
            self.compute_all_leg_jacobians(
                self.simulator.dof_pos[:, 0:12].view(-1, 4, 3),
                out=self.leg_jacobians,
            )
        if "arm_ee_force_manipulability" in self.reward_names:
            self._compute_z1_arm_jacobian_buffer()

        self.check_termination()
        if rollout_timer is not None:
            rollout_timer.stop("post_physics", post_start)
        reward_start = rollout_timer.start("rewards") if rollout_timer is not None else None
        self.compute_reward()
        if rollout_timer is not None:
            rollout_timer.stop("rewards", reward_start)

        reset_start = rollout_timer.start("resets") if rollout_timer is not None else None
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        if rollout_timer is not None:
            rollout_timer.stop("resets", reset_start)
        obs_start = rollout_timer.start("observations") if rollout_timer is not None else None
        if getattr(self.cfg, "sensor", None) is not None and self.cfg.sensor.add_depth:
            self.simulator.update_depth_images()
        self.compute_observations()
        if rollout_timer is not None:
            rollout_timer.stop("observations", obs_start)
        if self.debug:
            self.simulator.draw_debug_vis()

    def compute_z1_arm_jacobian(self, q_arm: torch.Tensor) -> torch.Tensor:
        """Use shared differentiable Z1 kinematics with this environment's geometry."""
        from legged_gym.envs.b1z1.z1_arm_kinematics import compute_z1_arm_jacobian
        return compute_z1_arm_jacobian(
            q_arm, self.z1_joint_offsets, self.z1_joint_axes,
            self.z1_link00_offset, self.z1_ee_offset)

    def _compute_z1_arm_jacobian_buffer(self):
        q_arm = self.simulator.dof_pos[:, self.simulator._arm_dof_cfg_ids]
        self.z1_arm_jacobian[:] = self.compute_z1_arm_jacobian(q_arm)

    def compute_z1_arm_fk(self, q_arm: torch.Tensor) -> torch.Tensor:
        """Use shared differentiable Z1 kinematics with this environment's geometry."""
        from legged_gym.envs.b1z1.z1_arm_kinematics import compute_z1_arm_fk
        return compute_z1_arm_fk(
            q_arm, self.z1_joint_offsets, self.z1_joint_axes,
            self.z1_link00_offset, self.z1_ee_offset)

    def compute_all_leg_jacobians(self, q: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        """
        Compute translational Jacobians for all 4 legs.

        Args:
            q:
                Joint angles for all legs.
                Shape (N, 4, 3), ordered per leg as [abad, hip, knee].

        Returns:
            J:
                Batched translational Jacobians in the base frame.
                Shape (N, 4, 3, 3)

        Required config entries
        -----------------------
        self.cfg.robot.abad_link_length
        self.cfg.robot.hip_link_length
        self.cfg.robot.knee_link_length
        self.cfg.robot.knee_link_y_offset
        self.cfg.robot.side_signs   # e.g. [1.0, -1.0, 1.0, -1.0]
        """
        assert q.ndim == 3 and q.shape[1:] == (4, 3), f"Expected q shape (N, 4, 3), got {q.shape}"
        q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

        dtype = q.dtype
        device = q.device
        N = q.shape[0]

        l1 = self._abad_link_length
        l2 = self._hip_link_length
        l3 = self._knee_link_length
        side_sign = self._leg_side_sign.expand(N, 4)
        side_sign = torch.nan_to_num(side_sign, nan=1.0, posinf=1.0, neginf=-1.0)

        q0 = q[:, :, 0]  # abad / hip roll
        q1 = q[:, :, 1]  # thigh / hip pitch
        q2 = q[:, :, 2]  # calf / knee

        s0 = torch.sin(q0)
        c0 = torch.cos(q0)

        s1 = torch.sin(q1)
        c1 = torch.cos(q1)

        s12 = torch.sin(q1 + q2)
        c12 = torch.cos(q1 + q2)

        C = l2 * c1 + l3 * c12
        S = l2 * s1 + l3 * s12

        J = self.leg_jacobians if out is None else out

        # x row
        J[:, :, 0, 0] = 0.0
        J[:, :, 0, 1] = -C
        J[:, :, 0, 2] = -l3 * c12

        # y row
        J[:, :, 1, 0] = -side_sign * l1 * s0 + C * c0
        J[:, :, 1, 1] = -S * s0
        J[:, :, 1, 2] = -l3 * s12 * s0

        # z row
        J[:, :, 2, 0] = side_sign * l1 * c0 + C * s0
        J[:, :, 2, 1] = S * c0
        J[:, :, 2, 2] = l3 * s12 * c0

        return torch.nan_to_num(J, nan=0.0, posinf=1e6, neginf=-1e6, out=J)

    def check_termination(self):
        self.fail_buf[:] = 0
        self.contact_fail_buf[:] = 0
        self.roll_fail_buf[:] = False
        self.pitch_fail_buf[:] = False
        self.height_min_fail_buf[:] = False
        self.height_max_fail_buf[:] = False
        if len(self.simulator.termination_contact_indices) > 0:
            # Contact termination is based on net link contact force for the
            # configured termination links. A patience counter avoids resetting
            # on one-frame spikes.
            contact_force_norm = torch.norm(
                self.simulator.link_contact_forces[:, self.simulator.termination_contact_indices, :],
                dim=-1,
            )
            undesired_contact = torch.any(
                contact_force_norm > self.cfg.termination.contact_force_threshold,
                dim=1,
            )
            self.termination_contact_counter = torch.where(
                undesired_contact,
                self.termination_contact_counter + 1,
                torch.zeros_like(self.termination_contact_counter),
            )
            contact_patience_steps = max(1, int(self.cfg.termination.contact_patience_steps))
            self.contact_fail_buf |= self.termination_contact_counter >= contact_patience_steps
            self.fail_buf |= self.contact_fail_buf
        else:
            self.termination_contact_counter[:] = 0
        rpy = self.simulator.base_euler
        base_height = torch.mean(
            self.simulator.base_pos[:, 2].unsqueeze(1) - self.simulator.measured_heights,
            dim=1,
        )
        if "roll" in self.cfg.termination.termination_terms:
            self.roll_fail_buf |= torch.abs(wrap_to_pi(rpy[:, 0])) > self.cfg.termination.roll_threshold
            self.fail_buf |= self.roll_fail_buf
        if "pitch" in self.cfg.termination.termination_terms:
            self.pitch_fail_buf |= torch.abs(wrap_to_pi(rpy[:, 1])) > self.cfg.termination.pitch_threshold
            self.fail_buf |= self.pitch_fail_buf
        if "height_min" in self.cfg.termination.termination_terms:
            self.height_min_fail_buf |= base_height < self.cfg.termination.height_min
            self.fail_buf |= self.height_min_fail_buf
        if "height_max" in self.cfg.termination.termination_terms:
            self.height_max_fail_buf |= base_height > self.cfg.termination.height_max
            self.fail_buf |= self.height_max_fail_buf

        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        if getattr(self, "compliance", None) is not None:
            failed = self.compliance.recovery_failed
            self.fail_buf |= failed
            # Reference failure is terminal even when the episode clock expires:
            # never bootstrap from a reset observation for these transitions.
            self.time_out_buf &= ~failed
            self.extras["compliance_recovery_failed"] = failed.clone()
            self.extras["compliance_recovery_rejections"] = self.compliance.recovery_rejections.clone()
        if getattr(self,'interactions',None) is not None:
            self.interactions.record()
            recorder=getattr(self,'candidate_recorder',None)
            if recorder is not None:
                from legged_gym.envs.b1z1.pilot_continuation import measurements
                snapshot=measurements(self)
                snapshot['scenario_family']=self.interactions.family.detach().clone()
                # reset_buf is assigned below; use this interval's outcome.
                recorder.add(snapshot,~(self.fail_buf | self.time_out_buf),self.compliance.profile)
        self.reset_buf = self.fail_buf | self.time_out_buf

    def reset_idx(self, env_ids):
        """Reset selected environments and fill PACT-style episode logs."""
        if len(env_ids) == 0:
            return

        # HCR curricula run from reset-time episode statistics. The original
        # UniFP command curriculum is usually disabled for B1Z1, but the hook is
        # kept so this port can run the same machinery when enabled.
        restoring = getattr(self, "_restoring_training_episodes", False)
        if self.cfg.terrain.curriculum and not restoring:
            self._update_terrain_curriculum(env_ids)
        if not restoring and self.cfg.commands.curriculum and self.common_step_counter % self.max_episode_length == 0:
            self._update_command_curriculum(env_ids)
        if self.use_tradeoff and not restoring:
            self.step_tradeoff_curriculum(env_ids)

        episode_ee_goal_sphere = self.curr_ee_goal_sphere[env_ids].clone()
        episode_ee_force_ext_norm = torch.mean(torch.norm(self.ee_force_ext_world[env_ids], dim=1))
        episode_base_force_ext_norm = torch.mean(torch.norm(self.base_force_ext_world[env_ids], dim=1))
        episode_base_torque_ext_norm = torch.mean(torch.norm(self.base_torque_ext_world[env_ids], dim=1))
        episode_compliance_wrenches = (self.compliance.wrench_statistics(env_ids)
            if getattr(self, "compliance", None) is not None else {})
        episode_contact_fail_rate = torch.mean(self.contact_fail_buf[env_ids].float())
        episode_ee_offset_diagnostics = summarize_accumulated_ee_force_target_diagnostics(
            self, env_ids
        )
        episode_roll_fail_rate = self.roll_fail_buf[env_ids].float().mean()
        episode_pitch_fail_rate = self.pitch_fail_buf[env_ids].float().mean()
        episode_height_min_fail_rate = self.height_min_fail_buf[env_ids].float().mean()
        episode_height_max_fail_rate = self.height_max_fail_buf[env_ids].float().mean()

        self._interaction_resetting=True
        self._resample_commands(env_ids)
        self._interaction_resetting=False
        self._resample_ee_goal(env_ids, is_init=True)
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        # Simulator reset applies Genesis-side domain randomization and writes
        # root/DOF state into the Genesis entity.
        self.simulator.reset_idx(env_ids)
        if self.cfg.control.randomize_pact_weights:
            self._randomize_pact_torque_weights(env_ids)
        # The reset EE command starts from init_pos_start; refresh the world
        # cache after Genesis has accepted the randomized root pose/yaw.
        self.curr_ee_goal_cart[env_ids] = sphere2cart(self.curr_ee_goal_sphere[env_ids])
        self._refresh_curr_ee_goal_world(env_ids)

        # Clear action histories, force streams, and estimator state so the next
        # rollout segment starts with a clean UniFP command/force state.
        self.actions[env_ids] = 0.0
        self.dof_tracking_target[env_ids] = self.simulator.default_dof_pos
        self.last_actions[env_ids] = 0.0
        self.llast_actions[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.gait_indices[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.fail_buf[env_ids] = 0
        self.contact_fail_buf[env_ids] = 0
        self.roll_fail_buf[env_ids] = False
        self.pitch_fail_buf[env_ids] = False
        self.height_min_fail_buf[env_ids] = False
        self.height_max_fail_buf[env_ids] = False
        self.termination_contact_counter[env_ids] = 0
        self.ee_force_ext_world[env_ids] = 0.0
        self.base_force_ext_world[env_ids] = 0.0
        self.base_torque_ext_world[env_ids] = 0.0
        reset_ee_force_target_diagnostics(self, env_ids)
        self.prev_ee_error[env_ids] = 0.0
        self.prev_impedance_ee_pos[env_ids] = 0.0
        self.prev_impedance_ee_vel[env_ids] = 0.0
        self.prev_impedance_target[env_ids] = self.curr_ee_goal_cart[env_ids]
        self.prev_impedance_target_vel[env_ids] = 0.0
        self._reset_progress_statistics(env_ids)
        # Contact history is a boolean latch used by feet-air-time filtering.
        self.last_contacts[env_ids] = False
        
        self._reset_force_events(env_ids)
        if getattr(self, "compliance", None) is not None:
            self.compliance.reset(env_ids)
        self._randomize_force_gains(env_ids)

        # Force buffers live in the env, but Genesis consumes them in the
        # simulator. Push zeros immediately so reset environments do not keep
        # stale external forces for one control step.
        if hasattr(self.simulator, "apply_ee_force"):
            self.simulator.apply_ee_force(self.ee_force_ext_world)
        if hasattr(self.simulator, "apply_base_force"):
            self.simulator.apply_base_force(self.base_force_ext_world)
        if hasattr(self.simulator, "apply_base_torque"):
            self.simulator.apply_base_torque(self.base_torque_ext_world)

        self.last_obs_buf[env_ids] = 0.0
        self.llast_obs_buf[env_ids] = 0.0
        for obs_slot in self.obs_history_slots:
            obs_slot[env_ids] = 0.0
        for critic_slot in self.critic_obs_slots:
            critic_slot[env_ids] = 0.0

        self.extras["episode"] = {}
        self.extras["episode"].update(episode_compliance_wrenches)
        if getattr(self,'interactions',None) is not None:
            from legged_gym.envs.b1z1.pilot_interactions import FAMILIES
            for family,name in enumerate(FAMILIES):
                self.extras['episode']['interaction/'+name+'_fraction']=(self.interactions.family[env_ids]==family).float().mean()
            self.extras['episode']['interaction/setup_rejected_fraction']=self.interactions.setup_rejected[env_ids].float().mean()
            self.interactions.reset(env_ids)
        if getattr(self, "compliance", None) is not None:
            reference = self.compliance.reference
            family_ids = reference.family_ids[env_ids]
            self.extras["episode"].update(reference.sampler.statistics(reference.profile[env_ids], family_ids))
            # Reset-event diagnostics only; never inserted into actor/history inputs.
            self.extras["compliance_sampling"] = {"env_ids": env_ids.clone(), "family_ids": family_ids.clone()}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.0
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.simulator.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        if self.cfg.domain_rand.use_domainrand_curriculum:
            phase_to_idx = {
                "joint_dynamics": 0.0,
                "mass_com": 1.0,
                "disturbance": 2.0,
                "complete": 3.0,
            }
            self.extras["episode"]["domain_rand_phase"] = phase_to_idx.get(
                self.simulator.domain_rand_phase,
                -1.0,
            )
            self.extras["episode"]["domain_rand_joint_dynamics_progress"] = (
                self.simulator.domain_rand_joint_dynamics_progress
            )
            self.extras["episode"]["domain_rand_mass_com_progress"] = (
                self.simulator.domain_rand_mass_com_progress
            )
            self.extras["episode"]["domain_rand_disturbance_progress"] = (
                self.simulator.domain_rand_disturbance_progress
            )
        self.extras["episode"]["ee_goal_radius"] = torch.mean(episode_ee_goal_sphere[:, 0])
        self.extras["episode"]["ee_goal_pitch"] = torch.mean(episode_ee_goal_sphere[:, 1])
        self.extras["episode"]["ee_goal_yaw"] = torch.mean(episode_ee_goal_sphere[:, 2])
        self.extras["episode"]["ee_force_ext_norm"] = episode_ee_force_ext_norm
        self.extras["episode"]["base_force_ext_norm"] = episode_base_force_ext_norm
        self.extras["episode"]["base_torque_ext_norm"] = episode_base_torque_ext_norm
        self.extras["episode"]["external_force_scale"] = self.external_force_scale
        self.extras["episode"]["force_randomization_active"] = float(self.force_randomization_active)
        self.extras["episode"]["contact_fail_rate"] = episode_contact_fail_rate
        self.extras["episode"]["roll_termination_rate"] = episode_roll_fail_rate
        self.extras["episode"]["pitch_termination_rate"] = episode_pitch_fail_rate
        self.extras["episode"]["minimum_height_termination_rate"] = episode_height_min_fail_rate
        self.extras["episode"]["maximum_height_termination_rate"] = episode_height_max_fail_rate
        self.extras["episode"].update(episode_ee_offset_diagnostics)
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        if self.cfg.domain_rand.randomize_ctrl_delay:
            self.action_queue[env_ids] *= 0.0
            self.action_delay[env_ids] = torch.randint(
                self.cfg.domain_rand.ctrl_delay_step_range[0],
                self.cfg.domain_rand.ctrl_delay_step_range[1] + 1,
                (len(env_ids),),
                device=self.device,
            )

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        for i, name in enumerate(self.reward_names):
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf, min=0.0)
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_observations(self):
        """Build UniFP actor, critic, and adaptation-target observations.

        Actor input is the stacked noisy proprioceptive history. The adaptation
        decoder is trained to predict `explicit_labels_buf`, matching original
        UniFP's `obs_pred`: base velocity, EE spherical position, EE force, and
        base force. The critic gets a privileged stack containing these labels,
        domain-randomization variables, contact/gait state, and the same current
        policy-facing commands.
        """
        self.llast_obs_buf.copy_(self.last_obs_buf)
        self.last_obs_buf.copy_(self.obs_buf)

        base_yaw_quat = self._get_base_yaw_quat()
        ee_center = self.get_ee_goal_spherical_center(base_yaw_quat)

        # UniFP represents the EE target/state in a yaw-aligned spherical frame
        # centered at the Z1 waist/workspace origin, not in raw world XYZ.
        ee_local_cart = quat_rotate_inverse(base_yaw_quat, self.simulator.ee_pos - ee_center)
        self.ee_pos_sphe_arm = cart2sphere(ee_local_cart)

        force_adjusted_target = get_force_adjusted_ee_target(self)
        ee_goal_offset_local = quat_rotate_inverse(
            base_yaw_quat,
            force_adjusted_target.effective_target - ee_center,
        )
        ee_goal_offset_sphere = cart2sphere(ee_goal_offset_local)

        phase = self._get_phase()
        self.compute_ref_state()
        sin_pos = torch.sin(2 * torch.pi * phase).unsqueeze(1)
        cos_pos = torch.cos(2 * torch.pi * phase).unsqueeze(1)
        
        body_orientation = self.get_body_orientation()
        dof_pos_err = (self.simulator.dof_pos[:, :17] - self.simulator.default_dof_pos[:, :17]) * self.obs_scales.dof_pos
        dof_vel = self.simulator.dof_vel[:, :17] * self.obs_scales.dof_vel

        # Current single-frame actor observation. The 34-D action history is
        # the coupled PACT position/torque action, never a force command.
        self.obs_buf = torch.cat(
            (
                body_orientation,
                self.simulator.base_ang_vel * self.obs_scales.ang_vel,
                dof_pos_err,
                dof_vel,
                sin_pos,
                cos_pos,
                self.actions,
                # Keep nominal commands last for the existing FiLM contract.
                *([self.compliance.profile] if getattr(self,"compliance",None) is not None else []),
                self.commands * self.commands_scale,
            ),
            dim=-1,
        )
        if self.obs_buf.shape[1] != self.cfg.env.num_observations:
            raise RuntimeError(
                f"B1Z1 PACT actor observation is {self.obs_buf.shape[1]}D, expected "
                f"{self.cfg.env.num_observations}D"
            )
        if self.add_noise:
            self.obs_buf += (2.0 * torch.rand_like(self.obs_buf) - 1.0) * self.noise_scale_vec

        # Like UniFP, learned disturbance labels use the yaw-aligned robot
        # frame, making them observable without exposing absolute heading.
        ee_force_local = quat_rotate_inverse(base_yaw_quat, self.ee_force_ext_world)
        base_wrench_local = torch.cat((
            quat_rotate_inverse(base_yaw_quat, self.base_force_ext_world),
            quat_rotate_inverse(base_yaw_quat, self.base_torque_ext_world),
        ), dim=-1)
        # Context labels: command-space velocity and EE pose, base wrench, EE force, and
        # four binary foot-contact indicators for the estimator BCE objective.
        # They are privileged during training and predicted from history later.
        # Match the privileged force block: no mass/CoM gravity compensation.
        base_velocity = torch.cat(
            (self.simulator.base_lin_vel[:, :2], self.simulator.base_ang_vel[:, 2:3]), dim=-1
        )
        contact_mask = self.simulator.foot_contacts.float()
        # Estimate terrain-relative sole clearance using the same target used
        # by UniFP. These labels are actor inputs through the context estimator,
        # but are deliberately excluded from disturbance FiLM conditioning.
        foot_heights = torch.clip(
            self.simulator.feet_pos[:, :, 2]
            - torch.mean(self.simulator.height_around_feet, dim=-1)
            - self.cfg.rewards.foot_height_offset,
            -1.0,
            1.0,
        )
        self.explicit_labels_buf = torch.cat(
            (
                # Explicit velocity uses the same component-wise normalized
                # representation as the [vx, vy, yaw-rate] command.
                base_velocity * self.base_velocity_scale,
                self.ee_pos_sphe_arm * self.ee_sphere_scale,
                base_wrench_local * self.base_wrench_scale,
                ee_force_local * self.obs_scales.ee_force,
                contact_mask,
                foot_heights,
            ),
            dim=-1,
        )
        if self.explicit_labels_buf.shape[1] != self.cfg.env.num_explicit_recon_obs:
            raise RuntimeError(
                f"B1Z1 PACT explicit target is {self.explicit_labels_buf.shape[1]}D, "
                f"expected {self.cfg.env.num_explicit_recon_obs}D"
            )

        mass_params = self._mass_params_buf
        mass_params.zero_()
        mass_params[:, 0:1] = self.simulator._added_base_mass
        mass_params[:, 1:4] = self.simulator._base_com_bias
        # Reuse a reserved critic/reconstruction channel for added gripper mass [kg].
        mass_params[:, 4:5] = self.simulator._added_gripper_mass
        stance_mask = self._get_gait_phase()

        # Keep the shared UniFP critic layout explicit and dimension checked.
        # PACT differs only where its method requires a 34-D coupled action,
        # six commands, and its explicit base-wrench labels.
        critic_components = (
            ("explicit_labels", self.explicit_labels_buf),
            # The next-frame privileged decoder learns this complete force
            # block; coupled PACT later extracts its prediction for the PINN.
            ("privileged_forces", self.get_privileged_force_observation()),
            ("reference_dof_error", self.simulator.dof_pos[:, :12] - self.ref_dof_pos),
            ("mass_com", mass_params),
            ("friction_offset", self.simulator._friction_values - self.friction_value_offset),
            ("motor_strength_offset", self.simulator._motor_strength[:, :17] - 1.0),
            ("stance", stance_mask),
            # Contacts are already present in explicit_labels.
            ("phase_sin", sin_pos),
            ("phase_cos", cos_pos),
            ("projected_gravity", self.simulator.projected_gravity),
            ("base_angular_velocity", self.simulator.base_ang_vel * self.obs_scales.ang_vel),
            ("dof_position_error", dof_pos_err),
            ("dof_velocity", dof_vel),
            ("actions", self.actions),
            ("commands", self.commands * self.commands_scale),
            ("ee_goal", ee_goal_offset_sphere * self.ee_sphere_scale),
            ("push_velocity", self.simulator._rand_push_vels),
            ("wrench_velocity", self.simulator._rand_wrench_vels),
            ("kp_scale", self.simulator._kp_scale - self.kp_scale_offset),
            ("kd_scale", self.simulator._kd_scale - self.kd_scale_offset),
            ("joint_armature", self.simulator._joint_armature),
            ("joint_friction", self.simulator._joint_friction),
            ("joint_damping", self.simulator._joint_damping),
        )
        if getattr(self,"compliance",None) is not None:
            critic_components += (("compliance_profile",self.compliance.profile),)
        critic_state = torch.cat([value for _, value in critic_components], dim=-1)
        if critic_state.shape[1] != self.cfg.env.num_critic_state_obs:
            layout = ", ".join(
                f"{name}={value.shape[1]}" for name, value in critic_components
            )
            raise RuntimeError(
                f"B1Z1 PACT critic state is {critic_state.shape[1]}D, expected "
                f"{self.cfg.env.num_critic_state_obs}D ({layout})"
            )
        self._critic_obs_buf.copy_(critic_state)
        critic_obs = self._critic_obs_buf

        # add height measurements to asymmetric critic if approperiate
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.simulator.base_pos[:, 2].unsqueeze(1) - 0.5 \
                                 - self.simulator.measured_heights, -1, 1.) * self.obs_scales.height_measurements

            if heights.shape[1] != self.cfg.env.num_height_obs:
                raise RuntimeError(
                    f"B1Z1 PACT terrain observation is {heights.shape[1]}D, expected "
                    f"{self.cfg.env.num_height_obs}D"
                )
            self._critic_height_obs.copy_(heights)

        if self._critic_height_obs.shape[1] > 0:
            critic_obs = torch.cat((critic_obs, self._critic_height_obs), dim=-1)


        if critic_obs.shape[1] != self.cfg.env.num_privileged_obs:
            raise RuntimeError(
                f"B1Z1 PACT privileged observation size mismatch: "
                f"got {critic_obs.shape[1]}, expected {self.cfg.env.num_privileged_obs}"
            )
        self._critic_obs_slot = (self._critic_obs_slot + 1) % len(self.critic_obs_slots)
        self.critic_obs_slots[self._critic_obs_slot].copy_(critic_obs[:, : self.cfg.env.num_privileged_obs])
        # Preserve deque semantics: concatenate slots in oldest -> newest order.
        ordered_critic_slots = self.critic_obs_slots[self._critic_obs_slot + 1 :] + self.critic_obs_slots[: self._critic_obs_slot + 1]
        self.privileged_obs_buf = torch.cat(ordered_critic_slots, dim=-1)

        self.llast_obs_hist.copy_(self.last_obs_hist)
        self.last_obs_hist.copy_(self.obs_history)
        self._obs_history_slot = (self._obs_history_slot + 1) % len(self.obs_history_slots)
        self.obs_history_slots[self._obs_history_slot].copy_(self.obs_buf)
        # Preserve deque semantics: concatenate slots in oldest -> newest order.
        ordered_obs_slots = self.obs_history_slots[self._obs_history_slot + 1 :] + self.obs_history_slots[: self._obs_history_slot + 1]
        self.obs_history = torch.cat(ordered_obs_slots, dim=-1)

    def _get_base_yaw_quat(self, env_ids=None):
        """Return yaw-only xyzw quaternions without full Euler conversion."""
        if env_ids is None:
            yaw = self.simulator.base_euler[:, 2]
            out = self._base_yaw_quat_buf
        else:
            n = len(env_ids)
            yaw = self.simulator.base_euler[env_ids, 2]
            out = self._base_yaw_quat_subset_buf[:n]
        half_yaw = 0.5 * yaw
        out[:, 0:2] = 0.0
        out[:, 2] = torch.sin(half_yaw)
        out[:, 3] = torch.cos(half_yaw)
        return out

    def set_viewer_camera(self, pos, lookat):
        """Set viewer camera position and direction."""
        self.simulator.set_viewer_camera(eye=pos, target=lookat)

    def set_camera(self, pos, lookat):
        """Set the play-script camera using the available Genesis camera path."""
        floating_camera = getattr(self.simulator, "_floating_camera", None)
        if floating_camera is not None:
            floating_camera.set_pose(pos=pos, lookat=lookat)
        else:
            self.set_viewer_camera(pos, lookat)

    def draw_ee_goal_debug_vis(self, env_ids=None):
        """Draw UniFP-style EE target markers in the Genesis viewer."""
        if self.headless or not self.cfg.env.render_ee_goal_debug:
            return
        scene = getattr(self.simulator, "_scene", None)
        if scene is None:
            return

        if env_ids is None:
            rendered_envs = getattr(self.cfg.viewer, "rendered_envs_idx", [0])
            env_ids = rendered_envs[: min(len(rendered_envs), 16)]
        if len(env_ids) == 0:
            return

        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        base_yaw_quat = self._get_base_yaw_quat(env_ids)
        # ee_center = self.simulator.base_pos[env_ids] + quat_apply(base_yaw_quat, self.ee_goal_center_offset[env_ids])
        ee_center = self.get_ee_goal_spherical_center(base_yaw_quat, env_ids)
        force_adjusted_target = get_force_adjusted_ee_target(self, env_ids)
        force_offset = force_adjusted_target.applied_offset
        ee_goal_offset_world = force_adjusted_target.effective_target
        ee_pos = self.simulator.ee_pos[env_ids]

        scene.clear_debug_objects()
        scene.draw_debug_spheres(
            self.curr_ee_goal_cart_world[env_ids],
            radius=0.05,
            color=(1.0, 1.0, 0.0, 0.8),
        )
        scene.draw_debug_spheres(
            ee_goal_offset_world,
            radius=0.05,
            color=(1.0, 0.0, 1.0, 0.8),
        )
        scene.draw_debug_spheres(
            ee_pos,
            radius=0.05,
            color=(0.0, 0.0, 1.0, 0.8),
        )
        scene.draw_debug_spheres(
            ee_center,
            radius=0.05,
            color=(0.0, 1.0, 1.0, 0.8),
        )
        if self.cfg.env.render_ee_frame_debug:
            tcp_from_link06 = self._get_debug_tcp_from_link06(env_ids)
            if tcp_from_link06 is not None:
                scene.draw_debug_spheres(
                    tcp_from_link06,
                    radius=0.035,
                    color=(1.0, 0.5, 0.0, 0.9),
                )

        force_vec = force_offset.detach().cpu().numpy()
        goal_pos = self.curr_ee_goal_cart_world[env_ids].detach().cpu().numpy()
        for pos, vec in zip(goal_pos, force_vec):
            if np.linalg.norm(vec) > 1.0e-4:
                scene.draw_debug_arrow(
                    pos,
                    vec=vec,
                    radius=0.01,
                    color=(1.0, 0.0, 1.0, 0.8),
                )

    def _get_debug_tcp_from_link06(self, env_ids):
        """Reconstruct the URDF TCP from link06 for checking fixed-link frame alignment."""
        robot = getattr(self.simulator, "_robot", None)
        if robot is None:
            return None
        link06_index = getattr(self, "_debug_link06_index", None)
        if link06_index is None:
            link06_index = None
            for link in robot.links:
                if link.name == "link06":
                    link06_index = link.idx - robot.link_start
                    break
            self._debug_link06_index = link06_index
        if link06_index is None:
            return None

        link06_pos = robot.get_links_pos()[:, link06_index, :][env_ids]
        link06_quat_gs = robot.get_links_quat()[:, link06_index, :][env_ids]
        link06_quat = torch.empty_like(link06_quat_gs)
        link06_quat[:, :3] = link06_quat_gs[:, 1:4]
        link06_quat[:, 3] = link06_quat_gs[:, 0]
        tcp_offset = torch.tensor(
            self.cfg.goal_ee.debug_tcp_from_link06_offset,
            device=self.device,
            dtype=link06_pos.dtype,
        ).repeat(len(env_ids), 1)
        return link06_pos + quat_apply(link06_quat, tcp_offset)

    def _pre_sim_step(self, actions):
        """Clip/store actor actions and optionally apply actuator delay."""
        actions = torch.clip(actions, -self.cfg.normalization.clip_actions, self.cfg.normalization.clip_actions).to(self.device)
        self.llast_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.actions[:] = actions[:]
        if self.cfg.domain_rand.randomize_ctrl_delay:
            # Genesis port inherits the HCR delay queue: the policy sees the
            # current observation but the simulator receives an older action.
            self.action_queue[:, 1:] = self.action_queue[:, :-1].clone()
            self.action_queue[:, 0] = actions.clone()
            actions = self.action_queue[self.all_env_ids, self.action_delay].clone()
        # Track the executed (possibly delayed) PD target, including default-held DOFs.
        self.dof_tracking_target.copy_(self.simulator.default_dof_pos)
        self.dof_tracking_target[:, :self.num_actions] += actions[:, :self.num_actions] * self.cfg.control.action_scale
        return actions

    def _post_physics_step_callback(self):
        """Periodic UniFP command updates after simulator state refresh."""
        env_ids = (
            self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0
        ).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        self._randomize_force_gains(env_ids)
        self._update_heading_command()
        self._step_contact_targets()
        self.update_curr_ee_goal()
        if self.cfg.domain_rand.push_robots:
            self.simulator.external_push_mask=(~self.interactions.controlled
                if getattr(self,'interactions',None) is not None else None)
            self.simulator.push_robots()

    def _resample_commands(self, env_ids):
        interaction=getattr(self,'interactions',None)
        if interaction is not None and not getattr(self,'_interaction_resetting',False):
            # Reset-time native sampling occurs before the new descriptor. During
            # a controlled episode, no unrelated command/goal changes occur.
            active=interaction.controlled[env_ids] & (self.episode_length_buf[env_ids]>0)
            interaction.keep_commands(env_ids[active])
            env_ids=env_ids[~active]
        if len(env_ids) == 0:
            return
        # Command slots 0:3 are base x/y/yaw velocity commands.
        self.commands[env_ids, 0] = torch_rand_float(*self.command_ranges["lin_vel_x"], (len(env_ids), 1), self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(*self.command_ranges["lin_vel_y"], (len(env_ids), 1), self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            # UniFP slots 3:6 are already EE spherical commands, so desired
            # heading is kept in a side buffer and converted to yaw rate.
            self.heading_commands[env_ids] = torch_rand_float(
                *self.command_ranges["heading"],
                (len(env_ids), 1),
                self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(*self.command_ranges["ang_vel_yaw"], (len(env_ids), 1), self.device).squeeze(1)

        # UniFP samples many standing commands; after force randomization starts
        # that probability increases so the force policy sees static balancing
        # cases under disturbance.
        zero_prob = self.cfg.commands.zero_vel_cmd_prob_after_force if self.force_randomization_active else self.cfg.commands.zero_vel_cmd_prob
        zero_mask = torch.rand(len(env_ids), device=self.device) < zero_prob
        zero_env_ids = env_ids[zero_mask]
        self.commands[zero_env_ids, :2] = 0.0
        if self.cfg.commands.heading_command:
            self.heading_commands[zero_env_ids] = self.simulator.base_euler[zero_env_ids, 2]
        else:
            self.commands[zero_env_ids, 2] = 0.0

        # Original UniFP snaps small sampled base commands to a full stop so
        # "standing" and "walking" are cleanly separated.
        if self.cfg.commands.heading_command:
            non_stop = (
                (torch.abs(self.commands[env_ids, 0]) > self.cfg.commands.lin_vel_x_clip)
                | (torch.abs(self.commands[env_ids, 1]) > self.cfg.commands.lin_vel_y_clip)
            )
        else:
            non_stop = (
                (torch.abs(self.commands[env_ids, 0]) > self.cfg.commands.lin_vel_x_clip)
                | (torch.abs(self.commands[env_ids, 1]) > self.cfg.commands.lin_vel_y_clip)
                | (torch.abs(self.commands[env_ids, 2]) > self.cfg.commands.ang_vel_yaw_clip)
            )
        stop_env_ids = env_ids[~non_stop]
        self.commands[stop_env_ids, :2] = 0.0
        if self.cfg.commands.heading_command:
            self.heading_commands[stop_env_ids] = self.simulator.base_euler[stop_env_ids, 2]
        else:
            self.commands[stop_env_ids, 2] = 0.0
        self._resample_ee_goal(env_ids)
        self._reset_progress_statistics(env_ids)

    def _update_heading_command(self):
        """PACT-style desired heading conversion without using UniFP command slot 3."""
        if not self.cfg.commands.heading_command:
            return
        forward = quat_apply(self.simulator.base_quat, self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        normalized_heading_error = wrap_to_pi(self.heading_commands - heading) / torch.pi
        yaw_rate_min, yaw_rate_max = self.command_ranges["ang_vel_yaw"]

        # Map [-pi, 0, pi] heading error to [min yaw rate, 0, max yaw rate].
        # The piecewise mapping preserves a zero command for zero error while
        # supporting asymmetric limits and curriculum-adjusted command ranges.
        self.commands[:, 2] = torch.where(
            normalized_heading_error >= 0.0,
            normalized_heading_error * yaw_rate_max,
            -normalized_heading_error * yaw_rate_min,
        ).clamp(min=yaw_rate_min, max=yaw_rate_max)

    def _resample_ee_goal(self, env_ids, is_init=False):
        """Sample a new EE spherical target and timing profile.

        UniFP commands the EE as radius/pitch/yaw around a yaw-aligned arm
        workspace origin. Non-initial samples are rejected if the interpolated
        path passes through the configured B1 body collision box or underground.
        """
        if len(env_ids) == 0:
            return
        init_env_ids = env_ids.clone()
        if is_init:
            # Original UniFP reset starts each episode from init_pos_start and
            # interpolates toward init_pos_end instead of beginning at the final
            # target immediately.
            self.ee_start_sphere[env_ids] = self.init_start_ee_sphere
            self.ee_goal_sphere[env_ids] = self.init_end_ee_sphere
            self.curr_ee_goal_sphere[env_ids] = self.init_start_ee_sphere
            self.commands[env_ids, 3:6] = self.curr_ee_goal_sphere[env_ids]
        else:
            self.ee_start_sphere[env_ids] = self.curr_ee_goal_sphere[env_ids]
            remaining_env_ids = env_ids
            for _ in range(10):
                self._resample_ee_goal_sphere_once(remaining_env_ids)
                rejection_mask = self.collision_check(remaining_env_ids)
                # Keep only rejected envs in the loop; accepted envs retain the
                # most recent sample and stop resampling.
                remaining_env_ids = remaining_env_ids[rejection_mask]
                if len(remaining_env_ids) == 0:
                    break
        self.goal_timer[env_ids] = 0.0
        self.traj_timesteps[env_ids] = torch_rand_float(*self.cfg.goal_ee.traj_time, (len(env_ids), 1), self.device).squeeze(1) / self.dt
        self.traj_total_timesteps[env_ids] = self.traj_timesteps[env_ids] + (
            torch_rand_float(*self.cfg.goal_ee.hold_time, (len(env_ids), 1), self.device).squeeze(1) / self.dt
        )
        self.curr_ee_goal_cart[init_env_ids] = sphere2cart(self.curr_ee_goal_sphere[init_env_ids])
        self._refresh_curr_ee_goal_world(init_env_ids)

    def _resample_ee_goal_sphere_once(self, env_ids):
        if len(env_ids) == 0:
            return
        self.ee_goal_sphere[env_ids, 0] = torch_rand_float(*self.cfg.goal_ee.ranges.pos_l, (len(env_ids), 1), self.device).squeeze(1)
        self.ee_goal_sphere[env_ids, 1] = torch_rand_float(*self.cfg.goal_ee.ranges.pos_p, (len(env_ids), 1), self.device).squeeze(1)
        self.ee_goal_sphere[env_ids, 2] = torch_rand_float(*self.cfg.goal_ee.ranges.pos_y, (len(env_ids), 1), self.device).squeeze(1)

    def collision_check(self, env_ids):
        """Return True for EE target paths that should be rejected."""
        if len(env_ids) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        # Check the whole linear spherical interpolation, not just the final
        # target, because intermediate EE targets can clip through the torso.
        ee_target_all_sphere = torch.lerp(
            self.ee_start_sphere[env_ids, :, None],
            self.ee_goal_sphere[env_ids, :, None],
            self.collision_check_t,
        ).squeeze(-1)
        ee_target_cart = sphere2cart(
            torch.permute(ee_target_all_sphere, (2, 0, 1)).reshape(-1, 3)
        ).reshape(self.num_collision_check_samples, -1, 3)
        collision_mask = torch.any(
            torch.logical_and(
                torch.all(ee_target_cart < self.collision_upper_limits, dim=-1),
                torch.all(ee_target_cart > self.collision_lower_limits, dim=-1),
            ),
            dim=0,
        )
        underground_mask = torch.any(ee_target_cart[..., 2] < self.underground_limit, dim=0)
        return collision_mask | underground_mask

    def update_curr_ee_goal(self):
        """Advance the EE trajectory and publish UniFP command slots."""
        self.goal_timer += 1
        done = self.goal_timer > self.traj_total_timesteps
        if torch.any(done):
            self._resample_ee_goal(done.nonzero(as_tuple=False).flatten())
        # ratio = (self.goal_timer / self.traj_timesteps).clamp(0.0, 1.0).unsqueeze(1)
        u = (self.goal_timer / self.traj_timesteps).clamp(0.0, 1.0)
        ratio = (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5).unsqueeze(1)
        self.curr_ee_goal_sphere = self.ee_start_sphere + ratio * (self.ee_goal_sphere - self.ee_start_sphere)
        self.curr_ee_goal_cart = sphere2cart(self.curr_ee_goal_sphere)
        self._refresh_curr_ee_goal_world()

        # Command vector layout: base velocity followed by the UniFP spherical
        # EE target. Force targets are deliberately absent.
        self.commands[:, 3:6] = self.curr_ee_goal_sphere

    def _refresh_curr_ee_goal_world(self, env_ids=None):
        """Refresh cached world-frame EE target positions from spherical commands."""
        invalidate_force_adjusted_ee_target_cache(self)
        if env_ids is None:
            env_ids = self.all_env_ids
        if len(env_ids) == 0:
            return
        base_yaw_quat = self._get_base_yaw_quat(env_ids)
        # UniFP spherical commands are yaw-aligned around the arm workspace
        # center, so only base yaw rotates the local target into world space.
        self.curr_ee_goal_cart_world[env_ids] = self.get_ee_goal_spherical_center(base_yaw_quat, env_ids) + quat_apply(
            base_yaw_quat,
            self.curr_ee_goal_cart[env_ids],
        )

    def get_ee_goal_spherical_center(self, base_yaw_quat, env_ids=None):
        """Return the Genesis-correct arm workspace center for EE spherical goals."""
        center = None
        if env_ids is None:
            center = torch.cat([self.simulator.base_pos[:, :2], torch.zeros(self.num_envs, 1, device=self.device)], dim=1)
            rotated_offset = quat_apply(base_yaw_quat, self.ee_goal_center_offset)
            center[:, :2] = center[:,:2] + rotated_offset[:,:2]
            terrain_z = torch.mean(self.simulator.measured_heights,dim=1)
            center[:, 2] = terrain_z + self.cfg.goal_ee.sphere_center.z_invariant_offset
            return center
        
        center = torch.cat([self.simulator.base_pos[env_ids, :2], torch.zeros(len(env_ids), 1, device=self.device)], dim=1)
        rotated_offset = quat_apply(base_yaw_quat, self.ee_goal_center_offset[env_ids])
        center[:, :2] = center[:,:2] + rotated_offset[:,:2]
        terrain_z = torch.mean(self.simulator.measured_heights[env_ids],dim=1)
        center[:, 2] = terrain_z + self.cfg.goal_ee.sphere_center.z_invariant_offset
        
        return center

    def get_body_orientation(self):
        return self.simulator.base_euler[:, :2]

    def _normalize_quat(self, quat):
        """Normalize xyzw quaternions defensively before orientation rewards."""
        return quat / torch.norm(quat, dim=-1, keepdim=True).clamp_min(1.0e-6)

    def _quat_conjugate(self, quat):
        """Return the conjugate of an xyzw quaternion batch."""
        quat_conj = quat.clone()
        quat_conj[:, :3] *= -1.0
        return quat_conj

    def _capture_default_ee_local_quat(self):
        """Capture canonical EE orientation relative to the UniFP base-yaw frame."""
        base_yaw_quat = self._get_base_yaw_quat()
        ee_quat = self._normalize_quat(self.simulator.ee_quat)
        return self._normalize_quat(quat_mul(self._quat_conjugate(base_yaw_quat), ee_quat))

    def get_walking_cmd_mask(self, env_ids=None, return_all=False):
        """Return envs whose base command is large enough to count as walking."""
        if env_ids is None:
            env_ids = self.all_env_ids
        walking_mask0 = torch.abs(self.commands[env_ids, 0]) > self.cfg.commands.lin_vel_x_clip
        walking_mask1 = torch.abs(self.commands[env_ids, 1]) > self.cfg.commands.lin_vel_y_clip
        walking_mask2 = torch.abs(self.commands[env_ids, 2]) > self.cfg.commands.ang_vel_yaw_clip
        walking_mask = walking_mask0 | walking_mask1 | walking_mask2
        if return_all:
            return walking_mask0, walking_mask1, walking_mask2, walking_mask
        return walking_mask

    def _step_contact_targets(self):
        """Advance the UniFP gait clock and pin it to phase zero while standing."""
        cycle_time = self.cfg.rewards.cycle_time
        standing_mask = ~self.get_walking_cmd_mask()
        self.gait_indices = torch.remainder(self.gait_indices + self.dt / cycle_time, 1.0)
        if not (getattr(getattr(self.cfg,'pilot_interactions',None),'enabled',False)
                and self.cfg.pilot_interactions.continuous_clock):
            self.gait_indices[standing_mask] = 0.0

    def _get_phase(self):
        """Return the persistent UniFP gait phase in [0, 1)."""
        return self.gait_indices

    def _get_gait_phase(self):
        """Return the original UniFP diagonal-trot stance mask.

        The mask is float-valued with 1 for stance and 0 for swing. The
        `target_joint_pos_thd` offset creates a double-support window around
        phase transitions, matching the Isaac Gym UniFP implementation.
        """
        phase = self._get_phase()
        sin_pos = torch.sin(2 * torch.pi * phase)
        sin_pos_l = sin_pos.clone() + self.cfg.rewards.target_joint_pos_thd
        sin_pos_r = sin_pos.clone() - self.cfg.rewards.target_joint_pos_thd

        stance_mask = torch.zeros((self.num_envs, 4), device=self.device)
        # Feet are ordered [FR, FL, RR, RL] in this Genesis port. Original UniFP
        # pairs FL/RR and FR/RL as diagonal stance groups.
        stance_mask[:, 1] = sin_pos_l >= 0
        stance_mask[:, 2] = sin_pos_l >= 0
        stance_mask[:, 0] = sin_pos_r < 0
        stance_mask[:, 3] = sin_pos_r < 0
        return stance_mask

    def compute_ref_state(self):
        """Compute the UniFP swing pose and command-scaled fore-aft sweep."""
        phase = self._get_phase()
        sin_pos = torch.sin(2 * torch.pi * phase)
        sin_pos_l = sin_pos.clone() + self.cfg.rewards.target_joint_pos_thd
        sin_pos_r = sin_pos.clone() - self.cfg.rewards.target_joint_pos_thd

        self.ref_dof_pos = self.simulator.default_dof_pos[:, :12].repeat(self.num_envs, 1).clone()
        scale_1 = self.cfg.rewards.target_joint_pos_scale / (1 - self.cfg.rewards.target_joint_pos_thd)
        scale_2 = scale_1 * 2
        idx = self.leg_dof_indices

        # Original UniFP zeros the stance half of each diagonal before applying
        # the sinusoidal swing offsets to thigh/calf reference joints.
        sin_pos_l[sin_pos_l > 0] = 0.0
        self.ref_dof_pos[:, idx["FL_thigh_joint"]] -= sin_pos_l * scale_1
        self.ref_dof_pos[:, idx["FL_calf_joint"]] += sin_pos_l * scale_2
        self.ref_dof_pos[:, idx["RR_thigh_joint"]] -= sin_pos_l * scale_1
        self.ref_dof_pos[:, idx["RR_calf_joint"]] += sin_pos_l * scale_2

        sin_pos_r[sin_pos_r < 0] = 0.0
        self.ref_dof_pos[:, idx["FR_thigh_joint"]] += sin_pos_r * scale_1
        self.ref_dof_pos[:, idx["FR_calf_joint"]] -= sin_pos_r * scale_2
        self.ref_dof_pos[:, idx["RL_thigh_joint"]] += sin_pos_r * scale_1
        self.ref_dof_pos[:, idx["RL_calf_joint"]] -= sin_pos_r * scale_2

        # Convert signed forward velocity commands into a bounded thigh-angle
        # amplitude. Only this added sweep receives the optimized phase lead;
        # the original UniFP lift/flexion and contact clock remain unshifted.
        sweep_phase = torch.remainder(
            phase + self.cfg.rewards.sweep_phase_lead,
            1.0,
        )
        raw_sweep = (
            self.cfg.rewards.sweep_velocity_gain
            * self.commands[:, 0]
            * torch.cos(2.0 * torch.pi * sweep_phase)
        )
        max_amplitude = self.cfg.rewards.max_sweep_amplitude
        sweep = torch.clamp(raw_sweep, min=-max_amplitude, max=max_amplitude)

        self.ref_dof_pos[:, idx["FR_thigh_joint"]] += sweep
        self.ref_dof_pos[:, idx["RL_thigh_joint"]] += sweep
        self.ref_dof_pos[:, idx["FL_thigh_joint"]] -= sweep
        self.ref_dof_pos[:, idx["RR_thigh_joint"]] -= sweep

    def set_training_iteration(self, iteration):
        """Set the checkpoint-aware PPO iteration used by reward schedules."""
        iteration = int(iteration)
        if iteration < 0:
            raise ValueError("training iteration must be nonnegative")
        self.training_iteration = iteration

    def _get_gait_guidance_multiplier(self, initial, final):
        """Geometrically decay one gait-guidance multiplier over PPO updates."""
        if not self.cfg.rewards.gait_guidance_decay_enabled:
            return 1.0

        duration = self.cfg.rewards.gait_guidance_decay_iterations
        progress = min(max(self.training_iteration / duration, 0.0), 1.0)
        if progress <= 0.0:
            return float(initial)
        if progress >= 1.0:
            return float(final)

        epsilon = 1.0e-12
        effective_initial = max(float(initial), epsilon)
        effective_final = max(float(final), epsilon)
        return effective_initial * math.exp(
            math.log(effective_final / effective_initial) * progress
        )

    def get_gait_guidance_multipliers(self):
        rewards = self.cfg.rewards
        return {
            "ref_dof_leg": self._get_gait_guidance_multiplier(
                rewards.ref_dof_leg_initial_multiplier,
                rewards.ref_dof_leg_final_multiplier,
            ),
            "feet_contact": self._get_gait_guidance_multiplier(
                rewards.feet_contact_initial_multiplier,
                rewards.feet_contact_final_multiplier,
            ),
        }

    def _randomize_force_gains(self, env_ids):
        """Randomize virtual impedance gains used to turn force into offsets."""
        if len(env_ids) == 0:
            return
        if self.cfg.commands.randomize_gripper_force_gains:
            self.gripper_force_kps[env_ids] = torch_rand_float(
                *self.cfg.commands.gripper_force_kp_range,
                (len(env_ids), 1),
                self.device,
            )
            if self.cfg.commands.gripper_prop_kd > 0:
                self.gripper_force_kds[env_ids] = self.gripper_force_kps[env_ids] * self.cfg.commands.gripper_prop_kd
            else:
                self.gripper_force_kds[env_ids] = torch_rand_float(
                    *self.cfg.commands.gripper_force_kd_range,
                    (len(env_ids), 1),
                    self.device,
                )
        if self.cfg.commands.randomize_base_force_gains:
            self.base_force_kps[env_ids] = torch_rand_float(
                *self.cfg.commands.base_force_kp_range,
                (len(env_ids), 1),
                self.device,
            )
            self.base_force_kds[env_ids] = torch_rand_float(
                *self.cfg.commands.base_force_kd_range,
                (len(env_ids), 1),
                self.device,
            )

    def _reset_force_events(self, env_ids):
        """Clear and resample timers for the external EE and base force streams."""
        if len(env_ids) == 0:
            return
        self.freed_envs_gripper_ext[env_ids] = False
        self.selected_env_ids_gripper_ext[env_ids] = False
        self.force_target_gripper_ext[env_ids] = 0.0
        self.push_end_time_gripper_ext[env_ids] = 0.0
        self.push_duration_gripper_ext[env_ids] = 0.0
        self.push_interval_gripper_ext[env_ids] = self._rand_force_interval(
            self.push_interval_gripper_ext_min,
            self.push_interval_gripper_ext_max,
            (len(env_ids),),
        )

        self.freed_envs_base_ext[env_ids] = False
        self.selected_env_ids_base_ext[env_ids] = False
        self.force_target_base_ext[env_ids] = 0.0
        self.push_end_time_base_ext[env_ids] = 0.0
        self.push_duration_base_ext[env_ids] = 0.0
        self.push_interval_base_ext[env_ids] = self._rand_force_interval(
            self.push_interval_base_ext_min,
            self.push_interval_base_ext_max,
            (len(env_ids),),
        )

        self.freed_envs_base_torque_ext[env_ids] = False
        self.selected_env_ids_base_torque_ext[env_ids] = False
        self.force_target_base_torque_ext[env_ids] = 0.0
        self.push_end_time_base_torque_ext[env_ids] = 0.0
        self.push_duration_base_torque_ext[env_ids] = 0.0
        self.push_interval_base_torque_ext[env_ids] = self._rand_force_interval(
            self.push_interval_base_ext_min,
            self.push_interval_base_ext_max,
            (len(env_ids),),
        )

    def _rand_force_interval(self, min_steps, max_steps, shape):
        low = int(min_steps)
        high = max(int(max_steps), low + 1)
        return torch.randint(low, high, shape, device=self.device)

    def _sample_force_target(self, env_ids, force_range, *, zero_z=False, z_scale=1.0, range_scale=1.0):
        """Sample a force target for command or external-force streams."""
        force_min, force_max = force_range
        target = torch_rand_float(force_min, force_max, (len(env_ids), 3), self.device) * range_scale
        if zero_z:
            target[:, 2] = 0.0
        else:
            target[:, 2] *= z_scale
        return target

    def _update_force_stream(
        self,
        env_ids_all,
        *,
        interval,
        interval_min,
        interval_max,
        duration,
        duration_min,
        duration_max,
        settling_time,
        forced_prob,
        selected,
        freed,
        target,
        output,
        force_range,
        zero_z=False,
        z_scale=1.0,
        range_scale=1.0,
    ):
        """Update one triangular UniFP force profile.

        A stream owns its interval, duration, selected/free masks, target, and
        output tensor. The original UniFP profile ramps 0 -> target, holds,
        then ramps target -> 0. Here it is used exclusively for disturbances.
        """
        new_env_ids = env_ids_all[(self.episode_length_buf[env_ids_all] % interval[env_ids_all]) == 0]
        if len(new_env_ids) > 0:
            # `forced_prob` controls whether this env receives the sampled
            # profile or is marked free/zero for this interval.
            freed[new_env_ids] = torch.rand(len(new_env_ids), device=self.device) > forced_prob
            target[new_env_ids] = self._sample_force_target(
                new_env_ids, force_range, zero_z=zero_z, z_scale=z_scale, range_scale=range_scale,
            )
            sampled_duration = torch_rand_float(duration_min, duration_max, (len(new_env_ids), 1), self.device).view(len(new_env_ids))
            max_duration = ((interval[new_env_ids].float() - settling_time) / 2.0).clamp_min(1.0)
            sampled_duration = torch.minimum(sampled_duration, max_duration)
            duration[new_env_ids] = sampled_duration
            selected[new_env_ids] = True
            self._force_push_end_time_for(output)[new_env_ids] = self.episode_length_buf[new_env_ids] + sampled_duration

        selected_env_ids = env_ids_all[selected[env_ids_all]]
        if len(selected_env_ids) > 0:
            end_time = self._force_push_end_time_for(output)

            # Ramp up until `end_time`.
            before_end = self.episode_length_buf[selected_env_ids] < end_time[selected_env_ids].to(torch.int32)
            step1_env_ids = selected_env_ids[before_end]
            if len(step1_env_ids) > 0:
                dur = duration[step1_env_ids].unsqueeze(-1)
                elapsed = self.episode_length_buf[step1_env_ids].unsqueeze(-1) - (end_time[step1_env_ids].unsqueeze(-1) - dur)
                output[step1_env_ids] = (target[step1_env_ids] / dur) * torch.clamp(elapsed, torch.zeros_like(dur), dur)

            # Ramp down after the configured settling plateau.
            after_settling = self.episode_length_buf[selected_env_ids] > (end_time[selected_env_ids] + settling_time).to(torch.int32)
            step2_env_ids = selected_env_ids[after_settling]
            if len(step2_env_ids) > 0:
                dur = duration[step2_env_ids].unsqueeze(-1)
                elapsed = self.episode_length_buf[step2_env_ids].unsqueeze(-1) - (end_time[step2_env_ids].unsqueeze(-1) + settling_time)
                output[step2_env_ids] = target[step2_env_ids] - (target[step2_env_ids] / dur) * torch.clamp(
                    elapsed,
                    torch.zeros_like(dur),
                    dur,
                )

            # Once the full profile is over, clear the stream and sample a new
            # interval before the next force event.
            finished = self.episode_length_buf[selected_env_ids] >= (
                end_time[selected_env_ids] + settling_time + duration[selected_env_ids]
            ).to(torch.int32)
            finished_env_ids = selected_env_ids[finished]
            if len(finished_env_ids) > 0:
                selected[finished_env_ids] = False
                target[finished_env_ids] = 0.0
                output[finished_env_ids] = 0.0
                end_time[finished_env_ids] = 0.0
                duration[finished_env_ids] = 0.0
                interval[finished_env_ids] = self._rand_force_interval(
                    interval_min,
                    interval_max,
                    (len(finished_env_ids),),
                )

        # if torch.any(freed):
        # Free envs are explicitly zeroed so old targets cannot leak across
        # intervals or resets.
        selected[freed] = False
        target[freed] = 0.0
        output[freed] = 0.0
        self._force_push_end_time_for(output)[freed] = 0.0
        duration[freed] = 0.0

    def _force_push_end_time_for(self, output):
        if output is self.ee_force_ext_world:
            return self.push_end_time_gripper_ext
        if output is self.base_torque_ext_world:
            return self.push_end_time_base_torque_ext
        return self.push_end_time_base_ext

    def _push_gripper(self, env_ids_all):
        """Update the external end-effector disturbance stream."""
        invalidate_force_adjusted_ee_target_cache(self)
        if self.cfg.commands.apply_ee_external_forces:
            self._update_force_stream(
                env_ids_all,
                interval=self.push_interval_gripper_ext,
                interval_min=self.push_interval_gripper_ext_min,
                interval_max=self.push_interval_gripper_ext_max,
                duration=self.push_duration_gripper_ext,
                duration_min=self.push_duration_gripper_ext_min,
                duration_max=self.push_duration_gripper_ext_max,
                settling_time=self.settling_time_force_gripper,
                forced_prob=self.cfg.commands.gripper_forced_prob_ext,
                selected=self.selected_env_ids_gripper_ext,
                freed=self.freed_envs_gripper_ext,
                target=self.force_target_gripper_ext,
                output=self.ee_force_ext_world,
                force_range=self.cfg.commands.max_push_force_xyz_gripper_ext,
                range_scale=self.external_force_scale,
            )
        else:
            self.ee_force_ext_world[env_ids_all] = 0.0
            self.selected_env_ids_gripper_ext[env_ids_all] = False
            self.force_target_gripper_ext[env_ids_all] = 0.0
        from legged_gym.envs.b1z1.compliance_task import mask_disturbance
        mask_disturbance(self, self.ee_force_ext_world, env_ids_all, ee=True)
        if getattr(self,'interactions',None) is not None:
            self.interactions.apply(self.ee_force_ext_world,env_ids_all,True)
        if hasattr(self.simulator, "apply_ee_force"):
            self.simulator.apply_ee_force(self.ee_force_ext_world)

    def _push_robot_base(self, env_ids_all):
        """Update the external base disturbance stream."""
        if self.cfg.commands.apply_base_external_forces:
            self._update_force_stream(
                env_ids_all,
                interval=self.push_interval_base_ext,
                interval_min=self.push_interval_base_ext_min,
                interval_max=self.push_interval_base_ext_max,
                duration=self.push_duration_base_ext,
                duration_min=self.push_duration_base_ext_min,
                duration_max=self.push_duration_base_ext_max,
                settling_time=self.settling_time_force_base,
                forced_prob=self.cfg.commands.base_forced_prob_ext,
                selected=self.selected_env_ids_base_ext,
                freed=self.freed_envs_base_ext,
                target=self.force_target_base_ext,
                output=self.base_force_ext_world,
                force_range=self.cfg.commands.max_push_force_xyz_base_ext,
                z_scale=self.cfg.commands.force_z_base_ext_scale,
                range_scale=self.external_force_scale,
            )
        else:
            self.base_force_ext_world[env_ids_all] = 0.0
            self.selected_env_ids_base_ext[env_ids_all] = False
            self.force_target_base_ext[env_ids_all] = 0.0
        from legged_gym.envs.b1z1.compliance_task import mask_disturbance
        mask_disturbance(self, self.base_force_ext_world, env_ids_all, ee=False)
        if getattr(self,'interactions',None) is not None:
            self.interactions.apply(self.base_force_ext_world,env_ids_all,False)
        if hasattr(self.simulator, "apply_base_force"):
            self.simulator.apply_base_force(self.base_force_ext_world)
        if self.cfg.commands.apply_base_external_torques:
            self._update_force_stream(
                env_ids_all,
                interval=self.push_interval_base_torque_ext,
                interval_min=self.push_interval_base_ext_min,
                interval_max=self.push_interval_base_ext_max,
                duration=self.push_duration_base_torque_ext,
                duration_min=self.push_duration_base_ext_min,
                duration_max=self.push_duration_base_ext_max,
                settling_time=self.settling_time_force_base,
                forced_prob=self.cfg.commands.base_torque_forced_prob_ext,
                selected=self.selected_env_ids_base_torque_ext,
                freed=self.freed_envs_base_torque_ext,
                target=self.force_target_base_torque_ext,
                output=self.base_torque_ext_world,
                force_range=self.cfg.commands.max_push_torque_xyz_base_ext,
                range_scale=self.external_force_scale,
            )
        else:
            self.base_torque_ext_world[env_ids_all] = 0.0
            self.selected_env_ids_base_torque_ext[env_ids_all] = False
            self.force_target_base_torque_ext[env_ids_all] = 0.0
        mask_disturbance(self, self.base_torque_ext_world, env_ids_all, ee=False)
        if getattr(self,'interactions',None) is not None:
            self.interactions.apply(self.base_torque_ext_world,env_ids_all,False)
        if hasattr(self.simulator, "apply_base_torque"):
            self.simulator.apply_base_torque(self.base_torque_ext_world)

    def _reset_dofs(self, env_ids):
        """Reset B1/Z1 DOFs with original UniFP perturbation structure."""
        dof_pos = self.simulator.default_dof_pos.repeat(len(env_ids), 1)
        leg_low, leg_high = self.cfg.init_state.leg_dof_pos_perturb_range
        arm_low, arm_high = self.cfg.init_state.arm_dof_pos_perturb_range
        # Add a small joint-angle offset while preserving the crouched default.
        # Multiplying by [-0.15, 0.15] collapses the legs toward q=0 and causes
        # the high-gain PD controller to launch the robot on its first step.
        dof_pos[:, :12] = self.simulator.default_dof_pos[:, :12].repeat(len(env_ids), 1) + torch_rand_float(
            leg_low,
            leg_high,
            (len(env_ids), 12),
            self.device,
        )
        # Arm joints are perturbed additively; gripper joints remain at default.
        dof_pos[:, 12:17] += torch_rand_float(
            arm_low,
            arm_high,
            (len(env_ids), self.num_actions - 12),
            self.device,
        )
        dof_vel = torch.zeros_like(dof_pos)
        self.simulator.reset_dofs(env_ids, dof_pos, dof_vel)

    def _reset_root_states(self, env_ids):
        """Reset base pose at the terrain origin and sample initial velocities."""
        base_pos = self.simulator.base_init_pos.reshape(1, -1).repeat(len(env_ids), 1)
        base_pos += self.simulator._env_origins[env_ids]
        base_pos[:, :2] += torch_rand_float(-0.5, 0.5, (len(env_ids), 2), self.device)
        # Original UniFP randomizes initial yaw while keeping roll/pitch at zero.
        rand_yaw = self.cfg.init_state.rand_yaw_range * torch_rand_float(
            -1.0,
            1.0,
            (len(env_ids), 1),
            self.device,
        ).squeeze(1)
        base_quat = quat_from_euler_xyz(
            torch.zeros_like(rand_yaw),
            torch.zeros_like(rand_yaw),
            rand_yaw,
        )
        base_lin_vel = torch_rand_float(-0.1, 0.1, (len(env_ids), 3), self.device)
        base_ang_vel = torch_rand_float(-0.1, 0.1, (len(env_ids), 3), self.device)
        self.simulator.reset_root_states(env_ids, base_pos, base_quat, base_lin_vel, base_ang_vel)

    def _update_terrain_curriculum(self, env_ids):
        """PACT/legged-gym terrain curriculum retained for Genesis training."""
        if not self.init_done:
            return
        distance = torch.norm(self.simulator.base_pos[env_ids, :2] - self.simulator._env_origins[env_ids, :2], dim=1)
        move_up = distance > self.simulator._terrain.env_length / 2
        move_down = distance < torch.norm(self.commands[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        self.simulator.update_terrain_curriculum(env_ids, move_up, move_down & ~move_up)

    def _update_command_curriculum(self, env_ids):
        """Expand base velocity command ranges when tracking is good enough."""
        if "tracking_lin_vel_force_world" not in self.episode_sums:
            return
        mean_tracking = torch.mean(self.episode_sums["tracking_lin_vel_force_world"][env_ids]) / self.max_episode_length
        if mean_tracking > self.cfg.commands.curriculum_threshold * self.reward_scales["tracking_lin_vel_force_world"]:
            for key in ["lin_vel_x", "lin_vel_y", "ang_vel_yaw"]:
                self.command_ranges[key][0] = np.clip(self.command_ranges[key][0] - 0.2, -self.cfg.commands.max_curriculum, 0.0)
                self.command_ranges[key][1] = np.clip(self.command_ranges[key][1] + 0.2, 0.0, self.cfg.commands.max_curriculum)

    def step_reward_curriculum(self, num_iters):
        """Cosine-ramp selected reward scales during training."""
        if not self.use_reward_curriculum:
            return
        if num_iters < self.reward_warmup_steps:
            alpha = 0.0
        else:
            alpha = np.clip((num_iters - self.reward_warmup_steps) / max(1, self.reward_curr_steps), 0.0, 1.0)
            alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
        for key in self.reward_curr_keys:
            if key in self.reward_scales:
                low, high = self.reward_curr_bounds[key]
                self.reward_scales[key] = (low + (high - low) * alpha) * self.dt

    def _prepare_reward_function(self):
        # Map the configurable weight to the existing reward/log name, once.
        compliance_weight = self.reward_scales.pop("compliance_ee_velocity_weight", 0.0)
        if self.cfg.compliance.enabled:
            self.reward_scales["tracking_compliant_ee_velocity"] = compliance_weight
        # Position-only variants have no learned FF command to supervise.
        if self.cfg.env.num_policy_actions == self.num_actions:
            self.reward_scales.pop("tracking_arm_feedforward", None)
        for key in list(self.reward_scales.keys()):
            if self.reward_scales[key] == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        self.reward_functions = []
        self.reward_names = []
        for name in self.reward_scales.keys():
            if name == "termination":
                continue
            self.reward_names.append(name)
            self.reward_functions.append(getattr(self, "_reward_" + name))
        self.episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for name in self.reward_scales.keys()
        }

    def _get_noise_scale_vec(self):
        noise_vec = torch.zeros(self.cfg.env.num_observations, device=self.device)
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:2] = noise_scales.gravity * noise_level
        noise_vec[2:5] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[5:22] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[22:39] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel

        self.height_noise_vec = torch.zeros(self.simulator._num_height_points, device=self.device)

        if self.cfg.terrain.measure_heights:
            self.height_noise_vec[:] = noise_scales.height_measurements * noise_level * self.obs_scales.height_measurements

        return noise_vec

    def _init_buffers(self):
        self.common_step_counter = 0
        self.extras = {}
        self.all_env_ids = torch.arange(self.num_envs, device=self.device)
        self.forward_vec = torch.zeros(self.num_envs, 3, device=self.device)
        self.forward_vec[:, 0] = 1.0
        self.fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.contact_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.roll_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pitch_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.height_min_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.height_max_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Counts consecutive control steps with termination contact.
        # Clearing this counter when contact disappears implements patience.
        self.termination_contact_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, device=self.device)
        self.heading_commands = torch.zeros(self.num_envs, device=self.device)
        # The estimator, command observation, actor, and FiLM all share this
        # [linear x, linear y, angular yaw] normalization contract.
        self.base_velocity_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device,
        )
        self.commands_scale = torch.cat((
            self.base_velocity_scale,
            torch.tensor(
                [
                self.obs_scales.ee_sphe_radius_cmd,
                self.obs_scales.ee_sphe_pitch_cmd,
                self.obs_scales.ee_sphe_yaw_cmd,
                ],
                device=self.device,
            ),
        ))
        self.ee_sphere_scale = torch.tensor(
            [
                self.obs_scales.ee_sphe_radius_cmd,
                self.obs_scales.ee_sphe_pitch_cmd,
                self.obs_scales.ee_sphe_yaw_cmd,
            ],
            device=self.device,
        )
        self.base_wrench_scale = torch.tensor(
            [self.obs_scales.base_force] * 3 + [self.obs_scales.base_force] * 3,
            device=self.device,
        )
        self.actions = torch.zeros(
            self.num_envs, self.cfg.env.num_policy_actions, device=self.device
        )
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_tracking_target = self.simulator.default_dof_pos.expand_as(self.simulator.dof_pos).clone()
        self.llast_actions = torch.zeros_like(self.actions)
        # Random branch biases are always sampled from these clean weights,
        # never from a previously biased reset. The tradeoff curriculum, when
        # enabled, updates the clean baseline before randomization.
        self.simulator.feedforward_tau_weight_clean = torch.ones_like(
            self.simulator.feedforward_tau_weight
        )
        self.simulator.feedback_tau_weight_clean = torch.ones_like(
            self.simulator.feedback_tau_weight
        )
        self.feet_air_time = torch.zeros(self.num_envs, len(self.simulator.feet_indices), device=self.device)
        # Boolean previous-step foot-contact latch. Keeping this bool avoids
        # ambiguous reward dtype changes when contact rewards reuse the buffer.
        self.last_contacts = torch.zeros(
            self.num_envs,
            len(self.simulator.feet_indices),
            dtype=torch.bool,
            device=self.device,
        )
        # Original UniFP uses a persistent phase variable instead of deriving
        # phase directly from episode time. The phase only advances while a
        # walking command is active and is reset to zero for standing commands.
        self.gait_indices = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Rolling net displacement rejects stationary shuffling and alternating
        # velocity that does not move the base along the commanded direction.
        self.progress_window_s = 0.40
        self.progress_window_steps = max(
            1, int(round(self.progress_window_s / self.dt))
        )
        self.progress_delta_buffer = torch.zeros(
            self.num_envs, self.progress_window_steps, 2, device=self.device
        )
        self.progress_desired_buffer = torch.zeros_like(self.progress_delta_buffer)
        self.progress_valid_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.progress_buffer_index = 0
        self.last_progress_base_pos = self.simulator.base_pos[:, :2].clone()
        self._progress_update_step = -1

        self.obs_history_slots = [
            torch.zeros(self.num_envs, self.cfg.env.num_observations, device=self.device)
            for _ in range(self.cfg.env.num_obs_hist)
        ]
        self._obs_history_slot = self.cfg.env.num_obs_hist - 1
        self.obs_history = torch.zeros(self.num_envs, self.cfg.env.num_observations * self.cfg.env.num_obs_hist, device=self.device)
        self.last_obs_buf = torch.zeros_like(self.obs_buf)
        self.llast_obs_buf = torch.zeros_like(self.obs_buf)
        self.last_obs_hist = torch.zeros_like(self.obs_history)
        self.llast_obs_hist = torch.zeros_like(self.obs_history)

        self.critic_obs_slots = [
            torch.zeros(self.num_envs, self.cfg.env.num_privileged_obs, device=self.device)
            for _ in range(self.cfg.env.num_priv_stack)
        ]
        self._critic_obs_slot = self.cfg.env.num_priv_stack - 1
        expected_privileged_obs = self.cfg.env.num_critic_state_obs + self.cfg.env.num_height_obs
        if expected_privileged_obs != self.cfg.env.num_privileged_obs:
            raise ValueError(
                "B1Z1 PACT privileged-observation config is inconsistent: "
                f"state ({self.cfg.env.num_critic_state_obs}) + heights "
                f"({self.cfg.env.num_height_obs}) != total ({self.cfg.env.num_privileged_obs})"
            )
        configured_height_points = (
            len(self.cfg.terrain.measured_points_x) * len(self.cfg.terrain.measured_points_y)
        )
        if configured_height_points != self.cfg.env.num_height_obs:
            raise ValueError(
                f"B1Z1 PACT terrain grid contains {configured_height_points} points, "
                f"expected {self.cfg.env.num_height_obs}"
            )
        self._critic_obs_buf = torch.zeros(
            self.num_envs, self.cfg.env.num_critic_state_obs, device=self.device
        )
        self._critic_height_obs = torch.zeros(
            self.num_envs, self.cfg.env.num_height_obs, device=self.device
        )
        self._mass_params_buf = torch.zeros(self.num_envs, 22, device=self.device)
        self.privileged_obs_buf = torch.zeros(
            self.num_envs,
            self.cfg.env.num_privileged_obs * self.cfg.env.num_priv_stack,
            device=self.device,
        )
        self.explicit_labels_buf = torch.zeros(self.num_envs, self.cfg.env.num_explicit_recon_obs, device=self.device)
        # Evaluation defaults to iteration zero until the runner supplies the
        # restored/current PPO iteration.
        self.training_iteration = 0
        init_staged_force_curriculum(self)

        self.leg_dof_indices = {
            name: self.cfg.asset.dof_names.index(name)
            for name in (
                "FL_thigh_joint",
                "FL_calf_joint",
                "FR_thigh_joint",
                "FR_calf_joint",
                "RL_thigh_joint",
                "RL_calf_joint",
                "RR_thigh_joint",
                "RR_calf_joint",
            )
        }
        self.ref_dof_pos = self.simulator.default_dof_pos[:, :12].repeat(self.num_envs, 1)
        self.ee_goal_center_offset = torch.tensor(
            [
                self.cfg.goal_ee.sphere_center.x_offset,
                self.cfg.goal_ee.sphere_center.y_offset,
                self.cfg.goal_ee.sphere_center.z_invariant_offset,
            ],
            device=self.device,
        ).repeat(self.num_envs, 1)
        self.init_start_ee_sphere = torch.tensor(self.cfg.goal_ee.ranges.init_pos_start, device=self.device).unsqueeze(0)
        self.init_end_ee_sphere = torch.tensor(self.cfg.goal_ee.ranges.init_pos_end, device=self.device).unsqueeze(0)
        self.ee_goal_sphere = self.init_end_ee_sphere.repeat(self.num_envs, 1)
        self.curr_ee_goal_sphere = self.ee_goal_sphere.clone()
        self.ee_start_sphere = self.ee_goal_sphere.clone()
        self.curr_ee_goal_cart = sphere2cart(self.curr_ee_goal_sphere)
        self.curr_ee_goal_cart_world = torch.zeros_like(self.curr_ee_goal_cart)
        self._base_yaw_quat_buf = torch.zeros(self.num_envs, 4, device=self.device)
        self._base_yaw_quat_buf[:, 3] = 1.0
        self._base_yaw_quat_subset_buf = torch.zeros_like(self._base_yaw_quat_buf)
        self._base_yaw_quat_subset_buf[:, 3] = 1.0
        # Default EE orientation is captured once from the canonical initialized
        # robot and stored in the base-yaw frame used by UniFP EE commands.
        self.default_ee_local_quat = self._capture_default_ee_local_quat()
        self.ee_pos_sphe_arm = torch.zeros_like(self.curr_ee_goal_cart)
        self.collision_lower_limits = torch.tensor(
            self.cfg.goal_ee.collision_lower_limits,
            device=self.device,
            dtype=torch.float,
        )
        self.collision_upper_limits = torch.tensor(
            self.cfg.goal_ee.collision_upper_limits,
            device=self.device,
            dtype=torch.float,
        )
        self.underground_limit = self.cfg.goal_ee.underground_limit
        self.num_collision_check_samples = self.cfg.goal_ee.num_collision_check_samples
        self.collision_check_t = torch.linspace(
            0.0,
            1.0,
            self.num_collision_check_samples,
            device=self.device,
        )[None, None, :]
        self.traj_timesteps = torch.ones(self.num_envs, device=self.device) / self.dt
        self.traj_total_timesteps = self.traj_timesteps.clone()
        self.goal_timer = torch.zeros(self.num_envs, device=self.device)

        self.ee_force_ext_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.base_force_ext_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.base_torque_ext_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.freed_envs_gripper_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.selected_env_ids_gripper_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.push_interval_gripper_ext = self._rand_force_interval(
            self.push_interval_gripper_ext_min,
            self.push_interval_gripper_ext_max,
            (self.num_envs,),
        )
        self.push_end_time_gripper_ext = torch.zeros(self.num_envs, device=self.device)
        self.push_duration_gripper_ext = torch.zeros(self.num_envs, device=self.device)
        self.force_target_gripper_ext = torch.zeros(self.num_envs, 3, device=self.device)

        self.freed_envs_base_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.selected_env_ids_base_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.push_interval_base_ext = self._rand_force_interval(
            self.push_interval_base_ext_min,
            self.push_interval_base_ext_max,
            (self.num_envs,),
        )
        self.push_end_time_base_ext = torch.zeros(self.num_envs, device=self.device)
        self.push_duration_base_ext = torch.zeros(self.num_envs, device=self.device)
        self.force_target_base_ext = torch.zeros(self.num_envs, 3, device=self.device)
        self.freed_envs_base_torque_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.selected_env_ids_base_torque_ext = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.push_interval_base_torque_ext = self._rand_force_interval(
            self.push_interval_base_ext_min, self.push_interval_base_ext_max, (self.num_envs,)
        )
        self.push_end_time_base_torque_ext = torch.zeros(self.num_envs, device=self.device)
        self.push_duration_base_torque_ext = torch.zeros(self.num_envs, device=self.device)
        self.force_target_base_torque_ext = torch.zeros(self.num_envs, 3, device=self.device)
        self.gripper_force_kps = torch_rand_float(*self.cfg.commands.gripper_force_kp_range, (self.num_envs, 1), self.device)
        self.gripper_force_kds = torch_rand_float(*self.cfg.commands.gripper_force_kd_range, (self.num_envs, 1), self.device)
        self.base_force_kps = torch_rand_float(*self.cfg.commands.base_force_kp_range, (self.num_envs, 1), self.device)
        self.base_force_kds = torch_rand_float(*self.cfg.commands.base_force_kd_range, (self.num_envs, 1), self.device)
        self._randomize_force_gains(self.all_env_ids)

        self.z1_arm_jacobian = torch.zeros(
            self.num_envs,
            3,
            6,
            device=self.device,
            dtype=torch.float,
        )

        self.leg_jacobians = torch.zeros((self.num_envs, 4, 3, 3), dtype=torch.float, device=self.device)
        self._abad_link_length = torch.tensor(self.cfg.asset.abad_link_length, device=self.device, dtype=torch.float)
        self._hip_link_length = torch.tensor(self.cfg.asset.hip_link_length, device=self.device, dtype=torch.float)
        self._knee_link_length = torch.tensor(self.cfg.asset.knee_link_length, device=self.device, dtype=torch.float)
        self._leg_side_sign = torch.tensor(self.cfg.asset.side_signs, device=self.device, dtype=torch.float).view(1, 4)

        self.prev_ee_error = torch.zeros(
            self.num_envs,
            device=self.device,
            dtype=torch.float,
        )
        init_ee_force_target_diagnostics(self)
        self.prev_impedance_ee_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.prev_impedance_ee_vel = torch.zeros_like(self.prev_impedance_ee_pos)
        self.prev_impedance_target = self.curr_ee_goal_cart.clone()
        self.prev_impedance_target_vel = torch.zeros_like(self.prev_impedance_ee_pos)

        # Taken from b1z1 URDF, hardcoded for now...
        self.z1_link00_offset = torch.tensor(
            [0.3000, 0.0000, 0.0900],
            device=self.device,
            dtype=torch.float,
        )
        # Same nominal local Z1 waist center used by the spherical command.
        self.z1_workspace_center_local = torch.tensor(
            [0.3000, 0.0000, 0.1485], device=self.device, dtype=torch.float
        )
        self.z1_joint_offsets = torch.tensor(
            [
                [0.0000, 0.0000, 0.0585],
                [0.0000, 0.0000, 0.0450],
                [-0.3500, 0.0000, 0.0000],
                [0.2180, 0.0000, 0.0570],
                [0.0700, 0.0000, 0.0000],
                [0.0492, 0.0000, 0.0000],
            ],
            device=self.device,
            dtype=torch.float,
        )
        self.z1_joint_axes = torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            device=self.device,
            dtype=torch.float,
        )
        self.z1_ee_offset = torch.tensor(
            [0.0510 + 0.1350, 0.0000, 0.0000],
            device=self.device,
            dtype=torch.float,
        )

        self.noise_scale_vec = self._get_noise_scale_vec()
        self.add_noise = self.cfg.noise.add_noise

        if self.cfg.domain_rand.randomize_ctrl_delay:
            self.action_queue = torch.zeros(
                self.num_envs,
                self.cfg.domain_rand.ctrl_delay_step_range[1] + 1,
                2 * self.num_actions,
                device=self.device,
            )
            self.action_delay = torch.randint(
                self.cfg.domain_rand.ctrl_delay_step_range[0],
                self.cfg.domain_rand.ctrl_delay_step_range[1] + 1,
                (self.num_envs,),
                device=self.device,
            )
    def _parse_cfg(self, cfg, sim_device):
        self.dt = cfg.control.dt
        self.debug = cfg.env.debug
        self.num_obs_hist = cfg.env.num_obs_hist
        self.num_crit_obs_stack = cfg.env.num_priv_stack
        self.num_pred_obs = cfg.env.num_pred_obs
        self.num_exp_labels = cfg.env.num_explicit_recon_obs
        self.obs_scales = cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(cfg.rewards.scales)
        self.use_reward_curriculum = cfg.rewards.use_reward_curriculum
        self.reward_curr_keys = cfg.rewards.reward_curriculum.curr_reward_keys
        self.reward_curr_bounds = cfg.rewards.reward_curriculum.curr_reward_bounds
        self.reward_curr_steps = cfg.rewards.reward_curriculum.curr_steps
        self.reward_warmup_steps = cfg.rewards.reward_curriculum.warmup_steps
        self.command_ranges = class_to_dict(cfg.commands.ranges)
        self.max_episode_length_s = cfg.env.episode_length_s
        self.max_episode_length = int(np.ceil(self.max_episode_length_s / self.dt))
        self.friction_value_offset = (cfg.domain_rand.friction_range[0] + cfg.domain_rand.friction_range[1]) / 2
        self.kp_scale_offset = (cfg.domain_rand.kp_range[0] + cfg.domain_rand.kp_range[1]) / 2
        self.kd_scale_offset = (cfg.domain_rand.kd_range[0] + cfg.domain_rand.kd_range[1]) / 2
        cfg.domain_rand.push_interval = np.ceil(cfg.domain_rand.push_interval_s / self.dt)
        cfg.runner_steps_per_iter = 24
        self.push_interval_gripper_ext_min = np.ceil(cfg.commands.push_gripper_interval_s_ext[0] / self.dt)
        self.push_interval_gripper_ext_max = np.ceil(cfg.commands.push_gripper_interval_s_ext[1] / self.dt)
        self.push_duration_gripper_ext_min = np.ceil(cfg.commands.push_gripper_duration_s_ext[0] / self.dt)
        self.push_duration_gripper_ext_max = np.ceil(cfg.commands.push_gripper_duration_s_ext[1] / self.dt)
        self.settling_time_force_gripper = np.ceil(cfg.commands.settling_time_force_gripper_s / self.dt)
        self.push_interval_base_ext_min = np.ceil(cfg.commands.push_base_interval_s_ext[0] / self.dt)
        self.push_interval_base_ext_max = np.ceil(cfg.commands.push_base_interval_s_ext[1] / self.dt)
        self.push_duration_base_ext_min = np.ceil(cfg.commands.push_base_duration_s_ext[0] / self.dt)
        self.push_duration_base_ext_max = np.ceil(cfg.commands.push_base_duration_s_ext[1] / self.dt)
        self.settling_time_force_base = np.ceil(cfg.commands.settling_time_force_base_s / self.dt)

        self.wb_dim = cfg.env.whole_body_dim
        self.grf_dim = cfg.env.grf_dim

        if cfg.rewards.cycle_time <= 0.0:
            raise ValueError("rewards.cycle_time must be positive")
        if cfg.rewards.sweep_velocity_gain < 0.0:
            raise ValueError("rewards.sweep_velocity_gain must be nonnegative")
        if cfg.rewards.max_sweep_amplitude < 0.0:
            raise ValueError("rewards.max_sweep_amplitude must be nonnegative")
        if cfg.rewards.gait_guidance_decay_iterations <= 0:
            raise ValueError("rewards.gait_guidance_decay_iterations must be positive")
        if not 0.0 <= cfg.control.pact_weight_bias_min <= cfg.control.pact_weight_bias_max:
            raise ValueError("control PACT weight biases must satisfy 0 <= min <= max")
        if not 0.0 <= cfg.control.pact_balanced_prob <= 1.0:
            raise ValueError("control.pact_balanced_prob must be in [0, 1]")
        for name in (
            "ref_dof_leg_initial_multiplier",
            "ref_dof_leg_final_multiplier",
            "feet_contact_initial_multiplier",
            "feet_contact_final_multiplier",
        ):
            if getattr(cfg.rewards, name) < 0.0:
                raise ValueError(f"rewards.{name} must be nonnegative")
        self.tradeoff_lowerbounds = torch.tensor(cfg.control.tradeoff_init_weights, device=sim_device)
        self.tradeoff_upperbounds = torch.tensor(cfg.control.tradeoff_final_weights, device=sim_device)
        self.tradeoff_num_steps = max(1, int(cfg.control.tradeoff_steps))
        self.tradeoff_bound_diff = self.tradeoff_upperbounds - self.tradeoff_lowerbounds
        self.use_tradeoff = cfg.control.use_tradeoff_curriculum
        self.tradeoff_step_ctr = torch.zeros((cfg.env.num_envs, 1), device=sim_device)

    def step_tradeoff_curriculum(self, env_ids):
        """Advance position/torque mixing after successful velocity tracking.

        This is the existing PACT curriculum, retained here because it changes
        the actual torque composition observed by the whole-body loss.
        """
        # This task names the retained PACT tracking term after its
        # disturbance-aware implementation; use the registered reward key.
        tracking_key = "tracking_lin_vel_force_world"
        tracking = self.episode_sums[tracking_key][env_ids] / self.max_episode_length
        success = tracking > self.cfg.control.tradeoff_threshold * self.reward_scales[tracking_key]
        self.tradeoff_step_ctr[env_ids[success]] = torch.clamp(
            self.tradeoff_step_ctr[env_ids[success]] + 1.0, max=float(self.tradeoff_num_steps)
        )
        fraction = self.tradeoff_step_ctr[env_ids] / float(self.tradeoff_num_steps)
        weights = self.tradeoff_lowerbounds + fraction * self.tradeoff_bound_diff
        self.simulator.feedforward_tau_weight_clean[env_ids] = weights[:, :1]
        self.simulator.feedback_tau_weight_clean[env_ids] = weights[:, 1:2]
        self.simulator.feedforward_tau_weight[env_ids] = weights[:, :1]
        self.simulator.feedback_tau_weight[env_ids] = weights[:, 1:2]

    def _randomize_pact_torque_weights(self, env_ids):
        """Apply Go2-PACT's reset-time bias to coupled output contributions.

        Non-balanced environments receive an equal-and-opposite bias around
        their clean branch weights, preserving the total contribution while
        favoring either feedforward or feedback torque.
        """
        if len(env_ids) == 0:
            return

        control = self.cfg.control
        device = self.simulator.feedforward_tau_weight.device
        count = len(env_ids)
        balanced = torch.rand(count, device=device) < control.pact_balanced_prob
        bias_feedforward = torch.rand(count, device=device) <= 0.5
        bias = torch.empty(count, device=device).uniform_(
            control.pact_weight_bias_min, control.pact_weight_bias_max
        )

        feedforward = self.simulator.feedforward_tau_weight_clean[env_ids].squeeze(-1)
        feedback = self.simulator.feedback_tau_weight_clean[env_ids].squeeze(-1)
        signed_bias = torch.where(bias_feedforward, bias, -bias)
        signed_bias = torch.where(balanced, torch.zeros_like(signed_bias), signed_bias)

        self.simulator.feedforward_tau_weight[env_ids] = (
            feedforward + signed_bias
        ).unsqueeze(-1)
        self.simulator.feedback_tau_weight[env_ids] = (
            feedback - signed_bias
        ).unsqueeze(-1)

    # Rewards
    def _reward_tracking_lin_vel_force_world(self):
        # No external impedance wrapper: disturbance does not shift velocity
        # commands. The coupled action policy must reject it itself.
        if getattr(self,"compliance",None) is not None and self.compliance.target is not None:
            error = (self.compliance.target.base[:,:2]-self.compliance.measured_base()[:,:2]).square().sum(-1)
        else:
            error = torch.sum(torch.square(self.commands[:, :2] - self.simulator.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-error / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        if getattr(self,"compliance",None) is not None and self.compliance.target is not None:
            return torch.exp(-(self.compliance.target.base[:,2]-self.compliance.measured_base()[:,2]).square()/self.cfg.rewards.tracking_sigma)
        return torch.exp(-torch.square(self.commands[:, 2] - self.simulator.base_ang_vel[:, 2]) / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_compliant_ee_velocity(self):
        error=(self.compliance.measured_velocity()-self.compliance.target.velocity).square().sum(-1)
        return torch.exp(-error/self.cfg.rewards.compliance_ee_velocity_sigma)

    def _reward_protected_ee_transient(self):
        from rsl_rl.b1z1_training_supervision import protected_penalty
        from legged_gym.envs.b1z1.directional_compliance import heading,rotate_yaw,task_position
        sim=self.simulator;yaw=heading(sim.base_quat);settings=self.cfg.profile_finetune
        position=task_position(sim.ee_pos,sim.base_pos,yaw)
        return protected_penalty(position-self.compliance.target.position,
            self.compliance.measured_velocity()-self.compliance.target.velocity,
            rotate_yaw(self.ee_force_ext_world,yaw,True),self.compliance.profile[:,:6],
            self.interactions.transient,settings['protected_position_scale_m'],
            settings['protected_velocity_scale_mps'])

    def _reward_tracking_dof_pos(self):
        """Positive whole-body PD-target tracking; one at zero joint-position error."""
        error = (self.simulator.dof_pos - self.dof_tracking_target).square().mean(dim=-1)
        return torch.exp(-error / self.cfg.rewards.dof_tracking_sigma)

    def _reward_tracking_arm_feedforward(self):
        """RL supervision of the same arm compensation equation as actor physics."""
        from .arm_feedforward_reward import reward
        return reward(self)

    def _reward_tracking_ee_force_world(self):
        target = get_force_adjusted_ee_target(self).effective_target
        error = torch.sum(torch.abs(target - self.simulator.ee_pos), dim=1)
        return torch.exp(-error / self.cfg.rewards.tracking_ee_sigma * 2.0)

    def _reward_torque_cancellation(self):
        """Penalize substantial same-joint cancellation between action heads.

        For effective feedback and feedforward contributions ``fb`` and ``ff``,

          c_j = |fb_j| + |ff_j| - |fb_j + ff_j|

        is zero when the contributions agree (or either is zero), and equals
        twice the smaller magnitude when they oppose. Normalizing by each
        joint's torque limit makes the deadband comparable across the B1 legs
        and Z1 arm. Only learned joints are included because passive joints
        have no feedforward action with which the PD branch could conflict.
        """
        count = self.simulator._num_learned_actions
        feedback = self.simulator.combined_feedback_torques[:, :count]
        feedforward = self.simulator.combined_feedforward_torques[:, :count]
        torque_limits = self.simulator._torque_limits[:count].clamp_min(1.0e-6)

        cancellation = (
            feedback.abs() + feedforward.abs() - (feedback + feedforward).abs()
        ).clamp_min(0.0)
        normalized_excess = torch.relu(
            cancellation / torque_limits - self.cfg.rewards.torque_cancellation_deadband
        )
        return torch.mean(normalized_excess.square(), dim=-1)

    def _reward_impedance_consistency(self):
        """Reward a virtual translational impedance relation without control.

        In the yaw-aligned Z1 workspace, define EE position ``x`` and moving
        target ``x_d``. The residual is

          r_imp = M_v (xdd_d - xdd) + D_v (xd_d - xd)
                  + K_v (x_d - x) - F_ext.

        Intuitively, a compliant end effector at the target has zero residual:
        its motion-induced inertial/damping/spring response balances the
        external force. Unlike UniFP's external impedance wrapper, this code
        only converts ``r_imp`` into reward. It never shifts ``x_d``, modifies
        the six-command interface, or overwrites the coupled torque action.
        """
        base_yaw_quat = self._get_base_yaw_quat()
        center = self.get_ee_goal_spherical_center(base_yaw_quat)
        ee_pos = quat_rotate_inverse(base_yaw_quat, self.simulator.ee_pos - center)
        target = self.curr_ee_goal_cart
        # Finite differences give velocity/acceleration for both the physical
        # EE and the interpolated target. The low-pass step below prevents
        # contact/measurement noise from dominating the reward.
        raw_ee_vel = (ee_pos - self.prev_impedance_ee_pos) / self.dt
        raw_target_vel = (target - self.prev_impedance_target) / self.dt
        alpha = self.cfg.rewards.impedance_filter_alpha
        ee_vel = alpha * raw_ee_vel + (1.0 - alpha) * self.prev_impedance_ee_vel
        target_vel = alpha * raw_target_vel + (1.0 - alpha) * self.prev_impedance_target_vel
        ee_acc = (ee_vel - self.prev_impedance_ee_vel) / self.dt
        target_acc = (target_vel - self.prev_impedance_target_vel) / self.dt
        # Express the world-applied disturbance in the same yaw-aligned frame
        # as x and x_d before comparing force with virtual impedance terms.
        external_force = quat_rotate_inverse(base_yaw_quat, self.ee_force_ext_world)
        mass = torch.tensor(self.cfg.rewards.impedance_virtual_mass, device=self.device)
        damping = torch.tensor(self.cfg.rewards.impedance_virtual_damping, device=self.device)
        stiffness = torch.tensor(self.cfg.rewards.impedance_virtual_stiffness, device=self.device)
        weights = torch.tensor(self.cfg.rewards.impedance_residual_weights, device=self.device)
        residual = mass * (target_acc - ee_acc) + damping * (target_vel - ee_vel) + stiffness * (target - ee_pos) - external_force
        self.last_impedance_residual = residual
        self.prev_impedance_ee_pos.copy_(ee_pos)
        self.prev_impedance_ee_vel.copy_(ee_vel)
        self.prev_impedance_target.copy_(target)
        self.prev_impedance_target_vel.copy_(target_vel)

        # A bounded exponential makes the shaping signal largest at force/
        # position consistency while avoiding unbounded penalties under large
        # randomized disturbances.
        return torch.exp(-torch.sum(torch.square(weights * residual), dim=-1) / self.cfg.rewards.impedance_sigma)

    def _reward_upright(self):
        tilt_sq = torch.sum(
            torch.square(self.simulator.projected_gravity[:, :2]),
            dim=1,
        )
        return torch.exp(-tilt_sq / 0.10)


    def _reward_tracking_ee_orientation_default(self):
        """Reward keeping the EE frame at its default yaw-aligned orientation."""
        base_yaw_quat = self._get_base_yaw_quat()
        # The reference is the default EE frame expressed in the base-yaw frame.
        # Rotating it by current yaw avoids punishing normal commanded turning.
        target_ee_quat = self._normalize_quat(quat_mul(base_yaw_quat, self.default_ee_local_quat))
        ee_quat = self._normalize_quat(self.simulator.ee_quat)
        quat_dot = torch.sum(ee_quat * target_ee_quat, dim=1).abs().clamp(0.0, 1.0)
        orientation_error = 1.0 - torch.square(quat_dot)
        return torch.exp(-orientation_error / self.cfg.rewards.tracking_ee_orientation_sigma)

    def _reward_termination(self):
        return (self.reset_buf.bool() & ~self.time_out_buf.bool()).float()

    def _reward_alive(self):
        return torch.ones(self.num_envs, device=self.device)

    def _reward_lin_vel_z(self):
        return torch.square(self.simulator.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.simulator.base_ang_vel[:, :2]), dim=1)

    def _reward_roll(self):
        return torch.square(self.simulator.base_euler[:, 0])

    def _reward_pitch(self):
        return torch.square(self.simulator.base_euler[:, 1])

    def _reward_base_height(self):
        base_height = torch.mean(self.simulator.base_pos[:, 2].unsqueeze(1) - self.simulator.measured_heights, dim=1)
        return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_torques(self):
        return torch.sum(torch.square(self.simulator.torques[:, :17]), dim=1)

    def _reward_leg_feedback_torques(self):
        """Penalize the applied position-PD torque contribution on the legs."""
        return torch.sum(
            torch.square(self.simulator.combined_feedback_torques[:, :12]), dim=1
        )

    def _reward_arm_feedback_torques(self):
        """Penalize the applied position-PD torque contribution on the arm."""
        return torch.sum(
            torch.square(self.simulator.combined_feedback_torques[:, 12:17]), dim=1
        )

    def _reward_leg_feedforward_torques(self):
        """Penalize the applied direct-torque contribution on the legs."""
        return torch.sum(
            torch.square(self.simulator.combined_feedforward_torques[:, :12]), dim=1
        )

    def _reward_arm_feedforward_torques(self):
        """Penalize the applied direct-torque contribution on the arm."""
        return torch.sum(
            torch.square(self.simulator.combined_feedforward_torques[:, 12:17]), dim=1
        )

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.simulator.dof_vel[:, :12]), dim=1)

    def _reward_dof_acc(self):
        return torch.sum(torch.square((self.simulator.last_dof_vel[:, :12] - self.simulator.dof_vel[:, :12]) / self.dt), dim=1)

    def _reward_dof_vel_arm(self):
        return torch.sum(torch.square(self.simulator.dof_vel[:, 12:17]), dim=1)

    def _reward_dof_acc_arm(self):
        return torch.sum(torch.square((self.simulator.last_dof_vel[:, 12:17] - self.simulator.dof_vel[:, 12:17]) / self.dt), dim=1)

    def _action_rate(self, start, end):
        """Squared first difference over a selected raw-action slice."""
        return torch.sum(
            torch.square(self.actions[:, start:end] - self.last_actions[:, start:end]),
            dim=1,
        )

    def _action_smoothness(self, start, end):
        """Squared second difference over a selected raw-action slice."""
        second_difference = (
            self.actions[:, start:end]
            - 2.0 * self.last_actions[:, start:end]
            + self.llast_actions[:, start:end]
        )
        return torch.sum(torch.square(second_difference), dim=1)

    def _reward_leg_feedback_action_rate(self):
        return self._action_rate(0, 12)

    def _reward_leg_feedback_action_smoothness(self):
        return self._action_smoothness(0, 12)

    def _reward_arm_feedback_action_rate(self):
        return self._action_rate(12, self.num_actions)

    def _reward_arm_feedback_action_smoothness(self):
        return self._action_smoothness(12, self.num_actions)

    def _reward_leg_feedforward_action_rate(self):
        return self._action_rate(self.num_actions, self.num_actions + 12)

    def _reward_leg_feedforward_action_smoothness(self):
        return self._action_smoothness(self.num_actions, self.num_actions + 12)

    def _reward_arm_feedforward_action_rate(self):
        return self._action_rate(self.num_actions + 12, 2 * self.num_actions)

    def _reward_arm_feedforward_action_smoothness(self):
        return self._action_smoothness(self.num_actions + 12, 2 * self.num_actions)

    def _reward_joint_power(self):
        # penalize large amounts of motor power
        return torch.sum(torch.abs(self.simulator.dof_vel[:,:12] * self.simulator.torques[:,:12]), dim=1)

    def _reward_joint_power_dist(self):
        # Penalize uneven distributions of motor power
        return torch.var(self.simulator.torques[:,:12]*self.simulator.dof_vel[:,:12], dim=1)
    
    def _reward_joint_power_arm(self):
        # penalize large amounts of motor power
        return torch.sum(torch.abs(self.simulator.dof_vel[:,12:17] * self.simulator.torques[:,12:17]), dim=1)

    def _reward_joint_power_dist_arm(self):
        # Penalize uneven distributions of motor power
        return torch.var(self.simulator.torques[:,12:17]*self.simulator.dof_vel[:,12:17], dim=1)

    def _reward_collision(self):
        if len(self.simulator.penalized_contact_indices) == 0:
            return torch.zeros(self.num_envs, device=self.device)
        return torch.sum(
            (torch.norm(self.simulator.link_contact_forces[:, self.simulator.penalized_contact_indices, :], dim=-1) > 0.1).float(),
            dim=1,
        )

    def _reward_dof_pos_limits(self):
        limits = self.simulator.dof_pos_limits
        if limits.ndim == 3:
            limits = limits[0]
        out = -(self.simulator.dof_pos[:, :17] - limits[:17, 0]).clip(max=0.0)
        out += (self.simulator.dof_pos[:, :17] - limits[:17, 1]).clip(min=0.0)
        return torch.sum(out, dim=1)

    def _reward_torque_limits(self):
        limits = self.simulator.torque_limits
        if limits.ndim == 2:
            limits = limits[0]
        return torch.sum((torch.abs(self.simulator.unclipped_torques[:, :17]) - limits[:17] * self.cfg.rewards.soft_torque_limit).clip(min=0.0), dim=1)

    # def _reward_hip_pos(self):
    #     return torch.sum(torch.square(self.simulator.dof_pos[:, [0, 3, 6, 9]]), dim=1)
    def _reward_hip_pos(self):
        idx = [0, 3, 6, 9]
        return torch.sum(
            (self.simulator.dof_pos[:, idx]
            - self.simulator.default_dof_pos[:, idx]) ** 2,
            dim=1,
        )

    def _reward_feet_contact_forces(self):
        return torch.sum((torch.norm(self.simulator.link_contact_forces[:, self.simulator.feet_indices, :], dim=-1) - self.cfg.rewards.max_contact_force).clip(min=0.0), dim=1)

    def _reward_feet_air_time(self):
        contact = self.simulator.foot_contacts
        contact_filt = torch.logical_or(contact, self.last_contacts)
        # Preserve the buffer object and dtype so other rewards cannot inherit
        # accidental bool/float conversions through aliasing.
        self.last_contacts.copy_(contact)
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.clamp(torch.sum((self.feet_air_time - 0.18) * first_contact, dim=1), min=0.0)  # reward only on first contact with the ground
        if (getattr(getattr(self.cfg,'pilot_interactions',None),'enabled',False)
                and self.cfg.pilot_interactions.reference_air_time):
            from legged_gym.envs.b1z1.pilot_continuation import walking_mask
            target=self.compliance.target
            command=self.commands[:,:3] if target is None else target.base
            rew_airTime *= walking_mask(command,self.cfg.commands)
        else:
            rew_airTime *= torch.norm(self.commands[:, :3], dim=1) > 0.1
        self.feet_air_time *= (~contact_filt).float()
        return rew_airTime

    def _reward_feet_height(self):
        return torch.mean(torch.square(self.simulator.feet_pos[:, :, 2] - 0.08), dim=1)

    def _reward_feet_height_high(self):
        return torch.mean((self.simulator.feet_pos[:, :, 2] - 0.18).clip(min=0.0), dim=1)

    def _reward_feet_drag(self):
        contact = self.simulator.foot_contacts
        return torch.sum(torch.norm(self.simulator.feet_vel[:, :, :2], dim=-1) * contact.float(), dim=1)

    def _reward_stumble(self):
        """
        Penalize feet colliding with vertical surfaces / obstacles during swing.
        """

        contact_forces = self.simulator.link_contact_forces[:, self.simulator.feet_indices, :]  # (N,4,3)

        horizontal_force = torch.norm(contact_forces[:, :, :2], dim=2)
        vertical_force = torch.abs(contact_forces[:, :, 2])

        contact = self.simulator.foot_contacts
        swing = (~contact).float()

        stumble = (horizontal_force > 4.0 * vertical_force) & (horizontal_force > 5.0)

        return torch.sum(swing * stumble.float(), dim=1)

    def _reward_feet_pos_xy(self):
        # Original UniFP penalizes each foot drifting far from its matching
        # thigh in world XY, rather than measuring foot spread from the base.
        feet_pos_xy = self.simulator.feet_pos[:, :, :2]
        thigh_pos_xy = self.simulator.thigh_pos[:, :, :2]
        diff = torch.norm(feet_pos_xy - thigh_pos_xy, dim=2).view(self.num_envs, -1)
        return torch.mean(diff, dim=1)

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
        
        # Penalize stance feet on either side of the optimized nominal x
        # location, rather than only limiting excessive forward extension.
        front_x_nominal = self.cfg.rewards.front_foot_x_nominal
        front_x_margin = self.cfg.rewards.foot_x_margin
        x_error = torch.abs(front_x - front_x_nominal)
        overreach = torch.relu(x_error - front_x_margin)
        
        # stance/contact gating
        contact = self.simulator.foot_contacts[:, :2].float()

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

        # Config stores a positive magnitude; rear x is negative in base frame.
        rear_x_nominal = -self.cfg.rewards.rear_foot_x_nominal

        # Allowed deviation around nominal rear-foot x location.
        # Example: 0.08 m allows rear_x in [nominal - 0.08, nominal + 0.08].
        rear_x_margin = self.cfg.rewards.foot_x_margin

        # Penalize both too far forward and too far backward relative to nominal.
        x_error = torch.abs(rear_x - rear_x_nominal)
        overreach = torch.relu(x_error - rear_x_margin)

        # Contact gate rear feet only: feet_indices[2:4], not [:2]
        contact = self.simulator.foot_contacts[:, 2:4].float()  # (N,2)

        penalty = torch.sum(contact * overreach ** 2, dim=1)

        return penalty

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
            self.simulator.feet_indices:        4 foot link ids
            self.cfg.rewards.support_polygon_sigma: float
        """
        sigma = self.cfg.rewards.support_polygon_sigma

        base_xy = self.simulator.base_pos[:, :2]                      # (N,2)
        feet_xy = self.simulator.feet_pos[:, :, :2]                  # (N,4,2)

        contact = self.simulator.foot_contacts.float()               # (N,4)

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

        foot_contact_forces = self.simulator.foot_normal_contact_forces  # VHIP weights use normal support only.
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

        foot_contact_forces = self.simulator.foot_normal_contact_forces  # VHIP weights use normal support only.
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
        # foot_vel_xy_norm = torch.norm(self.simulator.feet_vel[:, :, :2], dim=-1)  # (N,4)

        contact = self.simulator.foot_contacts
        swing = ~contact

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
        excess_margin = 0.10  # [m], tune: 0.03 - 0.06
        excess = torch.relu(feet_z - (z_des + excess_margin))           # (N,4)
        # excess = F.softplus(feet_z - (z_des + excess_margin))           # (N,4)
        excess_err = torch.square(excess)

        # Weight excess penalty less than main tracking term
        excess_weight = 0.25  # tune: 0.1 - 0.5

        total_err = torch.sum(
            swing * (track_err + excess_weight * excess_err),
            dim=-1
        )                                                               # (N,)

        return torch.exp(-total_err / self.cfg.rewards.foot_clearance_tracking_sigma)

    def _reward_feet_regulation(self):
        """Penalize fast foot motion near the ground using terrain height."""
        base_height = torch.mean(
            self.simulator.base_pos[:, 2].unsqueeze(1) - self.simulator.measured_heights,
            dim=1,
        )
        delta_feet = self.simulator.feet_pos - self.simulator.base_pos.unsqueeze(1)
        feet_to_base_height = (
            delta_feet * self.simulator.projected_gravity.unsqueeze(1)
        ).sum(-1)
        feet_height = torch.clamp(
            base_height.unsqueeze(1) - feet_to_base_height,
            min=0.0,
        )
        feet_xy_speed_sq = self.simulator.feet_vel[:, :, :2].pow(2).sum(-1)
        return (
            feet_xy_speed_sq
            * torch.exp(-feet_height / (0.025 * self.cfg.rewards.base_height_target))
        ).sum(-1)

    def _reward_feet_contact_number(self):
        """
        Reward foot contacts that match the UniFP gait-phase stance mask.

        This replaces the temporary "exactly two contacts" reward with the
        original UniFP phase-conditioned version.
        """
        contact = self.simulator.foot_contacts
        stance_mask = self._get_gait_phase().bool()
        # Reward values must be floating point even though contacts and stance
        # masks are boolean phase/contact predicates.
        matched = contact == stance_mask
        reward = torch.where(
            matched,
            1.0,
            -1.0,
        )
        raw_reward = torch.mean(reward, dim=1)
        multiplier = self.get_gait_guidance_multipliers()["feet_contact"]
        return raw_reward * multiplier

    def _reward_walking_ref_dof(self):
        """Reward tracking the gait-phase reference leg pose while walking."""
        self.compute_ref_state()
        joint_pos = self.simulator.dof_pos[:, :12].clone()
        pos_target = self.ref_dof_pos.clone()
        dof_error = torch.sum(torch.abs(joint_pos - pos_target), dim=1)
        rew = torch.exp(-dof_error * 0.2)
        rew[~self.get_walking_cmd_mask()] = 0.0
        return rew

    def _reward_walking_ref_swing_dof(self):
        """Reward only swing-leg joints tracking the gait-phase reference pose."""
        self.compute_ref_state()
        joint_pos = self.simulator.dof_pos[:, :12].clone()
        pos_target = self.ref_dof_pos.clone()
        stance_mask = self._get_gait_phase()
        stance_mask = torch.stack([stance_mask, stance_mask, stance_mask], 2).reshape(self.num_envs, 12)
        dof_error = torch.abs(joint_pos - pos_target)
        dof_error[stance_mask == 1] = 0.0
        rew = torch.exp(-torch.sum(dof_error, dim=1) * 0.2)
        rew[~self.get_walking_cmd_mask()] = 0.0
        return rew

    def _reward_stand_still(self):
        standing = strict_standing_mask(self)
        return torch.sum(torch.square(self.simulator.dof_pos[:, :12] - self.simulator.default_dof_pos[:, :12]), dim=1) * standing

    def _reward_dof_close_to_default(self):
        # Penalize dof position deviation from default
        return torch.sum(torch.square(self.simulator.dof_pos[:,:12] - self.simulator.default_dof_pos[:,:12]), dim=1)

    def _reward_stand_still_contact(self):
        # Encourage feet contact with the ground at zero commands
        contacts = self.simulator.foot_contacts
        full_contact = torch.sum(1.*contacts.float(), dim=1)==len(self.simulator.feet_indices)
        return 1.0 * full_contact * strict_standing_mask(self)

    def _reward_ref_dof_leg(self):
        raw_reward = torch.exp(
            -torch.sum(
                torch.abs(self.simulator.dof_pos[:, :12] - self.ref_dof_pos),
                dim=1,
            ) * 0.1
        )
        multiplier = self.get_gait_guidance_multipliers()["ref_dof_leg"]
        return raw_reward * multiplier

    def _reward_torso_force_wrench_ellipsoid(self):
        """
        Force / wrench ellipsoid reward using:
            J_legs: (N, 4, 3, 3)

        """
        device = self.simulator.base_pos.device
        dtype = self.simulator.base_pos.dtype
        N = self.simulator.base_pos.shape[0]

        # --------------------------------------------------
        # state
        # --------------------------------------------------
        J_b = _sanitize_tensor(self.leg_jacobians)                                                # (N,4,3,3)
        tau_leg = _sanitize_tensor(self.simulator._dof_tau[:,0:12].view(-1, 4, 3))                        # (N,4,3)
        # Genesis stores static torque limits as a 1-D DOF vector, while some
        # simulator/domain-rand paths may provide per-env limits as (N, dof).
        torque_limits = self.simulator._torque_limits
        if torque_limits.ndim == 1:
            tau_max = torque_limits[:12].view(1, 4, 3).expand(N, 4, 3)
        else:
            tau_max = torque_limits[:, :12].view(-1, 4, 3)
        tau_max = torch.clamp(_sanitize_tensor(tau_max).abs(), min=1e-6)                  # (N,4,3) or broadcastable

        foot_pos_w = _sanitize_tensor(self.simulator.feet_pos)          # (N,4,3)
        base_pos_w = _sanitize_tensor(self.simulator.base_pos)          # (N,3)
        foot_pos_rel_base_w = foot_pos_w - base_pos_w[:, None, :]               # (N,4,3)

        grf_w = _sanitize_tensor(self.simulator._grfs_buf.view(-1, 4, 3))                         # (N,4,3)
        normals_w = _safe_normalize(self.simulator._normal_vector_around_feet.view(-1,4,3), dim=-1, eps=1e-6)      # (N,4,3)
        default_n = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3)
        normals_norm = torch.linalg.norm(normals_w, dim=-1, keepdim=True)
        normals_w = torch.where(normals_norm > 1e-6, normals_w, default_n)

        # stance mask from normal contact force
        fn_meas = torch.sum(grf_w * normals_w, dim=-1)                          # (N,4)
        stance_mask = fn_meas > self.cfg.sim.grf.contact_threshold
        stance_f = stance_mask.to(dtype)

        # --------------------------------------------------
        # rotate Jacobians from base frame -> world frame
        # --------------------------------------------------
        base_quat = _safe_normalize(self.simulator.base_quat, dim=-1, eps=1e-6)
        x, y, z, w = base_quat[:, 0], base_quat[:, 1], base_quat[:, 2], base_quat[:, 3]
        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z
        R_wb = torch.stack([
            torch.stack([1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy)], dim=-1),
            torch.stack([    2*(xy + wz), 1 - 2*(xx + zz),     2*(yz - wx)], dim=-1),
            torch.stack([    2*(xz - wy),     2*(yz + wx), 1 - 2*(xx + yy)], dim=-1),
        ], dim=-2)                                                               # (N,3,3)

        J_w = _sanitize_tensor(torch.matmul(R_wb[:, None, :, :], J_b))                             # (N,4,3,3)

        # --------------------------------------------------
        # primary capability matrices
        #   M_i = J_i diag(tau_max_i^2) J_i^T
        #   S_F = sum_i M_i^{-1}
        #   S_W = sum_i A_i M_i^{-1} A_i^T
        # --------------------------------------------------
        Lw = max(float(self.cfg.rewards.manip_rewards.ellipsoid_wrench_length_scale), 1e-6)

        S_F = torch.zeros(N, 3, 3, device=device, dtype=dtype)
        S_W = torch.zeros(N, 6, 6, device=device, dtype=dtype)
        I3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(N, 3, 3)

        for i in range(4):
            J_i = J_w[:, i]                                                      # (N,3,3)
            tau_max_i = tau_max[:, i]                                            # (N,3)

            Wtau_inv_i = torch.diag_embed(tau_max_i ** 2)                        # (N,3,3)
            M_i = J_i @ Wtau_inv_i @ J_i.transpose(-1, -2)                       # (N,3,3)
            M_i = _sanitize_tensor(0.5 * (M_i + M_i.transpose(-1, -2)))
            M_i_inv = _safe_inv(M_i, eps=1e-5)

            mask_i = stance_f[:, i].view(N, 1, 1)
            S_F = S_F + mask_i * M_i_inv

            A_i = torch.cat([
                I3,
                _skew(foot_pos_rel_base_w[:, i]) / Lw,
            ], dim=-2)                                                           # (N,6,3)

            S_W = S_W + mask_i * (A_i @ M_i_inv @ A_i.transpose(-1, -2))

        S_F = _sanitize_tensor(0.5 * (S_F + S_F.transpose(-1, -2)))
        S_W = _sanitize_tensor(0.5 * (S_W + S_W.transpose(-1, -2)))

        # --------------------------------------------------
        # force ellipsoid reward
        #   F^T S_F^{-1} F <= 1
        # --------------------------------------------------
        evals_F, evecs_F = _eig_desc(S_F)
        lam1, lam2, lam3 = evals_F[:, 0], evals_F[:, 1], evals_F[:, 2]

        force_size = _geom_mean(evals_F)
        r_force_size = 1.0 - torch.exp(-self.cfg.rewards.manip_rewards.ellipsoid_force_size_scale * force_size)
        r_force_size = torch.clamp(_sanitize_tensor(r_force_size), 0.0, 1.0)

        z_ratio = torch.clamp(_sanitize_tensor(lam1 / torch.clamp(0.5 * (lam2 + lam3), min=1e-8)), min=0.0, max=1e6)
        xy_ratio = torch.clamp(_sanitize_tensor(lam2 / torch.clamp(lam3, min=1e-8)), min=0.0, max=1e6)

        r_force_aniso = (
            _interval_reward(
                z_ratio,
                self.cfg.rewards.manip_rewards.ellipsoid_force_z_ratio_min,
                self.cfg.rewards.manip_rewards.ellipsoid_force_z_ratio_max,
                sharpness=2.0,
            )
            *
            _upper_reward(
                xy_ratio,
                self.cfg.rewards.manip_rewards.ellipsoid_force_xy_ratio_max,
                sharpness=2.0,
            )
        )

        ez = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3)
        u1 = evecs_F[:, :, 0]
        u2 = evecs_F[:, :, 1]
        u3 = evecs_F[:, :, 2]

        align_z = torch.abs(torch.sum(u1 * ez, dim=-1))
        align_xy = 1.0 - 0.5 * (u2[:, 2].abs() + u3[:, 2].abs())
        align_xy = torch.clamp(align_xy, 0.0, 1.0)

        r_force_align = torch.clamp(_sanitize_tensor(align_z * align_xy), 0.0, 1.0)
        r_force_main = 0.6 * r_force_align + 0.25 * r_force_size + 0.15 * r_force_aniso
        r_force_main = torch.clamp(_sanitize_tensor(r_force_main), 0.0, 1.0)

        # --------------------------------------------------
        # wrench ellipsoid reward
        #   W_tilde^T S_W^{-1} W_tilde <= 1
        # --------------------------------------------------
        evals_W, _ = _eig_desc(S_W)

        n_stance = stance_mask.sum(dim=1).clamp(min=1)                           # (N,)
        k_active = torch.clamp(3 * n_stance, max=6)                              # (N,)

        idx6 = torch.arange(6, device=device).view(1, 6)
        active_mask = idx6 < k_active.unsqueeze(-1)

        wrench_log = torch.where(
            active_mask,
            torch.log(torch.clamp(evals_W, min=1e-8)),
            torch.zeros_like(evals_W),
        ).sum(dim=1)

        wrench_size = torch.exp(wrench_log / k_active.to(dtype))
        r_wrench_size = 1.0 - torch.exp(-self.cfg.rewards.manip_rewards.ellipsoid_wrench_size_scale * wrench_size)
        r_wrench_size = torch.clamp(_sanitize_tensor(r_wrench_size), 0.0, 1.0)

        lam_max = evals_W[:, 0]
        lam_min_active = torch.gather(evals_W, 1, (k_active - 1).long().unsqueeze(-1)).squeeze(-1)
        cond_W = torch.clamp(_sanitize_tensor(lam_max / torch.clamp(lam_min_active, min=1e-8)), min=0.0, max=1e6)

        r_wrench_cond = _upper_reward(
            cond_W,
            self.cfg.rewards.manip_rewards.ellipsoid_wrench_cond_max,
            sharpness=1.0,
        )

        r_wrench_main = 0.6 * r_wrench_size + 0.4 * r_wrench_cond
        r_wrench_main = torch.clamp(_sanitize_tensor(r_wrench_main), 0.0, 1.0)

        # --------------------------------------------------
        # auxiliary: realized force/wrench uses strong ellipsoid directions
        # --------------------------------------------------
        grf_stance = grf_w * stance_f.unsqueeze(-1)
        F_meas = grf_stance.sum(dim=1)                                           # (N,3)
        M_meas = torch.cross(foot_pos_rel_base_w, grf_stance, dim=-1).sum(dim=1)
        W_meas = torch.cat([F_meas, M_meas / Lw], dim=-1)                        # (N,6)

        H_F = _safe_pinv(S_F, eps=1e-5)
        F_hat = _safe_normalize(F_meas, dim=-1, eps=1e-6)
        force_dir_cost = torch.clamp(_sanitize_tensor(torch.einsum("bi,bij,bj->b", F_hat, H_F, F_hat)), min=0.0, max=1e6)
        r_force_use = torch.clamp(_sanitize_tensor(torch.exp(-2.0 * force_dir_cost)), 0.0, 1.0)

        r_force_principal_use = torch.clamp(_sanitize_tensor(torch.abs(torch.sum(F_hat * u1, dim=-1))), 0.0, 1.0)

        H_W = _safe_pinv(S_W, eps=1e-5)
        W_hat = _safe_normalize(W_meas, dim=-1, eps=1e-6)
        wrench_dir_cost = torch.clamp(_sanitize_tensor(torch.einsum("bi,bij,bj->b", W_hat, H_W, W_hat)), min=0.0, max=1e6)
        r_wrench_use = torch.clamp(_sanitize_tensor(torch.exp(-2.0 * wrench_dir_cost)), 0.0, 1.0)

        # --------------------------------------------------
        # auxiliary: terrain awareness via friction cone
        # --------------------------------------------------
        fn = _sanitize_tensor(torch.sum(grf_w * normals_w, dim=-1))                                # (N,4)
        ft_vec = grf_w - fn.unsqueeze(-1) * normals_w
        ft = _sanitize_tensor(torch.linalg.norm(ft_vec, dim=-1))

        mu = self.cfg.rewards.manip_rewards.ellipsoid_mu_friction
        fn_margin = self.cfg.rewards.manip_rewards.ellipsoid_normal_force_margin
        ft_margin = self.cfg.rewards.manip_rewards.ellipsoid_tangential_force_margin

        r_normal_support = torch.clamp(_sanitize_tensor(torch.exp(-2.0 * torch.relu(fn_margin - fn)**2)), 0.0, 1.0)
        cone_violation = _sanitize_tensor(torch.relu(ft - mu * torch.relu(fn - ft_margin)))
        r_friction = torch.clamp(_sanitize_tensor(torch.exp(-0.5 * cone_violation**2)), 0.0, 1.0)

        r_contact_cone = (
            (r_normal_support * r_friction) * stance_f
        ).sum(dim=1) / torch.clamp(stance_f.sum(dim=1), min=1.0)

        # --------------------------------------------------
        # final reward
        # --------------------------------------------------
        r_main = 0.5 * r_force_main + 0.5 * r_wrench_main
        r_aux = (
            self.cfg.rewards.manip_rewards.ellipsoid_force_aux_weight
            * (0.5 * r_force_use + 0.5 * r_force_principal_use)
            +
            self.cfg.rewards.manip_rewards.ellipsoid_wrench_aux_weight
            * r_wrench_use
            +
            self.cfg.rewards.manip_rewards.ellipsoid_friction_weight
            * r_contact_cone
        )

        reward = self.cfg.rewards.manip_rewards.ellipsoid_main_weight * r_main + (1.0 - self.cfg.rewards.manip_rewards.ellipsoid_main_weight) * r_aux
        reward = reward * (n_stance > 0).to(dtype)
        reward = torch.clamp(_sanitize_tensor(reward), 0.0, 1.0)

        return reward
    
    def _reward_arm_ee_force_manipulability(self):
        """
        Reward Z1 arm configurations that support large, isotropic EE force generation.

        Uses the translational EE Jacobian:

            J_arm: (N, 3, 6)

        and arm torque limits:

            tau_max_arm: (N, 6) or (6,)

        We construct a torque-weighted velocity manipulability matrix

            M = J diag(tau_max^2) J^T

        and use its inverse as the force ellipsoid shape matrix:

            S_F = M^{-1}

        Large eigenvalues of S_F indicate large force capability.
        Isotropy is encouraged by keeping the condition number small.

        Returns:
            reward: (N,), bounded in [0, 1]
        """
        device = self.z1_arm_jacobian.device
        dtype = self.z1_arm_jacobian.dtype
        N = self.z1_arm_jacobian.shape[0]

        # --------------------------------------------------
        # State
        # --------------------------------------------------
        J_arm = _sanitize_tensor(self.z1_arm_jacobian)  # (N, 3, 6)

        # Arm torque limits.
        #
        # Recommended:
        #   self._arm_dof_cfg_ids: indices into self._torque_limits
        #   self._arm_dof_ids:     absolute simulator DOF ids for indexing dof_pos
        #
        # self._torque_limits is usually ordered like self._cfg.asset.dof_names,
        # so prefer _arm_dof_cfg_ids if available.
        torque_limits = self.simulator._torque_limits
        if torque_limits.ndim == 1:
            tau_max_arm = torque_limits[self.simulator._arm_dof_cfg_ids]
        else:
            tau_max_arm = torque_limits[:, self.simulator._arm_dof_cfg_ids]

        tau_max_arm = _sanitize_tensor(tau_max_arm).abs().to(device=device, dtype=dtype)

        if tau_max_arm.ndim == 1:
            tau_max_arm = tau_max_arm.view(1, 6).expand(N, 6)
        elif tau_max_arm.ndim == 2 and tau_max_arm.shape[0] == 1:
            tau_max_arm = tau_max_arm.expand(N, 6)

        tau_max_arm = torch.clamp(tau_max_arm, min=1e-6)
        # --------------------------------------------------
        # Torque-weighted arm manipulability
        # --------------------------------------------------
        W_tau = torch.diag_embed(tau_max_arm ** 2)  # (N, 6, 6)

        M = J_arm @ W_tau @ J_arm.transpose(-1, -2)  # (N, 3, 3)
        M = _sanitize_tensor(0.5 * (M + M.transpose(-1, -2)))

        # Force ellipsoid shape matrix.
        #
        # If M is close to singular, _safe_inv regularizes it.
        # S_F eigenvalues are the force-capability ellipsoid axes squared,
        # up to the chosen torque-limit metric.
        S_F = _safe_inv(M, eps=self.cfg.rewards.manip_rewards.arm_ellipsoid_inv_eps)
        S_F = _sanitize_tensor(0.5 * (S_F + S_F.transpose(-1, -2)))

        # --------------------------------------------------
        # Eigenvalues of force ellipsoid
        # --------------------------------------------------
        evals_F, _ = _eig_desc(S_F)  # descending: lam1 >= lam2 >= lam3
        evals_F = torch.clamp(_sanitize_tensor(evals_F), min=1e-8, max=1e8)

        lam1 = evals_F[:, 0]
        lam2 = evals_F[:, 1]
        lam3 = evals_F[:, 2]

        # --------------------------------------------------
        # (1) Large force ellipsoid reward
        # --------------------------------------------------
        force_size = _geom_mean(evals_F)

        r_force_size = 1.0 - torch.exp(
            -self.cfg.rewards.manip_rewards.arm_ellipsoid_force_size_scale
            * force_size
        )
        r_force_size = torch.clamp(_sanitize_tensor(r_force_size), 0.0, 1.0)

        # --------------------------------------------------
        # (2) Isotropic force ellipsoid reward
        # --------------------------------------------------
        force_cond = torch.clamp(
            _sanitize_tensor(lam1 / torch.clamp(lam3, min=1e-8)),
            min=1.0,
            max=1e6,
        )

        r_force_iso_cond = _upper_reward(
            force_cond,
            self.cfg.rewards.manip_rewards.arm_ellipsoid_force_cond_max,
            sharpness=self.cfg.rewards.manip_rewards.arm_ellipsoid_iso_sharpness,
        )
        r_force_iso_cond = torch.clamp(_sanitize_tensor(r_force_iso_cond), 0.0, 1.0)

        # Optional smoother isotropy term based on log-eigenvalue spread.
        # This avoids relying only on lam1 / lam3.
        log_evals = torch.log(evals_F)
        log_mean = log_evals.mean(dim=1, keepdim=True)
        log_spread = torch.mean(torch.square(log_evals - log_mean), dim=1)

        r_force_iso_spread = torch.exp(
            -self.cfg.rewards.manip_rewards.arm_ellipsoid_log_iso_scale
            * log_spread
        )
        r_force_iso_spread = torch.clamp(_sanitize_tensor(r_force_iso_spread), 0.0, 1.0)

        r_force_iso = (
            self.cfg.rewards.manip_rewards.arm_ellipsoid_cond_iso_weight
            * r_force_iso_cond
            +
            (1.0 - self.cfg.rewards.manip_rewards.arm_ellipsoid_cond_iso_weight)
            * r_force_iso_spread
        )
        r_force_iso = torch.clamp(_sanitize_tensor(r_force_iso), 0.0, 1.0)

        # --------------------------------------------------
        # Final reward
        # --------------------------------------------------
        reward = (
            self.cfg.rewards.manip_rewards.arm_ellipsoid_size_weight
            * r_force_size
            +
            self.cfg.rewards.manip_rewards.arm_ellipsoid_iso_weight
            * r_force_iso
        )

        norm = (
            self.cfg.rewards.manip_rewards.arm_ellipsoid_size_weight
            +
            self.cfg.rewards.manip_rewards.arm_ellipsoid_iso_weight
        )
        reward = reward / max(float(norm), 1e-6)

        reward = torch.clamp(_sanitize_tensor(reward), 0.0, 1.0)

        return reward

    def _reset_progress_statistics(self, env_ids):
        """Clear rolling progress history after a reset or command change."""
        if len(env_ids) == 0:
            return

        self.progress_delta_buffer[env_ids] = 0.0
        self.progress_desired_buffer[env_ids] = 0.0
        self.progress_valid_steps[env_ids] = 0
        self.last_progress_base_pos[env_ids] = self.simulator.base_pos[env_ids, :2]

    def _update_progress_statistics(self):
        """Update rolling actual and commanded world-frame displacement."""
        current_step = int(self.common_step_counter)
        if self._progress_update_step == current_step:
            return

        current_pos = self.simulator.base_pos[:, :2]
        delta_pos = current_pos - self.last_progress_base_pos
        self.last_progress_base_pos.copy_(current_pos)

        # Ignore reset/teleportation jumps while retaining ordinary locomotion.
        delta_pos = torch.where(
            torch.norm(delta_pos, dim=1, keepdim=True) < 0.25,
            delta_pos,
            torch.zeros_like(delta_pos),
        )

        # Commands are yaw-frame velocities; compare them with world displacement.
        command_local = torch.zeros(self.num_envs, 3, device=self.device)
        command_local[:, :2] = (self.compliance.target.base[:,:2]
            if getattr(self,"compliance",None) is not None and self.compliance.target is not None else self.commands[:,:2])
        command_world = quat_apply(
            self._get_base_yaw_quat(),
            command_local,
        )[:, :2]
        desired_delta = command_world * self.dt

        index = self.progress_buffer_index
        self.progress_delta_buffer[:, index] = delta_pos
        self.progress_desired_buffer[:, index] = desired_delta
        self.progress_valid_steps.add_(1)
        self.progress_valid_steps.clamp_(max=self.progress_window_steps)
        self.progress_buffer_index = (index + 1) % self.progress_window_steps
        self._progress_update_step = current_step

    def _reward_no_physical_progress(self):
        """Penalize failure to make supported, upright, command-aligned progress.

        The result lies in [0, 1] and requires a negative reward scale. Net
        displacement prevents shuffling from being mistaken for locomotion.
        """
        self._update_progress_statistics()

        actual_displacement = self.progress_delta_buffer.sum(dim=1)
        desired_displacement = self.progress_desired_buffer.sum(dim=1)
        desired_distance = torch.norm(desired_displacement, dim=1)
        desired_direction = (
            desired_displacement
            / desired_distance.unsqueeze(1).clamp_min(1.0e-6)
        )
        aligned_progress = torch.sum(
            actual_displacement * desired_direction,
            dim=1,
        )

        # Forty percent of commanded displacement counts as sufficient progress.
        required_progress = 0.40 * desired_distance
        progress_ratio = aligned_progress / required_progress.clamp_min(1.0e-6)
        engagement = progress_ratio.clamp(0.0, 1.0)
        engagement = engagement.square() * (3.0 - 2.0 * engagement)

        minimum_history = max(1, int(round(0.20 / self.dt)))
        history_ready = self.progress_valid_steps >= minimum_history
        command = (self.compliance.target.base if getattr(self,"compliance",None) is not None
                   and self.compliance.target is not None else self.commands[:,:3])
        moving_command = torch.norm(command[:, :2], dim=1) > 0.10

        # Aerial motion and displacement while fallen are not valid locomotion.
        supported = self.simulator.foot_contacts.sum(dim=1) >= 2
        upright = self.simulator.projected_gravity[:, 2] < -0.8
        engagement *= (supported & upright).float()

        return (
            (1.0 - engagement)
            * moving_command.float()
            * history_ready.float()
        )

    def _reward_arm_progress_before_torso(self):
        """Reward reducing EE error while keeping torso upright."""
        target = get_force_adjusted_ee_target(self).effective_target
        ee_error = torch.norm(target - self.simulator.ee_pos, dim=1)

        ee_progress = torch.clamp(
            self.prev_ee_error - ee_error,
            min=0.0,
        )

        torso_tilt = torch.norm(self.simulator.projected_gravity[:, :2], dim=1)

        upright_gate = torch.exp(
            -self.cfg.rewards.upright_gate_sigma * torch.square(torso_tilt)
        )

        self.prev_ee_error[:] = ee_error

        return ee_progress * upright_gate

    def _reward_early_torso_tilt(self):
        """Penalize torso tilt before the EE has reached the target."""
        target = get_force_adjusted_ee_target(self).effective_target
        ee_error = torch.norm(target - self.simulator.ee_pos, dim=1)

        torso_tilt = torch.norm(self.simulator.projected_gravity[:, :2], dim=1)

        not_reached_gate = torch.sigmoid(
            self.cfg.rewards.arm_before_torso_gate_sharpness
            * (ee_error - self.cfg.rewards.arm_before_torso_ee_thresh)
        )

        deadband = self.cfg.rewards.torso_tilt_deadband

        excess_tilt = torch.clamp(
            torch.square(torso_tilt) - deadband ** 2,
            min=0.0,
        )

        return not_reached_gate * excess_tilt
