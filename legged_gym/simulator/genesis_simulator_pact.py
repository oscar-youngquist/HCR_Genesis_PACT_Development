from legged_gym import *
from legged_gym.simulator.simulator import Simulator
from PIL import Image as im
import cv2 as cv
import torch
import numpy as np
import os
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math_utils import *
from collections import deque

import multiprocessing as mp
import random

import torch.nn.functional as F
import pinocchio as pn

from .parallel_pino_workers import PinocchioAsync

if SIMULATOR == "genesis":
    import genesis as gs

""" ********** Genesis Simulator ********** """
class GenesisSimulator_PACT(Simulator):
    def __init__(self, cfg, sim_params: dict, device, headless):
        self._sim_params = sim_params
        super().__init__(cfg, sim_params, device, headless)
        self.first_loop = True
        self.first_loop_feedback = None

    # Canonical HardPACT API. Genesis exposes the floating-base and joint
    # state separately and returns its quaternion as wxyz.
    def hard_pact_joint_state(self):
        return (
            self._robot.get_dofs_position(self._dof_indices),
            self._robot.get_dofs_velocity(self._dof_indices),
        )

    def hard_pact_base_quat_xyzw(self):
        return self._robot.get_quat()[:, (1, 2, 3, 0)]

    def hard_pact_configuration(self):
        q, _ = self.hard_pact_joint_state()
        return torch.cat((self._robot.get_pos(), self.hard_pact_base_quat_xyzw(), q), -1)

    def hard_pact_velocity_world(self):
        _, qd = self.hard_pact_joint_state()
        return torch.cat((self._robot.get_vel(), self._robot.get_ang(), qd), -1)

    def hard_pact_foot_forces_world(self):
        return self._robot.get_links_net_contact_force()[:, self._feet_indices, :]

    def hard_pact_apply_base_wrench_world(self, wrench):
        base = torch.as_tensor([self._base_link_index], device=self._device)
        self._robot._solver.apply_links_external_force(
            force=wrench[:, :3].unsqueeze(1), links_idx=base,
            envs_idx=None, ref="link_com", local=False,
        )
        self._robot._solver.apply_links_external_torque(
            torque=wrench[:, 3:].unsqueeze(1), links_idx=base,
            envs_idx=None, ref="link_com", local=False,
        )

    def hard_pact_wrench_at_base_origin_world(self, wrench):
        """Genesis applies at link CoM; QP/decoder use the base-link origin."""
        from legged_gym.dynamics import wrench_at_point
        com = self._robot.get_links_pos([self._base_link_index], ref='link_com')[:, 0]
        origin = self._robot.get_links_pos([self._base_link_index], ref='link_origin')[:, 0]
        return wrench_at_point(wrench, com, origin)

    def hard_pact_capabilities(self):
        features = {
            name: True for name in (
                "ground_friction", "added_base_mass", "base_com_x",
                "base_com_y", "base_com_z", "control_delay", "kp_scale",
                "kd_scale", "motor_strength", "armature", "joint_friction",
                "joint_stiffness", "joint_damping", "push_xy", "push_z",
                "push_angular", "persistent_force", "persistent_torque",
            )
        }
        return {"backend": "genesis", "supports_domain_rand_curriculum": False,
                "features": features}

    def _create_async_pino_workers(self):
        wb_correct_pino_2_model_ordering = [0,1,2,3,4,5]
        wb_correct_pino_2_model_ordering.extend(self.pino_2_model_joint_act_map)
        
        # For safeties shake, use only 90% of available CPU's
        num_cpus = int(mp.cpu_count() * 0.98)

        # Build the class that manages (1) shared input/output memeory and (2) invoking worker processes 
        self.async_pino_manager = PinocchioAsync(
            self.pino_model,
            self._num_envs,
            self.pino_foot_names,
            wb_correct_pino_2_model_ordering,
            self._wb_dim,
            (12,1),
            num_cpus,
            self.pino_base_idx
            )

    def _shutdown_asynic_pino_workers(self):
        # clear shared memory and persistent CPU workers
        self.async_pino_manager.shutdown()        
    
    #----- Public methods -----#
    def step(self, actions):
        self._last_base_lin_vel[:] = self._base_lin_vel[:]
        self._last_base_ang_vel[:] = self._base_ang_vel[:]
        self._last_feet_vel[:] = self._feet_vel[:]
        self._last_dof_vel[:] = self._dof_vel[:]
        
        self._last_base_world_lin_vel[:] = self._base_world_lin_vel[:]
        self._last_base_world_ang_vel[:] = self._base_world_ang_vel[:]

        self.first_loop = True

        for _ in range(self._cfg.control.decimation):
            self._torques = self._compute_torques(actions)

            hard_pact_pre_callback = getattr(
                self, "_hard_pact_pre_physics_substep", None
            )
            if hard_pact_pre_callback is not None:
                hard_pact_pre_callback()
            
            self._robot.control_dofs_force(
                self._torques, self._dof_indices)
            
            self._scene.step()
            
            self._dof_pos[:] = self._robot.get_dofs_position(
                self._dof_indices)
            self._dof_vel[:] = self._robot.get_dofs_velocity(
                self._dof_indices)
            grf_callback = getattr(
                self, "_hard_pact_grf_post_physics_substep", None
            )
            if grf_callback is not None:
                grf_callback()

    def _get_pinn_wb_dynamics(self):
        #           total GT forces  ,  generalized mass mat, bias vector
        return self._contact_forces_buff, self._wb_mass_mat_buff, self._wb_bias_vec_buff, self._torso_6dof_acceleration

    def _get_pinn_feedback(self, pos_actions, dof_pos, dof_vel):
        feedback_torques = (
            self._cahed_pgain * (pos_actions + self._default_dof_pos - dof_pos) - self._cahed_dgain * dof_vel
        )
        return feedback_torques

    def post_physics_step(self):
        self.common_step_counter += 1
        
        # prepare quantities
        self._base_pos[:] = self._robot.get_pos()
        self._check_base_pos_out_of_bound()       # check if the pos of the robot is out of terrain bounds
        self._base_pos[:] = self._robot.get_pos()
        self._base_quat_gs[:] = self._robot.get_quat()
        self._base_quat[:,-1] = self._robot.get_quat()[:,0]   # wxyz to xyzw
        self._base_quat[:,:3] = self._robot.get_quat()[:,1:4] # wxyz to xyzw
        self._base_euler[:] = get_euler_xyz(self._base_quat)
        self._base_lin_vel[:] = quat_rotate_inverse(self._base_quat, self._robot.get_vel())
        self._base_ang_vel[:] = quat_rotate_inverse(self._base_quat, self._robot.get_ang())
        self._projected_gravity = quat_rotate_inverse(self._base_quat, self._global_gravity)
        self._dof_pos[:] = self._robot.get_dofs_position(self._dof_indices)
        self._dof_vel[:] = self._robot.get_dofs_velocity(self._dof_indices)
        self._link_contact_forces[:] = self._robot.get_links_net_contact_force()
        self._feet_pos[:] = self._robot.get_links_pos()[:, self._feet_indices, :]
        self._feet_vel[:] = self._robot.get_links_vel()[:, self._feet_indices, :]
        self._dof_tau[:] = self._robot.get_dofs_force(self._dof_indices)


        # Some pinn specific stuff
        self._base_world_lin_vel[:] = self._robot.get_vel()
        self._base_world_ang_vel[:] = self._robot.get_ang()
        
        # Used to train the model, so reorganize this to match the model inidices
        #     extract the values used to calculate the dynamics consitentcy reward separately.
        self._grfs_buf[:] = self._robot.get_links_net_contact_force()[:, self._feet_indices, :].reshape(self._base_pos.shape[0], self._grf_dim)

        # All the below is done in the pinocchio indexing scheme [FL, FR, RL, RR]
        # Use the Pinocchio library to calculate the (1) contact forces and (2) whole-body dynamics of the robot for use
        #     in the dynamic consistency reward and PINN loss. All done in WORLD FRAME!
        
        #     extract the contact forces in pinocchio order GRF
        contact_temp = self._link_contact_forces[:, self.pino_feet_indices, :]

        #     push all the CUDA stuff from GPU to CPU for use by the PinocchioAsync class
        #     The whole-body pose
        wb_pos_np = torch.concatenate([self._base_pos, self._base_quat, self._dof_pos[:,self.model_2_pino_joint_map]], dim=1).cpu().numpy()
        
        #     The whole-body velocity
        wb_vel_np = torch.concatenate([self._base_world_lin_vel, self._base_world_ang_vel, self._dof_vel[:,self.model_2_pino_joint_map]], dim=1).cpu().numpy()
        
        #     The previous whole-body velocity
        wb_vel_prev_np = torch.concatenate([self._last_base_world_lin_vel, self._last_base_world_ang_vel, self._last_dof_vel[:,self.model_2_pino_joint_map]], dim=1).cpu().numpy()

        #     The GRF forces
        grf_np = contact_temp.reshape(contact_temp.shape[0], 12).unsqueeze(2).cpu().numpy()

        #     Pass the numpy (cpu) data structures to shared memeory
        self.async_pino_manager.shared.q[:]       = wb_pos_np        # num_envs x 19
        self.async_pino_manager.shared.qd[:]      = wb_vel_np        # num_envs x 18
        self.async_pino_manager.shared.qd_prev[:] = wb_vel_prev_np   # num_envs x 18
        self.async_pino_manager.shared.grf[:]     = grf_np           # num_envs x 4 x 3
        self.async_pino_manager.shared.dt[0]      = self._control_dt
        
        #     Pass the numpy (cpu) domain randomization parameters to shared memory
        self.async_pino_manager.shared.base_added_mass[:] = self._added_base_mass.cpu().numpy()  # num_envs x 1
        self.async_pino_manager.shared.base_com_shift[:] = self._base_com_bias.cpu().numpy()    # num_envs x 3

        self.async_pino_manager.compute_async()
        self.async_pino_manager.wait()            # blocking, wait until all workers are done

        # now stack the tensor lists to get the necessary state values
        self._wb_dynamics_buff[:]        = torch.from_numpy(
            self.async_pino_manager.shared.wb_dynamics).to(self._device) # num_envs x 18
        self._contact_forces_buff[:]     = torch.from_numpy(
            self.async_pino_manager.shared.wb_contacts).to(self._device) # num_envs x 18
        self._wb_mass_mat_buff[:]        = torch.from_numpy(
            self.async_pino_manager.shared.mass_mat).to(self._device)    # num_envs x 18 x 18
        self._wb_bias_vec_buff[:]        = torch.from_numpy(
            self.async_pino_manager.shared.bias).to(self._device)        # num_envs x 18
        self._torso_6dof_acceleration[:] = torch.from_numpy(
            self.async_pino_manager.shared.acc6d).to(self._device)       # num_envs x 6
        
        
        # Link contact state
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states = 1. * (torch.norm(
                self._link_contact_forces[:, self._contact_state_link_indices, :], dim=-1) > 1.)
        
        # update terrain heights info
        if self._cfg.terrain.measure_heights:
            self._update_surrounding_heights()
            if self._cfg.terrain.obtain_terrain_info_around_feet:
                self._calc_terrain_info_around_feet()
        
    def reset_idx(self, env_ids):
        # domain randomization
        if self._cfg.domain_rand.randomize_friction:
            self._randomize_friction(env_ids)
        if self._cfg.domain_rand.randomize_base_mass:
            self._randomize_base_mass(env_ids)
        if self._cfg.domain_rand.randomize_com_displacement:
            self._randomize_com_displacement(env_ids)
        if self._cfg.domain_rand.randomize_joint_armature:
            self._randomize_joint_armature(env_ids)
        if self._cfg.domain_rand.randomize_joint_friction:
            self._randomize_joint_friction(env_ids)
        if self._cfg.domain_rand.randomize_joint_damping:
            self._randomize_joint_damping(env_ids)
        if self._cfg.domain_rand.randomize_joint_stiffness:
            self._randomize_joint_stiffness(env_ids)
        if self._cfg.domain_rand.randomize_pd_gain:
            self._randomize_pd_gain(env_ids)        
        if self._cfg.domain_rand.randomize_motor_strength:
            self._randomize_motor_strength(env_ids)

        if self._cfg.control.randomize_pact_weights:
            self._randomize_pact_torque_weights(env_ids)
        
        self._last_dof_vel[env_ids] = 0.
        self._last_feet_vel[env_ids] = 0.
        self._last_base_lin_vel[env_ids] = 0.
        self._last_base_ang_vel[env_ids] = 0.

        self._dof_tau[env_ids] = 0.
        
        # PINN stuff
        self._grfs_buf[env_ids] = 0.
        self._contact_forces_buff[env_ids] = 0.
        self._wb_dynamics_buff[env_ids] = 0.
        self._wb_mass_mat_buff[env_ids] = 0.
        self._wb_bias_vec_buff[env_ids] = 0.
        self._torso_6dof_acceleration[env_ids] = 0.
        self._base_world_lin_vel[env_ids] = 0.
        self._base_world_ang_vel[env_ids] = 0.
        self._last_base_world_lin_vel[env_ids] = 0.
        self._last_base_world_ang_vel[env_ids] = 0.

    def reset_dofs(self, env_ids, dof_pos, dof_vel):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """

        self._dof_pos[env_ids] = dof_pos[:]
        self._dof_vel[env_ids] = dof_vel[:]
        
        self._robot.set_dofs_position(
            position=self._dof_pos[env_ids],
            dofs_idx_local=self._dof_indices,
            zero_velocity=True,
            envs_idx=env_ids,
        )
        self._robot.zero_all_dofs_velocity(env_ids)

    def reset_root_states(self, env_ids, base_pos, base_quat, base_lin_vel, base_ang_vel):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base pos
        self._base_pos[env_ids, :] = base_pos[:]
        self._robot.set_pos(
            self._base_pos[env_ids], zero_velocity=False, envs_idx=env_ids)

        # base quat
        self._base_quat[env_ids, :] = base_quat[:]
        self._base_quat_gs[env_ids, 0] = self._base_quat[env_ids, 3]  # xyzw to wxyz
        self._base_quat_gs[env_ids, 1:4] = self._base_quat[env_ids, 0:3] # xyzw to wxyz
        self._robot.set_quat(
            self._base_quat_gs[env_ids], zero_velocity=False, envs_idx=env_ids)
        self._robot.zero_all_dofs_velocity(env_ids)

        # update projected gravity
        self._projected_gravity = quat_rotate_inverse(self._base_quat, self._global_gravity)

        # reset root states - velocity
        self._base_lin_vel[env_ids] = base_lin_vel[:]
        self._base_ang_vel[env_ids] = base_ang_vel[:]
        base_vel = torch.concat(
            [self._base_lin_vel[env_ids], self._base_ang_vel[env_ids]], dim=1)
        self._robot.set_dofs_velocity(velocity=base_vel, dofs_idx_local=[
                                     0, 1, 2, 3, 4, 5], envs_idx=env_ids)

    def update_sensors(self):
        # Genesis currently exposes depth update via `update_depth_images`
        if self._cfg.sensor.add_depth:
            return self._update_depth_images()

    def update_terrain_curriculum(self, env_ids, move_up, move_down):
        self._terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self._terrain_levels[env_ids] = torch.where(self._terrain_levels[env_ids] >= self._max_terrain_level,
                                                   torch.randint_like(
                                                       self._terrain_levels[env_ids], self._max_terrain_level),
                                                   torch.clip(self._terrain_levels[env_ids], 0))  # (the minumum level is zero)
        self._env_origins[env_ids] = self._terrain_origins[self._terrain_levels[env_ids],
            self._terrain_types[env_ids]]

    def push_robots(self):
        dofs_vel = self._robot.get_dofs_velocity()

        # Convert timeout durations to integer step intervals
        push_steps = torch.clamp(
            (self.push_timeouts / self._control_dt).int().view(-1), min=1
        )
        wrench_steps = torch.clamp(
            (self.wrench_timeouts / self._control_dt).int().view(-1), min=1
        )
        vert_steps = torch.clamp(
            (self.vert_timeouts / self._control_dt).int().view(-1), min=1
        )

        # Boolean masks of envs whose timeout has elapsed
        push_mask = ((self.common_step_counter % push_steps) == 0).view(-1)
        wrench_mask = ((self.common_step_counter % wrench_steps) == 0).view(-1)
        vert_mask = ((self.common_step_counter % vert_steps) == 0).view(-1)

        num_push_reset = int(push_mask.sum().item())
        num_wrench_reset = int(wrench_mask.sum().item())
        num_vert_reset = int(vert_mask.sum().item())

        # Apply planar push
        if num_push_reset > 0:
            lin_vel = torch_rand_float(
                -self.push_value,
                self.push_value,
                (num_push_reset, 2),
                self._device,
            )
            
            if self._cfg.env.lateral_push_only:
                lin_vel[:,0] = 0.0
            
            self._rand_push_vels[push_mask, :2] = lin_vel
            dofs_vel[push_mask, :2] += lin_vel

        # Apply angular wrench
        if num_wrench_reset > 0:
            ang_push = torch_rand_float(
                -self.angular_push_value,
                self.angular_push_value,
                (num_wrench_reset, 3),
                self._device,
            )
            self._rand_wrench_vels[wrench_mask, :] = ang_push
            dofs_vel[wrench_mask, 3:6] += ang_push

        # Apply downward vertical push
        if num_vert_reset > 0:
            vert_push = torch_rand_float(
                -self.vert_value,
                0.0,
                (num_vert_reset, 1),
                self._device,
            )
            self._rand_push_vels[vert_mask, 2:3] = vert_push
            dofs_vel[vert_mask, 2:3] += vert_push

        # Resample timeout intervals
        if num_push_reset > 0:
            self.push_timeouts[push_mask] = torch.round(
                torch_rand_float(
                    self.push_interval_min,
                    self.push_interval_max,
                    (num_push_reset, 1),
                    self._device,
                ),
                decimals=self.n_digits,
            ).float()

        if num_wrench_reset > 0:
            self.wrench_timeouts[wrench_mask] = torch.round(
                torch_rand_float(
                    self.wrench_timeout_min,
                    self.wrench_timeout_max,
                    (num_wrench_reset, 1),
                    self._device,
                ),
                decimals=self.n_digits,
            ).float()

        if num_vert_reset > 0:
            self.vert_timeouts[vert_mask] = torch.round(
                torch_rand_float(
                    self.vert_interval_min,
                    self.vert_interval_max,
                    (num_vert_reset, 1),
                    self._device,
                ),
                decimals=self.n_digits,
            ).float()

        self._robot.set_dofs_velocity(dofs_vel)

    def draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height points
        if not self._cfg.terrain.measure_heights:
            return
        self._scene.clear_debug_objects()
        
        # Height points around feet
        height_points = torch.zeros(self._num_envs, 9*len(self._feet_indices), 3, device=self._device)
        foot_points = self._feet_pos + self._cfg.terrain.border_size
        foot_points = (foot_points/self._cfg.terrain.horizontal_scale).long()
        px = foot_points[:, :, 0].view(-1)
        py = foot_points[:, :, 1].view(-1)
        heights1 = self._height_samples[px-1, py]  # [x-0.1, y]
        heights2 = self._height_samples[px+1, py]  # [x+0.1, y]
        heights3 = self._height_samples[px, py-1]  # [x, y-0.1]
        heights4 = self._height_samples[px, py+1]  # [x, y+0.1]
        heights5 = self._height_samples[px, py]    # [x, y]
        heights6 = self._height_samples[px-1, py-1]  # [x-0.1, y-0.1]
        heights7 = self._height_samples[px+1, py+1]  # [x+0.1, y+0.1]
        heights8 = self._height_samples[px-1, py+1]  # [x-0.1, y+0.1]
        heights9 = self._height_samples[px+1, py-1]  # [x+0.1, y-0.1]
        for i in range(len(self._feet_indices)):
            height_points[0, i*9+0, 0] = (px-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+0, 1] = (py-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+0, 2] = heights6.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+1, 0] = (px-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+1, 1] = py.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+1, 2] = heights1.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+2, 0] = px.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+2, 1] = (py-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+2, 2] = heights3.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+3, 0] = px.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+3, 1] = (py+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+3, 2] = heights4.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+4, 0] = px.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+4, 1] = py.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+4, 2] = heights5.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+5, 0] = (px+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+5, 1] = py.view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+5, 2] = heights2.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+6, 0] = (px+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+6, 1] = (py+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+6, 2] = heights7.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+7, 0] = (px-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+7, 1] = (py+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+7, 2] = heights8.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
            
            height_points[0, i*9+8, 0] = (px+1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+8, 1] = (py-1).view(self._num_envs, -1)[0, i] * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size
            height_points[0, i*9+8, 2] = heights9.view(self._num_envs, -1)[0, i] * self._cfg.terrain.vertical_scale
        
        # print(f"shape of height_points: ", height_points.shape) # (num_envs, num_points, 3)
        self._scene.draw_debug_spheres(height_points[0, :], radius=0.02, color=(1, 0, 0, 0.7))  # only draw for the first env

    def set_viewer_camera(self, eye: np.ndarray, target: np.ndarray):
        self._scene.viewer.set_camera_pose(pos=eye, lookat=target)
    
    # def _step_domian_rand(self, num_iters):
    #     if (num_iters - self.push_warmup_step) > self.num_push_steps:
    #         return
        
    #     elif num_iters <= self.push_warmup_step:
    #         print("Push Value: ", self.push_value)
    #         print("Angular Push Value: ", self.angular_push_value)
    #         print("Vertical Push Value: ", self.vert_value)
    #         print("Mass Max Value: ", self.mass_max_value)
    #         print("COM Delta X Value: ", self.com_delta_x_value)
    #         print("COM Delta Y Value: ", self.com_delta_y_value)
    #         print("COM Delta Z Value: ", self.com_delta_z_value)
    #         print("Joint Stiffness Bounds: ", self.joint_stiffness_bound_current)
    #         print("Joint Damping Bounds: ", self.joint_damping_bound_current)
    #         # print("Torque Limits - ", self.torque_limits[0])
    #         return

    #     adjusted_step = num_iters - self.push_warmup_step
        
    #     # Safety catch, hopefully isn't needed really
    #     if adjusted_step == 0:
    #         print("Push Value: ", self.push_value)
    #         print("Angular Push Value: ", self.angular_push_value)
    #         print("Vertical Push Value: ", self.vert_value)
    #         print("Mass Max Value: ", self.mass_max_value)
    #         print("COM Delta X Value: ", self.com_delta_x_value)
    #         print("COM Delta Y Value: ", self.com_delta_y_value)
    #         print("COM Delta Z Value: ", self.com_delta_z_value)
    #         print("Joint Stiffness Bounds: ", self.joint_stiffness_bound_current)
    #         print("Joint Damping Bounds: ", self.joint_damping_bound_current)
    #         # print("Torque Limits - ", self.torque_limits[0])
    #         return

    #     self.push_value      = (adjusted_step / self.num_push_steps) * self.push_diff + self.push_bounds[0]
    #     self.angular_push_value = (adjusted_step / self.num_push_steps) * self.angular_push_diff + self.angular_push_bounds[0]
    #     self.vert_value      = (adjusted_step / self.num_push_steps) * self.vert_diff + self.vert_bounds[0]
    #     self.mass_max_value  = (adjusted_step / self.num_push_steps) * self.mass_bounds_diff + self.max_mass_bounds[0]
    #     self.com_delta_x_value = (adjusted_step / self.num_push_steps) * self.com_delta_x_diff + self.com_delta_x_bounds[0]
    #     self.com_delta_y_value = (adjusted_step / self.num_push_steps) * self.com_delta_y_diff + self.com_delta_y_bounds[0]
    #     self.com_delta_z_value = (adjusted_step / self.num_push_steps) * self.com_delta_z_diff + self.com_delta_z_bounds[0]
    #     self.joint_stiffness_bound_current = (adjusted_step / self.num_push_steps) * self.joint_stiffness_range + self.joint_stiffness_bounds_start
    #     self.joint_damping_bound_current = (adjusted_step / self.num_push_steps) * self.joint_damping_range + self.joint_damping_bounds_start

       
    #     # If we haven't returned already by now, then we are stepping, and so we want to reset the vertical com-shift bounds
    #     #     if necessary
    #     if self.com_rand_z_positive:
    #         self.com_delta_z_val_bounds = [-self._cfg.domain_rand.com_displacement_z_min, self.com_delta_z_value]
        
        
    #     # self._torque_limits   = (adjusted_step / self.num_push_steps) * self.torque_limits_diff  + self.torque_limits_lower

    #     print("Push Value: ", self.push_value)
    #     print("Angular Push Value: ", self.angular_push_value)
    #     print("Vertical Push Value: ", self.vert_value)
    #     print("Mass Max Value: ", self.mass_max_value)
    #     print("COM Delta X Value: ", self.com_delta_x_value)
    #     print("COM Delta Y Value: ", self.com_delta_y_value)
    #     print("COM Delta Z Value: ", self.com_delta_z_value)
    #     print("Joint Stiffness Bounds: ", self.joint_stiffness_bound_current)
    #     print("Joint Damping Bounds: ", self.joint_damping_bound_current)
    #     # print("Torque Limits - ", self.torque_limits[0])

    def _print_domain_rand_values(self, prefix=""):
        print(prefix)
        print("Phase: ", self.domain_rand_phase)
        print("Joint Dynamics Progress: ", self.domain_rand_joint_dynamics_progress)
        print("Mass/COM Progress: ", self.domain_rand_mass_com_progress)
        print("Disturbance Progress: ", self.domain_rand_disturbance_progress)
        print("Push Value: ", self.push_value)
        print("Angular Push Value: ", self.angular_push_value)
        print("Vertical Push Value: ", self.vert_value)
        print("Mass Max Value: ", self.mass_max_value)
        print("COM Delta X Value: ", self.com_delta_x_value)
        print("COM Delta Y Value: ", self.com_delta_y_value)
        print("COM Delta Z Value: ", self.com_delta_z_value)
        print("Joint Stiffness Bounds: ", self.joint_stiffness_bound_current)
        print("Joint Damping Bounds: ", self.joint_damping_bound_current)
        print("Joint Friction Bounds: ", self.joint_friction_bound_current)


    def _step_domian_rand(self, num_iters, mean_reward=None):
        """
        Three-phase performance-gated domain-rand curriculum.

        Phase 1: increase joint-level dynamics randomization.
        Phase 2: increase mass + COM randomization.
        Phase 3: increase external disturbance randomization.
        """

        def _interp(p, low, diff):
            return p * diff + low

        # -----------------------------
        # Reward EMA / recovery gating
        # -----------------------------
        if mean_reward is not None:
            mean_reward = float(mean_reward)

            # calculate the EMA of the tracked reward signal
            if self.domain_rand_reward_ema is None:
                self.domain_rand_reward_ema = mean_reward
            else:
                a = self.domain_rand_ema_alpha
                self.domain_rand_reward_ema = (
                    (1.0 - a) * self.domain_rand_reward_ema + a * mean_reward
                )

            # Store recent EMA history
            self.domain_rand_reward_ema_hist.append(self.domain_rand_reward_ema)

            # Recent-window reference performance
            hist = np.asarray(self.domain_rand_reward_ema_hist, dtype=np.float32)

            if len(hist) < 10:
                self.domain_rand_best_reward_ema = float(hist.max())
            else:
                self.domain_rand_best_reward_ema = float(
                    np.quantile(hist, self.domain_rand_best_quantile)
                )

            self.required_reward = (
                self.domain_rand_recovery_ratio * self.domain_rand_best_reward_ema
            )

            # if self.domain_rand_max_required_reward is not None:
            #     self.required_reward = min(self.required_reward, self.domain_rand_max_required_reward)

            can_step = (
                self.domain_rand_reward_ema >= self.required_reward
                and self.domain_rand_reward_ema >= self.domain_rand_min_reward
            )
        else:
            self.required_reward = None
            can_step = True

        enough_time_since_step = (
            num_iters - self.domain_rand_last_step_iter
        ) >= self.domain_rand_step_interval


        # Skip all the below if we are still in the warm-up stage
        #    butI want to log the ema stuff for debugging, so still calculate all of that
        if num_iters <= self.push_warmup_step:
            self._print_domain_rand_values("[DomainRand] Warmup: holding initial values.")
            return


        if not can_step or not enough_time_since_step:
            self.domain_rand_frozen = True
            self._print_domain_rand_values(
                "[DomainRand] Frozen | "
                f"reward_ema={self.domain_rand_reward_ema}, "
                f"required={self.required_reward}, "
                f"min={self.domain_rand_min_reward}, "
            )
            return

        self.domain_rand_frozen = False
        self.domain_rand_last_step_iter = num_iters

        # -----------------------------
        # Phase selection
        # -----------------------------
        if self.domain_rand_phase == "joint_dynamics":
            self.domain_rand_joint_dynamics_progress = min(
                1.0,
                self.domain_rand_joint_dynamics_progress + self.domain_rand_joint_dynamics_delta,
            )

            if self.domain_rand_joint_dynamics_progress >= 1.0:
                self._advance_domain_rand_phase()

        elif self.domain_rand_phase == "mass_com":
            self.domain_rand_mass_com_progress = min(
                1.0,
                self.domain_rand_mass_com_progress + self.domain_rand_mass_com_delta,
            )

            if self.domain_rand_mass_com_progress >= 1.0:
                self._advance_domain_rand_phase()

        elif self.domain_rand_phase == "disturbance":
            self.domain_rand_disturbance_progress = min(
                1.0,
                self.domain_rand_disturbance_progress + self.domain_rand_disturbance_delta,
            )

            if self.domain_rand_disturbance_progress >= 1.0:
                self._advance_domain_rand_phase()

        # -----------------------------
        # Apply mass + COM progress
        # -----------------------------
        p_mc = self.domain_rand_mass_com_progress

        self.mass_max_value = _interp(
            p_mc, self.max_mass_bounds[0], self.mass_bounds_diff
        )

        self.com_delta_x_value = _interp(
            p_mc, self.com_delta_x_bounds[0], self.com_delta_x_diff
        )
        self.com_delta_y_value = _interp(
            p_mc, self.com_delta_y_bounds[0], self.com_delta_y_diff
        )
        self.com_delta_z_value = _interp(
            p_mc, self.com_delta_z_bounds[0], self.com_delta_z_diff
        )

        # -----------------------------
        # Apply disturbance progress
        # -----------------------------
        p_dist = self.domain_rand_disturbance_progress

        self.push_value = _interp(
            p_dist, self.push_bounds[0], self.push_diff
        )
        self.angular_push_value = _interp(
            p_dist, self.angular_push_bounds[0], self.angular_push_diff
        )
        self.vert_value = _interp(
            p_dist, self.vert_bounds[0], self.vert_diff
        )

        # -----------------------------
        # Apply joint dynamics progress
        # -----------------------------
        p_joint = self.domain_rand_joint_dynamics_progress

        self.joint_stiffness_bound_current = (
            p_joint * self.joint_stiffness_range + self.joint_stiffness_bounds_start
        )
        self.joint_damping_bound_current = (
            p_joint * self.joint_damping_range + self.joint_damping_bounds_start
        )
        self.joint_friction_bound_current = (
            p_joint * self.joint_friction_range + self.joint_friction_bounds_start
        )

        if self.com_rand_z_positive:
            self.com_delta_z_val_bounds = [
                -self._cfg.domain_rand.com_displacement_z_min,
                self.com_delta_z_value,
            ]
        else:
            self.com_delta_z_val_bounds = [
                -self.com_delta_z_value,
                self.com_delta_z_value,
            ]

        self._print_domain_rand_values("[DomainRand] Stepped --")


    #----- Protected methods -----#
    def _parse_cfg(self):
        self._debug = self._cfg.env.debug
        self._control_dt = self._cfg.control.dt

        self.sim_dt = self._control_dt / self._cfg.control.decimation
        self.sim_substeps = 1

        self._batch_dofs_links_info = self._cfg.domain_rand.randomize_joint_armature or \
                self._cfg.domain_rand.randomize_joint_friction or \
                self._cfg.domain_rand.randomize_joint_damping
        
        # Depth Camera
        if self._cfg.sensor.add_depth:
            self.frame_count = 0

        # Domain rand curriculum stuff
        self.n_digits = 2

        self.vert_interval_min = self._cfg.domain_rand.vert_interval_min
        self.vert_interval_max = self._cfg.domain_rand.vert_interval_max

        self.push_interval_min = self._cfg.domain_rand.push_interval_min
        self.push_interval_max = self._cfg.domain_rand.push_interval_max

        self.wrench_timeout_min = self._cfg.domain_rand.wrench_timeout_min
        self.wrench_timeout_max = self._cfg.domain_rand.wrench_timeout_max

        self.use_domainrand_curriculum = self._cfg.domain_rand.use_domainrand_curriculum
        self.com_rand_z_positive = self._cfg.domain_rand.com_rand_z_positive
        self.num_push_steps = self._cfg.domain_rand.num_push_steps
        self.push_warmup_step = self._cfg.domain_rand.push_warmup
        
        self.num_domain_jumps =  self._cfg.domain_rand.num_jumps

        self.num_steps_per_jump = int(self.num_push_steps / self.num_domain_jumps)

        print("++++++++++++++ self.num_steps_per_jump -- ", self.num_steps_per_jump)

        self.push_bounds = [self._cfg.domain_rand.min_push_vel_xy,
                            self._cfg.domain_rand.max_push_vel_xy]
        self.push_diff = self.push_bounds[1] - self.push_bounds[0]
        self.push_value = self.push_bounds[0]
        
        self.vert_bounds = [self._cfg.domain_rand.min_vertical_push,
                            self._cfg.domain_rand.max_vertical_push]
        self.vert_diff = self.vert_bounds[1] - self.vert_bounds[0]
        self.vert_value = self.vert_bounds[0]
        
        self.angular_push_bounds = [self._cfg.domain_rand.min_push_torque,
                                    self._cfg.domain_rand.max_push_torque]
        self.angular_push_diff = (
            self.angular_push_bounds[1] - self.angular_push_bounds[0]
        )
        self.angular_push_value = self.angular_push_bounds[0]

        self.max_mass_bounds = [self._cfg.domain_rand.min_added_mass_max,
                                self._cfg.domain_rand.max_added_mass_max]
        
        self.mass_min = self._cfg.domain_rand.added_mass_min
        self.mass_bounds_diff = self.max_mass_bounds[1] - self.max_mass_bounds[0]
        self.mass_max_value = self.max_mass_bounds[0]

        self.com_delta_x_bounds = [self._cfg.domain_rand.com_displacement_x_min, self._cfg.domain_rand.com_displacement_x_max]
        self.com_delta_x_diff = self.com_delta_x_bounds[1] - self.com_delta_x_bounds[0]
        self.com_delta_x_value = self.com_delta_x_bounds[0]

        self.com_delta_y_bounds = [self._cfg.domain_rand.com_displacement_y_min, self._cfg.domain_rand.com_displacement_y_max]
        self.com_delta_y_diff = self.com_delta_y_bounds[1] - self.com_delta_y_bounds[0]
        self.com_delta_y_value = self.com_delta_y_bounds[0]

        # When we start stepping the domain randomization values, the z-com shift will be purely positive
        if self.com_rand_z_positive:
            self.com_delta_z_bounds = [self._cfg.domain_rand.com_displacement_z_min_pos, self._cfg.domain_rand.com_displacement_z_max]
        else:
            self.com_delta_z_bounds = [self._cfg.domain_rand.com_displacement_z_min, self._cfg.domain_rand.com_displacement_z_max]
        self.com_delta_z_diff = self.com_delta_z_bounds[1] - self.com_delta_z_bounds[0]
        # No matter what, before we step the value will be the z-min that can be negative
        self.com_delta_z_value = self._cfg.domain_rand.com_displacement_z_min

        # This will be reset in the step_domian_rand function
        self.com_delta_z_val_bounds = [-self.com_delta_z_value, self.com_delta_z_value]

        self.joint_stiffness_bounds_start = self._cfg.domain_rand.joint_stiffness_range_start
        self.joint_stiffness_bounds_end   = self._cfg.domain_rand.joint_stiffness_range_end
        self.joint_stiffness_range        = np.array(self._cfg.domain_rand.joint_stiffness_range_end) - np.array(self._cfg.domain_rand.joint_stiffness_range_start)
        self.joint_stiffness_bound_current = self.joint_stiffness_bounds_start

        self.joint_damping_bounds_start = self._cfg.domain_rand.joint_damping_range_start
        self.joint_damping_bounds_end   = self._cfg.domain_rand.joint_damping_range_end
        self.joint_damping_range        = np.array(self._cfg.domain_rand.joint_damping_range_end) - np.array(self._cfg.domain_rand.joint_damping_range_start)
        self.joint_damping_bound_current = self.joint_damping_bounds_start

        self.joint_friction_bounds_start = self._cfg.domain_rand.joint_friction_range_start
        self.joint_friction_bounds_end   = self._cfg.domain_rand.joint_friction_range_end
        self.joint_friction_range        = np.array(self.joint_friction_bounds_end) - np.array(self.joint_friction_bounds_start)
        self.joint_friction_bound_current = self.joint_friction_bounds_start


        # Tradeoff curriculum stuff
        self.feedforward_tau_weight = torch.ones((self._cfg.env.num_envs, 1), device=self._device, dtype=torch.float)
        self.feedback_tau_weight = torch.ones((self._cfg.env.num_envs, 1), device=self._device, dtype=torch.float)

        self.feedforward_tau_weight_clean = torch.ones((self._cfg.env.num_envs, 1), device=self._device, dtype=torch.float)
        self.feedback_tau_weight_clean = torch.ones((self._cfg.env.num_envs, 1), device=self._device, dtype=torch.float)

        self._wb_dim = self._cfg.env.whole_body_dim
        self._grf_dim = self._cfg.env.grf_dim
        
        self._init_domain_rand_curriculum_state()
        
        
    def _init_domain_rand_curriculum_state(self):
        self.domain_rand_joint_dynamics_progress = 0.0
        self.domain_rand_mass_com_progress = 0.0
        self.domain_rand_disturbance_progress = 0.0

        self.domain_rand_curriculum_phases = []
        if getattr(self._cfg.domain_rand, "use_joint_dynamics_curriculum", True):
            self.domain_rand_curriculum_phases.append("joint_dynamics")
        if getattr(self._cfg.domain_rand, "use_mass_com_curriculum", True):
            self.domain_rand_curriculum_phases.append("mass_com")
        if getattr(self._cfg.domain_rand, "use_disturbance_curriculum", True):
            self.domain_rand_curriculum_phases.append("disturbance")
        self.domain_rand_phase = (
            self.domain_rand_curriculum_phases[0]
            if self.domain_rand_curriculum_phases
            else "complete"
        )

        self.domain_rand_joint_dynamics_delta = getattr(
            self._cfg.domain_rand, "joint_dynamics_progress_delta", 0.002
        )
        self.domain_rand_mass_com_delta = getattr(
            self._cfg.domain_rand, "mass_com_progress_delta", 0.002
        )
        self.domain_rand_disturbance_delta = getattr(
            self._cfg.domain_rand, "disturbance_progress_delta", 0.001
        )

        self.domain_rand_frozen = False
        self.domain_rand_reward_ema = None
        self.domain_rand_best_reward_ema = -float("inf")

        self.domain_rand_recovery_ratio = getattr(
            self._cfg.domain_rand, "recovery_ratio", 0.70
        )
        
        self.domain_rand_min_reward = getattr(
        
            self._cfg.domain_rand, "min_reward_to_step", 12.0
        )
        
        self.domain_rand_step_interval = getattr(
            self._cfg.domain_rand, "step_interval", 100
        )
        
        self.domain_rand_last_step_iter = -10**9
        
        self.domain_rand_ema_alpha = getattr(
            self._cfg.domain_rand, "reward_ema_alpha", 0.05
        )
        
        self.domain_rand_max_required_reward = getattr(
            self._cfg.domain_rand, "max_required_reward", 22.0
        )
        
        self.domain_rand_reward_ema_hist = deque(
            maxlen=getattr(self._cfg.domain_rand, "best_reward_window", 500)
        )
        
        self.domain_rand_best_quantile = getattr(
            self._cfg.domain_rand, "best_reward_quantile", 0.90
            )
        
        self.required_reward = 0.0

    def _advance_domain_rand_phase(self):
        if self.domain_rand_phase not in self.domain_rand_curriculum_phases:
            self.domain_rand_phase = "complete"
            return

        phase_idx = self.domain_rand_curriculum_phases.index(self.domain_rand_phase)
        next_idx = phase_idx + 1
        self.domain_rand_phase = (
            self.domain_rand_curriculum_phases[next_idx]
            if next_idx < len(self.domain_rand_curriculum_phases)
            else "complete"
        )
        self.domain_rand_best_reward_ema = self.domain_rand_reward_ema
    
    # ------------- Callbacks --------------
    def _setup_camera(self):
        ''' Set camera position and direction
        '''
        print("Adding camera to the scene!")
        self._floating_camera = self._scene.add_camera(
            res= (1280, 960),
            pos=np.array(self._cfg.viewer.pos),
            lookat=np.array(self._cfg.viewer.lookat),
            fov=40,
            GUI=True,
        )

    def _create_sim(self):
        # create scene
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.sim_dt,
                substeps=self.sim_substeps),
            viewer_options=gs.options.ViewerOptions(
                # max_FPS=int(1 / self._control_dt * self._cfg.control.decimation),
                camera_pos=np.array(self._cfg.viewer.pos),
                camera_lookat=np.array(self._cfg.viewer.lookat),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=self._cfg.viewer.rendered_envs_idx,
                shadow=False,
                ),
            rigid_options=gs.options.RigidOptions(
                dt=self.sim_dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                enable_self_collision=True,
                max_collision_pairs=self._cfg.sim.max_collision_pairs,
                IK_max_targets=self._cfg.sim.IK_max_targets,
                batch_dofs_info=self._batch_dofs_links_info,
                batch_links_info=self._batch_dofs_links_info,
            ),
            show_viewer=not self._headless,
            **getattr(self, "_payload_scene_options", lambda: {})(),
        )


        # add camera if needed
        if self._cfg.viewer.add_camera:
            self._setup_camera()

        # add terrain
        mesh_type = self._cfg.terrain.mesh_type
        if mesh_type == 'plane':
            self._gs_terrain = self._scene.add_entity(
                gs.morphs.URDF(
                    file="urdf/plane/plane.urdf", 
                    fixed=True)
                )
        elif mesh_type == 'heightfield':
            self._terrain = getattr(self, '_prepared_terrain', None) or Terrain(self._cfg.terrain)
            self._create_heightfield()
        elif mesh_type == 'trimesh':
            raise NotImplementedError("Trimesh terrain is not validated yet in Genesis, please use heightfield for now.")
            self._terrain = Terrain(self._cfg.terrain)
            self._create_trimesh()
        else:
            raise ValueError(f"Unsupported terrain mesh type: {mesh_type}")
        self._gs_terrain.set_friction(self._cfg.terrain.static_friction)
        # specify the boundary of the heightfield
        self._terrain_x_range = torch.zeros(2, device=self._device)
        self._terrain_y_range = torch.zeros(2, device=self._device)
        if self._cfg.terrain.mesh_type in ['heightfield', 'trimesh']:
            # give a small margin(1.0m)
            self._terrain_x_range[0] = -self._cfg.terrain.border_size + 1.0
            self._terrain_x_range[1] = self._cfg.terrain.border_size + \
                self._cfg.terrain.num_rows * self._cfg.terrain.terrain_length - 1.0
            self._terrain_y_range[0] = -self._cfg.terrain.border_size + 1.0
            self._terrain_y_range[1] = self._cfg.terrain.border_size + \
                self._cfg.terrain.num_cols * self._cfg.terrain.terrain_width - 1.0
        elif self._cfg.terrain.mesh_type == 'plane':  # the plane used has limited size,
            # and the origin of the world is at the center of the plane
            self._terrain_x_range[0] = -self._cfg.terrain.plane_length/2+1
            self._terrain_x_range[1] = self._cfg.terrain.plane_length/2-1
            # the plane is a square
            self._terrain_y_range[0] = -self._cfg.terrain.plane_length/2+1
            self._terrain_y_range[1] = self._cfg.terrain.plane_length/2-1

    def _create_envs(self):
        # Create envs
        asset_path = self._cfg.asset.file.format(
            LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        self._robot = self._scene.add_entity(
            gs.morphs.URDF(
                file=os.path.join(asset_root, asset_file),
                merge_fixed_links=True,
                links_to_keep=self._cfg.asset.links_to_keep,
                pos=np.array(self._cfg.init_state.pos),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),  # wxyz
                fixed=self._cfg.asset.fix_base_link,
            ),
            visualize_contact=self._debug,
        )
        
        # add camera if needed
        if self._cfg.sensor.add_depth:
            self._setup_depth_camera()
        
        add_payload = getattr(self, '_add_payload', None)
        if add_payload is not None:
            add_payload()
        # build
        self._scene.build(n_envs=self._num_envs)

        self._get_env_origins()

        self._dof_names = self._cfg.asset.dof_names
        self._num_dof = len(self._cfg.asset.dof_names)


        # name to indices
        self._dof_indices = [self._robot.get_joint(
            name).dof_start for name in self._cfg.asset.dof_names]
        
        print(f"motor dof indices: {self._cfg.asset.dof_names}")
        print(f"motor dof indices: {self._dof_indices}")
        
        # find link indices, termination links, penalized links, and feet
        def find_link_indices(names):
            link_indices = list()
            for link in self._robot.links:
                flag = False
                for name in names:
                    if name in link.name:
                        flag = True
                if flag:
                    link_indices.append(link.idx - self._robot.link_start)
            return link_indices
        
        ###
        #  Load an istance of the robot model within a pinocchio rigid body dynamics library class
        #      and create the necessary index maps.
        ###
        
        # Create a pinocchio dynamics model and data container
        self.pino_model = pn.buildModelFromUrdf(os.path.join(asset_root, asset_file), pn.JointModelFreeFlyer())
        self.pino_data  = self.pino_model.createData()

        # Create the joint mappings from model-2-pino and pino-2-model - model: [FR, FL, RR, RL], pino: [FL, FR, RL, RR]
        pino_dof_names = [name for name in self.pino_model.names[2:]]   # skip the universe and base joints

        print("pino_dof_names", self.pino_model.names)
                
        # TODO - confirm loaded pino model has the base-joint idx as the SECOND joint after the universe joint.
        self.pino_base_idx = 1 

        self._robot_mass = pn.computeTotalMass(self.pino_model)
        print("self._robot_mass: ", self._robot_mass)

        # Maps from the [FR, FL, RR, RL] leg order used by the model to the [FL, FR, RL, RR] order used by pinocchio 
        #       I have confirmed that this is the order the joints load in for these URDF's but this should
        #       be safe for aribitrary orderings.
        self.model_2_pino_joint_map = []
        for dof_name in pino_dof_names:
            self.model_2_pino_joint_map.append(self._dof_names.index(dof_name))

        print("self.model_2_pino_joint_map")
        print(self.model_2_pino_joint_map)
        
        # Maps from pinocchio's leg order to the [FR, FL, RR, RL] ordering used by the learning model and
        #      enforced in this code. Note, pinocchio's DOF positions uses a quat for the orientation
        #      and so has a lightly different indexing scheme from the output of the elements of the 
        #      dynamics equations we will use, so we need both
        self.pino_2_model_joint_pos_map = []
        self.pino_2_model_joint_act_map = []
        for joint_name in self._dof_names:
            joint_id = self.pino_model.getJointId(joint_name)  # pull out the pinocchio idx for this joint
            joint = self.pino_model.joints[joint_id]           # pull out the joint itself
            v_idx = joint.idx_v                                # Get the start index of the joint's DoFs in the velocity vector (v)
            q_idx = joint.idx_q                                # Get the start index of the joint's DoFs in the configuration vector (q)
            # The joints we care about only have a single DOF...
            self.pino_2_model_joint_act_map.append(v_idx)
            self.pino_2_model_joint_pos_map.append(q_idx)

        print("self.pino_2_model_joint_pos_map and self.pino_2_model_joint_act_map")
        print(self.pino_2_model_joint_pos_map)
        print(self.pino_2_model_joint_act_map)


        # Also need a separate list of foot names and indicies... so stupid...
        self.pino_foot_names = []

        for frame in self.pino_model.frames:
            name = frame.name
            if name.endswith("foot"):
                self.pino_foot_names.append(name)

        self.pino_feet_indices = find_link_indices(self.pino_foot_names)

        self._termination_contact_indices = find_link_indices(
            self._cfg.asset.terminate_after_contacts_on)
        all_link_names = [link.name for link in self._robot.links]
        print(f"all link names: {all_link_names}")
        print("termination link indices:", self._termination_contact_indices)
        
        self._penalized_contact_indices = find_link_indices(
            self._cfg.asset.penalize_contacts_on)
        print(f"penalized link indices: {self._penalized_contact_indices}")
        
        # self._feet_names = [
        #     link.name for link in self._robot.links if self._cfg.asset.foot_name in link.name]

        self._feet_names = self._cfg.asset.foot_name
        self._feet_indices = find_link_indices(self._feet_names)
        
        print(f"feet names: {self._feet_names}, feet link indices: {self._feet_indices}")
        assert len(self._feet_indices) > 0
        
        self._base_link_index = self._robot.base_link_idx - self._robot.link_start
        # print(f"base link index: {self._base_link_index}")
        
        if self._cfg.asset.obtain_link_contact_states:
            self._contact_state_link_indices = find_link_indices(
                self._cfg.asset.contact_state_link_names
            )

        # dof position limits
        self._dof_pos_limits = torch.stack(
            self._robot.get_dofs_limit(self._dof_indices), dim=1)
        
        # Genesis don't provide api for accessing vel limits, so we set it here
        if hasattr(self._cfg.asset, "dof_vel_limits"):
            self._dof_vel_limits = torch.tensor(self._cfg.asset.dof_vel_limits, device=self._device).unsqueeze(0)
        
        self._torque_limits = self._robot.get_dofs_force_range(self._dof_indices)[
            1]
        
        self.torque_limits_override = torch.from_numpy(np.array([23.7, 23.7, 35.55, 23.7, 23.7, 35.55, 23.7, 23.7, 35.55, 23.7, 23.7, 35.55])).to(self._device)

        self.torque_limits_lower = self._torque_limits.clone()
        self.torque_limits_diff = self.torque_limits_override - self._torque_limits

        self.dof_pos_limits_hard = self._dof_pos_limits.clone()

        for i in range(self._dof_pos_limits.shape[0]):
            # soft limits
            m = (self._dof_pos_limits[i, 0] + self._dof_pos_limits[i, 1]) / 2
            r = self._dof_pos_limits[i, 1] - self._dof_pos_limits[i, 0]
            self._dof_pos_limits[i, 0] = (
                m - 0.5 * r * self._cfg.rewards.soft_dof_pos_limit
            )
            self._dof_pos_limits[i, 1] = (
                m + 0.5 * r * self._cfg.rewards.soft_dof_pos_limit
            )
            
        self._init_domain_params()
        # randomize friction
        if self._cfg.domain_rand.randomize_friction:
            self._randomize_friction(np.arange(self._num_envs))
        # randomize base mass
        if self._cfg.domain_rand.randomize_base_mass:
            self._randomize_base_mass(np.arange(self._num_envs))
        # randomize COM displacement
        if self._cfg.domain_rand.randomize_com_displacement:
            self._randomize_com_displacement(np.arange(self._num_envs))
        # randomize joint armature
        if self._cfg.domain_rand.randomize_joint_armature:
            self._randomize_joint_armature(np.arange(self._num_envs))
        # randomize joint friction
        if self._cfg.domain_rand.randomize_joint_friction:
            self._randomize_joint_friction(np.arange(self._num_envs))
        # randomize joint damping
        if self._cfg.domain_rand.randomize_joint_damping:
            self._randomize_joint_damping(np.arange(self._num_envs))
        # randomize joint stiffness
        if self._cfg.domain_rand.randomize_joint_stiffness:
            self._randomize_joint_stiffness(np.arange(self._num_envs))
        # randomize pd gain
        if self._cfg.domain_rand.randomize_pd_gain:
            self._randomize_pd_gain(np.arange(self._num_envs))
        # randomize motor strength factor
        if self._cfg.domain_rand.randomize_motor_strength:
            self._randomize_motor_strength(np.arange(self._num_envs))

        # Randomize weighted contribution from each PACT output
        if self._cfg.control.randomize_pact_weights:
            self._randomize_pact_torque_weights(np.arange(self._num_envs))
            
    def _init_buffers(self):
        self.common_step_counter = 0

        # time outs for wrench components
        self.wrench_timeouts = torch.round(
            torch_rand_float(self.wrench_timeout_min,
                             self.wrench_timeout_max,
                             (self._cfg.env.num_envs,1),
                             self._device),
            decimals=self.n_digits).float()

        self.push_timeouts = torch.round(
            torch_rand_float(self.push_interval_min,
                             self.push_interval_max,
                             (self._cfg.env.num_envs,1),
                             self._device),
            decimals=self.n_digits).float()
                
        self.vert_timeouts = torch.round(
            torch_rand_float(self.vert_interval_min,
                             self.vert_interval_max,
                             (self._cfg.env.num_envs,1),
                             self._device),
            decimals=self.n_digits).float()
                
        self.env_identities = torch.arange(
            self._num_envs,
            device=self._device,
            dtype=torch.float,
        )
        
        # Base init stuff
        self._base_init_pos = torch.tensor(
            self._cfg.init_state.pos, device=self._device
        )
        self._base_init_quat = torch.tensor(
            self._cfg.init_state.rot, device=self._device
        )
        
        # Base velocity
        self._base_lin_vel = torch.zeros(
            (self._num_envs, 3), device=self._device, dtype=torch.float)
        self._base_ang_vel = torch.zeros(
            (self._num_envs, 3), device=self._device, dtype=torch.float)
        self._last_base_lin_vel = torch.zeros_like(self._base_lin_vel)
        self._last_base_ang_vel = torch.zeros_like(self._base_ang_vel)
        
        self._projected_gravity = torch.zeros(
            (self._num_envs, 3), device=self._device, dtype=torch.float)
        self._global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self._device, dtype=torch.float).repeat(
            self._num_envs, 1
        )
        self._dof_pos = torch.zeros(self._num_envs, self._num_actions, device=self._device, dtype=torch.float)
        self._dof_vel = torch.zeros(self._num_envs, self._num_actions, device=self._device, dtype=torch.float)
        self._last_dof_vel = torch.zeros_like(self._dof_vel)
        
        self._base_pos = torch.zeros(
            (self._num_envs, 3), device=self._device, dtype=torch.float)
        self._base_pos_out_of_bounds_buf = torch.zeros(
            self._num_envs, device=self._device, dtype=torch.bool)
        self._base_quat = torch.zeros(
            (self._num_envs, 4), device=self._device, dtype=torch.float)
        self._base_quat_gs = torch.zeros(
            (self._num_envs, 4), device=self._device, dtype=torch.float) # quaternion in genesis definition, wxyz
        self._base_euler = torch.zeros(
            (self._num_envs, 3), device=self._device, dtype=torch.float)
        
        self._link_contact_forces = torch.zeros(
            (self._num_envs, self._robot.n_links, 3), device=self._device, dtype=torch.float
        )
        
        self._feet_pos = torch.zeros(
            (self._num_envs, len(self._feet_indices), 3), device=self._device, dtype=torch.float
        )
        self._feet_vel = torch.zeros(
            (self._num_envs, len(self._feet_indices), 3), device=self._device, dtype=torch.float
        )
        self._last_feet_vel = torch.zeros_like(self._feet_vel)

        self._dof_tau = torch.zeros_like(self._dof_pos)


        # Pinocchio PINN stuff
        self._grfs_buf = torch.zeros((self._num_envs, self._grf_dim), device=self._device, dtype=torch.float)
        
        self._contact_forces_buff = torch.zeros((self._num_envs, self._wb_dim), device=self._device, dtype=torch.float)
        
        self._wb_dynamics_buff = torch.zeros((self._num_envs, self._wb_dim), device=self._device, dtype=torch.float)
        
        # Holds the generalized mass matrix computed by pinocchio, reshaped to match the model order (FR, FL, RR, RL)
        self._wb_mass_mat_buff = torch.zeros((self._num_envs, self._wb_dim, self._wb_dim), device=self._device, dtype=torch.float)
        
        # Hold the bias vector (gravity, corilis, centerfugal) calculated by pinocchio, reshaped to match the model order
        self._wb_bias_vec_buff = torch.zeros((self._num_envs, self._wb_dim), device=self._device, dtype=torch.float)

        self._torso_6dof_acceleration = torch.zeros(self._num_envs, 6, device=self._device, dtype=torch.float)

        self._base_world_lin_vel = torch.zeros_like(self._base_lin_vel)
        self._base_world_ang_vel = torch.zeros_like(self._base_ang_vel)

        self._last_base_world_lin_vel = torch.zeros_like(self._base_lin_vel)
        self._last_base_world_ang_vel = torch.zeros_like(self._base_ang_vel)

        # depth images
        if self._cfg.sensor.add_depth:
            self.depth_images = torch.zeros(
                (self._num_envs, 
                 self._cfg.sensor.depth_camera_config.num_history,
                 self._cfg.sensor.depth_camera_config.resolution[1], 
                 self._cfg.sensor.depth_camera_config.resolution[0]), 
                device=self._device, 
                dtype=torch.float
            )
        
        # Terrain information around feet
        if self._cfg.terrain.obtain_terrain_info_around_feet:
            self._normal_vector_around_feet = torch.zeros(
                self._num_envs, len(self._feet_indices) * 3, dtype=torch.float, device=self._device, requires_grad=False)
            self._height_around_feet = torch.zeros(
                self._num_envs, len(self._feet_indices), 9, dtype=torch.float, device=self._device, requires_grad=False)
            self._max_height_ahead_feet = torch.zeros(
                self._num_envs, len(self._feet_indices), dtype=torch.float, device=self._device, requires_grad=False)
        
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states = torch.zeros(
                self._num_envs, len(self._contact_state_link_indices), dtype=torch.float, device=self._device, requires_grad=False)
        
        self._default_dof_pos = torch.tensor(
            [self._cfg.init_state.default_joint_angles[name]
                for name in self._cfg.asset.dof_names],
            device=self._device,
            dtype=torch.float,
        )
        self._default_dof_pos = self._default_dof_pos.unsqueeze(0)
        
        # PD control
        stiffness = self._cfg.control.stiffness
        damping = self._cfg.control.damping

        self._p_gains, self._d_gains = [], []
        for dof_name in self._cfg.asset.dof_names:
            for key in stiffness.keys():
                if key in dof_name:
                    self._p_gains.append(stiffness[key])
                    self._d_gains.append(damping[key])
        self._p_gains = torch.tensor(self._p_gains, device=self._device)
        self._d_gains = torch.tensor(self._d_gains, device=self._device)
        
        self._cahed_pgain = self._p_gains.clone()
        self._cahed_dgain = self._d_gains.clone()

        if self._batch_dofs_links_info:   
            self._p_gains = self._p_gains[None, :].repeat(self._num_envs, 1)
            self._d_gains = self._d_gains[None, :].repeat(self._num_envs, 1)
        self._robot.set_dofs_kp(self._p_gains, self._dof_indices)
        self._robot.set_dofs_kv(self._d_gains, self._dof_indices)

        self._init_height_points()
        self._measured_heights = torch.zeros(self._num_envs, self._num_height_points, device=self._device, requires_grad=False)

    def _init_height_points(self):
        y = torch.tensor(self._cfg.terrain.measured_points_y,
                         device=self._device, requires_grad=False)
        x = torch.tensor(self._cfg.terrain.measured_points_x,
                         device=self._device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

        self._num_height_points = grid_x.numel()
        self._height_points = torch.zeros(self._num_envs, self._num_height_points,
                             3, device=self._device, requires_grad=False)
        self._height_points[:, :, 0] = grid_x.flatten()
        self._height_points[:, :, 1] = grid_y.flatten()
    
    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self._cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self._custom_origins = True
            self._env_origins = torch.zeros(
                self._num_envs, 3, device=self._device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self._cfg.terrain.max_init_terrain_level
            if not self._cfg.terrain.curriculum:
                max_init_level = self._cfg.terrain.num_rows - 1
            self._terrain_levels = torch.randint(
                0, max_init_level+1, (self._num_envs,), device=self._device)
            self._terrain_types = torch.div(torch.arange(self._num_envs, device=self._device), (
                self._num_envs/self._cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self._max_terrain_level = self._cfg.terrain.num_rows
            self._terrain_origins = torch.from_numpy(
                self._terrain.env_origins).to(self._device).to(torch.float)
            self._env_origins[:] = self._terrain_origins[self._terrain_levels,
                                                       self._terrain_types]
        else:
            self._custom_origins = False
            self._env_origins = torch.zeros(
                self._num_envs, 3, device=self._device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self._num_envs))
            num_rows = np.ceil(self._num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(
                num_rows), torch.arange(num_cols), indexing='ij')
            # plane has limited size, we need to specify spacing base on num_envs, to make sure all robots are within the plane
            # restrict envs to a square of [plane_length/2, plane_length/2]
            spacing = self._cfg.env.env_spacing
            if num_rows * self._cfg.env.env_spacing > self._cfg.terrain.plane_length / 2 or \
                    num_cols * self._cfg.env.env_spacing > self._cfg.terrain.plane_length / 2:
                spacing = min((self._cfg.terrain.plane_length / 2) / (num_rows-1),
                              (self._cfg.terrain.plane_length / 2) / (num_cols-1))
            self._env_origins[:, 0] = spacing * xx.flatten()[:self._num_envs]
            self._env_origins[:, 1] = spacing * yy.flatten()[:self._num_envs]
            self._env_origins[:, 2] = 0.
            self._env_origins[:, 0] -= self._cfg.terrain.plane_length / 4
            self._env_origins[:, 1] -= self._cfg.terrain.plane_length / 4

    def _update_surrounding_heights(self):
        if self._cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self._num_envs, self._num_height_points, device=self._device, requires_grad=False)
        elif self._cfg.terrain.mesh_type == 'none':
            raise NameError(
                "Can't measure height with terrain mesh type 'none'")

        points = quat_apply_yaw(self._base_quat.repeat(
                1, self._num_height_points), self._height_points) + (self._base_pos[:, :3]).unsqueeze(1)

        # When acquiring heights, the points need to add border_size
        # because in the height_samples, the origin of the terrain is at (border_size, border_size)
        points += self._cfg.terrain.border_size
        points = (points/self._cfg.terrain.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self._height_samples.shape[0]-2)
        py = torch.clip(py, 0, self._height_samples.shape[1]-2)

        heights1 = self._height_samples[px, py]
        heights2 = self._height_samples[px+1, py]
        heights3 = self._height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        self._measured_heights = heights.view(self._num_envs, -1) * self._cfg.terrain.vertical_scale

    def _calc_terrain_info_around_feet(self):
        """ Finds neighboring points around each foot for terrain height measurement."""
        # Foot positions
        foot_points = self._feet_pos + self._cfg.terrain.border_size
        foot_points = (foot_points/self._cfg.terrain.horizontal_scale).long()
        # px and py for 4 feet, num_envs*len(feet_indices)
        px = foot_points[:, :, 0].view(-1)
        py = foot_points[:, :, 1].view(-1)
        # clip to the range of height samples
        px = torch.clip(px, 0, self._height_samples.shape[0]-2)
        py = torch.clip(py, 0, self._height_samples.shape[1]-2)
        # get heights around the feet, 9 points for each foot
        
        # points directy in front/behind/left/right of foot 
        heights1 = self._height_samples[px-1, py]  # [x-0.1, y]
        heights2 = self._height_samples[px+1, py]  # [x+0.1, y]
        heights3 = self._height_samples[px, py-1]  # [x, y-0.1]
        heights4 = self._height_samples[px, py+1]  # [x, y+0.1]
        
        # Under foot
        heights5 = self._height_samples[px, py]    # [x, y]
        
        # diagonal offsets
        heights6 = self._height_samples[px-1, py-1]  # [x-0.1, y-0.1]
        heights7 = self._height_samples[px+1, py+1]  # [x+0.1, y+0.1]
        heights8 = self._height_samples[px-1, py+1]  # [x-0.1, y+0.1]
        heights9 = self._height_samples[px+1, py-1]  # [x+0.1, y-0.1]
        
        # Calculate normal vectors around feet
        dx = ((heights2 - heights1) * self._cfg.terrain.vertical_scale / (self._cfg.terrain.horizontal_scale * 2)).view(self._num_envs, -1)
        dy = ((heights4 - heights3) * self._cfg.terrain.vertical_scale / (self._cfg.terrain.horizontal_scale * 2)).view(self._num_envs, -1)
        for i in range(len(self._feet_indices)):
            normal_vector = torch.cat((
                -dx[:, i].unsqueeze(1),
                -dy[:, i].unsqueeze(1), 
                torch.ones_like(dx[:, i].unsqueeze(1))), 
                dim=-1).to(self._device)
            
            normal_vector /= torch.norm(normal_vector, dim=-1, keepdim=True)
            
            self._normal_vector_around_feet[:, i*3:i*3+3] = normal_vector[:]
        
        # Calculate height around feet
        for i in range(9):
            self._height_around_feet[:, :, i] = eval(f'heights{i+1}').view(self._num_envs, -1)[:] * self._cfg.terrain.vertical_scale

        self._update_max_height_ahead_feet(px, py)

    def _update_max_height_ahead_feet(self, px, py):
        """Update the forward-looking terrain-height target for each foot."""
        direction_base = torch.cat((self._base_lin_vel[:, :2], torch.zeros(self._num_envs, 1, device=self._device)), dim=-1)
        direction_world = quat_apply_yaw(self._base_quat, direction_base)[:, :2]
        direction_norm = torch.linalg.norm(direction_world, dim=-1, keepdim=True)
        heading_world = quat_apply_yaw(
            self._base_quat,
            torch.tensor([1.0, 0.0, 0.0], device=self._device, dtype=self._base_quat.dtype).repeat(self._num_envs, 1),
        )[:, :2]
        direction_world = torch.where(
            (direction_norm.squeeze(-1) > 1e-4).unsqueeze(-1),
            direction_world / direction_norm.clamp_min(1e-6),
            heading_world,
        )
        forward = direction_world.repeat_interleave(len(self._feet_indices), dim=0)
        lateral = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        max_height = None
        for fwd in self._cfg.rewards.edge_clearance_forward_cells:
            for lat in self._cfg.rewards.edge_clearance_lateral_cells:
                offset = torch.round(forward * fwd + lateral * lat).long()
                sx = (px + offset[:, 0]).clamp(0, self._height_samples.shape[0] - 1)
                sy = (py + offset[:, 1]).clamp(0, self._height_samples.shape[1] - 1)
                sample = self._height_samples[sx, sy]
                max_height = sample if max_height is None else torch.maximum(max_height, sample)
        self._max_height_ahead_feet[:] = max_height.view(self._num_envs, -1) * self._cfg.terrain.vertical_scale

    def calc_feet_near_edge(self):
        """Return a mask of feet within the configured distance of a terrain edge."""
        if self._cfg.terrain.mesh_type == "plane":
            return torch.zeros((self._num_envs, len(self._feet_indices)), device=self._device, dtype=torch.bool)
        feet_xy = self._feet_pos[:, :, :2]
        points = ((feet_xy + self._cfg.terrain.border_size) / self._cfg.terrain.horizontal_scale).long()
        px = points[:, :, 0].clamp(0, self._edge_mask.shape[0] - 1)
        py = points[:, :, 1].clamp(0, self._edge_mask.shape[1] - 1)
        near_edge = torch.zeros_like(px, dtype=torch.bool)
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                ex = (px + dx).clamp(0, self._edge_mask.shape[0] - 1)
                ey = (py + dy).clamp(0, self._edge_mask.shape[1] - 1)
                edge_xy = torch.stack((
                    ex.float() * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size,
                    ey.float() * self._cfg.terrain.horizontal_scale - self._cfg.terrain.border_size,
                ), dim=-1)
                near_edge |= self._edge_mask[ex, ey] & (torch.norm(feet_xy - edge_xy, dim=-1) < self._cfg.rewards.feet_edge_threshold)
        return near_edge

    def _check_base_pos_out_of_bound(self):
        """ Check if the base position is out of the terrain bounds
        """
        x_out_of_bound = (self._base_pos[:, 0] >= self._terrain_x_range[1]) | (
            self._base_pos[:, 0] <= self._terrain_x_range[0])
        y_out_of_bound = (self._base_pos[:, 1] >= self._terrain_y_range[1]) | (
            self._base_pos[:, 1] <= self._terrain_y_range[0])
        self._base_pos_out_of_bounds_buf[:] = x_out_of_bound | y_out_of_bound
        env_ids = self._base_pos_out_of_bounds_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        elif getattr(self._cfg.terrain, "reset_out_of_bounds", False):
            return
        else:
            # reset base position to initial position
            self._base_pos[env_ids] = self.base_init_pos
            self._base_pos[env_ids] += self._env_origins[env_ids]
            self._robot.set_pos(
                self._base_pos[env_ids], zero_velocity=False, envs_idx=env_ids)

    def _compute_torques(self, actions):
        conversion = getattr(self, "_hard_pact_torque_conversion", None)
        if conversion is not None:
            return conversion(actions)
        # Pull out the position control actions
        pos_actions = actions[:,0:12]
        # pull out the torque control actions
        tau_actions = actions[:,12:24]
        
        # Process feedback torque first
        pos_actions_scaled = pos_actions * self._cfg.control.action_scale
        
        # get two dimensional gains
        if self._p_gains.ndim == 1:
            self._p_gains = self._p_gains.unsqueeze(0).repeat(self._num_envs, 1)
            self._d_gains = self._d_gains.unsqueeze(0).repeat(self._num_envs, 1)
        
        self.feedback_torques = (
            self._kp_scale * self._p_gains * (pos_actions_scaled +self._default_dof_pos - self._dof_pos)
            - self._kd_scale * self._d_gains * self._dof_vel
        )

        # now compute feedforward torques
        if self.first_loop:
            self.first_loop = False
            self.first_loop_feedback = self.feedback_torques.clone()


        # Compute tradeoff curriculum weighted coupled torque output
        self.feedforward_torques = tau_actions * self._cfg.control.torque_scale
        
        self._unweighted_torques = self._motor_strength * (self.feedforward_torques + self.feedback_torques)

        torques = (self.feedforward_tau_weight) * self.feedforward_torques + (self.feedback_tau_weight)*self.feedback_torques

        torques *= self._motor_strength

        # Have the limit be exceeded a little bit to get reward feedback based on exceeding the limits
        # return torch.clip(torques, -1.1*self._torque_limits, 1.1*self._torque_limits)
        return torques
    

    def _init_domain_params(self):
        """ Initializes domain randomization parameters, which are used to randomize the environment."""
        self._friction_values = torch.zeros(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._added_base_mass = torch.ones(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._rand_push_vels = torch.zeros(
            self._num_envs, 3, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._rand_wrench_vels = torch.zeros(
            self._num_envs, 3, dtype=torch.float, device=self._device, requires_grad=False)

        self._base_com_bias = torch.zeros(
            self._num_envs, 3, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._joint_armature = torch.zeros(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._joint_friction = torch.zeros(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._joint_damping = torch.zeros(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._joint_stiffness = torch.zeros(
            self._num_envs, 1, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._kp_scale = torch.ones(
            self._num_envs, self._num_dof, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._kd_scale = torch.ones(
            self._num_envs, self._num_dof, dtype=torch.float, device=self._device, requires_grad=False)
        
        self._motor_strength = torch.ones(
            self._num_envs, self._num_dof, dtype=torch.float, device=self._device, requires_grad=False)

    def _randomize_friction(self, env_ids=None):
        ''' Randomize friction of all links'''
        min_friction, max_friction = self._cfg.domain_rand.friction_range

        ratios = gs.rand((len(env_ids), 1), dtype=float).repeat(1, self._robot.n_links) \
            * (max_friction - min_friction) + min_friction
        self._friction_values[env_ids] = ratios[:,
                                                0].unsqueeze(1).detach().clone()

        self._robot.set_friction_ratio(
            ratios, torch.arange(0, self._robot.n_links), env_ids)

    def _randomize_base_mass(self, env_ids=None):
        ''' Randomize base mass'''
        min_mass, max_mass = self.mass_min, self.mass_max_value
        # min_mass, max_mass = 10.0, 12.0
        added_mass = gs.rand((len(env_ids), 1), dtype=float) * (max_mass - min_mass) + min_mass
        self._added_base_mass[env_ids] = added_mass[:].detach().clone()
        self._robot.set_mass_shift(added_mass, self._base_link_index, env_ids)

    def _randomize_com_displacement(self, env_ids):
        ''' Randomize center of mass displacement of the robot'''
        min_displacement_x, max_displacement_x = -self.com_delta_x_value, self.com_delta_x_value
        min_displacement_y, max_displacement_y = -self.com_delta_y_value, self.com_delta_y_value
        min_displacement_z, max_displacement_z = self.com_delta_z_val_bounds[0], self.com_delta_z_val_bounds[1]
        
        com_displacement = torch.zeros((len(env_ids), 1, 3), dtype=torch.float, device=self._device)

        com_displacement[:, 0, 0] = gs.rand((len(env_ids), 1), dtype=float).squeeze(1) \
            * (max_displacement_x - min_displacement_x) + min_displacement_x
        
        com_displacement[:, 0, 1] = gs.rand((len(env_ids), 1), dtype=float).squeeze(1) \
            * (max_displacement_y - min_displacement_y) + min_displacement_y
        
        com_displacement[:, 0, 2] = gs.rand((len(env_ids), 1), dtype=float).squeeze(1) \
            * (max_displacement_z - min_displacement_z) + min_displacement_z
        
        self._base_com_bias[env_ids] = com_displacement[:,
                                                        0, :].detach().clone()

        self._robot.set_COM_shift(
            com_displacement, self._base_link_index, env_ids)

    def _randomize_joint_armature(self, env_ids):
        min_armature, max_armature = self._cfg.domain_rand.joint_armature_range
        armature = torch.rand((len(env_ids),), dtype=torch.float, device=self._device) \
            * (max_armature - min_armature) + min_armature
        self._joint_armature[env_ids, 0] = armature.detach().clone()
        # [len(env_ids)] -> [len(env_ids), num_actions], all joints within an env have the same armature
        armature = armature.unsqueeze(1).repeat(1, self._num_actions)
        self._robot.set_dofs_armature(
            armature, self._dof_indices, envs_idx=env_ids) 
        # This armature will be Refreshed when envs are reset

    def _randomize_joint_friction(self, env_ids):
        min_friction, max_friction = self.joint_friction_bound_current
        friction = torch.rand((len(env_ids),), dtype=torch.float, device=self._device) \
            * (max_friction - min_friction) + min_friction
        self._joint_friction[env_ids, 0] = friction.detach().clone()
        friction = friction.unsqueeze(1).repeat(1, self._num_actions)
        self._robot.set_dofs_frictionloss(
            friction, self._dof_indices, envs_idx=env_ids)
        
    def _randomize_joint_stiffness(self, env_ids):
        min_stiffness, max_stiffness = self.joint_stiffness_bound_current
        stiffness = torch.rand((len(env_ids),), dtype=torch.float, device=self._device) \
            * (max_stiffness - min_stiffness) + min_stiffness
        self._joint_stiffness[env_ids, 0] = stiffness.detach().clone()
        stiffness = stiffness.unsqueeze(1).repeat(1, self._num_actions)
        self._robot.set_dofs_stiffness(
            stiffness, self._dof_indices, envs_idx=env_ids)      

    def _randomize_joint_damping(self, env_ids):
        """ Randomize joint damping of the robot
        """
        min_damping, max_damping = self.joint_damping_bound_current
        damping = torch.rand((len(env_ids),), dtype=torch.float, device=self._device) \
            * (max_damping - min_damping) + min_damping
        self._joint_damping[env_ids, 0] = damping.detach().clone()
        damping = damping.unsqueeze(1).repeat(1, self._num_actions)
        self._robot.set_dofs_damping(
            damping, self._dof_indices, envs_idx=env_ids)

    def _randomize_motor_strength(self, env_ids):
        min_strength, max_strength = self._cfg.domain_rand.motor_strength_range

        self._motor_strength[env_ids] = torch_rand_float(
                min_strength, max_strength, (len(env_ids), self._num_actions), device=self._device)

    def _randomize_pd_gain(self, env_ids):
        self._kp_scale[env_ids] = torch_rand_float(
                self._cfg.domain_rand.kp_range[0], self._cfg.domain_rand.kp_range[1], (len(env_ids), self._num_actions), device=self._device)
        self._kd_scale[env_ids] = torch_rand_float(
                self._cfg.domain_rand.kd_range[0], self._cfg.domain_rand.kd_range[1], (len(env_ids), self._num_actions), device=self._device)
        
    def _randomize_pact_torque_weights(self, env_ids):
        """
        Randomize feedforward / feedback torque weights for PACT torque outputs.

        Goal:
            tau_mixed = w_ff * tau_ff + w_fb * tau_fb

        A subset of envs are sampled as "balanced":
            w_ff = 1.0
            w_fb = 1.0
        """

        if len(env_ids) == 0:
            return

        device = self._device
        n = len(env_ids)

        # User-defined config values
        weight_bias_min = self._cfg.control.pact_weight_bias_min  # e.g. 0.15
        weight_bias_max = self._cfg.control.pact_weight_bias_max  # e.g. 0.35
        balanced_prob = self._cfg.control.pact_balanced_prob      # e.g. 0.25

        # Decide which envs use the balanced/full-strength case
        balanced_mask = torch.rand(n, device=device) < balanced_prob

        # Randomly choose which source gets biased upward
        bias_ff_mask = torch.rand(n, device=device) <= 0.5

        # Random bias amount
        bias = torch.empty(n, device=device).uniform_(weight_bias_min, weight_bias_max)

        # Start balanced
        # w_ff = torch.ones(n, device=device)
        # w_fb = torch.ones(n, device=device)

        w_ff = self.feedforward_tau_weight_clean[env_ids].squeeze(-1)
        w_fb = self.feedback_tau_weight_clean[env_ids].squeeze(-1)

        # Bias toward feedforward:
        #   ff gets stronger, fb gets weaker
        w_ff = torch.where(~balanced_mask & bias_ff_mask, w_ff + bias, w_ff)
        w_fb = torch.where(~balanced_mask & bias_ff_mask, w_fb - bias, w_fb)

        # Bias toward feedback:
        #   fb gets stronger, ff gets weaker
        w_ff = torch.where(~balanced_mask & ~bias_ff_mask, w_ff - bias, w_ff)
        w_fb = torch.where(~balanced_mask & ~bias_ff_mask, w_fb + bias, w_fb)

        # Store as [num_envs, 1] so they broadcast over joints/actions
        self.feedforward_tau_weight[env_ids] = w_ff.unsqueeze(-1)
        self.feedback_tau_weight[env_ids] = w_fb.unsqueeze(-1)
    
    def _update_depth_images(self):
        """ Renders the depth camera and retrieves the depth images
        """
        self.depth_images[:] = self.depth_camera.read_image()[:]
        near_clip = self._cfg.sensor.depth_camera_config.near_clip
        far_clip = self._cfg.sensor.depth_camera_config.far_clip
        # clip the depth images to be within near and far clip
        self.depth_images = torch.clip(self.depth_images, near_clip, far_clip)
        # normalize the depth images to be within 0-1
        self.depth_images = (self.depth_images - near_clip) / (far_clip - near_clip) - 0.5
    
    def _draw_debug_depth_images(self):
        if self._num_envs == 1:
            depth = self.depth_images
        else:
            depth = self.depth_images[0]
        if self._cfg.sensor.depth_camera_config.calculate_depth:
            pixel_values = ((depth + 0.5) * 255.0).cpu().numpy().astype(np.uint8)
            image = im.fromarray(pixel_values, mode='L')
            image.save("debug_depth_images/depth_frame%d.jpg" % self.frame_count)
            # cv.imshow("Depth Camera", (255 * normalized_depth.cpu().numpy()).astype(np.uint8))
            # cv.waitKey(1)
            self.frame_count += 1
            
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        self._gs_terrain = self._scene.add_entity(
            gs.morphs.Terrain(
                pos=(-self._cfg.terrain.border_size, - \
                     self._cfg.terrain.border_size, 0.0),
                horizontal_scale=self._cfg.terrain.horizontal_scale,
                vertical_scale=self._cfg.terrain.vertical_scale,
                height_field=self._terrain.height_field_raw,
            ),
        )
        self._height_samples = torch.tensor(self._terrain.heightsamples).view(
            self._terrain.tot_rows, self._terrain.tot_cols).to(self._device)
        self._edge_mask = torch.as_tensor(self._terrain.edge_mask, device=self._device, dtype=torch.bool)
    
    def _create_trimesh(self):
        """ Adds a trimesh terrain to the simulation, sets parameters based on the cfg.
        """
        # export terrain mesh to {LEGGED_GYM_ROOT_DIR}/resources/terrains/trimesh_terrain.stl
        trimesh_terrain_path = os.path.join(LEGGED_GYM_ROOT_DIR, "resources", "terrains", "trimesh_terrain.stl")
        self._terrain.terrain_mesh.export(trimesh_terrain_path)
        print(f"Exported terrain mesh to {trimesh_terrain_path}")
        
        # add terrain to the scene
        self._gs_terrain = self._scene.add_entity(
            gs.morphs.Mesh(
                file=trimesh_terrain_path,
                pos=(-self._cfg.terrain.border_size,
                     -self._cfg.terrain.border_size, 
                     0.0),
                fixed=True,
                convexify=False,
            ),
        )
        # save height samples for height sampling
        self._height_samples = torch.tensor(self._terrain.heightsamples).view(
            self._terrain.tot_rows, self._terrain.tot_cols).to(self._device)
        self._edge_mask = torch.as_tensor(self._terrain.edge_mask, device=self._device, dtype=torch.bool)

    def _setup_depth_camera(self):
        ''' Set camera position and direction
        '''
        depth_pattern = gs.sensors.DepthCameraPattern(
            res=self._cfg.sensor.depth_camera_config.resolution,
            fov_horizontal=self._cfg.sensor.depth_camera_config.fov_horizontal,
        )
        sensor_kwargs = dict(
            entity_idx=self._robot.idx,
            pos_offset=self._cfg.sensor.depth_camera_config.pos,
            euler_offset=self._cfg.sensor.depth_camera_config.euler,
            return_world_frame=False,
            draw_debug=self._debug,
            min_range=self._cfg.sensor.depth_camera_config.near_plane,
            max_range=self._cfg.sensor.depth_camera_config.far_plane,
        )
        self.depth_camera = self._scene.add_sensor(gs.sensors.DepthCamera(pattern=depth_pattern, **sensor_kwargs))


    #----- Properties -----#
    @property
    def feet_contact_indices(self):
        """Returns the indices of the feet links in the contact sensors.

        Returns:
            list[int]: Indices of the feet links in the contact sensors.
        """
        return self._feet_indices
