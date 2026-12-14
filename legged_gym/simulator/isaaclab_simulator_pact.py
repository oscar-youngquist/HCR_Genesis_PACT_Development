"""Isaac Lab adapter for PACT and HardPACT tasks.

The base :mod:`isaaclab_simulator` intentionally remains the legacy simulator.
This subclass owns the PACT-specific coupled action, canonical state/force
contract, physics-rate contact sensing, transition buffers, and curriculum
randomization compatibility required by HardPACT and HardPACTPos.
"""

import torch

from legged_gym.utils.math_utils import quat_apply, quat_apply_yaw
from legged_gym.simulator.isaaclab_simulator import IsaacLabSimulator


class IsaacLabSimulator_PACT(IsaacLabSimulator):
    """Thin Isaac Lab backend adapter for the shared PACT task logic."""

    hard_pact_wrench_application_semantics = 'base_origin_explicit_moment_v2'

    def _configure_viewer_visuals(self):
        from legged_gym.simulator.isaaclab_viewer import configure_robot_visibility, select_rendered_envs
        self._rendered_envs_idx = select_rendered_envs(self._cfg.viewer, self._num_envs)
        configure_robot_visibility(self._stage, self._num_envs, self._cfg.asset.name,
            self._rendered_envs_idx)

    def _contact_sensor_debug_vis(self):
        # Contact markers are global sensor debug geometry, not robot children.
        # Explicitly disable them independently of robot USD visibility.
        return not self._headless and bool(getattr(self._cfg.viewer, "debug_vis", True))

    def __init__(self, cfg, sim_params: dict, device, headless):
        self.first_loop = True
        self.first_loop_feedback = None
        super().__init__(cfg, sim_params, device, headless)
        self._init_ground_contacts()
        if headless:
            # Isaac Lab's interactive STOP handler renders until playback
            # resumes. Nobody can press Play in headless training/evaluation,
            # so stopping/closing the simulator would hang indefinitely.
            # Remove only that subscription, not the live SimulationContext.
            # Unlike its temporary disable flag (reset() restores that flag),
            # unsubscribing also remains effective after subsequent resets.
            handle = getattr(self._sim, "_app_control_on_stop_handle", None)
            if handle is not None:
                handle.unsubscribe()
                self._sim._app_control_on_stop_handle = None

    # ------------------------------------------------------------------
    # Canonical HardPACT backend boundary
    # ------------------------------------------------------------------
    @property
    def torque_limits(self):
        """Physical actuator limits in canonical joint order, in Nm.

        Explicit Isaac Lab actuators set PhysX's effort limit to 1e9 to
        avoid double clipping. That is not the motor limit used by rewards,
        action clipping, or the QP. Resolve the actuator groups in articulation
        order first, then apply our named-joint permutation exactly once.
        These nominal limits are fixed; cache them outside the substep hot path.
        """
        if not hasattr(self, "_pact_torque_limits"):
            sim_limits = self._robot.data.joint_effort_limits[0]
            motor_limits = torch.full_like(sim_limits, float("nan"))
            for actuator in self._robot.actuators.values():
                motor_limits[actuator.joint_indices] = actuator.effort_limit[0]
            limits = torch.minimum(motor_limits, sim_limits)[self._dof_indices]
            if not torch.all(torch.isfinite(limits) & (limits > 0)):
                raise ValueError(
                    "PACT requires finite positive actuator effort limits "
                    "for every controlled joint"
                )
            self._pact_torque_limits = limits.detach().clone()
        return self._pact_torque_limits

    def hard_pact_base_quat_xyzw(self):
        """Live physics-substep orientation; observation caches are policy-rate.

        Shared by training QP/replay capture and deployment. Isaac Lab uses
        WXYZ; the HardPACT/BARD boundary uses XYZW. Do not refresh or mutate
        the policy observation cache here.
        """
        return self._robot.data.root_link_quat_w[:, (1, 2, 3, 0)]

    def hard_pact_configuration(self):
        return torch.cat((
            self._robot.data.root_link_pos_w,
            self.hard_pact_base_quat_xyzw(), self.dof_pos,
        ), dim=-1)

    def hard_pact_velocity_world(self):
        return torch.cat((
            self._robot.data.root_link_lin_vel_w,
            self._robot.data.root_link_ang_vel_w, self.dof_vel,
        ), dim=-1)

    def hard_pact_foot_forces_world(self):
        return self.ground_total_forces_world[:, self._feet_contact_indices, :]

    def hard_pact_foot_normal_forces_world(self):
        return self.ground_normal_forces_world[:, self._feet_contact_indices, :]

    def _contact_sensor_options(self):
        from pxr import Usd, UsdPhysics
        import omni.usd
        grf = getattr(self._cfg.sim, "grf", None)
        self._grf_mode = getattr(grf, "force_mode", "normal_only")
        if self._grf_mode not in ("total", "normal_only"):
            raise ValueError("sim.grf.force_mode must be total or normal_only")
        self._contact_capacity = int(getattr(grf, "contact_capacity_per_body", 8))
        if self._contact_capacity < 1:
            raise ValueError("contact_capacity_per_body must be positive")
        if not hasattr(grf, "force_mode"):
            # Older non-HardPACT tasks sharing this adapter keep their sensor contract.
            self._ground_filters = []
            return {}
        # Filter actual colliders, not a wildcard matching non-collision USD parents.
        ground = omni.usd.get_context().get_stage().GetPrimAtPath("/World/ground")
        self._ground_filters = [str(p.GetPath()) for p in Usd.PrimRange(ground)
                                if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not self._ground_filters:
            raise RuntimeError("No ground colliders found for GRF filtering")
        return dict(filter_prim_paths_expr=self._ground_filters,
                    max_contact_data_count_per_prim=self._contact_capacity)

    def _init_ground_contacts(self):
        # Import Warp only after Kit has selected its bundled, compatible runtime.
        from .ground_contact_forces import GroundContactForces, contact_semantics
        self._ground_contacts = (GroundContactForces(
            self._contact_sensors.contact_physx_view, self._sim_params["dt"], self._device
        ) if self._grf_mode == "total" else None)
        shape = (self._num_envs, len(self._contact_sensors.body_names), 3)
        self.ground_normal_forces_world = torch.zeros(shape, device=self._device)
        self.ground_tangential_forces_world = torch.full_like(self.ground_normal_forces_world, float("nan"))
        self.ground_total_forces_world = torch.zeros_like(self.ground_normal_forces_world)
        self.ground_moments_origin_world = torch.full_like(self.ground_normal_forces_world, float("nan"))
        if self._ground_contacts is not None:
            # Same sensor order: expose views, avoiding four device copies per substep.
            self.ground_normal_forces_world = self._ground_contacts.normal.view(shape)
            self.ground_tangential_forces_world = self._ground_contacts.tangential.view(shape)
            self.ground_total_forces_world = self._ground_contacts.total.view(shape)
            self.ground_moments_origin_world = self._ground_contacts.moment.view(shape)
        self.grf_semantics = contact_semantics(self._grf_mode, self._sim_params["dt"],
                                               self._contact_capacity, self._ground_filters)
        self.grf_semantics["body_order"] = list(self._contact_sensors.body_names)
        self.grf_semantics["foot_order"] = list(self._feet_names)
        if not self._ground_filters:
            self.grf_semantics["source"] = "Legacy unfiltered Isaac Lab normal-only net_forces_w"

    def _update_ground_contacts(self):
        if self._ground_contacts is None:
            normal = (self._contact_sensors.data.force_matrix_w.sum(dim=2)
                      if self._ground_filters else self._contact_sensors.data.net_forces_w)
            self.ground_normal_forces_world.copy_(normal)
            self.ground_total_forces_world.copy_(self.ground_normal_forces_world)
            return
        self._ground_contacts.update()

    def ground_contact_moment_world(self, reference_world, feet_only=False):
        """Completed-substep Nm about reference; real contact/anchor points, not foot centers."""
        force, moment = self.ground_total_forces_world, self.ground_moments_origin_world
        if feet_only:
            force, moment = force[:, self._feet_contact_indices], moment[:, self._feet_contact_indices]
        return (moment - torch.cross(reference_world[:, None].expand_as(force), force, dim=-1)).sum(1)

    def hard_pact_executed_torque(self):
        """The effort command sent to Isaac Lab, in canonical order and Nm.

        The pre-substep callback records this command before the API write,
        including when QP execution is disabled. Keep the unclipped request
        in ``_torques``/``_unweighted_torques`` for the existing reward path;
        physics labels must instead use the same actuator clipping as step().
        """
        return torch.clip(self._torques, -self.torque_limits, self.torque_limits)

    def hard_pact_wrench_application_offset_body(self):
        """Actual torso CoM relative to its link origin, including nominal CoM.

        These GPU buffers are the values written by CoM randomization; avoid
        a CPU PhysX property readback at every physics substep.
        """
        return self._default_com_pos + self._base_com_bias

    def hard_pact_apply_base_wrench_world(self, wrench):
        """Replace world force/free moment using the configured application point.

        PhysX ArticulationView with position_data=None applies at link transforms,
        NOT at CoM. Compose M + r x F once using the same live geometry as labels.
        Do not pass positions: Isaac Lab 0.54.2's composer position path overwrites
        explicit torque with r x F. No installed-package modification is required.
        """
        equivalent = self.hard_pact_wrench_at_base_origin_world(wrench)
        force = equivalent[:, :3].unsqueeze(1)
        torque = equivalent[:, 3:].unsqueeze(1)
        composer = getattr(self._robot, "permanent_wrench_composer", None)
        if composer is not None:
            # Isaac Lab's composer is the replacement for the deprecated
            # Articulation wrapper. ``set`` (rather than ``add``) guarantees
            # that one HardPACT substep cannot accumulate the previous value.
            # Its cached link transform otherwise rotates subsequent world loads incorrectly.
            composer.reset()
            composer.set_forces_and_torques(
                forces=force, torques=torque,
                body_ids=[self._base_link_index], is_global=True,
            )
        else:
            # Legacy buffer API: require world-frame support and its documented
            # no-position link-origin convention; never silently assume CoM.
            self._robot.set_external_force_and_torque(
                force, torque, body_ids=[self._base_link_index],
                is_global=True,
            )

    def hard_pact_wrench_at_base_origin_world(self, wrench):
        """Shared application/label wrench: world axes, moment about base origin.

        Only applied loading is transformed, not randomized inertial mismatch.
        Disabled CoM application means force at link origin and unchanged moment.
        """
        from legged_gym.dynamics import wrench_at_point
        domain_rand = getattr(getattr(self, '_cfg', None), 'domain_rand', None)
        if not getattr(domain_rand, 'persistent_wrench_at_com', False):
            return wrench
        rotation = self._robot.data.body_link_quat_w[:, self._base_link_index][:, (1, 2, 3, 0)]
        arm = quat_apply(rotation, self.hard_pact_wrench_application_offset_body())
        return wrench_at_point(wrench, arm, torch.zeros_like(arm))

    def push_robots(self):
        """Apply independent planar, vertical, and angular velocity impulses.

        The legacy task invokes this hook each control step. Genesis uses that
        call merely to *check* per-environment intervals; velocity is written
        exactly once for the union of events that fire on this call.
        """
        push_steps = torch.clamp(
            (self.push_timeouts / self._control_dt).to(torch.long).reshape(-1),
            min=1,
        )
        vert_steps = torch.clamp(
            (self.vert_timeouts / self._control_dt).to(torch.long).reshape(-1),
            min=1,
        )
        angular_steps = torch.clamp(
            (self.wrench_timeouts / self._control_dt).to(torch.long).reshape(-1),
            min=1,
        )
        self._push_call_counter += 1
        planar_event = torch.remainder(
            self._push_call_counter, push_steps
        ).eq(0)
        vertical_event = torch.remainder(
            self._push_call_counter, vert_steps
        ).eq(0)
        angular_event = torch.remainder(
            self._push_call_counter, angular_steps
        ).eq(0)
        event = planar_event | vertical_event | angular_event
        env_ids = event.nonzero(as_tuple=False).flatten()

        planar_maximum = float(getattr(
            self, "push_value", self._cfg.domain_rand.max_push_vel_xy
        ))
        planar = torch.empty(
            self._num_envs, 2, device=self._device
        ).uniform_(-planar_maximum, planar_maximum)
        # Older standalone PACT/PActPos configurations predate this optional
        # restriction.  Treat a missing flag as the legacy two-axis behavior
        # instead of making the shared Isaac Lab adapter configuration-fragile.
        if bool(getattr(self._cfg.env, "lateral_push_only", False)):
            planar[:, 0].zero_()
        vertical_maximum = float(getattr(
            self, "vert_value", self._cfg.domain_rand.max_vertical_push
        ))
        vertical = torch.empty(
            self._num_envs, 1, device=self._device
        ).uniform_(-vertical_maximum, 0.0)
        angular_maximum = float(getattr(
            self, "angular_push_value", self._cfg.domain_rand.max_push_torque
        ))
        angular = torch.empty(
            self._num_envs, 3, device=self._device
        ).uniform_(-angular_maximum, angular_maximum)
        # Optional BR reset-latched stage scale. Legacy tasks take the exact old path.
        if hasattr(self, '_br_disturbance_scale'):
            planar *= self._br_disturbance_scale
            vertical *= self._br_disturbance_scale
            angular *= self._br_disturbance_scale

        # These buffers describe the impulse applied on *this* transition.
        # Inactive values are zero rather than retaining the previous event.
        self._rand_push_vels.zero_()
        self._rand_wrench_vels.zero_()
        self._rand_push_vels[planar_event, :2] = planar[planar_event]
        self._rand_push_vels[vertical_event, 2:3] = vertical[vertical_event]
        self._rand_wrench_vels[angular_event] = angular[angular_event]

        # Combine simultaneous events into a single atomic root-velocity write.
        if env_ids.numel() > 0:
            root_velocity = self._robot.data.root_link_vel_w[env_ids, :6].clone()
            root_velocity[:, :3].add_(self._rand_push_vels[env_ids])
            root_velocity[:, 3:6].add_(self._rand_wrench_vels[env_ids])
            self._robot.write_root_link_velocity_to_sim(
                root_velocity, env_ids=env_ids
            )

        planar_replacement = torch.empty_like(self.push_timeouts).uniform_(
            self.push_interval_min, self.push_interval_max
        )
        self.push_timeouts.copy_(torch.where(
            planar_event[:, None], planar_replacement, self.push_timeouts
        ))
        vertical_replacement = torch.empty_like(self.vert_timeouts).uniform_(
            self.vert_interval_min, self.vert_interval_max
        )
        self.vert_timeouts.copy_(torch.where(
            vertical_event[:, None], vertical_replacement, self.vert_timeouts
        ))
        angular_replacement = torch.empty_like(self.wrench_timeouts).uniform_(
            self.wrench_timeout_min, self.wrench_timeout_max
        )
        self.wrench_timeouts.copy_(torch.where(
            angular_event[:, None], angular_replacement, self.wrench_timeouts
        ))

    def hard_pact_capabilities(self):
        features = {
            name: True for name in (
                "ground_friction", "added_base_mass", "base_com_x",
                "base_com_y", "base_com_z", "control_delay", "kp_scale",
                "kd_scale", "armature", "joint_friction", "joint_stiffness",
                "joint_damping", "push_xy", "persistent_force",
                "persistent_torque",
            )
        }
        features.update(motor_strength=True, push_z=True, push_angular=True)
        return {
            "backend": "isaaclab",
            "supports_domain_rand_curriculum": True,
            "features": features,
        }

    # The corrected HardPACT losses use BARD. These compatibility methods keep
    # the pre-existing transition/storage schema without creating CPU workers.
    def _create_async_pino_workers(self):
        return None

    def _shutdown_asynic_pino_workers(self):
        return None

    def _get_pinn_wb_dynamics(self):
        return (
            self._contact_forces_buff, self._wb_mass_mat_buff,
            self._wb_bias_vec_buff, self._torso_6dof_acceleration,
        )

    def _get_pinn_feedback(self, position, dof_pos, dof_vel):
        return self._p_gains * (position - dof_pos) - self._d_gains * dof_vel

    # ------------------------------------------------------------------
    # Isaac Lab construction hooks
    # ------------------------------------------------------------------
    def _parse_cfg(self):
        super()._parse_cfg()
        domain_rand = self._cfg.domain_rand
        self.push_interval_min = float(
            domain_rand.push_interval_min
        )
        self.push_interval_max = float(
            domain_rand.push_interval_max
        )
        self.vert_interval_min = float(domain_rand.vert_interval_min)
        self.vert_interval_max = float(domain_rand.vert_interval_max)
        self.wrench_timeout_min = float(domain_rand.wrench_timeout_min)
        self.wrench_timeout_max = float(domain_rand.wrench_timeout_max)
        self.push_value = float(domain_rand.min_push_vel_xy)
        self.vert_value = float(domain_rand.min_vertical_push)
        self.angular_push_value = float(domain_rand.min_push_torque)
        self.use_domainrand_curriculum = bool(
            getattr(domain_rand, "use_domainrand_curriculum", False)
        )

    def _contact_sensor_update_period(self):
        # GRFs must be sampled once per physics substep, not once per policy
        # step, so interval conditioning matches the Genesis reference.
        return self._sim_params["dt"]

    def _contact_sensor_history_length(self):
        return 2

    def _resolve_feet_names(self):
        names = list(self._cfg.asset.foot_name)
        if len(names) != 4:
            raise ValueError(
                "PACT requires four configured feet in FR, FL, RR, RL order"
            )
        return names

    @staticmethod
    def _ordered_indices(available, requested):
        indices = []
        for name in requested:
            matches = [
                i for i, actual in enumerate(available)
                if name == actual or name in actual
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one match for {name!r}; got {matches}")
            indices.append(matches[0])
        return indices

    def _resolve_feet_indices(self, find_contact_indices, find_body_indices):
        contact = self._ordered_indices(
            self._contact_sensors.body_names, self._feet_names
        )
        bodies = self._ordered_indices(self._robot.body_names, self._feet_names)
        if len(contact) != 4 or len(bodies) != 4:
            raise ValueError("Could not resolve four unique PACT feet")
        return contact, bodies

    def _create_envs(self):
        super()._create_envs()
        all_envs = torch.arange(self._num_envs, device=self._device)
        if getattr(self._cfg.domain_rand, "randomize_joint_stiffness", False):
            self._randomize_joint_stiffness(all_envs)
        if getattr(self._cfg.domain_rand, "randomize_motor_strength", False):
            self._randomize_motor_strength(all_envs)

    def _init_buffers(self):
        super()._init_buffers()
        self.push_timeouts = torch.empty(
            self._num_envs, 1, device=self._device
        ).uniform_(self.push_interval_min, self.push_interval_max)
        self.vert_timeouts = torch.empty(
            self._num_envs, 1, device=self._device
        ).uniform_(self.vert_interval_min, self.vert_interval_max)
        self.wrench_timeouts = torch.empty(
            self._num_envs, 1, device=self._device
        ).uniform_(self.wrench_timeout_min, self.wrench_timeout_max)
        self._push_call_counter = 0
        self._base_world_lin_vel = torch.zeros_like(
            self._robot.data.root_link_lin_vel_w
        )
        self._base_world_ang_vel = torch.zeros_like(
            self._robot.data.root_link_ang_vel_w
        )
        self._last_base_world_lin_vel = torch.zeros_like(self._base_world_lin_vel)
        self._last_base_world_ang_vel = torch.zeros_like(self._base_world_ang_vel)
        self._torques = torch.zeros(
            self._num_envs, self._num_actions, device=self._device
        )
        self._grfs_buf = torch.zeros(self._num_envs, 12, device=self._device)
        self._contact_forces_buff = torch.zeros(
            self._num_envs, 18, device=self._device
        )
        self._wb_mass_mat_buff = torch.zeros(
            self._num_envs, 18, 18, device=self._device
        )
        self._wb_bias_vec_buff = torch.zeros(
            self._num_envs, 18, device=self._device
        )
        self._torso_6dof_acceleration = torch.zeros(
            self._num_envs, 6, device=self._device
        )
        if (self._cfg.terrain.measure_heights and
                self._cfg.terrain.obtain_terrain_info_around_feet):
            self._max_height_ahead_feet = torch.zeros(
                self._num_envs, len(self.feet_indices), device=self._device
            )
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states = torch.zeros(
                self._num_envs, len(self._robot.body_names), device=self._device
            )

    # ------------------------------------------------------------------
    # PACT stepping and coupled action path
    # ------------------------------------------------------------------
    def step(self, actions):
        self.first_loop = True
        self._last_base_lin_vel[:] = self._base_lin_vel
        self._last_base_ang_vel[:] = self._base_ang_vel
        self._last_base_world_lin_vel[:] = self._base_world_lin_vel
        self._last_base_world_ang_vel[:] = self._base_world_ang_vel
        self._last_feet_vel[:] = self._robot.data.body_link_vel_w[
            :, self.feet_indices, :3
        ]
        self._last_dof_vel[:] = self._robot.data.joint_vel
        for _ in range(self._cfg.control.decimation):
            self._torques = self._compute_torques(actions)
            callback = getattr(self, "_hard_pact_pre_physics_substep", None)
            if callback is not None:
                callback()
            self._robot.set_joint_effort_target(
                self.hard_pact_executed_torque(),
                self._dof_indices,
            )
            self._robot.write_data_to_sim()
            self._sim.step(render=False)
            self._robot.update(self._sim_params["dt"])
            self._contact_sensors.update(self._sim_params["dt"])
            self._update_ground_contacts()  # Completed physics step; APIs already return N using physics dt.
            callback = getattr(self, "_hard_pact_grf_post_physics_substep", None)
            if callback is not None:
                callback()
        if not self._headless:
            self._sim.render()

    def _compute_torques(self, actions):
        conversion = getattr(self, "_hard_pact_torque_conversion", None)
        if conversion is not None:
            return conversion(actions)
        if actions.shape[-1] == 2 * self._num_actions:
            position = actions[:, :self._num_actions] * self._cfg.control.action_scale
            feedforward = (
                actions[:, self._num_actions:] * self._cfg.control.torque_scale
            )
            self.feedback_torques = (
                self._kp_scale * self._p_gains
                * (position + self.default_dof_pos - self.dof_pos)
                - self._kd_scale * self._d_gains * self.dof_vel
            )
            if self.first_loop:
                self.first_loop = False
                self.first_loop_feedback = self.feedback_torques.clone()
            self.feedforward_torques = feedforward
            self._unweighted_torques = self._motor_strength * (
                feedforward + self.feedback_torques
            )
            return self._motor_strength * (
                self.feedforward_tau_weight * feedforward
                + self.feedback_tau_weight * self.feedback_torques
            )

        actions_scaled = actions * self._cfg.control.action_scale
        if self._cfg.control.control_type == "P":
            torques = (
                self._kp_scale * self._p_gains
                * (actions_scaled + self.default_dof_pos - self.dof_pos)
                - self._kd_scale * self._d_gains * self.dof_vel
            )
        elif self._cfg.control.control_type == "V":
            torques = (
                self._kp_scale * self._p_gains * (actions_scaled - self.dof_vel)
                - self._kd_scale * self._d_gains
                * self._robot.data.joint_acc[:, self._dof_indices]
            )
        elif self._cfg.control.control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {self._cfg.control.control_type}")

        # Preserve the legacy raw PD history/clone buffers. HardPACTPos's
        # physical transition labels use hard_pact_executed_torque() instead,
        # which includes motor strength and actuator clipping.
        self.feedback_torques = torques
        self.feedforward_torques = torch.zeros_like(torques)
        self._unweighted_torques = self._motor_strength * torques
        if self.first_loop:
            self.first_loop = False
            self.first_loop_feedback = torques.clone()
        # return torch.clip(
        #     self._motor_strength * torques,
        #     -self.torque_limits,
        #     self.torque_limits,
        # )

        return self._motor_strength * torques

    def post_physics_step(self):
        super().post_physics_step()
        self._base_world_lin_vel[:] = self._robot.data.root_link_lin_vel_w
        self._base_world_ang_vel[:] = self._robot.data.root_link_ang_vel_w
        self._grfs_buf[:] = self.hard_pact_foot_forces_world().reshape(
            self._num_envs, 12
        )
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states = (
                torch.norm(self._contact_sensors.data.net_forces_w, dim=-1) > 1.0
            ).float()

    def reset_idx(self, env_ids):
        cadence = self._reset_sampling_cadence()
        if cadence is not None:
            cadence.begin_reset(env_ids)
        if getattr(self._cfg.domain_rand, "randomize_joint_stiffness", False):
            ids = self._reset_sample_ids("joint_stiffness", env_ids)
            if len(ids):
                self._randomize_joint_stiffness(ids)
        super().reset_idx(env_ids)
        if getattr(self._cfg.domain_rand, "randomize_motor_strength", False):
            ids = self._reset_sample_ids("motor_strength", env_ids)
            if len(ids):
                self._randomize_motor_strength(ids)
        self._rand_push_vels[env_ids] = 0.0
        self._rand_wrench_vels[env_ids] = 0.0
        self.push_timeouts[env_ids] = torch.empty(
            len(env_ids), 1, device=self._device
        ).uniform_(self.push_interval_min, self.push_interval_max)
        self.vert_timeouts[env_ids] = torch.empty(
            len(env_ids), 1, device=self._device
        ).uniform_(self.vert_interval_min, self.vert_interval_max)
        self.wrench_timeouts[env_ids] = torch.empty(
            len(env_ids), 1, device=self._device
        ).uniform_(self.wrench_timeout_min, self.wrench_timeout_max)
        self._grfs_buf[env_ids] = 0.0
        if hasattr(self, "_ground_contacts"):
            for value in (self.ground_normal_forces_world, self.ground_total_forces_world):
                value[env_ids] = 0
            if self._ground_contacts is not None:
                count = len(self._contact_sensors.body_names)
                self._ground_contacts.reset((env_ids[:, None] * count + torch.arange(count, device=self._device)).flatten())
                self.ground_tangential_forces_world[env_ids] = 0
                self.ground_moments_origin_world[env_ids] = 0
        self._last_base_world_lin_vel[env_ids] = 0.0
        self._last_base_world_ang_vel[env_ids] = 0.0
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states = (
                torch.norm(self._contact_sensors.data.net_forces_w, dim=-1) > 1.0
            ).float()

    # ------------------------------------------------------------------
    # Terrain targets used by legacy PACT rewards/labels
    # ------------------------------------------------------------------
    def _calc_terrain_info_around_feet(self):
        super()._calc_terrain_info_around_feet()
        foot_points = (
            (self._feet_pos + self._cfg.terrain.border_size)
            / self._cfg.terrain.horizontal_scale
        ).long()
        px = foot_points[:, :, 0].reshape(-1).clamp(
            0, self._height_samples.shape[0] - 2
        )
        py = foot_points[:, :, 1].reshape(-1).clamp(
            0, self._height_samples.shape[1] - 2
        )
        self._update_max_height_ahead_feet(px, py)

    def _update_max_height_ahead_feet(self, px, py):
        direction_base = torch.cat((
            self._base_lin_vel[:, :2],
            torch.zeros(self._num_envs, 1, device=self._device),
        ), dim=-1)
        direction_world = quat_apply_yaw(self._base_quat, direction_base)[:, :2]
        norm = torch.linalg.norm(direction_world, dim=-1, keepdim=True)
        heading = quat_apply_yaw(
            self._base_quat,
            torch.tensor([1.0, 0.0, 0.0], device=self._device).repeat(
                self._num_envs, 1
            ),
        )[:, :2]
        direction_world = torch.where(
            (norm.squeeze(-1) > 1e-4).unsqueeze(-1),
            direction_world / norm.clamp_min(1e-6), heading,
        )
        forward = direction_world.repeat_interleave(len(self._feet_indices), 0)
        lateral = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        maximum = None
        for fwd in self._cfg.rewards.edge_clearance_forward_cells:
            for lat in self._cfg.rewards.edge_clearance_lateral_cells:
                offset = torch.round(forward * fwd + lateral * lat).long()
                sx = (px + offset[:, 0]).clamp(0, self._height_samples.shape[0] - 1)
                sy = (py + offset[:, 1]).clamp(0, self._height_samples.shape[1] - 1)
                sample = self._height_samples[sx, sy]
                maximum = sample if maximum is None else torch.maximum(maximum, sample)
        self._max_height_ahead_feet[:] = maximum.view(
            self._num_envs, -1
        ) * self._cfg.terrain.vertical_scale

    def calc_feet_near_edge(self):
        if self._cfg.terrain.mesh_type == "plane":
            return torch.zeros(
                self._num_envs, len(self._feet_indices), device=self._device,
                dtype=torch.bool,
            )
        feet_xy = self._feet_pos[:, :, :2]
        points = ((feet_xy + self._cfg.terrain.border_size) /
                  self._cfg.terrain.horizontal_scale).long()
        px = points[:, :, 0].clamp(0, self._edge_mask.shape[0] - 1)
        py = points[:, :, 1].clamp(0, self._edge_mask.shape[1] - 1)
        near_edge = torch.zeros_like(px, dtype=torch.bool)
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                ex = (px + dx).clamp(0, self._edge_mask.shape[0] - 1)
                ey = (py + dy).clamp(0, self._edge_mask.shape[1] - 1)
                edge_xy = torch.stack((
                    ex.float() * self._cfg.terrain.horizontal_scale
                    - self._cfg.terrain.border_size,
                    ey.float() * self._cfg.terrain.horizontal_scale
                    - self._cfg.terrain.border_size,
                ), dim=-1)
                near_edge |= self._edge_mask[ex, ey] & (
                    torch.norm(feet_xy - edge_xy, dim=-1)
                    < self._cfg.rewards.feet_edge_threshold
                )
        return near_edge

    def _create_trimesh(self):
        super()._create_trimesh()
        self._edge_mask = torch.as_tensor(
            self._terrain.edge_mask, device=self._device, dtype=torch.bool
        )

    # ------------------------------------------------------------------
    # PACT curriculum-compatible realized randomization
    # ------------------------------------------------------------------
    def _reset_sampling_cadence(self):
        interval = getattr(self._cfg.domain_rand, "reset_resample_episodes", 0)
        if int(interval) != interval or interval < 0:
            raise ValueError("reset_resample_episodes must be a nonnegative integer")
        if interval <= 1:
            return None  # Legacy fast path: no additional tensors or random draws.
        if not hasattr(self, "_reset_cadence"):
            from .reset_randomization_cadence import ResetRandomizationCadence
            self._reset_cadence = ResetRandomizationCadence(self._num_envs,self._device,interval)
        return self._reset_cadence

    def set_reset_randomization_ranges(self, ranges):
        # Publish effective width even with cadence disabled (every-reset mode).
        # This is also the restore path for checkpointed curriculum progress.
        if getattr(self, '_joint_profile', None) is not None:
            self._joint_profile_width = ranges['joint_relative_width'][0]
        cadence = self._reset_sampling_cadence()
        if cadence is None:
            return
        cadence_ranges = {
            "friction": ranges["ground_friction"],
            "base_mass": ranges["added_base_mass"],
            "com_displacement": sum((tuple(ranges["base_com_"+axis]) for axis in "xyz"),()),
            "joint_armature": ranges["armature"],
            "joint_friction": ranges["joint_friction"],
            "joint_damping": ranges["joint_damping"],
            "joint_stiffness": ranges["joint_stiffness"],
            "pd_gain": tuple(ranges["kp_scale"])+tuple(ranges["kd_scale"]),
            "motor_strength": ranges["motor_strength"],
        }
        profile = getattr(self, '_joint_profile', None)
        if profile is not None:
            # Track every family boundary, not just the outer envelope: changing
            # a middle family's bounds must also invalidate its held samples.
            for parameter in ('armature', 'friction', 'damping'):
                key = 'armature' if parameter == 'armature' else 'joint_' + parameter
                cadence_ranges['joint_' + parameter] = tuple(
                    bound for family in profile['families'] for bound in ranges[key + ':' + family])
        cadence.update_ranges(cadence_ranges)

    def _reset_sample_ids(self, name, env_ids):
        cadence = self._reset_sampling_cadence()
        return env_ids if cadence is None else cadence.select(name,env_ids)

    def _reset_domain_randomization(self, env_ids):
        if self._reset_sampling_cadence() is None:
            return super()._reset_domain_randomization(env_ids)
        for name in ("friction","base_mass","com_displacement","joint_armature",
                     "joint_friction","joint_damping","pd_gain"):
            if getattr(self._cfg.domain_rand,"randomize_"+name,False):
                ids = self._reset_sample_ids(name,env_ids)
                if len(ids):
                    getattr(self,"_randomize_"+name)(ids)

    def _init_domain_params(self):
        super()._init_domain_params()
        self._joint_profile = getattr(self._cfg.domain_rand, 'joint_dynamics_profile', None)
        if self._joint_profile is not None:
            from .joint_dynamics_profile import family_indices, PARAMETERS
            from isaaclab.utils.version import get_isaac_sim_version
            from .joint_dynamics_profile import initial_width
            self._joint_profile_width = initial_width(self._joint_profile, self._cfg.domain_rand)
            self._joint_profile_sim_major = get_isaac_sim_version().major
            names = [self._robot.joint_names[i] for i in self._dof_indices]
            self._joint_family_indices = torch.tensor(
                family_indices(self._joint_profile, names), device=self._device)
            # Explicit motor models own PD and saturation. A second implicit
            # actuator would overwrite the native passive spring target.
            if self._robot._has_implicit_actuators:
                raise RuntimeError('SysID joint profile requires explicit effort actuators')
            for actuator in self._robot.actuators.values():
                if torch.any(actuator.stiffness != 0) or torch.any(actuator.damping != 0):
                    raise RuntimeError('SysID joint profile requires zero actuator-internal PD')
            for parameter in PARAMETERS:
                nominal = torch.tensor(self._joint_profile['nominal'][parameter], device=self._device)
                setattr(self, '_joint_' + parameter, nominal.repeat(self._num_envs, 1))
            # Start with no implicit drive spring, including when the additional
            # stiffness perturbation is disabled. Subsequent physical writes
            # deliberately preserve the separately installed spring.
            self._robot.write_joint_stiffness_to_sim(0., joint_ids=self._dof_indices)
            # Disabled randomization means identified nominal, not URDF defaults.
            self._apply_joint_profile(torch.arange(self._num_envs, device=self._device))
        self._robot_mass = float(self._robot.data.default_mass[0].sum().item())
        self._rand_wrench_vels = torch.zeros(
            self._num_envs, 3, device=self._device
        )
        self._joint_stiffness = torch.zeros(
            self._num_envs, 1, device=self._device
        )
        self._motor_strength = torch.ones(
            self._num_envs, self._num_actions, device=self._device
        )
        self.feedforward_tau_weight = torch.ones(
            self._num_envs, 1, device=self._device
        )
        self.feedback_tau_weight = torch.ones(
            self._num_envs, 1, device=self._device
        )
        self.feedforward_tau_weight_clean = self.feedforward_tau_weight.clone()
        self.feedback_tau_weight_clean = self.feedback_tau_weight.clone()

    def _randomize_base_mass(self, env_ids):
        configured = getattr(self._cfg.domain_rand, "added_mass_range", (-1.0, 1.0))
        original = self._cfg.domain_rand.added_mass_range
        minimum = float(getattr(self._cfg.domain_rand, "added_mass_min", configured[0]))
        default_max = getattr(self._cfg.domain_rand, "min_added_mass_max", configured[1])
        maximum = float(getattr(self, "mass_max_value", default_max))
        self._cfg.domain_rand.added_mass_range = (minimum, maximum)
        try:
            super()._randomize_base_mass(env_ids)
        finally:
            self._cfg.domain_rand.added_mass_range = original

    def _randomize_com_displacement(self, env_ids):
        if not hasattr(self, "com_delta_x_value"):
            return super()._randomize_com_displacement(env_ids)
        original = (
            self._cfg.domain_rand.com_pos_x_range,
            self._cfg.domain_rand.com_pos_y_range,
            self._cfg.domain_rand.com_pos_z_range,
        )
        self._cfg.domain_rand.com_pos_x_range = (
            -self.com_delta_x_value, self.com_delta_x_value
        )
        self._cfg.domain_rand.com_pos_y_range = (
            -self.com_delta_y_value, self.com_delta_y_value
        )
        self._cfg.domain_rand.com_pos_z_range = self.com_delta_z_val_bounds
        try:
            return super()._randomize_com_displacement(env_ids)
        finally:
            (self._cfg.domain_rand.com_pos_x_range,
             self._cfg.domain_rand.com_pos_y_range,
             self._cfg.domain_rand.com_pos_z_range) = original

    def _apply_joint_profile(self, env_ids):
        """Use exactly the replay native mapping, preserving the separate spring."""
        from sysid.adapters.isaaclab import apply_parameters
        from .joint_dynamics_profile import PARAMETERS
        values = {name: getattr(self, '_joint_' + name)[env_ids][:, self._joint_family_indices]
                  for name in PARAMETERS}
        apply_parameters(self._robot, self._dof_indices, values, self._joint_profile_sim_major,
                         env_ids=env_ids, clear_stiffness=False)

    def _sample_joint_profile(self, parameter, env_ids):
        from .joint_dynamics_profile import sample
        if len(env_ids):
            env_ids = env_ids.to(device=self._device)
            getattr(self, '_joint_' + parameter)[env_ids] = sample(
                self._joint_profile, parameter, len(env_ids), self._device,
                width=getattr(self, '_joint_profile_width', self._joint_profile['relative_width']))
            self._apply_joint_profile(env_ids)

    def _randomize_joint_armature(self, env_ids):
        if getattr(self, '_joint_profile', None) is not None:
            return self._sample_joint_profile('armature', env_ids)
        return super()._randomize_joint_armature(env_ids)

    def joint_dynamics_critic_values(self):
        """Nine normalized family values; raw SI transition buffers are unchanged."""
        from .joint_dynamics_profile import PARAMETERS, normalized
        if self._joint_profile is None:
            return tuple(getattr(self, '_joint_' + p) for p in PARAMETERS)
        return tuple(normalized(getattr(self, '_joint_' + p), self._joint_profile, p)
                     for p in PARAMETERS)

    def _randomize_joint_friction(self, env_ids):
        if getattr(self, '_joint_profile', None) is not None:
            return self._sample_joint_profile('friction', env_ids)
        original = self._cfg.domain_rand.joint_friction_range
        self._cfg.domain_rand.joint_friction_range = getattr(
            self, "joint_friction_bound_current", original
        )
        try:
            return super()._randomize_joint_friction(env_ids)
        finally:
            self._cfg.domain_rand.joint_friction_range = original

    def _randomize_joint_damping(self, env_ids):
        if getattr(self, '_joint_profile', None) is not None:
            return self._sample_joint_profile('damping', env_ids)
        original = self._cfg.domain_rand.joint_damping_range
        self._cfg.domain_rand.joint_damping_range = getattr(
            self, "joint_damping_bound_current", original
        )
        try:
            return super()._randomize_joint_damping(env_ids)
        finally:
            self._cfg.domain_rand.joint_damping_range = original

    def _randomize_joint_stiffness(self, env_ids):
        if len(env_ids) == 0:
            return
        bounds = getattr(
            self, "joint_stiffness_bound_current",
            self._cfg.domain_rand.joint_stiffness_range_start,
        )
        if getattr(self, '_joint_profile', None) is not None:
            bounds = self._joint_profile['stiffness_range']
            # Explicit actuator write_data_to_sim submits only efforts. Install
            # the PhysX position target ourselves: spring torque = k*(q_ref-q),
            # q_ref=0 rad by default, NOT the moving PD action or default pose.
            # Native elasticity acts in parallel with the saturated motor effort.
            targets = torch.full_like(self._robot.data.joint_pos,
                                      self._joint_profile['stiffness_reference_rad'])
            self._robot.root_physx_view.set_dof_position_targets(
                targets, env_ids.to(device=self._device, dtype=torch.int32))
        stiffness = torch.rand((len(env_ids), 1), device=self._device)
        stiffness = stiffness * (bounds[1] - bounds[0]) + bounds[0]
        self._joint_stiffness[env_ids] = stiffness
        self._robot.write_joint_stiffness_to_sim(
            stiffness.repeat(1, self._num_actions), self._dof_indices, env_ids
        )

    def _randomize_motor_strength(self, env_ids):
        """Sample the per-joint actuator multiplier used by both PACT paths."""
        if len(env_ids) == 0:
            return
        minimum, maximum = self._cfg.domain_rand.motor_strength_range
        self._motor_strength[env_ids] = torch.empty(
            len(env_ids), self._num_actions, device=self._device
        ).uniform_(float(minimum), float(maximum))

    @property
    def dof_pos_limits_hard(self):
        return self._robot.data.joint_pos_limits[0, self._dof_indices, :]

    @property
    def _link_contact_forces(self):
        return self.link_contact_forces
