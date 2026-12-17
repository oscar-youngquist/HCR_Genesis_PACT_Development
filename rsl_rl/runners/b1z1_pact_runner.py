"""PACT-style training runner for the standalone B1/Z1 coupled-action task."""

from __future__ import annotations

import os
import time
import math
import statistics
import warnings
from collections import deque

import torch
from rsl_rl.utils.adaptive_entropy import terrain_entropy_progress
from legged_gym.torque_action_scaling import simulator_torque_action_scale
from rsl_rl.utils.simulator_diagnostics import domain_rand_state, load_domain_rand_state
from rsl_rl.utils.simulator_diagnostics import log_tradeoff_curriculum
from torch.utils.tensorboard import SummaryWriter

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.dynamics import (
    BardB1Z1DynamicsBackend,
    PinocchioWholeBodyDynamics,
)
from legged_gym.envs.b1z1.force_task_utils import (
    load_staged_force_curriculum_state_dict,
    staged_force_curriculum_state_dict,
    update_force_curriculum_from_rollout,
    observe_pact_rejection_quality,
)
from rsl_rl.algorithms.ppo_b1z1_pact import PPO_B1Z1PACT
from rsl_rl.storage.b1z1_action_replay import B1Z1ActionReplay
from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT, B1Z1PACTDecoder
from rsl_rl.utils import RolloutPhaseTimer, log_startup_metadata, startup_metadata


class B1Z1PACTRunner:
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.env, self.cfg, self.device, self.log_dir = env, train_cfg, device, log_dir

        policy_cfg, algorithm_cfg, runner_cfg = train_cfg["policy"], train_cfg["algorithm"], train_cfg["runner"]
        from legged_gym.envs.b1z1.compliance_task import configure_algorithm
        algorithm_cfg = configure_algorithm(algorithm_cfg, env.cfg)
        train_cfg["algorithm"] = algorithm_cfg  # Save the resolved objective audit with the run.

        critic_dim = env.num_privileged_obs * env.num_crit_obs_stack

        history_dim = env.num_obs * env.num_obs_hist

        self.actor_critic = ActorCriticB1Z1PACT(
            env.num_obs, critic_dim, env.num_actions, history_dim,
            latent_dim=policy_cfg["cenet_latent_dim"], actor_layers=policy_cfg["actor_layers"],
            critic_layers=policy_cfg["critic_layers"], context_layers=policy_cfg["cenet_enc_layers"],
            explicit_decoder_layers=policy_cfg["explicit_decoder_layers"],
            explicit_dim=env.num_exp_labels,
            film_hidden_dim=policy_cfg["film_hidden_dim"], activation=policy_cfg["activation"],
            force_decoder_layers=policy_cfg["force_decoder_layers"],
            grf_decoder_layers=policy_cfg["grf_decoder_layers"],
            grf_torque_scale=policy_cfg["grf_torque_scale"],
            init_noise_std=policy_cfg["init_noise_std"],
            min_noise_std=policy_cfg["min_noise_std"],
            max_noise_std=policy_cfg["max_noise_std"],
            action_mode=policy_cfg.get("action_mode", "coupled"),
            conditioning_mode=policy_cfg.get("conditioning_mode", "film"),
            concat_conditioning_version=policy_cfg.get("concat_conditioning_version", 2),
            film_v02_enabled=policy_cfg.get("film_v02_enabled", False),
            film_history_steps=policy_cfg.get("film_history_steps", 5),
            film_base_error_soft_scale=policy_cfg.get("film_base_error_soft_scale", 0.10),
            film_ee_error_soft_scale=policy_cfg.get("film_ee_error_soft_scale", 0.05),
            film_profile_conditioning=policy_cfg.get("film_profile_conditioning", False),
            film_ee_error_coordinates=policy_cfg.get("film_ee_error_coordinates", "spherical"),
            film_ee_spherical_scale=[getattr(env.cfg.normalization.obs_scales, "ee_sphe_"+axis+"_cmd")
                                     for axis in ("radius", "pitch", "yaw")],
            film_ee_cartesian_scale=policy_cfg.get("film_ee_cartesian_scale", [1., 1., 1.]),
        ).to(device)

        self.privileged_decoder = B1Z1PACTDecoder(
            # Decode the next non-terrain state from [z, explicit]. Terrain
            # heights remain available to the critic but are not reconstructed.
            policy_cfg["cenet_latent_dim"] + 14, env.cfg.env.num_privileged_recon_obs
            - env.cfg.env.privileged_force_start - env.cfg.env.num_privileged_force_obs,
            hidden=policy_cfg["privileged_decoder_layers"],
            activation=policy_cfg["activation"],
        ).to(device)

        urdf = env.cfg.asset.file.replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        rollout_samples = env.num_envs * runner_cfg["num_steps_per_env"]
        default_pino_capacity = math.ceil(rollout_samples / algorithm_cfg["num_mini_batches"])
        pino_capacity = algorithm_cfg.get("pino_batch_capacity", 0) or default_pino_capacity
        backend_name = algorithm_cfg.get("dynamics_backend", "pinocchio").lower()
        self.env.simulator.collect_b1z1_bard_interval = backend_name == "bard"
        backend_args = (
            urdf, env.cfg.asset.dof_names, env.cfg.asset.foot_name,
            env.cfg.asset.gripper_name, env.cfg.asset.base_name,
        )
        from rsl_rl.algorithms.b1z1_actor_physics import enabled as actor_physics_enabled
        from rsl_rl.algorithms.b1z1_actor_sampling import validate_fraction
        from legged_gym.envs.b1z1.b1z1_pact import arm_feedforward_reward
        validate_fraction(algorithm_cfg)
        reward_needs_physics = arm_feedforward_reward.enabled(env)
        if reward_needs_physics and backend_name != "bard":
            raise ValueError("tracking_arm_feedforward reward requires dynamics_backend='bard'")
        needs_physics = (algorithm_cfg.get("representation_pinn_enabled", True)
                         or actor_physics_enabled(algorithm_cfg) or reward_needs_physics)
        if not needs_physics:
            self.dynamics = None
        elif backend_name == "bard":
            bard_capacity = (
                algorithm_cfg.get("bard_batch_capacity", 0)
                or default_pino_capacity
            )
            self.dynamics = BardB1Z1DynamicsBackend(
                *backend_args, device=device, batch_capacity=bard_capacity
            )
        elif backend_name == "pinocchio":
            self.dynamics = PinocchioWholeBodyDynamics(
                *backend_args,
                num_workers=algorithm_cfg.get("pino_num_workers", 0),
                batch_capacity=pino_capacity,
                worker_start_method=algorithm_cfg.get(
                    "pino_worker_start_method", "spawn"
                ),
            )
        else:
            raise ValueError(
                f"Unknown B1Z1 dynamics_backend={backend_name!r}; "
                "expected 'bard' or 'pinocchio'"
            )

        arm_feedforward_reward.configure(env, self.dynamics)
        merged = dict(algorithm_cfg)
        from rsl_rl.algorithms.b1z1_actor_feedforward import enabled as feedforward_enabled
        if getattr(env, "compliance", None) is not None:
            env.compliance.capture_feedforward = feedforward_enabled(algorithm_cfg, policy_cfg.get("action_mode", "coupled"))
            env.compliance.capture_local_teacher = (env.compliance.capture_feedforward
                and algorithm_cfg.get("actor_phys_arm_feedforward_compliant_local_enabled", False))
        arm_physics = (algorithm_cfg.get("actor_phys_pos_fk_enabled", False)
                       or algorithm_cfg.get("actor_phys_arm_rejection_enabled", False)
                       or feedforward_enabled(algorithm_cfg, policy_cfg.get("action_mode", "coupled"))
                       or (algorithm_cfg.get("actor_phys_arm_manipulability_enabled", False)
                           and algorithm_cfg.get("actor_phys_arm_manipulability_weight", .02) > 0))
        if actor_physics_enabled(algorithm_cfg) and arm_physics:
            import xml.etree.ElementTree as ET
            arm_ids = [int(i) for i in env.simulator._arm_dof_cfg_ids]
            root_joint = env.cfg.asset.dof_names[arm_ids[0]]
            joint = next(j for j in ET.parse(urdf).getroot().findall("joint")
                         if j.attrib["name"] == root_joint)
            merged["actor_phys_arm_root_frame"] = joint.find("parent").attrib["link"]
            merged["actor_phys_arm_indices"] = [i for i in arm_ids if i < env.num_actions]
            merged["actor_phys_num_actions"] = env.num_actions
            # Retain all six arm DOFs in canonical joint order,
            # including the wrist even when it has no independent policy action.
            merged["actor_phys_arm_dof_indices"] = arm_ids
            for name in ("joint_offsets", "joint_axes", "link00_offset", "ee_offset"):
                merged["actor_phys_arm_" + name] = getattr(env, "z1_" + name).detach().cpu().tolist()
        merged["grf_decoder_weight"] = policy_cfg.get("grf_decoder_weight", 1.0)
        merged.update({
            "dt": env.dt, "position_action_scale": env.cfg.control.action_scale,
            "clip_actions": env.cfg.normalization.clip_actions,
            "torque_action_scale": simulator_torque_action_scale(env.simulator).tolist(),
            "grf_scale": env.obs_scales.grf,
            "ee_force_scale": env.obs_scales.ee_force,
            "base_velocity_scale": env.base_velocity_scale.tolist(),
            "base_wrench_scale": env.base_wrench_scale.tolist(),
            "ee_sphere_scale": env.ee_sphere_scale.tolist(),
            "privileged_force_start": env.cfg.env.privileged_force_start,
            "privileged_force_dim": env.cfg.env.num_privileged_force_obs,
        })

        merged.update({key: policy_cfg[key] for key in (
            "film_identity_loss_weight", "film_identity_error_scale",
            "pinn_loss_weight", "pinn_warmup", "pinn_init_steps", "predicted_force_detach",
            "use_pinn_rollout_loss", "pinn_inverse_weight", "pinn_rollout_weight",
            "pinn_rollout_base_linear_scale",
            "pinn_rollout_base_angular_scale",
            "pinn_rollout_leg_velocity_scale",
            "pinn_rollout_arm_velocity_scale",
            "force_gate_ema_alpha", "force_gate_threshold", "force_gate_hysteresis", "force_gate_patience",
            "force_gate_ee_event_norm_threshold", "force_gate_base_event_norm_threshold",
            "force_gate_grf_threshold", "force_gate_ee_active_threshold",
            "force_gate_ee_neutral_threshold", "force_gate_base_active_threshold",
            "force_gate_base_neutral_threshold", "force_gate_grf_hysteresis",
            "force_gate_ee_active_hysteresis", "force_gate_ee_neutral_hysteresis",
            "force_gate_base_active_hysteresis", "force_gate_base_neutral_hysteresis",
            "force_gate_grf_min_samples", "force_gate_ee_active_min_samples",
            "force_gate_ee_neutral_min_samples", "force_gate_base_active_min_samples",
            "force_gate_base_neutral_min_samples",
            "force_blend_min_alpha",
            "explicit_base_vel_weight", "explicit_ee_position_weight", "explicit_base_wrench_weight", "explicit_ee_force_weight", "explicit_foot_contact_weight",
            "explicit_foot_height_weight",
            "privileged_decoder_weight", "vae_kld_weight",
            "use_kl_rate_band", "use_cosine_kl_warmup", "kl_warmup_iters", "kl_warmup_beta_max", "kl_r_min", "kl_r_max",
            "kl_dual_lr", "kl_aug_rho", "kl_ema_decay",
            "adaptation_learning_rate",
        )})

        self.alg = PPO_B1Z1PACT(self.actor_critic, self.privileged_decoder, self.dynamics, merged, device)
        self.action_replay = B1Z1ActionReplay(
            env.cfg.domain_rand.ctrl_delay_step_range[1]
            if env.cfg.domain_rand.randomize_ctrl_delay else 0
        )

        # Match the original Go2 PACT bootstrap path: initialize model weights
        # from a converted PACT-Pos checkpoint while keeping fresh optimizers,
        # schedules, reliability-gate state, and training iteration counters.
        if policy_cfg.get("pretrained_path"):
            self._load_pretrained_model(policy_cfg["pretrained_path"])

        self.alg.init_storage(
            env.num_envs, runner_cfg["num_steps_per_env"], env.num_obs, critic_dim,
            history_dim, env.cfg.env.num_policy_actions, env.num_exp_labels,
            env.cfg.env.num_privileged_recon_obs, env.get_pact_dynamics_state().shape[-1],
            rollout_state_dim=51,
        )

        self.steps, self.save_interval = runner_cfg["num_steps_per_env"], runner_cfg["save_interval"]
        self.enable_additional_diagnostics = runner_cfg.get("enable_additional_diagnostics", True)
        self.alg.enable_additional_diagnostics = self.enable_additional_diagnostics
        self.env.enable_additional_diagnostics = self.enable_additional_diagnostics
        self.use_adaptive_entropy = algorithm_cfg.get("use_adaptive_entropy", False)

        self.current_learning_iteration, self.total_timesteps, self.total_time = 0, 0, 0.0
        self._startup_metadata_logged = False

        self.writer = None
        _, _ = self.env.reset()
        from rsl_rl.utils.b1z1_training_checkpoint import contract
        self._training_contract = contract(self)
        self._resume_state = None
        self._update_in_progress = False

    def _load_pretrained_model(self, pretrained_path):
        """Load a weights-only PACT hot start produced by the conversion notebook."""
        pretrained_path = os.path.expanduser(pretrained_path)
        if not os.path.isabs(pretrained_path):
            pretrained_path = os.path.join(LEGGED_GYM_ROOT_DIR, pretrained_path)
        print(f"Loading PACT-Pos hot-start weights from: {pretrained_path}")
        checkpoint = torch.load(
            pretrained_path, map_location=self.device, weights_only=True
        )
        required = {"model_state_dict", "privileged_decoder_state_dict"}
        missing = required.difference(checkpoint)
        if missing:
            raise KeyError(f"Hot-start checkpoint is missing keys: {sorted(missing)}")
        self.actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.privileged_decoder.load_state_dict(
            checkpoint["privileged_decoder_state_dict"], strict=True
        )

    def _resume_fresh_episodes(self):
        if self._resume_state is not None:
            # Learning progress continues, but physics/history cannot be replayed
            # exactly. Reset before reading the first observation of the new run.
            from rsl_rl.utils.b1z1_training_checkpoint import restore_rng, restore_progress
            state = self._resume_state
            restore_rng(self, state['rng'])
            restore_progress(self, state['progress'])
            self.env._restoring_training_episodes = True
            try:
                self.env.reset()
            finally:
                self.env._restoring_training_episodes = False
            # Reset callbacks must not count as successful curriculum evidence.
            restore_progress(self, state['progress'])
            load_staged_force_curriculum_state_dict(self.env, self._resume_force_state)
            load_domain_rand_state(self.env.simulator, self._resume_domain_state)
            self.actor_critic.reset()
            self.action_replay.queue = None
            self._resume_state = None

    @staticmethod
    def _flush_completed_episodes(completed, rewards, lengths):
        if completed:
            # Preserve chronological/robot ordering and deque truncation, with
            # one host transfer per rollout rather than two per terminal step.
            values = torch.cat(completed).cpu().tolist()
            rewards.extend(row[0] for row in values)
            lengths.extend(row[1] for row in values)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self._resume_fresh_episodes()
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=self.env.max_episode_length)
        obs, history, privileged, explicit = self.env.get_observations()
        obs, history, privileged, explicit = (value.to(self.device) for value in (obs, history, privileged, explicit))
        if self.enable_additional_diagnostics and not self._startup_metadata_logged:
            log_startup_metadata(
                startup_metadata(
                    self.env, self.device, (obs, history, privileged, explicit), self.actor_critic
                ),
                self.writer,
            )
            self._startup_metadata_logged = True
        rewards = deque(getattr(self, '_completed_rewards', ()), maxlen=100)
        lengths = deque(getattr(self, '_completed_lengths', ()), maxlen=100)
        self._completed_rewards, self._completed_lengths = rewards, lengths
        ep_infos = []
        running_reward = torch.zeros(self.env.num_envs, 1, device=self.device)
        running_length = torch.zeros_like(running_reward)
        self.actor_critic.train()
        final_iteration = self.current_learning_iteration + num_learning_iterations
        for iteration in range(self.current_learning_iteration, final_iteration):
            self._update_in_progress = True
            # Reward schedules use the true checkpoint-aware PPO iteration,
            # never an approximation based on environment transitions.
            if hasattr(self.env, "set_training_iteration"):
                self.env.set_training_iteration(iteration)
            # Actor progress can bypass the rejection ramp without changing force exposure.
            # Freeze p throughout collection and its associated PPO update.
            curriculum = self.env._staged_force_curriculum
            self.alg.rejection_progress = getattr(curriculum, "actor_progress", getattr(curriculum, "beta", 0.))
            if self.enable_additional_diagnostics and hasattr(self.actor_critic, "begin_rollout_diagnostics"):
                self.actor_critic.begin_rollout_diagnostics()
            if self.enable_additional_diagnostics and hasattr(self.env, "begin_rollout_diagnostics"):
                self.env.begin_rollout_diagnostics()
            rollout_timer = (
                RolloutPhaseTimer(self.device)
                if self.enable_additional_diagnostics else None
            )
            self.env._rollout_phase_timer = rollout_timer
            completed_episodes = []
            collection_start = time.perf_counter()
            # Rollout collection never needs autograd. Cover simulation,
            # observation/reward construction, and storage copies as well as
            # policy inference, matching the optimized UniFP/Pact-pos path.
            with torch.inference_mode():
                for _ in range(self.steps):
                    policy_start = rollout_timer.start("policy") if rollout_timer is not None else None
                    actions = self.alg.act(obs, privileged, history, explicit)
                    if self.alg.cfg.get('reconstruction_balance_enabled',False) or self.alg.cfg.get('reconstruction_cartesian_enabled',False):
                        sampler=getattr(self.env,'interactions',None)
                        if hasattr(sampler,'transient'):
                            # Same current-state timestamp as explicit_labels, before force resampling.
                            self.alg.transition.reconstruction_onset=(sampler.transient.any(-1)|sampler.base_transient)[:,None].clone()
                    observe_pact_rejection_quality(self.env, self.actor_critic.last_context)
                    if hasattr(self.env,'observe_pact_estimates'):
                        self.env.observe_pact_estimates(self.actor_critic.last_context)
                    delay = (self.env.action_delay if self.env.cfg.domain_rand.randomize_ctrl_delay
                             else torch.zeros(self.env.num_envs, device=self.device, dtype=torch.long))
                    self.alg.transition.physics_source = self.action_replay.push(self.alg.transition, delay)
                    # Capture x_t after policy inference but before simulator
                    # integration. The tensor is copied into rollout storage.
                    rollout_initial_state = (
                        self.env.get_pact_rollout_initial_state().detach().to(self.device).clone()
                    )
                    if self.alg.bard_auxiliary:
                        # Deployment-available nominal command, not a future measured torque.
                        nominal = self.alg._coupled_torque(actions.clamp(
                            -self.env.cfg.normalization.clip_actions, self.env.cfg.normalization.clip_actions),
                            self.env.get_pact_dynamics_state().to(self.device))
                        limit = self.env.simulator.torque_limits.to(self.device) * 1.1
                        self.alg.transition.nominal_torque = nominal.clamp(-limit, limit).detach().clone()
                    if rollout_timer is not None:
                        rollout_timer.stop("policy", policy_start)
                    if self.enable_additional_diagnostics and hasattr(self.actor_critic, "record_rollout_diagnostics"):
                        self.actor_critic.record_rollout_diagnostics(
                            actions, self.env.cfg.normalization.clip_actions
                        )
                    from rsl_rl.algorithms.b1z1_actor_physics import capture
                    capture(self)
                    # Geometry at state_t, before integration or terminal reset;
                    # free-couple labels are shifted only inside the PINN paths.
                    from rsl_rl.algorithms.b1z1_wrench import application_lever
                    if self.alg.bard_auxiliary or self.alg.transition.actor_physics is not None:
                        lever = application_lever(self.env.simulator).to(self.device)
                        self.alg.transition.torso_lever_world = lever
                        if self.alg.transition.actor_physics is not None:
                            self.alg.transition.actor_physics["torso_lever_world"] = lever
                    next_obs, next_privileged, next_history, next_explicit, reward, dones, infos, _ = self.env.step(actions)
                    from legged_gym.envs.b1z1.compliance_task import attach_transition
                    attach_transition(self.alg,self.env)
                    self.action_replay.reset(dones)
                    # B1Z1 has no QP: bounded commanded total torque is nominal.
                    # Capture the final substep command paired with the next GRF.
                    if self.alg.bard_auxiliary:
                        self.alg.transition.interval_torque = self.env.simulator.interval_executed_torque.detach().to(self.device).clone()
                        displacement = self.env.simulator.base_pos.to(self.device) - rollout_initial_state[:, :3]
                        expected = rollout_initial_state[:, 26:29] * self.env.dt
                        self.alg.transition.physics_invalid = ((displacement - expected).norm(dim=-1) > 0.5).float().unsqueeze(-1)
                    else:
                        self.alg.transition.nominal_torque = self.env.simulator.executed_torques.detach().to(self.device).clone()
                    storage_start = rollout_timer.start("transition_storage") if rollout_timer is not None else None
                    next_obs, next_privileged, next_history, next_explicit, reward, dones = (
                        value.to(self.device) for value in (next_obs, next_privileged, next_history, next_explicit, reward, dones)
                    )
                    dynamics_state = self.env.get_pact_dynamics_state().to(self.device)
                    next_target = next_privileged[:, -self.env.num_privileged_obs:][
                        :, :self.env.cfg.env.num_privileged_recon_obs].clone()
                    if self.alg.bard_auxiliary:
                        from legged_gym.envs.go2.go2_hard_pact.transition import _world_to_yaw_local
                        grf = self.env.simulator.bard_interval_grf.to(self.device)
                        dynamics_state[:, 76:88] = grf
                        quat = dynamics_state[:, None, 3:7].expand(-1, 4, -1).reshape(-1, 4)
                        local = _world_to_yaw_local(grf.reshape(-1, 3), quat).reshape(-1, 12)
                        force_start = self.env.cfg.env.privileged_force_start
                        next_target[:, force_start:force_start+12] = local * self.env.obs_scales.grf
                    self.alg.process_env_step(
                        # Preserve the complete transition-aligned 180-D packet:
                        # unlike PACT-pos, the active PINN consumes its floating
                        # base, force, velocity, and inertial-randomization data.
                        reward, dones, infos,
                        # The final stacked frame is [state, terrain heights].
                        # Store only state as the next-frame decoder target.
                        next_target,
                        dynamics_state,
                        rollout_initial_state,
                    )
                    running_reward += reward.view(-1, 1)
                    running_length += 1
                    done_ids = dones.nonzero(as_tuple=False).view(-1)
                    if len(done_ids):
                        completed_episodes.append(torch.stack((running_reward[done_ids, 0],
                                                               running_length[done_ids, 0]), -1))
                        running_reward[done_ids] = 0
                        running_length[done_ids] = 0
                    if "episode" in infos:
                        ep_infos.append(infos["episode"])
                    obs, history, privileged, explicit = next_obs, next_history, next_privileged, next_explicit
                    if rollout_timer is not None:
                        rollout_timer.stop("transition_storage", storage_start)
                self._flush_completed_episodes(completed_episodes, rewards, lengths)
                rollout_timing_metrics = rollout_timer.finish() if rollout_timer is not None else {}
                self.env._rollout_phase_timer = None
                collection_time = (
                    rollout_timing_metrics["Perf/Rollout/total_collection_ms"] / 1000.0
                    if rollout_timer is not None else time.perf_counter() - collection_start
                )
                # Bootstrap values are rollout targets and the final privileged
                # observation was assembled under this inference guard.
                self.alg.compute_returns(privileged)
                policy_diagnostics = (
                    self.actor_critic.get_rollout_diagnostics()
                    if self.enable_additional_diagnostics and hasattr(self.actor_critic, "get_rollout_diagnostics") else {}
                )
                environment_diagnostics = (
                    self.env.get_rollout_diagnostics()
                    if self.enable_additional_diagnostics and hasattr(self.env, "get_rollout_diagnostics") else {}
                )
            update_start = time.perf_counter()
            metrics = self.alg.update(iteration)
            learning_time = time.perf_counter() - update_start
            if ep_infos and self.use_adaptive_entropy:
                self.alg.update_adaptive_entropy_coef({
                    "lin_vel_tracking": self._episode_metric_max(ep_infos, "rew_tracking_lin_vel_force_world"),
                    "ang_vel_tracking": self._episode_metric_max(ep_infos, "rew_tracking_ang_vel"),
                    "terrain_level": terrain_entropy_progress(
                        self.env.cfg.terrain,
                        self._episode_metric_max(ep_infos, "terrain_level", "terrain_level_mean"),
                        self.alg.ent_terrain_threshold),
                })
            if getattr(self.env, "use_reward_curriculum", False):
                self.env.step_reward_curriculum(iteration)
            self._step_domain_randomization_curriculum(iteration, ep_infos)
            metrics.update(update_force_curriculum_from_rollout(
                self.env,
                iteration,
                ep_infos,
                statistics.mean(lengths) if lengths else None,
            ))
            metrics.update(policy_diagnostics)
            metrics.update(environment_diagnostics)
            metrics.update(rollout_timing_metrics)
            if self.enable_additional_diagnostics:
                self._validate_diagnostics(metrics)
            self._log(
                iteration, final_iteration,
                metrics, collection_time, learning_time, rewards, lengths, ep_infos,
            )
            self._update_in_progress = False
            self.current_learning_iteration = iteration + 1
            if hasattr(self, "on_update_complete"):
                self.on_update_complete(self.current_learning_iteration)
            if self.log_dir and iteration % self.save_interval == 0:
                # Store the next PPO iteration so resumed schedules continue
                # from the first iteration that has not yet been completed.
                self.save(os.path.join(self.log_dir, f"model_{iteration}.pt"), iteration=iteration + 1)
            ep_infos.clear()
        self.current_learning_iteration = final_iteration
        if hasattr(self.env, "set_training_iteration"):
            self.env.set_training_iteration(self.current_learning_iteration)
        if self.log_dir:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))
        if self.dynamics is not None:
            self.dynamics.close()

    @staticmethod
    def _episode_metric_max(ep_infos, *names):
        """Reduce vectorized episode summaries to the best completed episode."""
        values = []
        for info in ep_infos:
            name = next((candidate for candidate in names if candidate in info), None)
            if name is not None:
                values.append(torch.as_tensor(info[name]).float().mean().item())
        return max(values, default=0.0)

    def _step_domain_randomization_curriculum(self, iteration, ep_infos):
        """Mirror UniFP's reward-driven simulator domain-randomization update."""
        simulator = self.env.simulator
        if not getattr(simulator, "use_domainrand_curriculum", False):
            return
        has_tracking = any("rew_tracking_lin_vel_force_world" in info for info in ep_infos)
        tracking = self._episode_metric_max(ep_infos, "rew_tracking_lin_vel_force_world") if has_tracking else None
        if tracking is not None:
            simulator._step_domian_rand(iteration, tracking)
        if self.writer is not None:
            reward_ema = simulator.domain_rand_reward_ema
            self.writer.add_scalar("Values/domain_rand_reward_ema", reward_ema if reward_ema is not None else 0.0, iteration)
            self.writer.add_scalar("Values/required_reward", simulator.required_reward, iteration)
            self.writer.add_scalar("Values/domain_rand_joint_dynamics_progress", simulator.domain_rand_joint_dynamics_progress, iteration)
            self.writer.add_scalar("Values/domain_rand_mass_com_progress", simulator.domain_rand_mass_com_progress, iteration)
            self.writer.add_scalar("Values/domain_rand_disturbance_progress", simulator.domain_rand_disturbance_progress, iteration)

    @staticmethod
    def _validate_diagnostics(metrics):
        """Match UniFP's finite-value and bounded-fraction checks."""
        bounded_tokens = (
            "fraction", "contact_match", "contact_duty",
            "clearance_success", "diagonal_contact_agreement",
        )
        for name, value in metrics.items():
            value = float(value)
            if not math.isfinite(value):
                raise RuntimeError(f"nonfinite diagnostic {name}: {value}")
            if any(token in name for token in bounded_tokens) and not 0.0 <= value <= 1.0:
                raise RuntimeError(f"bounded diagnostic {name} outside [0, 1]: {value}")

    def _log(self, iteration, total_iterations, metrics, collection_time, learning_time, rewards, lengths, ep_infos):
        """Print the shared PACT/UniFP training panel plus B1Z1 diagnostics."""
        self.total_timesteps += self.steps * self.env.num_envs
        iteration_time = collection_time + learning_time
        self.total_time += iteration_time
        fps = self.steps * self.env.num_envs / max(iteration_time, 1e-6)
        position_std = self.actor_critic.std[:self.env.num_actions].mean().item()
        torque_std = (self.actor_critic.std[self.env.num_actions:].mean().item()
                      if self.actor_critic.action_mode == "coupled" else 0.0)
        mean_reward = statistics.mean(rewards) if rewards else None
        mean_length = statistics.mean(lengths) if lengths else None

        if self.writer:
            log_tradeoff_curriculum(self.writer, self.env, iteration)
            for name, value in metrics.items():
                if "/" in name:
                    self.writer.add_scalar(name, value, iteration)
                else:
                    group = "PPO" if name.startswith(("pre_update_", "lr_")) else "Loss"
                    self.writer.add_scalar(f"{group}/{name}", value, iteration)
            self.writer.add_scalar("Policy/position_noise_std", position_std, iteration)
            self.writer.add_scalar("Policy/torque_noise_std", torque_std, iteration)
            self.writer.add_scalar("Policy/mean_noise_std", self.actor_critic.std.mean(), iteration)
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
            self.writer.add_scalar("Values/entropy", self.alg.current_entropy_coef, iteration)
            self.writer.add_scalar("Perf/total_fps", fps, iteration)
            self.writer.add_scalar("Perf/collection time", collection_time, iteration)
            self.writer.add_scalar("Perf/learning_time", learning_time, iteration)
            if hasattr(self.env, "get_gait_guidance_multipliers"):
                for name, multiplier in self.env.get_gait_guidance_multipliers().items():
                    self.writer.add_scalar(f"Values/gait_guidance_{name}_multiplier", multiplier, iteration)
            if mean_reward is not None: self.writer.add_scalar("Train/mean_reward", mean_reward, iteration)
            if mean_length is not None: self.writer.add_scalar("Train/mean_episode_length", mean_length, iteration)
            if mean_reward is not None: self.writer.add_scalar("Train/mean_reward/time", mean_reward, self.total_time)
            if mean_length is not None: self.writer.add_scalar("Train/mean_episode_length/time", mean_length, self.total_time)
            if ep_infos:
                for key in ep_infos[0]:
                    values = [torch.as_tensor(info[key], device=self.device).float().mean() for info in ep_infos if key in info]
                    if values:
                        self.writer.add_scalar(f"Episode/{key}", torch.stack(values).mean(), iteration)

        width, pad = 80, 35
        header = f" \033[1m Learning iteration {iteration}/{total_iterations} \033[0m "
        lines = [
            "#" * width, header.center(width), "",
            f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collection_time:.3f}s, learning {learning_time:.3f}s)",
            f"{'PINN loss:':>{pad}} {metrics['pinn']:.4f}",
            f"{'Inverse-dynamics PINN:':>{pad}} {metrics['pinn_inverse_dynamics']:.4f}",
            f"{'BARD rollout PINN:':>{pad}} {metrics['pinn_rollout']:.4f}",
            f"{'Value function loss:':>{pad}} {metrics['value']:.4f}",
            f"{'Surrogate loss:':>{pad}} {metrics['surrogate']:.4f}",
            f"{'FiLM identity loss:':>{pad}} {metrics['film_identity']:.4f}",
            f"{'Base velocity loss:':>{pad}} {metrics['base_velo']:.4f}",
            f"{'EE position loss:':>{pad}} {metrics['ee_position']:.4f}",
            f"{'Base wrench loss:':>{pad}} {metrics['base_wrench']:.4f}",
            f"{'EE force loss:':>{pad}} {metrics['ee_force']:.4f}",
            f"{'Foot-contact BCE loss:':>{pad}} {metrics['foot_contact']:.4f}",
            f"{'Foot-height loss:':>{pad}} {metrics['foot_height']:.4f}",
            f"{'Privileged reconstruction loss:':>{pad}} {metrics['privileged_decoder']:.4f}",
            f"{'Privileged force loss:':>{pad}} {metrics['privileged_force']:.4f}",
            f"{'Raw KL divergence:':>{pad}} {metrics['kl_raw']:.4f}",
            f"{'Position action noise std:':>{pad}} {position_std:.2f}",
            f"{'Torque action noise std:':>{pad}} {torque_std:.2f}",
            f"{'Entropy coefficient:':>{pad}} {self.alg.current_entropy_coef:.6f}",
            f"{'Privileged force gate:':>{pad}} {metrics['force_gate_active']:.0f}",
        ]
        if mean_reward is not None:
            lines.extend((f"{'Mean reward:':>{pad}} {mean_reward:.2f}", f"{'Mean episode length:':>{pad}} {mean_length:.2f}"))
        for key in (ep_infos[0] if ep_infos else {}):
            values = [torch.as_tensor(info[key], device=self.device).float().mean() for info in ep_infos if key in info]
            if values:
                lines.append(f"{f'Mean episode {key}:':>{pad}} {torch.stack(values).mean().item():.4f}")
        eta = self.total_time / max(iteration + 1, 1) * max(total_iterations - iteration, 0)
        lines.extend((
            "-" * width,
            f"{'Total timesteps:':>{pad}} {self.total_timesteps}",
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s",
            f"{'Total time:':>{pad}} {self.total_time:.2f}s",
            f"{'ETA:':>{pad}} {eta:.1f}s",
        ))
        print("\n".join(lines))

    def save(self, path, iteration=None):
        from rsl_rl.utils.b1z1_training_checkpoint import atomic_save
        atomic_save(self.checkpoint_payload(iteration), path)

    def checkpoint_payload(self, iteration=None):
        """Allow task metadata to join the payload before the one atomic write."""
        from rsl_rl.utils.b1z1_training_checkpoint import capture
        saved_iteration = self.current_learning_iteration if iteration is None else int(iteration)
        return {
            "training_state": capture(self, saved_iteration),
            "model_state_dict": self.actor_critic.state_dict(),
            "privileged_decoder_state_dict": self.privileged_decoder.state_dict(),
            "actor_optimizer": self.alg.actor_optimizer.optimizer.state_dict(),
            "auxiliary_optimizer": self.alg.auxiliary_optimizer.state_dict(),
            "decoder_optimizer": self.alg.decoder_optimizer.state_dict(),
            "optimizer_partition_version": 3,
            "iteration": saved_iteration, "force_ema": self.alg.force_ema,
            "force_gate_active": self.alg.force_gate_active, "force_gate_count": self.alg.force_gate_count,
            "force_metric_emas": self.alg.force_metric_emas,
            "force_blend_start_ema": self.alg.force_blend_start_ema,
            "entropy_coef": self.alg.current_entropy_coef,
            "kl_controller_state": self.alg.kl_controller.state_dict(),
            "force_curriculum_state": staged_force_curriculum_state_dict(self.env),
            "domain_rand_curriculum_state": domain_rand_state(self.env.simulator),
        }

    def load(self, path, load_optimizer=True):
        """Restore learned heads and the privileged-force reliability gate."""
        from copy import deepcopy
        from rsl_rl.utils.b1z1_training_checkpoint import validate, restore_progress
        # Full training files include Python/NumPy RNG state: trusted files only.
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint.get('training_state')
        if load_optimizer and state is not None:
            validate(self, checkpoint)
        elif load_optimizer:
            warnings.warn('Legacy partial checkpoint: RNG, learning-rate/PINN state and complete '
                          'curriculum/progress counters are unavailable; this is not full continuation.', RuntimeWarning)
        if not load_optimizer:
            self.actor_critic.load_state_dict(checkpoint['model_state_dict'])
            self.privileged_decoder.load_state_dict(checkpoint['privileged_decoder_state_dict'])
            return 0  # Explicit weights-only initialization leaves all learning progress fresh.
        load_domain_rand_state(self.env.simulator, checkpoint.get("domain_rand_curriculum_state"))
        self.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        self.privileged_decoder.load_state_dict(checkpoint["privileged_decoder_state_dict"])
        if load_optimizer:
            from rsl_rl.algorithms.b1z1_bard_pinn import restore_optimizers
            restore_optimizers(self.alg, checkpoint)
        self.current_learning_iteration = checkpoint.get("iteration", 0)
        if hasattr(self.env, "set_training_iteration"):
            self.env.set_training_iteration(self.current_learning_iteration)
        load_staged_force_curriculum_state_dict(
            self.env, checkpoint.get("force_curriculum_state")
        )
        self.alg.force_ema = checkpoint.get("force_ema")
        self.alg.force_gate_active = checkpoint.get("force_gate_active", False)
        self.alg.force_gate_count = checkpoint.get("force_gate_count", 0)
        self.alg.force_metric_emas.update(checkpoint.get("force_metric_emas", {}))
        self.alg.force_blend_start_ema = checkpoint.get(
            "force_blend_start_ema", self.alg.force_ema
        )
        self.alg.current_entropy_coef = checkpoint.get("entropy_coef", self.alg.current_entropy_coef)
        self.alg.kl_controller.load_state_dict(checkpoint.get("kl_controller_state"))
        if state is not None:
            for name, value in state['adaptive'].items(): setattr(self.alg, name, deepcopy(value))
            self.total_timesteps, self.total_time = state['total_timesteps'], state['total_time']
            self._completed_rewards = state['completed_rewards']
            self._completed_lengths = state['completed_lengths']
            restore_progress(self, state['progress'])
            self._resume_state = state
            self._resume_force_state = deepcopy(checkpoint.get('force_curriculum_state'))
            self._resume_domain_state = deepcopy(checkpoint.get('domain_rand_curriculum_state'))
        return checkpoint.get("iteration", 0)

    def get_inference_policy(self, device=None):
        self.actor_critic.eval()
        if device: self.actor_critic.to(device)
        return self.actor_critic.act_inference

    def __del__(self):
        # Handles interrupted runs before learn() reaches its normal shutdown.
        dynamics = getattr(self, "dynamics", None)
        if dynamics is not None:
            dynamics.close()
