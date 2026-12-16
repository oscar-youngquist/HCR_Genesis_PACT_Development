# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import math
import time
import os
from collections import deque
import statistics
import platform
import subprocess
import json
from importlib import metadata as importlib_metadata
import numpy as np

from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import PPO_PACT, PPO_HardPACT
from rsl_rl.modules import ActorCritic_PACT, ActorCritic_HardPACT, ContextDecoder
from rsl_rl.env import VecEnv
from rsl_rl.utils import pretty_print_module
from legged_gym.envs.go2.go2_hard_pact.deployment import (
    RECONSTRUCTION_DIM,
    RECONSTRUCTION_INDICES,
    build_deployment_contract,
    calculate_physics_head_gains,
    write_deployment_contract_once,
)
from legged_gym.envs.go2.go2_hard_pact.ablations import resolve_hard_pact_features
from rsl_rl.hard_pact_logging import log_hard_pact_policy_std, active_hard_pact_losses, compact_hard_pact_metrics
from rsl_rl.hard_pact_episode_logging import log_hard_pact_episodes



# ---------------- 4090 / Ada Lovelace performance knobs ----------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

class OnPolicyRunnerPACT:

    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):
        self.cfg=train_cfg["runner"]
        self.train_cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        # Preserve legacy PACT's historical anomaly checking. HardPACT opts
        # out explicitly because it synchronizes every backward operation and
        # is unsuitable for normal throughput measurements/training.
        torch.autograd.set_detect_anomaly(bool(
            self.alg_cfg.get(
                "detect_anomaly",
                self.cfg.get("algorithm_class_name") != "PPO_HardPACT",
            )
        ))
        
        self.device = device
        self.env = env
        
        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs 
        else:
            num_critic_obs = self.env.num_obs
        
        # check if we are using a history of critic observations
        if self.env.num_crit_obs_stack is not None:
            num_critic_obs *= self.env.num_crit_obs_stack

        actor_critic_class = eval(self.cfg["policy_class_name"]) # ActorCritic
        self.is_hard_pact = actor_critic_class is ActorCritic_HardPACT
        gain_spec = None
        actor_extra_kwargs = {}
        reconstruction_indices = None
        reconstruction_dim = self.env.num_privileged_obs
        if self.is_hard_pact:
            if self.alg_cfg.get("ppo_qp_sampling_seed") is None:
                # Stateless epoch partitioning derives from the run seed and
                # iteration, so resumed runs need no additional RNG payload.
                self.alg_cfg["ppo_qp_sampling_seed"] = int(
                    self.train_cfg.get("seed", 1)
                )
            self.hard_pact_features = resolve_hard_pact_features(
                self.alg_cfg.get("ablation_variant"),
                inverse_enabled=self.alg_cfg.get("bard_inverse_enabled", True),
                rollout_enabled=self.alg_cfg.get("bard_rollout_enabled", True),
            )
            gain_spec = calculate_physics_head_gains(self.env.cfg)
            from rsl_rl.modules.hard_pact_physics import GRFSwingConfig
            actor_extra_kwargs = {
                "min_noise_std": self.policy_cfg.get("min_noise_std", 0.20),
                "small_torque_head_init": self.policy_cfg.get("small_torque_head_init", True),
                "max_noise_std": self.policy_cfg.get("max_noise_std", 5.0),
                "cenet_explicit_layers": self.policy_cfg["cenet_explicit_layers"],
                "cenet_explicit_head_layers": self.policy_cfg.get("cenet_explicit_head_layers"),
                "grf_decoder_layers": self.policy_cfg["grf_decoder_layers"],
                "wrench_decoder_layers": self.policy_cfg["wrench_decoder_layers"],
                "grf_scale_n": gain_spec.grf_scale_n,
                "height_label_mode": getattr(self.env.cfg.deployment_physics,'height_label_mode','uniform'),
                "height_label_sigma_m": getattr(self.env.cfg.deployment_physics,'height_label_sigma_m',.20),
                "wrench_scale": gain_spec.wrench_scale_n_nm,
                "wrench_qp_clip": gain_spec.wrench_qp_clip_n_nm,
                "grf_swing": GRFSwingConfig.from_task(self.env.cfg),
                "contact_epsilon": self.policy_cfg["contact_epsilon"],
                "ablation_features": self.hard_pact_features,
            }
            reconstruction_indices = RECONSTRUCTION_INDICES
            reconstruction_dim = RECONSTRUCTION_DIM
        
        cenet_input_dim = self.env.num_obs * self.env.num_obs_hist

        actor_critic: ActorCritic_PACT = actor_critic_class(self.env.num_obs,
                                                               num_critic_obs,
                                                               self.env.num_actions,
                                                               self.policy_cfg["actor_layers"],
                                                               self.policy_cfg["critic_layers"],
                                                               cenet_input_dim,
                                                               self.policy_cfg["cenet_enc_latent_dim"],
                                                               self.policy_cfg["cenet_velo_dim"],
                                                               self.policy_cfg["cenet_enc_layers"],
                                                               self.policy_cfg["activation"],
                                                               self.policy_cfg["init_noise_std"],
                                                               **actor_extra_kwargs).to(self.device)
                
        decoder = ContextDecoder(self.policy_cfg["cenet_dec_input_dim"],
                                 self.policy_cfg["cenet_dec_layers"],
                                 self.policy_cfg["cenet_dec_out_dim"]
                                 ).to(self.device)
        
        # decoder = torch.compile(decoder)

        # print("Created Parallel Actor-Critic Model. Parameter Count: ", np.sum(p.numel() for p in actor_critic.parameters() if p.requires_grad))
        # print("\t Actor Trunk Parameter Count: ", np.sum(p.numel() for p in actor_critic.act_trunk.parameters() if p.requires_grad))
        # print("\t Encoder Parameter Count: ", np.sum(p.numel() for p in actor_critic.context_encoder.parameters() if p.requires_grad))
        # print("\t Critic Parameter Count: ", np.sum(p.numel() for p in actor_critic.critic.parameters() if p.requires_grad))
        # print("\t Decoder Parameter Count: ", np.sum(p.numel() for p in decoder.parameters() if p.requires_grad))
        # print(actor_critic)
        # print(decoder)

        self.console_debug = bool(self.cfg.get("console_debug", False))
        self.console_iteration = bool(self.cfg.get("console_iteration", True))
        self.console_model_summary = bool(
            self.cfg.get("console_model_summary", not self.is_hard_pact)
        )
        self.console_reward_terms = bool(
            self.cfg.get("console_reward_terms", not self.is_hard_pact)
        )
        self.console_detailed_losses = bool(
            self.cfg.get("console_detailed_losses", not self.is_hard_pact)
        )
        self.console_pinn_timing = bool(
            self.cfg.get("console_pinn_timing", True)
        )
        self.console_qp_timing = bool(
            self.cfg.get("console_qp_timing", True)
        )
        if self.console_model_summary:
            print("Created Parallel Actor-Critic Model")
            pretty_print_module(actor_critic)
            pretty_print_module(decoder)

        self._init_entropy_coef = self.alg_cfg["entropy_coef"]
        self.use_adaptive_entropy = self.alg_cfg["use_adaptive_entropy"]


        alg_class = eval(self.cfg["algorithm_class_name"]) # PPO
                
        self.alg: PPO_PACT = alg_class(actor_critic, decoder, self.env.num_privileged_obs,
                                       pinn_lambda=self.policy_cfg["pinn_loss_weight"], 
                                       pinn_warmup=self.policy_cfg["pinn_warmup"], 
                                       pinn_init_steps=self.policy_cfg["pinn_init_steps"],
                                       reconstruction_indices=reconstruction_indices,
                                       device=self.device, **self.alg_cfg)
        
        profile = getattr(self.env.cfg.domain_rand, 'joint_dynamics_profile', None)
        if self.is_hard_pact and profile is not None:
            # Raw transition fields are compact family values. Only the optional
            # realized-physics (BARD) cache expands them to canonical joint order;
            # deployment/QP mechanics and objectives remain unchanged.
            self.alg.actual_joint_parameter_family_indices = (
                self.env.simulator._joint_family_indices.to(self.device))
            self.alg.actual_joint_stiffness_reference = profile['stiffness_reference_rad']

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.env.num_obs], [self.env.num_crit_obs_stack*self.env.num_privileged_obs], \
                              [reconstruction_dim], [self.env.num_obs_hist*self.env.num_obs], \
                              [getattr(actor_critic, "num_policy_actions", 2*self.env.num_actions)], [self.env.num_exp_labels], [self.cfg["grf_dim"]], [self.env.wb_dim])
        if self.is_hard_pact:
            self.env._action_replay_required = not self.alg.compact_coupled_ppo
            delay_range = self.env.cfg.domain_rand.ctrl_delay_step_range
            self.env._actor_fk_enabled = self.alg.actor_regularizers.lambda_fk > 0
            if not self.alg.compact_coupled_ppo:
                self.alg.storage.configure_action_replay(int(delay_range[1]))
            # Limits are backend properties, not learned transition data.
            # Bind them once so PPO minibatches carry only the previous torque
            # needed by the rate constraint, minimizing persistent GPU memory.
            # One configured rate for QP, deployment, and execution without QP.
            from dataclasses import replace
            self.alg.qp_config = replace(self.alg.qp_config,
                torque_rate_limit_nm_s=self.env.cfg.control.torque_rate_limit_nm_s,
                height_target=(self.env.cfg.rewards.base_height_target if self.alg.qp_config.height_target is None else self.alg.qp_config.height_target),
                height_velocity_obs_scale=self.env.cfg.normalization.obs_scales.lin_vel)
            self.alg_cfg["hard_pact_qp"]["torque_rate_limit_nm_s"] = self.alg.qp_config.torque_rate_limit_nm_s
            for key in ('height_target','height_velocity_obs_scale'):
                self.alg_cfg['hard_pact_qp'][key] = getattr(self.alg.qp_config,key)
            for key in ("lambda_qp_velocity_xy", "lambda_qp_velocity_yaw"):
                self.alg_cfg[key] = getattr(self.alg,key)
            if self.hard_pact_features.execution_qp:
                simulator = self.env.simulator
                self.alg.configure_hard_pact_qp(
                    simulator.torque_limits,
                    simulator.dof_pos_limits_hard,
                    simulator.dof_vel_limits,
                )
                # Reuse the same BARD model and qpth layer for rollout and PPO;
                # duplicating either would waste substantial GPU memory.
                self.env.configure_hard_pact_substep_qp(
                    self.alg.actor_critic,
                    self.alg.physics_dynamics,
                    self.alg.hard_pact_qp,
                )

        if self.policy_cfg.get("pretrained_path"):
            self._load_pretrained_model()

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        if gain_spec is not None:
            self.deployment_contract = build_deployment_contract(
                self.env.cfg, self.alg.actor_critic, gain_spec
            )
            qp_mode = self.alg.qp_config.qp_update_mode
            from legged_gym.envs.go2.go2_hard_pact.deployment import qp_update_contract
            self.deployment_contract["qp_update"] = qp_update_contract(
                qp_mode, int(self.env.cfg.control.decimation),
                self.alg.qp_config.warmup_iterations,
                qp_config=self.alg.qp_config,
                clip_torque_rate_without_qp=self.env.cfg.control.clip_torque_rate_without_qp,
            )
            if self.alg.hard_pact_qp is not None:
                qp = self.alg.hard_pact_qp
                self.deployment_contract["qp_update"]["physical_joint_limits"] = {
                    name: getattr(qp, name).detach().cpu().tolist()
                    for name in ("torque_limits", "position_lower", "position_upper", "velocity_limits")
                }
            write_deployment_contract_once(self.log_dir, self.deployment_contract)

        self.env.create_async_pino_workers()

        _, _ = self.env.reset()

    # function to load a boot-strap initial model and reset the std
    def _load_pretrained_model(self):
        pretrained_path = self.policy_cfg["pretrained_path"]
        print("Loading boot-strapping model from - ", pretrained_path)
        loaded_dict = (torch.load(pretrained_path, weights_only=False) if self.is_hard_pact
                       else torch.load(pretrained_path))
        # Load the pretrained action-network and encoder
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        # Load the pretrained decoder network
        self.alg.decoder.load_state_dict(loaded_dict['decoder_state_dict'])


    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.is_hard_pact:
            self.env._cache_qp_replay_mechanics = bool(
                self.alg.qp_config.cache_rollout_qp_mechanics
                and self.alg.hard_pact_features.projection_metric)
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            self._log_hard_pact_run_metadata()

        if init_at_random_ep_len and not (self.is_hard_pact and getattr(self, '_training_progress_restored', False)):
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
            
        # self.alg.actor_critic.std.data.fill_(self.policy_cfg["init_noise_std"]*0.45)
        
        obs,obs_hist,privileged_obs,exp_labels = self.env.get_observations()

        if self.env.use_reward_curriculum and not (self.is_hard_pact and getattr(self,'_training_progress_restored',False)):
            self.env.step_reward_curriculum(self.current_learning_iteration if self.is_hard_pact else 0)
        
        critic_obs = privileged_obs if privileged_obs is not None else obs
        
        obs, critic_obs, obs_hist, exp_labels = obs.to(self.device), critic_obs.to(self.device),obs_hist.to(self.device), exp_labels.to(self.device)
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            if self.is_hard_pact: self._checkpoint_update_in_progress = True
            qp_profile = None
            if self.is_hard_pact:
                if hasattr(self.env, "begin_finetune_iteration"):
                    for key, value in self.env.begin_finetune_iteration(it).items():
                        if self.writer is not None: self.writer.add_scalar(key, value, it)
                self.env._terrain_curriculum_iteration = it
                self._set_hard_pact_qp_iteration(it)
                self.env.begin_command_curriculum_iteration()
                if self.alg.hard_pact_qp is not None:
                    self.alg.hard_pact_qp.begin_iteration_diagnostics("rollout")
                    qp_profile = self.alg.hard_pact_qp.profiles["rollout"]
                    qp_collection_token = qp_profile.begin(obs)
            if self.is_hard_pact and self.alg.profile_bard_timing and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            start = time.time()
            self._rollout_disturbance_active_sum = torch.zeros(
                (), device=self.device
            )
            self._rollout_disturbance_metric_count = 0
            intervention = getattr(getattr(self, 'qp_curriculum', None), 'intervention', None)
            disturbance_sequence = getattr(getattr(self.env, 'domain_rand_curriculum', None), 'sequence', None)
            collect_failures = intervention is not None or disturbance_sequence is not None
            if collect_failures:
                intervention_failures = torch.zeros((), device=self.device)
                intervention_exposure = 0.
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    # extract previous observations (obs_{t-1}) BEFORE running env.step()
                    #     as env.step() takes the obs_t (used below to get a_t) and sets obs_{t-1} = obs_t before computing obs_{t+1}
                    #     NOTE - tracking the last obs across episode resets is handled in the env class
                    if self.alg.storage.prev_obs is None:
                        prev_obs = prev_obs_hist = pprev_obs = pprev_obs_hist = None
                    else:
                        prev_obs, prev_obs_hist, pprev_obs, pprev_obs_hist = self.env.get_prev_obs()
                        prev_obs, prev_obs_hist = prev_obs.to(self.device), prev_obs_hist.to(self.device)
                        pprev_obs, pprev_obs_hist = pprev_obs.to(self.device), pprev_obs_hist.to(self.device)


                    # Call the algorithms act() method to store current transition data and predict actions
                    with torch.inference_mode(), torch.amp.autocast(
                        device_type="cuda", dtype=torch.bfloat16
                    ):
                        actions = self.alg.act(obs, critic_obs, obs_hist, prev_obs, prev_obs_hist, pprev_obs, pprev_obs_hist) # obs_t, (obs_t-1)
                         
                    # Submit the predicted action and extract the resulting state... 
                    # Snapshot before step/reset can mutate labels. Only these 12
                    # values are current-state targets; physics/reconstruction
                    # labels continue to describe the ensuing interval/state.
                    current_explicit = (self.env.explicit_labels_buf.detach().clone()
                                        if self.is_hard_pact else None)
                    obs, privileged_obs, obs_hist, exp_labels, rewards, dones, infos, grfs = self.env.step(actions)  # obs_t+1  (obs_t)
                    self._accumulate_rollout_qp_metrics(infos)
                    if collect_failures:
                        # Count each actual transition once, not reset summaries
                        # accumulated over a different logging interval.
                        timeouts = infos.get('time_outs', self.env.time_out_buf)
                        relocations = infos.get('reset_outs', self.env.non_failure_reset_buf)
                        intervention_failures.add_((dones.flatten().bool()
                            & ~timeouts.flatten().bool() & ~relocations.flatten().bool()).sum())
                        intervention_exposure += dones.numel() * self.env.dt
                    
                    # Create privileged obs
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    
                    # get the PINN specific data
                    if self.alg.storage.wb_contact_forces is None:
                        gt_forces = mass_mats = bias_vecs = torso_acc = None
                    else:
                        gt_forces, mass_mats, bias_vecs, torso_acc = self.env.get_pinn_wb_dynamics()
                        gt_forces = gt_forces.to(self.device)
                        if not self.is_hard_pact:
                            mass_mats = mass_mats.to(self.device)
                            bias_vecs = bias_vecs.to(self.device)
                            torso_acc = torso_acc.to(self.device)
                        else:
                            # HardPACT builds its own detached mechanics cache;
                            # these legacy rollout tensors must not be copied or
                            # transferred into storage.
                            mass_mats = bias_vecs = torso_acc = None

                    # move everything to the correct device
                    obs, critic_obs, obs_hist, exp_labels, rewards, dones, grfs = obs.to(self.device), critic_obs.to(self.device), \
                        obs_hist.to(self.device), exp_labels.to(self.device), rewards.to(self.device), dones.to(self.device), grfs.to(self.device)

                    # Log the labels associated with the context decoder as well as the typical stuff
                    # self.alg.process_env_step(rewards, dones, infos, grfs, obs, exp_labels, gt_forces, mass_mats, bias_vecs, torso_acc)
                    self.alg.process_env_step(rewards, dones, infos, grfs, critic_obs,
                                              current_explicit if self.is_hard_pact else exp_labels, gt_forces, mass_mats, bias_vecs, torso_acc)

                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                if self.is_hard_pact and self.alg.profile_bard_timing and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                stop = time.time()
                collection_time = stop - start
                if qp_profile is not None:
                    qp_profile.end("total_collection", qp_collection_token)
                    # Keep this timer in the rollout profile: update() clears
                    # the PPO diagnostics at entry, but this spans all PPO work.
                    qp_update_token = qp_profile.begin(obs)

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)
            
            mean_value_loss, mean_surrogate_loss, mean_autoenc_loss, mean_decoder_loss, mean_vel_loss, \
                    mean_recon_loss, mean_kld_loss, mean_pinn_loss \
                    = self.alg.update(self.env._get_pinn_actions, self.env._get_pinn_feedback, self.env.dt, it, self.env.simulator.default_dof_pos, self.env.obs_scales.dof_vel)
            if qp_profile is not None:
                qp_profile.end("total_update", qp_update_token)

            # self.env.step_tradeoff_curriculum()
            if self.console_debug:
                print("Avg - Curriculum Step: ", torch.mean(self.env.tradeoff_step_ctr).item())
                print("Max - self.feedforward_tau_weight: ", torch.max(self.env.simulator.feedforward_tau_weight).item())
                print("Min - self.feedforward_tau_weight: ", torch.min(self.env.simulator.feedforward_tau_weight).item())
                print("Avg - self.feedforward_tau_weight: ", torch.mean(self.env.simulator.feedforward_tau_weight).item())
                print("Max - self.feedback_tau_weight: ", torch.max(self.env.simulator.feedback_tau_weight).item())
                print("Min - self.feedback_tau_weight: ", torch.min(self.env.simulator.feedback_tau_weight).item())
                print("Avg - self.feedback_tau_weight: ", torch.mean(self.env.simulator.feedback_tau_weight).item())
            
            if self.is_hard_pact:
                self.env.finish_command_curriculum_iteration(it)
                locomotion_score, locomotion_count = self.env.locomotion_curriculum_performance()
                if self.writer is not None:
                    for key,value in getattr(self.env,"command_curriculum_metrics",{}).items():
                        self.writer.add_scalar("curriculum/commands/"+key,value,it)
            # Step the reward curriculum if we are doing that
            if self.env.use_reward_curriculum:
                self.env.step_reward_curriculum(it)
            
            # Step the domain randomization if approperiate
            if self.env.simulator.use_domainrand_curriculum and not self.is_hard_pact:
                # self.env.simulator._step_domian_rand(it)
                mean_tracking_lin_vel = None

                if not self.is_hard_pact and len(ep_infos) > 0 and "rew_tracking_lin_vel" in ep_infos[0]:
                    vals = []
                    for ep_info in ep_infos:
                        v = ep_info["rew_tracking_lin_vel"]
                        if not isinstance(v, torch.Tensor):
                            v = torch.tensor([v], device=self.device)
                        vals.append(v.float().mean().to(self.device))

                # mean_reward = statistics.mean(rewbuffer) if len(rewbuffer) > 0 else None
                if not self.is_hard_pact and len(ep_infos) > 0 and "rew_tracking_lin_vel" in ep_infos[0] and vals:
                    mean_tracking_lin_vel = torch.stack(vals).mean().item()
                self.env.simulator._step_domian_rand(it, mean_tracking_lin_vel)

                if self.env.simulator.domain_rand_reward_ema is not None:
                    self.writer.add_scalar('Values/domain_rand_reward_ema',self.env.simulator.domain_rand_reward_ema,it) 
                else:
                    self.writer.add_scalar('Values/domain_rand_reward_ema',0.0,it) 
                self.writer.add_scalar('Values/required_reward',self.env.simulator.required_reward,it) 
                self.writer.add_scalar('Values/domain_rand_joint_dynamics_progress',self.env.simulator.domain_rand_joint_dynamics_progress,it)
                self.writer.add_scalar('Values/domain_rand_mass_com_progress',self.env.simulator.domain_rand_mass_com_progress,it) 
                self.writer.add_scalar('Values/domain_rand_disturbance_progress',self.env.simulator.domain_rand_disturbance_progress,it) 
                    
                
            performance_metrics = {}
            if ep_infos and self.use_adaptive_entropy:
                lin_vel_tracking = 0.0
                ang_vel_tracking = 0.0
                terrain_level = 0
                
                for ep_info in ep_infos:
                    if 'rew_tracking_lin_vel' in ep_info:
                        lin_vel_tracking = max(lin_vel_tracking, ep_info['rew_tracking_lin_vel'])
                    if 'rew_tracking_ang_vel' in ep_info:
                        ang_vel_tracking = max(ang_vel_tracking, ep_info['rew_tracking_ang_vel'])
                    if 'terrain_level' in ep_info:
                        terrain_level = max(terrain_level, ep_info['terrain_level'])
                
                performance_metrics = {
                    'lin_vel_tracking': lin_vel_tracking,
                    'ang_vel_tracking': ang_vel_tracking,
                    'terrain_level': terrain_level
                }
            
                entropy = self.alg.update_adaptive_entropy_coef(performance_metrics)
                if self.console_debug:
                    print(entropy)
                self.writer.add_scalar('Values/entropy',entropy,it)

            # entropy_coef = self._init_entropy_coef
            # half_coef = self._init_entropy_coef * 0.5
            # tenth_coef = self._init_entropy_coef * 0.1
            # if it < 6500:
            #     entropy_coef = self._init_entropy_coef
            # elif it < 7500:
            #     alpha = (it - 6500) / 1000.0
            #     entropy_coef = tenth_coef + 0.5 * (self._init_entropy_coef - tenth_coef) * (1 + math.cos(math.pi * alpha))
            # else:
            #     entropy_coef = tenth_coef
            # print("entropy_coef - ", entropy_coef)
            # entropy_coef = max(entropy_coef, 0.00001)            
            # self.alg.set_entropy_coef(entropy_coef)


            # if self.env.cfg.rewards.only_positive_rewards and it > 1000:
            #     self.env.cfg.rewards.only_positive_rewards = False
            
            if self.is_hard_pact and self.alg.profile_bard_timing and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            stop = time.time()
            learn_time = stop - start
            failure_count = intervention_failures.item() if collect_failures else None
            if self.is_hard_pact and hasattr(self, "qp_curriculum"):
                self.qp_curriculum.finish(it, locomotion_score, locomotion_count)
                if intervention is not None:
                    intervention.finish(it, locomotion_score, locomotion_count,
                                        failure_count, intervention_exposure)
                    if self.writer is not None:
                        for key, value in intervention.metrics().items():
                            self.writer.add_scalar('curriculum/intervention/'+key, value, it)
                if self.writer is not None:
                    for key, value in self.qp_curriculum.metrics().items():
                        self.writer.add_scalar("curriculum/qp/"+key, value, it)
            if self.is_hard_pact and self.env.simulator.use_domainrand_curriculum:
                if disturbance_sequence is not None or locomotion_score is not None:
                    self.env.step_domain_rand_curriculum(it, locomotion_score,
                        qp_complete=self._disturbance_qp_complete(it), tracking_count=locomotion_count,
                        failures=failure_count, exposure=intervention_exposure if collect_failures else None)
                cfg = self.alg.qp_config
                interval = max(1, cfg.tensorboard_diagnostics_interval)
                if self.writer is not None and cfg.tensorboard_diagnostics_enabled and it % interval == 0:
                    curriculum = self.env.domain_rand_curriculum
                    metrics = {} if disturbance_sequence is None else disturbance_sequence.metrics(it)
                    metrics.update(progress=curriculum.progress['disturbance'], tracking_ema=curriculum.reward_ema)
                    metrics['phase'] = (*curriculum.phases, 'complete').index(curriculum.phase)
                    for axis in 'xyz':
                        low, high = curriculum.effective_ranges()['base_com_'+axis]
                        metrics['com_'+axis+'_min_m'], metrics['com_'+axis+'_max_m'] = low, high
                    for key, value in metrics.items():
                        if value is not None:
                            self.writer.add_scalar('curriculum/disturbance/'+key, value, it)
            if self.is_hard_pact and self.alg.hard_pact_qp is not None:
                qp = self.alg.hard_pact_qp
                for phase,seconds in (("rollout",collection_time),("ppo",learn_time)):
                    # Existing host wall-clock interval; no additional CUDA
                    # synchronization. Opt-in events report GPU completion time.
                    qp.iteration_diagnostics[phase].add_sum("runtime/host_wall_seconds",
                        qp.torque_limits.new_tensor(seconds))
            if self.log_dir is not None:
                self.log(locals())
            if self.is_hard_pact:
                self.current_learning_iteration = it + 1
                self._checkpoint_update_in_progress = False
                if self.log_dir is None:
                    self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
                    self.tot_time += collection_time + learn_time
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            ep_infos.clear()
        
        self.current_learning_iteration = tot_iter
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)),
                  stage_end=self.is_hard_pact)

        # Learning is done, shutdown the async. pinocchio workers
        self.env.shutdown_asynic_pino_workers()
        if self.is_hard_pact and hasattr(self.alg.physics_dynamics, "shutdown"):
            self.alg.physics_dynamics.shutdown()

    def _disturbance_qp_complete(self, iteration):
        """No-QP comparisons settle immediately; QP modes wait for actual ramps."""
        if not self.hard_pact_features.execution_qp:
            return True
        schedule = getattr(self, 'qp_curriculum', None)
        if schedule is None:
            return False
        if schedule.intervention is not None:
            return schedule.intervention.progress >= 1.0
        cfg = schedule.cfg
        correction_end = (schedule.origin + cfg.correction_ramp_duration
                          if cfg.correction_ramp_enabled else cfg.warmup_iterations)
        actor_end = cfg.warmup_iterations + self.alg.actor_physics_warmup_iterations
        return iteration >= max(correction_end, actor_end)

    def _set_hard_pact_qp_iteration(self, iteration):
        """Set both rollout and PPO gates before collecting this iteration."""
        self.alg._qp_training_iteration = int(iteration)
        self.env.set_hard_pact_qp_enabled(self.alg.qp_enabled_at_iteration())
        qp = self.alg.hard_pact_qp
        if qp is not None:
            from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
            if not hasattr(self, "qp_curriculum"):
                self.qp_curriculum = QPCurriculum(qp.cfg,
                    getattr(self.alg, 'actor_physics_warmup_iterations', 0))
            effective, alpha = self.qp_curriculum.begin(iteration)
            # Same object serves rollout/replay. Settings, dimensions, and
            # backend leases stay intact; only state-dependent objectives vary.
            qp.cfg = effective
            self.env._qp_execution_alpha = alpha
            intervention = self.qp_curriculum.intervention
            if intervention is not None:
                self.env._qp_intervention_probabilities = intervention.begin(iteration)
                from rsl_rl.algorithms.hard_pact_qp_curriculum import extra_intervention_strength
                self.env._qp_extra_strength = extra_intervention_strength(effective, intervention.snapshot_progress)
            self.env._qp_tracking_collect = effective.objective_curriculum_enabled or intervention is not None
            qp.diagnostics_scheduled = (qp.cfg.tensorboard_diagnostics_enabled
                and qp.cfg.tensorboard_diagnostics_interval > 0
                and iteration % qp.cfg.tensorboard_diagnostics_interval == 0)
            for owner in (qp, *qp._backend_instances.values()):
                for profile in getattr(owner,"profiles",{}).values():
                    profile.enabled = qp.cfg.cuda_event_profiling and qp.diagnostics_scheduled

    def _log_qp_metrics(self, iteration):
        """Transfer only aggregated QP scalars to TensorBoard."""
        metrics = {}
        qp = getattr(self.alg, "hard_pact_qp", None)
        if getattr(self, 'is_hard_pact', False) and not self.alg.qp_enabled_at_iteration(iteration):
            self._last_qp_iteration_metrics = {}
            return
        if qp is not None and not getattr(qp, "diagnostics_scheduled", True):
            return
        if qp is not None:
            reference = qp.torque_limits
            for phase in ("rollout", "ppo"):
                metrics.update(qp.iteration_metrics(phase, reference))
            if reference.is_cuda:
                # PyTorch allocator only: excludes cuPIQP/CuPy and simulator allocations.
                for name, fn in (("allocated_bytes",torch.cuda.memory_allocated),
                                 ("reserved_bytes",torch.cuda.memory_reserved),
                                 ("peak_allocated_since_reset_bytes",torch.cuda.max_memory_allocated)):
                    metrics[f"qp/rollout/memory/torch_cuda_{name}"] = reference.new_tensor(fn(reference.device))
            update_time = metrics.pop("qp/rollout/profiling/total_update_ms", None)
            if update_time is not None:
                metrics["qp/ppo/profiling/total_update_ms"] = update_time
        for name, value in getattr(self.alg, "last_qp_metrics", {}).items():
            # Sampling/warmup are already iteration aggregates. Do not export
            # last-minibatch solve fractions over the authoritative totals.
            if not name.startswith(("qp/minimal/sampling/", "qp/minimal/warmup/", "qp/full/gradient_")):
                continue
            metrics[name.replace("qp/", "qp/ppo/", 1)] = value
        for name, value in metrics.items():
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                raise ValueError(
                    f"QP runner metric {name!r} must be one scalar tensor"
                )
        # One aggregate device-to-host transfer, not one synchronization per tag.
        if metrics:
            if qp is None:
                reference = next(iter(metrics.values()))
            scalars = torch.stack([value.detach().to(reference).reshape(()) for value in metrics.values()]).cpu().tolist()
            for name, value in zip(metrics, scalars):
                self.writer.add_scalar(name, value, iteration)
        self._last_qp_iteration_metrics = metrics

    def _accumulate_rollout_qp_metrics(self, infos):
        """Reduce per-environment rollout QP diagnostics on the live device."""
        transition = infos.get("hard_pact_transition") if isinstance(infos, dict) else None
        if transition and "sustained_wrench_active_mask" in transition:
            self._rollout_disturbance_active_sum += transition[
                "sustained_wrench_active_mask"
            ].float().mean()
            self._rollout_disturbance_metric_count += 1
        # Solver statistics are accumulated at actual solve calls. Interval
        # averages include held substeps and cannot be used as solve counts.

    @staticmethod
    def _scalar(value):
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError("HardPACT logging accepts aggregated scalars only")
            return value.item()
        return float(value)

    def _log_hard_pact_run_metadata(self):
        """Write immutable provenance once; no per-iteration synchronization."""
        if not hasattr(self, "hard_pact_features"):
            return
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            sha = "unknown"
        metadata = {
            "variant": self.hard_pact_features.variant_id,
            "backend": self.cfg.get("task_backend", "unknown"),
            "seed": str(self.train_cfg.get("seed", "configured-by-task")),
            "git_sha": sha,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "dtype": str(next(self.alg.actor_critic.parameters()).dtype),
            "hardware": torch.cuda.get_device_name(self.device)
            if str(self.device).startswith("cuda") and torch.cuda.is_available()
            else platform.processor() or "cpu",
        }
        backend = metadata["backend"]
        distribution = {
            "genesis": "genesis-world", "isaacgym": "isaacgym",
            "isaaclab": "isaaclab",
        }.get(backend, backend)
        try:
            metadata["backend_version"] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            metadata["backend_version"] = "unknown"
        # Provenance belongs beside the resolved config, not dozens of TB tabs.
        metadata['features'] = self.hard_pact_features.scalar_flags()
        metadata['resolved_features'] = vars(self.hard_pact_features)
        metadata['checkpoint_provenance'] = getattr(self, '_checkpoint_provenance',
                                                   self.policy_cfg.get('pretrained_path') or None)
        metadata['config'] = self.train_cfg
        # The transition tensors retain SI family values. Publish their order,
        # units, nominal and critic encoding alongside the ordinary run config.
        profile = getattr(self.env.cfg.domain_rand, 'joint_dynamics_profile', None)
        if profile is not None:
            from legged_gym.simulator.joint_dynamics_profile import bounds, PARAMETERS
            metadata['joint_dynamics_profile'] = profile
            metadata['joint_dynamics_resolved_bounds'] = {
                p: dict(zip(profile['families'], bounds(profile, p))) for p in PARAMETERS}
            metadata['joint_dynamics_transition_layout'] = {
                'joint_' + p: list(profile['families']) for p in PARAMETERS}

        with open(os.path.join(self.log_dir, 'hard_pact_run_metadata.json'), 'w') as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True, default=str)

    def _log_stable_hard_pact_metrics(self, locs):
        if not hasattr(self, "hard_pact_features"):
            return
        metrics = compact_hard_pact_metrics(self.alg, locs['it'])
        disturbance_count = getattr(self, "_rollout_disturbance_metric_count", 0)
        if disturbance_count:
            metrics["disturbance/persistent_active_fraction"] = (
                self._rollout_disturbance_active_sum / disturbance_count
            )
        for name, value in metrics.items():
            self.writer.add_scalar(name, self._scalar(value), locs["it"])

    def log(self, locs, width=80, pad=35):
        if self.is_hard_pact:
            log_hard_pact_episodes(self.env, self.writer, locs['it'])
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        ep_string = f''
        stable_episode_values = {}
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                stable_episode_values[key] = value
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                # Stable reward/tracking namespaces coexist with legacy keys.
                if not self.is_hard_pact:
                    stable_prefix = "tracking" if "tracking" in key else "reward"
                    self.writer.add_scalar(f"{stable_prefix}/{key}", value, locs['it'])
                    if "success" in key:
                        self.writer.add_scalar("train/success", value, locs['it'])
                if self.console_reward_terms:
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        # These keys never disappear when an episode boundary is absent.
        canonical_episode = {
            "train/success": ("success",),
            "tracking/linear_velocity": ("rew_tracking_lin_vel", "tracking_lin_vel"),
            "tracking/angular_velocity": ("rew_tracking_ang_vel", "tracking_ang_vel"),
            "tracking/terrain_level": ("terrain_level",),
        }
        for output_key, candidates in canonical_episode.items():
            if self.is_hard_pact and not output_key.startswith("train/"):
                continue
            value = next((stable_episode_values[name] for name in candidates
                          if name in stable_episode_values), float("nan"))
            self.writer.add_scalar(output_key, value, locs['it'])
        # Reward-scale names are configuration-stable across all variants.
        for reward_name in getattr(self.env, "reward_scales", {}):
            if self.is_hard_pact:
                continue
            episode_key = f"rew_{reward_name}"
            value = stable_episode_values.get(episode_key, float("nan"))
            self.writer.add_scalar(f"reward/{reward_name}", value, locs['it'])
        
        mean_std = self.alg.actor_critic.std.mean()
        
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))
        self.writer.add_scalar('Loss/autoenc_function', locs['mean_autoenc_loss'], locs['it'])
        self.writer.add_scalar('Loss/velo_pred', locs['mean_vel_loss'], locs['it'])
        self.writer.add_scalar('Loss/recon', locs['mean_recon_loss'], locs['it'])
        self.writer.add_scalar('Loss/kl_div', locs['mean_kld_loss'], locs['it'])
        self.writer.add_scalar('Loss/decoder_function', locs['mean_decoder_loss'], locs['it'])
        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        active = active_hard_pact_losses(self.alg, locs['it']) if self.is_hard_pact else {}
        pinn_active = any(active.get(k, False) for k in ('inverse', 'rollout', 'soft_constraint'))
        if not self.is_hard_pact or pinn_active:
            self.writer.add_scalar('Loss/pinn_loss', locs['mean_pinn_loss'], locs['it'])
        for name, value in getattr(
            self.alg, "last_inverse_dynamics_metrics", {}
        ).items():
            if not self.is_hard_pact or active['inverse']:
                self.writer.add_scalar(name, value.item(), locs['it'])
        for name, value in getattr(
            self.alg, "last_rollout_dynamics_metrics", {}
        ).items():
            if not self.is_hard_pact or active['rollout']:
                self.writer.add_scalar(name, value.item(), locs['it'])
        for name, value in getattr(
            self.alg, "last_physics_gradient_metrics", {}
        ).items():
            self.writer.add_scalar(name, value.item(), locs['it'])
        # HardPACT QP exposes only already-aggregated device scalars. The
        # runner never receives per-environment residuals or solver matrices;
        # this is the sole device-to-host transfer for QP diagnostics.
        self._log_qp_metrics(locs['it'])
        self._log_stable_hard_pact_metrics(locs)
        for name, value in getattr(self.alg, "last_auxiliary_metrics", {}).items():
            if self.is_hard_pact and 'pinn' in name and not pinn_active:
                continue
            self.writer.add_scalar(f"Loss/auxiliary_{name}", value.item(), locs['it'])
        if self.is_hard_pact:
            self.writer.add_scalar("Loss/vae_kl_effective_weight",self.alg.current_vae_beta,locs['it'])
            # One small scalar transfer per iteration; independent of the QP
            # diagnostics interval. No decoder/policy recomputation for logging.
            actor_losses = getattr(self.alg, "last_actor_loss_metrics", {})
            actor_enabled = any(active.get(k, False) for k in ('projection_primary',
                'projection_recovery', 'velocity_xy', 'velocity_yaw', 'fk', 'load'))
            actor_losses = {k:v for k,v in actor_losses.items()
                            if active.get(k.split('/')[2],
                                (k.split('/')[2]=='recovery_budget' and active.get('projection_recovery',False))
                                or (actor_enabled and k.rsplit('/',1)[-1] in ('total_weighted','total_warmed')))}
            if actor_losses:
                scalars = torch.stack(list(actor_losses.values())).detach().cpu().tolist()
                for name, value in zip(actor_losses, scalars):
                    self.writer.add_scalar(name, value, locs['it'])
        if self.is_hard_pact:
            log_hard_pact_policy_std(self.writer, self.alg.actor_critic.std, locs['it'])
            usage = getattr(self.alg, 'last_action_channel_usage', {})
            if usage:
                scalars = torch.stack(list(usage.values())).detach().cpu().tolist()
                for name, value in zip(usage, scalars):
                    self.writer.add_scalar(name, value, locs['it'])
        else:
            self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if self.is_hard_pact:
            self.writer.add_scalar('Perf/iteration_time', iteration_time, locs['it'])
            self.writer.add_scalar('Perf/total_time', self.tot_time, locs['it'])
            self.writer.add_scalar('Perf/total_timesteps', self.tot_timesteps, locs['it'])
        
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)
            self.writer.add_scalar('train/return', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('train/episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
        else:
            self.writer.add_scalar('train/return', float("nan"), locs['it'])
            self.writer.add_scalar('train/episode_length', float("nan"), locs['it'])

        str = f" \033[1m Learning iteration {locs['it']}/{locs.get('tot_iter', self.current_learning_iteration + locs['num_learning_iterations'])} \033[0m "

        detailed = ""
        pinn_label = (
            "PINN loss (unweighted):" if self.is_hard_pact else "PINN loss:"
        )
        if self.console_detailed_losses:
            detailed = (
                f"{'Autoenc function loss:':>{pad}} {locs['mean_autoenc_loss']:.4f}\n"
                f"{'Torso Velo. Pred loss:':>{pad}} {locs['mean_vel_loss']:.4f}\n"
                f"{'Reconstruction loss:':>{pad}} {locs['mean_recon_loss']:.4f}\n"
                f"{'KL Divergence loss:':>{pad}} {locs['mean_kld_loss']:.4f}\n"
                f"{'Decoder function loss:':>{pad}} {locs['mean_decoder_loss']:.4f}\n"
            )

        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{pinn_label:>{pad}} {locs['mean_pinn_loss']:.4f}\n"""
                          f"""{detailed}"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{pinn_label:>{pad}} {locs['mean_pinn_loss']:.4f}\n"""
                          f"""{detailed}"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Mean pos action noise std:':>{pad}} {mean_std.item():.2f}\n""")

        if (self.console_pinn_timing
                and getattr(self.alg, "profile_bard_timing", False)):
            timings = self.alg.last_physics_loss_metrics
            for loss_name in ("inverse", "rollout", "auxiliary", "pcgrad"):
                total = timings.get(
                    f"physics/timing/{loss_name}_forward_ms_per_update"
                )
                per_minibatch = timings.get(
                    f"physics/timing/{loss_name}_forward_ms_per_minibatch"
                )
                if total is not None and per_minibatch is not None:
                    label = {
                        "inverse": "Dynamics inverse forward:",
                        "rollout": "Dynamics rollout forward:",
                        "auxiliary": "Auxiliary update:",
                        "pcgrad": "PCGrad backward:",
                    }[loss_name]
                    log_string += (
                        f"{label:>{pad}} "
                        f"{total.item():.3f} ms/update "
                        f"({per_minibatch.item():.3f} ms/minibatch)\n"
                    )
            dynamics_total = timings.get(
                "physics/timing/dynamics_total_ms_per_update"
            )
            transfer = timings.get(
                "physics/timing/pinocchio_transfer_ms_per_update"
            )
            if dynamics_total is not None:
                log_string += (
                    f"{'Dynamics total:':>{pad}} {dynamics_total.item():.3f} ms/update\n"
                )
            if transfer is not None:
                log_string += (
                    f"{'Pinocchio transfer:':>{pad}} {transfer.item():.3f} ms/update\n"
                )

        if self.console_qp_timing and hasattr(self, "hard_pact_features"):
            if getattr(getattr(self.alg, "qp_config", None), "cuda_event_profiling", False):
                for phase in ("rollout", "ppo"):
                    value = getattr(self, "_last_qp_iteration_metrics", {}).get(
                        f"qp/{phase}/profiling/solve_ms"
                    )
                    if value is not None:
                        log_string += (
                            f"{('QP solver ' + phase + ':'):>{pad}} "
                            f"{value.item():.3f} ms/iteration\n"
                        )

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               max(0, locs.get('tot_iter', self.current_learning_iteration +
                                   locs['num_learning_iterations']) - locs['it'] - 1)):.1f}s\n""")
        if self.console_iteration:
            print(log_string)

    def save(self, path, infos=None, *, stage_end=False):
        checkpoint = {
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'act_optimizer_state_dict': self.alg.act_optimizer.optimizer.state_dict(),
            'enc_optimizer_state_dict': self.alg.enc_optimizer.state_dict(),
            'decoder_state_dict': self.alg.decoder.state_dict(),
            'decoder_opt_state_dict': self.alg.decoder_optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
        }
        if self.is_hard_pact:
            # The legacy runner counter advances only after learn() finishes.
            checkpoint['hard_pact_features'] = vars(self.hard_pact_features)
            checkpoint['hard_pact_recovery_loss_budget'] = self.alg.recovery_loss_budget.state_dict()
            qp = getattr(self.alg, 'hard_pact_qp', None)
            if qp is not None:
                checkpoint['hard_pact_qp_velocity_loss_horizon_s'] = qp.cfg.qp_velocity_loss_horizon_s
                checkpoint['hard_pact_qp_velocity_objective_horizon_s'] = qp.cfg.qp_velocity_objective_horizon_s
                checkpoint['hard_pact_qp_torque_rate_constraint_weight'] = qp.cfg.torque_rate_constraint_weight
            if hasattr(self, "qp_curriculum"):
                checkpoint['hard_pact_qp_curriculum'] = self.qp_curriculum.state_dict()
            checkpoint['hard_pact_command_curriculum'] = self.env.command_curriculum_state_dict()
            # Save the next iteration for HardPACT periodic checkpoints too,
            # so resuming cannot accidentally repeat its QP warmup.
            checkpoint['iter'] = max(
                self.current_learning_iteration,
                getattr(self.alg, "_last_completed_iteration", -1) + 1,
            )
        if self.is_hard_pact and hasattr(
            self.env, "domain_rand_curriculum_state_dict"
        ):
            checkpoint["hard_pact_domain_rand_curriculum"] = (
                self.env.domain_rand_curriculum_state_dict()
            )
        if self.is_hard_pact:
            from rsl_rl.utils.hard_pact_checkpoint import save
            save(self, checkpoint, path, stage_end=stage_end)
        else:
            torch.save(checkpoint, path)

    def load(self, path, load_optimizer=True, *, operation=None, learning_rate=None,
             allow_legacy=False, target_stage=None, stage_local_initial=0., restart_disturbance_progress=None):
        if self.is_hard_pact:
            from rsl_rl.utils.hard_pact_checkpoint import load
            return load(self, path, operation=operation or ('resume' if load_optimizer else 'weights_only'),
                learning_rate=learning_rate, allow_legacy=allow_legacy,
                target_stage=target_stage, stage_local_initial=stage_local_initial,
                restart_disturbance_progress=restart_disturbance_progress)
        self._checkpoint_provenance = os.path.abspath(path)
        loaded_dict = torch.load(path)
        # Load actor/critic model(s)
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        # Load optimizer(s)
        if load_optimizer:
            if self.is_hard_pact:
                self.alg.load_actor_optimizer_state(loaded_dict['act_optimizer_state_dict'])
                self.alg.load_auxiliary_optimizer_states(
                    loaded_dict['enc_optimizer_state_dict'], loaded_dict['decoder_opt_state_dict'])
            else:
                self.alg.act_optimizer.optimizer.load_state_dict(loaded_dict['act_optimizer_state_dict'])
                self.alg.enc_optimizer.load_state_dict(loaded_dict['enc_optimizer_state_dict'])
                self.alg.decoder_optimizer.load_state_dict(loaded_dict['decoder_opt_state_dict'])
        # Load the VAE decoder model...
        self.alg.decoder.load_state_dict(loaded_dict['decoder_state_dict'])
        self.current_learning_iteration = loaded_dict['iter']
        curriculum = loaded_dict.get("hard_pact_domain_rand_curriculum")
        if curriculum is not None and hasattr(
            self.env, "load_domain_rand_curriculum_state_dict"
        ):
            self.env.load_domain_rand_curriculum_state_dict(curriculum)
        elif not self.is_hard_pact:
            # Preserve the historical PACT resume behavior for legacy tasks.
            self.current_learning_iteration = 0
        if self.is_hard_pact:
            self.alg._last_completed_iteration = self.current_learning_iteration - 1
            if 'hard_pact_recovery_loss_budget' in loaded_dict:
                self.alg.recovery_loss_budget.load_state_dict(loaded_dict['hard_pact_recovery_loss_budget'])
            state = loaded_dict.get('hard_pact_qp_curriculum')
            if state is not None and self.alg.hard_pact_qp is not None:
                from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
                self.qp_curriculum = QPCurriculum(self.alg.qp_config)
                self.qp_curriculum.load_state_dict(state)
            # Older checkpoints start independent performance history at zero;
            # ramp timing still derives from the restored absolute iteration.
            if 'hard_pact_command_curriculum' in loaded_dict:
                self.env.load_command_curriculum_state_dict(loaded_dict['hard_pact_command_curriculum'])
            self._set_hard_pact_qp_iteration(self.current_learning_iteration)
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        if self.is_hard_pact:
            self.env._cache_qp_replay_mechanics = False
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
