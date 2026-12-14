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

import torch
import numpy as np

from rsl_rl.utils import split_and_pad_trajectories

class RolloutStoragePACTPos:
    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.observation_history = None
            self.dones = None

            self.explicit_labels = None  # same timestep as observations, used by encoder output
            self.grf_targets = None  # next time-step from observations, used by decoder output
            self.obs_targets = None  # next time-step from observations, used by decoder output
            # HardPACTPos-only supervised deployment-head labels. Legacy
            # PACTPos leaves these unset and allocates no additional storage.
            self.current_nominal_torques = None
            self.interval_swing_masks = None
            self.physics_valid_masks = None
            self.executed_torque_targets = None
            self.wrench_targets = None
            self.wrench_active_masks = None

            self.actions = None
            self.rewards = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.latent_noise = None
            self.latent_boot_mask = None
            
            self.hidden_states = None
        
        def clear(self):
            self.__init__()

    # We want all of the actions and associated data formatted in the Model kinematic definition - [FR, FL, RR, RL]
    def __init__(self, num_envs, num_transitions_per_env, obs_shape, critic_obs_shape, sinle_critc_obs_shape, obs_hist_shape, actions_shape, explicit_shape, grf_shape, device="cpu", hard_pact_auxiliary=False, latent_noise_dim=None):

        self.device = device

        self.obs_shape        = obs_shape
        self.critic_obs_shape = critic_obs_shape
        self.actions_shape    = actions_shape

        # Core
        self.observations        = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        self.critic_observations = torch.zeros(num_transitions_per_env, num_envs, *critic_obs_shape, device=self.device)
        self.observation_history = torch.zeros(num_transitions_per_env, num_envs, *obs_hist_shape, device=self.device)    
        self.dones               = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()
        
        # specific to DreamWaQ style history encoder...
        self.explicit_labels = torch.zeros(num_transitions_per_env, num_envs, *explicit_shape, device=self.device)
        self.grf_targets = torch.zeros(num_transitions_per_env, num_envs, *grf_shape, device=self.device)
        self.observation_targets = torch.zeros(num_transitions_per_env, num_envs, *sinle_critc_obs_shape, device=self.device)
        self.hard_pact_auxiliary = bool(hard_pact_auxiliary)
        self.current_grf_conditioning = None
        if self.hard_pact_auxiliary:
            self.current_nominal_torques = torch.zeros(num_transitions_per_env, num_envs, 12, device=self.device)
            self.interval_swing_masks = torch.zeros(num_transitions_per_env, num_envs, 4, device=self.device, dtype=torch.bool)
            self.physics_valid_masks = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device, dtype=torch.bool)
            self.executed_torque_targets = torch.zeros(
                num_transitions_per_env, num_envs, 12, device=self.device
            )
            self.wrench_targets = torch.zeros(
                num_transitions_per_env, num_envs, 6, device=self.device
            )
            self.wrench_active_masks = torch.zeros(
                num_transitions_per_env, num_envs, 1,
                device=self.device, dtype=torch.bool,
            )
        else:
            self.executed_torque_targets = None
            self.wrench_targets = None
            self.wrench_active_masks = None

        
        # For PPO
        # Need a set of these for each "task" (position control and torque control)
        self.rewards          = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions          = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values           = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns          = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages       = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu               = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma            = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.latent_noise = (
            torch.zeros(
                num_transitions_per_env, num_envs, int(latent_noise_dim),
                device=self.device,
            ) if latent_noise_dim is not None else None
        )
        self.current_latent_noise_batch = None
        self.latent_boot_mask = (
            torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device, dtype=torch.bool)
            if latent_noise_dim is not None else None
        )
        self.current_latent_boot_mask_batch = None

        #  Shared
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0

    def add_transitions(self, transition: Transition):
        
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        
        self.observations[self.step].copy_(transition.observations)
        self.critic_observations[self.step].copy_(transition.critic_observations)
        self.observation_history[self.step].copy_(transition.observation_history)
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        
        # Specific to DreamWaQ style history encoder
        self.explicit_labels[self.step].copy_(transition.explicit_labels)
        self.grf_targets[self.step].copy_(transition.grf_targets)
        self.observation_targets[self.step].copy_(transition.obs_targets)
        if self.hard_pact_auxiliary:
            self.current_nominal_torques[self.step].copy_(transition.current_nominal_torques)
            self.interval_swing_masks[self.step].copy_(transition.interval_swing_masks)
            self.physics_valid_masks[self.step].copy_(transition.physics_valid_masks)
            self.executed_torque_targets[self.step].copy_(
                transition.executed_torque_targets
            )
            self.wrench_targets[self.step].copy_(transition.wrench_targets)
            self.wrench_active_masks[self.step].copy_(
                transition.wrench_active_masks
            )
        
        # Need a set for each "task"
        #  - Position Control
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        if self.latent_noise is not None:
            if transition.latent_noise is None:
                raise RuntimeError("HardPACT PPO replay requires stored latent noise")
            self.latent_noise[self.step].copy_(transition.latent_noise)
            if transition.latent_boot_mask is None:
                raise RuntimeError("HardPACT PPO replay requires rollout boot conditioning")
            self.latent_boot_mask[self.step].copy_(transition.latent_boot_mask)

        self._save_hidden_states(transition.hidden_states)
        self.step += 1

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states==(None, None):
            return
        # make a tuple out of GRU hidden state sto match the LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)

        # initialize if needed 
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))]
            self.saved_hidden_states_c = [torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
    
    def get_statistics(self):
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()
    
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        critic_observations = self.critic_observations.flatten(0, 1)
        obs_history = self.observation_history.flatten(0,1)

        explicit_labels = self.explicit_labels.flatten(0,1)
        grf_labels = self.grf_targets.flatten(0,1)
        obs_targets = self.observation_targets.flatten(0,1)
        executed_torque_targets = (
            self.executed_torque_targets.flatten(0, 1)
            if self.hard_pact_auxiliary else None
        )
        wrench_targets = (
            self.wrench_targets.flatten(0, 1)
            if self.hard_pact_auxiliary else None
        )
        wrench_active_masks = (
            self.wrench_active_masks.flatten(0, 1)
            if self.hard_pact_auxiliary else None
        )

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
        latent_noise = (
            self.latent_noise.flatten(0, 1)
            if self.latent_noise is not None else None
        )

        dones = self.dones.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]
                self.current_latent_noise_batch = (
                    latent_noise[batch_idx] if latent_noise is not None else None
                )
                self.current_latent_boot_mask_batch = (
                    self.latent_boot_mask.flatten(0, 1)[batch_idx]
                    if self.latent_boot_mask is not None else None
                )

                # Baseline PPO stuff
                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                obs_hist_batch = obs_history[batch_idx]

                # DreamWaQ Style History Encoder stuff
                explicit_labels_batch = explicit_labels[batch_idx]
                grf_labels_batch = grf_labels[batch_idx]
                obs_labels_batch = obs_targets[batch_idx]

                # Position Control RL Task
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]

                terminated_batch = 1.0 - dones[batch_idx]
                if self.hard_pact_auxiliary:
                    # Keep measured swing validity separate: do not change
                    # the existing regression masks or minibatch tuple contract.
                    self.current_grf_conditioning = {
                        "current_nominal_torque": self.current_nominal_torques.flatten(0, 1)[batch_idx],
                        "interval_swing_mask": self.interval_swing_masks.flatten(0, 1)[batch_idx],
                        "swing_valid_mask": self.physics_valid_masks.flatten(0, 1)[batch_idx],
                    }
                yield terminated_batch, obs_batch, critic_observations_batch, obs_hist_batch, explicit_labels_batch, \
                        grf_labels_batch, obs_labels_batch, actions_batch, target_values_batch, \
                        advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, \
                        old_sigma_batch, \
                        (executed_torque_targets[batch_idx] if self.hard_pact_auxiliary else None), \
                        (wrench_targets[batch_idx] if self.hard_pact_auxiliary else None), \
                        (wrench_active_masks[batch_idx] if self.hard_pact_auxiliary else None)
