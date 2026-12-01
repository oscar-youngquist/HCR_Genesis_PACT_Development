"""Owned-gradient/storage parity for the position-only and coupled RSS baselines."""
from unittest.mock import patch

import pytest
import torch

from test_hard_pact_auxiliary import make_algorithm, make_batch, make_modules
from rsl_rl.hard_pact_ablations import resolve_hard_pact_features


@pytest.fixture(params=("pos_ppo", "coupled_ppo"))
def variant(request):
    return request.param


def baseline_algorithm(variant, **kwargs):
    feature = "rss_" + variant
    with patch("test_hard_pact_auxiliary.make_modules",
               side_effect=lambda: make_modules(ablation_features=feature)):
        return make_algorithm(ablation_variant=feature, **kwargs)


def test_single_loss_owned_gradient_parity(variant):
    algorithm = baseline_algorithm(variant)
    parameters = algorithm.auxiliary_encoder_parameters
    with algorithm._frozen_auxiliary_decoders():
        torch.manual_seed(31)
        loss = algorithm._compute_auxiliary_loss(*make_batch())["loss"]
    algorithm.encoder_pcgrad.pc_backward([loss], record_diagnostics=False)
    expected = [None if p.grad is None else p.grad.clone() for p in parameters]
    algorithm._physics_pcgrad_backward(algorithm.encoder_pcgrad, [loss])
    for parameter, gradient in zip(parameters, expected):
        if gradient is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, gradient)


def test_ppo_features_preserve_noise_and_owned_gradients(variant):
    algorithm = baseline_algorithm(variant)
    actor = algorithm.actor_critic
    observation = torch.randn(5, 57)
    history = torch.randn(5, 1140)
    noise = torch.randn(5, 16)
    boot = torch.tensor([[True], [False], [True], [False], [True]])
    values = []
    for enabled in (True, False):
        torch.manual_seed(19)
        sample = actor.act(observation, history, latent_noise=noise,
                           latent_boot_mask=boot, feature_grad_enabled=enabled)
        loss = -actor.get_actions_log_prob(sample).mean()
        gradients = torch.autograd.grad(loss, algorithm.ppo_parameters, allow_unused=True)
        values.append((sample, loss.detach(), gradients, torch.random.get_rng_state()))
        assert actor.cenet_z.requires_grad == enabled
    for first, second in zip(values[0], values[1]):
        if isinstance(first, tuple):
            for a, b in zip(first, second):
                if a is None:
                    assert b is None
                else:
                    torch.testing.assert_close(a, b)
        else:
            torch.testing.assert_close(first, second)


def test_compact_storage(variant):
    algorithm = baseline_algorithm(variant)
    width = 12 if variant == "pos_ppo" else 24
    assert algorithm.actor_critic.num_policy_actions == width
    algorithm.init_storage(4, 2, [57], [95], [133], [1140], [width], [11], [12], [18])
    storage = algorithm.storage
    for name in ("prev_obs", "prev_obs_hist", "pprev_obs", "pprev_obs_hist",
                 "wb_contact_forces", "wb_mass_mats", "wb_bias_vecs",
                 "torso_accelerations", "action_noise"):
        assert getattr(storage, name) is None
    assert storage.latent_noise is not None
    assert storage.latent_boot_mask is not None
    batch = next(storage.mini_batch_generator(1, 1))
    assert all(value is None for value in batch[14:])
    algorithm.hard_pact_features = resolve_hard_pact_features("full")
    assert not algorithm.compact_coupled_ppo


def test_complete_update_skips_replay_and_steps_all_owners(variant):
    algorithm = baseline_algorithm(variant,
                               num_learning_epochs=1, num_mini_batches=1)
    width = 12 if variant == "pos_ppo" else 24
    assert algorithm.actor_critic.num_policy_actions == width
    algorithm.init_storage(4, 2, [57], [95], [133], [1140], [width], [11], [12], [18])
    storage = algorithm.storage
    storage.sigma.fill_(1)
    storage.advantages.normal_()
    storage.hard_pact_fields = {
        "previous_executed_torque": torch.zeros(2, 4, 12),
        "total_external_wrench_label_yaw_normalized": torch.zeros(2, 4, 6),
        "sustained_wrench_active_mask": torch.zeros(2, 4, 1, dtype=torch.bool),
    }
    with patch.object(algorithm, "_replay_action_path", side_effect=AssertionError("replay")), \
         patch("torch.cuda.synchronize"), \
         patch.object(algorithm, "spectral_normalization"):
        algorithm.update(lambda a: (a[:, :12], a[:, 12:]),
                         lambda q, p, v: q-p-v, .02, 0, torch.zeros(12), 1.)
    for optimizer in (algorithm.act_optimizer.optimizer, algorithm.enc_optimizer,
                      algorithm.decoder_optimizer):
        assert optimizer.state
        assert all(state["step"] == 1 for state in optimizer.state.values())


def test_configuration_preserves_training_flags_and_overrides(variant):
    from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_rss_hard_pact_configs
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg, GO2HardPACTCfgPPO
    env, config = make_rss_hard_pact_configs(variant)
    assert env.env.num_envs == GO2HardPACTCfg.env.num_envs == 4096
    assert config.runner.num_steps_per_env == GO2HardPACTCfgPPO.runner.num_steps_per_env
    assert config.algorithm.num_mini_batches == GO2HardPACTCfgPPO.algorithm.num_mini_batches
    assert not env.store_legacy_history
    assert not config.algorithm.pcgrad_diagnostics_enabled
    assert not config.algorithm.ppo_latent_diagnostics_enabled
    algorithm = baseline_algorithm(variant,
                               pcgrad_diagnostics_enabled=True,
                               ppo_latent_diagnostics_enabled=True)
    assert algorithm.pcgrad_diagnostics_enabled
    assert algorithm.ppo_latent_diagnostics_enabled
    assert algorithm.hard_pact_features.action_mode == ("position" if variant == "pos_ppo" else "coupled")
    for name in ("privileged_loss_weight", "explicit_loss_weight", "grf_loss_weight",
                 "active_wrench_loss_weight", "neutral_wrench_loss_weight"):
        assert getattr(algorithm, name) > 0
