"""Memory gates preserve guided no-QP training and delayed policy gradients."""
from unittest.mock import PropertyMock, patch

import torch

from test_hard_pact_coupled_memory import (
    baseline_algorithm, test_single_loss_owned_gradient_parity as check_auxiliary,
    test_ppo_features_preserve_noise_and_owned_gradients as check_features,
)
from test_hard_pact_rss import test_tiny_real_ppo_update as check_update


def test_guided_owned_gradient_parity():
    check_auxiliary("guided_no_qp")
    check_features("guided_no_qp")


def test_guided_storage_keeps_replay():
    algorithm = baseline_algorithm("guided_no_qp")
    algorithm.init_storage(4, 2, [57], [95], [133], [1140], [24], [11], [12], [18])
    assert algorithm.compact_no_qp
    assert not algorithm.compact_coupled_ppo
    storage = algorithm.storage
    storage.configure_action_replay(1)
    assert storage.prev_obs is None and storage.prev_obs_hist is None
    assert storage.pprev_obs is None and storage.pprev_obs_hist is None
    assert storage.wb_contact_forces is None
    assert storage.action_noise is not None
    assert storage._action_replay_boundary_history is not None


def test_guided_delayed_feature_gradient_parity():
    algorithm = baseline_algorithm("guided_no_qp")
    args = (torch.randn(4, 57), torch.randn(4, 1140), torch.randn(4, 24),
            torch.randn(4, 16), torch.tensor([[True], [False], [False], [True]]))
    results = []
    for compact in (False, True):
        with patch.object(type(algorithm), "compact_no_qp", new_callable=PropertyMock,
                          return_value=compact):
            action = algorithm._policy_raw_action_from_noise(*args)
            grads = torch.autograd.grad(action.square().mean(), algorithm.ppo_parameters,
                                        allow_unused=True)
            results.append((action.detach(), grads))
    torch.testing.assert_close(results[0][0], results[1][0])
    for before, after in zip(results[0][1], results[1][1]):
        if before is None:
            assert after is None
        else:
            torch.testing.assert_close(before, after)


def test_guided_complete_update():
    check_update("guided_no_qp")


def test_guided_actor_projection_gradient_parity():
    algorithm = baseline_algorithm("guided_no_qp")
    parameters = algorithm.ppo_parameters
    gradients = []
    for compact in (False, True):
        # Both objectives share parameters and have opposing components.
        primary = sum(p.square().sum() for p in parameters)
        guidance = sum((p - .1).square().sum() for p in parameters)
        with patch.object(type(algorithm), "compact_no_qp", new_callable=PropertyMock,
                          return_value=compact):
            algorithm._physics_pcgrad_backward(algorithm.act_optimizer, [primary, guidance])
        gradients.append([None if p.grad is None else p.grad.clone() for p in parameters])
    for before, after in zip(*gradients):
        if before is None:
            assert after is None
        else:
            torch.testing.assert_close(before, after)
