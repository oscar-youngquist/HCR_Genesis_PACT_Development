"""All HardPACT variants omit legacy buffers and preserve shared QP VJPs."""
import pytest
import torch

from test_hard_pact_auxiliary import make_algorithm
from rsl_rl.hard_pact_ablations import HARD_PACT_ABLATIONS, RSS_HARD_PACT_ABLATIONS

VARIANTS = [*HARD_PACT_ABLATIONS, *(f"rss_{name}" for name in RSS_HARD_PACT_ABLATIONS)]


@pytest.mark.parametrize("variant", VARIANTS)
def test_ablation_legacy_buffers_are_unused(variant):
    algorithm = make_algorithm(ablation_variant=variant)
    algorithm.init_storage(2, 2, [57], [95], [133], [1140], [24], [11], [12], [18])
    for name in ("prev_obs", "prev_obs_hist", "pprev_obs", "pprev_obs_hist",
                 "wb_contact_forces", "wb_mass_mats", "wb_bias_vecs", "torso_accelerations"):
        assert getattr(algorithm.storage, name) is None
    assert all(value is None for value in next(algorithm.storage.mini_batch_generator(1, 1))[14:])
    assert algorithm.storage.observation_history is not None
    assert algorithm.storage.latent_noise is not None


@pytest.mark.parametrize("variant", ["hard", "full", "stopgrad", "rss_qp_no_post",
                                     "rss_qp_imitation", "rss_full", "soft", "inverse", "rollout"])
def test_single_objective_preserves_owned_gradients_and_shared_graph(variant):
    algorithm = make_algorithm(ablation_variant=variant)
    optimizer = algorithm.encoder_pcgrad
    parameters = algorithm.auxiliary_encoder_parameters
    # Exercise an unused owner and a graph shared by two subsequent VJPs.
    shared = parameters[0].square()
    loss = shared.sum()
    optimizer.pc_backward([loss], record_diagnostics=False)
    expected = [None if p.grad is None else p.grad.clone() for p in parameters]
    algorithm._physics_pcgrad_backward(optimizer, [loss])
    for p, grad in zip(parameters, expected):
        if grad is None:
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, grad)
    second = torch.autograd.grad(shared.sum(), parameters[0])[0]
    torch.testing.assert_close(second, expected[0])


@pytest.mark.parametrize("variant", VARIANTS)
def test_named_physics_fields_follow_enabled_pinn_consumers(variant):
    from unittest.mock import Mock
    algorithm = make_algorithm(ablation_variant=variant)
    algorithm.storage = Mock()
    algorithm.storage.add_transitions.side_effect = lambda transition: captured.update(transition.hard_pact)
    captured = {}
    fields = {name: torch.zeros(2, 1) for name in (
        "post_v", "joint_armature", "joint_friction", "joint_stiffness",
        "joint_damping", "interval_executed_torque", "previous_executed_torque",
        "physics_valid_mask", "total_external_wrench_label_yaw_normalized",
        "sustained_wrench_active_mask")}
    algorithm.process_env_step(
        torch.zeros(2), torch.zeros(2), {"hard_pact_transition": fields},
        torch.zeros(2, 12), torch.zeros(2, 181), torch.zeros(2, 11),
        None, None, None, None,
    )
    assert "previous_executed_torque" in captured
    assert "physics_valid_mask" in captured
    needs_pinn = algorithm.bard_inverse_enabled or algorithm.bard_rollout_enabled
    for name in ("post_v", "joint_armature", "joint_friction", "joint_stiffness",
                 "joint_damping", "interval_executed_torque"):
        assert (name in captured) == needs_pinn
