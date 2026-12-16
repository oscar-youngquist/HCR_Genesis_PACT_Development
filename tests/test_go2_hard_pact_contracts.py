"""Current HardPACT contracts, without legacy PACT configuration equality.

Full and position-only tasks may choose different histories, latent widths,
rewards and randomization. Check each task against its own declared interface;
shared replay/physics behavior has dedicated regression suites.
"""
import contextlib
import io
import os

os.environ.setdefault('SIMULATOR', 'isaaclab')

import pytest
import torch

import legged_gym.envs  # noqa: F401 - register tasks
from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg, GO2HardPACTCfgPPO
from legged_gym.envs.go2.go2_hard_pact.deployment import calculate_physics_head_gains
from legged_gym.envs.go2.go2_hard_pact_pos.go2_hard_pact_pos import Go2HardPACTPos
from legged_gym.envs.go2.go2_hard_pact_pos.go2_hard_pact_pos_config import GO2HardPACTPosCfg, GO2HardPACTPosCfgPPO
from legged_gym.utils.task_registry import task_registry
from rsl_rl.modules import ActorCritic_HardPACT, ActorCritic_HardPACT_Pos


CASES = [
    ('go2_hard_pact', Go2HardPACT, GO2HardPACTCfg, GO2HardPACTCfgPPO, ActorCritic_HardPACT, 2),
    ('go2_hard_pact_pos', Go2HardPACTPos, GO2HardPACTPosCfg, GO2HardPACTPosCfgPPO, ActorCritic_HardPACT_Pos, 1),
]


@pytest.mark.parametrize('name,task_cls,cfg_cls,train_cls,actor_cls,channels', CASES)
def test_registered_task_observation_contract(name, task_cls, cfg_cls, train_cls, actor_cls, channels):
    assert task_registry.get_task_class(name) is task_cls
    assert isinstance(task_registry.env_cfgs[name], cfg_cls)
    assert isinstance(task_registry.train_cfgs[name], train_cls)
    cfg = cfg_cls()
    task = task_cls.__new__(task_cls)
    task.cfg = cfg
    task.obs_buf = torch.zeros(2, cfg.env.num_observations)
    task.obs_history = torch.zeros(2, cfg.env.num_observations * cfg.env.num_obs_hist)
    task.explicit_labels_buf = torch.zeros(2, cfg.env.num_explicit_recon_obs)
    task.privileged_obs_buf = torch.zeros(2, cfg.env.num_privileged_obs * cfg.env.num_priv_stack)
    assert cfg.env.num_explicit_recon_obs == 12
    task._validate_hard_pact_observation_dimensions()
    assert task._hard_pact_observation_schema_validated
    # Preserve malformed-input coverage without requiring cross-task equality.
    task._hard_pact_observation_schema_validated = False
    task.obs_buf = task.obs_buf[:, :-1]
    with pytest.raises(RuntimeError, match='actor observation'):
        task._validate_hard_pact_observation_dimensions()


def _actor(cfg, train, actor_cls):
    p = train.policy
    gains = calculate_physics_head_gains(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        return actor_cls(
            num_actor_obs=cfg.env.num_observations,
            num_critic_obs=cfg.env.num_privileged_obs * cfg.env.num_priv_stack,
            num_actions=cfg.env.num_actions,
            actor_layers=p.actor_layers, critic_layers=p.critic_layers,
            cenet_in_dim=cfg.env.num_observations * cfg.env.num_obs_hist,
            cenet_latent_dim=p.cenet_enc_latent_dim, cenet_velo_dim=p.cenet_velo_dim,
            cenet_enc_layers=p.cenet_enc_layers, activation=p.activation,
            init_noise_std=p.init_noise_std,
            cenet_explicit_layers=p.cenet_explicit_layers,
            cenet_explicit_head_layers=p.cenet_explicit_head_layers,
            grf_decoder_layers=p.grf_decoder_layers, wrench_decoder_layers=p.wrench_decoder_layers,
            contact_epsilon=p.contact_epsilon,
            grf_scale_n=gains.grf_scale_n, wrench_scale=gains.wrench_scale_n_nm,
            wrench_qp_clip=gains.wrench_qp_clip_n_nm,
        ).eval()


@pytest.mark.parametrize('name,task_cls,cfg_cls,train_cls,actor_cls,channels', CASES)
def test_current_actor_checkpoint_roundtrip(name, task_cls, cfg_cls, train_cls, actor_cls, channels):
    cfg, train = cfg_cls(), train_cls()
    actor = _actor(cfg, train, actor_cls)
    restored = _actor(cfg, train, actor_cls)
    # Test the real configured models, not two legacy PACT actors under a
    # HardPACT test name or a runner fabricated without its required state.
    checkpoint = io.BytesIO()
    torch.save(actor.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    obs = torch.randn(2, cfg.env.num_observations)
    history = torch.randn(2, cfg.env.num_observations * cfg.env.num_obs_hist)
    with torch.no_grad():
        expected = actor.act_inference(obs, history)
        actual = restored.act_inference(obs, history)
    assert actual.shape == (2, channels * cfg.env.num_actions)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored.cenet_torso_velo.shape == (2, 12)


def test_registered_hard_pact_physics_timing():
    for name, cfg in task_registry.env_cfgs.items():
        if name.startswith('go2_hard_pact'):
            assert cfg.sim.dt == pytest.approx(cfg.control.dt / cfg.control.decimation), name
            assert cfg.control.dt == pytest.approx(0.02), name
