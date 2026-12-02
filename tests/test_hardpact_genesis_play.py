"""Simulator-free checks for the isolated evaluation overrides."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

SCRIPT = Path(__file__).parents[1]/'legged_gym/scripts/play_go2_hard_pact_genesis.py'
spec = importlib.util.spec_from_file_location('hardpact_genesis_play', SCRIPT)
play = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play)


def test_evaluation_configuration():
    dr = NS(randomize_base_mass=True, randomize_pd_gain=True,
            randomize_ctrl_delay=True, use_domainrand_curriculum=True)
    for key in ('armature','friction','stiffness','damping'):
        setattr(dr,'joint_'+key+'_range',[0.,2.])
        setattr(dr,'joint_'+key+'_range_end',[2.,4.])
    cfg = NS(domain_rand=dr, env=NS(), noise=NS(noise_level=.7),
             commands=NS(ranges=NS()), terrain=NS(), control=NS(),
             rewards=NS(), viewer=NS())
    args = play.parser().parse_args([])
    values = play.configure(cfg,args)
    assert all(v['value']==3. for v in values.values())
    assert dr.joint_friction_range_start == dr.joint_friction_range_end == [3.,3.]
    assert not dr.randomize_base_mass and not dr.randomize_pd_gain
    assert not dr.randomize_ctrl_delay and not dr.use_domainrand_curriculum
    assert not dr.push_robots and not dr.persistent_disturbance
    assert cfg.noise.add_noise and cfg.noise.noise_level==.7
    assert cfg.commands.ranges.lin_vel_x==[.5,.5]
    assert cfg.terrain.mesh_type=='plane' and not cfg.terrain.curriculum
    assert args.hardpact_root == SCRIPT.parents[2]


def test_invalid_joint_bounds_rejected():
    import pytest
    cfg = NS(domain_rand=NS(joint_armature_range=[1.,float('nan')]))
    with pytest.raises(ValueError,match='Invalid joint_armature'):
        play.configure(cfg,play.parser().parse_args([]))


def test_liquid_geometry_port():
    from liquid_collection.presets import get_payload_config
    from liquid_collection.payload import geometry, box_parts, supported_bounds
    preset = get_payload_config('water',4,'default')
    geom = geometry(preset,.060)
    assert len(box_parts(preset,.060)) == 6
    assert all(a<b for a,b in zip(geom['lower_B'],geom['upper_B']))
    assert supported_bounds()['rho'][0] > 0


def test_ported_liquid_partial_reset():
    import torch
    import legged_gym.envs  # established registration/import order
    from unittest.mock import patch
    from legged_gym.simulator.genesis_simulator_pact_liquid import GenesisSimulator_PACT_Liquid as Liquid
    from legged_gym.simulator.genesis_simulator_pact_nopinn import GenesisSimulator_PACT_NoPINN
    sim = Liquid.__new__(Liquid)
    sim._liquid_rest_local = torch.tensor([[[1.,0.,.3]],[[1.,0.,.3]]])
    world = sim._liquid_rest_local.clone()
    velocity = torch.ones_like(world)
    sim._liquid = NS(set_particles_pos=lambda p,envs_idx:world.index_copy_(0,envs_idx,p),
        set_particles_vel=lambda v,envs_idx:velocity.index_copy_(0,envs_idx,v))
    with patch.object(GenesisSimulator_PACT_NoPINN,'reset_root_states'):
        sim.reset_root_states(torch.tensor([1]),torch.tensor([[3.,4.,1.]]),
            torch.tensor([[0.,0.,2**-.5,2**-.5]]),torch.zeros(1,3),torch.zeros(1,3))
    torch.testing.assert_close(world[0],sim._liquid_rest_local[0])
    torch.testing.assert_close(world[1],torch.tensor([[3.,5.,1.3]]))
    assert velocity[1].eq(0).all() and velocity[0].eq(1).all()
