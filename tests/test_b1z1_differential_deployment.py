"""CPU-only deployment contract tests; no training runner or simulator imports."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'legged_gym/scripts'))
import export_b1z1_differential_pact_jit as exporter


@pytest.fixture(scope='module')
def pair():
    torch.set_num_threads(1)
    actor = exporter.legacy.reference_class()(num_actor_obs=93,num_critic_obs=20,
        num_actions=17,history_dim=2976,latent_dim=64,actor_layers=[32,16],
        critic_layers=[16],context_layers=[32,16],explicit_decoder_layers=[16],
        force_decoder_layers=[16],grf_decoder_layers=[16],film_hidden_dim=16,
        film_v02_enabled=True,film_history_steps=5).eval().requires_grad_(False)
    module = exporter.legacy.load_file('_diff_deployment_test',ROOT/'rsl_rl/b1z1_differential_deployment.py')
    settings = dict(base_soft=.1,ee_soft=.05,clip_obs=100.,clip_action=50.,
        position_scale=.25,angular_scale=.25,q_scale=1.,qd_scale=.05,dt=.02,cycle=.64,
        q_default=[.1]*19,kp=[100.]*19,kd=[5.]*19,ff_scale=[30.]*12+[10.]*5,
        command_scale=[2.,2.,.25,.5,1.,1.3])
    core = torch.jit.trace(module.DifferentialPACTCore(actor,settings),
        (torch.zeros(2,93),torch.zeros(2,2976),torch.zeros(2,5,6)))
    return actor,torch.jit.script(module.DifferentialPACTDeployment(core,settings))


def test_native_sequence_parity_and_partial_reset(pair):
    result = exporter.validate(*pair)
    assert result['parameters_frozen']
    assert result['max_absolute_errors']['action'] < 3e-5


def test_observation_order_and_units(pair):
    _, m = pair
    profile = torch.arange(12).float().reshape(1,12)/11
    obs = m.build_observation(torch.tensor([[.1,.2]]),torch.ones(1,3),
        m.q_default.unsqueeze(0)+1,torch.ones(1,19),torch.zeros(1),
        torch.ones(1,34)*.7,profile,torch.ones(1,6))
    torch.testing.assert_close(obs[:,:2],torch.tensor([[.1,.2]]))
    torch.testing.assert_close(obs[:,2:5],torch.full((1,3),.25))
    torch.testing.assert_close(obs[:,5:22],torch.ones(1,17))
    torch.testing.assert_close(obs[:,22:39],torch.full((1,17),.05))
    torch.testing.assert_close(obs[:,39:41],torch.tensor([[0.,1.]]))
    torch.testing.assert_close(obs[:,41:75],torch.full((1,34),.7))
    torch.testing.assert_close(obs[:,75:87],profile)
    torch.testing.assert_close(obs[:,87:],m.command_scale.unsqueeze(0))


@pytest.mark.parametrize('case',['profile','finite','shape'])
def test_live_scripted_checks(pair,case):
    _,m = pair
    h,f,_ = m.initial_state(1)
    obs = torch.zeros(1,93)
    if case == 'profile':
        obs[:,75] = -1
    elif case == 'finite':
        obs[:,0] = float('nan')
    else:
        obs = obs[:,:81]
    with pytest.raises((torch.jit.Error,RuntimeError)):
        m(obs,h,f)


def test_unclipped_history_and_read_purity(pair):
    _,m = pair
    h,f,_ = m.initial_state(2)
    obs = torch.zeros(2,93)
    obs[:,0] = 101
    h0,f0 = h.clone(),f.clone()
    a = m.step(obs,h,f,torch.zeros(2,dtype=torch.bool))
    b = m.step(obs,h,f,torch.zeros(2,dtype=torch.bool))
    torch.testing.assert_close(a[0],b[0])
    torch.testing.assert_close(h,h0)
    torch.testing.assert_close(f,f0)
    assert (a[4][:,-93] == 101).all()


def test_continuous_phase_and_reset(pair):
    _,m = pair
    phase = torch.zeros(2)
    for _ in range(32):
        phase = m.advance_phase(phase,torch.tensor([False,True]))
    torch.testing.assert_close(phase,torch.zeros(2))
    torch.testing.assert_close(m.advance_phase(phase,torch.tensor([False,True])),torch.tensor([1/32,0.]))


def test_controller_scaling_clipping_and_held_joints(pair):
    _,m = pair
    action = torch.ones(2,34)
    q = m.q_default.expand(2,-1)
    qd = torch.full((2,19),.2)
    kp,kd,motor,fb,ff = [torch.full((2,19),v) for v in (1.1,.9,.8,.7,.6)]
    limits = torch.full((2,19),20.)
    pd,feedforward,requested,executed = m.controller(action,q,qd,kp,kd,motor,fb,ff,limits)
    target,base_ff = m.action_targets(action)
    torch.testing.assert_close(pd,(m.kp*kp*(target-q)-m.kd*kd*qd)*fb*motor)
    torch.testing.assert_close(feedforward,base_ff*ff*motor)
    torch.testing.assert_close(requested,pd+feedforward)
    torch.testing.assert_close(executed,requested.clamp(-20,20))
    torch.testing.assert_close(target[:,17:],q[:,17:])
    assert not feedforward[:,17:].count_nonzero()


def test_delay_reset_keeps_issued_history_separate(pair):
    _,m = pair
    queue = torch.ones(2,3,34)*3
    issued = torch.ones(2,34)*2
    executed,new = m.apply_delay(issued,queue,torch.tensor([0,1]),torch.tensor([False,True]))
    torch.testing.assert_close(executed[0],issued[0])
    assert not executed[1].count_nonzero()
    torch.testing.assert_close(new[:,0],issued)
    assert (queue == 3).all()


def test_reload_parity(pair,tmp_path):
    actor,m = pair
    torch.jit.save(m,str(tmp_path/'model.pt'))
    exporter.validate(actor,torch.jit.load(str(tmp_path/'model.pt')))
