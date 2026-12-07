"""Finite-travel witnesses and optional FiLM coordinates, without simulation."""
import pytest
import torch

from rsl_rl.b1z1_tracking_coordinates import EETrackingError, sphere2cart
from rsl_rl.b1z1_differential_deployment import DifferentialPACTCore
from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT
from test_b1z1_directional_compliance import geometry
from legged_gym.utils.b1z1_experiment import materialize


def geo(device='cpu'):
    g,full=geometry(device)
    g.cfg=materialize(g.cfg)
    g.cfg.full_travel_tolerance=.025
    return g,full


def actor(mode='spherical', **kwargs):
    return ActorCriticB1Z1PACT(93,40,17,186,latent_dim=8,actor_layers=[32,16],
        critic_layers=[32,16],context_layers=[32,16],explicit_decoder_layers=[16],
        force_decoder_layers=[16],grf_decoder_layers=[16],film_v02_enabled=True,
        film_profile_conditioning=kwargs.pop('film_profile_conditioning',True),
        film_ee_error_coordinates=mode,film_ee_spherical_scale=(2.,3.,4.),
        film_ee_cartesian_scale=(2.,1.,.5), **kwargs)


@pytest.mark.parametrize('direction', [[1.,0.,0.],[-1.,0.,0.],[1.,-1.,1.]])
def test_nonbinary_weighted_dls(direction):
    g,_=geo()
    j=torch.eye(3).unsqueeze(0)
    q=torch.zeros(1,3)
    limits=torch.tensor([[[-.13,.18],[-.18,.13],[-.23,.23]]])
    demand=torch.tensor([direction])*.03
    raw=(j.transpose(-1,-2)@torch.linalg.solve(j@j.transpose(-1,-2)+g.cfg.dls_damping**2*torch.eye(3),demand[...,None])).squeeze(-1)
    room=torch.where(raw>=0,limits[...,1]-g.cfg.joint_margin,g.cfg.joint_margin*-1-limits[...,0])
    w=(room/g.cfg.joint_headroom).clamp(0,1).square()
    assert ((w>0)&(w<1)).all()
    expected=(j*w[:,None]).transpose(-1,-2)@torch.linalg.solve(
        (j*w[:,None])@j.transpose(-1,-2)+g.cfg.dls_damping**2*torch.eye(3),demand[...,None])
    torch.testing.assert_close(g._travel_step(q,j,limits,demand),expected.squeeze(-1))


def test_arm_fk_jacobian_matches_full_and_finite_difference():
    g,full=geo()
    full=full+torch.randn_like(full)*.1
    ee,j,_,_=g.forward(full)
    arm=full[:,g.arm_ids]
    p,h=g.arm_position_jacobian(arm)
    torch.testing.assert_close(p,ee,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(h,j,atol=1e-6,rtol=1e-5)
    for k in range(arm.shape[1]):
        plus=arm.clone();minus=arm.clone();plus[:,k]+=.001;minus[:,k]-=.001
        fd=(g.arm_position_jacobian(plus)[0]-g.arm_position_jacobian(minus)[0])/.002
        torch.testing.assert_close(fd,h[:,:,k],atol=1e-4,rtol=.01)


def test_refinement_recovers_reachable_curved_displacements_and_keeps_margins():
    torch.manual_seed(7)
    g,full=geo()
    full=full[:1].repeat(256,1)
    full[:,g.arm_ids]+=torch.randn(256,len(g.arm_ids))*.3
    ee,j,_,_=g.forward(full);q=full[:,g.arm_ids]
    limits=q.new_tensor([-3.,3.]).expand(*q.shape,2)
    target_q=(q+torch.randn_like(q)*.4).clamp(-2.9,2.9)
    desired=g.arm_points(target_q)[:,-1]
    base=torch.zeros_like(ee);quat=ee.new_tensor([0,0,0,1]).expand(len(q),-1);yaw=q.new_zeros(len(q))
    g.cfg.full_travel_refinements=0
    _,one,e0=g.travel_witness(desired,q,j,limits,ee,base,quat,yaw)
    g.cfg.full_travel_refinements=3
    dq,refined,e1=g.travel_witness(desired,q,j,limits,ee,base,quat,yaw)
    assert (e1<=e0).all() and (refined&~one).any()
    assert ((q+dq>=limits[...,0]+g.cfg.joint_margin)&(q+dq<=limits[...,1]-g.cfg.joint_margin)).all()
    assert torch.equal(g.last_travel_diagnostics['recovered'],refined&~one)


def test_elevated_twenty_cm_forward_and_collision_rejection():
    g,full=geo()
    q=full.new_tensor([[-.01722699,.8381332,-.9308541,-.1805108,-.1569915,1.0085572]])
    full=full[:1].clone();full[:,g.arm_ids]=q
    ee,j,arm,legs=g.forward(full)
    assert ee[0,2]>.6
    target=ee+ee.new_tensor([.2,0.,0.])
    limits=q.new_tensor([-3.,3.]).expand(*q.shape,2)
    zero=torch.zeros_like(ee);quat=q.new_tensor([[0.,0.,0.,1.]]);yaw=q.new_zeros(1)
    g.cfg.full_travel_refinements=0
    _,one,_=g.travel_witness(target,q,j,limits,ee,zero,quat,yaw)
    g.cfg.full_travel_refinements=3
    dq,ok,error=g.travel_witness(target,q,j,limits,ee,zero,quat,yaw)
    assert not one.item() and ok.item() and error.item()<.01
    g.cfg.full_travel_check=True
    start=g.point_clearance(ee,arm,legs)
    # Even a recovered numerical witness must not bypass a forbidden box.
    forbidden=g.target_path_allowed(target,ee,q,j,limits,ee,start,arm,legs,zero,quat,yaw,zero,
        lower=target[0]-.01,upper=target[0]+.01,underground=-2.)
    assert not forbidden.item()


def test_travel_refinement_task_body_frame_consistency():
    from legged_gym.envs.b1z1.directional_compliance import task_position,rotate_yaw
    from legged_gym.utils.math_utils import quat_apply
    g,full=geo();ee,j,_,_=g.forward(full);q=full[:,g.arm_ids]
    limits=q.new_tensor([-3.,3.]).expand(*q.shape,2)
    target=ee+ee.new_tensor([.18,-.02,.03])
    zero=torch.zeros_like(ee);identity=q.new_tensor([0.,0.,0.,1.]).expand(3,-1)
    expected=g.travel_witness(target,q,j,limits,ee,zero,identity,q.new_zeros(3))
    yaw=q.new_tensor([-.8,0.,1.2]);roll=q.new_tensor([.1,-.2,.3])
    quat=torch.stack(((roll/2).sin()*(yaw/2).cos(),(roll/2).sin()*(yaw/2).sin(),
                      (roll/2).cos()*(yaw/2).sin(),(roll/2).cos()*(yaw/2).cos()),-1)
    base=q.new_tensor([[2.,3.,.5],[-1.,2.,.4],[.2,.3,.6]])
    measured=task_position(quat_apply(quat,ee)+base,base,yaw)
    desired=task_position(quat_apply(quat,target)+base,base,yaw)
    rotated=rotate_yaw(quat_apply(quat[:,None].expand(-1,6,-1).reshape(-1,4),
        j.transpose(1,2).reshape(-1,3)).reshape(3,6,3),yaw,True).transpose(1,2)
    actual=g.travel_witness(desired,q,rotated,limits,measured,base,quat,yaw)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)


def test_cartesian_scaling_and_common_origin():
    transform=EETrackingError('cartesian',(2.,3.,4.),(2.,1.,.5))
    command=torch.tensor([[.7,.4,-.2],[.5,-.2,.7]])
    estimate=torch.tensor([[.4,-.2,.3],[.6,.3,-.5]])
    scale=torch.tensor([2.,3.,4.]); origin=torch.tensor([.23,-.1,.45])
    expected=((sphere2cart(command)+origin)-(sphere2cart(estimate)+origin))*torch.tensor([2.,1.,.5])
    torch.testing.assert_close(transform(command*scale,estimate*scale),expected)
    torch.testing.assert_close(EETrackingError()(command*scale,estimate*scale),(command-estimate)*scale)


@pytest.mark.parametrize('mode',['spherical','cartesian'])
def test_history_replay_reset_and_deployment(mode,tmp_path):
    torch.manual_seed(4)
    m=actor(mode)
    core=DifferentialPACTCore(m,dict(base_soft=.1,ee_soft=.05,clip_obs=100.))
    traced=torch.jit.trace(core,(torch.zeros(3,93),torch.zeros(3,186),torch.zeros(3,5,6)))
    artifact=tmp_path/'core.pt';traced.save(str(artifact));core=torch.jit.load(str(artifact))
    hist=torch.randn(3,186); state=torch.zeros(3,5,6)
    for _ in range(7):
        obs=torch.randn(3,93);obs[:,-18:-6].sigmoid_()
        expected=m.act_inference(obs,hist)
        actual,state,*_=core(obs,hist,state)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(state,m._film_history)
    m.reset(torch.tensor([True,False,False]))
    assert not m._film_history[0].any()
    obs=torch.randn(3,93)
    a=m.act(obs,hist);context=m.last_context
    old=m.get_actions_log_prob(a).detach().clone();history=m._film_history.clone()
    m.update_distribution(obs,hist,latent_noise=context['latent_noise'],
        film_tracking_history=context['film_tracking_history'])
    torch.testing.assert_close(m.get_actions_log_prob(a),old)
    torch.testing.assert_close(m._film_history,history)
    m.action_mean.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert m.film.network[0].in_features==52
    m2=actor(mode);m2.load_state_dict(m.state_dict())


def test_checkpoint_convention_cannot_change_silently_and_nonfilm_is_unchanged():
    spherical,cartesian=actor(),actor('cartesian')
    for target,source in ((spherical,cartesian),(cartesian,spherical)):
        with pytest.raises(ValueError,match='coordinates/scales'):
            target.load_state_dict(source.state_dict(),strict=False)
    changed=actor('cartesian');changed._film_coordinates_contract[-1]=9
    with pytest.raises(ValueError,match='coordinates/scales'):
        cartesian.load_state_dict(changed.state_dict())
    for mode in ('none','concat'):
        a=actor(conditioning_mode=mode,film_profile_conditioning=False)
        b=actor('cartesian',conditioning_mode=mode,film_profile_conditioning=False)
        b.load_state_dict(a.state_dict())
        assert b.ee_tracking_error.mode=='spherical'
        obs=torch.randn(3,93);h=torch.randn(3,186)
        torch.testing.assert_close(a.act_inference(obs,h),b.act_inference(obs,h))
