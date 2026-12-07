"""PACT contracts, signed coverage and shared-mechanics regression tests."""
import copy
import pytest
import torch
import legged_gym.envs
from legged_gym.utils.task_registry import task_registry
from legged_gym.utils.b1z1_experiment import materialize
from rsl_rl.utils.b1z1_training_checkpoint import plain
from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
from legged_gym.envs.b1z1.b1z1_pact.training_curriculum import configure,schedule,validate
from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact_config import B1Z1PACTCfg
from legged_gym.envs.b1z1.compliance_task import configure as compliance_config,configure_algorithm
from legged_gym.envs.b1z1.pilot_profile_finetune import force_directions,permitted_coefficients,pair_all
from legged_gym.envs.b1z1.directional_compliance import signed_response
from legged_gym.dynamics.b1z1_joint_mechanics import correct,stiction_uncertain,WIDTH


@pytest.mark.parametrize('variant',[4,5,6,7,8,9,10,11,13,14,15])
def test_resolved_config_and_ablation_isolation(variant):
    feature=B1Z1_PACT_ABLATIONS[variant];task=feature.task_name
    before=plain(task_registry.env_cfgs[task]);tb=plain(task_registry.train_cfgs[task])
    env=materialize(task_registry.env_cfgs[task]);train=materialize(task_registry.train_cfgs[task])
    algorithm=plain(train.algorithm)
    configure(env,train);compliance_config(env)
    cfg=plain(train.algorithm);configure_algorithm(cfg,env)
    for flag in ('actor_phys_enabled','representation_pinn_enabled','actor_phys_pos_fk_enabled','actor_phys_arm_feedforward_enabled'):
        assert cfg.get(flag)==algorithm.get(flag)
    assert env.env.num_envs==before['env']['num_envs']
    # The IsaacLab B1Z1 adapter resolves physics dt from control dt/decimation.
    assert env.control.dt==pytest.approx(.02)
    assert env.control.decimation==before['control']['decimation']
    assert plain(env.domain_rand)==before['domain_rand']
    assert env.compliance.enabled and env.compliance.full_travel_check
    assert train.policy.conditioning_mode==tb['policy']['conditioning_mode']
    if train.policy.conditioning_mode=='film':assert train.policy.film_profile_conditioning
    assert train.algorithm.actor_phys_pos_fk_deadband==.025
    assert env.profile_finetune['version']==2
    assert plain(task_registry.env_cfgs[task])==before
    assert plain(task_registry.train_cfgs[task])==tb


def test_schedules_do_not_use_migration_or_freezing():
    cfg=materialize(B1Z1PACTCfg.tracking_curriculum)
    assert schedule(cfg,0)['targeted_fraction']==0
    midpoint=(cfg.tracking_start+cfg.tracking_end)/2
    assert schedule(cfg,midpoint)['tracking_ee_sigma']==pytest.approx((cfg.sigma_initial+cfg.sigma_final)/2)
    end=schedule(cfg,1)
    assert end['targeted_fraction']==.6 and end['fk_deadband']==pytest.approx(.010)
    cfg.fk_final=.005
    assert schedule(cfg,1)['fk_deadband']==pytest.approx(.005)
    for field,value in (('tracking_end',.4),('sigma_final',float('nan')),('plateau_range',(1.,2.))):
        bad=materialize(B1Z1PACTCfg.tracking_curriculum);setattr(bad,field,value)
        with pytest.raises(ValueError):validate(bad)


def test_all_signed_diagonals_and_profile_preprocessing():
    d=force_directions()
    assert len(d)==18 and len(torch.unique(d,dim=0))==18
    torch.testing.assert_close(d.norm(dim=-1),torch.ones(18))
    assert (d[6:].ne(0).sum(-1)==2).all()
    for vector in d:assert torch.isclose(d,-vector).all(-1).any()
    profile=torch.zeros(18,6)
    index=2*torch.arange(3)[None]+(d>0).long()
    profile.scatter_(1,index,(d!=0).float())
    torch.testing.assert_close(signed_response(40*d,profile,[.005]*3),.2*d)
    torch.testing.assert_close(signed_response(-40*d,profile,[.005]*3),torch.zeros_like(d))
    c=permitted_coefficients(d[6:],torch.full((12,),3),torch.arange(12)%2,torch.ones(12))
    assert (c.ne(0).sum(-1)==1).all()


def test_realized_armature_damping_not_controller_torque_and_gradients():
    n=3;mass=torch.eye(25).repeat(n,1,1);bias=torch.zeros(n,25)
    q=torch.ones(n,19)*.2;velocity=torch.ones(n,25)*.4
    packet=torch.zeros(n,WIDTH)
    packet[:,:19]=torch.tensor([0.,.015,.03])[:,None]
    packet[:,19:38]=torch.tensor([0.,.4,.8])[:,None]
    packet[:,38:57]=2.;packet[:,57:76]=.1
    packet[:,95:114]=.2 # Static effort alone must NOT become .2*sign(v).
    m,h=correct(mass,bias,q,velocity,packet)
    torch.testing.assert_close(m[:,6:,6:].diagonal(dim1=-2,dim2=-1),1+packet[:,:19])
    torch.testing.assert_close(h[:,6:],packet[:,19:38]*.4+torch.ones(n,19)*.2)
    assert not stiction_uncertain(packet,velocity).any()
    assert stiction_uncertain(packet,velocity*0).all()
    torque=torch.randn(n,25,requires_grad=True)
    predicted=velocity+.02*torch.linalg.solve(m,(torque-h).unsqueeze(-1)).squeeze(-1)
    predicted.square().sum().backward()
    assert torch.isfinite(torque.grad).all() and torque.grad.abs().sum()>0
    # Exact algebraic oracle at range endpoints, not a simulator-accuracy claim.
    acceleration=torch.randn(n,25)
    required=(m@acceleration[...,None]).squeeze(-1)+h
    torch.testing.assert_close(torch.linalg.solve(m,(required-h)[...,None]).squeeze(-1),acceleration)


def test_full_travel_witness_short_and_impossible_request():
    from test_b1z1_directional_compliance import geometry
    g,full=geometry();ee,j,arm,legs=g.forward(full);q=full[:,g.arm_ids]
    g.cfg.full_travel_tolerance=.025
    limits=q.new_tensor([-3.,3.]).expand(*q.shape,2)
    zero=torch.zeros_like(ee);quat=ee.new_tensor([0.,0.,0.,1.]).expand(len(q),-1)
    yaw=torch.zeros(len(q))
    dq,ok,error=g.travel_witness(ee,q,j,limits,ee,zero,quat,yaw)
    assert ok.all() and error.max()<1e-5
    _,ok,_=g.travel_witness(ee+ee.new_tensor([2.,0.,0.]),q,j,limits,ee,zero,quat,yaw)
    assert not ok.any()


def test_pair_rejection_keeps_both_descriptors_out():
    ok=torch.tensor([[True,False],[False,True],[True,True]])
    actual=pair_all(ok,torch.tensor([0,0,1]),2)
    assert not actual[:2].any() and actual[2].all()


def test_fresh_sampler_pairs_base_crossing_rejections_and_actual_exposure(monkeypatch):
    from types import SimpleNamespace as NS
    from legged_gym.envs.b1z1.pilot_interactions import InteractionCfg
    from legged_gym.envs.b1z1.pilot_profile_finetune import TargetedInteractions
    from legged_gym.envs.b1z1.b1z1_pact import capability
    n=2400
    e=NS(device='cpu',num_envs=n,dt=.02,max_episode_length=1000,
        cfg=NS(profile_finetune=dict(version=2,settling_timeout_s=10.,pose_attempts=8,smoke=False,
            onset_s=8.,settle_tolerance_m=.08,family_weights=[.3,.3,.2,.1,.1],coefficient_range=[.4,1.]),
            compliance=NS(ee_gain=[.005]*3),commands=NS(heading_command=False,apply_ee_external_forces=True)),
        finetune_schedule={'targeted_fraction':1.},commands=torch.zeros(n,6),
        ee_goal_sphere=torch.tensor([.55,0.,0.]).repeat(n,1),
        collision_lower_limits=torch.tensor([-.9,-.2,-.7]),collision_upper_limits=torch.tensor([.1,.2,-.05]),
        underground_limit=-.7,traj_total_timesteps=torch.ones(n),traj_timesteps=torch.ones(n),
        goal_timer=torch.ones(n)*100,episode_length_buf=torch.ones(n)*400,external_force_scale=1.)
    e.compliance=NS(profile=torch.zeros(n,12),bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]]),coverage=NS(weights=None))
    e.collision_check=lambda ids:torch.zeros(len(ids),dtype=torch.bool)
    e.simulator=NS(ee_pos=torch.zeros(n,3),base_pos=torch.zeros(n,3),base_quat=torch.tensor([0.,0.,0.,1.]).repeat(n,1))
    e.compliance.nominal=lambda _: (e.simulator.ee_pos,None)
    interaction=InteractionCfg();interaction.plateau_range=[3.,5.]
    native=NS(env=e,cfg=interaction,controlled=torch.zeros(n,dtype=torch.bool),
        reset=lambda ids:None,keep_commands=lambda ids:None,apply=lambda output,ids,ee:None)
    torch.manual_seed(123);s=TargetedInteractions(native);ids=torch.arange(n);s.reset(ids)
    for family in range(5):
        mask=(s.target_family==family)&~s.rejected
        assert s.base_enabled[mask].any() and (~s.base_enabled[mask]).any()
    assert set(s.direction_id[(s.target_family==3)&~s.rejected].tolist())==set(range(6,18))
    for first in range(0,n,2):
        assert s.rejected[first]==s.rejected[first+1]
        if not s.rejected[first]:
            torch.testing.assert_close(e.ee_goal_sphere[first],e.ee_goal_sphere[first+1])
            torch.testing.assert_close(s.direction[first],s.direction[first+1])
    old=s.direction[20:].clone();s.reset(ids[:20]);torch.testing.assert_close(old,s.direction[20:])
    # Reject every realized setup: no scheduled force may leak through.
    monkeypatch.setattr(capability,'qualify',lambda env,ids,*args:
        (torch.zeros(len(ids),dtype=torch.bool),torch.ones(len(ids),4)))
    out=torch.ones(n,3);s.apply(out,ids,True)
    e.episode_length_buf+=50;s.apply(out,ids,True)
    assert not out.any() and s.qualification_failed.sum()>0
    # A separate deterministic machinery sequence supplies adequate realized
    # setups, then exercises the unchanged ramp/hold/release timing.
    monkeypatch.setattr(capability,'qualify',lambda env,ids,*args:
        (torch.ones(len(ids),dtype=torch.bool),torch.zeros(len(ids),4)))
    e.episode_length_buf.fill_(400);s.reset(ids);s.apply(out,ids,True)
    assert not out.any()  # ramp starts at zero, not immediately at peak
    e.episode_length_buf+=50;s.apply(out,ids,True)
    eligible=~s.rejected&(s.target_family!=4)
    assert eligible.any()
    torch.testing.assert_close(out[eligible].norm(dim=-1),s.force[eligible])
    assert (s.plateau[eligible]>=3).all() and (s.plateau[eligible]<=5).all()
    protected=eligible&(s.target_family==1)
    assert not signed_response(out[protected],e.compliance.profile[protected,:6],[.005]*3).any()
    e.episode_length_buf.fill_(950);s.apply(out,ids,True)
    assert not out.any()  # no next load during explicit recovery
    e.episode_length_buf.fill_(1000);s.apply(out,ids,True)
    assert not out.any()


def test_corrected_mechanics_cache_reaches_both_pinn_consumers():
    from types import SimpleNamespace as NS
    from rsl_rl.algorithms.b1z1_bard_pinn import mechanics
    initial=torch.zeros(2,51);initial[:,6]=1
    state=torch.zeros(2,180+WIDTH);state[:,180:199]=.015
    seen=[]
    class Backend:
        def evaluate(self,*args,**kw):
            seen.append(kw)
            m,h=correct(torch.eye(25).repeat(2,1,1),torch.zeros(2,25),args[2],initial[:,26:51],kw['joint_mechanics'])
            return NS(mass_matrix=m,bias=h,foot_jacobians=torch.zeros(2,4,6,25),
                ee_jacobian=torch.zeros(2,6,25),base_jacobian=torch.zeros(2,6,25))
    fixed=mechanics(Backend(),dict(rollout_initial_state=initial,dynamics_state=state))
    assert len(seen)==1 and not fixed.mass_matrix.requires_grad
    torch.testing.assert_close(fixed.mass_matrix[:,6:,6:].diagonal(dim1=-2,dim2=-1),torch.ones(2,19)*1.015)


def test_corrected_backend_forward_uses_one_rhs_and_keeps_torque_gradient():
    from types import SimpleNamespace as NS
    from legged_gym.dynamics.bard_b1z1_dynamics import BardB1Z1DynamicsBackend
    calls=[]
    packet=torch.zeros(2,WIDTH);packet[:,:19]=.015
    class Backend:
        def evaluate(self,*args):
            calls.append(args[-1])
            return NS(mass_matrix=torch.eye(25).repeat(2,1,1)*2,
                      bias=torch.ones(2,25)*.2,generalized_contacts=torch.ones(2,25)*.3)
    a=torch.randn(2,25,requires_grad=True);p=torch.zeros(2,3)
    value=BardB1Z1DynamicsBackend.forward_dynamics(Backend(),p,torch.zeros(2,4),torch.zeros(2,19),
        p,p,torch.zeros(2,19),a,torch.zeros(2,4,3),p,torch.zeros(2,6),joint_mechanics=packet)
    torch.testing.assert_close(value,(a+.1)/2)
    value.sum().backward();torch.testing.assert_close(a.grad,torch.ones_like(a)*.5)
    assert len(calls)==1 and calls[0] is packet


def test_finite_travel_limiter_filter_and_release_share_accepted_state():
    from test_b1z1_compliance_review import actual_urdf_task
    g,q,ee,task=actual_urdf_task()
    for cfg in (g.cfg,task.reference.cfg):
        cfg.full_travel_check=True;cfg.full_travel_tolerance=.025
        cfg.max_offset_norm=.30
    task.env.ee_force_ext_world[:]=ee.new_tensor([0.,20.,0.])
    for _ in range(25):
        task.begin()
        torch.testing.assert_close(task.reference.delta,task.target.position-ee)
        torch.testing.assert_close(task.reference.rate,task.target.velocity)
        assert torch.isfinite(task.target.velocity).all()
        assert task.reference.delta.norm(dim=-1).max()<=.300001
    peak=task.reference.delta.norm(dim=-1)
    assert peak.min()>0
    task.env.ee_force_ext_world.zero_()
    for _ in range(100):task.begin()
    assert (task.reference.delta.norm(dim=-1)<peak).all()
