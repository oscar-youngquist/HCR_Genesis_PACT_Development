import torch
import pytest
from types import SimpleNamespace as NS
from rsl_rl.b1z1_training_supervision import (
    relative_exposure_weights, protection_weights, protected_penalty,
    balanced_sample_weights, reconstruction_terms, calibrate_cartesian_weight)


def test_relative_exposure_retains_balance_after_large_counts():
    exposure=torch.tensor([[1e6,4e6,16e6],[0.,0.,0.]])
    w=relative_exposure_weights(exposure)
    assert w[0,0]>w[0,1]>w[0,2]
    assert (w>=.5).all() and (w<=2).all()
    torch.testing.assert_close(w[1],torch.ones(3))
    torch.testing.assert_close(w[0],relative_exposure_weights(exposure[:1]*1000)[0],atol=1e-6,rtol=1e-6)


def test_signed_protection_penalty_is_bounded_and_unloaded_zero():
    profile=torch.tensor([[0.,1.,.2,.8,0.,1.]]).repeat(3,1)
    force=torch.tensor([[40.,-40.,0.],[-40.,40.,0.],[0.,0.,0.]])
    weights=protection_weights(force,profile)
    torch.testing.assert_close(weights,torch.tensor([[0.,.8,0.],[1.,.2,0.],[0.,0.,0.]]))
    penalty=protected_penalty(torch.ones(3,3),torch.ones(3,3),force,profile,torch.ones(3,3))
    assert (penalty>=0).all() and (penalty<=1).all() and penalty[2]==0
    assert not protected_penalty(torch.ones(3,3),torch.ones(3,3),force,profile,torch.zeros(3,3)).any()


def test_balanced_weights_mean_bounds_and_unloaded_retention():
    for n in (1,2,1000):
        load=torch.arange(n)==0;onset=load.clone()
        w=balanced_sample_weights(load,onset)
        torch.testing.assert_close(w.mean(),torch.tensor(1.))
        assert (w>=.5-1e-7).all() and (w<=2+1e-7).all()
        if n>2:assert w[0]>w[1]


def test_cartesian_measured_labels_scaling_and_gradient_calibration():
    torch.manual_seed(4)
    cfg=dict(ee_sphere_scale=[.5,1.,1.3],base_wrench_scale=[.1]*6,ee_force_scale=.1,
             reconstruction_cartesian_scale_m=.1,reconstruction_balance_enabled=True)
    labels=torch.zeros(50,23);labels[:,3:6]=torch.tensor([.3,.4,.1]);labels[:3,12]=4.
    pred=dict(ee_position=(labels[:,3:6]+.03*torch.randn(50,3)).requires_grad_(),
              base_wrench=torch.ones(50,6,requires_grad=True),ee_force=torch.ones(50,3,requires_grad=True))
    t=reconstruction_terms(pred,labels,cfg)
    w=calibrate_cartesian_weight(pred['ee_position'],labels[:,3:6],t['sample_weights'][:,0],cfg)
    gs=torch.autograd.grad(t['ee_position'],pred['ee_position'],retain_graph=True)[0]
    gc=torch.autograd.grad(w*t['cartesian'],pred['ee_position'],retain_graph=True)[0]
    torch.testing.assert_close(gc.norm()/gs.norm(),torch.tensor(.25))
    sum(t[k] for k in ('ee_position','base_wrench','ee_force','cartesian')).backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in pred.values())
    equal={**pred,'ee_position':labels[:,3:6]}
    assert reconstruction_terms(equal,labels,cfg)['cartesian']==0
    cfg['reconstruction_balance_enabled']=False
    t=reconstruction_terms(pred,labels,cfg)
    torch.testing.assert_close(t['ee_position'],torch.nn.functional.mse_loss(pred['ee_position'],labels[:,3:6]))


def sampler_fixture(n=120):
    from legged_gym.envs.b1z1.pilot_profile_finetune import TargetedInteractions
    from legged_gym.envs.b1z1.pilot_interactions import InteractionCfg
    options=dict(version=2,settling_timeout_s=10.,pose_attempts=8,smoke=False,
        onset_s=8.,settle_tolerance_m=.08,family_weights=[.3,.3,.2,.1,.1],coefficient_range=[.4,1.],
        random_ramps_enabled=True,ramp_range_s=(.25,1.),recovery_s=3.,relative_exposure_enabled=True,
        exposure_smoothing_s=1.,exposure_weight_bounds=(.5,2.),recruitment_proposals_enabled=True,
        recruitment_retry_rounds=1,diagnostics_enabled=True)
    e=NS(device='cpu',num_envs=n,dt=.02,max_episode_length=1000,
        cfg=NS(profile_finetune=options,compliance=NS(ee_gain=[.005]*3,probe_distance=.04,
            workspace_margin=[.05,.1,.1],full_travel_tolerance=.025),
            commands=NS(heading_command=False,apply_ee_external_forces=True)),
        finetune_schedule={'targeted_fraction':1.},commands=torch.zeros(n,6),
        ee_goal_sphere=torch.tensor([.55,0.,0.]).repeat(n,1),
        collision_lower_limits=torch.tensor([-.9,-.2,-.7]),collision_upper_limits=torch.tensor([.1,.2,-.05]),
        underground_limit=-.7,traj_total_timesteps=torch.ones(n),traj_timesteps=torch.ones(n),
        goal_timer=torch.ones(n)*100,episode_length_buf=torch.ones(n)*400,external_force_scale=1.,
        ee_force_ext_world=torch.zeros(n,3),base_force_ext_world=torch.zeros(n,3),base_torque_ext_world=torch.zeros(n,3))
    e.compliance=NS(profile=torch.zeros(n,12),bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]]),coverage=NS(weights=None))
    e.collision_check=lambda ids:torch.zeros(len(ids),dtype=torch.bool)
    e.simulator=NS(ee_pos=torch.zeros(n,3),base_pos=torch.zeros(n,3),base_quat=torch.tensor([0.,0.,0.,1.]).repeat(n,1))
    e.compliance.nominal=lambda _: (e.simulator.ee_pos,None)
    cfg=InteractionCfg();cfg.plateau_range=[3.,5.]
    native=NS(env=e,cfg=cfg,controlled=torch.zeros(n,dtype=torch.bool),
        reset=lambda ids:None,keep_commands=lambda ids:None,apply=lambda output,ids,ee:None)
    return e,TargetedInteractions(native)


def test_paired_ramps_recovery_and_partial_resets(monkeypatch):
    from legged_gym.envs.b1z1.b1z1_pact import capability
    e,s=sampler_fixture();torch.manual_seed(31);ids=torch.arange(e.num_envs);s.reset(ids)
    assert (s.ramp>=.25).all() and (s.ramp<=1).all() and s.ramp.std()>.1
    torch.testing.assert_close(s.ramp[::2],s.ramp[1::2])
    monkeypatch.setattr(capability,'qualify',lambda env,ids,*args,**kw:(torch.ones(len(ids),dtype=torch.bool),torch.zeros(len(ids),4)))
    output=torch.zeros(e.num_envs,3);s.apply(output,ids,True)
    assert not output.any()
    e.episode_length_buf+=60;s.apply(output,ids,True)
    valid=~s.rejected&(s.target_family!=4)
    torch.testing.assert_close(output[valid].norm(dim=-1),s.force[valid])
    old=s.ramp[8:].clone();s.reset(ids[:8]);torch.testing.assert_close(s.ramp[8:],old)
    e.episode_length_buf.fill_(850);s.apply(output,ids,True)
    assert not output.any()  # >=3 seconds left until episode end


def test_retry_requires_both_realized_qualifications_and_preserves_base(monkeypatch):
    from legged_gym.envs.b1z1.b1z1_pact import capability
    e,s=sampler_fixture(4);s.reset(torch.arange(4))
    s.target_family.fill_(2);s.rejected.zero_();s.direction[:]=torch.tensor([1.,0.,0.])
    s.coefficient.fill_(1.);s.force.fill_(40.)
    e.compliance.profile[:,:6]=0;e.compliance.profile[:,1]=1.
    e.compliance.profile[::2,6:10]=.5;e.compliance.profile[1::2,6:]=0
    base=e.compliance.profile[:,6:].clone()
    def qualified(env,ids,direction,*args,**kw):
        ok=direction[:,1]>.9
        # One pair has no common qualifying direction and must not load.
        ok &= ids<2
        return ok,torch.stack((ok.float(),ok.float()*0,ok.float()*0,ok.float()*0),-1)
    monkeypatch.setattr(capability,'qualify',qualified)
    output=torch.zeros(4,3);s.apply(output,torch.arange(4),True)
    assert not s.rejected[:2].any() and s.rejected[2:].all()
    torch.testing.assert_close(s.direction[:2],torch.tensor([[0.,1.,0.]]).expand(2,-1))
    torch.testing.assert_close(e.compliance.profile[:,6:],base)
    assert s.retry_statistics[:2].tolist()==[4.,2.]
    e.episode_length_buf+=60;s.apply(output,torch.arange(4),True)
    assert (output[:2,1]>0).all() and not output[2:].any()


def test_actual_load_phase_signed_reversal_and_reset():
    e,s=sampler_fixture(4)
    s.ramp.fill_(.25);s.capture_load_phase();assert not s.transient.any()
    e.ee_force_ext_world[:,0]=40.
    for _ in range(30):s.capture_load_phase()
    assert not s.transient.any()
    e.ee_force_ext_world[:,0]=-40.;s.capture_load_phase()
    assert s.transient[:,0].all() and not s.transient[:,1:].any()
    e.base_torque_ext_world[:,2]=2.;s.capture_load_phase();assert s.base_transient.all()
    s.reset(torch.tensor([1]));assert not s.transient[1].any() and s.transient[0,0]


def test_real_geometry_keeps_original_restriction_threshold():
    from test_b1z1_compliance_review import actual_urdf_task
    from legged_gym.envs.b1z1.b1z1_pact.capability import qualify
    g,q,ee,c=actual_urdf_task();e=c.env;e.compliance=c
    from legged_gym.utils.b1z1_experiment import materialize
    g.cfg=materialize(g.cfg);g.cfg.full_travel_tolerance=.025
    ids=torch.tensor([0,0,1,1,2,2]);direction=torch.tensor([[1.,0.,0.],[-1.,0.,0.]]).repeat(3,1)
    args=(e,ids,direction,torch.ones(6)*40,torch.full((6,),2),torch.ones(6))
    a,x=qualify(*args)
    assert torch.equal(a,x[:,:3].amax(-1)>.5)
    assert torch.isfinite(x).all()


def test_onset_storage_is_optional_and_follows_shuffled_rows():
    from rsl_rl.storage.rollout_storage_b1z1_pact import RolloutStorageB1Z1PACT as Storage
    s=Storage(4,2,3,3,3,2,23,23,180)
    assert s.reconstruction_onset is None
    for step in range(2):
        t=Storage.Transition()
        for name in ('observations','critic_observations','histories','actions','mu','sigma','values',
                     'log_probs','explicit_targets','latent_noise','nominal_torque','next_privileged','dynamics_state'):
            setattr(t,name,torch.zeros_like(getattr(s,name)[0]))
        t.observations[:,0]=torch.arange(4)+step*4
        t.reconstruction_onset=(t.observations[:,:1]%2==0)
        t.rewards=torch.zeros(4);t.dones=torch.zeros(4,dtype=torch.bool)
        s.add(t)
    for batch in s.mini_batches(2,2):
        assert torch.equal(batch['reconstruction_onset'],batch['observations'][:,:1]%2==0)


def test_reconstruction_updates_estimators_not_actor():
    from test_b1z1_sampled_context import make_model
    model=make_model(False)
    context=model.decode_context(model.context_encoder(torch.randn(8,162),sample=False))
    labels=torch.randn(8,23)*.1
    cfg=dict(ee_sphere_scale=[.5,1.,1.3],base_wrench_scale=[.1]*6,ee_force_scale=.1,
             reconstruction_balance_enabled=True)
    terms=reconstruction_terms(context,labels,cfg,torch.arange(8)<3)
    loss=sum(terms[k] for k in ('ee_position','base_wrench','ee_force'))+.001*terms['cartesian']
    loss.backward()
    for module in (model.context_encoder,model.explicit_decoder,model.physics_decoder.force):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
    for group in model.get_optim_groups()[0]:
        assert all(p.grad is None for p in group['params'])


def test_independent_config_flags_and_no_new_config_class():
    from legged_gym.utils.b1z1_experiment import materialize
    from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact_config import B1Z1PACTCfg,B1Z1PACTCfgPPO
    from legged_gym.envs.b1z1.b1z1_pact.training_curriculum import configure
    env=materialize(B1Z1PACTCfg());train=materialize(B1Z1PACTCfgPPO())
    assert not hasattr(env,'training_improvements')
    for key in ('relative_exposure_enabled','random_ramps_enabled','protected_transient_enabled',
                'recruitment_proposals_enabled','reconstruction_cartesian_enabled','reconstruction_balance_enabled'):
        setattr(env.tracking_curriculum,key,False)
    configure(env,train)
    assert env.profile_finetune['version']==2
    assert not hasattr(env.rewards.scales,'protected_ee_transient')
    assert not train.algorithm.reconstruction_cartesian_enabled
    assert not train.algorithm.reconstruction_balance_enabled
