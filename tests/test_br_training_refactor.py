"""BR numerical boundaries, ownership, transforms, phase and survival contracts."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
import torch
from test_beyond_robustness import make,collect,inputs,changed,cpu_threads
from test_beyond_robustness_runner import make as runner
from rsl_rl.beyond_robustness_config import resolve_beyond_robustness
from rsl_rl.br_training.policy_updates import gaussian_kl,bounded_lr
from rsl_rl.br_training.curriculum_evidence import ReadinessSurvivalGate


@pytest.mark.parametrize('phase',['teacher_student','student_reinforcement'])
def test_critic_gradient_and_parameter_ownership(phase):
    a=make(phase);collect(a);b=next(a.storage.batches(1));m=a.actor_critic
    before={k:v.clone() for k,v in m.state_dict().items()}
    _,value=m.evaluate_batch(b,phase)
    a._step(value.square().mean(),a.critic_optimizer,a.critic_parameters,1.)
    for name,p in m.named_parameters():
        if not name.startswith('critic.'):
            assert p.grad is None
            assert torch.equal(p,before[name])
    assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items() if k.startswith('critic.'))
    m.zero_grad(set_to_none=True)
    policy,_,_=a._losses(b);policy.backward()
    for role in ('actor','privileged_encoder','history_encoder','load_estimator','critic'):
        active=role=='actor' or role==('privileged_encoder' if phase=='teacher_student' else 'history_encoder')
        assert any(p.grad is not None and p.grad.count_nonzero() for p in getattr(m,role).parameters())==active


def test_exact_kl_bounds_and_critic_fixed_after_stop():
    m=torch.randn(8,12);s=torch.ones_like(m)
    assert gaussian_kl(m,s,m,s).eq(0).all()
    assert bounded_lr(1e-4,0.,.01,1e-5,3e-4)==1e-4
    assert bounded_lr(1e-5,1.,.01,1e-5,3e-4)==1e-5
    assert bounded_lr(3e-4,.001,.01,1e-5,3e-4)==3e-4
    a=make();collect(a)
    with torch.no_grad(): a.actor_critic.actor[-1].bias.add_(10)
    before=deepcopy(a.actor_critic.actor.state_dict());critic=deepcopy(a.actor_critic.critic.state_dict())
    metrics=a.update()
    assert metrics['policy_updates']==0 and metrics['policy_updates_skipped']==4
    assert metrics['critic_updates']==4 and metrics['policy_stopped_kl']==1
    assert not changed(before,a.actor_critic.actor) and changed(critic,a.actor_critic.critic)
    assert a.critic_optimizer.param_groups[0]['lr']==a.config.learning_rate/3
    assert a.load_optimizer.param_groups[0]['lr']==a.config.auxiliary_learning_rate


def test_transform_padding_and_physical_labels():
    a=make();o,s,p,l=inputs();o[:,9:21]=torch.tensor(a.config.input_transform['nominal_pose'])
    a.act(o,s,p,l);b=a.pending;m=a.actor_critic
    h=m.transform.history(b['history'],b['history_valid']).reshape(3,3,45)
    assert h[:,:2].eq(0).all() and h[:,-1,9:21].eq(0).all()
    assert torch.equal(b['load_labels'],l) and torch.equal(b['observations'],o)
    torch.testing.assert_close(m.act_inference(o,b['history'],b['history_valid']),
        m.distribution(o,b['history'],'student_reinforcement',history_valid=b['history_valid']).mean,rtol=0,atol=0)
    raw=p.clone();raw[:,0]*=2
    assert not torch.equal(m.transform.parameters_input(p),m.transform.parameters_input(raw))
    assert torch.equal(m.estimate_load(b['history'],b['history_valid']),m.load_estimator(h.flatten(1)))


@pytest.mark.parametrize('field',range(4))
def test_one_invalid_consumed_environment(field):
    a=make();x=inputs();x[field][1,0]=float('nan')
    with pytest.raises(FloatingPointError,match='indices \\[1\\]'): a.act(*x)
    assert a.storage.step==0 and a.pending is None


def test_terminal_nan_reward_is_not_masked_by_done():
    a=make();a.act(*inputs())
    with pytest.raises(FloatingPointError,match='reward'):
        a.process_env_step(torch.tensor([0.,float('nan'),1.]),torch.ones(3,dtype=torch.bool))
    assert a.storage.step==0
    with pytest.raises(RuntimeError): a.checkpoint_state()


def test_nan_gradient_aborts_before_step():
    a=make();collect(a);before=deepcopy(a.actor_critic.actor.state_dict())
    handle=a.actor_critic.actor[-1].weight.register_hook(lambda g:g*float('nan'))
    with pytest.raises(FloatingPointError,match='gradient'): a.update()
    handle.remove()
    assert not changed(before,a.actor_critic.actor)
    with pytest.raises(RuntimeError): a.checkpoint_state()


def test_invalid_bootstrap_and_extreme_finite_features():
    a=make();x=inputs();x[0][0,0]=float('inf')
    with pytest.raises(FloatingPointError): a.bootstrap_values(*x)
    x=inputs();x[0].fill_(1e10)
    assert a.actor_critic.transform.observations(x[0]).abs().max()<=100
    x=inputs();a.act(*x);a.process_env_step(torch.zeros(3),torch.zeros(3,dtype=torch.bool))
    a.storage.rewards[0,0]=float('nan')
    for _ in range(2): a.act(*x);a.process_env_step(torch.zeros(3),torch.zeros(3,dtype=torch.bool))
    with pytest.raises(FloatingPointError,match='returns'): a.compute_returns(*x)


def test_checkpoint_preflight_rejects_without_mutation():
    a=make();collect(a);a.update();state=deepcopy(a.checkpoint_state());other=make()
    before=deepcopy(other.actor_critic.state_dict())
    state['optimizer']['param_groups'][0]['name']='critic'
    with pytest.raises(ValueError,match='ownership'): other.load_checkpoint_state(state)
    assert not changed(before,other.actor_critic)
    state=deepcopy(a.checkpoint_state());state['input_contract']['critic_latent']='live'
    with pytest.raises(ValueError,match='contract'): other.load_checkpoint_state(state)
    assert not changed(before,other.actor_critic)
    state=deepcopy(a.checkpoint_state());state['schema_version']=2
    with pytest.raises(ValueError,match='legacy'): other.load_checkpoint_state(state)


def gate():
    c=resolve_beyond_robustness().environment.domain_rand
    c.disturbance_gate_window_iterations=2;c.disturbance_gate_min_env_seconds=10
    c.disturbance_settling_iterations=0;c.min_reward_to_step=.5
    return ReadinessSurvivalGate(c)


def test_gate_windows_zero_failures_deterioration_and_resume():
    g=gate();assert not g.finish(0,True,.9,10,0,10)
    assert not g.finish(1,True,.9,10,0,10)
    g.finish(2,True,.9,10,0,10)
    assert g.gate and g.failure_reference==0
    restored=gate();restored.load_state_dict(g.state_dict())
    for i in range(3,7):
        assert g.finish(i,True,.3,10,3,10)==restored.finish(i,True,.3,10,3,10)
    assert not g.gate and g.tracking_reference==.9 and g.failure_reference==0
    old=g.state_dict();assert not g.finish(6,True,1.,10,0,10);assert g.state_dict()==old
    assert not g.finish(9,True,.9,10,0,10)
    assert not g.finish(10,True,None,0,None,0)


def test_gate_insufficient_exposure_holds():
    g=gate()
    for i in range(8): assert not g.finish(i,True,.99,1,0,.01)
    assert not g.gate


def test_production_recipe_and_switch_persist(tmp_path):
    c=resolve_beyond_robustness().training
    assert c.phase_recipe=='two_phase'
    assert c.student_reinforcement_start_iteration==c.max_iterations-2000
    r=runner(student_reinforcement_start_iteration=1)
    r.learn(1);r.save(tmp_path/'teacher.pt');r.learn(1)
    assert r.alg.completed_student_updates==1 and r.alg.phase_updates==1
    r.save(tmp_path/'student.pt')
    other=runner(student_reinforcement_start_iteration=1)
    other.load(tmp_path/'student.pt')
    assert other.alg.completed_student_updates==1 and other.alg.training_phase=='student_reinforcement'
    assert other.cfg.student_reinforcement_start_iteration==1


def test_student_freezes_difficulty_but_resets_still_run():
    from legged_gym.envs.go2.go2_beyond_robustness import IsaacLabBeyondRobustnessEnv as Env
    from rsl_rl.br_training.domain_randomization import BRDomainRandCurriculum
    e=object.__new__(Env);e.cfg=resolve_beyond_robustness().environment
    e.domain_rand_curriculum=BRDomainRandCurriculum(e.cfg)
    e.last_completed_iteration=-1;e.command_streak=12
    e.set_training_phase('student_reinforcement')
    before=deepcopy(e.domain_rand_curriculum.state_dict())
    e.end_iteration(16000,.99,100,failures=0,exposure=100)
    assert e.domain_rand_curriculum.state_dict()['progress']==before['progress']
    assert e.command_streak==12
    e.init_done=True;e.clock=0;e.max_episode_length=1
    e._expand_command_curriculum_ranges=lambda:pytest.fail('Commands expanded in student phase')
    e._reset_command_curriculum(torch.tensor([0]))


def test_gate_is_connected_to_br_payload_progress():
    from legged_gym.envs.go2.go2_beyond_robustness import IsaacLabBeyondRobustnessEnv as Env
    from rsl_rl.br_training.domain_randomization import BRDomainRandCurriculum
    e=object.__new__(Env);e.cfg=resolve_beyond_robustness().environment
    d=e.cfg.domain_rand;d.push_warmup=0;d.step_interval=1
    d.use_joint_dynamics_curriculum=False;d.use_mass_com_curriculum=False
    d.disturbance_gate_window_iterations=1;d.disturbance_gate_min_env_seconds=1
    e.cfg.commands.curriculum=False;e.command_streak=0;e.last_completed_iteration=-1
    e.domain_rand_curriculum=BRDomainRandCurriculum(e.cfg)
    e.simulator=NS(use_domainrand_curriculum=True)
    published=[];e._apply_domain_rand_curriculum_state=lambda:None
    e._publish_payload_stage=lambda:published.append(e.domain_rand_curriculum.progress['disturbance'])
    for i in range(3):e.end_iteration(i,.99,100,failures=0,exposure=100)
    assert published and published[-1]>0
    before=published[:];e.set_training_phase('student_reinforcement')
    for i in range(3,10):e.end_iteration(i,.99,100,failures=0,exposure=100)
    assert published==before


def test_frozen_terrain_does_not_touch_simulator():
    from rsl_rl.br_training.locomotion_services import LocomotionServices
    # No simulator is required because neither promotion nor demotion may run.
    LocomotionServices._update_terrain_curriculum(NS(curricula_frozen=True),torch.tensor([0]))


def test_invalid_std_value_and_checkpoint_buffers():
    with pytest.raises(FloatingPointError,match='positive'):
        gaussian_kl(torch.zeros(1,12),torch.zeros(1,12),torch.zeros(1,12),torch.ones(1,12))
    a=make();hook=a.actor_critic.critic.register_forward_hook(lambda m,x,y:y*float('nan'))
    with pytest.raises(FloatingPointError,match='critic value'):a.bootstrap_values(*inputs())
    hook.remove()
    state=deepcopy(a.checkpoint_state());state['model_state_dict']['transform.observation_scale'][0]*=2
    before=deepcopy(a.actor_critic.state_dict())
    with pytest.raises(ValueError,match='transform buffers'):a.load_checkpoint_state(state)
    assert not changed(before,a.actor_critic)


def test_preserved_production_knobs_and_cli_budgets():
    from legged_gym.scripts.train_beyond_robustness import parser,resolve_run
    from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs
    E,T=make_hard_pact_backend_configs('isaaclab');e,t=E(),T()
    c,_,_=resolve_run(parser().parse_args(['--max-iterations','17000','--config-dry-run']))
    assert c.training.student_reinforcement_start_iteration==15000
    for key in ('num_learning_epochs','entropy_coef','auxiliary_learning_rate','max_grad_norm'):
        assert getattr(c.training,key)==getattr(t.algorithm,key)
    assert c.environment.control.action_scale==e.control.action_scale
    assert c.environment.normalization.clip_actions==e.normalization.clip_actions
    assert c.environment.br_reward['curriculum']['duration']==e.rewards.reward_curriculum.curr_steps
    c,_,_=resolve_run(parser().parse_args(['--smoke','--num-envs','2']))
    assert c.training.student_reinforcement_start_iteration==1 and c.training.max_iterations==2
    assert c.payload.mass_initial==(1.,1.)
    with pytest.raises(ValueError):resolve_run(parser().parse_args(['--max-iterations','2']))
