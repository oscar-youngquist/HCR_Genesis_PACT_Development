"""Raw branch likelihoods, iteration-held residuals, and portable ramp state."""
from copy import deepcopy
from dataclasses import replace
import pytest
import torch
from test_mule_learning import runner, assert_equal
from test_mule_rewards_curriculum import curriculum_env
from rsl_rl.modules.mule_introduction import AdaptiveIntroduction
from rsl_rl.modules.actor_critic_mule import RolloutContext
from legged_gym.envs.go2.go2_mule.go2_mule_config import Go2MULECfgPPO


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(1);torch.manual_seed(17)
    yield
    torch.set_num_threads(previous)


def test_default_small_mean_independent_noise_and_entire_sample_composition():
    r=runner('joint_adaptation',adaptive_ramp_iterations=2,latent_dim=16)
    actor=r.alg.model.adaptive_actor
    for layer in (actor.mean[-3], actor.mean[-1]):
        assert layer.weight.std().item()==pytest.approx(.001,rel=.1)
        assert not layer.bias.count_nonzero()
    output=actor.mean(torch.randn(8,actor.mean[0].in_features))
    assert output.abs().max()<.001
    output.sum().backward()
    for layer in (actor.mean[-3], actor.mean[-1]):
        assert layer.weight.grad.abs().sum()>0
    actor.zero_grad(set_to_none=True)
    torch.testing.assert_close(actor.std,torch.full((12,),.1))
    nominal=torch.randn(3,12);residual=.1*torch.randn(3,12)
    for alpha in (0.,.5,1.):
        r.alg.model.adaptive_alpha=alpha
        command=r.alg.model.compose_actions(nominal,residual,r.standing_position)
        torch.testing.assert_close(command.combined_raw,nominal+alpha*residual)
        torch.testing.assert_close(command.position_target,r.standing_position+r.config.action_scale*command.combined_raw.clamp(-r.config.clip_actions,r.config.clip_actions))
        assert command.adaptive_raw is residual and command.adaptive_alpha==alpha


def test_legacy_initialization_metadata_restores_trained_weights():
    r=runner('joint_adaptation',latent_dim=16)
    with torch.no_grad():
        r.alg.model.adaptive_actor.mean[-3].weight.fill_(.15)
        r.alg.model.adaptive_actor.mean[-1].weight.fill_(.25)
    state=deepcopy(r.alg.model.state_dict())
    state['_extra_state']['contract']['adaptive_initial_mean']='zero final layer'
    restored=runner('joint_adaptation',latent_dim=16)
    restored.alg.model.load_state_dict(state)
    for index in (-3,-1):
        torch.testing.assert_close(restored.alg.model.adaptive_actor.mean[index].weight,
                                   r.alg.model.adaptive_actor.mean[index].weight)


def test_cosine_completed_updates_roundtrip_and_fixed_rollout_alpha(tmp_path):
    r=runner(nominal_warmup_iterations=1,adaptive_ramp_iterations=2)
    expected=(0.,0.,.5,1.,1.)
    for i,alpha in enumerate(expected):
        before=deepcopy(r.alg.optimizers['adaptive'].state_dict())
        before_weights=deepcopy(r.alg.model.adaptive_actor.state_dict())
        _,performance=r.collect_rollout()
        assert r.alg.model.adaptive_alpha==pytest.approx(alpha)
        data=r.alg.storage.data
        torch.testing.assert_close(data['adaptive_alpha'],torch.full_like(data['adaptive_alpha'],alpha))
        # Replay collection-sized rows: avoid changing GEMM batch shape in this
        # strict likelihood check (float32 reductions depend on batch shape).
        for t in range(r.config.num_steps_per_env):
            batch={key:value[t] for key,value in data.items()}
            evaluated=r.alg.model.evaluate_actions(batch['observations'],batch['adaptive_history'],RolloutContext(batch['context_velocity'],batch['context_latent']),batch['nominal_raw'],batch['adaptive_raw'],phase=r.alg.model.phase)
            torch.testing.assert_close(evaluated.nominal_log_prob,batch['log_probs'][:,0],atol=2e-6,rtol=0)
            if r.alg.model.phase=='joint_adaptation':
                torch.testing.assert_close(evaluated.adaptive_log_prob,batch['log_probs'][:,1],atol=2e-6,rtol=0)
        # Real queue execution is the previously issued, already composed target.
        same_episode=~(data['terminated'][0]|data['timed_out'][0])
        torch.testing.assert_close(data['executed_target'][1,same_episode],data['issued_target'][0,same_episode])
        assert not data['executed_target'][1,~same_episode].count_nonzero()
        scheduler=deepcopy(r.alg.schedulers['adaptive'])
        r.alg.update();r.alg.update_entropy(performance)
        assert r.alg.model.adaptive_alpha==pytest.approx(alpha)
        if alpha==0:
            assert_equal(before,r.alg.optimizers['adaptive'].state_dict())
            assert_equal(before_weights,r.alg.model.adaptive_actor.state_dict())
            assert_equal(scheduler,r.alg.schedulers['adaptive'])
        path=tmp_path/f'ramp-{i}'/'model.pt';r.save(path)
        restored=runner(nominal_warmup_iterations=1,adaptive_ramp_iterations=2)
        restored.load(path,resume_mode='exact')
        assert_equal(restored.alg.introduction.state_dict(),r.alg.introduction.state_dict())
        r=restored
    assert r.alg.introduction.start_iteration==1 and r.alg.introduction.completion_iteration==3


def test_gate_restores_during_ramp_settling_and_progression():
    e=curriculum_env();intro=AdaptiveIntroduction(e.resolved.training)
    evidence=dict(tracking_sum=9.,tracking_count=10,failures=0,exposure=10.,evidence_complete=True)
    previous=0.
    for i in range(8):
        intro.prepare(i,'nominal_only');intro.finish(i+1);e.set_adaptive_introduction(intro.state_dict())
        e.end_iteration(i,evidence)
        if i<4: assert e.domain_rand_curriculum.progress['disturbance']==(0. if i==0 else .2)
        other=curriculum_env();other.set_adaptive_introduction(e.adaptive_introduction)
        other.domain_rand_curriculum.load_state_dict(e.domain_rand_curriculum.state_dict())
        other.last_completed_iteration=e.last_completed_iteration
        assert_equal(e.domain_rand_curriculum.state_dict(),other.domain_rand_curriculum.state_dict())
        assert e.domain_rand_curriculum.progress['disturbance']>=previous
        previous=e.domain_rand_curriculum.progress['disturbance'];e=other
    assert previous>0 # no dependency on payload activation; no deadlock


def test_raw_failure_evidence_deduplicates_and_excludes_timeouts():
    r=runner();old=r.env.step
    def step(command):
        result=old(command)
        return replace(result,curriculum_tracking=torch.ones(3))
    r.env.step=step
    _,e=r.collect_rollout()
    assert e['tracking_sum']==12 and e['tracking_count']==12
    assert e['failures']==2 # rows 1 and 2 fail once; row 0 only times out
    assert e['exposure']==pytest.approx(12*r.config.control_dt) and e['evidence_complete']


def test_invalid_schedule_and_legacy_rejected_without_mutation():
    r=runner();state=r.alg.state_dict();before=deepcopy(r.alg.model.state_dict())
    for changed in ('alpha','legacy'):
        bad=deepcopy(state)
        if changed=='alpha':bad['introduction']['alpha']=.5
        else:bad['version']=1
        with pytest.raises(ValueError):r.alg.load_state_dict(bad)
        assert_equal(before,r.alg.model.state_dict())


def test_alpha_zero_preserves_existing_adam_moments_and_entropy():
    trained=runner('joint_adaptation');trained.learn(1)
    r=runner('joint_adaptation',adaptive_ramp_iterations=2)
    r.alg.model.adaptive_actor.load_state_dict(trained.alg.model.adaptive_actor.state_dict())
    r.alg.optimizers['adaptive'].load_state_dict(trained.alg.optimizers['adaptive'].state_dict())
    r.alg.schedulers['adaptive']=deepcopy(trained.alg.schedulers['adaptive'])
    weights=deepcopy(r.alg.model.adaptive_actor.state_dict())
    moments=deepcopy(r.alg.optimizers['adaptive'].state_dict())
    scheduler=deepcopy(r.alg.schedulers['adaptive'])
    r.learn(1)
    assert_equal(weights,r.alg.model.adaptive_actor.state_dict())
    assert_equal(moments,r.alg.optimizers['adaptive'].state_dict())
    assert_equal(scheduler,r.alg.schedulers['adaptive'])


def test_deployment_retains_checkpoint_alpha_and_ramp_does_not_reinitialize():
    r=runner('joint_adaptation',adaptive_ramp_iterations=2);r.learn(2)
    with torch.no_grad(): r.alg.model.adaptive_actor.mean[-1].bias.fill_(.2)
    before=deepcopy(r.alg.model.adaptive_actor.state_dict())
    r.alg.begin_iteration();assert r.alg.model.adaptive_alpha==1.
    assert_equal(before,r.alg.model.adaptive_actor.state_dict())
    r.alg.model.adaptive_alpha=.5 # emulate an exported mid-ramp policy
    other=runner('joint_adaptation',adaptive_ramp_iterations=2)
    other.alg.model.load_state_dict(r.alg.model.state_dict())
    observation=r.current.actor;history,adaptive_history=r.history.snapshot()
    sample=other.alg.model.inference(observation,history,adaptive_history)
    assert sample.adaptive_alpha==.5
    cmd=other.alg.model.compose_actions(sample.nominal_raw,sample.adaptive_raw,r.standing_position)
    torch.testing.assert_close(cmd.combined_raw,sample.nominal_raw+.5*sample.adaptive_raw)


def test_blend_severity_starts_once_without_resetting_sampling_or_progress():
    e=curriculum_env();intro=AdaptiveIntroduction(e.resolved.training)
    # Realization/cadence belong to the simulator. Changing requested severity
    # must not write these existing bodies or reset their timers.
    e.simulator.realized_severity=torch.zeros(3)
    e.simulator.mass_elapsed=torch.tensor([.1,.2,.3])
    e.simulator.payload_active=torch.zeros(3,dtype=torch.bool)
    before={k:getattr(e.simulator,k).clone() for k in ('realized_severity','mass_elapsed','payload_active')}
    intro.prepare(0,'nominal_only');e.set_adaptive_introduction(intro.state_dict())
    assert e.domain_rand_curriculum.progress['disturbance']==0
    intro.prepare(1,'nominal_only');e.set_adaptive_introduction(intro.state_dict())
    assert intro.alpha==0 and e.domain_rand_curriculum.progress['disturbance']==.2
    assert e.simulator.payload_progress==.2
    assert e.simulator.push_value==pytest.approx(.3) # initial .25 -> final .5 at 20%
    for k,v in before.items():assert_equal(v,getattr(e.simulator,k))
    # Repeated snapshots do not compound nominal push scaling or replay onset.
    e.set_adaptive_introduction(intro.state_dict());assert e.simulator.push_value==pytest.approx(.3)
    # Once restored, saved progress wins, even if it is below the new default.
    e.domain_rand_curriculum.progress['disturbance']=.1
    e.set_adaptive_introduction(intro.state_dict())
    assert e.domain_rand_curriculum.progress['disturbance']==.1


@pytest.mark.parametrize('mode',['higher','fixed','disabled','legacy','zero'])
def test_blend_preserves_existing_and_explicit_severity_modes(mode):
    e=curriculum_env();intro=AdaptiveIntroduction(e.resolved.training)
    expected=0.
    if mode=='higher':
        expected=.6;e.domain_rand_curriculum.progress['disturbance']=expected
    elif mode=='fixed':e.shared.mule.follow_disturbance_curriculum=False
    elif mode=='disabled':e.simulator.use_domainrand_curriculum=False
    elif mode=='legacy':del e.shared.mule.adaptive_blend_severity
    elif mode=='zero':e.shared.mule.adaptive_blend_severity=0.
    intro.prepare(1,'nominal_only');e.set_adaptive_introduction(intro.state_dict())
    assert e.domain_rand_curriculum.progress['disturbance']==expected


def test_blend_severity_parser_defaults_override_and_validation():
    from legged_gym.scripts.train_mule import parser,resolve_run
    c,_,_=resolve_run(parser().parse_args(['--config-dry-run']))
    assert c.training.nominal_warmup_iterations==6000
    assert c.shared.mule.adaptive_blend_severity==.2
    assert c.manifest['adaptive_introduction']['blend_disturbance_severity']==.2
    c,_,_=resolve_run(parser().parse_args(['--adaptive-blend-severity','.35']))
    assert c.shared.mule.adaptive_blend_severity==.35
    for value in ('-.01','1.01','nan','inf'):
        with pytest.raises(ValueError,match='curriculum'):
            resolve_run(parser().parse_args(['--adaptive-blend-severity',value]))
