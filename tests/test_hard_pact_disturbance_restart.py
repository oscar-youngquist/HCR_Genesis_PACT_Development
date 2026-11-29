"""Explicit continuation restart: CPU-only, no physics or training."""
from copy import deepcopy
from types import SimpleNamespace as NS
import pytest
import torch

from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg, GO2HardPACTCfgPPO
from legged_gym.envs.go2.go2_hard_pact.domain_rand_curriculum import HardPACTDomainRandCurriculum
from rsl_rl.utils import hard_pact_checkpoint as hc, training_checkpoint as tc


def prepare(monkeypatch):
    cfg = GO2HardPACTCfg()
    # Explicit continuation settings, independent of fresh-training defaults.
    cfg.domain_rand.push_warmup=18000
    cfg.domain_rand.disturbance_settling_iterations=2000
    cfg.domain_rand.disturbance_progress_delta=.00375
    cfg.domain_rand.disturbance_survival_ratio=2.
    d = HardPACTDomainRandCurriculum(cfg)
    domain = d.state_dict()
    domain['progress']['disturbance'] = .55
    contract = dict(environment=dict(settings=dict(domain_rand=tc.plain(cfg.domain_rand))),
                    config=dict(algorithm=tc.plain(GO2HardPACTCfgPPO.algorithm)))
    saved = deepcopy(contract)
    saved['environment']['settings']['domain_rand'].update(push_warmup=9500,
        disturbance_settling_iterations=1000, disturbance_progress_delta=.0025,
        disturbance_survival_ratio=1.2)
    saved['config']['algorithm'].update(lambda_projection=.1,lambda_qp_velocity_xy=.3,lambda_qp_velocity_yaw=.3)
    state = dict(contract=saved, next_iteration=16000,
        qp_curriculum=dict(intervention=dict(progress=1.)),
        transferable_progress=dict(domain=domain, terrain=[5,6], commands={'x':3}),
        models={'weights':torch.randn(2)},optimizers={'moments':torch.randn(2)},rng={'x':42})
    monkeypatch.setattr(tc,'contract',lambda r:contract)
    runner = NS(env=NS(cfg=cfg))
    result, report = hc.restart_disturbance(runner,state,.25)
    return cfg,state,result,report,runner


def test_restart_preserves_learning_and_other_curricula(monkeypatch):
    cfg,old,new,report,r = prepare(monkeypatch)
    for key in ('models','optimizers','rng','qp_curriculum'):
        assert new[key] is old[key]
    assert old['transferable_progress']['domain']['progress']['disturbance']==.55
    assert new['transferable_progress']['domain']['progress']['disturbance']==.25
    assert new['transferable_progress']['terrain']==old['transferable_progress']['terrain']
    assert new['transferable_progress']['domain']['sequence']['failure_ratio']==2.
    assert len(report['contract_overrides'])==7
    for bad in (-1,1,float('nan')):
        with pytest.raises(ValueError): hc.restart_disturbance(r,old,bad)
    old['qp_curriculum']['intervention']['progress']=.9
    with pytest.raises(ValueError,match='completed'): hc.restart_disturbance(r,old,.25)


def test_hold_ramp_pause_and_resume(monkeypatch):
    cfg,old,new,report,r = prepare(monkeypatch)
    d=HardPACTDomainRandCurriculum(cfg)
    d.load_state_dict(new['transferable_progress']['domain'])
    def step(c,i,valid=True):
        c.advance(i,.8 if valid else None,qp_complete=True,tracking_count=100,
                  failures=1,exposure=2000)
    for i in range(16000,18000):
        step(d,i)
        assert d.progress['disturbance']==.25
    resumed=HardPACTDomainRandCurriculum(cfg);resumed.load_state_dict(deepcopy(d.state_dict()))
    full=None
    for i in range(18000,24000):
        step(d,i);step(resumed,i)
        assert d.progress==resumed.progress
        assert d.sequence.state_dict()==resumed.sequence.state_dict()
        if d.progress['disturbance']==1. and full is None:full=i
    assert 19990<=full<=20010
    print('full-disturbance absolute update:',full,'remaining updates:',23999-full)
    paused=HardPACTDomainRandCurriculum(cfg);paused.load_state_dict(new['transferable_progress']['domain'])
    for i in range(16000,18001):step(paused,i)
    before=paused.progress.copy()
    for i in range(18001,18201):step(paused,i,False)
    assert paused.progress==before


def test_real_load_preserves_optimizer_moments_and_rejects_other_changes(tmp_path):
    from dataclasses import replace
    from test_training_state_transfer import hard, prime, assert_equal
    from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
    def fixture():
        r=hard()
        r.env.cfg=GO2HardPACTCfg()
        r.env.training_environment_contract=lambda:dict(settings=tc.plain(r.env.cfg))
        r.train_cfg['algorithm'].update(lambda_projection=.01,lambda_qp_velocity_xy=.01,lambda_qp_velocity_yaw=.01)
        r.env.progress['domain']=HardPACTDomainRandCurriculum(r.env.cfg).state_dict()
        r.env.progress['domain']['progress']['disturbance']=.55
        r.alg.qp_config=replace(r.alg.qp_config,qp_update_mode='curriculum_substeps')
        r.qp_curriculum=QPCurriculum(r.alg.qp_config)
        r.qp_curriculum.intervention.progress=1.
        r.current_learning_iteration=16000
        return r
    source=fixture();prime(source)
    source.env.cfg.domain_rand.disturbance_survival_ratio=1.2
    source.env.cfg.domain_rand.disturbance_settling_iterations=1000
    source.train_cfg['algorithm']['lambda_projection']=.1
    path=tmp_path/'source'/'model.pt';source.save(path)
    saved=torch.load(path,weights_only=False)[tc.KEY]
    target=fixture()
    target.load(path,restart_disturbance_progress=.25)
    for name,opt in tc.optimizers(target).items():assert_equal(saved['optimizers'][name],opt.state_dict())
    for name,model in tc.modules(target).items():assert_equal(saved['models'][name],model.state_dict())
    assert target.current_learning_iteration==16000
    assert target.env.progress['domain']['progress']['disturbance']==.25
    assert target.env.progress['domain']['sequence']['completion_iteration']==15999
    assert target.qp_curriculum.intervention.progress==1.
    target.save(tmp_path/'continued'/'model.pt')
    resumed=fixture();resumed.load(tmp_path/'continued'/'model.pt')
    assert_equal(target.env.progress,resumed.env.progress)
    incompatible=fixture();incompatible.train_cfg['policy']['history']=21
    original=deepcopy(incompatible.alg.actor_critic.state_dict())
    with pytest.raises(ValueError,match='contract'):
        incompatible.load(path,restart_disturbance_progress=.25)
    assert_equal(original,incompatible.alg.actor_critic.state_dict())
