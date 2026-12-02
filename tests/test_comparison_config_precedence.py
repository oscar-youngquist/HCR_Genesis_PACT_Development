"""Launch resolution: live shared settings < explicitly named file defaults < CLI."""
import json
import pytest
from rsl_rl.beyond_robustness_config import BeyondRobustnessConfig, resolve_beyond_robustness
from legged_gym.envs.go2.go2_mule.go2_mule_config import Go2MULECfgPPO, resolve_go2_mule
from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs
from legged_gym.scripts import train_beyond_robustness, train_mule


@pytest.fixture(params=[(BeyondRobustnessConfig,resolve_beyond_robustness,train_beyond_robustness),
                       (Go2MULECfgPPO,resolve_go2_mule,train_mule)])
def method(request):return request.param


def test_shared_inheritance_is_live_and_fallback_defaults_are_not_overrides(method,monkeypatch):
    config,resolve,_=method
    E,T=make_hard_pact_backend_configs('isaaclab');e,t=E(),T()
    t.runner.max_iterations=17000;t.algorithm.num_learning_epochs=3
    t.policy.init_noise_std=[.6]*12+[.8]*12
    monkeypatch.setattr(config,'max_iterations',29000)
    c=resolve(e,t)
    assert c.training.max_iterations==17000
    assert c.training.num_learning_epochs==c.training.auxiliary_epochs==3
    assert c.training.init_noise_std==(.6,)*12
    assert c.manifest['file_training_overrides']==config.file_training_overrides()
    assert 'hardpact_override_fields' not in c.training.resolved()
    assert t.runner.max_iterations==17000 and t.policy.init_noise_std==[.6]*12+[.8]*12


def test_explicit_file_fields_win_then_runtime_overrides_win(method,monkeypatch):
    config,resolve,script=method
    names=tuple(dict.fromkeys((*config.hardpact_override_fields,'entropy_coef','max_iterations','seed')))
    monkeypatch.setattr(config,'hardpact_override_fields',names)
    monkeypatch.setattr(config,'entropy_coef',.004)
    monkeypatch.setattr(config,'max_iterations',19000)
    monkeypatch.setattr(config,'seed',71)
    c=resolve()
    assert c.training.entropy_coef==.004 and c.training.max_iterations==19000
    assert c.training.seed==c.payload.seed==71
    runtime={'entropy_coef':.003,'max_iterations':18000,'seed':72}
    args=script.parser().parse_args(['--training-overrides',json.dumps(runtime),'--config-dry-run'])
    other,_,_=script.resolve_run(args)
    assert other.training.entropy_coef==.003 and other.training.max_iterations==18000
    assert other.training.seed==other.payload.seed==72
    if config is BeyondRobustnessConfig:
        assert c.training.student_reinforcement_start_iteration==17000
        assert other.training.student_reinforcement_start_iteration==16000


def test_removing_explicit_field_restores_inheritance(method,monkeypatch):
    config,resolve,_=method
    E,T=make_hard_pact_backend_configs('isaaclab');e,t=E(),T()
    t.algorithm.entropy_coef=.008;t.algorithm.adaptive_ent_bounds=[.002,.009]
    monkeypatch.setattr(config,'hardpact_override_fields',tuple(n for n in config.hardpact_override_fields
        if n not in ('entropy_coef','adaptive_ent_bounds')))
    c=resolve(e,t)
    assert c.training.entropy_coef==.008 and c.training.adaptive_ent_bounds==(.002,.009)


@pytest.mark.parametrize('name',['not_a_setting','hardpact_override_fields'])
def test_unknown_field_fails_before_simulator(method,monkeypatch,name):
    config,resolve,_=method
    monkeypatch.setattr(config,'hardpact_override_fields',(name,))
    with pytest.raises(ValueError,match='Invalid HardPACT override field'):resolve()


def test_production_defaults_preserve_method_overrides_and_shared_budgets():
    br=resolve_beyond_robustness();mule=resolve_go2_mule()
    _,T=make_hard_pact_backend_configs('isaaclab');shared=T()
    assert br.training.entropy_coef==BeyondRobustnessConfig.entropy_coef
    assert br.training.adaptive_ent_bounds==BeyondRobustnessConfig.adaptive_ent_bounds
    assert br.training.learning_rate==BeyondRobustnessConfig.learning_rate
    assert br.training.phase_recipe=='two_phase'
    assert br.training.max_iterations==mule.training.max_iterations==shared.runner.max_iterations
    assert br.training.student_reinforcement_start_iteration==shared.runner.max_iterations-2000
    assert mule.training.entropy_coef==shared.algorithm.entropy_coef
    assert mule.training.init_noise_std==tuple(shared.policy.init_noise_std[:12])
    assert mule.training.nominal_warmup_iterations==Go2MULECfgPPO.nominal_warmup_iterations
    assert mule.training.adaptive_max_noise_std==Go2MULECfgPPO.adaptive_max_noise_std
    assert mule.shared.mule.adaptive_blend_severity==.2
