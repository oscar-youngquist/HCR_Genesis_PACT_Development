"""Compare baseline coefficients to the production HardPACT schedule."""
from types import SimpleNamespace as NS

import pytest

from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg
from legged_gym.envs.go2.go2_pact.go2_pact import Go2PACT
from test_beyond_robustness_rewards import fixture as br_fixture
from test_mule_rewards_curriculum import fixture as mule_fixture
from legged_gym.envs.go2.go2_mule.mule_rewards import NATIVE_CURRICULUM


@pytest.mark.parametrize('fixture', [br_fixture, mule_fixture])
@pytest.mark.parametrize('warmup,duration,iteration', [
    (0,12000,0), (0,12000,3000), (0,12000,6000), (0,12000,12000),
    (0,12000,15000), (2,4,0), (2,4,2), (2,4,4), (2,0,1), (2,0,2),
])
def test_matches_hardpact(fixture, warmup, duration, iteration):
    engine,_=fixture(additions=True)
    source=GO2HardPACTCfg.rewards
    curriculum=source.reward_curriculum
    schedule=engine.spec['curriculum']
    assert schedule == dict(enabled=source.use_reward_curriculum,
        warmup=curriculum.warmup_steps,duration=curriculum.curr_steps,
        bounds={k:list(curriculum.curr_reward_bounds[k]) for k in curriculum.curr_reward_keys})
    schedule.update(warmup=warmup,duration=duration)
    reference=NS(use_reward_curriculum=True,reward_warmup_steps=warmup,
        reward_curr_steps=duration,reward_curr_keys=curriculum.curr_reward_keys,
        reward_curr_bounds=curriculum.curr_reward_bounds,
        reward_scales={k:getattr(source.scales,k)*engine.dt for k in curriculum.curr_reward_keys},
        dt=engine.dt,cfg=NS(sim=NS(console_debug=False)))
    Go2PACT.step_reward_curriculum(reference,iteration)
    engine.begin_iteration(iteration)
    actual=engine.coefficients()
    for key,weight in reference.reward_scales.items():
        if fixture is br_fixture:
            assert actual[key]*engine.dt == pytest.approx(weight)
        else:
            assert actual[key]['nominal']*engine.dt == pytest.approx(weight)
            assert actual[key]['adaptive']*engine.dt == pytest.approx(weight if key in NATIVE_CURRICULUM else 0.)
    # Terms outside the shared schedule retain their method-specific coefficients.
    for key,term in engine.spec['terms'].items():
        if key not in schedule['bounds']:
            assert actual[key] == term['coefficient' if fixture is br_fixture else 'coefficients']
    schedule['enabled']=False
    assert engine.coefficients() == {k:v['coefficient' if fixture is br_fixture else 'coefficients']
        for k,v in engine.spec['terms'].items()}
