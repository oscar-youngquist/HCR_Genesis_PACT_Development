from types import SimpleNamespace as NS
import torch
import pytest
from liquid_collection.rss_policies import PositionPolicy

def test_hardpact_no_qp_records_heads_without_changing_action():
    from liquid_collection.rss_policies import HardPACTPolicy
    class Heads:
        def predict_grf(self,z,x,t,current):return t+current+10
        def predict_wrench(self,z,x,t):return t[:,:6]+20
        def grf_to_physical(self,x):return x*2
        def wrench_to_physical(self,x):return x*3
    class Model:
        physics_estimator=Heads()
        def act_inference(self,obs,hist):
            self.cenet_z=obs[:,:2];self.cenet_torso_velo=torch.ones(2,12)
            return torch.ones(2,24)*.123
    obs=torch.zeros(2,57)
    env=NS(_hard_pact_rollout_qp_enabled=False,get_observations=lambda:(obs,obs),
           simulator=NS(hard_pact_executed_torque=lambda:torch.ones(2,12)*7),episode_length_buf=torch.tensor([0,4]))
    policy=HardPACTPolicy.__new__(HardPACTPolicy);policy.env=env;policy.model=Model()
    previous=torch.ones(2,12)*7;previous[0]=0
    env._pending_action_replay_transition={"previous_executed_torque":previous,"nominal_torque":torch.zeros(2,12)}
    policy._pre_sim_step=lambda actions:actions
    action=policy.act(0)
    assert not hasattr(policy,"shadow_predictions") # delay-selected inputs are not ready yet
    policy._prepare_shadow_predictions(action)
    torch.testing.assert_close(action,torch.ones(2,24)*.123)
    assert policy.shadow_predictions['torque'][0].eq(0).all()
    assert policy.shadow_predictions['torque'][1].eq(7).all()
    assert policy.shadow_predictions['grf'][1].eq(34).all()
    assert policy.shadow_predictions['wrench'][1].eq(81).all()


def environment():
    n=2
    jac=torch.zeros(n,6,18)
    for k in range(4):jac[:,:3,6+3*k:9+3*k]=torch.eye(3)
    robot=NS(get_ang=lambda:torch.zeros(n,3),links=list(range(4)),get_jacobian=lambda link:jac)
    simulator=NS(hard_pact_base_quat_xyzw=lambda:torch.tensor([[0.,0.,0.,1.]]).expand(n,-1),
        hard_pact_joint_state=lambda:(torch.zeros(n,12),torch.zeros(n,12)),_robot=robot,
        _global_gravity=torch.tensor([[0.,0.,-1.]]).expand(n,-1),_feet_indices=list(range(4)),
        _dof_indices=list(range(6,18)),hard_pact_executed_torque=lambda:torch.zeros(n,12),
        default_dof_pos=torch.zeros(1,12))
    cfg=NS(noise=NS(noise_scales=NS(ang_vel=.1,gravity=.02,dof_pos=.03,dof_vel=.1),noise_level=1.),
           normalization=NS(clip_actions=100.),control=NS(action_scale=.25))
    return NS(num_envs=n,device='cpu',simulator=simulator,cfg=cfg,commands=torch.zeros(n,3))


@pytest.mark.parametrize('kind',['br','mule'])
def test_frozen_native_adapter_reset_and_no_truth(kind):
    torch.set_num_threads(1)
    if kind=='br':
        from rsl_rl.beyond_robustness_config import BeyondRobustnessConfig
        from rsl_rl.modules.actor_critic_beyond_robustness import ActorCriticBeyondRobustness
        cfg=BeyondRobustnessConfig(history_length=2);model=ActorCriticBeyondRobustness(cfg)
        algorithm=dict(config=cfg.resolved(),model_state_dict=model.state_dict())
    else:
        from legged_gym.envs.go2.go2_mule.go2_mule_config import Go2MULECfgPPO
        from legged_gym.envs.go2.go2_mule.mule_schema import MULESchema
        from rsl_rl.modules.actor_critic_mule import ActorCriticMULE
        cfg=Go2MULECfgPPO(schema=MULESchema(history_length=2),optimization_phase='joint_adaptation')
        model=ActorCriticMULE(cfg);model.adaptive_alpha=.37
        algorithm=dict(config=cfg.resolved(),model=model.state_dict(),phase=model.phase)
    env=environment();adapter=PositionPolicy(kind,env,{'algorithm':algorithm},[{'noise_seed':1},{'noise_seed':2}],False)
    with torch.no_grad():action=adapter.act(0)
    assert action.shape==(2,12) and torch.isfinite(action).all()
    assert all(not p.requires_grad for p in adapter.model.parameters())
    # This fixture deliberately contains no privileged state, true load or GRF.
    keep=adapter.history[0].clone();adapter.reset(torch.tensor([1]))
    torch.testing.assert_close(adapter.history[0],keep)
    assert not adapter.history[1].any() and not adapter.previous[1].any()
    if kind=='mule':assert adapter.model.phase=='joint_adaptation' and adapter.model.adaptive_alpha==.37


@pytest.mark.parametrize('kind',['br','mule'])
def test_native_adapter_clips_cached_sensor_draws_before_history(kind):
    from dataclasses import replace
    env=environment();env.sensor_noise_tape=torch.full((2,2,45),1e8)
    if kind=='br':
        from rsl_rl.beyond_robustness_config import BeyondRobustnessConfig
        from rsl_rl.beyond_robustness_schema import BeyondRobustnessInputSchema
        from rsl_rl.modules.actor_critic_beyond_robustness import ActorCriticBeyondRobustness
        cfg=BeyondRobustnessConfig(history_length=2,input_schema=BeyondRobustnessInputSchema(actor_clip=5.))
        model=ActorCriticBeyondRobustness(cfg)
        alg=dict(config=cfg.resolved(),model_state_dict=model.state_dict())
    else:
        from legged_gym.envs.go2.go2_mule.go2_mule_config import Go2MULECfgPPO
        from legged_gym.envs.go2.go2_mule.mule_schema import MULESchema
        from rsl_rl.modules.actor_critic_mule import ActorCriticMULE
        cfg=Go2MULECfgPPO(schema=MULESchema(history_length=2,clip_observations=5.))
        model=ActorCriticMULE(cfg);alg=dict(config=cfg.resolved(),model=model.state_dict(),phase=model.phase)
    adapter=PositionPolicy(kind,env,{'algorithm':alg},[{'noise_seed':1},{'noise_seed':2}],True)
    before=[g.get_state() for g in adapter.generators]
    with torch.no_grad():adapter.act(0)
    assert adapter.observation.abs().max()<=5.
    torch.testing.assert_close(adapter.history[:,-1],adapter.observation)
    for old,g in zip(before,adapter.generators):torch.testing.assert_close(old,g.get_state())
