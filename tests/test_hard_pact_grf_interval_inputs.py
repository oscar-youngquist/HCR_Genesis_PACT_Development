"""Interval-causal GRF inputs and measured complete-swing supervision."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from rsl_rl.modules.hard_pact_physics import DeploymentPhysicsHeads, GRFSwingConfig, migrate_grf_v2_state_dict
from legged_gym.envs.go2.go2_hard_pact.grf import IntervalGRFProcessor, GRFProcessingConfig
from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT


def heads():
    return DeploymentPhysicsHeads(latent_dim=4, explicit_dim=12,
        grf_hidden_layers=(8,), wrench_hidden_layers=(8,), grf_scale_n=[100.]*12,
        wrench_scale=[100.]*6, wrench_qp_clip=[100.]*6,
        grf_swing=GRFSwingConfig(True,.5,.4))


def test_two_torques_detached_current_changes_only_grf():
    h=heads()
    z=torch.randn(2,4,requires_grad=True)
    e=torch.randn(2,12,requires_grad=True)
    previous=torch.randn(2,12,requires_grad=True)
    current=torch.randn(2,12,requires_grad=True)
    a=h(z,e,previous,current); b=h(z,e,previous,current+10)
    assert not torch.equal(a.grf_normalized,b.grf_normalized)
    torch.testing.assert_close(a.wrench_raw_normalized,b.wrench_raw_normalized,atol=0,rtol=0)
    gradients=torch.autograd.grad(a.grf_normalized.square().sum(),(z,e,previous,current),allow_unused=True)
    assert gradients[0].abs().sum()>0 and gradients[1:]==(None,None,None)


def test_interval_or_retains_partial_contact_and_force_even_when_average_cancels():
    p=IntervalGRFProcessor(2,4,'cpu',torch.float32,GRFProcessingConfig())
    p.begin_interval()
    f=torch.zeros(2,4,3)
    f[0,1,2]=10. # partial measured contact
    f[0,2,2]=4.  # conditioned force below the contact threshold
    p.update_substep(f)
    p.update_substep(-f) # cancelling force is still not complete swing
    p.update_substep(torch.zeros_like(f))
    mask=(~p.interval_loaded & (p.interval_count.squeeze(-1)>0)).detach()
    assert mask.tolist()==[[True,False,False,True],[True]*4]
    torch.testing.assert_close(p.end_interval(),torch.zeros_like(f))
    p.reset(torch.tensor([0]))
    assert not p.interval_loaded[0].any() and p.interval_count[0]==0
    # Snapshot belongs to the completed transition, not the reset state.
    assert mask[0].tolist()==[True,False,False,True]
    p.begin_interval(); assert not p.interval_loaded.any()


def test_measured_swing_overrides_prediction_and_excludes_invalid_nan_rows():
    h=heads()
    z=torch.randn(2,4,requires_grad=True);e=torch.ones(2,12,requires_grad=True)
    previous=torch.randn(2,12,requires_grad=True);current=torch.randn(2,12,requires_grad=True)
    with torch.no_grad():
        z[1]=float('nan');current[1]=float('nan')
    # Predicted contacts all stance, but exactly two measured complete-swing feet.
    swing=torch.tensor([[True,False,True,False],[True]*4])
    raw=h.predict_grf(z,e,previous,current)
    loss,stats=h.swing_grf_auxiliary(z,e,previous,raw,torch.tensor([[True],[False]]),current,swing)
    assert stats['swing_count']==2 and loss.isfinite()
    loss.backward()
    assert all(x.grad is None for x in (z,e,previous,current))
    assert h.grf_head[0].weight.grad.abs().sum()>0
    assert all(x.grad is None for x in h.wrench_head.parameters())


def test_held_rollout_prediction_equals_stored_interval_conditioning():
    h=heads(); task=Go2HardPACT.__new__(Go2HardPACT)
    task._hard_pact_actor_critic=SimpleNamespace(physics_estimator=h)
    task._hard_pact_policy_latent=torch.randn(2,4)
    task._hard_pact_policy_explicit=torch.randn(2,12)
    task._hard_pact_decoder_torque=torch.randn(2,12)
    current=torch.randn(2,12)
    task._pending_action_replay_transition={'nominal_torque':current}
    task._canonical_joint_state=lambda:(torch.zeros(2,12),torch.ones(2,12))
    for name in ('q','v','torque'):setattr(task,'_qp_grf_conditioning_'+name,torch.zeros(2,12))
    task._hard_pact_wrench_raw_normalized=torch.zeros(2,6)
    task._prepare_qp_control_predictions()
    predicted=h.grf_to_physical(h.predict_grf(task._hard_pact_policy_latent,
        task._hard_pact_policy_explicit,task._qp_grf_conditioning_torque,current)).reshape(2,4,3)
    torch.testing.assert_close(task._qp_control_grf,predicted)
    # Changing substep state/nominal cannot mutate the held control-rate value.
    task._canonical_joint_state=lambda:(torch.full((2,12),100.),torch.zeros(2,12))
    torch.testing.assert_close(task._qp_control_grf,predicted)


def test_explicit_legacy_migration_zero_columns_and_strict_load():
    h=heads(); state=h.state_dict()
    old=dict(state)
    old['physics_input_semantics']=torch.tensor(2)
    old['grf_head.0.weight']=state['grf_head.0.weight'][:,:-12].clone()
    with pytest.raises(RuntimeError,match='v3'):heads().load_state_dict(old,strict=False)
    migrated=migrate_grf_v2_state_dict(old)
    assert torch.count_nonzero(migrated['grf_head.0.weight'][:,-12:])==0
    h.load_state_dict(migrated)
    z,e,t=torch.randn(2,4),torch.randn(2,12),torch.randn(2,12)
    a=h(z,e,t,torch.zeros_like(t));b=h(z,e,t,torch.randn_like(t)*100)
    torch.testing.assert_close(a.grf_normalized,b.grf_normalized,atol=0,rtol=0)
    assert old['grf_head.0.weight'].shape[-1]==28


def test_scripted_export_matches_both_heads():
    from test_go2_hard_pact_physics_heads import _small_actor, GO2HardPACTCfg
    from legged_gym.utils.helpers import class_to_dict
    path=Path(__file__).parents[1]/'deployments/nov29/portable.py'
    spec=importlib.util.spec_from_file_location('grf_portable',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actor=_small_actor().eval()
    scripted=torch.jit.script(module.Policy(actor,class_to_dict(GO2HardPACTCfg())))
    z,e,previous,current=torch.randn(2,16),torch.randn(2,11),torch.randn(2,12),torch.randn(2,12)
    physical=scripted.physics(z,e,previous,current)
    expected=actor.physics_heads(z,e,previous,current)
    torch.testing.assert_close(physical[0].flatten(1),actor.physics_estimator.grf_to_physical(expected.grf_normalized))
    torch.testing.assert_close(physical[1],actor.physics_estimator.wrench_to_physical(expected.wrench_raw_normalized))


def test_position_storage_keeps_interval_inputs_paired_and_masks_invalid_rows():
    from rsl_rl.storage.rollout_storage_pactpos import RolloutStoragePACTPos
    s=RolloutStoragePACTPos(3,1,[2],[2],[2],[2],[12],[12],[12],hard_pact_auxiliary=True)
    t=s.Transition()
    # Distinct per-environment IDs make any permutation/misalignment visible.
    ids=torch.arange(3.).reshape(3,1)
    for name,width in [('observations',2),('critic_observations',2),('observation_history',2),
                       ('explicit_labels',12),('grf_targets',12),('obs_targets',2),('actions',12),
                       ('action_mean',12),('action_sigma',12),('values',1),('actions_log_prob',1),
                       ('rewards',1),('executed_torque_targets',12),('wrench_targets',6)]:
        setattr(t,name,ids.expand(-1,width))
    t.dones=torch.tensor([False,True,False])
    t.wrench_active_masks=torch.zeros(3,1,dtype=torch.bool)
    t.current_nominal_torques=ids.expand(-1,12)+10
    t.interval_swing_masks=torch.tensor([[True,False,False,False],[False,True,False,False],[False,False,True,False]])
    t.physics_valid_masks=torch.tensor([[True],[False],[False]])
    s.add_transitions(t)
    t.interval_swing_masks.zero_() # environment buffer reuse cannot erase stored labels
    batch=next(s.mini_batch_generator(1,1))
    order=batch[1][:,0].long()
    conditioning=s.current_grf_conditioning
    torch.testing.assert_close(conditioning['current_nominal_torque'][:,0],order.float()+10)
    assert conditioning['interval_swing_mask'][torch.arange(3),order].all()
    assert torch.equal(batch[0].flatten().bool(),order!=1) # keep prior regression validity
    assert torch.equal(conditioning["swing_valid_mask"].flatten(),order==0)
