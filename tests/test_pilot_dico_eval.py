"""Frozen manifest, signed response, estimator-only inference and paired reductions."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'legged_gym/scripts'))
import eval_b1z1_pilot_compliance as evaluation
import analyze_pilot_dico as report
d=evaluation.dico


def choose(family,direction,coefficient,restricted=False):
    return dict(nominal_sphere=[.6,.3,0],geometry_adequate=True,
        restriction_label='isolated_joint_probe' if restricted else 'ample')


def test_signs_pairing_diagonal_and_protocol():
    c=d.protocol();rows,_=d.scenarios(c,choose);assert len(rows)==160
    lookup={r['condition']:r for r in rows}
    for r in rows:
        f=np.asarray(r['force_vector_task_n']);p=r['profile']
        assert np.isclose(np.linalg.norm(f),40 if r['loaded'] else 0)
        control=lookup[r['control_condition']]
        assert control['profile']==p and control['nominal_sphere']==r['nominal_sphere']
        if r['group']=='response' and r['loaded']:
            response=.005*f*d.targeted.selected_coefficients(p,f)
            np.testing.assert_allclose(response,.005*f if r['role']=='yielding' else np.zeros(3))
        if r['group']=='diagonal':assert p[:6]==[0,1,1,0,0,0]
        assert p[10:]==[0,0]
    np.testing.assert_allclose(d.targeted.world_force([40,0,0],np.pi/2),[0,40,0],atol=1e-9)
    np.testing.assert_allclose(d.targeted.shared.force_scale(np.array([8,8.5,10.5,11,16]),c),[0,1,1,0,0])
    assert not d.targeted.window_mask(np.array([8.]),c['windows']['loading'])[0]


def test_shared_manifest_exact_replay_and_tampering(monkeypatch):
    monkeypatch.setattr(d,'physics_contract',lambda *args:dict(dt=.02))
    a=d.create_manifest(None,d.protocol(),ROOT,{},[0,1,2],3,choose)
    b=d.create_manifest(None,d.protocol(),ROOT,{},[0,1,2],3,choose)
    assert a==b and sum(map(len,a['trials'].values()))==1440
    d.validate_manifest(json.loads(json.dumps(a)),dict(dt=.02),[0,1,2],3,40)
    for rows in a['trials'].values():
        for trial in range(3):assert len({r['pair_hash'] for r in rows if r['trial_id']==trial})==1
    assert a['trials']['0'][0]['initial_xy_m']!=a['trials']['1'][0]['initial_xy_m']
    b['scenarios'][0]['profile'][0]=.25
    with pytest.raises(ValueError,match='integrity'):d.validate_manifest(b,dict(dt=.02),[0,1,2],3,40)
    with pytest.raises(ValueError,match='physics'):d.validate_manifest(a,dict(dt=.01),[0,1,2],3,40)


@pytest.mark.parametrize('variant',[6,7,8,9,10,11,15])
def test_saved_method_and_native_action_loading(variant):
    from test_pilot_finetune_variants import fixture
    entry,cfg,train,actor,make,state=fixture(variant)
    method=d.method_contract(state,entry['task'])
    loaded=make();loaded.load_state_dict(state['model_state_dict'],strict=True)
    obs=torch.randn(4,93);history=torch.randn(4,186)
    result=evaluation.diagnostics.inference_parity(loaded,lambda a,o,h:a.act_inference(o,h),obs,history)
    assert result['passed']
    assert loaded.act_inference(obs,history).shape[-1]==(17 if variant in (6,7) else 34)
    # Exercise the actual evaluator builder, not a substitute position-only class.
    from types import SimpleNamespace
    from legged_gym.scripts.eval_b1z1_exp1 import build_actor,inference
    train.policy.cenet_latent_dim=8;train.policy.actor_layers=[32,16];train.policy.critic_layers=[32]
    train.policy.cenet_enc_layers=[32,16];train.policy.explicit_decoder_layers=[16]
    train.policy.force_decoder_layers=[16];train.policy.grf_decoder_layers=[16];train.policy.film_hidden_dim=8
    # This legacy synthetic fixture constructs spherical, no-profile actors;
    # fresh-training defaults are now Cartesian/profile-conditioned.
    train.policy.film_ee_error_coordinates='spherical'
    train.policy.film_profile_conditioning=False
    stub=SimpleNamespace(cfg=cfg,device='cpu',num_obs=93,num_privileged_obs=40,num_crit_obs_stack=1,
        num_actions=17,num_obs_hist=2,num_exp_labels=cfg.env.num_explicit_recon_obs)
    built=build_actor(stub,train,state)
    assert inference(built,obs,history).shape==(4,method['action_dim'])
    wrong=copy.deepcopy(state);wrong['training_state']['contract']['environment']['env']['num_policy_actions']=99
    with pytest.raises(ValueError):d.method_contract(wrong,entry['task'])
    with pytest.raises(ValueError):d.method_contract(state,'b1z1_facet')


def row(condition,role,value,loaded=True,seed=0,trial=0):
    return dict(condition=condition,seed=seed,trial_id=trial,axis='x',window='settled_plateau',
        axis_role='compliant' if role=='yielding' else 'protected',group='response',pose_id='lower',direction_id='px',
        role=role,loaded=loaded,base_enabled=False,control_condition=condition+'_unloaded',contrast_id='pair',
        measured_displacement_m=value,reference_displacement_m=.2 if role=='yielding' and loaded else 0,
        world_displacement_m=value+.1,world_reference_displacement_m=.2,base_displacement_m=.01,
        base_achieved_velocity=.02,base_abs_speed=.02,base_yaw_drift_rad=0,failed=False)


def test_matched_controls_protected_contrast_and_ratios():
    rows=[row('y','yielding',.19),row('p','protected',.05),
          row('y_unloaded','yielding',.01,False),row('p_unloaded','protected',.02,False)]
    result=report.matched(rows);y,p=result
    assert y['adjusted_measured_displacement_m']==pytest.approx(.18)
    assert y['yielding_minus_protected_m']==pytest.approx(.15)
    assert y['achieved_accepted_fraction']==pytest.approx(.9)
    assert p['protected_deflection_m']==pytest.approx(.03) and p['cross_axis_leakage_m'] is None
    assert p['achieved_accepted_fraction'] is None
    missing=report.matched(rows[:2]);assert missing[0]['adjusted_measured_displacement_m'] is None


def test_equal_seed_weighting_not_timestep_or_trial_pooling():
    rows=[row('y','yielding',1,seed=0,trial=0),row('y','yielding',3,seed=0,trial=1),row('y','yielding',8,seed=1)]
    seeds,summary=report.aggregate(rows)
    assert summary[0]['measured_displacement_m_mean']==5
    assert summary[0]['measured_displacement_m_sd']==pytest.approx(np.sqrt(18))
    assert summary[0]['trials']==3


def test_midpoint_configuration_does_not_modify_nonjoint_mechanics():
    from test_pilot_finetune_variants import fixture
    _,cfg,_,_,_,state=fixture(11)
    original=copy.deepcopy(vars(cfg.domain_rand));saved=state['training_state']['contract']['environment']['domain_rand']
    mid=evaluation.diagnostics.configure_joint_midpoints(cfg,saved)
    assert [mid[k]['value'] for k in ('armature','friction','damping')]==[.015,.1,.4]
    for key in ('added_mass_range','friction_range','ctrl_delay_step_range'):
        if key in original:assert getattr(cfg.domain_rand,key)==original[key]


def test_compare_rejects_different_scenarios(tmp_path,monkeypatch):
    monkeypatch.setattr(report,'analyze',lambda p:({},dict(sha256=str(p)),[]))
    with pytest.raises(ValueError,match='Different scenario manifests'):report.compare([Path('a'),Path('b')],tmp_path)
