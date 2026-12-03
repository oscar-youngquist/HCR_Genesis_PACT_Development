import copy
import json
import math
from pathlib import Path
import pytest
import torch
from liquid_collection.rss_scenarios import create_manifest,validate_manifest,source_contract,require_source_contract,write_noise_tape,verify_noise_tape
from liquid_collection.rss_outcomes import termination_reasons,classify
from liquid_collection.rss_rounds import EpisodeQueue

def test_fixed_campaign_exact_materials_counts_capacity():
    a=create_manifest();assert a==create_manifest(num_envs=2)
    validate_manifest(a)
    assert a['num_eps']==200 and len(a['cohorts'])==8
    for c in a['cohorts']:
        assert len(c['episodes'])==25
        assert c['requested_fill_volume_l'] in (4,6,8,10)
        assert c['geometric_fill_volume_l']==pytest.approx(c['requested_fill_volume_l'],abs=1e-10)
        material=a['design']['material_profiles'][c['material_profile']]
        assert all(c['payload'][k]==v for k,v in material.items())
        families=[a['episodes'][i]['terrain_family'] for i in c['episodes']]
        assert all(families.count(f)==5 for f in a['design']['families'])
    with pytest.raises(ValueError):create_manifest(volumes_l=[1000])

def test_episode_queue_async_reuse_and_resume():
    episodes=[dict(episode_id=i,noise_seed=i+42) for i in range(25)]
    for n in (1,2,5,10):
        q=EpisodeQueue(episodes,n,skip=[2,4]);seen=[]
        while q.active:
            slots=[i for i,e in enumerate(q.slots) if e is not None]
            chosen=slots[-1:];old=copy.deepcopy(q.slots)
            seen += [q.slots[i]['episode_id'] for i in chosen];q.finish(chosen)
            for i in set(slots)-set(chosen):assert q.slots[i]==old[i]
        assert sorted(seen)==[i for i in range(25) if i not in (2,4)]
        assert len(set(seen))==len(seen)

def test_authoritative_tank_threshold_height_and_enabled_reasons():
    c=dict(contact_enabled=True,contact_threshold_n=3.,termination_terms=['height_min','height_max'],
           height_min=.2,height_max=.6,roll_threshold=.5,pitch_threshold=.5)
    robot=torch.zeros(3,1,3);tank=robot.clone();tank[0,0,2]=4
    r=termination_reasons(torch.ones(3,3),torch.tensor([.4,.1,.7]),robot,tank,c)
    assert r['contact'].tolist()==[True,False,False] and not r['robot_contact'].any()
    assert r['height_min'].tolist()==[False,True,False] and r['height_max'].tolist()==[False,False,True]
    assert not r['roll'].any()
    c['contact_threshold_n']=5.;assert not termination_reasons(torch.zeros(3,3),torch.ones(3),robot,tank,c)['contact'].any()
    c['contact_threshold_n']=3.;c['contact_enabled']=False
    assert not termination_reasons(torch.zeros(3,3),torch.ones(3),robot,tank,c)['tank_contact'].any()

def test_dependency_contract_covers_models_bard_and_helpers():
    c=source_contract()
    assert any(k.endswith('go2.urdf') for k in c)
    assert 'legged_gym/dynamics/bard_go2_dynamics.py' in c
    assert 'liquid_collection/presets.py' in c
    assert 'liquid_collection/terrain_sampling.py' in c
    changed=dict(c);changed['liquid_collection/presets.py']='changed'
    with pytest.raises(ValueError,match='dependency'):require_source_contract(c,changed)

def test_shared_noise_tape_integrity(tmp_path):
    m=create_manifest(volumes_l=[4],families=['rough'],repetitions=2,seconds=.1)
    m['control_dt_s']=.02;p=tmp_path/'scenarios.json'
    write_noise_tape(m,p);target=verify_noise_tape(m,p)
    assert m['noise_tape']['shape']==[4,6,45]
    target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='corrupt'):verify_noise_tape(m,p)

def test_prediction_uses_pre_solve_quaternion_not_endpoint():
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
    yaw_local_to_world=Go2HardPACT._yaw_local_to_world
    f=torch.tensor([[[1.,0.,0.]]]).expand(-1,4,-1)
    before=torch.tensor([[0.,0.,0.,1.]])
    after=torch.tensor([[0.,0.,math.sqrt(.5),math.sqrt(.5)]])
    torch.testing.assert_close(yaw_local_to_world(f,before),f)
    assert not torch.allclose(yaw_local_to_world(f,before),yaw_local_to_world(f,after))
    source=(Path(__file__).resolve().parents[1]/'liquid_collection/rss_telemetry.py').read_text()
    assert "predictions['grf'],self.solve_quat" in source
    assert "self.solve_quat=before['quaternion_wxyz']" in source

def test_offline_summary_round_ids_and_separate_contact_height_causes(tmp_path):
    from liquid_collection.rss_scenarios import atomic_json
    from liquid_collection.rss_storage import TensorChunkWriter
    from liquid_collection.rss_report import summarize
    cohort=tmp_path/'cohort-0000';cohort.mkdir()
    metadata=dict(checkpoint_sha256='test',manifest_sha256='test',approach='rss_full',source_contract={},
        version='rss_sph_evaluation_v3',cohort={'cohort_id':0},effective_environment={'sim':{'dt':.005},'control':{'decimation':4}})
    atomic_json(cohort/'metadata.json',metadata)
    controls=TensorChunkWriter(cohort/'control',block=8);physics=TensorChunkWriter(cohort/'physics',block=8)
    for tick in range(4):
        ids=torch.tensor([0,1]) if tick<2 else torch.tensor([2,3])
        terminal=torch.full((2,),tick%2==1,dtype=torch.bool)
        row=dict(episode_id=ids,control_id=torch.full((2,),tick),valid_episode=torch.ones(2,dtype=torch.bool),
            terminal=terminal,velocity_body_m_s=torch.zeros(2,3),omega_body_rad_s=torch.zeros(2,3),command=torch.ones(2,3),
            rpy_rad=torch.zeros(2,3),assigned_terrain_exposure=torch.ones(2,dtype=torch.bool),torque_violation=torch.zeros(2,12,dtype=torch.bool))
        for key in ('numerical_invalid','boundary_censored','failure','timeout','failure_contact','failure_robot_contact',
                    'failure_tank_contact','failure_roll','failure_pitch','failure_low_height','failure_high_height'):
            row[key]=torch.zeros(2,dtype=torch.bool)
        if tick==1:
            row['failure'][:]=True;row['failure_tank_contact'][0]=True;row['failure_contact'][0]=True;row['failure_high_height'][1]=True
        if tick==3:
            row['failure'][0]=True;row['failure_low_height'][0]=True;row['numerical_invalid'][1]=True
        controls.append(row)
        physics.append(dict(episode_id=ids,control_id=row['control_id'],valid_episode=row['valid_episode'],substep_id=torch.full((2,),3)))
    controls.finish();physics.finish();atomic_json(cohort/'complete.json',{'episode_ids':[0,1,2,3]})
    rows=summarize(tmp_path)
    assert [r['episode_id'] for r in rows]==[0,1,2,3]
    assert rows[0]['tank_contact_failures']==1 and rows[0]['robot_contact_failures']==0
    assert rows[1]['high_height_failures']==1 and rows[1]['low_height_failures']==0
    assert rows[2]['low_height_failures']==1 and rows[3]['numerical_invalid']==1
    assert rows[3]['vx_rmse'] is None and rows[3]['timeouts']==0
