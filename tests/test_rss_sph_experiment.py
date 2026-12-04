import copy
from collections import deque
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from liquid_collection.rss_experiment import load_experiment,experiment_hash,result_name,apply_experiment_args,randomization_settings
from liquid_collection.rss_rounds import sync_command_observations,EpisodeQueue

@pytest.mark.parametrize('material',['water','high_viscosity'])
def test_mass_calibrated_geometry_is_explicit_and_validated(tmp_path,material):
    from liquid_collection.rss_experiment import validate_experiment,write_effective_yaml
    from liquid_collection.rss_scenarios import create_manifest,validate_manifest
    c=load_experiment(); rows=c['campaign']['payloads']
    water=[r for r in rows if r['material']==material]
    assert len(water)==4
    assert all(r['geometric_fill_volume_l']>r['volume_l'] for r in water)
    path=tmp_path/'experiment.yaml';write_effective_yaml(path,c)
    assert experiment_hash(load_experiment(path))==experiment_hash(c)
    m=create_manifest(fixed_payloads=rows,material_profiles=c['campaign']['materials'])
    validate_manifest(m)
    selected=[x for x in m['cohorts'] if x['material_profile']==material]
    assert [x['requested_fill_volume_l'] for x in selected]==[4,6,8,10]
    assert [x['geometric_fill_volume_l'] for x in selected]==pytest.approx([r['geometric_fill_volume_l'] for r in water])
    bad=copy.deepcopy(c);bad['campaign']['payloads'][0]['geometric_fill_volume_l']+=.1
    with pytest.raises(ValueError,match='geometric fill'):validate_experiment(bad)
    bad=copy.deepcopy(c);bad['campaign']['payloads'][0].pop('geometric_fill_volume_l')
    with pytest.raises(ValueError,match='geometric fill'):validate_experiment(bad)

def test_command_views_rebuild_and_reassigned_rows():
    e=SimpleNamespace(num_obs=57,commands=torch.zeros(2,4),commands_scale=torch.tensor([1.,1.,.25]),
        obs_buf=torch.zeros(2,57),obs_history_deque=deque([torch.ones(2,57),torch.zeros(2,57)],maxlen=2))
    e.obs_history=torch.cat(list(e.obs_history_deque),-1)
    for commands in (torch.tensor([[.3,.2,.5],[.8,-.1,-.3]]),torch.tensor([[.9,-.2,.1],[.8,-.1,-.3]])):
        e.commands[:,:3]=commands;sync_command_observations(e)
        torch.testing.assert_close(e.obs_history,torch.cat(list(e.obs_history_deque),-1))
        e.obs_history_deque.append(e.obs_buf.clone())
        e.obs_history=torch.cat(list(e.obs_history_deque),-1)
        torch.testing.assert_close(e.obs_history[:,-57:-54],commands*e.commands_scale)

def test_empty_interruption_resume_reporting_before_control_flush(tmp_path):
    from liquid_collection.rss_storage import TensorChunkWriter,recoverable_episodes
    from liquid_collection.rss_report import summarize
    d=tmp_path/'rss_full_4L_water_seed1.interrupted-1';d.mkdir()
    w=TensorChunkWriter(d/'control',block=32)
    # Schema exists but the sole row is still in memory, not durable.
    w.append(dict(episode_id=torch.tensor([0]),valid_episode=torch.tensor([True]),
        terminal=torch.tensor([False]),control_id=torch.tensor([0])))
    assert recoverable_episodes(d,4)==[]
    (d/'recovered.json').write_text(json.dumps({'episode_ids':[]}))
    # No metadata/physics required for zero retained episodes.
    assert summarize(tmp_path)==[]
    q=EpisodeQueue([dict(episode_id=i) for i in range(3)],2,skip=[])
    assert [e['episode_id'] for e in q.slots]==[0,1]
    w.finish()

def test_shared_source_inventory_tamper_and_effective_yaml(tmp_path):
    from liquid_collection.rss_scenarios import atomic_json,sha,resolve_source_record
    from liquid_collection.rss_experiment import write_effective_yaml
    inventory=tmp_path/'source_contract.json';atomic_json(inventory,{'code.py':'abc'})
    reference={'file':inventory.name,'sha256':sha(inventory)}
    assert resolve_source_record(reference,tmp_path)=={'code.py':'abc'}
    atomic_json(inventory,{'code.py':'changed'})
    with pytest.raises(ValueError,match='Corrupt'):resolve_source_record(reference,tmp_path)
    c=load_experiment();args=SimpleNamespace(seed=42,kp=.9)
    apply_experiment_args(args,c)
    path=tmp_path/'experiment.yaml';write_effective_yaml(path,args.experiment)
    assert experiment_hash(load_experiment(path))==args.experiment_sha256
    assert load_experiment(path)['campaign']['seed']==42

def test_volume_subset_complete_resolution_and_reload(tmp_path):
    from liquid_collection.rss_experiment import write_effective_yaml
    c=load_experiment();a=SimpleNamespace(volumes_l=[4.])
    apply_experiment_args(a,c)
    assert len(a.experiment['campaign']['payloads'])==2
    assert {r['volume_l'] for r in a.experiment['campaign']['payloads']}=={4.}
    path=tmp_path/'effective.yaml';write_effective_yaml(path,a.experiment)
    assert experiment_hash(load_experiment(path))==a.experiment_sha256
    assert len(c['campaign']['payloads'])==8
    with pytest.raises(ValueError,match='Missing fixed payload geometry'):
        apply_experiment_args(SimpleNamespace(volumes_l=[3.]),c)
    with pytest.raises(ValueError,match='cadence'):
        apply_experiment_args(SimpleNamespace(command_interval_s=0.),c)

def test_yaml_geometry_profiles_counts_names_and_capacity():
    from liquid_collection.rss_scenarios import create_manifest
    c=load_experiment();p=c['campaign']
    def make(n,seed=1):return create_manifest(num_envs=n,seed=seed,material_profiles=p['materials'],fixed_payloads=p['payloads'])
    a=make(5);assert a==make(2)
    assert a['num_eps']==200 and all(len(x['episodes'])==25 for x in a['cohorts'])
    assert [x['payload'] for x in a['cohorts']]==[x['payload'] for x in make(2,2)['cohorts']]
    assert result_name(a['cohorts'][0],'rss_full',1)=='rss_full_4L_water_seed1'
    assert c['campaign']['materials']['high_viscosity']['rho']==766.2783459103483
    assert c['randomization']['ranges']['joint_damping_range']==[.4,.4]

def test_yaml_rejection_hash_and_default_randomization(tmp_path):
    c=load_experiment();a=SimpleNamespace(randomize=[])
    apply_experiment_args(a,c);d=randomization_settings(a)
    assert not any(v for k,v in d.items() if k.startswith('randomize_') or k in ('push_robots','persistent_disturbance'))
    assert d['kp_range']==[1.,1.] and d['ctrl_delay_step_range']==[0,0]
    assert not d['randomize_pd_gain'] and not d['randomize_ctrl_delay']
    assert not d['randomize_joint_damping']
    a.experiment['randomization']['ranges'].update(kp_range=[.8,1.2],joint_damping_range=[0.,.8])
    a.randomize=['pd_gain','joint_damping'];d=randomization_settings(a)
    assert d['kp_range']==[.8,1.2] and d['joint_damping_range']==[0.,.8]
    for change in ('volume','range','unknown','nan','name_collision'):
        b=copy.deepcopy(c)
        if change=='volume':b['campaign']['payloads'][0]['volume_l']=5
        if change=='range':b['commands']['vx']=[1,0]
        if change=='unknown':b['commands']['mistake']=1
        if change=='nan':b['terrain']['slope_grade']=float('nan')
        if change=='name_collision':b['campaign']['materials']['water!']=b['campaign']['materials'].pop('high_viscosity')
        path=tmp_path/'bad.yaml';path.write_text(yaml.safe_dump(b))
        with pytest.raises(ValueError):load_experiment(path)
    b=copy.deepcopy(c);b['commands']['vx']=[0,.9]
    assert experiment_hash(c)!=experiment_hash(b)
    override=SimpleNamespace(kp=.5,seed=7,episode_length_s=3.)
    apply_experiment_args(override,c)
    assert override.kp==.5 and override.seed==7 and override.episode_length_s==3.
    assert override.experiment['randomization']['ranges']['kp_range']==[.5,.5]
    assert 'pd_gain' in override.randomize
    assert c['randomization']['ranges']['kp_range']==[1.,1.]

def test_enabled_ranges_and_degenerate_values():
    c=load_experiment()
    c['randomization']['enabled']=['joint_damping','friction','ctrl_delay']
    c['randomization']['ranges']['joint_damping_range']=[.4,.4]
    c['randomization']['ranges']['friction_range']=[.7,.7]
    c['randomization']['ranges']['ctrl_delay_step_range']=[2,2]
    a=SimpleNamespace();apply_experiment_args(a,c);d=randomization_settings(a)
    assert d['randomize_joint_damping'] and d['joint_damping_range']==[.4,.4]
    assert d['randomize_friction'] and d['friction_range']==[.7,.7]
    assert d['randomize_ctrl_delay'] and d['ctrl_delay_step_range']==[2,2]
    assert not d['randomize_joint_armature'] and not d['randomize_pd_gain']

def test_three_row_corridor_and_yaml_defaults():
    from liquid_collection.rss_terrain import corridor_bounds
    c=load_experiment();a=SimpleNamespace();apply_experiment_args(a,c)
    assert (a.seed,a.num_envs,a.episode_repetitions,a.episode_length_s)==(1,5,5,10.)
    assert a.noise and set(a.randomize)=={'joint_friction','joint_damping','joint_stiffness','joint_armature','friction'}
    settings=randomization_settings(a)
    assert not settings['randomize_pd_gain'] and not settings['randomize_motor_strength'] and not settings['randomize_ctrl_delay']
    assert not settings['randomize_base_mass'] and not settings['randomize_com_displacement']
    assert not settings['push_robots'] and not settings['persistent_disturbance']
    for name,value in {'joint_friction':.1,'joint_damping':.4,'joint_stiffness':.01,'joint_armature':.0075,'kp':1.,'kd':1.,'motor_strength':1.,'friction':1.}.items():
        assert settings[name+'_range']==[value,value]
    assert c['terrain']['shared']['num_rows']==3
    lo,hi=corridor_bounds(torch.tensor([[4.,4.,0.]]),torch.tensor([8.,8.]),3)
    torch.testing.assert_close(lo,torch.tensor([[0.,0.]]))
    torch.testing.assert_close(hi,torch.tensor([[24.,8.]]))
    # Crossing the first tile's edge is allowed; neighboring families are not.
    assert bool(((torch.tensor([[9.,4.]])>=lo)&(torch.tensor([[9.,4.]])<=hi)).all())

def test_compact_yaml_resolves_materials_and_derived_terrain():
    from liquid_collection.rss_experiment import DEFAULT
    def check_lists(node,key=None):
        if isinstance(node,yaml.SequenceNode):
            assert bool(node.flow_style)==(key!='payloads')
            for child in node.value:check_lists(child)
        elif isinstance(node,yaml.MappingNode):
            for field,child in node.value:check_lists(child,field.value)
    check_lists(yaml.compose(DEFAULT.read_text()))
    raw=yaml.safe_load(DEFAULT.read_text());resolved=load_experiment()
    assert 'version' not in raw and 'sources' not in raw
    assert 'difficulty' not in raw['terrain'] and 'mode' not in raw['terrain']
    removed={'num_cols','num_sub_terrains','num_subterrains','terrain_proportions',
        'curriculum','curriculum_upward_delay_iterations','max_init_terrain_level',
        'mesh_type','selected','terrain_kwargs'}
    assert not removed.intersection(raw['terrain']['shared'])
    for row,full in zip(raw['campaign']['payloads'],resolved['campaign']['payloads']):
        assert not {'rho','mu','gamma'}.intersection(row['payload'])
        assert full['payload']==dict(row['payload'],**raw['campaign']['materials'][row['material']])

@pytest.mark.parametrize('family,sign',[('stairs_down',-1),('stairs_up',1)])
def test_actual_twelve_cm_stairs(family,sign):
    from liquid_collection.rss_terrain import make_experiment_terrain
    c=load_experiment();owner=SimpleNamespace(width_per_env_pixels=80,
        cfg=SimpleNamespace(vertical_scale=.005,horizontal_scale=.1),platform_size=4.,type='heightfield')
    t=make_experiment_terrain(owner,family,c['terrain'])
    heights=np.unique(t.height_field_raw)*.005
    assert len(heights)>1
    np.testing.assert_allclose(np.diff(heights),.12,atol=1e-7)
    assert (heights.min()<0) if sign<0 else (heights.max()>0)

def test_all_registered_wrappers_and_missing_checkpoint_error():
    from rsl_rl.hard_pact_ablations import RSS_HARD_PACT_ABLATIONS
    root=Path(__file__).resolve().parents[1];c=load_experiment()
    for approach in [*('rss_'+n for n in RSS_HARD_PACT_ABLATIONS),'br','mule']:
        assert (root/f'scripts/eval_liquid_sph_{approach}.sh').exists()
        assert approach in c['checkpoints']

def test_orchestrator_empty_interruption_resume_and_report(tmp_path,monkeypatch):
    """Actual main/resume dispatch, with only the simulator worker substituted."""
    import sys
    from legged_gym.scripts import play_eval_liquid_sph as cli
    from liquid_collection import rss_scenarios as scenarios
    from liquid_collection.rss_storage import TensorChunkWriter
    c=load_experiment()
    c['campaign']['materials']={'water':c['campaign']['materials']['water']}
    c['campaign']['payloads']=c['campaign']['payloads'][:4];c['terrain']['families']=['rough']
    config=tmp_path/'experiment.yaml';config.write_text(yaml.safe_dump(c))
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'fake CPU fixture')
    (tmp_path/'hard_pact_resolved_config.json').write_text(json.dumps({'environment':{'resolved':{}}}))
    out=tmp_path/'run';manifest=out/'scenarios.json'
    argv=['test','--experiment-config',str(config),'--checkpoint',str(checkpoint),
          '--output',str(out),'--volumes-l','4','--episode-repetitions','1','--episode-length-s','.02']
    monkeypatch.setattr(sys,'argv',argv+['--manifest-only']);cli.main()
    args=cli.parser().parse_args(argv[1:]);apply_experiment_args(args,c)
    monkeypatch.setattr(scenarios,'source_contract',lambda:{'test':'same'})
    d=out/'rss_full_4L_water_seed1';(d/'control').mkdir(parents=True)
    # Before control flush there is no durable index (possibly only schema).
    (d/'control/schema.json').write_text('{}')
    meta=dict(checkpoint_sha256=scenarios.sha(checkpoint),manifest_sha256=scenarios.sha(manifest),
        evaluation_settings=scenarios.evaluation_settings(args),source_contract={'test':'same'},approach='rss_full',
        cohort={'cohort_id':0},version='rss_sph_evaluation_v3',effective_environment={'sim':{'dt':.005},'control':{'decimation':4}})
    scenarios.atomic_json(d/'metadata.json',meta)
    def worker(*unused,**kw):
        assert not d.exists()
        assert json.loads((out/(d.name+'.interrupted-1')/'recovered.json').read_text())['episode_ids']==[]
        assert '--skip-episode-ids' not in unused[0]
        meta.update(source_contract={'file':'source_contract.json','sha256':scenarios.sha(out/'source_contract.json')},
            experiment_yaml_file='../experiment.yaml',experiment_yaml_sha256=scenarios.sha(out/'experiment.yaml'))
        assert load_experiment(out/'experiment.yaml')['campaign']['episode_length_s']==.02
        assert len(load_experiment(out/'experiment.yaml')['campaign']['payloads'])==1
        d.mkdir();scenarios.atomic_json(d/'metadata.json',meta)
        row=dict(episode_id=torch.tensor([0]),control_id=torch.tensor([0]),valid_episode=torch.tensor([True]),
            terminal=torch.tensor([True]),velocity_body_m_s=torch.zeros(1,3),omega_body_rad_s=torch.zeros(1,3),
            command=torch.zeros(1,3),rpy_rad=torch.zeros(1,3),assigned_terrain_exposure=torch.tensor([True]),
            torque_violation=torch.zeros(1,12,dtype=torch.bool))
        for k in ('failure','numerical_invalid','boundary_censored','failure_contact','failure_robot_contact',
                  'failure_tank_contact','failure_roll','failure_pitch','failure_low_height','failure_high_height'):
            row[k]=torch.tensor([False])
        row['timeout']=torch.tensor([True])
        w=TensorChunkWriter(d/'control');w.append(row);w.finish()
        w=TensorChunkWriter(d/'physics');w.append({k:row[k] for k in ('episode_id','control_id','valid_episode')}|{'substep_id':torch.tensor([3])});w.finish()
        scenarios.atomic_json(d/'complete.json',meta|{'episode_ids':[0]})
    monkeypatch.setattr(cli.subprocess,'run',worker)
    monkeypatch.setattr(sys,'argv',argv+['--resume']);cli.main()
    assert json.loads((out/'summary.json').read_text())['completed_episodes']==1
    # Second resume verifies retained streams and skips the worker entirely.
    monkeypatch.setattr(cli.subprocess,'run',lambda *a,**k:pytest.fail('completed worker restarted'))
    cli.main()
    from liquid_collection.rss_report import summarize
    # Retained streams stay strict; empty archives alone are exempt.
    chunk=next((d/'control').glob('*.npz'));chunk.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt'):summarize(out)
