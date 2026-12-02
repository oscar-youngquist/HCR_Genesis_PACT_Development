"""Adversarial continuation, paired geometry and full Job Composer chain checks."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from test_pilot_finetune_variants import fixture, dispatch, ROOT
from rsl_rl.utils.pilot_finetune_manifest import manifest_entry, validate_optimizer_shapes
from rsl_rl.utils.pilot_profile_finetune import Schedule, migrate, validate_resume, state_metadata, FrozenColumns, WEIGHT
from legged_gym.envs.b1z1 import pilot_profile_finetune as sampler_module
from legged_gym.envs.b1z1.pilot_interactions import InteractionCfg


@pytest.mark.parametrize('kind',['groups','names','duplicate_name','duplicate_id','orphan_state','wrong_owner','wrong_bias_owner','unowned_parameter'])
def test_malformed_optimizer_rejected_before_training(kind):
    _,_,_,actor,_,state=fixture(11)
    owners=state['training_state']['contract']['ownership']['actor_optimizer'][0]
    opt=state['actor_optimizer'];ids=opt['param_groups'][0]['params']
    film=owners.index('actor.'+WEIGHT)
    if kind=='groups':state['training_state']['contract']['ownership']['actor_optimizer'].append([])
    elif kind=='names':owners.append('actor.'+WEIGHT)
    elif kind=='duplicate_name':owners[0]=owners[1]
    elif kind=='duplicate_id':ids[0]=ids[1]
    elif kind=='orphan_state':opt['state'][99999]={}
    elif kind in ('wrong_owner','wrong_bias_owner'):
        if kind=='wrong_bias_owner':film=owners.index('actor.film.network.0.bias')
        name=owners.pop(film);index=ids.pop(film)
        state['training_state']['contract']['ownership']['auxiliary_optimizer']=[[name]]
        state['auxiliary_optimizer']=dict(param_groups=[dict(params=[index])],state={index:opt['state'].pop(index)})
    else:
        index=ids.pop(0);owners.pop(0);opt['state'].pop(index)
    with pytest.raises(ValueError):validate_optimizer_shapes(state,actor)
    if kind!='unowned_parameter':
        with pytest.raises(ValueError):migrate(state)


def resumed_fixture():
    _,_,_,_,_,original=fixture(11)
    state=migrate(original)
    state['pilot_profile_finetune']=state_metadata(state['iteration'],0,Schedule())
    return state


@pytest.mark.parametrize('field',['origin_iteration','completed_updates','iteration','next_iteration'])
@pytest.mark.parametrize('value',[-1,True,1.5,float('nan')])
def test_resume_counters_are_nonnegative_integers(field,value):
    state=resumed_fixture()
    owner=state['pilot_profile_finetune'] if field in ('origin_iteration','completed_updates') else state['training_state'] if field=='next_iteration' else state
    owner[field]=value
    with pytest.raises(ValueError):validate_resume(state)


@pytest.mark.parametrize('field',['target_fraction','sigma_start','sigma_final'])
@pytest.mark.parametrize('value',[float('inf'),float('-inf'),float('nan'),True])
def test_nonfinite_schedules_rejected(field,value):
    with pytest.raises(ValueError):Schedule(**{field:value})
    state=resumed_fixture();state['pilot_profile_finetune']['schedule'][field]=value
    with pytest.raises(ValueError):validate_resume(state)


@pytest.mark.parametrize('kind',['disabled','mode','history','hidden','width','nonfinite','frozen_weight','frozen_moment'])
def test_resume_requires_matching_film_contract(kind):
    state=resumed_fixture();p=state['training_state']['contract']['training']['policy'];w=state['model_state_dict'][WEIGHT]
    if kind=='disabled':p['film_profile_conditioning']=False
    elif kind=='mode':p['conditioning_mode']='none'
    elif kind=='history':p['film_history_steps']=4
    elif kind=='hidden':p['film_hidden_dim']+=1
    elif kind=='width':state['model_state_dict'][WEIGHT]=w[:,:40]
    elif kind=='nonfinite':w[0,0]=float('nan')
    elif kind=='frozen_weight':w[0,40]=.1
    else:
        names=state['training_state']['contract']['ownership']['actor_optimizer'][0]
        index=state['actor_optimizer']['param_groups'][0]['params'][names.index('actor.'+WEIGHT)]
        state['actor_optimizer']['state'][index]['exp_avg'][0,40]=.1
    with pytest.raises(ValueError):validate_resume(state)


def test_direct_projected_gradients_cannot_change_frozen_columns():
    _,_,_,_,make,state=fixture(7);state=migrate(state)
    actor=make(True);actor.load_state_dict(state['model_state_dict'])
    opt=torch.optim.Adam(actor.parameters(),weight_decay=.1);opt.load_state_dict(state['actor_optimizer'])
    weight=actor.film.network[0].weight;columns=FrozenColumns(weight,opt);schedule=Schedule(2,2,2)
    original=weight[:,:40].detach().clone()
    for update in range(2):
        columns.set_update(schedule,update)
        # Mimic a PCGrad write AFTER autograd hooks, including contaminated moments.
        weight.grad=torch.ones_like(weight)
        opt.state[weight]['exp_avg'][:,40:]=3
        opt.state[weight]['exp_avg_sq'][:,40:]=7
        opt.step()
        assert not weight[:,40:].any()
        assert not opt.state[weight]['exp_avg'][:,40:].any()
        assert not opt.state[weight]['exp_avg_sq'][:,40:].any()
    assert not torch.equal(original,weight[:,:40])
    columns.set_update(schedule,2);weight.grad=torch.ones_like(weight);opt.step()
    assert weight[:,40:].abs().sum()>0 and opt.state[weight]['exp_avg'][:,40:].abs().sum()>0


def setup_source(env,variant=11):
    source=Path(env['CHECKPOINT_ROOT'])/manifest_entry(variant)['checkpoint']
    source.parent.mkdir(parents=True);source.touch()
    return source


@pytest.mark.parametrize('updates,robots',[('21','64'),('12','4096'),('0','64'),('-1','64'),('nan','64'),('12','63'),('','64')])
def test_bad_smoke_sizes_fail_before_container_or_directories(dispatch,updates,robots):
    env,run=dispatch;env.update(CONTINUATION_UPDATES=updates,NUM_ENVS=robots)
    result=run(11)
    assert result.returncode!=0 and 'container' not in result.stdout
    assert not Path(env['RUN_DIR']).exists() and not Path(env['RUNTIME_DIR']).exists()


@pytest.mark.parametrize('argument',['--variant=6','--checkpoint=x','--resume=x','--output-dir=x','--iterations=2',
                                  '--num_envs=64','--manifest=x','--gpu=cuda:1','--var=6','--smoke'])
def test_host_managed_arguments_cannot_be_overridden(dispatch,argument):
    env,run=dispatch;result=run(11,argument)
    assert result.returncode!=0 and 'managed by this launcher' in result.stderr
    assert not Path(env['RUNTIME_DIR']).exists()


@pytest.mark.parametrize('extra',[['--iterations=13'],['--output-dir=/tmp/other'],['--variant=11','--variant=7'],
    ['--checkpoint=a','--checkpoint=b'],['--resume=a','--resume=b'],['--num-envs=64','--num_envs=65'],
    ['--gpu=cuda:0','--gpu=cuda:1'],['--var=7']])
def test_python_duplicate_and_abbreviated_arguments_rejected(extra,tmp_path):
    command=[sys.executable,str(ROOT/'legged_gym/scripts/train_pilot_profile_finetune.py'),
             '--iterations=12','--output-dir='+str(tmp_path/'unused'),*extra]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode==2 and ('Duplicate argument' in result.stderr or 'unrecognized arguments' in result.stderr)
    assert not (tmp_path/'unused').exists()


def test_stale_resume_mount_is_cleared(dispatch):
    env,run=dispatch;setup_source(env)
    env['PILOT_RESUME_RUN']='/nonexistent/stale/run'
    result=run(11);assert result.returncode==0,result.stderr
    assert '/pilot_resume/' not in result.stdout


@pytest.mark.parametrize('protected',['source','resume'])
@pytest.mark.parametrize('destination',['RUN_DIR','RUNTIME_DIR','kit_symlink'])
def test_all_writable_paths_checked_before_mkdir(dispatch,protected,destination):
    env,run=dispatch;source=setup_source(env)
    resume=Path(env['PROJECT'])/'resume run'/'continued.pt';resume.parent.mkdir(parents=True);resume.touch()
    env['CONTINUATION_RESUME']=str(resume)
    protected_run=source.parent if protected=='source' else resume.parent
    if destination=='kit_symlink':
        runtime=Path(env['RUNTIME_DIR']);runtime.mkdir()
        (runtime/'kit-cache').symlink_to(protected_run,target_is_directory=True)
    else:
        alias=Path(env['PROJECT'])/'alias';alias.symlink_to(protected_run,target_is_directory=True)
        env[destination]=str(alias/'must not create')
    result=run(11)
    assert result.returncode!=0 and 'overlaps source or resume run' in result.stderr
    assert not (protected_run/'must not create').exists()
    assert not (Path(env['RUNTIME_DIR'])/'apptainer-cache').exists()


def sampler_env(attempts=3):
    n=2
    e=NS(device='cpu',num_envs=n,dt=.02,max_episode_length=1000,
        cfg=NS(profile_finetune=dict(settling_timeout_s=10.,pose_attempts=attempts,smoke=False,onset_s=8.,
                                    settle_tolerance_m=.08,family_weights=[.5,.5,0,0,0]),
               compliance=NS(ee_gain=[.005]*3),commands=NS(heading_command=False,apply_ee_external_forces=True)),
        finetune_schedule={'targeted_fraction':1.},commands=torch.zeros(n,6),
        ee_goal_sphere=torch.tensor([[.55,0,0],[.56,0,0]]),
        collision_lower_limits=torch.tensor([-.9,-.2,-.7]),collision_upper_limits=torch.tensor([.1,.2,-.05]),
        underground_limit=-.7,traj_total_timesteps=torch.ones(n),traj_timesteps=torch.ones(n),
        goal_timer=torch.ones(n)*100,episode_length_buf=torch.ones(n)*400,external_force_scale=1.)
    e.compliance=NS(profile=torch.zeros(n,12),bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]]),coverage=NS(weights=None),
        reference=NS(constraint_invalid=torch.zeros(n,dtype=torch.bool),delta=torch.zeros(n,3)))
    e.compliance.nominal=lambda _: (torch.zeros(n,3),None)
    e.collision_check=lambda ids:torch.zeros(len(ids),dtype=torch.bool)
    e.simulator=NS(ee_pos=torch.zeros(n,3),base_pos=torch.zeros(n,3),base_quat=torch.tensor([0.,0.,0.,1.]).repeat(n,1))
    e.ee_force_ext_world=torch.zeros(n,3)
    native=NS(env=e,cfg=InteractionCfg(),controlled=torch.zeros(n,dtype=torch.bool),reset=lambda ids:None,
              keep_commands=lambda ids:None,apply=lambda output,ids,ee:None,record=lambda:None,summary=lambda:{})
    return e,sampler_module.TargetedInteractions(native)


@pytest.mark.parametrize('attempts',[2,3])
def test_counterparts_cannot_accept_different_attempts(monkeypatch,attempts):
    e,sampler=sampler_env(attempts);calls=[]
    def poses(bins,bounds):
        calls.append(1);return torch.tensor([[.50+.05*len(calls),0.,0.]]).repeat(len(bins),1)
    monkeypatch.setattr(sampler_module,'sample_poses',poses)
    outcomes=[torch.tensor([True,False]),torch.tensor([False,True]),torch.tensor([False,False])]
    e.collision_check=lambda ids:outcomes[len(calls)-1]
    torch.manual_seed(4);sampler.reset(torch.arange(2))
    assert sampler.rejected.tolist()==([True,True] if attempts==2 else [False,False])
    if attempts==3:
        torch.testing.assert_close(e.ee_goal_sphere[0],e.ee_goal_sphere[1])
        assert e.ee_goal_sphere[0,0]==pytest.approx(.65)
        torch.testing.assert_close(sampler.direction[0],sampler.direction[1])
    else:assert sampler.accepted.sum()==0


@pytest.mark.parametrize('restriction',['sphere','box','ground'])
def test_mixed_actual_permitted_displacements_not_full_force(restriction):
    e,_=sampler_env();start=torch.tensor([[.55,0.,0.]])
    direction=torch.tensor([[1.,0.,1.]])/2**.5
    e.collision_lower_limits=torch.tensor([9.,9.,9.]);e.collision_upper_limits=torch.tensor([10.,10.,10.])
    if restriction=='sphere':e.compliance.bounds[1,1]=.23
    if restriction=='box':
        e.collision_lower_limits=torch.tensor([.603,-.01,-.005]);e.collision_upper_limits=torch.tensor([.606,.01,.005])
    if restriction=='ground':
        start[:,2]=-.65;direction[:,2]*=-1
        e.compliance.bounds[0,1]=1.2  # Isolate ground rejection from the radial bound.
    coeff=sampler_module.permitted_coefficients(direction.expand(2,-1),torch.tensor([3,3]),torch.tensor([0,1]),torch.ones(2))
    actual=direction*coeff*.2
    safe=sampler_module.displacement_feasible(start.expand(2,-1),actual[:,None],e).flatten()
    assert sorted(safe.tolist())==[False,True]
    assert not sampler_module.pair_all(safe,torch.zeros(2,dtype=torch.long),1).any()
    if restriction!='ground':
        # The old full diagonal surrogate passes while one real profile fails.
        assert sampler_module.displacement_feasible(start,(direction*.2)[:,None],e).all()


def test_independent_settling_and_feasibility_conditioned_coverage():
    e,sampler=sampler_env();torch.manual_seed(3);ids=torch.arange(2);sampler.reset(ids)
    assert not sampler.rejected.any()
    e.simulator.ee_pos[1,0]=1
    sampler.apply(e.ee_force_ext_world,ids,True)
    assert sampler.onset[0]==8 and torch.isinf(sampler.onset[1])
    e.episode_length_buf+=50;e.simulator.ee_pos[1]=0
    sampler.apply(e.ee_force_ext_world,ids,True);sampler.record();sampler.record()
    assert sampler.onset.tolist()==[8.,9.]
    assert sampler.loaded_episodes.sum()==1  # Repeated samples do not duplicate episode counts.
    e.episode_length_buf+=25;sampler.apply(e.ee_force_ext_world,ids,True);sampler.record()
    assert sampler.loaded_episodes.sum()==2
    report=sampler.summary()
    assert sum(v is None for row in report['loaded_episode_fraction_of_pose_accepted'] for v in row)==28
    assert sorted(v for row in report['loaded_episode_fraction_of_pose_accepted'] for v in row if v is not None)==[1.,1.]
    before=sampler.onset[1].clone();sampler.reset(ids[:1])
    assert sampler.onset[1]==before and sampler.ever_loaded[1] and not sampler.ever_loaded[0]
