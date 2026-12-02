"""Seven-method migration and Unity dispatch; synthetic weights unless noted."""
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import legged_gym.envs
from legged_gym.utils.task_registry import task_registry
from legged_gym.utils.b1z1_experiment import materialize
from legged_gym.utils.helpers import class_to_dict
from legged_gym.envs.b1z1.compliance_task import configure
from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT
from rsl_rl.utils.pilot_finetune_manifest import manifest_entry, validate_method, validate_optimizer_shapes
from rsl_rl.utils.pilot_profile_finetune import migrate, state_metadata, validate_resume, Schedule, FrozenColumns, WEIGHT
from rsl_rl.utils.b1z1_training_checkpoint import plain

ROOT = Path(__file__).resolve().parents[1]
IDS = (6, 7, 8, 9, 10, 11, 15)


def fixture(variant):
    entry = manifest_entry(variant)
    cfg = materialize(task_registry.env_cfgs[entry['task']])
    train = materialize(task_registry.train_cfgs[entry['task']])
    configure(cfg)
    mode = getattr(train.policy, 'action_mode', 'coupled')
    def model(profile=False):
        return ActorCriticB1Z1PACT(93, 40, 17, 186, latent_dim=8, actor_layers=[32,16],
            critic_layers=[32], context_layers=[32,16], explicit_decoder_layers=[16],
            force_decoder_layers=[16], grf_decoder_layers=[16], film_hidden_dim=8,
            film_v02_enabled=True, film_profile_conditioning=profile, action_mode=mode)
    actor = model()
    opt = torch.optim.Adam(actor.parameters(), lr=.0003)
    sum(p.square().sum() for p in actor.parameters()).backward(); opt.step(); opt.zero_grad()
    contract = dict(training=plain(train), environment=plain(cfg),
        ownership={'actor_optimizer': [['actor.'+n for n,p in actor.named_parameters()]],
                   'auxiliary_optimizer': [], 'decoder_optimizer': []})
    contract['training']['policy']['film_hidden_dim'] = 8
    state = dict(iteration=entry['iteration']+1, optimizer_partition_version=3,
        model_state_dict=copy.deepcopy(actor.state_dict()), actor_optimizer=opt.state_dict(),
        auxiliary_optimizer=dict(state={},param_groups=[]), decoder_optimizer=dict(state={},param_groups=[]),
        privileged_decoder_state_dict={}, training_state=dict(version=1, next_iteration=entry['iteration']+1, contract=contract))
    return entry, cfg, train, actor, model, state


@pytest.mark.parametrize('variant', IDS)
def test_registered_migration_replay_resume_and_isolation(variant):
    entry = manifest_entry(variant); task = entry['task']
    before = plain(task_registry.env_cfgs[task])
    entry,cfg,train,actor,make,state = fixture(variant)
    expected = 'B1Z1PPOPos' if variant in (6,7) else 'B1Z1PACT'
    assert task_registry.task_classes[task].__name__ == expected
    identity = validate_method(state,entry,entry['checkpoint'])
    migrated = migrate(state); new = make(True); new.load_state_dict(migrated['model_state_dict'], strict=True)
    validate_optimizer_shapes(migrated,new)
    assert migrated['training_state']['contract']['training']['algorithm'] == state['training_state']['contract']['training']['algorithm']
    assert migrated['training_state']['contract']['environment'] == state['training_state']['contract']['environment']
    assert any(n.startswith('explicit_decoder.') for n in new.state_dict())
    obs = torch.randn(4,93); hist = torch.randn(4,186)
    for step in range(4):
        rng=torch.get_rng_state(); a=actor.act(obs,hist); torch.set_rng_state(rng); b=new.act(obs,hist)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        assert b.shape == (4,identity['action_dim'])
        old_log=new.get_actions_log_prob(b).clone(); context=new.last_context
        history=new._film_history.clone()
        new.update_distribution(obs,hist,latent_noise=context['latent_noise'],detach_context=True,
                                film_tracking_history=context['film_tracking_history'])
        torch.testing.assert_close((new.get_actions_log_prob(b)-old_log).exp(),torch.ones(4))
        torch.testing.assert_close(history,new._film_history)
        if step==1:
            done=torch.tensor([True,False,True,False]);actor.reset(done);new.reset(done)
    opt=torch.optim.Adam(new.parameters());opt.load_state_dict(migrated['actor_optimizer'])
    columns=FrozenColumns(new.film.network[0].weight,opt);schedule=Schedule(1,2,2)
    columns.set_update(schedule,0);opt.zero_grad();new.film.network[0].weight.sum().backward();opt.step()
    assert not columns.parameter[:,40:].any()
    assert not opt.state[columns.parameter]['exp_avg'][:,40:].any()
    columns.set_update(schedule,1);opt.zero_grad();new.film.network[0].weight.sum().backward();opt.step()
    assert columns.parameter[:,40:].abs().sum()>0
    migrated.update(model_state_dict=new.state_dict(),actor_optimizer=opt.state_dict(),iteration=state['iteration']+3,
        pilot_profile_finetune=state_metadata(state['iteration'],3,schedule,identity))
    migrated['training_state']['next_iteration']=migrated['iteration']
    stream=io.BytesIO();torch.save(migrated,stream);stream.seek(0);restored=torch.load(stream,weights_only=False)
    meta,resumed=validate_resume(restored)
    assert resumed.at(meta['completed_updates'])==schedule.at(3)
    assert validate_method(restored,entry,'arbitrary continuation.pt',resume=True)==identity
    new.load_state_dict(restored['model_state_dict']);validate_optimizer_shapes(restored,new)
    cfg.domain_rand.motor_strength_range[0]=999
    assert plain(task_registry.env_cfgs[task]) == before


@pytest.mark.parametrize('variant', IDS)
def test_reject_wrong_contract_and_manifest(variant):
    entry,_,_,actor,_,state=fixture(variant)
    for section,key,value in [('policy','action_mode','bad'),('policy','film_v02_enabled',False),
                              ('algorithm','actor_phys_enabled',not entry['variant'] in (7,10,11,15))]:
        bad=copy.deepcopy(state);bad['training_state']['contract']['training'][section][key]=value
        with pytest.raises(ValueError):validate_method(bad,entry,entry['checkpoint'])
    with pytest.raises(ValueError,match='run/filename'):validate_method(state,entry,'wrong/model_22000.pt')
    bad=copy.deepcopy(state);bad['iteration']+=1
    with pytest.raises(ValueError,match='iteration'):validate_method(bad,entry,entry['checkpoint'])
    migrated=migrate(state);migrated['pilot_profile_finetune']=state_metadata(state['iteration'],0,Schedule(),
        validate_method(state,entry,entry['checkpoint']))
    migrated['pilot_profile_finetune']['method']['variant']=99
    with pytest.raises(ValueError,match='source/variant'):validate_method(migrated,entry,'any.pt',resume=True)
    if variant==15:
        bad=copy.deepcopy(state);bad['training_state']['contract']['training']['algorithm']['actor_phys_pos_fk_enabled']=True
        with pytest.raises(ValueError,match='ID15'):validate_method(bad,entry,entry['checkpoint'])


@pytest.fixture
def dispatch(tmp_path):
    repo=tmp_path/'checkout with spaces';tools=repo/'containers/isaaclab';scripts=repo/'legged_gym/scripts'
    tools.mkdir(parents=True);scripts.mkdir(parents=True)
    for name in ('run.sh','launch_pilot_profile_finetune.sh','pilot_profile_finetune_manifest.json'):
        shutil.copy2(ROOT/'containers/isaaclab'/name,tools/name)
    for script in (ROOT/'containers/isaaclab').glob('*__finetune.sbatch'):
        shutil.copy2(script,tools/script.name)
    for name in ('b1z1_pilot_profile_finetune_unity.sh','train_pilot_profile_finetune.py'):
        shutil.copy2(ROOT/'legged_gym/scripts'/name,scripts/name)
    image=tmp_path/'existing image.sif';image.touch()
    fake=tmp_path/'module'
    fake.write_text('#!/bin/bash\n[[ "$*" == "load apptainer/latest" ]] || exit 2\necho MODULE_LOADED\n');fake.chmod(0o755)
    fake=tmp_path/'srun'
    fake.write_text('#!/bin/bash\n[[ "$SLURM_EXPORT_ENV" == ALL ]] || exit 2\necho SRUN_EXPORT_ALL\nexec "$@"\n');fake.chmod(0o755)
    fake=tmp_path/'nvidia-smi'
    fake.write_text(f'#!{sys.executable}\n'+'''
import os,signal,sys,time
from pathlib import Path
p=Path(os.environ['RUN_DIR'])
(p/'monitor.pid').write_text(str(os.getpid()))
def stop(*args):
    (p/'monitor.stopped').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM,stop)
assert sys.argv[-2:]==['-l','5']
print('timestamp,index,uuid,utilization.gpu,memory.used,memory.total,power.draw',flush=True)
while True:time.sleep(.05)
''');fake.chmod(0o755)
    # Execute the real two shell dispatchers and real parser, mock only Apptainer/Python runtime.
    fake=tmp_path/'apptainer'
    fake.write_text(f'#!{sys.executable}\n'+'''
import json,os,subprocess,sys
from pathlib import Path
args=sys.argv[1:];print(json.dumps(dict(container=args,visibility=os.environ['APPTAINERENV_CUDA_VISIBLE_DEVICES'])),flush=True)
env=dict(os.environ);env.update({k[13:]:v for k,v in env.copy().items() if k.startswith('APPTAINERENV_')})
command=args[args.index(str(Path(env['IMAGE']).resolve()))+1:]
raise SystemExit(subprocess.call(command,cwd=Path(env['REPO'])/'legged_gym/scripts',env=env))
''');fake.chmod(0o755)
    fake=tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\n'+'''
import argparse,json,os,runpy,sys
sys.argv=sys.argv[2:]
parse=argparse.ArgumentParser.parse_args
def capture(self,*a,**kw):
    value=parse(self,*a,**kw)
    print(json.dumps(dict(parsed=vars(value),visibility=os.environ['CUDA_VISIBLE_DEVICES'],simulator=os.environ['SIMULATOR']),default=str))
    raise SystemExit(int(os.environ.get('MOCK_TRAIN_STATUS','0')))
argparse.ArgumentParser.parse_args=capture
runpy.run_path(sys.argv[0],run_name='__main__')
''');fake.chmod(0o755)
    env=dict(os.environ,PATH=str(tmp_path)+os.pathsep+os.environ['PATH'],IMAGE=str(image),REPO=str(repo),
        PROJECT=str(tmp_path/'project'),RUN_DIR=str(tmp_path/'new output'),CHECKPOINT_ROOT=str(tmp_path/'source runs'),
        RUNTIME_DIR=str(tmp_path/'runtime'),CUDA_VISIBLE_DEVICES='GPU-scheduler-uuid',
        NUM_ENVS='64',CONTINUATION_UPDATES='12',FINETUNE_SMOKE='1')
    Path(env['PROJECT']).mkdir()
    for key in ('CONTINUATION_RESUME','PILOT_RESUME_RUN','PREFLIGHT_ONLY','NVIDIA_ICD_FILE'):
        env.pop(key,None)
    def run(variant,*args):
        script=next(tools.glob(f'*__ab{variant}-*__finetune.sbatch'))
        return subprocess.run(['bash',str(script),*args],
                              env=env,capture_output=True,text=True)
    return env,run


@pytest.mark.parametrize('variant',IDS)
def test_complete_dispatch_readonly_mounts_and_resume(dispatch,variant):
    env,run=dispatch;entry=manifest_entry(variant)
    env.pop('NUM_ENVS');env.pop('CONTINUATION_UPDATES')  # Smoke defaults, not production defaults.
    source=Path(env['CHECKPOINT_ROOT'])/entry['checkpoint'];source.parent.mkdir(parents=True);source.touch()
    (source.parent/'saved_config.py').write_text('# fixture')
    resume=Path(env['PROJECT'])/'resume with spaces'/'continuation 250.pt';resume.parent.mkdir(parents=True);resume.touch()
    env['CONTINUATION_RESUME']=str(resume)
    result=run(variant);assert result.returncode==0,result.stderr
    assert 'MODULE_LOADED' in result.stdout and 'SRUN_EXPORT_ALL' in result.stdout
    rows=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
    container,parsed=rows[-2:];args=parsed['parsed']
    assert args['variant']==variant and args['iterations']==12 and args['num_envs']==64 and args['smoke']
    assert args['gpu']=='cuda:0' and parsed['visibility']=='GPU-scheduler-uuid'
    assert parsed['simulator']=='isaaclab_b1z1_pact'
    assert args['checkpoint']==f'/pilot_source/{source.parent.name}/{source.name}'
    assert args['resume']=='/pilot_resume/resume with spaces/continuation 250.pt'
    assert f'{source.parent}:/pilot_source/{source.parent.name}:ro' in container['container']
    assert f'{resume.parent}:/pilot_resume/{resume.parent.name}:ro' in container['container']
    assert args['output_dir']=='/output/continuation'
    assert source.stat().st_size==0 and resume.stat().st_size==0
    again=run(variant);assert again.returncode!=0 and 'new job-specific' in again.stderr


def test_missing_source_and_device_checks(dispatch):
    env,run=dispatch
    result=run(6);assert result.returncode!=0 and 'Missing source checkpoint' in result.stderr
    source=Path(env['CHECKPOINT_ROOT'])/manifest_entry(6)['checkpoint'];source.parent.mkdir(parents=True);source.touch()
    result=run(6,'--gpu','cuda:1');assert result.returncode!=0 and 'managed by this launcher' in result.stderr
    env['RUN_DIR']=str(source.parent/'must not create')
    result=run(6)
    assert result.returncode!=0 and 'overlaps source or resume run' in result.stderr
    assert not Path(env['RUN_DIR']).exists()


def test_all_shell_syntax():
    scripts=list((ROOT/'containers/isaaclab').glob('*__finetune.sbatch'))
    assert len(scripts)==7
    scripts += [ROOT/'containers/isaaclab/run.sh',ROOT/'containers/isaaclab/launch_pilot_profile_finetune.sh',
                ROOT/'legged_gym/scripts/b1z1_pilot_profile_finetune_unity.sh']
    for script in scripts:subprocess.run(['bash','-n',str(script)],check=True)


@pytest.mark.parametrize('variant',IDS)
def test_production_dispatch_preserves_original_count_and_budget(dispatch,variant):
    env,run=dispatch;entry=manifest_entry(variant)
    env.pop('NUM_ENVS');env.pop('CONTINUATION_UPDATES');env.pop('FINETUNE_SMOKE')
    source=Path(env['CHECKPOINT_ROOT'])/entry['checkpoint'];source.parent.mkdir(parents=True);source.touch()
    result=run(variant);assert result.returncode==0,result.stderr
    parsed=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')][-1]['parsed']
    assert parsed['iterations']==10000 and parsed['num_envs']==10240 and not parsed['smoke']
    assert (parsed['freeze_updates'],parsed['mixture_updates'],parsed['sigma_updates'])==(1000,1000,1500)
    assert parsed['variant']==variant and parsed['gpu']=='cuda:0'
    script=next((ROOT/'containers/isaaclab').glob(f'*__ab{variant}-*__finetune.sbatch'))
    text=script.read_text()
    assert script.name.startswith(entry['label']+'__') and '--job-name='+entry['label']+'__' in text
    for setting in ('--time=5-00:00:00','--mail-user=oyoungquist@umass.edu','--mail-type=BEGIN,END,FAIL'):
        assert setting in text


@pytest.mark.parametrize('status',[0,37])
def test_monitor_cleanup_and_training_exit_status(dispatch,status):
    env,run=dispatch;source=Path(env['CHECKPOINT_ROOT'])/manifest_entry(11)['checkpoint']
    source.parent.mkdir(parents=True);source.touch();env['MOCK_TRAIN_STATUS']=str(status)
    result=run(11);assert result.returncode==status,result.stderr
    output=Path(env['RUN_DIR'])
    assert (output/'diagnostics.txt').is_file() and (output/'gpu_usage.csv').is_file()
    assert (output/'monitor.stopped').is_file()
    with pytest.raises(ProcessLookupError):os.kill(int((output/'monitor.pid').read_text()),0)


@pytest.mark.parametrize('setting,value',[('NUM_ENVS','4096'),('NUM_ENVS','64'),('CONTINUATION_UPDATES','5000')])
def test_production_rejects_smoke_sized_overrides(dispatch,setting,value):
    env,run=dispatch;env.update(FINETUNE_SMOKE='0',NUM_ENVS='10240',CONTINUATION_UPDATES='10000')
    env[setting]=value
    result=run(11)
    assert result.returncode!=0 and 'Production requires' in result.stderr
    assert not Path(env['RUN_DIR']).exists() and not Path(env['RUNTIME_DIR']).exists()


def test_production_rejects_compressed_schedule_before_launch(dispatch):
    env,run=dispatch;env.update(FINETUNE_SMOKE='0',NUM_ENVS='10240',CONTINUATION_UPDATES='10000')
    result=run(11,'--freeze-updates=1')
    assert result.returncode!=0 and 'Production schedule' in result.stderr
    assert not Path(env['RUN_DIR']).exists()
