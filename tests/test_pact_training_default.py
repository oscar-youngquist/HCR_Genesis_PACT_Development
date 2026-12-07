"""Exercise the existing PACT training CLI without a simulator."""
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import legged_gym.envs
from legged_gym.envs.b1z1.b1z1_pact import training as launcher
from legged_gym.utils.task_registry import task_registry
from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
from rsl_rl.utils.b1z1_training_checkpoint import plain
from test_b1z1_facet_launchers import container_dispatch


def arguments(task='b1z1_pact', **overrides):
    values=dict(task=task,seed=0,cpu=False,gpu='cuda:0',num_envs=10240,
                max_iterations=27500,resume=False,load_run=None,ckpt=-1,
                debug=False,sync_wandb=False,pinn_loss_weight=None,headless=True)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize('task', [v.task_name for v in B1Z1_PACT_ABLATIONS.values()]+['b1z1_ppo_pos'])
def test_registered_cli_resolves_fresh_defaults_and_preserves_ablation(task,tmp_path):
    native=arguments(task)
    cfg_before=plain(task_registry.env_cfgs[task])
    train_before=plain(task_registry.train_cfgs[task])
    options=launcher.training_options(native)
    assert options.seed==0 and options.num_envs==10240 and options.iterations==27500
    assert options.resume is None and not options.smoke
    output=options.output_dir
    assert output.parent==launcher.ROOT/'logs'/'b1z1'/train_before['runner']['experiment_name']
    assert output.name.endswith('_'+train_before['runner']['run_name'])
    options.output_dir=tmp_path/'preflight';options.preflight_only=True
    launcher.run(options,native_args=native)
    environment=json.loads((tmp_path/'preflight/resolved_environment.json').read_text())
    training=json.loads((tmp_path/'preflight/resolved_training.json').read_text())
    assert environment['seed']==0 and training['seed']==0
    assert environment['tracking_curriculum']['smoke'] is False
    assert environment['profile_finetune']['version']==2
    assert environment['compliance']['full_travel_check']
    assert environment['domain_rand']==cfg_before['domain_rand']
    assert training['runner']['experiment_name']==train_before['runner']['experiment_name']
    assert training['policy'].get('action_mode','coupled')==train_before['policy'].get('action_mode','coupled')
    assert training['policy']['conditioning_mode']==train_before['policy']['conditioning_mode']
    if training['policy']['conditioning_mode']=='film':
        assert training['policy']['film_profile_conditioning']
    for flag in ('representation_pinn_enabled','actor_phys_enabled',
                 'actor_phys_pos_fk_enabled','actor_phys_arm_feedforward_enabled'):
        assert training['algorithm'].get(flag)==train_before['algorithm'].get(flag)
    assert plain(task_registry.env_cfgs[task])==cfg_before
    assert plain(task_registry.train_cfgs[task])==train_before


def test_native_train_dispatch_and_protected_task_fallthrough(monkeypatch):
    from legged_gym.scripts import train
    calls=[]
    monkeypatch.setattr(launcher,'run_registered',lambda args:calls.append(args.task))
    train.train(arguments())
    assert calls==['b1z1_pact']
    class ExistingPath(Exception):pass
    def existing(**kwargs):raise ExistingPath(kwargs['name'])
    monkeypatch.setattr(train.task_registry,'make_env',existing)
    for task in ('b1z1_unifp','b1z1_unifp_original','b1z1_facet','go2_hard_pact','b1z1_pact_pos'):
        assert launcher.registered_variant(task) is None
        with pytest.raises(ExistingPath,match=task):train.train(arguments(task))


def test_native_argument_forwarding_and_resume_resolution(monkeypatch):
    native=arguments('b1z1_pact_ab7_position_full',resume=True,load_run='run with spaces',ckpt=250,
                     max_iterations=30000,num_envs=4096,sync_wandb=True,pinn_loss_weight=0.)
    resolved=[]
    def resolve(root,load_run,checkpoint):
        resolved.append((root,load_run,checkpoint))
        return '/source/run with spaces/model_250.pt'
    monkeypatch.setattr('legged_gym.utils.helpers.get_load_path',resolve)
    calls=[]
    monkeypatch.setattr(launcher,'run',lambda options,native_args:calls.append((options,native_args)))
    launcher.run_registered(native)
    options,passed=calls[0]
    assert passed is native
    assert options.resume==Path('/source/run with spaces/model_250.pt')
    assert options.iterations==30000
    assert resolved[0][1:]==('run with spaces',250)


def test_old_checkpoint_not_silently_restarted(tmp_path):
    old=tmp_path/'old.pt';torch.save({'model_state_dict':{}},old)
    native=arguments()
    options=launcher.training_options(native)
    options.resume=old;options.output_dir=tmp_path/'new';options.preflight_only=True
    with pytest.raises(ValueError,match='legacy migration'):
        launcher.run(options,native_args=native)
    assert not (tmp_path/'new').exists()


def test_native_explicit_overrides_and_omitted_defaults(tmp_path):
    native=arguments(num_envs=None,max_iterations=None,pinn_loss_weight=0.,sync_wandb=True,debug=True)
    options=launcher.training_options(native)
    assert options.num_envs is None and options.iterations is None
    options.output_dir=tmp_path/'preflight';options.preflight_only=True
    launcher.run(options,native_args=native)
    env=json.loads((tmp_path/'preflight/resolved_environment.json').read_text())
    train=json.loads((tmp_path/'preflight/resolved_training.json').read_text())
    assert env['env']['num_envs']==task_registry.env_cfgs[native.task].env.num_envs
    assert train['runner']['max_iterations']==task_registry.train_cfgs[native.task].runner.max_iterations
    assert train['policy']['pinn_loss_weight']==0.
    assert train['runner']['sync_wandb'] and env['env']['debug']


def test_standard_parser_supports_optional_checks_without_variant(monkeypatch,tmp_path):
    from legged_gym.utils.helpers import get_args
    monkeypatch.setattr('sys.argv',['train.py','--task=b1z1_pact','--seed=0',
        '--num_envs=64','--max_iterations=2','--headless','--pact_smoke',
        '--pact_preflight_only','--pact_output_dir',str(tmp_path/'preflight')])
    native=get_args();options=launcher.training_options(native)
    assert options.smoke and options.preflight_only and options.seed==0
    assert options.iterations==2 and options.num_envs==64
    assert options.output_dir==tmp_path/'preflight'
    launcher.run_registered(native)
    config=json.loads((options.output_dir/'resolved_training.json').read_text())
    assert config['runner']['max_iterations']==2


@pytest.mark.parametrize('task',['b1z1_pact','b1z1_pact_ab7_position_full','b1z1_pact_ab15_no_channel_physics'])
def test_training_uses_config_bounds_without_cli_override(task,monkeypatch,tmp_path):
    from legged_gym.envs.b1z1.b1z1_pact.training_curriculum import schedule
    from legged_gym.utils.b1z1_experiment import materialize
    cfg=task_registry.env_cfgs[task].tracking_curriculum
    values=dict(tracking_start=.3,tracking_end=.9,sigma_initial=.8,sigma_final=.4,
                fk_initial=.02,fk_final=.005,targeted_fraction=.45)
    for name,value in values.items():monkeypatch.setattr(cfg,name,value)
    native=arguments(task)
    options=launcher.training_options(native)
    assert not hasattr(options,'fk_final')
    options.output_dir=tmp_path/'resolved';options.preflight_only=True
    launcher.run(options,native)
    env=json.loads((options.output_dir/'resolved_environment.json').read_text())
    train=json.loads((options.output_dir/'resolved_training.json').read_text())
    assert {k:env['tracking_curriculum'][k] for k in values}==values
    assert env['rewards']['tracking_ee_sigma']==.8
    assert train['algorithm']['actor_phys_pos_fk_deadband']==.02
    settings=materialize(cfg)
    middle=schedule(settings,.6)
    assert middle['targeted_fraction']==pytest.approx(.225)
    assert middle['tracking_ee_sigma']==pytest.approx(.6)
    assert middle['fk_deadband']==pytest.approx(.0125)
    assert schedule(settings,.9)['fk_deadband']==pytest.approx(.005)


def test_schedule_bound_cli_removed(monkeypatch):
    from legged_gym.utils.helpers import get_args
    monkeypatch.setattr('sys.argv',['train.py','--task=b1z1_pact','--pact_fk_final=.005'])
    with pytest.raises(SystemExit) as caught:get_args()
    assert caught.value.code==2


def test_checkpoint_key_alias_preserves_values_and_rejects_ambiguity():
    tensor=torch.ones(2,3)
    legacy={'dico_fresh':{'version':1,'tracking_quality':.7},'model_state_dict':{'w':tensor},
            'training_state':{'contract':{'environment':{'dico_fresh':{'fk_final':.005},
              'source_hashes':{'simulator':'old-hash'}},'training':{'lr':.0003}}}}
    renamed,changed=launcher.normalize_checkpoint_names(legacy)
    assert changed and 'dico_fresh' not in renamed
    assert renamed['pact_training']['tracking_quality']==.7
    assert renamed['model_state_dict']['w'] is tensor
    env=renamed['training_state']['contract']['environment']
    assert env['tracking_curriculum']['fk_final']==.005
    assert env['source_hashes']=={'simulator':'old-hash'}
    assert 'tracking_curriculum' not in legacy['training_state']['contract']['environment']
    assert launcher.normalize_checkpoint_names(renamed)==(renamed,False)
    with pytest.raises(ValueError,match='Ambiguous'):
        launcher.normalize_checkpoint_names(dict(legacy,pact_training={'version':1}))


@pytest.mark.parametrize('task',[entry.task_name for index,entry in B1Z1_PACT_ABLATIONS.items()
                                if index!=12]+['b1z1_ppo_pos'])
def test_existing_unity_scripts_keep_exact_interface(container_dispatch,task):
    dispatch,environment=container_dispatch
    script=task+'_unity.sh'
    source=launcher.ROOT/'legged_gym/scripts'/script
    shutil.copy2(source,Path(environment['REPO'])/'legged_gym/scripts'/script)
    subprocess.run(['bash','-n',str(source)],check=True)
    result=dispatch('script',script,'--seed=0','--num_envs=10240','--max_iterations=27500',
                    '--load_run=run with spaces')
    assert result.returncode==0,result.stderr
    record=json.loads(result.stdout.splitlines()[-1])
    assert record['simulator']=='isaaclab_b1z1_pact'
    assert record['visibility']==environment['CUDA_VISIBLE_DEVICES']
    assert record['argv']==['train.py','--task='+task,'--seed=1','--gpu=cuda:0','--headless',
                            '--seed=0','--num_envs=10240','--max_iterations=27500',
                            '--load_run=run with spaces']
