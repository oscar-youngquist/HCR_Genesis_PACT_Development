"""Isolated full-state PILOT continuation; never changes the source checkpoint."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))


class SingleValue(argparse.Action):
    """Do not silently replace identity/budget settings, including alias spellings."""
    def __call__(self, parser, namespace, value, option_string=None):
        if getattr(self, '_supplied', False):
            parser.error('Duplicate argument: '+option_string)
        self._supplied=True
        setattr(namespace,self.dest,value)


def randomized_readback(env):
    """Installed PhysX API readback; never replace randomized mechanics by midpoints."""
    import torch
    sim=env.simulator;view=sim._robot.root_physx_view;dr=env.cfg.domain_rand
    values={'armature':view.get_dof_armatures(),
            'friction':view.get_dof_friction_properties()[...,0],
            'passive_damping':view.get_dof_dampings(),
            'kp_multiplier':sim._kp_scale,'kd_multiplier':sim._kd_scale,
            'motor_multiplier':sim._motor_strength}
    bounds={'armature':dr.joint_armature_range,'friction':dr.joint_friction_range_end,
            'passive_damping':dr.joint_damping_range_end,'kp_multiplier':dr.kp_range,
            'kd_multiplier':dr.kd_range,'motor_multiplier':dr.motor_strength_range}
    report={}
    for key,v in values.items():
        v=torch.as_tensor(v).detach().cpu();lo,hi=bounds[key]
        if not torch.isfinite(v).all() or (v<lo-1e-5).any() or (v>hi+1e-5).any():
            raise ValueError('Randomized joint mechanics outside saved range: '+key)
        if hi>lo and v.std()==0:raise ValueError('Randomization unexpectedly constant: '+key)
        report[key]=dict(min=v.min().item(),max=v.max().item(),std=v.std().item(),
                        saved_range=list(bounds[key]),values=v.tolist())
    report['body_masses']=view.get_masses().cpu().tolist()
    report['body_coms']=view.get_coms().cpu().tolist()
    report['joint_names']=list(env.cfg.asset.dof_names)
    report['physx_joint_indices']=list(sim._dof_indices)
    report['note']='PhysX arrays in articulation order; PD/motor arrays in configured order.'
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--variant',action=SingleValue,type=int,choices=[6,7,8,9,10,11,15],default=11)
    p.add_argument('--manifest',action=SingleValue,type=Path,default=ROOT/'containers/isaaclab/pilot_profile_finetune_manifest.json')
    p.add_argument('--checkpoint',action=SingleValue,type=Path,default=ROOT/'logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved/model_23200.pt')
    p.add_argument('--resume',action=SingleValue,type=Path,help='Resume a migrated full-state checkpoint; schedule is restored')
    p.add_argument('--iterations',action=SingleValue,type=int,required=True,help='Total continuation budget, not additional updates on resume')
    p.add_argument('--num-envs','--num_envs',action=SingleValue,type=int,default=None);p.add_argument('--gpu',action=SingleValue,default='cuda:1')
    p.add_argument('--output-dir',action=SingleValue,type=Path,required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--freeze-updates',action=SingleValue,type=int,default=1000);p.add_argument('--mixture-updates',action=SingleValue,type=int,default=1000)
    p.add_argument('--sigma-updates',action=SingleValue,type=int,default=1500);p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args()
    if args.num_envs is None:args.num_envs=64 if args.smoke else 10240
    if args.iterations<1 or args.num_envs<1:p.error('Positive budgets required')
    if args.smoke and (args.iterations>20 or not 64<=args.num_envs<=128):p.error('Smoke requires <=20 updates and 64--128 robots')
    if args.output_dir.exists():raise FileExistsError('Use a new output directory')
    os.environ['SIMULATOR']='isaaclab_b1z1_pact'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
    import torch
    from rsl_rl.utils.pilot_profile_finetune import Schedule,migrate,FrozenColumns,state_metadata,validate_resume,validate_execution,WEIGHT
    from rsl_rl.utils.pilot_finetune_manifest import manifest_entry,validate_method
    from legged_gym.scripts.train_pilot_continuation import resize_progress,differences
    from legged_gym.scripts.eval_b1z1_pilot_compliance import restore_sections
    from legged_gym.scripts.eval_b1z1_exp1 import util as shared
    from legged_gym.envs.b1z1.pilot_profile_finetune import environment_class
    from legged_gym.utils.helpers import class_to_dict,set_seed
    from legged_gym.utils.task_registry import task_registry
    path=(args.resume or args.checkpoint).resolve()
    if not path.is_file():raise FileNotFoundError('Checkpoint unavailable: '+str(path))
    if args.output_dir.resolve().is_relative_to(path.parent):
        raise ValueError('Continuation output must not be inside the source run')
    state=torch.load(path,map_location='cpu',weights_only=False)
    entry=manifest_entry(args.variant,args.manifest)
    method=validate_method(state,entry,path,resume=bool(args.resume))
    saved=copy.deepcopy(state['training_state']['contract'])
    if args.resume:
        previous,schedule=validate_resume(state)
        for flag,field in (('--freeze-updates','freeze_updates'),('--mixture-updates','mixture_updates'),('--sigma-updates','sigma_updates')):
            if any(a==flag or a.startswith(flag+'=') for a in sys.argv) and getattr(args,field)!=getattr(schedule,field):
                raise ValueError('Resume restores the saved schedule; conflicting override: '+flag)
        origin=previous['origin_iteration'];completed=previous['completed_updates']
        if args.smoke!=saved['environment']['profile_finetune']['smoke']:
            raise ValueError('Cannot interchange smoke and production continuations')
    else:
        state=migrate(state);origin=state['iteration'];completed=0
        schedule=Schedule(1,2,2) if args.smoke else Schedule(args.freeze_updates,args.mixture_updates,args.sigma_updates)
    if args.iterations<=completed:raise ValueError('Requested total budget already completed')
    # Materialize nested sections; never mutate registry classes or shared dictionaries.
    cfg=shared.materialize(task_registry.env_cfgs[entry['task']])
    train=shared.materialize(task_registry.train_cfgs[entry['task']])
    parent=task_registry.task_classes[entry['task']]
    expected_parent='B1Z1PPOPos' if method['action_mode']=='position' else 'B1Z1PACT'
    if parent.__name__!=expected_parent:raise ValueError('Unexpected registered physical task')
    from legged_gym.envs.b1z1.pilot_interactions import prepare_restore
    prepare_restore(cfg,saved['environment'])
    restore_sections(cfg,saved['environment']);restore_sections(train,saved['training'])
    cfg._compliance_layout_added=True
    old_count=cfg.env.num_envs
    validate_execution(smoke=args.smoke,environments=args.num_envs,saved_environments=old_count,
        updates=args.iterations,schedule=schedule,previous=previous if args.resume else None)
    cfg.env.num_envs=args.num_envs;train.policy.film_profile_conditioning=True
    if not args.resume:
        cfg.profile_finetune=dict(version=1,smoke=args.smoke,family_weights=[.3,.3,.2,.1,.1],
            elevation_bins=3,radius_bins=2,pose_attempts=8,settle_tolerance_m=.08,
            onset_s=1.5 if args.smoke else cfg.pilot_interactions.onset_s,
            settling_timeout_s=2.5 if args.smoke else 10.,schedule=state_metadata(origin,0,schedule)['schedule'])
    train.runner.max_iterations=origin+args.iterations;train.runner.save_interval=250
    train.runner.resume=False;train.runner.experiment_name=entry['task']+'_profile_finetune';train.runner.run_name='profile_film_v1'
    train.policy.pretrained_path=None
    config=class_to_dict(train)
    # Compare the resolved saved contract before simulation, not just defaults.
    from rsl_rl.utils.b1z1_training_checkpoint import RUNTIME
    compared_training=copy.deepcopy(config)
    compared_training['runner']={k:v for k,v in compared_training['runner'].items() if k not in RUNTIME}
    config_changes=differences(dict(environment=saved['environment'],training=saved['training']),
        dict(environment=class_to_dict(cfg),training=compared_training))
    approved={'.training.policy.film_profile_conditioning'}
    if args.smoke:approved.add('.environment.env.num_envs')
    bad=[d for d in config_changes if d['path'] not in approved
         and not (d['path']=='.environment.profile_finetune' and not args.resume)]
    if bad:raise ValueError('Unapproved resolved configuration differences: '+json.dumps(bad))
    # Strict network/Adam preflight before constructing a simulator or dynamics backend.
    from legged_gym.scripts.eval_b1z1_exp1 import build_actor
    from rsl_rl.utils.pilot_finetune_manifest import validate_optimizer_shapes
    dimensions=cfg.env
    actor=build_actor(SimpleNamespace(num_obs=dimensions.num_observations,
        num_privileged_obs=dimensions.num_privileged_obs,num_crit_obs_stack=dimensions.num_priv_stack,
        num_actions=dimensions.num_actions,num_obs_hist=dimensions.num_obs_hist,
        num_exp_labels=dimensions.num_explicit_recon_obs,device='cpu'),train,state)
    validate_optimizer_shapes(state,actor)
    del actor
    args.output_dir.mkdir(parents=True)
    report=dict(status='preflight',command=[sys.executable,*sys.argv],checkpoint=str(path),
        sha256=shared.file_hash(path),origin_iteration=origin,method=method,manifest_entry=entry,
        schedule=state_metadata(origin,completed,schedule,method,args.iterations),
        source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        requested_total_updates=args.iterations,already_completed=completed,
        saved_num_envs=old_count,num_envs=args.num_envs,smoke=args.smoke,
        normalization='Saved observation scales and all network buffers retained; no running observation normalizer exists in this actor.',
        unavailable_restore=['PhysX/episode state, action-delay queue and FiLM history restart in fresh episodes; not exact simulation replay.'])
    method['source_sha256']=(previous.get('method',{}).get('source_sha256') if args.resume else report['sha256'])
    print(json.dumps(dict(method=method,checkpoint=str(path),sha256=report['sha256'],
        schedule=report['schedule'],output=str(args.output_dir)),indent=2),flush=True)
    dump(args.output_dir/'report.json',report)
    dump(args.output_dir/'configuration_comparison.json',dict(
        saved_environment_count=old_count,resolved_environment_count=args.num_envs,
        source_relative_budget=args.iterations,already_completed=completed,remaining_updates=args.iterations-completed,
        differences=config_changes,runtime_changes=dict(experiment_name=train.runner.experiment_name,
            run_name=train.runner.run_name,max_iterations=train.runner.max_iterations,
            relative_save_interval=250,resume='full learning state, fresh physical episodes'),
        schedule=state_metadata(origin,completed,schedule,method,args.iterations)))
    dump(args.output_dir/'resolved_environment.json',class_to_dict(cfg));dump(args.output_dir/'resolved_training.json',config)
    sources=['rsl_rl/modules/actor_critic_b1z1_pact.py','rsl_rl/runners/b1z1_pact_runner.py',
        'rsl_rl/utils/pilot_profile_finetune.py','rsl_rl/utils/pilot_finetune_manifest.py','legged_gym/envs/b1z1/pilot_profile_finetune.py',
        'legged_gym/scripts/train_pilot_profile_finetune.py']
    code=args.output_dir/'source';code.mkdir()
    for name in sources:
        target=code/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    report['source_hashes']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    patch=subprocess.check_output(['git','diff','--',*sources],cwd=ROOT)
    for name in sources:
        if subprocess.run(['git','ls-files','--error-unmatch',name],cwd=ROOT,capture_output=True).returncode:
            patch+=subprocess.run(['git','diff','--no-index','/dev/null',name],cwd=ROOT,capture_output=True).stdout
    (args.output_dir/'source.diff').write_bytes(patch)
    shutil.copy2(args.manifest,args.output_dir/'checkpoint_manifest.json')
    # Resolved contracts inside the checkpoint, not arbitrary imported archive code,
    # are authoritative. Preserve nearby configuration files for provenance only.
    for archive in path.parent.glob('*config*.py'):
        shutil.copy2(archive,code/archive.name)
    dump(args.output_dir/'report.json',report)
    if args.preflight_only:return
    env=None
    try:
        from legged_gym.envs.b1z1.pilot_profile_finetune import environment_class
        from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
        from rsl_rl.utils.b1z1_training_checkpoint import atomic_save
        set_seed(train.seed)
        env=environment_class(parent)(cfg,class_to_dict(cfg.sim),args.gpu,True)
        class Runner(B1Z1PACTRunner):
            def save(self,path,iteration=None):
                # Do not publish a checkpoint lacking continuation metadata,
                # even if interrupted between the native save and augmentation.
                with tempfile.TemporaryDirectory(prefix='.checkpoint-',dir=args.output_dir) as tmp:
                    native=Path(tmp)/'native.pt'
                    super().save(native,iteration)
                    record=torch.load(native,map_location='cpu',weights_only=False)
                record['pilot_profile_finetune']=state_metadata(origin,record['iteration']-origin,schedule,method,args.iterations)
                record['pilot_profile_finetune']['sampler_counters']=env.interactions.counters.cpu()
                atomic_save(record,path)

            def on_update_complete(self,iteration):
                relative=iteration-origin
                if relative%250==0 or relative in schedule.boundaries:
                    self.save(str(args.output_dir/f'continuation_{relative:06d}.pt'))

            def _log(self,iteration,final_iteration,metrics,*rest):
                metrics.update({'FineTune/'+k:float(v) for k,v in env.finetune_schedule.items()})
                metrics['FineTune/profile_gradient_norm']=columns.gradient_norm.item()
                metrics['FineTune/profile_weight_norm']=self.actor_critic.film.network[0].weight[:,40:].norm().item()
                from legged_gym.envs.b1z1.pilot_profile_finetune import FAMILIES
                totals=torch.stack((env.interactions.accepted.sum(-1),env.interactions.loaded.sum(-1)*env.dt)).cpu()
                for i,name in enumerate(FAMILIES):
                    metrics['FineTune/accepted_'+name]=totals[0,i].item()
                    metrics['FineTune/loaded_seconds_'+name]=totals[1,i].item()
                if columns.frozen and metrics['FineTune/profile_weight_norm']!=0:raise AssertionError('Frozen columns changed')
                super()._log(iteration,final_iteration,metrics,*rest)
                scalar={k:float(v) for k,v in metrics.items() if isinstance(v,(float,int)) or torch.is_tensor(v) and v.numel()==1}
                scalar.update(iteration=iteration,continuation_update=iteration-origin)
                with (args.output_dir/'scalars.jsonl').open('a') as f:f.write(json.dumps(scalar,allow_nan=False)+'\n')
        runner=Runner(env,config,str(args.output_dir),args.gpu)
        runner.save_interval=10**12  # Relative cadence and boundaries above; parent still saves final.
        actual=runner._training_contract
        delta=differences(state['training_state']['contract'],actual)
        def allowed(d):
            if d['path'].startswith('.environment.profile_finetune'):return not args.resume
            if d['path']=='.environment.env.num_envs':return args.smoke
            if d['path'] in ('.grf_semantics.contact_capacity_total','.grf_semantics.sensor_count'):
                return d['old']*args.num_envs==d['new']*old_count
            return False
        bad=[d for d in delta if not allowed(d)]
        report['contract_changes']=delta
        if bad:raise ValueError('Unapproved contract differences: '+json.dumps(bad))
        state['training_state'],indices=resize_progress(state['training_state'],old_count,args.num_envs)
        state['training_state']['contract']=copy.deepcopy(actual)
        report['progress_row_indices']=indices.tolist()
        with tempfile.TemporaryDirectory(prefix='pilot-profile-resume-') as tmp:
            bridge=Path(tmp)/'resume.pt';torch.save(state,bridge);runner.load(str(bridge),load_optimizer=True)
        columns=FrozenColumns(runner.actor_critic.film.network[0].weight,runner.alg.actor_optimizer.optimizer)
        def update_schedule(iteration):
            relative=iteration-origin
            if relative<0:return
            env.finetune_schedule=schedule.at(relative)
            env.cfg.rewards.tracking_ee_sigma=env.finetune_schedule['tracking_ee_sigma']
            columns.set_update(schedule,relative)
        env.finetune_callback=update_schedule
        update_schedule(runner.current_learning_iteration)
        if args.resume:env.interactions.counters.copy_(previous['sampler_counters'].to(env.device))
        runner._resume_fresh_episodes()
        dump(args.output_dir/'mechanics_initial.json',randomized_readback(env))
        initial={k:v.detach().cpu().clone() for k,v in runner.actor_critic.state_dict().items()
                 if k.startswith(('context_encoder.','explicit_decoder.','physics_decoder.'))}
        bad_grad=torch.zeros((),device=args.gpu)
        def check(g):bad_grad.add_((~torch.isfinite(g)).sum());return g
        for param in runner.actor_critic.parameters():
            if param.requires_grad:param.register_hook(check)
        # Smoke-only reset at the full-mixture boundary obtains exposure within
        # twenty updates. Production never resets at a schedule boundary.
        if args.smoke:
            original_callback=env.finetune_callback
            reset_done=bool(args.resume)
            def smoke_callback(iteration):
                nonlocal reset_done
                original_callback(iteration)
                if iteration-origin==schedule.boundaries[1] and not reset_done:
                    reset_done=True
                    # Let the normal next-step timeout path produce matching
                    # dones, reset histories and next observations for storage.
                    env.episode_length_buf.fill_(env.max_episode_length)
            env.finetune_callback=smoke_callback
        report.update(status='running',optimizer_restored=True,learning_rate=runner.alg.learning_rate,
            force_beta=float(env._staged_force_curriculum.beta),force_curriculum=state['force_curriculum_state'])
        dump(args.output_dir/'report.json',report)
        runner.learn(args.iterations-completed,init_at_random_ep_len=False)
        dump(args.output_dir/'mechanics_final.json',randomized_readback(env))
        report.update(status='complete',completed_updates=runner.current_learning_iteration-origin,
            nonfinite_gradient_elements=bad_grad.item(),sampler=env.interactions.summary(),
            estimator_max_changes={prefix:max((v.detach().cpu()-initial[k]).abs().max().item()
                for k,v in runner.actor_critic.state_dict().items() if k.startswith(prefix))
                for prefix in ('context_encoder.','explicit_decoder.','physics_decoder.')})
        if bad_grad.item():raise AssertionError('Nonfinite gradients observed')
        import csv
        rows=[json.loads(line) for line in (args.output_dir/'scalars.jsonl').read_text().splitlines()]
        with (args.output_dir/'scalars.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*(row.keys() for row in rows))))
            writer.writeheader();writer.writerows(rows)
        dump(args.output_dir/'report.json',report)
        (args.output_dir/'COMPLETE').write_text('Requested continuation budget completed; no performance claim.\n')
    except BaseException:
        report.update(status='blocked',error=traceback.format_exc());dump(args.output_dir/'report.json',report);raise
    finally:
        if env is not None:env.simulator._app_launcher.app.close()


if __name__=='__main__':main()
