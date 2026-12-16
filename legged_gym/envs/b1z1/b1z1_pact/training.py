"""PACT training support for the standard train.py entry point."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[4]


def normalize_checkpoint_names(saved):
    """Rename the earlier development keys only; strict value checks still run.

    No weights, optimizer state, schedule values or source hashes are modified.
    Older pre-profile checkpoints remain incompatible rather than being migrated.
    """
    legacy='dico_fresh' in saved
    key='dico_fresh' if legacy else 'pact_training'
    if saved.get(key,{}).get('version')!=1:
        raise ValueError('Resume requires PACT training v1; legacy migration is not supported')
    if legacy and 'pact_training' in saved:
        raise ValueError('Ambiguous PACT checkpoint metadata')
    env=saved['training_state']['contract']['environment']
    if not legacy:
        if 'tracking_curriculum' not in env or 'dico_fresh' in env:
            raise ValueError('Inconsistent PACT curriculum contract')
        return saved,False
    if 'dico_fresh' not in env or 'tracking_curriculum' in env:
        raise ValueError('Inconsistent legacy curriculum contract')
    result=dict(saved)
    result['pact_training']=result.pop('dico_fresh')
    result['training_state']=dict(saved['training_state'])
    contract=deepcopy(saved['training_state']['contract'])
    contract['environment']['tracking_curriculum']=contract['environment'].pop('dico_fresh')
    result['training_state']['contract']=contract
    return result,True


def registered_variant(task):
    """Exact training-task allowlist; never redirect UniFP/FACET or evaluators."""
    from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
    variants={entry.task_name:key for key,entry in B1Z1_PACT_ABLATIONS.items()}
    variants['b1z1_ppo_pos']=12
    return variants.get(task)


def training_options(args):
    """Adapt the established train.py CLI without changing shared registry state."""
    from datetime import datetime
    from legged_gym.utils.task_registry import task_registry
    from legged_gym.utils.helpers import get_load_path
    variant=registered_variant(args.task)
    if variant is None:
        raise ValueError('Not a supported PACT training task: '+args.task)
    train=task_registry.train_cfgs[args.task]
    root=ROOT/'logs'/'b1z1'/train.runner.experiment_name
    output=root/(datetime.now().strftime('%b%d_%H-%M-%S')+'_'+train.runner.run_name)
    resume=None
    if args.resume or train.runner.resume:
        run=args.load_run if args.load_run is not None else train.runner.load_run
        checkpoint=args.ckpt if args.ckpt>=0 else train.runner.checkpoint
        resume=Path(get_load_path(str(root),load_run=run,checkpoint=checkpoint))
    return SimpleNamespace(variant=variant,seed=args.seed,gpu='cpu' if args.cpu else args.gpu,
        num_envs=args.num_envs,iterations=args.max_iterations,resume=resume,
        output_dir=Path(getattr(args,'pact_output_dir',None) or output),
        smoke=getattr(args,'pact_smoke',False),preflight_only=getattr(args,'pact_preflight_only',False),
        oracle_only=getattr(args,'pact_oracle_only',False))


def run_registered(args):
    return run(training_options(args),native_args=args)


def run(args,native_args):
    if args.output_dir.exists():raise ValueError('Output directory must be new')
    if args.oracle_only and not args.smoke:raise ValueError('Oracle property changes require explicit --pact_smoke')
    os.environ['SIMULATOR']='isaaclab_b1z1_pact'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
    import torch
    import legged_gym.envs
    from legged_gym.utils.task_registry import task_registry
    from legged_gym.utils.b1z1_experiment import materialize
    from legged_gym.utils.helpers import class_to_dict,set_seed
    from .training_curriculum import configure,environment_class
    from legged_gym.envs.b1z1.compliance_task import configure as compliance_config,configure_algorithm
    from legged_gym.envs.b1z1.pilot_interactions import configure as interaction_config
    from legged_gym.scripts.train_pilot_continuation import differences
    from legged_gym.scripts.train_pilot_profile_finetune import randomized_readback
    from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
    from rsl_rl.utils.b1z1_training_checkpoint import plain,atomic_save
    task=native_args.task
    cfg=materialize(task_registry.env_cfgs[task]);train=materialize(task_registry.train_cfgs[task])
    parent=task_registry.task_classes[task]
    if parent.__name__ not in ('B1Z1PACT','B1Z1PPOPos'):raise ValueError('Unsupported physical action interface')
    before=plain(dict(environment=cfg,training=train))
    names=(train.runner.experiment_name,train.runner.run_name)
    # Only the explicit smoke switch changes the resolved config; schedule
    # bounds come from the task's inherited B1Z1PACTCfg.tracking_curriculum.
    if args.smoke:cfg.tracking_curriculum.smoke=True
    configure(cfg,train)
    coordinates=getattr(native_args,'film_ee_error_coordinates',None)
    if coordinates is not None:
        train.policy.film_ee_error_coordinates=coordinates
    # Preserve existing task-specific output namespaces and CLI overrides.
    train.runner.experiment_name,train.runner.run_name=names
    cfg.env.debug=native_args.debug
    if native_args.sync_wandb:train.runner.sync_wandb=True
    if native_args.pinn_loss_weight is not None and 'pact' in task:
        train.policy.pinn_loss_weight=native_args.pinn_loss_weight
    if args.resume:
        saved,_=normalize_checkpoint_names(torch.load(args.resume,map_location='cpu',weights_only=False))
        # This list is randomly generated at config import, before training RNG
        # initialization. Restore visualization selection, not physical settings.
        cfg.viewer.rendered_envs_idx=saved['training_state']['contract']['environment']['viewer']['rendered_envs_idx']
    train.seed=args.seed;cfg.seed=args.seed
    if args.num_envs is not None:cfg.env.num_envs=args.num_envs
    elif args.smoke:cfg.env.num_envs=64
    if args.iterations is not None:train.runner.max_iterations=args.iterations
    elif args.smoke:train.runner.max_iterations=20
    if args.smoke:
        if not 1<=train.runner.max_iterations<=50 or not 16<=cfg.env.num_envs<=128:
            raise ValueError('Smoke requires <=50 updates and 16--128 environments')
        # Exercise the physics schedule and forces without altering production
        # defaults. No diagnostic midpoint mechanics or pretrained actor.
        train.policy.pinn_init_steps=0
        train.policy.pinn_warmup=1
        cfg.commands.force_curriculum_external_ramp_iterations=1
        cfg.commands.force_curriculum_gate_start_iteration=0
        cfg.commands.force_curriculum_latest_start_iteration=0
        cfg.commands.reject_nominal_tracking_iterations=0
        cfg.commands.reject_initial_external_scale=1.
        cfg.commands.reject_external_ramp_iterations=1
    interaction_config(cfg);compliance_config(cfg)
    config=class_to_dict(train)
    configure_algorithm(config['algorithm'],cfg)
    args.output_dir.mkdir(parents=True)
    def dump(name,value):
        (args.output_dir/name).write_text(json.dumps(plain(value),indent=2,allow_nan=False))
    report=dict(status='preflight',task=task,variant=args.variant,seed=args.seed,
        command=[sys.executable,*sys.argv],revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        smoke=args.smoke,training_from_scratch=args.resume is None,checkpoint_migration=False,
        changes=differences(before,plain(dict(environment=cfg,training=config))))
    dump('resolved_environment.json',plain(cfg));dump('resolved_training.json',config)
    dump('report.json',report)
    patch=subprocess.check_output(['git','diff'],cwd=ROOT)
    new=['legged_gym/envs/b1z1/b1z1_pact/training_curriculum.py','legged_gym/envs/b1z1/b1z1_pact/capability.py',
         'legged_gym/dynamics/b1z1_joint_mechanics.py','legged_gym/envs/b1z1/b1z1_pact/mechanics_validation.py',
         'legged_gym/envs/b1z1/b1z1_pact/training.py','legged_gym/scripts/train.py',
         'rsl_rl/b1z1_training_supervision.py']
    paths=set(new+subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines())
    report['source_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sorted(paths) if (ROOT/name).is_file()}
    for name in new:
        if subprocess.run(['git','ls-files','--error-unmatch',name],cwd=ROOT,capture_output=True).returncode:
            patch+=subprocess.run(['git','diff','--no-index','/dev/null',name],cwd=ROOT,capture_output=True).stdout
    (args.output_dir/'source.diff').write_bytes(patch)
    dump('report.json',report)
    if args.preflight_only:return
    set_seed(args.seed);env=None;failed=False
    try:
        env=environment_class(parent)(cfg,class_to_dict(cfg.sim),args.gpu,native_args.headless)
        class Runner(B1Z1PACTRunner):
            def checkpoint_payload(self,iteration=None):
                saved=super().checkpoint_payload(iteration)
                saved['pact_training']=dict(version=1,tracking_quality=getattr(env,'pact_tracking_quality',0.),
                    counters=env.interactions.counters.cpu(),exposure=env.interactions.exposure.cpu(),
                    accepted=env.interactions.pose_acceptance.cpu())
                saved['pact_training']['statistics']={name:getattr(env.interactions,name).cpu() for name in
                    ('accepted','attempted','rejections','loaded','recovery','timeouts','invalid',
                     'active_offset_sum','loaded_episodes','qualification_failed','conditional','estimator_sums','reference_health',
                     'qualification_causes','retry_statistics','transient_errors','proposal_counts')}
                weight=getattr(self.alg,'cartesian_aux_weight',None)
                if weight is not None:saved['pact_training']['cartesian_aux_weight']=weight.cpu()
                return saved

            def _log(self,iteration,final_iteration,metrics,*rest):
                total,count=env.interactions.nominal_quality.cpu().tolist()
                env.interactions.nominal_quality.zero_()
                if count:
                    old=getattr(env,'pact_tracking_quality',None)
                    env.pact_tracking_quality=total/count if old is None else .95*old+.05*total/count
                metrics.update({'PACT/'+k:v for k,v in env.finetune_schedule.items()})
                metrics['PACT/nominal_unloaded_quality']=total/count if count else float('nan')
                metrics['PACT/loaded_robot_seconds']=float(env.interactions.loaded.sum()*env.dt)
                metrics['PACT/profile_weight_norm']=float(self.actor_critic.film.network[0].weight[:,40:].norm()) if self.actor_critic.film is not None else 0.
                from legged_gym.envs.b1z1.pilot_profile_finetune import FAMILIES
                summaries=env.interactions.conditional.cpu()
                for family,name in enumerate(FAMILIES):
                    for phase,label in enumerate(('preload','loading','recovery')):
                        values=summaries[family,phase];count=float(values[0])
                        prefix=f'PACT/cumulative/{name}/{label}/'
                        metrics[prefix+'samples']=count
                        if count:
                            metrics[prefix+'EE_RMSE_m']=(float(values[2])/count)**.5
                            for index,key in ((3,'offset_m'),(4,'gate'),(5,'base_reference_mps'),
                                (6,'base_measured_mps'),(7,'joint_gate'),(8,'workspace_gate'),(9,'collision_gate')):
                                metrics[prefix+key]=float(values[index])/count
                options=env.cfg.profile_finetune
                if options.get('diagnostics_enabled',False) and iteration%options.get('diagnostics_interval',25)==0:
                    sampler=env.interactions
                    # Pack detailed exposure/weight/phase statistics once per reporting boundary.
                    packet=torch.cat(((sampler.exposure*env.dt).flatten(),sampler.direction_weights().flatten(),
                        sampler.transient_errors.flatten(),sampler.retry_statistics,sampler.qualification_causes.flatten(),sampler.proposal_counts.flatten())).cpu()
                    sizes=[sampler.exposure.numel(),sampler.exposure.numel()//2,sampler.transient_errors.numel(),6,sampler.qualification_causes.numel(),sampler.proposal_counts.numel()]
                    exposure,weights,transient,retries,causes,proposals=packet.split(sizes)
                    exposure=exposure.reshape(5,6,18,2).tolist();weights=weights.reshape(5,6,18).tolist()
                    directions=['+X','+Y','+Z','-X','-Y','-Z','-X-Y','-X+Y','+X-Y','+X+Y',
                                '-X-Z','-X+Z','+X-Z','+X+Z','-Y-Z','-Y+Z','+Y-Z','+Y+Z']
                    for f,family in enumerate(FAMILIES):
                        for b in range(6):
                            for d,direction in enumerate(directions):
                                prefix=f'PACT/exposure/{family}/bin{b}/{direction}/'
                                metrics[prefix+'weight']=weights[f][b][d]
                                for base in range(2):metrics[prefix+f'base{base}_seconds']=exposure[f][b][d][base]
                    for phase,rows in enumerate(transient.reshape(2,6,3).tolist()):
                        for axis,(n,p,v) in zip(('-X','+X','-Y','+Y','-Z','+Z'),rows):
                            prefix=f'PACT/tracking/{("sustained","transient")[phase]}/{axis}/'
                            metrics[prefix+'samples']=n
                            if n:
                                metrics[prefix+'position_RMSE_m']=(p/n)**.5
                                metrics[prefix+'velocity_RMSE_mps']=(v/n)**.5
                    for name,value in zip(('candidate_rows','recovered_rows','qualification_rows','first_failures','budget_skipped_rows','insufficient_recovery_time'),retries.tolist()):
                        metrics['PACT/recruitment/'+name]=value
                    for f,rows in enumerate(causes.reshape(5,6,4).tolist()):
                        for b,row in enumerate(rows):
                            for name,value in zip(('joint','workspace','collision','travel_or_missing_restriction'),row):
                                metrics[f'PACT/qualification/{FAMILIES[f]}/bin{b}/{name}']=value
                    for f,rows in enumerate(proposals.reshape(5,6,3).tolist()):
                        for b,row in enumerate(rows):
                            for name,value in zip(('candidate_rows','native_path_pass','paired_displacement_pass'),row):
                                metrics[f'PACT/proposals/{FAMILIES[f]}/bin{b}/{name}']=value
                super()._log(iteration,final_iteration,metrics,*rest)
                scalar={k:float(v) for k,v in metrics.items() if isinstance(v,(float,int)) or torch.is_tensor(v) and v.numel()==1}
                scalar={k:v if __import__('math').isfinite(v) else None for k,v in scalar.items()}
                with (args.output_dir/'scalars.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=iteration,**scalar),allow_nan=False)+'\n')

        runner=Runner(env,config,str(args.output_dir),args.gpu)
        if args.oracle_only:
            from .mechanics_validation import compare
            report.update(status='oracle_complete',oracle=compare(env,runner.dynamics),ppo_updates=0)
            dump('report.json',report)
            return
        def update(iteration):
            runner.alg.cfg['actor_phys_pos_fk_deadband']=env.finetune_schedule.get('fk_deadband',cfg.tracking_curriculum.fk_initial)
        env.pact_curriculum_callback=update
        if args.resume:
            saved,renamed=normalize_checkpoint_names(torch.load(args.resume,map_location='cpu',weights_only=False))
            meta=saved['pact_training']
            # Native runner validates full architecture/config/optimizer contract.
            if renamed:
                with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
                    renamed_path=Path(tmp)/'checkpoint.pt'
                    torch.save(saved,renamed_path)
                    runner.load(str(renamed_path),load_optimizer=True)
            else:
                runner.load(str(args.resume),load_optimizer=True)
            report['checkpoint_keys_renamed']=renamed
            env.pact_tracking_quality=meta['tracking_quality']
            if 'cartesian_aux_weight' in meta:
                weight=meta['cartesian_aux_weight']
                if weight.numel()!=1 or not torch.isfinite(weight).all() or weight<0:
                    raise ValueError('Invalid saved Cartesian reconstruction calibration')
                runner.alg.cartesian_aux_weight=weight.to(env.device)
            for name,key in (('counters','counters'),('exposure','exposure'),('pose_acceptance','accepted')):
                getattr(env.interactions,name).copy_(meta[key].to(env.device))
            for name,value in meta.get('statistics',{}).items():
                target=getattr(env.interactions,name)
                if target.shape!=value.shape:raise ValueError('Incompatible fresh diagnostic schema: '+name)
                target.copy_(value.to(env.device))
            report['diagnostic_statistics_restored']=bool(meta.get('statistics'))
            env.set_training_iteration(runner.current_learning_iteration)
            runner._resume_fresh_episodes()
        def verified_mechanics():
            result=randomized_readback(env)
            view=env.simulator._robot.root_physx_view
            packet=env.simulator.pact_joint_mechanics().reshape(env.num_envs,8,19)
            for slot,readback in ((0,view.get_dof_armatures()),(1,view.get_dof_dampings()),
                    (2,view.get_dof_stiffnesses()),(5,view.get_dof_friction_properties()[...,0]),
                    (6,view.get_dof_friction_properties()[...,1]),(7,view.get_dof_friction_properties()[...,2])):
                torch.testing.assert_close(packet[:,slot].cpu(),readback[:,env.simulator._dof_indices].cpu())
            result['dynamics_packet_matches_physx_readback']=True
            result['friction_semantics']='Isaac Sim 5.x [static effort Nm, dynamic effort Nm, viscous Nms/rad]; static sticking not modeled as Coulomb slip'
            return result
        dump('mechanics_initial.json',verified_mechanics())
        from rsl_rl.algorithms.b1z1_gradient_checks import FiniteGradientCounter
        counter=FiniteGradientCounter(args.gpu)
        runner.alg.finite_gradient_counter=counter
        for optimizer in (runner.alg.actor_optimizer,runner.alg.encoder_pcgrad,runner.alg.decoder_pcgrad):
            optimizer.gradient_observer=counter
        nonfinite=counter.count
        start=time.perf_counter()
        # Keep train.py's established --max_iterations semantics, including
        # resume: this many updates in this invocation, with global counters kept.
        if train.runner.max_iterations<=0:raise ValueError('Training update budget must be positive')
        runner.learn(train.runner.max_iterations,init_at_random_ep_len=False)
        report.update(status='complete',updates=runner.current_learning_iteration,
            seconds=time.perf_counter()-start,nonfinite_gradient_elements=int(nonfinite),
            sampler=env.interactions.summary(),control_dt=env.dt,
            limitations=['Fresh untrained smoke is not a performance evaluation.',
                'Finite-displacement DLS/FK witness is conservative, not an IK solution.',
                'Static friction and implicit contact/drive solver impulses are not exactly modeled.'])
        dump('mechanics_final.json',verified_mechanics())
        if nonfinite.item():raise AssertionError('Nonfinite actor gradients')
        if args.smoke and env.interactions.reference_health[5].item():
            raise AssertionError('A valid reference exceeded the 30 cm cap')
        dump('report.json',report)
    except BaseException:
        failed=True
        report.update(status='blocked',error=traceback.format_exc());dump('report.json',report)
        print(report['error'],file=sys.stderr,flush=True)
        raise
    finally:
        if env is not None:
            try:env.simulator._app_launcher.app.close()
            except SystemExit:
                if failed:raise SystemExit(1)
                raise
