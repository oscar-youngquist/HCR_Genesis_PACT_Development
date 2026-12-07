"""Fresh DiCo training through registered PILOT runners; never migrates weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--variant',type=int,default=11)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--gpu',default='cuda:1')
    p.add_argument('--num-envs',type=int)
    p.add_argument('--iterations',type=int)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--oracle-only',action='store_true',help='Isolated midpoint/endpoints physics check; no PPO')
    p.add_argument('--fk-final',type=float,default=.010)
    p.add_argument('--resume',type=Path,help='Only a matching fresh-DiCo full-state checkpoint')
    args=p.parse_args()
    if args.output_dir.exists():p.error('Output directory must be new')
    if args.oracle_only and not args.smoke:p.error('Oracle property changes require explicit --smoke')
    os.environ['SIMULATOR']='isaaclab_b1z1_pact'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
    import torch
    import legged_gym.envs
    from legged_gym.utils.task_registry import task_registry
    from legged_gym.utils.b1z1_experiment import materialize
    from legged_gym.utils.helpers import class_to_dict,set_seed
    from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
    from legged_gym.envs.b1z1.dico_fresh import FreshCfg,configure,environment_class
    from legged_gym.envs.b1z1.compliance_task import configure as compliance_config,configure_algorithm
    from legged_gym.envs.b1z1.pilot_interactions import configure as interaction_config
    from legged_gym.scripts.train_pilot_continuation import differences
    from legged_gym.scripts.train_pilot_profile_finetune import randomized_readback
    from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
    from rsl_rl.utils.b1z1_training_checkpoint import plain,atomic_save
    if args.variant not in B1Z1_PACT_ABLATIONS:p.error('Unknown ablation')
    task=B1Z1_PACT_ABLATIONS[args.variant].task_name
    cfg=materialize(task_registry.env_cfgs[task]);train=materialize(task_registry.train_cfgs[task])
    parent=task_registry.task_classes[task]
    if parent.__name__ not in ('B1Z1PACT','B1Z1PPOPos'):p.error('Unsupported physical action interface')
    before=plain(dict(environment=cfg,training=train))
    configure(cfg,train,FreshCfg(smoke=args.smoke,fk_final=args.fk_final))
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved.get('dico_fresh',{}).get('version')!=1:
            raise ValueError('Resume requires fresh DiCo v1; legacy migration is not supported')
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
            p.error('Smoke requires <=50 updates and 16--128 environments')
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
    new=['legged_gym/envs/b1z1/dico_fresh.py','legged_gym/envs/b1z1/dico_capability.py',
         'legged_gym/dynamics/b1z1_joint_mechanics.py','legged_gym/utils/dico_oracle.py',
         'legged_gym/scripts/train_b1z1_dico.py','legged_gym/scripts/b1z1_dico_unity.sh']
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
        env=environment_class(parent)(cfg,class_to_dict(cfg.sim),args.gpu,True)
        class Runner(B1Z1PACTRunner):
            def save(self,path,iteration=None):
                with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
                    native=Path(tmp)/'checkpoint.pt';super().save(native,iteration)
                    saved=torch.load(native,map_location='cpu',weights_only=False)
                saved['dico_fresh']=dict(version=1,tracking_quality=getattr(env,'dico_tracking_quality',0.),
                    counters=env.interactions.counters.cpu(),exposure=env.interactions.exposure.cpu(),
                    accepted=env.interactions.pose_acceptance.cpu())
                saved['dico_fresh']['statistics']={name:getattr(env.interactions,name).cpu() for name in
                    ('accepted','attempted','rejections','loaded','recovery','timeouts','invalid',
                     'active_offset_sum','loaded_episodes','qualification_failed','conditional','estimator_sums','reference_health')}
                atomic_save(saved,path)

            def _log(self,iteration,final_iteration,metrics,*rest):
                total,count=env.interactions.nominal_quality.cpu().tolist()
                env.interactions.nominal_quality.zero_()
                if count:
                    old=getattr(env,'dico_tracking_quality',None)
                    env.dico_tracking_quality=total/count if old is None else .95*old+.05*total/count
                metrics.update({'DiCo/'+k:v for k,v in env.finetune_schedule.items()})
                metrics['DiCo/nominal_unloaded_quality']=total/count if count else float('nan')
                metrics['DiCo/loaded_robot_seconds']=float(env.interactions.loaded.sum()*env.dt)
                metrics['DiCo/profile_weight_norm']=float(self.actor_critic.film.network[0].weight[:,40:].norm()) if self.actor_critic.film is not None else 0.
                from legged_gym.envs.b1z1.pilot_profile_finetune import FAMILIES
                summaries=env.interactions.conditional.cpu()
                for family,name in enumerate(FAMILIES):
                    for phase,label in enumerate(('preload','loading','recovery')):
                        values=summaries[family,phase];count=float(values[0])
                        prefix=f'DiCo/cumulative/{name}/{label}/'
                        metrics[prefix+'samples']=count
                        if count:
                            metrics[prefix+'EE_RMSE_m']=(float(values[2])/count)**.5
                            for index,key in ((3,'offset_m'),(4,'gate'),(5,'base_reference_mps'),
                                (6,'base_measured_mps'),(7,'joint_gate'),(8,'workspace_gate'),(9,'collision_gate')):
                                metrics[prefix+key]=float(values[index])/count
                super()._log(iteration,final_iteration,metrics,*rest)
                scalar={k:float(v) for k,v in metrics.items() if isinstance(v,(float,int)) or torch.is_tensor(v) and v.numel()==1}
                scalar={k:v if __import__('math').isfinite(v) else None for k,v in scalar.items()}
                with (args.output_dir/'scalars.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=iteration,**scalar),allow_nan=False)+'\n')

        runner=Runner(env,config,str(args.output_dir),args.gpu)
        if args.oracle_only:
            from legged_gym.utils.dico_oracle import compare
            report.update(status='oracle_complete',oracle=compare(env,runner.dynamics),ppo_updates=0)
            dump('report.json',report)
            return
        def update(iteration):
            runner.alg.cfg['actor_phys_pos_fk_deadband']=env.finetune_schedule.get('fk_deadband',cfg.dico_fresh.fk_initial)
        env.dico_callback=update
        if args.resume:
            saved=torch.load(args.resume,map_location='cpu',weights_only=False)
            meta=saved.get('dico_fresh')
            if meta is None or meta.get('version')!=1:
                raise ValueError('Resume requires fresh DiCo v1; migration/legacy resume is not supported')
            # Native runner validates full architecture/config/optimizer contract.
            runner.load(str(args.resume),load_optimizer=True)
            env.dico_tracking_quality=meta['tracking_quality']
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
            packet=env.simulator.dico_joint_mechanics().reshape(env.num_envs,8,19)
            for slot,readback in ((0,view.get_dof_armatures()),(1,view.get_dof_dampings()),
                    (2,view.get_dof_stiffnesses()),(5,view.get_dof_friction_properties()[...,0]),
                    (6,view.get_dof_friction_properties()[...,1]),(7,view.get_dof_friction_properties()[...,2])):
                torch.testing.assert_close(packet[:,slot].cpu(),readback[:,env.simulator._dof_indices].cpu())
            result['dynamics_packet_matches_physx_readback']=True
            result['friction_semantics']='Isaac Sim 5.x [static effort Nm, dynamic effort Nm, viscous Nms/rad]; static sticking not modeled as Coulomb slip'
            return result
        dump('mechanics_initial.json',verified_mechanics())
        nonfinite=torch.zeros((),device=args.gpu)
        def check(g):nonfinite.add_((~torch.isfinite(g)).sum());return g
        for parameter in runner.actor_critic.parameters():
            if parameter.requires_grad:parameter.register_hook(check)
        start=time.perf_counter()
        remaining=train.runner.max_iterations-runner.current_learning_iteration
        if remaining<=0:raise ValueError('Total fresh training budget already complete')
        runner.learn(remaining,init_at_random_ep_len=False)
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


if __name__=='__main__':main()
