"""Frozen RSS SPH evaluation: scenarios, saved policy, interaction, binary data.

No training runner or optimizer is constructed. Cohorts run in isolated,
sequential processes so native scene lifetime and payload geometry are explicit.
"""
import time
PROCESS_ENTRY=time.perf_counter()
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--approach', default='rss_full', help='rss_<registered variant>, br, or mule')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--run-dir', '--load_run', dest='run_dir', type=Path)
    p.add_argument('--ckpt', type=int)
    p.add_argument('--config', type=Path)
    p.add_argument('--experiment-config',type=Path,default=ROOT/'liquid_collection/rss_experiment.yaml')
    p.add_argument('--randomize',nargs='*',default=None,choices=('base_mass','com_displacement','friction',
        'pd_gain','motor_strength','ctrl_delay','joint_friction','joint_damping','joint_stiffness','joint_armature','pushes','persistent_wrench'))
    p.add_argument('--device', '--gpu', default='cuda:1')
    p.add_argument('--num-envs', '--num_envs', type=int)
    p.add_argument('--num-eps', '--num_eps', type=int, help='Validation only: must equal manifest total (fixed default 200)')
    p.add_argument('--volumes-l',type=float,nargs='+')
    p.add_argument('--episode-length-s', '--episode_length_s', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--episode-repetitions', type=int)
    p.add_argument('--terrain-families', nargs='+')
    p.add_argument('--command-interval-s', type=float)
    p.add_argument('--initial-xy-range', type=float, nargs=2)
    p.add_argument('--initial-yaw-range', type=float, nargs=2)
    p.add_argument('--manifest', type=Path, help='Legacy optional scenario-cache location; normally generated under output')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--noise', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--terrain', choices=('configured','flat'),help='Use explicit YAML geometry (default), or diagnostic flat ground')
    p.add_argument('--vx-range', type=float, nargs=2)
    p.add_argument('--vy-range', type=float, nargs=2)
    p.add_argument('--heading-range', type=float, nargs=2)
    p.add_argument('--kp', type=float)
    p.add_argument('--kd', type=float)
    p.add_argument('--motor-strength', type=float)
    p.add_argument('--delay-steps', type=int)
    for name in ('friction','damping','stiffness','armature'):
        p.add_argument('--joint-'+name, type=float, help='Enable this randomization with equal range endpoints')
    p.add_argument('--contact-friction', type=float)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--manifest-only', action='store_true', help='Create/validate the shared scenario file without constructing a simulator')
    p.add_argument('--worker-cohort', type=int, help=argparse.SUPPRESS)
    p.add_argument('--skip-episode-ids', type=int, nargs='*', default=[], help=argparse.SUPPRESS)
    p.add_argument('--block-steps', type=int)
    p.add_argument('--buffer-mb', type=int)
    p.add_argument('--smoke-checks', action='store_true', help='Before recording, verify selected reset isolation; evaluation only')
    p.add_argument('--progress-interval-s',type=float,default=10.,help='Terminal progress interval in wall seconds (default 10)')
    return p


def main():
    from liquid_collection.rss_scenarios import create_manifest, validate_manifest, selected_cohorts, atomic_json, sha, evaluation_settings, source_contract,write_noise_tape,verify_noise_tape,require_source_contract
    args = parser().parse_args()
    from liquid_collection.rss_experiment import load_experiment,apply_experiment_args,result_name
    args.experiment_config=args.experiment_config.resolve(strict=True)
    experiment=load_experiment(args.experiment_config)
    apply_experiment_args(args,experiment)
    experiment=args.experiment
    args.process_entry=PROCESS_ENTRY
    if args.approach=='all':
        if args.checkpoint or args.run_dir:raise ValueError('Use YAML checkpoints for --approach all')
        approaches=[name for name,path in experiment['checkpoints'].items() if path]
        if not approaches:raise ValueError('No checkpoints configured in YAML')
        original=sys.argv[1:];forward=[];i=0
        while i<len(original):
            if original[i] in ('--approach','--output'):
                i+=2;continue
            if original[i].startswith(('--approach=','--output=')):
                i+=1;continue
            forward.append(original[i]);i+=1
        for approach in approaches:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),*forward,'--approach',approach,
                '--output',str(args.output/approach)],cwd=ROOT,check=True)
        return
    if args.run_dir and args.checkpoint: raise ValueError('Use checkpoint OR run-dir/ckpt')
    if args.run_dir:
        if args.ckpt is None: raise ValueError('Select --ckpt explicitly; do not silently choose a newer policy')
        args.checkpoint = args.run_dir / f'model_{args.ckpt}.pt'
    if args.checkpoint is None:
        selected=experiment['checkpoints'].get(args.approach)
        if not selected:raise ValueError(f'No verified checkpoint for {args.approach}; supply --checkpoint or --run-dir/--ckpt')
        args.checkpoint=ROOT/selected
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output = args.output.resolve()
    args.manifest = (args.manifest or args.output/'scenarios.json').resolve()
    if args.approach.startswith('go2_hard_pact_'):args.approach=args.approach.removeprefix('go2_hard_pact_').removesuffix('_isaaclab')
    if args.approach not in ('br','mule') and not args.approach.startswith('rss_'):raise ValueError('Use an RSS variant, br or mule')
    if args.approach.startswith('rss_'):
        from rsl_rl.hard_pact_ablations import resolve_hard_pact_features
        resolve_hard_pact_features(args.approach)
    if args.config:args.config=args.config.resolve(strict=True)
    existing=json.loads(args.manifest.read_text()) if args.manifest.exists() else None
    if existing is not None:validate_manifest(existing)
    if existing is not None and existing.get('experiment_sha256')!=args.experiment_sha256:
        raise ValueError('Experiment YAML conflicts with immutable manifest; use a new manifest')
    # Check cached scenario identity against resolved YAML plus CLI overrides.
    design={} if existing is None else existing['design']
    command={} if existing is None else existing['commands']
    options={'volumes_l':design.get('volumes_l'),
        'seed':None if existing is None else existing['seed'],
        'episode_length_s':None if existing is None else existing['episode_length_s'],
        'episode_repetitions':design.get('repetitions'),'terrain_families':design.get('families'),
        'command_interval_s':command.get('cadence_s'),
        'initial_xy_range':design.get('initial_xy_range'),'initial_yaw_range':design.get('initial_yaw_range'),
        'vx_range':command.get('vx'),'vy_range':command.get('vy'),'heading_range':command.get('heading'),
        'terrain':None if existing is None else existing['terrain_mode']}
    for name,saved_value in options.items():
        if existing is not None and getattr(args,name)!=saved_value:
            raise ValueError(f'Explicit {name} conflicts with immutable manifest')
    import math
    if not math.isfinite(args.progress_interval_s) or args.progress_interval_s<=0:raise ValueError('Positive finite progress interval required')
    if min(args.num_envs,args.episode_repetitions,args.block_steps,args.buffer_mb)<1 or not math.isfinite(args.episode_length_s) or args.episode_length_s<=0:
        raise ValueError('Positive finite counts, duration and recording limits required')
    if any(v is not None and (not math.isfinite(v) or v<=0) for v in (args.kp,args.kd,args.motor_strength)) or (args.delay_steps is not None and args.delay_steps<0):
        raise ValueError('Positive finite gain multipliers and nonnegative delay required')
    for value in (args.joint_friction,args.joint_damping,args.joint_stiffness,args.joint_armature,args.contact_friction):
        if value is not None and (not math.isfinite(value) or value<0):raise ValueError('Invalid physical-property override')
    for bounds in (args.vx_range,args.vy_range,args.heading_range):
        if not all(math.isfinite(v) for v in bounds) or bounds[0]>bounds[1]:raise ValueError('Invalid command range')
    profiles=experiment['campaign']['materials']
    bounds=experiment['campaign']['supported_bounds']
    if existing is not None and profiles is not None and profiles!=design.get('material_profiles'):
        raise ValueError('Material profiles conflict with immutable manifest')
    if existing is not None and bounds is not None and any(existing['design']['payload_bounds'].get(k)!=v for k,v in bounds.items()):
        raise ValueError('Payload bounds conflict with manifest')
    manifest = existing or create_manifest(
        num_eps=args.num_eps,num_envs=args.num_envs,seconds=args.episode_length_s,seed=args.seed,
        commands=(args.vx_range,args.vy_range,args.heading_range),
        repetitions=args.episode_repetitions,families=args.terrain_families,
        difficulty=None,payload_bounds=bounds,command_interval_s=args.command_interval_s,
        initial_xy_range=args.initial_xy_range,initial_yaw_range=args.initial_yaw_range,
        campaign='fixed',volumes_l=args.volumes_l,material_profiles=profiles,
        fixed_payloads=experiment['campaign']['payloads'],particle_size=experiment['physics']['particle_size'],
        mount_height=experiment['physics']['mount_height'],lid_overlap=experiment['physics']['lid_overlap'],
        safety_margin=experiment['physics']['safety_margin'])
    if not args.manifest.exists():
        manifest['design'].pop('difficulty',None)
        for episode in manifest['episodes']:episode.pop('terrain_difficulty',None)
        manifest['control_dt_s']=experiment['physics']['control_dt_s']
        manifest['terrain_mode']=args.terrain
        manifest['outcomes']=experiment['outcomes']
        manifest['experiment_sha256']=args.experiment_sha256
        manifest['physical_reference']=dict(terrain=experiment['terrain']['shared'],noise=experiment['noise'],initial_state=experiment['initial']['robot'],
            joint_ranges={name:experiment['randomization']['ranges']['joint_'+name+'_range']
                          for name in ('friction','damping','stiffness','armature')},config_sha256=args.experiment_sha256)
    validate_manifest(manifest)
    if args.num_eps is not None and manifest['num_eps']!=args.num_eps:raise ValueError('Episode count conflicts with manifest')
    from liquid_collection.rss_outcomes import validate_outcomes
    validate_outcomes(manifest['outcomes'])
    cohorts = selected_cohorts(manifest,args.shard_index,args.shards)
    names=[result_name(c,args.approach,args.seed) for c in manifest['cohorts']]
    if len(set(names))!=len(names):raise ValueError('Result-directory name collision')
    print(json.dumps(dict(checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),approach=args.approach,
        cohorts=[c['cohort_id'] for c in cohorts],assigned_episodes=sum(len(c['episodes']) for c in cohorts),
        num_envs=args.num_envs,episode_length_s=args.episode_length_s,device=args.device),indent=2),flush=True)
    if args.dry_run:return
    if args.worker_cohort is None and not args.manifest_only:
        args.output.mkdir(parents=True,exist_ok=args.resume)
    if not args.manifest.exists():
        write_noise_tape(manifest,args.manifest)
        atomic_json(args.manifest,manifest)
    verify_noise_tape(manifest,args.manifest)
    if args.manifest_only:return
    if args.worker_cohort is not None:
        index=int(args.device.removeprefix('cuda:'));visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES']=visible.split(',')[index] if visible else str(index)
        os.environ['SIMULATOR']='genesis_pact'
        from rsl_rl.hard_pact_ablations import resolve_hard_pact_features
        if args.approach.startswith('rss_') and resolve_hard_pact_features(args.approach).execution_qp:
            from legged_gym.scripts.train_hard_pact import prepare_solver_runtime
            prepare_solver_runtime(['--qp_solver','cupiqp'])
        from liquid_collection.rss_runtime import run_cohort
        run_cohort(args,manifest,manifest['cohorts'][args.worker_cohort]);return
    args.output.mkdir(parents=True,exist_ok=True)
    archived=args.output/'experiment.yaml'
    if archived.exists():
        from liquid_collection.rss_experiment import experiment_hash
        if experiment_hash(load_experiment(archived))!=args.experiment_sha256:
            raise ValueError('Archived effective YAML mismatch')
    else:
        from liquid_collection.rss_experiment import write_effective_yaml
        write_effective_yaml(archived,experiment)
    source_path=args.output/'source_contract.json'
    current_sources=source_contract()
    if source_path.exists():
        if json.loads(source_path.read_text())!=current_sources:raise ValueError('Source contract mismatch')
    else:atomic_json(source_path,current_sources)
    source_record=dict(file=source_path.name,sha256=sha(source_path))
    plan=args.output/'worker_plan.json'
    worker_plan=dict(num_envs=args.num_envs,shard=args.shard_index,shards=args.shards,
                     manifest_sha256=sha(args.manifest))
    if plan.exists() and json.loads(plan.read_text())!=worker_plan:
        raise ValueError('Resume worker capacity/sharding differs; use a distinct output directory')
    if not plan.exists():atomic_json(plan,worker_plan)
    def validate_resume(saved):
        from liquid_collection.rss_scenarios import resolve_source_record
        saved_sources=resolve_source_record(saved.get('source_contract'),args.output)
        require_source_contract(saved_sources)
        if (saved['checkpoint_sha256']!=sha(args.checkpoint) or saved['manifest_sha256']!=sha(args.manifest)
                or saved.get('evaluation_settings')!=evaluation_settings(args)
                or saved_sources!=current_sources):
            raise ValueError('Resume provenance/settings mismatch (legacy incomplete smoke outputs are not resumable)')
    campaign_started=time.monotonic();campaign_done=0
    campaign_total=sum(len(c['episodes']) for c in cohorts)
    for cohort_number,cohort in enumerate(cohorts,1):
        print(f'CAMPAIGN {args.approach} payload={cohort_number}/{len(cohorts)} '
              f'{cohort["requested_fill_volume_l"]:g}L {cohort["material_profile"]} '
              f'episodes_verified={campaign_done}/{campaign_total} phase=checking',flush=True)
        output=args.output/result_name(cohort,args.approach,args.seed)
        recovered=set()
        for previous in sorted(args.output.glob(output.name+'.interrupted-*')):
            marker=previous/'recovered.json'
            if marker.exists():
                saved=json.loads(marker.read_text())
                validate_resume(saved)
                if recovered.intersection(saved['episode_ids']):raise ValueError('Duplicate recovered episodes')
                recovered.update(saved['episode_ids'])
        if (output/'complete.json').exists():
            if not args.resume:raise FileExistsError(output)
            saved=json.loads((output/'complete.json').read_text())
            validate_resume(saved)
            from liquid_collection.rss_storage import recoverable_episodes, verified
            if not all(verified(output/k) for k in ('physics','control')) or set(recoverable_episodes(output,4))!=set(saved['episode_ids']):
                raise ValueError('Incomplete/corrupt terminal physics or control records')
            campaign_done+=len(cohort['episodes'])
            print(f"SKIP complete cohort {cohort['cohort_id']} episodes_verified={campaign_done}/{campaign_total}",flush=True);continue
        if output.exists():
            if not args.resume:raise FileExistsError(output)
            # Retain fully durable terminal episodes; restart only unfinished
            # slots at their original manifest initial states and noise tapes.
            from liquid_collection.rss_storage import recoverable_episodes
            metadata=json.loads((output/'metadata.json').read_text())
            validate_resume(metadata)
            ids=recoverable_episodes(output,metadata['effective_environment']['control']['decimation'])
            if recovered.intersection(ids):raise ValueError('Duplicate durable episode')
            recovered.update(ids)
            atomic_json(output/'recovered.json',dict(episode_ids=ids,checkpoint_sha256=sha(args.checkpoint),
                manifest_sha256=sha(args.manifest),evaluation_settings=evaluation_settings(args),source_contract=source_record,
                reason='Verified terminal control and physics chunks after interruption'))
            suffix=1
            while output.with_name(output.name+f'.interrupted-{suffix}').exists():suffix+=1
            output.rename(output.with_name(output.name+f'.interrupted-{suffix}'))
        if recovered==set(cohort['episodes']):
            campaign_done+=len(cohort['episodes'])
            print(f'SKIP durable episodes in interrupted cohort {cohort["cohort_id"]}',flush=True);continue
        command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker-cohort',str(cohort['cohort_id'])]
        if recovered:command+=['--skip-episode-ids',*[str(i) for i in sorted(recovered)]]
        print(f'CAMPAIGN phase=initializing resumed_episodes={len(recovered)}; scene construction may take several minutes',flush=True)
        print('RUN '+ ' '.join(command),flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
        campaign_done+=len(cohort['episodes'])
        from liquid_collection.rss_progress import duration
        print(f'CAMPAIGN episodes_verified={campaign_done}/{campaign_total} '
              f'elapsed={duration(time.monotonic()-campaign_started)}',flush=True)
    from liquid_collection.rss_report import summarize
    summarize(args.output)
    print(f'CAMPAIGN COMPLETE episodes={campaign_done}/{campaign_total} report={args.output / "episodes.csv"}',flush=True)


if __name__=='__main__':main()
