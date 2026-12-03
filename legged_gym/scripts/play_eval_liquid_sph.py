"""Frozen RSS SPH evaluation: scenarios, saved policy, interaction, binary data.

No training runner or optimizer is constructed. Cohorts run in isolated,
sequential processes so native scene lifetime and payload geometry are explicit.
"""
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
    p.add_argument('--checkpoint-map', type=Path, help='JSON approach -> checkpoint path; --approach all runs sequentially')
    p.add_argument('--run-dir', '--load_run', dest='run_dir', type=Path)
    p.add_argument('--ckpt', type=int)
    p.add_argument('--config', type=Path)
    p.add_argument('--device', '--gpu', default='cuda:1')
    p.add_argument('--num-envs', '--num_envs', type=int, default=5)
    p.add_argument('--num-eps', '--num_eps', type=int, default=20, help='TOTAL assigned episodes, not per environment')
    p.add_argument('--episode-length-s', '--episode_length_s', type=float, default=10.)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--volume-bins', type=int, default=4)
    p.add_argument('--manifest', type=Path, required=True, help='Created once if absent; reused unchanged across methods')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--noise', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--terrain', choices=('midpoint','flat'), default='midpoint')
    p.add_argument('--vx-range', type=float, nargs=2, default=(0.,1.))
    p.add_argument('--vy-range', type=float, nargs=2, default=(-.3,.3))
    p.add_argument('--heading-range', type=float, nargs=2, default=(-1.,1.))
    p.add_argument('--kp', type=float, default=1.)
    p.add_argument('--kd', type=float, default=1.)
    p.add_argument('--motor-strength', type=float, default=1.)
    p.add_argument('--delay-steps', type=int, default=0)
    for name in ('friction','damping','stiffness','armature'):
        p.add_argument('--joint-'+name, type=float, help='Fixed physical value; default saved final-range midpoint')
    p.add_argument('--contact-friction', type=float)
    p.add_argument('--randomization-config', type=Path, help='Validated JSON of supported domain_rand overrides, applied last; defaults keep extra loads off')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--manifest-only', action='store_true', help='Create/validate the shared scenario file without constructing a simulator')
    p.add_argument('--worker-cohort', type=int, help=argparse.SUPPRESS)
    p.add_argument('--skip-episode-ids', type=int, nargs='*', default=[], help=argparse.SUPPRESS)
    p.add_argument('--block-steps', type=int, default=32)
    p.add_argument('--buffer-mb', type=int, default=192)
    p.add_argument('--smoke-checks', action='store_true', help='Before recording, verify selected reset isolation; evaluation only')
    return p


def main():
    from liquid_collection.rss_scenarios import create_manifest, validate_manifest, selected_cohorts, atomic_json, sha, evaluation_settings, randomization_overrides
    args = parser().parse_args()
    if args.checkpoint_map:
        mapping=json.loads(args.checkpoint_map.read_text())
        if args.approach=='all':
            if args.checkpoint or args.run_dir:raise ValueError('Mapping cannot be combined with checkpoint/run-dir')
            original=sys.argv[1:];forward=[];i=0
            while i<len(original):
                if original[i] in ('--checkpoint-map','--approach','--output'):
                    i+=2;continue
                forward.append(original[i]);i+=1
            for approach,checkpoint in mapping.items():
                subprocess.run([sys.executable,str(Path(__file__).resolve()),*forward,'--approach',approach,
                    '--checkpoint',str(Path(checkpoint).expanduser()),'--output',str(args.output/approach)],cwd=ROOT,check=True)
            return
        if args.checkpoint or args.run_dir:raise ValueError('Select exactly one checkpoint source')
        args.checkpoint=Path(mapping[args.approach]).expanduser()
    if args.run_dir and args.checkpoint: raise ValueError('Use checkpoint OR run-dir/ckpt')
    if args.run_dir:
        if args.ckpt is None: raise ValueError('Select --ckpt explicitly; do not silently choose a newer policy')
        args.checkpoint = args.run_dir / f'model_{args.ckpt}.pt'
    if args.checkpoint is None:
        raise ValueError('A frozen checkpoint is required')
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.manifest = args.manifest.resolve(); args.output = args.output.resolve()
    if args.approach.startswith('go2_hard_pact_'):args.approach=args.approach.removeprefix('go2_hard_pact_').removesuffix('_isaaclab')
    if args.approach not in ('br','mule') and not args.approach.startswith('rss_'):raise ValueError('Use an RSS variant, br or mule')
    if args.approach.startswith('rss_'):
        from rsl_rl.hard_pact_ablations import resolve_hard_pact_features
        resolve_hard_pact_features(args.approach)
    if args.config:args.config=args.config.resolve(strict=True)
    if args.randomization_config:args.randomization_config=args.randomization_config.resolve(strict=True)
    randomization_overrides(args.randomization_config)
    import math
    if min(args.num_envs,args.num_eps,args.volume_bins,args.block_steps,args.buffer_mb)<1 or not math.isfinite(args.episode_length_s) or args.episode_length_s<=0:
        raise ValueError('Positive finite counts, duration and recording limits required')
    if any(not math.isfinite(v) or v<=0 for v in (args.kp,args.kd,args.motor_strength)) or args.delay_steps<0:
        raise ValueError('Positive finite gain multipliers and nonnegative delay required')
    for value in (args.joint_friction,args.joint_damping,args.joint_stiffness,args.joint_armature,args.contact_friction):
        if value is not None and (not math.isfinite(value) or value<0):raise ValueError('Invalid physical-property override')
    for bounds in (args.vx_range,args.vy_range,args.heading_range):
        if not all(math.isfinite(v) for v in bounds) or bounds[0]>bounds[1]:raise ValueError('Invalid command range')
    manifest = json.loads(args.manifest.read_text()) if args.manifest.exists() else create_manifest(
        args.num_eps,args.num_envs,args.episode_length_s,args.seed,args.volume_bins,
        (args.vx_range,args.vy_range,args.heading_range))
    if not args.manifest.exists():
        reference=args.config or args.checkpoint.parent/'hard_pact_resolved_config.json'
        if not reference.exists():
            raise ValueError('Create the common manifest using an RSS checkpoint/config first, then reuse it for BR/MULE')
        source=json.loads(reference.read_text())['environment']['resolved']
        manifest['physical_reference']=dict(terrain=source['terrain'],noise=source['noise'],
            joint_ranges={name:source['domain_rand'].get('joint_'+name+'_range_end',source['domain_rand'].get('joint_'+name+'_range'))
                          for name in ('friction','damping','stiffness','armature')},config_sha256=sha(reference))
    validate_manifest(manifest)
    if (manifest['num_envs'],manifest['num_eps'],manifest['episode_length_s']) != (args.num_envs,args.num_eps,args.episode_length_s):
        raise ValueError('CLI episode count/time/env count disagree with immutable manifest')
    cohorts = selected_cohorts(manifest,args.shard_index,args.shards)
    print(json.dumps(dict(checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),approach=args.approach,
        cohorts=[c['cohort_id'] for c in cohorts],assigned_episodes=sum(len(c['episodes']) for c in cohorts),
        num_envs=args.num_envs,episode_length_s=args.episode_length_s,device=args.device),indent=2),flush=True)
    if args.dry_run:return
    if not args.manifest.exists():atomic_json(args.manifest,manifest)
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
    args.output.mkdir(parents=True,exist_ok=args.resume)
    def validate_resume(saved):
        if (saved['checkpoint_sha256']!=sha(args.checkpoint) or saved['manifest_sha256']!=sha(args.manifest)
                or saved.get('evaluation_settings')!=evaluation_settings(args)):
            raise ValueError('Resume provenance/settings mismatch (legacy incomplete smoke outputs are not resumable)')
    for cohort in cohorts:
        output=args.output/f"cohort-{cohort['cohort_id']:04d}"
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
            print(f"SKIP complete cohort {cohort['cohort_id']}",flush=True);continue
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
                manifest_sha256=sha(args.manifest),evaluation_settings=evaluation_settings(args),
                reason='Verified terminal control and physics chunks after interruption'))
            suffix=1
            while output.with_name(output.name+f'.interrupted-{suffix}').exists():suffix+=1
            output.rename(output.with_name(output.name+f'.interrupted-{suffix}'))
        if recovered==set(cohort['episodes']):
            print(f'SKIP durable episodes in interrupted cohort {cohort["cohort_id"]}',flush=True);continue
        command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker-cohort',str(cohort['cohort_id'])]
        if recovered:command+=['--skip-episode-ids',*[str(i) for i in sorted(recovered)]]
        print('RUN '+ ' '.join(command),flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
    from liquid_collection.rss_report import summarize
    summarize(args.output)


if __name__=='__main__':main()
