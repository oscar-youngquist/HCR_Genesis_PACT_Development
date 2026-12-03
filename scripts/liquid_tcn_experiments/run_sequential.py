"""Resumable Exp1 then Exp2; one GPU worker at a time, physical GPU 1 only."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.liquid_tcn_experiments.replay_common import atomic_json,sha,VERSION
from scripts.liquid_tcn_experiments.prepare_replay import prepare
from scripts.liquid_tcn_experiments.experiment1 import completed_attempts


def run(command, log):
    command=list(map(str,command));log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    print(time.strftime('%Y-%m-%dT%H:%M:%S'), 'START',shlex.join(command),flush=True)
    atomic_json(log.with_suffix('.command.json'),dict(command=command,physical_gpu=1))
    with log.open('a') as stream:
        subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',
            PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT),NUMBA_CACHE_DIR='/tmp/liquid-numba',
            MPLCONFIGDIR='/tmp/liquid-mpl'),stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(time.strftime('%Y-%m-%dT%H:%M:%S'),'COMPLETE',str(log),flush=True)


def worker(parent, command, artifact, accepted=('passed',)):
    """Reuse only verified complete attempts; never overwrite interrupted data."""
    parent=Path(parent);parent.mkdir(parents=True,exist_ok=True)
    identity=list(map(str,command))
    for attempt in sorted(parent.glob('attempt-*'),reverse=True):
        done=attempt/'complete.json'
        if done.exists():
            saved=json.loads(done.read_text())
            if saved['command']!=identity:raise ValueError(f'Worker inputs changed: {parent}')
            for name,digest in saved['artifacts'].items():
                if sha(attempt/name)!=digest:raise ValueError(f'Corrupt result: {attempt/name}')
            return attempt
    attempt=parent/f'attempt-{len(list(parent.glob("attempt-*"))):04d}'
    # Worker creates its own output; log beside it so exist_ok=False is useful.
    run([*command,'--output',attempt],parent/f'{attempt.name}.log')
    result=json.loads((attempt/'result.json').read_text())
    if result['status'] not in accepted:raise RuntimeError(f'Worker failed: {attempt}: {result}')
    atomic_json(attempt/'complete.json',dict(command=identity,
        artifacts={name:sha(attempt/name) for name in ('result.json',artifact)}))
    return attempt


def validate_gate(path):
    gate=json.loads(Path(path).read_text())
    if gate.get('status')!='passed' or gate.get('version')!=VERSION:
        raise ValueError('Experiment 2 requires successful physical replay validation')
    for name,digest in gate['source_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Replay source changed since validation: {name}')
    for name,digest in gate['artifact_hashes'].items():
        if sha(name)!=digest:raise ValueError(f'Validation artifact changed: {name}')
    return gate


def selected_scenarios(attempts, count):
    """Use the first predeclared scenario IDs, never select by episode outcome."""
    if not 1 <= count <= len(attempts):
        raise ValueError('episodes-per-model must be within the available scenario count')
    return attempts[:count]


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('experiment','exp1','output','backend-repo','tcn-repo','genesis-python','isaac-python','tcn-python','validation'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--episodes-per-model',type=int,default=10,choices=range(1,11))
    p.add_argument('--wait-for-existing-collection',action='store_true',
                   help='Wait for an already running Exp1 collector without interrupting its worker')
    a=p.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES')!='1':p.error('Launch with CUDA_VISIBLE_DEVICES=1 (physical GPU 1)')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    models=json.loads((a.experiment/'experiment.json').read_text())['model_selection']['checkpoints']
    if len(models)!=12:raise ValueError('Require four variants x three training seeds')
    dependencies=set((ROOT/'scripts/liquid_tcn_experiments').glob('*.py'))
    for base in (a.tcn_repo/'src/liquid_tcn',ROOT/'liquid_collection',
                 a.backend_repo/'legged_gym/simulator',a.backend_repo/'legged_gym/envs/go2/go2_pact',
                 a.backend_repo/'rsl_rl/modules'):
        dependencies.update(base.rglob('*.py'))
    dependencies.update([ROOT/'legged_gym/scripts/play_pact_water.py',
                         ROOT/'legged_gym/scripts/pact_liquid_checkpoint.py'])
    source_hashes={str(f.resolve()):sha(f) for f in sorted(dependencies)}
    policy=json.loads((ROOT/'liquid_collection/example_manifest.json').read_text())['policies'][0]
    identity=dict(version=VERSION,physical_gpu=1,episodes_per_model=a.episodes_per_model,time_limit_seconds=20,
        scenario_indices=list(range(a.episodes_per_model)),
        checkpoint_hashes={f"{m['variant']}-s{m['seed']}":m['sha256'] for m in models},
        exports={f"{m['variant']}-s{m['seed']}":sha(a.experiment/'models'/f"{m['variant']}-s{m['seed']}"/'inference.pt') for m in models},
        source_hashes=source_hashes,
        policy={key:sha((ROOT/'liquid_collection'/policy[key]).resolve()) for key in ('checkpoint','config')},
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip())
    manifest=a.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Campaign identity changed; choose a new output')
    atomic_json(manifest,identity)
    # Deliberately before the Exp2 validation gate: Exp1 must run independently.
    atomic_json(a.output/'status.json',dict(status='experiment1_collecting',experiment2='queued'))
    if a.wait_for_existing_collection:
        print('WAIT existing Experiment 1 collector; its current episode is preserved',flush=True)
        with (a.exp1/'collection/campaign.lock').open('a') as collector_lock:
            fcntl.flock(collector_lock,fcntl.LOCK_EX)
    run([a.genesis_python,'scripts/liquid_tcn_experiments/collect_long.py','--output',a.exp1,'--resume'],a.output/'exp1_collection.log')
    run([a.genesis_python,'scripts/liquid_tcn_experiments/experiment1.py','--experiment',a.experiment,
        '--output',a.exp1,'--tcn-repo',a.tcn_repo,'--tcn-python',a.tcn_python,'--assessment-only'],a.output/'exp1_assessment.log')
    atomic_json(a.output/'status.json',dict(status='experiment1_complete',experiment2='validation_pending'))
    try:
        validate_gate(a.validation)
    except (ValueError,OSError) as exc:
        atomic_json(a.output/'status.json',dict(status='experiment1_complete',experiment2='blocked_validation',reason=str(exc)))
        raise
    attempts=completed_attempts(a.exp1/'collection')
    if len(attempts)!=10:raise ValueError('Expected exactly ten verified scenarios')
    attempts=selected_scenarios(attempts,a.episodes_per_model)
    total=len(attempts)*len(models)
    summaries=[]
    for index,source in enumerate(attempts):
        scenario=a.output/'scenarios'/f'{index:02d}';info=prepare(source,scenario)
        matched=None
        for m in models:
            for file,digest in source_hashes.items():
                if sha(file)!=digest:raise ValueError(f'Source changed during campaign: {file}')
            name=f"{m['variant']}-s{m['seed']}";base=a.output/'episodes'/f'{index:02d}'/name
            if sha(a.experiment/'models'/name/'best.pt')!=m['sha256']:raise ValueError('Checkpoint changed')
            isaac=worker(base/'isaac',[a.isaac_python,'scripts/liquid_tcn_experiments/smoke_isaac.py',
                '--backend-repo',a.backend_repo,'--tcn-source',a.tcn_repo/'src',
                '--model',a.experiment/'models'/name/'inference.pt','--properties',scenario/'properties.npz',
                '--scenario',source,'--campaign','--seconds','20','--seed',str(info['seed'])],
                'motion.npz',accepted=('passed','inconclusive_no_active_tcn'))
            metadata=json.loads((isaac/'result.json').read_text())
            comparison={k:metadata[k] for k in ('initial_state_sha256','command_tape_sha256','scenario_terrain_sha256')}
            if matched is None:matched=comparison
            elif matched!=comparison:raise ValueError(f'Initial scenario not matched for {name}')
            sph=worker(base/'sph',[a.genesis_python,'scripts/liquid_tcn_experiments/smoke_sph_replay.py',
                '--motion',isaac/'motion.npz','--properties',scenario/'properties.npz','--campaign',
                '--seconds','20','--substeps','16'],'reactions.npz')
            run([a.genesis_python,'scripts/liquid_tcn_experiments/assess_replay.py','--motion',isaac/'motion.npz',
                '--replay',sph/'reactions.npz','--tcn-source',a.tcn_repo/'src','--output',base/'assessment'],base/'assessment.log')
            report=json.loads((base/'assessment/summary.json').read_text())
            summaries.append(dict(scenario=index,scenario_seed=info['seed'],model=name,
                variant=m['variant'],training_seed=m['seed'],early_terminal=metadata['early_terminal'],
                **report))
            atomic_json(a.output/'summaries.json',summaries)
            # Episode rows are the statistical unit; never pool timesteps as independent trials.
            rows=[]
            for s in summaries:
                row={k:s[k] for k in ('scenario','scenario_seed','model','variant','training_seed','duration_s','early_terminal','eligible_endpoints')}
                for head,values in s['head_errors'].items():
                    for d,axis in enumerate('xyz'):row[f'{head}_rmse_{axis}']=values['rmse'][d] if values['rmse'] is not None else None
                rows.append(row)
            with (a.output/'episodes.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            atomic_json(a.output/'status.json',dict(status='experiment2_running',completed=len(summaries),total=total))
    run([a.genesis_python,'scripts/liquid_tcn_experiments/report_replay_campaign.py','--output',a.output],a.output/'report.log')
    atomic_json(a.output/'status.json',dict(status='complete',experiment1_episodes=10,experiment2_episodes=total))


if __name__=='__main__':main()
