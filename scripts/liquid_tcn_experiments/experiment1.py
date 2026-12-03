"""Independent held-out SPH campaign and frozen, original-normalization assessment.

Never checks Experiment 2 readiness. Reuses the established collector and TCN
assessment implementation; no optimizer or fine-tuning bundle is constructed.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liquid_collection.launch import campaign_plan, run_campaign
from liquid_collection.storage import atomic_json, digest, verified_complete


def completed_attempts(collection):
    campaign = json.loads((collection/'campaign.json').read_text())
    attempts = []
    for index in range(campaign['rounds']):
        candidates = sorted((collection/'go2-dact'/f'round-{index:05d}'/'collection').glob('attempt-*'))
        valid = [p for p in candidates if verified_complete(p)]
        if not valid:
            raise ValueError(f'Round {index} has no verified complete collection (early physical failures are valid episodes)')
        attempts.append(valid[-1])
    return attempts


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Input/protocol identity changed: {path}; use a fresh destination')
    else:
        atomic_json(path, value)


def summarize(output, entries):
    rows = []
    consistency = []
    reports = {}
    for entry in entries:
        name = f"{entry['variant']}-s{entry['seed']}"
        report = json.loads((output/'assessment'/name/'summary.json').read_text())
        reports[name] = report
        for mode, result in report['unique_intervals'].items():
            for head, metrics in result['heads'].items():
                rows.append(dict(model=name, variant=entry['variant'], training_seed=entry['seed'],
                    mode=mode, head=head, intervals=result['intervals'],
                    vector_rmse=metrics['vector_rmse'], **{
                        f'{metric}_{axis}': metrics[metric+'_axis'][i]
                        for metric in ('rmse', 'mae', 'bias') for i, axis in enumerate('xyz')}))
        window = json.loads((output/'assessment'/name/'full/window_test.json').read_text())
        consistency.append(dict(model=name, conservation=window.get('conservation'),
            ground_truth_conservation=window.get('ground_truth_conservation'),
            per_robot_payload=window.get('per_robot_payload'), coverage=window.get('coverage')))
    with (output/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (output/'per_episode.csv').open('w', newline='') as stream:
        writer = None
        for entry in entries:
            name = f"{entry['variant']}-s{entry['seed']}"
            with (output/'assessment'/name/'chronological_per_episode.csv').open() as source:
                for row in csv.DictReader(source):
                    row = dict(model=name, training_seed=entry['seed'], variant=entry['variant'], **row)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row)
    atomic_json(output/'comparison.json', dict(models=reports, consistency=consistency,
        protocol='10 independent SPH/DACT recordings shared by all 12 selected models; '
        'original normalization, real-history warmup, early failures retained; no Experiment 2 dependency',
        limitations='Time samples are correlated. Training seeds are not scenario seeds. '
        'Physics consistency is not independent prediction accuracy; inspect SPH closure floors.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    heads = list(next(iter(reports.values()))['unique_intervals']['full']['heads'])
    variants = ('supervised', 'short', 'long', 'full')
    units = dict(force='N', moment='Nm', r_B='m', v_B='m/s', S_B='kg m²/s')
    for axis, head in zip(axes, heads):
        unit = units[head]
        for x, variant in enumerate(variants):
            values = [row['vector_rmse'] for row in rows
                if row['mode'] == 'full' and row['head'] == head and row['variant'] == variant]
            axis.bar(x, np.mean(values), color=f'C{x}', alpha=.5)
            axis.scatter([x]*len(values), values, color='black', s=18, zorder=3)
        axis.set(xticks=range(4), xticklabels=variants, title=head, ylabel=f'Vector RMSE [{unit}]')
        axis.tick_params(axis='x', rotation=40)
    fig.suptitle('Ten shared held-out SPH episodes; dots = model-training seeds (not independent trajectories)')
    fig.tight_layout(); fig.savefig(output/'prediction_comparison.png', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Separate collection/assessment root for a new protocol')
    parser.add_argument('--tcn-repo', type=Path, required=True)
    parser.add_argument('--tcn-python', type=Path, required=True)
    parser.add_argument('--assessment-only', action='store_true')
    parser.add_argument('--wait-for-collection', action='store_true',
        help='Wait on the existing collector lock, then verify all episodes before assessment')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    specification = json.loads((experiment/'experiment.json').read_text())
    output = args.output.resolve() if args.output else experiment/'experiment1'
    collection = output/'collection'
    output.mkdir(parents=True, exist_ok=True)
    # Prevent simultaneous assessors from writing the same prediction caches.
    lock = (output/'assessment.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    entries = specification['model_selection']['checkpoints']
    if len(entries) != 12:
        raise ValueError('This protocol requires all four variants and three training seeds')
    if not args.assessment_only:
        campaign = campaign_plan(['go2-dact'], 1, 1, 10, 20., seed=2026120101, max_seconds=3600., gpu=0)
        if run_campaign(campaign, collection, args.resume):
            raise RuntimeError('Collection incomplete; resume the same campaign before assessment')
    if args.wait_for_collection:
        if not args.assessment_only or not (collection/'campaign.json').exists():
            parser.error('--wait-for-collection requires an already launched --assessment-only collection')
        print('WAIT Experiment 1 collection (independent of Experiment 2)', flush=True)
        with (collection/'campaign.lock').open('a') as collector_lock:
            fcntl.flock(collector_lock, fcntl.LOCK_EX)
            attempts = completed_attempts(collection)
    else:
        attempts = completed_attempts(collection)
    campaign = json.loads((collection/'campaign.json').read_text())
    tool = args.tcn_repo.resolve()/'tools/assess_fresh_collection.py'
    source_hashes = {str(p.relative_to(args.tcn_repo.resolve())): digest(p)
        for p in sorted((args.tcn_repo.resolve()/'src/liquid_tcn').rglob('*.py'))}
    source_hashes['tools/assess_fresh_collection.py'] = digest(tool)
    identity = dict(campaign_sha256=digest(collection/'campaign.json'),
        collector_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        assessment_script_sha256=digest(Path(__file__)),
        source_hashes=source_hashes, models=entries,
        collection_results={str(p.relative_to(collection)): digest(p/'result.json') for p in attempts},
        scenario_seeds=[r['seed'] for r in campaign['plans']['go2-dact']['rounds']],
        seed_convention='Existing collector derives round seeds from root seed 2026120101; '
        'these actual round seeds supersede the preparatory scenario-seed placeholders for Experiment 1.',
        experiment2_required=False)
    immutable_json(output/'assessment_identity.json', identity)
    env = dict(os.environ, PYTHONPATH=str(args.tcn_repo.resolve()/'src'), PYTHONUNBUFFERED='1')
    for entry in entries:
        name = f"{entry['variant']}-s{entry['seed']}"
        source = experiment/'models'/name
        if digest(source/'best.pt') != entry['sha256']:
            raise ValueError(f'Selected checkpoint changed: {name}')
        bundle = output/'bundles'/name; bundle.mkdir(parents=True, exist_ok=True)
        # Read-only links into this experiment's selected exports, never the
        # original Isaac Lab fine-tuning bundle. Raw checkpoint retains all
        # original model/config/normalization fields for the established tool.
        for destination, target in [('model.pt', source/'best.pt'), ('selection.json', source/'selection.json')]:
            link = bundle/destination
            if link.is_symlink() and link.resolve() != target.resolve():
                raise ValueError(f'Unexpected bundle link: {link}')
            if not link.exists():
                link.symlink_to(target)
        destination = output/'assessment'/name; destination.mkdir(parents=True, exist_ok=True)
        command = [str(args.tcn_python), str(tool), '--collection', str(collection),
            '--bundle', str(bundle), '--output', str(destination), '--device', 'cuda:0', '--batch-size', '32']
        immutable_json(destination/'command.json', command)
        if (destination/'summary.json').exists():
            print(f'COMPLETE {name} (verified input identity; reused)', flush=True); continue
        print(f'ASSESS {name}', flush=True)
        with (destination/'assessment.log').open('a') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'COMPLETE {name}', flush=True)
    summarize(output, entries)
    atomic_json(output/'complete.json', dict(models=len(entries), episodes=len(attempts),
        identity_sha256=digest(output/'assessment_identity.json')))
    print(f'EXPERIMENT1 COMPLETE {output}', flush=True)


if __name__ == '__main__':
    main()
