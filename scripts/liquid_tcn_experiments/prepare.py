"""Standalone frozen-model experiment inventory; never edits fine-tuning bundles."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(archive, output):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('manifest.json'))
        entries = manifest['checkpoints']
        expected = {(v, s) for v in ('supervised', 'short', 'long', 'full') for s in (1, 2, 3)}
        if len(entries) != 12 or {(x['variant'], x['seed']) for x in entries} != expected:
            raise ValueError('Require exactly the four selected variants and three model seeds')
        verified = []
        # Verify everything before creating any output; never trust ZIP paths.
        for entry in entries:
            name = f"{entry['variant']}-s{entry['seed']}/best.pt"
            if entry['checkpoint'] != name:
                raise ValueError('Unexpected checkpoint path')
            data = z.read(name)
            if sha(data) != entry['sha256'] or len(data) != entry['bytes']:
                raise ValueError(f'Checkpoint integrity failure: {name}')
            verified.append((name, data))
            selection = name.replace('best.pt', 'selection.json')
            verified.append((selection, z.read(selection)))
        for name, data in verified:
            target = output / 'models' / name
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f'Refusing to overwrite a different artifact: {target}')
        for name, data in verified:
            target = output / 'models' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    report = dict(version=1, archive=str(archive), archive_sha256=sha(archive.read_bytes()),
        model_selection=manifest, scenario_seeds=list(range(2026120101, 2026120111)),
        episode_seconds=20, retain_early_failures=True,
        experiment1=dict(sph_episodes=10, models=12, shared_recordings=True),
        experiment2=dict(isaaclab_episodes=120, sph_motion_replays=120,
            smoke_required=True, status='not_started'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        fine_tuning_bundle_modified=False)
    path = output / 'experiment.json'
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError('Use a fresh output directory for a changed experiment')
    path.write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.archive, a.output), indent=2))
