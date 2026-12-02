"""Export the validation winner and a portable joint training-property bank."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np
import torch


def build(source, data, destination):
    source,data,destination=map(Path,(source,data,destination))
    if destination.exists(): raise FileExistsError(destination)
    sys.path.insert(0,str(source/'src'))
    from liquid_tcn.metadata import PROPERTY_FIELDS
    from liquid_tcn.model import ModelConfig
    trials=source/'runs/reset_backfill_physics_ablation/experiment_1/trials'
    records=[]
    for seed in (1,2,3):
        root=trials/f'full-s{seed}/run/selection'
        record=json.loads((root/'selection.json').read_text())
        if not record['selection_complete'] or record['coverage']['fraction']!=1:
            raise ValueError('Selection must use completed full validation')
        records.append(dict(seed=seed,update=record['best_update'],normalized_all_head_mse=record['normalized_mse'],
                            eligible_windows=record['coverage']['eligible_windows']))
    best=min(records,key=lambda r:r['normalized_all_head_mse'])
    path=trials/f"full-s{best['seed']}/run/selection/best.pt"
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['update']!=best['update']: raise ValueError('Selection checkpoint/update mismatch')
    manifest=json.loads((data/'manifest.json').read_text())
    if list(PROPERTY_FIELDS)!=manifest['property_fields']:raise ValueError('Property schema mismatch')
    # Preserve empirical multiplicities and joint properties; no independently
    # sampled dimensions. Restrict to Go2 TRAIN episodes and requested mass band.
    series=[s for s in manifest['series'] if s['split']=='train' and s['robot']=='go2' and 2<=s['properties'][3]<=8]
    bank=np.asarray([s['properties'] for s in series])
    destination.mkdir(parents=True)
    artifact=dict(format_version=1,model=saved['model'],model_config=saved['model_config'],normalization=saved['normalization'],
        input_order=['g_B','u_O_B','omega_B','held_a_B','held_alpha_B'],property_fields=list(PROPERTY_FIELDS),
        output_order=['force','moment','r_B','v_B'],output_units=['N','N m','m','m/s'],sample_seconds=.005,
        convention='completed 5 ms interval; endpoint base frame; fixed endpoint base origin; liquid-on-robot',
        data_manifest_sha256=saved['data_manifest_sha256'])
    torch.save(artifact,destination/'model.pt')
    np.savez_compressed(destination/'properties.npz',properties=bank)
    meta={k:v for k,v in artifact.items() if k!='model'}
    meta.update(history_seconds=(ModelConfig(**saved['model_config']).receptive_field-1)*.005,
        property_bank=dict(split='train',robot='go2',rows=len(bank),unique_rows=len(np.unique(bank,axis=0)),
        minimum_mass_kg=float(bank[:,3].min()),maximum_mass_kg=float(bank[:,3].max()),
        sampling='uniform empirical episode rows, conditional on permitted mass cap; entire row retained',
        source_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
        collection_groups=sorted({s['group'] for s in series})))
    (destination/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (destination/'selection.json').write_text(json.dumps(dict(candidates=records,selected=best,
        criterion='existing full-validation normalized all-head reconstruction MSE; no test use',
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),averaging='not performed'),indent=2)+'\n')
    package=destination/'src/liquid_tcn';package.mkdir(parents=True)
    for name in ('__init__.py','inference.py','streaming.py','model.py','pyramid.py','normalization.py','checkpoint.py','metadata.py'):
        shutil.copy2(source/'src/liquid_tcn'/name,package/name)
    shutil.copy2(source/'LICENSE',destination/'LICENSE.liquid_tcn')
    (destination/'pyproject.toml').write_text('[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n[project]\nname = "liquid-tcn-frozen-inference"\nversion = "1.0.0"\ndependencies = ["torch", "numpy"]\n[tool.setuptools.packages.find]\nwhere = ["src"]\n')
    (destination/'export-environment.txt').write_text('\n'.join(f'{name}=={importlib.metadata.version(name)}' for name in ('torch','numpy','setuptools'))+'\n')
    (destination/'README.md').write_text('''# HardPACT liquid surrogate bundle

Selected unchanged full-physics seed 2, update 39000, using full validation only.
`metadata.json` contains exact architecture, normalization and ordering.
`properties.npz` contains intact Go2 training payload rows. Minimum supported
mass in the requested 2–8 kg range is 2.06762457 kg (not an invented 2 kg row).
No target data or training optimizer is needed at runtime.

Extract anywhere. Install with `python -m pip install --no-deps .`, or add
`src` to PYTHONPATH. Load `liquid_tcn.inference.load_export("model.pt", ... )`.
Set properties, initialize_reset(actual_reset_motion), then step the first real
sample once. All motion features and properties enter in physical units;
normalization and output denormalization are internal. Wrench is liquid-on-robot,
body axes, moment about base origin. Rotate both vectors; do not add another
CoM moment or rigid payload gravity. Completed-interval predictions are applied
causally on the next simulator interval.

Finetuning instructions and smoke results are in TRANSFER.md and smoke.json
when packaged by the host project. Runtime dependencies are pinned separately
from the export environment; no source-machine absolute paths are required.
''')
    return destination


def pack(destination):
    destination=Path(destination)
    checks={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(destination.rglob('*')) if p.is_file() and p.name!='checksums.json' and '__pycache__' not in p.parts}
    (destination/'checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
    target=destination.with_suffix('.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(destination.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:archive.write(p,p.relative_to(destination))
    print(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True);args=parser.parse_args()
    pack(build(args.source,args.data,args.output))
