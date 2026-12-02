"""No simulator imports; verify selected-model ownership and immutable artifacts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

spec = importlib.util.spec_from_file_location('tcn_experiment_prepare',
    Path(__file__).parents[1]/'scripts/liquid_tcn_experiments/prepare.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(path, corrupt=False):
    entries = []
    with zipfile.ZipFile(path, 'w') as z:
        for variant in ('supervised','short','long','full'):
            for seed in (1,2,3):
                name = f'{variant}-s{seed}/best.pt'
                data = name.encode()
                entries.append(dict(variant=variant,seed=seed,checkpoint=name,bytes=len(data),
                    sha256='bad' if corrupt else hashlib.sha256(data).hexdigest()))
                z.writestr(name,data)
                z.writestr(name.replace('best.pt','selection.json'),'{}')
        z.writestr('manifest.json',json.dumps(dict(checkpoints=entries)))


def test_manifest_and_idempotency(tmp_path):
    source = tmp_path/'selected.zip'
    archive(source)
    output = tmp_path/'out'
    result = module.prepare(source,output)
    assert result['experiment1']['sph_episodes'] == 10
    assert result['experiment2']['isaaclab_episodes'] == 120
    assert len(set(result['scenario_seeds'])) == 10
    assert module.prepare(source,output) == result
    (output/'models/full-s1/best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='overwrite'):
        module.prepare(source,output)


def test_bad_hash_creates_no_artifacts(tmp_path):
    source = tmp_path/'bad.zip'
    archive(source,corrupt=True)
    with pytest.raises(ValueError,match='integrity'):
        module.prepare(source,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_replay_averaging_shifts_to_endpoint_origin():
    import numpy as np
    spec = importlib.util.spec_from_file_location('smoke_report',
        Path(__file__).parents[1]/'scripts/liquid_tcn_experiments/report_smoke.py')
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    ts=np.array([0.,.005,.01])
    position=np.zeros((3,1,3));position[:,0,1]=ts
    velocity=np.zeros((3,1,6));velocity[:,0,1]=1.
    quaternion=np.zeros((3,1,4));quaternion[:,:,0]=1.
    native=np.arange(1,11)*.001
    wrench=np.zeros((10,1,6));wrench[:,0,0]=1.;wrench[:,0,5]=native
    ends,actual=report.average_reactions(dict(time=ts,position=position,
        velocity_world=velocity,quaternion_wxyz=quaternion),
        dict(time=native,wrench_B=wrench))
    np.testing.assert_allclose(actual[:,0],1.)
    np.testing.assert_allclose(actual[:,5],ends,atol=1e-12)


def experiment1_module():
    spec = importlib.util.spec_from_file_location('experiment1',
        Path(__file__).parents[1]/'scripts/liquid_tcn_experiments/experiment1.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_experiment1_identity_rejects_changed_inputs(tmp_path):
    module = experiment1_module()
    path = tmp_path/'identity.json'
    module.immutable_json(path, {'models': ['original'], 'experiment2_required': False})
    module.immutable_json(path, {'models': ['original'], 'experiment2_required': False})
    with pytest.raises(ValueError, match='identity changed'):
        module.immutable_json(path, {'models': ['changed'], 'experiment2_required': False})
    assert json.loads(path.read_text())['models'] == ['original']


def test_experiment1_completion_does_not_depend_on_experiment2(tmp_path, monkeypatch):
    module = experiment1_module()
    (tmp_path/'campaign.json').write_text(json.dumps({'rounds': 10}))
    for index in range(10):
        (tmp_path/'go2-dact'/f'round-{index:05d}'/'collection'/'attempt-0000').mkdir(parents=True)
    monkeypatch.setattr(module, 'verified_complete', lambda p: True)
    assert len(module.completed_attempts(tmp_path)) == 10
    monkeypatch.setattr(module, 'verified_complete', lambda p: 'round-00005' not in str(p))
    with pytest.raises(ValueError, match='Round 5'):
        module.completed_attempts(tmp_path)
