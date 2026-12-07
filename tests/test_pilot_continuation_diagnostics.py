"""Continuation evaluation retains strict identity and does not resume training."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'legged_gym/scripts'))
import eval_b1z1_pilot_compliance as evaluation
import run_pilot_frozen_diagnostics as study


def test_continuation_requires_explicit_filename(tmp_path):
    original=tmp_path/'model_23200.pt';original.write_bytes(b'original')
    continued=tmp_path/'continuation_009750.pt';continued.write_bytes(b'continued')
    assert evaluation.util.resolve_checkpoint(tmp_path)==(original,23200)
    assert evaluation.util.resolve_checkpoint(tmp_path,continued.name)==(continued,9750)
    with pytest.raises(FileNotFoundError):evaluation.util.resolve_checkpoint(tmp_path,'9750')
    with pytest.raises(ValueError):evaluation.util.resolve_checkpoint(tmp_path,'../continuation_009750.pt')


def test_prior_identity_or_verified_lineage_only(tmp_path):
    checkpoint=tmp_path/'continuation_009750.pt';checkpoint.write_bytes(b'new')
    bundle=tmp_path/'old.zip'
    prior=dict(checkpoint='model_23200.pt',checkpoint_sha256=hashlib.sha256(b'old').hexdigest(),
        pose_witnesses=dict(nominal_sphere=[.55,0.,0.]))
    with zipfile.ZipFile(bundle,'w') as archive:
        archive.writestr('results/metadata.json',json.dumps(prior))
    with pytest.raises(ValueError):evaluation.diagnostics.verify_bundle(checkpoint,bundle)
    with pytest.raises(ValueError):
        evaluation.diagnostics.verify_bundle(checkpoint,bundle,dict(source_sha256='unrelated'))
    result=evaluation.diagnostics.verify_bundle(checkpoint,bundle,dict(source_sha256=prior['checkpoint_sha256']))
    assert result['verified_continuation'] and not result['matched']
    assert result['prior_nominal_sphere']==prior['pose_witnesses']['nominal_sphere']


def test_study_forwards_explicit_checkpoint_preflight(tmp_path,monkeypatch):
    checkpoint=tmp_path/'continuation_009750.pt';checkpoint.write_bytes(b'checkpoint')
    output=tmp_path/'report';calls=[]
    def run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(study.subprocess,'run',run)
    monkeypatch.setattr(sys,'argv',['study','--run',str(tmp_path),'--checkpoint',checkpoint.name,
        '--preflight-only','--output-dir',str(output)])
    study.main()
    assert len(calls)==3
    for command in calls:
        assert command[command.index('--checkpoint')+1]==checkpoint.name
        assert '--validate-only' in command
    assert (output/'PREFLIGHT_COMPLETE').exists()
    assert not (output/'COLLECTION_COMPLETE').exists()


def test_wrong_checkpoint_does_not_remove_prior_completion(tmp_path,monkeypatch):
    (tmp_path/'continuation_009750.pt').write_bytes(b'new')
    output=tmp_path/'report';trial=output/'original_controls';trial.mkdir(parents=True)
    (trial/'COMPLETE').write_text('original')
    (trial/'metadata.json').write_text(json.dumps(dict(checkpoint_sha256='old')))
    marker=output/'COLLECTION_COMPLETE';marker.write_text('original')
    monkeypatch.setattr(sys,'argv',['study','--run',str(tmp_path),'--checkpoint','continuation_009750.pt',
        '--output-dir',str(output)])
    with pytest.raises(ValueError,match='another checkpoint'):study.main()
    assert marker.read_text()=='original'


def test_profile_conditioned_helper_parity():
    from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT
    actor=ActorCriticB1Z1PACT(93,20,17,186,latent_dim=8,actor_layers=[16],critic_layers=[16],
        context_layers=[16],explicit_decoder_layers=[16],force_decoder_layers=[16],grf_decoder_layers=[16],
        film_hidden_dim=8,film_v02_enabled=True,film_profile_conditioning=True).eval().requires_grad_(False)
    obs=torch.randn(3,93);obs[:,75:87]=torch.rand(3,12)
    history=torch.randn(3,186)
    def helper(model,o,h):
        return evaluation.diagnostics.policy_step(model,o,h,False,False,torch.Generator().manual_seed(0))
    result=evaluation.diagnostics.inference_parity(actor,helper,obs,history)
    assert result['passed'] and max(result['maximum_errors'].values())==0


def test_real_downloaded_contract_when_available():
    path=ROOT/'logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved/continuation_009750.pt'
    if not path.exists():pytest.skip('Downloaded checkpoint not available')
    state=torch.load(path,map_location='cpu',weights_only=False)
    settings=evaluation.diagnostics.continuation_settings(state)
    assert settings['completed_updates']==9750
    assert settings['schedule']['targeted_fraction']==.6
    assert settings['schedule']['tracking_ee_sigma']==.5
    assert settings['film_input_features']==52
    assert state['training_state']['contract']['environment']['rewards']['tracking_ee_sigma']==1.
    state['iteration']+=1
    with pytest.raises(ValueError,match='counters'):evaluation.diagnostics.continuation_settings(state)


def test_report_does_not_inherit_original_checkpoint_conclusions(tmp_path,monkeypatch):
    import analyze_pilot_frozen_diagnostics as report
    root=tmp_path/'new';current=root/'study/original_controls';current.mkdir(parents=True)
    (current/'metadata.json').write_text(json.dumps(dict(continuation=dict(completed_updates=9750))))
    baseline=tmp_path/'old';(baseline/'report').mkdir(parents=True)
    report.write_csv(baseline/'report/summary.csv',[dict(run='native_mean_mean',trials=1,failures=0,
        world_ee_l1_m_mean=.1,x_reference_rmse_m_mean=.05,y_reference_rmse_m_mean=.05,z_reference_rmse_m_mean=.05)])
    row=dict(run='native_mean_mean',failed=False,world_ee_l1_m=.2,training_episode_world_ee_l1_m=.2,
        task_ee_l1_m=.2,x_reference_rmse_m=.1,y_reference_rmse_m=.1,z_reference_rmse_m=.1)
    monkeypatch.setattr(report,'collect_population',lambda _:([row],[],{},[],[]))
    monkeypatch.setattr(sys,'argv',['report','--root',str(root),'--baseline-study',str(baseline/'study')])
    report.main()
    text=(root/'report/FINDINGS.md').read_text()
    assert 'change 0.10000 m' in text
    assert 'mean actions yield smaller' not in text
    assert 'isolate the joint-mechanics configuration change' not in text
    assert 'not a controlled estimate of weight changes alone' in text


def test_report_accepts_only_verified_continuation_lineage(tmp_path):
    import analyze_pilot_frozen_diagnostics as report
    directory=tmp_path/'controls';directory.mkdir()
    (directory/'COMPLETE').touch()
    (directory/'episodes.json').write_text('[]')
    metadata=dict(inference_parity=dict(passed=True),policy_hash_before='same',policy_hash_after='same',
        bundle_verification=dict(matched=False,verified_continuation=True,prior_checkpoint_sha256='source'),
        continuation=dict(source_sha256='source'),joint_readbacks=[dict(verified=True)])
    path=directory/'metadata.json';path.write_text(json.dumps(metadata))
    assert report.collect_population(tmp_path)[2][0]['passed']
    metadata['continuation']['source_sha256']='other';path.write_text(json.dumps(metadata))
    with pytest.raises(AssertionError):report.collect_population(tmp_path)
