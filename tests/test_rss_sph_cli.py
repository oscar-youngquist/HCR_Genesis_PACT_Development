"""Manifest-only production CLI; fake checkpoint is hashed, never loaded."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def test_cli_manifest_capacity_and_conflicting_overrides(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'not loaded in manifest-only mode')
    source=dict(terrain={},noise={},domain_rand={},asset={'terminate_after_contacts_on':['base']},
        env={'fail_to_terminal_time_s':.02},termination=dict(termination_terms=['roll','height_min'],
        roll_threshold=.8,pitch_threshold=.8,height_min=.1,height_max=1.))
    (tmp_path/'hard_pact_resolved_config.json').write_text(json.dumps({'environment':{'resolved':source}}))
    manifest=tmp_path/'scenarios.json';output=tmp_path/'results'
    base=[sys.executable,str(ROOT/'legged_gym/scripts/play_eval_liquid_sph.py'),
          '--checkpoint',str(checkpoint),'--manifest',str(manifest),'--output',str(output)]
    def call(*args):return subprocess.run([*base,*args],cwd=ROOT,text=True,capture_output=True,
                                        env=dict(os.environ,MKL_THREADING_LAYER='GNU'))
    result=call('--manifest-only');assert result.returncode==0,result.stderr
    saved=manifest.read_bytes();m=json.loads(saved)
    assert m['num_eps']==20 and m['distinct_payload_samples']==4 and not output.exists()
    result=call('--dry-run','--num-envs','2');assert result.returncode==0,result.stderr
    assert manifest.read_bytes()==saved
    for args in (('--seed','2'),('--terrain','flat'),('--volume-range','2','8'),('--num-eps','40')):
        result=call('--dry-run',*args);assert result.returncode!=0
        assert 'conflict' in result.stderr.lower()
