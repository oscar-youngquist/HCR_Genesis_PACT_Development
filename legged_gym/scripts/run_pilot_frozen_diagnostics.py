"""Bounded frozen-policy study. Sequential subprocesses, no training or job control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run',type=Path,default=ROOT/'logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved')
    p.add_argument('--checkpoint',default='23200')
    p.add_argument('--prior-bundle',type=Path,default=ROOT/'analysis/pilot_targeted_nov26_results.zip')
    p.add_argument('--reference-study',type=Path,help='Reuse prior long-hold/environment scenario selections for matched comparisons')
    p.add_argument('--preflight-only',action='store_true',help='Validate checkpoint/config/inference for each protocol on CPU, without physics')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--gpu',default='cuda:1');p.add_argument('--num-envs',type=int,default=8)
    p.add_argument('--native-episodes',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--sampling-factorial',action='store_true',help='Run both intermediate modes even below the absolute materiality trigger')
    p.add_argument('--environment-comparison',action='store_true',help='Also replay the selected scripted cases with native non-joint settings')
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    from eval_b1z1_pilot_compliance import util
    checkpoint,_=util.resolve_checkpoint(args.run,args.checkpoint)
    with checkpoint.open('rb') as stream:checkpoint_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    ledger=json.loads((out/'execution.json').read_text()) if (out/'execution.json').exists() else []
    for destination in out.iterdir():
        if (destination/'COMPLETE').exists():
            metadata=json.loads((destination/'metadata.json').read_text())
            if metadata['checkpoint_sha256']!=checkpoint_hash:
                raise ValueError('Output directory contains another checkpoint; use a new study directory')
    (out/'COLLECTION_COMPLETE').unlink(missing_ok=True)
    env=dict(os.environ,SIMULATOR='isaaclab_b1z1_pact',PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    def run(name,flags):
        destination=out/name
        command=[sys.executable,'-u',str(ROOT/'legged_gym/scripts/eval_b1z1_pilot_compliance.py'),
            '--run',str(args.run.resolve()),'--checkpoint',args.checkpoint,'--prior-bundle',str(args.prior_bundle.resolve()),
            '--gpu',args.gpu,'--num-envs',str(args.num_envs),'--headless',
            '--seeds',*[str(s) for s in args.seeds],'--output-dir',str(destination),*flags]
        if args.preflight_only:command.append('--validate-only')
        if (destination/'COMPLETE').exists():
            metadata=json.loads((destination/'metadata.json').read_text())
            if metadata['checkpoint_sha256']!=checkpoint_hash:raise ValueError('Completed output belongs to a different checkpoint')
            ledger.append(dict(name=name,status='preserved_completed',command=command))
        else:
            if destination.exists():raise RuntimeError(f'Preserve incomplete attempt; choose a new root: {destination}')
            started=time.time()
            with (out/(name+'.log')).open('w') as log:
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            ledger.append(dict(name=name,status='complete' if result.returncode==0 else 'error',
                               returncode=result.returncode,elapsed_seconds=time.time()-started,command=command))
            (out/'execution.json').write_text(json.dumps(ledger,indent=2))
            if result.returncode:raise RuntimeError(f'{name} failed; see preserved log/ERROR.txt')
        return destination
    if args.preflight_only:
        for mode in ('original-controls','native','matrix'):
            run('preflight_'+mode,['--diagnostic-mode',mode])
        (out/'PREFLIGHT_COMPLETE').write_text('CPU contract/inference checks only; no robot trajectories collected.\n')
        return
    run('original_controls',['--diagnostic-mode','original-controls'])
    modes={}
    for name,latent,actions in [('native_sample_sample','sample','sample'),('native_mean_mean','mean','mean')]:
        path=run(name,['--diagnostic-mode','native','--native-episodes',str(args.native_episodes),'--latent',latent,'--actions',actions])
        modes[name]=json.loads((path/'episodes.json').read_text())
    # Predeclared effect-size trigger, not a test of independent training seeds.
    means=[np.mean([e['episode_ee_l1_m'] for e in rows if e['episode_ee_l1_m'] is not None]) for rows in modes.values()]
    failure=[sum(e['failed'] for e in rows)/len(rows) for rows in modes.values()]
    material=(abs(means[0]-means[1])>.02 and abs(means[0]-means[1])>.2*min(means)) or abs(failure[0]-failure[1])>=.1
    decision=dict(native_ee_l1_means_m=means,failure_fractions=failure,material=bool(material),
        supplemental_sampling_factorial=args.sampling_factorial,
        rule='EE L1 difference > 0.02 m AND >20% of smaller mean, OR failure fraction difference >=0.1')
    (out/'decisions.json').write_text(json.dumps(decision,indent=2))
    if material or args.sampling_factorial:
        for name,latent,actions in [('native_sample_mean','sample','mean'),('native_mean_sample','mean','sample')]:
            run(name,['--diagnostic-mode','native','--native-episodes',str(args.native_episodes),'--latent',latent,'--actions',actions])
    matrix=run('matrix',['--diagnostic-mode','matrix'])
    import csv
    rows=list(csv.DictReader((matrix/'per_axis.csv').open()))
    grouped={}
    for row in rows:
        if row['window']=='settled_plateau' and row['axis_role']=='compliant' and row['reference_rmse_m']:
            grouped.setdefault(row['condition'],[]).append(float(row['reference_rmse_m']))
    ordered=sorted(grouped,key=lambda k:(np.mean(grouped[k]),k))
    selection=list(dict.fromkeys([ordered[0],ordered[-1]])) if ordered else []
    if args.reference_study:
        selection=json.loads((args.reference_study/'decisions.json').read_text())['duration_selection']['conditions']
        if not selection or set(selection)-set(grouped):raise ValueError('Prior scenario selection is unavailable in current matrix')
    decision['duration_selection']=dict(conditions=selection,rule='Lowest and highest mean compliant-axis plateau RMSE; lexical ties. All original attempts retained.')
    if args.reference_study:
        decision['duration_selection'].update(rule='Reuse prior study selections, independent of current performance',source=str(args.reference_study.resolve()))
    if selection:run('matrix_long_hold',['--diagnostic-mode','matrix','--plateau-s','4','--scenario-names',*selection])
    native_good=min(means)<.15 and min(failure)<.1
    controlled_poor=any(np.mean(v)>.15 for v in grouped.values())
    decision['native_environment_check']=bool((native_good and controlled_poor) or args.environment_comparison)
    decision['supplemental_environment_comparison']=args.environment_comparison
    if decision['native_environment_check']:
        run('matrix_native_environment',['--diagnostic-mode','matrix','--native-environment','--scenario-names',*selection])
    (out/'decisions.json').write_text(json.dumps(decision,indent=2))
    (out/'execution.json').write_text(json.dumps(ledger,indent=2))
    (out/'COLLECTION_COMPLETE').write_text('All predefined and triggered diagnostic comparisons completed.\n')


if __name__=='__main__':main()
