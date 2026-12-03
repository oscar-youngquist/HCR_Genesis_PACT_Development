"""Physical replay acceptance checks, separate from model prediction accuracy.

These bounded engineering tolerances do not certify SPH convergence in every
scenario. Record timestep sensitivity rather than tuning it against TCN errors.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.liquid_tcn_experiments.replay_common import atomic_json,sha,VERSION


def static_motion(source,output):
    data=np.load(source);t=np.arange(401)*.005
    x=np.broadcast_to(data['position'][0],(401,1,3)).copy()
    q=np.zeros((401,1,4));q[:,:,0]=1.
    np.savez_compressed(output,time=t,position=x,quaternion_wxyz=q,velocity_world=np.zeros((401,1,6)))


def validate(coarse,fine,static,isaac,matched,output):
    reports={k:json.loads((Path(v)/'result.json').read_text()) for k,v in
             dict(coarse=coarse,fine=fine,static=static,isaac=isaac,matched=matched).items()}
    failures=[];metrics={}
    for k,r in reports.items():
        if r['status']!='passed':failures.append(k+' did not pass')
    for key in ('initial_state_sha256','command_tape_sha256','scenario_terrain_sha256'):
        if reports['isaac'][key]!=reports['matched'][key]:failures.append('unmatched '+key)
    for key in ('isaac','matched'):
        if not reports[key].get('networks_unchanged'):failures.append(key+' weights not verified')
        if not reports[key]['dry_container']['readback_verified']:failures.append(key+' inertia not verified')
    c=np.load(Path(coarse)/'reactions.npz');f=np.load(Path(fine)/'reactions.npz');s=np.load(Path(static)/'reactions.npz')
    np.testing.assert_allclose(c['time'],f['time'],atol=1e-8)
    mg=float(c['properties'][3])*9.81;lever=float(np.linalg.norm(c['properties'][6:9]))
    scales=np.array([mg]*3+[mg*lever]*3)
    for name,data in (('coarse',c),('fine',f),('static',s)):
        if not data['valid'].all():failures.append(name+' invalid/escaped particles')
        closure=data['closure_world'][1:,0].copy()
        closure[:,3:]-=np.cross(data['states'][1:,0,:3],closure[:,:3])
        rms=np.sqrt(np.mean(closure**2,0));metrics[name+'_closure_rms']=rms.tolist()
        if np.max(rms/scales)>.02:failures.append(name+' momentum closure >2% gravitational scale')
    for name in ('fine','static'):
        r=reports[name]
        if r.get('imposed_position_max_error_m',np.inf)>1e-5 or r.get('imposed_twist_max_error',np.inf)>1e-4:
            failures.append(name+' pose/twist readback')
    error=c['targets'][1:,0,:2].reshape(-1,6)-f['targets'][1:,0,:2].reshape(-1,6)
    metrics['timestep_difference_rms']=np.sqrt(np.mean(error**2,0)).tolist()
    if np.max(np.asarray(metrics['timestep_difference_rms'])/scales)>.10:
        failures.append('timestep sensitivity >10% gravitational scale')
    choose=s['time']>.6
    predicted=s['targets'][choose,0,:2].reshape(-1,6)
    expected_f=np.broadcast_to([0,0,-mg],(len(predicted),3))
    expected_m=np.cross(s['targets'][choose,0,2],expected_f)
    bias=(predicted-np.concatenate((expected_f,expected_m),-1)).mean(0)
    metrics['static_support_bias']=bias.tolist()
    if np.max(abs(bias)/scales)>.20:failures.append('unsettled/incorrect static support >20% gravitational scale')
    files=[p for p in (ROOT/'scripts/liquid_tcn_experiments').glob('*.py') if p.name not in ('run_sequential.py',)]
    artifacts=[Path(v)/'result.json' for v in (coarse,fine,static,isaac,matched)]
    artifacts += [Path(v)/'reactions.npz' for v in (coarse,fine,static)]
    artifacts += [Path(v)/'motion.npz' for v in (isaac,matched)]
    report=dict(status='passed' if not failures else 'failed',version=VERSION,failures=failures,metrics=metrics,
        tolerances=dict(closure_gravitational_fraction=.02,timestep_fraction=.10,static_mean_fraction=.20),
        limitations=['bounded validation, not convergence proof across all ten liquids/terrains',
                    'orientation spline matches poses but not every recorded angular velocity exactly'],
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in files},
        artifact_hashes={str(p.resolve()):sha(p) for p in artifacts})
    atomic_json(output,report);print(json.dumps(report,indent=2))
    return not failures


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--make-static',type=Path);p.add_argument('--output',type=Path,required=True)
    for key in ('coarse','fine','static','isaac','matched'):p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    if a.make_static:static_motion(a.make_static,a.output)
    else:sys.exit(0 if validate(a.coarse,a.fine,a.static,a.isaac,a.matched,a.output) else 1)
