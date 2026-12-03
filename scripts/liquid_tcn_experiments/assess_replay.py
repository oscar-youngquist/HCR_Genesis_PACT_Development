"""Episode-level accuracy and original discrete consistency on replay labels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.liquid_tcn_experiments.replay_common import metrics, atomic_json, sha, VERSION


def consistency(heads, states, valid, prop, tcn_source):
    sys.path.insert(0,str(tcn_source))
    import torch
    from liquid_tcn.ported.discrete.losses import discrete_constraints
    # Non-overlapping 200 ms windows; short intervals counted exactly once.
    starts=np.arange(0,len(heads)-40,40)
    if not len(starts):return dict(windows=0,short=None,long=None)
    idx=starts[:,None]+np.arange(41)
    convert=lambda x:torch.as_tensor(x,dtype=torch.float64)
    h=convert(heads[idx]);s=convert(states[idx]);mask=torch.as_tensor(valid[idx])
    b=len(starts)
    omega=Rotation.from_quat(s.numpy()[...,3:7].reshape(-1,4)[:,[1,2,3,0]]).inv().apply(
        s.numpy()[...,10:13].reshape(-1,3)).reshape(b,41,3)
    result=discrete_constraints(r_B=h[:,:,2],v_B=h[:,:,3],S_B=h[:,:,4],
        F_average_B=h[:,1:,0],tau_average_O_B=h[:,1:,1],x_O_W=s[:,:,:3],
        u_O_W=s[:,:,7:10],omega_B=convert(omega),q_WB_wxyz=s[:,:,3:7],
        h=torch.full((b,40),.005,dtype=torch.float64),mass=torch.full((b,41),float(prop[3]),dtype=torch.float64),
        gravity_W=convert(np.broadcast_to([0,0,-9.81],(b,41,3)).copy()),
        interior_dimensions=convert(np.broadcast_to(prop[6:9],(b,3)).copy()),
        episode_id=torch.zeros(b,41,dtype=torch.long),state_valid=mask,
        history_valid=mask,interval_valid=mask[:,1:]&mask[:,:-1])
    answer=dict(windows=b)
    for horizon in ('short','long'):
        item=result[horizon];chosen=item['normalized'][item['valid']].numpy()
        answer[horizon]=dict(valid_count=len(chosen),normalized_vector_rms_by_equation=(
            np.sqrt(np.mean(np.sum(chosen**2,-1),0)).tolist() if len(chosen) else None),
            equations=['relative_position','linear_momentum','angular_momentum'])
    return answer


def assess(motion_path,replay_path,output,tcn_source):
    provenance=Path(replay_path).with_name('result.json')
    if not provenance.exists() or json.loads(provenance.read_text()).get('motion_sha256')!=sha(motion_path):
        raise ValueError('SPH replay was not generated from this exact recorded motion')
    trace=np.load(motion_path);replay=np.load(replay_path)
    n=min(len(trace['time']),len(replay['time']))
    np.testing.assert_allclose(trace['time'][:n],replay['time'][:n],atol=1e-8)
    pred=trace['prediction'][:n,0];truth=replay['targets'][:n,0]
    physical=np.logical_and.accumulate(replay['valid'][:n].reshape(-1))
    valid=trace['valid'][:n,0]&physical&np.isfinite(pred).all((1,2))&np.isfinite(truth).all((1,2))
    valid[0]=False
    heads=('force','moment','r_B','v_B','S_B')
    report=dict(version=VERSION,motion_sha256=sha(motion_path),replay_sha256=sha(replay_path),
        endpoints=n,eligible_endpoints=int(valid.sum()),duration_s=float(trace['time'][n-1]),
        physical_valid_endpoints=int(physical.sum()),head_errors={k:metrics((pred-truth)[valid,i]) for i,k in enumerate(heads)},
        interpretation='Retrospective interval reconstruction at availability time, not independent future prediction')
    if 'target_std' in trace:
        scale=trace['target_std']
        if scale.shape!=(5,3) or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError('Invalid saved training normalization')
        normalized=(pred-truth)[valid]/scale
        report['normalized_all_head_mse']=float(np.mean(normalized**2)) if len(normalized) else None
        report['normalized_mse_by_head']={k:float(np.mean(normalized[:,i]**2)) if len(normalized) else None for i,k in enumerate(heads)}
    # Applied force was held in WORLD axes from t-5ms to t. Shift its moment
    # from that application's origin to the current endpoint before comparing.
    rot=Rotation.from_quat(trace['quaternion_wxyz'][:n,0][:,[1,2,3,0]])
    held=trace['applied_world'][:n-1,0].copy()
    held[:,3:]+=np.cross(trace['position'][:n-1,0]-trace['position'][1:n,0],held[:,:3])
    applied=np.concatenate((rot[1:].inv().apply(held[:,:3]),rot[1:].inv().apply(held[:,3:])),axis=-1)
    active=valid[1:]&trace['valid'][:n-1,0]
    report['next_interval_applied_wrench_error']=metrics((applied-truth[1:,:2].reshape(-1,6))[active])
    states=np.concatenate((trace['position'][:n,0],trace['quaternion_wxyz'][:n,0],trace['velocity_world'][:n,0]),-1)
    prop=replay['properties']
    report['neural_consistency']=consistency(pred,states,valid,prop,tcn_source)
    report['sph_consistency_floor']=consistency(truth,replay['states'][:n,0],valid,prop,tcn_source)
    closure=replay['closure_world'][1:n,0].copy()
    closure[:,3:]-=np.cross(replay['states'][1:n,0,:3],closure[:,:3])
    closure=np.concatenate((rot[1:].inv().apply(closure[:,:3]),rot[1:].inv().apply(closure[:,3:])),axis=-1)
    report['native_closure_equivalent_wrench_base']=metrics(closure[physical[1:]])
    report['limitations']=['one prescribed replay per model-specific trajectory; SPH does not alter robot motion',
        'TCN was trained for retrospective interval averages, then applied as a causal zero-order-hold approximation',
        'startup zero force is excluded from active-load prediction error but retained in trajectory and exposure',
        'liquid properties shared by scenario, trajectories vary with model feedback',
        'time samples and overlapping physical events are correlated; compare episode-level and paired scenario results']
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'summary.json',report)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True)
    for i,axis in enumerate(axes.flat):
        h,d=divmod(i,3)
        axis.plot(trace['time'][:n],np.where(valid,truth[:,h,d],np.nan),label='SPH replay',lw=1)
        axis.plot(trace['time'][:n],np.where(valid,pred[:,h,d],np.nan),label='TCN',lw=.8,alpha=.8)
        axis.set_ylabel(('F' if h==0 else 'M')+'xyz'[d]+(' [N]' if h==0 else ' [Nm]'))
    axes[0,0].legend();fig.tight_layout();fig.savefig(output/'wrench.png',dpi=120);plt.close(fig)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for key in ('motion','replay','output','tcn-source'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(assess(a.motion,a.replay,a.output,a.tcn_source),indent=2))
