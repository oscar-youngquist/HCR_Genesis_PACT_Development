"""Compare replay timestep sensitivity using endpoint-frame impulse averages."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline


def average_reactions(motion, replay):
    if 'targets' in replay:
        # Versioned endpoint labels are already averaged and shifted once.
        return replay['time'][1:],replay['targets'][1:,0,:2].reshape(-1,6)
    t=motion['time']; x=motion['position'][:,0]
    pose=CubicHermiteSpline(t,x,motion['velocity_world'][:,0,:3])
    rot=RotationSpline(t,Rotation.from_quat(motion['quaternion_wxyz'][:,0,[1,2,3,0]]))
    times=replay['time']; dt=float(times[0]); width=round(.005/dt)
    if not np.isclose(width*dt,.005): raise ValueError('Native grid must divide 5ms')
    w=replay['wrench_B'][:,0]; n=len(w)//width
    r=rot(times)
    fw=r.apply(w[:,:3]); mw=r.apply(w[:,3:])+np.cross(pose(times),fw)
    fw=fw[:n*width].reshape(n,width,3).mean(1)
    mw=mw[:n*width].reshape(n,width,3).mean(1)
    ends=times[width-1:n*width:width]
    ri=rot(ends).inv()
    return ends,np.concatenate((ri.apply(fw),ri.apply(mw-np.cross(pose(ends),fw))),axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    a=p.parse_args(); root=a.experiment
    motion=np.load(root/'isaac_smoke_08/motion.npz')
    coarse=np.load(root/'sph_smoke_04/reactions.npz')
    fine=np.load(root/'sph_smoke_05_refined/reactions.npz')
    t, wc=average_reactions(motion,coarse)
    tf,wf=average_reactions(motion,fine)
    np.testing.assert_allclose(t,tf,rtol=0,atol=1e-10)
    indices=np.rint(t/.005).astype(int)
    valid=(indices<len(motion['time']))
    valid[valid] &= motion['valid'][indices[valid],0]
    pred=motion['prediction'][indices[valid],0,:2].reshape(-1,6)
    def metrics(x):
        return dict(rmse=np.sqrt((x*x).mean(0)).tolist(),
                    mae=np.abs(x).mean(0).tolist(),bias=x.mean(0).tolist())
    report=dict(scope='bounded bridge smoke; not paper comparison',
        axes=['Fx_N','Fy_N','Fz_N','Mx_Nm','My_Nm','Mz_Nm'],
        native_timesteps=[float(coarse['time'][0]),float(fine['time'][0])],
        comparison_bins=len(t),valid_prediction_bins=int(valid.sum()),
        timestep_sensitivity=metrics(wc-wf),
        tcn_vs_refined_retrospective=metrics(pred-wf[valid]),
        timing='TCN output at t versus SPH interval (t-5ms,t], endpoint base frame/origin',
        campaign_started=False,
        unresolved=['dry-container inertia not yet matched in robot smoke',
            'physical replay interpolation and conservation validation incomplete',
            'ten-scenario campaign driver and episode-level assessment not yet complete'])
    (root/'smoke_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
