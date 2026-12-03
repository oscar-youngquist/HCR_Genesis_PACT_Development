"""Offline target FK only; no Pinocchio worker/dynamics in collection.

python -m liquid_collection.rss_fk --cohort <completed-cohort-directory>
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .rss_scenarios import sha,atomic_json
from .rss_storage import durable_chunks

def evaluate(cohort):
    import pinocchio as pin
    cohort=Path(cohort);meta=json.loads((cohort/'metadata.json').read_text());spec=meta['fk_model']
    path=cohort/spec['file']
    if sha(path)!=spec['sha256']:raise ValueError('Pinned FK model hash mismatch')
    model=pin.buildModelFromUrdf(str(path),pin.JointModelFreeFlyer());data=model.createData()
    joints=[model.joints[model.getJointId(name)].idx_q for name in spec['joint_names']]
    feet=[model.getFrameId(name) for name in spec['foot_names']]
    if any(i>=model.nframes for i in feet):raise ValueError('Unknown pinned foot frame')
    sums=np.zeros((2,4,3));counts=0
    for number,block in enumerate(durable_chunks(cohort/'physics')):
        target=np.full((*block['position_target_rad'].shape[:2],4,3),np.nan)
        for t,slot in np.argwhere(block['valid_episode']):
            q=pin.neutral(model);q[:3]=block['before_position_world_m'][t,slot]
            quat=block['before_quaternion_wxyz'][t,slot];q[3:7]=quat[[1,2,3,0]]
            q[joints]=block['position_target_rad'][t,slot]
            if not np.isfinite(q).all():continue
            pin.framesForwardKinematics(model,data,q)
            target[t,slot]=np.stack([data.oMf[i].translation for i in feet])
        errors=np.stack([target-block[key] for key in ('before_feet_position_world_m','feet_position_world_m')])
        valid=block['valid_episode'] & np.isfinite(errors).all(axis=(0,3,4))
        sums+=(errors[:,valid]**2).sum(1);counts+=int(valid.sum())
        # Offline derived chunks, raw data immutable; no physics/control clocks shifted.
        with (cohort/f'fk-{number:06d}.npz').open('wb') as f:
            np.savez_compressed(f,target_world_m=target,error_simultaneous_m=errors[0],error_next_state_m=errors[1],valid=valid)
    result=dict(valid_intervals=counts,model_sha256=spec['sha256'],alignment=spec['alignment'],
        per_foot_axis_rmse_m=(np.sqrt(sums/counts).tolist() if counts else None))
    atomic_json(cohort/'fk_summary.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',required=True,type=Path)
    print(json.dumps(evaluate(p.parse_args().cohort),indent=2))
