"""Offline URDF witness comparison, not policy performance or IK certification.

Run with PYTHONPATH=.:tests python tests/benchmark_b1z1_travel.py.
"""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import torch
from test_b1z1_travel_coordinates import geo


def run(count=1024):
    torch.manual_seed(42)
    g,full=geo()
    from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact_config import B1Z1PACTCfg
    cfg=B1Z1PACTCfg()
    root=ET.parse(Path(__file__).parents[1]/cfg.asset.file.split('}/')[1]).getroot()
    limits=torch.tensor([[float(root.find(f"joint[@name='{name}']/limit").get(key))
                          for key in ('lower','upper')] for name in g.arm_names])
    full=full[:1].repeat(count,1)
    q=full[:,g.arm_ids]+torch.randn(count,len(g.arm_ids))*.4
    q=torch.maximum(torch.minimum(q,limits[:,1]-.04),limits[:,0]+.04)
    full[:,g.arm_ids]=q
    measured,j,arm,legs=g.forward(full)
    target=measured+measured.new_tensor([.2,0.,0.])
    limits=limits.expand(count,-1,-1)
    zero=torch.zeros_like(measured);yaw=torch.zeros(count)
    quat=measured.new_tensor([0.,0.,0.,1.]).expand(count,-1)
    rows=(target,q,j,limits,measured,zero,quat,yaw)
    results={};g.cfg.full_travel_check=True
    # Default forbidden-box/ground checks from the unchanged command sampler.
    lower=measured.new_tensor(cfg.goal_ee.collision_lower_limits)
    upper=measured.new_tensor(cfg.goal_ee.collision_upper_limits)
    # The real command origin is the arm mounting offset in the torso frame.
    center_cfg=cfg.goal_ee.sphere_center
    center=measured.new_tensor([center_cfg.x_offset,center_cfg.y_offset,
                               center_cfg.z_invariant_offset-.55]).expand_as(measured)
    from legged_gym.envs.b1z1.compliance_bounds import feasible,first_exit
    ranges=cfg.goal_ee.ranges
    bounds=measured.new_tensor([ranges.pos_l,ranges.pos_p,ranges.pos_y])
    workspace=feasible(measured,center,bounds)&feasible(target,center,bounds)&(first_exit(measured,target,center,bounds)>=1)
    start_clear=g.point_clearance(measured,arm,legs)
    for refinements in (0,3):
        g.cfg.full_travel_refinements=refinements
        start=time.perf_counter()
        dq,ok,error=g.travel_witness(*rows)
        allowed=g._target_path_allowed(target,measured,q,j,limits,measured,start_clear,
            arm,legs,zero,quat,yaw,center,lower,upper,cfg.goal_ee.underground_limit,(dq,ok))
        results[refinements]=(ok,error,allowed&workspace,time.perf_counter()-start)
    groups={}
    for name,mask in [('nominal_height',measured[:,2]<=.3),('elevated',measured[:,2]>.3)]:
        n=int(mask.sum());a,e0,path0,t0=results[0];b,e1,path1,t1=results[3]
        groups[name]=dict(count=n,one_step_endpoint_accepted=int((a&mask).sum()),
            refined_endpoint_accepted=int((b&mask).sum()),recovered=int((b&~a&mask).sum()),
            one_step_path_accepted=int((path0&mask).sum()),refined_path_accepted=int((path1&mask).sum()),
            no_endpoint_witness=int((~b&mask).sum()),workspace_rejected=int((~workspace&mask).sum()),
            path_or_collision_rejected=int((b&workspace&~path1&mask).sum()),
            initial_residual_mean_m=float(e0[mask].mean()) if n else None,
            final_residual_mean_m=float(e1[mask].mean()) if n else None)
    return dict(seed=42,frames='torso frame; +X 0.20 m demand; elevated means initial torso-relative z > 0.30 m',
        units='m, rad, seconds',real_urdf_limits=True,groups=groups,
        one_step_seconds=results[0][3],refined_seconds=results[3][3],
        note='Endpoint witnesses are not collision or full articulated feasibility certificates. Fixed-count paths tested separately.')


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
