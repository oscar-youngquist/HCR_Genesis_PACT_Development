"""Offline batching/parity diagnostic; does not establish policy performance."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import torch
from test_pact_targeted_improvements import sampler_fixture
from test_b1z1_travel_coordinates import geo
from legged_gym.envs.b1z1.pilot_profile_finetune import force_directions
from legged_gym.envs.b1z1.b1z1_pact.capability import qualify
from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact_config import B1Z1PACTCfg
from legged_gym.envs.b1z1.compliance_bounds import feasible
from rsl_rl.b1z1_training_supervision import reconstruction_terms


def disabled_parity():
    old={'__name__':'legged_gym.envs.b1z1._baseline_sampler','__package__':'legged_gym.envs.b1z1'}
    exec(subprocess.check_output(['git','show','c77323cd9af4bae0d73186ab0ea7ed7850937027:legged_gym/envs/b1z1/pilot_profile_finetune.py'],text=True),old)
    e,a=sampler_fixture(1024)
    for key in ('relative_exposure_enabled','random_ramps_enabled','recruitment_proposals_enabled','diagnostics_enabled'):
        e.cfg.profile_finetune[key]=False
    b=old['TargetedInteractions'](copy.deepcopy(a.native))
    a.exposure.uniform_(1000,10000);b.exposure.copy_(a.exposure)
    torch.manual_seed(17);a.reset(torch.arange(1024));rng=torch.get_rng_state()
    torch.manual_seed(17);b.reset(torch.arange(1024));assert torch.equal(rng,torch.get_rng_state())
    for key in ('target_family','bin','direction','force','plateau','rejected','base_enabled','coefficient','accepted'):
        torch.testing.assert_close(getattr(a,key),getattr(b,key),atol=0,rtol=0)
    torch.testing.assert_close(a.env.ee_goal_sphere,b.env.ee_goal_sphere,atol=0,rtol=0)
    torch.testing.assert_close(a.env.compliance.profile,b.env.compliance.profile,atol=0,rtol=0)
    return dict(rows=1024,descriptor_profile_pose_and_rng_exact=True,baseline='c77323cd9af4bae0d73186ab0ea7ed7850937027')


def timed(fn,device,warmup=5,repeats=20):
    for _ in range(warmup):fn()
    torch.cuda.synchronize(device)
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start=time.perf_counter();begin.record()
    for _ in range(repeats):fn()
    end.record();end.synchronize()
    return dict(cpu_wall_ms=(time.perf_counter()-start)*1000/repeats,cuda_ms=begin.elapsed_time(end)/repeats)


def run(device,count):
    torch.cuda.set_device(device);torch.manual_seed(42)
    cfg=B1Z1PACTCfg();g,full=geo(device)
    root=ET.parse(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(Path(__file__).parents[1]))).getroot()
    limits=torch.tensor([[float(root.find(f"joint[@name='{name}']/limit").get(k)) for k in ('lower','upper')]
                        for name in cfg.asset.dof_names],device=device)
    full=full[:1].repeat(count,1)
    q=full[::2,g.arm_ids]+torch.randn((count+1)//2,len(g.arm_ids),device=device)*.4
    q=q.clamp(limits[g.arm_ids,0]+.04,limits[g.arm_ids,1]-.04)
    full[:,g.arm_ids]=q.repeat_interleave(2,0)[:count]
    measured,_,arm,legs=g.forward(full)
    zero=torch.zeros_like(measured);quat=zero.new_tensor([0.,0.,0.,1.]).expand(count,-1)
    center=zero.new_tensor([cfg.goal_ee.sphere_center.x_offset,cfg.goal_ee.sphere_center.y_offset,
                           cfg.goal_ee.sphere_center.z_invariant_offset-.55]).expand_as(zero)
    bounds=zero.new_tensor([cfg.goal_ee.ranges.pos_l,cfg.goal_ee.ranges.pos_p,cfg.goal_ee.ranges.pos_y])
    e=NS(num_envs=count,cfg=NS(compliance=g.cfg),simulator=NS(dof_pos=full,dof_pos_limits=limits,
        ee_pos=measured,base_pos=zero,base_quat=quat))
    e.compliance=NS(geometry=g,arm_ids=g.arm_ids,bounds=bounds,center=lambda:center,
        nominal=lambda _: (measured,zero),profile=torch.ones(count,12,device=device))
    directions=force_directions(device);ids=torch.arange(count,device=device).repeat_interleave(18)
    args=(e,ids,directions.repeat(count,1),torch.ones(count*18,device=device)*40,
          torch.full((count*18,),2,device=device),torch.ones(count*18,device=device))
    a,x=qualify(*args)
    assert torch.equal(a,x[:,:3].amax(-1)>.5)
    safe=feasible(measured,center,bounds)&(g.point_clearance(measured,arm,legs).amin(-1)>=0)
    safe &= (measured[:,2]-center[:,2]>=cfg.goal_ee.underground_limit)
    relative=measured-center
    inside=((relative>relative.new_tensor(cfg.goal_ee.collision_lower_limits)) &
            (relative<relative.new_tensor(cfg.goal_ee.collision_upper_limits))).all(-1)
    safe &= ~inside
    safe_pair=safe.reshape(-1,2).all(-1)
    qualification=a.reshape(-1,2,18).all(1)
    selected=torch.arange(count//2,device=device)%18
    initial=qualification.gather(1,selected[:,None]).flatten()&safe_pair
    retried=qualification.any(-1)&safe_pair
    result=dict(rows=count,admissible_pairs=int(safe_pair.sum()),
        initial_qualified_pairs=int(initial.sum()),after_bounded_direction_search_pairs=int(retried.sum()),
        recovered_pairs=int((retried&~initial).sum()),qualification_decisions_exact=True,
        note='Frozen URDF configurations, not learned settling, not the historical 68% rejection population.',
        batched_direction_search=timed(lambda:qualify(*args),device),
        rejected_optimization='Unique-row FK changed GPU gate values by up to 0.004101; not retained.')
    n=4096;labels=torch.randn(n,23,device=device)*.1
    labels[:,3:6]=torch.tensor([.3,.4,.1],device=device);labels[:n//3,12:15]*=20
    pred=dict(ee_position=(labels[:,3:6]+torch.randn(n,3,device=device)*.01).requires_grad_(),
              base_wrench=torch.randn(n,6,device=device,requires_grad=True),ee_force=torch.randn(n,3,device=device,requires_grad=True))
    settings=dict(ee_sphere_scale=[.5,1.,1.3],ee_force_scale=.1,base_wrench_scale=[.1]*6,
                  reconstruction_balance_enabled=True)
    result['reconstruction_4096_forward']=timed(lambda:reconstruction_terms(pred,labels,settings),device)
    result['peak_allocated_bytes']=torch.cuda.max_memory_allocated(device)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',default='cuda:1')
    parser.add_argument('--rows',type=int,default=128);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.rows%2 or not 2<=args.rows<=4096:raise ValueError('Even row count in [2,4096] required')
    result=dict(disabled_parity=disabled_parity(),geometry=run(args.gpu,args.rows),gpu=args.gpu,
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
