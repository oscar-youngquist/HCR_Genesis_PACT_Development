"""Isolated synchronization costs; end-to-end evidence comes from train.py."""
import argparse
from collections import deque
from copy import deepcopy
import json
import inspect
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import torch
from test_pact_speed_parity import reference_spectral
from rsl_rl.algorithms.ppo_b1z1_pact import PPO_B1Z1PACT
from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--gpu',default='cuda:1');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.cuda.set_device(args.gpu);torch.manual_seed(12)
    from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact_config import B1Z1PACTCfgPPO
    from legged_gym.utils.helpers import class_to_dict
    cfg=class_to_dict(B1Z1PACTCfgPPO.policy)
    accepted=inspect.signature(ActorCriticB1Z1PACT).parameters
    cfg={k:v for k,v in cfg.items() if k in accepted}
    cfg['film_profile_conditioning']=True
    model=ActorCriticB1Z1PACT(93,431,17,930,**cfg).to(args.gpu)
    def timing(fn):
        for _ in range(5):fn()
        torch.cuda.synchronize();wall=[];gpu=[]
        for _ in range(30):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();t=time.perf_counter();fn();b.record();b.synchronize()
            wall.append((time.perf_counter()-t)*1000);gpu.append(a.elapsed_time(b))
        return dict(wall_median_ms=statistics.median(wall),cuda_median_ms=statistics.median(gpu))
    results={}
    initial=None
    for name,fn in (('baseline',reference_spectral),('optimized',PPO_B1Z1PACT.spectral_normalization)):
        m=deepcopy(model);owner=SimpleNamespace()
        state=torch.cuda.get_rng_state() if initial is None else initial
        if initial is None:initial=state.clone()
        else:torch.cuda.set_rng_state(initial)
        results['spectral_'+name]=timing(lambda:fn(owner,m,sigma_max=10.))
    completed=[torch.randn(200,2,device=args.gpu) for _ in range(24)]
    rewards=deque(maxlen=100);lengths=deque(maxlen=100)
    def original():
        for pair in completed:
            rewards.extend(pair[:,0].cpu().tolist());lengths.extend(pair[:,1].cpu().tolist())
    results['episode_baseline']=timing(original)
    results['episode_optimized']=timing(lambda:B1Z1PACTRunner._flush_completed_episodes(completed,rewards,lengths))
    from test_b1z1_bard_dynamics import URDF,DOF_NAMES,FOOT_NAMES
    from legged_gym.dynamics.bard_b1z1_dynamics import BardB1Z1DynamicsBackend
    backend=BardB1Z1DynamicsBackend(URDF,DOF_NAMES,FOOT_NAMES,'ee_gripper_link','trunk',
                                  device=args.gpu,batch_capacity=128)
    state=torch.randn(128,51,device=args.gpu)*.1;state[:,3:7]=0;state[:,6]=1
    state.requires_grad_();target=torch.zeros(128,3,device=args.gpu)
    fk=backend.bard.forward_kinematics
    update=backend.bard.update_kinematics
    def old_pose(model,data,frame):
        return backend.bard.jacobian(model,data,frame,reference_frame='local',return_pose=True)[1]
    def pose_work():
        pos=backend.ee_position(state)
        cmd,_=backend.commanded_ee_in_frame(state[:,:3],state[:,3:7],state[:,7:26],target,'trunk')
        return torch.autograd.grad(pos.square().sum()+cmd.square().sum(),state)[0]
    try:
        backend.bard.forward_kinematics=old_pose
        backend.bard.update_kinematics=lambda model,data,q,qd=None:update(model,data,q,q.new_zeros(len(q),25))
        results['pose_baseline']=timing(pose_work);expected=pose_work()
        backend.bard.forward_kinematics=fk
        backend.bard.update_kinematics=update
        actual=pose_work();results['pose_optimized']=timing(pose_work)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    finally:
        backend.bard.forward_kinematics=fk
        backend.bard.update_kinematics=update
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))


if __name__=='__main__':main()
