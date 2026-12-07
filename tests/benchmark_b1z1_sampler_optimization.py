"""Matched reset proposals at a fixed seed; no policy/simulator required."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from legged_gym.envs.b1z1 import pilot_profile_finetune as current
from legged_gym.envs.b1z1.pilot_interactions import InteractionCfg


def fixture(cls,n,device):
    e=NS(device=device,num_envs=n,dt=.02,max_episode_length=1000,
        traj_total_timesteps=torch.ones(n,device=device),
        cfg=NS(profile_finetune=dict(version=2,settling_timeout_s=10.,pose_attempts=8,
            smoke=False,family_weights=[.3,.3,.2,.1,.1]),compliance=NS(ee_gain=[.005]*3),
            commands=NS(heading_command=False)),finetune_schedule={'targeted_fraction':.6},
        commands=torch.zeros(n,6,device=device),
        ee_goal_sphere=torch.tensor([.55,0.,0.],device=device).repeat(n,1),
        collision_lower_limits=torch.tensor([-.9,-.2,-.7],device=device),
        collision_upper_limits=torch.tensor([.1,.2,-.05],device=device),underground_limit=-.7)
    e.compliance=NS(profile=torch.zeros(n,12,device=device),coverage=NS(weights=None),
        bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]],device=device))
    checked=[]
    def collision(ids):
        checked.append(len(ids))
        # Deterministic path stand-in; displacement_feasible uses actual
        # spherical/box/ground checks below. This is a reset-kernel benchmark.
        return e.ee_goal_sphere[ids,2].abs()>1.1
    e.collision_check=collision
    native=NS(env=e,cfg=InteractionCfg(),reset=lambda ids:None,keep_commands=lambda ids:None)
    return cls(native),e,checked


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu')
    p.add_argument('--rows',type=int,default=10240);p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=subprocess.check_output(['git','show','3079739:legged_gym/envs/b1z1/pilot_profile_finetune.py'],text=True)
    namespace={'__name__':current.__name__,'__package__':current.__package__}
    exec(compile(source,'baseline_sampler','exec'),namespace)
    report={'rows':a.rows,'device':a.device,'repeats':a.repeats,'baseline':'3079739','results':{}}
    outputs=[]
    def sync():
        if a.device.startswith('cuda'):torch.cuda.synchronize(a.device)
    for label,cls in [('before',namespace['TargetedInteractions']),('after',current.TargetedInteractions)]:
        times=[]
        for repeat in range(a.repeats+3):
            sampler,e,checked=fixture(cls,a.rows,a.device);ids=torch.arange(a.rows,device=a.device)
            torch.manual_seed(42);sync();start=time.perf_counter();sampler.reset(ids);sync()
            if repeat>=3:times.append((time.perf_counter()-start)*1000)
        outputs.append({**{k:v.clone() for k,v in vars(sampler).items() if torch.is_tensor(v)},
            'goals':e.ee_goal_sphere.clone(),'profiles':e.compliance.profile.clone(),
            'rng':torch.cuda.get_rng_state(a.device) if a.device.startswith('cuda') else torch.get_rng_state()})
        report['results'][label]={'median_ms':statistics.median(times),'geometry_rows':sum(checked),
            'rejected':int(sampler.rejected.sum())}
    for name,value in outputs[0].items():torch.testing.assert_close(outputs[1][name],value,rtol=0,atol=0)
    report['exact_descriptor_and_rng_parity']=True
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
