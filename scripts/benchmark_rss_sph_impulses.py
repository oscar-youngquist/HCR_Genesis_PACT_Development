"""Reduction-only benchmark: excludes native exports, SPH, capture and I/O."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from liquid_collection.physics import coupling_impulse
from liquid_collection.rss_impulses import ParticleImpulseReduction
from liquid_collection.rss_scenarios import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:1');p.add_argument('--envs',type=int,default=5)
    p.add_argument('--particles',type=int,default=16000);p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--samples',type=int,default=400);p.add_argument('--output',type=Path)
    a=p.parse_args();torch.cuda.set_device(a.device);torch.manual_seed(23)
    x,u,v=[torch.randn(a.particles,a.envs,3,device=a.device) for _ in range(3)]
    mass=torch.rand(a.particles,a.envs,device=a.device);active=torch.ones_like(mass,dtype=torch.bool)
    origin=torch.zeros(a.envs,3,device=a.device);reducer=ParticleImpulseReduction(x)
    def reference():
        fields=[torch.where(active[...,None],value,0.).transpose(0,1) for value in (x,u,v)]
        return coupling_impulse(*fields,torch.where(active,mass,0.).T,origin)
    def optimized():return reducer(x,u,v,mass,active)
    ref=reference();got=optimized()
    torch.testing.assert_close(ref[0],got[0]);torch.testing.assert_close(ref[2],got[1])
    report=dict(device=str(a.device),gpu=torch.cuda.get_device_name(),particles=a.particles,envs=a.envs,
        samples=a.samples,warmup=a.warmup,scope=__doc__)
    with torch.no_grad():
        for name,fn in [('collection_reduction',reference),('vectorized_reduction',optimized)]:
            for _ in range(a.warmup):fn()
            events=[]
            for _ in range(a.samples):
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();fn();end.record();events.append((begin,end))
            torch.cuda.synchronize()
            durations=torch.tensor([b.elapsed_time(e) for b,e in events],dtype=torch.float64)
            report[name]=dict(mean_ms=durations.mean().item(),std_ms=durations.std().item())
    print(json.dumps(report,indent=2))
    if a.output:atomic_json(a.output,report)


if __name__=='__main__':main()
