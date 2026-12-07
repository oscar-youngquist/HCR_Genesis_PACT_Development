"""Bounded paired kernel benchmarks; not an end-to-end training speed claim."""
import argparse
import json
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from rsl_rl.algorithms.b1z1_solve_cache import factor_mechanics, solve_mass
from rsl_rl.utils.b1z1_training_checkpoint import atomic_save


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:1');p.add_argument('--rows',type=int,default=10240)
    p.add_argument('--repeats',type=int,default=20);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--profile-geometry',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.cuda.set_device(a.device);torch.manual_seed(42)
    def timed(fn):
        for _ in range(5):fn()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        values=[]
        for _ in range(a.repeats):
            start=time.perf_counter();fn();torch.cuda.synchronize()
            values.append((time.perf_counter()-start)*1000)
        return dict(median_ms=statistics.median(values),min_ms=min(values),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
    x=torch.randn(a.rows,25,25,device=a.device)
    mass=x@x.mT+torch.eye(25,device=a.device)*2
    rhs=torch.randn(a.rows,25,device=a.device,requires_grad=True)
    report=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,platform=platform.platform(),
        rows=a.rows,repeats=a.repeats,warmup=5,source_revision=subprocess.check_output(
            ['git','rev-parse','HEAD'],text=True).strip(),results={})
    for actor in (False,True):
        terms=factor_mechanics(NS(mass_matrix=mass),positive_definite=actor)
        def old():
            if actor:torch.linalg.cholesky_ex(mass)
            y=torch.linalg.solve(mass,rhs[...,None]).squeeze(-1)
            torch.autograd.grad(y.square().sum(),rhs)
        def new():
            y=solve_mass(terms,rhs);torch.autograd.grad(y.square().sum(),rhs)
        expected=torch.linalg.solve(mass,rhs[...,None]).squeeze(-1)
        actual=solve_mass(terms,rhs)
        torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)
        key='actor' if actor else 'representation'
        report['results'][key]=dict(before=timed(old),after=timed(new),
            cache_build=timed(lambda:factor_mechanics(NS(mass_matrix=mass),positive_definite=actor)),
            additional_cache_bytes=sum(v.numel()*v.element_size() for k,v in vars(terms).items() if k!='mass_matrix'),
            output_max_abs_difference=float((actual-expected).abs().max()))
    values=torch.randn(32,device=a.device)
    def old_metrics():
        totals=[0.]*32
        for _ in range(20):
            for i,v in enumerate(values):totals[i]+=v.item()
        return totals
    def new_metrics():
        totals=[torch.zeros((),device=a.device,dtype=torch.float64) for _ in range(32)]
        for _ in range(20):
            for t,v in zip(totals,values):t.add_(v.detach())
        return torch.stack(totals).cpu().tolist()
    assert old_metrics()==new_metrics()
    report['results']['metrics']=dict(before=timed(old_metrics),after=timed(new_metrics))
    gradients=[torch.randn(256,256,device=a.device) for _ in range(32)]
    def old_checks():
        count=torch.zeros((),device=a.device)
        for g in gradients:count.add_((~torch.isfinite(g)).sum())
    def new_checks():
        count=torch.zeros((),device=a.device)
        count.add_((~torch.isfinite(torch.cat([g.flatten() for g in gradients]))).sum())
    report['results']['finite_checks']=dict(before=timed(old_checks),after=timed(new_checks))
    if a.checkpoint:
        payload=torch.load(a.checkpoint,map_location=a.device,weights_only=False)
        with tempfile.TemporaryDirectory() as d:
            def old_save():
                atomic_save(payload,Path(d)/'native.pt')
                loaded=torch.load(Path(d)/'native.pt',map_location='cpu',weights_only=False)
                atomic_save(loaded,Path(d)/'final.pt')
            def new_save():atomic_save(payload,Path(d)/'final.pt')
            report['results']['checkpoint']=dict(before=timed(old_save),after=timed(new_save),
                bytes=a.checkpoint.stat().st_size)
    if a.profile_geometry:
        from test_b1z1_travel_coordinates import geo
        g,full=geo(a.device);full=full[:1].repeat(a.rows,1)
        full[:,g.arm_ids]+=torch.randn(a.rows,len(g.arm_ids),device=a.device)*.15
        ee,j,_,_=g.forward(full);q=full[:,g.arm_ids]
        target=ee+ee.new_tensor([.20,0.,0.])
        limits=q.new_tensor([-3.,3.]).expand(*q.shape,2)
        zero=torch.zeros_like(ee);yaw=torch.zeros(a.rows,device=a.device)
        quat=ee.new_tensor([0.,0.,0.,1.]).expand(a.rows,-1)
        def witness():return g.travel_witness(target,q,j,limits,ee,zero,quat,yaw)
        result=timed(witness)
        from torch.profiler import profile,ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            witness();torch.cuda.synchronize()
        events=sorted(prof.key_averages(),key=lambda e:e.self_device_time_total,reverse=True)
        result['top_ops']=[dict(name=e.key,calls=e.count,self_device_us=e.self_device_time_total,
                               self_cpu_us=e.self_cpu_time_total) for e in events[:12]]
        result['recovered']=int(g.last_travel_diagnostics['recovered'].sum())
        result['rejected']=int(g.last_travel_diagnostics['no_witness'].sum())
        result['note']='Unchanged refinement; synthetic 20 cm +X demands, broad test joint limits, no policy performance claim.'
        report['results']['travel_witness_profile']=result
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
