"""Bounded, fresh-policy train.py profiling; no production configuration edits."""
import argparse
from collections import defaultdict
import functools
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',default='cuda:1')
    parser.add_argument('--num-envs',type=int,default=4096)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--updates',type=int,default=20)
    parser.add_argument('--loaded',action='store_true')
    parser.add_argument('--no-profile',action='store_true')
    args=parser.parse_args()
    if not 1<=args.num_envs<=4096 or args.updates<1 or args.warmup<1:
        parser.error('Use 1--4096 environments and positive update/warmup counts')
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    os.environ['SIMULATOR']='isaaclab_b1z1_pact'
    import torch
    import legged_gym.envs
    from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
    from rsl_rl.algorithms.ppo_b1z1_pact import PPO_B1Z1PACT
    from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact import B1Z1PACT
    from legged_gym.envs.b1z1 import compliance_task
    from legged_gym.simulator.isaaclab_simulator_b1z1 import _IsaacLabSimulatorB1Z1
    from legged_gym.envs.b1z1.pilot_profile_finetune import TargetedInteractions
    from legged_gym.envs.b1z1.compliance_geometry import RobotGeometry
    metadata=dict(command=[sys.executable,*sys.argv],revision=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=root,text=True).strip(),fresh_policy=True,
        gpu=args.gpu,device=torch.cuda.get_device_name(args.gpu),torch=torch.__version__,
        num_envs=args.num_envs,seed=args.seed,warmup=args.warmup,measured=args.updates,
        diagnostic_load=args.loaded,checkpoint=None,profile_final_update=not args.no_profile,
        note='Production curricula unchanged; final separately profiled update excluded from throughput.')
    (args.output/'command.json').write_text(json.dumps(metadata,indent=2))
    (args.output/'source.diff').write_bytes(subprocess.check_output(['git','diff'],cwd=root))
    active=False;events=[];timings=[];profiler=None

    def instrument(owner,name,label):
        original=getattr(owner,name)
        @functools.wraps(original)
        def wrapped(*a,**kw):
            if not active:return original(*a,**kw)
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(args.gpu));t=time.perf_counter()
            with torch.profiler.record_function(label):result=original(*a,**kw)
            wall=time.perf_counter()-t;end.record(torch.cuda.current_stream(args.gpu))
            rows=next((len(x) for x in a[1:] if torch.is_tensor(x) and x.ndim),0)
            events.append((label,start,end,wall,rows))
            return result
        setattr(owner,name,wrapped)
    for owner,names,prefix in (
        (PPO_B1Z1PACT,('act','update','spectral_normalization','_compute_rl_loss','_compute_vae_loss','process_env_step'),'ppo'),
        (B1Z1PACT,('step','post_physics_step','compute_observations','compute_reward','reset_idx'),'environment'),
        (_IsaacLabSimulatorB1Z1,('step',),'simulation'),
        (compliance_task.ComplianceTask,('begin',),'reference'),
        (RobotGeometry,('travel_witness','target_path_allowed'),'geometry'),
        (TargetedInteractions,('reset','apply','retry_recruitment'),'sampler')):
        for name in names:instrument(owner,name,prefix+'/'+name)
    if args.loaded:
        from legged_gym.envs.b1z1.directional_compliance import rotate_yaw,heading
        original_apply=TargetedInteractions.apply
        def apply(self,output,ids,ee):
            original_apply(self,output,ids,ee)
            if ee:
                # The same buffer feeds physics and reference, without duplicate forces.
                phase=(self.env.episode_length_buf[ids]*self.env.dt).remainder(8.)
                magnitude=torch.minimum((phase-1).clamp(0,1),(6-phase).clamp(0,1))*40.
                force=torch.zeros_like(output[ids])
                force[:,1]=magnitude*torch.where(ids.remainder(2)==0,1.,-1.)
                output[ids]=rotate_yaw(force,heading(self.env.simulator.base_quat[ids]))
        TargetedInteractions.apply=apply
    original_log=B1Z1PACTRunner._log
    def log(self,iteration,total,metrics,collection,learning,*rest):
        nonlocal active,profiler
        index=len(timings)
        torch.cuda.synchronize(args.gpu)  # Reporting boundary, never after individual calls.
        if profiler is not None:
            profiler.stop()
            operators=[dict(name=e.key,calls=e.count,self_cpu_us=e.self_cpu_time_total,
                            self_device_us=e.self_device_time_total) for e in profiler.key_averages()]
            (args.output/'operators.json').write_text(json.dumps(operators,indent=2))
            profiler=None
        components=defaultdict(lambda:dict(calls=0,rows=0,cpu_inclusive_s=0.,cuda_span_ms=0.))
        for name,start,end,wall,rows in events:
            item=components[name];item['calls']+=1;item['rows']+=rows
            item['cpu_inclusive_s']+=wall;item['cuda_span_ms']+=start.elapsed_time(end)
        from torch._dynamo.utils import compilation_time_metrics
        timings.append(dict(update=index,collection_s=collection,learning_s=learning,
            total_s=collection+learning,measured=args.warmup<=index<args.warmup+args.updates,
            profiled=active,components=dict(components),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(args.gpu),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(args.gpu),
            external_force_scale=float(self.env.external_force_scale),
            applied_ee_force_max_N=float(self.env.ee_force_ext_world.norm(dim=-1).max()),
            compilation={k:list(v) for k,v in compilation_time_metrics.items()}))
        (args.output/'timings.json').write_text(json.dumps(timings,indent=2))
        result=original_log(self,iteration,total,metrics,collection,learning,*rest)
        events.clear();active=not args.no_profile and len(timings)==args.warmup+args.updates
        if active:
            profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA])
            profiler.start()
        return result
    B1Z1PACTRunner._log=log
    sys.argv=[str(root/'legged_gym/scripts/train.py'),'--task=b1z1_pact',f'--seed={args.seed}',
        f'--gpu={args.gpu}','--headless',f'--num_envs={args.num_envs}',
        f'--max_iterations={args.warmup+args.updates+1}',f'--pact_output_dir={args.output/"run"}']
    runpy.run_path(sys.argv[0],run_name='__main__')


if __name__=='__main__':main()
