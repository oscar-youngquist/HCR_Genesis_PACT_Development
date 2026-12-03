"""Inference-only production-batch benchmark with log-calibrated synthetic resets.

No simulator, PPO, or model updates. Wall timing includes production TCN
pre/postprocessing, cache reset prefill and a completion synchronization.
Reset identities/counts are synthetic; their mean comes from actual training
episode counts, not from the configured timeout alone.
"""
import argparse
import csv
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(count=len(values), mean_ms=float(values.mean()),
                std_ms=float(values.std(ddof=1)), median_ms=float(np.median(values)),
                p95_ms=float(np.quantile(values, .95)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend-repo', type=Path, required=True)
    p.add_argument('--training-run', type=Path, required=True)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--controls', type=int, default=400)
    p.add_argument('--warmup-controls', type=int, default=100)
    p.add_argument('--seed', type=int, default=123)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        p.error('Require CUDA_VISIBLE_DEVICES=1; internal cuda:0')
    if a.controls < 2 or a.warmup_controls < 1:
        p.error('Require at least two measured controls and positive warmup')
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(a.backend_repo.resolve()))
    from rsl_rl.liquid_surrogate import LiquidConfig, LiquidSurrogate
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    saved_path = a.training_run/'hard_pact_resolved_config.json'
    saved = json.loads(saved_path.read_text())
    env = saved['environment']['resolved']
    train = saved['training']['resolved']
    n = env['env']['num_envs']
    decimation = env['control']['decimation']
    physics_dt = env['sim']['dt']
    control_dt = physics_dt*decimation
    rollout = train['runner']['num_steps_per_env']
    events = EventAccumulator(str(a.training_run), size_guidance={'scalars': 0}).Reload()
    counts = events.Scalars('EpisodeDiagnostics/all/all_count')[-10:]
    intervals = {x.step: x.value for x in events.Scalars('EpisodeDiagnostics/reporting_iterations')}
    initial = {x.step: x.value for x in events.Scalars('EpisodeDiagnostics/excluded_initial_episodes_count')}
    assert len(counts) >= 2 and all(initial.get(x.step, 0) == 0 for x in counts)
    reset_total = sum(x.value for x in counts)
    control_total = sum(intervals[x.step]*rollout for x in counts)
    mean_resets = reset_total/control_total
    assert n == 4096 and decimation == 4 and abs(physics_dt-.005) < 1e-9
    config_fields = {f.name for f in fields(LiquidConfig)}
    # Generic saved-config writer also serializes the validate method's name.
    assert set(env['liquid'])-config_fields <= {'validate'}
    config = LiquidConfig(**{k:v for k,v in env['liquid'].items() if k in config_fields})
    config.bundle_path = str(a.backend_repo/'container_exports/go2_hardpact_finetune_tcn_bundle')
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    device = torch.device('cuda:0')
    gpu_before = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.used,utilization.gpu', '--format=csv'], text=True)
    processes_before = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv'], text=True)
    surrogate = LiquidSurrogate(config, n, device, physics_dt, control_dt, a.seed)
    surrogate.begin_iteration(config.warmup_iterations+config.ramp_iterations)
    data = np.load(a.motion)
    q = torch.as_tensor(data['quaternion_wxyz'][:, 0, [1, 2, 3, 0]], device=device)
    v = torch.as_tensor(data['velocity_world'][:, 0], device=device)
    assert q.shape[0] == v.shape[0] and torch.isfinite(q).all() and torch.isfinite(v).all()
    length = q.shape[0]
    rng = np.random.default_rng(a.seed)
    offsets = torch.as_tensor(rng.integers(length, size=n), device=device)
    all_ids = torch.arange(n, device=device)
    # Allocation, initial all-environment reset and kernel warmup are excluded.
    surrogate.reset(all_ids, q[offsets], v[offsets])
    samples = []
    init_end = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for control in range(a.warmup_controls+a.controls):
            count = min(n, int(rng.poisson(mean_resets)))
            ids = torch.as_tensor(rng.choice(n, size=count, replace=False), device=device)
            for substep in range(decimation):
                index = (offsets + decimation*control + substep) % length
                current_q, current_v = q[index], v[index]
                next_v = v[(index+1) % length]
                reset_q, reset_v = current_q[ids], next_v[ids]
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                surrogate.step(current_q, current_v)
                if substep == decimation-1:
                    surrogate.complete_control(next_v)
                    surrogate.reset(ids, reset_q, reset_v)
                torch.cuda.synchronize(device)
                elapsed = 1000*(time.perf_counter()-start)
                if control >= a.warmup_controls:
                    samples.append(dict(control=control-a.warmup_controls, substep=substep,
                        reset_count=count if substep == decimation-1 else 0, wall_ms=elapsed))
            if control in (a.warmup_controls-1, a.warmup_controls+a.controls-1):
                print(f'Completed {control+1} control intervals', flush=True)
    assert all(not p.requires_grad and p.grad is None for p in surrogate.cache.model.parameters())
    assert torch.isfinite(surrogate.last_output).all() and torch.isfinite(surrogate.last_wrench).all()
    step_times = [x['wall_ms'] for x in samples]
    control_times = np.array(step_times).reshape(-1, decimation).sum(1)
    report = dict(status='passed', scope='standalone production-code microbenchmark, not in-simulator RL timing',
        primary_measurement='synchronized host wall ms per 4096-env 200-Hz TCN update; reset and control bookkeeping charged to every fourth update',
        includes=['motion construction/normalization', 'cached forward', 'validity/gain/frame postprocessing',
                  'control-rate acceleration bookkeeping', 'property resampling and batched cache prefill on resets', 'completion synchronization'],
        excludes=['simulator/robot reset', 'policy/QP/PPO', 'simulator state acquisition', 'input staging',
                  'initialization/all-env startup reset', 'warmup', 'steady-state RL contention'],
        reset_assumption='Poisson counts and uniform unique IDs at control boundaries, calibrated to recorded aggregate resets; not an observed burst trace',
        environments=n, physics_dt=physics_dt, control_dt=control_dt, decimation=decimation,
        controls=a.controls, warmup_controls=a.warmup_controls,
        primary=stats(step_times), per_control=stats(control_times),
        non_reset_updates=stats([x['wall_ms'] for x in samples if x['reset_count']==0]),
        reset_updates=stats([x['wall_ms'] for x in samples if x['reset_count']>0]),
        reset_calibration=dict(training_run=str(a.training_run), mean_per_control=mean_resets,
            source_iterations=[x.step for x in counts], counts=[x.value for x in counts],
            reporting_iterations=[intervals[x.step] for x in counts], rollout_steps=rollout,
            realized_resets=sum(x['reset_count'] for x in samples)),
        gpu=torch.cuda.get_device_name(device), physical_gpu=1, torch_version=torch.__version__,
        cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(), cpu_threads=torch.get_num_threads(),
        cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
        gpu_before=gpu_before, processes_before=processes_before,
        tcn_contract=surrogate.contract(), model_config=vars(surrogate.cache.model.config),
        hashes={str(path): digest(path) for path in (saved_path, a.motion, Path(__file__),
            a.backend_repo/'rsl_rl/liquid_surrogate.py', a.backend_repo/'rsl_rl/liquid_tcn_reset.py')},
        backend_commit=subprocess.check_output(['git','-C',str(a.backend_repo),'rev-parse','HEAD'],text=True).strip(),
        command=[sys.executable, *sys.argv], elapsed_after_init_s=time.perf_counter()-init_end)
    with (a.output/'samples.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
    (a.output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key:report[key] for key in ('primary','per_control','reset_calibration','peak_torch_allocated_bytes')},indent=2),flush=True)


if __name__ == '__main__':
    main()
