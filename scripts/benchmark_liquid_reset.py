"""Bounded frozen-TCN reset microbenchmark; no simulator or training."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from rsl_rl.liquid_surrogate import LiquidConfig, LiquidSurrogate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int, default=4096)
    parser.add_argument('--reset-counts', type=int, nargs='+', default=[4, 16, 64])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--output', type=Path, help='Optional JSON metrics file (not a terminal transcript)')
    args = parser.parse_args()
    if min(args.num_envs, args.repeats, args.chunk_size, *args.reset_counts) < 1 or args.warmup < 0:
        parser.error('Counts must be positive; warmup must be nonnegative')
    if max(args.reset_counts) > args.num_envs:
        parser.error('Reset count exceeds environment count')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    root = Path(__file__).resolve().parents[1]
    output = dict(settings={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}, torch_version=torch.__version__,
                  cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                  matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                  measurement='wall-clock synchronized reset only; warmed; no simulation/PPO', results=[])
    if cuda:
        output['gpu'] = torch.cuda.get_device_name(device)
    for fast in (False, True):
        x = LiquidSurrogate(LiquidConfig(bundle_path=str(root/'container_exports/go2_hardpact_finetune_tcn_bundle')),
                            args.num_envs, device, .005, .02, fast_reset=fast, reset_chunk_size=args.chunk_size)
        x.begin_iteration(3500)
        q = torch.zeros(args.num_envs, 4, device=device); q[:, 3] = 1
        v = torch.zeros(args.num_envs, 6, device=device); v[:, 0] = .2
        ids = torch.arange(args.num_envs, device=device)
        x.reset(ids, q, v)
        for count in args.reset_counts:
            rows = ids[:count]
            for _ in range(args.warmup):
                x.reset(rows, q[:count], v[:count])
            sync()
            if cuda:
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            times = []
            for _ in range(args.repeats):
                sync(); start = time.perf_counter()
                x.reset(rows, q[:count], v[:count])
                sync(); times.append(1000*(time.perf_counter()-start))
            row = dict(backend='batched' if fast else 'sequential', reset_count=count,
                       median_ms=statistics.median(times), samples_ms=times)
            if cuda:
                row.update(torch_baseline_bytes=base, torch_peak_bytes=torch.cuda.max_memory_allocated(device),
                           torch_reset_extra_peak_bytes=torch.cuda.max_memory_allocated(device)-base)
            output['results'].append(row)
        del x
        if cuda:
            import gc
            gc.collect(); torch.cuda.empty_cache()
    document = json.dumps(output, indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document)
    print(document)


if __name__ == '__main__':
    main()
