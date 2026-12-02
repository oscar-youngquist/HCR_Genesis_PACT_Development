"""Frozen-checkpoint compatibility smoke, NOT a simulator or SPH replay test."""
import argparse
import json
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--tcn-source', type=Path, required=True)
    p.add_argument('--properties', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    sys.path.insert(0, str(a.tcn_source.resolve()))
    import numpy as np
    import torch
    from liquid_tcn.inference import load_export
    torch.set_num_threads(2)
    plan = json.loads((a.experiment/'experiment.json').read_text())
    properties = torch.tensor(np.load(a.properties)['properties'][:1], device=a.device)
    results = []
    for entry in plan['model_selection']['checkpoints']:
        start = time.perf_counter()
        cache = load_export(a.experiment/'models'/entry['checkpoint'], 1, a.device)
        cache.set_properties(properties)
        motion = torch.zeros(1, 15, device=a.device)
        motion[:, 2] = -9.81
        # Real-history warmup, deliberately no synthetic startup backfill.
        with torch.inference_mode():
            for _ in range(cache.model.config.receptive_field + 3):
                output, valid = cache.step(motion, return_all=True)
            assert valid.all() and torch.isfinite(output).all()
            first = output.clone()
            cache.reset()
            for _ in range(cache.model.config.receptive_field + 3):
                output, valid = cache.step(motion, return_all=True)
            torch.testing.assert_close(first, output, rtol=0, atol=0)
        assert all(not x.requires_grad and x.grad is None for x in cache.model.parameters())
        results.append(dict(variant=entry['variant'], seed=entry['seed'],
            checkpoint_sha256=entry['sha256'], strict_load=True, reset_reproducible=True,
            finite_outputs=True, receptive_field=cache.model.config.receptive_field,
            elapsed_seconds=time.perf_counter()-start))
        print('MODEL_SMOKE_PASS', entry['checkpoint'], flush=True)
        del cache
    report = dict(status='passed', scope='model inference only; no simulated robot or SPH',
                  device=a.device, torch_version=torch.__version__, results=results)
    (a.experiment/'model_smoke.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
