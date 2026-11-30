"""Run from a clean bundle extraction, without the training-source checkout."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch


def verify(root, device='cpu'):
    root=Path(root).resolve();sys.path.insert(0,str(root/'src'))
    import liquid_tcn
    from liquid_tcn.inference import load_export
    assert Path(liquid_tcn.__file__).resolve().is_relative_to(root)
    torch.set_num_threads(1)
    cache=load_export(root/'model.pt',environments=2,device=device)
    properties=torch.as_tensor(np.load(root/'properties.npz')['properties'][:2],dtype=torch.float32,device=device)
    motion=torch.zeros(2,15,device=device);motion[:,2]=-9.81;motion[:,3]=.2;motion[:,8]=.1
    cache.set_properties(properties);cache.initialize_reset(motion)
    with torch.inference_mode():
        output,valid=cache.step(motion)
        r=cache.model.config.receptive_field
        ordinary=cache.model(cache.norm.normalize('motion',motion[:,None].expand(-1,r,-1)),
                             cache.norm.normalize('properties',properties))
        expected=cache.norm.denormalize('targets',ordinary[:,-1]).flatten(1)[:,:12]
        torch.testing.assert_close(output,expected,rtol=5e-4,atol=5e-4)
    assert valid.all() and torch.isfinite(output).all()
    assert all(not p.requires_grad and p.grad is None for p in cache.model.parameters())
    report=dict(status='passed',clean_extraction=True,source='bundled src/liquid_tcn',
        output_shape=list(output.shape),all_valid=True,finite=True,cached_batched_agreement=True,
        torch_version=torch.__version__,device=device)
    print(json.dumps(report));return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',default=str(Path(__file__).resolve().parent));p.add_argument('--device',default='cpu')
    args=p.parse_args();verify(args.bundle,args.device)
