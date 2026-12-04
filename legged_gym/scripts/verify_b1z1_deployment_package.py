#!/usr/bin/env python3
"""Verify an unpacked handoff using only torch, numpy and the standard library."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def verify(root, device='cpu'):
    torch.set_num_threads(1)
    for name, expected in json.loads((root/'SHA256SUMS.json').read_text()).items():
        with (root/name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
    model = torch.jit.load(str(root/'deployment.pt'), map_location=device).eval()
    core = torch.jit.load(str(root/'policy_traced.pt'), map_location=device).eval()
    with np.load(root/'golden_vectors.npz', allow_pickle=False) as data, torch.no_grad():
        t = lambda key: torch.from_numpy(data[key].copy()).to(device)
        outputs = model.step(t('obs'),t('history'),t('tracking'),t('reset'))
        for i, output in enumerate(outputs):
            torch.testing.assert_close(output,t('step_'+str(i)),atol=3e-5,rtol=3e-5)
        for i, output in enumerate(core(t('obs'),t('history'),t('tracking'))):
            torch.testing.assert_close(output,t('core_'+str(i)),atol=3e-5,rtol=3e-5)
        for n in (1,4):
            h,f,a = model.initial_state(n)
            obs = model.build_observation(torch.zeros(n,2,device=device),torch.zeros(n,3,device=device),
                model.q_default.expand(n,-1),torch.zeros(n,19,device=device),torch.zeros(n,device=device),
                a,torch.zeros(n,12,device=device),torch.zeros(n,6,device=device))
            result = model.step(obs,h,f,torch.ones(n,dtype=torch.bool,device=device))
            assert result[0].shape == (n,34) and torch.isfinite(result[0]).all()
        phase = model.advance_phase(torch.zeros(2,device=device),torch.tensor([False,True],device=device))
        torch.testing.assert_close(phase,torch.tensor([.02/.64,0.],device=device))
    assert not any(p.requires_grad for p in model.parameters())
    print(json.dumps({'status':'passed','device':device,'checks':['checksums','golden core/step outputs',
        'dynamic batches','reset histories','continuous standing clock','frozen parameters'],
        'robot_or_simulator_execution':False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    verify(args.package,args.device)
