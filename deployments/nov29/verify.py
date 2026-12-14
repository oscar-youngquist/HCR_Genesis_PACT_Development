"""Standalone CPU conformance checks, runnable outside the training repository."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch


def main():
    root=Path(sys.argv[1])
    for name,expected in json.loads((root/'SHA256.json').read_text()).items():
        h=hashlib.sha256()
        with (root/name).open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        assert h.hexdigest()==expected,name
    m=torch.jit.load(str(root/'policy.pt')).eval()
    n=np.load(root/'neural_vectors.npz')
    with torch.no_grad():
        for b in (1,8):
            get=lambda k:torch.from_numpy(n[f'b{b}_{k}'])
            action,z,ex=m(get('obs'),get('history'))
            for actual,name in zip((action,z,ex),('action','latent','explicit')):
                torch.testing.assert_close(actual,get(name),atol=2e-6,rtol=2e-6)
            for actual,name in zip(m.physics(z,ex,get('previous_executed_total_nm'),get('current_nominal_total_nm')),('grf_yaw_n','wrench_yaw_raw','wrench_yaw_qp')):
                torch.testing.assert_close(actual,get(name),atol=2e-6,rtol=2e-6)
    v=np.load(root/'qp_vectors.npz')
    reports={}
    for stage in ('primary','recovery'):
        get=lambda k:v[stage+'_'+k]
        z=get('selected_z');mask=get('selected_valid')
        residual=np.maximum(np.einsum('bij,bj->bi',get('G'),z)-get('h'),0).max(-1)
        assert np.all(residual[mask]<=.0011)
        cost=.5*np.einsum('bi,bij,bj->b',z,get('Q'),z)+np.sum(get('p')*z,axis=-1)
        np.testing.assert_allclose(cost[mask],get('selected_objective')[mask],rtol=2e-4,atol=2e-3)
        np.testing.assert_allclose(get('G'),get('physical_G')*get('variable_scale')/get('inequality_row_scale')[...,None],rtol=2e-6,atol=2e-6)
        reports[stage]=dict(rows=int(mask.sum()),max_normalized_violation=float(residual[mask].max()))
    x=np.concatenate((v['output_tau_safe'],v['output_force_world'].reshape(4,12)),axis=-1)
    acceleration=np.einsum('bij,bj->bi',v['primary_acceleration_map'],x)+v['primary_acceleration_offset']
    # Extreme out-of-limit recovery has large cancelling dot products. Use a
    # forward rounding-error bound, not a relative tolerance on the small sum.
    magnitude=np.einsum('bij,bj->bi',np.abs(v['primary_acceleration_map']),np.abs(x))+np.abs(v['primary_acceleration_offset'])
    bound=32*np.finfo(np.float32).eps*magnitude+1e-5
    assert np.all(np.abs(acceleration-v['output_qdd'])<=bound)
    print(json.dumps(dict(verified=True,certificates=reports)))


if __name__=='__main__':main()
