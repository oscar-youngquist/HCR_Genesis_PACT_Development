"""Observe, without changing control, motor-envelope clipping during frozen replay.

Compare the applied effort with constant-limit clipping to isolate the incremental
speed-dependent effect. Count pre-step physics samples, excluding terminal batch
padding. Passive native joint losses are not motor-command saturation.
"""
import argparse
import ast
import json
from pathlib import Path
import tarfile
import numpy as np
from sysid.config import load_config, file_digest
from sysid.data import load_split, write_json
from sysid.offline_experiment import source_audit
from sysid.offline_replay import replay_recordings, recording_windows, window_metrics
from sysid.simulation_settings import CASES
from sysid.adapters.isaaclab import IsaacLabBackend, pd_effort


def torque_components(q, dq, command, bias, limit, speed):
    requested = command['kp'] * (command['q_des'] - (q-bias)) + command['kd'] * (command['dq_des']-dq) + command['tau_ff']
    constant = np.clip(requested, -limit, limit)
    applied = pd_effort(q, dq, command, bias, limit, speed)
    return requested, constant, applied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, help='Original physics comparison plan (immutable input paths/hashes)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    # Validate all original inputs, independently audit today's source. The old
    # training-code ledger is intentionally not reused: no training code runs.
    for item in plan['inputs'].values():
        assert file_digest(item['path']) == item['sha256'], item['path']
    fit = json.loads(Path(plan['inputs']['fit']['path']).read_text())
    c = load_config(plan['inputs']['config']['path'])
    manifest = plan['inputs']['manifest']['path']
    m = json.loads(Path(manifest).read_text())
    assert c == fit['provenance']['config'] and m == fit['provenance']['manifest']
    assert plan['parameters'] == fit['best']['parameters'] and fit['best']['generation'] == 85
    ledger, patch = source_audit(fit, plan['inputs']['fit_source']['path'])
    # Assert that instrumentation observes exactly the original fitting envelope.
    def function_tree(source):
        return ast.dump(next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'pd_effort'))
    with tarfile.open(plan['inputs']['fit_source']['path']) as archive:
        original = archive.extractfile('sysid/adapters/isaaclab.py').read().decode()
    assert function_tree(original) == function_tree(Path('sysid/adapters/isaaclab.py').read_text())
    records, splits = [], []
    for split in ('fit', 'validation'):
        _, rr = load_split(manifest, c, split)
        records.extend(r.canonical(c) for r in rr)
        splits.extend([split]*len(rr))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/'source_changes.diff').write_text(patch)
    dt = CASES['A'].physics_dt
    windows = [recording_windows(r) for r in records]
    lengths = np.array([int(np.ceil((r.arrays['state_t'][-1]-r.arrays['state_t'][0])/dt)) for r in records])
    starts = np.array([r.arrays['state_t'][0] for r in records])
    # Each accumulator is trial x joint. Use float64 sums and 1e-6 Nm tolerance
    # to distinguish true clipping from floating-point roundoff.
    shape = (len(records), len(c['joint_names']))
    accum = {w: {k: np.zeros(shape) for k in ('samples','speed_hits','constant_hits','total_hits','delta_abs','delta_sq','delta_max','requested_max','applied_max','speed_max')} for w in ('full','active')}
    any_hits = {w: np.zeros(len(records)) for w in accum}

    class ObservedBackend(IsaacLabBackend):
        step_index = 0

        def step_tensor(self, command, bias):
            q, dq = self.state()
            cmd = {k: v.detach().cpu().numpy() for k,v in command.items()}
            requested, constant, applied = torque_components(q, dq, cmd, bias.detach().cpu().numpy(), self.limit.cpu().numpy(), self.speed.cpu().numpy())
            delta = np.abs(applied-constant)
            speed_hits = delta > 1e-6
            t = starts + self.step_index*dt
            for w, a in accum.items():
                valid = self.step_index < lengths
                if w == 'active':
                    valid &= np.array([lo <= ti <= hi for ti,(lo,hi) in zip(t,[x['active'] for x in windows])])
                mask = np.broadcast_to(valid[:,None], shape)
                a['samples'] += mask
                for key, value in [('speed_hits',speed_hits), ('constant_hits',np.abs(requested-constant)>1e-6), ('total_hits',np.abs(requested-applied)>1e-6), ('delta_abs',delta), ('delta_sq',delta**2)]:
                    a[key] += np.where(mask,value,0)
                for key,value in [('delta_max',delta),('requested_max',np.abs(requested)),('applied_max',np.abs(applied)),('speed_max',np.abs(dq))]:
                    a[key] = np.maximum(a[key], np.where(mask,value,0))
                any_hits[w] += valid & speed_hits.any(axis=1)
            self.step_index += 1
            # Original implementation remains sole writer of motor effort.
            super().step_tensor(command,bias)

    backend = ObservedBackend(c, capacity=len(records), device=args.device, simulation=CASES['A'])
    from sysid.optim import provenance
    current = provenance(c,m)
    for key,value in fit['provenance'].items():
        if key != 'files':
            assert current[key] == value, key
    write_json(out/'provenance.json',dict(inputs=plan['inputs'], source_ledger=ledger, runtime=current, simulation=backend.audit, script_sha256=file_digest(__file__), parameters=plan['parameters'], test_data_used=False, tolerance_Nm=1e-6))
    tr = replay_recordings(backend,c,records,plan['parameters'],lambda i,n: print(f'Replay {i}/{n}',flush=True))
    rows=[]
    for i,(r,trajectory,split) in enumerate(zip(records,tr,splits)):
        rows.append(dict(split=split,session=r.meta['session_id'],trial=r.meta['trial_id'],mode=r.meta['excitation_mode'],metrics=window_metrics(r,trajectory,windows[i]['full']),clipping={w:dict(**{k:v[i].tolist() for k,v in a.items()},any_joint_steps=float(any_hits[w][i])) for w,a in accum.items()}))
    write_json(out/'results.json',dict(joint_names=c['joint_names'],dt=dt,rows=rows,active_window_note='Approximate collection phase origin; full-recording statistics do not depend on phase labels.'))
    for w,a in accum.items():
        print(w, 'joint samples',a['samples'].sum(),'speed hits',a['speed_hits'].sum(),'constant hits',a['constant_hits'].sum(),'max speed effect Nm',a['delta_max'].max(),flush=True)
    backend.close()


if __name__ == '__main__':
    main()
