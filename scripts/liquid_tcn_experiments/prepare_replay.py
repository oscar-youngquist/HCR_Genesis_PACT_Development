"""Pin verified SPH scenarios for matched model-specific closed-loop episodes."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from liquid_collection.storage import verified_complete
from scripts.liquid_tcn_experiments.replay_common import payload_properties, sha, atomic_json, VERSION


def prepare(attempt, output):
    attempt=Path(attempt).resolve();output=Path(output)
    if not verified_complete(attempt):raise ValueError('Incomplete source episode cannot define campaign scenario')
    props=payload_properties(attempt)
    job=json.loads((attempt/'job.json').read_text())
    identity=dict(version=VERSION,attempt=str(attempt),seed=job['selected']['seed'],
        hashes={name:sha(attempt/name) for name in ('job.json','liquid.json','resolved.json','terrain.npz','result.json')})
    if output.exists():
        if json.loads((output/'scenario.json').read_text())!=identity:raise ValueError('Scenario identity changed')
        np.testing.assert_array_equal(np.load(output/'properties.npz')['properties'],props[None])
    else:
        output.mkdir(parents=True)
        np.savez_compressed(output/'properties.npz',properties=props[None])
        atomic_json(output/'scenario.json',identity)
    return identity


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--attempt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.attempt,a.output),indent=2))
