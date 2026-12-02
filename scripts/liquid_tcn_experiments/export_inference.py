"""Export selected trusted checkpoints without optimizer/RNG NumPy dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.experiment/'experiment.json').read_text())
    reports=[]
    for entry in manifest['model_selection']['checkpoints']:
        source=a.experiment/'models'/entry['checkpoint']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Selected source checkpoint changed')
        saved=torch.load(source,map_location='cpu',weights_only=False)
        output=source.with_name('inference.pt')
        artifact=dict(model=saved['model'],model_config=plain(saved['model_config']),
            normalization=plain(saved['normalization']),source_sha256=entry['sha256'])
        if output.exists():
            old=torch.load(output,map_location='cpu',weights_only=True)
            assert old['source_sha256']==entry['sha256']
        else:
            torch.save(artifact,output)
        loaded=torch.load(output,map_location='cpu',weights_only=True)
        assert loaded['model_config']==artifact['model_config']
        assert loaded['normalization']==artifact['normalization']
        assert loaded['model'].keys()==saved['model'].keys()
        for key,value in saved['model'].items():
            torch.testing.assert_close(loaded['model'][key],value,rtol=0,atol=0)
        reports.append(dict(source=str(source),source_sha256=entry['sha256'],
            export=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            exact_weight_parity=True,normalization_unchanged=True))
    (a.experiment/'inference_exports.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
