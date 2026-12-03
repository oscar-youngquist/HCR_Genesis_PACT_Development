"""Episode-level replay plots; training seeds are shown, not significance tests."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(root):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((root/'summaries.json').read_text())
    variants=('supervised','short','long','full')
    keys=('normalized_all_head_mse','duration_s','force','moment')
    labels=('All-head normalized MSE','Episode duration [s]','Force vector RMSE [N]','Moment vector RMSE [Nm]')
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    grouped=[]
    for i,var in enumerate(variants):
        for seed in (1,2,3):
            selected=[r for r in data if r['variant']==var and r['training_seed']==seed]
            row=dict(variant=var,training_seed=seed,episodes=len(selected))
            for ax,key,label in zip(axes.flat,keys,labels):
                values=[]
                for r in selected:
                    value=(np.linalg.norm(r['head_errors'][key]['rmse']) if r['head_errors'][key]['rmse'] is not None else None) if key in ('force','moment') else r.get(key)
                    if value is not None:values.append(value)
                row[key]=dict(valid_episodes=len(values),mean=float(np.mean(values)) if values else None,
                              std=float(np.std(values)) if values else None)
                if values:
                    ax.scatter(np.full(len(values),i+(seed-2)*.15),values,s=14,alpha=.4,color=f'C{seed-1}')
                    ax.scatter(i+(seed-2)*.15,np.mean(values),s=50,marker='_',color=f'C{seed-1}')
                ax.set_ylabel(label);ax.set_xticks(range(4),variants,rotation=15)
            grouped.append(row)
    fig.suptitle('Episode results; colors = TCN training seeds 1/2/3; bars = episode means')
    fig.tight_layout();fig.savefig(root/'replay_comparison.png',dpi=180);plt.close(fig)
    (root/'grouped.json').write_text(json.dumps(grouped,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
