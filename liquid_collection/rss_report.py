"""Offline chunk verification, per-episode CSV and collision-safe shard merge."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .rss_scenarios import atomic_json
from .rss_storage import durable_chunks,recoverable_episodes,verified


def chunks(path,partial=False):
    yield from durable_chunks(path,partial)


def summarize(output, inputs=None):
    output=Path(output);rows=[];provenance=set();seen=set()
    for source in (inputs or [output]):
        for cohort in sorted(p for p in Path(source).iterdir() if p.is_dir()):
            partial=(cohort/'recovered.json').exists()
            marker=cohort/('recovered.json' if partial else 'complete.json')
            if not marker.exists():continue
            complete=json.loads(marker.read_text())
            # An interruption may precede the first durable control flush.
            # There is no retained episode whose streams/provenance can be read.
            if partial and not complete['episode_ids']:continue
            metadata=json.loads((cohort/'metadata.json').read_text())
            if 'experiment_yaml_sha256' in metadata:
                from .rss_scenarios import sha
                from .rss_experiment import load_experiment,experiment_hash
                relative=metadata.get('experiment_yaml_file','experiment.yaml')
                if relative not in ('experiment.yaml','../experiment.yaml'):raise ValueError('Invalid experiment archive path')
                config=cohort/relative
                if sha(config)!=metadata['experiment_yaml_sha256'] or experiment_hash(load_experiment(config))!=metadata['evaluation_settings']['experiment_sha256']:
                    raise ValueError('Corrupt/incompatible experiment YAML')
            from .rss_scenarios import resolve_source_record
            sources=resolve_source_record(metadata['source_contract'],cohort.parent)
            provenance.add((metadata['checkpoint_sha256'],metadata['manifest_sha256'],metadata['approach'],
                            json.dumps(metadata.get('evaluation_settings'),sort_keys=True),
                            json.dumps(sources,sort_keys=True),metadata['version']))
            stats={}
            if not partial and not all(verified(cohort/k) for k in ('physics','control')):raise ValueError('Incomplete streams')
            if not set(complete['episode_ids'])<=set(recoverable_episodes(cohort,metadata['effective_environment']['control']['decimation'])):
                raise ValueError('Missing terminal physics/control data')
            dt=metadata['effective_environment']['sim']['dt']*metadata['effective_environment']['control']['decimation']
            for original_block in chunks(cohort/'control',partial):
                for eid in np.unique(original_block['episode_id']):
                    if eid<0 or int(eid) not in complete['episode_ids']:continue
                    selection=original_block['episode_id']==eid
                    block={k:v[selection][:,None] for k,v in original_block.items()};slot=0
                    s=stats.setdefault(int(eid),dict(samples=0,failed=0,timeout=0,tracking_square=np.zeros(3),
                        tracking_count=np.zeros(3,dtype=np.int64),roll_square=0.,pitch_square=0.,roll_count=0,pitch_count=0,
                        violation_count=0,contact=0,robot_contact=0,tank_contact=0,roll=0,pitch=0,low_height=0,high_height=0,nonfailure_resets=0,invalid=0,boundary=0,assigned_samples=0))
                    valid=block['valid_episode'][:,slot]
                    v=block['velocity_body_m_s'][:,slot];w=block['omega_body_rad_s'][:,slot]
                    measured=np.column_stack((v[:,:2],w[:,2]));error=measured-block['command'][:,slot]
                    s['samples']+=int(valid.sum())
                    s['invalid']+=int((block['numerical_invalid'][:,slot]&valid).sum())
                    s['boundary']+=int((block['boundary_censored'][:,slot]&valid).sum())
                    s['assigned_samples']+=int((block['assigned_terrain_exposure'][:,slot]&valid).sum())
                    finite=valid[:,None]&np.isfinite(error)
                    s['tracking_square']+=np.where(finite,error,0.).__pow__(2).sum(0)
                    s['tracking_count']+=finite.sum(0)
                    rpy=block['rpy_rad'][:,slot]
                    for axis,name in enumerate(('roll','pitch')):
                        good=valid&np.isfinite(rpy[:,axis])
                        s[name+'_square']+=(rpy[good,axis]**2).sum();s[name+'_count']+=int(good.sum())
                    terminal=block['failure'][:,slot]&valid
                    s['failed']+=int(terminal.sum());s['timeout']+=int((block['timeout'][:,slot]&valid).sum())
                    if 'nonfailure_reset' in block:s['nonfailure_resets']+=int((block['nonfailure_reset'][:,slot]&valid).sum())
                    for name,key in [('contact','failure_contact'),('robot_contact','failure_robot_contact'),('tank_contact','failure_tank_contact'),('roll','failure_roll'),('pitch','failure_pitch'),('low_height','failure_low_height'),('high_height','failure_high_height')]:
                        s[name]+=int((terminal & block[key][:,slot]).sum())
                    s['violation_count']+=int(block['torque_violation'][:,slot][valid].sum())
            for eid,s in stats.items():
                if eid in seen:raise ValueError(f'Duplicate episode ID across shards: {eid}')
                seen.add(eid)
                rmse=[float(np.sqrt(s['tracking_square'][i]/n)) if n else None for i,n in enumerate(s['tracking_count'])]
                # Invalid trajectories are retained in denominators/outcomes;
                # do not report their finite prefix as a successful low error.
                if s['invalid']:rmse=[None,None,None]
                rows.append(dict(episode_id=eid,cohort=metadata['cohort']['cohort_id'],approach=metadata['approach'],
                    samples=s['samples'],exposure_s=s['samples']*dt,assigned_terrain_exposure_s=s['assigned_samples']*dt,
                    failures=s['failed'],timeouts=s['timeout'],numerical_invalid=s['invalid'],boundary_censored=s['boundary'],
                    nonfailure_resets=s['nonfailure_resets'],vx_rmse=rmse[0],vy_rmse=rmse[1],yaw_rmse=rmse[2],
                    vx_valid_count=int(s['tracking_count'][0]),vy_valid_count=int(s['tracking_count'][1]),yaw_valid_count=int(s['tracking_count'][2]),
                    roll_rms=float(np.sqrt(s['roll_square']/s['roll_count'])) if s['roll_count'] else None,
                    pitch_rms=float(np.sqrt(s['pitch_square']/s['pitch_count'])) if s['pitch_count'] else None,
                    torque_violation_coordinates=s['violation_count'],contact_failures=s['contact'],roll_failures=s['roll'],
                    pitch_failures=s['pitch'],low_height_failures=s['low_height'],high_height_failures=s['high_height'],
                    robot_contact_failures=s['robot_contact'],tank_contact_failures=s['tank_contact'],source=str(cohort)))
            if set(stats)!=set(complete['episode_ids']):raise ValueError('Episode accounting mismatch')
    if len(provenance)>1:raise ValueError('Cannot merge differing policy/scenario provenance')
    output.mkdir(parents=True,exist_ok=True)
    rows.sort(key=lambda x:x['episode_id'])
    atomic_json(output/'episodes.json',rows)
    if rows:
        with (output/'episodes.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(output/'summary.json',dict(completed_episodes=len(rows),failures=sum(r['failures'] for r in rows),
        timeouts=sum(r['timeouts'] for r in rows),exposure_s=sum(r['exposure_s'] for r in rows),
        numerical_invalid=sum(r['numerical_invalid'] for r in rows),boundary_censored=sum(r['boundary_censored'] for r in rows),
        overlapping_reasons=True,provenance=[list(p) for p in provenance],
        limitations='Intervals ending in terminal states retained; no reset-crossing derivative is recorded. Shards may be partial.'))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('inputs',nargs='+',type=Path)
    a=p.parse_args();summarize(a.output,a.inputs)
