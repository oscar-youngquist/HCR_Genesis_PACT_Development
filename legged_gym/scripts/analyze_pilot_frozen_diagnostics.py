"""Plot/package recorded frozen diagnostics only; no torch or simulator required."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('frozen_analysis',ROOT/'legged_gym/utils/pilot_frozen_diagnostics.py')
diagnostics=importlib.util.module_from_spec(spec);spec.loader.exec_module(diagnostics)


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def stats(values):
    a=np.array([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,
                sd=float(a.std(ddof=1)) if len(a)>1 else None)


def number(row,key):
    return float(row[key]) if row.get(key) not in ('',None) else None


def matched_rows(rows):
    lookup={(r['condition'],r['trial_id'],r['seed'],r['axis'],r['window']):r for r in rows}
    result=[]
    for row in rows:
        if not row['condition'].startswith('pose') or row['condition'].endswith('unloaded'):continue
        control=row['condition'].rsplit('_',1)[0]+'_unloaded'
        other=lookup.get((control,row['trial_id'],row['seed'],row['axis'],row['window']))
        out={k:row[k] for k in ('condition','trial_id','seed','axis','window','axis_role','samples','failed')}
        out['control']=control
        for metric in ('measured_displacement_m','reference_displacement_m','base_displacement_m','base_yaw_drift_rad'):
            a=number(row,metric);b=number(other,metric) if other else None
            out['unloaded_adjusted_'+metric]=a-b if a is not None and b is not None else None
        out['matched_available']=other is not None
        result.append(out)
    return result


def collect_population(study):
    populations=[];exposure=[];validation=[];breakdowns=[];estimates=[]
    for directory in sorted(p for p in study.iterdir() if (p/'COMPLETE').exists()):
        meta=json.loads((directory/'metadata.json').read_text())
        trials=json.loads((directory/'episodes.json').read_text())
        parity=meta['inference_parity']['passed']
        assert meta['policy_hash_before']==meta['policy_hash_after']
        bundle=meta['bundle_verification']
        # A validated continuation has different weights from its archived source.
        assert bundle['matched'] or (bundle.get('verified_continuation',False) and
            meta.get('continuation',{}).get('source_sha256')==bundle['prior_checkpoint_sha256'])
        assert all(r['verified'] for r in meta['joint_readbacks'])
        count=0
        for trial in trials:
            path=directory/f"seed_{trial['seed']}"/trial['condition']/f"trial_{trial['trial_id']:04d}.npz"
            with np.load(path) as d:
                velocity=diagnostics.link_velocity_world(d)
                if 'ee_link_velocity_world' in d:
                    np.testing.assert_allclose(velocity,d['ee_link_velocity_world'],atol=2e-5,rtol=2e-5)
                # Keep original raw files untouched; supplement old COM aliases
                # with a traceable, exactly invertible coordinate conversion.
                supplement=study.parent/'report'/'link_velocity'/directory.name/path.relative_to(directory)
                supplement.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(supplement,time=d['time'],ee_link_velocity_world=velocity)
                valid=d['alive_for_metrics'].astype(bool)
                assert np.all(d['reference_advances']==1)
                np.testing.assert_allclose(d['applied_force_world'],d['force_start_world'],atol=1e-6,rtol=0)
                assert np.all(np.diff(d['time'])>0)
                for key in d.files:
                    if d[key].dtype.kind=='f':assert np.isfinite(d[key]).all(),(path,key)
                count+=1
                error=d['ee_task']-d['reference_task']
                q=d['base_quat_xyzw'];x,y,z,w=q.T;yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                world=np.stack((np.cos(yaw)*error[:,0]-np.sin(yaw)*error[:,1],
                    np.sin(yaw)*error[:,0]+np.cos(yaw)*error[:,1],error[:,2]),-1)
                population=dict(run=directory.name,condition=trial['condition'],trial_id=trial['trial_id'],seed=trial['seed'],
                    failed=trial['failed'],failure_reasons=';'.join(trial['failure_reasons']),
                    observed_seconds=trial['observed_seconds'],samples=int(valid.sum()),
                    world_ee_l1_m=float(np.abs(world[valid]).sum(-1).mean()) if valid.any() else None,
                    training_episode_world_ee_l1_m=float(np.abs(world).sum(-1).mean()),
                    task_ee_l1_m=float(np.abs(error[valid]).sum(-1).mean()) if valid.any() else None)
                for i,axis in enumerate('xyz'):
                    population[axis+'_reference_rmse_m']=float(np.sqrt(np.mean(error[valid,i]**2))) if valid.any() else None
                if 'prediction_ee_position' in d:
                    measured=d['explicit_labels_at_action'][:,3:6]/np.array(meta['prediction_scales']['ee_sphere_scale'])
                    estimated=d['prediction_ee_position']/np.array(meta['prediction_scales']['ee_sphere_scale'])
                    for i,name in enumerate(('radius_m','elevation_rad','azimuth_rad')):
                        population['estimator_'+name+'_bias']=float((estimated-measured)[valid,i].mean()) if valid.any() else None
                    windows=meta['evaluation_config']['windows'] if meta['diagnostic_mode']!='native' else {'episode':[0,d['time'][-1]]}
                    fields=[('ee_position',3,6,meta['prediction_scales']['ee_sphere_scale'],['radius_m','elevation_rad','azimuth_rad']),
                        ('ee_force',12,15,meta['prediction_scales']['ee_force'],['x_N','y_N','z_N']),
                        ('base_velocity',0,3,meta['prediction_scales']['base_velocity_scale'],['x_body_m_s','y_body_m_s','angular_z_body_rad_s']),
                        ('base_wrench',6,12,meta['prediction_scales']['base_wrench_scale'],['Fx_N','Fy_N','Fz_N','Mx_Nm','My_Nm','Mz_Nm'])]
                    for window,bounds in windows.items():
                        mask=valid&(d['interval_start']>=bounds[0])&(d['interval_start']<bounds[1])
                        for field,start,stop,scale,components in fields:
                            delta=(d['prediction_'+field]-d['explicit_labels_at_action'][:,start:stop])/np.asarray(scale)
                            for i,component in enumerate(components):
                                a=delta[mask,i]
                                estimates.append(dict(run=directory.name,condition=trial['condition'],trial_id=trial['trial_id'],
                                    seed=trial['seed'],window=window,field=field,component=component,count=len(a),
                                    bias=float(a.mean()) if len(a) else None,rmse=float(np.sqrt(np.mean(a*a))) if len(a) else None))
                populations.append(population)
                active=(np.linalg.norm(d['applied_force_world'],axis=-1)>.5)|(
                    np.linalg.norm(d['base_force_world'],axis=-1)>.5)|(
                    np.linalg.norm(d['base_moment_world'],axis=-1)>.1)
                released=np.maximum.accumulate(active)&~active
                for family in np.unique(d['interaction_family']):
                    for phase,selector in [('all',valid),('loaded',valid&active),('recovery',valid&released),('unloaded',valid&~active)]:
                        mask=selector&(d['interaction_family']==family)
                        breakdowns.append(dict(run=directory.name,condition=trial['condition'],trial_id=trial['trial_id'],
                            seed=trial['seed'],family=int(family),phase=phase,samples=int(mask.sum()),
                            duration_s=float(mask.sum()*meta['control_dt']),
                            world_ee_l1_m=float(np.abs(world[mask]).sum(-1).mean()) if mask.any() else None))
                f=d['reference_stage_force_task'];p=d['profile'][:,:6].reshape(-1,3,2)
                coef=np.take_along_axis(p,(f>0).astype(int)[...,None],axis=2)[...,0]
                eligible=(np.abs(f)>.5)&(coef>0)
                stages={'raw':d['reference_stage_raw_displacement']}
                for name,key in [('bounded','equilibrium_geometry'),('filtered','filtered_candidate'),('accepted','accepted_position')]:
                    stages[name]=d['reference_stage_'+key]-d['reference_stage_nominal_position']
                for group,mask in [('all',valid),('yielding_loaded',valid&eligible.any(-1))]:
                    for name,value in stages.items():
                        for axis in ('norm','x','y','z'):
                            m=mask if axis=='norm' or group=='all' else mask&eligible[:,'xyz'.index(axis)]
                            a=np.linalg.norm(value[m],axis=-1) if axis=='norm' else np.abs(value[m,'xyz'.index(axis)])
                            row=dict(run=directory.name,condition=trial['condition'],trial_id=trial['trial_id'],seed=trial['seed'],
                                group=group,stage=name,axis=axis,count=len(a),duration_s=len(a)*meta['control_dt'])
                            row.update(mean_m=float(a.mean()) if len(a) else None,p95_m=float(np.quantile(a,.95)) if len(a) else None,
                                maximum_m=float(a.max()) if len(a) else None)
                            for threshold in (.1,.15,.2,.25):row[f'fraction_ge{int(threshold*100)}cm']=float((a>=threshold).mean()) if len(a) else None
                            exposure.append(row)
        validation.append(dict(run=directory.name,trials=count,expected=len(trials),passed=True,
            inference_parity=parity,joint_readbacks_verified=True,unchanged_weights=True))
    return populations,exposure,validation,breakdowns,estimates


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prior',type=Path,help='Unloaded-control reference; continuation defaults to corrected pre-finetuning controls')
    p.add_argument('--baseline-study',type=Path,default=ROOT/'analysis/pilot_frozen_diagnostics/study')
    p.add_argument('--zip',action='store_true');args=p.parse_args()
    root=args.root.resolve();study=root/'study';out=root/'report';out.mkdir(exist_ok=True)
    metadata_path=study/'original_controls/metadata.json'
    current_metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    continuation=bool(current_metadata.get('continuation'))
    if args.prior is None:
        args.prior=args.baseline_study/'original_controls' if continuation else ROOT/'analysis/pilot_targeted_nov26/results'
    if args.zip and not (study/'COLLECTION_COMPLETE').exists():
        raise RuntimeError('Do not package an incomplete study as the final deliverable')
    population,exposure,validation,breakdowns,estimates=collect_population(study)
    write_csv(out/'per_trial_metrics.csv',population);write_csv(out/'offset_exposure.csv',exposure)
    write_csv(out/'family_phase_per_trial.csv',breakdowns)
    write_csv(out/'estimator_phase_metrics.csv',estimates)
    grouped={}
    for row in breakdowns:grouped.setdefault((row['run'],row['family'],row['phase']),[]).append(row)
    write_csv(out/'family_phase_summary.csv',[dict(run=k[0],family=k[1],phase=k[2],
        samples=sum(r['samples'] for r in rows),**stats([r['world_ee_l1_m'] for r in rows])) for k,rows in grouped.items()])
    (out/'validation.json').write_text(json.dumps(validation,indent=2,allow_nan=False))
    summaries=[]
    for run in sorted(set(r['run'] for r in population)):
        group=[r for r in population if r['run']==run]
        row=dict(run=run,trials=len(group),failures=sum(r['failed'] for r in group))
        for key in ('world_ee_l1_m','training_episode_world_ee_l1_m','task_ee_l1_m','x_reference_rmse_m','y_reference_rmse_m','z_reference_rmse_m'):
            row.update({key+'_'+k:v for k,v in stats([r[key] for r in group]).items()})
        summaries.append(row)
    write_csv(out/'summary.csv',summaries)
    checkpoint_comparison=[]
    if continuation:
        baseline=args.baseline_study.parent/'report/summary.csv'
        lookup={r['run']:r for r in read_csv(baseline)} if baseline.exists() else {}
        for row in summaries:
            previous=lookup.get(row['run'])
            if previous is None:continue
            record=dict(run=row['run'],trials_before=previous['trials'],trials_after=row['trials'],
                failures_before=previous['failures'],failures_after=row['failures'])
            for key in ('world_ee_l1_m_mean','x_reference_rmse_m_mean','y_reference_rmse_m_mean','z_reference_rmse_m_mean'):
                a,b=number(previous,key),row[key]
                record.update({key+'_before':a,key+'_after':b,key+'_change':b-a if a is not None and b is not None else None})
            record['interpretation']='Different native sampler distributions' if row['run'].startswith('native') else 'Same scripted protocol; different frozen checkpoints'
            checkpoint_comparison.append(record)
    write_csv(out/'checkpoint_summary_comparison.csv',checkpoint_comparison)
    paired=[]
    anchor=study/'native_sample_sample'/'episodes.json'
    if anchor.exists():
        lookup={(r['seed'],r['trial_id']):r for r in json.loads(anchor.read_text())}
        for directory in sorted(study.glob('native_*')):
            if not directory.is_dir() or not (directory/'COMPLETE').exists():continue
            for row in json.loads((directory/'episodes.json').read_text()):
                ref=lookup[(row['seed'],row['trial_id'])];record=dict(run=directory.name,seed=row['seed'],trial_id=row['trial_id'])
                for key in ('actual_initial_state','initial_profile','initial_commands'):
                    record[key+'_max_difference']=float(np.max(np.abs(np.asarray(row[key])-np.asarray(ref[key]))))
                record['initialization_matched']=all(record[k+'_max_difference']<1e-5 for k in ('actual_initial_state','initial_profile','initial_commands'))
                paired.append(record)
    write_csv(out/'native_initialization_pairing.csv',paired)
    comparison=[]
    controls=study/'original_controls'
    if (controls/'COMPLETE').exists():
        before=read_csv(args.prior/'per_axis.csv');after=read_csv(controls/'per_axis.csv')
        old={(r['condition'],r['trial_id'],r['axis'],r['window']):r for r in before}
        for row in after:
            if row['window']!='late_recovery':continue
            ref=old.get((row['condition'],row['trial_id'],row['axis'],row['window']))
            if ref is None:continue
            record={k:row[k] for k in ('condition','trial_id','axis')}
            for key in ('measured_displacement_m','nominal_mae_m','reference_rmse_m','base_displacement_m'):
                a,b=number(ref,key),number(row,key)
                record.update({key+'_before':a,key+'_after':b,key+'_change':b-a if a is not None and b is not None else None})
            comparison.append(record)
    write_csv(out/'original_controls_paired.csv',comparison)
    if comparison:
        prior=root/'prior_reference';prior.mkdir(exist_ok=True)
        write_csv(prior/'per_axis.csv',[r for r in before if r['condition'].endswith('unloaded')])
    adjusted=[]
    for directory in sorted(study.iterdir()):
        if (directory/'COMPLETE').exists() and directory.name.startswith('matrix'):
            rows=matched_rows(read_csv(directory/'per_axis.csv'))
            adjusted.extend(dict(run=directory.name,**r) for r in rows)
    write_csv(out/'unloaded_adjusted_responses.csv',adjusted)
    condition_summary=[]
    for directory in sorted(study.glob('matrix*')):
        if not (directory/'COMPLETE').exists():continue
        groups={}
        for row in read_csv(directory/'per_axis.csv'):
            groups.setdefault((row['condition'],row['axis'],row['window']),[]).append(row)
        for (condition,axis,window),rows in groups.items():
            record=dict(run=directory.name,condition=condition,axis=axis,window=window,trials=len(rows))
            for key in ('reference_rmse_m','measured_displacement_m','reference_displacement_m'):
                record.update({key+'_'+k:v for k,v in stats([number(r,key) for r in rows]).items()})
            condition_summary.append(record)
    write_csv(out/'condition_summary.csv',condition_summary)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    available={f.name for f in font_manager.fontManager.ttflist}
    font='Times New Roman' if 'Times New Roman' in available else 'DejaVu Serif'
    plt.rcParams.update({'font.family':font,'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42})
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.pdf'),bbox_inches='tight');fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
    if comparison:
        fig,axes=plt.subplots(1,2,figsize=(8,3))
        for i,profile in enumerate(('P1','P2','P3','P4')):
            group=[r for r in comparison if r['condition']==profile+'_unloaded']
            for j,(key,axis,title) in enumerate([('measured_displacement_m','z','Late EE Height Shift'),('base_displacement_m','x','Late Forward Base Drift')]):
                for n,label,color in [(0,'before','#777777'),(1,'after','#156f9a')]:
                    v=[r[key+'_'+label] for r in group if r['axis']==axis]
                    axes[j].bar(i+(n-.5)*.32,np.mean(v),width=.30,yerr=np.std(v,ddof=1),color=color,label=label if i==0 else None)
                axes[j].set(title=title,ylabel='Displacement (m)',xticks=range(4),xticklabels=['P1','P2','P3','P4']);axes[j].axhline(0,color='black',lw=.5)
        axes[0].legend();save(fig,'mechanics_controls')
    native=[r for r in summaries if r['run'].startswith('native')]
    if native:
        fig,ax=plt.subplots(figsize=(7,3));ax.bar(range(len(native)),[r['world_ee_l1_m_mean'] for r in native],
            yerr=[r['world_ee_l1_m_sd'] or 0 for r in native],color='#156f9a')
        ax.set(xticks=range(len(native)),xticklabels=[r['run'].replace('native_','') for r in native],ylabel='Episode Mean World EE L1 Error (m)')
        save(fig,'native_sampling')
    matrix=study/'matrix'
    if (matrix/'COMPLETE').exists():
        rows=read_csv(matrix/'per_axis.csv');fig,axes=plt.subplots(1,3,figsize=(10,3.5))
        names=sorted({r['condition'] for r in rows if not r['condition'].endswith('unloaded')})
        for axis,ax in zip('xyz',axes):
            for metric,label,color,shift in [('measured_displacement_m','Measured','#156f9a',-.16),('reference_displacement_m','Reference','#b84836',.16)]:
                groups=[[number(r,metric) for r in rows if r['condition']==n and r['axis']==axis and r['window']=='settled_plateau'] for n in names]
                ax.bar(np.arange(len(names))+shift,[stats(v)['mean'] for v in groups],
                       yerr=[stats(v)['sd'] or 0 for v in groups],width=.3,color=color,label=label)
            labels=[n.replace('pose','').replace('base','').replace('_','/') for n in names]
            ax.set(title=axis.upper(),xticks=range(len(names)),xticklabels=labels,ylabel='Baseline-Corrected Shift (m)');ax.tick_params(axis='x',rotation=90);ax.axhline(0,color='black',lw=.5)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.08),ncol=2);save(fig,'matrix_xyz')
        for pose in (0,1):
            fig,axes=plt.subplots(3,2,figsize=(8,6),sharex=True)
            for col,profile in enumerate(('X','Z')):
                condition=f'pose{pose}_base0_{profile}_p'+profile.lower()
                with np.load(matrix/'seed_0'/condition/'trial_0000.npz') as d:
                    valid=d['alive_for_metrics'].astype(bool)
                    for i,axis in enumerate('xyz'):
                        for key,label,color in [('nominal_task','Nominal','#777777'),('reference_task','Accepted','#b84836'),('ee_task','Measured','#156f9a')]:
                            axes[i,col].plot(d['time'][valid],d[key][valid,i],label=label,color=color,lw=1)
                        for event in (8,8.5,10.5,11):axes[i,col].axvline(event,color='#888888',lw=.5,ls=':')
                        axes[i,col].set_ylabel(axis+' (m)')
                    axes[0,col].set_title(condition);axes[-1,col].set_xlabel('Time (s)')
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.02),ncol=3);save(fig,f'pose{pose}_traces')
    findings=['# Frozen PILOT diagnostics','',
        'Each study uses one frozen checkpoint. Before/after tables compare the explicitly identified checkpoints; SD describes evaluation repetitions, not training-seed uncertainty.',
        'The archived prior evaluation is retained. Midpoint physics are independently read back from PhysX.',
        'Force response and reference tracking are distinct; unloaded-adjusted XYZ responses are exported separately.','',
        '## Completed comparisons']
    for r in summaries:
        findings.append(f"- {r['run']}: {r['trials']} trials, {r['failures']} failures; mean episode world EE L1 {r['world_ee_l1_m_mean']:.5f} m (sample SD {r['world_ee_l1_m_sd']}).")
    findings += ['', 'See original_controls_paired.csv for the matched unloaded controls, summary.csv for sampling comparisons,',
        'unloaded_adjusted_responses.csv for paired load effects, and offset_exposure.csv for directly observed reference exposure.',
        'Training-playback native histories and scripted-window statistics are not interchangeable.',
        'All original failures and failed infrastructure attempts are retained. No trained-performance improvement is claimed.',
        f'Plot font: {font}. Error bars on the control plot are sample SD across the three paired initializations.']
    if comparison:
        findings+=['','## Unloaded-Control Comparison']
        for profile in ('P1','P2','P3','P4'):
            group=[r for r in comparison if r['condition']==profile+'_unloaded' and r['axis']=='z']
            old=np.mean([r['measured_displacement_m_before'] for r in group]);new=np.mean([r['measured_displacement_m_after'] for r in group])
            findings.append(f'- {profile}: late vertical shift {old*100:.3f} -> {new*100:.3f} cm.')
        findings+=['Reference controls: '+str(args.prior)+'.',
            'These are checkpoint comparisons with matched midpoint mechanics.' if continuation else
            'These comparisons change joint mechanics; individual armature/damping/friction effects are not isolated.',
            'Unloaded results alone do not establish successful loaded tracking.']
    if checkpoint_comparison:
        findings+=['','## Before And After Fine-Tuning',
            'Signed changes below are after minus before; negative EE-error changes indicate smaller measured error.',
            'Native playback restores each checkpoint\'s own sampler and is not a controlled estimate of weight changes alone.']
        for row in checkpoint_comparison:
            delta=row['world_ee_l1_m_mean_change']
            delta_text='unavailable' if delta is None else f'{delta:.5f} m'
            findings.append(f"- {row['run']}: episode world EE L1 change {delta_text}; failures {row['failures_before']} -> {row['failures_after']}.")
    if paired:
        comparisons=[r for r in paired if r['run']!='native_sample_sample']
        matches=sum(r['initialization_matched'] for r in comparisons)
        findings+=['','## Native Initialization Audit',
            f'{matches}/{len(comparisons)} cross-mode trial pairs match recorded initial states, commands and profiles within 1e-5.',
            'Native sampling can diverge after behavior-dependent resets; mismatched rows are retained and identified in native_initialization_pairing.csv. These are not all exact scenario pairs.']
    decision=study/'decisions.json'
    if decision.exists():
        dec=json.loads(decision.read_text());findings+=['','## Sampling And Follow-Ups',
            'Predeclared material sampling difference: '+str(dec['material'])+'. '+dec['rule']+'.',
            'Long-hold selections: '+', '.join(dec.get('duration_selection',{}).get('conditions',[]))+'.',
            'Native non-joint environment follow-up triggered: '+str(dec.get('native_environment_check','pending'))+'.']
    findings+=['','## Loaded Tracking And Remaining Gap',
        'The following are settled-plateau X reference RMSEs, averaged within trials and then equally across the three initializations:']
    for row in condition_summary:
        if row['condition'] in ('pose0_base1_X_px','pose1_base0_X_px') and row['axis']=='x' and row['window']=='settled_plateau':
            findings.append(f"- {row['run']}, {row['condition']}: {100*row['reference_rmse_m_mean']:.2f} cm.")
    findings+=['Longer-hold and native-environment outcomes must be assessed from the numerical tables; no conclusion from an earlier checkpoint is carried forward.',
        'Scripted comparisons request paired initial states/commands/profiles, not identical subsequent trajectories. Native pairing is audited separately; action-noise draws are not shared.',
        'Force-estimator errors are exported at matching input timestamps. Their association with pose does not establish the cause of the tracking gap.',
        'Fall counts alone do not establish successful compliance; inspect protected deflection and loaded tracking separately.',
        'No individual joint-mechanics parameter, estimator, or policy mechanism has been causally isolated.',
        'Native-environment follow-ups change several non-joint settings together and are not exact physics-state pairs with the simplified environment.',
        'Long-hold/native-environment subsets have no newly collected unloaded counterparts; unavailable matched rows are flagged, not fabricated.']
    (out/'FINDINGS.md').write_text('\n'.join(findings)+'\n')
    (out/'data_dictionary.json').write_text(json.dumps(dict(
        timing='interval_start: actor/input boundary; time: physical successor/accepted endpoint before reset',
        ee_task='base-heading-relative XY, world Z, meters; velocity is mixed-coordinate derivative',
        forces='world and current-heading task-frame N, acting on robot',
        prediction='Native normalized decoder outputs; scales in each metadata.json. explicit_labels_at_action aligns with input boundary.',
        world_velocity='Raw ee_velocity_world is the legacy Lab body-CoM alias. Canonical link-origin velocity is in report/link_velocity, inverted from measured task velocity plus measured base translation/yaw transport. Newer raw files also record ee_link_velocity_world directly; inversion is checked against it.',
        actions='17 position then 17 feedforward normalized commands; resolved control scaling/joint names in metadata',
        aggregation='samples/windows within trials, equal-trial summaries; one trained checkpoint',
        training_metric='training_episode_world_ee_l1_m includes the finite terminal sample as the native episode logger does; pre-failure metrics exclude it',
        native_manifest='Static force/profile/pose fields in native manifest are unused allocator templates; actual initial states/commands/profiles and per-interval forces are recorded',
        phase_breakdown='report/family_phase tables use actually applied EE/base force >0.5 N or moment >0.1 Nm; per-run legacy nested breakdown uses EE force only',
        missing='Empty CSV and JSON null; failures remain in outcome counts; no post-failure filling',font=font),indent=2))
    (out/'code_revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True))
    files=['legged_gym/scripts/eval_b1z1_pilot_compliance.py','legged_gym/utils/pilot_frozen_diagnostics.py',
        'legged_gym/utils/pilot_targeted_eval.py','legged_gym/utils/pilot_compliance_eval.py',
        'legged_gym/scripts/run_pilot_frozen_diagnostics.py','legged_gym/scripts/analyze_pilot_frozen_diagnostics.py',
        'tests/test_pilot_frozen_diagnostics.py','tests/test_pilot_continuation_diagnostics.py',
        'docs/pilot_frozen_diagnostics.md']
    code=out/'code';code.mkdir(exist_ok=True)
    for file in files:(code/Path(file).name).write_bytes((ROOT/file).read_bytes())
    patch=subprocess.check_output(['git','diff','--',*files],cwd=ROOT)
    for file in files:
        tracked=subprocess.run(['git','ls-files','--error-unmatch',file],cwd=ROOT,capture_output=True).returncode==0
        if not tracked:patch+=subprocess.run(['git','diff','--no-index','/dev/null',file],cwd=ROOT,capture_output=True).stdout
    (out/'code.diff').write_bytes(patch)
    if args.zip:
        destination=root.with_suffix('.zip')
        with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for file in sorted(root.rglob('*')):
                if file.is_file() and '__pycache__' not in str(file) and file.suffix not in ('.pt','.pyc'):
                    archive.write(file,Path(root.name)/file.relative_to(root))
        with zipfile.ZipFile(destination) as archive:assert archive.testzip() is None
        print(json.dumps(dict(zip=str(destination),bytes=destination.stat().st_size,
            sha256=hashlib.sha256(destination.read_bytes()).hexdigest())))


if __name__=='__main__':main()
