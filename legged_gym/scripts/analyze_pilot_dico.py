"""Offline matched differential-compliance reports and cross-checkpoint comparison."""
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
spec=importlib.util.spec_from_file_location('dico_analysis',ROOT/'legged_gym/utils/pilot_dico_eval.py')
dico=importlib.util.module_from_spec(spec);spec.loader.exec_module(dico)
t=dico.targeted


def read_rows(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for k,v in row.items():
            if v=='':row[k]=None
            elif v in ('True','False'):row[k]=v=='True'
            else:
                try:row[k]=float(v)
                except (ValueError,TypeError):pass
    return rows


def difference(a,b):
    return a-b if a is not None and b is not None else None


def matched(rows):
    key=lambda r:(r['condition'],r['seed'],r['trial_id'],r['axis'],r['window'])
    lookup={key(r):r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate trial/window rows')
    result=[]
    for r in rows:
        if not r['loaded']:continue
        other=lookup.get((r['control_condition'],*key(r)[1:]))
        out=dict(r,matched_control_available=other is not None)
        for name in ('measured_displacement_m','reference_displacement_m','world_displacement_m',
                'world_reference_displacement_m','base_displacement_m','base_achieved_velocity','base_abs_speed','base_yaw_drift_rad'):
            out['adjusted_'+name]=difference(r.get(name),other.get(name) if other else None)
        den=out['adjusted_reference_displacement_m'];num=out['adjusted_measured_displacement_m']
        out['achieved_accepted_denominator_valid']=den is not None and abs(den)>1e-4
        out['achieved_accepted_fraction']=num/den if num is not None and out['achieved_accepted_denominator_valid'] else None
        out['protected_deflection_m']=abs(num) if num is not None and r['axis_role']=='protected' else None
        out['cross_axis_leakage_m']=abs(num) if num is not None and r['axis_role']=='unloaded' else None
        result.append(out)
    contrasts={(r['contrast_id'],r['seed'],r['trial_id'],r['axis'],r['window'],r['role']):r for r in result}
    for r in result:
        other=contrasts.get((r['contrast_id'],r['seed'],r['trial_id'],r['axis'],r['window'],'protected'))
        r['yielding_minus_protected_m']=difference(r['adjusted_measured_displacement_m'],other['adjusted_measured_displacement_m']) if r['role']=='yielding' and other else None
    return result


def aggregate(rows):
    """Trial means within each evaluation seed, then equal-seed mean/sample SD."""
    identifiers=('condition','axis','window','group','pose_id','direction_id','role','base_enabled','axis_role')
    numeric=[k for k,v in rows[0].items() if k not in (*identifiers,'seed','trial_id') and (v is None or isinstance(v,(float,int,bool)))]
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in identifiers)+(r['seed'],),[]).append(r)
    seeds=[]
    for key,group in groups.items():
        row=dict(zip((*identifiers,'seed'),key));row.update(trials=len(group),failures=sum(r['failed'] for r in group))
        for k in numeric:
            a=[r[k] for r in group if r.get(k) is not None and np.isfinite(r[k])]
            row[k+'_mean']=float(np.mean(a)) if a else None;row[k+'_n']=len(a)
        seeds.append(row)
    final=[];groups={}
    for r in seeds:groups.setdefault(tuple(r[k] for k in identifiers),[]).append(r)
    for key,group in groups.items():
        row=dict(zip(identifiers,key));row.update(evaluation_seeds=len(group),trials=sum(r['trials'] for r in group),failures=sum(r['failures'] for r in group))
        for k in numeric:
            a=[r[k+'_mean'] for r in group if r[k+'_mean'] is not None]
            row[k+'_mean']=float(np.mean(a)) if a else None
            row[k+'_sd']=float(np.std(a,ddof=1)) if len(a)>1 else None
            row[k+'_seeds']=len(a)
        final.append(row)
    return seeds,final


def validate(root,meta,trials,manifest,axis_rows=None):
    expected=[r for rows in json.loads((root/'trial_manifest.json').read_text()).values() for r in rows]
    identity=lambda r:(r['condition'],r['seed'],r['trial_id'])
    assert sorted(map(identity,expected))==sorted(map(identity,trials))
    assert meta['policy_hash_before']==meta['policy_hash_after']
    assert meta['manifest_sha256']==manifest['sha256']
    assert all(r['verified'] and not r['unavailable'] for r in meta['joint_readbacks'])
    assert meta['inference_parity']['passed'] and meta['inference_parity_actual_reset_packet']['passed']
    grouped={}
    for row in axis_rows or []:grouped.setdefault((row['condition'],row['seed'],row['trial_id']),[]).append(row)
    states={};counts=0;errors=dict(force_frame_n=0.,reference_force_n=0.,raw_offset_m=0.,protected_base_reference=0.)
    for tr in trials:
        with np.load(root/f'seed_{tr["seed"]}'/tr['condition']/f'trial_{tr["trial_id"]:04d}.npz') as d:
            # Recompute axis-specific summaries from recorded vectors. Early
            # smoke CSVs summarized the primary loaded axis in every row.
            pre=d['alive_for_metrics'].astype(bool)&t.window_mask(d['time'],meta['evaluation_config']['windows']['baseline'])
            for row in grouped.get(identity(tr),[]):
                i='xyz'.index(row['axis'])
                for gate in ('joint','workspace','collision'):
                    row['preload_'+gate+'_gate']=t.mean(d['preload_'+gate+'_probe'][pre,i])
            counts+=len(d['time']);np.testing.assert_allclose(d['time']-d['interval_start'],meta['control_dt'],atol=1e-8)
            assert (d['reference_advances']==1).all() and not d['failure'][:-1].any()
            assert bool(d['failure'][-1])==tr['failed']
            assert not np.any(d['base_force_world']) and not np.any(d['base_moment_world']) and not np.any(d['nominal_commands'][:,:3])
            f=np.asarray(tr['force_vector_task_n'])*t.shared.force_scale(d['interval_start'],meta['evaluation_config'])[:,None]
            demand=f*t.selected_coefficients(tr['profile'],tr['force_vector_task_n'])*np.asarray(meta['saved_contract']['environment']['compliance']['ee_gain'])
            for name,delta in [('force_frame_n',d['applied_force_world']-t.world_force(f,d['force_start_yaw'])),
                    ('reference_force_n',d['reference_stage_force_task']-f),('raw_offset_m',d['reference_stage_raw_displacement']-demand)]:
                errors[name]=max(errors[name],float(np.abs(delta).max()))
            if not tr['base_enabled']:errors['protected_base_reference']=max(errors['protected_base_reference'],float(np.abs(d['base_reference']).max()))
            for k in d.files:
                if d[k].dtype.kind=='f' and not np.isfinite(d[k]).all():raise ValueError('Nonfinite recorded field '+k)
            state=tr['actual_initial_state'];np.testing.assert_allclose(state,states.setdefault(tr['pair_id'],state),atol=1e-5,rtol=0)
    assert errors['force_frame_n']<2e-5 and errors['reference_force_n']<2e-5 and errors['raw_offset_m']<1e-6 and errors['protected_base_reference']==0
    return dict(passed=True,trials=len(trials),failures=sum(r['failed'] for r in trials),
        setup_inadequate=sum(not r['setup_adequate'] for r in trials),intervals=counts,maximum_errors=errors,
        unchanged_weights=True,joint_readbacks_verified=True,paired_initializations=len(states),
        note='Geometric/setup adequacy and policy success are separate; all attempts retained.')


def plots(root,out,rows,summary,trials):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt,font_manager
    font='Times New Roman' if 'Times New Roman' in {f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Serif'
    plt.rcParams.update({'font.family':font,'font.size':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'):fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    for family in ('lower','elevated','lateral'):
        fig,axes=plt.subplots(1,3,figsize=(11,3.4))
        for i,axis in enumerate('xyz'):
            rr=[r for r in summary if r['group']=='response' and r['pose_id'].startswith(family) and r['axis']==axis and r['axis_role']!='unloaded' and r['window']=='settled_plateau']
            rr=sorted(rr,key=lambda r:(r['direction_id'],r['role']));x=np.arange(len(rr))
            for shift,key,label,color in [(-.18,'adjusted_measured_displacement_m','Measured','#16718b'),(.18,'adjusted_reference_displacement_m','Reference','#b44a36')]:
                axes[i].bar(x+shift,[r[key+'_mean'] if r[key+'_mean'] is not None else np.nan for r in rr],.34,
                    yerr=[r[key+'_sd'] or 0 for r in rr],color=color,label=label)
            axes[i].set(xticks=x,xticklabels=[r['direction_id']+' '+r['role'] for r in rr],title=axis.upper(),ylabel='Unloaded-Adjusted Shift (m)')
            axes[i].tick_params(axis='x',rotation=25);axes[i].axhline(0,color='black',lw=.5)
        axes[0].legend();fig.suptitle(f'{family.title()} Pose: Settled Plateau');save(fig,'response_'+family)
    fig,axes=plt.subplots(3,2,figsize=(10,8))
    for n,family in enumerate(('lower','elevated','lateral')):
        for i,axis in enumerate('xy'):
            rr=sorted((r for r in summary if r['group']=='diagonal' and r['pose_id'].startswith(family) and r['axis']==axis and r['window']=='settled_plateau'),key=lambda r:r['direction_id'])
            for shift,key,label,color in [(-.18,'adjusted_measured_displacement_m','Measured','#16718b'),(.18,'adjusted_reference_displacement_m','Reference','#b44a36')]:
                axes[n,i].bar(np.arange(len(rr))+shift,[r[key+'_mean'] if r[key+'_mean'] is not None else np.nan for r in rr],.34,
                    yerr=[r[key+'_sd'] or 0 for r in rr],label=label,color=color)
            axes[n,i].set(xticks=range(len(rr)),xticklabels=[r['direction_id']+' '+r['axis_role'] for r in rr],title=family.title()+' '+axis.upper(),ylabel='Unloaded-Adjusted Shift (m)')
            axes[n,i].tick_params(axis='x',rotation=20);axes[n,i].axhline(0,color='black',lw=.5)
    axes[0,0].legend();save(fig,'diagonal_xy_response')
    # One paired initialization per condition, not phase-averaged trajectories.
    diagonal_examples=[]
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    for ax,family in zip(axes,('lower','elevated','lateral')):
        candidates=sorted((r for r in trials if r['group']=='diagonal' and r['loaded'] and r['pose_id'].startswith(family)),
            key=lambda r:(r['condition'],r['seed'],r['trial_id']))
        seen=set()
        for tr in candidates:
            if tr['condition'] in seen:continue
            seen.add(tr['condition'])
            diagonal_examples.append(dict(condition=tr['condition'],seed=tr['seed'],trial_id=tr['trial_id']))
            with np.load(root/f'seed_{tr["seed"]}'/tr['condition']/f'trial_{tr["trial_id"]:04d}.npz') as d:
                baseline=(d['time']>=7)&(d['time']<8)&d['alive_for_metrics'].astype(bool)
                active=(d['time']>=8)&d['alive_for_metrics'].astype(bool)
                if not baseline.any() or not active.any():continue
                measured=d['ee_task'][active,:2]-d['ee_task'][baseline,:2].mean(axis=0)
                reference=d['reference_task'][active,:2]-d['reference_task'][baseline,:2].mean(axis=0)
                line,=ax.plot(*measured.T,label=tr['direction_id'],lw=1)
                ax.plot(*reference.T,'--',color=line.get_color(),lw=1)
        ax.set(title=family.title(),xlabel='Baseline-Relative X (m)',ylabel='Baseline-Relative Y (m)')
        ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5);ax.set_aspect('equal',adjustable='datalim')
        if seen:ax.legend(ncol=2)
    fig.suptitle('Diagonal Examples: Solid Measured, Dashed Accepted; Loading And Recovery')
    save(fig,'diagonal_xy_trajectories')
    rr=[r for r in summary if r['group']=='recruitment' and r['axis_role']!='unloaded' and r['window']=='settled_plateau']
    rr=sorted(rr,key=lambda r:r['condition']);fig,axes=plt.subplots(3,1,figsize=(13,7),sharex=True)
    for ax,key,label in zip(axes,('gate','base_accepted_velocity','adjusted_base_achieved_velocity'),('Recruitment Gate','Base Reference (m/s)','Unloaded-Adjusted Base Velocity (m/s)')):
        ax.bar(range(len(rr)),[r[key+'_mean'] if r[key+'_mean'] is not None else np.nan for r in rr],
            yerr=[r[key+'_sd'] or 0 for r in rr],color=['#16718b' if r['base_enabled'] else '#999999' for r in rr]);ax.set_ylabel(label);ax.axhline(0,color='black',lw=.5)
    axes[-1].set_xticks(range(len(rr)),[r['pose_id']+' '+r['role']+' B'+str(int(r['base_enabled'])) for r in rr],rotation=70,ha='right')
    save(fig,'recruitment')
    # Bounded examples are lexical selections, including failures, never best-performing trials.
    chosen=[]
    for group in ('response','diagonal','recruitment'):
        candidates=sorted((r for r in trials if r['group']==group and r['loaded']),key=lambda r:(r['condition'],r['seed'],r['trial_id']))
        chosen+=candidates[:1]
    for tr in chosen:
        with np.load(root/f'seed_{tr["seed"]}'/tr['condition']/f'trial_{tr["trial_id"]:04d}.npz') as d:
            fig,axes=plt.subplots(4,1,figsize=(8,7),sharex=True)
            for i,ax in enumerate(axes[:3]):
                for key,label,style in [('nominal_task','Nominal',':'),('reference_task','Accepted','--'),('ee_task','Measured','-')]:ax.plot(d['time'],d[key][:,i],style,label=label,lw=1)
                ax.set_ylabel('XYZ'[i]+' Task (m)')
            for i,axis in enumerate('xy'):axes[3].plot(d['time'],d['base_measured'][:,i],label=axis+' measured');axes[3].plot(d['time'],d['base_reference'][:,i],'--',label=axis+' reference')
            for ax in axes:
                for x in (8,8.5,10.5,11):ax.axvline(x,color='gray',lw=.5)
            axes[0].legend();axes[0].set_title(tr['condition']);axes[3].legend(ncol=2);axes[3].set(xlabel='Time (s)',ylabel='Base (m/s)');save(fig,'trace_'+tr['group'])
    return dict(font=font,example_selection=[dict(condition=r['condition'],seed=r['seed'],trial_id=r['trial_id']) for r in chosen],
        diagonal_example_selection=diagonal_examples,rule='Lexically first loaded trial per group or diagonal condition, independent of performance')


def analyze(root):
    if not (root/'COMPLETE').exists():raise ValueError('Incomplete evaluation; retain attempts and finish collection before final reporting')
    meta=json.loads((root/'metadata.json').read_text());manifest=json.loads((root/'scenario_manifest.json').read_text())
    trials=json.loads((root/'episodes.json').read_text());axis_rows=read_rows(root/'per_axis.csv')
    validation=validate(root,meta,trials,manifest,axis_rows)
    # Refresh derived collector tables too; raw NPZ measurements stay untouched.
    t.export(root,trials,axis_rows)
    out=root/'dico_report';out.mkdir(exist_ok=True)
    rows=matched(axis_rows);seeds,summary=aggregate(rows)
    for name,data in [('matched_per_trial',rows),('per_seed',seeds),('per_condition',summary)]:t.write_csv(out/f'{name}.csv',data)
    plotmeta=plots(root,out,rows,summary,trials)
    dictionary=dict(manifest_sha256=manifest['sha256'],units=dict(position='m',force='N',velocity='m/s',yaw_rate='rad/s',moment='N m'),
        frames=meta['frames'],timing='Force/action at interval_start, accepted reference and measured successor at time, before reset.',
        matched='Loaded minus same-profile unloaded, matched by condition/control link, evaluation seed, trial, axis, window. Yielding minus protected uses these adjusted values.',
        ratios='Ratios of signed window means; denominator absolute value must exceed 1e-4 m. Not clamped to [0,1].',
        cross_axis='Unloaded axis leakage is distinct from deflection along a force-loaded protected axis.',
        aggregation='Samples within trial; equal trials within evaluation seed; equal-seed mean and sample SD. Not independent training seeds.',
        setup='Geometry witness plus actual pre-load tracking/probes, reported separately. No setup-failure exclusions.',
        preload_probes='Read-only actual-state geometry calculations during 7-8 s; do not advance reference. Unmasked capability, unlike enabled recruitment gates.',
        preload_csv_correction='Axis-specific preload probes are recomputed from raw vectors; derived collector and report CSVs are refreshed. Original collection repeated the primary loaded-axis summary.',
        base_axes='base_* axis z denotes yaw-rate channel, NOT vertical base velocity.',
        stopping='Late-recovery absolute base speed/yaw rate and matched unloaded-adjusted velocity; no interpolated stopping times.',
        **plotmeta)
    (out/'metadata.json').write_text(json.dumps(dictionary,indent=2,allow_nan=False))
    (out/'validation.json').write_text(json.dumps(validation,indent=2,allow_nan=False))
    lines=['# Differential Compliance And Recruitment','',f"Checkpoint: {meta['checkpoint']}",f"SHA256: {meta['checkpoint_sha256']}",
        f"{len(trials)} attempted trials; {validation['failures']} terminations; {validation['setup_inadequate']} setups failed the predefined adequacy checks.",
        'All trials are retained. Evaluation seeds are repetitions of one trained policy, not training seeds.',
        'Loaded settled plateau is 9-10.5 s; recovery is 11-16 s. CSVs retain ramps and incomplete windows.',
        '', '## Recruitment Setups']
    for pid in sorted({r['pose_id'] for r in trials if r['group']=='recruitment'}):
        group=[r for r in trials if r['pose_id']==pid]
        lines.append(f"- {pid}: {sum(r['setup_adequate'] for r in group)}/{len(group)} adequate; actual restriction labels {sorted(set(r['actual_restriction'] for r in group))}.")
    lines+=['','## Interpretation',
        'Use matched_per_trial.csv for signed yielding-minus-protected effects and unloaded-adjusted XYZ motion.',
        'Per-condition results include reference error, reference-stage ratios, individual gates, recruited force, base requests/responses, clipping, and late-recovery speed.',
        'Geometry-selected nominal poses do not guarantee the policy reaches the same joint configuration as the witness. Capability-trigger attribution requires the recorded actual gates and setup adequacy.',
        'No single aggregate method score is computed. Gate activation is not evidence of successful executed assistance.',
        'Full articulated collision/IK safety is not certified by these EE-only probes.']
    def fmt(value):return 'unavailable' if value is None else f'{value:.4f}'
    lines+=['','## Settled Axial Response',
        'Equal-seed means, meters. Displacements subtract the matched same-profile unloaded control. Positive/negative signs are task-coordinate signs, not absolute magnitudes.',
        '', '| Pose / Load | Yielding Shift | Protected Shift | Yielding Minus Protected | Yielding Reference RMSE |',
        '|---|---:|---:|---:|---:|']
    plateau=[r for r in summary if r['window']=='settled_plateau']
    for r in plateau:
        if r['group']!='response' or r['role']!='yielding' or r['axis_role']!='compliant':continue
        other=next((p for p in plateau if p['pose_id']==r['pose_id'] and p['role']=='protected' and p['axis']==r['axis']),None)
        lines.append('| '+r['pose_id']+' | '+' | '.join(fmt(v) for v in (r['adjusted_measured_displacement_m_mean'],
            other['adjusted_measured_displacement_m_mean'] if other else None,r['yielding_minus_protected_m_mean'],r['reference_rmse_m_mean']))+' |')
    lines+=['','## Settled Recruitment',
        'Base axis follows the loaded planar axis. All rows, including setup-inadequate trials, contribute. Base response subtracts its matched unloaded control.',
        '', '| Capability / Load / Profile / Base Enabled | Gate | Requested Base m/s | Achieved Minus Unloaded m/s | Adequate Fraction | Late Recovery Absolute Speed m/s |',
        '|---|---:|---:|---:|---:|---:|']
    for r in plateau:
        if r['group']!='recruitment' or r['axis_role']=='unloaded':continue
        recovery=next((p for p in summary if p['condition']==r['condition'] and p['axis']==r['axis'] and p['window']=='late_recovery'),None)
        label=r['pose_id']+' / '+r['role']+' / '+str(r['base_enabled'])
        lines.append('| '+label+' | '+' | '.join(fmt(v) for v in (r['gate_mean'],r['base_accepted_velocity_mean'],
            r['adjusted_base_achieved_velocity_mean'],r['setup_adequate_mean'],recovery['base_abs_speed_mean'] if recovery else None))+' |')
    (out/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    return meta,manifest,summary


def compare(roots,output):
    bundles=[analyze(r) for r in roots]
    if len({m['sha256'] for _,m,_ in bundles})!=1:raise ValueError('Different scenario manifests; do not pool these evaluations')
    schemas=[set((r['condition'],r['axis'],r['window']) for r in rows) for _,_,rows in bundles]
    if any(s!=schemas[0] for s in schemas):raise ValueError('Different executed scenario subsets')
    # Environment count may differ; compare unique recorded physical parameters,
    # not array shapes or matching seed numbers alone.
    def mechanics(meta):
        return {k:np.unique(np.asarray(v).reshape(len(v),-1),axis=0).tolist()
            for k,v in meta['nonjoint_creation_parameters'].items()}
    if any(mechanics(m)!=mechanics(bundles[0][0]) for m,_,_ in bundles[1:]):
        raise ValueError('Actual non-joint mechanics differ across outputs')
    initial=[{(r['condition'],r['seed'],r['trial_id']):r['actual_initial_state']
        for r in json.loads((root/'episodes.json').read_text())} for root in roots]
    max_initial_error=0.
    for other in initial[1:]:
        if other.keys()!=initial[0].keys():raise ValueError('Different attempted trial identities')
        for key,value in other.items():
            delta=float(np.max(np.abs(np.asarray(value)-np.asarray(initial[0][key]))))
            max_initial_error=max(max_initial_error,delta)
            if delta>1e-5:raise ValueError('Actual initial states differ across checkpoints')
    output.mkdir(parents=True,exist_ok=True)
    t.write_csv(output/'checkpoint_comparison.csv',[dict(method=meta['task'],checkpoint_sha256=meta['checkpoint_sha256'],**r) for meta,_,rows in bundles for r in rows])
    (output/'pairing.json').write_text(json.dumps(dict(manifest_sha256=bundles[0][1]['sha256'],
        max_initial_state_error=max_initial_error,trials_per_checkpoint=len(initial[0]),
        aggregation='Checkpoint-labeled condition rows; no pooling or aggregate ranking.'),indent=2))
    (output/'configuration_comparison.json').write_text(json.dumps([dict(method=m['task'],checkpoint=m['checkpoint'],
        saved_environment=m['saved_contract']['environment'],resolved_environment=m['resolved_environment'],
        method_contract=m['method_contract']) for m,_,_ in bundles],indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--output-dir',type=Path);p.add_argument('--zip',action='store_true');args=p.parse_args()
    for root in args.runs:analyze(root)
    if len(args.runs)>1:
        if args.output_dir is None:raise ValueError('Comparison requires --output-dir')
        compare(args.runs,args.output_dir)
    if args.zip:
        if len(args.runs)!=1:raise ValueError('Package one run at a time')
        root=args.runs[0];code=root/'dico_report/code';code.mkdir(exist_ok=True)
        files=['legged_gym/scripts/eval_b1z1_pilot_compliance.py','legged_gym/scripts/analyze_pilot_dico.py',
            'legged_gym/utils/pilot_dico_eval.py','legged_gym/utils/pilot_targeted_eval.py','legged_gym/utils/pilot_compliance_eval.py',
            'legged_gym/utils/pilot_frozen_diagnostics.py','tests/test_pilot_dico_eval.py','docs/pilot_dico_evaluation.md']
        for name in files:(code/Path(name).name).write_bytes((ROOT/name).read_bytes())
        patch=subprocess.check_output(['git','diff','--',*files],cwd=ROOT)
        for name in files:
            if subprocess.run(['git','ls-files','--error-unmatch',name],cwd=ROOT,capture_output=True).returncode:
                patch+=subprocess.run(['git','diff','--no-index','/dev/null',name],cwd=ROOT,capture_output=True).stdout
        (code/'changes.diff').write_bytes(patch)
        destination=root.with_suffix('.zip')
        with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(root.rglob('*')):
                if f.is_file() and f.suffix not in ('.pt','.pyc') and '__pycache__' not in str(f):z.write(f,Path(root.name)/f.relative_to(root))
        with zipfile.ZipFile(destination) as z:assert z.testzip() is None
        print(json.dumps(dict(zip=str(destination),bytes=destination.stat().st_size,sha256=hashlib.file_digest(destination.open('rb'),'sha256').hexdigest())))


if __name__=='__main__':main()
