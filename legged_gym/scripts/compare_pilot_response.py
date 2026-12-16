"""Read-only, matched frozen-checkpoint response comparison (no recruitment)."""
import argparse
import json
from pathlib import Path

import numpy as np
import analyze_pilot_dico as report

GROUPS = {'response', 'diagonal'}
METRICS = ('reference_rmse_m', 'world_reference_rmse_m',
    'adjusted_measured_displacement_m', 'adjusted_reference_displacement_m',
    'adjusted_world_displacement_m', 'force_aligned_response_m',
    'force_aligned_separation_m', 'protected_deflection_m', 'cross_axis_leakage_m',
    'achieved_accepted_fraction', 'accepted_raw_fraction',
    'raw_offset_m', 'workspace_offset_m', 'geometry_offset_m',
    'filtered_offset_m', 'accepted_offset_m', 'clipped_fraction',
    'preload_joint_gate', 'preload_workspace_gate', 'preload_collision_gate',
    'recovery_to_baseline_mae_m', 'base_abs_speed', 'preload_reference_rmse_m',
    'force_aligned_raw_m', 'force_aligned_workspace_m', 'force_aligned_geometry_m',
    'force_aligned_filtered_m', 'force_aligned_accepted_m', 'force_aligned_reference_shift_m')


def identity(r):
    return r['condition'], r['seed'], r['trial_id']


def row_key(r):
    return (*identity(r), r['axis'], r['window'])


def config_changes(old, new, path=''):
    if isinstance(old,dict) and isinstance(new,dict):
        result=[]
        for key in sorted(old.keys() | new.keys()):
            result.extend(config_changes(old.get(key),new.get(key),path+'.'+key))
        return result
    return [] if old==new else [dict(path=path,old=old,new=new)]


def load(root):
    if not (root/'COMPLETE').is_file():
        raise ValueError(f'Incomplete evaluation: {root}')
    meta = json.loads((root/'metadata.json').read_text())
    validation = json.loads((root/'dico_report/validation.json').read_text())
    if not validation['passed'] or meta['policy_hash_before'] != meta['policy_hash_after']:
        raise ValueError('Unvalidated evaluation or changed weights')
    manifest = json.loads((root/'scenario_manifest.json').read_text())
    if meta['manifest_sha256'] != manifest['sha256']:
        raise ValueError('Manifest identity mismatch')
    trials = [r for r in json.loads((root/'episodes.json').read_text()) if r['group'] in GROUPS]
    expected = {identity(r) for seed in manifest['trials'].values() for r in seed if r['group'] in GROUPS}
    if len(trials) != len(expected) or {identity(r) for r in trials} != expected:
        raise ValueError('Missing or duplicate response/control trials')
    axes = [r for r in report.read_rows(root/'per_axis.csv') if r['group'] in GROUPS]
    return meta, manifest, trials, axes, validation


def verify_pairing(old, new):
    om, manifest, ot, _, _ = old
    nm, other_manifest, nt, _, _ = new
    if manifest != other_manifest:
        raise ValueError('Frozen scenarios differ')
    def mechanics(m):
        return {k: np.unique(np.asarray(v).reshape(len(v), -1), axis=0).tolist()
                for k, v in m['nonjoint_creation_parameters'].items()}
    if mechanics(om) != mechanics(nm):
        raise ValueError('Actual nonjoint mechanics differ')
    if om['joint_midpoints'] != nm['joint_midpoints']:
        raise ValueError('Midpoint mechanics differ')
    lookup = {identity(r): r for r in ot}
    maximum = 0.
    for r in nt:
        prior = lookup[identity(r)]
        for key in ('pair_hash', 'profile', 'nominal_sphere', 'force_vector_task_n'):
            if r[key] != prior[key]:
                raise ValueError(f'Paired scenario differs: {key}')
        delta = float(np.max(np.abs(np.asarray(r['actual_initial_state']) - prior['actual_initial_state'])))
        maximum = max(maximum, delta)
        if delta > 1e-5:
            raise ValueError('Actual initial states differ')
    return dict(passed=True, trials_per_checkpoint=len(nt), max_initial_state_error=maximum,
                manifest_sha256=manifest['sha256'], groups=sorted(GROUPS),
                baseline_reused=True, evaluation_seeds=manifest['seeds'])


def paired_rows(old_axes, new_axes):
    old_all = {row_key(r): r for r in old_axes}
    new_all = {row_key(r): r for r in new_axes}
    if old_all.keys() != new_all.keys():
        raise ValueError('Different trial/axis/window identities')
    tables = [report.matched(rows) for rows in (old_axes, new_axes)]
    contrasts = [{(r['contrast_id'], r['seed'], r['trial_id'], r['axis'], r['window'], r['role']):r
                  for r in table} for table in tables]
    other = {row_key(r): r for r in tables[1]}
    result = []
    for old in tables[0]:
        new = other[row_key(old)]
        controls = [table[(r['control_condition'], *row_key(r)[1:])]
                    for table, r in zip((old_all, new_all), (old, new))]
        participants = [old, new, *controls]
        # A separation estimate also depends on the opposing profile and its control.
        if old['group']=='response':
            opposite='protected' if old['role']=='yielding' else 'yielding'
            for table, contrast, r in zip((old_all,new_all),contrasts,(old,new)):
                counterpart=contrast[(r['contrast_id'],r['seed'],r['trial_id'],r['axis'],r['window'],opposite)]
                participants += [counterpart,table[(counterpart['control_condition'],*row_key(counterpart)[1:])]]
        feasible = all(r['setup_adequate'] and not r['failed'] and
                       r['baseline_complete'] and r['window_complete'] for r in participants)
        for label, row, table in (('old', old, old_all), ('new', new, new_all)):
            r = dict(row, checkpoint_label=label, matched_feasible=feasible,
                     pose_band=row['pose_id'].split('_')[0])
            sign = float(np.sign(r['force_component_n']))
            r['force_sign'] = int(sign)
            for target, source in [('force_aligned_response_m', 'adjusted_measured_displacement_m'),
                                   ('force_aligned_separation_m', 'yielding_minus_protected_m'),
                                   ('force_aligned_raw_m','raw_offset_m'),
                                   ('force_aligned_workspace_m','workspace_offset_m'),
                                   ('force_aligned_geometry_m','geometry_offset_m'),
                                   ('force_aligned_filtered_m','filtered_offset_m'),
                                   ('force_aligned_accepted_m','accepted_offset_m'),
                                   ('force_aligned_reference_shift_m','adjusted_reference_displacement_m')]:
                r[target] = sign*r[source] if sign and r.get(source) is not None else None
            r['preload_reference_rmse_m'] = table[(*identity(r), r['axis'], 'baseline')]['reference_rmse_m']
            result.append(r)
    return result


def summarize(rows, dimensions):
    output = []
    for cohort in ('overall', 'matched_feasible'):
        groups = {}
        for r in rows:
            if cohort == 'matched_feasible' and not r['matched_feasible']:
                continue
            key = tuple(r[k] for k in dimensions)
            groups.setdefault(key, []).append(r)
        for key, group in groups.items():
            out = dict(zip(dimensions, key), cohort=cohort, attempted_rows=len(group),
                       failures=sum(r['failed'] for r in group))
            for metric in METRICS:
                per_seed = []
                n = 0
                for seed in sorted({r['seed'] for r in group}):
                    a = [r[metric] for r in group if r['seed'] == seed and r.get(metric) is not None
                         and np.isfinite(r[metric])]
                    n += len(a)
                    if a: per_seed.append(float(np.mean(a)))
                out[metric] = float(np.mean(per_seed)) if per_seed else None
                out[metric+'_sd'] = float(np.std(per_seed, ddof=1)) if len(per_seed)>1 else None
                out[metric+'_n'] = n
                out[metric+'_seeds'] = len(per_seed)
            output.append(out)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    old, new = load(args.old), load(args.new)
    pairing = verify_pairing(old, new)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = paired_rows(old[3], new[3])
    report.t.write_csv(out/'matched_trial_axes.csv', rows)
    old_rows={row_key(r):r for r in rows if r['checkpoint_label']=='old'}
    deltas=[]
    for r in rows:
        if r['checkpoint_label']!='new':continue
        prior=old_rows[row_key(r)]
        delta={k:r[k] for k in ('condition','seed','trial_id','axis','window','group','pose_band',
                                'force_sign','role','axis_role','matched_feasible')}
        delta.update(old_failed=prior['failed'],new_failed=r['failed'])
        for metric in METRICS:
            delta[metric+'_old']=prior.get(metric)
            delta[metric+'_new']=r.get(metric)
            delta[metric+'_change']=report.difference(r.get(metric),prior.get(metric))
        deltas.append(delta)
    report.t.write_csv(out/'paired_changes.csv',deltas)
    dims = ('checkpoint_label', 'group', 'pose_band', 'axis', 'force_sign', 'role', 'axis_role', 'window')
    report.t.write_csv(out/'stratified_summary.csv', summarize(rows, dims))
    report.t.write_csv(out/'per_condition.csv', summarize(rows, ('checkpoint_label','condition','axis','window')))
    compact = summarize(rows, ('checkpoint_label', 'group', 'pose_band', 'role', 'axis_role', 'window'))
    report.t.write_csv(out/'pose_summary.csv', compact)
    for label, bundle in (('old', old), ('new', new)):
        report.t.write_csv(out/f'{label}_all_trial_axes.csv', bundle[3])
        report.t.write_csv(out/f'{label}_trials.csv', [
            {k:v for k,v in r.items() if not isinstance(v, (list, dict))} for r in bundle[2]])
        (out/f'{label}_metadata.json').write_text(json.dumps(bundle[0], indent=2, allow_nan=False))
        (out/f'{label}_validation.json').write_text(json.dumps(bundle[4], indent=2, allow_nan=False))
    (out/'scenarios.json').write_text(json.dumps(old[1], indent=2, allow_nan=False))
    (out/'pairing.json').write_text(json.dumps(pairing, indent=2, allow_nan=False))
    (out/'configuration_changes.json').write_text(json.dumps(config_changes(
        old[0]['saved_contract'],new[0]['saved_contract']),indent=2,allow_nan=False))
    report.t.write_csv(out/'measurement_availability.csv',[
        dict(metric=k,status='unavailable',reason='Estimator outputs omitted from prior DiCo recordings; not reconstructable from accepted reference fields')
        for k in ('paired_EE_position_estimation_accuracy','paired_EE_force_estimation_accuracy')])
    dictionary = dict(
        aggregation='Trial-window quantities; equal trial/condition means within each evaluation seed, then equal seed means and sample SD. Not independent training seeds.',
        matched_feasible='Both policies, same-profile unloaded controls, and opposing axial profile/control pass existing setup adequacy, complete baseline/window and no terminal failure. Outcome-conditioned sensitivity only, not the overall estimator.',
        failures='All attempted trials retained in overall tables; incomplete/absent measurements retain counts/nulls, not zero imputation.',
        protected_deflection='Absolute matched unloaded-adjusted window mean, not mean absolute instantaneous excursion; raw per-axis tables also retain peaks and absolute excursions.',
        estimates='EE/force estimator outputs were not recorded by the prior DiCo collector. Paired estimation accuracy is unavailable.',
        reference_comparison='Each checkpoint uses its saved reference construction; compare accepted displacements explicitly. No causal attribution to weights alone.',
        units='Displacement/error in m, forces N, velocities m/s, yaw rate rad/s; task XY base-heading-relative, Z world height. World quantities separately labeled.',
        ratios='Signed window-mean ratios, denominator absolute value >1e-4 m; not clamped.',
        empty_groups='Absent cohort/stratum means no eligible samples; not zero performance.')
    (out/'data_dictionary.json').write_text(json.dumps(dictionary, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    specs = [('reference_rmse_m', 'yielding', 'compliant', 'Compliant Tracking RMSE'),
             ('protected_deflection_m', 'protected', 'protected', 'Protected Deflection'),
             ('force_aligned_separation_m', 'yielding', 'compliant', 'Directional Separation')]
    for ax, (metric, role, axis_role, title) in zip(axes, specs):
        for label, color, offset in [('old', '#58758b', -.17), ('new', '#ad4b50', .17)]:
            values = [next((r[metric] for r in compact if r['cohort']=='overall' and
                r['checkpoint_label']==label and r['group']=='response' and r['pose_band']==pose and
                r['role']==role and r['axis_role']==axis_role and r['window']=='settled_plateau'), None)
                for pose in ('lower','elevated','lateral')]
            ax.bar(np.arange(3)+offset, [v if v is not None else np.nan for v in values], .32, label=label, color=color)
        ax.set(title=title, ylabel='m', xticks=np.arange(3), xticklabels=['Lower','Elevated','Lateral'])
        ax.axhline(0, color='black', lw=.5)
    axes[0].legend();fig.tight_layout()
    for suffix in ('png','pdf'): fig.savefig(out/f'response_comparison.{suffix}', dpi=200)
    plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(10,3.2),sharey=True)
    stage_metrics=('force_aligned_raw_m','force_aligned_workspace_m','force_aligned_geometry_m',
                   'force_aligned_filtered_m','force_aligned_accepted_m','force_aligned_response_m')
    for pose,ax in zip(('lower','elevated','lateral'),axes):
        for label,color in [('old','#58758b'),('new','#ad4b50')]:
            r=next(r for r in compact if r['cohort']=='overall' and r['checkpoint_label']==label
                   and r['pose_band']==pose and r['group']=='response' and r['role']=='yielding'
                   and r['axis_role']=='compliant' and r['window']=='settled_plateau')
            ax.plot(range(6),[r[k] if r[k] is not None else np.nan for k in stage_metrics],'.-',color=color,label=label)
        ax.set(title=pose.title(),xticks=range(6),xticklabels=['Raw','Workspace','Geometry','Filtered','Accepted','Achieved'])
        ax.tick_params(axis='x',rotation=45);ax.set_ylabel('Force-Aligned Displacement (m)')
    axes[0].legend();fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(out/f'reference_stages.{suffix}',dpi=200)
    plt.close(fig)
    # Fixed lexical examples per pose, preserving paired raw signals without a large trajectory dump.
    examples = []
    for pose in ('lower','elevated','lateral'):
        tr = min((r for r in new[2] if r['group']=='response' and r['loaded'] and r['role']=='yielding'
                  and r['pose_id'].startswith(pose)), key=identity)
        fig, axes = plt.subplots(3, 1, figsize=(7, 5), sharex=True)
        for label, root in [('old',args.old),('new',args.new)]:
            path = root/f'seed_{tr["seed"]}'/tr['condition']/f'trial_{tr["trial_id"]:04d}.npz'
            dest=out/'representative_traces';dest.mkdir(exist_ok=True)
            with np.load(path) as data:
                keep={k:data[k] for k in data.files if k in ('time','interval_start','ee_task','ee_world','reference_task',
                    'nominal_task','applied_force_world','force_task_requested','failure','alive_for_metrics','gates') or k.startswith('reference_stage_')}
                np.savez_compressed(dest/f'{label}_{pose}.npz', **keep)
                for i, ax in enumerate(axes):
                    ax.plot(data['time'], data['ee_task'][:,i],label=label+' measured')
                    ax.plot(data['time'], data['reference_task'][:,i], '--',label=label+' reference',alpha=.7)
                    ax.set_ylabel('XYZ'[i]+' (m)')
        axes[0].set_title(tr['condition']);axes[0].legend(ncol=2,fontsize=8);axes[-1].set_xlabel('Time (s)')
        fig.tight_layout()
        for suffix in ('png','pdf'):fig.savefig(out/f'trace_{pose}.{suffix}',dpi=180)
        plt.close(fig);examples.append({k:tr[k] for k in ('condition','seed','trial_id')})
    (out/'example_selection.json').write_text(json.dumps(dict(rule='Lexically first loaded yielding response per pose band, no success selection',trials=examples),indent=2))
    diagonal=sorted({r['condition'] for r in new[2] if r['group']=='diagonal' and r['loaded']})
    fig,axes=plt.subplots(3,4,figsize=(12,8))
    for ax,condition in zip(axes.flat,diagonal):
        tr=min((r for r in new[2] if r['condition']==condition),key=identity)
        for label,root,color in [('old',args.old,'#58758b'),('new',args.new,'#ad4b50')]:
            base=root/f'seed_{tr["seed"]}'
            with np.load(base/condition/f'trial_{tr["trial_id"]:04d}.npz') as data, np.load(
                    base/tr['control_condition']/f'trial_{tr["trial_id"]:04d}.npz') as control:
                times,di,ci=np.intersect1d(data['time'],control['time'],return_indices=True)
                pre=(data['time']>7)&(data['time']<=8)&data['alive_for_metrics'].astype(bool)
                cpre=(control['time']>7)&(control['time']<=8)&control['alive_for_metrics'].astype(bool)
                use=(times>8)&data['alive_for_metrics'][di].astype(bool)&control['alive_for_metrics'][ci].astype(bool)
                if pre.any() and cpre.any():
                    for key,style in [('ee_task','-'),('reference_task','--')]:
                        delta=(data[key][di,:2]-data[key][pre,:2].mean(0))-(control[key][ci,:2]-control[key][cpre,:2].mean(0))
                        ax.plot(delta[use,0],delta[use,1],style,color=color,label=label+(' measured' if style=='-' else ' accepted'))
        ax.set(title=tr['pose_id'],xlabel='Adjusted X (m)',ylabel='Adjusted Y (m)')
        ax.axhline(0,color='gray',lw=.4);ax.axvline(0,color='gray',lw=.4)
    axes.flat[0].legend(fontsize=7);fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(out/f'diagonal_comparison.{suffix}',dpi=180)
    plt.close(fig)
    (out/'commands.json').write_text(json.dumps({label:bundle[0]['command'] for label,bundle in [('old',old),('new',new)]},indent=2))
    print(json.dumps(pairing))


if __name__ == '__main__':
    main()
