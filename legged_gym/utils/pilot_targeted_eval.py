"""Explicit, paired frozen-policy scenarios and XYZ statistics; no simulator imports."""
import copy
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('targeted_shared', Path(__file__).with_name('pilot_compliance_eval.py'))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

DEFAULT_RUN = 'Nov26_10-36-04_b1z1_pact_improved'
PROFILES = {'P1': [1, 1, 1, 1, 0, 0], 'P2': [0, 0, 0, 0, 0, 1],
            'P3': [0, 1, 0, 0, 0, 0], 'P4': [1, 0, 0, 1, 0, 0]}
WINDOWS = {'baseline': [4., 5.], 'loading': [5., 11.], 'ramp_up': [5., 6.],
           'plateau': [6., 10.], 'settled_plateau': [7., 10.], 'ramp_down': [10., 11.],
           'recovery': [11., 16.], 'late_recovery': [14., 16.]}
REASONS = ('contact', 'roll', 'pitch', 'height_min', 'height_max', 'reference_recovery', 'nonfinite', 'native_timeout')


def config(force=40., coefficient=1.):
    if not np.isfinite(force) or force <= 0 or not 0 < coefficient <= 1:
        raise ValueError('Positive finite force and compliant coefficient in (0,1] required')
    c = copy.deepcopy(shared.EVAL_CONFIG)
    c.update(targeted=True, force_n=force, yielding_coefficient=coefficient,
             amplitude_fraction=[1., 1.], windows=copy.deepcopy(WINDOWS))
    return c


def scenarios(c, nominal_sphere):
    axial = [('px', [1, 0, 0]), ('nx', [-1, 0, 0]), ('py', [0, 1, 0]),
             ('ny', [0, -1, 0]), ('pz', [0, 0, 1]), ('nz', [0, 0, -1])]
    diagonal = [('nx_py', [-1, 1, 0]), ('nx_ny', [-1, -1, 0]),
                ('px_py', [1, 1, 0]), ('px_ny', [1, -1, 0])]
    rows = []
    for name, pattern in PROFILES.items():
        for label, direction in (axial if name != 'P4' else diagonal) + [('unloaded', [0, 0, 0])]:
            d = np.asarray(direction, dtype=float)
            d /= np.linalg.norm(d) or 1.
            rows.append(dict(condition=name+'_'+label, profile_id=name,
                profile=(np.asarray(pattern)*c['yielding_coefficient']).tolist()+[0.]*6,
                force_heading_direction=d.tolist(), force_vector_task_n=(c['force_n']*d).tolist(),
                force_amplitude_n=c['force_n'] if np.any(d) else 0., nominal_sphere=list(nominal_sphere),
                force_on_s=c['force_on_s'], force_off_s=c['force_off_s'],
                ramp_up_s=c['ramp_up_s'], ramp_down_s=c['ramp_down_s']))
    return rows


def initialization(index):
    # Fixed, small paired perturbations, no random draw. Extra repetitions use
    # successively smaller +/- pairs, not additional robustness seeds.
    sign = 0 if index == 0 else (1 if index % 2 else -1)
    scale = sign / (1 + max(0, (index-1)//2))
    return dict(initial_yaw_rad=.2*scale, initial_xy_m=[.01*scale, -.01*scale],
                joint_delta_rad=(.005*scale*np.sin(np.arange(17)+1)).tolist())


def manifests(c, records, repetitions=3, seed=0):
    if repetitions < 1:
        raise ValueError('At least one paired initialization required')
    out = []
    for trial in range(repetitions):
        initial = initialization(trial)
        pair = dict(**initial, nominal_sphere=records[0]['nominal_sphere'], windows=c['windows'])
        for record in records:
            out.append(dict(seed=seed, trial_id=trial, pair_id=f'fixed:{trial}',
                            pair_hash=shared.fingerprint(pair), **initial, **record))
    return out


def selected_coefficients(profile, force):
    p = np.asarray(profile[:6]).reshape(3, 2)
    f = np.asarray(force)
    return p[np.arange(3), (f > 0).astype(int)]


def world_force(force_task, yaw):
    """ON-robot force rotated at interval start; z stays world vertical."""
    f = np.asarray(force_task); yaw = np.asarray(yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c*f[..., 0]-s*f[..., 1], s*f[..., 0]+c*f[..., 1], f[..., 2]), -1)


def select_pose(cfg, c, root):
    """Choose one interior FK witness from geometry only, before policy execution.

    Swept EE primitives are tested with links frozen at the witness. DLS probes
    quantify local headroom, not full-path IK or learned reachability guarantees.
    """
    import torch
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from legged_gym.envs.b1z1.compliance_geometry import RobotGeometry
    from legged_gym.envs.b1z1.directional_compliance import spherical, directional_probe
    from legged_gym.envs.b1z1.compliance_bounds import feasible
    names = cfg.asset.dof_names; ids = list(range(12, 18))
    cc = SimpleNamespace(**vars(cfg.compliance)); cc.compile_geometry = False
    path = cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(root))
    xml = ET.parse(path).getroot()
    limits = torch.tensor([[float(xml.find(f"joint[@name='{n}']/limit").get(k))
                           for k in ('lower', 'upper')] for n in names])
    geometry = RobotGeometry(path, names, ids, cfg.asset.base_name, cfg.asset.gripper_name, cfg.asset.foot_name, cc, 'cpu')
    grid = torch.cartesian_prod(*[torch.linspace(float(limits[i, 0])+.08,
        float(limits[i, 1])-.08, c['witness_grid']) for i in (13, 14, 15)])
    q = torch.tensor([[cfg.init_state.default_joint_angles[n] for n in names]]).repeat(len(grid), 1)
    q[:, 13:16] = grid
    pos, jac, arm, legs = geometry.forward(q)
    center = pos.new_tensor([cfg.goal_ee.sphere_center.x_offset, cfg.goal_ee.sphere_center.y_offset,
        cfg.goal_ee.sphere_center.z_invariant_offset-cfg.init_state.pos[2]])
    bounds = pos.new_tensor([cfg.goal_ee.ranges.pos_l, cfg.goal_ee.ranges.pos_p, cfg.goal_ee.ranges.pos_y])
    records = scenarios(c, [0, 0, 0])
    offsets = np.unique(np.asarray([np.asarray(r['force_vector_task_n'])*np.asarray(cc.ee_gain)*
        selected_coefficients(r['profile'], r['force_vector_task_n']) for r in records]), axis=0)
    # Require room in every requested direction and along each prefix, not just
    # the common nominal point. Never reduce force to make this check pass.
    valid = torch.ones(len(q), dtype=torch.bool)
    clearance = torch.full((len(q),), float('inf')); capability = torch.ones(len(q))
    lower = pos.new_tensor(cfg.goal_ee.collision_lower_limits)
    upper = pos.new_tensor(cfg.goal_ee.collision_upper_limits)
    for offset in offsets:
        d = pos.new_tensor(offset)
        for fraction in torch.linspace(0, 1, 17):
            point = pos+fraction*d; local = point-center
            valid &= feasible(point, center, bounds)
            valid &= ~((local > lower) & (local < upper)).all(-1)
            valid &= local[:, 2] >= cfg.goal_ee.underground_limit
        clear = geometry.path_clearance(pos, pos+d, arm, legs).amin(-1)
        clearance = torch.minimum(clearance, clear)
        valid &= clear > 0
        if np.linalg.norm(offset) > 0:
            probe = d/d.norm()*cc.probe_distance
            _, _, progress = directional_probe(jac, q[:, ids], limits[ids][None], probe.expand_as(pos), cc)
            capability = torch.minimum(capability, progress)
    if not valid.any():
        raise ValueError('No common geometry-feasible pose with all requested offset paths; do not tune using policy outcomes')
    # Prefer local directional capability, then clearance and central radius.
    sphere = spherical(pos-center)
    score = capability + clearance.clamp(max=.05) - .02*(sphere[:, 0]-.65).abs()
    score[~valid] = -float('inf'); i = int(score.argmax())
    c['vertical_sphere'] = c['ample_sphere'] = c['restricted_sphere'] = sphere[i].tolist()
    return dict(nominal_sphere=sphere[i].tolist(), joint_witness=q[i, ids].tolist(),
        ee_body_m=pos[i].tolist(), workspace_center_body_m=center.tolist(),
        minimum_swept_clearance_m=float(clearance[i]), minimum_local_progress=float(capability[i]),
        checked_offsets_m=offsets.tolist(), grid_candidates=len(q), geometrically_eligible=int(valid.sum()),
        selection='Maximum worst-direction local progress plus capped clearance, central-radius tie preference; geometry only',
        limitations='Frozen-link swept EE geometry plus local joint probes, not full-arm collision/IK certification or a reset joint pose.')


def window_mask(t, bounds):
    # Successor samples in (start,end], so the sample at 5 s is still preload.
    return (t > bounds[0]+1e-8) & (t <= bounds[1]+1e-8)


def mean(x):
    a = np.asarray(x)
    return float(a.mean()) if a.size else None


def peak(x):
    a = np.asarray(x)
    return float(np.abs(a).max()) if a.size else None


def analyze_trial(d, trial, c, dt):
    t = d['time']; valid = d['alive_for_metrics'].astype(bool)
    valid &= np.isfinite(d['ee_task']).all(-1) & np.isfinite(d['reference_task']).all(-1)
    pre = valid & window_mask(t, c['windows']['baseline'])
    baseline = d['ee_task'][pre].mean(0) if pre.any() else np.full(3, np.nan)
    ref0 = d['reference_task'][pre].mean(0) if pre.any() else np.full(3, np.nan)
    baseline_complete = int(pre.sum()) == round(1/dt)
    failure = np.flatnonzero(d['failure'])
    summary = dict(**trial, failed=bool(len(failure)),
        failure_time_s=float(t[failure[0]]) if len(failure) else None,
        failure_reasons=[r for i, r in enumerate(REASONS) if d['failure_reasons'][:, i].any()],
        observed_seconds=len(t)*dt, valid_pre_failure_seconds=int(valid.sum())*dt,
        baseline_samples=int(pre.sum()), baseline_complete=baseline_complete,
        setup_tracking_failed=bool(not baseline_complete or np.linalg.norm((d['ee_task']-d['nominal_task'])[pre].mean(0)) > c['settle_tracking_tolerance_m']),
        base_reference_abs_max=peak(d['base_reference']),
        actual_peak_force_n=peak(np.linalg.norm(d['applied_force_world'], axis=-1)))
    force = np.asarray(trial['force_vector_task_n']); coeff = selected_coefficients(trial['profile'], force)
    base0 = d['base_world'][pre].mean(0) if pre.any() else np.full(3, np.nan)
    base_shift = world_force(d['base_world']-base0, -trial['initial_yaw_rad'])
    quat = d['base_quat_xyzw']; x, y, z, w = quat.T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    yaw_shift = yaw-(yaw[pre].mean() if pre.any() else np.nan)
    stages = {'raw': d['reference_stage_raw_displacement']}
    nominal = d['reference_stage_nominal_position']
    for name, key in [('capped', 'equilibrium_capped'), ('workspace', 'equilibrium_workspace'),
                      ('geometry', 'equilibrium_geometry'), ('filtered', 'filtered_candidate'), ('accepted', 'accepted_position')]:
        key = 'reference_stage_'+key
        if key in d: stages[name] = d[key]-nominal
    rows = []
    for window, bounds in c['windows'].items():
        mask = valid & window_mask(t, bounds); count = int(mask.sum())
        for axis, label in enumerate('xyz'):
            category = 'unloaded' if force[axis] == 0 else ('compliant' if coeff[axis] > 0 else 'protected')
            disp = (d['ee_task']-baseline)[:, axis]; rd = (d['reference_task']-ref0)[:, axis]
            error = (d['ee_task']-d['reference_task'])[:, axis]
            nd = (d['ee_task']-d['nominal_task'])[:, axis]
            row = dict(condition=trial['condition'], profile_id=trial['profile_id'], trial_id=trial['trial_id'],
                seed=trial['seed'], pair_id=trial['pair_id'], axis=label, window=window, axis_role=category,
                force_component_n=float(force[axis]), selected_coefficient=float(coeff[axis]),
                failed=summary['failed'], setup_tracking_failed=summary['setup_tracking_failed'],
                samples=count, duration_s=count*dt, window_complete=count == round((bounds[1]-bounds[0])/dt),
                baseline_samples=int(pre.sum()), baseline_complete=baseline_complete,
                measured_displacement_m=mean(disp[mask]) if pre.any() else None,
                reference_displacement_m=mean(rd[mask]) if pre.any() else None,
                measured_peak_excursion_m=peak(disp[mask]) if pre.any() else None,
                measured_absolute_deflection_m=mean(np.abs(disp[mask])) if pre.any() else None,
                reference_mae_m=mean(np.abs(error[mask])),
                reference_rmse_m=float(np.sqrt(np.mean(error[mask]**2))) if count else None,
                nominal_mae_m=mean(np.abs(nd[mask])),
                recovery_to_baseline_mae_m=mean(np.abs(disp[mask])) if pre.any() and 'recovery' in window else None,
                gate=mean(d['gates'][mask, axis]), workspace_gate=mean(d['workspace_gate'][mask, axis]),
                joint_gate=mean(d['joint_gate'][mask, axis]), collision_gate=mean(d['collision_gate'][mask, axis]),
                clipped_fraction=mean(d['clipped'][mask]),
                base_displacement_m=mean(base_shift[mask, axis]) if pre.any() else None,
                base_peak_displacement_m=peak(base_shift[mask, axis]) if pre.any() else None,
                base_heading_velocity_m_s=mean(d['base_measured'][mask, axis]) if axis < 2 else None,
                base_yaw_rate_rad_s=mean(d['base_measured'][mask, 2]),
                base_yaw_drift_rad=mean(yaw_shift[mask]) if pre.any() else None,
                base_yaw_peak_drift_rad=peak(yaw_shift[mask]) if pre.any() else None)
            for name, value in stages.items():
                row[name+'_offset_m'] = mean(value[mask, axis])
                row[name+'_offset_abs_peak_m'] = peak(value[mask, axis])
            for before, after in [('raw', 'capped'), ('capped', 'workspace'), ('workspace', 'geometry'), ('filtered', 'accepted')]:
                if before in stages and after in stages:
                    change = stages[after]-stages[before]
                    row[before+'_to_'+after+'_change_m'] = mean(change[mask, axis])
                    row[before+'_to_'+after+'_changed_fraction'] = mean(np.abs(change[mask, axis]) > 1e-6)
            rows.append(row)
    return summary, rows


def aggregate(rows):
    keys = ('condition', 'profile_id', 'axis', 'window', 'axis_role')
    exclude = set(keys) | {'seed', 'trial_id', 'pair_id', 'failed', 'setup_tracking_failed'}
    numeric = [k for k, v in rows[0].items() if k not in exclude and (v is None or isinstance(v, (int, float, bool)))]
    groups = {}
    for row in rows: groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return [dict(zip(keys, key), attempted=len(group), failures=sum(r['failed'] for r in group),
                 metrics={k: shared.statistics([r.get(k) for r in group]) for k in numeric})
            for key, group in sorted(groups.items())]


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        writer.writerows([{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows])


def export(root, summaries, axis_rows):
    root = Path(root); summary = aggregate(axis_rows)
    write_csv(root/'per_trial.csv', summaries); write_csv(root/'per_axis.csv', axis_rows)
    (root/'summary.json').write_text(json.dumps(dict(groups=summary,
        attempted=len(summaries), failures=sum(r['failed'] for r in summaries),
        interpretation='Equal paired-initialization weighting within each condition. Sample SD is descriptive across fixed initializations, not independent trained policies.'), indent=2, allow_nan=False))
    write_csv(root/'aggregate.csv', [dict(**{k:v for k,v in g.items() if k != 'metrics'},
        **{name+'_'+stat: value for name, stats in g['metrics'].items() for stat, value in stats.items()}) for g in summary])


def plot(root):
    """Plot only recorded XYZ measurements; never infer an axis from its name."""
    import matplotlib.pyplot as plt
    root=Path(root);meta=json.loads((root/'metadata.json').read_text())
    groups=json.loads((root/'summary.json').read_text())['groups']
    trials=json.loads((root/'episodes.json').read_text());conditions=meta['conditions']
    output=root/'plots';output.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'): fig.savefig(output/(name+'.'+ext),dpi=200,bbox_inches='tight')
        plt.close(fig)
    def get(condition,axis,window='settled_plateau'):
        return next(g for g in groups if (g['condition'],g['axis'],g['window'])==(condition,axis,window))
    fig,axes=plt.subplots(3,1,figsize=(14,7),sharex=True)
    for axis,ax in zip('xyz',axes):
        for shift,key,label,color in [(-.24,'raw_offset_m','Raw Request','#777777'),
                (0,'reference_displacement_m','Accepted Reference','#d18822'),
                (.24,'measured_displacement_m','Measured Response','#16718b')]:
            stats=[get(c,axis)['metrics'][key] for c in conditions]
            values=[s['mean'] if s['mean'] is not None else np.nan for s in stats]
            error=[s['sd'] or 0 for s in stats]
            ax.bar(np.arange(len(conditions))+shift,values,width=.23,yerr=error,color=color,label=label,capsize=1)
        ax.axhline(0,color='black',lw=.5);ax.set_ylabel(f'{axis.upper()} Displacement (m)')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=3,loc='upper right',fontsize=8)
    axes[0].set_title('Settled Plateau (7-10 s): Paired-State Mean and Sample SD; Reference/Response Relative to 4-5 s')
    axes[-1].set_xticks(np.arange(len(conditions)),conditions,rotation=65,ha='right')
    save(fig,'xyz_response')
    values=np.full((3,len(conditions)),np.nan)
    for i,axis in enumerate('xyz'):
        for j,c in enumerate(conditions):
            g=get(c,axis,'loading')
            if g['axis_role']!='compliant':
                v=g['metrics']['measured_peak_excursion_m']['mean']
                if v is not None: values[i,j]=v
    fig,ax=plt.subplots(figsize=(14,2.8));cm=plt.get_cmap('magma').copy();cm.set_bad('#dddddd')
    im=ax.imshow(np.ma.masked_invalid(values),aspect='auto',cmap=cm,vmin=0)
    ax.set_yticks(range(3),list('XYZ'));ax.set_xticks(range(len(conditions)),conditions,rotation=65,ha='right')
    ax.set_title('Protected / Unloaded Axes: Mean Trial Peak Excursion During 5-11 s (Gray = Compliant or Unavailable)')
    fig.colorbar(im,ax=ax,label='Peak Deflection (m)',pad=.01)
    save(fig,'protected_deflection')
    chosen=[c for c in conditions if c.startswith('P4_')]
    fig,axes=plt.subplots(1,len(chosen),figsize=(14,3),sharex=True,sharey=True)
    colors=['#16718b','#bc572b','#557b38']
    for ax,c in zip(axes,chosen):
        for tr in [t for t in trials if t['condition']==c]:
            with np.load(root/f'seed_{tr["seed"]}'/c/f'trial_{tr["trial_id"]:04d}.npz') as d:
                valid=d['alive_for_metrics'].astype(bool);pre=valid&window_mask(d['time'],WINDOWS['baseline'])
                if not pre.any(): continue
                mask=valid&(d['time']>5)
                color=colors[tr['trial_id']%len(colors)]
                for key,style in [('ee_task','-'),('reference_task','--')]:
                    v=d[key]-d[key][pre].mean(0)
                    ax.plot(np.where(mask,v[:,0],np.nan),np.where(mask,v[:,1],np.nan),style,color=color,lw=1,
                            label=f'Init {tr["trial_id"]} '+('Measured' if key=='ee_task' else 'Reference'))
        ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5)
        ax.set_title(c);ax.set_xlabel('X Displacement (m)');ax.set_aspect('equal',adjustable='box')
    axes[0].set_ylabel('Y Displacement (m)');axes[-1].legend(fontsize=6,loc='best')
    save(fig,'diagonal_xy')


def validate_recordings(root):
    """Independent audit of saved intervals; failed terminal records are retained."""
    root=Path(root);meta=json.loads((root/'metadata.json').read_text())
    trials=json.loads((root/'episodes.json').read_text());manifest=json.loads((root/'trial_manifest.json').read_text())
    expected=[r for batch in manifest.values() for r in batch]
    key=lambda r:(r['seed'],r['condition'],r['trial_id'])
    if sorted(map(key,trials))!=sorted(map(key,expected)): raise ValueError('Incomplete or duplicate trial accounting')
    maxima=dict(force_frame_error_n=0.,reference_force_error_n=0.,raw_demand_error_m=0.,base_reference_abs_max=0.)
    samples=0;initial={}
    for tr in trials:
        with np.load(root/f'seed_{tr["seed"]}'/tr['condition']/f'trial_{tr["trial_id"]:04d}.npz') as d:
            n=len(d['time']);samples+=n
            np.testing.assert_allclose(d['time']-d['interval_start'],meta['control_dt'],atol=1e-10)
            np.testing.assert_allclose(np.diff(d['time']),meta['control_dt'],atol=1e-10)
            assert np.all(d['valid_transition']) and np.all(d['reference_advances']==1)
            assert not np.any(d['base_force_world']) and not np.any(d['base_moment_world'])
            assert not np.any(d['nominal_commands'][:,:3])
            np.testing.assert_allclose(d['profile'],np.broadcast_to(tr['profile'],(n,12)),atol=1e-7)
            for name in d.files:
                if d[name].dtype.kind=='f' and not np.isfinite(d[name]).all(): raise ValueError('Nonfinite '+name)
            f=np.array(tr['force_vector_task_n'])[None]*shared.force_scale(d['interval_start'],meta['evaluation_config'])[:,None]
            expected_world=world_force(f,d['force_start_yaw'])
            selected=selected_coefficients(tr['profile'],tr['force_vector_task_n'])
            demand=f*selected*np.array(meta['saved_contract']['environment']['compliance']['ee_gain'])
            for name,err in [('force_frame_error_n',d['applied_force_world']-expected_world),
                    ('reference_force_error_n',d['reference_stage_force_task']-f),
                    ('raw_demand_error_m',d['reference_stage_raw_displacement']-demand),
                    ('base_reference_abs_max',d['base_reference'])]:
                maxima[name]=max(maxima[name],float(np.abs(err).max()))
            assert not np.any(d['failure'][:-1]), 'Records continued after terminal boundary'
            assert bool(d['failure'][-1])==tr['failed']
            state=np.array(tr['actual_initial_state']);old=initial.setdefault(tr['pair_id'],state)
            np.testing.assert_allclose(state,old,rtol=0,atol=1e-5)
    assert maxima['force_frame_error_n']<2e-5 and maxima['reference_force_error_n']<2e-5
    assert maxima['raw_demand_error_m']<1e-6 and maxima['base_reference_abs_max']==0
    assert meta['policy_hash_before']==meta['policy_hash_after']
    result=dict(passed=True,attempted_trials=len(trials),failed_trials=sum(t['failed'] for t in trials),
        setup_tracking_failures=sum(t['setup_tracking_failed'] for t in trials),recorded_intervals=samples,
        paired_initializations=len(initial),**maxima,weights_unchanged=True,torso_load_zero=True,
        continuous_native_resets=True,interpretation='Validation of protocol/recording, not a policy-success assertion.')
    (root/'validation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
