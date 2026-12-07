"""Compact RSS tables and condition-stratified paired episode bootstrap.

Reads derived CSVs only; no simulator or trajectory dependencies.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MAIN = {
    'failure': ('# Fail', 'count', True),
    'height_estimator_label_m_error__mae': ('Height error MAE', 'm', False),
    'planar_error__mean': ('Planar error mean norm', 'm/s', False),
    'yaw_rate_error__mae': ('Yaw rate MAE', 'rad/s', False),
    'projected_gravity_xy_norm__mean': ('Gravity XY mean norm', '1', False),
    'vertical_velocity__mae': ('Vertical speed MAE', 'm/s', False),
    'roll_pitch_rate_norm_rad_s__mean': ('Angular XY mean norm', 'rad/s', False),
    'power_absolute_W__mean': ('J.P.', 'W', False),
    'feedforward_vector_norm__mean': ('FF mean norm', 'Nm', False),
    'nominal_PD_vector_norm__mean': ('PD mean norm', 'Nm', False),
    'power_cancellation_ratio': ('P.C.', '1', False),
}
PHYSICAL = {
    'commanded_position': ('Requested position violations', '% time', False),
    'measured_position': ('Measured position violations', '% time', False),
    'requested_torque': ('Requested torque violations', '% time', False),
    'applied_torque': ('Measured torque violations', '% time', False),
    'measured_velocity': ('Measured velocity violations', '% time', False),
}
QP = {
    'qp_updates_per_control': ('Solves per control interval', 'solves/interval', False),
    'correction_vector_norm_Nm__mean': ('Applied torque correction L2', 'Nm', False),
    'qp_primary': ('Accepted primary', 'count', True),
    'qp_recovery': ('Accepted recovery', 'count', True),
    'qp_fallback': ('Requested-clipping fallback', 'count', True),
    'qp_clipped': ('Post-solve correction clipped', 'count', True),
}
PAIR = ['condition', 'campaign_seed', 'episode_id', 'scenario_seed']


def refresh_height_metrics(results, target):
    """Recompute absolute errors from control samples, never from mean heights.

    Reads control chunks only; physical/QP metrics and raw recordings stay intact.
    """
    from liquid_collection.rss_analysis import chunks, selected, Moments, aggregate, save, read
    if not np.isfinite(target):raise ValueError('Height target must be finite')
    results=Path(results)
    frame=pd.read_csv(results/'per_episode.csv')
    height_fields=('height_uniform_m','height_estimator_label_m')
    for source,group in frame.groupby('source'):
        states={int(row.episode_id): {k:Moments() for k in height_fields} for _,row in group.iterrows()}
        for block in chunks(Path(source)/'control',partial=True):
            for eid in np.unique(block['episode_id'][block['valid_episode']]):
                if int(eid) not in states:continue
                b=selected(block,eid)
                for k in height_fields:
                    if k in b:states[int(eid)][k].add(b[k]-target)
        for index,row in group.iterrows():
            for k,m in states[int(row.episode_id)].items():
                expected=row.get(k+'__count',np.nan)
                if np.isfinite(expected) and m.n!=int(expected):
                    raise ValueError(f'Height sample count changed: {source}, episode {row.episode_id}')
                for stat,value in m.result().items():frame.loc[index,k+'_error__'+stat]=value
    frame['height_target_m']=target
    frame.to_csv(results/'per_episode.csv',index=False)
    conditions,overall,_=aggregate(frame.to_dict('records'))
    conditions.to_csv(results/'per_condition.csv',index=False)
    overall.to_csv(results/'overall.csv',index=False)
    paper=pd.read_csv(results/'paper_metrics.csv')
    means=overall[overall.aggregation=='condition_balanced_common'].set_index('approach')['height_estimator_label_m_error__mae']
    paper['Height error MAE (m)']=paper.Method.map(means)
    paper.to_csv(results/'paper_metrics.csv',index=False)
    limitations=read(results/'limitations.json')
    limitations['height_targets_missing']=[]
    limitations['height_target']=f'Explicit common comparison target: {target} m for every method; does not change training or QP settings.'
    save(results/'limitations.json',limitations)
    audit=read(results/'audit.json')
    for entry in audit:
        entry['height_target_m']=target
        entry['height_target_source']='Explicit common comparison target'
    save(results/'audit.json',audit)
    dictionary=read(results/'metric_dictionary.json')
    dictionary['limitations']=limitations
    for k in frame:
        if k.startswith(tuple(h+'_error__' for h in height_fields)):
            info=dictionary['metrics'].setdefault(k,dict(units='m',formula='Height minus explicit common comparison target; suffix identifies reduction',denominator='finite control samples'))
            info['episode_availability']=int(frame[k].notna().sum())
    save(results/'metric_dictionary.json',dictionary)


def balanced_stats(frame, column):
    """Equal condition/episode weight; population SD of episode metrics, not SE."""
    x = frame[['condition', column]].replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return np.nan, np.nan, 0, 0
    groups = [g[column].to_numpy(float) for _, g in x.groupby('condition', sort=True)]
    mean = np.mean([a.mean() for a in groups])
    variance = np.mean([np.mean((a - mean)**2) for a in groups])
    return float(mean), float(np.sqrt(variance)), len(x), len(groups)


def paired_interval(full, other, column, draws=5000, seed=1234, total=False):
    """Resample paired episode differences within fixed conditions, not substeps."""
    joined = full[PAIR + [column]].merge(other[PAIR + [column]], on=PAIR,
        suffixes=('_full', '_other'), validate='one_to_one')
    joined = joined.replace([np.inf, -np.inf], np.nan).dropna(subset=[column+'_full',column+'_other'])
    if joined.empty:
        return dict(status='unavailable', pairs=0, conditions=0, full_mean=np.nan,
            comparator_mean=np.nan, difference=np.nan, ci_low=np.nan, ci_high=np.nan)
    groups = [g for _, g in joined.groupby('condition', sort=True)]
    full_mean = np.mean([g[column+'_full'].mean() for g in groups])
    other_mean = np.mean([g[column+'_other'].mean() for g in groups])
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for g in groups:
        delta = (g[column+'_full']-g[column+'_other']).to_numpy()
        boot += delta[rng.integers(len(delta), size=(draws, len(delta)))].mean(axis=1)/len(groups)
    # Counts: standardized total for this matched episode budget. Equal-condition
    # weighting is retained when an incomplete dataset has unequal group sizes.
    scale = len(joined) if total else 1
    lo,hi = np.quantile(boot*scale,[.025,.975])
    return dict(status='ok',pairs=len(joined),conditions=len(groups),
        full_mean=float(full_mean*scale),comparator_mean=float(other_mean*scale),
        difference=float((full_mean-other_mean)*scale),ci_low=float(lo),ci_high=float(hi))


def export_tables(results, draws=5000, seed=1234):
    results = Path(results)
    # Notebook refresh uses compact results only, never raw trajectories.
    severity_path = results / 'joint_violation_severity.csv'
    if severity_path.exists():
        from liquid_collection.rss_joint_severity import export_magnitude_table
        export_magnitude_table(pd.read_csv(severity_path), results)
    if draws < 1:
        raise ValueError('Bootstrap draws must be positive')
    episodes = pd.read_csv(results/'per_episode.csv')
    if episodes.episode_key.duplicated().any() or episodes.duplicated(['approach',*PAIR]).any():
        raise ValueError('Duplicate episode identities')
    methods = sorted(episodes.approach.unique())
    common = set.intersection(*(set(g.condition) for _,g in episodes.groupby('approach')))
    episodes = episodes[episodes.condition.isin(common)].copy()
    constraints = pd.read_csv(results/'joint_constraints_per_episode.csv')
    constraints = constraints[constraints.joint=='ALL']
    physical = constraints.pivot(index='episode_key', columns='signal', values='violation_time_fraction')*100
    physical = episodes[['approach','episode_key',*PAIR]].merge(physical,on='episode_key',how='left',validate='one_to_one')
    qp = episodes.copy()
    for col in QP:
        if col not in qp: qp[col] = np.nan
        qp.loc[qp.qp_enabled!=1,col] = np.nan
    families = {'main': (episodes,MAIN), 'physical_limits': (physical,PHYSICAL), 'qp_results': (qp,QP)}
    contrasts=[]; all_stats=[]
    for table,(frame,spec) in families.items():
        displayed_methods = [m for m in methods if m in ('rss_full','rss_qp_no_post')] if table=='qp_results' else methods
        numeric=[];formatted=[]
        for method in displayed_methods:
            g=frame[frame.approach==method].copy()
            row={'Method':method,'Episodes':len(g),'Conditions':g.condition.nunique()}
            display=row.copy()
            for col,(label,unit,is_count) in spec.items():
                if col not in g:g[col]=np.nan
                mean,std,n,c=balanced_stats(g,col)
                name=label if unit=='1' else f'{label} ({unit})'
                row[name+' mean']=mean;row[name+' std']=std
                row[name+' episodes']=n;row[name+' conditions']=c
                if is_count:
                    total=float(g[col].sum(min_count=1))
                    row[name+' total']=total
                    # Some spreadsheet/paste importers split on semicolons as
                    # well as commas. Keep a count and its episode SD in one
                    # delimiter-free display cell; numeric exports are unchanged.
                    display[name]=f'{total:g} total ({mean:.3f} ± {std:.3f}/episode)' if n else 'N/A'
                else:
                    display[name]=f'{mean:.4f} ± {std:.4f}' if n else 'N/A'
                all_stats.append(dict(table=table,approach=method,metric=col,label=label,
                    units=unit,mean=mean,std=std,episodes=n,conditions=c))
            numeric.append(row);formatted.append(display)
        pd.DataFrame(numeric).to_csv(results/(table+'_table.csv'),index=False)
        pd.DataFrame(formatted).to_csv(results/(table+'_table_display.csv'),index=False)
        for method in methods:
            if method=='rss_full':continue
            for col,(label,unit,is_count) in spec.items():
                if col not in frame:frame[col]=np.nan
                result=paired_interval(frame[frame.approach=='rss_full'],frame[frame.approach==method],
                    col,draws,seed,is_count)
                contrasts.append(dict(table=table,reference='rss_full',comparator=method,
                    metric=col,label=label,units=unit,estimand='matched-budget count difference' if is_count else 'condition-balanced mean difference',
                    **result))
    pd.DataFrame(all_stats).to_csv(results/'table_metric_statistics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(results/'full_vs_others_bootstrap.csv',index=False)
    definitions=dict(bootstrap_draws=draws,bootstrap_seed=seed,confidence=.95,
        matching='material × requested volume × assigned terrain; pairs use campaign/episode/scenario IDs',
        bootstrap='Paired episode resampling within each fixed condition; percentile CI for Full minus comparator. Not multiple training seeds. No multiple-comparison correction.',
        std='Condition-balanced population SD of episode-level metrics (includes between-condition spread), not standard error or physics-substep SD.',
        counts='Tables show observed totals plus mean ± SD per episode. Count contrasts use condition-balanced per-episode difference times the matched episode budget; equal-size conditions reproduce raw total differences.',
        limits='Any-joint violation percentage of valid recorded physics intervals per episode; existing physical limits and tolerance. Requested position is recorded issued/clipped/delayed target, not unavailable raw position request. Requested torque is pre-clipping requested_total_torque_Nm; measured torque is applied actuator readback.',
        qp='Environment-level valid QP outcomes, not backend batched calls or solver iterations. Stage 0 primary, 1 recovery, 2 analytic clipping fallback. Post-solve correction cap clipping is separate. Applied torque correction L2 is norm(executed_torque_Nm - nominal_torque_Nm) on QP-selected rows after execution blending/clipping/actuator limits, averaged within episode then equally across conditions. It is not alpha.',
        missing='Finite matched pairs only; per-metric counts included. Unavailable targets or non-QP comparators yield N/A, never fabricated zeros.',
        comparisons=len(contrasts),common_conditions=len(common))
    (results/'table_statistics_definitions.json').write_text(json.dumps(definitions,indent=2)+'\n')
    return pd.DataFrame(contrasts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--height-target',type=float,help='Explicit common target in m; refresh height errors from recorded control samples')
    args=p.parse_args()
    if args.height_target is not None:refresh_height_metrics(args.results,args.height_target)
    export_tables(args.results,args.bootstrap,args.seed)
    print(f'Updated compact tables and Full contrasts in {args.results}')


if __name__=='__main__':main()
