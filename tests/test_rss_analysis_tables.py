import numpy as np
import pandas as pd
import pytest
from liquid_collection.rss_analysis_tables import balanced_stats, paired_interval, export_tables


def sample(values,conditions=None):
    n=len(values)
    return pd.DataFrame(dict(condition=conditions or ['c']*n,campaign_seed=[1]*n,
        episode_id=range(n),scenario_seed=np.arange(n)+100,value=values))


def test_condition_balanced_sd_not_sample_count_weighted():
    d=sample([0,0,6],['a','a','b'])
    mean,std,n,c=balanced_stats(d,'value')
    assert (mean,std,n,c)==(3,3,3,2)


def test_common_height_target_not_dependent_on_saved_config(monkeypatch,tmp_path):
    from liquid_collection import rss_analysis as analysis
    monkeypatch.setattr(analysis,'filehash',lambda path:'verified')
    monkeypatch.setattr(analysis,'limits_from_urdf',lambda path,names:dict(
        lower=np.full(12,-2.),upper=np.full(12,2.),velocity=np.full(12,10.),torque=np.full(12,20.)))
    meta=dict(approach='baseline',fk_model=dict(file='robot.urdf',sha256='verified',joint_names=list(range(12))))
    for config in [None,dict(rewards=dict(base_height_target=.4))]:
        assert analysis.settings(tmp_path,meta,config,{})[2]==.38
    assert analysis.settings(tmp_path,meta,None,dict(baseline=dict(height_target_m=.37,reason='explicit analysis override')))[2]==.37


def test_paired_bootstrap_preserves_pairing_and_direction():
    a=sample([1.,100.,4.,8.],['a','a','b','b'])
    b=sample([-1.,98.,2.,6.],['a','a','b','b']).iloc[::-1]
    r=paired_interval(a,b,'value',1000)
    assert r['difference']==2 and r['ci_low']==2 and r['ci_high']==2
    r=paired_interval(a,b,'value',1000,total=True)
    assert r['difference']==8 and r['ci_low']==8 and r['pairs']==4


def test_missing_pairs_are_not_zero_or_unmatched():
    a=sample([1.,np.nan,5.]);b=sample([2.,10.,4.])
    b.loc[2,'scenario_seed']=999
    r=paired_interval(a,b,'value',100)
    assert r['pairs']==1 and r['difference']==-1
    b['value']=np.nan
    assert paired_interval(a,b,'value',100)['status']=='unavailable'


def test_repeatability_and_duplicate_rejection():
    a=sample([1,4,8]);b=sample([0,1,2])
    assert paired_interval(a,b,'value',100)==paired_interval(a,b,'value',100)
    with pytest.raises(pd.errors.MergeError):paired_interval(pd.concat([a,a]),b,'value')


def test_exports_qp_na_and_physical_percent(tmp_path):
    rows=[];constraints=[]
    for method in ['rss_full','rss_qp_no_post','baseline']:
        for i in range(2):
            key=f'{method}{i}';active=method!='baseline'
            rows.append(dict(approach=method,episode_key=key,condition='c',campaign_seed=1,
                episode_id=i,scenario_seed=i,failure=i,qp_enabled=int(active),
                qp_updates=4 if active else 0,qp_updates_per_control=4 if active else np.nan,
                qp_primary=2,qp_recovery=1,qp_fallback=1,qp_clipped=2,
                **{'execution_alpha__mean':.5 if active else np.nan,
                   'correction_vector_norm_Nm__mean':3.+i if active else np.nan}))
            for signal in ['commanded_position','measured_position','requested_torque','applied_torque','measured_velocity']:
                constraints.append(dict(episode_key=key,signal=signal,joint='ALL',violation_time_fraction=.1))
    pd.DataFrame(rows).to_csv(tmp_path/'per_episode.csv',index=False)
    pd.DataFrame(constraints).to_csv(tmp_path/'joint_constraints_per_episode.csv',index=False)
    comparisons=export_tables(tmp_path,100)
    physical=pd.read_csv(tmp_path/'physical_limits_table.csv')
    assert physical['Requested position violations (% time) mean'].eq(10).all()
    qp=pd.read_csv(tmp_path/'qp_results_table.csv')
    assert len(qp)==2 and qp['Solves per control interval (solves/interval) mean'].eq(4).all()
    assert qp['Solves per control interval (solves/interval) std'].eq(0).all()
    assert 'Solves (count) total' not in qp
    assert qp['Applied torque correction L2 (Nm) mean'].eq(3.5).all()
    assert qp['Applied torque correction L2 (Nm) std'].eq(.5).all()
    assert not any('Intervention strength' in col for col in qp)
    assert 'execution_alpha__mean' not in comparisons.metric.values
    assert comparisons.loc[(comparisons.table=='qp_results')&(comparisons.comparator=='baseline'),'status'].eq('unavailable').all()
    for name in ['main','physical_limits','qp_results']:
        path=tmp_path/(name+'_table_display.csv')
        normal=pd.read_csv(path)
        mixed=pd.read_csv(path,sep='[,;]',engine='python')
        pd.testing.assert_frame_equal(normal,mixed)
        assert not normal.columns.str.startswith('Unnamed').any()
        assert ';' not in path.read_text()
    main=pd.read_csv(tmp_path/'main_table_display.csv')
    assert main['# Fail (count)'].eq('1 total (0.500 ± 0.500/episode)').all()
