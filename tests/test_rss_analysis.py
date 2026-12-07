"""CPU-only analysis arithmetic and accounting; never constructs an environment."""
import numpy as np
import pytest
from liquid_collection.rss_analysis import (Moments, Episode, aggregate, selected,
    mechanical_power, constraint_summary, deduplicate, world_to_body, yaw_to_world,
    chunks, save, filehash, discover, limits_from_urdf)


def test_equation_19_power_cancellation():
    from liquid_collection.rss_analysis import power_cancellation
    pd=np.array([[2.,0.],[10.,0.],[0.,0.],[np.nan,0.]])
    ff=np.array([[-2.,0.],[0.,0.],[0.,0.],[1.,0.]])
    numerator,denominator=power_cancellation(pd,ff,np.ones_like(pd))
    np.testing.assert_allclose(numerator,[4.,0.,0.])
    np.testing.assert_allclose(denominator,[4.,10.,0.])
    assert numerator.sum()/denominator.sum()==pytest.approx(2/7)
    # Sum joint power before taking abs: distinct from per-joint cancellation.
    n,d=power_cancellation(np.array([[2.,-2.]]),np.array([[1.,1.]]),np.ones((1,2)))
    assert n[0]==0 and d[0]==2


def test_additional_campaign_episode_ids_are_condition_scoped():
    from liquid_collection.rss_analysis import episode_identity
    old=episode_identity('full','checkpoint',1,0,'water|4L|slope',42)
    new=episode_identity('full','checkpoint',1,0,'water|12L|slope',42)
    assert old != new
    assert old == episode_identity('full','checkpoint',1,0,'water|4L|slope',42)
    assert len(deduplicate([dict(episode_key=old),dict(episode_key=new)]))==2


def test_moments_and_power_temporal_alignment():
    m=Moments();m.add([1.,-3.,np.nan]);r=m.result()
    assert r['count']==2 and r['mean']==-1 and r['mae']==2
    assert r['rms']==pytest.approx(np.sqrt(5))
    joint,p=mechanical_power(np.array([[2.,-3.]]),np.array([[1.,2.]]),np.array([[3.,4.]]),.1)
    assert joint.tolist()==[[4.,-9.]]
    assert p['signed'][0]*.1==pytest.approx(-.5)
    assert p['positive'][0]==4 and p['negative'][0]==-9 and p['absolute'][0]==13


def test_image_table_control_norms():
    e=Episode(dict(decimation=4),[])
    e.control(dict(control_id=np.array([0,1]),terminal=np.zeros(2,bool),
        velocity_body_m_s=np.array([[3.,4.,-2.],[0.,0.,2.]]),
        omega_body_rad_s=np.array([[3.,4.,-1.],[0.,0.,1.]]),command=np.zeros((2,3)),
        rpy_rad=np.array([[0.,0.,0.],[np.pi/2,0.,0.]])),.02,None,None)
    assert e.metrics['projected_gravity_xy_norm'].result()['mean']==pytest.approx(.5)
    assert e.metrics['roll_pitch_rate_norm_rad_s'].result()['mean']==2.5
    assert e.metrics['vertical_velocity'].result()['mae']==2
    assert e.metrics['planar_error'].result()['mean']==2.5


def test_constraints_denominators_and_tolerance():
    r=constraint_summary(np.array([[0.,2.],[1.,1.],[np.nan,3.]]),[-1,-1],[1,1],.2,0.)
    assert r['n']==2 and r['any']==1
    assert r['hits'].tolist()==[0,1] and r['integral'].tolist()==[0,.2]
    assert constraint_summary(np.array([[1+1e-7,0.]]),[-1,-1],[1,1],.2,1e-5)['any']==0


def test_condition_weighting_not_episode_length_or_condition_count():
    rows=[]
    for method in ['a','b']:
        for condition,errors,lengths in [('x',[1.,3.],[1.,9.]),('y',[10.],[1.])]:
            for err,length in zip(errors,lengths):
                rows.append(dict(approach=method,condition=condition,exposure_s=length,duration_s=length,
                    failure=int(err==10),success=int(err!=10),timeout=int(err!=10),numerical_invalid=0,
                    boundary_censored=0,incomplete=0,**{'planar_error__rms':err,
                    'planar_error__count':length,'planar_error__sum_square':err*err*length}))
    _,overall,coverage=aggregate(rows,bootstrap=20)
    row=overall[(overall.approach=='a')&(overall.aggregation=='condition_balanced_common')].iloc[0]
    assert row['planar_error__rms']==6 and row.physical_failure_pct==50
    pooled=overall[(overall.approach=='a')&(overall.aggregation=='pooled_exposure_all')].iloc[0]
    assert pooled['planar_error__rms']==pytest.approx(np.sqrt(182/11))
    assert pooled.physical_failure_pct==pytest.approx(100/3)
    assert coverage.headline_common.all()


def test_padding_selection_and_duplicate_ids():
    b=dict(episode_id=np.array([[1,-1],[1,2]]),valid_episode=np.array([[1,0],[0,1]],bool),q=np.arange(4).reshape(2,2))
    assert selected(b,1)['q'].tolist()==[0]
    a=dict(episode_key='x',samples=2,source='a')
    assert len(deduplicate([a,dict(a,source='b')]))==1
    with pytest.raises(ValueError):deduplicate([a,dict(a,samples=3)])


def test_episode_timestamp_duplicate_and_reset_isolation():
    identity=dict(decimation=4)
    a=Episode(identity,[]);b=Episode(identity,[])
    row=dict(control_id=np.array([0]),substep_id=np.array([0]))
    a.check(row,'physics');b.check(row,'physics')
    with pytest.raises(ValueError):a.check(row,'physics')
    assert b.previous_target is None


def test_rotations_and_bounded_quantiles():
    q=np.array([[np.sqrt(.5),0,0,np.sqrt(.5)]])
    np.testing.assert_allclose(world_to_body(np.array([[0.,1.,0.]]),q),[[1.,0.,0.]],atol=1e-12)
    np.testing.assert_allclose(yaw_to_world(np.array([[1.,0.,0.]]),q[:,[1,2,3,0]]),[[0.,1.,0.]],atol=1e-12)
    m=Moments(10);m.add(np.arange(100));assert len(m.values)==10 and m.n==100


def test_qp_masks_do_not_count_padding_or_unsolved_rows():
    block=dict(episode_id=np.array([[0,1,-1]]),valid_episode=np.array([[1,1,0]],bool),
               qp_valid=np.array([[1,0,1]],bool),qp_stage=np.array([[1,-1,0]]))
    selected_a=selected(block,0);selected_b=selected(block,1)
    assert (selected_a['qp_valid']&(selected_a['qp_stage']>=0)).sum()==1
    assert (selected_b['qp_valid']&(selected_b['qp_stage']>=0)).sum()==0


def test_durable_partial_reader_and_hash_rejection(tmp_path):
    data=dict(episode_id=np.array([[0,-1]],np.int64),valid_episode=np.array([[True,False]]))
    np.savez_compressed(tmp_path/'chunk.npz',**data)
    schema=dict(version='rss_tensor_chunks_v3',fields={k:[list(v.shape[1:]),'torch.'+str(v.dtype)] for k,v in data.items()})
    save(tmp_path/'schema.json',schema)
    save(tmp_path/'chunks.json',[dict(file='chunk.npz',samples=1,sha256=filehash(tmp_path/'chunk.npz'))])
    assert selected(next(chunks(tmp_path,partial=True)),0)['episode_id'].tolist()==[0]
    with (tmp_path/'chunk.npz').open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt'):list(chunks(tmp_path,partial=True))


def test_discovery_uses_saved_approach_not_nesting(tmp_path):
    for name,method in [('misleading/results/payload','mule'),('other/collection/payload','rss_pos_ppo')]:
        p=tmp_path/name;(p/'control').mkdir(parents=True);(p/'physics').mkdir()
        save(p/'metadata.json',dict(approach=method))
    assert {m['approach'] for _,m in discover(tmp_path)}=={'mule','rss_pos_ppo'}


def test_pinned_joint_name_order(tmp_path):
    p=tmp_path/'robot.urdf'
    p.write_text('<robot name="test"><joint name="b" type="revolute"><limit lower="-2" upper="2" velocity="4" effort="6"/></joint><joint name="a" type="revolute"><limit lower="-1" upper="1" velocity="3" effort="5"/></joint></robot>')
    limits=limits_from_urdf(p,['a','b'])
    assert limits['torque'].tolist()==[5,6] and limits['lower'].tolist()==[-1,-2]


def test_actual_episode_qp_counts_and_no_cross_episode_slew():
    n=3;z=lambda width:np.zeros((n,width));names=[str(i) for i in range(12)]
    identity=dict(decimation=4,contact_threshold_n=5)
    e=Episode(identity,names)
    b=dict(control_id=np.array([0,0,0]),substep_id=np.array([0,1,2]),
        applied_actuator_readback_Nm=np.ones((n,12)),before_joint_velocity_rad_s=np.ones((n,12)),
        after_joint_velocity_rad_s=np.ones((n,12)),before_position_world_m=z(3),after_position_world_m=z(3),
        after_joint_position_rad=z(12),position_target_rad=z(12),executed_torque_Nm=np.ones((n,12)),
        nominal_torque_Nm=z(12),qp_valid=np.array([True,True,False]),qp_stage=np.array([0,1,-1]),
        correction_clipped=np.array([True,False,False]),execution_alpha=np.ones(n),objective_valid=np.ones(n,bool))
    e.physics(b,.005,dict(lower=np.full(12,-2),upper=np.full(12,2),velocity=np.full(12,10),torque=np.full(12,10)),1e-5)
    assert e.qp['updates']==2 and e.qp['primary']==1 and e.qp['recovery']==1
    assert e.energy['absolute']==pytest.approx(12*3*.005)
    assert e.metrics['position_target_slew_rad_s'].n==24
    fresh=Episode(identity,names)
    b={k:v[:1] for k,v in b.items()};fresh.physics(b,.005,dict(lower=np.full(12,-2),upper=np.full(12,2),velocity=np.full(12,10),torque=np.full(12,10)),1e-5)
    assert fresh.metrics['position_target_slew_rad_s'].n==0


def test_terminal_requires_final_physics_substep():
    e=Episode(dict(approach='a',episode_key='x',condition='c',decimation=4,qp_configured=False),[])
    e.samples=1;e.terminal_tick=0;e.physics_last=0;e.last_physics_key=(0,2)
    assert e.finish(.02)[0]['incomplete']==1
    e.last_physics_key=(0,3)
    assert e.finish(.02)[0]['complete']==1
