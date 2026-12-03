from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scripts.liquid_tcn_experiments.replay_common import MotionSpline, combine_inertia, tank_inertia, metrics


def motion(times):
    xyz=np.stack((times**2, times*0, times*0+.5),-1)
    vel=np.stack((2*times,times*0,times*0,times*0,times*0,times*0+.3),-1)
    quat=Rotation.from_rotvec(np.stack((times*0,times*0,.3*times),-1)).as_quat()[:,[3,0,1,2]]
    return dict(time=times,position=xyz[:,None],velocity_world=vel[:,None],quaternion_wxyz=quat[:,None])


def test_interpolation_position_twist_and_no_extrapolation():
    spline=MotionSpline(motion(np.arange(201)*.005))
    t=np.arange(800)*.00125
    x,q,v=spline.at(t)
    np.testing.assert_allclose(x[:,0],t*t,atol=1e-10)
    np.testing.assert_allclose(v[:,0],2*t,atol=1e-10)
    np.testing.assert_allclose(v[:,5],.3,atol=1e-10)
    with pytest.raises(ValueError,match='extrapolation'):spline.at(1.1)


def test_reset_crossing_invalid_times_and_nonfinite_rejected():
    data=motion(np.arange(10)*.005);data['time'][5]=0
    with pytest.raises(ValueError):MotionSpline(data)
    data=motion(np.arange(10)*.005);data['velocity_world'][3]=np.nan
    with pytest.raises(ValueError):MotionSpline(data)


def test_parallel_axis_independent_point_pair():
    # Two finite-radius spheres separated by 2 m along X: independently known.
    mass,com,inertia=combine_inertia([2,2],[[-1,0,0],[1,0,0]],[np.eye(3)*.008]*2)
    assert mass==4
    np.testing.assert_array_equal(com,0)
    np.testing.assert_allclose(inertia,np.diag([.016,4.016,4.016]))


def test_tank_translation_invariant_central_inertia():
    p=dict(scale_x=1.5,scale_y=1.6,scale_z=1.3,mount_offset=[0,0])
    m,c,i=tank_inertia(p,.06)
    m2,c2,i2=tank_inertia(dict(p,mount_offset=[.4,-.3]),.26)
    assert m==m2 and m>0
    np.testing.assert_allclose(c2-c,[.4,-.3,.2])
    np.testing.assert_allclose(i,i2,atol=1e-12)


def test_empty_evidence_is_not_zero_error():
    assert metrics(np.empty((0,3)))['rmse'] is None
    with pytest.raises(ValueError):metrics([[np.nan,0,0]])


def test_genesis_rotational_dofs_are_not_world_angular_velocity():
    import torch
    from scripts.liquid_tcn_experiments.replay_common import genesis_free_velocity
    r=Rotation.from_euler('y',90,degrees=True)
    q=torch.tensor(r.as_quat()[[3,0,1,2]][None])
    v=torch.tensor([[1.,2.,3.,0.,0.,2.]],dtype=q.dtype)
    dofs=genesis_free_velocity(q,v).numpy()[0]
    np.testing.assert_allclose(dofs[:3],[1,2,3])
    np.testing.assert_allclose(dofs[3:],[-2,0,0],atol=1e-12)
    np.testing.assert_allclose(r.apply(dofs[3:]),v.numpy()[0,3:],atol=1e-12)


def test_production_finetune_is_not_imported():
    root=Path(__file__).parents[1]/'scripts/liquid_tcn_experiments'
    for name in ('smoke_isaac.py','isaac_support.py','smoke_sph_replay.py'):
        text=(root/name).read_text()
        assert 'from rsl_rl.liquid_surrogate' not in text
        assert 'train_hardpact_finetune' not in text


def test_campaign_requires_validation_but_exp1_precedes_it():
    import inspect
    from scripts.liquid_tcn_experiments.run_sequential import main
    source=inspect.getsource(main)
    assert source.index("'--assessment-only'")<source.index('validate_gate(a.validation)')
    assert "CUDA_VISIBLE_DEVICES')!='1'" in source


def test_reduced_campaign_retains_matched_predeclared_scenarios():
    from scripts.liquid_tcn_experiments.run_sequential import selected_scenarios
    scenarios=list(range(10))
    assert selected_scenarios(scenarios,3)==[0,1,2]
    assert len(selected_scenarios(scenarios,3))*4*3==36
    assert selected_scenarios(scenarios,10)==scenarios
    for count in (0,11):
        with pytest.raises(ValueError):selected_scenarios(scenarios,count)


def test_worker_resume_integrity_and_no_overwrite(tmp_path,monkeypatch):
    from scripts.liquid_tcn_experiments import run_sequential as runner
    from scripts.liquid_tcn_experiments.replay_common import atomic_json
    calls=[]
    def fake(command,log):
        calls.append(command);path=Path(command[-1]);path.mkdir()
        atomic_json(path/'result.json',{'status':'passed'})
        (path/'motion.npz').write_bytes(b'owned trace')
    monkeypatch.setattr(runner,'run',fake)
    old=tmp_path/'attempt-0000';old.mkdir();(old/'partial').write_text('interrupted')
    result=runner.worker(tmp_path,['python','worker'],'motion.npz')
    assert result.name=='attempt-0001' and len(calls)==1
    assert runner.worker(tmp_path,['python','worker'],'motion.npz')==result
    assert len(calls)==1 and (old/'partial').read_text()=='interrupted'
    with pytest.raises(ValueError,match='inputs changed'):
        runner.worker(tmp_path,['python','different'],'motion.npz')
    (result/'motion.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt'):
        runner.worker(tmp_path,['python','worker'],'motion.npz')


def test_zero_consistency_is_independent_static_support(tmp_path):
    from scripts.liquid_tcn_experiments.assess_replay import consistency
    source=Path('/home/oyoungquist/Research/TCN_Liquid_Surrogate/src')
    if not source.exists():pytest.skip('TCN assessment package not installed')
    n=81;mass=4.;heads=np.zeros((n,5,3));states=np.zeros((n,13))
    states[:,2]=.5;states[:,3]=1
    # Stationary fluid COM offset with its independently known gravity wrench.
    heads[:,0,2]=-mass*9.81;heads[:,2]=[.1,0,.2]
    heads[:,1]=np.cross(heads[:,2],heads[:,0])
    prop=np.zeros(24);prop[3]=mass;prop[6:9]=.3
    result=consistency(heads,states,np.ones(n,bool),prop,source)
    for key in ('short','long'):
        assert result[key]['valid_count']>0
        np.testing.assert_allclose(result[key]['normalized_vector_rms_by_equation'],0,atol=1e-10)


def test_assessment_rejects_other_motion_before_loading_arrays(tmp_path):
    from scripts.liquid_tcn_experiments.assess_replay import assess
    import json
    motion=tmp_path/'motion.npz';motion.write_bytes(b'another trajectory')
    (tmp_path/'result.json').write_text(json.dumps({'motion_sha256':'wrong'}))
    with pytest.raises(ValueError,match='exact recorded motion'):
        assess(motion,tmp_path/'reactions.npz',tmp_path/'out',tmp_path)
