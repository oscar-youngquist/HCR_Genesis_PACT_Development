"""Explicit XYZ scenarios and terminal-safe metrics, without a simulator."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('targeted_test',ROOT/'legged_gym/utils/pilot_targeted_eval.py')
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)


def fixture():
    c=u.config();trial=next(r for r in u.manifests(c,u.scenarios(c,[.6,0,0])) if r['condition']=='P4_nx_ny')
    t=np.arange(1,801)*.02;n=len(t);zero=np.zeros((n,3))
    d=dict(time=t,alive_for_metrics=np.ones(n,bool),failure=np.zeros(n,bool),failure_reasons=np.zeros((n,8),bool),
        ee_task=zero.copy(),reference_task=zero.copy(),nominal_task=zero.copy(),base_reference=zero.copy(),
        base_world=zero.copy(),base_measured=zero.copy(),base_quat_xyzw=np.tile([0,0,0,1],(n,1)),
        applied_force_world=zero.copy(),gates=zero.copy(),workspace_gate=zero.copy(),joint_gate=zero.copy(),
        collision_gate=zero.copy(),clipped=np.zeros(n,bool),reference_stage_raw_displacement=zero.copy(),
        reference_stage_nominal_position=zero.copy(),reference_stage_accepted_position=zero.copy())
    # Fixed bias is removed from displacement, not from absolute tracking error.
    d['ee_task'][:]=[.04,.03,.02]
    loaded=(t>6)&(t<=10)
    d['ee_task'][loaded]+=[-.1,-.06,.01];d['reference_task'][loaded,0]=-.14
    d['reference_stage_raw_displacement'][loaded,0]=-.141421356237
    return c,trial,d


class TargetedTests(unittest.TestCase):
    def test_manifest_profiles_pairing_and_demands(self):
        c=u.config();records=u.scenarios(c,[.6,0,0]);rows=u.manifests(c,records)
        self.assertEqual(len(records),26);self.assertEqual(len(rows),78)
        self.assertEqual(sum(r['force_amplitude_n']>0 for r in records),22)
        self.assertEqual(len({r['pair_hash'] for r in rows}),3)
        self.assertEqual(rows,u.manifests(c,records))
        for r in records:
            f=np.array(r['force_vector_task_n']);p=np.array(r['profile'])
            self.assertTrue(np.all(p[6:]==0))
            self.assertAlmostEqual(np.linalg.norm(f),r['force_amplitude_n'])
            demand=.005*f*u.selected_coefficients(p,f)
            self.assertLessEqual(np.linalg.norm(demand),.2000001)
            if r['condition']=='P4_nx_ny': np.testing.assert_allclose(demand,[-.2/2**.5,0,0])
            if r['condition']=='P2_pz': np.testing.assert_allclose(demand,[0,0,.2])
            if r['condition']=='P2_nz': np.testing.assert_allclose(demand,[0,0,0])

    def test_frame_and_interval_alignment(self):
        np.testing.assert_allclose(u.world_force([40,0,3],np.pi/2),[0,40,3],atol=1e-10)
        self.assertTrue(u.window_mask(np.array([5.]),[4,5])[0])
        self.assertFalse(u.window_mask(np.array([5.]),[5,6])[0])
        np.testing.assert_allclose(u.shared.force_scale(np.array([5,6,10,11]),u.config()),[0,1,1,0])

    def test_xyz_metrics_bias_and_failure_denominators(self):
        c,tr,d=fixture();summary,rows=u.analyze_trial(d,tr,c,.02)
        x,y,z=[next(r for r in rows if r['window']=='settled_plateau' and r['axis']==a) for a in 'xyz']
        self.assertAlmostEqual(x['measured_displacement_m'],-.1)
        self.assertAlmostEqual(x['reference_rmse_m'],.08)
        self.assertEqual(y['axis_role'],'protected');self.assertAlmostEqual(y['measured_peak_excursion_m'],.06)
        self.assertEqual(z['axis_role'],'unloaded');self.assertAlmostEqual(z['measured_displacement_m'],.01)
        self.assertEqual(x['samples'],150);self.assertTrue(summary['baseline_complete'])
        d['alive_for_metrics'][450:]=False;d['failure'][450]=True;d['failure_reasons'][450,0]=True
        d['ee_task'][450:]=100
        summary,rows=u.analyze_trial(d,tr,c,.02)
        x=next(r for r in rows if r['window']=='settled_plateau' and r['axis']=='x')
        self.assertTrue(summary['failed']);self.assertEqual(x['samples'],100)
        self.assertFalse(x['window_complete']);self.assertAlmostEqual(x['measured_displacement_m'],-.1)
        late=next(r for r in rows if r['window']=='late_recovery')
        self.assertIsNone(late['reference_rmse_m'])
        with tempfile.TemporaryDirectory() as path:
            u.export(path,[summary],rows)
            self.assertEqual(json.loads((Path(path)/'summary.json').read_text())['failures'],1)

    def test_missing_baseline_and_trial_weighting(self):
        c,tr,d=fixture();d={k:v[:3] for k,v in d.items()}
        d['failure'][-1]=True;d['alive_for_metrics'][-1]=False
        summary,rows=u.analyze_trial(d,tr,c,.02)
        self.assertTrue(summary['setup_tracking_failed']);self.assertIsNone(rows[0]['measured_displacement_m'])
        r=rows[0];a=dict(r,reference_mae_m=1.,samples=1);b=dict(r,reference_mae_m=3.,samples=100)
        stats=u.aggregate([a,b])[0]['metrics']['reference_mae_m']
        self.assertEqual(stats['mean'],2);self.assertAlmostEqual(stats['sd'],2**.5)

    def test_production_cli_and_legacy_defaults(self):
        s=importlib.util.spec_from_file_location('targeted_entry',ROOT/'legged_gym/scripts/eval_b1z1_pilot_compliance.py')
        entry=importlib.util.module_from_spec(s);s.loader.exec_module(entry)
        args=entry.parser().parse_args(['--targeted','--output-dir','unused'])
        self.assertEqual(args.num_envs,64);self.assertEqual(args.repetitions,3);self.assertFalse(args.candidate)
        with self.assertRaises(ValueError): entry.main(['--targeted','--candidate','--output-dir','unused'])

    def test_plot_exports_without_policy(self):
        import matplotlib
        matplotlib.use('Agg')
        c,_,data=fixture();records=u.scenarios(c,[.6,0,0]);trials=u.manifests(c,records,1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);summaries=[];rows=[]
            for trial in trials:
                summary,part=u.analyze_trial(data,trial,c,.02);summaries.append(summary);rows.extend(part)
                folder=root/'seed_0'/trial['condition'];folder.mkdir(parents=True)
                np.savez_compressed(folder/'trial_0000.npz',**data)
            u.export(root,summaries,rows)
            (root/'episodes.json').write_text(json.dumps(summaries))
            (root/'metadata.json').write_text(json.dumps(dict(conditions=[r['condition'] for r in records])))
            u.plot(root)
            self.assertEqual(len(list((root/'plots').glob('*'))),6)
            self.assertTrue(all(p.stat().st_size>1000 for p in (root/'plots').glob('*')))

    def test_saved_recording_audit_detects_force_mismatch(self):
        c,trial,d=fixture();n=len(d['time']);dt=.02
        d.update(interval_start=d['time']-dt,valid_transition=np.ones(n,bool),reference_advances=np.ones(n),
            base_force_world=np.zeros((n,3)),base_moment_world=np.zeros((n,3)),nominal_commands=np.zeros((n,6)),
            force_start_yaw=np.ones(n)*.2,profile=np.tile(trial['profile'],(n,1)))
        f=np.array(trial['force_vector_task_n'])*u.shared.force_scale(d['interval_start'],c)[:,None]
        d['applied_force_world']=u.world_force(f,d['force_start_yaw']);d['reference_stage_force_task']=f
        d['reference_stage_raw_displacement']=f*u.selected_coefficients(trial['profile'],trial['force_vector_task_n'])*.005
        trial['actual_initial_state']=[0.,0.,1.]
        summary,rows=u.analyze_trial(d,trial,c,dt)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'seed_0'/trial['condition'];folder.mkdir(parents=True)
            file=folder/'trial_0000.npz';np.savez_compressed(file,**d)
            meta=dict(control_dt=dt,evaluation_config=c,saved_contract={'environment':{'compliance':{'ee_gain':[.005]*3}}},
                      policy_hash_before='same',policy_hash_after='same')
            for name,value in [('metadata',meta),('episodes',[summary]),('trial_manifest',{'0':[trial]})]:
                (root/(name+'.json')).write_text(json.dumps(value))
            self.assertTrue(u.validate_recordings(root)['passed'])
            d['applied_force_world'][10,0]+=1;np.savez_compressed(file,**d)
            with self.assertRaises(AssertionError): u.validate_recordings(root)


if __name__=='__main__': unittest.main()
