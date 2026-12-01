"""Frozen-checkpoint diagnostics, with no simulator initialization."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('frozen',ROOT/'legged_gym/utils/pilot_frozen_diagnostics.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


class FrozenTests(unittest.TestCase):
    def setUp(self):
        self.saved=dict(joint_armature_range=[0,.03],joint_friction_range_end=[0,.2],
            joint_damping_range_end=[0,.8],joint_stiffness_range_end=[0,0],
            randomize_joint_stiffness=False,kp_range=[.8,1.2],kd_range=[.8,1.2],
            motor_strength_range=[.85,1.15])

    def test_midpoints_all_modes_and_unrelated_settings(self):
        for mode in ('targeted','matrix','native','legacy'):
            cfg=NS(domain_rand=NS(**copy.deepcopy(self.saved),friction_range=[.3,2.],ctrl_delay_step_range=[0,1]))
            e=d.configure_joint_midpoints(cfg,self.saved)
            self.assertEqual([e[k]['value'] for k in ('armature','friction','damping')],[.015,.1,.4])
            self.assertEqual(cfg.domain_rand.joint_damping_range_start,[.4,.4])
            self.assertTrue(cfg.domain_rand.randomize_pd_gain)
            self.assertFalse(cfg.domain_rand.randomize_joint_stiffness)
            self.assertEqual(cfg.domain_rand.friction_range,[.3,2.])
            self.assertEqual(cfg.domain_rand.ctrl_delay_step_range,[0,1])
        self.assertEqual(self.saved['joint_damping_range_end'],[0,.8])

    def test_backend_readback_and_reset_persistence(self):
        cfg=NS(domain_rand=NS(**self.saved),asset=NS(dof_names=['b','a']))
        e=d.configure_joint_midpoints(cfg,self.saved)
        view=NS(**{name:(lambda v=value:torch.full((2,2),v)) for name,value in
            [('get_dof_armatures',.015),('get_dof_friction_coefficients',.1),
             ('get_dof_dampings',.4),('get_dof_stiffnesses',0.)]})
        sim=NS(_robot=NS(root_physx_view=view),_dof_indices=[1,0],_cfg=cfg,
               _kp_scale=torch.ones(2,2),_kd_scale=torch.ones(2,2),_motor_strength=torch.ones(2,2))
        for label in ('creation','partial_reset','full_reset'):
            self.assertTrue(d.read_joint_properties(sim,e,label)['verified'])
        view.get_dof_friction_coefficients=lambda:torch.ones(2,2)*9
        view.get_dof_friction_properties=lambda:torch.tensor([.1,0,0]).expand(2,2,3)
        self.assertTrue(d.read_joint_properties(sim,e,'sim5')['verified'])
        view.get_dof_dampings=lambda:torch.zeros(2,2)
        with self.assertRaises(AssertionError):d.read_joint_properties(sim,e,'bad_reset')

    def test_matrix_exact_counts_profiles(self):
        rows=d.matrix_scenarios(None,{'force_n':40})
        self.assertEqual(len(rows)*3,84)
        self.assertEqual(sum(r['force_amplitude_n']==0 for r in rows),12)
        for row in rows:
            self.assertEqual(row['profile'][10:],[0,0])
            if row['profile_id']=='S':self.assertEqual(row['profile'][:6],[0]*6)
            np.testing.assert_allclose(np.linalg.norm(row['force_vector_task_n']),row['force_amplitude_n'])

    def test_link_velocity_inverse_transport(self):
        data=dict(ee_task=np.array([[.5,.2,1.]]),ee_velocity_task=np.array([[.1,-.2,.3]]),
                  base_measured=np.array([[.4,.5,2.]]),base_quat_xyzw=np.array([[0,0,np.sqrt(.5),np.sqrt(.5)]]))
        np.testing.assert_allclose(d.link_velocity_world(data),[[-1.3,.1,.3]],atol=1e-12)

    def test_policy_rng_and_mean_parity(self):
        # Load the actual actor module without env/Isaac imports.
        import sys
        sys.path.insert(0,str(ROOT))
        from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT
        actor=ActorCriticB1Z1PACT(93,10,17,93*3,film_v02_enabled=True)
        actor.eval().requires_grad_(False)
        obs=torch.randn(3,93);history=torch.randn(3,279)
        report=d.inference_parity(actor,lambda a,o,h:a.act_inference(o,h),obs,history)
        self.assertEqual(max(report['maximum_errors'].values()),0)
        a,b=copy.deepcopy(actor),copy.deepcopy(actor)
        before=torch.get_rng_state().clone()
        with torch.inference_mode():
            x=d.policy_step(a,obs,history,False,False,torch.Generator().manual_seed(1))
            y=b.act_inference(obs,history)
            torch.testing.assert_close(x,y)
            d.policy_step(a,obs,history,True,True,torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for key,value in actor.state_dict().items():torch.testing.assert_close(value,a.state_dict()[key])

    def test_matched_unloaded_rows_and_missing_values(self):
        spec=importlib.util.spec_from_file_location('report',ROOT/'legged_gym/scripts/analyze_pilot_frozen_diagnostics.py')
        report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
        row=dict(condition='pose0_base0_X_px',trial_id='0',seed='0',axis='x',window='settled_plateau',
                 axis_role='compliant',samples='100',failed='False',measured_displacement_m='.12')
        baseline=dict(row,condition='pose0_base0_X_unloaded',measured_displacement_m='.02')
        result=report.matched_rows([row,baseline])[0]
        self.assertAlmostEqual(result['unloaded_adjusted_measured_displacement_m'],.1)
        self.assertIsNone(result['unloaded_adjusted_reference_displacement_m'])
        self.assertFalse(report.matched_rows([row])[0]['matched_available'])


if __name__=='__main__':unittest.main()
