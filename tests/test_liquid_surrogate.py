"""Simulator-independent tests; real exported model for cache/reset parity."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import unittest
import numpy as np
import torch
from rsl_rl.liquid_surrogate import (LiquidConfig,LiquidSurrogate,curriculum,
    rotate,inverse_rotate,wrench_to_world,validate_properties,remaining_liquid_iterations,
    assert_full_liquid_qp,configuration_from_saved,initialize_liquid_episode_ages)
ROOT=Path(__file__).resolve().parents[1]


class LiquidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def model(self,n=2):
        return LiquidSurrogate(LiquidConfig(bundle_path=str(ROOT/'container_exports/go2_hardpact_finetune_tcn_bundle')),n,'cpu',.005,.02)

    def test_8000_budget_and_resume_boundaries(self):
        c=LiquidConfig();c.validate()
        self.assertEqual(c.total_iterations,8000)
        for i in (0,499,500,999,1000,3499,3500,7999,8000):
            self.assertEqual(remaining_liquid_iterations(c,16000+i,16000),8000-i)
            expected=curriculum(c,i,2.0676245689)
            restored=LiquidConfig(**deepcopy(vars(c)))
            self.assertEqual(curriculum(restored,i,2.0676245689),expected)
        self.assertEqual(c.total_iterations-c.warmup_iterations-c.ramp_iterations,4500)
        self.assertEqual(remaining_liquid_iterations(c,24001,16000),0)
        with self.assertRaises(ValueError):remaining_liquid_iterations(c,15999,16000)

    def test_startup_episode_ages_are_one_time_and_do_not_age_liquid(self):
        env=SimpleNamespace(episode_length_buf=torch.zeros(4096,dtype=torch.long),
            max_episode_length=1000,liquid=SimpleNamespace(config=LiquidConfig(),
            steps=torch.zeros(4096,dtype=torch.long)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            expected=torch.randint_like(env.episode_length_buf,high=1000)
            torch.manual_seed(42)
            report=initialize_liquid_episode_ages(env)
            torch.testing.assert_close(env.episode_length_buf,expected)
            self.assertTrue((env.episode_length_buf>=976).any())  # first rollout timeouts
            self.assertFalse(env.liquid.steps.any())
            rng=torch.get_rng_state().clone()
            env.episode_length_buf[0]=0  # ordinary partial reset must stay zero
            self.assertEqual(initialize_liquid_episode_ages(env),report)
            self.assertEqual(env.episode_length_buf[0],0)
            torch.testing.assert_close(torch.get_rng_state(),rng)
        disabled=SimpleNamespace(episode_length_buf=torch.zeros(2,dtype=torch.long),
            max_episode_length=1000,liquid=env.liquid)
        rng=torch.get_rng_state().clone()
        self.assertFalse(initialize_liquid_episode_ages(disabled,False)['randomized_initial_episode_age'])
        self.assertFalse(disabled.episode_length_buf.any())
        torch.testing.assert_close(torch.get_rng_state(),rng)

    def test_saved_configuration_does_not_inherit_new_defaults(self):
        from types import SimpleNamespace
        template=SimpleNamespace(new_flag=True,control=SimpleNamespace(gains={'hip':99},new_flag=True))
        saved={'control':{'gains':{'hip':20}},'seed':1}
        restored=configuration_from_saved(template,saved)
        self.assertFalse(hasattr(restored,'new_flag'))
        self.assertFalse(hasattr(restored.control,'new_flag'))
        self.assertEqual(restored.control.gains,{'hip':20})
        restored.control.gains['hip']=30
        self.assertEqual(saved['control']['gains']['hip'],20)

    def test_full_qp_startup_uses_restored_progress(self):
        from rsl_rl.algorithms.hard_pact_qp import HardPACTQPConfig
        from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
        c=HardPACTQPConfig(enabled=True,qp_update_mode='curriculum_substeps',
            intervention_extra_strength_enabled=True,intervention_extra_strength_start=.25,
            correction_ramp_enabled=True,correction_ramp_duration=500)
        s=QPCurriculum(c,1000)
        with self.assertRaises(ValueError):assert_full_liquid_qp(s,16000,.005,4)
        s.intervention.progress=1.;s.intervention.snapshot_iteration=-1
        a=assert_full_liquid_qp(s,16001,.005,4)
        self.assertEqual(a['additional_alpha'],1.)
        saved=deepcopy(s.state_dict());t=QPCurriculum(c,1000);t.load_state_dict(saved)
        self.assertEqual(a,assert_full_liquid_qp(t,16002,.005,4))
        self.assertEqual(t.cfg,c)
        with self.assertRaises(ValueError):assert_full_liquid_qp(t,16003,.005,3)

    def test_frame_sign_explicit_moment(self):
        q=torch.tensor([[0.,0.,math.sqrt(.5),math.sqrt(.5)]])
        w=torch.tensor([[2.,0.,-20.,3.,0.,0.]])
        torch.testing.assert_close(wrench_to_world(q,w),torch.tensor([[0.,2.,-20.,0.,3.,0.]]),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(inverse_rotate(q,rotate(q,w[:,:3])),w[:,:3],atol=1e-5,rtol=1e-5)

    def test_property_bank_curriculum_resume(self):
        x=self.model();validate_properties(x.bank.numpy())
        c=x.config
        self.assertEqual(curriculum(c,0,x.minimum_mass)['mass_cap_kg'],x.minimum_mass)
        self.assertEqual(curriculum(c,499,x.minimum_mass)['phase'],'warmup')
        self.assertEqual(curriculum(c,500,x.minimum_mass)['phase'],'loading')
        self.assertEqual(curriculum(c,1000,x.minimum_mass)['mass_cap_kg'],3.)
        self.assertEqual(curriculum(c,3500,x.minimum_mass)['phase'],'settling')
        self.assertEqual(curriculum(c,3500,x.minimum_mass)['gain'],1.)
        self.assertEqual(curriculum(c,3500,x.minimum_mass)['mass_cap_kg'],8.)
        x.start_stage(1234);x.begin_iteration(4734)
        state=deepcopy(x.state_dict());y=self.model();y.load_state_dict(state)
        self.assertEqual(y.schedule,x.schedule)
        q=torch.tensor([[0.,0.,0.,1.]]).repeat(2,1);v=torch.zeros(2,6)
        x.reset(torch.arange(2),q,v);y.reset(torch.arange(2),q,v)
        env=SimpleNamespace(episode_length_buf=torch.zeros(2,dtype=torch.long),
            max_episode_length=1000,liquid=y)
        initialize_liquid_episode_ages(env)
        self.assertEqual(y.origin_iteration,state['origin_iteration'])
        self.assertEqual(y.local_iteration,state['local_iteration'])
        self.assertEqual(y.schedule,x.schedule)
        torch.testing.assert_close(y.rng.get_state(),x.rng.get_state())
        torch.testing.assert_close(x.indices,y.indices)
        self.assertFalse(y.steps.any())
        broken=deepcopy(state);broken['contract']['assets']['model.pt']='different'
        with self.assertRaises(ValueError):y.load_state_dict(broken)

    def test_warmup_reset_cache_and_frozen_parameters(self):
        x=self.model();q=torch.tensor([[0.,0.,0.,1.]]).repeat(2,1)
        v=torch.tensor([[.2,0.,0.,0.,0.,.1],[0.,.1,0.,0.,0.,-.2]])
        x.reset(torch.arange(2),q,v)
        env=SimpleNamespace(episode_length_buf=torch.zeros(2,dtype=torch.long),
            max_episode_length=1000,liquid=x)
        initialize_liquid_episode_ages(env)
        # Even a timeout age past the burn-in must not enable the TCN early.
        env.episode_length_buf.fill_(999)
        raw=x.motion(q,v);r=x.cache.model.config.receptive_field
        with torch.inference_mode():
            p=x.cache.norm.normalize('properties',x.bank[x.indices])
            sequence=x.cache.model(x.cache.norm.normalize('motion',raw[:,None].expand(-1,r,-1)),p)
            predicted=x.cache.norm.denormalize('targets',sequence[:,-1]).flatten(1)[:,:12]
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in x.cache.model.parameters()))
        self.assertFalse(x.step(q,v).any());self.assertTrue(x.valid.all())
        torch.testing.assert_close(x.last_output,predicted,atol=5e-4,rtol=5e-4)
        for _ in range(150):self.assertFalse(x.step(q,v).any())
        self.assertTrue(x.step(q,v).abs().any())
        other=[b[1].clone() for b in x.cache.caches+x.cache.histories if b is not None]
        age=x.cache.age[1].clone();cursor=x.cache.cursor;steps=x.steps[1].clone()
        x.reset(torch.tensor([0]),q[:1],v[:1])
        for a,b in zip(other,[b[1] for b in x.cache.caches+x.cache.histories if b is not None]):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(x.cache.cursor,cursor);self.assertEqual(x.cache.age[1],age);self.assertEqual(x.steps[1],steps)
        self.assertFalse(x.step(q,v)[0].any());self.assertTrue(x.last_wrench[1].abs().any())
        x.complete_control(v+1)
        torch.testing.assert_close(x.held,torch.full_like(v,50.))
        x.reset(torch.tensor([0]),q[:1],v[:1])
        self.assertFalse(x.held[0].any());torch.testing.assert_close(x.anchor[0],v[0])
        v[0,0]=float('nan');self.assertFalse(x.step(q,v)[0].any());self.assertFalse(x.valid[0])


if __name__=='__main__':unittest.main()
