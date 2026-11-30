"""Simulator-independent tests; real exported model for cache/reset parity."""
from copy import deepcopy
from pathlib import Path
import math
import unittest
import numpy as np
import torch
from rsl_rl.liquid_surrogate import (LiquidConfig,LiquidSurrogate,curriculum,
    rotate,inverse_rotate,wrench_to_world,validate_properties)
ROOT=Path(__file__).resolve().parents[1]


class LiquidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def model(self,n=2):
        return LiquidSurrogate(LiquidConfig(bundle_path=str(ROOT/'container_exports/go2_hardpact_finetune_tcn_bundle')),n,'cpu',.005,.02)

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
        torch.testing.assert_close(x.indices,y.indices)
        self.assertFalse(y.steps.any())
        broken=deepcopy(state);broken['contract']['assets']['model.pt']='different'
        with self.assertRaises(ValueError):y.load_state_dict(broken)

    def test_warmup_reset_cache_and_frozen_parameters(self):
        x=self.model();q=torch.tensor([[0.,0.,0.,1.]]).repeat(2,1)
        v=torch.tensor([[.2,0.,0.,0.,0.,.1],[0.,.1,0.,0.,0.,-.2]])
        x.reset(torch.arange(2),q,v)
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
