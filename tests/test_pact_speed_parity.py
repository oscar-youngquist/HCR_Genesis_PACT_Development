"""Exact parity of synchronization-only training optimizations."""
from collections import deque
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch import nn
import legged_gym.envs
from rsl_rl.algorithms.ppo_b1z1_pact import PPO_B1Z1PACT


def reference_spectral(owner,model,sigma_max=1.,n_power_iters=1):
    if not hasattr(owner,'_spec_u'):owner._spec_u={}
    for name,module in model.named_modules():
        if not isinstance(module,nn.Linear):continue
        if name.endswith(('out','mean','var')) or 'critic' in name:continue
        for key,param in module.named_parameters(recurse=False):
            if key!='weight' or param.ndim!=2:continue
            full=f'{name}.{key}' if name else key
            w=param.data
            if full not in owner._spec_u or owner._spec_u[full].shape[0]!=w.shape[0]:
                u=torch.randn(w.shape[0],device=w.device,dtype=w.dtype)
                owner._spec_u[full]=u/(u.norm()+1e-12)
            u=owner._spec_u[full]
            with torch.no_grad():
                for _ in range(n_power_iters):
                    v=w.t().mv(u);v=v/(v.norm()+1e-12)
                    u=w.mv(v);u=u/(u.norm()+1e-12)
                sigma=torch.dot(u,w.mv(v));owner._spec_u[full]=u
                if sigma>sigma_max:param.data.mul_(sigma_max/(sigma+1e-12))


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('threshold',[.1,1.,10.])
def test_spectral_weights_rng_gradients_and_optimizer(device,threshold):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(23)
    model=nn.ModuleDict({'trunk':nn.Sequential(nn.Linear(19,32),nn.Tanh(),nn.Linear(32,8)),
                         'critic':nn.Linear(19,1),'mean':nn.Linear(8,3)}).to(device)
    models=[deepcopy(model),deepcopy(model)];owners=[SimpleNamespace(),SimpleNamespace()]
    optimizers=[torch.optim.Adam(m.parameters(),lr=3e-4) for m in models]
    x=torch.randn(7,19,device=device)
    for step in range(4):
        rng=torch.cuda.get_rng_state() if device=='cuda' else torch.get_rng_state()
        for i,(m,o,opt) in enumerate(zip(models,owners,optimizers)):
            if device=='cuda':torch.cuda.set_rng_state(rng)
            else:torch.set_rng_state(rng)
            (reference_spectral if i==0 else PPO_B1Z1PACT.spectral_normalization)(
                o,m,threshold,n_power_iters=2)
            output=m['mean'](m['trunk'](x))+m['critic'](x)
            opt.zero_grad();output.square().mean().backward();opt.step()
            end=torch.cuda.get_rng_state() if device=='cuda' else torch.get_rng_state()
            if i==0:expected_rng=end.clone();expected_output=output.detach().clone()
            else:
                assert torch.equal(end,expected_rng)
                torch.testing.assert_close(output,expected_output,rtol=0,atol=0)
        for a,b in zip(models[0].parameters(),models[1].parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
        for key in owners[0]._spec_u:
            torch.testing.assert_close(owners[0]._spec_u[key],owners[1]._spec_u[key],rtol=0,atol=0)


def test_spectral_nonfinite_comparison_semantics():
    for value in (float('nan'),float('inf'),0.):
        models=[nn.Linear(2,2,bias=False) for _ in range(2)]
        for m in models:m.weight.data.fill_(value)
        owners=[SimpleNamespace(_spec_u={'weight':torch.ones(2)}) for _ in range(2)]
        reference_spectral(owners[0],models[0]);PPO_B1Z1PACT.spectral_normalization(owners[1],models[1])
        torch.testing.assert_close(models[0].weight,models[1].weight,rtol=0,atol=0,equal_nan=True)


def test_spectral_tied_weights_and_mixed_dtypes():
    model=nn.ModuleDict({'first':nn.Linear(4,4),'second':nn.Linear(4,4),'wide':nn.Linear(4,3).double()})
    model['second'].weight=model['first'].weight
    models=[deepcopy(model),deepcopy(model)];owners=[SimpleNamespace(),SimpleNamespace()]
    for i,fn in enumerate((reference_spectral,PPO_B1Z1PACT.spectral_normalization)):
        torch.manual_seed(19);fn(owners[i],models[i],sigma_max=.1)
    for a,b in zip(models[0].parameters(),models[1].parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for key in owners[0]._spec_u:
        torch.testing.assert_close(owners[0]._spec_u[key],owners[1]._spec_u[key],rtol=0,atol=0)


def test_completed_episode_batching_order_and_empty_rollout():
    from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
    for steps in ([],[0,5,0,120,8]):
        rewards=deque([-.5],maxlen=100);lengths=deque([3.],maxlen=100)
        expected_rewards=deque(rewards,maxlen=100);expected_lengths=deque(lengths,maxlen=100)
        completed=[]
        for step,n in enumerate(steps):
            r=torch.arange(n,dtype=torch.float32)+step/10
            l=torch.arange(n,dtype=torch.float32)+step
            expected_rewards.extend(r.tolist());expected_lengths.extend(l.tolist())
            if n:completed.append(torch.stack((r,l),-1))
        B1Z1PACTRunner._flush_completed_episodes(completed,rewards,lengths)
        assert rewards==expected_rewards and lengths==expected_lengths


def test_complete_ppo_update_parity(monkeypatch):
    import random
    import numpy as np
    from test_b1z1_sampled_context import test_short_ppo_update_and_auxiliary_targets
    optimized=PPO_B1Z1PACT.spectral_normalization
    original_init=PPO_B1Z1PACT.__init__
    algorithms=[]
    def capture(self,*a,**kw):
        original_init(self,*a,**kw);algorithms.append(self)
    for fn in (reference_spectral,optimized):
        torch.manual_seed(34);np.random.seed(34);random.seed(34)
        with monkeypatch.context() as patch:
            patch.setattr(PPO_B1Z1PACT,'__init__',capture)
            patch.setattr(PPO_B1Z1PACT,'spectral_normalization',fn)
            test_short_ppo_update_and_auxiliary_targets(False,False,'bard',patch)
    a,b=algorithms
    def equal(x,y):
        if torch.is_tensor(x):torch.testing.assert_close(x,y,rtol=0,atol=0)
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for key in x:equal(x[key],y[key])
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y)
            for v,w in zip(x,y):equal(v,w)
        else:assert x==y
    for name in ('actor_critic','privileged_decoder'):
        equal(getattr(a,name).state_dict(),getattr(b,name).state_dict())
    for name in ('actor_optimizer','encoder_pcgrad','decoder_pcgrad'):
        equal(getattr(a,name).optimizer.state_dict(),getattr(b,name).optimizer.state_dict())
    equal(a._spec_u,b._spec_u)


@pytest.mark.parametrize('grad',[False,True])
def test_bard_pose_only_matches_discarded_jacobians(monkeypatch,grad):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from test_b1z1_bard_dynamics import URDF,DOF_NAMES,FOOT_NAMES
    from legged_gym.dynamics.bard_b1z1_dynamics import BardB1Z1DynamicsBackend
    backend=BardB1Z1DynamicsBackend(URDF,DOF_NAMES,FOOT_NAMES,'ee_gripper_link','trunk',
                                  device='cuda',batch_capacity=4)
    torch.manual_seed(31)
    state=torch.randn(7,51,device='cuda')*.2
    state[:,3:7]=torch.nn.functional.normalize(torch.randn(7,4,device='cuda'),dim=-1)
    state.requires_grad_(grad)
    target=torch.randn(7,3,device='cuda')
    def evaluate():
        position=backend.ee_position(state)
        command,reference=backend.commanded_ee_in_frame(state[:,:3],state[:,3:7],
                            state[:,7:26],target,'trunk')
        outputs=(position,command,reference)
        gradient=torch.autograd.grad(position.square().sum()+command.square().sum(),state)[0] if grad else None
        return outputs,gradient
    expected=None
    update=backend.bard.update_kinematics
    calls=0
    def old_update(model,data,q,qd=None):
        nonlocal calls
        # The former EE query propagated measured velocities; commanded FK
        # propagated zeros. Neither may affect the returned poses/gradients.
        if calls<2:
            chunk=state[calls*4:(calls+1)*4]
            _,qd=backend._pack_state(chunk[:,:3],chunk[:,3:7],chunk[:,7:26],
                                    chunk[:,26:29],chunk[:,29:32],chunk[:,32:51])
        else:qd=q.new_zeros(len(q),25)
        calls+=1
        return update(model,data,q,qd)
    with monkeypatch.context() as patch:
        patch.setattr(backend.bard,'update_kinematics',old_update)
        patch.setattr(backend.bard,'forward_kinematics',lambda model,data,frame:
                      backend.bard.jacobian(model,data,frame,reference_frame='local',return_pose=True)[1])
        expected=evaluate()
        calls=0
        repeat=evaluate()
    actual=evaluate()
    # BARD's cold call also differs from its own repeat by float32 roundoff.
    # Compare warmed executions, without attributing cold-call drift to a change.
    for a,b in zip(actual[0],repeat[0]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    if grad:torch.testing.assert_close(actual[1],repeat[1],rtol=0,atol=0)
