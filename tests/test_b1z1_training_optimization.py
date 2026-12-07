"""Parity checks against the reviewed implementation, independent of simulation."""
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from rsl_rl.algorithms.b1z1_solve_cache import factor_mechanics, solve_mass
from rsl_rl.algorithms.b1z1_gradient_checks import FiniteGradientCounter
from rsl_rl.algorithms.pc_grad import PCGrad


@pytest.mark.parametrize('spd', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_factor_rhs_value_and_gradient_parity(spd, dtype):
    torch.manual_seed(12)
    x = torch.randn(9, 25, 25, dtype=dtype)
    mass = x @ x.mT + torch.eye(25, dtype=dtype) * .5
    terms = factor_mechanics(NS(mass_matrix=mass.requires_grad_()), positive_definite=spd)
    rhs = torch.randn(9, 25, dtype=dtype, requires_grad=True)
    expected = torch.linalg.solve(mass.detach(), rhs.unsqueeze(-1)).squeeze(-1)
    actual = solve_mass(terms, rhs)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    a, = torch.autograd.grad(actual.square().sum(), rhs)
    b, = torch.autograd.grad(expected.square().sum(), rhs)
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    assert not any(v.requires_grad for k,v in vars(terms).items() if k != 'mass_matrix')
    assert not terms.mass_factor_info.any()


def test_invalid_factor_rows_keep_original_behavior():
    mass = torch.eye(3).repeat(3,1,1);mass[1,0,0] = 0;mass[2,0,0] = -1
    t = factor_mechanics(NS(mass_matrix=mass), positive_definite=True)
    assert (t.mass_factor_info.flatten() == 0).tolist() == [True,False,False]
    with pytest.raises(RuntimeError):factor_mechanics(NS(mass_matrix=mass))


def test_nonfinite_check_before_and_after_projection():
    p = torch.nn.Parameter(torch.ones(2)); opt = PCGrad(torch.optim.SGD([p], lr=.1))
    observer = FiniteGradientCounter('cpu');opt.gradient_observer = observer
    opt.pc_backward([p.sum()]);assert observer.count == 0
    opt.pc_backward([p.sum()*float('nan')]);assert observer.count > 0


@pytest.mark.parametrize('fresh', [False, True])
def test_sampler_descriptors_rng_and_geometry_work(monkeypatch, fresh):
    import test_pilot_profile_finetune as fixture
    from legged_gym.envs.b1z1 import pilot_profile_finetune as current
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(['git','show','3079739:legged_gym/envs/b1z1/pilot_profile_finetune.py'], cwd=root, text=True)
    old = {'__name__':current.__name__, '__package__':current.__package__}
    exec(compile(source, '3079739_sampler', 'exec'),old)
    outputs=[];counts=[]
    class Captured(Exception):pass
    for base in (old['TargetedInteractions'],current.TargetedInteractions):
        snapshots=[];checked=[]
        class Capture(base):
            def __init__(self,native):
                if fresh:native.env.cfg.profile_finetune['version']=2
                original=native.env.collision_check
                def check(ids):checked.append(len(ids));return original(ids)
                native.env.collision_check=check
                super().__init__(native)
            def reset(self,ids):
                super().reset(ids)
                if base is current.TargetedInteractions:
                    torch.testing.assert_close(self.targeted_indices,self.targeted.nonzero().flatten())
                    assert self.targeted_indices is self.targeted_indices
                snapshots.append({**{k:v.clone() for k,v in vars(self).items() if torch.is_tensor(v)},
                    'goals':self.env.ee_goal_sphere.clone(),'profile':self.env.compliance.profile.clone(),
                    'rng':torch.get_rng_state().clone()})
                if fresh:raise Captured
        monkeypatch.setattr(fixture,'TargetedInteractions',Capture)
        if fresh:
            with pytest.raises(Captured):fixture.test_sampler_pairs_bins_signed_profiles_partial_reset_and_loading()
        else:fixture.test_sampler_pairs_bins_signed_profiles_partial_reset_and_loading()
        outputs.append(snapshots);counts.append(sum(checked))
    for old,new in zip(*outputs):
        for name in old:torch.testing.assert_close(new[name],old[name],rtol=0,atol=0)
    assert counts[1]<counts[0]


def test_payload_extension_is_written_once(tmp_path,monkeypatch):
    from test_b1z1_training_checkpoint import runner
    from rsl_rl.utils import b1z1_training_checkpoint as ck
    from rsl_rl.runners.b1z1_pact_runner import B1Z1PACTRunner
    r=runner();r._completed_rewards=[];r._completed_lengths=[]
    original=r.checkpoint_payload
    def payload(iteration):
        result=original(iteration);result['pact_training']={'version':1};return result
    r.checkpoint_payload=payload
    calls=[];save=ck.atomic_save
    def capture(data,path):calls.append(data);save(data,path)
    monkeypatch.setattr(ck,'atomic_save',capture)
    r.save(tmp_path/'model.pt',11)
    assert len(calls)==1 and calls[0]['iteration']==11
    assert torch.load(tmp_path/'model.pt',weights_only=False)['pact_training']=={'version':1}


def test_actor_loss_and_action_gradient_with_cached_factor(monkeypatch):
    from test_b1z1_actor_physics import setup
    from rsl_rl.algorithms import b1z1_actor_physics as actor, b1z1_solve_cache as cache
    a,batch,actions,context=setup()
    factor_mechanics(a.actor_physics_cache,positive_definite=True)
    actual,metrics=actor.objective(a,batch,actions,context)
    actual_grad,=torch.autograd.grad(actual,actions,retain_graph=True)
    monkeypatch.setattr(cache,'solve_mass',lambda t,r:torch.linalg.solve(t.mass_matrix,r[...,None]).squeeze(-1))
    expected,old_metrics=actor.objective(a,batch,actions,context)
    expected_grad,=torch.autograd.grad(expected,actions)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(actual_grad,expected_grad)
    for name in metrics:torch.testing.assert_close(metrics[name],old_metrics[name])


def test_representation_cached_force_and_encoder_gradients(monkeypatch):
    from test_b1z1_sampled_context import make_model
    from rsl_rl.algorithms import b1z1_bard_pinn as pinn
    model=make_model(False);n=3
    context=model.decode_context(model.context_encoder(torch.randn(n,162)))
    initial=torch.zeros(n,51);initial[:,6]=1
    state=torch.zeros(n,180);state[:,6]=1;state[:,26:51]=.1
    fixed=NS(mass_matrix=torch.eye(25).repeat(n,1,1),bias=torch.zeros(n,25),
        foot_jacobians=torch.randn(n,4,3,25),ee_jacobian=torch.randn(n,6,25),
        base_jacobian=torch.randn(n,6,25))
    factor_mechanics(fixed)
    batch=dict(rollout_initial_state=initial,dynamics_state=state,nominal_torque=torch.randn(n,19),
        interval_torque=torch.randn(n,19),dones=torch.zeros(n,1),physics_invalid=torch.zeros(n,1))
    cfg=dict(grf_scale=1.,ee_force_scale=1.,base_wrench_scale=[1.]*6,dt=.02)
    params=list(model.context_encoder.parameters())+list(model.physics_decoder.parameters())
    actual=pinn.losses(model,context,batch,fixed,cfg)
    gradients=torch.autograd.grad(sum(actual),params,retain_graph=True,allow_unused=True)
    monkeypatch.setattr(pinn,'solve_mass',lambda t,r:torch.linalg.solve(t.mass_matrix,r[...,None]).squeeze(-1))
    expected=pinn.losses(model,context,batch,fixed,cfg)
    old_gradients=torch.autograd.grad(sum(expected),params,allow_unused=True)
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y)
    for x,y in zip(gradients,old_gradients):
        if x is None:assert y is None
        else:torch.testing.assert_close(x,y)
