"""Current-state alignment and the independent-head estimator/export contract."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from rsl_rl.modules.hard_pact_physics import ExplicitEstimatorDecoder, explicit_supervision_loss

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('runner,flag', [('pact_runner', 'is_hard_pact'), ('pact_pos_runner', 'is_hard_pact_pos')])
def test_runner_snapshots_before_step_and_reset(runner, flag):
    # Execute the actual runner capture/step/submission statements with a fake
    # vectorized env. A reset mutates the original labels in place deliberately.
    tree = ast.parse((ROOT / f'rsl_rl/runners/{runner}.py').read_text())
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'current_explicit' for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'self.env.step':
            nodes.append(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'self.alg.process_env_step':
            nodes.append(node)
    assert len(nodes) == 3
    code = compile(ast.fix_missing_locations(ast.Module(body=sorted(nodes, key=lambda n: n.lineno), type_ignores=[])), '<runner alignment>', 'exec')
    initial = torch.arange(36.).reshape(3, 12)
    env = SimpleNamespace(explicit_labels_buf=initial.clone())
    captured = []
    def step(_):
        env.explicit_labels_buf.add_(100)
        env.explicit_labels_buf[1].zero_()  # reset/timeout state
        return (torch.zeros(3, 2), torch.ones(3, 2), torch.zeros(3, 2),
                env.explicit_labels_buf, torch.ones(3), torch.tensor([False, True, True]),
                {'time_outs': torch.tensor([False, False, True])}, torch.full((3, 12), 7.))
    env.step = step
    obj = SimpleNamespace(env=env, alg=SimpleNamespace(process_env_step=lambda *args: captured.append(args)), **{flag: True})
    scope = dict(self=obj, actions=None, critic_obs=torch.full((3, 2), 9.),
                 gt_forces=None, mass_mats=None, bias_vecs=None, torso_acc=None)
    exec(code, scope)
    torch.testing.assert_close(captured[-1][5], initial)
    assert captured[-1][3].eq(7).all()  # forward GRF retained
    assert captured[-1][4].eq(9).all()  # forward reconstruction retained
    # Next interval uses the new/reset current state, never the previous label.
    expected = env.explicit_labels_buf.clone()
    exec(code, scope)
    torch.testing.assert_close(captured[-1][5], expected)
    torch.testing.assert_close(captured[0][5], initial)


@pytest.mark.parametrize('position_only', [False, True])
def test_current_labels_stay_paired_in_shuffled_storage(position_only):
    if position_only:
        from rsl_rl.storage.rollout_storage_pactpos import RolloutStoragePACTPos
        storage = RolloutStoragePACTPos(3, 2, [2], [2], [2], [2], [12], [12], [12])
    else:
        from rsl_rl.storage.rollout_storage_pact import RolloutStoragePACT
        storage = RolloutStoragePACT(3, 2, [2], [2], [2], [2], [24], [12], [12], [12],
                                    store_legacy_history=False, store_legacy_pinn_dynamics=False)
    ids = torch.arange(6.).reshape(2, 3, 1)
    storage.observation_history.copy_(ids.expand(-1, -1, 2))
    storage.explicit_labels.copy_(ids.expand(-1, -1, 12) + 10)
    storage.dones[0, 1:] = 1  # reset and timeout keep their existing validity mask
    for batch in storage.mini_batch_generator(2, 2):
        torch.testing.assert_close(batch[4][:, 0], batch[3][:, 0] + 10)
        order = batch[3][:, 0].long()
        assert torch.equal(batch[0].flatten().bool(), ~((order == 1) | (order == 2)))


@pytest.mark.parametrize('name,index', [('velocity', slice(0, 3)), ('contact', slice(3, 7)), ('clearance', slice(7, 11)), ('height', slice(11, 12))])
def test_independent_head_gradients(name, index):
    decoder = ExplicitEstimatorDecoder(56, (128, 128), 12)
    features = torch.randn(3, 56, requires_grad=True)
    raw = decoder.network(features)
    raw[:, index].square().sum().backward()
    for other in ('velocity', 'contact', 'clearance', 'height'):
        grads = [p.grad for p in getattr(decoder.network[-1], other).parameters()]
        if other == name:
            assert sum(g.abs().sum() for g in grads) > 0
        else:
            assert all(g is None or not torch.count_nonzero(g) for g in grads)
    assert features.grad.abs().sum() > 0
    assert decoder.network[0].weight.grad.abs().sum() > 0


def test_default_loss_and_gradients_equal_old_reduction_and_independent_weights():
    prediction = torch.randn(5, 12, requires_grad=True)
    logits = torch.randn(5, 4, requires_grad=True)
    target = torch.randn(5, 12); target[:, 3:7] = torch.rand(5, 4).round()
    valid = torch.tensor([True, False, True, True, False])
    p, t, l = prediction[valid], target[valid], logits[valid]
    continuous = torch.cat(((p[:, :3]-t[:, :3]).square(), (p[:, 7:]-t[:, 7:]).square()), -1)
    old = (continuous * torch.tensor([1.]*7+[2.])).mean() + .2 * F.binary_cross_entropy_with_logits(l, t[:, 3:7])
    new, parts = explicit_supervision_loss(prediction, logits, target, valid, .2, 2.)
    torch.testing.assert_close(new, old)
    for a, b in zip(torch.autograd.grad(old, (prediction, logits), retain_graph=True), torch.autograd.grad(new, (prediction, logits), retain_graph=True)):
        torch.testing.assert_close(a, b)
    weighted, _ = explicit_supervision_loss(prediction, logits, target, valid, 0., 0., 2., 0.)
    torch.testing.assert_close(weighted, .75 * parts['explicit_base_linear_velocity'])
    target[~valid] = float('nan')
    torch.testing.assert_close(explicit_supervision_loss(prediction, logits, target, valid, .2, 2.)[0], old)
    empty, _ = explicit_supervision_loss(prediction, logits, target, torch.zeros_like(valid))
    assert empty == 0 and torch.isfinite(empty)


def test_legacy_rejected_even_non_strict_and_custom_heads_roundtrip():
    decoder = ExplicitEstimatorDecoder(8, (16,), 12, head_layers={n: [7, 5] for n in ('velocity', 'contact', 'clearance', 'height')})
    state = decoder.state_dict()
    decoder.load_state_dict(state)
    del state['current_state_head_semantics']
    with pytest.raises(RuntimeError, match='current-state independent heads'):
        decoder.load_state_dict(state, strict=False)


def test_current_estimator_portable_inference_parity():
    from test_go2_hard_pact_physics_heads import _small_actor, GO2HardPACTCfg
    from legged_gym.utils.helpers import class_to_dict
    spec = importlib.util.spec_from_file_location('explicit_portable', ROOT/'deployments/nov29/portable.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    actor = _small_actor(cenet_velo_dim=12).eval()
    scripted = torch.jit.script(module.Policy(actor, class_to_dict(GO2HardPACTCfg())))
    history = torch.randn(3, actor.context_encoder.ce_in.in_features)
    obs = torch.randn(3, 57)
    with torch.no_grad():
        mean, explicit = actor.cenet_enc_inference(history)
        result = scripted(obs, history)
    torch.testing.assert_close(result[0], actor.act_inference(obs, history))
    torch.testing.assert_close(result[1], mean)
    torch.testing.assert_close(result[2], explicit)
    assert result[2].shape == (3, 12)
