"""Execution-only optimizations must preserve predicates and accepted states."""
import torch
import pytest
from legged_gym.envs.b1z1.ee_collision import clip_prefix
from test_b1z1_compliance_review import actual_urdf_task


def test_stable_kernel_padding_is_row_local_and_layout_independent():
    from legged_gym.envs.b1z1.compliance_geometry import stable_batch
    sizes=[]
    def kernel(x,y):
        sizes.append(len(x))
        assert x.is_contiguous() and y.is_contiguous()
        return x+y,x-y
    wrapped=stable_batch(kernel)
    for n in (1,2,7,31,32,65):
        x=torch.arange(n*6,dtype=torch.float32).reshape(n,6)[:,::2]
        y=x.flip(0)
        a,b=wrapped(x,y)
        torch.testing.assert_close(a,x+y,rtol=0,atol=0)
        torch.testing.assert_close(b,x-y,rtol=0,atol=0)
    assert sizes==[32,32,32,32,32,65]


def test_stable_kernel_normalizes_inference_dispatch_without_changing_values():
    from legged_gym.envs.b1z1.compliance_geometry import stable_batch
    ordinary=torch.randn(65,3)
    def kernel(x,y):
        assert x.is_inference() and y.is_inference()
        return x+y
    with torch.inference_mode():
        inferred=ordinary.clone()
        output=stable_batch(kernel)(ordinary,inferred)
        torch.testing.assert_close(output,ordinary+inferred,rtol=0,atol=0)
    assert not ordinary.is_inference()


def test_handoff_prewarm_is_pure_and_once_per_execution_mode():
    from legged_gym.envs.b1z1.compliance_geometry import prewarm_handoff
    calls=[]
    def kernel(directions,position,margin):
        calls.append((torch.is_inference_mode_enabled(),directions.shape[1]))
        return directions.sum(-1)+position[:,0,None]+margin
    wrapped=prewarm_handoff(kernel)
    directions=torch.randn(64,4,3);position=torch.randn(64,3)
    rng=torch.random.get_rng_state().clone()
    expected=directions.sum(-1)+position[:,0,None]+.035
    for _ in range(2):torch.testing.assert_close(wrapped(directions,position,.035),expected)
    with torch.inference_mode():
        for _ in range(2):torch.testing.assert_close(wrapped(directions,position,.035),expected)
    assert calls==[(False,1),(False,4),(False,4),(True,1),(True,4),(True,4)]
    assert torch.equal(rng,torch.random.get_rng_state())


def test_compact_adapter_matches_full_batch_through_load_release_and_recovery(monkeypatch):
    from legged_gym.envs.b1z1 import compliance_task
    _, _, _, compact = actual_urdf_task()
    _, _, _, full = actual_urdf_task()
    full.reference.profile.copy_(compact.reference.profile)
    original = compliance_task.clip_prefix
    for task in (compact, full):
        task.env.cfg.compliance.full_travel_check = True
        task.geometry.cfg.full_travel_check = True
        task.geometry.cfg.full_travel_tolerance = .025
    for step in range(30):
        for task in (compact, full):
            task.env.ee_force_ext_world[:] = torch.tensor([40., -30., 20.]) if step < 15 else 0.
            if step == 20:
                task.reference.accepted[1] = -5
                task.reference.initialized[1] = True
        monkeypatch.setattr(compliance_task, 'clip_prefix', original)
        compact.begin()
        monkeypatch.setattr(compliance_task, 'clip_prefix',
            lambda candidate, previous, predicate, **kw: clip_prefix(candidate, previous, predicate))
        full.begin()
        for name in vars(compact.target):
            torch.testing.assert_close(getattr(compact.target, name), getattr(full.target, name), rtol=0, atol=0)
        for name in ('accepted', 'delta', 'rate', 'recovering'):
            torch.testing.assert_close(getattr(compact.reference, name), getattr(full.reference, name), rtol=0, atol=0)


def test_padding_cannot_change_real_predicate_rows():
    from test_b1z1_travel_coordinates import geo
    g, full = geo()
    measured, j, arm, legs = g.forward(full)
    q = full[:, g.arm_ids]
    limits = q.new_tensor([-3., 3.]).expand(*q.shape, 2)
    zero = torch.zeros_like(measured)
    quat = q.new_tensor([0., 0., 0., 1.]).expand(len(q), -1)
    target = measured + measured.new_tensor([.2, -.03, .02])
    rows = (target, measured, q, j, limits, measured,
            g.point_clearance(measured, arm, legs), arm, legs, zero, quat, q.new_zeros(len(q)), zero)
    options = dict(lower=q.new_tensor([-2., -2., -2.]), upper=q.new_tensor([-1., -1., -1.]), underground=-2.)
    g.cfg.full_travel_check = True
    expected = g.target_path_allowed(*rows, **options)
    ids = torch.arange(32).clamp_max(len(q)-1)
    actual = g.target_path_allowed(*(value[ids] for value in rows), **options)
    assert torch.equal(actual[:len(q)], expected)
    assert torch.equal(actual[len(q):], expected[-1].expand(32-len(q)))


def test_recovery_witnesses_only_visit_unresolved_recovering_rows(monkeypatch):
    _, _, _, task = actual_urdf_task()
    task.env.cfg.compliance.full_travel_check = True
    task.geometry.cfg.full_travel_check = True
    task.geometry.cfg.full_travel_tolerance = .025
    task.reference.initialized.fill_(True)
    task.reference.accepted.copy_(task.env.simulator.ee_pos)
    task.reference.accepted[1] = -5
    active = False
    sizes = []
    witness = task.geometry.travel_witness
    def checked(*args):
        if active:
            sizes.append(len(args[0]))
        return witness(*args)
    monkeypatch.setattr(task.geometry, 'travel_witness', checked)
    advance = task.reference.advance
    def wrapped(**kw):
        anchor = kw['recovery_anchor']
        def recovery(*args):
            nonlocal active
            active = True
            try:
                return anchor(*args)
            finally:
                active = False
        kw['recovery_anchor'] = recovery
        return advance(**kw)
    monkeypatch.setattr(task.reference, 'advance', wrapped)
    task.begin()
    assert sizes == [1]  # First valid anchor; no later witness work.
    assert not task.recovery_failed.any()


@pytest.mark.parametrize('recovering', [[1], [0, 2]])
def test_recovery_prefix_checks_only_matching_recovering_rows(monkeypatch, recovering):
    _, _, _, task = actual_urdf_task()
    task.env.cfg.compliance.full_travel_check = True
    task.geometry.cfg.full_travel_check = True
    task.geometry.cfg.full_travel_tolerance = .025
    task.env.simulator.dof_pos[:, task.arm_ids[0]] += torch.tensor([-.1, .2, .3])
    task.env.simulator.ee_pos.copy_(task.geometry.forward(task.env.simulator.dof_pos)[0])
    task.reference.initialized.fill_(True)
    task.reference.accepted.copy_(task.env.simulator.ee_pos)
    task.reference.accepted[recovering] = -5
    advance = task.reference.advance
    seen = []

    def call(**kw):
        compact = kw['recovery_safe']
        full = kw['target_safe']

        def checked(candidate, previous, ids):
            seen.append(ids.clone())
            assert ids.tolist() == recovering
            assert len(candidate) == len(previous) == len(recovering)
            all_candidates = task.nominal(0)[0].clone()
            all_previous = all_candidates.clone()
            all_candidates[ids], all_previous[ids] = candidate, previous
            expected = full(all_candidates, all_previous)[ids]
            result = compact(candidate, previous, ids)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            return result

        kw['recovery_safe'] = checked
        return advance(**kw)

    monkeypatch.setattr(task.reference, 'advance', call)
    task.begin()
    assert len(seen) == 1


def test_masked_refinement_freezes_converged_rows_and_keeps_margins():
    from test_b1z1_travel_coordinates import geo
    g, full = geo()
    end = full[:, g.arm_ids].clone()
    desired = g.arm_points(end)[:, -1].clone()
    desired[1:, 0] += .2
    error = (g.arm_points(end)[:, -1] - desired).norm(dim=-1)
    limits = end.new_tensor([-3., 3.]).expand(*end.shape, 2)
    lo, hi = limits[..., 0] + g.cfg.joint_margin, limits[..., 1] - g.cfg.joint_margin
    result, residual = g._refine_masked(end, error, limits, desired, lo, hi)
    assert torch.equal(result[:1], end[:1])
    assert torch.equal(residual[:1], error[:1])
    assert (residual <= error).all()
    assert ((result >= lo) & (result <= hi)).all()


def test_target_candidate_chunks_preserve_order_and_remainder(monkeypatch):
    _, _, _, task = actual_urdf_task()
    g = task.geometry
    g.cfg.full_travel_check = False
    sizes = []

    def predicate(candidate, *args):
        sizes.append(len(candidate))
        return candidate[:, 0].remainder(2) == 0

    monkeypatch.setattr(g, '_target_path_allowed', predicate)
    candidates = torch.arange(4099).float()[:, None]
    result = g.target_path_allowed(candidates, lower=None, upper=None, underground=None)
    assert sizes == [4096, 3]
    assert torch.equal(result, candidates[:, 0].remainder(2) == 0)


def test_refinement_selects_initial_failures_once(monkeypatch):
    from test_b1z1_travel_coordinates import geo
    g, full = geo()
    measured, j, _, _ = g.forward(full)
    q = full[:, g.arm_ids]
    limits = q.new_tensor([-3., 3.]).expand(*q.shape, 2)
    target = measured.clone()
    target[1:, 0] += .2
    zero = torch.zeros_like(measured)
    quat = q.new_tensor([0., 0., 0., 1.]).expand(len(q), -1)
    refine = g._refine_masked
    rows = []

    def checked(end, *args):
        rows.append(len(end))
        return refine(end, *args)

    monkeypatch.setattr(g, '_refine_masked', checked)
    g.travel_witness(target, q, j, limits, measured, zero, quat, q.new_zeros(len(q)))
    failed = int((g.last_travel_diagnostics['initial_residual'] > g.cfg.full_travel_tolerance).sum())
    assert 0 < failed < len(q)
    assert rows == [failed]
