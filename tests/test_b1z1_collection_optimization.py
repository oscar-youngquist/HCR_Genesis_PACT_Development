"""Execution-only optimizations must preserve predicates and accepted states."""
import torch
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
