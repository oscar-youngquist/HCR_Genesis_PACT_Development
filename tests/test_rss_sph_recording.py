import json
import numpy as np
import pytest
import torch
from liquid_collection.physics import coupling_impulse, shift_moment
from liquid_collection.rss_impulses import ParticleImpulseReduction, LinkImpulseAudit
from liquid_collection.rss_storage import TensorChunkWriter, verified, recoverable_episodes
from liquid_collection.rss_scenarios import create_manifest, validate_manifest, selected_cohorts, randomization_overrides


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_native_reduction_matches_collection(dtype):
    gen = torch.Generator().manual_seed(27)
    x, u, v = [torch.randn(101, 5, 3, generator=gen, dtype=dtype) for _ in range(3)]
    mass = torch.rand(101, 5, generator=gen, dtype=dtype)
    active = torch.rand(101, 5, generator=gen) > .1
    active[0] = False
    for a in (x, u, v): a[0] = float('nan')
    mass[0] = float('nan')
    origin = torch.randn(5, 3, generator=gen, dtype=dtype)
    reduction = ParticleImpulseReduction(x)
    ptrs = [a.data_ptr() for a in (reduction.delta, reduction.position, reduction.cross)]
    for sign in (1., -1.):
        inputs = [torch.where(active[..., None], a, 0.).transpose(0, 1) for a in (x, u, v * sign)]
        expected, about_base, moment = coupling_impulse(*inputs, torch.where(active, mass, 0.).T, origin)
        got, got_moment = reduction(x, u, v * sign, mass, active)
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(got_moment, moment)
        torch.testing.assert_close(shift_moment(got, got_moment, torch.zeros_like(origin), origin), about_base)
    assert ptrs == [a.data_ptr() for a in (reduction.delta, reduction.position, reduction.cross)]
    assert not got.requires_grad


def test_impulse_sign_translation_and_invalid_active():
    x = torch.tensor([[[0., 2., 0.]]]); u = torch.zeros_like(x)
    v = torch.tensor([[[3., 0., 0.]]]); m = torch.tensor([[2.]])
    reducer = ParticleImpulseReduction(x)
    force, moment = reducer(x, u, v, m, torch.ones(1, 1, dtype=torch.bool))
    torch.testing.assert_close(force, torch.tensor([[-6., 0., 0.]]))
    torch.testing.assert_close(moment, torch.tensor([[0., 0., 12.]]))
    force0, moment0 = force.clone(), moment.clone()
    shift = torch.tensor([1., -4., 7.])
    force, moment = reducer(x + shift, u, v, m, torch.ones(1, 1, dtype=torch.bool))
    torch.testing.assert_close(force, force0)
    torch.testing.assert_close(moment, moment0 + torch.linalg.cross(shift.expand_as(force), force))
    v.fill_(float('nan'))
    assert not torch.isfinite(reducer(x, u, v, m, torch.ones(1, 1, dtype=torch.bool))[0]).all()


@pytest.mark.parametrize('excluded', [[], [0], [0, 3]])
def test_batched_native_link_audit_sign_origin_reuse(excluded):
    g = torch.Generator().manual_seed(19)
    force, moment, origin, df, dm = [torch.randn(4, 5, 3, generator=g) for _ in range(5)]
    indices = torch.tensor(excluded, dtype=torch.long)
    audit = LinkImpulseAudit(force, indices)
    pointers = [value.data_ptr() for value in vars(audit).values() if isinstance(value, torch.Tensor)]
    for dt in (.001, .002):
        audit.begin(force, moment)
        # Native buffers accumulate NEGATIVE applied force/torque.
        total, other, other_moment = audit.end(force-df, moment-dm, origin, dt)
        torch.testing.assert_close(total, (df*dt).sum(0))
        torch.testing.assert_close(other, (df[indices]*dt).sum(0))
        expected = ((dm+torch.linalg.cross(origin, df, dim=-1))*dt)[indices].sum(0)
        torch.testing.assert_close(other_moment, expected)
    assert pointers == [value.data_ptr() for value in vars(audit).values() if isinstance(value, torch.Tensor)]


def test_binary_writer_owned_partial_blocks(tmp_path):
    path = tmp_path / 'recording'; writer = TensorChunkWriter(path, block=3, slots=2)
    value = torch.zeros(2, 3)
    for i in range(7):
        value.fill_(i); writer.append({'x': value, 'valid': torch.tensor([True, False])})
    value.fill_(999); writer.finish({'episode_ids': [1, 2]})
    assert verified(path)
    chunks = json.loads((path / 'complete.json').read_text())['chunks']
    assert [c['samples'] for c in chunks] == [3, 3, 1]
    data = np.concatenate([np.load(path / c['file'])['x'] for c in chunks])
    np.testing.assert_array_equal(data[:, 0, 0], np.arange(7))


def test_balanced_manifest_sharding():
    m = create_manifest(num_eps=9, num_envs=5, seconds=.1)
    validate_manifest(m)
    assert m == create_manifest(num_eps=9, num_envs=5, seconds=.1)
    counts = [sum(len(c['episodes']) for c in m['cohorts'] if c['volume_bin'] == b) for b in range(4)]
    assert counts == [3, 2, 2, 2]
    shards = [selected_cohorts(m, i, 2) for i in range(2)]
    assert sorted(c['cohort_id'] for shard in shards for c in shard) == list(range(len(m['cohorts'])))


def test_crash_recovery_requires_matching_durable_terminal_physics(tmp_path):
    control=TensorChunkWriter(tmp_path/'control',block=1,slots=2)
    physics=TensorChunkWriter(tmp_path/'physics',block=1,slots=2)
    ids=torch.tensor([10,11]);valid=torch.tensor([True,True])
    for tick in range(2):
        control.append(dict(episode_id=ids,valid_episode=valid,control_id=torch.full((2,),tick),
                            terminal=torch.tensor([tick==1,False])))
        for substep in range(4):
            physics.append(dict(episode_id=ids,valid_episode=valid,control_id=torch.full((2,),tick),
                                substep_id=torch.full((2,),substep)))
    control.finish();physics.finish()
    # Simulate interruption after durable chunks but before final completion.
    (tmp_path/'control/complete.json').unlink();(tmp_path/'physics/complete.json').unlink()
    assert recoverable_episodes(tmp_path,4)==[10]
    path=tmp_path/'physics/chunks.json';specs=json.loads(path.read_text())
    path.write_text(json.dumps(specs[:-1]))
    assert recoverable_episodes(tmp_path,4)==[]


def test_randomization_override_allowlist(tmp_path):
    path=tmp_path/'overrides.json'
    for values in ({'torque_tracking_weight':1},{'joint_damping_range':1},
                   {'joint_damping_range':[-1,2]},{'ctrl_delay_step_range':[.5,2]},
                   {'persistent_force_probability':1.1}):
        path.write_text(json.dumps(values))
        with pytest.raises(ValueError):randomization_overrides(path)
    values={'randomize_base_mass':False,'joint_damping_range':[.01,.02],'ctrl_delay_step_range':[0,1]}
    path.write_text(json.dumps(values));assert randomization_overrides(path)==values
