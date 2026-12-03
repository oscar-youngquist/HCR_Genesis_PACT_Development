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
    m = create_manifest(num_eps=20, num_envs=5, seconds=.1,campaign='binned')
    validate_manifest(m)
    assert m == create_manifest(num_eps=20, num_envs=1, seconds=.1,campaign='binned')
    counts = [sum(len(c['episodes']) for c in m['cohorts'] if c['volume_bin'] == b) for b in range(4)]
    assert counts == [5, 5, 5, 5]
    shards = [selected_cohorts(m, i, 2) for i in range(2)]
    assert sorted(c['cohort_id'] for shard in shards for c in shard) == list(range(len(m['cohorts'])))

def test_manifest_payload_count_and_repetitions_independent_of_capacity():
    from liquid_collection.rss_scenarios import cohort_batches,FAMILIES
    a=create_manifest(payloads_per_bin=2,campaign='binned');b=create_manifest(repetitions=2,campaign='binned')
    assert a['num_eps']==b['num_eps']==40
    assert a['distinct_payload_samples']==8 and b['distinct_payload_samples']==4
    for c in b['cohorts']:
        assert [b['episodes'][i]['terrain_family'] for i in c['episodes']]==list(FAMILIES)*2
        batches=cohort_batches(c,2)
        assert [i for x in batches for i in x['episodes']]==c['episodes']
        assert all(x['payload']==c['payload'] for x in batches)
    with pytest.raises(ValueError):create_manifest(num_eps=19)
    with pytest.raises(ValueError):create_manifest(payload_bounds={'rho':[0,1000]})

def test_disjoint_invalid_failure_boundary_timeout():
    from liquid_collection.rss_outcomes import classify
    ones=torch.ones(4,dtype=torch.bool)
    outcome=classify(torch.tensor([1,1,0,0],dtype=torch.bool),ones,
                     torch.tensor([1,1,1,0],dtype=torch.bool),torch.tensor([1,0,0,0],dtype=torch.bool))
    for key,index in [('numerical_invalid',0),('physical_failure',1),('boundary_censored',2),('timeout',3)]:
        assert outcome[key].nonzero().flatten().tolist()==[index]
    assert outcome['terminal'].all()

def test_inactive_particle_nan_mask_and_mass_accounting():
    from liquid_collection.rss_outcomes import active_liquid_aggregates
    x=torch.tensor([[[0.,0.,1.],[3.,0.,0.],[float('nan')]*3]])
    v=torch.zeros_like(x);v[:,2]=float('nan')
    mass=torch.tensor([[1.,2.,3.]])
    result=active_liquid_aggregates(x,v,mass,torch.tensor([[1,1,0]]),torch.zeros(1,3),
        torch.tensor([[1.,0.,0.,0.]]),torch.zeros(1,3),torch.zeros(1,3),torch.tensor([-1.,-1.,0.]),torch.tensor([1.,1.,2.]))
    assert result['aggregate_valid'].item()
    assert result['active_mass_kg']==3 and result['contained_mass_kg']==1
    assert result['lost_mass_kg']==5 and result['inactive_mass_kg']==3
    torch.testing.assert_close(result['com_W'],torch.tensor([[2.,0.,1/3]]))

def test_ground_contact_kernel_sign_friction_normals_overflow_and_isolation(tmp_path):
    import warp as wp
    from liquid_collection.rss_contacts import _contacts
    wp.config.kernel_cache_dir=str(tmp_path/'warp');wp.init()
    # ground 0; link 1 foot. Contact force acts on B. Second row reversed pair.
    a=torch.tensor([[0,1],[1,1],[1,1]],dtype=torch.int32)
    b=torch.tensor([[1,0],[2,2],[0,0]],dtype=torch.int32)
    f=torch.tensor([[[3.,0.,10.],[-3.,0.,-10.]],[[999.,999.,999.]]*2,[[0.,4.,8.]]*2])
    n=torch.tensor([[[0.,0.,-1.],[0.,0.,1.]],[[0.,0.,1.]]*2,[[0.,1.,1.]]*2])
    count=torch.tensor([2,2],dtype=torch.int32);ground=torch.tensor([1,0,0],dtype=torch.int32)
    total=torch.zeros(2,3,3);normal=torch.zeros_like(total);invalid=torch.zeros(2,dtype=torch.int32)
    def run():wp.launch(_contacts,2,inputs=[*[wp.from_torch(v) for v in (a,b,f,n,count,ground)],.005,
                                          *[wp.from_torch(v) for v in (total,normal,invalid)]],device='cpu')
    run()
    torch.testing.assert_close(total[:,1],torch.tensor([[.015,0.,.05]]*2))
    torch.testing.assert_close(normal[:,1],torch.tensor([[0.,0.,.05]]*2))
    # New native tick accumulates impulses, then divide exactly once by interval.
    run();torch.testing.assert_close(total[:,1]/.01,torch.tensor([[3.,0.,10.]]*2))
    untouched=total[1].clone();total[0]=0;normal[0]=0
    torch.testing.assert_close(total[1],untouched)
    total.zero_();normal.zero_();n[0]=torch.tensor([[0.,1.,1.],[0.,-1.,-1.]])
    run();torch.testing.assert_close(normal[:,1]/.005,torch.tensor([[0.,5.,5.]]*2))
    # Vertical stair face: normal x, friction/support may still have z.
    total.zero_();normal.zero_();n[0]=torch.tensor([[1.,0.,0.],[-1.,0.,0.]])
    run();torch.testing.assert_close(normal[:,1]/.005,torch.tensor([[3.,0.,0.]]*2))
    count[0]=3;run();assert invalid.tolist()==[1,0] # conservative capacity exhaustion

def test_pd_decomposition_uses_executed_clipped_target():
    from rsl_rl.modules.hard_pact_control import requested_torque_components
    p={k:torch.ones(1,12) for k in ('control_kp','control_kd','control_motor_strength','control_feedback_weight','control_feedforward_weight')}
    target=torch.ones(1,12)*.2;position=torch.ones_like(target)*.1;velocity=torch.ones_like(target)*.03
    total,pd,ff,_=requested_torque_components(target,torch.ones_like(target)*.7,position,velocity,p)
    torch.testing.assert_close(pd,torch.ones_like(target)*.07)
    torch.testing.assert_close(total-pd,ff)

def test_solver_snapshot_alignment_padding_and_availability():
    from types import SimpleNamespace as NS
    from liquid_collection.rss_solver_capture import SolverTelemetry
    c=SolverTelemetry(5,'cpu');c.begin(torch.tensor([4,1,3]))
    backend=NS(capture_details_enabled=False);qp=NS(_backend_instances={'cupiqp':backend})
    packet=c.before(qp,None,None,'recovery',torch.tensor([0,2]))
    assert backend.capture_details_enabled
    c.after(packet,NS(snapshot={'status':torch.tensor([1,2,99]),'iter':torch.tensor([6,9,999])}))
    assert c.iterations[4,1]==6 and c.iterations[3,1]==9
    assert c.iterations_valid.sum()==2 and not c.iterations_valid[:,0].any()
    c.begin(torch.arange(5));assert not c.status_valid.any()

def test_reader_rejects_corrupt_schema_and_physics(tmp_path):
    from liquid_collection.rss_storage import durable_chunks
    writer=TensorChunkWriter(tmp_path/'record',block=1)
    writer.append({'value':torch.ones(2,3)});writer.finish()
    schema=tmp_path/'record/schema.json';data=json.loads(schema.read_text());data['fields']['value'][0]=[3,2]
    schema.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='schema'):list(durable_chunks(tmp_path/'record'))

def test_evaluation_never_dispatches_pinocchio_workers():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    runtime=(root/'liquid_collection/rss_runtime.py').read_text()
    assert 'PinocchioAsync' not in runtime
    tree=ast.parse((root/'liquid_collection/rss_physics.py').read_text())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='GenesisRSSSPH')
    refresh=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='post_physics_step')
    names={node.attr for node in ast.walk(refresh) if isinstance(node,ast.Attribute)}
    assert not names.intersection({'cpu','numpy','compute_async','wait','async_pino_manager'})
    forbidden=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='_create_async_pino_workers')
    assert any(isinstance(node,ast.Raise) for node in ast.walk(forbidden))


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
