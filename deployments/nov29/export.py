"""Export a pinned modern HardPACT checkpoint and native-QP conformance vectors."""
import argparse
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('SIMULATOR', 'genesis')  # imports only; no simulator is constructed
from portable import Policy
import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonable(v):
    if torch.is_tensor(v): return v.detach().cpu().tolist()
    if isinstance(v, dict): return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [jsonable(x) for x in v]
    return v


def write_json(path, value):
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--reference-bundle', type=Path,
                   help='Existing controller bundle whose scripted API and input buffers must match')
    p.add_argument('--legacy-shared-explicit', action='store_true',
                   help='Explicitly export schema-20 shared-estimator weights without migration')
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = a.checkpoint.resolve()
    before = sha(checkpoint)
    s = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert before == sha(checkpoint), 'checkpoint changed during export'
    run = checkpoint.parent
    resolved = json.loads((run/'hard_pact_resolved_config.json').read_text())
    e, t = resolved['environment']['resolved'], resolved['training']['resolved']
    assert t == s['training_state']['resolved_training'], 'run/checkpoint training config mismatch'
    e_saved = s['training_state']['resolved_config']
    def semantic_environment(value):
        value = json.loads(json.dumps(value))
        value.pop('init_member_classes', None)
        # Generic config writers represent the LiquidStageConfig.validate method
        # as {}; the checkpoint serializer omits methods. No physical setting.
        if isinstance(value.get('liquid'), dict) and value['liquid'].get('validate') == {}:
            value['liquid'].pop('validate')
        return value
    assert semantic_environment(e) == semantic_environment(e_saved), 'run/checkpoint environment mismatch'
    e = e_saved
    write_json(out/'checkpoint_resolved_environment.json',e_saved)
    policy = t['policy']
    from rsl_rl.modules.actor_critic_hard_pact import ActorCritic_HardPACT
    with contextlib.redirect_stdout(io.StringIO()):
        actor = ActorCritic_HardPACT(e['env']['num_observations'], e['env']['num_privileged_obs']*e['env']['num_priv_stack'],
            12, policy['actor_layers'], policy['critic_layers'], 57*e['env']['num_obs_hist'],
            policy['cenet_enc_latent_dim'], policy['cenet_velo_dim'], policy['cenet_enc_layers'],
            policy['activation'], policy['init_noise_std'],
            cenet_explicit_head_layers=policy.get("cenet_explicit_head_layers"), cenet_explicit_layers=policy['cenet_explicit_layers'], grf_decoder_layers=policy['grf_decoder_layers'],
            wrench_decoder_layers=policy['wrench_decoder_layers'], grf_scale_n=e['sim']['grf']['prediction_scale_n']*4,
            wrench_scale=e['deployment_physics']['wrench_scale'], wrench_qp_clip=e['deployment_physics']['wrench_qp_clip'],
            contact_epsilon=policy['contact_epsilon'], height_label_mode=e['deployment_physics']['height_label_mode'],
            height_label_sigma_m=e['deployment_physics']['height_label_sigma_m'])
        if a.legacy_shared_explicit:
            # The ongoing pre-independent-head run must retain its actual model.
            # Never bypass the modern training loader's incompatibility checks.
            contract = json.loads((run/'hard_pact_deployment_contract.json').read_text())
            assert contract['schema_version'] == 20, 'legacy export requires schema 20'
            assert 'explicit_estimator.current_state_head_semantics' not in s['model_state_dict']
            assert 'cenet_explicit_head_layers' not in policy
            from legacy_explicit import ExplicitEstimatorDecoder
            actor.explicit_estimator = ExplicitEstimatorDecoder(
                s['model_state_dict']['explicit_estimator.network.0.weight'].shape[1],
                policy['cenet_explicit_layers'], policy['cenet_velo_dim'], policy['contact_epsilon'])
        actor.load_state_dict(s['model_state_dict'], strict=True)
    actor.eval().requires_grad_(False)
    model = Policy(actor, e).eval().requires_grad_(False)
    scripted = torch.jit.script(model)
    compatibility = None
    if a.reference_bundle:
        reference = torch.jit.load(str(a.reference_bundle/'policy.pt'), map_location='cpu').eval()
        methods = scripted._c._method_names()
        assert methods == reference._c._method_names(), 'controller method set changed'
        schemas = {name: str(scripted._c._get_method(name).schema) for name in methods}
        assert schemas == {name: str(reference._c._get_method(name).schema) for name in methods}, 'controller API changed'
        for name in ('obs_dim', 'history_dim', 'epsilon', 'clip_obs', 'clip_actions',
                     'position_scale', 'torque_scale', 'lin_scale', 'ang_scale', 'q_scale', 'v_scale'):
            assert getattr(scripted, name) == getattr(reference, name), f'input/action contract changed: {name}'
        for name in ('default_q', 'grf_scale', 'wrench_scale', 'wrench_clip'):
            torch.testing.assert_close(getattr(scripted, name), getattr(reference, name), atol=0, rtol=0)
        compatibility = dict(reference_policy_sha256=sha(a.reference_bundle/'policy.pt'),
                             same_api=True, same_input_action_scaling=True, schemas=schemas)
    scripted.save(str(out/'policy.pt'))
    torch.manual_seed(20261201)
    golden, errors = {}, {}
    with torch.no_grad():
        for b in (1, 8):
            obs, hist, prev = torch.randn(b,57)*.2, torch.randn(b,model.history_dim)*.2, torch.randn(b,12)*3
            action,z,ex = scripted(obs,hist)
            ref = actor.act_inference(obs,hist)
            torch.testing.assert_close(action,ref,atol=2e-6,rtol=2e-6)
            current = torch.randn_like(prev) * 3
            physics = scripted.physics(z,ex,prev,current)
            raw = actor.physics_heads(z,ex,prev,current)
            torch.testing.assert_close(physics[0].flatten(1),raw.grf_normalized*model.grf_scale)
            torch.testing.assert_close(physics[1],raw.wrench_raw_normalized*model.wrench_scale)
            errors[str(b)] = float((action-ref).abs().max())
            for k,v in dict(obs=obs,history=hist,previous_executed_total_nm=prev,current_nominal_total_nm=current,action=action,latent=z,explicit=ex,
                            grf_yaw_n=physics[0],wrench_yaw_raw=physics[1],wrench_yaw_qp=physics[2]).items():
                golden[f'b{b}_{k}'] = v.numpy()
        # Conversion parity with nonunit actuator gains, zero FF gain and clipping.
        from rsl_rl.modules.hard_pact_control import execution_feedforward
        from rsl_rl.algorithms.hard_pact_qp_curriculum import execution_torque
        target, q, v = model.default_q[None]+.1, model.default_q[None], torch.ones(1,12)*.3
        motor, fw, bw = torch.ones(1,12)*.8, torch.ones(1,12)*1.3, torch.ones(1,12)*.9
        fw[:,0] = 0
        kp, kd, limits = torch.ones(1,12)*30, torch.ones(1,12)*.75, torch.tensor([23.7,23.7,45.43]*4)
        pd,req,base = scripted.nominal(target,torch.ones(1,12),q,v,kp,kd,motor,bw,fw,limits)
        candidate, caps, alpha, accepted = base+50, torch.tensor([12.,12.,18.]*4), torch.tensor([.5]), torch.tensor([True])
        selected = scripted.execution(base,candidate,accepted,alpha,caps,limits)
        torch.testing.assert_close(selected,execution_torque(base,candidate,accepted,alpha,caps,limits))
        pars=dict(control_kp=kp,control_kd=kd,control_motor_strength=motor,control_feedback_weight=bw,control_feedforward_weight=fw)
        reconstructed,command,physical,available=execution_feedforward(selected,target,q,v,pars)
        for x,y in zip(scripted.feedforward_command(selected,pd,motor,fw),(command,physical,available)):
            torch.testing.assert_close(x,y)
        torch.testing.assert_close(reconstructed,selected)
        torch.testing.assert_close(scripted.execution(base,candidate,torch.tensor([False]),alpha,caps,limits),candidate)
        torch.testing.assert_close(scripted.execution(base,candidate,accepted,torch.tensor([0.]),caps,limits),base)
        quat=torch.tensor([[0.,0.,2**-.5,2**-.5]])
        forces=torch.tensor([[[1.,0.,0.]]*4]);wrench=torch.tensor([[1.,0.,0.,1.,0.,0.]])
        wf,ww=scripted.world_inputs(quat,forces,wrench)
        torch.testing.assert_close(wf,torch.tensor([[[0.,1.,0.]]*4]),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(ww,torch.tensor([[0.,1.,0.,0.,1.,0.]]),atol=2e-6,rtol=2e-6)
        ex=torch.zeros(1,12);ex[:,0]=model.lin_scale;ex[:,11]=.38
        eh,ev=scripted.height_state(ex,quat)
        torch.testing.assert_close(eh,ex[:,11:12])
        torch.testing.assert_close(ev,torch.tensor([[0.,1.,0.]]),atol=2e-6,rtol=2e-6)
    np.savez_compressed(out/'neural_vectors.npz',**golden)
    # No Python source/module registration is needed to load in a clean process.
    subprocess.run([sys.executable,'-I','-c',
        'import torch,sys; m=torch.jit.load(sys.argv[1]); o=m(torch.zeros(1,57),torch.zeros(1,int(sys.argv[2]))); assert o[0].shape==(1,24); print("isolated JIT reload passed")',
        str(out/'policy.pt'),str(model.history_dim)],check=True,cwd='/tmp')
    from legged_gym.scripts.train_hard_pact import prepare_solver_runtime
    prepare_solver_runtime(['--qp_solver','cupiqp'])
    from rsl_rl.algorithms.hard_pact_qp import HardPACTQPConfig, HardPACTDifferentiableQP
    from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
    cfg=HardPACTQPConfig.from_dict(t['algorithm']['hard_pact_qp'])
    curriculum=QPCurriculum(cfg,t['algorithm']['actor_physics_warmup_iterations'])
    curriculum.load_state_dict(s['hard_pact_qp_curriculum'])
    effective, alpha=curriculum.begin(int(s['iter'])-1)
    effective=dataclasses.replace(effective,height_target=e['rewards']['base_height_target'] if effective.height_target is None else effective.height_target,
        height_velocity_obs_scale=e['normalization']['obs_scales']['lin_vel'])
    write_json(out/'qp_settings.json',dataclasses.asdict(effective))
    # Pure tensor compilation is a performance switch, not a numerical setting.
    fixture_cfg=dataclasses.replace(effective,compile_tensor_ops=False)
    urdf=ROOT/'resources/robots/go2/urdf/go2.urdf'
    joints={j.attrib['name']:j.find('limit').attrib for j in ET.parse(urdf).getroot().findall('joint') if j.find('limit') is not None}
    names=e['asset']['dof_names']
    bound={k:[float(joints[n][k]) for n in names] for k in ('lower','upper','effort','velocity')}
    write_json(out/'joint_limits.json',dict(order=names,**bound,source='Go2 URDF hard position limits and matching go2_lab_cfg.py actuator effort/velocity limits; verify destination readback'))
    qp=HardPACTDifferentiableQP(fixture_cfg,bound['effort'],bound['lower'],bound['upper'],bound['velocity'])
    from legged_gym.dynamics import create_go2_dynamics
    dyn=create_go2_dynamics('bard',str(urdf),device=a.device,batch_capacity=4,default_joint_position=model.default_q.to(a.device))
    q=torch.zeros(4,19,device=a.device);q[:,2]=.35;q[:,6]=1;q[:,7:]=model.default_q.to(a.device)
    v=torch.zeros(4,18,device=a.device)
    # Deterministic nominal-model states, NOT a simulator rollout or hardware validation.
    v[1,0]=.2;v[1,6:]=.1
    q[2,7]=bound['upper'][0]+.5  # inconsistent hard q/v envelope: soft-joint recovery
    with torch.no_grad():
        ctx=dyn.build_context(q,v,need_qp=True)
        d={k:getattr(ctx,k).clone() for k in ('mass_matrix','bias','foot_jacobians','base_jacobian','foot_acceleration_bias')}
        d.update(tau_nom=torch.zeros(4,12,device=a.device),force_pred_world=torch.zeros(4,4,3,device=a.device),
            wrench_pred_world=torch.zeros(4,6,device=a.device),contact_probability=torch.ones(4,4,device=a.device),
            previous_torque=torch.zeros(4,12,device=a.device),joint_position=q[:,7:],joint_velocity=v[:,6:],
            dt=torch.full((4,1),.005,device=a.device),base_quaternion=q[:,3:7],
            base_angular_velocity_world=v[:,3:6],base_linear_velocity_world=v[:,:3],velocity_command=torch.zeros(4,3,device=a.device),
            estimated_height=torch.full((4,1),.35,device=a.device),estimated_base_linear_velocity_world=v[:,:3],
            effective_kp=torch.full((4,12),30.,device=a.device),effective_kd=torch.full((4,12),.75,device=a.device))
        d['force_pred_world'][:,:,2]=35
        d['contact_probability'][1]=torch.tensor([1.,0.,0.,1.],device=a.device)
        d['wrench_pred_world'][1]=torch.tensor([3.,-2.,-8.,.2,-.3,.1],device=a.device)
        # Bridge one reproducible synthetic sensor packet through the actual
        # checkpoint's networks/controller to QP inputs (not a measured rollout).
        sensor_obs,sensor_raw=scripted.observation(torch.zeros(1,3),torch.tensor([[0.,0.,-1.]]),
            torch.zeros(1,3),model.default_q[None],torch.zeros(1,12),torch.zeros(1,24))
        sensor_history=scripted.append_history(torch.zeros(1,model.history_dim),sensor_raw)
        sensor_action,latent,explicit=scripted(sensor_obs,sensor_history)
        _,target,ff=scripted.action_commands(sensor_action)
        unit=torch.ones(1,12)
        _,_,tau=scripted.nominal(target,ff,model.default_q[None],torch.zeros(1,12),unit*30,unit*.75,unit,unit,unit,torch.tensor(bound['effort']))
        grf,raw_wrench,wrench=scripted.physics(latent,explicit,torch.zeros(1,12),tau)
        d['tau_nom'][3:]=tau.to(a.device)
        d['force_pred_world'][3:]=grf.to(a.device)  # identity orientation
        d['wrench_pred_world'][3:]=wrench.to(a.device)
        d['contact_probability'][3:]=explicit[:,3:7].to(a.device)
        d['estimated_height'][3:]=explicit[:,11:12].to(a.device)
        d['estimated_base_linear_velocity_world'][3:]=(explicit[:,:3]/model.lin_scale).to(a.device)
        dtype=qp._solve_dtype(d['tau_nom'])
        m=qp._build({k:x.to(dtype) for k,x in d.items()})
        recovery=qp._soft_joint_problem(m)
        result=qp.solve(differentiable=False,**d)
        # Exercise deterministic fallback independently, without contaminating matrix fixtures.
        bad={k:x[3:].clone() for k,x in d.items()};bad['mass_matrix'].fill_(float('nan'))
        fallback=qp.solve(differentiable=False,**bad)
        assert int(fallback.stage[0])==2
        caps=qp.execution_correction_limits(d['tau_nom'])
        executed=execution_torque(d['tau_nom'],result.tau_safe,result.stage<2,1.,caps,qp.torque_limits.to(d['tau_nom']))
        vectors={f'input_{k}':x.cpu().numpy() for k,x in d.items()}
        for k,value in dict(obs=sensor_obs,history=sensor_history,action=sensor_action,explicit=explicit,
                            latent=latent,previous_torque=torch.zeros(1,12)).items():vectors['policy_fixture_'+k]=value.numpy()
        for prefix,problem in [('primary',m),('recovery',recovery)]:
            for f in dataclasses.fields(problem):
                val=getattr(problem,f.name)
                if torch.is_tensor(val):vectors[prefix+'_'+f.name]=val.cpu().numpy()
            G,h,lo,hi=qp._cupiqp_native_pack(problem)
            for k,x in dict(native_G=G,native_h=h,native_lower=lo,native_upper=hi).items():vectors[prefix+'_'+k]=x.cpu().numpy()
        assert (result.stage == 0).any() and (result.stage == 1).any(), 'fixtures must exercise primary and recovery'
        for k in ('tau_safe','force_world','qdd','stage','recovery_slack'):
            val=getattr(result,k,None)
            if torch.is_tensor(val):vectors['output_'+k]=val.cpu().numpy()
        vectors['output_executed_torque']=executed.cpu().numpy()
        physical_x=torch.cat((result.tau_safe,result.force_world.flatten(1)),-1).to(dtype)
        recovered_x=torch.cat((physical_x,result.recovery_slack.to(dtype)),-1)
        certificate_checks={}
        for name, problem, x, mask in [('primary',m,physical_x,result.stage==0),('recovery',recovery,recovered_x,result.stage==1)]:
            scaled=x/problem.variable_scale
            passed,er,ir=qp._certificate(problem,scaled,qp._profile(False)['feasibility'])
            assert passed[mask].all()
            vectors[name+'_selected_z']=scaled.cpu().numpy()
            vectors[name+'_selected_valid']=mask.cpu().numpy()
            vectors[name+'_selected_objective']=(.5*(scaled*(problem.Q@scaled[...,None]).squeeze(-1)).sum(-1)+(problem.p*scaled).sum(-1)).cpu().numpy()
            certificate_checks[name]=float(ir[mask].max())
        vectors['fallback_torque']=fallback.tau_safe.cpu().numpy()
        vectors['source_q_xyzw']=q.cpu().numpy();vectors['source_velocity_world']=v.cpu().numpy()
        np.savez_compressed(out/'qp_vectors.npz',**vectors)
        # .npy and raw row-major arrays permit C++ readers without Python/pickle.
        (out/'arrays').mkdir()
        index={}
        for name,value in {**golden,**vectors}.items():
            value=np.ascontiguousarray(value)
            value.tofile(out/'arrays'/f'{name}.bin')
            index[name]=dict(shape=list(value.shape),dtype=value.dtype.str,order='C',file=f'arrays/{name}.bin')
        write_json(out/'array_index.json',index)
        write_json(out/'fixture_cases.json',dict(rows=['nominal standing mechanics with support reference',
            'two-contact moving state with known wrench','out-of-limit state requiring recovery',
            'synthetic standing observation through checkpoint policy/decoders'],
            fallback='row 3 inputs with nonfinite mass_matrix',measured_trajectory=False))
        stages=result.stage.cpu().tolist()
    for name in ('hard_pact_resolved_config.json','hard_pact_deployment_contract.json','hard_pact_run_metadata.json'):
        shutil.copy2(run/name,out/name)
    optional_metadata = ('grf_semantics.json', 'liquid_contract.json', 'liquid_qp_execution.json',
                         'liquid_episode_startup.json', 'training_transfer_report.json')
    for name in optional_metadata:
        if (run/name).exists():
            shutil.copy2(run/name,out/name)
    # Finetuning runs did not save the runtime contact-view metadata file.
    # Preserve the actual saved configuration, not a fabricated runtime audit.
    if not (run/'grf_semantics.json').exists():
        write_json(out/'grf_semantics.json', dict(source='checkpoint resolved configuration',
            runtime_contact_view_metadata_available=False, saved_grf_configuration=e['sim']['grf']))
    shutil.copy2(urdf,out/'go2.urdf')
    archive=out/'reference_source';archive.mkdir()
    sources=list((ROOT/'rsl_rl/algorithms').glob('hard_pact_qp*.py'))+list((ROOT/'legged_gym/dynamics').glob('*.py'))
    sources += [ROOT/x for x in ['rsl_rl/modules/hard_pact_control.py','rsl_rl/modules/hard_pact_physics.py',
        'rsl_rl/modules/actor_critic_hard_pact.py','legged_gym/envs/go2/go2_hard_pact/go2_hard_pact.py',
        'legged_gym/envs/go2/go2_hard_pact/deployment.py','legged_gym/envs/go2/go2_pact/go2_pact.py',
        'legged_gym/simulator/isaaclab_simulator_pact.py','resources/robots/go2/go2_lab_cfg.py']]
    for source in sources:
        dest=archive/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    for source in Path(__file__).parent.iterdir():
        if source.is_file() and (source.suffix in ('.py','.rst','.cpp') or source.name=='CMakeLists.txt'):
            shutil.copy2(source,out/source.name)
    # The reusable API/QP document used to pin the original checkpoint in prose.
    # Generate identity and validation for THIS export; never inherit old test claims.
    readme = (out/'README.rst').read_text()
    start = readme.index('Start with ``manifest.json``')
    end = readme.index('``policy.pt`` is a self-contained')
    stage = s['training_state'].get('stage')
    readme = readme[:start] + (
        f'Pinned checkpoint: ``{checkpoint}``.\n\n'
        f'SHA256: ``{before}``. Stored next-update index: {s["iter"]}.\n'
        f'Stage metadata: ``{stage}``; stage-end: {s["training_state"].get("stage_end")}.\n\n'
        'See manifest.json, SHA256.json, validation.json and qp_settings.json.\n'
        'The liquid TCN is a frozen training-environment surrogate, NOT a required\n'
        'hardware controller input or model. It is deliberately not bundled.\n'
        'The optimizer/training checkpoint is also excluded. No hardware or\n'
        'closed-loop simulator validation is implied by this export.\n\n') + readme[end:]
    readme = readme.replace('Nov29 HardPACT native deployment handoff', 'HardPACT native deployment handoff')
    readme = readme.replace('logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_14000.pt', str(checkpoint))
    (out/'README.rst').write_text(readme)
    (out/'VALIDATION.rst').write_text('Validation for this export\n==========================\n\n'
        'See validation.json for executed neural, conversion, isolated-load and actual\n'
        'BARD/cuPIQP synthetic conformance checks. Run verify.py for standalone CPU\n'
        'checksum, neural-vector and QP-matrix checks. No simulator/hardware test\n'
        'or native C++ QP implementation was run by the exporter.\n')
    if compatibility is not None:
        previous_qp = json.loads((a.reference_bundle/'qp_settings.json').read_text())
        current_qp = dataclasses.asdict(effective)
        compatibility['qp_setting_differences'] = {k: dict(previous=previous_qp.get(k), current=v)
            for k,v in current_qp.items() if previous_qp.get(k) != v}
        write_json(out/'controller_compatibility.json', compatibility)
    write_json(out/'validation.json',dict(neural_max_abs_error=errors,isolated_reload=True,conversion_parity=True,
        qp_fixture_stages=stages,fallback_stage=2,fixture_origin='synthetic states, nominal BARD mechanics, actual cuPIQP solve',
        selected_normalized_violation=certificate_checks,simulator_or_hardware_validation=False))
    write_json(out/'manifest.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=before,next_update=s['iter'],
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        checkpoint_source_commit=s['training_state']['source_commit'],
        legacy_shared_explicit_export=a.legacy_shared_explicit,
        stage=stage, stage_end=s['training_state'].get('stage_end'),
        parent_checkpoint=s['training_state'].get('parent'),
        missing_optional_run_metadata=[name for name in optional_metadata if not (run/name).exists()],
        dirty_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        torch_version=torch.__version__,runtime_versions={name:importlib.metadata.version(name) for name in ('bard','cupiqp','warp-lang','numpy')},
        training_curriculum=s['hard_pact_qp_curriculum'],
        deployment=dict(solves_per_interval=4,alpha=1,physics_dt=.005,policy_dt=.02),
        saved_execution_alpha=alpha,fixture_overrides={'compile_tensor_ops':False},
        solver_rollout_profile=qp._profile(False)))
    write_json(out/'SHA256.json',{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()})
    print(json.dumps(dict(output=str(out),checkpoint_sha256=before,stages=stages,neural_errors=errors)))


if __name__=='__main__':main()
