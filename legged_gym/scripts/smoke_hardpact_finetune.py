"""Explicit test-only accelerated schedule and bounded Isaac Lab integration."""
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import time
import torch


def configure(args,env,train,liquid):
    args.num_envs=2
    env.terrain.num_rows=env.terrain.num_cols=2;env.terrain.max_init_terrain_level=1
    train.runner.resume=False;train.policy.pretrained_path=None
    train.runner.num_steps_per_env=4
    train.algorithm.num_learning_epochs=train.algorithm.num_mini_batches=train.algorithm.num_encoder_epochs=1
    train.algorithm.ppo_qp_shard_percentage=100.
    train.algorithm.bard_batch_capacity=32
    train.algorithm.hard_pact_qp.update(warmup_iterations=0)
    liquid.warmup_iterations=1;liquid.ramp_iterations=2;liquid.total_iterations=4
    liquid.mass_increment_kg=3.;liquid.mass_step_iterations=1


def run_checkpoint(env,runner,state,source):
    """Small-batch learning smoke, not a production full-state stage transfer."""
    import hashlib
    from rsl_rl.utils import training_checkpoint as tc
    from rsl_rl.algorithms.hard_pact_qp_curriculum import QPCurriculum
    assert tc.ownership(runner)==state['contract']['optimizer_ownership']
    # Strict weights-only preflight already ran in the normal loader. Retain
    # named optimizer state, but intentionally use fresh small-batch episodes.
    tc.restore_learning(runner,state)
    runner.qp_curriculum=QPCurriculum(runner.alg.qp_config,runner.alg.actor_physics_warmup_iterations)
    runner.qp_curriculum.load_state_dict(state['qp_curriculum'])
    env.liquid.origin_iteration=runner.current_learning_iteration
    runner._set_hard_pact_qp_iteration(runner.current_learning_iteration)
    from rsl_rl.liquid_surrogate import assert_full_liquid_qp
    assert_full_liquid_qp(runner.qp_curriculum,runner.current_learning_iteration,
                         env.cfg.sim.dt,env.cfg.control.decimation)
    for n,opt in tc.optimizers(runner).items():equal(opt.state_dict(),state['optimizers'][n])
    report=dict(source=source,source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        source_iteration=runner.current_learning_iteration,num_envs=env.num_envs,
        scope='test-only reduced batch/terrain/epochs; fresh physical and environment curriculum state; not exact stage-transfer validation',
        optimizer_restored=True,losses=[])
    peaks=torch.zeros(6,device=env.device);active=0;error=0.;applied=[]
    original=env._apply_sustained_world_wrench
    def audit(w):
        applied.append(w.detach().clone());return original(w)
    env._apply_sustained_world_wrench=audit
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats(env.device)
    log=runner.log
    def checked_log(values):
        losses={k:float(v) for k,v in values.items() if 'loss' in k and isinstance(v,(int,float))}
        assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
        report['losses'].append(losses);log(values)
    runner.log=checked_log
    try:
        with torch.inference_mode():
            obs,hist,_,_=env.get_observations()
            for _ in range(65):
                applied.clear()
                action=runner.alg.actor_critic.act_inference(obs,hist)
                result=env.step(action)
                obs,hist,_,_=env.get_observations()
                actual=torch.stack(applied).mean(0)
                label=env._pending_disturbance_transition['total_external_wrench_label_world']
                error=max(error,(actual-label).abs().max().item())
                peaks=torch.maximum(peaks,actual.abs().amax(0));active+=int(actual.abs().any())
                assert torch.isfinite(obs).all()
        assert active>0 and error<1e-5
        env._apply_sustained_world_wrench=original
        runner.learn(1,init_at_random_ep_len=False)
        assert all(torch.isfinite(p).all() for m in tc.modules(runner).values() for p in m.parameters())
        assert all(not p.requires_grad and p.grad is None for p in env.liquid.cache.model.parameters())
        report.update(status='passed',active_control_steps=active,probe_control_steps=65,
            applied_label_max_error=error,maximum_applied_components=peaks.tolist(),
            next_iteration=runner.current_learning_iteration,frozen_tcn=True,
            elapsed_seconds=time.perf_counter()-started,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(env.device))
        print('LIQUID_CHECKPOINT_SMOKE_PASS '+json.dumps(report),flush=True)
    finally:
        Path(runner.log_dir,'checkpoint_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        if runner.writer:runner.writer.close()
        env.simulator._app_launcher.app.close()


def equal(a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a,b.to(a.device),rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def run_validation(env,runner,state,source,updates):
    """Strict production-size stage transfer; bounded real PPO + fresh resume.

    No hyperparameters, terrain, environment count, schedules or solver settings
    are reduced here. Detailed validation is opt-in, never training logging.
    """
    import hashlib
    from rsl_rl.utils import training_checkpoint as tc
    from rsl_rl.liquid_surrogate import remaining_liquid_iterations, assert_full_liquid_qp
    root=Path(runner.log_dir)
    # The internal resume audit writes its own transfer report. Keep the initial
    # production preflight/transfer record as well.
    initial_report=root/'training_transfer_report.json'
    if initial_report.exists():
        (root/'validation_initial_transfer_report.json').write_text(initial_report.read_text())
    report=dict(status='running',source=source,
        source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        source_iteration=state['next_iteration'],num_envs=env.num_envs,
        rollout_steps=runner.num_steps_per_env,updates=updates,
        scope='strict production configuration and full training-state load; fresh physics',losses=[])
    for name,model in tc.modules(runner).items():equal(model.state_dict(),state['models'][name])
    for name,opt in tc.optimizers(runner).items():equal(opt.state_dict(),state['optimizers'][name])
    for name,value in state['transferable_progress']['terrain'].items():equal(getattr(env.simulator,name),value)
    equal(env.reward_scales,state['transferable_progress']['reward_scales'])
    equal(env.command_curriculum_state_dict()['ranges'],state['transferable_progress']['commands']['ranges'])
    report['learning_and_shared_progress_preserved']=True
    report['tcn']=env.liquid.contract()
    qp=runner.alg.hard_pact_qp
    solve=qp.solve
    counts={'rollout_rows':0,'ppo_rows':0,'differentiable_calls':0}
    alpha_error=torch.zeros((),device=env.device)
    grad_finite=torch.ones((),device=env.device,dtype=torch.bool)
    grad_calls=[0]
    def gradient(g):
        grad_finite.logical_and_(torch.isfinite(g).all());grad_calls[0]+=1
    hooks=[p.register_hook(gradient) for model in tc.modules(runner).values()
           for p in model.parameters() if p.requires_grad]
    def audited_solve(*a,**kw):
        differentiable=kw.get('differentiable',True)
        counts['ppo_rows' if differentiable else 'rollout_rows']+=kw['tau_nom'].shape[0]
        counts['differentiable_calls']+=int(differentiable)
        if not differentiable:
            alpha_error.copy_(torch.maximum(alpha_error,(kw['execution_alpha']-1).abs().max()))
        return solve(*a,**kw)
    qp.solve=audited_solve
    applied=[];apply=env._apply_sustained_world_wrench;step=env.step
    label_error=torch.zeros((),device=env.device);active=torch.zeros_like(label_error)
    def audited_apply(w):
        applied.append(w.detach().clone());return apply(w)
    def audited_step(*a,**kw):
        applied.clear();out=step(*a,**kw)
        assert len(applied)==4
        actual=torch.stack(applied).mean(0)
        label=env._pending_disturbance_transition['total_external_wrench_label_world']
        label_error.copy_(torch.maximum(label_error,(actual-label).abs().max()))
        active.add_(actual.abs().any(-1).sum())
        return out
    env._apply_sustained_world_wrench=audited_apply;env.step=audited_step
    log=runner.log
    def audited_log(values):
        losses={k:float(v) for k,v in values.items() if 'loss' in k and isinstance(v,(int,float))}
        assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
        report['losses'].append(losses)
        report.setdefault('timing',[]).append({k:float(values[k]) for k in ('collection_time','learn_time') if k in values})
        return log(values)
    runner.log=audited_log
    torch.cuda.synchronize(env.device);torch.cuda.reset_peak_memory_stats(env.device);started=time.perf_counter()
    try:
        runner.learn(updates,init_at_random_ep_len=False)
        torch.cuda.synchronize(env.device)
        report.update(elapsed_seconds=time.perf_counter()-started,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(env.device),
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(env.device),
            memory_scope='PyTorch only; excludes simulator/cuPIQP driver allocations',**counts)
        assert counts['rollout_rows']==updates*runner.num_steps_per_env*env.num_envs*4,counts
        assert counts['ppo_rows']>0 and counts['differentiable_calls']>0
        assert alpha_error.item()==0 and grad_calls[0]>0 and grad_finite.item()
        assert label_error.item()<1e-5 and active.item()>0
        assert all(not p.requires_grad and p.grad is None for p in env.liquid.cache.model.parameters())
        assert all(torch.isfinite(p).all() for m in tc.modules(runner).values() for p in m.parameters())
        # Nested destination protects original run and permits strict reload.
        saved=root/'validation_resume'/'model.pt';saved.parent.mkdir()
        runner.save(saved)
        before=torch.load(saved,map_location=env.device,weights_only=False)[tc.KEY]
        origin=env.liquid.origin_iteration
        remaining=remaining_liquid_iterations(env.liquid.config,runner.current_learning_iteration,origin)
        runner.load(saved,operation='resume')
        for name,model in tc.modules(runner).items():equal(model.state_dict(),before['models'][name])
        for name,opt in tc.optimizers(runner).items():equal(opt.state_dict(),before['optimizers'][name])
        assert env.liquid.origin_iteration==origin
        assert remaining_liquid_iterations(env.liquid.config,runner.current_learning_iteration,origin)==remaining
        assert not env.liquid.steps.any() and not env.liquid.last_wrench.any()
        execution=assert_full_liquid_qp(runner.qp_curriculum,runner.current_learning_iteration,env.cfg.sim.dt,4)
        report.update(status='passed',execution=execution,applied_label_max_error=label_error.item(),
            active_environment_intervals=int(active.item()),finite_gradient_hooks=grad_calls[0],
            frozen_tcn=True,resume_preserved=True,reset_warmup_cleared=True,
            remaining_iterations=remaining,next_iteration=runner.current_learning_iteration)
        print('LIQUID_PRODUCTION_VALIDATION_PASS '+json.dumps(report),flush=True)
    except Exception as error:
        report.update(status='failed',error=repr(error))
        raise
    finally:
        for h in hooks:h.remove()
        qp.solve=solve;env.step=step;env._apply_sustained_world_wrench=apply;runner.log=log
        (root/'production_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        if runner.writer:runner.writer.close()
        try:env.simulator._app_launcher.app.close()
        except SystemExit:
            if report['status']!='passed':raise SystemExit(1)


def run(env,runner,config):
    from rsl_rl.utils import training_checkpoint as tc
    from legged_gym.envs.go2.go2_hard_pact import training_state
    root=Path(runner.log_dir);started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats(env.device)
    report=dict(test_only=True,num_envs=env.num_envs,phases=[],losses=[],
        note='Tiny freshly initialized RSS coupled-PPO policy; this is not a pretrained policy performance evaluation.')
    original_log=runner.log
    def log(values,*args,**kwargs):
        losses={k:float(v) for k,v in values.items() if 'loss' in k and isinstance(v,(int,float))}
        assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
        report['losses'].append(losses)
        return original_log(values,*args,**kwargs)
    runner.log=log
    try:
        # One real PPO/estimator update, then exercise the normal complete-state
        # transfer and resume operations using an explicitly synthetic fixture.
        runner.learn(1,init_at_random_ep_len=False)
        assert all(torch.isfinite(p).all() for m in tc.modules(runner).values() for p in m.parameters())
        source_dir=root/'synthetic_source';source_dir.mkdir()
        contract=env.training_environment_contract;progress=env.export_training_progress
        def source_contract():
            c=training_state.environment_contract(env);c['settings'].pop('liquid');return c
        env.training_environment_contract=source_contract
        env.export_training_progress=lambda:training_state.export_progress(env)
        source=source_dir/'model.pt'
        try:runner.save(source)
        finally:env.training_environment_contract=contract;env.export_training_progress=progress
        saved=torch.load(source,map_location=env.device,weights_only=False)[tc.KEY]
        runner.load(source,operation='stage_transfer',target_stage='liquid')
        assert env.liquid.origin_iteration==runner.current_learning_iteration==1
        assert env.liquid.local_iteration==0 and not env.liquid.steps.any()
        for n,m in tc.modules(runner).items():equal(m.state_dict(),saved['models'][n])
        for n,o in tc.optimizers(runner).items():equal(o.state_dict(),saved['optimizers'][n])
        equal(env.command_curriculum_state_dict()['ranges'],saved['transferable_progress']['commands']['ranges'])
        equal(env.reward_scales,saved['transferable_progress']['reward_scales'])
        # Policy-free standing probe makes startup timing observable separately
        # from the initially random policy's falls. Uses the real simulator and
        # callback. Terminations stay enabled; observed coverage is asserted.
        peaks=torch.zeros(6,device=env.device);max_error=0.;reset_checked=False
        applied=[];apply=env._apply_sustained_world_wrench
        def audited_apply(wrench):
            applied.append(wrench.clone())
            return apply(wrench)
        env._apply_sustained_world_wrench=audited_apply
        steps=0
        for local in (0,1,3):
            env.liquid.begin_iteration(env.liquid.origin_iteration+local)
            with torch.inference_mode():
                env.reset_training_episodes()
                phases=deepcopy(env.liquid.schedule)
                active_steps=0;valid_steps=0
                for k in range(65):
                    applied.clear()
                    env.step(torch.zeros(env.num_envs,24,device=env.device))
                    # Both labels are the exact interval-average actual load.
                    packet=env._pending_disturbance_transition
                    assert len(applied)==env.cfg.control.decimation
                    actual=torch.stack(applied).mean(0)
                    err=(actual-packet['total_external_wrench_label_world']).abs().max().item()
                    equal(packet['sustained_wrench_active_mask'],torch.stack(applied).abs().any(0).any(-1,keepdim=True))
                    max_error=max(max_error,err)
                    assert torch.isfinite(env.obs_buf).all() and torch.isfinite(env.simulator.base_pos).all()
                    peaks=torch.maximum(peaks,env.liquid.last_wrench.abs().amax(0))
                    active_steps+=int(env.liquid.last_wrench.abs().any())
                    valid_steps+=int(env.liquid.valid.all());steps+=1
                    if local==3 and k==55:
                        other_age=env.liquid.steps[1].clone()
                        env.reset_idx(torch.tensor([0],device=env.device))
                        assert env.liquid.steps[0]==0 and env.liquid.steps[1]==other_age
                        assert not env.liquid.last_wrench[0].any()
                        reset_checked=True
                phases.update(active_control_steps=active_steps,valid_control_steps=valid_steps)
                report['phases'].append(phases)
        assert max_error==0 and reset_checked and peaks[:3].max()>0 and peaks[3:].max()>0
        assert all(p['active_control_steps']>0 for p in report['phases'])
        assert all(not p.requires_grad and p.grad is None for p in env.liquid.cache.model.parameters())
        # Resume preserves curriculum/configuration and optimizer moments but
        # correctly creates fresh simulator episodes and a fresh real-time gate.
        target=root/'resume_fixture';target.mkdir();resume=target/'model.pt'
        runner.save(resume);liquid_state=deepcopy(env.liquid.state_dict())
        runner.load(resume,operation='resume')
        assert env.liquid.local_iteration==liquid_state['local_iteration']
        assert not env.liquid.steps.any() and not env.liquid.last_wrench.any()
        assert env.liquid.contract()==liquid_state['contract']
        runner.learn(1,init_at_random_ep_len=False)
        report.update(status='passed',runtime_seconds=time.perf_counter()-started,
            physics_steps=steps*env.cfg.control.decimation,
            maximum_applied_components_N_Nm=peaks.tolist(),applied_label_max_error=max_error,
            frozen_surrogate=True,async_reset=True,stage_transfer=True,resume=True,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(env.device),
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(env.device),
            memory_scope='PyTorch allocator only; excludes PhysX/Kit and driver allocations')
        (root/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        versions={name:importlib.metadata.version(name) for name in ('torch','numpy','isaaclab','isaacsim','warp-lang')}
        (root/'runtime-versions.json').write_text(json.dumps(versions,indent=2)+'\n')
        print('LIQUID_SMOKE_PASS '+json.dumps(report),flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        report.update(status='failed',runtime_seconds=time.perf_counter()-started)
        (root/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        raise
    finally:
        if runner.writer:runner.writer.close()
        try: env.simulator._app_launcher.app.close()
        except SystemExit:
            if report.get("status") != "passed": raise SystemExit(1)
