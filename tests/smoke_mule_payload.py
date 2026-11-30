"""Bounded Isaac Lab/MULERunner check; production rewards unless explicitly opted out."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
from copy import deepcopy
import torch
from legged_gym.envs.go2.go2_mule.go2_mule_config import resolve_go2_mule
from legged_gym.envs.go2.go2_mule.go2_mule_isaaclab import IsaacLabMULEEnv
from legged_gym.envs.go2.go2_mule.rolling_payload import sphere_inertia
from rsl_rl.runners.mule_runner import MULERunner


def test_only_mule_tracking_reward(env,packet,failure,timeout):
    # Deliberately NOT the paper's two production objectives. Separate streams
    # exercise the real dual learner without claiming reward reproduction.
    error=(packet.velocity_b[:,:2]-env.commands[:,:2]).square().sum(-1)
    nominal=env.dt*torch.nan_to_num(torch.exp(-error)-failure.float())
    adaptive=env.dt*torch.nan_to_num(.5*torch.exp(-2*error)-failure.float())
    return nominal,adaptive


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',default='cuda:0'); p.add_argument('--num-envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=4); p.add_argument('--mode',choices=('rolling','nominal'),default='rolling')
    p.add_argument('--physical-checks',action='store_true'); p.add_argument('--output-dir',default='/tmp/mule_payload')
    p.add_argument('--test-reward',action='store_true',help='Use the old diagnostic-only callback')
    p.add_argument('--curriculum-checks',action='store_true',help='Test-local fast shared gate: nominal -> rolling/joint')
    p.add_argument('--reference-collection',action='store_true',help='Use full-batch reset refresh/material transfers for comparison')
    p.add_argument('--refresh-timing-repeats',type=int,default=0,help='Bounded matched partial-reset refresh microbenchmark (0 disables)')
    args=p.parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    overrides={'env.num_envs':args.num_envs,'terrain.num_rows':1,'terrain.num_cols':2,
        'terrain.max_init_terrain_level':0,'terrain.terrain_proportions':[1.]+[0.]*10,
        'sim.console_debug':False,'viewer.debug_vis':False}
    if args.physical_checks:
        probe=resolve_go2_mule()
        overrides['domain_rand.push_robots']=False
        for key in vars(probe.shared.domain_rand):
            if key.startswith('randomize_'): overrides['domain_rand.'+key]=False
    if args.curriculum_checks:
        overrides.update({'domain_rand.use_domainrand_curriculum':True,
            'domain_rand.use_joint_dynamics_curriculum':False,'domain_rand.use_mass_com_curriculum':False,
            'domain_rand.disabled_curriculum_use_final_bounds':False,'domain_rand.use_disturbance_curriculum':True,
            'domain_rand.push_warmup':0,'domain_rand.step_interval':1,'domain_rand.min_reward_to_step':0.,
            'domain_rand.recovery_ratio':.01,'domain_rand.disturbance_progress_delta':.25,
            'domain_rand.disturbance_settling_iterations':1,'domain_rand.disturbance_gate_window_iterations':1,
            'domain_rand.disturbance_gate_min_env_seconds':.01,'domain_rand.disturbance_failure_allowance':100.})
    resolved=resolve_go2_mule(environment_overrides=overrides,
        training_overrides=dict(nominal_warmup_iterations=1,adaptive_ramp_iterations=1 if args.curriculum_checks else 0,num_steps_per_env=args.steps,num_learning_epochs=1,auxiliary_epochs=1,num_mini_batches=1),
        payload_overrides=dict(mode=args.mode),curriculum_overrides=dict(
            follow_disturbance_curriculum=args.curriculum_checks,auto_joint_adaptation=args.curriculum_checks))
    env=None; status=1
    try:
        kwargs=dict(reward_fn=test_only_mule_tracking_reward,reward_contract='test_only_tracking_v1') if args.test_reward else {}
        env=IsaacLabMULEEnv(resolved,args.gpu,True,**kwargs)
        env.collection_optimizations=env.simulator.collection_optimizations=not args.reference_collection
        packet=env.reset(); s=env.simulator; checks={}
        labels=env.physical_labels()
        assert (labels['realized_robot']['tray_mass']>0).all()
        assert torch.equal(labels['total_ball_mass_kg'],(s.ball_mass*s.payload_active[:,None]).sum(-1))
        if args.curriculum_checks:
            assert not s.payload_active.any()
            for b in s.balls:
                assert b.root_physx_view.get_disable_gravities().all()
                assert (b.data.root_pos_w[:,2]<-99).all()
            checks['inactive_positive_mass_no_interaction']=True
        if args.mode=='nominal': assert not s.balls and labels['total_ball_mass_kg'].count_nonzero()==0
        labels['realized_robot']['motor_strength'].zero_()
        assert (s._motor_strength>0).all()  # owned labels, no property aliases
        rng=env.actor_observation_cache.generator.get_state().clone()
        torch.testing.assert_close(packet.actor,env.observe().actor,rtol=0,atol=0)
        assert torch.equal(rng,env.actor_observation_cache.generator.get_state())
        before=env.observe(); roots=s._robot.data.root_link_state_w.clone()
        env.reset(torch.tensor([0],device=args.gpu))
        torch.testing.assert_close(before.actor[1:],env.observe().actor[1:],rtol=0,atol=0)
        torch.testing.assert_close(roots[1:],s._robot.data.root_link_state_w[1:],rtol=0,atol=0)
        checks.update(observe_pure=True,partial_reset=True)
        refresh_timing={}
        if args.refresh_timing_repeats:
            if not 1<=args.refresh_timing_repeats<=100: raise ValueError('Timing repeats must be in [1,100]')
            ids=torch.arange(max(1,args.num_envs//64),device=args.gpu)
            cache=env.actor_observation_cache
            saved=(env.observe(),cache.values.clone(),cache.noise.clone(),cache.generator.get_state())
            min_envs=env.compact_reset_min_envs; env.compact_reset_min_envs=1
            packets=[]
            for optimized in (False,True):
                env.collection_optimizations=optimized
                cache.generator.set_state(saved[3]); env._refresh(ids); packets.append(env.observe())
                for _ in range(3): env._refresh(ids)
                torch.cuda.synchronize(); start=time.perf_counter()
                for _ in range(args.refresh_timing_repeats): env._refresh(ids)
                torch.cuda.synchronize()
                refresh_timing['optimized_ms' if optimized else 'reference_ms']=(time.perf_counter()-start)*1000/args.refresh_timing_repeats
            for field in ('actor','critic','velocity_b','episode_id','supervision_valid'):
                torch.testing.assert_close(getattr(packets[0],field),getattr(packets[1],field))
            torch.testing.assert_close(packets[0].foot_force_estimate.force_b,packets[1].foot_force_estimate.force_b)
            assert torch.equal(packets[0].foot_force_estimate.valid,packets[1].foot_force_estimate.valid)
            env._packet=saved[0]; cache.values.copy_(saved[1]); cache.noise.copy_(saved[2]); cache.generator.set_state(saved[3])
            env.collection_optimizations=not args.reference_collection
            env.compact_reset_min_envs=min_envs
            refresh_timing.update(selected_rows=len(ids),total_rows=args.num_envs,repeats=args.refresh_timing_repeats)
        for k,ball in enumerate(s.balls):
            torch.testing.assert_close(ball.root_physx_view.get_inertias().to(args.gpu).reshape(-1,3,3),
                sphere_inertia(s.ball_mass[:,k],s.ball_radius[:,k]),rtol=1e-5,atol=1e-8)
        if s.balls and not args.curriculum_checks:
            positions=[b.data.root_state_w.clone() for b in s.balls]
            s.mass_elapsed.fill_(3.99); s.periodic_mass_update(.02)
            assert (s.mass_change_count==1).all() and (s.ball_mass<=2.).all()
            for k,ball in enumerate(s.balls):
                torch.testing.assert_close(ball.data.root_state_w,positions[k])
                torch.testing.assert_close(ball.root_physx_view.get_masses().to(args.gpu)[:,0],s.ball_mass[:,k])
                torch.testing.assert_close(ball.root_physx_view.get_inertias().to(args.gpu).reshape(-1,3,3),
                    sphere_inertia(s.ball_mass[:,k],s.ball_radius[:,k]),rtol=1e-5,atol=1e-8)
            checks['periodic_mass_inertia_pose_velocity']=True
        if args.physical_checks:
            from mule_payload_physical_checks import physics_checks
            checks.update(physics_checks(env))
        runner=MULERunner(env,resolved.training,args.gpu,console=False)
        torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
        logs=runner.learn(1); runner.save(out/'nominal.pt')
        if args.curriculum_checks:
            assert not s.payload_active.any() and s.payload_reaction_world.count_nonzero()==0
        if env.rewards is not None:
            assert runner.last_logged_metrics['Train/reward_sample_count']==args.steps*args.num_envs
        saved=deepcopy(runner.alg.model.state_dict())
        runner.load(out/'nominal.pt',resume_mode='fresh')
        for k,v in runner.alg.model.state_dict().items():
            if isinstance(v,torch.Tensor): torch.testing.assert_close(v,saved[k],rtol=0,atol=0)
            else: assert v==saved[k]
        assert runner.history.observations.count_nonzero()==0
        if args.curriculum_checks:
            assert runner.alg.model.phase=='nominal_only'
            logs+=runner.learn(2) # ramp then settling, both at the blend severity
            assert s.payload_progress==.2
            assert runner.alg.model.phase=='joint_adaptation'
            logs+=runner.learn(1) # first allowed completed-window advance
            assert s.payload_progress==.45
            env.episode_steps[0]=env.max_episode_length-1 # reset boundary within next rollout
        else: runner.transition_to_joint_adaptation()
        logs+=runner.learn(1); runner.save(out/'continuation'/'joint.pt')
        if args.curriculum_checks:
            assert s.payload_active[0] and (s.realized_severity[0]==.45)
            assert runner.alg.model.phase=='joint_adaptation'
            checks['shared_gate_reset_activation_boundary_phase']=True
        if env.rewards is not None:
            assert 'tracking_lin_vel' not in env.rewards.last_weighted['adaptive']
            assert 'joint_power' not in env.rewards.last_weighted['adaptive']
            assert 'grf_tracking' not in env.rewards.last_weighted['nominal']
            checks['production_streams_and_zeros']=True
        sampling=s.sampling_state_dict(); progress=env.curriculum_state_dict()
        runner.load(out/'continuation'/'joint.pt',resume_mode='fresh')
        assert runner.alg.model.phase=='joint_adaptation' and runner.alg.iteration==len(logs)
        torch.testing.assert_close(s.ball_mass,sampling['tensors']['ball_mass'])
        torch.testing.assert_close(s.mass_elapsed,sampling['tensors']['mass_elapsed'])
        assert torch.equal(s.payload_rng.get_state(),sampling['rng'])
        assert env.command_streak==progress['command_streak']
        assert env.last_completed_iteration==progress['last_completed_iteration']
        assert env.domain_rand_curriculum.progress==progress['domain']['progress']
        assert env.domain_rand_curriculum.reward_ema==progress['domain']['reward_ema']
        torch.testing.assert_close(s.payload_active,sampling['tensors']['payload_active'])
        torch.testing.assert_close(s.realized_severity,sampling['tensors']['realized_severity'])
        if env.rewards is not None: assert env.rewards.age.count_nonzero()==0
        assert all(torch.isfinite(torch.tensor(v)) for log in logs for v in log.values())
        torch.cuda.synchronize(); elapsed=time.perf_counter()-started
        versions={}
        for name in ('isaaclab','isaacsim','torch','warp-lang'):
            try: versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: versions[name]='unavailable'
        import warp
        versions['warp_runtime']=warp.__version__
        report=dict(checks=checks,mode=args.mode,num_envs=args.num_envs,steps=args.steps,
            collection_optimizations=not args.reference_collection,
            partial_refresh_timing=refresh_timing,
            phases=['nominal_only','joint_adaptation'],logs=logs,elapsed_s=elapsed,
            interactions_per_s=len(logs)*args.steps*args.num_envs/elapsed,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            versions=versions,resume=runner.resume_report,reward=env.reward_contract)
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print('MULE_PAYLOAD_SMOKE_PASS',json.dumps(report),flush=True); status=0
    except Exception:
        traceback.print_exc(); print('MULE_PAYLOAD_SMOKE_FAIL',flush=True)
    finally:
        if env is not None:
            try: env.close()
            except SystemExit: pass
    return status


if __name__=='__main__': raise SystemExit(main())
