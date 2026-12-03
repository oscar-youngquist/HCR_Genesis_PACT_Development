"""Standalone DACT/TCN trajectory capture; --campaign requires a pinned scenario.

No training entrypoints are used. Smoke data remains separate from campaign data.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import shlex
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend-repo', type=Path, required=True)
    p.add_argument('--tcn-source', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--properties', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=2.)
    p.add_argument('--scenario',type=Path,help='Verified Experiment-1 attempt with terrain/liquid metadata')
    p.add_argument('--campaign',action='store_true')
    p.add_argument('--seed',type=int,default=2026120101)
    a = p.parse_args()
    if not 0 < a.seconds <= (20 if a.campaign else 5):
        p.error('Invalid episode duration')
    if a.campaign and not a.scenario: p.error('Campaign requires a verified scenario')
    root = Path(__file__).resolve().parents[2]
    os.environ['SIMULATOR'] = 'isaaclab'
    sys.path.insert(0, str(a.backend_repo.resolve()))
    sys.path.insert(0, str(a.tcn_source.resolve()))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    import legged_gym.scripts
    # Read-only reuse of legacy policy restoration from the collection checkout.
    legged_gym.scripts.__path__.append(str(root/'legged_gym/scripts'))
    import liquid_collection
    liquid_collection.__path__.insert(0,str(root/'liquid_collection'))
    import legged_gym.envs
    from legged_gym.scripts.play_pact_water import load_policy, parser
    from legged_gym.scripts.pact_liquid_checkpoint import set_joint_dynamics_midpoints
    from legged_gym.utils import task_registry
    from legged_gym.utils.math_utils import quat_rotate_inverse, quat_apply
    from liquid_tcn.inference import load_export
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='started', scope='closed-loop capture' if a.campaign else 'bridge smoke only', fine_tuning_modified=False,
                  tcn_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                  command=shlex.join([sys.executable,*sys.argv]),
                  cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                  backend_commit=subprocess.check_output(['git','-C',str(a.backend_repo),
                      'rev-parse','HEAD'],text=True).strip())
    import importlib.metadata
    report['versions']={k:importlib.metadata.version(k) for k in ('torch','numpy','isaaclab','isaacsim')}
    env = None
    started = time.perf_counter()
    try:
        entry = json.loads((root/'liquid_collection/example_manifest.json').read_text())['policies'][0]
        policy_path = (root/'liquid_collection'/entry['checkpoint']).resolve()
        config_path = (root/'liquid_collection'/entry['config']).resolve()
        args = parser().parse_args(['--robot','go2','--headless','--gpu','cuda:0',
            '--num_envs','1','--seed',str(a.seed),'--checkpoint',str(policy_path),
            '--config',str(config_path)])
        args.task, args.debug = 'go2_pact', False
        cfg, train = task_registry.get_cfgs(args.task,args)
        cfg, train = deepcopy(cfg), deepcopy(train)
        model, _ = load_policy(cfg,train,args,'cuda:0')
        model.requires_grad_(False).eval()
        def model_digest(module):
            h=hashlib.sha256()
            for key,value in module.state_dict().items():
                h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        policy_before=model_digest(model)
        cfg.env.num_envs = 1
        cfg.env.episode_length_s = 20.
        cfg.sim.use_pact_adapter = True
        from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
        cfg.sim.physx = deepcopy(LeggedRobotCfg().sim.physx)
        cfg.asset.base_link_name = 'base'
        cfg.sim.dt = .005
        cfg.control.decimation = round(cfg.control.dt/.005)
        assert abs(cfg.control.decimation*.005-cfg.control.dt)<1e-10
        cfg.terrain.mesh_type = 'trimesh'
        cfg.terrain.num_rows = cfg.terrain.num_cols = 2
        cfg.terrain.max_init_terrain_level = 0
        cfg.terrain.selected = True
        cfg.terrain.terrain_kwargs = dict(type='terrain_utils.pyramid_sloped_terrain',
                                         slope=0.,platform_size=3.)
        cfg.terrain.curriculum = cfg.commands.curriculum = False
        if a.scenario:
            from scripts.liquid_tcn_experiments.isaac_support import configure_campaign
            job,scenario=configure_campaign(cfg,a.scenario)
            report['scenario']=str(a.scenario.resolve())
            report['scenario_terrain_sha256']=hashlib.sha256((a.scenario/'terrain.npz').read_bytes()).hexdigest()
            report['scenario_seed']=a.seed
        cfg.viewer.add_camera = cfg.sensor.add_depth = False
        cfg.viewer.rendered_envs_idx = []
        cfg.env.debug = cfg.env.debug_viz = False
        joint_flags = {f'randomize_joint_{x}' for x in ('armature','friction','stiffness','damping')}
        for name in dir(cfg.domain_rand):
            if (name.startswith('randomize_') and name not in joint_flags) or name in ('push_robots','persistent_wrench_enabled'):
                setattr(cfg.domain_rand,name,False)
        cfg.domain_rand.persistent_wrench_at_com = False
        cfg.domain_rand.use_domainrand_curriculum = False
        report['joint_dynamics'] = set_joint_dynamics_midpoints(cfg)
        cfg.noise.add_noise = False  # Explicit smoke simplification, not campaign protocol.
        env,_ = task_registry.make_env(args.task,args,env_cfg=cfg)
        env.reset()
        sim = env.simulator
        if a.scenario:
            # Start at the same archived central tile for all models in this
            # scenario. No terrain-boundary reset or teleport in this process.
            def no_teleport():
                return  # Base backend teleports directly; no boundary buffer.
            sim._check_base_pos_out_of_bound=no_teleport
            sim._env_origins.copy_(torch.tensor(scenario['environment_origins_W'],device=env.device))
            if hasattr(env,'env_origins'): env.env_origins.copy_(sim._env_origins)
            env.reset()
            liquid=json.loads((a.scenario/'liquid.json').read_text())
            from scripts.liquid_tcn_experiments.isaac_support import add_dry_tank
            report['dry_container']=add_dry_tank(sim,liquid['payload'],liquid['geometry']['mount_translation_B'][2])
            expected=sum(scenario['dry_container_mass_kg'])
            np.testing.assert_allclose(report['dry_container']['dry_tank_mass_kg'],expected,rtol=2e-5)
        env.episode_length_buf.zero_()
        cache = load_export(a.model,1,'cuda:0')
        cache.model.requires_grad_(False).eval()
        tcn_before=model_digest(cache.model)
        properties = torch.tensor(np.load(a.properties)['properties'][:1],device='cuda:0')
        cache.set_properties(properties)
        rows, counter = [], [0]
        anchor = sim._robot.data.root_link_vel_w.clone()
        held = torch.zeros_like(anchor)
        # Exogenous commands have a separate scenario RNG and absolute clock.
        # Heading-derived yaw remains state-dependent; record actual commands.
        rng=np.random.default_rng(a.seed)
        ranges=cfg.commands.ranges
        tape=np.column_stack([rng.uniform(*getattr(ranges,k),size=32) for k in
                              ('lin_vel_x','lin_vel_y','ang_vel_yaw','heading')])
        def command_update(ids):
            if not len(ids): return
            index=min(int(counter[0]*.005/max(float(cfg.commands.resampling_time),.01)),31)
            values=torch.tensor(tape[index],device=env.device,dtype=env.commands.dtype)
            env.commands[ids]=values
            env.commands[ids,:3]*=(torch.norm(env.commands[ids,:3],dim=-1)>.2)[:,None]
        env._resample_commands=command_update
        command_update(torch.tensor([0],device=env.device))
        env.compute_observations()
        terminal=[]
        def terminal_snapshot(ids):
            if len(ids):
                terminal.append(dict(time=counter[0]*.005,physical=bool((env.fail_buf[ids]>0).any()),
                                     timeout=bool(env.time_out_buf[ids].any())))
                # End this single episode without generating a reset-crossing
                # derivative. No subsequent control step is collected.
        env.reset_idx=terminal_snapshot
        def capture(apply=True):
            data = sim._robot.data
            q = data.root_link_quat_w[:,[1,2,3,0]]
            vel = data.root_link_vel_w
            gravity = torch.tensor([[0.,0.,-9.81]],device='cuda:0')
            motion = torch.cat([quat_rotate_inverse(q,v) for v in
                (gravity,vel[:,:3],vel[:,3:],held[:,:3],held[:,3:])],-1)
            out, valid = cache.step(motion,return_all=True)
            # Real history only. No payload force before a complete context.
            body = torch.where(valid[:,None],out[:,:2].flatten(1),0.)
            world = torch.cat([quat_apply(q,body[:,:3]),quat_apply(q,body[:,3:])],-1)
            if apply: sim.hard_pact_apply_base_wrench_world(world)
            rows.append(dict(time=counter[0]*.005,position=data.root_link_pos_w.clone(),
                quaternion_wxyz=data.root_link_quat_w.clone(),velocity_world=vel.clone(),
                motion=motion.clone(),prediction=out.clone(),applied_world=world.clone(),valid=valid.clone(),
                commands=env.commands.clone(),joint_position=sim.dof_pos.clone()))
            if apply: counter[0]+=1
        sim._hard_pact_pre_physics_substep = capture
        failed = False
        torch.cuda.synchronize();rollout_started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for control_index in range(round(a.seconds/cfg.control.dt)):
                obs,hist,_,_ = env.get_observations()
                result=env.step(model.act_inference(obs,hist))
                # Stop on first terminal; never splice reset motion into this trace.
                # Match collection's 20 ms causal acceleration update cadence.
                if (control_index+1) % round(.02/cfg.control.dt) == 0:
                    vel=sim._robot.data.root_link_vel_w
                    held.copy_((vel-anchor)/.02)
                    anchor.copy_(vel)
                if result[5].any() or terminal:
                    failed=True
                    break
                assert torch.isfinite(obs).all()
        capture(apply=False)  # Final physical endpoint; no future simulator step.
        torch.cuda.synchronize()
        report['collection_wall_seconds']=time.perf_counter()-rollout_started
        report['torch_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        report['memory_scope']='PyTorch allocator only; excludes PhysX, renderer and other processes'
        assert policy_before==model_digest(model) and tcn_before==model_digest(cache.model)
        arrays={k:torch.stack([r[k] for r in rows]).cpu().numpy()
                for k in rows[0] if k!='time'}
        arrays['time']=np.array([r['time'] for r in rows])
        arrays['target_std']=np.asarray(cache.norm.stats['targets']['std'])
        arrays['target_mean']=np.asarray(cache.norm.stats['targets']['mean'])
        np.savez_compressed(a.output/'motion.npz',**arrays)
        np.savez_compressed(a.output/'command_tape.npz',commands=tape)
        report.update(status='passed' if arrays['valid'].any() else 'inconclusive_no_active_tcn',
            steps=len(rows),early_terminal=failed,
            active_samples=int(arrays['valid'].sum()), elapsed_seconds=time.perf_counter()-started,
            policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            networks_unchanged=True,policy_state_sha256=policy_before,tcn_state_sha256=tcn_before,
            terminal=terminal, simulated_seconds=float(arrays['time'][-1]),
            command_tape_sha256=hashlib.sha256(tape.tobytes()).hexdigest(),
            initial_state_sha256=hashlib.sha256(b''.join(arrays[k][0].tobytes() for k in
                ('position','quaternion_wxyz','velocity_world','joint_position'))).hexdigest(),
            limitations=['observation noise disabled for all experiment-2 models',
                'dry tank rigid inertia matched; additional tank-ground collision geometry omitted',
                'real-history startup: no load until receptive field is full; no application fade or clipping',
                'prediction at t is retrospective for (t-5ms,t], applied causally over [t,t+5ms)',
                'trajectory/heading yaw diverges between models; no claim of matched states after feedback',
                'Isaac Lab 5ms rigid steps versus Genesis 2ms rigid steps with native SPH subdivisions'])
    except Exception as exc:
        import traceback
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter()-started)
        raise
    finally:
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:
            env.simulator._app_launcher.app.close()
        else:
            # A partially constructed simulator also needs explicit shutdown.
            try:
                from omni.kit.app import get_app
                get_app().post_quit(1)
            except RuntimeError:
                pass  # Configuration failure before AppLauncher creation.


if __name__ == '__main__':
    main()
