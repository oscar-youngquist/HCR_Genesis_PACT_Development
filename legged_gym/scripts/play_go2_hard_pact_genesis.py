"""Bounded frozen HardPACT Genesis evaluation, without a liquid payload.

Run as a file, not a module: --hardpact-root explicitly selects the shared
HardPACT implementation before importing legged_gym. No training runner exists
in this process. configure/load_policy/run are kept separate for future SPH work.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from dataclasses import asdict, replace


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardpact-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--checkpoint', type=Path, help='Defaults to Nov26 model_16000.pt; never auto-selects a newer model')
    p.add_argument('--config', type=Path, help='Defaults to hard_pact_resolved_config.json beside checkpoint')
    p.add_argument('--gpu', default='cuda:1', help='Physical GPU when CUDA_VISIBLE_DEVICES is unset; otherwise visible-device index')
    p.add_argument('--num_envs', type=int, default=2)
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--video', action='store_true', help='Stream env-0 follow-camera video to rollout.mp4 (real-time playback)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--qp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--noise', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--terrain', choices=('flat','rough','saved'), default='flat',
        help='Plane, small deterministic-seeded rough heightfield, or saved training terrain geometry')
    p.add_argument('--fixed_cmd', type=float, nargs=3, default=[0.5, 0., 0.])
    p.add_argument('--output', type=Path, default=Path('diagnostics/genesis_nov26_smoke'))
    return p


def configure(cfg, args):
    """Evaluation overrides only; final saved passive ranges define midpoints."""
    dr = cfg.domain_rand
    midpoint = {}
    for name in ('armature', 'friction', 'stiffness', 'damping'):
        key = 'joint_'+name+'_range'
        bounds = list(getattr(dr, key+'_end', getattr(dr, key, None)))
        if len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]:
            raise ValueError(f'Invalid {key}: {bounds}')
        value = sum(bounds)/2
        midpoint[name] = dict(saved_range=bounds, value=value)
        for suffix in ('', '_start', '_end'):
            setattr(dr, key+suffix, [value, value])
    for key in dir(dr):
        if key.startswith(('randomize_', 'use_')) and isinstance(getattr(dr, key), bool):
            setattr(dr, key, False)
    for name in midpoint:
        setattr(dr, 'randomize_joint_'+name, True)  # degenerate bounds, not stochastic
    dr.push_robots = dr.persistent_disturbance = dr.disturbance_sequence_enabled = False
    dr.kp_range = dr.kd_range = dr.motor_strength_range = [1., 1.]
    dr.ctrl_delay_step_range = [0, 0]
    cfg.task_backend = 'genesis'
    cfg.env.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.noise.add_noise = args.noise
    cfg.commands.curriculum = cfg.commands.heading_command = False
    cfg.commands.resampling_time = 1e9
    for key, value in zip(('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw'), args.fixed_cmd):
        setattr(cfg.commands.ranges, key, [value, value])
    if args.terrain == 'flat':
        cfg.terrain.mesh_type = 'plane'
        cfg.terrain.curriculum = False
    elif args.terrain == 'rough':
        cfg.terrain.mesh_type = 'heightfield'
        cfg.terrain.curriculum = False
        cfg.terrain.selected = True
        cfg.terrain.num_rows = cfg.terrain.num_cols = 2
        cfg.terrain.terrain_length = cfg.terrain.terrain_width = 4.
        cfg.terrain.border_size = 1.
        cfg.terrain.horizontal_scale = .1
        cfg.terrain.max_init_terrain_level = 0
        cfg.terrain.terrain_kwargs = dict(type='terrain_utils.random_uniform_terrain',
            min_height=-.03,max_height=.03,step=.005,downsampled_scale=.2)
    # Saved terrain curriculum flag also selects the GENERATOR. Keep it during
    # scene construction; the evaluation subclass disables promotions instead.
    cfg.control.randomize_pact_weights = False
    cfg.control.use_tradeoff_curriculum = False
    cfg.rewards.use_reward_curriculum = False
    cfg.viewer.rendered_envs_idx = list(range(args.num_envs))
    cfg.viewer.add_camera = args.video
    return midpoint


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_policy(env, training, checkpoint):
    from scripts.eval_hard_pact_frozen import build_actor
    return build_actor(env, training, checkpoint)


def run(args):
    if args.num_envs < 1 or args.steps < 1 or not all(map(math.isfinite, args.fixed_cmd)):
        raise ValueError('Positive environment/step counts and finite commands required')
    root = args.hardpact_root.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation: {args.output}')
    args.checkpoint = (args.checkpoint or root/'logs/hardpact_iclr/go2_hard_pact_rss_full/Nov26_11-50-42_hard_pact_rss_full_isaaclab/model_16000.pt').resolve()
    args.config = (args.config or args.checkpoint.parent/'hard_pact_resolved_config.json').resolve()
    checkpoint_hash, config_hash = sha(args.checkpoint), sha(args.config)
    saved = json.loads(args.config.read_text())
    # Resolve physical visibility before importing torch/Genesis/Warp.
    index = int(args.gpu.removeprefix('cuda:'))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    selected = visible.split(',')[index] if visible is not None else str(index)
    os.environ['CUDA_VISIBLE_DEVICES'] = selected
    os.environ['SIMULATOR'] = 'genesis_pact'
    if args.video and args.headless:
        os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    sys.path.insert(0, str(root))
    os.chdir(root)  # existing URDF/mesh resolution convention
    from legged_gym.scripts.train_hard_pact import prepare_solver_runtime
    prepare_solver_runtime(['--qp_solver', 'cupiqp'])
    import torch
    import genesis as gs
    from legged_gym.utils.helpers import class_to_dict, set_seed
    from legged_gym.utils import task_registry
    import legged_gym.envs
    from scripts.eval_hard_pact_frozen import apply_config
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
    from legged_gym.dynamics import create_go2_dynamics
    from rsl_rl.algorithms.hard_pact_qp import HardPACTQPConfig, HardPACTDifferentiableQP

    class EvaluationEnv(Go2HardPACT):
        def _update_terrain_curriculum(self, ids):
            pass

        # Legacy task resets are intrinsically random, even with DR disabled.
        # Scope deterministic resets to this evaluation subclass only.
        def _reset_dofs(self, ids):
            s = self.simulator
            q = s.default_dof_pos.expand(len(ids), -1).clone()
            s.reset_dofs(ids, q, torch.zeros_like(q))

        def _reset_root_states(self, ids):
            s = self.simulator
            pos = s.base_init_pos.reshape(1, 3).repeat(len(ids), 1)+s.env_origins[ids]
            quat = s.base_init_quat.reshape(1, 4).repeat(len(ids), 1)
            zero = torch.zeros_like(pos)
            s.reset_root_states(ids, pos, quat, zero, zero)

    cfg = copy.deepcopy(task_registry.env_cfgs['go2_hard_pact_rss_full_isaaclab'])
    apply_config(cfg, saved['environment']['resolved'])
    midpoints = configure(cfg, args)
    training = saved['training']['resolved']
    args.output.mkdir(parents=True)
    report = dict(status='initializing', checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_hash,
        saved_config=str(args.config), config_sha256=config_hash,
        # A live worktree bind may not contain its external .git directory.
        hardpact_root=str(root), code_commit=(os.environ['TRAINING_GIT_SHA'] if 'TRAINING_GIT_SHA' in os.environ
            else subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()),
        code_dirty=(os.environ['TRAINING_GIT_STATUS'] if 'TRAINING_GIT_STATUS' in os.environ
            else subprocess.check_output(['git','status','--porcelain'], text=True)),
        script_sha256=sha(__file__), physical_gpu=selected, args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        joint_dynamics=midpoints, resolved_environment=class_to_dict(cfg),
        scope='Genesis, no payload/disturbances; deterministic resets; saved observation noise; inference only')
    def write_report():
        (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    write_report()
    set_seed(args.seed)
    gs.init(backend=gs.gpu, seed=args.seed, logging_level='warning')
    video_writer = None
    try:
        from unittest.mock import patch
        from legged_gym.simulator.genesis_simulator_pact import GenesisSimulator_PACT
        def setup_camera(sim):
            sim._floating_camera = sim._scene.add_camera(res=(960,720),
                pos=(2.,-2.,1.5),lookat=(0.,0.,.3),fov=45,GUI=False)
        with patch.object(GenesisSimulator_PACT, '_setup_camera', setup_camera):
            env = EvaluationEnv(cfg, class_to_dict(cfg.sim), 'cuda:0', args.headless)
        # Genesis legacy post_physics_step still consumes this CPU diagnostic
        # pool; keep it bounded rather than spawning 98% of the host's cores.
        from legged_gym.dynamics.parallel_pino_workers import PinocchioAsync
        s = env.simulator
        # Legacy substring lookup sorts by simulator order, not requested order.
        # Exact names preserve the trained FR/FL/RR/RL observation/QP contract.
        link_names = [link.name for link in s._robot.links]
        s._feet_indices = [link_names.index(name) for name in s._feet_names]
        s.pino_feet_indices = [link_names.index(name) for name in s.pino_foot_names]
        report['foot_order'] = dict(names=list(s._feet_names), indices=s._feet_indices)
        # The legacy foot-neighborhood sensor assumes a sampled height map
        # even for a plane. Constant zero samples describe this plane exactly.
        if cfg.terrain.mesh_type == 'plane' and s._height_samples is None:
            s._height_samples = torch.zeros(3,3,device=env.device)
            s._edge_mask = torch.zeros(3,3,device=env.device,dtype=torch.bool)
        s.async_pino_manager = PinocchioAsync(s.pino_model, env.num_envs,
            s.pino_foot_names, list(range(6))+list(s.pino_2_model_joint_act_map),
            s._wb_dim, (12,1), min(2,env.num_envs), s.pino_base_idx)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        actor = load_policy(env, training, checkpoint)
        initial_weights = {key:value.detach().clone() for key,value in actor.state_dict().items()}
        s = env.simulator
        if args.qp:
            qc = replace(HardPACTQPConfig.from_dict(training['algorithm']['hard_pact_qp']),
                enabled=True, qp_update_mode='every_substep', warmup_iterations=0,
                correction_ramp_enabled=False, objective_curriculum_enabled=False,
                torso_stability_curriculum_enabled=False,
                height_target=cfg.rewards.base_height_target,
                height_velocity_obs_scale=cfg.normalization.obs_scales.lin_vel)
            def joint_limits(value, width):
                # Genesis broadcasts limits over environments; QP uses one
                # canonical hardware-limit vector (not randomized properties).
                rows = value.reshape(-1, 12, width)
                torch.testing.assert_close(rows, rows[:1].expand_as(rows))
                return rows[0].reshape(12, width)
            position = joint_limits(s.dof_pos_limits_hard, 2)
            qp = HardPACTDifferentiableQP(qc, joint_limits(s.torque_limits,1).flatten(),
                position[:,0], position[:,1], joint_limits(s.dof_vel_limits,1).flatten())
            dynamics = create_go2_dynamics('bard', str(root/training['algorithm'].get('bard_urdf_path','resources/robots/go2/urdf/go2.urdf')),
                device=env.device, batch_capacity=args.num_envs, default_joint_position=s.default_dof_pos.reshape(-1,12)[0])
            env.configure_hard_pact_substep_qp(actor, dynamics, qp)
            env._cache_qp_replay_mechanics = False
            env._qp_execution_alpha = 1.
            env.set_hard_pact_qp_enabled(True)
            report['effective_qp'] = asdict(qc)
        errors, resets, counts = [], 0, []
        timeouts, video_frames = 0, 0
        if args.video:
            import cv2
            video_writer = cv2.VideoWriter(str(args.output/'rollout.mp4'),
                cv2.VideoWriter_fourcc(*'mp4v'),1/(2*env.dt),(960,720))
            if not video_writer.isOpened():
                raise RuntimeError('Could not open MP4 writer')
        # no_grad (not inference_mode): Genesis uses TorchScript camera transforms.
        with torch.no_grad(), (args.output/'steps.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['step','env','vx','vy','yaw_rate','done','reward'])
            env.reset()
            for name, spec in midpoints.items():
                value = getattr(s, '_joint_'+name)
                torch.testing.assert_close(value, torch.full_like(value,spec['value']),rtol=0,atol=1e-6)
                getter = 'get_dofs_'+('frictionloss' if name=='friction' else name)
                physical = getattr(s._robot,getter)(s._dof_indices)
                torch.testing.assert_close(physical,torch.full_like(physical,spec['value']),rtol=0,atol=1e-6)
            report['realized_joint_dynamics'] = {name:getattr(s,'_joint_'+name).cpu().tolist() for name in midpoints}
            torch.cuda.synchronize()
            started = time.perf_counter()
            for step in range(args.steps):
                obs, history, _, _ = env.get_observations()
                action = actor.act_inference(obs, history)
                result = env.step(action)
                dones = result[5].bool().flatten()
                velocity = torch.cat((s.base_lin_vel[:,:2],s.base_ang_vel[:,2:3]),-1)
                for value in (action,result[0],result[4],s.hard_pact_executed_torque()):
                    if not torch.isfinite(value).all():
                        raise RuntimeError('Nonfinite evaluation state/action/torque/reward')
                errors.append((velocity[~dones]-velocity.new_tensor(args.fixed_cmd)).square())
                resets += int(dones.sum())
                timeout = result[6].get('time_outs', torch.zeros_like(dones)).bool().flatten()
                timeouts += int((timeout & dones).sum())
                if video_writer is not None and step%2 == 0:
                    import numpy as np
                    position = s.base_pos[0].detach().cpu().numpy()
                    s._floating_camera.set_pose(pos=position+np.array([1.7,-2.,1.1]),
                        lookat=position+np.array([.3,0.,-.05]))
                    rgb, *_ = s._floating_camera.render()
                    frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                    label = f'{args.checkpoint.stem} | t={(step+1)*env.dt:.2f}s | QP={args.qp} | 1x playback'
                    cv2.putText(frame,label,(20,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                    cv2.putText(frame,f'env0 reset={bool(dones[0])} | total resets={resets}',
                        (20,58),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                    video_writer.write(frame)
                    video_frames += 1
                if args.qp:
                    count = result[6]['hard_pact_qp_interval']['interval_qp_solve_count'].flatten()[~dones]
                    if not (count == cfg.control.decimation).all():
                        raise RuntimeError('Not every physics substep executed a QP solve')
                    counts.extend(count.cpu().tolist())
                rows = torch.cat((velocity,dones[:,None],result[4].reshape(-1,1)),-1).cpu().tolist()
                writer.writerows([step,i,*row] for i,row in enumerate(rows))
                if (step+1)%50 == 0:
                    stream.flush()
                    print(f'PROGRESS {step+1}/{args.steps} resets={resets}',flush=True)
            torch.cuda.synchronize()
            valid_errors = torch.cat(errors)
            report.update(status='passed',control_steps=args.steps,dt=env.dt,resets=resets,
                timeouts=timeouts,non_timeout_resets=resets-timeouts,
                video_frames=video_frames,video_fps=1/(2*env.dt) if args.video else None,
                tracking_samples=len(valid_errors),
                tracking_rmse=valid_errors.mean(0).sqrt().tolist() if len(valid_errors) else None,
                runtime_seconds=time.perf_counter()-started,
                solves_per_nonreset_interval=sorted(set(counts)),
                note='Tracking excludes reset rows. CSV logging/finite checks synchronize; timing is smoke throughput, not solver latency.')
            for key,value in actor.state_dict().items():
                torch.testing.assert_close(value, initial_weights[key], rtol=0, atol=0)
            report['weights_unchanged'] = True
        print('GENESIS_HARDPACT_SMOKE '+json.dumps({k:report[k] for k in ('status','resets','tracking_rmse','runtime_seconds')}),flush=True)
    except BaseException:
        import traceback
        report.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        if video_writer is not None:
            video_writer.release()
        write_report()
        if 'env' in locals() and hasattr(env.simulator, 'async_pino_manager'):
            env.simulator._shutdown_asynic_pino_workers()
        gs.destroy()


if __name__ == '__main__':
    run(parser().parse_args())
