"""Standalone DACT/TCN Isaac Lab bridge smoke. No training entrypoints are used.

This bounded integration check does not yet certify tank inertia or SPH replay;
its output must not be included in the scientific evaluation dataset.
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
    a = p.parse_args()
    if not 0 < a.seconds <= 5:
        p.error('Smoke must be between zero and five seconds')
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
    import legged_gym.envs
    from legged_gym.scripts.play_pact_water import load_policy, parser
    from legged_gym.scripts.pact_liquid_checkpoint import set_joint_dynamics_midpoints
    from legged_gym.utils import task_registry
    from legged_gym.utils.math_utils import quat_rotate_inverse, quat_apply
    from liquid_tcn.inference import load_export
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='started', scope='bridge smoke only', fine_tuning_modified=False,
                  tcn_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                  command=shlex.join([sys.executable,*sys.argv]),
                  cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                  backend_commit=subprocess.check_output(['git','-C',str(a.backend_repo),
                      'rev-parse','HEAD'],text=True).strip())
    env = None
    started = time.perf_counter()
    try:
        entry = json.loads((root/'liquid_collection/example_manifest.json').read_text())['policies'][0]
        policy_path = (root/'liquid_collection'/entry['checkpoint']).resolve()
        config_path = (root/'liquid_collection'/entry['config']).resolve()
        args = parser().parse_args(['--robot','go2','--headless','--gpu','cuda:0',
            '--num_envs','1','--seed','2026120101','--checkpoint',str(policy_path),
            '--config',str(config_path)])
        args.task, args.debug = 'go2_pact', False
        cfg, train = task_registry.get_cfgs(args.task,args)
        cfg, train = deepcopy(cfg), deepcopy(train)
        model, _ = load_policy(cfg,train,args,'cuda:0')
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
        cache = load_export(a.model,1,'cuda:0')
        properties = torch.tensor(np.load(a.properties)['properties'][:1],device='cuda:0')
        cache.set_properties(properties)
        rows, counter = [], [0]
        anchor = sim._robot.data.root_link_vel_w.clone()
        held = torch.zeros_like(anchor)
        def capture_apply():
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
            sim.hard_pact_apply_base_wrench_world(world)
            rows.append(dict(time=counter[0]*.005,position=data.root_link_pos_w.clone(),
                quaternion_wxyz=data.root_link_quat_w.clone(),velocity_world=vel.clone(),
                motion=motion.clone(),prediction=out.clone(),applied_world=world.clone(),valid=valid.clone()))
            counter[0]+=1
        sim._hard_pact_pre_physics_substep = capture_apply
        failed = False
        with torch.no_grad():
            for control_index in range(round(a.seconds/cfg.control.dt)):
                obs,hist,_,_ = env.get_observations()
                result=env.step(model.act_inference(obs,hist))
                # Stop on first terminal; never splice reset motion into this trace.
                if result[5].any():
                    failed=True
                    break
                # Match collection's 20 ms causal acceleration update cadence.
                if (control_index+1) % round(.02/cfg.control.dt) == 0:
                    vel=sim._robot.data.root_link_vel_w
                    held.copy_((vel-anchor)/.02)
                    anchor.copy_(vel)
                assert torch.isfinite(obs).all()
        arrays={k:torch.stack([r[k] for r in rows]).cpu().numpy()
                for k in rows[0] if k!='time'}
        arrays['time']=np.array([r['time'] for r in rows])
        np.savez_compressed(a.output/'motion.npz',**arrays)
        report.update(status='passed' if arrays['valid'].any() else 'inconclusive_no_active_tcn',
            steps=len(rows),early_terminal=failed,
            active_samples=int(arrays['valid'].sum()), elapsed_seconds=time.perf_counter()-started,
            policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            limitations=['flat smoke only','dry tank inertia not yet integrated',
                         'SPH replay not yet validated','motion stored at pre-step application timestamp'])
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
            from omni.kit.app import get_app
            get_app().post_quit(1)


if __name__ == '__main__':
    main()
