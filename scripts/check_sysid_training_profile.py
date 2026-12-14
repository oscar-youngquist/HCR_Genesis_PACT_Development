"""Bounded native HardPACT adapter smoke; constructs NO policy or learner.

SIMULATOR=isaaclab python scripts/check_sysid_training_profile.py \
  --task go2_hard_pact_isaaclab --gpu cuda:0 --num_envs 4 --headless

This checks native tensors, partial resets, spring targets, observation assembly
and zero-width equivalence to the SysID writer. It does not establish ground
or hardware validation. Temporary test overrides never change task defaults.
"""
import json
import os
import sys
os.environ.setdefault('SIMULATOR', 'isaaclab')
import torch
from legged_gym.envs import task_registry
from legged_gym.utils import get_args
from legged_gym.simulator.joint_dynamics_profile import PARAMETERS, bounds
from sysid.adapters.isaaclab import apply_parameters

args = get_args()
cfg, _ = task_registry.get_cfgs(args.task, args)
cfg.terrain.num_rows = cfg.terrain.num_cols = 2
cfg.terrain.max_init_terrain_level = 1
# Equal rigid-body properties for the final two-body passive-spring probe.
# These smoke-local overrides do not change any production defaults.
cfg.domain_rand.randomize_base_mass = False
cfg.domain_rand.randomize_com_displacement = False
profile = cfg.domain_rand.joint_dynamics_profile
assert profile is not None
# Start with the exact identified native model, without the additional spring.
profile['relative_width'] = 0.
cfg.domain_rand.randomize_joint_stiffness = False
env, _ = task_registry.make_env(args.task, args, env_cfg=cfg)
sim, robot = env.simulator, env.simulator._robot
ids = torch.arange(env.num_envs, device=env.device)
assert len(ids) >= 4
joint_ids = sim._dof_indices


def snapshot():
    view = robot.root_physx_view
    return dict(armature=view.get_dof_armatures().to(env.device).clone(),
                friction=view.get_dof_friction_properties().to(env.device).clone(),
                stiffness=view.get_dof_stiffnesses().to(env.device).clone(),
                drive_damping=view.get_dof_dampings().to(env.device).clone())


def check_native():
    x = snapshot()
    torch.testing.assert_close(x['armature'][:, joint_ids],
        sim._joint_armature[:, sim._joint_family_indices], rtol=1e-5, atol=0)
    for channel, name in enumerate(('friction', 'friction', 'damping')):
        torch.testing.assert_close(x['friction'][:, joint_ids, channel],
            getattr(sim, '_joint_' + name)[:, sim._joint_family_indices], rtol=1e-5, atol=0)
    assert torch.count_nonzero(x['drive_damping']) == 0
    for actuator in robot.actuators.values():
        assert torch.count_nonzero(actuator.stiffness) == 0
        assert torch.count_nonzero(actuator.damping) == 0
    return x


try:
    check_native()
    before = snapshot()
    # Apply the replay writer itself to the same articulation: all native
    # properties must remain exactly identical at zero width and no spring.
    p = {name: getattr(sim, '_joint_' + name)[:, sim._joint_family_indices] for name in PARAMETERS}
    apply_parameters(robot, joint_ids, p, sim._joint_profile_sim_major)
    for name, value in snapshot().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    profile['relative_width'] = .2
    cfg.domain_rand.use_joint_dynamics_curriculum = True
    from legged_gym.envs.go2.go2_hard_pact.domain_rand_curriculum import HardPACTDomainRandCurriculum
    env.domain_rand_curriculum = HardPACTDomainRandCurriculum(cfg)
    env.domain_rand_curriculum.progress['joint_dynamics'] = .5
    env._apply_domain_rand_curriculum_state()
    assert abs(sim._joint_profile_width - .1) < 1e-12
    sim._randomize_joint_damping(ids)
    normalized_damping = sim._joint_damping / sim._joint_damping.new_tensor(profile['nominal']['damping']) - 1
    assert normalized_damping.abs().max() <= .1 + 1e-7
    assert normalized_damping.abs().max() > 0
    check_native()
    env.domain_rand_curriculum.progress['joint_dynamics'] = 1.
    env._apply_domain_rand_curriculum_state()
    assert sim._joint_profile_width == .2
    selected = ids[1::2]
    untouched = ids[::2]
    before = snapshot()
    for name in PARAMETERS:
        getattr(sim, '_randomize_joint_' + name)(selected)
        value = getattr(sim, '_joint_' + name)[selected]
        limits = value.new_tensor(bounds(profile, name))
        assert ((value >= limits[:, 0]) & (value <= limits[:, 1])).all()
    after = check_native()
    for name in before:
        torch.testing.assert_close(after[name][untouched], before[name][untouched], rtol=0, atol=0)
    # Native elasticity is independent of motor commands and the shared writer.
    profile['stiffness_range'] = [.005, .005]
    sim._randomize_joint_stiffness(selected)
    spring = snapshot()['stiffness'].clone()
    torch.testing.assert_close(spring[selected][:, joint_ids],
                              torch.full((len(selected), len(joint_ids)), .005, device=env.device))
    sim._randomize_joint_damping(selected)
    torch.testing.assert_close(snapshot()['stiffness'], spring, rtol=0, atol=0)
    targets = robot.root_physx_view.get_dof_position_targets().to(env.device)
    assert torch.count_nonzero(targets[selected][:, joint_ids]) == 0
    # Three control intervals, zero action, existing explicit PD+FF/saturation.
    # No runner, optimizer, policy inference or QP is instantiated.
    env.reset()
    for _ in range(3):
        env.step(torch.zeros_like(env.actions))
    env._validate_hard_pact_observation_dimensions()
    assert env.privileged_obs_buf.shape[-1] == cfg.env.num_privileged_obs * cfg.env.num_priv_stack
    assert env.obs_buf.shape[-1] == cfg.env.num_observations
    check_native()
    assert torch.count_nonzero(robot.root_physx_view.get_dof_position_targets().to(env.device)[selected][:, joint_ids]) == 0
    assert abs(sim._sim.get_physics_dt() - .005) < 1e-12
    assert abs(sim._control_dt - .020) < 1e-12
    from pxr import PhysxSchema
    stage = sim._sim.stage
    scene_api = PhysxSchema.PhysxSceneAPI.Get(stage, sim._sim.cfg.physics_prim_path)
    scene_caps = [scene_api.GetMaxPositionIterationCountAttr().Get(),
                  scene_api.GetMaxVelocityIterationCountAttr().Get()]
    assert scene_caps == [4, 0]
    assert scene_api.GetSolverTypeAttr().Get() == 'TGS'
    roots = [PhysxSchema.PhysxArticulationAPI(prim) for prim in stage.Traverse()
             if prim.HasAPI(PhysxSchema.PhysxArticulationAPI)]
    assert len(roots) == env.num_envs
    assert all([api.GetSolverPositionIterationCountAttr().Get(),
                api.GetSolverVelocityIterationCountAttr().Get()] == [4, 0] for api in roots)
    # Isolate native elasticity from Coulomb sticking and explicit motor effort.
    # Identical bodies/initial states, airborne and zero effort, differ only by
    # k=0 versus k=.005 Nm/rad. The resulting velocity difference must be nonzero.
    zero = torch.zeros_like(robot.data.joint_pos[:, joint_ids])
    physical = {name: getattr(sim, '_joint_' + name)[:, sim._joint_family_indices] for name in PARAMETERS}
    physical['friction'] = physical['damping'] = zero
    apply_parameters(robot, joint_ids, physical, sim._joint_profile_sim_major)
    probe_ids = ids[1:2]
    robot.write_joint_stiffness_to_sim(.005, joint_ids=joint_ids, env_ids=probe_ids)
    q = robot.data.default_joint_pos[:1].repeat(env.num_envs, 1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    root = robot.data.default_root_state.clone()
    root[:, :3] = sim._env_origins + root.new_tensor([0., 0., 3.])
    root[:, 3:7] = root.new_tensor([1., 0., 0., 0.])
    root[:, 7:] = 0
    robot.write_root_state_to_sim(root)
    robot.reset()
    robot.set_joint_effort_target(torch.zeros_like(q))
    robot.write_data_to_sim()
    sim._sim.step(render=False)
    robot.update(.005)
    spring_velocity_delta = (robot.data.joint_vel[1] - robot.data.joint_vel[0]).abs().max().item()
    assert spring_velocity_delta > 1e-6, spring_velocity_delta
    print('SYSID_TRAINING_SMOKE ' + json.dumps(dict(
        status='passed', spring_velocity_delta_rad_s=spring_velocity_delta, num_envs=env.num_envs, physics_dt=sim._sim.get_physics_dt(),
        control_dt=sim._control_dt, solver_iterations=scene_caps, actor_width=env.obs_buf.shape[-1], critic_frame_width=cfg.env.num_privileged_obs,
        critic_stack_width=env.privileged_obs_buf.shape[-1],
        joint_names=[robot.joint_names[i] for i in joint_ids],
        family_indices=sim._joint_family_indices.tolist(),
        checks=['curriculum width midpoint and final native sampling', 'native SI readback', 'zero-width replay equivalence', 'partial resets',
                'sampling bounds', 'equal static/dynamic Coulomb', 'zero drive/internal damping',
                'separate passive stiffness and zero target', 'critic/actor assembly'])), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
# Avoid the interactive STOP subscription and native extension teardown races.
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
