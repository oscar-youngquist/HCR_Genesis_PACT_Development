"""No learning or simulator execution: physical profile contract regressions."""
import copy
import os
from types import SimpleNamespace

os.environ.setdefault('SIMULATOR', 'isaaclab')
import pytest
import torch
from legged_gym.envs import task_registry  # Initialize the repository task registry before simulator imports.
from legged_gym.simulator.joint_dynamics_profile import (
    PARAMETERS, bounds, family_indices, normalized, sample, validate_profile,
)
from legged_gym.envs.go2.go2_hard_pact.sysid_profile import GO2_SYSID_PROFILE
from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs
from legged_gym.envs.go2.go2_hard_pact.domain_rand_curriculum import HardPACTDomainRandCurriculum
from legged_gym.simulator.isaaclab_simulator_pact import IsaacLabSimulator_PACT
from legged_gym.simulator.reset_randomization_cadence import ResetRandomizationCadence
from sysid.adapters.isaaclab import apply_parameters


@pytest.mark.parametrize('parameter', PARAMETERS)
def test_bounds_independence_and_zero_width(parameter):
    p = copy.deepcopy(GO2_SYSID_PROFILE)
    torch.manual_seed(17)
    x = sample(p, parameter, 4096, 'cpu')
    limits = torch.tensor(bounds(p, parameter))
    assert ((x >= limits[:, 0]) & (x <= limits[:, 1])).all()
    # Independent families, not a shared multiplier across an environment.
    z = normalized(x, p, parameter)
    assert (torch.corrcoef(z.T) - torch.eye(3)).abs().max() < .05
    assert not torch.equal(z[:, 0], z[:, 1])
    p['relative_width'] = 0
    zero = sample(p, parameter, 2, 'cpu')
    torch.testing.assert_close(zero, torch.tensor(p['nominal'][parameter]).repeat(2, 1), rtol=0, atol=0)
    assert torch.count_nonzero(normalized(zero, p, parameter)) == 0


def test_joint_permutation_and_non_quadruped_config():
    names = ['RR_calf_joint', 'FL_hip_joint', 'FR_thigh_joint', 'RL_hip_joint']
    assert family_indices(GO2_SYSID_PROFILE, names) == [2, 0, 1, 0]
    p = copy.deepcopy(GO2_SYSID_PROFILE)
    p['families'] = ['a', 'b']
    p['joint_patterns'] = {'a': 'elbow|wrist', 'b': 'shoulder'}
    p['nominal'] = {k: [1., 2.] for k in PARAMETERS}
    assert family_indices(p, ['wrist', 'shoulder', 'elbow']) == [0, 1, 0]
    with pytest.raises(ValueError, match='exactly one'):
        family_indices(p, ['unexpected'])
    p['relative_width'] = float('nan')
    with pytest.raises(ValueError): validate_profile(p)


class Robot:
    """Indexed recording spy: verifies arguments, not a substitute for PhysX."""
    def __init__(self): self.calls = []
    def write_joint_armature_to_sim(self, value, **kw): self.calls.append(('armature', value, kw))
    def write_joint_stiffness_to_sim(self, value, **kw): self.calls.append(('stiffness', value, kw))
    def write_joint_damping_to_sim(self, value, **kw): self.calls.append(('drive_damping', value, kw))
    def write_joint_friction_coefficient_to_sim(self, value, **kw): self.calls.append(('friction', value, kw))
    def write_joint_viscous_friction_coefficient_to_sim(self, *a, **kw): pass
    def write_joint_dynamic_friction_coefficient_to_sim(self, *a, **kw): pass


def simulator():
    sim = IsaacLabSimulator_PACT.__new__(IsaacLabSimulator_PACT)
    sim._joint_profile = copy.deepcopy(GO2_SYSID_PROFILE)
    sim._joint_profile_sim_major = 5
    sim._device = 'cpu'
    sim._num_envs = 4
    sim._dof_indices = [2, 0, 3, 1]
    sim._joint_family_indices = torch.tensor([1, 0, 2, 0])
    sim._robot = Robot()
    for parameter in PARAMETERS:
        setattr(sim, '_joint_' + parameter,
                torch.tensor(sim._joint_profile['nominal'][parameter]).repeat(4, 1))
    return sim


def test_partial_reset_writer_preserves_stiffness_and_other_parameters():
    sim = simulator()
    old = {k: getattr(sim, '_joint_' + k).clone() for k in PARAMETERS}
    ids = torch.tensor([1, 3])
    sim._randomize_joint_damping(ids)
    assert not any(name == 'stiffness' for name, _, _ in sim._robot.calls)
    for name, value, kw in sim._robot.calls:
        assert torch.equal(kw['env_ids'], ids)
        assert kw['joint_ids'] == sim._dof_indices
        if name == 'drive_damping': assert value == 0.
        if name == 'friction':
            torch.testing.assert_close(value, kw['joint_dynamic_friction_coeff'])
            torch.testing.assert_close(kw['joint_viscous_friction_coeff'], sim._joint_damping[ids][:, sim._joint_family_indices])
    for parameter in PARAMETERS:
        torch.testing.assert_close(getattr(sim, '_joint_' + parameter)[[0, 2]], old[parameter][[0, 2]])
        if parameter != 'damping': torch.testing.assert_close(getattr(sim, '_joint_' + parameter), old[parameter])
    assert torch.cat(sim.joint_dynamics_critic_values(), -1).shape == (4, 9)
    assert sim._joint_damping.shape == (4, 3)  # SI transition logging retains all families.


def test_replay_writer_default_still_clears_all_drive_gains():
    robot = Robot()
    apply_parameters(robot, [1], {p: torch.ones(2, 1) for p in PARAMETERS}, 5)
    assert [(n, v) for n, v, _ in robot.calls[:2]] == [('stiffness', 0.), ('drive_damping', 0.)]


def test_config_critic_width_curriculum_export_and_checkpoint_guard():
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    Legacy, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='legacy')
    Genesis, _ = make_hard_pact_backend_configs('genesis')
    cfg, legacy = Cfg(), Legacy()
    assert cfg.env.num_privileged_obs == legacy.env.num_privileged_obs + 6
    assert cfg.env.num_observations == legacy.env.num_observations == Genesis.env.num_observations
    assert not hasattr(Genesis.domain_rand, 'joint_dynamics_profile')
    c = HardPACTDomainRandCurriculum(cfg)
    for p in PARAMETERS:
        key = 'armature' if p == 'armature' else 'joint_' + p
        for family, limits in zip(GO2_SYSID_PROFILE['families'], bounds(GO2_SYSID_PROFILE, p)):
            assert c.effective_ranges()[key + ':' + family] == tuple(limits)
    assert c.effective_ranges()['joint_stiffness'] == (0., .005)
    report = c.report({'armature': True, 'joint_friction': True, 'joint_damping': True})
    assert report['joint_damping:thigh']['supported']
    state = c.state_dict()
    HardPACTDomainRandCurriculum(cfg).load_state_dict(state)
    with pytest.raises(ValueError, match='profile differs'):
        HardPACTDomainRandCurriculum(legacy).load_state_dict(state)


def test_25_episode_cadence_partial_resets():
    cadence = ResetRandomizationCadence(3, 'cpu', 25)
    ids = torch.tensor([0, 2])
    for iteration in range(51):
        cadence.begin_reset(ids)
        selected = cadence.select('joint_damping', ids)
        assert len(selected) == (2 if iteration % 25 == 0 else 0)
    assert cadence.episodes[1] == 0


def test_real_observation_builder_family_layout_actor_unchanged():
    from test_hard_pact_clean_critic import fixture
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    task = fixture(Go2HardPACT, Cfg, False)
    legacy = fixture(Go2HardPACT, GO2HardPACTCfg, False)
    task.simulator.joint_dynamics_critic_values = lambda: (
        torch.full((2, 3), .1), torch.full((2, 3), -.1), torch.full((2, 3), .2))
    for _ in range(task.cfg.env.num_priv_stack):
        task.compute_observations()
        legacy.compute_observations()
    torch.testing.assert_close(task.obs_buf, legacy.obs_buf, rtol=0, atol=0)
    torch.testing.assert_close(task.obs_history, legacy.obs_history, rtol=0, atol=0)
    assert task.privileged_obs_buf.shape[1] == legacy.privileged_obs_buf.shape[1] + 6 * task.cfg.env.num_priv_stack
    # The family block immediately precedes terrain heights in each frame.
    terrain_width = len(task.cfg.terrain.measured_points_x) * len(task.cfg.terrain.measured_points_y)
    frame = task.critic_obs_deque[-1]
    torch.testing.assert_close(frame[:, -terrain_width-9:-terrain_width],
                              torch.tensor([[.1]*3 + [-.1]*3 + [.2]*3]).repeat(2, 1))


def test_registry_opts_in_only_intended_tasks():
    assert task_registry.env_cfgs['go2_hard_pact_isaaclab'].domain_rand.joint_dynamics_profile['name'] == 'sysid_family_v1'
    Generic, _ = make_hard_pact_backend_configs('isaaclab')
    assert not hasattr(Generic.domain_rand, 'joint_dynamics_profile')
    assert getattr(task_registry.env_cfgs['go2_hard_pact_pos_isaaclab'].domain_rand, 'joint_dynamics_profile', None) is None


@pytest.mark.parametrize('operation', ['resume', 'weights_only'])
def test_checkpoint_preflight_rejects_changed_normalization(monkeypatch, operation):
    from rsl_rl.utils import training_checkpoint as tc
    profile = copy.deepcopy(GO2_SYSID_PROFILE)
    saved = {'environment': {'settings': {'domain_rand': {'joint_dynamics_profile': profile}}}}
    current = copy.deepcopy(saved)
    # Identical family counts/critic widths, but different input semantics.
    current['environment']['settings']['domain_rand']['joint_dynamics_profile']['nominal']['armature'][0] *= 2
    monkeypatch.setattr(tc, 'boundary', lambda runner: None)
    monkeypatch.setattr(tc, 'adapter', lambda runner: 'hard_pact')
    monkeypatch.setattr(tc, 'contract', lambda runner: current)
    data = {tc.KEY: {'version': tc.VERSION, 'contract': saved}}
    with pytest.raises(ValueError, match='profile/critic normalization'):
        tc.validate(object(), data, operation)


def test_actual_cache_expands_families_without_changing_qp_inputs():
    from rsl_rl.algorithms.ppo_hard_pact import PPO_HardPACT
    alg = PPO_HardPACT.__new__(PPO_HardPACT)
    alg.actual_joint_parameter_family_indices = torch.tensor([2, 0, 1, 0])
    alg.actual_joint_stiffness_reference = 0.
    captured = []
    def build(q, v, **kwargs):
        captured.append(kwargs['parameters'])
        return SimpleNamespace(mass_matrix=torch.eye(10)[None], bias=torch.zeros(1, 10),
            foot_jacobians=torch.zeros(1, 1, 3, 10), base_jacobian=torch.zeros(1, 6, 10),
            pre_v_canonical=v, post_v_canonical=v)
    alg.physics_dynamics = SimpleNamespace(batch_capacity=1, build_context=build)
    values = {name: torch.tensor([[1., 2., 3.]]) for name in
              ('joint_armature', 'joint_friction', 'joint_damping')}
    q, v = torch.zeros(1, 11), torch.zeros(1, 10)
    alg._materialize_mechanics_cache(kind='actual', q=q, v=v, parameters=values, post_v=v)
    for name in values:
        torch.testing.assert_close(captured[-1][name], torch.tensor([[3., 1., 2., 1.]]))
    assert captured[-1]['joint_stiffness_reference'].item() == 0.
    alg._materialize_mechanics_cache(kind='deployment', q=q, v=v, parameters=values, post_v=v)
    assert 'joint_stiffness_reference' not in captured[-1]
    for name in values:
        torch.testing.assert_close(captured[-1][name], values[name])


def test_optional_actual_spring_reference_does_not_change_legacy_dynamics():
    from legged_gym.dynamics.bard_go2_dynamics import BardGo2Dynamics
    from legged_gym.dynamics.pinocchio_go2_dynamics import PinocchioGo2Dynamics
    import numpy as np
    # Exercise passive terms directly, without constructing either solver.
    dynamics = BardGo2Dynamics.__new__(BardGo2Dynamics)
    dynamics._sim_from_bard_joint = torch.arange(12)
    dynamics._canonical = lambda value: value
    dynamics.default_joint_position = torch.ones(12)
    ctx = SimpleNamespace(q_bard=torch.ones(1, 19), v_bard=torch.zeros(1, 18),
                          parameters={'joint_stiffness': torch.full((1, 1), .005)})
    assert torch.count_nonzero(dynamics._passive_generalized_force(ctx)) == 0
    ctx.parameters['joint_stiffness_reference'] = torch.zeros(1, 1)
    torch.testing.assert_close(dynamics._passive_generalized_force(ctx)[:, 6:], torch.full((1, 12), .005))
    del ctx.parameters['joint_stiffness_reference']
    assert torch.count_nonzero(dynamics._passive_generalized_force(ctx)) == 0
    pin = PinocchioGo2Dynamics.__new__(PinocchioGo2Dynamics)
    pin._to_shared = lambda *args: None
    pin.randomize_base_inertia = False
    pin.scale_rotational_inertia = False
    pin.default_joint_position = torch.ones(12)
    target = np.zeros(12)
    pin.manager = SimpleNamespace(shared=SimpleNamespace(default_joint_position=target, scale_rotational_inertia=np.zeros(1)))
    pin._install_inputs(ctx.q_bard, ctx.v_bard, {'joint_stiffness_reference': torch.zeros(1, 1)})
    assert (target == 0).all()
    pin._install_inputs(ctx.q_bard, ctx.v_bard, {})
    assert (target == 1).all()


def test_rss_legacy_profile_remains_selectable():
    from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_rss_hard_pact_configs
    new, _ = make_rss_hard_pact_configs('full')
    old, _ = make_rss_hard_pact_configs('full', joint_profile='legacy')
    assert new.env.num_privileged_obs == old.env.num_privileged_obs + 6
    assert not hasattr(old.domain_rand, 'joint_dynamics_profile')
    assert new.domain_rand.joint_dynamics_profile['relative_width'] == .2


@pytest.mark.parametrize('enabled,use_final,expected', [(True, False, 0.), (True, True, 0.), (False, False, 0.), (False, True, .2)])
def test_curriculum_width_initial_disabled_endpoints(enabled, use_final, expected):
    from legged_gym.simulator.joint_dynamics_profile import initial_width
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    cfg = Cfg()
    cfg.domain_rand.use_joint_dynamics_curriculum = enabled
    cfg.domain_rand.disabled_curriculum_use_final_bounds = use_final
    c = HardPACTDomainRandCurriculum(cfg)
    p = cfg.domain_rand.joint_dynamics_profile
    assert initial_width(p, cfg.domain_rand) == expected
    assert c.effective_ranges()['joint_relative_width'] == (expected, expected)
    for parameter in PARAMETERS:
        key = 'armature' if parameter == 'armature' else 'joint_' + parameter
        for family, nominal in zip(p['families'], p['nominal'][parameter]):
            assert c.effective_ranges()[key + ':' + family] == pytest.approx((nominal*(1-expected), nominal*(1+expected)))


@pytest.mark.parametrize('interval', [0, 25])
def test_curriculum_width_progress_sampler_and_resume(interval):
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    cfg = Cfg()
    cfg.domain_rand.use_joint_dynamics_curriculum = True
    cfg.domain_rand.reset_resample_episodes = interval
    c = HardPACTDomainRandCurriculum(cfg)
    sim = simulator()
    sim._cfg = cfg
    sim._joint_profile = cfg.domain_rand.joint_dynamics_profile
    ids = torch.arange(4)
    for progress in (0., .25, .5, 1.):
        c.progress['joint_dynamics'] = progress
        sim.set_reset_randomization_ranges(c.effective_ranges())
        assert sim._joint_profile_width == pytest.approx(.2*progress)
        if interval:
            # Each changed width invalidates the held range, before 25 episodes.
            assert len(sim._reset_sample_ids('joint_damping', ids)) == 4
        sim._randomize_joint_damping(ids)
        values = normalized(sim._joint_damping, sim._joint_profile, 'damping')
        assert values.abs().max() <= .2*progress + 1e-7
        if progress: assert values.abs().max() > 0
    c.progress['joint_dynamics'] = .35
    restored = HardPACTDomainRandCurriculum(cfg)
    restored.load_state_dict(c.state_dict())
    sim.set_reset_randomization_ranges(restored.effective_ranges())
    assert sim._joint_profile_width == pytest.approx(.07)


def test_profile_settings_are_owned_by_hard_pact_config():
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact_config import GO2HardPACTCfg
    assert GO2_SYSID_PROFILE is GO2HardPACTCfg.domain_rand.sysid_joint_dynamics_profile
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    assert Cfg.domain_rand.joint_dynamics_profile == GO2_SYSID_PROFILE
    assert Cfg.domain_rand.joint_dynamics_profile is not GO2_SYSID_PROFILE


def test_existing_curriculum_advance_expands_width_gradually():
    Cfg, _ = make_hard_pact_backend_configs('isaaclab', joint_profile='sysid')
    cfg = Cfg()
    d = cfg.domain_rand
    d.use_joint_dynamics_curriculum = True
    d.disturbance_sequence_enabled = False
    d.push_warmup = 0
    d.step_interval = 1
    d.joint_dynamics_progress_delta = .25
    c = HardPACTDomainRandCurriculum(cfg)
    for iteration in range(1, 5):
        assert c.advance(iteration)
        assert c.effective_ranges()['joint_relative_width'][0] == pytest.approx(.05 * iteration)
