"""Collection/replay alignment without importing a simulator or sending packets."""
import ast
from copy import deepcopy

import numpy as np
import pytest

from sysid.config import ROOT, load_config, compatibility, validate_config, gains
from sysid.simulation_settings import SimulationOverrides, settings_from_config
from sysid.adapters.isaaclab import pd_effort, apply_parameters
from tests.test_sysid import cfg, record, Rotor
from sysid.replay import replay, score_replay, metrics
from sysid.config import ParameterSpace
from types import SimpleNamespace
import sys


def section(node, name):
    return next(n for n in node.body if isinstance(n, ast.ClassDef) and n.name == name)


def values(node, keys):
    return {n.targets[0].id: ast.literal_eval(n.value) for n in node.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in keys}


@pytest.mark.parametrize("robot", ["b1", "z1"])
def test_default_timing_solver_gains_match_pact(robot):
    c = load_config(ROOT / f"sysid/configs/{robot}.json")
    module = ast.parse((ROOT / "legged_gym/envs/b1z1/b1z1_pact/b1z1_pact_config.py").read_text())
    task = section(module, "B1Z1PACTCfg")
    control = values(section(task, "control"), {"dt", "decimation", "stiffness", "damping"})
    physics = values(section(section(task, "sim"), "physx"), {"solver_type", "num_position_iterations", "num_velocity_iterations"})
    s = settings_from_config(c)
    assert c["timing"]["command_dt"] == control["dt"] == .02
    assert c["timing"]["publish_dt"] == s.physics_dt == control["dt"] / control["decimation"] == .005
    assert s.position_iterations == s.scene_max_position_iterations == physics["num_position_iterations"]
    assert s.velocity_iterations == s.scene_max_velocity_iterations == physics["num_velocity_iterations"]
    assert s.solver_type == physics["solver_type"]
    for i, name in enumerate(c["joint_names"]):
        key = next(k for k in control["stiffness"] if k in name)
        assert gains(c)["kp"][i] == control["stiffness"][key]
        assert gains(c)["kd"][i] == control["damping"][key]


def test_legacy_contract_is_not_reinterpreted():
    c = load_config(ROOT / "sysid/configs/b1.json")
    old = deepcopy(c)
    old.pop("simulation")
    old["timing"].update(physics_dt=.002, publish_dt=.002)
    assert settings_from_config(old) == SimulationOverrides(.002)
    assert compatibility(old) != compatibility(c)
    assert "simulation" not in old


@pytest.mark.parametrize("bad", [{"position_iterations": 0}, {"velocity_iterations": 4, "scene_max_velocity_iterations": 0}, {"solver_type": 3}])
def test_invalid_solver_contract_rejected(bad):
    c = load_config(ROOT / "sysid/configs/z1.json")
    c["simulation"].update(bad)
    with pytest.raises(ValueError):
        validate_config(c)


def test_pace_speed_dependent_effort_numpy_torch():
    import torch
    q, dq = np.zeros((1, 2)), np.array([[10., -10.]])
    cmd = dict(kp=np.ones((1, 2))*100, kd=np.zeros((1, 2)),
               q_des=np.array([[1., -1.]]), dq_des=q, tau_ff=q)
    limit, speed = np.array([10., 10.]), np.array([20., 20.])
    expected = np.array([[5., -5.]])
    np.testing.assert_array_equal(pd_effort(q, dq, cmd, q, limit, speed), expected)
    actual = pd_effort(torch.tensor(q), torch.tensor(dq), {k: torch.tensor(v) for k, v in cmd.items()},
                       torch.tensor(q), torch.tensor(limit), torch.tensor(speed))
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(pd_effort(q, -dq, cmd, q, limit, speed), [[10., -10.]])


def test_fixed_clamp_contract_not_silently_reinterpreted():
    c = load_config(ROOT / "sysid/configs/b1.json")
    c["controller"] = dict(effort_envelope="constant", effort_limit_scale=1.1)
    with pytest.raises(ValueError, match="Do not reinterpret"):
        validate_config(c)


def test_partial_native_writer_preserves_independent_spring():
    class Robot:
        def __init__(self):
            self.calls = []
        def __getattr__(self, name):
            def write(*args, **kwargs):
                self.calls.append((name, args, kwargs))
            return write
    robot = Robot()
    apply_parameters(robot, [2], {k: np.ones((1, 1)) for k in ("armature", "friction", "damping")},
                     5, env_ids=[3], clear_stiffness=False)
    assert all(x[0] != "write_joint_stiffness_to_sim" for x in robot.calls)
    assert all(x[2]["env_ids"] == [3] and x[2]["joint_ids"] == [2] for x in robot.calls)


def test_replay_override_scores_all_endpoints(cfg, record):
    class OverrideRotor(Rotor):
        def __init__(self, c):
            c = deepcopy(c)
            c["timing"]["physics_dt"] = self.physics_dt = .005
            super().__init__(c)
    p = [ParameterSpace(cfg).nominal]
    tr = replay(OverrideRotor(cfg), cfg, record, p)
    expected = metrics(record, tr)
    actual = score_replay(OverrideRotor(cfg), cfg, record, p)
    for key in ("position_mse", "velocity_mse", "score"):
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-12, rtol=1e-12)


def test_native_solver_audit_readbacks_and_mismatch(monkeypatch):
    from sysid.adapters.isaaclab import IsaacLabBackend
    attributes = dict(MinPositionIterationCount=1, MaxPositionIterationCount=4,
                      MinVelocityIterationCount=0, MaxVelocityIterationCount=0,
                      SolverType="TGS", SolverPositionIterationCount=4,
                      SolverVelocityIterationCount=0)
    class API:
        def __init__(self, *args):
            pass
        @staticmethod
        def Get(*args):
            return API()
        def __getattr__(self, name):
            return lambda: SimpleNamespace(Get=lambda: attributes[name[3:-4]])
    prim = SimpleNamespace(HasAPI=lambda _: True, GetPath=lambda: "/World/robot")
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(PhysxSchema=SimpleNamespace(
        PhysxSceneAPI=API, PhysxArticulationAPI=API)))
    backend = IsaacLabBackend.__new__(IsaacLabBackend)
    backend.settings = settings_from_config(load_config(ROOT / "sysid/configs/b1.json"))
    backend.physics_dt = .005
    backend.sim = SimpleNamespace(stage=SimpleNamespace(Traverse=lambda: [prim]),
                                  cfg=SimpleNamespace(physics_prim_path="/physics"),
                                  get_physics_dt=lambda: .005)
    assert backend.audit_solver_settings()["articulations"][0]["effective"] == [4, 0]
    attributes["MaxPositionIterationCount"] = 2
    with pytest.raises(RuntimeError, match="solver settings"):
        backend.audit_solver_settings()
    attributes["MaxPositionIterationCount"] = 4
    backend.sim.get_physics_dt = lambda: .002
    with pytest.raises(RuntimeError, match="physics dt"):
        backend.audit_solver_settings()
