"""Focused synthetic contract tests. The mock rotor is NOT an IsaacLab substitute."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from sysid.config import (
    load_config,
    validate_config,
    ParameterSpace,
    permutation,
    digest,
)
from sysid.collection import metadata, dry_run, SafetyGuard, hardware_authorization
from sysid.data import (
    Recording,
    COMMAND_FIELDS,
    split_recordings,
    load_split,
    write_json,
)
from sysid.trajectory import Excitation, CommandProcessor
from sysid.replay import held_commands, replay, metrics, evaluate
from sysid.adapters.isaaclab import apply_parameters, audit_articulation, pd_effort
from sysid.analysis import sample_ensemble, sensitivity


@pytest.fixture
def cfg():
    # Artificial two-joint contract; no additional physical robot is implemented.
    c = load_config()
    old = c["joint_names"]
    c["joint_names"] = ["axis_z", "axis_a"]
    for key, value in list(c.items()):
        if isinstance(value, list) and len(value) == len(old):
            c[key] = value[:2]
    c["motor_ids"] = [5, 2]
    c["sign"] = [-1, 1]
    c["phase"] = [0, 1]
    c["excitation"].update(duration=0.12, ramp_s=0.12, f0=0.1, f1=0.5)
    c["excitation_amplitude"] = [0.005, 0.005]
    for key, spec in c["parameters"].items():
        g = copy.deepcopy(spec["groups"][0])
        g.update(name="shared", joints=c["joint_names"])
        spec["groups"] = [g]
    return validate_config(c)


@pytest.fixture
def record(cfg):
    return dry_run(
        cfg, metadata(cfg, "serial-one", "session", "trial", "synthetic", "cold")
    )


class Rotor:
    """Tiny deterministic fixture for testing orchestration, not robot dynamics."""

    capacity = 16

    def __init__(self, c):
        self.c = c
        self.commands = []

    def reset(self, p, q, dq, quat):
        self.p = p
        self.q = q.copy()
        self.dq = dq.copy()
        self.quat = quat
        self.initial = (q.copy(), dq.copy())

    def state(self):
        return self.q.copy(), self.dq.copy()

    def step(self, command, bias):
        self.commands.append(copy.deepcopy(command))
        tau = pd_effort(
            self.q,
            self.dq,
            command,
            bias,
            np.array(self.c["effort_limit"]),
            np.array(self.c["motor_velocity_limit"]),
        )
        acc = (
            tau - self.p["damping"] * self.dq - self.p["friction"] * np.sign(self.dq)
        ) / (0.1 + self.p["armature"])
        self.dq += self.c["timing"]["physics_dt"] * acc
        self.q += self.c["timing"]["physics_dt"] * self.dq


def test_non12_parameter_groups(cfg):
    s = ParameterSpace(cfg)
    assert len(s.entries) == 4
    p = s.expand(s.nominal)
    assert p["armature"].shape == (1, 2)
    assert permutation(["axis_a", "axis_z"], cfg["joint_names"]) == [1, 0]
    np.testing.assert_allclose(s.decode(s.encode(s.nominal)), s.nominal)


@pytest.mark.parametrize(
    "kind",
    ["unknown", "duplicate", "groups", "units", "nan", "motor", "limits", "timing"],
)
def test_invalid_config(cfg, kind):
    if kind == "unknown":
        cfg["parameters"]["damping"]["groups"][0]["joints"] = ["missing"]
    elif kind == "duplicate":
        cfg["joint_names"] = ["a", "a"]
    elif kind == "groups":
        cfg["parameters"]["friction"]["groups"] *= 2
    elif kind == "units":
        cfg["parameters"]["armature"]["unit"] = "N m s/rad"
    elif kind == "nan":
        cfg["kp"][0] = float("nan")
    elif kind == "motor":
        cfg["motor_ids"] = [1, 1]
    elif kind == "limits":
        cfg["excitation_amplitude"][0] = 5
    elif kind == "timing":
        cfg["timing"]["physics_dt"] = 0
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_permuted_recording(cfg, record):
    original = replay(Rotor(cfg), cfg, record, [ParameterSpace(cfg).nominal])
    record.meta["joint_names"] = record.meta["joint_names"][::-1]
    for k in ("q", "dq") + COMMAND_FIELDS:
        record.arrays[k] = record.arrays[k][:, ::-1]
    changed = replay(Rotor(cfg), cfg, record, [ParameterSpace(cfg).nominal])
    np.testing.assert_allclose(original["q"], changed["q"])


def test_record_roundtrip_and_drops(cfg, record, tmp_path):
    record.arrays["state_seq"][3:] += 2
    p = tmp_path / "r.npz"
    record.save(p)
    r = Recording.load(p).validate(cfg)
    assert r.dropped()["state"] == 2
    with pytest.raises(FileExistsError):
        record.save(p)


@pytest.mark.parametrize("key", ["state_t", "command_t"])
def test_monotonic_timestamps(cfg, record, key):
    record.arrays[key][3] = record.arrays[key][2]
    with pytest.raises(ValueError, match="timestamps"):
        record.validate(cfg)


def test_delay_hold_actual_publication(cfg, record):
    a = record.arrays
    a["q_des"][:] = np.arange(len(a["q_des"]))[:, None]
    t = a["command_t"][23] + 0.0001
    cmd = held_commands(record, t, np.array([[0.003, 0.007]]))
    np.testing.assert_array_equal(cmd["q_des"], [[21, 19]])
    with pytest.raises(ValueError, match="prehistory"):
        held_commands(record, 0, np.array([[0.1, 0.1]]))


def test_nonzero_initial_velocity_bias_sign(cfg, record):
    cfg["parameters"]["bias"] = dict(
        unit="rad",
        groups=[
            dict(
                name="all", joints=cfg["joint_names"], bounds=[-0.1, 0.1], nominal=0.03
            )
        ],
    )
    record.meta["config_hash"] = digest(cfg)
    record.arrays["dq"][0] = [0.8, -0.4]
    b = Rotor(cfg)
    tr = replay(b, cfg, record, [ParameterSpace(cfg).nominal])
    np.testing.assert_allclose(b.initial[0], record.arrays["q"][0][None] + 0.03)
    np.testing.assert_allclose(b.initial[1], [[0.8, -0.4]])
    np.testing.assert_allclose(tr["q"][0, 0], record.arrays["q"][0])
    np.testing.assert_allclose(tr["dq"][0, 0], [0.8, -0.4])
    assert np.max(np.abs(tr["q"][0, 1] - tr["q"][0, 0])) > 0


def test_time_weighted_objective(cfg, record):
    a = record.arrays
    t = np.array([0.05, 0.06, 0.09])
    a.update(state_t=t, q=np.zeros((3, 2)), dq=np.zeros((3, 2)))
    tr = dict(
        q=np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]]), dq=np.ones((1, 3, 2)), t=t
    )
    m = metrics(record, tr, velocity_weight=0.5, velocity_scale=2)
    assert m["position_mse"][0, 0] == pytest.approx(2)
    assert m["score"][0] == pytest.approx(2.25)


class Spy:
    def __init__(self):
        self.calls = []

    def write_joint_armature_to_sim(self, *a, **kw):
        self.calls.append(("armature", a, kw))

    def write_joint_friction_coefficient_to_sim(self, *a, **kw):
        self.calls.append(("friction", a, kw))

    def write_joint_viscous_friction_coefficient_to_sim(self, *a, **kw):
        pass

    def write_joint_dynamic_friction_coefficient_to_sim(self, *a, **kw):
        pass

    def write_joint_stiffness_to_sim(self, *a, **kw):
        self.calls.append(("stiffness", a, kw))

    def write_joint_damping_to_sim(self, *a, **kw):
        self.calls.append(("drive_damping", a, kw))


def test_physical_parameter_application(cfg):
    p = ParameterSpace(cfg).expand(ParameterSpace(cfg).decode(np.zeros(4)))
    robot = Spy()
    apply_parameters(robot, [1, 0], p, 5)
    assert robot.calls[0][1] == (0.0,) and robot.calls[1][1] == (0.0,)
    assert robot.calls[-1][2]["joint_ids"] == [1, 0]
    np.testing.assert_array_equal(
        robot.calls[-1][2]["joint_viscous_friction_coeff"], p["damping"]
    )
    np.testing.assert_array_equal(
        robot.calls[-1][2]["joint_dynamic_friction_coeff"], p["friction"]
    )
    with pytest.raises(RuntimeError, match=">=5"):
        audit_articulation(robot, 4)
    with pytest.raises(RuntimeError):
        audit_articulation(object(), 5)


def test_dc_envelope_braking():
    q = np.zeros((1, 1))
    dq = np.array([[45.0]])
    cmd = dict(q_des=q, dq_des=q, kp=q, kd=q, tau_ff=np.array([[10.0]]))
    np.testing.assert_allclose(
        pd_effort(q, dq, cmd, q, np.array([20.0]), np.array([30.0])), [[-10.0]]
    )


def test_smooth_selected_and_feedforward(cfg):
    tr = Excitation(cfg, cfg["home"], ["axis_z"], "chirp", 0.5)
    for t in np.linspace(0, tr.duration, 200):
        q, ff = tr.at(t)
        assert q[1] == cfg["home"][1]
        assert ff[1] == 0
        assert np.all(np.abs(ff) <= cfg["ff_limit"])
    np.testing.assert_allclose(tr.at(0)[0], cfg["home"])
    np.testing.assert_allclose(tr.at(tr.duration)[0], cfg["home"])
    with pytest.raises(ValueError):
        Excitation(cfg, cfg["home"], ["missing"])


def test_filter_applied_once(cfg):
    cfg["filter_alpha"] = 0.5
    p = CommandProcessor(cfg, [0, 0.8])
    cmd = p.update([0.02, 0.8], [0, 0])
    assert cmd["q_des"][0] == 0.01
    assert cmd["dq_des"].sum() == 0


def save_sessions(cfg, record, tmp_path, count=5):
    paths = []
    for i in range(count):
        r = copy.deepcopy(record)
        r.meta["session_id"] = f"s{i}"
        path = tmp_path / f"{i}.npz"
        r.save(path)
        paths.append(path)
    return paths


def test_splits_no_leakage_and_identity(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    p = tmp_path / "split.json"
    m = split_recordings(paths, cfg, p)
    seen = []
    for name in ("fit", "validation", "test"):
        _, rows = load_split(p, cfg, name)
        seen.extend(r.meta["session_id"] for r in rows)
    assert len(seen) == len(set(seen)) == 5
    m["recordings"][1]["group"] = m["recordings"][0]["group"]
    m["recordings"][1]["split"] = (
        "test" if m["recordings"][0]["split"] != "test" else "fit"
    )
    write_json(p, m)
    with pytest.raises(ValueError, match="leakage"):
        load_split(p, cfg, "fit")


def test_mixed_robots_rejected(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    r = Recording.load(paths[0])
    r.meta["robot_id"] = "another"
    paths[0].unlink()
    r.save(paths[0])
    with pytest.raises(ValueError, match="separately"):
        split_recordings(paths, cfg, tmp_path / "split.json")


def test_final_test_not_opened_by_fit(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    p = tmp_path / "split.json"
    m = split_recordings(paths, cfg, p)
    test = next(row for row in m["recordings"] if row["split"] == "test")
    Path(test["path"]).unlink()
    load_split(p, cfg, "fit")
    with pytest.raises(FileNotFoundError):
        load_split(p, cfg, "test")


def test_correlated_sampling():
    bundle = dict(
        ensemble=[[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]], uncertainty_status="empirical"
    )
    s = sample_ensemble(bundle, 1000, seed=1)
    np.testing.assert_allclose(s[:, 1], 10 * (s[:, 0] + 1))
    bundle["uncertainty_status"] = "insufficient"
    with pytest.raises(ValueError):
        sample_ensemble(bundle, 3)
    assert sample_ensemble(bundle, 3, allow_insufficient=True).shape == (3, 2)


@pytest.mark.parametrize(
    "problem",
    ["stale_state", "stale_command", "estop", "q", "dq", "nan", "effort", "ff"],
)
def test_hardware_guards(cfg, problem):
    g = SafetyGuard(cfg)
    state = dict(t=1.0, q=np.array(cfg["home"]), dq=np.zeros(2))
    cmd = CommandProcessor(cfg, cfg["home"]).update(cfg["home"], [0, 0])
    updated = 1.0
    if problem == "stale_state":
        state["t"] = 0.5
    elif problem == "stale_command":
        updated = 0.5
    elif problem == "estop":
        g.stopped.set()
    elif problem == "q":
        state["q"][0] = 10
    elif problem == "dq":
        state["dq"][0] = 10
    elif problem == "nan":
        state["q"][0] = float("nan")
    elif problem == "effort":
        cmd["kp"][0] = 10000
        cmd["q_des"][0] += 0.1
    elif problem == "ff":
        cmd["tau_ff"][0] = 50
    with pytest.raises(RuntimeError):
        g.check(1.01, state, updated, cmd)


def test_hardware_authorization(tmp_path):
    with pytest.raises(ValueError):
        hardware_authorization(False, "serial", True, "eth0", tmp_path / "stop")
    with pytest.raises(ValueError):
        hardware_authorization(True, "synthetic", True, "eth0", tmp_path / "stop")
    hardware_authorization(True, "serial", True, "eth0", tmp_path / "stop")
    (tmp_path / "stop").touch()
    with pytest.raises(ValueError):
        hardware_authorization(True, "serial", True, "eth0", tmp_path / "stop")


def test_cma_resume_and_evaluated_pair(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.optim import fit

    b = Rotor(cfg)
    params = ParameterSpace(cfg).decode(np.zeros(4))
    tr = replay(b, cfg, record, [params])
    record.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
    a = fit(b, cfg, [record], tmp_path / "all", {"data": "fixture"}, 3, 4, 42)
    fit(b, cfg, [record], tmp_path / "resume", {"data": "fixture"}, 1, 4, 42)
    r = fit(
        b,
        cfg,
        [record],
        tmp_path / "resume",
        {"data": "fixture"},
        3,
        4,
        42,
        resume=True,
    )
    assert a["history"] == r["history"]
    assert a["best"] == r["best"]
    score, trs, _ = evaluate(b, cfg, [record], [r["best"]["parameters"]])
    assert score[0] == pytest.approx(r["best"]["score"])
    np.testing.assert_allclose(trs[0]["q"][0], r["best_trajectories"][0]["q"])
    with pytest.raises(ValueError, match="provenance"):
        fit(
            b,
            cfg,
            [record],
            tmp_path / "resume",
            {"data": "changed"},
            4,
            4,
            42,
            resume=True,
        )


def test_sensitivity_diagnostic(cfg, record):
    result = sensitivity(Rotor(cfg), cfg, [record], ParameterSpace(cfg).nominal)
    assert len(result["singular_values"]) == 4
    assert len(result["boundary_hits"]) == 4


def test_parameter_order_survives_sorted_json(cfg):
    original = ParameterSpace(cfg)
    roundtrip = ParameterSpace(json.loads(json.dumps(cfg, sort_keys=True)))
    assert original.labels == roundtrip.labels
    vector = original.decode(np.linspace(-0.8, 0.8, len(original.labels)))
    for key, value in original.expand(vector).items():
        np.testing.assert_array_equal(value, roundtrip.expand(vector)[key])


def test_missing_publication_rejected(cfg, record):
    record.arrays["command_seq"][2:] += 1
    with pytest.raises(ValueError, match="published"):
        record.validate(cfg)


def test_bootstrap_complete_group_refits(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.analysis import bootstrap

    paths = save_sessions(cfg, record, tmp_path)
    manifest = tmp_path / "split.json"
    split_recordings(paths, cfg, manifest)
    bootstrap(
        Rotor(cfg),
        cfg,
        manifest,
        tmp_path / "boot",
        repeats=2,
        generations=1,
        population=4,
    )
    b = json.loads((tmp_path / "boot/bootstrap.json").read_text())
    assert b["independent_groups"] == 3 and len(b["refits"]) == 2
    assert all(len(row["groups"]) == 3 for row in b["refits"])
    assert len(b["condition_refits"]) == 1
    assert b["condition_refits"][0]["independent_groups"] == 3


def test_frozen_model_test_provenance(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.optim import fit, provenance
    from sysid.analysis import freeze, read_bundle, final_test

    paths = save_sessions(cfg, record, tmp_path)
    manifest = tmp_path / "split.json"
    split_recordings(paths, cfg, manifest)
    m, rs = load_split(manifest, cfg, "fit")
    b = Rotor(cfg)
    fit(b, cfg, rs, tmp_path / "fit", provenance(cfg, m), 1, 4)
    model = tmp_path / "model.json"
    freeze(b, cfg, manifest, tmp_path / "fit", model)
    frozen = read_bundle(model, cfg)
    assert frozen["validated"] is False
    assert "insufficient" in frozen["uncertainty_status"]
    result = final_test(b, cfg, manifest, model, tmp_path / "final.json")
    assert result["model_hash"] == frozen["model_hash"]
    with pytest.raises(ValueError):
        final_test(b, cfg, manifest, model, tmp_path / "final.json")
    changed = json.loads(model.read_text())
    changed["identified"][0] += 0.001
    write_json(model, changed)
    with pytest.raises(ValueError, match="integrity"):
        read_bundle(model, cfg)


def test_transport_mapping_actual_packet_and_estop(cfg):
    from types import SimpleNamespace as NS
    import threading
    from sysid.adapters.go2_transport import Go2Transport

    transport = Go2Transport.__new__(Go2Transport)
    transport.c = cfg
    transport.ids = cfg["motor_ids"]
    transport.sign = np.array(cfg["sign"])
    transport.offset = np.array([0.12, -0.05])
    transport.lock = threading.Lock()
    transport.estop = False
    transport.on_stop = None
    transport.cmd = NS(motor_cmd=[NS(q=0, dq=0, kp=0, kd=0, tau=0) for _ in range(6)])
    transport.crc = NS(Crc=lambda _: 123)
    transmitted = []
    transport.publisher = NS(Write=lambda cmd: transmitted.append(copy.deepcopy(cmd)))
    cmd = CommandProcessor(cfg, cfg["home"]).update([0.0123456789, 0.8], [0.2, -0.1])
    actual = transport.publish(cmd)
    assert len(transmitted) == 1
    for j, i in enumerate(transport.ids):
        motor = transmitted[0].motor_cmd[i]
        assert actual["q_des"][j] == transport.sign[j] * (motor.q - transport.offset[j])
        assert actual["tau_ff"][j] == transport.sign[j] * motor.tau
    assert actual["write_end_t"] >= actual["t"]
    transport.stop()
    assert len(transmitted) == 4
    assert all(m.kp == m.kd == m.tau == 0 for m in transmitted[-1].motor_cmd)
    with pytest.raises(RuntimeError, match="latched"):
        transport.publish(cmd)


def test_hardware_api_requires_enablement(cfg, tmp_path):
    from sysid.collection import collect_hardware

    with pytest.raises(ValueError, match="enable-hardware"):
        collect_hardware(
            cfg,
            metadata(cfg, "serial", "s", "t", "hardware", "cold"),
            tmp_path / "r.npz",
            "eth0",
            tmp_path / "stop",
        )
    assert not list(tmp_path.iterdir())


def test_cli_hardware_denied_before_sdk(tmp_path):
    from sysid.cli import main

    with pytest.raises(ValueError, match="enable-hardware"):
        main(
            [
                "collect",
                "--mode",
                "hardware",
                "--out",
                str(tmp_path / "r.npz"),
                "--session",
                "s",
                "--trial",
                "t",
            ]
        )
    assert not list(tmp_path.iterdir())


def test_independent_update_publication_periods(cfg):
    cfg["timing"]["command_dt"] = 0.001
    cfg["timing"]["publish_dt"] = 0.003
    r = dry_run(cfg, metadata(cfg, "robot", "s", "t", "synthetic", "condition"))
    assert np.max(np.diff(r.arrays["command_update_seq"])) == 3
    assert np.all(r.arrays["command_update_t"] <= r.arrays["command_t"] + 1e-9)


def test_fixture_motion_guard(cfg):
    g = SafetyGuard(cfg)
    state = dict(t=1.0, q=cfg["home"], dq=[0, 0], base_quaternion_wxyz=[1, 0, 0, 0])
    cmd = CommandProcessor(cfg, cfg["home"]).update(cfg["home"], [0, 0])
    g.check(1.0, state, 1.0, cmd)
    state["base_quaternion_wxyz"] = [np.cos(0.1), np.sin(0.1), 0, 0]
    with pytest.raises(RuntimeError, match="fixture"):
        g.check(1.01, state, 1.0, cmd)


def test_go2_configuration_matches_nominal_urdf():
    import xml.etree.ElementTree as ET
    from sysid.config import ROOT

    c = load_config()
    tree = ET.parse(ROOT / c["asset_path"])
    joints = {
        j.attrib["name"]: j.find("limit")
        for j in tree.findall("joint")
        if j.attrib["type"] == "revolute"
    }
    assert set(c["joint_names"]) == set(joints)
    for i, name in enumerate(c["joint_names"]):
        limit = joints[name].attrib
        assert (
            float(limit["lower"])
            <= c["q_min"][i]
            < c["q_max"][i]
            <= float(limit["upper"])
        )
        assert c["motor_velocity_limit"][i] == float(limit["velocity"])
        assert c["effort_limit"][i] == float(limit["effort"])


def test_simulator_cli_exception_cannot_exit_zero(tmp_path):
    import subprocess
    import sys
    # A fake native close that exits zero reproduces Kit's dangerous finally
    # behavior. Failed replay must never call this success-only shutdown.
    script = '''
from types import SimpleNamespace
import sysid.adapters.isaaclab as adapter
from sysid.cli import main
adapter.IsaacLabBackend=lambda *a,**k: SimpleNamespace(close=lambda:exit(0))
main(['replay','--recording','/definitely-missing-sysid-record.npz','--out','/tmp/unused.npz'])
'''
    result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True)
    assert result.returncode==1
    assert 'FileNotFoundError' in result.stderr
