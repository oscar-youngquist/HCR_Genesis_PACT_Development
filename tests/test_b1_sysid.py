"""B1 session/SDK contract tests. SDK mocks never open a network connection."""
from copy import deepcopy
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sysid.adapters import create_transport, validate_adapter
from sysid.adapters.b1_transport import B1Transport, JOINTS, check_route
from sysid.cli import main
from sysid.collection import hardware_authorization
from sysid.config import ROOT, ParameterSpace, compatibility, gains, load_config, validate_config
from sysid.data import Recording, write_json
from sysid.protocol import expand_protocol
from sysid.trajectory import Excitation


@pytest.fixture
def b1():
    return load_config(ROOT / "sysid/configs/b1.json")


def test_b1_limits_gains_and_groups(b1):
    assert b1["joint_names"] == list(JOINTS)
    np.testing.assert_equal(b1["q_min"], [-.75, -1., -2.6] * 4)
    np.testing.assert_equal(b1["q_max"], [.75, 3.5, -.6] * 4)
    np.testing.assert_equal(b1["effort_limit"], [91.0035, 93.33, 140.] * 4)
    assert np.all(gains(b1)["kp"] == 100.) and np.all(gains(b1)["kd"] == 5.)
    space = ParameterSpace(b1)
    assert len(space.entries) == 10
    assert all(v.shape == (1, 12) for v in space.expand(space.nominal).values())
    assert compatibility(b1) != compatibility(load_config())


def test_b1_matches_go2_position_and_frequency_with_five_nm_feedforward(b1):
    protocol = json.loads((ROOT / b1["default_protocol"]).read_text())
    trials = expand_protocol(b1, protocol)
    go2 = load_config(ROOT / "sysid/configs/go2.json")
    reference = expand_protocol(go2, json.loads((ROOT / go2["default_protocol"]).read_text()))
    by_mode = {s["excitation_mode"]: s for _, s in reference}
    assert b1["joint_names"] == go2["joint_names"]
    assert len(trials) == 2
    assert set(b1["gain_profiles"]) == {b1["deployment_gain_profile"]} == {"pact_100"}
    assert {s["excitation_mode"] for _, s in trials} == {"position_only", "position_ff"}
    for c, spec in trials:
        assert spec["gain_profile"] == "pact_100"
        trajectory = Excitation(c, c["home"], trial=spec)
        ref = by_mode[spec["excitation_mode"]]
        for key in ("kind", "position"):
            assert spec[key] == ref[key]
        peak = 5.0 if spec["excitation_mode"] == "position_ff" else 0.
        assert spec["feedforward"] == dict(ref["feedforward"], amplitude=peak, slew_limit=67.2)
        for key in ("phase", "grid_s", "zero_mean"):
            assert spec["feedforward_realization"][key] == ref["feedforward_realization"][key]
        assert trajectory.duration == 39.
        sweep = c["excitation"]
        assert sweep["duration"] == 30.
        assert sweep["duration"] * (sweep["f0"] + sweep["f1"]) / 2 == 24.
        np.testing.assert_allclose(np.abs(trajectory.ff_values).max(axis=0), peak, atol=1e-12)
        dt = np.diff(trajectory.ff_times)[:, None]
        slew = np.abs(np.diff(trajectory.ff_values, axis=0)) / dt
        assert slew.max() <= spec["feedforward"]["slew_limit"]


@pytest.mark.parametrize("change", [
    lambda c: c.update(robot_type="Z1"),
    lambda c: c["transport"].update(adapter="z1_sdk"),
    lambda c: c["transport"].update(motor_mode=1),
    lambda c: c["transport"].update(sdk_release="go1"),
    lambda c: c.update(motor_ids=list(reversed(c["motor_ids"]))),
])
def test_reject_wrong_robot_and_transport_before_open(b1, change):
    change(b1)
    with pytest.raises(ValueError):
        validate_config(b1)


def test_name_mapping_allows_explicit_reordered_b1(b1):
    b1["joint_names"] = list(reversed(b1["joint_names"]))
    b1["motor_ids"] = list(reversed(b1["motor_ids"]))
    assert validate_adapter(b1) == "b1_sdk"


def test_paired_b1_sessions_and_asset_identity(b1, tmp_path):
    b1["excitation"].update(duration=.12, ramp_s=.12, settle_s=.02)
    b1["excitation_amplitude"] = [.005] * 12
    config = tmp_path / "b1.json"
    write_json(config, b1)
    out = tmp_path / "sessions"
    args = ["--config", str(config), "collect", "--robot-id", "B1-test-serial", "--out", str(out)]
    main([*args, "--preview"])
    assert not list(out.rglob(".sessions.json"))
    for _ in range(2):
        main(args)
    ledger = json.loads(next(out.rglob(".sessions.json")).read_text())
    assert ledger["next_index"] == 2
    assert all(s["status"] == "completed" for s in ledger["sessions"].values())
    files = sorted(out.rglob("*.npz"))
    assert len(files) == 4
    rows = [Recording.load(p).validate(b1) for p in files]
    for r in rows:
        assert r.meta["source"] == "dry-run-kinematic"
        assert r.arrays["q"].shape[1] == 12
        assert r.meta["compatibility"]["asset_sha256"] == compatibility(b1)["asset_sha256"]
    for session in {r.meta["session_id"] for r in rows}:
        paired = [r for r in rows if r.meta["session_id"] == session]
        for r in paired[1:]:
            np.testing.assert_array_equal(r.arrays["q_des"], paired[0].arrays["q_des"])
        for r in paired:
            if r.meta["excitation_mode"] == "position_only":
                assert not r.arrays["tau_ff"].any()
            else:
                assert np.max(np.abs(r.arrays["tau_ff"])) > 0


def test_b1_entrypoint_preview_without_simulator_or_sdk(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "legged_gym/scripts/sysid/run_b1_sysid.py"),
                    "collect", "--preview", "--out", str(tmp_path)],
                   check=True, capture_output=True, text=True)
    assert len(json.loads((tmp_path / "preview.json").read_text())) == 2


@pytest.mark.parametrize("output", [
    '[{"dev":"eth-test"}]',
    "192.168.123.10 dev eth-test src 192.168.123.220 uid 1000 \n    cache \n",
    "192.168.123.10 via 192.168.123.1 dev eth-test src 192.168.123.220",
])
def test_route_must_match_explicit_interface(monkeypatch, output):
    monkeypatch.setattr("socket.if_nametoindex", lambda _: 1)
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: output)
    check_route("eth-test", "192.168.123.10")
    with pytest.raises(ValueError, match="Route"):
        check_route("other", "192.168.123.10")


@pytest.mark.parametrize("output", [
    "", "[]", "null", "[null]", "{}", "[{}]", '[{"dev":"eth0"},{}]',
    '[{"dst":"192.168.123.11","dev":"eth0"}]', '[{"dev":"eth0"}',
    '[{"dev":"wlan0","dev":"eth0"}]',
    "garbage dev eth0", "192.168.123.11 dev eth0", "192.168.123.10 dev",
    "192.168.123.10 dev eth01", "192.168.123.10 dev eth0 src 999.0.0.1",
    "192.168.123.10 dev eth0 dev wlan0", "192.168.123.10 dev eth0\nwarning",
])
def test_route_rejects_invalid_output(monkeypatch, output):
    monkeypatch.setattr("socket.if_nametoindex", lambda _: 1)
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: output)
    with pytest.raises(ValueError):
        check_route("eth0", "192.168.123.10")


@pytest.fixture
def sdk(monkeypatch, b1):
    class Motor:
        def __init__(self):
            self.mode = 0
            self.q = self.dq = self.Kp = self.Kd = self.tau = self.tauEst = 0.
            self.temperature = 20

    class LowCmd:
        def __init__(self):
            self.motorCmd = [Motor() for _ in range(20)]

    class LowState:
        def __init__(self):
            self.motorState = [Motor() for _ in range(20)]
            self.tick, self.wirelessRemote = 0, [0] * 40
            self.imu = SimpleNamespace(quaternion=[1., 0., 0., 0.],
                                       gyroscope=[0.] * 3, accelerometer=[0., 0., 9.81])

    class UDP:
        def __init__(self, *args):
            self.args, self.sent = args, []
            self.failure = False
        def InitCmdData(self, cmd):
            pass
        def Recv(self):
            return 0
        def GetRecv(self, state):
            # No packets: a default tick must not be emitted as fresh telemetry.
            pass
        def SetSend(self, cmd):
            self.sent.append(deepcopy(cmd))
            return 0
        def Send(self):
            return -1 if self.failure else 0

    module = SimpleNamespace(LowCmd=LowCmd, LowState=LowState, UDP=UDP,
                             LeggedType=SimpleNamespace(B1=3))
    monkeypatch.setitem(sys.modules, "robot_interface", module)
    monkeypatch.setattr("sysid.adapters.b1_transport.check_route", lambda *a: None)
    monkeypatch.setattr(B1Transport, "_receive", lambda self: self.closed.wait())
    return module


def test_b1_sdk_packet_roundtrip_stop_and_no_default_state(b1, sdk):
    b1["sign"][0], b1["offset"][0] = -1, .2
    states, stops = [], []
    t = create_transport(b1, "eth-test", states.append, stops.append)
    try:
        assert t.udp.args == (0xFF, 8080, "192.168.123.10", 8007)
        assert not states
        t._state(sdk.LowState())
        assert not states
        assert stops[0]["mode"] == "startup_zero_effort"
        command = dict(q_des=np.array(b1["home"]), dq_des=np.zeros(12),
                       tau_ff=np.ones(12) * .25, **gains(b1))
        actual = t.publish(command)
        assert actual["write_end_t"] >= actual["t"]
        for k in command:
            np.testing.assert_allclose(actual[k], command[k], atol=1e-7)
        raw = t.udp.sent[-1].motorCmd[0]
        assert raw.q == pytest.approx(-command["q_des"][0] + .2)
        assert raw.tau == -.25 and raw.Kp == 100 and raw.Kd == 5
        state = sdk.LowState()
        state.tick = 2000
        for i, q in enumerate(b1["home"]):
            state.motorState[i].q = b1["sign"][i] * q + b1["offset"][i]
            state.motorState[i].tauEst = .1
        t._state(state)
        np.testing.assert_allclose(states[-1]["q"], b1["home"])
        assert states[-1]["tau_est"][0] == -.1
        before = len(states)
        t._state(state)
        assert len(states) == before
        publication_us = round(b1["timing"]["publish_dt"] * 1e6)
        state.tick += 2 * publication_us
        t._state(state)
        assert t.diagnostics["source_tick_gap_us"] == publication_us
        # Remote stop must be handled even on a duplicate tick.
        state.wirelessRemote[2] = 8
        t._state(state)
        with pytest.raises(RuntimeError, match="stop"):
            t.publish(command)
        t.stop()
        assert len(stops) == 4
        for m in t.udp.sent[-1].motorCmd:
            assert m.Kp == m.Kd == m.tau == 0
    finally:
        t.close()
    assert not t.receiver.is_alive()


def test_b1_sdk_failure_and_reversed_tick_latch(b1, sdk):
    t = create_transport(b1, "eth-test", lambda _: None)
    try:
        s = sdk.LowState()
        s.tick = 2000
        t._state(s)
        s.tick = 1000
        t._state(s)
        assert t.estop and t.diagnostics["out_of_order_states"] == 1
        t.udp.failure = True
        with pytest.raises(RuntimeError, match="send rejected"):
            t.stop()
        assert t.diagnostics["publication_failures"] == 1
    finally:
        t.close()


@pytest.mark.parametrize("name", ["b1", "z1", "b1z1"])
def test_generic_model_is_not_a_hardware_serial(tmp_path, name):
    with pytest.raises(ValueError, match="individual"):
        hardware_authorization(True, name, True, "eth-test", str(tmp_path / "stop"))


def test_b1_startup_checks_rear_hip_even_for_single_front_joint(b1):
    trajectory = Excitation(b1, b1["home"], selected=["FR_hip_joint"])
    q = np.array(b1["home"])
    rear = b1["joint_names"].index("RL_hip_joint")
    for check in (trajectory.bind_initial, trajectory.check_startup):
        for bound in ("q_min", "q_max"):
            q[rear] = b1[bound][rear]
            check(q)
        q[rear] = -0.800118  # Observed at startup, inside the manual allowance.
        check(q)
        q[rear] = -0.804
        with pytest.raises(ValueError, match="RL_hip_joint.*outside"):
            check(q)
    b1["startup_position_tolerance_rad"] = 0.15
    q[rear] = -0.4
    with pytest.raises(ValueError, match="Nominal stance"):
        Excitation(b1, b1["home"]).check_startup(q)


@pytest.mark.parametrize("timeout", [0, -1, np.inf, np.nan, None, True])
def test_initial_state_timeout_must_be_positive_and_finite(b1, timeout):
    b1["timing"]["initial_state_timeout"] = timeout
    with pytest.raises(ValueError, match="initial_state_timeout"):
        validate_config(b1)


def test_b1_wait_budgets_do_not_extend_active_watchdogs(b1):
    from sysid.collection import SafetyGuard
    assert b1["timing"]["initial_state_timeout"] == 15
    assert b1["logging"]["write_timeout_s"] == 2
    assert b1["logging"]["drain_timeout_s"] == 10
    guard = SafetyGuard(b1)
    with pytest.raises(RuntimeError, match="Stale/invalid state"):
        guard.check(1., {"t": .84}, 1., {})
    with pytest.raises(RuntimeError, match="Stale/invalid command"):
        guard.check(1., {"t": 1.}, .74, {})


@pytest.mark.parametrize("bound, direction", [("q_min", -1), ("q_max", 1)])
def test_b1_one_degree_margin_is_measurement_only(b1, bound, direction):
    from sysid.collection import SafetyGuard
    from sysid.trajectory import CommandProcessor

    trajectory = Excitation(b1, b1["home"], selected=["FR_hip_joint"])
    guard = SafetyGuard(b1)
    degrees = [-46, -39, -157] if direction < 0 else [46, 171, -47]
    measured = np.deg2rad(degrees * 4)
    limit = np.clip(measured, b1["q_min"], b1["q_max"])
    zero = np.zeros(12)
    trajectory.bind_initial(measured)
    trajectory.check_startup(measured)
    np.testing.assert_array_equal(trajectory.spec["measured_initial_q"], measured)
    np.testing.assert_array_equal(trajectory.initial, limit)
    processor = CommandProcessor(b1, measured)
    command = processor.update(trajectory.initial, zero)
    state = dict(t=1., q=measured, dq=zero)
    guard.check(1., state, 1., command)
    with pytest.raises(ValueError, match="Position limit"):
        processor.update(measured, zero)
    with pytest.raises(RuntimeError, match="Command position limit"):
        guard.check(1., state, 1., dict(command, q_des=measured))
    for i, name in enumerate(b1["joint_names"]):
        outside = measured.copy()
        outside[i] += direction * 1e-6
        for check in (trajectory.bind_initial, trajectory.check_startup):
            with pytest.raises(ValueError, match=name):
                check(outside)
        with pytest.raises(RuntimeError, match=name):
            guard.check(1., dict(state, q=outside), 1., command)


@pytest.mark.parametrize("margin", [-1, 1.001, np.nan, True, None])
def test_b1_reject_invalid_encoder_margin(b1, margin):
    b1["measured_position_margin_deg"] = margin
    with pytest.raises(ValueError, match="measured_position_margin_deg"):
        validate_config(b1)
