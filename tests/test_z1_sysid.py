"""Z1 protocol and fitting machinery. No test sends robot/network commands."""
from copy import deepcopy
import json
import socket
import struct
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sysid.adapters import create_transport
from sysid.adapters.z1_transport import (
    JOINTS, LOWCMD, PASSIVE, MAGIC, HEADER, STATE_HEADER, JOINT_STATE,
    Z1Transport, encode_command, decode_state,
)
from sysid.cli import main
from sysid.collection import dry_run, metadata
from sysid.config import ROOT, ParameterSpace, compatibility, gains, load_config, validate_config
from sysid.data import Recording, write_json
from sysid.protocol import expand_protocol
from sysid.trajectory import Excitation
from sysid.z1_asset import SOURCE, DESTINATION, asset_text


@pytest.fixture
def z1():
    return load_config(ROOT / "sysid/configs/z1.json")


def state_bytes(c, mode=LOWCMD, **changes):
    rows = []
    for i in range(7):
        row = [0.1, 0., 0., c["home"][i] if i < 6 else 0., 20, 0, 0, 20, 0, 0]
        if i == 0:
            for key, value in changes.items():
                row[int(key)] = value
        rows.append(JOINT_STATE.pack(*row))
    return STATE_HEADER.pack(MAGIC, mode) + b"".join(rows) + struct.pack("<6d", *([0.] * 6))


def short_config(c):
    c = deepcopy(c)
    c["excitation"].update(duration=.12, ramp_s=.12, settle_s=.04)
    c["excitation_amplitude"] = [.002] * 6
    return c


def test_z1_default_gains_and_twenty_seconds_full_excitation(z1):
    assert z1["joint_names"] == list(JOINTS)
    assert z1["excitation"]["f0"] == .1
    assert z1["excitation"]["f1"] == 1.0
    np.testing.assert_equal(z1["excitation_amplitude"], [.40, .30, .30, .12, .12, .12])
    np.testing.assert_equal(gains(z1)["kp"], [40, 60, 40, 40, 40, 40])
    np.testing.assert_equal(gains(z1)["kd"], [.8, 1.4, .8, .8, .8, .8])
    protocol = json.loads((ROOT / z1["default_protocol"]).read_text())
    trials = expand_protocol(z1, protocol)
    assert len(trials) == 2
    assert {s["excitation_mode"] for _, s in trials} == {"position_only", "position_ff"}
    paths = [Excitation(c, c["home"], trial=s) for c, s in trials]
    assert all(p.duration == 29.5 for p in paths)
    assert z1["excitation"]["duration"] - 2 * z1["excitation"]["ramp_s"] == 20
    # Throughout the plateau the position envelope is exactly one.
    for t in np.arange(4.5, 24.51, .1):
        u = t - 2.5
        phase = 2*np.pi*(.1*u + .9*u*u/(2*24)) + np.array(z1["phase"])
        expected = np.array(z1["home"]) + np.array(z1["excitation_amplitude"])*np.sin(phase)
        np.testing.assert_allclose(paths[0].at(t)[0], expected, atol=1e-12)
    assert paths[0].spec["position"] == paths[1].spec["position"]
    for p in paths:
        assert np.any(p.ff_values) == (p.spec["excitation_mode"] == "position_ff")
    space = ParameterSpace(z1)
    assert len(space.entries) == 19
    assert all(v.shape == (1, 6) for v in space.expand(space.nominal).values())
    assert compatibility(z1) != compatibility(load_config(ROOT / "sysid/configs/b1.json"))


def test_asset_preserves_arm_inertias_limits_and_corrected_geometry(z1):
    assert DESTINATION.read_text() == asset_text()
    original, arm = ET.parse(SOURCE).getroot(), ET.parse(DESTINATION).getroot()
    assert [j.get("name") for j in arm.findall("joint") if j.get("type") == "revolute"] == list(JOINTS)
    assert arm.find("joint[@name='z1_jointGripper']").get("type") == "fixed"
    for link in arm.findall("link"):
        other = original.find(f"link[@name='{link.get('name')}']")
        assert ET.tostring(link.find("inertial")).strip() == ET.tostring(other.find("inertial")).strip()
    for mesh in arm.iter("mesh"):
        assert (DESTINATION.parent / mesh.get("filename")).is_file()
    assert arm.find("link[@name='gripperMover']/collision/origin").get("rpy") == "0 0 0"


@pytest.mark.parametrize("change", [
    lambda c: c.update(robot_type="B1"),
    lambda c: c.update(motor_ids=[1, 0, 2, 3, 4, 5]),
    lambda c: c["transport"].update(target_port=8881),
    lambda c: c["transport"].update(gain_units="guess_si"),
    lambda c: c["transport"].update(sdk_revision="unknown"),
    lambda c: c["transport"].update(gripper_position=-.785),
])
def test_incompatible_contract_rejected(z1, change):
    change(z1)
    with pytest.raises(ValueError):
        validate_config(z1)


def test_wire_gain_sign_order_and_roundtrip(z1):
    z1["sign"][0], z1["offset"][0] = -1, .2
    command = dict(q_des=np.array(z1["home"]), dq_des=np.zeros(6),
                   tau_ff=np.full(6, .25), **gains(z1))
    wire, actual = encode_command(z1, command)
    assert len(wire) == 147 and HEADER.unpack_from(wire) == (MAGIC, 16, False)
    motors = np.frombuffer(wire, "<f4", offset=7).reshape(7, 5)
    assert motors[0, 0] == -.25 and motors[0, 2] == pytest.approx(.2)
    assert motors[0, 3] == pytest.approx(40 / 25.6)
    assert motors[0, 4] == pytest.approx(.8 / .0128)
    assert motors[6, 0] == motors[6, 1] == motors[6, 2] == 0
    for k in command:
        np.testing.assert_allclose(actual[k], command[k], rtol=1e-7, atol=1e-7)
    raw = state_bytes(z1, **{"3": .2, "0": .25})
    assert len(raw) == 208
    state = decode_state(z1, raw, 2., 7)
    assert state["q"][0] == pytest.approx(0, abs=1e-8)
    assert state["tau_est"][0] == -.25
    assert state["seq"] == 7 and state["t"] == 2.
    assert "base_quaternion_wxyz" not in state and "source_tick" not in state
    wire, _ = encode_command(z1, None, zero=True)
    assert not np.frombuffer(wire, "<f4", offset=7).any()


@pytest.mark.parametrize("field,value,match", [
    (3, float("nan"), "Nonfinite"), (4, 80, "temperature"),
    (5, 1, "fault"), (6, 64, "fault"), (9, 128, "fault"),
])
def test_motor_faults(z1, field, value, match):
    with pytest.raises((ValueError, RuntimeError), match=match):
        decode_state(z1, state_bytes(z1, **{str(field): value}), 0., 0)


def test_bad_packet_and_gripper(z1):
    data = state_bytes(z1)
    for bad in (data[:-1], data + b"x", b"xx" + data[2:]):
        with pytest.raises(ValueError):
            decode_state(z1, bad, 0., 0)
    b = bytearray(data)
    struct.pack_into("<f", b, 6 + 6 * 22 + 12, -.1)
    with pytest.raises(RuntimeError, match="gripper"):
        decode_state(z1, b, 0., 0)
    # Header's 0x40 is documented as 'nothing', not an overcurrent alarm.
    decode_state(z1, state_bytes(z1, **{"5": 64}), 0., 0)


@pytest.fixture
def mock_socket(monkeypatch, z1):
    class Socket:
        def __init__(self, *args):
            self.sent, self.mode, self.closed = [], PASSIVE, False
            self.q, self.fail, self.silent = np.array(z1["home"]), False, False
        def bind(self, address):
            self.bound = address
        def connect(self, address):
            self.peer = address
        def settimeout(self, value):
            self.timeout = value
        def send(self, wire):
            if self.fail:
                raise OSError("mock failure")
            self.sent.append(wire)
            _, self.mode, _ = HEADER.unpack_from(wire)
            commands = np.frombuffer(wire, "<f4", offset=7).reshape(7, 5)
            if commands[:6, 3].any():
                self.q = commands[:6, 2].copy()
            return len(wire)
        def recv(self, size):
            time.sleep(.002)
            if self.closed:
                raise OSError("closed")
            if self.silent:
                raise socket.timeout()
            c = dict(z1, home=self.q)
            return state_bytes(c, self.mode)
        def close(self):
            self.closed = True
    sockets = []
    def factory(*args):
        result = Socket()
        sockets.append(result)
        return result
    monkeypatch.setattr("sysid.adapters.z1_transport.check_route", lambda *a: None)
    monkeypatch.setattr("sysid.adapters.z1_transport.socket.socket", factory)
    return sockets


def test_transport_handshake_freshness_stop(z1, mock_socket):
    states, stops = [], []
    transport = create_transport(z1, "lo", states.append, stops.append)
    try:
        sock = mock_socket[0]
        assert sock.bound == ("0.0.0.0", 8072) and sock.peer == ("127.0.0.1", 8071)
        assert [HEADER.unpack_from(w)[1] for w in sock.sent[:2]] == [PASSIVE, LOWCMD]
        assert states and states[0]["fsm_state"] == LOWCMD
        command = dict(q_des=np.array(z1["home"]), dq_des=np.zeros(6), tau_ff=np.zeros(6), **gains(z1))
        actual = transport.publish(command)
        assert actual["write_end_t"] >= actual["t"]
        sock.silent = True
        time.sleep(.01)
        n = len(states)
        time.sleep(.01)
        assert len(states) == n  # A stale socket is not fresh telemetry.
        transport.stop()
        with pytest.raises(RuntimeError, match="stop"):
            transport.publish(command)
        assert stops[-1]["mode"] == "passive_stop"
        assert not np.frombuffer(sock.sent[-1], "<f4", offset=7).any()
    finally:
        transport.close()
    assert not transport.receiver.is_alive()


def test_hardware_recording_path_without_imu(z1, mock_socket, tmp_path):
    c = short_config(z1)
    config = tmp_path / "z1.json"
    write_json(config, c)
    main(["--config", str(config), "collect", "--mode", "hardware", "--enable-hardware",
          "--fixture-confirmed", "--robot-id", "Z1-mock-serial", "--interface", "lo",
          "--estop-file", str(tmp_path / "stop"), "--out", str(tmp_path / "sessions")])
    recordings = [Recording.load(p).validate(c) for p in (tmp_path / "sessions").rglob("*.npz")]
    assert len(recordings) == 2
    for r in recordings:
        assert r.meta["fixture_orientation_source"] == "configured_unmeasured"
        assert not r.meta["transport_diagnostics"]["source_timestamp_available"]
        assert r.arrays["q"].shape[1] == 6
        assert "gripper_q" in r.arrays and "base_quaternion_wxyz" not in r.arrays
        np.testing.assert_allclose(r.arrays["kp"], np.tile(gains(c)["kp"], (len(r.arrays["kp"]), 1)), rtol=1e-7)


def test_transport_fsm_failure_latches(z1, mock_socket):
    t = create_transport(z1, "lo", lambda _: None)
    try:
        mock_socket[0].mode = PASSIVE
        deadline = time.monotonic() + .5
        while not t.estop and time.monotonic() < deadline:
            time.sleep(.002)
        assert t.estop
        assert "left LOWCMD" in t.diagnostics["receiver_error"]
    finally:
        t.close()


def test_send_failure_and_unacknowledged_startup(z1, mock_socket, monkeypatch):
    t = create_transport(z1, "lo", lambda _: None)
    try:
        mock_socket[0].fail = True
        with pytest.raises(OSError, match="mock failure"):
            t.stop()
        assert t.estop and t.diagnostics["publication_failures"] == 1
    finally:
        t.close()
    z1["transport"]["startup_timeout_s"] = .01
    def missing(self):
        raise socket.timeout()
    monkeypatch.setattr(Z1Transport, "_recv", missing)
    with pytest.raises(RuntimeError, match="acknowledge"):
        create_transport(z1, "lo", lambda _: None)
    assert mock_socket[-1].closed
    assert HEADER.unpack_from(mock_socket[-1].sent[-1])[1] == PASSIVE


def test_z1_fitting_resume_six_joint_contract(z1, tmp_path):
    pytest.importorskip("cmaes")
    from test_sysid import Rotor
    from sysid.optim import fit
    from sysid.replay import replay
    c = short_config(z1)
    protocol = json.loads((ROOT / c["default_protocol"]).read_text())
    records = []
    backend = Rotor(c)
    parameters = ParameterSpace(c).decode(np.zeros(19))
    for tc, spec in expand_protocol(c, protocol):
        r = dry_run(tc, metadata(tc, "Z1-test", "s0", spec["trial_id"], "synthetic", "fixture"), trial=spec)
        tr = replay(backend, c, r, [parameters])
        r.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
        records.append(r)
    uninterrupted = fit(backend, c, records, tmp_path / "full", {"test": "mock-Z1"}, 2, 4, 42)
    fit(backend, c, records, tmp_path / "resumed", {"test": "mock-Z1"}, 1, 4, 42)
    resumed = fit(backend, c, records, tmp_path / "resumed", {"test": "mock-Z1"}, 2, 4, 42, resume=True)
    assert resumed["history"] == uninterrupted["history"]
    assert resumed["best"] == uninterrupted["best"]
    assert len(resumed["best_trajectories"]) == 2
    assert np.isfinite(resumed["best"]["score"])


def test_entrypoint_preview(z1, tmp_path):
    subprocess.run([sys.executable, str(ROOT / "legged_gym/scripts/sysid/run_z1_sysid.py"),
                    "collect", "--preview", "--out", str(tmp_path)], check=True, capture_output=True)
    preview = json.loads((tmp_path / "preview.json").read_text())
    assert len(preview) == 2
    assert all(p["duration_s"] == pytest.approx(29.55) for p in preview)
