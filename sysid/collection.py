"""Standalone collection; dry-run is the default and never opens DDS.

Hardware execution is implemented but must be explicitly enabled at the CLI.
The publisher owns watchdog checks, independently of trajectory updates.
"""
from pathlib import Path
import json
import threading
import time
import numpy as np
from .config import digest
from .data import Recording, COMMAND_FIELDS
from .trajectory import Excitation, CommandProcessor


def metadata(c, robot_id, session_id, trial_id, source, condition):
    if not all((robot_id, session_id, trial_id, condition)):
        raise ValueError("Robot/session/trial/condition identity required")
    return dict(
        schema_version=1,
        config_hash=digest(c),
        config=c,
        joint_names=c["joint_names"],
        robot_id=robot_id,
        session_id=session_id,
        trial_id=trial_id,
        source=source,
        condition=condition,
        model_version=c["model_version"],
        clock="host_monotonic_seconds",
        units=c["units"],
        fixed_base_quaternion_wxyz=c["fixed_base"]["quaternion_wxyz"],
        timestamp_semantics="state: host receipt; command: before successful DDS Write; not firmware execution time",
        timing=c["timing"],
        filter_history="initialized from measured q; logged targets already filtered",
        dropped_samples={},
        notes="In-air fixture only; no ground-contact validation",
    )


def dry_run(c, meta, selected=None, kind="chirp", feedforward=0.0):
    """Kinematic command/recording fixture, explicitly NOT a robot simulator."""
    trajectory = Excitation(c, c["home"], selected, kind, feedforward)
    processor = CommandProcessor(c, c["home"])
    dt = c["timing"]["publish_dt"]
    pre = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"]) + 2 * dt
    times = np.arange(0, pre + trajectory.duration + dt / 2, dt)
    commands = []
    updates = []
    update_times = []
    update_time = 0.0
    next_update = pre
    seq = 0
    command = processor.update(c["home"], np.zeros(len(c["home"])))
    for t in times:
        while t + 1e-9 >= next_update:
            command = processor.update(*trajectory.at(next_update - pre))
            update_time = next_update
            seq += 1
            next_update += c["timing"]["command_dt"]
        commands.append({k: v.copy() for k, v in command.items()})
        updates.append(seq)
        update_times.append(update_time)
    a = {k: np.array([cmd[k] for cmd in commands]) for k in COMMAND_FIELDS}
    a.update(
        command_t=times,
        command_seq=np.arange(len(times)),
        command_update_seq=np.array(updates),
        command_update_t=np.array(update_times),
        command_write_end_t=times.copy(),
    )
    select = times >= pre - 1e-9
    a.update(
        state_t=times[select],
        state_seq=np.arange(select.sum()),
        q=a["q_des"][select].copy(),
    )
    a["dq"] = np.gradient(a["q"], a["state_t"], axis=0)
    meta = dict(
        meta, source="dry-run-kinematic", dropped_samples={"state": 0, "command": 0}
    )
    return Recording(meta, a).validate(c)


class SafetyGuard:
    """Fail closed on stale producers, nonfinite data, limits or latched stop."""

    def __init__(self, c):
        self.c = c
        self.stopped = threading.Event()
        self.orientation = None

    def check(self, now, state, updated, command, estop=False):
        if estop:
            self.stopped.set()
        if self.stopped.is_set():
            raise RuntimeError("Emergency stop latched")
        if now - state["t"] > self.c["timing"]["state_timeout"] or state["t"] > now:
            raise RuntimeError("Stale/invalid state timestamp")
        if now - updated > self.c["timing"]["command_timeout"] or updated > now:
            raise RuntimeError("Stale/invalid command timestamp")
        if "base_quaternion_wxyz" in state:
            quat = np.asarray(state["base_quaternion_wxyz"], dtype=float)
            if (
                quat.shape != (4,)
                or not np.isfinite(quat).all()
                or not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3)
            ):
                raise RuntimeError("Invalid base orientation")
            if self.orientation is None:
                self.orientation = quat.copy()
            angle = 2 * np.arccos(
                np.clip(abs(np.dot(quat, self.orientation)), 0.0, 1.0)
            )
            if angle > self.c.get("fixture_rotation_limit_rad", 0.05):
                raise RuntimeError("Torso fixture moved")
        q, dq = np.array(state["q"]), np.array(state["dq"])
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError("Nonfinite measured state")
        if (
            np.any(q < self.c["q_min"])
            or np.any(q > self.c["q_max"])
            or np.any(np.abs(dq) > self.c["velocity_limit"])
        ):
            raise RuntimeError("Measured motion limit")
        for k in COMMAND_FIELDS:
            if np.shape(command[k]) != q.shape or not np.isfinite(command[k]).all():
                raise RuntimeError("Invalid command packet")
        if np.any(command["q_des"] < self.c["q_min"]) or np.any(
            command["q_des"] > self.c["q_max"]
        ):
            raise RuntimeError("Command position limit")
        if np.any(np.abs(command["tau_ff"]) > self.c["ff_limit"]):
            raise RuntimeError("Feedforward limit")
        if (
            not np.allclose(command["kp"], self.c["kp"])
            or not np.allclose(command["kd"], self.c["kd"])
            or not np.allclose(command["dq_des"], 0)
        ):
            raise RuntimeError("Deployment gain/desired-velocity mismatch")
        torque = (
            command["kp"] * (command["q_des"] - q)
            + command["kd"] * (command["dq_des"] - dq)
            + command["tau_ff"]
        )
        if np.any(np.abs(torque) > self.c["effort_limit"]):
            raise RuntimeError("Predicted PD+FF effort limit")


def hardware_authorization(enabled, robot_id, fixture_confirmed, interface, estop_file):
    if (
        not enabled
        or not fixture_confirmed
        or not interface
        or not robot_id
        or robot_id.lower() in ("unknown", "synthetic", "go2")
        or not estop_file
    ):
        raise ValueError(
            "Hardware requires --enable-hardware, individual --robot-id, --fixture-confirmed, --interface and --estop-file"
        )
    if Path(estop_file).exists():
        raise ValueError("Emergency stop file already exists")


def collect_hardware(
    c,
    meta,
    out,
    interface,
    estop_file,
    selected=None,
    kind="chirp",
    feedforward=0.0,
    *,
    enabled=False,
    fixture_confirmed=False,
):
    hardware_authorization(
        enabled, meta["robot_id"], fixture_confirmed, interface, estop_file
    )
    from .adapters.go2_transport import Go2Transport

    out = Path(out)
    if out.exists() or out.with_suffix(".journal.jsonl").exists():
        raise ValueError("Collection output already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    journal = out.with_suffix(".journal.jsonl").open("x")
    journal.write(json.dumps(dict(type="metadata", **meta)) + "\n")
    journal.flush()
    states = []
    commands = []
    lock = threading.Lock()
    failure = []
    guard = SafetyGuard(c)

    def log(kind, packet):
        with lock:
            journal.write(json.dumps(dict(type=kind, **packet), allow_nan=False) + "\n")
            journal.flush()
            if kind in ("state", "command"):
                (states if kind == "state" else commands).append(packet)

    transport = None
    thread = None
    try:
        transport = Go2Transport(
            c,
            interface,
            lambda packet: log("state", packet),
            on_stop=lambda packet: log("stop_command", packet),
        )
        deadline = time.monotonic() + 5
        while not states:
            if time.monotonic() > deadline:
                raise RuntimeError("No Go2 state within 5 seconds")
            time.sleep(0.005)
        initial = np.array(states[-1]["q"])
        trajectory = Excitation(c, initial, selected, kind, feedforward)
        processor = CommandProcessor(c, initial)
        current = processor.update(initial, np.zeros_like(initial))
        updated = time.monotonic()
        update_seq = 0

        # Publisher guards state/command freshness even when main loop stalls.
        def publish():
            seq = 0
            deadline = time.monotonic()
            try:
                while not guard.stopped.is_set():
                    with lock:
                        cmd = {k: v.copy() for k, v in current.items()}
                        stamp = updated
                        source_seq = update_seq
                        state = states[-1]
                    now = time.monotonic()
                    guard.check(
                        now,
                        state,
                        stamp,
                        cmd,
                        transport.estop or Path(estop_file).exists(),
                    )
                    actual = transport.publish(cmd)
                    log(
                        "command",
                        dict(
                            t=actual.pop("t"),
                            seq=seq,
                            update_seq=source_seq,
                            update_t=stamp,
                            **actual,
                        ),
                    )
                    seq += 1
                    deadline += c["timing"]["publish_dt"]
                    now = time.monotonic()
                    if now > deadline:
                        transport.diagnostics["missed_publication_slots"] += (
                            int((now - deadline) / c["timing"]["publish_dt"]) + 1
                        )
                        deadline = now + c["timing"]["publish_dt"]
                    time.sleep(max(0, deadline - now))
            except BaseException as exc:
                failure.append(str(exc))
                guard.stopped.set()
            finally:
                transport.stop()

        thread = threading.Thread(target=publish, daemon=True)
        thread.start()
        # Continuous hold prehistory, with fresh command producer heartbeats.
        pre = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"]) + 0.02
        start = time.monotonic() + pre
        deadline = time.monotonic()
        while (
            time.monotonic() < start + trajectory.duration
            and not guard.stopped.is_set()
        ):
            now = time.monotonic()
            cmd = processor.update(*trajectory.at(max(0, now - start)))
            with lock:
                current = cmd
                updated = now
                update_seq += 1
            deadline += c["timing"]["command_dt"]
            time.sleep(max(0, deadline - time.monotonic()))
    except BaseException as exc:
        failure.append(str(exc))
    finally:
        guard.stopped.set()
        if thread is not None:
            thread.join(timeout=2)
        if transport is not None:
            try:
                transport.stop()
            finally:
                transport.close()
        journal.close()
    if failure:
        raise RuntimeError(
            f"Collection aborted: {failure}; partial evidence retained in journal, not a fit-ready recording"
        )
    if not commands:
        raise RuntimeError("No command publications recorded; journal retained")
    # Only score states with a complete logged command history. Never shift clocks.
    max_delay = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"])
    states = [
        s for s in states if commands[0]["t"] + max_delay <= s["t"] <= commands[-1]["t"]
    ]
    a = {k: np.array([p[k] for p in commands]) for k in COMMAND_FIELDS}
    a.update(
        command_t=np.array([p["t"] for p in commands]),
        command_seq=np.array([p["seq"] for p in commands]),
        command_update_seq=np.array([p["update_seq"] for p in commands]),
        command_update_t=np.array([p["update_t"] for p in commands]),
        command_write_end_t=np.array([p["write_end_t"] for p in commands]),
    )
    a.update(
        state_t=np.array([p["t"] for p in states]),
        state_seq=np.array([p["seq"] for p in states]),
        q=np.array([p["q"] for p in states]),
        dq=np.array([p["dq"] for p in states]),
    )
    for key in (
        "source_tick",
        "base_quaternion_wxyz",
        "base_gyro",
        "base_accel",
        "temperature",
        "voltage",
        "tau_est",
    ):
        if states and all(key in s for s in states):
            a[key] = np.array([s[key] for s in states])
    if len(states) < 2:
        raise RuntimeError("Insufficient state history; journal retained")
    meta = dict(
        meta,
        fixed_base_quaternion_wxyz=states[0]["base_quaternion_wxyz"],
        journal=str(out.with_suffix(".journal.jsonl")),
        transport_diagnostics=transport.diagnostics,
    )
    r = Recording(meta, a)
    meta["dropped_samples"] = r.dropped()
    r.validate(c).save(out)
    return r
