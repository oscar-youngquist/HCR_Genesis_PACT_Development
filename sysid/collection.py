"""Standalone collection; dry-run is the default and never opens DDS.

Hardware execution is implemented but must be explicitly enabled at the CLI.
The independent watchdog and publisher check safety without waiting on disk writes.
"""
from pathlib import Path
import json
import math
import gc
import threading
import queue
import time
import numpy as np
from .config import digest, compatibility, gains, gain_profile, check_position, measured_position_limits
from .protocol import trial_config
from copy import deepcopy
from .data import Recording, COMMAND_FIELDS
from .trajectory import Excitation, CommandProcessor


def metadata(c, robot_id, session_id, trial_id, source, condition):
    if not all((robot_id, session_id, trial_id, condition)):
        raise ValueError("Robot/session/trial/condition identity required")
    return dict(
        schema_version=3,
        gain_profile=gain_profile(c),
        expected_gains={k: v.tolist() for k, v in gains(c).items()},
        compatibility=compatibility(c),
        compatibility_hash=digest(compatibility(c)),
        config_hash=digest(c),
        config=deepcopy(c),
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
        timestamp_semantics="state: host receipt; command: before successful transport send; not firmware execution time",
        timing=c["timing"],
        filter_history="initialized from measured q; logged targets already filtered",
        dropped_samples={},
        notes="In-air fixture only; no ground-contact validation",
    )


def bind_trial(c, meta, trial):
    """Resolve a declared controller profile before processing or safety checks.

    Each trial embeds its own full immutable configuration; compatibility omits
    gain selection, but recording validation verifies these known gains exactly.
    """
    c = trial_config(c, trial or {})
    return c, dict(
        meta,
        config=deepcopy(c),
        config_hash=digest(c),
        compatibility=compatibility(c),
        compatibility_hash=digest(compatibility(c)),
        gain_profile=gain_profile(c),
        expected_gains={k: v.tolist() for k, v in gains(c).items()},
    )


def dry_run(c, meta, selected=None, kind="chirp", feedforward=0.0, trial=None):
    """Kinematic command/recording fixture, explicitly NOT a robot simulator."""
    c, meta = bind_trial(c, meta, trial)
    trajectory = Excitation(c, c["home"], selected, kind, feedforward, trial)
    meta = dict(
        meta,
        trial_spec=trajectory.spec,
        excitation_mode=trajectory.spec["excitation_mode"],
    )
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
        # The validated robot contract is immutable during a session. Resolve
        # registry gains and broadcast arrays once, not twice per 500 Hz check.
        self.profile_gains = {name: gains(c, name) for name in c["gain_profiles"]}
        self.gain_tolerance = {
            name: {k: 1e-8 + 1e-5 * np.abs(v) for k, v in values.items()}
            for name, values in self.profile_gains.items()
        }
        self.measured_lo, self.measured_hi = measured_position_limits(c)
        self.limits = {
            k: np.asarray(c[k]) for k in
            ("q_min", "q_max", "velocity_limit", "ff_limit", "effort_limit")
        }

    def check(self, now, state, updated, command, estop=False, profile=None):
        if estop:
            self.stopped.set()
        if self.stopped.is_set():
            raise RuntimeError("Emergency stop latched")
        if now - state["t"] > self.c["timing"]["state_timeout"] or state["t"] > now:
            raise RuntimeError(
                f"Stale/invalid state timestamp: age={now - state['t']:.6f}s, "
                f"limit={self.c['timing']['state_timeout']:.6f}s"
            )
        if now - updated > self.c["timing"]["command_timeout"] or updated > now:
            raise RuntimeError(
                f"Stale/invalid command timestamp: age={now - updated:.6f}s, "
                f"limit={self.c['timing']['command_timeout']:.6f}s"
            )
        if "base_quaternion_wxyz" in state:
            quat = np.asarray(state["base_quaternion_wxyz"], dtype=float)
            if (
                quat.shape != (4,)
                or not np.isfinite(quat).all()
                or abs(np.linalg.norm(quat) - 1.0) > 1e-3 + 1e-5
            ):
                raise RuntimeError("Invalid base orientation")
            if self.orientation is None:
                self.orientation = quat.copy()
            angle = 2 * math.acos(min(1.0, abs(float(np.dot(quat, self.orientation)))))
            if angle > self.c.get("fixture_rotation_limit_rad", 0.05):
                raise RuntimeError("Torso fixture moved")
        q, dq = np.array(state["q"]), np.array(state["dq"])
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError("Nonfinite measured state")
        if q.shape != self.limits["q_min"].shape or dq.shape != q.shape:
            raise RuntimeError("Invalid measured joint dimensions")
        if np.any(q < self.measured_lo) or np.any(q > self.measured_hi):
            try:
                check_position(self.c, q, "Measured motion limit (hardware position)",
                               measured=True)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
        if np.any(np.abs(dq) > self.limits["velocity_limit"]):
            bad = np.flatnonzero(np.abs(dq) > self.limits["velocity_limit"])
            detail = "; ".join(
                f"{self.c['joint_names'][i]} dq={dq[i]:.6f} rad/s, "
                f"limit={self.limits['velocity_limit'][i]:.6f} rad/s" for i in bad
            )
            raise RuntimeError(f"Measured motion limit (velocity): {detail}")
        for k in COMMAND_FIELDS:
            if np.shape(command[k]) != q.shape or not np.isfinite(command[k]).all():
                raise RuntimeError("Invalid command packet")
        if np.any(command["q_des"] < self.limits["q_min"]) or np.any(
            command["q_des"] > self.limits["q_max"]
        ):
            raise RuntimeError("Command position limit")
        if np.any(np.abs(command["tau_ff"]) > self.limits["ff_limit"]):
            raise RuntimeError("Feedforward limit")
        name = profile or gain_profile(self.c)
        expected, tolerance = self.profile_gains[name], self.gain_tolerance[name]
        if (
            np.any(np.abs(command["kp"] - expected["kp"]) > tolerance["kp"])
            or np.any(np.abs(command["kd"] - expected["kd"]) > tolerance["kd"])
            or np.any(np.abs(command["dq_des"]) > 1e-8)
        ):
            raise RuntimeError("Deployment gain/desired-velocity mismatch")
        torque = (
            command["kp"] * (command["q_des"] - q)
            + command["kd"] * (command["dq_des"] - dq)
            + command["tau_ff"]
        )
        if np.any(np.abs(torque) > self.limits["effort_limit"]):
            raise RuntimeError("Predicted PD+FF effort limit")


def hardware_authorization(enabled, robot_id, fixture_confirmed, interface, estop_file):
    if (
        not enabled
        or not fixture_confirmed
        or not interface
        or not robot_id
        or robot_id.lower() in ("unknown", "synthetic", "go2", "b1", "z1", "b1z1")
        or not estop_file
    ):
        raise ValueError(
            "Hardware requires --enable-hardware, individual --robot-id, --fixture-confirmed, --interface and --estop-file"
        )
    if Path(estop_file).exists():
        raise ValueError("Emergency stop file already exists")


class AsyncJournal:
    """Bounded nonblocking handoff; only the daemon writer touches the disk.

    The collector must poll check() from its independent watchdog. A stuck write
    cannot prevent fault latching or stop dispatch. A failed/incomplete journal
    is evidence only: it is NEVER promoted to a fit-ready NPZ.
    """

    def __init__(self, path, on_failure, capacity=2048, timeout=0.1, opener=None):
        if capacity < 1 or timeout <= 0:
            raise ValueError("Invalid asynchronous logging limits")
        self.queue = queue.Queue(maxsize=capacity)
        self.on_failure, self.timeout = on_failure, timeout
        self.failed = threading.Event()
        self.finished = threading.Event()
        self.closing = threading.Event()
        self.pending_since = None
        self.writer_stage = "open"
        self.stage_started = time.monotonic()
        self.packets_written = 0
        self.batches_written = 0
        self.max_batch_packets = 0
        self.max_flush_age_s = 0.0
        self.states, self.commands = [], []
        self.opener = opener or (lambda: Path(path).open("x"))
        self.thread = threading.Thread(
            target=self._write, daemon=True, name="sysid-journal"
        )
        self.thread.start()

    def fail(self, reason):
        if not self.failed.is_set():
            self.failed.set()
            self.on_failure(reason)

    def submit(self, kind, packet):
        if self.failed.is_set() or self.closing.is_set():
            return False
        try:
            # SDK callbacks and command producers relinquish ownership here.
            self.queue.put_nowait((time.monotonic(), kind, deepcopy(packet)))
            return True
        except queue.Full:
            self.fail("Logging queue overflow; trial invalid")
            return False

    def check(self):
        now = time.monotonic()
        # queue.mutex protects only its deque, never any filesystem operation.
        with self.queue.mutex:
            oldest = self.queue.queue[0][0] if self.queue.queue else None
            queued = len(self.queue.queue)
        stamps = [t for t in (oldest, self.pending_since) if t is not None]
        if stamps and now - min(stamps) > self.timeout:
            self.fail(
                f"Logging blocked beyond write timeout: age={now - min(stamps):.6f}s, "
                f"limit={self.timeout:.6f}s, queued={queued}, "
                f"stage={self.writer_stage}, stage_age={now - self.stage_started:.6f}s, "
                f"written={self.packets_written}; trial invalid"
            )
        return not self.failed.is_set()

    def _write(self):
        def stage(name):
            self.stage_started = time.monotonic()
            self.writer_stage = name

        try:
            with self.opener() as stream:
                while not self.failed.is_set():
                    stage("idle")
                    try:
                        stamp, kind, packet = self.queue.get(timeout=0.01)
                    except queue.Empty:
                        if self.closing.is_set():
                            break
                        continue
                    self.pending_since = stamp
                    # Amortize write/flush syscalls and GIL handoffs. Keep the
                    # oldest packet visible to the watchdog throughout batching,
                    # serialization and disk I/O; never reset its age on dequeue.
                    stage("batch")
                    batch = [(stamp, kind, packet)]
                    deadline = time.monotonic() + min(0.01, self.timeout / 4)
                    while len(batch) < 64 and not self.failed.is_set():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        try:
                            item = (
                                self.queue.get_nowait() if self.closing.is_set()
                                else self.queue.get(timeout=remaining)
                            )
                        except queue.Empty:
                            break
                        batch.append(item)
                    if self.failed.is_set():
                        break
                    stage("serialize")
                    text = "".join(
                        json.dumps(dict(type=kind, **packet), allow_nan=False) + "\n"
                        for _, kind, packet in batch
                    )
                    stage("write")
                    stream.write(text)
                    stage("flush")
                    stream.flush()
                    self.max_flush_age_s = max(
                        self.max_flush_age_s, time.monotonic() - stamp
                    )
                    self.batches_written += 1
                    self.packets_written += len(batch)
                    self.max_batch_packets = max(self.max_batch_packets, len(batch))
                    for _, kind, packet in batch:
                        if kind == "state":
                            self.states.append(packet)
                        elif kind == "command":
                            self.commands.append(packet)
                    self.pending_since = None
                stage("close")
        except BaseException as exc:
            self.fail(f"Logging failure: {exc}; trial invalid")
        finally:
            stage("finished")
            self.finished.set()

    def close(self, timeout=2.0):
        self.closing.set()
        deadline = time.monotonic() + timeout
        while not self.finished.wait(0.01):
            self.check()
            if self.failed.is_set() or time.monotonic() >= deadline:
                self.fail("Logging drain timeout; trial invalid")
                return False
        return not self.failed.is_set()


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
    trial=None,
    session_trials=None,
):
    hardware_authorization(
        enabled, meta["robot_id"], fixture_confirmed, interface, estop_file
    )
    c, meta = bind_trial(c, meta, trial)
    from .adapters import create_transport, validate_adapter

    validate_adapter(c)  # Reject unknown adapters before opening transport.
    Excitation(c, c["home"], selected, kind, feedforward, trial)  # Preflight.
    out = Path(out)
    if out.exists() or out.with_suffix(".journal.jsonl").exists():
        raise ValueError("Collection output already exists")
    # A complete session uses one DDS publisher/watchdog and keeps PD enabled
    # between trials. Only normal session completion or a fault sends passive stop.
    jobs = session_trials or [(c, meta, trial, out)]
    prepared = []
    for tc, tm, spec, destination in jobs:
        tc, tm = bind_trial(tc, tm, spec)
        if compatibility(tc) != compatibility(c) or (
            tm["robot_id"],
            tm["session_id"],
        ) != (meta["robot_id"], meta["session_id"]):
            raise ValueError("Session trials require one compatible robot/session")
        for key, value in gains(tc).items():
            if not np.array_equal(value, gains(c, gain_profile(tc))[key]):
                raise ValueError("Conflicting session gain declarations")
        destination = Path(destination)
        if destination.exists() or destination.with_suffix(".journal.jsonl").exists():
            raise ValueError("Collection output already exists")
        destination.parent.mkdir(parents=True, exist_ok=True)
        prepared.append(
            (
                tc,
                tm,
                Excitation(tc, tc["home"], selected, kind, feedforward, spec),
                destination,
            )
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    guard = SafetyGuard(c)
    failure = []
    lock = threading.Lock()  # Only small in-memory snapshots, never I/O.
    latest = None
    current = None
    current_profile = gain_profile(c)
    current_trial = 0
    completed = []
    transport = None
    publisher = watchdog = None
    stop_thread = None
    stop_lock = threading.Lock()
    normal_shutdown = threading.Event()
    updated = published = time.monotonic()
    update_seq = 0

    def request_stop():
        nonlocal stop_thread
        # Stop dispatch is independent of disk and of a blocked DDS publication.
        # A blocked transport/OS cannot guarantee physical shutdown; the fixture
        # and physical power cut remain mandatory. Never wait on that lock here.
        with stop_lock:
            if transport is not None and stop_thread is None:

                def stop():
                    try:
                        transport.stop()
                        transport.close()
                    except BaseException as exc:
                        failure.append(f"Transport shutdown failure: {exc}")

                stop_thread = threading.Thread(
                    target=stop, daemon=True, name="sysid-stop"
                )
                stop_thread.start()

    def fail(reason):
        failure.append(str(reason))
        guard.stopped.set()
        request_stop()

    def worker_failed(exc):
        # A worker may already be inside guard.check when successful teardown
        # latches the stop event. That expected cancellation is not a fault.
        # Real faults (including transport errors) must still invalidate data.
        if normal_shutdown.is_set() and str(exc) == "Emergency stop latched":
            return
        fail(exc)

    logging = c.get("logging", {})
    journal = AsyncJournal(
        out.with_suffix(".journal.jsonl"),
        fail,
        logging.get("queue_capacity", 2048),
        logging.get("write_timeout_s", 0.1),
    )
    journal.submit("metadata", dict(meta, fit_ready=False))

    def on_state(packet):
        nonlocal latest
        with lock:
            latest = packet
        journal.submit("state", packet)

    # Cyclic GC scans the growing recording buffers while holding the GIL.
    # Collect before opening DDS, then defer those scans until commands stop.
    # Reference counting still reclaims acyclic temporaries during collection.
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.collect()
        gc.disable()
    try:
        transport = create_transport(
            c,
            interface,
            on_state,
            on_stop=lambda packet: journal.submit("stop_command", packet),
        )
        initial_timeout = c["timing"].get("initial_state_timeout", 5)
        deadline = time.monotonic() + initial_timeout
        while latest is None and not guard.stopped.is_set():
            journal.check()
            if transport.estop or Path(estop_file).exists():
                raise RuntimeError("Emergency stop during initialization")
            if time.monotonic() > deadline:
                raise RuntimeError(f"No transport state within {initial_timeout:g} seconds")
            guard.stopped.wait(0.005)
        if guard.stopped.is_set():
            raise RuntimeError("Collection stopped during initialization")
        measured_initial = np.array(latest["q"])
        # Prepare waveform tables before transport startup; only bind the measured
        # starting target here. The analytic quintic peak speed guards new ramps
        # without blocking the active producer on waveform construction.
        for tc, tm, trajectory, destination in prepared:
            trajectory.bind_initial(measured_initial)
        initial = prepared[0][2].initial
        # Include any correction from measured position in the first slew check.
        processor = CommandProcessor(c, measured_initial)
        current = processor.update(initial, np.zeros_like(initial))
        updated = published = time.monotonic()

        def watch():
            try:
                while not guard.stopped.wait(min(c["timing"]["publish_dt"], 0.005)):
                    with lock:
                        cmd, state, stamp, last_pub, profile = (
                            current,
                            latest,
                            updated,
                            published,
                            current_profile,
                        )
                    now = time.monotonic()
                    journal.check()
                    guard.check(
                        now,
                        state,
                        stamp,
                        cmd,
                        transport.estop or Path(estop_file).exists(),
                        profile=profile,
                    )
                    if now - last_pub > c["timing"]["command_timeout"]:
                        raise RuntimeError(
                            f"Stalled transport publication: age={now - last_pub:.6f}s, "
                            f"limit={c['timing']['command_timeout']:.6f}s"
                        )
            except BaseException as exc:
                worker_failed(exc)

        def publish():
            nonlocal published
            seq, deadline = 0, time.monotonic()
            try:
                while not guard.stopped.is_set():
                    with lock:
                        cmd, stamp, source_seq, state, profile, trial_index = (
                            current,
                            updated,
                            update_seq,
                            latest,
                            current_profile,
                            current_trial,
                        )
                    guard.check(
                        time.monotonic(),
                        state,
                        stamp,
                        cmd,
                        transport.estop or Path(estop_file).exists(),
                        profile=profile,
                    )
                    actual = transport.publish(cmd)
                    if not journal.submit(
                        "command",
                        dict(
                            seq=seq,
                            update_seq=source_seq,
                            update_t=stamp,
                            trial_index=trial_index,
                            gain_profile=profile,
                            **actual,
                        ),
                    ):
                        break
                    published = time.monotonic()
                    seq += 1
                    deadline += c["timing"]["publish_dt"]
                    now = time.monotonic()
                    if now > deadline:
                        transport.diagnostics["missed_publication_slots"] += (
                            int((now - deadline) / c["timing"]["publish_dt"]) + 1
                        )
                        deadline = now + c["timing"]["publish_dt"]
                    guard.stopped.wait(max(0, deadline - now))
            except BaseException as exc:
                worker_failed(exc)

        watchdog = threading.Thread(target=watch, daemon=True, name="sysid-watchdog")
        publisher = threading.Thread(
            target=publish, daemon=True, name="sysid-publisher"
        )
        watchdog.start()
        publisher.start()
        pre = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"]) + 0.02
        for index, (tc, tm, trajectory, destination) in enumerate(prepared):
            if guard.stopped.is_set():
                break
            tm = dict(
                tm,
                trial_spec=trajectory.spec,
                excitation_mode=trajectory.spec["excitation_mode"],
            )
            journal.submit("trial_spec", dict(metadata=tm, trial_index=index))
            processor = CommandProcessor(tc, current["q_des"])
            # Switch the known profile only at a zero-FF held-position boundary.
            # Gain changes are checked against predicted effort before publishing.
            # The next scored state follows a full new-profile delay prehistory.
            cmd = processor.update(initial, np.zeros_like(initial))
            with lock:
                current, updated = cmd, time.monotonic()
                current_profile, current_trial = gain_profile(tc), index
                update_seq += 1
            start = time.monotonic() + pre
            deadline = time.monotonic()
            # Extra final settling keeps stabilizing PD active before the next
            # profile; no zero-torque gap, SDK reopen or watchdog reset occurs.
            end = start + trajectory.duration
            stance_checked = False
            excitation_start = start + tc["excitation"]["ramp_s"] + trajectory.settle
            while time.monotonic() < end and not guard.stopped.is_set():
                now = time.monotonic()
                if not stance_checked and now >= excitation_start:
                    with lock:
                        state = latest
                    trajectory.check_startup(state["q"])
                    stance_checked = True
                    journal.submit(
                        "startup_complete",
                        dict(t=now, trial_index=index, measured_q=state["q"], target_q=tc["home"],
                             max_home_error_rad=float(np.max(np.abs(
                                 np.asarray(state["q"]) - tc["home"])))),
                    )
                cmd = processor.update(*trajectory.at(max(0, now - start)))
                with lock:
                    current, updated = cmd, now
                    update_seq += 1
                deadline += c["timing"]["command_dt"]
                if deadline < time.monotonic():
                    deadline = time.monotonic() + c["timing"]["command_dt"]
                guard.stopped.wait(max(0, deadline - time.monotonic()))
            completed.append((tc, tm, destination, index))
    except BaseException as exc:
        fail(exc)
    finally:
        try:
            if len(completed) == len(prepared) and not failure and not guard.stopped.is_set():
                normal_shutdown.set()
            guard.stopped.set()
            request_stop()
            for thread in (publisher, watchdog, stop_thread):
                if thread is not None:
                    thread.join(timeout=0.5)
                    if thread.is_alive():
                        failure.append(f"{thread.name} did not stop; trial invalid")
            journal.close(logging.get("drain_timeout_s", 2.0))
        finally:
            if gc_was_enabled:
                gc.enable()
    if failure or journal.failed.is_set():
        raise RuntimeError(
            f"Collection aborted: {failure}; partial journal is NOT fit-ready"
        )
    # Validate every trial before writing any fit-ready output. A failure anywhere
    # in the session invalidates the whole set; the shared journal remains evidence.
    recordings = []
    for tc, tm, destination, index in completed:
        commands = [
            packet for packet in journal.commands if packet["trial_index"] == index
        ]
        if not commands:
            raise RuntimeError("No command publications recorded; journal retained")
        recordings.append(
            record_packets(
                tc,
                dict(tm, logging_diagnostics=dict(
                    packets_written=journal.packets_written,
                    batches_written=journal.batches_written,
                    max_batch_packets=journal.max_batch_packets,
                    max_flush_age_s=journal.max_flush_age_s,
                )),
                journal.states,
                commands,
                out.with_suffix(".journal.jsonl"),
                transport.diagnostics,
            )
        )
    if len(recordings) != len(prepared):
        raise RuntimeError("Incomplete hardware session; journal retained")
    for r, (_, _, destination, _) in zip(recordings, completed):
        r.save(destination)
    return recordings if session_trials is not None else recordings[0]


def record_packets(c, meta, states, commands, journal_path, diagnostics):
    """Segment the actual publication stream; never replace commands with plans."""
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
        "fsm_state",
        "gripper_q",
        "gripper_dq",
        "gripper_tau_est",
    ):
        if states and all(key in s for s in states):
            a[key] = np.array([s[key] for s in states])
    if len(states) < 2:
        raise RuntimeError("Insufficient state history; journal retained")
    orientation = states[0].get("base_quaternion_wxyz")
    if orientation is None and c["transport"]["adapter"] != "z1_sdk_udp":
        raise RuntimeError("Missing measured fixture orientation")
    meta = dict(
        meta,
        # Z1 SDK has no base IMU. Keep fixture geometry explicit, not fabricated telemetry.
        fixed_base_quaternion_wxyz=(orientation if orientation is not None
                                   else c["fixed_base"]["quaternion_wxyz"]),
        fixture_orientation_source="measured" if orientation is not None else "configured_unmeasured",
        journal=str(journal_path),
        transport_diagnostics=diagnostics,
        published_ff_integral_Nm_s=np.sum(
            a["tau_ff"][:-1] * np.diff(a["command_t"])[:, None], axis=0
        ).tolist(),
        logging_status="complete; asynchronous journal drained without fault",
    )
    r = Recording(meta, a)
    meta["dropped_samples"] = r.dropped()
    return r.validate(c)
