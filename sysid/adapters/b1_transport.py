"""B1-only Unitree legged SDK v3.8.3 adapter; not Go2 SDK2 or a Z1 driver.

API inspected at bf3af88f0cb3e61a39a968578ab1a4e78a240b62. SDK owns UDP
packet encoding/CRC. No services are stopped and no policy is imported.
"""
import ipaddress
import json
import re
import socket
import subprocess
import threading
import time

import numpy as np


JOINTS = tuple(f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL")
               for joint in ("hip", "thigh", "calf"))


def validate_contract(c):
    t = c["transport"]
    if c["robot_type"] != "B1" or t.get("kind") != "unitree_legged_sdk":
        raise ValueError("b1_sdk requires a B1/unitree_legged_sdk contract")
    if t.get("sdk_release") != "v3.8.3" or t.get("motor_mode") != 10:
        raise ValueError("B1 requires SDK v3.8.3 and servo motor mode 10")
    if set(c["joint_names"]) != set(JOINTS) or len(c["joint_names"]) != 12:
        raise ValueError("B1 transport requires all 12 leg joints; Z1 needs a separate adapter")
    if c["motor_ids"] != [JOINTS.index(j) for j in c["joint_names"]]:
        raise ValueError("B1 SDK motor IDs must match FR/FL/RR/RL hip/thigh/calf ordering")
    ipaddress.IPv4Address(t["target_ip"])
    for key in ("local_port", "target_port"):
        if type(t[key]) is not int or not 1 <= t[key] <= 65535:
            raise ValueError(f"Invalid B1 {key}")
    if type(t["estop_button_mask"]) is not int or not 0 < t["estop_button_mask"] < 65536:
        raise ValueError("Invalid B1 remote stop mask")


def _route_object(pairs):
    route = dict(pairs)
    if len(route) != len(pairs):
        raise ValueError("Duplicate B1 route field")
    return route


def check_route(interface, target):
    # The SDK constructor has no interface argument. Do not silently pretend it
    # binds to --interface: verify the host's selected route before opening UDP.
    socket.if_nametoindex(interface)
    output = subprocess.check_output(
        ["ip", "-j", "route", "get", target], text=True, timeout=2)
    try:
        routes = json.loads(output, object_pairs_hook=_route_object)
    except json.JSONDecodeError:
        # Bionic iproute2 can accept -j but print an IPv4 route and cache line.
        # Match the entire reply so a second route or stray dev cannot pass.
        match = re.fullmatch(
            re.escape(target) + r"(?: via ([0-9.]+))? dev (\S+)"
            r"(?: src ([0-9.]+))?(?: uid [0-9]+)?(?: cache)?",
            " ".join(output.split()),
        )
        if not match:
            raise ValueError("Malformed B1 route output") from None
        gateway, device, source = match.groups()
        for address in (gateway, source):
            if address:
                ipaddress.IPv4Address(address)
    else:
        if (not isinstance(routes, list) or len(routes) != 1
                or not isinstance(routes[0], dict)
                or routes[0].get("dst", target) != target):
            raise ValueError("Malformed B1 route output")
        device = routes[0].get("dev")
    if device != interface:
        raise ValueError(f"Route to {target} does not use requested interface {interface}")


class B1Transport:
    def __init__(self, c, interface, on_state, on_stop=None):
        validate_contract(c)
        # This SDK ships CPython 3.8 bindings. Fail before opening UDP when the
        # operator has not installed a matching B1 binding/runtime.
        try:
            import robot_interface as sdk
        except ImportError as exc:
            raise RuntimeError("Install B1 SDK v3.8.3 robot_interface for this Python ABI; "
                               "Go1/Go2 bindings are not substitutes") from exc
        if not hasattr(sdk.LeggedType, "B1"):
            raise RuntimeError("robot_interface lacks B1 support")
        check_route(interface, c["transport"]["target_ip"])
        self.c, self.on_state, self.on_stop = c, on_state, on_stop
        self.ids = c["motor_ids"]
        self.sign, self.offset = np.array(c["sign"]), np.array(c["offset"])
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.estop, self.last_tick, self.seq = False, None, 0
        self.diagnostics = dict(duplicate_states=0, out_of_order_states=0,
                                source_tick_gap_us=0, source_tick_unit="us", publication_failures=0,
                                missed_publication_slots=0, receiver_error=None)
        t = c["transport"]
        self.cmd, self.state = sdk.LowCmd(), sdk.LowState()
        if len(self.cmd.motorCmd) < 12 or len(self.state.motorState) < 12:
            raise RuntimeError("B1 SDK packet has insufficient motor slots")
        self.udp = sdk.UDP(0xFF, t["local_port"], t["target_ip"], t["target_port"])
        self.udp.InitCmdData(self.cmd)
        self._zero_effort()
        # Begin the connection with disabled gains/efforts, never an unchecked
        # motion command. Log this separately from the fitted command stream.
        self._send_zero("startup_zero_effort")
        self.receiver = threading.Thread(target=self._receive, daemon=True, name="b1-sysid-rx")
        self.receiver.start()

    def _zero_effort(self):
        for motor in self.cmd.motorCmd:
            motor.mode = self.c["transport"]["motor_mode"]
            motor.q, motor.dq = 1e9, 16000.0
            motor.Kp = motor.Kd = motor.tau = 0.0

    def _send(self):
        # C++ SDK exposes signed status codes; None is accepted for void wrappers.
        for method, args in ((self.udp.SetSend, (self.cmd,)), (self.udp.Send, ())):
            result = method(*args)
            if result is False or (result is not None and result < 0):
                self.diagnostics["publication_failures"] += 1
                self.estop = True
                raise RuntimeError("B1 SDK send rejected")

    def _state(self, msg):
        now, tick = time.monotonic(), int(msg.tick)
        buttons = int.from_bytes(bytes(msg.wirelessRemote[2:4]), "little")
        self.estop |= bool(buttons & self.c["transport"]["estop_button_mask"])
        if self.last_tick is None and tick == 0:
            return  # Unpopulated SDK receive buffer is not a fresh state packet.
        if tick == self.last_tick:
            self.diagnostics["duplicate_states"] += 1
            return
        if self.last_tick is not None:
            delta = (tick - self.last_tick) % 2**32
            if delta >= 2**31:
                self.diagnostics["out_of_order_states"] += 1
                self.estop = True
                return
            # Unlike the Go2 adapter, the B1 v3.8.3 header defines tick in us.
            self.diagnostics["source_tick_gap_us"] += max(
                0, delta - round(self.c["timing"]["publish_dt"] * 1e6))
        self.last_tick = tick
        motors = [msg.motorState[i] for i in self.ids]
        self.on_state(dict(
            t=now, seq=self.seq, source_tick=tick,
            q=(self.sign * (np.array([m.q for m in motors]) - self.offset)).tolist(),
            dq=(self.sign * np.array([m.dq for m in motors])).tolist(),
            tau_est=(self.sign * np.array([m.tauEst for m in motors])).tolist(),
            temperature=[m.temperature for m in motors],
            base_quaternion_wxyz=list(msg.imu.quaternion),
            base_gyro=list(msg.imu.gyroscope), base_accel=list(msg.imu.accelerometer)))
        self.seq += 1

    def _receive(self):
        try:
            while not self.closed.is_set() and not self.estop:
                self.udp.Recv()
                self.udp.GetRecv(self.state)
                self._state(self.state)
                self.closed.wait(self.c["timing"]["publish_dt"] / 2)
        except BaseException as error:
            self.diagnostics["receiver_error"] = f"{type(error).__name__}: {error}"
            self.estop = True

    def publish(self, command):
        with self.lock:
            if self.estop or self.closed.is_set():
                raise RuntimeError("B1 transport emergency stop latched")
            for j, i in enumerate(self.ids):
                m = self.cmd.motorCmd[i]
                m.q = float(np.float32(self.sign[j] * command["q_des"][j] + self.offset[j]))
                m.dq = float(np.float32(self.sign[j] * command["dq_des"][j]))
                m.Kp, m.Kd = float(np.float32(command["kp"][j])), float(np.float32(command["kd"][j]))
                m.tau = float(np.float32(self.sign[j] * command["tau_ff"][j]))
            stamp = time.monotonic()
            self._send()
            motors = [self.cmd.motorCmd[i] for i in self.ids]
            return dict(t=stamp, write_end_t=time.monotonic(),
                        q_des=(self.sign * (np.array([m.q for m in motors]) - self.offset)).tolist(),
                        dq_des=(self.sign * np.array([m.dq for m in motors])).tolist(),
                        kp=[m.Kp for m in motors], kd=[m.Kd for m in motors],
                        tau_ff=(self.sign * np.array([m.tau for m in motors])).tolist())

    def _send_zero(self, mode):
        stamp = time.monotonic()
        self._send()
        if self.on_stop:
            self.on_stop(dict(t=stamp, accepted=True, mode=mode, motor_ids=self.ids,
                              q_des=[1e9] * 12, dq_des=[16000.] * 12,
                              kp=[0.] * 12, kd=[0.] * 12, tau_ff=[0.] * 12,
                              coordinates="raw motor; stop sentinels"))

    def stop(self):
        self.estop = True
        with self.lock:
            self._zero_effort()
            for _ in range(3):
                self._send_zero("zero_effort_stop")

    def close(self):
        self.estop = True
        self.closed.set()
        self.receiver.join(timeout=1.)
        # SDK v3.8.3 has no Close binding. Its destructor owns the socket;
        # a blocked native Recv cannot be made safe by a Python watchdog.
