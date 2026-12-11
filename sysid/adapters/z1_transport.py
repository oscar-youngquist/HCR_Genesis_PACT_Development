"""Z1 controller SDK UDP client, not the B1 or motor-level UDP protocol.

Wire layout: Unitree z1_sdk f1af2b4 message/arm_common.h (packed LE).
See docs/z1_sysid.rst for controller gain units and unobservable firmware timing.
The stock Python binding lacks gains and receive freshness, so encode the same
SDK packets directly. No policy, inverse dynamics or gravity FF is added here.
"""
import ipaddress
import socket
import struct
import threading
import time

import numpy as np

from .b1_transport import check_route

SDK_REVISION = "f1af2b42f2a39a5010946e049ad3fe324e2e6f06"
CONTROLLER_REVISION = "639bb773bd11b0e8495faf40eadc9e8eb8bc8400"
JOINTS = ("z1_waist", "z1_shoulder", "z1_elbow", "z1_wrist_angle",
          "z1_forearm_roll", "z1_wrist_rotate")
PASSIVE, LOWCMD = 1, 16
HEADER = struct.Struct("<2si?")
STATE_HEADER = struct.Struct("<2si")
JOINT_STATE = struct.Struct("<4fbBBbBB")
MAGIC = b"\xfe\xff"
SEND_SIZE, RECEIVE_SIZE = 147, 208


def validate_contract(c):
    t = c["transport"]
    if c["robot_type"] != "Z1" or t.get("kind") != "unitree_z1_controller_sdk":
        raise ValueError("Z1 requires its own controller SDK contract, not B1 UDP")
    if t.get("sdk_revision") != SDK_REVISION:
        raise ValueError("Unsupported Z1 SDK wire revision")
    if t.get("controller_revision") != CONTROLLER_REVISION:
        raise ValueError("Unsupported Z1 controller contract")
    if len(c["joint_names"]) != 6 or set(c["joint_names"]) != set(JOINTS):
        raise ValueError("Z1 contract requires six arm joints (gripper held, not fit)")
    if c["motor_ids"] != [JOINTS.index(j) for j in c["joint_names"]]:
        raise ValueError("Z1 motor IDs must follow SDK joint1..joint6 ordering")
    if t.get("gain_units") != "legacy_25.6_0.0128":
        raise ValueError("Only the documented legacy Z1 controller gain convention is supported")
    ipaddress.IPv4Address(t["target_ip"])
    for key in ("local_port", "target_port"):
        if type(t[key]) is not int or not 1 <= t[key] <= 65535:
            raise ValueError(f"Invalid Z1 {key}")
    if t["target_port"] == 8881:
        raise ValueError("Use the controller SDK port, NOT the arm motor port 8881")
    for key in ("startup_timeout_s", "temperature_limit_c", "gripper_tolerance_rad"):
        if not np.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"Invalid Z1 {key}")
    # The replay asset contains the attached gripper fixed at zero. Moving or
    # gripping a payload requires a different inertial contract, not a fit alias.
    if t.get("gripper_position") != 0.0:
        raise ValueError("The fixed-gripper replay model requires gripper_position=0")
    for key in ("gripper_kp", "gripper_kd"):
        if not np.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"Invalid Z1 {key}")


def encode_command(c, command, state=LOWCMD, zero=False):
    """Return wire bytes AND the float32-roundtripped SI command used for fitting."""
    packet = np.zeros((7, 5), dtype="<f4")  # torque, velocity, angle, KP, KW
    ids = c["motor_ids"]
    sign, offset = np.asarray(c["sign"]), np.asarray(c["offset"])
    if not zero:
        values = {k: np.asarray(command[k], dtype=float)
                  for k in ("q_des", "dq_des", "kp", "kd", "tau_ff")}
        if any(v.shape != (6,) or not np.isfinite(v).all() for v in values.values()):
            raise ValueError("Invalid Z1 command")
        if np.any(values["kp"] < 0) or np.any(values["kd"] < 0):
            raise ValueError("Negative Z1 gains")
        packet[ids, 0] = sign * values["tau_ff"]
        packet[ids, 1] = sign * values["dq_des"]
        packet[ids, 2] = sign * values["q_des"] + offset
        packet[ids, 3] = values["kp"] / 25.6
        packet[ids, 4] = values["kd"] / 0.0128
        t = c["transport"]
        packet[6] = (0, 0, t["gripper_position"], t["gripper_kp"] / 25.6,
                     t["gripper_kd"] / 0.0128)
    if not np.isfinite(packet).all():
        raise ValueError("Z1 command overflows float32")
    wire = HEADER.pack(MAGIC, state, False) + packet.tobytes()
    p = packet[ids].astype(float)
    actual = dict(q_des=(sign * (p[:, 2] - offset)).tolist(),
                  dq_des=(sign * p[:, 1]).tolist(), tau_ff=(sign * p[:, 0]).tolist(),
                  kp=(p[:, 3] * 25.6).tolist(), kd=(p[:, 4] * 0.0128).tolist(),
                  gripper_command_native=packet[6].tolist(), fsm_state=state)
    return wire, actual


def decode_state(c, data, stamp, seq):
    if len(data) != RECEIVE_SIZE:
        raise ValueError(f"Z1 state length {len(data)} != {RECEIVE_SIZE}")
    header, mode = STATE_HEADER.unpack_from(data)
    if header != MAGIC or not 0 <= mode <= LOWCMD:
        raise ValueError("Invalid Z1 state header/mode")
    motors = np.asarray([JOINT_STATE.unpack_from(data, 6 + i * 22) for i in range(7)])
    posture = struct.unpack_from("<6d", data, 160)
    if not np.isfinite(motors).all() or not np.isfinite(posture).all():
        raise ValueError("Nonfinite Z1 telemetry")
    errors = motors[:, [5, 8]].astype(int)
    connections = motors[:, [6, 9]].astype(int) >> 6
    if np.any(errors & ~0x40) or np.any(connections):
        raise RuntimeError(f"Z1 motor fault/disconnection/CRC error: "
                           f"errors={errors.tolist()}, connections={connections.tolist()}")
    temperatures = motors[:, [4, 7]].max(axis=1)
    if np.any(temperatures > c["transport"]["temperature_limit_c"]):
        raise RuntimeError("Z1 motor overtemperature")
    if abs(motors[6, 3] - c["transport"]["gripper_position"]) > c["transport"]["gripper_tolerance_rad"]:
        raise RuntimeError("Z1 gripper moved outside fixed-model tolerance")
    m = motors[c["motor_ids"]]
    sign, offset = np.asarray(c["sign"]), np.asarray(c["offset"])
    return dict(t=stamp, seq=seq, fsm_state=mode,
                q=(sign * (m[:, 3] - offset)).tolist(), dq=(sign * m[:, 1]).tolist(),
                tau_est=(sign * m[:, 0]).tolist(),
                temperature=temperatures[c["motor_ids"]].tolist(),
                gripper_q=float(motors[6, 3]), gripper_dq=float(motors[6, 1]),
                gripper_tau_est=float(motors[6, 0]))


class Z1Transport:
    def __init__(self, c, interface, on_state, on_stop=None):
        validate_contract(c)
        check_route(interface, c["transport"]["target_ip"])
        self.c, self.on_state, self.on_stop = c, on_state, on_stop
        self.lock, self.closed = threading.Lock(), threading.Event()
        self.estop, self.seq = False, 0
        self.diagnostics = dict(publication_failures=0, missed_publication_slots=0,
                                receiver_error=None, source_timestamp_available=False,
                                timestamp_semantics="host receipt of SDK datagram; controller may repeat motor samples")
        t = c["transport"]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        connected = False
        try:
            # Exclusive bind; connected UDP rejects datagrams from other peers.
            self.sock.bind(("0.0.0.0", t["local_port"]))
            self.sock.connect((t["target_ip"], t["target_port"]))
            connected = True
            self.sock.settimeout(min(c["timing"]["publish_dt"], 0.01))
            for mode in (PASSIVE, LOWCMD):
                self._enter(mode)
        except BaseException:
            try:
                if connected:
                    self.stop()
            except OSError:
                pass  # Keep the original connection/handshake failure.
            finally:
                self.sock.close()
            raise
        self.receiver = threading.Thread(target=self._receive, daemon=True, name="z1-sysid-rx")
        self.receiver.start()

    def _send(self, wire):
        try:
            if self.sock.send(wire) != SEND_SIZE:
                raise OSError("Short Z1 datagram send")
        except OSError:
            self.diagnostics["publication_failures"] += 1
            self.estop = True
            raise

    def _recv(self):
        # Timeout never creates a new state. There is no firmware sequence in
        # this SDK, so identical packets cannot safely be discarded at rest.
        data = self.sock.recv(RECEIVE_SIZE + 1)
        packet = decode_state(self.c, data, time.monotonic(), self.seq)
        self.seq += 1
        return packet

    def _zero(self, mode, label):
        wire, actual = encode_command(self.c, None, state=mode, zero=True)
        stamp = time.monotonic()
        self._send(wire)
        if self.on_stop:
            self.on_stop(dict(actual, t=stamp, write_end_t=time.monotonic(), mode=label,
                              accepted=True, coordinates="canonical arm; native gripper"))

    def _enter(self, mode):
        deadline = time.monotonic() + self.c["transport"]["startup_timeout_s"]
        while time.monotonic() < deadline:
            self._zero(mode, "startup_zero_effort")
            try:
                packet = self._recv()
            except socket.timeout:
                continue
            if packet["fsm_state"] == mode:
                if mode == LOWCMD:
                    self.on_state(packet)
                return
        raise RuntimeError(f"Z1 controller did not acknowledge FSM state {mode}")

    def _receive(self):
        try:
            while not self.closed.is_set() and not self.estop:
                try:
                    packet = self._recv()
                except socket.timeout:
                    continue
                if packet["fsm_state"] != LOWCMD:
                    raise RuntimeError("Z1 controller left LOWCMD")
                self.on_state(packet)
        except BaseException as error:
            if not self.closed.is_set():
                self.diagnostics["receiver_error"] = f"{type(error).__name__}: {error}"
                self.estop = True

    def publish(self, command):
        with self.lock:
            if self.estop or self.closed.is_set():
                raise RuntimeError("Z1 transport emergency stop latched")
            wire, actual = encode_command(self.c, command)
            stamp = time.monotonic()
            self._send(wire)
            return dict(actual, t=stamp, write_end_t=time.monotonic())

    def stop(self):
        self.estop = True
        with self.lock:
            # Zero LOWCMD first, then controller PASSIVE. PASSIVE may supply
            # damping: it is NOT an active gravity-support or holding controller.
            self._zero(LOWCMD, "zero_effort_stop")
            for _ in range(3):
                self._zero(PASSIVE, "passive_stop")

    def close(self):
        self.estop = True
        self.closed.set()
        self.sock.close()
        if hasattr(self, "receiver"):
            self.receiver.join(timeout=1)
