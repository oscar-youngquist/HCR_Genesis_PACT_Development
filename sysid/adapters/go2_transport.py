"""Narrow Unitree SDK2 DDS adapter, matching the inspected Go2 deployment path.

Same LowCmd/LowState, rt/lowcmd and rt/lowstate, PMSM mode and CRC. No policy,
controller state machine, or automatic service switching is imported. Canonical
joint coordinates: q = sign * (motor_q - offset). Torque uses the same sign.
"""
import threading
import time
import numpy as np


class Go2Transport:
    def __init__(self, c, interface, on_state, on_stop=None):
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.c, self.on_state = c, on_state
        self.on_stop = on_stop
        self.ids = c["motor_ids"]
        self.sign = np.array(c["sign"])
        self.offset = np.array(c["offset"])
        self.lock = threading.Lock()
        self.estop = False
        self.seq = 0
        self.last_tick = None
        self.diagnostics = dict(
            duplicate_states=0,
            source_tick_gap_ms=0,
            publication_failures=0,
            missed_publication_slots=0,
            out_of_order_states=0,
        )
        self.cmd = unitree_go_msg_dds__LowCmd_()
        self.crc = CRC()
        if max(self.ids) >= len(self.cmd.motor_cmd):
            raise ValueError("Motor mapping exceeds Go2 transport capacity")
        self.cmd.head = [0xFE, 0xEF]
        self.cmd.level_flag = 0xFF
        self.cmd.gpio = 0
        for motor in self.cmd.motor_cmd:
            motor.mode = c["transport"]["motor_mode"]
            motor.q = 2.146e9
            motor.dq = 16000.0
            motor.kp = 0.0
            motor.kd = 0.0
            motor.tau = 0.0
        ChannelFactoryInitialize(0, interface)
        self.publisher = ChannelPublisher(c["transport"]["command_topic"], LowCmd_)
        self.publisher.Init()
        self.subscriber = ChannelSubscriber(c["transport"]["state_topic"], LowState_)
        self.subscriber.Init(self._state, 10)

    def _state(self, msg):
        try:
            now = time.monotonic()
            tick = int(msg.tick)
            # Decode select button immediately, including duplicate state frames.
            buttons = int.from_bytes(bytes(msg.wireless_remote[2:4]), "little")
            self.estop |= bool(buttons & self.c["transport"]["estop_button_mask"])
            if tick == self.last_tick:
                self.diagnostics["duplicate_states"] += 1
                return
            if self.last_tick is not None:
                delta = (tick - self.last_tick) % (2**32)
                if delta >= 2**31:
                    self.diagnostics["out_of_order_states"] += 1
                    self.estop = True
                    return
                self.diagnostics["source_tick_gap_ms"] += max(
                    0, delta - 2
                )  # Go2 tick milliseconds, nominal 500 Hz
            self.last_tick = tick
            motors = [msg.motor_state[i] for i in self.ids]
            packet = dict(
                t=now,
                seq=self.seq,
                source_tick=tick,
                q=(
                    self.sign * (np.array([m.q for m in motors]) - self.offset)
                ).tolist(),
                dq=(self.sign * np.array([m.dq for m in motors])).tolist(),
                tau_est=(self.sign * np.array([m.tau_est for m in motors])).tolist(),
                temperature=[m.temperature for m in motors],
                base_quaternion_wxyz=list(msg.imu_state.quaternion),
                base_gyro=list(msg.imu_state.gyroscope),
                base_accel=list(msg.imu_state.accelerometer),
            )
            if hasattr(msg, "power_v"):
                packet["voltage"] = float(msg.power_v)
            self.seq += 1
            self.on_state(packet)
        except BaseException:
            self.estop = (
                True  # Callback/logging failure must stop the independent publisher.
            )

    def publish(self, command):
        with self.lock:
            if self.estop:
                raise RuntimeError("Transport emergency stop latched")
            for j, i in enumerate(self.ids):
                motor = self.cmd.motor_cmd[i]
                # float32 conversion occurs before logging: these are the actual
                # payload fields after mapping/processing, in canonical units.
                motor.q = float(
                    np.float32(self.sign[j] * command["q_des"][j] + self.offset[j])
                )
                motor.dq = float(np.float32(self.sign[j] * command["dq_des"][j]))
                motor.kp = float(np.float32(command["kp"][j]))
                motor.kd = float(np.float32(command["kd"][j]))
                motor.tau = float(np.float32(self.sign[j] * command["tau_ff"][j]))
            self.cmd.crc = self.crc.Crc(self.cmd)
            stamp = time.monotonic()
            if self.publisher.Write(self.cmd) is False:
                self.diagnostics["publication_failures"] += 1
                raise RuntimeError("DDS publication rejected")
            motors = [self.cmd.motor_cmd[i] for i in self.ids]
            return dict(
                t=stamp,
                write_end_t=time.monotonic(),
                q_des=(
                    self.sign * (np.array([m.q for m in motors]) - self.offset)
                ).tolist(),
                dq_des=(self.sign * np.array([m.dq for m in motors])).tolist(),
                kp=[m.kp for m in motors],
                kd=[m.kd for m in motors],
                tau_ff=(self.sign * np.array([m.tau for m in motors])).tolist(),
            )

    def stop(self):
        # Latched zero-effort stop on rigidly fixed torso. A physical power-cut
        # remains necessary: Python/DDS cannot guarantee a stop during OS failure.
        self.estop = True  # Latch before waiting for any outstanding DDS write.
        with self.lock:
            for motor in self.cmd.motor_cmd:
                motor.q = 2.146e9
                motor.dq = 16000.0
                motor.kp = 0.0
                motor.kd = 0.0
                motor.tau = 0.0
            self.cmd.crc = self.crc.Crc(self.cmd)
            for _ in range(3):
                stamp = time.monotonic()
                accepted = self.publisher.Write(self.cmd) is not False
                if self.on_stop is not None:
                    self.on_stop(
                        dict(
                            t=stamp,
                            accepted=accepted,
                            mode="zero_effort_stop",
                            motor_ids=self.ids,
                            q_des=[self.cmd.motor_cmd[i].q for i in self.ids],
                            dq_des=[self.cmd.motor_cmd[i].dq for i in self.ids],
                            kp=[0.0] * len(self.ids),
                            kd=[0.0] * len(self.ids),
                            tau_ff=[0.0] * len(self.ids),
                            coordinates="raw motor; stop sentinels",
                        )
                    )

    def close(self):
        self.subscriber.Close()
        self.publisher.Close()
