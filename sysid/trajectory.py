# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified for this repository: configuration-driven bounded trajectories, smooth
# ramps, selected joints, deployment processing. See third_party/pace/NOTICE.
"""PACE linear-chirp phase adapted without robot-specific topology."""
import numpy as np


def smooth(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u * u)


class Excitation:
    def __init__(self, c, initial, selected=None, kind="chirp", feedforward=0.0):
        self.c, self.initial, self.kind = c, np.asarray(initial), kind
        self.selected = c["joint_names"] if selected is None else selected
        if not self.selected or not set(self.selected) <= set(c["joint_names"]):
            raise ValueError("Unknown/empty selected joints")
        if kind not in ("sine", "chirp") or not 0 <= feedforward <= 1:
            raise ValueError("Invalid excitation or feedforward fraction")
        self.ff = feedforward
        self.mask = np.array([n in self.selected for n in c["joint_names"]])
        self.duration = c["excitation"]["duration"] + 2 * c["excitation"]["ramp_s"]
        # Validate the complete sampled trajectory before opening any transport.
        ts = np.arange(
            0, self.duration + c["timing"]["command_dt"], c["timing"]["command_dt"]
        )
        qs = np.array([self.at(t)[0] for t in ts])
        if np.any(qs < c["q_min"]) or np.any(qs > c["q_max"]):
            raise ValueError("Trajectory leaves position limits")
        if np.any(
            np.abs(np.diff(qs, axis=0)) / c["timing"]["command_dt"]
            > c["velocity_limit"]
        ):
            raise ValueError(
                "Trajectory exceeds velocity limits; reduce amplitude/frequency"
            )

    def at(self, t):
        c, e = self.c, self.c["excitation"]
        home = np.array(c["home"])
        ramp, duration = e["ramp_s"], e["duration"]
        if t < ramp:
            return self.initial + smooth(t / ramp) * (
                home - self.initial
            ), np.zeros_like(home)
        if t > ramp + duration:
            return home + smooth((t - ramp - duration) / ramp) * (
                self.initial - home
            ), np.zeros_like(home)
        u = t - ramp
        f1 = e["f1"] if self.kind == "chirp" else e["f0"]
        phase = (
            2 * np.pi * (e["f0"] * u + (f1 - e["f0"]) * u * u / (2 * duration))
            + np.asarray(c["phase"])
        )
        envelope = smooth(u / min(ramp, duration / 2)) * smooth(
            (duration - u) / min(ramp, duration / 2)
        )
        wave = np.sin(phase) * envelope * self.mask
        return (
            home + np.array(c["excitation_amplitude"]) * wave,
            self.ff * np.array(c["ff_limit"]) * wave,
        )


class CommandProcessor:
    """Update once at command rate; publication repeats the processed packet."""

    def __init__(self, c, initial):
        self.c, self.last = c, np.array(initial, dtype=float)

    def update(self, q, ff):
        c = self.c
        q = c["filter_alpha"] * np.array(q) + (1 - c["filter_alpha"]) * self.last
        if not np.isfinite(q).all() or not np.isfinite(ff).all():
            raise ValueError("Nonfinite command")
        if np.any(q < c["q_min"]) or np.any(q > c["q_max"]):
            raise ValueError("Position limit")
        if np.any(
            np.abs(q - self.last)
            > np.array(c["velocity_limit"]) * c["timing"]["command_dt"] + 1e-8
        ):
            raise ValueError("Command slew limit")
        if np.any(np.abs(ff) > c["ff_limit"]):
            raise ValueError("Feedforward limit")
        self.last = q.copy()
        return dict(
            q_des=q,
            dq_des=np.zeros_like(q),
            kp=np.array(c["kp"]),
            kd=np.array(c["kd"]),
            tau_ff=np.array(ff),
        )
