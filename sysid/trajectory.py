# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified for this repository: configuration-driven bounded trajectories, smooth
# ramps, selected joints, deployment processing. See third_party/pace/NOTICE.
"""PACE linear-chirp phase adapted without robot-specific topology."""
from copy import deepcopy
import numpy as np
from .config import gains, gain_profile, check_position

try:
    from numpy import trapezoid
except ImportError:  # NumPy 1.x used by the B1 SDK's CPython 3.8 runtime.
    from numpy import trapz as trapezoid


def smooth(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u * u)


class Excitation:
    def __init__(
        self, c, initial, selected=None, kind="chirp", feedforward=0.0, trial=None
    ):
        trial = deepcopy(trial or {})
        selected = trial.get("joints", selected)
        kind = trial.get("kind", kind)
        self.c, self.initial, self.kind = c, np.asarray(initial), kind
        self.center_offset = np.asarray(
            c.get("excitation_center_offset", [0.0] * len(c["joint_names"])), dtype=float
        )
        self.selected = c["joint_names"] if selected is None else selected
        if not self.selected or not set(self.selected) <= set(c["joint_names"]):
            raise ValueError("Unknown/empty selected joints")
        if kind not in ("sine", "chirp") or not 0 <= feedforward <= 1:
            raise ValueError("Invalid excitation or feedforward fraction")
        self.ff = feedforward
        self.settle = c["excitation"].get("settle_s", 0.0)
        if not np.isfinite(self.settle) or self.settle < 0:
            raise ValueError("Invalid settling duration")
        ff = deepcopy(trial.get("feedforward", c.get("feedforward_excitation", {})))
        if set(ff) - {"amplitude", "f0", "f1", "phase", "seed", "slew_limit"}:
            raise ValueError("Unknown feedforward settings")
        ff.setdefault("amplitude", (feedforward * np.array(c["ff_limit"])).tolist())
        ff.setdefault("f0", 0.7)
        ff.setdefault("f1", 1.3)
        ff.setdefault("phase", 0.0)
        ff.setdefault("seed", 0)
        ff.setdefault("slew_limit", 5.0)

        # A scalar is shorthand for the configured joint count, never a topology.
        def vector(key):
            a = np.broadcast_to(
                np.asarray(ff[key], dtype=float), (len(self.initial),)
            ).copy()
            if not np.isfinite(a).all():
                raise ValueError(f"Invalid feedforward {key}")
            return a

        amplitude, f0, f1, phase, slew = [
            vector(k) for k in ("amplitude", "f0", "f1", "phase", "slew_limit")
        ]
        if (
            np.any(amplitude < 0)
            or np.any(amplitude > c["ff_limit"])
            or np.any(slew <= 0)
        ):
            raise ValueError("Invalid feedforward amplitude/slew limits")
        if (
            np.any(f0 <= 0)
            or np.any(f1 < f0)
            or np.any(f1 >= 0.5 / c["timing"]["command_dt"])
        ):
            raise ValueError("Invalid feedforward bandwidth")
        mode = trial.get(
            "excitation_mode", "position_ff" if amplitude.any() else "position_only"
        )
        if (
            mode not in ("position_only", "position_ff")
            or (mode == "position_only" and amplitude.any())
            or (mode == "position_ff" and not amplitude.any())
        ):
            raise ValueError("Excitation mode disagrees with feedforward amplitude")
        self.spec = dict(
            trial,
            excitation_mode=mode,
            gain_profile=gain_profile(c),
            expected_gains={k: v.tolist() for k, v in gains(c).items()},
            kind=kind,
            joints=list(self.selected),
            position=dict(
                c["excitation"], amplitude=c["excitation_amplitude"], phase=c["phase"],
                center_offset=self.center_offset.tolist(),
            ),
            feedforward=ff,
            initial_q=self.initial.tolist(),
        )
        phase += np.random.default_rng(ff["seed"]).uniform(-np.pi, np.pi, len(phase))
        duration = c["excitation"]["duration"]
        self.ff_times = np.linspace(
            0, duration, max(3, int(np.ceil(duration / c["timing"]["command_dt"])) + 1)
        )
        u = self.ff_times[:, None]
        ramp = min(c["excitation"]["ramp_s"], duration / 2)
        envelope = smooth(u / ramp) * smooth((duration - u) / ramp)
        raw = np.sin(2 * np.pi * (f0 * u + (f1 - f0) * u * u / (2 * duration)) + phase)
        # Remove the ENVELOPE-weighted mean, retaining zero endpoints. Linear
        # interpolation has exactly zero continuous integral; command-grid holds
        # are also zero-mean when duration is an integer number of update periods.
        mean = trapezoid(envelope * raw, self.ff_times, axis=0) / trapezoid(
            envelope, self.ff_times, axis=0
        )
        raw = envelope * (raw - mean)
        peak = np.maximum(np.max(np.abs(raw), axis=0), 1e-15)
        rate = np.maximum(
            np.max(
                np.abs(np.diff(raw, axis=0)) / np.diff(self.ff_times)[:, None], axis=0
            ),
            1e-15,
        )
        scale = np.minimum(amplitude / peak, slew / rate)
        self.ff_values = raw * scale
        self.spec["feedforward_realization"] = dict(
            phase=phase.tolist(),
            scale=scale.tolist(),
            grid_s=self.ff_times.tolist(),
            zero_mean="piecewise-linear torque integral over active interval",
        )
        self.mask = np.array([n in self.selected for n in c["joint_names"]])
        self.duration = (
            c["excitation"]["duration"]
            + 2 * c["excitation"]["ramp_s"]
            + 3 * self.settle
        )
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

    def bind_initial(self, initial):
        """Bind live startup/return endpoints without rebuilding waveform tables."""
        check_position(self.c, initial, "Initial hardware position limit", measured=True)
        measured = np.asarray(initial, dtype=float)
        # Encoder tolerance never extends the commanded ramp or return range.
        initial = np.clip(measured, self.c["q_min"], self.c["q_max"])
        self.spec["measured_initial_q"] = measured.tolist()
        # A quintic monotone ramp stays between its endpoints. Its analytic
        # peak speed is 1.875 * distance / duration, for both startup and return.
        if np.any(
            1.875 * np.abs(np.asarray(self.c["home"]) - initial)
            / self.c["excitation"]["ramp_s"] > self.c["velocity_limit"]
        ):
            raise ValueError("Measured startup/return exceeds velocity limit")
        self.initial = initial.copy()
        self.spec["initial_q"] = initial.tolist()

    def check_startup(self, measured_q):
        """Check all physical bounds, then any configured home tracking tolerance."""
        check_position(self.c, measured_q, "Startup hardware position limit", measured=True)
        error = np.abs(np.asarray(measured_q) - self.c["home"])
        tolerance = self.c.get("startup_position_tolerance_rad", 0.15)
        if tolerance is None:
            return
        bad = np.flatnonzero(error > tolerance)
        if len(bad):
            detail = "; ".join(
                f"{self.c['joint_names'][i]} error={error[i]:.6f} rad" for i in bad
            )
            raise ValueError(
                f"Nominal stance not reached (tolerance {tolerance} rad): {detail}"
            )

    def at(self, t):
        c, e = self.c, self.c["excitation"]
        home = np.array(c["home"])
        ramp, duration = e["ramp_s"], e["duration"]
        if t < ramp:
            return self.initial + smooth(t / ramp) * (
                home - self.initial
            ), np.zeros_like(home)
        if t > ramp + 2 * self.settle + duration:
            return home + smooth((t - ramp - 2 * self.settle - duration) / ramp) * (
                self.initial - home
            ), np.zeros_like(home)
        if t < ramp + self.settle or t > ramp + self.settle + duration:
            return home, np.zeros_like(home)
        u = t - ramp - self.settle
        f1 = e["f1"] if self.kind == "chirp" else e["f0"]
        phase = 2 * np.pi * (
            e["f0"] * u + (f1 - e["f0"]) * u * u / (2 * duration)
        ) + np.asarray(c["phase"])
        envelope = smooth(u / min(ramp, duration / 2)) * smooth(
            (duration - u) / min(ramp, duration / 2)
        )
        wave = np.sin(phase) * envelope * self.mask
        # All joints share the same FF time grid: locate the interval once.
        # This is the same piecewise-linear interpolation as np.interp per joint.
        index = min(max(int(np.searchsorted(self.ff_times, u, side="right")) - 1, 0),
                    len(self.ff_times) - 2)
        fraction = min(max((u - self.ff_times[index]) /
                           (self.ff_times[index + 1] - self.ff_times[index]), 0.0), 1.0)
        ff = self.ff_values[index] + fraction * (self.ff_values[index + 1] - self.ff_values[index])
        return (
            home + np.array(c["excitation_amplitude"]) * wave
            + self.center_offset * envelope * self.mask,
            ff * self.mask,
        )


class CommandProcessor:
    """Update once at command rate; publication repeats the processed packet."""

    def __init__(self, c, initial):
        self.c, self.last = c, np.array(initial, dtype=float)
        self.gains = gains(c)

    def update(self, q, ff):
        c = self.c
        q = c["filter_alpha"] * np.array(q) + (1 - c["filter_alpha"]) * self.last
        if not np.isfinite(q).all() or not np.isfinite(ff).all():
            raise ValueError("Nonfinite command")
        check_position(c, q)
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
            kp=self.gains["kp"].copy(),
            kd=self.gains["kd"].copy(),
            tau_ff=np.array(ff),
        )
