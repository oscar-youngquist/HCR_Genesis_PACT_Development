# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified: timestamp holds, seconds delay, measured q/dq reset, consistent bias,
# irregular-time integral, separate velocity metrics. See third_party/pace/NOTICE.
"""Simulator-independent replay orchestration. A backend must implement reset/step/state."""
import numpy as np
from .config import ParameterSpace
from .data import COMMAND_FIELDS
from .protocol import trial_weights


def held_commands(recording, t, delay):
    """Causal zero-order hold of actual publications, independently for each joint.

    Delay is seconds. No cross-correlation alignment or CSV row indexing. At a
    fixed physics step commands take effect on the first step at/after arrival.
    """
    a = recording.arrays
    idx = np.searchsorted(a["command_t"], t - np.asarray(delay), side="right") - 1
    if np.any(idx < 0):
        raise ValueError("Missing delay prehistory")
    joints = np.arange(idx.shape[-1])
    return {k: a[k][idx, joints] for k in COMMAND_FIELDS}


def replay(backend, c, recording, parameters):
    r = recording.canonical(c)
    p = ParameterSpace(c).expand(parameters)
    a, dt = r.arrays, c["timing"]["physics_dt"]
    backend.reset(
        p,
        a["q"][0] + p["bias"],
        np.broadcast_to(a["dq"][0], p["bias"].shape),
        r.meta["fixed_base_quaternion_wxyz"],
    )
    # PACE executable convention: q_physical = q_encoder + bias. PD and residual
    # use q_physical - bias. The upstream prose and executable sign disagree.
    start, end = a["state_t"][[0, -1]]
    times = start + np.arange(int(np.ceil((end - start) / dt)) + 1) * dt
    qs, vs = [], []
    for t in times:
        q, dq = backend.state()
        qs.append(q - p["bias"])
        vs.append(dq)
        if t < end:
            backend.step(held_commands(r, t, p["delay"]), p["bias"])
    qs, vs = np.stack(qs, axis=1), np.stack(vs, axis=1)

    # Only interpolate simulated observations; publication edges retain true times.
    def observe(values):
        return np.array(
            [
                [
                    np.interp(a["state_t"], times, values[b, :, j])
                    for j in range(values.shape[2])
                ]
                for b in range(len(values))
            ]
        ).transpose(0, 2, 1)

    return dict(q=observe(qs), dq=observe(vs), t=a["state_t"].copy())


def metrics(r, trajectory, velocity_weight=0.0, velocity_scale=1.0):
    if velocity_weight < 0 or velocity_scale <= 0:
        raise ValueError("Velocity weight must be nonnegative and scale positive")
    t = r.arrays["state_t"]

    def mse(k):
        # Time average, not sample-count average: uneven state arrivals carry dt.
        err = (trajectory[k] - r.arrays[k][None]) ** 2
        return np.sum(
            (err[:, 1:] + err[:, :-1]) * 0.5 * np.diff(t)[None, :, None], axis=1
        ) / (t[-1] - t[0])

    q, dq = mse("q"), mse("dq")
    return dict(
        position_mse=q,
        velocity_mse=dq,
        score=q.sum(axis=1) + velocity_weight * (dq / velocity_scale**2).sum(axis=1),
    )


def evaluate(
    backend, c, recordings, parameters, velocity_weight=0.0, velocity_scale=1.0
):
    trajectories, reports = [], []
    for r in recordings:
        tr = replay(backend, c, r, parameters)
        reports.append(metrics(r, tr, velocity_weight, velocity_scale))
        trajectories.append(tr)
    # One shared physical vector, with gains taken from each recorded packet.
    # Balance gain × excitation cells before aggregating, not raw trial counts.
    weights = trial_weights(c, [r.meta for r in recordings])
    score = np.sum(np.asarray([m["score"] for m in reports]) * weights[:, None], axis=0)
    return score, trajectories, reports
