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
    a, dt = r.arrays, getattr(backend, "physics_dt", c["timing"]["physics_dt"])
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


def score_replay(
    backend,
    c,
    recording,
    parameters,
    velocity_weight=0.0,
    velocity_scale=1.0,
    progress=None,
):
    """PACE-style online residual accumulation, without population trajectories.

    Only two physics states and B x J residual sums are retained. Unlike PACE's
    uniform sample average, interpolation and trapezoidal weights exactly retain
    our timestamped observation objective. IsaacLab keeps states, commands, delay
    lookup and residuals on device; the numpy path is a contract-test fallback.
    """
    if velocity_weight < 0 or velocity_scale <= 0:
        raise ValueError("Invalid velocity residual settings")
    r = recording.canonical(c)
    a = r.arrays
    p = ParameterSpace(c).expand(parameters)
    backend.reset(
        p,
        a["q"][0] + p["bias"],
        np.broadcast_to(a["dq"][0], p["bias"].shape),
        r.meta["fixed_base_quaternion_wxyz"],
    )
    dt = getattr(backend, "physics_dt", c["timing"]["physics_dt"])
    start, end = a["state_t"][[0, -1]]
    # Check once on the host before the device lookup: a negative tensor index
    # would otherwise wrap to the final command instead of rejecting missing history.
    if np.any(start - p["delay"] < a["command_t"][0]):
        raise ValueError("Missing delay prehistory")
    # Match replay's floating-point time grid, even for large host timestamps.
    times = start + np.arange(int(np.ceil((end - start) / dt)) + 1) * dt
    observation = a["state_t"]
    weights = np.zeros(len(observation))
    gaps = np.diff(observation)
    weights[:-1] += gaps / 2
    weights[1:] += gaps / 2
    weights /= end - start
    device_path = callable(getattr(backend, "state_tensor", None))
    if device_path:
        torch = backend.torch
        convert = lambda x: torch.as_tensor(
            x, dtype=torch.float64, device=backend.device
        )
        state = backend.state_tensor
        step = backend.step_tensor
        bias, delay = convert(p["bias"]), convert(p["delay"])
        # Retain float64 absolute timestamps and the reference replay's exact
        # t-delay arithmetic. Float32 epochs destroy millisecond command edges.
        command_t = convert(a["command_t"])
        commands = {k: convert(a[k]) for k in COMMAND_FIELDS}
        joints = torch.arange(len(c["joint_names"]), device=backend.device)

        def command_at(t):
            idx = torch.searchsorted(command_t, t - delay, right=True) - 1
            return {k: v[idx, joints] for k, v in commands.items()}

        q_error = torch.zeros_like(bias)
        dq_error = torch.zeros_like(bias)
    else:
        convert = np.asarray
        state, step = backend.state, backend.step
        bias = p["bias"]
        command_at = lambda t: held_commands(r, t, p["delay"])
        q_error, dq_error = np.zeros_like(bias), np.zeros_like(bias)
    measured_q, measured_dq = convert(a["q"]), convert(a["dq"])
    q, dq = (convert(x) for x in state())
    cursor = 0
    for i, t in enumerate(times):
        if i:
            prev_q, prev_dq = q, dq
            step(command_at(times[i - 1]), bias)
            q, dq = (convert(x) for x in state())
        # Each measured sample is scored once, using the same interpolated
        # encoder-frame trajectory as replay()+metrics(), including endpoints.
        # ceil() covers the recording mathematically, but start + n*dt can
        # round one ULP below the final measurement (e.g. 0.044 + 72*0.005).
        # np.interp in full replay clamps that endpoint; streaming must do the
        # same rather than silently dropping it or failing an otherwise valid run.
        stop = len(observation) if i == len(times) - 1 else np.searchsorted(observation, t, side="right")
        while cursor < stop:
            alpha = (
                0.0
                if not i
                else min(1.0, max(0.0, (observation[cursor] - times[i - 1]) / (t - times[i - 1])))
            )
            qi = q if not i else prev_q + alpha * (q - prev_q)
            vi = dq if not i else prev_dq + alpha * (dq - prev_dq)
            q_error += weights[cursor] * (qi - bias - measured_q[cursor]) ** 2
            dq_error += weights[cursor] * (vi - measured_dq[cursor]) ** 2
            cursor += 1
        if progress and (i % 400 == 0 or i == len(times) - 1):
            progress(float(t - start), float(end - start))
    if device_path:
        q_error, dq_error = (x.detach().cpu().numpy() for x in (q_error, dq_error))
    if cursor != len(observation) or not all(
        np.isfinite(x).all() for x in (q_error, dq_error)
    ):
        raise RuntimeError("Nonfinite/incomplete streaming replay")
    return dict(
        position_mse=q_error,
        velocity_mse=dq_error,
        score=q_error.sum(axis=1)
        + velocity_weight * (dq_error / velocity_scale**2).sum(axis=1),
    )


def evaluate_scores(
    backend,
    c,
    recordings,
    parameters,
    velocity_weight=0.0,
    velocity_scale=1.0,
    progress=None,
):
    """Score a population jointly across trials; memory does not grow with trials.

    PACE evaluates candidates in parallel. We retain the session experiment's
    condition balancing and expose trial/time progress without storing rollouts.
    """
    weights = trial_weights(c, [r.meta for r in recordings])
    scores = np.zeros(len(parameters))
    for i, (recording, weight) in enumerate(zip(recordings, weights)):
        callback = (
            (
                lambda elapsed, total: progress(
                    i, len(recordings), recording, elapsed, total
                )
            )
            if progress
            else None
        )
        report = score_replay(
            backend, c, recording, parameters, velocity_weight, velocity_scale, callback
        )
        scores += weight * report["score"]
    return scores
