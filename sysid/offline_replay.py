"""Controlled numerical replay helpers, independent of robot anatomy and fitting.

Batch independent recordings at their own absolute time origins. One articulation
per recording retains initial velocity, measured orientation, and causal command
holds. A completed recording's extra simulation steps are never observed/scored.
"""
from dataclasses import replace
import numpy as np
from .config import ParameterSpace
from .data import COMMAND_FIELDS
from .replay import held_commands, metrics
from .analysis import timing_mismatch


def replay_recordings(backend, c, recordings, parameters, progress=None):
    records = [r.canonical(c) for r in recordings]
    if not records or len(records) > backend.capacity:
        raise ValueError("Recording batch must fit simulator capacity")
    p = ParameterSpace(c).expand(
        np.repeat(np.asarray(parameters)[None], len(records), axis=0)
    )
    dt = getattr(backend, "physics_dt", c["timing"]["physics_dt"])
    backend.reset(
        p,
        np.array([r.arrays["q"][0] for r in records]) + p["bias"],
        np.array([r.arrays["dq"][0] for r in records]),
        np.array([r.meta["fixed_base_quaternion_wxyz"] for r in records]),
    )
    grids = [
        r.arrays["state_t"][0]
        + np.arange(int(np.ceil(np.diff(r.arrays["state_t"][[0, -1]])[0] / dt)) + 1)
        * dt
        for r in records
    ]
    count = max(map(len, grids))
    # Precompute causal lookup tables, not new commands. Float64 timestamps and
    # original serialized fields are preserved. Terminal padding cannot affect
    # another fixed-base articulation or any retained observation.
    commands = {
        k: np.empty((count - 1, len(records), len(c["joint_names"])))
        for k in COMMAND_FIELDS
    }
    for i, (r, t) in enumerate(zip(records, grids)):
        held = held_commands(r, t[:-1, None], p["delay"][i])
        for k in commands:
            commands[k][: len(t) - 1, i] = held[k]
            commands[k][len(t) - 1 :, i] = held[k][-1]
    qs, vs = [], []
    for step in range(count):
        q, dq = backend.state()
        qs.append(q - p["bias"])
        vs.append(dq)
        if step < count - 1:
            backend.step({k: v[step] for k, v in commands.items()}, p["bias"])
        if progress and (step % 2000 == 0 or step == count - 1):
            progress(step, count)
    qs, vs = np.stack(qs, axis=1), np.stack(vs, axis=1)
    result = []
    for i, (r, t) in enumerate(zip(records, grids)):
        tr = {"t": r.arrays["state_t"].copy()}
        for key, v in [("q", qs), ("dq", vs)]:
            tr[key] = np.array(
                [np.interp(tr["t"], t, v[i, : len(t), j]) for j in range(v.shape[-1])]
            ).T
        result.append(tr)
    return result


def recording_windows(r):
    """Phase labels only; never shift replay or residual timestamps.

    Legacy journals were omitted from this dataset and exact trajectory-start
    time was not persisted. Collection starts just after the first profile update
    plus delay-bound+20ms prehistory. Its update timestamp is logged. The offset
    is an approximation (one command tick conservatively); report that uncertainty
    and use a +/-20ms active-window sensitivity check in the analysis.
    """
    spec = r.meta["trial_spec"]["position"]
    c = r.meta["config"]
    pre = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"]) + 0.02
    origin = float(r.arrays["command_update_t"][0] + pre)
    ramp, settle, duration = spec["ramp_s"], spec["settle_s"], spec["duration"]
    active = origin + ramp + settle
    end_active = active + duration
    begin, end = r.arrays["state_t"][[0, -1]]
    return dict(
        full=[float(begin), float(end)],
        startup=[float(begin), active],
        active=[active, end_active],
        active_inner_20ms=[active + 0.02, end_active - 0.02],
        active_outer_20ms=[active - 0.02, end_active + 0.02],
        post_excitation=[end_active, float(end)],
        return_ramp=[end_active + settle, end_active + settle + ramp],
    )


def window_metrics(r, trajectory, interval):
    mask = (trajectory["t"] >= interval[0]) & (trajectory["t"] <= interval[1])
    if mask.sum() < 3:
        raise ValueError("Window has too few measured samples")
    # A local view is used only by metric functions. No recording metadata or
    # original stream is modified or written back to disk.
    view = replace(
        r, arrays={**r.arrays, **{k: r.arrays[k][mask] for k in ["state_t", "q", "dq"]}}
    )
    tr = {k: v[mask] for k, v in trajectory.items()}
    m = metrics(view, {k: v[None] if k != "t" else v for k, v in tr.items()})
    return dict(
        position_rmse=np.sqrt(m["position_mse"][0]).tolist(),
        velocity_rmse=np.sqrt(m["velocity_mse"][0]).tolist(),
        timing_mismatch_s=timing_mismatch(view, tr),
        sample_count=int(mask.sum()),
        duration_s=float(tr["t"][-1] - tr["t"][0]),
    )
