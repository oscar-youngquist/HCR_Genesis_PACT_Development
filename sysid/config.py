# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified: PACE affine parameter decoding within a validated generic group schema.
"""Validated robot contract and grouped physical parameter space (SI units)."""
from pathlib import Path
import hashlib
from copy import deepcopy
import json
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "sysid/configs/go2.json"
UNITS = {
    "armature": "kg m^2",
    "damping": "N m s/rad",
    "friction": "N m",
    "delay": "s",
    "bias": "rad",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compatibility(c):
    """Immutable model/controller contract, excluding experiment design and priors.

    Full configurations remain hashed in each recording. Only these declared
    trial/analysis fields may vary across recordings; unknown fields fail closed
    by remaining in the contract. Asset bytes are pinned, not just their pathname.
    """
    excluded = {
        "excitation",
        "excitation_amplitude",
        # Collector-side trial center variation is already present in recorded
        # q_des. Replay uses those transmitted targets; it is not a robot/model
        # difference. Keep the full recording config hash immutable nonetheless.
        "excitation_center_offset",
        "phase",
        "feedforward_excitation",
        "parameters",
        "mode_weights",
        "logging",
        "convergence",
        "gain_profiles",
        "gain_profile",
        "default_gain_profile",
        "deployment_gain_profile",
        "gain_profile_weights",
        "default_protocol",
    }
    contract = {k: v for k, v in c.items() if k not in excluded}
    asset = Path(c["asset_path"])
    if not asset.is_absolute():
        asset = ROOT / asset
    contract["asset_sha256"] = file_digest(asset)
    return deepcopy(contract)


def permutation(source, target):
    """Indices selecting target order from source; never assume articulation order."""
    if (
        len(set(source)) != len(source)
        or set(source) != set(target)
        or len(source) != len(target)
    ):
        raise ValueError("Joint names must be unique and match exactly")
    return [source.index(name) for name in target]


def load_config(path=DEFAULT_CONFIG):
    c = json.loads(Path(path).read_text())
    if c.get("physical_limits_source") == "urdf":
        for key, values in urdf_limits(c).items():
            if key in c and not np.array_equal(c[key], values):
                raise ValueError(f"{key} disagrees with URDF limits")
            c[key] = values
    return validate_config(c)


def urdf_limits(c):
    """Resolve physical limits by canonical joint name from the replay asset.

    URDF angles are already in canonical model coordinates. sign/offset map raw
    motor telemetry into that frame and must not be applied a second time here.
    """
    asset = Path(c["asset_path"])
    if not asset.is_absolute():
        asset = ROOT / asset
    joints = {}
    for joint in ET.parse(asset).getroot().findall("joint"):
        name = joint.get("name")
        if name in joints:
            raise ValueError(f"Duplicate URDF joint: {name}")
        joints[name] = joint
    result = {k: [] for k in ("q_min", "q_max", "velocity_limit", "motor_velocity_limit", "effort_limit", "ff_limit")}
    for name in c["joint_names"]:
        joint = joints.get(name)
        if joint is None or joint.get("type") != "revolute" or joint.find("limit") is None:
            raise ValueError(f"URDF requires a bounded revolute joint: {name}")
        try:
            lo, hi, speed, effort = [float(joint.find("limit").attrib[k])
                                     for k in ("lower", "upper", "velocity", "effort")]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid URDF limits for {name}") from exc
        if not np.isfinite([lo, hi, speed, effort]).all() or lo >= hi or speed <= 0 or effort <= 0:
            raise ValueError(f"Invalid URDF limits for {name}")
        for key, value in zip(result, (lo, hi, speed, speed, effort, effort)):
            result[key].append(value)
    return result


# B1 Software Manual v1.0 p.5, lateral hip and signed thigh/calf entries.
B1_MANUAL_DEG = {"hip": [-45, 45], "thigh": [-38, 170], "calf": [-156, -48]}


def measured_position_limits(c):
    margin = c.get("measured_position_margin_deg", 0)
    if "measured_position_limits_deg" in c:
        bounds = c["measured_position_limits_deg"]
        pairs = np.array([bounds[name.split("_")[1]] for name in c["joint_names"]])
        return np.deg2rad(pairs + [-margin, margin]).T
    return (np.asarray(c["q_min"]) - np.deg2rad(margin),
            np.asarray(c["q_max"]) + np.deg2rad(margin))


def check_position(c, q, label="Position limit", *, measured=False):
    """Check canonical encoder positions against hardware bounds, not chirp amplitude."""
    q = np.asarray(q, dtype=float)
    if q.shape != (len(c["joint_names"]),) or not np.isfinite(q).all():
        raise ValueError(f"{label}: invalid joint positions")
    if measured:
        lo, hi = measured_position_limits(c)
    else:
        lo, hi = np.asarray(c["q_min"]), np.asarray(c["q_max"])
    bad = np.flatnonzero((q < lo) | (q > hi))
    if len(bad):
        detail = "; ".join(
            f"{c['joint_names'][i]}={q[i]:.6f} rad outside [{lo[i]:.6f}, {hi[i]:.6f}]"
            for i in bad
        )
        raise ValueError(f"{label}: {detail}")


def validate_config(c):
    from .simulation_settings import settings_from_config

    settings_from_config(c)
    if "controller" in c:
        raise ValueError("Controller overrides are no longer supported: replay uses the Go2/PACE "
                         "DC envelope. Do not reinterpret fixed-clamp recordings or fits.")
    if c["version"] != 1:
        raise ValueError("Unsupported configuration version")
    names = c["joint_names"]
    n = len(names)
    if not n or len(set(names)) != n:
        raise ValueError("Empty or duplicate joints")
    source = c.get("physical_limits_source", "configured")
    if source not in ("configured", "urdf"):
        raise ValueError("Unknown physical_limits_source")
    if source == "urdf":
        for key, values in urdf_limits(c).items():
            if key not in c or not np.array_equal(c[key], values):
                raise ValueError(f"{key} disagrees with URDF limits")
    for key in (
        "motor_ids",
        "sign",
        "offset",
        "home",
        "q_min",
        "q_max",
        "velocity_limit",
        "motor_velocity_limit",
        "effort_limit",
        "excitation_amplitude",
        "phase",
        "ff_limit",
    ):
        a = np.asarray(c[key], dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError(f"{key} must contain {n} finite values")
    ids = c["motor_ids"]
    if len(set(ids)) != n or any(int(i) != i or i < 0 for i in ids):
        raise ValueError("Invalid hardware motor mapping")
    if not np.isin(c["sign"], [-1, 1]).all():
        raise ValueError("Only +/-1 sign conventions are supported")
    lo, hi, home = (np.array(c[k]) for k in ("q_min", "q_max", "home"))
    amp = np.array(c["excitation_amplitude"])
    center_offset = np.asarray(c.get("excitation_center_offset", [0.0] * n), dtype=float)
    if center_offset.shape != (n,) or not np.isfinite(center_offset).all():
        raise ValueError(f"excitation_center_offset must contain {n} finite values")
    if (
        np.any(lo >= hi)
        or np.any(home < lo)
        or np.any(home > hi)
        or np.any(home + center_offset - amp < lo)
        or np.any(home + center_offset + amp > hi)
        or np.any(amp < 0)
    ):
        raise ValueError("Excitation leaves configured position envelope (hardware limits)")
    margin = c.get("measured_position_margin_deg", 0)
    if (type(margin) not in (int, float) or not 0 <= margin <= 1
            or (margin and (c["robot_type"] != "B1" or source != "urdf"))):
        raise ValueError("measured_position_margin_deg must be 0 to 1 for URDF-backed B1 only")
    if "measured_position_limits_deg" in c:
        if (c["robot_type"] != "B1" or source != "urdf"
                or c["measured_position_limits_deg"] != B1_MANUAL_DEG):
            raise ValueError("Expected B1 manual measured_position_limits_deg")
    tolerance = c.get("startup_position_tolerance_rad", 0.15)
    if tolerance is None:
        if c["robot_type"] != "B1" or source != "urdf":
            raise ValueError("URDF-only startup requires a URDF-backed B1")
    elif not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("startup_position_tolerance_rad must be finite and positive")
    for k in ("velocity_limit", "motor_velocity_limit", "effort_limit"):
        if np.any(np.array(c[k]) <= 0):
            raise ValueError(f"{k} must be positive")
    if np.any(np.array(c["ff_limit"]) < 0) or np.any(
        np.array(c["ff_limit"]) > c["effort_limit"]
    ):
        raise ValueError("Feedforward limits must be within effort limits")
    t = c["timing"]
    initial_timeout = t.get("initial_state_timeout", 5)
    if (type(initial_timeout) not in (float, int) or not np.isfinite(initial_timeout)
            or initial_timeout <= 0):
        raise ValueError("Invalid initial_state_timeout")
    for key in (
        "physics_dt",
        "command_dt",
        "publish_dt",
        "state_timeout",
        "command_timeout",
    ):
        if not np.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if t["command_timeout"] <= t["command_dt"] or t["state_timeout"] <= t["publish_dt"]:
        raise ValueError("Watchdogs must exceed nominal periods")
    if c["desired_velocity"] != "zero" or not 0 < c["filter_alpha"] <= 1:
        raise ValueError(
            "Supported deployment convention: zero desired velocity, EMA alpha in (0,1]"
        )
    e = c["excitation"]
    if (
        not 0 < e["f0"] <= e["f1"] < 0.5 / t["command_dt"]
        or e["duration"] <= 0
        or e["ramp_s"] <= 0
    ):
        raise ValueError("Invalid excitation bandwidth/duration")
    if not np.isfinite([e["f0"], e["f1"], e["duration"], e["ramp_s"]]).all():
        raise ValueError("Nonfinite excitation settings")
    position = np.asarray(c["fixed_base"]["position"])
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Invalid fixed-base position")
    quat = np.array(c["fixed_base"]["quaternion_wxyz"])
    if quat.shape != (4,) or not np.isclose(np.linalg.norm(quat), 1):
        raise ValueError("Fixed-base quaternion must be normalized WXYZ")
    if c["units"] != {"q": "rad", "dq": "rad/s", "effort": "N m", "time": "s"}:
        raise ValueError("Only SI recording units are supported")
    if "kp" in c or "kd" in c:
        raise ValueError("Declare gains in gain_profiles, not global kp/kd")
    if not c.get("gain_profiles"):
        raise ValueError("At least one declared gain profile is required")
    for name in c["gain_profiles"]:
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError("Invalid gain profile identifier")
        gains(c, name)
    for key in ("default_gain_profile", "deployment_gain_profile"):
        if c[key] not in c["gain_profiles"]:
            raise ValueError(f"Unknown {key}")
    gains(c)
    from .protocol import condition_weights
    from .adapters import validate_adapter

    condition_weights(c)
    validate_adapter(c)
    ParameterSpace(c)
    return c


def gain_profile(c):
    """A trial chooses a declared profile; the default is only for standalone tools."""
    return c.get("gain_profile", c["default_gain_profile"])


def gains(c, profile=None):
    """Resolve known SI gains to joint-sized arrays; gains are never fit parameters."""
    name = gain_profile(c) if profile is None else profile
    if name not in c["gain_profiles"]:
        raise ValueError(f"Undeclared gain profile: {name}")
    spec = c["gain_profiles"][name]
    if set(spec) != {"kp", "kd"}:
        raise ValueError("A gain profile must declare exactly kp and kd")
    result = {}
    for key in ("kp", "kd"):
        value = np.broadcast_to(
            np.asarray(spec[key], dtype=float), (len(c["joint_names"]),)
        ).copy()
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError(
                f"Profile {name}: {key} must be finite and positive (PD stays active)"
            )
        result[key] = value
    return result


class ParameterSpace:
    """Each group is an explicit list of joints; no anatomy exists in this code."""

    def __init__(self, c):
        self.c = c
        self.entries, bounds, nominal = [], [], []
        for kind in sorted(c["parameters"]):
            spec = c["parameters"][kind]
            if kind not in UNITS or spec["unit"] != UNITS[kind]:
                raise ValueError(f"Unsupported parameter or unit: {kind}")
            covered = []
            for group in spec["groups"]:
                joints = group["joints"]
                if not joints or any(j not in c["joint_names"] for j in joints):
                    raise ValueError("Unknown/empty parameter group")
                covered += joints
                lo, hi = group["bounds"]
                v = group["nominal"]
                if not np.isfinite([lo, hi, v]).all() or not lo <= v <= hi or lo >= hi:
                    raise ValueError("Invalid parameter bounds/nominal")
                if kind != "bias" and lo < 0:
                    raise ValueError("Physical parameters must be nonnegative")
                self.entries.append(
                    (kind, group["name"], [c["joint_names"].index(j) for j in joints])
                )
                bounds.append([lo, hi])
                nominal.append(v)
            if sorted(covered) != sorted(c["joint_names"]):
                raise ValueError(f"{kind} groups must partition joints exactly")
        if not {"armature", "damping", "friction", "delay"} <= set(c["parameters"]):
            raise ValueError("Missing required physical parameters")
        self.bounds, self.nominal = np.array(bounds), np.array(nominal)
        self.labels = [f"{kind}:{group}" for kind, group, _ in self.entries]
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Duplicate parameter group names")

    def decode(self, x):
        # Adapted from PACE CMAESOptimizer._params_to_sim_params; normalized [-1,1].
        return (
            self.bounds[:, 0]
            + (np.asarray(x) + 1) / 2 * np.diff(self.bounds, axis=1)[:, 0]
        )

    def encode(self, p):
        return (
            2 * (np.asarray(p) - self.bounds[:, 0]) / np.diff(self.bounds, axis=1)[:, 0]
            - 1
        )

    def expand(self, p):
        p = np.atleast_2d(p)
        if p.shape[1] != len(self.entries) or not np.isfinite(p).all():
            raise ValueError("Invalid parameter vector")
        if np.any(p < self.bounds[:, 0]) or np.any(p > self.bounds[:, 1]):
            raise ValueError("Parameter outside configured bounds")
        out = {k: np.zeros((len(p), len(self.c["joint_names"]))) for k in UNITS}
        for i, (kind, _, ids) in enumerate(self.entries):
            out[kind][:, ids] = p[:, i, None]
        return out
