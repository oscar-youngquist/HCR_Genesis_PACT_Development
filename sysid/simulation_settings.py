"""Explicit replay numerical settings, separate from immutable recording configuration.

These are integrator/solver inputs, never fitted physical parameters. New B1/Z1
configs explicitly match PACT. Legacy configs retain their former defaults.
Ported from HCR_HardPact go2_sys_id's local alignment work at 75537b68.
"""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class SimulationOverrides:
    physics_dt: float
    position_iterations: int = 8
    velocity_iterations: int = 4
    scene_max_position_iterations: int = 255
    scene_max_velocity_iterations: int = 255
    scene_min_position_iterations: int = 1
    scene_min_velocity_iterations: int = 0
    solver_type: int = 1  # TGS, also used by B1Z1 PACT.

    def __post_init__(self):
        if not math.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise ValueError("physics_dt must be finite and positive")
        for name, value in asdict(self).items():
            if name != "physics_dt" and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.solver_type not in (0, 1):
            raise ValueError("Only PGS/TGS solver types are supported")
        for kind in ("position", "velocity"):
            lo = getattr(self, f"scene_min_{kind}_iterations")
            hi = getattr(self, f"scene_max_{kind}_iterations")
            n = getattr(self, f"{kind}_iterations")
            if not lo <= n <= hi or (kind == "position" and lo < 1):
                raise ValueError(f"Scene caps would clamp requested {kind} iterations")

    def to_dict(self):
        return asdict(self)



def settings_from_config(c):
    """Legacy configurations retain 8/4; new contracts declare solver settings."""
    return SimulationOverrides(c["timing"]["physics_dt"], **c.get("simulation", {}))
