"""Offline-only numerical settings, separate from immutable recording configuration.

These are integrator/solver inputs, never fitted physical parameters. Ordinary
replay and training defaults are unchanged unless a caller explicitly supplies
an override to IsaacLabBackend.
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
    solver_type: int = 1  # TGS, shared with HardPACT.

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


# A retains the original sys-id scene caps. C/D reproduce HardPACT's explicit
# scene caps as well as its articulation request. No contact/terrain settings vary.
CASES = {
    "A": SimulationOverrides(0.002),
    "B": SimulationOverrides(0.005),
    "C": SimulationOverrides(0.002, 4, 0, 4, 0),
    "D": SimulationOverrides(0.005, 4, 0, 4, 0),
}
