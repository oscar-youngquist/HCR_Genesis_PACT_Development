"""Deployment-only inputs for nominal EE tracking errors (no simulator state)."""
import torch
from torch import nn


def sphere2cart(sphere_coords: torch.Tensor) -> torch.Tensor:
    # B1Z1's existing radius/elevation/azimuth convention, unchanged.
    radius, pitch, yaw = sphere_coords[:, 0], sphere_coords[:, 1], sphere_coords[:, 2]
    return torch.stack((radius * torch.cos(pitch) * torch.cos(yaw),
                        radius * torch.cos(pitch) * torch.sin(yaw),
                        radius * torch.sin(pitch)), dim=-1)


class EETrackingError(nn.Module):
    def __init__(self, mode="spherical", spherical_scale=(1., 1., 1.), cartesian_scale=(1., 1., 1.)):
        super().__init__()
        if mode not in ("spherical", "cartesian"):
            raise ValueError("film_ee_error_coordinates must be spherical or cartesian")
        self.mode = mode
        for name, values in (("spherical_scale", spherical_scale), ("cartesian_scale", cartesian_scale)):
            value = torch.as_tensor(values, dtype=torch.float32)
            if value.shape != (3,) or not torch.isfinite(value).all() or (value <= 0).any():
                raise ValueError(name + " must contain three finite positive multipliers")
            self.register_buffer(name, value.clone(), persistent=False)

    def forward(self, commanded: torch.Tensor, estimated: torch.Tensor) -> torch.Tensor:
        if self.mode == "spherical":
            return commanded - estimated
        # Common heading frame and spherical origin cancel in the difference.
        return (sphere2cart(commanded / self.spherical_scale)
                - sphere2cart(estimated / self.spherical_scale)) * self.cartesian_scale
