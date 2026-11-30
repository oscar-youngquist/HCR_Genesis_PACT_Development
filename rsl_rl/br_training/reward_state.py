"""Explicit inputs and episode-local mutable histories for shared reward helpers."""
from dataclasses import dataclass
import torch
from .locomotion_rewards import LocomotionRewards
from .hard_locomotion_rewards import HardLocomotionRewards

@dataclass
class ContactState:
    contacts: torch.Tensor

@dataclass
class RewardState(HardLocomotionRewards, LocomotionRewards):
    simulator: object  # owned physical snapshot: canonical joints, world feet, ground contacts
    cfg: object
    commands: torch.Tensor
    actions: torch.Tensor
    reset_buf: torch.Tensor
    time_out_buf: torch.Tensor
    non_failure_reset_buf: torch.Tensor
    dt: float
    grf_processor: ContactState
    last_actions: torch.Tensor
    llast_actions: torch.Tensor
    feet_air_time: torch.Tensor
    last_contacts: torch.Tensor

    def _feet_contact_mask(self):
        return self.grf_processor.contacts

    def _feet_near_edge_mask(self):
        return self.simulator.near_edge
