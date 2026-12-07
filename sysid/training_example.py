"""Opt-in IsaacLab integration; importing this module never changes task defaults.

Construct an explicit IdealPDActuator with zero stiffness/damping and sufficiently
high effort_limit(_sim), disable existing passive-parameter randomizers, then use
this helper IN PLACE OF the task's PD/actuator torque calculation. Training itself
is deliberately out of scope. A complete correlated vector is drawn per env.
"""
from collections import deque
import numpy as np
from .config import ParameterSpace, permutation
from .analysis import read_bundle, sample_ensemble
from .adapters.isaaclab import apply_parameters, pd_effort


class IdentifiedActuation:
    def __init__(
        self, robot, c, bundle_path, sim_major, seed=0, allow_insufficient=False
    ):
        import torch

        self.torch, self.robot, self.c = torch, robot, c
        self.ids = permutation(robot.joint_names, c["joint_names"])
        # Reject common double-PD integration errors rather than silently change
        # an existing policy task's actuator semantics.
        for actuator in robot.actuators.values():
            if (
                actuator.is_implicit_model
                or torch.any(actuator.stiffness != 0)
                or torch.any(actuator.damping != 0)
            ):
                raise ValueError(
                    "Use explicit zero-gain actuators; this helper computes PD once"
                )
        bundle = read_bundle(bundle_path, c)
        params = sample_ensemble(bundle, robot.num_instances, seed, allow_insufficient)
        self.p = {
            k: torch.as_tensor(v, dtype=torch.float32, device=robot.device)
            for k, v in ParameterSpace(c).expand(params).items()
        }
        apply_parameters(robot, self.ids, self.p, sim_major)
        self.limit = torch.tensor(c["effort_limit"], device=robot.device)
        self.speed = torch.tensor(c["motor_velocity_limit"], device=robot.device)
        self.max_delay = float(self.p["delay"].max())
        self.history = deque()

    def reset_history(self, t, initial_command):
        """At a full-batch reset, seed every delay slot with a valid held packet.

        initial_command is the processed PD packet for measured initial encoder
        q. The caller writes physical q=measured q+bias and measured dq, exactly
        as replay does. For asynchronous env resets, instantiate a per-reset
        cohort or extend this example with per-environment timestamp histories.
        """
        self.history.clear()
        self.publish(
            t - self.max_delay - self.c["timing"]["physics_dt"], initial_command
        )

    def publish(self, t, command):
        """Call at publication rate with already processed canonical commands."""
        if self.history and t <= self.history[-1][0]:
            raise ValueError("Publication timestamps must increase")
        packet = {
            k: self.torch.as_tensor(
                v, device=self.robot.device, dtype=self.torch.float32
            ).clone()
            for k, v in command.items()
        }
        self.history.append((t, packet))
        while (
            len(self.history) > 2
            and self.history[1][0] < t - self.max_delay - self.c["timing"]["physics_dt"]
        ):
            self.history.popleft()

    def effort(self, t):
        """Call each physics step; command delay acts on current encoder feedback."""
        if not self.history:
            raise ValueError("Initialize delay histories before stepping")
        torch = self.torch
        times = torch.tensor(
            [row[0] for row in self.history],
            dtype=torch.float64,
            device=self.robot.device,
        )
        index = torch.searchsorted(times, t - self.p["delay"].double(), right=True) - 1
        if torch.any(index < 0):
            raise ValueError("Missing publication prehistory")
        if t - self.history[-1][0] > self.c["timing"]["command_timeout"]:
            raise ValueError("Stale training command history")
        env = torch.arange(self.robot.num_instances, device=self.robot.device)[:, None]
        joint = torch.arange(len(self.ids), device=self.robot.device)[None, :]
        cmd = {
            k: torch.stack([row[1][k] for row in self.history])[index, env, joint]
            for k in self.history[0][1]
        }
        return pd_effort(
            self.robot.data.joint_pos[:, self.ids],
            self.robot.data.joint_vel[:, self.ids],
            cmd,
            self.p["bias"],
            self.limit,
            self.speed,
        )
