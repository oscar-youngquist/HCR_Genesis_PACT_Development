#!/usr/bin/env python3
"""Dry-run API example. Contains no robot transport or actuation commands."""
from pathlib import Path
# Initialize NumPy/MKL before PyTorch's OpenMP runtime in the tested Conda stack.
import numpy  # noqa: F401
import torch


def main():
    model = torch.jit.load(str(Path(__file__).resolve().parent/'deployment.pt')).eval()
    history, film, previous = model.initial_state(1)
    phase = torch.zeros(1)
    # EE upward yielding; base disabled. Hold the profile constant for this session.
    profiles = torch.tensor([[0.,0.,0.,0.,0.,1., 0.,0.,0.,0.,0.,0.]])
    commands = torch.tensor([[0.,0.,0., .55,0.,0.]])
    with torch.inference_mode():
        for tick in range(3):
            is_init = torch.tensor([tick == 0])
            # Replace with synchronized sensors in the documented frames/joint order.
            q, qd = model.q_default.unsqueeze(0), torch.zeros(1,19)
            obs = model.build_observation(torch.zeros(1,2),torch.zeros(1,3),q,qd,phase,
                                          previous,profiles,commands)
            raw, issued, q_target, tau_ff, history, film, z, estimates, loads = model.step(obs,history,film,is_init)
            print('tick',tick,'q_target',q_target.tolist(),'feedforward_Nm',tau_ff.tolist())
            # No actuation here. Feed issued actions through the real execution path.
            previous = issued
            phase = model.advance_phase(phase,torch.tensor([False]))


if __name__ == '__main__':
    main()
