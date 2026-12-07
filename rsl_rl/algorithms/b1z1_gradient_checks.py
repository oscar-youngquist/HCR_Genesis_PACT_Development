"""Batched finite checks at B1Z1 backward/projection boundaries, without hooks."""
import torch


class FiniteGradientCounter:
    def __init__(self, device):
        self.count = torch.zeros((), device=device, dtype=torch.int64)

    @torch.no_grad()
    def __call__(self, gradients):
        values = [g.detach().reshape(-1) for g in gradients if g is not None]
        if values:
            self.count.add_((~torch.isfinite(torch.cat(values))).sum())


def check_gradients(algorithm, gradients):
    observer = getattr(algorithm, 'finite_gradient_counter', None)
    if observer is not None:
        observer(gradients)
