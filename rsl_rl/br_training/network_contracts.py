"""Fixed affine field transforms and fail-fast tensor contracts (no simulator)."""
import torch


def finite(value, field, iteration=None):
    mask = ~torch.isfinite(value)
    if mask.any():
        rows = mask.reshape(value.shape[0], -1).any(-1).nonzero().flatten()[:8].tolist() if value.ndim else []
        raise FloatingPointError(f'{field}: nonfinite at iteration {iteration}; row/env indices {rows}')
    return value


def affine(value, offset, scale, clip):
    finite(value, 'raw network input')
    out = (value-offset)*scale
    finite(out, 'transformed network input')
    return out.clamp(-clip, clip)
