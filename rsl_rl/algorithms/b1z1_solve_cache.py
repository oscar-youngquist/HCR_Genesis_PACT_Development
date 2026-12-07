"""Detached solve factors owned by one measured-state mechanics packet."""
import torch


@torch.no_grad()
def factor_mechanics(terms, *, positive_definite=False):
    if positive_definite:
        factor, info = torch.linalg.cholesky_ex(terms.mass_matrix)
        terms.mass_cholesky = factor.detach()
    else:
        factor, pivots, info = torch.linalg.lu_factor_ex(terms.mass_matrix, check_errors=True)
        terms.mass_lu, terms.mass_pivots = factor.detach(), pivots
    # Keep a trailing dimension for the existing cache row/finite-value checks.
    terms.mass_factor_info = info[:, None]
    return terms


def solve_mass(terms, rhs):
    """Only the RHS carries gradients, including learned forces and actions."""
    rhs = rhs.unsqueeze(-1)
    if hasattr(terms, 'mass_cholesky'):
        # Two batched triangular solves avoid cholesky_solve's slow CUDA path
        # for the many small (25x25) systems used here; never form an inverse.
        factor = terms.mass_cholesky
        intermediate = torch.linalg.solve_triangular(factor, rhs, upper=False)
        result = torch.linalg.solve_triangular(factor.mT, intermediate, upper=True)
    elif hasattr(terms, 'mass_lu'):
        result = torch.linalg.lu_solve(terms.mass_lu, terms.mass_pivots, rhs)
    else:
        # Standalone analytical callers may not have a rollout cache.
        result = torch.linalg.solve(terms.mass_matrix, rhs)
    return result.squeeze(-1)
