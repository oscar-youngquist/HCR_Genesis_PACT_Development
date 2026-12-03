"""Batched, allocation-bounded version of the collection coupling reduction.

Native Genesis arrays are particle-major [P,B,3]. No transpose/copy to
environment-major, body-pose readback, CPU transfer or per-particle loop is
needed. Moments accumulate about a fixed world origin; shift once at reporting.
Only inactive particles are masked: nonfinite active data remains visible.
"""
import torch


class ParticleImpulseReduction:
    def __init__(self, positions):
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError('Expected native [particles,environments,3] arrays')
        self.delta = torch.empty_like(positions)
        self.position = torch.empty_like(positions)
        self.cross = torch.empty_like(positions)
        self.inactive = torch.empty(positions.shape[:-1], device=positions.device, dtype=torch.bool)
        self.impulse = torch.empty_like(positions[0])
        self.world_moment = torch.empty_like(self.impulse)

    @torch.no_grad()
    def __call__(self, positions, before, after, mass, active):
        if positions.shape != self.delta.shape or before.shape != positions.shape or after.shape != positions.shape:
            raise ValueError('Particle topology changed within a payload cohort')
        torch.logical_not(active, out=self.inactive)
        torch.sub(before, after, out=self.delta)
        self.delta.mul_(mass.unsqueeze(-1))
        self.delta.masked_fill_(self.inactive.unsqueeze(-1), 0.)
        self.position.copy_(positions).masked_fill_(self.inactive.unsqueeze(-1), 0.)
        torch.linalg.cross(self.position, self.delta, dim=-1, out=self.cross)
        torch.sum(self.delta, dim=0, out=self.impulse)
        torch.sum(self.cross, dim=0, out=self.world_moment)
        # Borrowed workspaces: callers must accumulate/copy before the next call.
        return self.impulse, self.world_moment


class LinkImpulseAudit:
    """Allocation-bounded audit/exclusion for Genesis's negative force buffers.

    All links contribute to the force closure check. Only non-receiving links
    need moment conversion: robot/tank moments come from particle momentum.
    Native arrays are [links,environments,3]; outputs are borrowed workspaces.
    """
    def __init__(self, force, excluded_links):
        self.indices = excluded_links
        self.before_force = torch.empty_like(force)
        self.force = torch.empty_like(force)
        shape = (excluded_links.numel(), *force.shape[1:])
        self.before_moment = force.new_empty(shape)
        self.other_force = force.new_empty(shape)
        self.other_moment = force.new_empty(shape)
        self.origin = force.new_empty(shape)
        self.cross = force.new_empty(shape)
        self.total = torch.empty_like(force[0])
        self.excluded_force = torch.empty_like(self.total)
        self.excluded_moment = torch.empty_like(self.total)

    @torch.no_grad()
    def begin(self, force, moment):
        self.before_force.copy_(force)
        torch.index_select(moment, 0, self.indices, out=self.before_moment)

    @torch.no_grad()
    def end(self, force, moment, origin, dt):
        torch.sub(self.before_force, force, out=self.force)
        self.force.mul_(dt)
        torch.sum(self.force, dim=0, out=self.total)
        torch.index_select(self.force, 0, self.indices, out=self.other_force)
        torch.index_select(moment, 0, self.indices, out=self.other_moment)
        torch.sub(self.before_moment, self.other_moment, out=self.other_moment)
        self.other_moment.mul_(dt)
        torch.index_select(origin, 0, self.indices, out=self.origin)
        torch.linalg.cross(self.origin, self.other_force, dim=-1, out=self.cross)
        self.other_moment.add_(self.cross)
        torch.sum(self.other_force, dim=0, out=self.excluded_force)
        torch.sum(self.other_moment, dim=0, out=self.excluded_moment)
        return self.total, self.excluded_force, self.excluded_moment
