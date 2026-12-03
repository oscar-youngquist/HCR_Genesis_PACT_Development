"""Opt-in collection overrides; never change training or ordinary play defaults."""
import math


def configure(cfg, job):
    options = job.get('long_trajectory')
    if options is None:
        return
    rows = options['terrain_tiles_per_axis']
    if not isinstance(rows, int) or rows < 4 or rows % 2:
        raise ValueError('Long terrain requires an even tile count >= 4')
    low, high = options['mass_bounds_kg']
    if not all(math.isfinite(x) for x in (low, high)) or not 0 < low < high:
        raise ValueError('Invalid liquid mass bounds')
    cfg.terrain.num_rows = cfg.terrain.num_cols = rows
    cfg.terrain.reset_out_of_bounds = False
    cfg.terrain.disable_boundary_teleport = True
    cfg.liquid.resample_terrain_on_reset = False
    cfg.asset.terminate_after_contacts_on = [name for name in cfg.asset.terminate_after_contacts_on
        if not any(part in name.lower() for part in ('base', 'head', 'thigh'))]


def initialize(env, job):
    """Select central terrain cells before the adapter's physical reset."""
    options = job.get('long_trajectory')
    if options is None:
        return
    import torch
    sim = env.simulator
    if not sim.custom_origins:
        raise ValueError('Long-trajectory collection requires generated terrain')
    center = options['terrain_tiles_per_axis']//2
    sim._terrain_levels[:] = torch.randint(center-1, center+1, (env.num_envs,), device=env.device)
    sim._terrain_types[:] = torch.randint(center-1, center+1, (env.num_envs,), device=env.device)
    sim._env_origins[:] = sim._terrain_origins[sim._terrain_levels, sim._terrain_types]
    if hasattr(env, 'env_origins'):
        env.env_origins[:] = sim._env_origins
    # Validate actual solver masses, not continuum volume or nominal litres.
    masses = sim._scene.sim.sph_solver.particles_info.mass.to_torch(device=env.device)
    mass = float(masses.sum())
    low, high = options['mass_bounds_kg']
    if not math.isfinite(mass) or not low <= mass <= high:
        raise ValueError(f'Realized SPH mass {mass} kg outside [{low}, {high}]')
    return mass
