from types import SimpleNamespace as NS
import pytest
import torch
from liquid_collection.long_trajectory import configure, initialize


def config():
    return NS(terrain=NS(num_rows=2, num_cols=2, reset_out_of_bounds=True),
              liquid=NS(resample_terrain_on_reset=True),
              asset=NS(terminate_after_contacts_on=['base', 'head', 'FR_thigh', 'calf']),
              termination=NS(roll_threshold=.7, height_min=.2))


def test_disabled_parity_and_selective_reset_changes():
    cfg = config(); configure(cfg, {})
    assert cfg.terrain.reset_out_of_bounds and cfg.terrain.num_rows == 2
    configure(cfg, {'long_trajectory': {'mass_bounds_kg': [2.,8.], 'terrain_tiles_per_axis': 8}})
    assert cfg.asset.terminate_after_contacts_on == ['calf']
    assert not cfg.terrain.reset_out_of_bounds
    assert cfg.terrain.disable_boundary_teleport
    assert cfg.terrain.num_rows == cfg.terrain.num_cols == 8
    assert cfg.termination.roll_threshold == .7 and cfg.termination.height_min == .2


def test_mass_readback_and_central_spawn():
    class Mass:
        def to_torch(self, device): return torch.tensor([2., 3.])
    sim = NS(custom_origins=True, _terrain_levels=torch.zeros(1,dtype=torch.long),
        _terrain_types=torch.zeros(1,dtype=torch.long), _env_origins=torch.zeros(1,3),
        _terrain_origins=torch.arange(8*8*3).reshape(8,8,3).float(),
        _scene=NS(sim=NS(sph_solver=NS(particles_info=NS(mass=Mass())))))
    env = NS(simulator=sim, num_envs=1, device='cpu', env_origins=torch.zeros(1,3))
    options = {'long_trajectory': {'mass_bounds_kg': [2.,8.], 'terrain_tiles_per_axis': 8}}
    assert initialize(env, options) == 5.
    assert 3 <= sim._terrain_levels.item() <= 4
    assert 3 <= sim._terrain_types.item() <= 4
    torch.testing.assert_close(env.env_origins,sim._env_origins)
    options['long_trajectory']['mass_bounds_kg'] = [2.,4.]
    with pytest.raises(ValueError, match='Realized SPH mass'):
        initialize(env, options)


def test_crossing_records_flag_without_teleport():
    import ast
    from pathlib import Path
    source = Path(__file__).parents[1]/'legged_gym/simulator/genesis_simulator_pact_nopinn.py'
    tree = ast.parse(source.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == '_check_base_pos_out_of_bound')
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), scope)
    sim = NS(_base_pos=torch.tensor([[101.,0.,.3]]),
             _terrain_x_range=torch.tensor([-32.,32.]), _terrain_y_range=torch.tensor([-32.,32.]),
             _base_pos_out_of_bounds_buf=torch.zeros(1,dtype=torch.bool),
             _cfg=NS(terrain=NS(disable_boundary_teleport=True)))
    original = sim._base_pos.clone()
    scope[fn.name](sim)
    assert sim._base_pos_out_of_bounds_buf.item()
    torch.testing.assert_close(sim._base_pos, original)
