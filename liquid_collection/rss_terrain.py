"""Evaluation-only geometry. Production terrain generation is untouched."""
def corridor_bounds(origins,tile,rows):
    """Start in row zero; permit forward traversal of all same-family rows."""
    lower=origins[...,:2]-tile/2
    upper=origins[...,:2]+tile/2
    upper[...,0]+=(rows-1)*tile[0]
    return lower,upper

def make_experiment_terrain(owner,family,spec):
    from legged_gym.utils import terrain_utils as u
    terrain=u.SubTerrain('terrain',width=owner.width_per_env_pixels,length=owner.width_per_env_pixels,
        vertical_scale=owner.cfg.vertical_scale,horizontal_scale=owner.cfg.horizontal_scale)
    common=dict(platform_size=owner.platform_size,terrain_type=owner.type)
    if family=='slope':u.pyramid_sloped_terrain(terrain,slope=spec['slope_grade'],**common)
    elif family=='rough':u.random_uniform_terrain(terrain,min_height=-spec['rough_amplitude_m'],
        max_height=spec['rough_amplitude_m'],step=spec['rough_step_m'],downsampled_scale=spec['rough_downsample_m'],terrain_type=owner.type)
    elif family in ('stairs_down','stairs_up'):
        stair=spec[family]
        u.pyramid_stairs_terrain(terrain,step_width=stair['tread_width_m'],
            step_height=stair['step_height_m']*(-1 if family=='stairs_down' else 1),**common)
    elif family=='discrete_obstacles':
        u.discrete_obstacles_terrain(terrain,spec['obstacle_amplitude_m'],*spec['obstacle_size_range_m'],spec['obstacle_count'],**common)
    else:raise ValueError(f'Unsupported terrain {family}')
    return terrain
