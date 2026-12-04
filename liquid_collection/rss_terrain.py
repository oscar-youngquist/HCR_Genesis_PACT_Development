"""Evaluation-only geometry. Production terrain generation is untouched."""
import math
import torch


def sample_base_terrain(xy,heightfield,cfg):
    """World XY -> heightfield [x,y], whose world origin is (-border,-border).

    Piecewise-linear surface matching Genesis's (00,11,01)/(00,10,11)
    triangles. The installed Terrain builder does not shift steep vertices.
    Border samples are deliberately unavailable even if the heightfield has them.
    """
    finite=torch.isfinite(xy).all(-1)
    safe=torch.where(finite[:,None],xy,torch.zeros_like(xy))
    row=torch.floor(safe[:,0]/cfg.terrain_length).long()
    col=torch.floor(safe[:,1]/cfg.terrain_width).long()
    inside=finite&(row>=0)&(row<cfg.num_rows)&(col>=0)&(col<cfg.num_cols)
    grid=(safe+cfg.border_size)/cfg.horizontal_scale
    index=torch.floor(grid).long()
    covered=(index[:,0]>=0)&(index[:,1]>=0)&(index[:,0]<heightfield.shape[0]-1)&(index[:,1]<heightfield.shape[1]-1)
    x=index[:,0].clamp(0,heightfield.shape[0]-2);y=index[:,1].clamp(0,heightfield.shape[1]-2)
    frac=(grid-index).clamp(0,1);a,b=frac.unbind(-1)
    z=torch.where(a>=b,(1-a)*heightfield[x,y]+(a-b)*heightfield[x+1,y]+b*heightfield[x+1,y+1],
                  (1-b)*heightfield[x,y]+(b-a)*heightfield[x,y+1]+a*heightfield[x+1,y+1])*cfg.vertical_scale
    valid=inside&covered&torch.isfinite(z)
    return torch.where(inside,row,-1),torch.where(inside,col,-1),torch.where(valid,z,float('nan')),valid


class TerrainTravel:
    """Bounded control-rate history. Codes: -1 unavailable, 0 still, 1 level,
    2 ascending, 3 descending. Net XY displacement; all window samples valid.
    """
    def __init__(self,n,device,dt,window_s=.5,height_deadband_m=.01,displacement_deadband_m=.02):
        self.steps=max(1,math.ceil(window_s/dt));self.duration=self.steps*dt
        self.height_deadband=height_deadband_m;self.displacement_deadband=displacement_deadband_m
        self.xy=torch.zeros(self.steps+1,n,2,device=device)
        self.height=torch.zeros(self.steps+1,n,device=device)
        self.valid=torch.zeros(self.steps+1,n,device=device,dtype=torch.bool)
        self.index=0

    def reset(self,ids):
        self.valid[:,ids]=False

    def update(self,xy,height,valid):
        i=self.index;old=(i+1)%len(self.valid)
        valid=valid&torch.isfinite(xy).all(-1)&torch.isfinite(height)
        self.xy[i]=xy.detach();self.height[i]=height.detach();self.valid[i]=valid
        ready=self.valid.all(0)
        dh=height-self.height[old];distance=(xy-self.xy[old]).norm(dim=-1)
        moving=distance>self.displacement_deadband
        code=torch.zeros_like(distance,dtype=torch.long)
        code=torch.where(moving,1,code)
        code=torch.where(moving&(dh>self.height_deadband),2,code)
        code=torch.where(moving&(dh< -self.height_deadband),3,code)
        self.index=old
        return dict(terrain_travel_class=torch.where(ready,code,-1),terrain_travel_valid=ready,
            terrain_window_height_change_m=torch.where(ready,dh,float('nan')),
            terrain_window_displacement_m=torch.where(ready,distance,float('nan')))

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
