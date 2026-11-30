"""Version-1 fixed network boundary. Raw storage/labels remain in physical units.

References are fixed task nominal values, never randomized per-environment values.
Mass features are ratios to 1 kg (links/tray) or 6 kg (base), CoM to 0.1 m.
Load features: position / 0.5 m, velocity / 1 m/s, mass / 5 kg; outputs stay SI.
"""
import torch
import math
from torch import nn
from rsl_rl.br_training.network_contracts import affine, finite


def defaults():
    return dict(version=1, nominal_pose=[0.,.8,-1.5]*4, dof_pos=1.,dof_vel=.05,
        ang_vel=.25,lin_vel=1.,height_measurements=5.,height_center=.5,
        torque=.025,grf=.01,control_dt=.02,joint_acceleration=.001,
        kp_reference=[20.]*12,kd_reference=[.5]*12,link_mass_reference=1.,
        base_mass_reference=6.,com_magnitude=.1,tray_mass_reference=1.,
        load_scale=[2.,2.,2.,1.,1.,1.,.2],clip=100.)


def from_environment(cfg):
    result=defaults(); scales=cfg.normalization.obs_scales
    for key in ('dof_pos','dof_vel','ang_vel','lin_vel','height_measurements'):
        result[key]=float(getattr(scales,key))
    result['grf']=float(getattr(scales,'grf',result['grf']))
    result['torque']=float(getattr(scales,'dof_tau',result['torque']))
    joints=cfg.asset.dof_names
    result['nominal_pose']=[cfg.init_state.default_joint_angles[k] for k in joints]
    for name, gains in (('kp_reference',cfg.control.stiffness),('kd_reference',cfg.control.damping)):
        result[name]=[next(v for k,v in gains.items() if k in j) for j in joints]
    result['control_dt']=cfg.control.dt
    result['joint_acceleration']=cfg.control.dt*result['dof_vel']
    result['clip']=cfg.normalization.clip_observations
    return result


class BRInputTransform(nn.Module):
    def __init__(self,schema,settings):
        super().__init__(); self.schema=schema; self.settings=settings; c=settings
        if c['version']!=1: raise ValueError('Unsupported BR input transform version')
        for key in ('clip','dof_pos','dof_vel','ang_vel','lin_vel','height_measurements','torque','grf','control_dt','joint_acceleration'):
            if not math.isfinite(c[key]) or c[key]<=0: raise ValueError('Invalid BR transform scale: '+key)
        offset=torch.zeros(45); scale=torch.ones(45)
        offset[9:21]=torch.tensor(c['nominal_pose'])
        scale[:3]=c['ang_vel'];scale[6:9]=torch.tensor([c['lin_vel'],c['lin_vel'],c['ang_vel']])
        scale[9:21]=c['dof_pos'];scale[21:33]=c['dof_vel']
        self.register_buffer('observation_offset',offset); self.register_buffer('observation_scale',scale)
        so=torch.zeros(schema.state_dim); ss=torch.ones_like(so);so[:45]=offset;ss[:45]=scale
        start=45
        for f in schema.state_fields[1:]:
            sl=slice(start,start+f.width);start+=f.width
            ss[sl]={'linear_velocity_B':c['lin_vel'],'terrain_heights':c['height_measurements'],
                'joint_torque':c['torque'],'joint_acceleration':c['joint_acceleration'],
                'foot_contact_force_B':c['grf']}[f.name]
            if f.name=='terrain_heights': so[sl]=c['height_center']
        self.register_buffer('state_offset',so);self.register_buffer('state_scale',ss)
        scales=[]
        refs={'joint_kp':c['kp_reference'],'joint_kd':c['kd_reference'],
              'motor_strength':1.,'leg_link_mass':c['link_mass_reference'],
              'leg_link_com':c['com_magnitude'],'base_mass':c['base_mass_reference'],
              'base_com':c['com_magnitude'],'tray_mass':c['tray_mass_reference']}
        for f in schema.parameter_fields:
            if f.name not in refs: raise ValueError(f'No fixed normalization for parameter {f.name}')
            ref=torch.as_tensor(refs[f.name]).expand(f.width)
            if not torch.isfinite(ref).all() or (ref<=0).any(): raise ValueError('Input references must be positive finite')
            scales.append(1/ref)
        self.register_buffer('parameter_scale',torch.cat(scales))
        self.register_buffer('load_scale',torch.tensor(c['load_scale']))
        for name,x in self.named_buffers(): finite(x,name)

    def observations(self,x): return affine(x,self.observation_offset,self.observation_scale,self.settings['clip'])
    def state(self,x):
        out=affine(x,self.state_offset,self.state_scale,self.settings['clip'])
        width=len(self.schema.terrain_points_x)*len(self.schema.terrain_points_y)
        if width:
            # HardPACT centers height at 0.5 m and clips the offset to +/-1 m.
            out=torch.cat((out[:,:48],out[:,48:48+width].clamp(
                -self.settings['height_measurements'],self.settings['height_measurements']),out[:,48+width:]),-1)
        return out
    def parameters_input(self,x): return affine(x,0.,self.parameter_scale,self.settings['clip'])
    def load(self,x): return affine(x,0.,self.load_scale,self.settings['clip'])
    def history(self,x,valid=None):
        frames=x.reshape(x.shape[0],-1,45)
        if valid is None:
            if (frames==0).all(-1).any():
                raise ValueError('Zero/padded history requires explicit history_valid [N,H], including deployment')
            valid=torch.ones(frames.shape[:2],dtype=torch.bool,device=x.device)
        if valid.shape!=frames.shape[:2] or valid.dtype!=torch.bool: raise ValueError('Explicit history validity must be bool [N,H]')
        # Missing frames are zero in FEATURE space, not fictitious -nominal poses.
        out=self.observations(torch.where(valid[...,None],frames,0.))
        return torch.where(valid[...,None],out,0.).flatten(1)
