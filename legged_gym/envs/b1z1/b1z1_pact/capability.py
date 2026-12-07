"""Detached, realized pre-load checks; geometric guidance, not IK certification."""
import torch
from ..directional_compliance import heading,rotate_yaw,task_position,directional_probe,workspace_gate,signed_response
from legged_gym.utils.math_utils import quat_apply


@torch.no_grad()
def qualify(env,ids,direction,force,family,coefficient):
    sim=env.simulator;c=env.compliance;cfg=env.cfg.compliance
    full=sim.dof_pos[ids];q=full[:,c.arm_ids]
    limits=getattr(sim,'dof_pos_limits_hard',sim.dof_pos_limits)
    limits=limits.expand(env.num_envs,-1,-1) if limits.ndim==2 else limits
    limits=limits[ids][:,c.arm_ids]
    _,j,arm,legs=c.geometry.forward(full)
    quat=sim.base_quat[ids];base=sim.base_pos[ids];yaw=heading(quat)
    j=rotate_yaw(quat_apply(quat[:,None].expand(-1,j.shape[-1],-1).reshape(-1,4),
        j.transpose(1,2).reshape(-1,3)).reshape(len(ids),-1,3),yaw,True).transpose(1,2)
    measured=task_position(sim.ee_pos[ids],base,yaw)
    demand=direction*cfg.probe_distance
    _,joint,_=directional_probe(j,q,limits,demand,cfg)
    workspace=workspace_gate(measured,demand,c.center()[ids],c.bounds,cfg.workspace_margin)
    collision=c.geometry.handoff_paths(demand[:,None],measured,measured,arm,legs,base,quat,yaw,cfg.collision_margin)[:,0]
    nominal=c.nominal(0)[0][ids]
    profile=c.profile[ids,:6]
    # Protected pairs still need counterfactual yielding headroom; otherwise
    # protection could be confounded with absence of available arm travel.
    counterfactual=profile.clone()
    selected=2*torch.arange(3,device=ids.device)[None]+(direction>0).long()
    values=counterfactual.gather(1,selected)
    values=torch.where((family==1)[:,None],coefficient[:,None].expand_as(values),values)
    counterfactual.scatter_(1,selected,values)
    offset=signed_response(direction*force[:,None],counterfactual,cfg.ee_gain)
    _,travel_ok,error=c.geometry.travel_witness(nominal+offset,q,j,limits,measured,base,quat,yaw)
    ample=(joint<.1)&(workspace<.1)&(collision<.1)&travel_ok
    restricted=torch.maximum(torch.maximum(joint,workspace),collision)>.5
    # Never turn a failed "restricted" setup into a force event with that label.
    adequate=torch.where(family==2,restricted,ample)
    adequate=torch.where(family==4,torch.ones_like(adequate),adequate)
    return adequate,torch.stack((joint,workspace,collision,error),-1)
