"""Evaluation-only Isaac Lab hooks. No production adapter or TCN bundle edits."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .replay_common import combine_inertia, tank_inertia, sha


def add_dry_tank(sim, payload, mount_height):
    """Rigidly combine dry shell with torso inertia, never liquid mass.

    PhysX CoM quaternion is XYZW; the tensor API's inertia matrix is already
    expressed in rigid-body-prim axes about CoM (api.py get/set_inertias).
    set_inertias computes the principal-axis orientation itself.
    Read back the full equivalent tensor, not just eigenvalue ordering.
    No extra tank-terrain collision shapes are introduced (documented limitation).
    """
    import torch
    view=sim._robot.root_physx_view; index=sim._base_link_index
    masses=view.get_masses().clone(); coms=view.get_coms().clone(); inertias=view.get_inertias().clone()
    base_mass=float(masses[0,index]); c=coms[0,index].cpu().numpy()
    inertia=inertias[0,index].cpu().numpy().reshape(3,3).T
    tm,tc,ti=tank_inertia(payload,mount_height)
    mass,centre,total=combine_inertia([base_mass,tm],[c[:3],tc],[inertia,ti])
    masses[:,index]=mass
    coms[:,index,:3]=torch.as_tensor(centre,dtype=coms.dtype,device=coms.device)
    inertias[:,index]=torch.as_tensor(total.T.reshape(9),dtype=inertias.dtype,device=inertias.device)
    ids=torch.arange(len(masses),device='cpu',dtype=torch.int32)
    view.set_masses(masses,ids); view.set_coms(coms,ids); view.set_inertias(inertias,ids)
    np.testing.assert_allclose(view.get_masses()[:,index].cpu(),mass,rtol=1e-6)
    observed_c=view.get_coms()[0,index].cpu().numpy()
    observed_i=view.get_inertias()[0,index].cpu().numpy().reshape(3,3).T
    np.testing.assert_allclose(observed_i,total,rtol=2e-5,atol=1e-7)
    np.testing.assert_allclose(observed_c[:3],centre,atol=1e-7)
    return dict(original_base_mass_kg=base_mass,dry_tank_mass_kg=tm,combined_base_mass_kg=mass,
                com_body_m=centre.tolist(),inertia_body_kg_m2=total.tolist(),readback_verified=True,
                limitation='dry shell rigid inertia only; no additional shell-ground collision geometry')


def archived_terrain(path):
    """Reconstruct the collection heightfield as a triangle mesh, not a new sample."""
    data=np.load(Path(path)/'terrain.npz')
    heights=data['heights']; hs=float(data['horizontal_scale']); vs=float(data['vertical_scale'])
    # Genesis heightfield is piecewise triangular; preserve height samples.
    # Different backend contact discretization is not claimed to be identical.
    import trimesh
    x,y=np.meshgrid(np.arange(heights.shape[0])*hs,np.arange(heights.shape[1])*hs,indexing='ij')
    vertices=np.stack((x,y,heights*vs),-1).reshape(-1,3)
    indices=np.arange(heights.size).reshape(heights.shape)
    a=indices[:-1,:-1].ravel();b=indices[1:,:-1].ravel();c=indices[:-1,1:].ravel();d=indices[1:,1:].ravel()
    faces=np.concatenate((np.stack((a,b,c),-1),np.stack((b,d,c),-1)))
    edge=np.zeros_like(heights,dtype=bool)
    threshold=max(1,int(.04/vs))
    dx=np.abs(np.diff(heights.astype(float),axis=0))>threshold
    dy=np.abs(np.diff(heights.astype(float),axis=1))>threshold
    edge[:-1,:]|=dx; edge[1:,:]|=dx
    edge[:,:-1]|=dy; edge[:,1:]|=dy
    return SimpleNamespace(terrain_mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False),
        heightsamples=heights,height_field_raw=heights,tot_rows=heights.shape[0],tot_cols=heights.shape[1],
        env_origins=data['origins'],env_length=8.,env_width=8.,edge_mask=edge)


def configure_campaign(cfg, path):
    from legged_gym.scripts.play_pact_water import apply_reset_termination
    from liquid_collection.adapters import restore_scope
    path=Path(path); job=json.loads((path/'job.json').read_text())
    resolved=json.loads((path/'resolved.json').read_text())
    restore_scope(cfg,job['selected']['policy']['config'])
    for key,value in resolved['config']['terrain'].items():
        if not isinstance(value,dict): setattr(cfg.terrain,key,value)
    cfg.terrain.mesh_type='trimesh'
    cfg.terrain.curriculum=cfg.commands.curriculum=False
    cfg.terrain.reset_out_of_bounds=False
    apply_reset_termination(cfg)
    cfg.asset.terminate_after_contacts_on=[n for n in cfg.asset.terminate_after_contacts_on
        if not any(k in n.lower() for k in ('base','head','thigh'))]
    cfg.env.episode_length_s=20.
    # Purely local import replacement, applied before constructing this process's
    # sole simulator. It never writes to the shared backend implementation.
    import legged_gym.simulator.isaaclab_simulator as backend
    backend.Terrain=lambda _:archived_terrain(path)
    return job,resolved
