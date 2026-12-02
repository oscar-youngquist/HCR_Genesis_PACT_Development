"""Bounded prescribed-container SPH replay prototype, not campaign approval.

Replays a single smoke trajectory. Cubic Hermite position interpolation and a
rotation spline define consistent imposed velocities at native coupling times.
Only particle velocity changes inside the existing coupler enter reaction labels.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import shlex


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--properties',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=.1)
    p.add_argument('--physics-dt',type=float,default=.002,
                   help='Go2 DACT collection physics dt; separate from recorded TCN cadence')
    p.add_argument('--substeps',type=int,default=4)
    a=p.parse_args()
    if not 0<a.seconds<=2: p.error('Smoke replay limited to two seconds')
    if not 0<a.physics_dt<=.005 or a.substeps<1: p.error('Invalid physics clock')
    import numpy as np
    import torch
    from scipy.interpolate import CubicHermiteSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    import genesis as gs
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from liquid_collection.payload import geometry
    from liquid_collection.physics import rotate, coupling_impulse
    trace=np.load(a.motion); prop=np.load(a.properties)['properties'][0]
    ts=trace['time']; xyz=trace['position'][:,0]; quat=trace['quaternion_wxyz'][:,0]
    if len(ts)<3 or not np.all(np.diff(ts)>0): raise ValueError('Need a monotonic owned trajectory')
    position=CubicHermiteSpline(ts,xyz,trace['velocity_world'][:,0,:3])
    rotation=RotationSpline(ts,Rotation.from_quat(quat[:,[1,2,3,0]]))
    payload=dict(rho=prop[0],mu=prop[1],gamma=prop[2],offset=prop[22],
        scale_x=prop[19],scale_y=prop[20],scale_z=prop[21],mount_offset=prop[12:14].tolist())
    geom=geometry(payload,prop[14])
    np.testing.assert_allclose(geom['fill_size'],prop[9:12],rtol=1e-5)
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='started',scope='prescribed-container smoke only',
                command=shlex.join([sys.executable,*sys.argv]))
    start=time.perf_counter()
    try:
        gs.init(backend=gs.gpu,logging_level='warning')
        scene=gs.Scene(sim_options=gs.options.SimOptions(dt=a.physics_dt,substeps=a.substeps),
            sph_options=gs.options.SPHOptions(particle_size=float(prop[23]),
                lower_bound=tuple(np.minimum(xyz.min(0),0.)-1.),
                upper_bound=tuple(np.maximum(xyz.max(0),0.)+1.)),
            show_viewer=False)
        carrier=scene.add_entity(material=gs.materials.Rigid(needs_coup=False),
            morph=gs.morphs.Box(size=(.01,.01,.01),collision=False,visualization=True))
        for axis in range(3):
            for side,sign in (('lower_B',1.),('upper_B',-1.)):
                normal=[0.,0.,0.];normal[axis]=sign
                point=list(geom['fill_center_B']);point[axis]=geom[side][axis]
                wall=scene.add_entity(material=gs.materials.Rigid(rho=0.,needs_coup=True,coup_softness=.005),
                    morph=gs.morphs.Plane(pos=tuple(point),normal=tuple(normal),
                        plane_size=(.5,.5),visualization=False,batch_fixed_verts=True,
                        contype=1<<30,conaffinity=0))
                wall.attach(carrier,carrier.links[0].name)
        fluid=scene.add_entity(material=gs.materials.SPH.Liquid(rho=float(prop[0]),
                mu=float(prop[1]),gamma=float(prop[2])),
            morph=gs.morphs.Box(pos=tuple(geom['fill_center_B']),size=tuple(geom['fill_size'])))
        scene.build(n_envs=1)
        device='cuda:0'
        sph=scene.sim.sph_solver
        masses=sph.particles_info.mass.to_torch(device=device)
        actual=float(masses.sum())
        report.update(actual_mass_kg=actual,conditioned_mass_kg=float(prop[3]))
        # Never silently compare different discretized liquid masses.
        if not np.isclose(actual,prop[3],rtol=1e-5,atol=1e-6):
            raise ValueError(f'SPH mass {actual} != model conditioning mass {prop[3]}')
        def pose(t):
            rot=rotation(t);q=rot.as_quat()[[3,0,1,2]]
            v=np.concatenate((position(t,1),rot.apply(rotation(t,1))))
            return tuple(torch.tensor(x[None],device=device,dtype=torch.float32)
                for x in (position(t),q,v))
        def impose(t):
            x,q,v=pose(t)
            carrier.set_pos(x,zero_velocity=False)
            carrier.set_quat(q,zero_velocity=False)
            carrier.set_dofs_velocity(v)
            return x,q,v
        local=fluid.get_particles_pos().clone()
        x,q,v=impose(0.)
        relative=rotate(q[:,None],local)
        fluid.set_particles_pos(x[:,None]+relative)
        fluid.set_particles_vel(v[:,None,:3]+torch.cross(v[:,None,3:].expand_as(relative),relative,dim=-1))
        native_dt=a.physics_dt/a.substeps; tick=[0]; rows=[]
        original=scene.sim.coupler.couple
        def couple(f):
            t=(tick[0]+1)*native_dt
            x,q,v=impose(t)
            active=sph.particles_ng_reordered.active.to_torch(device=device).T.bool()
            mass=sph.particles_info_reordered.mass.to_torch(device=device).T
            mass=torch.where(active,mass,0.)
            points=sph.particles_reordered.pos.to_torch(device=device).transpose(0,1)
            before=sph.particles_reordered.vel.to_torch(device=device).transpose(0,1)
            original(f)
            after=sph.particles_reordered.vel.to_torch(device=device).transpose(0,1)
            force,moment,_=coupling_impulse(torch.where(active[...,None],points,0.),
                torch.where(active[...,None],before,0.),torch.where(active[...,None],after,0.),mass,x)
            rows.append(torch.cat((rotate(q,force,True),rotate(q,moment,True)),-1)/native_dt)
            tick[0]+=1
        scene.sim.coupler.couple=couple
        steps=int(min(a.seconds,float(ts[-1]))/a.physics_dt)
        for _ in range(steps): scene.step()
        wrench=torch.stack(rows).cpu().numpy()
        if not np.isfinite(wrench).all(): raise ValueError('Nonfinite SPH reactions')
        np.savez_compressed(a.output/'reactions.npz',wrench_B=wrench,
            time=(np.arange(len(rows))+1)*native_dt,properties=prop)
        report.update(status='passed',native_steps=len(rows),elapsed_seconds=time.perf_counter()-start,
            physics_dt=a.physics_dt,substeps=a.substeps,native_dt=native_dt,
            limitations=['interpolation/conservation sensitivity not validated',
                         'no full-episode comparison yet','startup initialized with rigid co-motion'])
    except Exception as exc:
        import traceback
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
