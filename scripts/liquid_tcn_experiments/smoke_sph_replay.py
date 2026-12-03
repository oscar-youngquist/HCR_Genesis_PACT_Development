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
    p.add_argument('--campaign', action='store_true', help='Permit up to 20 s; retain the same audited replay path')
    a=p.parse_args()
    if not 0<a.seconds<=(20 if a.campaign else 2): p.error('Invalid replay duration')
    if not 0<a.physics_dt<=.005 or a.substeps<1: p.error('Invalid physics clock')
    import numpy as np
    import torch
    import genesis as gs
    import importlib.metadata
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from liquid_collection.payload import geometry
    from liquid_collection.physics import rotate, coupling_impulse, aggregates
    from scripts.liquid_tcn_experiments.replay_common import MotionSpline, sha, VERSION, genesis_free_velocity
    trace=np.load(a.motion); prop=np.load(a.properties)['properties'][0]
    ts=trace['time']; xyz=trace['position'][:,0]; quat=trace['quaternion_wxyz'][:,0]
    if len(ts)<3 or not np.all(np.diff(ts)>0): raise ValueError('Need a monotonic owned trajectory')
    spline=MotionSpline(trace)
    position,rotation=spline.position,spline.rotation
    payload=dict(rho=prop[0],mu=prop[1],gamma=prop[2],offset=prop[22],
        scale_x=prop[19],scale_y=prop[20],scale_z=prop[21],mount_offset=prop[12:14].tolist())
    geom=geometry(payload,prop[14])
    np.testing.assert_allclose(geom['fill_size'],prop[9:12],rtol=1e-5)
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='started',scope='prescribed-container SPH replay; no robot/SPH feedback',
                version=VERSION, motion_sha256=sha(a.motion), properties_sha256=sha(a.properties),
                script_sha256=sha(__file__), interpolation=spline.audit(),
                versions={k:importlib.metadata.version(k) for k in ('genesis-world','torch','numpy')},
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
            # Genesis FREE joint: world translation, BODY-axis rotational
            # coordinates (rigid_solver_decomp.py forward cdof_ang=xmat_T).
            # get_ang() returns world angular velocity; validate it below.
            carrier.set_dofs_velocity(genesis_free_velocity(q,v))
            return x,q,v
        local=fluid.get_particles_pos().clone()
        x,q,v=impose(0.)
        relative=rotate(q[:,None],local)
        fluid.set_particles_pos(x[:,None]+relative)
        fluid.set_particles_vel(v[:,None,:3]+torch.cross(v[:,None,3:].expand_as(relative),relative,dim=-1))
        native_dt=a.physics_dt/a.substeps; tick=[0]
        stable_dt=.01*(2*float(prop[23]))**2/float(prop[1])
        if native_dt>stable_dt: raise ValueError('Native timestep exceeds installed viscosity criterion')
        width=round(.005/native_dt)
        if not np.isclose(width*native_dt,.005): raise ValueError('Native dt must divide 5 ms')
        mass_original=masses.reshape(1,-1)
        gravity=torch.tensor([[0.,0.,-9.81]],device=device)
        targets=[]; states=[]; masks=[]; closures=[]
        impulses=torch.zeros(1,6,device=device,dtype=torch.float64)
        closure=torch.zeros_like(impulses)
        max_pose_error=torch.zeros((),device=device)
        max_twist_error=torch.zeros((),device=device)
        def state(t):
            x,q,v=pose(t)
            points=fluid.get_particles_pos();vel=fluid.get_particles_vel()
            result=aggregates(points,vel,mass_original,x,q,v[:,:3],v[:,3:])
            local=rotate(q[:,None],points-x[:,None],True)
            lower=local.new_tensor(geom['outer_lower_B']);upper=local.new_tensor(geom['outer_upper_B'])
            valid=torch.isfinite(points).all() & torch.isfinite(vel).all() & fluid.get_particles_active().all()
            valid &= ((local>=lower)&(local<=upper)).all()
            return result,valid
        initial,initial_valid=state(0.)
        def save(t,s,valid):
            x,q,v=pose(t)
            max_pose_error.copy_(torch.maximum(max_pose_error,(carrier.get_pos()-x).abs().max()))
            twist=torch.cat((carrier.get_vel(),carrier.get_ang()),-1)
            max_twist_error.copy_(torch.maximum(max_twist_error,(twist-v).abs().max()))
            f=impulses[:,:3].float()/.005
            moment=(impulses[:,3:].float()/.005-torch.cross(x,f,dim=-1))
            targets.append(torch.stack((rotate(q,f,True),rotate(q,moment,True),s['r_B'],s['v_B'],s['S_B']),1))
            states.append(torch.cat((x,q,v),-1))
            masks.append(valid.clone());closures.append(closure.clone()/.005)
            impulses.zero_();closure.zero_()
        save(0.,initial,initial_valid)
        original=scene.sim.coupler.couple
        interval_impulse=[None]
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
            force,moment,world_moment=coupling_impulse(torch.where(active[...,None],points,0.),
                torch.where(active[...,None],before,0.),torch.where(active[...,None],after,0.),mass,x)
            interval_impulse[0]=torch.cat((force,world_moment),-1)
        scene.sim.coupler.couple=couple
        # The rigid integration happens before coupling. Override its resulting
        # pose/twist at coupling, then set the endpoint again before readback.
        # Reaction is measured independently from fluid momentum changes.
        original_substep=scene.sim.substep
        previous=[initial];interval_valid=[initial_valid]
        def substep(f):
            start_state=previous[0]
            original_substep(f)
            tick[0]+=1
            t=tick[0]*native_dt
            x,q,v=impose(t)
            end,valid=state(t)
            balance_f=mass_original.sum()*gravity*native_dt-(end['momentum_W']-start_state['momentum_W'])
            balance_m=torch.cross(start_state['com_W'],mass_original.sum()*gravity,dim=-1)*native_dt-(
                end['angular_momentum_world_origin_W']-start_state['angular_momentum_world_origin_W'])
            impulses.add_(interval_impulse[0].double())
            closure.add_(torch.cat((balance_f,balance_m),-1).double()-interval_impulse[0].double())
            interval_valid[0]=interval_valid[0]&valid
            if tick[0]%width==0:
                save(t,end,interval_valid[0]);interval_valid[0]=valid
            previous[0]=end
        scene.sim.substep=substep
        # Complete 5 ms label intervals, without extrapolation beyond final pose.
        duration=np.floor((min(a.seconds,float(ts[-1]))+1e-9)/.01)*.01
        steps=round(duration/a.physics_dt)
        for _ in range(steps): scene.step()
        labels=torch.stack(targets).cpu().numpy();state_array=torch.stack(states).cpu().numpy()
        valid=torch.stack(masks).cpu().numpy();residual=torch.stack(closures).cpu().numpy()
        if not np.isfinite(labels).all(): raise ValueError('Nonfinite SPH reactions')
        if float(max_pose_error)>1e-5 or float(max_twist_error)>1e-4:
            raise ValueError(f'Prescribed pose/twist readback mismatch: {max_pose_error}, {max_twist_error}')
        np.savez_compressed(a.output/'reactions.npz',targets=labels,states=state_array,valid=valid,
            closure_world=residual,time=np.arange(len(labels))*.005,properties=prop,
            wrench_B=labels[1:,:,:2].reshape(-1,1,6))
        report.update(status='passed',native_steps=tick[0],elapsed_seconds=time.perf_counter()-start,
            physics_dt=a.physics_dt,substeps=a.substeps,native_dt=native_dt,
            label_dt=.005,valid_endpoints=int(valid.sum()),total_endpoints=len(valid),
            imposed_position_max_error_m=float(max_pose_error),imposed_twist_max_error=float(max_twist_error),
            force_closure_rms_N=np.sqrt(np.mean(residual[1:,:,:3]**2,axis=(0,1))).tolist(),
            moment_closure_world_rms_Nm=np.sqrt(np.mean(residual[1:,:,3:]**2,axis=(0,1))).tolist(),
            assumptions=['startup initialized with rigid co-motion, no settled prehistory',
                'kinematic trajectory replay, not a second closed-loop robot',
                'coupling impulse measured before/after particle collision; closure independently from total momenta',
                'all five labels at 200 Hz; wrench averages shifted to endpoint base origin/axes'])
    except Exception as exc:
        import traceback
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
