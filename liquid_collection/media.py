"""Opt-in single-environment DACT/SPH source-asset capture (no policy training)."""
import json
import math
from pathlib import Path

CAMERAS = {'wide': (1.3, -1.6, .95), 'oblique': (1.05, -1.25, .75), 'close': (.85, -.95, .70)}


def arguments(p):
    p.add_argument('--record-telemetry', action='store_true', help='Record validated 200 Hz liquid wrench and policy-rate foot contacts')
    p.add_argument('--capture', type=Path, help='New output directory for a media take')
    p.add_argument('--payload-litres', type=int, choices=(2,4,6), default=4)
    p.add_argument('--capture-terrain', choices=('flat','rough','slope','stairs','obstacles'), default='flat')
    p.add_argument('--camera-preset', choices=tuple(CAMERAS), default='wide')
    p.add_argument('--camera-offset', type=float, nargs=3, help='Override follow-camera XYZ offset in metres')
    p.add_argument('--fill-light', type=float, default=0., help='Additional front/side directional-light intensity; 0 preserves lighting')
    p.add_argument('--fill-light-direction', type=float, nargs=3, default=(-.85,.95,-.70), help='World-space direction in which fill-light rays travel')
    p.add_argument('--ambient-light', type=float, default=None, help='Capture-only neutral ambient intensity')
    p.add_argument('--camera-heading-relative', action='store_true')
    p.add_argument('--terrain-difficulty', type=float, default=None, help='Capture-only collection difficulty in [0.1, 1]')
    p.add_argument('--feature-platform', type=float, default=None, help='Capture-only terrain platform width in metres')
    p.add_argument('--excitation', choices=('none','torso_push','liquid_kick'), default='none')
    p.add_argument('--excitation-time', type=float, default=3., help='Seconds after capture begins')
    p.add_argument('--excitation-direction', type=float, nargs=2, default=(0.,1.), help='Horizontal body-frame direction')
    p.add_argument('--push-force', type=float, default=30., help='Newtons')
    p.add_argument('--push-duration', type=float, default=.20)
    p.add_argument('--kick-speed', type=float, default=.20, help='Additive particle velocity in m/s')
    p.add_argument('--event-png-period', type=float, default=.2)
    p.add_argument('--settle-seconds', type=float, default=1.)
    p.add_argument('--fps', type=float, default=50.)
    p.add_argument('--resolution', type=int, nargs=2, default=(1920,1080))


def configure(cfg, visual):
    """Only used for media capture; preserve saved terrain support and dynamics."""
    cfg.viewer.capture_resolution = tuple(visual['resolution'])
    fill=visual.get('fill_light',0.)
    ambient=visual.get('ambient_light')
    if not math.isfinite(fill) or fill<0 or (ambient is not None and (not math.isfinite(ambient) or ambient<0)):
        raise ValueError('Light intensities must be finite and nonnegative')
    direction=tuple(visual.get('fill_light_direction',(-.85,.95,-.70)))
    if not all(math.isfinite(x) for x in direction) or sum(x*x for x in direction)==0:
        raise ValueError('Fill-light direction must be finite and nonzero')
    if fill:
        cfg.viewer.capture_fill_lights=[dict(type='directional',dir=direction,color=(1.,.97,.92),intensity=fill)]
    if ambient is not None:
        cfg.viewer.capture_ambient_light=(ambient,)*3
    terrain = visual['capture_terrain']
    if terrain == 'flat':
        return
    index = {'slope':0, 'rough':1, 'stairs':2, 'obstacles':4}[terrain]
    if cfg.terrain.terrain_proportions[index] <= 0:
        raise ValueError(f'{terrain} outside saved training terrain support')
    cfg.terrain.mesh_type = 'heightfield'
    cfg.terrain.selected = True
    cfg.terrain.border_size = 2.
    options = {
        'rough': dict(type='terrain_utils.random_uniform_terrain', min_height=-.02,
                      max_height=.02, step=.005, downsampled_scale=.2),
        'slope': dict(type='terrain_utils.pyramid_sloped_terrain', slope=.08, platform_size=4.),
        'stairs': dict(type='terrain_utils.pyramid_stairs_terrain', step_width=.4,
                       step_height=-.056, platform_size=4.),
    }
    options['obstacles'] = dict(type='terrain_utils.discrete_obstacles_terrain', max_height=.055, min_size=.4, max_size=1.2, num_rects=80, platform_size=1.)
    difficulty=visual.get('terrain_difficulty')
    if difficulty is not None:
        if not .1 <= difficulty <= 1.:
            raise ValueError('Capture terrain difficulty must be within collection range [0.1, 1]')
        # Same formulas and obstacle footprint as Terrain.make_terrain.
        options['slope']['slope']=.4*difficulty
        options['stairs']['step_height']=-(.04+.16*difficulty)
        options['rough'].update(min_height=-(.02+.10*difficulty),max_height=.02+.10*difficulty)
        options['obstacles'].update(max_height=.04+.16*difficulty,min_size=1.,max_size=2.,num_rects=20)
    cfg.terrain.terrain_kwargs = options[terrain]
    if visual.get('feature_platform') is not None and terrain != 'rough':
        cfg.terrain.terrain_kwargs['platform_size'] = visual['feature_platform']


def commands(env, settle, forward_speed=.45):
    """Update commands before observations, including heading-mode conversion."""
    import torch
    from .physics import rotate
    original = env.compute_observations
    def observations():
        t = float(env.episode_length_buf[0])*env.dt-settle
        vx, yaw = ((0.,0.) if t<0 else (forward_speed,0.) if t<4 else
                   (.4,.18) if t<7 else (max(0., .4*(9-t)/2),0.) if t<9 else (0.,0.))
        bounds=env.command_ranges
        clip=lambda v,k:max(bounds[k][0],min(v,bounds[k][1]))
        env.commands[:,0]=clip(vx,'lin_vel_x'); env.commands[:,1]=clip(0.,'lin_vel_y')
        if env.cfg.commands.heading_command:
            axis=torch.zeros((env.num_envs,3),device=env.device); axis[:,0]=1
            direction=rotate(env.simulator._robot.get_quat(),axis)
            heading=torch.atan2(direction[:,1],direction[:,0])
            target=(heading+2*yaw+torch.pi)%(2*torch.pi)-torch.pi
            env.commands[:,3]=target.clamp(*bounds['heading'])
            error=(env.commands[:,3]-heading+torch.pi)%(2*torch.pi)-torch.pi
            env.commands[:,2]=(.5*error).clamp(*bounds['ang_vel_yaw'])
        else:
            env.commands[:,2]=clip(yaw,'ang_vel_yaw')
        original()
    env.compute_observations=observations
    observations()


def capture(args):
    import os
    import subprocess
    import ast
    from .plan import make_plan
    from .payload import PRESETS
    if args.num_envs != 1:
        raise ValueError('Media capture requires --num-envs 1')
    if args.seed is None:
        raise ValueError('Media capture requires an explicit --seed')
    if min(args.duration,args.fps,*args.resolution)<=0 or args.settle_seconds<0:
        raise ValueError('Invalid capture timing/resolution')
    if args.event_png_period <= 0 or args.push_duration <= 0 or args.push_force < 0 or args.kick_speed < 0:
        raise ValueError('Excitation magnitude/duration and PNG period must be positive')
    if args.excitation != 'none' and (not 0 <= args.excitation_time < args.duration or not any(args.excitation_direction)):
        raise ValueError('Excitation needs a nonzero direction and trigger within capture')
    manifest=args.manifest or Path(__file__).with_name('example_manifest.json')
    plan=make_plan(manifest,seed=args.seed,num_envs=1,episodes=1)
    selected=plan['rounds'][0]
    if selected['policy']['id']!='go2-dact-8000':
        raise ValueError('Media workflow requires go2-dact-8000')
    name={2:'two',4:'four',6:'six'}[args.payload_litres]+'_liters_water_default'
    payload=next(ast.literal_eval(n.value) for n in ast.parse(PRESETS.read_text()).body
                 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    selected['payload']=payload
    job=dict(plan,selected=selected,episode_seconds=args.duration+args.settle_seconds+1)
    visual=dict(media=True,headless=args.headless,save_frame=True,wall_opacity=args.wall_opacity,
                terrain='plane' if args.capture_terrain=='flat' else 'training',
                capture_terrain=args.capture_terrain,resolution=args.resolution,feature_platform=args.feature_platform,terrain_difficulty=args.terrain_difficulty,fill_light=args.fill_light,ambient_light=args.ambient_light,fill_light_direction=args.fill_light_direction)
    if args.dry_run:
        print(json.dumps(dict(job=job,visualization=visual),indent=2)); return
    out=args.capture
    out.mkdir(parents=True,exist_ok=False)
    os.environ['SIMULATOR']='genesis_pact_water'
    os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/liquid-numba')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/liquid-mpl')
    if args.headless: os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    import signal
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Capture interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    import numpy as np
    import torch
    from PIL import Image
    from .adapters import DACTAdapter
    metadata=dict(seed=args.seed,policy_seed=selected['seed'],payload_preset=name,payload=payload,
        policy=selected['policy'],terrain=args.capture_terrain,camera=args.camera_preset,
        camera_offset=args.camera_offset or CAMERAS[args.camera_preset],status='initializing',
        physics=dict(particle_size_m=job['particle_size'],substeps=job['substeps'],contact_geometry=job['contact_geometry'],cavity_coupling=job.get('cavity_coupling'),contact_softness_m=job.get('contact_softness_m')),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        demonstration='DACT/SPH demonstration footage with induced disturbances' if args.excitation!='none' else 'DACT/SPH demonstration footage',
        camera_target_height_m=.03 if args.camera_preset=='close' else .17,
        lighting=dict(fill_intensity=args.fill_light,fill_direction_W=args.fill_light_direction,fill_color=(1.,.97,.92),ambient_intensity=args.ambient_light if args.ambient_light is not None else .1),
        terrain_difficulty=args.terrain_difficulty,
        camera_orientation='heading_relative' if args.camera_heading_relative else 'world_fixed',camera_up_W=(0.,0.,1.),
        camera_heading_relative=args.camera_heading_relative,feature_platform=args.feature_platform,
        excitation=dict(mode=args.excitation,trigger_capture_seconds=args.excitation_time,direction_B=args.excitation_direction,force_N=args.push_force if args.excitation=='torso_push' else None,duration_seconds=args.push_duration if args.excitation=='torso_push' else 0.,kick_speed_m_s=args.kick_speed if args.excitation=='liquid_kick' else None,events=[]),
        fps=args.fps,resolution=args.resolution,frames=[],samples=[])
    def save():
        tmp=out/'manifest.json.tmp';tmp.write_text(json.dumps(metadata,indent=2));tmp.replace(out/'manifest.json')
    save();adapter=DACTAdapter(); recording=False; telemetry=None
    class EndTake(Exception): pass
    try:
        with torch.no_grad():
            env=adapter.initialize(job,visualization=visual);sim=env.simulator
            stride=round(1/(args.fps*env.dt))
            if stride<1 or not math.isclose(stride*env.dt,1/args.fps,abs_tol=1e-8):
                raise ValueError(f'FPS {args.fps} not compatible with policy dt {env.dt}')
            metadata['resolved']=adapter.metadata
            metadata['source_diff']=subprocess.check_output(['git','diff'],text=True)
            from hashlib import sha256
            metadata['capture_code_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
            metadata['policy_dt']=env.dt
            sph=sim._scene.sim.sph_solver
            mass=sph.particles_info.mass.to_torch();rho=sph.particles_info.rho.to_torch()
            metadata.update(actual_mass_kg=float(mass.sum()),actual_volume_m3=float((mass/rho).sum()),particle_count=sim._liquid.n_particles)
            if args.record_telemetry:
                from .media_telemetry import MediaTelemetry
                telemetry=MediaTelemetry(env,out,dict(job,geometry=adapter.metadata['geometry'],snapshots=0,save_mode='200hz'))
                metadata['telemetry']=telemetry.metadata
            original=env.reset_idx
            def stop_before_reset(ids):
                if len(ids):
                    if telemetry is not None: telemetry.terminal(ids)
                    raise EndTake()
                return original(ids)
            env.reset_idx=stop_before_reset
            env.episode_length_buf.zero_();commands(env,args.settle_seconds, .5 if args.capture_terrain in ('slope','stairs') else .45)
            excitation=Excitation(sim,args,metadata['excitation'])
            camera=sim._floating_camera
            settling=math.ceil(args.settle_seconds/env.dt)
            limit=math.ceil(args.duration/env.dt)
            png_every=max(1,round(args.fps*2))
            frame_count=0; thumbs=[]
            for step in range(settling+limit):
                excitation.time=step*env.dt-args.settle_seconds
                adapter.execute()
                if telemetry is not None: telemetry.sample_contacts()
                if step<settling: continue
                if (step-settling)%stride: continue
                center=sim._robot.get_pos().cpu().numpy()[0]+sim._scene.envs_offset[0]
                target=center+np.array([0.,0.,.03 if args.camera_preset=='close' else .17])
                offset=np.asarray(metadata['camera_offset'])
                if args.camera_heading_relative:
                    from .physics import rotate
                    axis=sim._robot.get_pos().new_tensor([[1.,0.,0.]])
                    forward=rotate(sim._robot.get_quat(),axis)[0].cpu().numpy()
                    yaw=math.atan2(forward[1],forward[0])
                    c,s=math.cos(yaw),math.sin(yaw)
                    offset=np.array([c*offset[0]-s*offset[1],s*offset[0]+c*offset[1],offset[2]])
                # Follow translation only unless heading-relative orbit is requested.
                # Explicit world-up prevents camera roll relative to the ground.
                camera.set_pose(pos=target+offset,lookat=target,up=(0.,0.,1.))
                if not recording: camera.start_recording(); recording=True
                rgb,*_=camera.render()
                t=(step+1)*env.dt
                metadata['samples'].append(dict(time=t,video_frame=frame_count,video_time_s=frame_count/args.fps,commands=env.commands[0].cpu().tolist(),
                    robot_position=sim._robot.get_pos()[0].cpu().tolist(),
                    liquid_com_W=(sim._liquid.get_particles_pos()[0]*mass[:,None]).sum(0).div(mass.sum()).cpu().tolist()))
                if args.capture_terrain != 'flat':
                    feet=sim._feet_pos[0]
                    ij=((feet[:,:2]+env.cfg.terrain.border_size)/env.cfg.terrain.horizontal_scale).long()
                    ix=ij[:,0].clamp(0,sim._height_samples.shape[0]-1)
                    iy=ij[:,1].clamp(0,sim._height_samples.shape[1]-1)
                    heights=sim._height_samples[ix,iy]*env.cfg.terrain.vertical_scale
                    metadata['samples'][-1]['terrain_heights_at_feet_m']=heights.cpu().tolist()
                near_event=args.excitation!='none' and abs((step-settling)*env.dt-args.excitation_time)<=2.
                event_stride=max(1,round(args.event_png_period*args.fps))
                if frame_count%png_every==0 or (near_event and frame_count%event_stride==0):
                    image=Image.fromarray(rgb); name=f'frame-{frame_count:05d}.png';image.save(out/name)
                    w,h=image.size
                    image.crop((int(w*.32),int(h*.30),int(w*.68),int(h*.65))).save(out/f'container-{frame_count:05d}.png')
                    image.thumbnail((480,270));thumbs.append(image.copy())
                    metadata['frames'].append(dict(file=name,time=t))
                frame_count+=1
            metadata['status']='complete'
            if args.capture_terrain != 'flat':
                heights=np.asarray([x['terrain_heights_at_feet_m'] for x in metadata['samples']])
                relief=float(np.ptp(heights)) if len(heights) else 0.
                metadata['traversed_terrain_relief_m']=relief
                if relief < .005-1e-7:
                    metadata['status']='no_terrain_traversal'
    except EndTake:
        metadata['status']='terminated_before_reset'
    except BaseException as exc:
        metadata.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if 'excitation' in locals(): excitation.close()
            if telemetry is not None: telemetry.close(metadata['status'])
            if recording:
                camera.stop_recording(save_to_filename=str(out/'clip.mp4'),fps=args.fps)
                # MoviePy's duration accumulation can omit the final frame.
                # Record actual encoded timing rather than assuming all rendered
                # frames survived the existing Genesis encoder.
                import imageio.v2 as imageio
                reader=imageio.get_reader(out/'clip.mp4')
                info=reader.get_meta_data(); encoded=reader.count_frames();reader.close()
                metadata['rendered_frames']=frame_count
                metadata['video_frames']=encoded
                metadata['encoded_seconds']=encoded/info['fps']
                metadata['encoding_omitted_frames']=frame_count-encoded
                if thumbs:
                    sheet=Image.new('RGB',(480*3,270*math.ceil(len(thumbs)/3)),(240,240,240))
                    for i,im in enumerate(thumbs):sheet.paste(im,((i%3)*480,(i//3)*270))
                    sheet.save(out/'contact-sheet.png')
        except BaseException as exc:
            metadata.update(status='encoding_failed', error=str(exc))
            raise
        finally:
            save()
            adapter.cleanup()
    print(json.dumps(dict(output=str(out),status=metadata['status'])),flush=True)
    if metadata['status'] != 'complete':
        raise SystemExit(2)
    return metadata



class Excitation:
    """Capture-only scene-step hook; no simulator or controller defaults change.

    Genesis clears external forces after every scene step. Apply the pulse once
    per scene step (not per internal SPH substep), at the torso COM. The kick is
    additive and happens once, preserving all pre-existing particle velocities.
    """
    def __init__(self, sim, args, record):
        self.sim, self.args, self.record = sim, args, record
        self.time=0.; self.triggered=False; self.removed=False
        self.original=sim._scene.step
        self.substep=0
        sim._scene.step=self.step

    def step(self, *a, **kw):
        import torch
        from .physics import rotate
        args=self.args; sim=self.sim
        # Scene dt is the controller interval divided by decimation.
        dt=sim._cfg.sim.dt
        t=self.time + self.substep*dt
        self.substep=(self.substep+1)%sim._cfg.control.decimation
        active=args.excitation_time <= t < args.excitation_time+args.push_duration
        if args.excitation!='none' and t>=args.excitation_time and (not self.triggered or (args.excitation=='torso_push' and active)):
            direction=sim._robot.get_pos().new_tensor([[*args.excitation_direction,0.]])
            direction/=torch.linalg.vector_norm(direction)
            world=rotate(sim._robot.get_quat(),direction)
            # A horizontal world pulse, including on slopes; retain heading only.
            world[:,2]=0; world/=torch.linalg.vector_norm(world)
            magnitude=args.push_force if args.excitation=='torso_push' else args.kick_speed
            vector=world*magnitude
            if not self.triggered:
                self.record['events'].append(dict(kind='trigger',capture_seconds=t,vector_W=vector[0].cpu().tolist()))
                self.triggered=True
            if args.excitation=='torso_push' and active:
                sim._scene.sim.rigid_solver.apply_links_external_force(vector[:,None,:],links_idx=[sim._robot.base_link.idx],ref='link_com')
                self.record['force_steps']=self.record.get('force_steps',0)+1
                self.record.setdefault('force_samples',[]).append(dict(capture_seconds=t,vector_W=vector[0].cpu().tolist(),duration_seconds=dt))
            elif args.excitation=='liquid_kick':
                sim._liquid.set_particles_vel(sim._liquid.get_particles_vel()+vector[:,None,:])
                self.record['kick_count']=self.record.get('kick_count',0)+1
        if args.excitation=='torso_push' and self.triggered and not active and not self.removed:
            self.record['events'].append(dict(kind='force_removed',capture_seconds=t))
            self.removed=True
        return self.original(*a,**kw)

    def close(self):
        self.sim._scene.step=self.original
        if self.args.excitation=='torso_push':
            self.sim._scene.sim.rigid_solver.clear_external_force()
            self.record['force_cleared_on_exit']=True


def index(root):
    """Rebuild a small browsing index without decoding videos or simulation state."""
    import csv
    root=Path(root)
    rows=[]
    for path in sorted(root.glob('*/manifest.json')):
        m=json.loads(path.read_text())
        rows.append(dict(take=path.parent.name,status=m['status'],terrain=m['terrain'],
            preset=m['payload_preset'],mass_kg=m.get('actual_mass_kg'),
            volume_litres=1000*m.get('actual_volume_m3',0),seconds=m.get('encoded_seconds'),
            camera=m['camera'],excitation=m.get('excitation',{}).get('mode','none'),relief_m=m.get('traversed_terrain_relief_m'),
            candidate=(m.get('frames') or [{}])[min(2,max(0,len(m.get('frames',[]))-1))].get('file','')))
    (root/'index.json').write_text(json.dumps(rows,indent=2))
    if rows:
        with (root/'index.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    lines=['# Go2 DACT/SPH candidate index','',
           'Inspect the contact sheets and source PNGs before choosing a figure crop.','',
           '| Take | Status | Candidate | Contact sheet |','|---|---|---|---|']
    for row in rows:
        name=row['take'];candidate=row['candidate']
        lines.append(f"| {name} | {row['status']} | [{candidate}]({name}/{candidate}) | [sheet]({name}/contact-sheet.png) |")
    (root/'index.md').write_text('\n'.join(lines)+'\n')
    print(f'Indexed {len(rows)} attempts in {root}',flush=True)


if __name__=='__main__':
    import sys
    index(sys.argv[1])
