"""Portable, outcome-independent RSS SPH scenarios; no simulator imports."""
import hashlib
import json
import math
from pathlib import Path
import random
from .payload import sample_payload, validate_payload

VERSION = 'rss_sph_v3'
FAMILIES = ('slope', 'rough', 'stairs_down', 'stairs_up', 'discrete_obstacles')

# Existing Genesis adapter settings only, not an arbitrary config patch.
RANDOMIZATION_KEYS = {
    'randomize_base_mass','added_mass_min','min_added_mass_max','max_added_mass_max',
    'randomize_com_displacement','com_rand_z_positive','com_displacement_x_min','com_displacement_x_max',
    'com_displacement_y_min','com_displacement_y_max','com_displacement_z_min','com_displacement_z_min_pos','com_displacement_z_max',
    'randomize_friction','friction_range','randomize_pd_gain','kp_range','kd_range',
    'randomize_motor_strength','motor_strength_range','randomize_ctrl_delay','ctrl_delay_step_range',
    'push_robots','min_push_vel_xy','max_push_vel_xy','min_vertical_push','max_vertical_push',
    'min_push_torque','max_push_torque','push_interval_min','push_interval_max','vert_interval_min','vert_interval_max',
    'persistent_disturbance','persistent_force_probability','persistent_torque_probability',
    'persistent_wrench_at_com',
    'persistent_force_interval_range_s','persistent_torque_interval_range_s',
    'persistent_force_duration_range_s','persistent_torque_duration_range_s','persistent_ramp_fraction',
    'persistent_force_min_n','persistent_force_max_n','persistent_vertical_force_min_n','persistent_vertical_force_max_n',
    'persistent_torque_min_nm','persistent_torque_max_nm','persistent_yaw_torque_min_nm','persistent_yaw_torque_max_nm',
}
for _name in ('friction','damping','stiffness','armature'):
    RANDOMIZATION_KEYS.add('randomize_joint_'+_name)
    RANDOMIZATION_KEYS.update('joint_'+_name+'_range'+suffix for suffix in ('','_start','_end'))

def randomization_overrides(path):
    if path is None:return {}
    values=json.loads(Path(path).read_text())
    if not isinstance(values,dict) or set(values)-RANDOMIZATION_KEYS:
        raise ValueError('Unknown/unsupported evaluation randomization setting')
    for key,value in values.items():
        if '_range' in key and not isinstance(value,list):raise ValueError(f'{key} requires two bounds')
        if key.startswith('randomize_') or key in ('push_robots','persistent_disturbance','com_rand_z_positive'):
            if not isinstance(value,bool):raise ValueError(f'{key} must be a boolean')
        elif isinstance(value,list):
            if len(value)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in value) or value[0]>value[1]:
                raise ValueError(f'{key} must be ordered finite bounds')
        elif not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError(f'Invalid {key}')
        if key.endswith('_probability') and not 0<=value<=1:raise ValueError(f'Invalid probability {key}')
        if key=='ctrl_delay_step_range' and any(type(v) is not int or v<0 for v in value):
            raise ValueError('Delay bounds must be nonnegative integers')
        if isinstance(value,list) and (key.startswith('joint_') or key in ('friction_range','kp_range','kd_range','motor_strength_range')):
            if value[0]<0:raise ValueError(f'Negative physical range {key}')
    return values

def evaluation_settings(args):
    """Physical/semantic settings that cannot change on resume or shard merge."""
    names=('approach','noise','terrain','kp','kd','motor_strength','delay_steps',
           'joint_friction','joint_damping','joint_stiffness','joint_armature','contact_friction')
    result={name:getattr(args,name) for name in names}
    path=args.config or args.checkpoint.parent/'hard_pact_resolved_config.json'
    result['external_config_sha256']=sha(path) if path.exists() else None
    if hasattr(args,'experiment'):
        from .rss_experiment import randomization_settings
        result['experiment_sha256']=args.experiment_sha256
        result['randomization_overrides']=randomization_settings(args)
    else:result['randomization_overrides']=randomization_overrides(args.randomization_config)
    return result

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def resolve_source_record(record,run_dir):
    """Read one shared, hashed dependency inventory; retain legacy inline support."""
    if isinstance(record,dict) and set(record)=={'file','sha256'}:
        if record['file']!='source_contract.json':raise ValueError('Invalid source record path')
        path=Path(run_dir)/record['file']
        if sha(path)!=record['sha256']:raise ValueError('Corrupt source contract')
        return json.loads(path.read_text())
    return record

def atomic_json(path, value):
    import os
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)

def write_noise_tape(manifest,path):
    """Portable immutable canonical sensor tape, generated once on CPU."""
    import numpy as np
    import os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    target=path.with_suffix('.noise.npz');temp=target.with_suffix('.tmp')
    ticks=round(manifest['episode_length_s']/manifest['control_dt_s'])+1
    values=np.stack([np.random.Generator(np.random.PCG64(e['noise_seed'])).uniform(-1,1,(ticks,45)).astype(np.float32) for e in manifest['episodes']])
    with temp.open('wb') as f:
        np.savez_compressed(f,canonical=values);f.flush();os.fsync(f.fileno())
    os.replace(temp,target)
    manifest['noise_tape']=dict(file=target.name,sha256=sha(target),shape=list(values.shape),
        units='canonical U[-1,1]; checkpoint-specific channel scale applied after lookup',
        indexing='episode_id, episode-local control timestamp, native 45-channel sensor order',generator='NumPy PCG64')

def verify_noise_tape(manifest,path):
    spec=manifest.get('noise_tape')
    if spec is None:raise ValueError('Manifest lacks immutable noise tape; regenerate this preliminary manifest')
    if Path(spec['file']).name!=spec['file']:raise ValueError('Noise tape must be beside manifest')
    target=Path(path).parent/spec['file']
    if not target.exists() or sha(target)!=spec['sha256']:raise ValueError('Missing/corrupt immutable noise tape')
    return target

def create_binned_manifest(num_eps=None, num_envs=5, seconds=10., seed=1, bins=4,
                    commands=((0.,1.),(-.3,.3),(-1.,1.)), particle_size=.012,
                    payloads_per_bin=1, repetitions=1, volume_range=(2.,10.),
                    families=FAMILIES, difficulty=.5, payload_bounds=None,
                    command_interval_s=2., initial_xy_range=(-.25,.25), initial_yaw_range=(-.2,.2)):
    from .payload import supported_bounds, KEYS
    total=bins*payloads_per_bin*repetitions*len(families)
    if num_eps is not None and num_eps!=total:
        raise ValueError(f'num_eps must equal bins * payloads/bin * repetitions * terrain families = {total}')
    if min(num_envs,bins,payloads_per_bin,repetitions)<1 or seconds<=0 or command_interval_s<=0:
        raise ValueError('Positive counts/time required')
    if not families or len(set(families))!=len(families) or set(families)-set(FAMILIES):raise ValueError('Invalid terrain families')
    if not 0<=difficulty<=1 or not 0<volume_range[0]<volume_range[1]:raise ValueError('Invalid terrain/volume range')
    bounds=supported_bounds()
    for key,value in (payload_bounds or {}).items():
        if key not in bounds or len(value)!=2 or not bounds[key][0]<=value[0]<=value[1]<=bounds[key][1]:
            raise ValueError(f'Payload bound {key} must be a subset of the data-collection bounds')
        bounds[key]=value
    rng = random.Random(seed); episodes=[]; cohorts=[]
    # Payload draws and assignments are entirely independent of worker capacity.
    for bin_id in range(bins):
        lo=volume_range[0]+(volume_range[1]-volume_range[0])*bin_id/bins
        hi=volume_range[0]+(volume_range[1]-volume_range[0])*(bin_id+1)/bins
        for configuration in range(payloads_per_bin):
            for attempt in range(100000):
                p={key:rng.uniform(*bounds[key]) for key in KEYS}
                p['mount_offset']=[rng.uniform(*bounds[key]) for key in ('mount_x','mount_y')]
                try:g=validate_payload(p,.1,particle_size)
                except ValueError:continue
                volume=1000*g['fill_box_volume']
                if lo <= volume < hi: break
            else: raise ValueError(f'No feasible fill in {lo}–{hi} L within training ranges; no expansion allowed')
            cid=len(cohorts); ids=[]
            for slot in range(repetitions*len(families)):
                eid=len(episodes); ids.append(eid); es=rng.randrange(2**31)
                er=random.Random(es)
                tape=[dict(time_s=float(t),vx=er.uniform(*commands[0]),vy=er.uniform(*commands[1]),
                           heading=er.uniform(*commands[2])) for t in
                      (i*command_interval_s for i in range(math.ceil(seconds/command_interval_s)))]
                episodes.append(dict(episode_id=eid,cohort=cid,slot=slot,seed=es,
                    noise_seed=er.randrange(2**31),randomization_seed=er.randrange(2**31),
                    terrain_family=families[slot%len(families)],terrain_difficulty=difficulty,
                    repetition=slot//len(families),
                    initial_xy=[er.uniform(*initial_xy_range),er.uniform(*initial_xy_range)],initial_yaw=er.uniform(*initial_yaw_range),
                    commands=tape))
            cohorts.append(dict(cohort_id=cid,seed=rng.randrange(2**31),episodes=ids,
                volume_bin=bin_id,requested_volume_range_l=[lo,hi],requested_fill_volume_l=volume,
                geometric_fill_volume_l=volume,payload=p,geometry=g))
    return dict(version=VERSION,seed=seed,num_eps=total,episode_length_s=seconds,
        design=dict(campaign='binned',bins=bins,payloads_per_bin=payloads_per_bin,repetitions=repetitions,
                    volume_range=list(volume_range),families=list(families),difficulty=difficulty,
                    payload_bounds=bounds,initial_xy_range=list(initial_xy_range),initial_yaw_range=list(initial_yaw_range)),
        particle_size=particle_size,native_substeps=40,mount_height=.1,lid_overlap=.007,
        distinct_payload_samples=len(cohorts),volume_interpretation='geometric fill; rest volume/mass read back separately',
        sampling='uniform original property/geometry bounds conditioned on balanced volume bins; one payload per cohort',
        commands={'vx':commands[0],'vy':commands[1],'heading':commands[2],'cadence_s':command_interval_s},
        cohorts=cohorts,episodes=episodes)

def create_manifest(num_eps=None,num_envs=5,seconds=10.,seed=1,bins=4,
                    commands=((0.,1.),(-.3,.3),(-1.,1.)),particle_size=.012,
                    payloads_per_bin=1,repetitions=None,volume_range=(2.,10.),
                    families=FAMILIES,difficulty=.5,payload_bounds=None,command_interval_s=2.,
                    initial_xy_range=(-.25,.25),initial_yaw_range=(-.2,.2),
                    campaign='fixed',volumes_l=(4.,6.,8.,10.),material_profiles=None,fixed_payloads=None,
                    mount_height=.1,lid_overlap=.007,safety_margin=.001):
    """Fixed materials across exact volumes; binned v2 design remains explicit."""
    if campaign=='binned':
        return create_binned_manifest(num_eps,num_envs,seconds,seed,bins,commands,particle_size,
            payloads_per_bin,1 if repetitions is None else repetitions,volume_range,families,difficulty,
            payload_bounds,command_interval_s,initial_xy_range,initial_yaw_range)
    if campaign!='fixed':raise ValueError('Unknown campaign')
    from .payload import supported_bounds
    from .presets import ten_liters_water_default
    repetitions=5 if repetitions is None else repetitions
    if min(num_envs,repetitions)<1 or seconds<=0 or command_interval_s<=0:raise ValueError('Positive counts/time required')
    if not families or len(set(families))!=len(families) or set(families)-set(FAMILIES):raise ValueError('Invalid terrain families')
    if (difficulty is not None and not 0<=difficulty<=1) or not volumes_l or any(not math.isfinite(v) or v<=0 for v in volumes_l) or len(set(volumes_l))!=len(volumes_l):raise ValueError('Invalid difficulty/volumes')
    bounds=supported_bounds()
    for key,value in (payload_bounds or {}).items():
        if key not in bounds or len(value)!=2 or not bounds[key][0]<=value[0]<=value[1]<=bounds[key][1]:raise ValueError(f'Unsupported bound {key}')
        bounds[key]=value
    rng=random.Random(seed)
    profiles=material_profiles or dict(water={k:ten_liters_water_default[k] for k in ('rho','mu','gamma')},
        high_viscosity=dict(rho=rng.uniform(*bounds['rho']),mu=bounds['mu'][1],gamma=rng.uniform(*bounds['gamma'])))
    for name,profile in profiles.items():
        if set(profile)!={'rho','mu','gamma'} or any(not math.isfinite(v) or not bounds[k][0]<=v<=bounds[k][1] for k,v in profile.items()):raise ValueError(f'Material profile {name} outside training bounds')
    total=len(profiles)*len(volumes_l)*len(families)*repetitions
    if num_eps is not None and num_eps!=total:raise ValueError(f'Episode count conflicts with fixed campaign total {total}')
    cohorts=[];episodes=[]
    for name,profile in profiles.items():
        for volume in volumes_l:
            # Sample container scales, solve ONE inset for the exact volume.
            # No volume tolerance band, clipping, or expansion of training bounds.
            for attempt in range(100000):
                if fixed_payloads is not None:
                    import copy
                    matches=[row for row in fixed_payloads if row['material']==name and row['volume_l']==volume]
                    if len(matches)!=1:raise ValueError('Missing/duplicate fixed payload')
                    p=copy.deepcopy(matches[0]['payload'])
                    g=validate_payload(p,mount_height,particle_size,safety_margin,lid_overlap)
                    if not math.isclose(g['fill_box_volume']*1000,matches[0].get('geometric_fill_volume_l',volume),abs_tol=1e-9,rel_tol=0):raise ValueError('Fixed volume mismatch')
                    break
                p=dict(profile,**{k:rng.uniform(*bounds[k]) for k in ('scale_x','scale_y','scale_z')})
                p['mount_offset']=[rng.uniform(*bounds[k]) for k in ('mount_x','mount_y')]
                sides=[.17*p['scale_x'],.12*p['scale_y'],.185*p['scale_z']]
                lo,hi=bounds['offset'];target=volume/1000.
                if not math.prod(s-hi for s in sides)<=target<=math.prod(s-lo for s in sides):continue
                for _ in range(60):
                    mid=(lo+hi)/2
                    if math.prod(s-mid for s in sides)>target:lo=mid
                    else:hi=mid
                p['offset']=(lo+hi)/2
                try:g=validate_payload(p,.1,particle_size)
                except ValueError:continue
                break
            else:raise ValueError(f'No feasible exact {volume} L geometry within supported bounds')
            cid=len(cohorts);ids=[]
            for repetition in range(repetitions):
                for family in families:
                    eid=len(episodes);ids.append(eid);es=rng.randrange(2**31);er=random.Random(es)
                    tape=[dict(time_s=i*command_interval_s,vx=er.uniform(*commands[0]),vy=er.uniform(*commands[1]),heading=er.uniform(*commands[2])) for i in range(math.ceil(seconds/command_interval_s))]
                    episodes.append(dict(episode_id=eid,cohort=cid,slot=len(ids)-1,seed=es,noise_seed=er.randrange(2**31),
                        randomization_seed=er.randrange(2**31),terrain_family=family,terrain_difficulty=difficulty,repetition=repetition,
                        initial_xy=[er.uniform(*initial_xy_range),er.uniform(*initial_xy_range)],initial_yaw=er.uniform(*initial_yaw_range),commands=tape))
            cohorts.append(dict(cohort_id=cid,seed=rng.randrange(2**31),episodes=ids,material_profile=name,
                requested_fill_volume_l=volume,geometric_fill_volume_l=g['fill_box_volume']*1000,payload=p,geometry=g))
            if fixed_payloads is not None and 'geometric_fill_volume_l' in matches[0]:
                cohorts[-1]['declared_geometric_fill_volume_l']=matches[0]['geometric_fill_volume_l']
    return dict(version=VERSION,seed=seed,num_eps=total,episode_length_s=seconds,
        design=dict(campaign='fixed',volumes_l=list(volumes_l),material_profiles=profiles,repetitions=repetitions,
            families=list(families),difficulty=difficulty,payload_bounds=bounds,initial_xy_range=list(initial_xy_range),initial_yaw_range=list(initial_yaw_range)),
        particle_size=particle_size,native_substeps=40,mount_height=mount_height,lid_overlap=lid_overlap,distinct_payload_samples=len(cohorts),
        volume_interpretation='requested target and explicitly declared geometric fill; native rest volume/mass read separately',
        sampling='water preset and one sampled high-viscosity material, fixed across volumes; NOT viscosity isolation',
        commands=dict(vx=list(commands[0]),vy=list(commands[1]),heading=list(commands[2]),cadence_s=command_interval_s),cohorts=cohorts,episodes=episodes)

def validate_manifest(m):
    if m['version']!=VERSION: raise ValueError('Unsupported scenario contract')
    ids=[e['episode_id'] for e in m['episodes']]
    if ids!=list(range(m['num_eps'])): raise ValueError('Duplicate/missing episode IDs')
    assigned=[]
    for c in m['cohorts']:
        g=validate_payload(c['payload'],m['mount_height'],m['particle_size'])
        if not math.isclose(g['fill_box_volume']*1000,c['geometric_fill_volume_l']): raise ValueError('Volume mismatch')
        if m['design']['campaign']=='fixed':
            if not math.isclose(c['geometric_fill_volume_l'],c.get('declared_geometric_fill_volume_l',c['requested_fill_volume_l']),rel_tol=0,abs_tol=1e-9):raise ValueError('Requested volume changed')
            if any(c['payload'][k]!=v for k,v in m['design']['material_profiles'][c['material_profile']].items()):raise ValueError('Material changed across volumes')
        for eid in c['episodes']:
            if m['episodes'][eid]['cohort']!=c['cohort_id']:raise ValueError('Wrong cohort identity')
        assigned+=c['episodes']
    if sorted(assigned)!=ids: raise ValueError('Cohort assignment mismatch')

def cohort_batches(cohort, capacity):
    """Fixed payload, sequential capacity-sized assignments, never resample."""
    if capacity<1:raise ValueError('Positive worker capacity required')
    return [dict(cohort,batch_id=i//capacity,episodes=cohort['episodes'][i:i+capacity])
            for i in range(0,len(cohort['episodes']),capacity)]

def cohort_name(cohort):
    return f"cohort-{cohort['cohort_id']:04d}"

def source_contract():
    """Source compatibility, separate from Git dirty status or run location."""
    root=Path(__file__).resolve().parents[1]
    paths=list((root/'liquid_collection').glob('rss_*.py'))
    paths += [root/p for p in ('legged_gym/scripts/play_eval_liquid_sph.py',
        'legged_gym/simulator/genesis_simulator_pact.py','legged_gym/simulator/genesis_simulator_pact_liquid.py',
        'liquid_collection/physics.py','liquid_collection/payload.py','legged_gym/utils/terrain.py',
        'legged_gym/envs/go2/go2_hard_pact/go2_hard_pact.py','legged_gym/envs/go2/go2_hard_pact/grf.py',
        'legged_gym/envs/go2/go2_pact/go2_pact.py','rsl_rl/modules/hard_pact_control.py',
        'rsl_rl/modules/hard_pact_physics.py','rsl_rl/modules/actor_critic_hard_pact.py',
        'rsl_rl/modules/actor_critic_beyond_robustness.py','rsl_rl/modules/actor_critic_mule.py')]
    paths += list((root/'rsl_rl/algorithms').glob('hard_pact_qp*.py'))
    # Behavioral dependencies, not just the recorder. Include robot/BARD models
    # and mesh assets because fixed-link collision geometry changes dynamics.
    for directory in ('legged_gym/dynamics','resources/robots/go2','rsl_rl/modules',
                      'legged_gym/envs/go2','legged_gym/envs/base','legged_gym/utils','legged_gym/simulator'):
        paths += [p for p in (root/directory).rglob('*') if p.is_file() and p.suffix.lower() in ('.py','.urdf','.stl','.obj')]
    paths += [root/p for p in ('liquid_collection/presets.py','liquid_collection/terrain_sampling.py',
        'scripts/eval_hard_pact_frozen.py','legged_gym/scripts/play_go2_hard_pact_genesis.py',
        'legged_gym/scripts/train_hard_pact.py','legged_gym/simulator/__init__.py',
        'legged_gym/scripts/hard_pact_solver_selection.py','rsl_rl/hard_pact_ablations.py',
        'legged_gym/scripts/water_tank_proper_units_simple.stl','legged_gym/scripts/water_tank_lid.stl')]
    result={str(p.relative_to(root)):sha(p) for p in sorted(paths)}
    import importlib.metadata
    for package in ('genesis-world','torch','warp-lang'):
        try:result['runtime/'+package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:result['runtime/'+package]='unavailable'
    try:
        dist=importlib.metadata.distribution('genesis-world')
        for relative in ('engine/solvers/rigid/rigid_solver_decomp.py','engine/solvers/rigid/collider_decomp.py',
                         'engine/solvers/rigid/constraint_solver_decomp.py','engine/couplers/legacy_coupler.py',
                         'engine/solvers/sph_solver.py'):
            p=Path(dist.locate_file('genesis'))/relative
            if not p.exists():raise RuntimeError(f'Unaudited native runtime: missing {relative}')
            result['native/'+relative]=sha(p)
        package=Path(dist.locate_file('genesis'))
        for p in sorted(package.rglob('*.py')):result['native/genesis/'+str(p.relative_to(package))]=sha(p)
    except importlib.metadata.PackageNotFoundError:result['native']='unavailable'
    import importlib.util
    spec=importlib.util.find_spec('bard')
    if spec and spec.submodule_search_locations:
        package=Path(next(iter(spec.submodule_search_locations)))
        for p in sorted(package.rglob('*.py')):result['native/bard/'+str(p.relative_to(package))]=sha(p)
    else:result['native/bard']='unavailable'
    return result

def require_source_contract(saved,current=None):
    if saved!=(source_contract() if current is None else current):
        raise ValueError('Incompatible evaluator/physics/model dependency contract')

def selected_cohorts(m, shard, shards):
    if shards < 1 or not 0<=shard<shards: raise ValueError('Invalid shard')
    return [c for c in m['cohorts'] if c['cohort_id']%shards==shard]
