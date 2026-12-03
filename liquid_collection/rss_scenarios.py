"""Portable, outcome-independent RSS SPH scenarios; no simulator imports."""
import hashlib
import json
import math
from pathlib import Path
import random
from .payload import sample_payload, validate_payload

VERSION = 'rss_sph_v2'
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
    result['randomization_overrides']=randomization_overrides(args.randomization_config)
    return result

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    import os
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)

def create_manifest(num_eps=None, num_envs=5, seconds=10., seed=1, bins=4,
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
        design=dict(bins=bins,payloads_per_bin=payloads_per_bin,repetitions=repetitions,
                    volume_range=list(volume_range),families=list(families),difficulty=difficulty,
                    payload_bounds=bounds,initial_xy_range=list(initial_xy_range),initial_yaw_range=list(initial_yaw_range)),
        particle_size=particle_size,native_substeps=40,mount_height=.1,lid_overlap=.007,
        distinct_payload_samples=len(cohorts),volume_interpretation='geometric fill; rest volume/mass read back separately',
        sampling='uniform original property/geometry bounds conditioned on balanced volume bins; one payload per cohort',
        commands={'vx':commands[0],'vy':commands[1],'heading':commands[2],'cadence_s':command_interval_s},
        cohorts=cohorts,episodes=episodes)

def validate_manifest(m):
    if m['version']!=VERSION: raise ValueError('Unsupported scenario contract')
    ids=[e['episode_id'] for e in m['episodes']]
    if ids!=list(range(m['num_eps'])): raise ValueError('Duplicate/missing episode IDs')
    assigned=[]
    for c in m['cohorts']:
        g=validate_payload(c['payload'],m['mount_height'],m['particle_size'])
        if not math.isclose(g['fill_box_volume']*1000,c['geometric_fill_volume_l']): raise ValueError('Volume mismatch')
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
    return f"cohort-{cohort['cohort_id']:04d}-batch-{cohort.get('batch_id',0):04d}"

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
    except importlib.metadata.PackageNotFoundError:result['native']='unavailable'
    return result

def selected_cohorts(m, shard, shards):
    if shards < 1 or not 0<=shard<shards: raise ValueError('Invalid shard')
    return [c for c in m['cohorts'] if c['cohort_id']%shards==shard]
