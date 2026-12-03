"""Portable, outcome-independent RSS SPH scenarios; no simulator imports."""
import hashlib
import json
import math
from pathlib import Path
import random
from .payload import sample_payload, validate_payload

VERSION = 'rss_sph_v1'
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

def create_manifest(num_eps=20, num_envs=5, seconds=10., seed=1, bins=4,
                    commands=((0.,1.),(-.3,.3),(-1.,1.)), particle_size=.012):
    if min(num_eps,num_envs,bins) < 1 or seconds <= 0: raise ValueError('Positive counts/time required')
    rng = random.Random(seed); episodes=[]; cohorts=[]
    # Balance episode counts, not scene counts, over volume strata.
    for bin_id in range(bins):
        count=num_eps//bins+int(bin_id<num_eps%bins)
        lo,hi=2+8*bin_id/bins,2+8*(bin_id+1)/bins
        while count:
            size=min(count,num_envs); count-=size
            for attempt in range(100000):
                p=sample_payload(rng,particle_size=particle_size)
                g=validate_payload(p,.1,particle_size)
                volume=1000*g['fill_box_volume']
                if lo <= volume < hi: break
            else: raise ValueError(f'No feasible fill in {lo}–{hi} L within training ranges; no expansion allowed')
            cid=len(cohorts); ids=[]
            for slot in range(size):
                eid=len(episodes); ids.append(eid); es=rng.randrange(2**31)
                er=random.Random(es)
                tape=[dict(time_s=float(t),vx=er.uniform(*commands[0]),vy=er.uniform(*commands[1]),
                           heading=er.uniform(*commands[2])) for t in range(0,math.ceil(seconds),2)]
                episodes.append(dict(episode_id=eid,cohort=cid,slot=slot,seed=es,
                    noise_seed=er.randrange(2**31),randomization_seed=er.randrange(2**31),
                    terrain_family=er.choice(FAMILIES),terrain_difficulty=.5,
                    initial_xy=[er.uniform(-.25,.25),er.uniform(-.25,.25)],initial_yaw=er.uniform(-.2,.2),
                    commands=tape))
            cohorts.append(dict(cohort_id=cid,seed=rng.randrange(2**31),episodes=ids,
                volume_bin=bin_id,requested_volume_range_l=[lo,hi],requested_fill_volume_l=volume,
                geometric_fill_volume_l=volume,payload=p,geometry=g))
    return dict(version=VERSION,seed=seed,num_eps=num_eps,num_envs=num_envs,episode_length_s=seconds,
        particle_size=particle_size,native_substeps=40,mount_height=.1,lid_overlap=.007,
        distinct_payload_samples=len(cohorts),volume_interpretation='geometric fill; rest volume/mass read back separately',
        sampling='uniform original property/geometry bounds conditioned on balanced volume bins; one payload per cohort',
        commands={'vx':commands[0],'vy':commands[1],'heading':commands[2],'cadence_s':2.},
        cohorts=cohorts,episodes=episodes)

def validate_manifest(m):
    if m['version']!=VERSION: raise ValueError('Unsupported scenario contract')
    ids=[e['episode_id'] for e in m['episodes']]
    if ids!=list(range(m['num_eps'])): raise ValueError('Duplicate/missing episode IDs')
    assigned=[]
    for c in m['cohorts']:
        g=validate_payload(c['payload'],m['mount_height'],m['particle_size'])
        if not math.isclose(g['fill_box_volume']*1000,c['geometric_fill_volume_l']): raise ValueError('Volume mismatch')
        if len(c['episodes'])>m['num_envs']: raise ValueError('Cohort exceeds environment capacity')
        assigned+=c['episodes']
    if sorted(assigned)!=ids: raise ValueError('Cohort assignment mismatch')

def selected_cohorts(m, shard, shards):
    if shards < 1 or not 0<=shard<shards: raise ValueError('Invalid shard')
    return [c for c in m['cohorts'] if c['cohort_id']%shards==shard]
