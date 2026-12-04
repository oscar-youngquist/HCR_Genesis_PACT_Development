"""Shared evaluation-only experiment contract; no simulator imports."""
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import yaml
from .payload import validate_payload, supported_bounds
from .rss_scenarios import FAMILIES, RANDOMIZATION_KEYS

DEFAULT = Path(__file__).with_name('rss_experiment.yaml')

def write_effective_yaml(path,config):
    """Atomically archive one readable resolved experiment, without material copies."""
    import os
    data=copy.deepcopy(config)
    for row in data['campaign']['payloads']:
        for key in ('rho','mu','gamma'):row['payload'].pop(key,None)
    class Dumper(yaml.SafeDumper):pass
    Dumper.add_representer(list,lambda d,v:d.represent_sequence(
        'tag:yaml.org,2002:seq',v,flow_style=not any(isinstance(x,dict) for x in v)))
    path=Path(path);temporary=path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        yaml.dump(data,stream,Dumper=Dumper,sort_keys=False,width=110)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

def load_experiment(path=DEFAULT):
    return validate_experiment(yaml.safe_load(Path(path).read_text()))

def validate_experiment(config):
    """Validate/resolve input YAML and the final CLI-overridden configuration."""
    c=copy.deepcopy(config)
    required={'campaign','terrain','commands','initial','noise','outcomes',
              'randomization','physics','recording','checkpoints'}
    if not isinstance(c,dict) or set(c)!=required:
        raise ValueError('Unsupported/unknown experiment YAML schema')
    def finite(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if isinstance(x,list) and ('range' in k or k in ('vx','vy','heading')):
                    if len(x)!=2 or x[0]>x[1]:raise ValueError(f'Unordered range {k}')
                finite(x)
        elif isinstance(v,list):
            for x in v:finite(x)
        elif isinstance(v,(int,float)) and not math.isfinite(v):raise ValueError('Nonfinite YAML value')
    finite(c)
    # Pin supported keys even when a user supplies an edited experiment file.
    template=yaml.safe_load(DEFAULT.read_text())
    def keys(value,base,path=''):
        if not isinstance(value,dict) or not isinstance(base,dict):return
        if path in ('campaign.materials','checkpoints'):return
        if set(value)!=set(base):raise ValueError(f'Unknown/missing YAML fields: {path}')
        for k in value:keys(value[k],base[k],path+'.'+k if path else k)
    keys(c,template)
    from .rss_outcomes import validate_outcomes
    validate_outcomes(c['outcomes'])
    t=c['terrain'];p=c['physics'];campaign=c['campaign']
    if type(t['shared']['num_rows']) is not int or t['shared']['num_rows']<1:
        raise ValueError('Positive integer terrain rows required')
    if any(type(campaign[k]) is not int or campaign[k]<1 for k in ('num_envs','episode_repetitions')) or campaign['episode_length_s']<=0:
        raise ValueError('Positive campaign capacity, repetitions and duration required')
    if type(campaign['seed']) is not int or p['control_dt_s']<=0:raise ValueError('Invalid seed/control timing')
    if not t['families'] or len(set(t['families']))!=len(t['families']) or set(t['families'])-set(FAMILIES):raise ValueError('Invalid terrain families')
    if c['commands']['cadence_s']<=0:raise ValueError('Positive command cadence required')
    if p['native_substeps']!=40 or p['particle_size']!=.012:raise ValueError('This evaluator preserves native SPH fidelity (40, .012 m)')
    for family in ('stairs_up','stairs_down'):
        if min(t[family].values())<=0:raise ValueError('Positive stair dimensions required')
    if any(t[k]<0 for k in ('slope_grade','rough_amplitude_m','obstacle_amplitude_m')):raise ValueError('Negative terrain amplitude')
    if set(c['randomization']['ranges'])-RANDOMIZATION_KEYS:raise ValueError('Unknown randomization range')
    bounds=supported_bounds()
    if set(campaign['supported_bounds'])!=set(bounds):raise ValueError('Missing payload bounds')
    for k,(lo,hi) in campaign['supported_bounds'].items():
        if not bounds[k][0]<=lo<=hi<=bounds[k][1]:raise ValueError(f'Expanded payload bound {k}')
    names=list(campaign['materials'])
    if not names or len({safe_name(n) for n in names})!=len(names):raise ValueError('Material name collision')
    volumes=campaign['volumes_l']
    if not volumes or len(set(volumes))!=len(volumes) or min(volumes)<=0:raise ValueError('Invalid volumes')
    seen=set()
    for row in campaign['payloads']:
        if not {'material','volume_l','payload'}<=set(row) or set(row)-{'material','volume_l','payload','geometric_fill_volume_l'}:raise ValueError('Invalid geometry row')
        key=(row['material'],row['volume_l'])
        if key in seen or key[0] not in names or key[1] not in volumes:raise ValueError('Duplicate/unknown geometry row')
        seen.add(key);payload=row['payload']
        if set(campaign['materials'][key[0]])!={'rho','mu','gamma'}:raise ValueError('Invalid material fields')
        # Resolve compact YAML into the existing physical payload contract.
        # Also accept already-resolved archives, but reject conflicting copies.
        geometry={'scale_x','scale_y','scale_z','mount_offset','offset'}
        if not geometry<=set(payload) or set(payload)-geometry-{'rho','mu','gamma'}:
            raise ValueError('Payload must contain geometry only; use campaign.materials for material properties')
        if any(k in payload and payload[k]!=v for k,v in campaign['materials'][key[0]].items()):
            raise ValueError('Material differs across volumes')
        payload.update(campaign['materials'][key[0]])
        g=validate_payload(payload,p['mount_height'],p['particle_size'],p['safety_margin'],p['lid_overlap'])
        # Calibrated particle-mass fills explicitly declare their larger geometric
        # box volume; legacy/default rows still require exact requested geometry.
        if not math.isclose(1000*g['fill_box_volume'],row.get('geometric_fill_volume_l',key[1]),abs_tol=1e-9,rel_tol=0):raise ValueError('Impossible requested geometric fill')
        values=dict(payload,mount_x=payload['mount_offset'][0],mount_y=payload['mount_offset'][1])
        if any(not lo<=values[k]<=hi for k,(lo,hi) in campaign['supported_bounds'].items()):raise ValueError('Geometry outside configured bounds')
    if seen!={(n,v) for n in names for v in volumes}:raise ValueError('Missing fixed payload geometry')
    ranges=c['randomization']['ranges']
    for key in ('kp_range','kd_range','motor_strength_range'):
        if min(ranges[key])<=0:raise ValueError('Positive gain/motor ranges required')
    if any(type(v) is not int or v<0 for v in ranges['ctrl_delay_step_range']):raise ValueError('Invalid delay range')
    for key in ('friction_range','joint_friction_range','joint_damping_range','joint_stiffness_range','joint_armature_range'):
        if min(ranges[key])<0:raise ValueError('Negative physical-property range')
    if c['recording']['block_steps']<1 or c['recording']['buffer_mb']<1:raise ValueError('Invalid recording limits')
    travel=c['recording']['terrain_travel']
    if travel['window_s']<=0 or min(travel['height_deadband_m'],travel['displacement_deadband_m'])<0:
        raise ValueError('Invalid terrain travel window/deadbands')
    return c

def experiment_hash(c):
    # Checkpoint selection/paths are method-specific, not a common scenario.
    common={k:v for k,v in c.items() if k!='checkpoints'}
    return hashlib.sha256(json.dumps(common,sort_keys=True,allow_nan=False).encode()).hexdigest()

def safe_name(name):
    value=re.sub(r'[^a-zA-Z0-9_-]+','_',name).strip('_')
    if not value:raise ValueError('Empty sanitized name')
    return value

def result_name(cohort,approach,seed):
    return f"{safe_name(approach)}_{cohort['requested_fill_volume_l']:g}L_{safe_name(cohort['material_profile'])}_seed{seed}"

def apply_experiment_args(args,c):
    """YAML supplies every experiment default; explicit CLI values override it."""
    c=copy.deepcopy(c)
    numeric=dict(volumes_l=c['campaign']['volumes_l'],terrain_families=c['terrain']['families'],
        command_interval_s=c['commands']['cadence_s'],vx_range=c['commands']['vx'],vy_range=c['commands']['vy'],
        heading_range=c['commands']['heading'],initial_xy_range=c['initial']['xy_range'],initial_yaw_range=c['initial']['yaw_range'],
        seed=c['campaign']['seed'],num_envs=c['campaign']['num_envs'],
        episode_length_s=c['campaign']['episode_length_s'],episode_repetitions=c['campaign']['episode_repetitions'],
        noise=c['noise']['add_noise'],randomize=c['randomization']['enabled'],
        **c['recording'])
    for key,value in numeric.items():
        old=getattr(args,key,None)
        setattr(args,key,copy.deepcopy(value if old is None else old))
    # Materialize effective overrides so geometry generation and resume hashing
    # use the same settings as scenario generation, not the original YAML.
    args.terrain=getattr(args,'terrain',None) or 'configured'
    paths={'terrain_families':('terrain','families'),
        'volumes_l':('campaign','volumes_l'),
        'command_interval_s':('commands','cadence_s'),'vx_range':('commands','vx'),
        'vy_range':('commands','vy'),'heading_range':('commands','heading'),
        'initial_xy_range':('initial','xy_range'),'initial_yaw_range':('initial','yaw_range'),
        'noise':('noise','add_noise'),'randomize':('randomization','enabled')}
    for key in ('seed','episode_length_s','episode_repetitions'):paths[key]=('campaign',key)
    for key,path in paths.items():c[path[0]][path[1]]=copy.deepcopy(getattr(args,key))
    # Legacy scalar CLI overrides are simply enabled degenerate ranges.
    mapping={'kp':('kp_range','pd_gain'),'kd':('kd_range','pd_gain'),
        'motor_strength':('motor_strength_range','motor_strength'),
        'delay_steps':('ctrl_delay_step_range','ctrl_delay'),'contact_friction':('friction_range','friction')}
    mapping.update({'joint_'+n:('joint_'+n+'_range','joint_'+n) for n in ('friction','damping','stiffness','armature')})
    for key,(range_key,toggle) in mapping.items():
        value=getattr(args,key,None)
        if value is not None:
            c['randomization']['ranges'][range_key]=[value,value]
            if toggle not in args.randomize:args.randomize.append(toggle)
        setattr(args,key,value)
    c['randomization']['enabled']=list(args.randomize)
    for key in c['recording']:c['recording'][key]=getattr(args,key)
    c['campaign']['payloads']=[row for row in c['campaign']['payloads']
        if row['material'] in c['campaign']['materials'] and row['volume_l'] in c['campaign']['volumes_l']]
    c=validate_experiment(c)
    args.experiment=c;args.experiment_sha256=experiment_hash(c)

def randomization_settings(args):
    c=args.experiment['randomization'];selected=set(args.randomize)
    ranges=copy.deepcopy(c['ranges'])
    # configure() already disables extra randomization. Only explicit toggles
    # re-enable it, and passive final ranges replace curriculum aliases.
    result=ranges
    for n in ('base_mass','com_displacement','friction','pd_gain','motor_strength','ctrl_delay'):
        result['randomize_'+n]=n in selected
    for n in ('joint_friction','joint_damping','joint_stiffness','joint_armature'):
        result['randomize_'+n]=n in selected
    result['push_robots']='pushes' in selected;result['persistent_disturbance']='persistent_wrench' in selected
    return result
