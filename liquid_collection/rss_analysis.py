"""Offline RSS analysis. One verified NPZ chunk at a time; no simulator imports.

Run with python -m liquid_collection.rss_analysis --input ... --output ... .
Raw recordings are read-only. Compact per-cohort caches are content/stat keyed.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

VERSION = 'rss_offline_v2_condition_episode_keys'
COMPARISON_HEIGHT_TARGET_M = 0.38  # User-selected common analysis target; not a training override.
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


class Moments:
    """Exact moments/extrema; bounded uniform-priority reservoir for quantiles.

    Quantiles are exact up to 4096 scalar samples, approximate thereafter.
    Each metric/episode has its own deterministic RNG; no physics RNG is used.
    """
    def __init__(self, capacity=4096):
        self.n = 0; self.total = self.square = self.absolute = 0.; self.maximum = 0.
        self.values = np.empty(0); self.priority = np.empty(0)
        self.capacity = capacity; self.rng = np.random.default_rng(17)

    def add(self, x):
        x = np.asarray(x, dtype=np.float64).ravel(); x = x[np.isfinite(x)]
        if not x.size: return
        self.n += x.size; self.total += x.sum(); self.square += x @ x
        self.absolute += np.abs(x).sum(); self.maximum = max(self.maximum, float(np.abs(x).max()))
        vals = np.concatenate((self.values, np.abs(x)))
        pri = np.concatenate((self.priority, self.rng.random(x.size)))
        keep = np.argpartition(pri, self.capacity - 1)[:self.capacity] if len(pri) > self.capacity else np.arange(len(pri))
        self.values, self.priority = vals[keep], pri[keep]

    def result(self):
        if not self.n: return {}
        return dict(count=int(self.n), mean=float(self.total/self.n), mae=float(self.absolute/self.n),
                    rms=float(np.sqrt(self.square/self.n)), std=float(np.sqrt(max(0.,self.square/self.n-(self.total/self.n)**2))),
                    abs_p95=float(np.quantile(self.values,.95)), abs_p99=float(np.quantile(self.values,.99)),
                    abs_max=self.maximum, sum=float(self.total), sum_square=float(self.square))


def limits_from_urdf(path, names):
    joints = {j.attrib['name']: j.find('limit') for j in ET.parse(path).getroot().findall('joint')}
    return {key: np.array([float(joints[n].attrib[attr]) for n in names])
            for key, attr in [('lower','lower'),('upper','upper'),('velocity','velocity'),('torque','effort')]}


def excess(x, lower, upper, tolerance):
    return np.maximum(np.maximum(np.asarray(lower)-x, x-np.asarray(upper))-tolerance, 0.)


def constraint_summary(x, lower, upper, dt, tolerance):
    """Rows are completed physics intervals; all-joint finite rows only."""
    good = np.isfinite(x).all(-1); x = x[good]
    e = excess(x, lower, upper, tolerance); hit = e > 0
    return dict(n=len(x), any=int(hit.any(-1).sum()), hits=hit.sum(0),
                integral=e.sum(0)*dt, maximum=e.max(0) if len(e) else np.zeros(x.shape[-1]),
                total=e.sum(0))


def mechanical_power(torque, before_velocity, after_velocity, dt):
    """Constant interval torque × trapezoidal interval joint velocity; W and J."""
    per_joint = torque * (before_velocity + after_velocity) * .5
    return per_joint, dict(signed=per_joint.sum(-1), positive=np.maximum(per_joint,0).sum(-1),
                           negative=np.minimum(per_joint,0).sum(-1), absolute=np.abs(per_joint).sum(-1))


def power_cancellation(pd_torque, ff_torque, joint_velocity):
    """Eq. 19: robot-level dot products, then absolute values (no factor 1/2).

    Return paired finite numerator/denominator samples. Their ratio of sums,
    not mean of ratios, is P.C.; zero total denominator is unavailable.
    """
    valid=(np.isfinite(pd_torque).all(-1)&np.isfinite(ff_torque).all(-1)&
           np.isfinite(joint_velocity).all(-1))
    pd_power=(pd_torque[valid]*joint_velocity[valid]).sum(-1)
    ff_power=(ff_torque[valid]*joint_velocity[valid]).sum(-1)
    denominator=np.abs(pd_power)+np.abs(ff_power)
    return denominator-np.abs(pd_power+ff_power),denominator


def world_to_body(v, wxyz):
    w=wxyz[:,:1];u=wxyz[:,1:]
    return v-2*w*np.cross(u,v)+2*np.cross(u,np.cross(u,v))


def yaw_to_world(v,xyzw):
    x,y,z,w=xyzw.T; yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    out=v.copy(); c=np.cos(yaw);s=np.sin(yaw)
    out[:,0]=c*v[:,0]-s*v[:,1];out[:,1]=s*v[:,0]+c*v[:,1]
    return out


def chunks(path, partial=False):
    # Same integrity checks as durable_chunks, but decode each compressed array
    # only once (NpzFile.items() followed by dict(data) decodes it twice).
    path=Path(path);schema=read(path/'schema.json')
    if schema['version']!='rss_tensor_chunks_v3':raise ValueError('Unsupported chunk schema')
    if (path/'complete.json').exists():
        marker=read(path/'complete.json')
        if marker['schema_sha256']!=filehash(path/'schema.json'):raise ValueError('Corrupt schema')
        specs=marker['chunks']
    elif partial:specs=read(path/'chunks.json')
    else:raise ValueError('Missing complete stream')
    for spec in specs:
        f=path/spec['file']
        if filehash(f)!=spec['sha256']:raise ValueError('Corrupt chunk')
        with np.load(f,allow_pickle=False) as archive:
            data={k:archive[k] for k in archive.files}
        if set(data)!=set(schema['fields']):raise ValueError('Chunk fields mismatch')
        for key,value in data.items():
            shape,dtype=schema['fields'][key]
            if list(value.shape)!=[spec['samples'],*shape] or 'torch.'+str(value.dtype)!=dtype:raise ValueError('Chunk shape/dtype mismatch')
        yield data


def selected(block, eid):
    mask = block['valid_episode'].astype(bool) & (block['episode_id'] == eid)
    return {k: v[mask] for k,v in block.items()}


def discover(root):
    for p in sorted(Path(root).rglob('metadata.json')):
        if (p.parent/'control').is_dir() and (p.parent/'physics').is_dir():
            meta = read(p)
            if 'approach' in meta: yield p.parent, meta


def scenarios(path, meta):
    for parent in path.parents:
        candidate = parent/'scenarios.json'
        if candidate.exists() and filehash(candidate) == meta['manifest_sha256']:
            return read(candidate)
    raise ValueError(f'Missing hash-matching scenario manifest: {path}')


def recover_config(meta, candidates):
    identity = meta.get('config_identity', {})
    expected = identity.get('sha256')
    if not expected: return None
    paths = [Path(identity.get('path','missing')), *candidates]
    for p in paths:
        if p.is_file() and filehash(p) == expected:
            d = read(p)
            env = d.get('env_cfg', d.get('env', d.get('environment',d)))
            return env.get('resolved',env)
    return None


def settings(path, meta, config, overrides):
    spec = meta['fk_model']; model = path/spec['file']
    if filehash(model) != spec['sha256']: raise ValueError('Pinned URDF changed')
    names = spec['joint_names']; lim = limits_from_urdf(model,names)
    source = {k:'pinned URDF (not tightened QP limits)' for k in lim}
    if config and 'dof_vel_limits' in config.get('asset',{}):
        lim['velocity'] = np.asarray(config['asset']['dof_vel_limits']); source['velocity']='hash-matched saved asset.dof_vel_limits'
    target = COMPARISON_HEIGHT_TARGET_M
    # This is explicitly a QP height target, not a spawn/termination height.
    qp_target = meta.get('effective_qp',{}).get('height_target')
    override = overrides.get(meta['approach'], {})
    if override and not override.get('reason'): raise ValueError('Overrides require a documented reason')
    for key in lim:
        if key in override:
            lim[key] = np.broadcast_to(np.asarray(override[key],dtype=float),(len(names),)); source[key]='explicit override: '+override['reason']
        if lim[key].shape != (len(names),) or not np.isfinite(lim[key]).all(): raise ValueError('Invalid joint limits')
    if np.any(lim['lower']>=lim['upper']) or np.any(lim['velocity']<=0) or np.any(lim['torque']<=0):raise ValueError('Unordered/nonpositive physical limits')
    target = override.get('height_target_m', target)
    if target is not None and not np.isfinite(target):raise ValueError('Nonfinite height target')
    return names, lim, target, qp_target, source


class Episode:
    def __init__(self, identity, names):
        self.row = dict(identity); self.names=names; self.metrics=defaultdict(Moments)
        self.constraints={}; self.joints=defaultdict(Moments); self.seen={'control':set(),'physics':set()}
        self.terminal_tick=None; self.control_last=-1; self.physics_last=-1; self.previous_target=None
        self.last_physics_key=None; self.last_keys={}
        self.samples=0; self.physics_n=0; self.distance=0.; self.power_n=0
        self.energy=defaultdict(float); self.flags=defaultdict(int); self.qp=defaultdict(int)
        self.height_at_end={}

    def metric(self, name, value): self.metrics[name].add(value)

    def check(self, b, stream):
        keys=list(zip(b['control_id'].tolist(), b['substep_id'].tolist())) if stream=='physics' else b['control_id'].tolist()
        if len(set(keys))!=len(keys) or self.seen[stream].intersection(keys): raise ValueError('Duplicate interval in episode')
        if keys!=sorted(keys) or (keys and stream in self.last_keys and keys[0]<=self.last_keys[stream]):raise ValueError('Nonchronological episode stream')
        if keys:self.last_keys[stream]=keys[-1]
        self.seen[stream].update(keys)
        if len(b['control_id']):
            if stream=='control': self.control_last=int(max(b['control_id']))
            else:
                self.physics_last=int(max(b['control_id']));self.last_physics_key=keys[-1]

    def control(self,b,dt,target,qp_target):
        self.check(b,'control'); n=len(b['control_id']); self.samples+=n
        for flag in ('failure','timeout','numerical_invalid','boundary_censored','nonfailure_reset','terminal'):
            self.flags[flag]+=int(b.get(flag,np.zeros(n,dtype=bool)).sum())
        if b.get('terminal',np.zeros(n,dtype=bool)).any():
            ticks=b['control_id'][b['terminal']]
            if self.terminal_tick is not None or len(ticks)!=1: raise ValueError('Multiple terminals in episode')
            self.terminal_tick=int(ticks[0])
        for k in b:
            if k.startswith('termination_reason_'):
                self.flags[k]+=int((b[k]&b['failure']).sum())
        v=b['velocity_body_m_s']; w=b['omega_body_rad_s']; cmd=b['command']
        err=v[:,:2]-cmd[:,:2]
        self.metric('planar_error',np.linalg.norm(err,axis=-1))
        for i,k in enumerate(('vx_error','vy_error')):self.metric(k,err[:,i])
        self.metric('yaw_rate_error',w[:,2]-cmd[:,2])
        rpy=b['rpy_rad']
        if 'heading_target_rad'in b:self.metric('heading_error',np.arctan2(np.sin(rpy[:,2]-b['heading_target_rad']),np.cos(rpy[:,2]-b['heading_target_rad'])))
        for i,k in enumerate(('roll','pitch')):
            self.metric(k,rpy[:,i]); self.metric(k+'_rate',w[:,i])
        self.metric('vertical_velocity',v[:,2])
        self.metric('roll_pitch_rate_norm_rad_s',np.linalg.norm(w[:,:2],axis=-1))
        # Horizontal projected UNIT gravity; full 3-D norm is identically one.
        self.metric('projected_gravity_xy_norm',np.sqrt(np.sin(rpy[:,1])**2 +
            (np.sin(rpy[:,0])*np.cos(rpy[:,1]))**2))
        for k in ('height_uniform_m','height_estimator_label_m'):
            if k in b:
                self.metric(k,b[k])
                if target is not None:self.metric(k+'_error',b[k]-target)
                if qp_target is not None:self.metric(k+'_qp_target_error',b[k]-qp_target)
        if 'height_estimator_label_m'in b:
            for tick,value,terminal in zip(b['control_id'],b['height_estimator_label_m'].reshape(-1),b['terminal']):
                if not terminal and np.isfinite(value):self.height_at_end[int(tick)]=float(value)
        if 'terrain_travel_class'in b:
            for code,name in [(0,'stationary'),(1,'level'),(2,'ascending'),(3,'descending')]:
                mask=(b['terrain_travel_class']==code)&b.get('terrain_travel_valid',np.ones(n,bool))
                self.metric('travel_'+name+'_planar_error',np.linalg.norm(err[mask],axis=-1))
        for key in ('adaptive_action','nominal_action'):
            if key in b:self.metric('mule_'+key+'_norm',np.linalg.norm(b[key],axis=-1))

    def physics(self,b,dt,lim,tolerance):
        self.check(b,'physics');n=len(b['control_id']);self.physics_n+=n
        applied=b['applied_actuator_readback_Nm'];before=b['before_joint_velocity_rad_s'];after=b['after_joint_velocity_rad_s']
        valid=np.isfinite(applied).all(-1)&np.isfinite(before).all(-1)&np.isfinite(after).all(-1)
        _,power=mechanical_power(applied[valid],before[valid],after[valid],dt);self.power_n+=int(valid.sum())
        for key,x in power.items():self.metric('power_'+key+'_W',x);self.energy[key]+=float(x.sum()*dt)
        displacement=np.linalg.norm(b['after_position_world_m'][:,:2]-b['before_position_world_m'][:,:2],axis=-1)
        self.distance+=float(displacement[np.isfinite(displacement)].sum())
        fields={'measured_position':('after_joint_position_rad','lower','upper'),
                'commanded_position':('position_target_rad','lower','upper'),
                'measured_velocity':('after_joint_velocity_rad_s',None,'velocity'),
                'explicit_velocity_target':('velocity_target_rad_s',None,'velocity'),
                'requested_torque':('requested_total_torque_Nm',None,'torque'),
                'delayed_requested_torque':('clipped_delayed_requested_total_Nm',None,'torque'),
                'executed_torque':('executed_torque_Nm',None,'torque'),
                'applied_torque':('applied_actuator_readback_Nm',None,'torque')}
        for name,(key,lo,hi) in fields.items():
            if key not in b:continue
            lower=lim[lo] if lo else -lim[hi]
            part=constraint_summary(b[key],lower,lim[hi],dt,tolerance)
            c=self.constraints.setdefault(name,dict(n=0,any=0,hits=np.zeros(12),integral=np.zeros(12),maximum=np.zeros(12),total=np.zeros(12)))
            for k in ('n','any','hits','integral','total'):c[k]+=part[k]
            c['maximum']=np.maximum(c['maximum'],part['maximum'])
        for name,key in [('applied_torque','applied_actuator_readback_Nm'),('executed_torque','executed_torque_Nm'),
                         ('nominal_PD','nominal_PD_Nm'),('feedforward','executed_equivalent_feedforward_Nm')]:
            if key in b:
                self.metric(name,b[key]);self.metric(name+'_vector_norm',np.linalg.norm(b[key],axis=-1))
                for i,j in enumerate(self.names):self.joints[name+'|'+j].add(b[key][:,i])
        if 'nominal_PD_Nm'in b:
            pd_=b['nominal_PD_Nm'];ff=b['executed_equivalent_feedforward_Nm']
            self.metric('pd_ff_cancellation_Nm',np.maximum(np.abs(pd_)+np.abs(ff)-np.abs(pd_+ff),0)*.5)
            numerator,denominator=power_cancellation(pd_,ff,(before+after)*.5)
            self.metric('power_cancellation_numerator_W',numerator)
            self.metric('power_cancellation_denominator_W',denominator)
        # Target slew is deliberately distinct from the explicit velocity target.
        for tick,sub,q in zip(b['control_id'],b['substep_id'],b['position_target_rad']):
            stamp=int(tick)*self.row['decimation']+int(sub)
            if self.previous_target is not None and stamp==self.previous_target[0]+1:
                self.metric('position_target_slew_rad_s',(q-self.previous_target[1])/dt)
            self.previous_target=(stamp,q.copy())
        qmask=b.get('qp_valid',np.zeros(n,bool))&(b.get('qp_stage',np.full(n,-1))>=0)
        self.qp['updates']+=int(qmask.sum())
        for stage,name in enumerate(('primary','recovery','fallback')):self.qp[name]+=int((qmask&(b['qp_stage']==stage)).sum())
        for stage in (0,1):
            key='qp_backend_status_valid'
            if key in b:
                m=qmask&b[key][:,stage];self.qp[f'status_observed_stage{stage}']+=int(m.sum())
                for status,count in zip(*np.unique(b['qp_backend_status'][m,stage],return_counts=True)):
                    self.qp[f'status_stage{stage}_{int(status)}']+=int(count)
            if 'qp_backend_iterations_valid'in b:
                m=qmask&b['qp_backend_iterations_valid'][:,stage]
                self.metric(f'qp_backend_iterations_stage{stage}',b['qp_backend_iterations'][m,stage])
        if qmask.any():
            delta=b['executed_torque_Nm']-b['nominal_torque_Nm']
            self.metric('correction_Nm',delta[qmask]);self.metric('correction_vector_norm_Nm',np.linalg.norm(delta[qmask],axis=-1))
            for i,j in enumerate(self.names):self.joints['correction_Nm|'+j].add(delta[qmask,i])
            self.qp['interventions']+=int((np.abs(delta[qmask]).max(-1)>tolerance).sum())
            self.qp['clipped']+=int(b['correction_clipped'][qmask].sum())
            for key in ('execution_alpha','qp_equality_residual','qp_inequality_residual','qp_execution_inequality_violation_model','recovery_slack'):
                if key in b:self.metric(key,b[key][qmask])
            for key in b:
                if key.startswith('objective_') and key!='objective_valid':self.metric(key,b[key][qmask&b['objective_valid']])
                if key.startswith('qp_diagnostic__'):self.metric(key,b[key][qmask])
        # Shadow comparisons at recorded availability time, not oracle QP input.
        pm=b.get('prediction_valid',np.zeros(n,bool))&~b.get('ground_contact_invalid',np.zeros(n,bool))
        if pm.any():
            self.metric('grf_raw_world_error_N',b['grf_prediction_world_N'][pm]-b['ground_total_world_N'][pm])
            for i,axis in enumerate('xyz'):
                self.metric('grf_raw_world_error_'+axis+'_N',(b['grf_prediction_world_N']-b['ground_total_world_N'])[pm,:,i])
            contact=np.linalg.norm(b['ground_normal_world_N'],axis=-1)>self.row['contact_threshold_n']
            predicted=b['contact_probability']>=.5
            finite=np.isfinite(b['contact_probability'])&pm[:,None]
            self.qp['contact_tp']+=int((predicted&contact&finite).sum());self.qp['contact_fp']+=int((predicted&~contact&finite).sum());self.qp['contact_fn']+=int((~predicted&contact&finite).sum())
            # A held estimate is assessed only at its update timestamp (substep 0).
            first=pm&(b['substep_id']==0)
            velocity=world_to_body(b['before_velocity_world_m_s'],b['before_quaternion_wxyz'])
            if self.row.get('explicit_velocity_scale') is not None:
                self.metric('explicit_velocity_error_m_s',(b['explicit_estimate'][:,:3]/self.row['explicit_velocity_scale']-velocity)[first])
            h=np.array([self.height_at_end.get(int(t)-1,np.nan) for t in b['control_id']])
            self.metric('explicit_height_error_m',(b['explicit_estimate'][:,11]-h)[first])
            wm=pm&b.get('liquid_reaction_valid',np.zeros(n,bool))
            raw=b['raw_wrench_prediction_yaw_N_Nm'];q=b['prediction_solve_quaternion_xyzw']
            pred=np.concatenate((yaw_to_world(raw[:,:3],q),yaw_to_world(raw[:,3:],q)),axis=-1)
            for i,axis in enumerate(('fx_N','fy_N','fz_N','mx_Nm','my_Nm','mz_Nm')):
                self.metric('wrench_interval_world_error_'+axis,(pred-b['liquid_reaction_interval_world'])[wm,i])
        if 'native_velocity_estimate_valid'in b:
            mask=b['native_velocity_estimate_valid']&(b['substep_id']==0)
            self.metric('native_velocity_error_m_s',(b['native_velocity_estimate_body_m_s']-world_to_body(b['before_velocity_world_m_s'],b['before_quaternion_wxyz']))[mask])
        for name,maskkey in [('liquid_r_B','liquid_aggregate_valid'),('liquid_v_B','liquid_aggregate_valid'),('liquid_reaction_interval_body','liquid_reaction_valid')]:
            if name in b:
                mask=b.get(maskkey,np.zeros(n,bool));self.metric(name,b[name][mask])
        if 'feet_velocity_world_m_s'in b:
            ground=~b['ground_contact_invalid'];contact=np.linalg.norm(b['ground_normal_world_N'],axis=-1)>self.row['contact_threshold_n']
            self.metric('contact_foot_planar_speed_m_s',np.linalg.norm(b['feet_velocity_world_m_s'][...,:2],axis=-1)[ground[:,None]&contact])

    def finish(self,dt):
        row=self.row.copy();row.update(samples=self.samples,physics_samples=self.physics_n,exposure_s=self.samples*dt,
            duration_s=self.samples*dt,complete=int(self.terminal_tick is not None and self.last_physics_key==(self.terminal_tick,self.row['decimation']-1)),
            distance_m=self.distance,power_valid_samples=self.power_n)
        row.update({k:int(v>0) for k,v in self.flags.items()})
        row['incomplete']=1-row['complete'];row['started']=int(self.samples>0 or self.physics_n>0)
        row['success']=int(row.get('timeout',0) and row['complete'] and not any(row.get(k,0) for k in ('failure','numerical_invalid','boundary_censored','nonfailure_reset')))
        for name,m in self.metrics.items():
            for k,v in m.result().items():row[name+'__'+k]=v
        denominator=row.get('power_cancellation_denominator_W__sum',0)
        row['power_cancellation_ratio']=(row['power_cancellation_numerator_W__sum']/denominator
            if denominator>0 else None)
        if row.get('numerical_invalid',0):
            # Retain the failure, coverage and finite-prefix diagnostics, but do not
            # let invalid trajectories appear to have good headline tracking.
            for key in list(row):
                if key.startswith(('planar_error__','vx_error__','vy_error__','yaw_rate_error__')) and not key.endswith('__count'):row[key]=None
        for k,v in self.energy.items():
            row['energy_'+k+'_J']=v
            row['energy_'+k+'_J_per_m']=v/self.distance if self.distance>.1 else None
        row.update({'qp_'+k:int(v) for k,v in self.qp.items()})
        updates=self.qp['updates'];row['qp_enabled']=int(updates>0 or self.row['qp_configured'])
        for k,den in [('updates_per_control',self.samples),('updates_per_s',row['exposure_s'])]:row['qp_'+k]=updates/den if den and row['qp_enabled'] else None
        for key in ('primary','recovery','fallback','clipped','interventions'):row['qp_'+key+'_fraction']=self.qp[key]/updates if updates else None
        tp,fp,fn=(self.qp[k] for k in ('contact_tp','contact_fp','contact_fn'))
        row['contact_precision']=tp/(tp+fp) if tp+fp else None;row['contact_recall']=tp/(tp+fn) if tp+fn else None
        row['contact_f1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        constraints=[]
        for signal,c in self.constraints.items():
            for index,joint in enumerate(['ALL',*self.names]):
                i=index-1;num=c['hits'].sum() if index==0 else c['hits'][i];den=c['n']*(len(self.names) if index==0 else 1)
                constraints.append(dict(**{k:row[k] for k in ('approach','episode_key','condition')},signal=signal,joint=joint,
                    samples=c['n'],violation_time_fraction=(c['any']/c['n'] if index==0 and c['n'] else num/den if den else None),
                    joint_time_fraction=num/den if den else None,affected_episode=int(num>0),
                    excess_integral=float(c['integral'].sum() if index==0 else c['integral'][i]),
                    excess_max=float(c['maximum'].max() if index==0 else c['maximum'][i]),
                    excess_mean=float(c['total'].sum()/den if index==0 and den else c['total'][i]/den if den else 0)))
        effort=[]
        for key,m in self.joints.items():
            signal,joint=key.split('|');effort.append(dict(approach=row['approach'],episode_key=row['episode_key'],condition=row['condition'],signal=signal,joint=joint,**m.result()))
        return row,constraints,effort


def cohort_analysis(path,meta,manifest,config,overrides,tolerance,fk=False):
    names,lim,target,qp_target,sources=settings(path,meta,config,overrides)
    cohort=next(c for c in manifest['cohorts'] if c['cohort_id']==meta['cohort']['cohort_id'])
    assigned=[e for e in manifest['episodes'] if e['cohort']==cohort['cohort_id']]
    partial=(path/'recovered.json').exists();marker=path/('recovered.json' if partial else 'complete.json')
    retained=set(read(marker)['episode_ids']) if marker.exists() else None
    if partial and not retained:return dict(episodes=[],constraints=[],effort=[],audit={'source':str(path),'skipped_empty_recovery':True})
    dt=float(meta['effective_environment']['sim']['dt']);decimation=int(meta['effective_environment']['control']['decimation'])
    states={}
    for e in assigned:
        if partial and e['episode_id'] not in retained:continue
        cond=f"{cohort['material_profile']}|{cohort['requested_fill_volume_l']:g}L|{e['terrain_family']}"
        key=episode_identity(meta['approach'],meta['checkpoint_sha256'],manifest['seed'],e['episode_id'],cond,e['seed'])
        identity=dict(approach=meta['approach'],episode_id=e['episode_id'],episode_key=key,condition=cond,
            material=cohort['material_profile'],volume_l=cohort['requested_fill_volume_l'],terrain=e['terrain_family'],
            scenario_seed=e['seed'],campaign_seed=manifest['seed'],checkpoint_sha256=meta['checkpoint_sha256'],
            decimation=decimation,
            contact_threshold_n=meta['grf_semantics']['processor']['contact_threshold_n'],
            qp_configured=bool(meta.get('effective_qp')),height_target_m=target,qp_height_target_m=qp_target,
            explicit_velocity_scale=(config or {}).get('normalization',{}).get('obs_scales',{}).get('lin_vel',meta.get('effective_qp',{}).get('height_velocity_obs_scale')),
            actual_mass_kg=meta.get('actual_mass_kg'),geometric_volume_l=cohort['geometric_fill_volume_l'],
            particle_rest_volume_l=meta.get('particle_rest_volume_l'),source=str(path),recovered=int(partial))
        states[e['episode_id']]=Episode(identity,names)
    fk_model=None
    if fk:
        import pinocchio as pin
        spec=meta['fk_model'];fk_model=pin.buildModelFromUrdf(str(path/spec['file']),pin.JointModelFreeFlyer())
        fk_data=fk_model.createData();joint_ids=[fk_model.joints[fk_model.getJointId(j)].idx_q for j in names]
        feet=[fk_model.getFrameId(j) for j in spec['foot_names']]
    for stream in ('control','physics'):
        if not (path/stream/'chunks.json').exists() and not (path/stream/'complete.json').exists():continue
        for block in chunks(path/stream,partial=True):
            for eid in np.unique(block['episode_id'][block['valid_episode']]):
                if int(eid) not in states:continue
                b=selected(block,eid)
                if stream=='control':states[int(eid)].control(b,dt*decimation,target,qp_target)
                else:
                    states[int(eid)].physics(b,dt,lim,tolerance)
                    if fk_model is not None:
                        targets=[];indices=[]
                        for i in range(len(b['control_id'])):
                            q=pin.neutral(fk_model);q[:3]=b['before_position_world_m'][i]
                            q[3:7]=b['before_quaternion_wxyz'][i,[1,2,3,0]];q[joint_ids]=b['position_target_rad'][i]
                            if not np.isfinite(q).all():continue
                            pin.framesForwardKinematics(fk_model,fk_data,q);targets.append(np.stack([fk_data.oMf[j].translation.copy() for j in feet]));indices.append(i)
                        if targets:
                            for label,key in [('simultaneous','before_feet_position_world_m'),('next_state','feet_position_world_m')]:
                                states[int(eid)].metric('fk_'+label+'_error_m',np.asarray(targets)-b[key][indices])
    rows=[];constraints=[];effort=[]
    for eid,s in states.items():
        if not s.samples and not s.physics_n:continue
        row,c,j=s.finish(dt*decimation)
        if retained is not None and eid in retained and not row['complete']:raise ValueError(f'Missing terminal stream for retained episode {eid}: {path}')
        rows.append(row);constraints.extend(c);effort.extend(j)
    timing=meta.get('timing',{})
    audit=dict(source=str(path),approach=meta['approach'],limits={k:v.tolist() for k,v in lim.items()},limit_sources=sources,
        saved_configuration_recovered=config is not None,height_target_m=target,qp_height_target_m=qp_target,
        height_target_source='Explicit common comparison target (per-method analysis overrides take precedence)',
        qp_batch_calls=timing.get('qp_calls'),qp_total_gpu_ms=timing.get('qp_gpu_ms'),
        solver_backend_counters=meta.get('solver_backend_counters'),recorded_episode_ids=sorted(states),
        runtime_identity=meta.get('versions'),grf_semantics=meta.get('grf_semantics'),
        note='URDF limits are reference physical limits; runtime override equivalence requires matching saved config or explicit override.')
    return dict(episodes=rows,constraints=constraints,effort=effort,audit=audit)


def episode_identity(approach, checkpoint, campaign_seed, episode_id, condition, scenario_seed):
    # Episode IDs restart in additional-volume campaigns. A matching local ID
    # is only the same episode when its condition and scenario seed also match.
    return digest([approach, checkpoint, campaign_seed, episode_id, condition, scenario_seed])


def deduplicate(rows):
    seen={}
    for row in rows:
        key=row['episode_key']
        if key in seen:
            a={k:v for k,v in seen[key].items() if k not in ('source','recovered')}
            b={k:v for k,v in row.items() if k not in ('source','recovered')}
            if a!=b:raise ValueError(f'Conflicting duplicate episode: {key}')
        else:seen[key]=row
    return list(seen.values())


HEADLINE=['planar_error__rms','planar_error__mae','vx_error__rms','vy_error__rms','vx_error__mean','vy_error__mean',
          'yaw_rate_error__rms','yaw_rate_error__mae','heading_error__mae','roll__rms','pitch__rms',
          'roll_rate__rms','pitch_rate__rms','vertical_velocity__std','applied_torque__rms','power_absolute_W__mean',
          'roll__abs_p95','pitch__abs_p95','roll__abs_max','pitch__abs_max',
          'height_uniform_m_error__rms','height_uniform_m_error__mae','height_uniform_m_error__mean',
          'height_estimator_label_m_error__rms','height_estimator_label_m_error__mae','height_estimator_label_m_error__mean',
          'applied_torque__mae','applied_torque__abs_p95','applied_torque__abs_max',
          'power_signed_W__mean','power_positive_W__mean','power_negative_W__mean',
          'energy_absolute_J','energy_absolute_J_per_m',
          'planar_error__mean','vertical_velocity__mae','projected_gravity_xy_norm__mean',
          'roll_pitch_rate_norm_rad_s__mean','feedforward_vector_norm__mean',
          'nominal_PD_vector_norm__mean','power_cancellation_ratio']


def aggregate(episodes, bootstrap=1000):
    """Equal episodes within conditions; equal common conditions in headline."""
    df=pd.DataFrame(episodes);numeric=df.select_dtypes(include='number').columns
    conditions=df.groupby(['approach','condition'],sort=True)[numeric].mean(numeric_only=True).reset_index()
    counts=df.groupby(['approach','condition']).size().rename('episodes').reset_index()
    conditions=conditions.merge(counts,on=['approach','condition'])
    totals=df.groupby(['approach','condition'])[['failure','success','timeout','numerical_invalid','boundary_censored','incomplete','exposure_s']].sum().add_suffix('_total').reset_index()
    conditions=conditions.merge(totals,on=['approach','condition'])
    conditions['physical_failure_pct']=100*conditions.failure
    conditions['failures_per_100_robot_s']=100*conditions.failure_total/conditions.exposure_s_total
    condition_sets=[set(g.condition) for _,g in df.groupby('approach')]
    common=set.intersection(*condition_sets) if condition_sets else set()
    rows=[];rng=np.random.default_rng(1234)
    for method,g in df.groupby('approach'):
        for mode in ('condition_balanced_common','pooled_exposure_all'):
            selected=g[g.condition.isin(common)] if mode.startswith('condition') else g
            row=dict(approach=method,aggregation=mode,episodes=len(selected),conditions=selected.condition.nunique(),
                     exposure_s=float(selected.exposure_s.sum()))
            if selected.empty: rows.append(row);continue
            def mean(col):
                return float(selected.groupby('condition')[col].mean().mean()) if mode.startswith('condition') else float(selected[col].mean())
            row['failure_count']=int(selected.failure.sum())
            row['physical_failure_pct']=100*mean('failure');row['success_pct']=100*mean('success')
            for flag in ('numerical_invalid','boundary_censored','incomplete','timeout'):
                row[flag+'_episodes']=int(selected[flag].sum());row[flag+'_pct']=100*mean(flag)
            row['failures_per_100_robot_s']=float(100*(selected.groupby('condition').failure.sum()/selected.groupby('condition').exposure_s.sum()).mean()) if mode.startswith('condition') else float(100*selected.failure.sum()/selected.exposure_s.sum())
            row['duration_s']=float(selected.groupby('condition').duration_s.mean().mean()) if mode.startswith('condition') else float(selected.duration_s.mean())
            for k in HEADLINE:
                if k not in selected:continue
                valid=selected[k].notna(); row[k+'_episodes']=int(valid.sum())
                row[k+'_conditions']=int(selected.loc[valid,'condition'].nunique())
                if mode.startswith('condition'):row[k]=float(selected.groupby('condition')[k].mean().mean())
                elif k=='power_cancellation_ratio':
                    denominator=selected['power_cancellation_denominator_W__sum'].sum()
                    row[k]=float(selected['power_cancellation_numerator_W__sum'].sum()/denominator) if denominator>0 else None
                elif k.endswith('__rms'):
                    stem=k[:-5];count=stem+'__count';square=stem+'__sum_square'
                    row[k]=float(np.sqrt(selected.loc[valid,square].sum()/selected.loc[valid,count].sum())) if valid.any() else None
                elif k.endswith('_J'):row[k]=float(selected[k].sum()) if valid.any() else None
                else:
                    count=k.split('__')[0]+'__count'
                    weights=selected.loc[valid,count] if count in selected else selected.loc[valid,'exposure_s']
                    row[k]=float(np.average(selected.loc[valid,k],weights=weights)) if valid.any() else None
            if mode.startswith('condition') and bootstrap:
                groups=[v for _,v in selected.groupby('condition')]
                for metric in ['failure',*HEADLINE[:1]]:
                    if metric not in selected:continue
                    means=[]
                    for _ in range(bootstrap):
                        vals=[v[metric].to_numpy()[rng.integers(len(v),size=len(v))] for v in groups]
                        good=[x[np.isfinite(x)].mean() for x in vals if np.isfinite(x).any()]
                        means.append(np.mean(good) if good else np.nan)
                    finite=np.asarray(means);finite=finite[np.isfinite(finite)]
                    if len(finite):row[metric+'_ci_low'],row[metric+'_ci_high']=np.quantile(finite,[.025,.975]).tolist()
            rows.append(row)
    coverage=[]
    union=set.union(*condition_sets)
    for method,g in df.groupby('approach'):
        for c in sorted(union):coverage.append(dict(approach=method,condition=c,episodes=int((g.condition==c).sum()),headline_common=c in common))
    overall=pd.DataFrame(rows)
    return conditions,overall,pd.DataFrame(coverage)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'diagnostics/rss_initial_results')
    p.add_argument('--output',type=Path,default=ROOT/'diagnostics/rss_expanded_analysis_20261204',
                   help='Output directory; expanded-data default preserves the original analysis')
    p.add_argument('--approach',nargs='+');p.add_argument('--condition',nargs='+',help='Exact material|volumeL|terrain keys')
    p.add_argument('--overrides',type=Path,help='JSON keyed by saved approach; reason required; height_target_m/lower/upper/velocity/torque')
    p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--tolerance',type=float,default=1e-5)
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--fk',action='store_true',help='Optional slower CPU pinned-URDF target FK; does not write raw inputs')
    args=p.parse_args(argv)
    if args.bootstrap<0 or not np.isfinite(args.tolerance) or args.tolerance<0:p.error('Invalid bootstrap/tolerance')
    out=args.output;out.mkdir(parents=True,exist_ok=True);overrides=read(args.overrides) if args.overrides else {}
    configs=list(args.input.rglob('*resolved_config.json'))+list((ROOT/'logs').rglob('hard_pact_resolved_config.json'))
    episodes=[];constraints=[];effort=[];audits=[];planned={}
    sources=list(discover(args.input));code=filehash(Path(__file__))
    for index,(path,meta) in enumerate(sources):
        if args.approach and meta['approach'] not in args.approach:continue
        manifest=scenarios(path,meta);config=recover_config(meta,configs)
        cohort=next(c for c in manifest['cohorts'] if c['cohort_id']==meta['cohort']['cohort_id'])
        for e in manifest['episodes']:
            if e['cohort']!=cohort['cohort_id']:continue
            condition=f"{cohort['material_profile']}|{cohort['requested_fill_volume_l']:g}L|{e['terrain_family']}"
            if args.condition and condition not in args.condition:continue
            planned[(meta['approach'],meta['checkpoint_sha256'],manifest['seed'],e['episode_id'],condition,e['seed'])]=condition
        files=sorted(x for x in path.rglob('*') if x.is_file() and x.suffix in ('.npz','.json','.urdf'))
        fingerprint=digest([VERSION,code,str(path.resolve()),[(str(x.relative_to(path)),x.stat().st_size,x.stat().st_mtime_ns) for x in files],overrides,config,args.tolerance,args.fk])
        cache=out/'cache'/f'{fingerprint}.json'
        if cache.exists() and not args.rebuild_cache:result=read(cache);status='cached'
        else:result=cohort_analysis(path,meta,manifest,config,overrides,args.tolerance,args.fk);save(cache,result);status='read'
        episodes.extend(result['episodes']);constraints.extend(result['constraints']);effort.extend(result['effort']);audits.append(result['audit'])
        print(f'{index+1}/{len(sources)} {meta["approach"]} {path.name}: {status}, {len(result["episodes"])} episodes',flush=True)
    episodes=deduplicate(episodes)
    if args.condition:episodes=[x for x in episodes if x['condition'] in args.condition]
    if not episodes:raise ValueError('No started episodes selected')
    ids={x['episode_key'] for x in episodes}
    df=pd.DataFrame(episodes).fillna({k:0 for k in ('failure','timeout','numerical_invalid','boundary_censored','nonfailure_reset')})
    # Make absent event flags explicit without fabricating absent measurements.
    for k in ('failure','timeout','numerical_invalid','boundary_censored','nonfailure_reset'):
        if k not in df:df[k]=0
    pc,overall,coverage=aggregate(df.to_dict('records'),args.bootstrap)
    expected=defaultdict(int)
    for key,condition in planned.items():expected[(key[0],condition)]+=1
    planned_frame=pd.DataFrame([dict(approach=a,condition=c,expected_episodes=n) for (a,c),n in expected.items()])
    coverage=planned_frame.merge(coverage,on=['approach','condition'],how='outer')
    coverage['episodes']=coverage.episodes.fillna(0).astype(int)
    coverage['missing_episodes']=coverage.expected_episodes-coverage.episodes
    df.to_csv(out/'per_episode.csv',index=False);pc.to_csv(out/'per_condition.csv',index=False)
    overall.to_csv(out/'overall.csv',index=False);coverage.to_csv(out/'coverage.csv',index=False)
    paper_columns={'approach':'Method','episodes':'Episodes','failure_count':'# Fail',
        'height_estimator_label_m_error__mae':'Height error MAE (m)',
        'planar_error__mean':'Planar error mean norm (m/s)','yaw_rate_error__mae':'Yaw rate MAE (rad/s)',
        'projected_gravity_xy_norm__mean':'Gravity XY mean norm',
        'vertical_velocity__mae':'Vertical speed MAE (m/s)',
        'roll_pitch_rate_norm_rad_s__mean':'Angular XY mean norm (rad/s)',
        'power_absolute_W__mean':'J.P. (W)','feedforward_vector_norm__mean':'FF mean norm (Nm)',
        'nominal_PD_vector_norm__mean':'PD mean norm (Nm)','power_cancellation_ratio':'P.C.'}
    overall.loc[overall.aggregation=='condition_balanced_common'].reindex(columns=paper_columns).rename(columns=paper_columns).to_csv(out/'paper_metrics.csv',index=False)
    joint=pd.DataFrame([x for x in constraints if x['episode_key'] in ids]).drop_duplicates()
    joint.to_csv(out/'joint_constraints_per_episode.csv',index=False)
    summaries=[]
    for (a,c,s,j),g in joint.groupby(['approach','condition','signal','joint']):
        summary=dict(approach=a,condition=c,signal=s,joint=j,episodes=len(g),samples=int(g.samples.sum()),
            affected_episode=float(g.affected_episode.mean()),excess_integral=float(g.excess_integral.sum()),excess_max=float(g.excess_max.max()))
        for k in ('violation_time_fraction','joint_time_fraction','excess_mean'):
            good=g[k].notna()&(g.samples>0);summary[k]=float(np.average(g.loc[good,k],weights=g.loc[good,'samples'])) if good.any() else None
        summaries.append(summary)
    pd.DataFrame(summaries).to_csv(out/'joint_constraints.csv',index=False)
    pd.DataFrame([x for x in effort if x['episode_key'] in ids]).drop_duplicates().to_csv(out/'joint_effort.csv',index=False)
    qpcols=[x for x in df if x.startswith(('qp_','correction','execution_alpha','objective_','recovery_slack'))]
    df[['approach','episode_key','condition','exposure_s',*qpcols]].to_csv(out/'qp_summary.csv',index=False)
    save(out/'audit.json',audits)
    pd.DataFrame([{k:a.get(k) for k in ('source','approach','qp_batch_calls','qp_total_gpu_ms')} for a in audits]).to_csv(out/'qp_timing.csv',index=False)
    limitations=dict(common_conditions=int(coverage[coverage.headline_common].condition.nunique()),
        matching_basis='Material × requested fill volume × assigned terrain.',
        training_seed_inference='One checkpoint per method; bootstrap describes episode sampling, not training-seed uncertainty.',
        height_targets_missing=sorted(df[df.height_target_m.isna()].approach.unique()),
        quantiles='Absolute quantiles: deterministic uniform-priority reservoir of 4096 scalar values per episode/metric; exact for smaller samples.',
        limits='Pinned URDF reference; velocity overrides from hash-matched configs where recovered. See audit.json. Runtime limits not explicitly recorded.',
        power='Mechanical actuator power only; applied readback times mean pre/post joint velocity. Net energy divided by XY path length only above 0.1 m.',
        optional_unavailable=['independent pose estimator','electrical energy','unrecorded QP solver attempts']+([] if args.fk else ['optional pinned-model FK not requested (--fk)']),
        frame_notes='Raw GRF world error uses recorded solve-time quaternion and completed interval ground total; not the clipped control label. No future estimator inputs.',
        invalid='Numerical-invalid episodes retained in outcome denominators; headline tracking unavailable, not finite-prefix success.')
    save(out/'limitations.json',limitations)
    def descriptor(k):
        unit='dimensionless'
        if any(x in k for x in ('velocity','speed','planar_error','vx_error','vy_error')):unit='m/s'
        if any(x in k for x in ('roll','pitch','heading')):unit='rad'
        if 'rate' in k and ('yaw' in k or 'roll' in k or 'pitch' in k):unit='rad/s'
        if 'height' in k or k.startswith('fk_'):unit='m'
        if any(x in k for x in ('torque','correction_Nm','feedforward','nominal_PD','_Nm')):unit='Nm'
        if 'power_' in k:unit='W'
        if k=='power_cancellation_ratio' or k.startswith('projected_gravity_xy_norm'):unit='dimensionless'
        if k.startswith('roll_pitch_rate_norm_rad_s'):unit='rad/s'
        if 'energy_' in k:unit='J/m' if k.endswith('_per_m') else 'J'
        if 'grf_' in k and 'error' in k:unit='N'
        if 'wrench_interval_world_error_' in k:unit='Nm' if '_m' in k.split('error_')[-1] or any(x in k for x in ('_mx_','_my_','_mz_')) else 'N'
        if k.endswith('__count'):unit='finite scalar samples'
        suffix=k.split('__')[-1] if '__' in k else None
        formula={'rms':'sqrt(sum(x²)/count)','mae':'sum(abs(x))/count','mean':'sum(x)/count (signed bias for errors)',
                 'std':'sqrt(mean(x²)-mean(x)²)','abs_p95':'95th percentile abs(x)','abs_p99':'99th percentile abs(x)',
                 'abs_max':'max(abs(x))','count':'finite values after validity/episode masks'}.get(suffix,'See named metric family definitions')
        return dict(episode_availability=int(df[k].notna().sum()),units=unit,formula=formula,
            denominator='paired finite scalar samples after validity masks' if suffix else 'episode-level; see family definition')
    dictionary={k:descriptor(k) for k in df}
    save(out/'metric_dictionary.json',dict(version=VERSION,metrics=dictionary,
        formulas={'__mean':'sum(x)/finite count; signed bias for error metrics','__mae':'sum(abs(x))/finite count',
        '__rms':'sqrt(sum(x²)/finite count)','planar_error':'norm(v_xy-command_xy); RMS is vector RMSE, not component-averaged',
        'constraint':'max(lower-x, x-upper, 0) after numerical tolerance; ALL time fraction=any joint; joint-time denominator=N*12',
        'energy':'sum(power_W*physics_dt); positive/negative split per joint before robot summation',
        'power_cancellation_ratio':'Eq. 19: sum(|PD dot dq|+|FF dot dq|-|(PD+FF) dot dq|) / sum(|PD dot dq|+|FF dot dq|); paired finite rows, zero denominator unavailable. dq is mean pre/post interval velocity; FF is executed equivalent physical feedforward.',
        'projected_gravity_xy_norm':'sqrt(sin(pitch)^2 + sin(roll)^2*cos(pitch)^2); horizontal norm of body-frame unit gravity',
        'roll_pitch_rate_norm_rad_s':'norm(body angular velocity xy); mean norm is not RMS',
        'paper_energy':'J.P.=mean(sum_j abs(applied_tau_j*dq_j)); torque columns=mean per-step L2 norm of physical executed equivalent FF / nominal PD, not normalized actions',
        'QP updates':'qp_valid & qp_stage>=0 per assigned valid environment interval; stages 0/1/2 primary/recovery/fallback',
        'aggregation':'Headline equal condition means of episode metrics on common conditions. Pooled explicitly exposure-weighted. Percentages of outcomes use episodes.',
        'timing':'gpu_timing/metadata batch timing is not individual robot solver latency'},
        units={'velocity':'m/s','angular':'rad/s or rad','height':'m','torque':'Nm','power':'W','energy':'J','force':'N'},
        tolerance=args.tolerance,limitations=limitations))
    from liquid_collection.rss_joint_severity import analyze as analyze_joint_severity
    analyze_joint_severity(out)
    from liquid_collection.rss_analysis_tables import export_tables
    export_tables(out)
    print(f'Wrote {len(df)} episodes to {out}',flush=True)


if __name__=='__main__':main()
