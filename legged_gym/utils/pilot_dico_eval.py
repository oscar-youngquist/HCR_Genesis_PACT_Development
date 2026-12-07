"""Frozen multi-checkpoint compliance protocols; no training/controller changes."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

_spec=importlib.util.spec_from_file_location('dico_targeted',Path(__file__).with_name('pilot_targeted_eval.py'))
targeted=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(targeted)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def method_contract(state, task):
    """Registered PACT architectures only. The saved contract remains authoritative."""
    from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
    choices={v.task_name:(k,v) for k,v in B1Z1_PACT_ABLATIONS.items()}
    if task not in choices:raise ValueError('Unsupported registered DiCo method: '+task)
    variant,feature=choices[task]
    contract=state.get('training_state',{}).get('contract')
    if not contract:raise ValueError('A full saved observation/action contract is required')
    env,train=contract['environment'],contract['training'];policy=train['policy']
    if any(c.get('ablation_variant',11)!=variant for c in (env,train)):
        raise ValueError('Requested method differs from saved variant')
    mode=policy.get('action_mode','coupled');dim=17 if mode=='position' else 34
    if mode!=feature.action_mode or env.get('action_mode','coupled')!=mode:
        raise ValueError('Saved action interface differs from registered method')
    if policy.get('conditioning_mode','film')!=feature.conditioning_mode:
        raise ValueError('Saved conditioning differs from registered method')
    if (env['env']['num_policy_actions']!=dim or env['env']['num_actions']!=17 or
            env['env']['num_observations']!=93 or not env['compliance']['enabled'] or
            train['runner_class_name']!='B1Z1PACTRunner'):
        raise ValueError('Unsupported observation/controller/runner contract')
    weights=state['model_state_dict']
    if weights['std'].numel()!=dim or ('torque_head.weight' in weights)!=(dim==34):
        raise ValueError('Weights disagree with saved action interface')
    algorithm=train['algorithm']
    if (algorithm.get('representation_pinn_enabled',True)!=feature.representation_pinn_enabled or
            algorithm.get('actor_phys_enabled',False)!=feature.actor_phys_enabled):
        raise ValueError('Saved physics flags differ from registered variant')
    if variant==15 and (algorithm.get('actor_phys_pos_fk_enabled',True) or
                       algorithm.get('actor_phys_arm_feedforward_enabled',False)):
        raise ValueError('ID15 role-loss contract mismatch')
    return dict(task=task,variant=variant,action_mode=mode,action_dim=dim,
        conditioning=feature.conditioning_mode,physics={k:v for k,v in algorithm.items()
            if k in ('representation_pinn_enabled','actor_phys_enabled','actor_phys_pos_fk_enabled','actor_phys_arm_feedforward_enabled')})


def protocol(force=40.):
    c=targeted.config(force,1.)
    c.update(force_on_s=8.,ramp_up_s=.5,force_off_s=10.5,ramp_down_s=.5,horizon_s=16.)
    c['windows']=dict(baseline=[7.,8.],ramp_up=[8.,8.5],loading=[8.,11.],
        plateau=[8.5,10.5],settled_plateau=[9.,10.5],ramp_down=[10.5,11.],
        recovery=[11.,16.],late_recovery=[14.,16.])
    c.update(diagnostic_mode='dico',native_playback=False)
    return c


def physics_contract(cfg, root, midpoints):
    """Reject cross-method mechanics differences, rather than quietly changing them."""
    asset=Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(root)))
    return dict(urdf_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        joint_names=list(cfg.asset.dof_names),initial_position=list(cfg.init_state.pos),
        initial_joint_angles=dict(cfg.init_state.default_joint_angles),
        joint_midpoints={k:v['value'] for k,v in midpoints.items()},
        sim_dt=cfg.sim.dt,decimation=cfg.control.decimation,
        workspace=[cfg.goal_ee.ranges.pos_l,cfg.goal_ee.ranges.pos_p,cfg.goal_ee.ranges.pos_y],
        sphere_center=vars(cfg.goal_ee.sphere_center),terrain='plane',
        observation_noise=False,randomized_mechanics=False,delay_steps=0)


def pose_selector(cfg,c,root):
    """Finite geometry search, never a policy rollout or IK reset. Reused per direction."""
    import torch
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from legged_gym.envs.b1z1.compliance_geometry import RobotGeometry
    from legged_gym.envs.b1z1.directional_compliance import spherical,directional_probe,workspace_gate,collision_approach
    from legged_gym.envs.b1z1.compliance_bounds import feasible
    names=cfg.asset.dof_names;ids=list(range(12,18));cc=SimpleNamespace(**vars(cfg.compliance));cc.compile_geometry=False
    path=cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(root));xml=ET.parse(path).getroot()
    limits=torch.tensor([[float(xml.find(f"joint[@name='{n}']/limit").get(k)) for k in ('lower','upper')] for n in names])
    geom=RobotGeometry(path,names,ids,cfg.asset.base_name,cfg.asset.gripper_name,cfg.asset.foot_name,cc,'cpu')
    grid=torch.cartesian_prod(torch.tensor([-.5,0.,.5]),*[torch.linspace(float(limits[i,0])+.06,float(limits[i,1])-.06,c['witness_grid']) for i in (13,14,15)])
    q=torch.tensor([[cfg.init_state.default_joint_angles[n] for n in names]]).repeat(len(grid),1);q[:,12:16]=grid
    pos,jac,arm,legs=geom.forward(q)
    center=pos.new_tensor([cfg.goal_ee.sphere_center.x_offset,cfg.goal_ee.sphere_center.y_offset,
        cfg.goal_ee.sphere_center.z_invariant_offset-cfg.init_state.pos[2]])
    bounds=pos.new_tensor([cfg.goal_ee.ranges.pos_l,cfg.goal_ee.ranges.pos_p,cfg.goal_ee.ranges.pos_y]);sphere=spherical(pos-center)
    low=pos.new_tensor(cfg.goal_ee.collision_lower_limits);high=pos.new_tensor(cfg.goal_ee.collision_upper_limits)
    def spatial(p):
        local=p-center
        return feasible(p,center,bounds)&~((local>low)&(local<high)).all(-1)&(local[:,2]>=cfg.goal_ee.underground_limit)
    clearance=geom.point_clearance(pos,arm,legs).amin(-1)
    valid=spatial(pos)&(clearance>cc.collision_margin)
    if not valid.any():raise ValueError('No admissible nominal FK witnesses')
    def choose(family,direction,coefficient,restricted=False):
        direction=pos.new_tensor(direction);offset=direction*c['force_n']*pos.new_tensor(cc.ee_gain)*pos.new_tensor(coefficient)
        path_ok=valid.clone()
        for t in torch.linspace(0,1,17):path_ok &= spatial(pos+t*offset)
        swept=geom.path_clearance(pos,pos+offset,arm,legs).amin(-1);path_ok &= swept>0
        probe=direction*cc.probe_distance
        dq,joint,progress=directional_probe(jac,q[:,ids],limits[ids][None],probe.expand_as(pos),cc)
        ws=workspace_gate(pos,probe.expand_as(pos),center,bounds,cc.workspace_margin)
        probe_q=q.clone();probe_q[:,ids]+=dq
        ppos,_,pa,pl=geom.forward(probe_q)
        collision=collision_approach(geom.point_clearance(pos,arm,legs)[:,None],geom.point_clearance(ppos,pa,pl)[:,None],cc.collision_margin).amax(-1)
        # Include Cartesian probe path, independently of the joint-space probe.
        collision=torch.maximum(collision,(geom.path_clearance(pos,pos+probe,arm,legs).amin(-1)<cc.collision_margin).float())
        target=pos.new_tensor({'lower':[.55,.1,0.],'elevated':[.65,.65,0.],'lateral':[.6,.25,.55],
            'ample':[.6,.3,0.],'restricted':[.65,.3,0.]}[family])
        band=(sphere[:,1]<.35) if family=='lower' else (sphere[:,1]>.5) if family=='elevated' else (sphere[:,2]>.3) if family=='lateral' else torch.ones_like(valid)
        clean=(ws<.15)&(collision<.15)
        eligible=valid&band&clean&(joint>.6) if restricted else path_ok&band&clean&(joint<.15)
        adequate=bool(eligible.any())
        if not adequate:eligible=valid&band
        if not eligible.any():eligible=valid
        score=-(sphere-target).square().sum(-1)+(.8*joint if restricted else -.5*joint)+.1*clearance.clamp(max=.1)
        score[~eligible]=-float('inf');i=int(score.argmax())
        return dict(nominal_sphere=sphere[i].tolist(),joint_witness=q[i,ids].tolist(),
            geometry_adequate=adequate,requested_family=family,full_offset_path_feasible=bool(path_ok[i]),
            restriction_label=('isolated_joint_probe' if adequate else 'combined_or_unisolated_capability') if restricted else ('ample' if adequate else 'insufficient_headroom'),
            joint_gate=float(joint[i]),workspace_gate=float(ws[i]),collision_gate=float(collision[i]),
            directional_progress=float(progress[i]),swept_clearance_m=float(swept[i]),
            candidates=int(len(q)),eligible_candidates=int(eligible.sum()),
            limitation='EE swept geometry with frozen obstacles and local DLS probes; not articulated IK/collision certification. Witness joints are NOT used as reset states.')
    return choose


def scenarios(c,choose):
    rows=[];poses={}
    directions=[(sign+axis,np.eye(3)[i]*s) for i,axis in enumerate('xyz') for sign,s in [('p',1),('n',-1)]]
    def add(group,pose_id,direction_name,direction,profile,base_on,role,witness):
        name=f'{group}_{pose_id}_{direction_name}_{role}_base{int(base_on)}'
        p=list(profile)+([.5]*4+[0.,0.] if base_on else [0.]*6)
        common=dict(group=group,pose_id=pose_id,direction_id=direction_name,profile_id=name,profile=p,
            nominal_sphere=witness['nominal_sphere'],pose_geometry_adequate=witness['geometry_adequate'],
            capability_label=witness['restriction_label'],base_enabled=bool(base_on),role=role,
            contrast_id=f'{group}_{pose_id}_{direction_name}_base{int(base_on)}',
            loaded_direction=np.asarray(direction).tolist())
        for loaded in (True,False):
            f=np.asarray(direction)*c['force_n'] if loaded else np.zeros(3)
            rows.append(dict(common,condition=name+('' if loaded else '_unloaded'),
                control_condition=name+'_unloaded',loaded=loaded,force_vector_task_n=f.tolist(),
                force_heading_direction=(np.asarray(direction) if loaded else np.zeros(3)).tolist(),
                force_amplitude_n=c['force_n'] if loaded else 0.))
    for family in ('lower','elevated','lateral'):
        for label,d in directions:
            profile=np.zeros(6);i=int(np.argmax(np.abs(d)));profile[2*i+int(d[i]>0)]=1
            witness=choose(family,d,targeted.selected_coefficients(profile,d));pid=family+'_'+label;poses[pid]=witness
            for role,p in [('yielding',profile),('protected',np.zeros(6))]:add('response',pid,label,d,p,False,role,witness)
        profile=[0,1,1,0,0,0]
        for sx,sy in ((1,-1),(-1,1),(1,1),(-1,-1)):
            d=np.array([sx,sy,0])/np.sqrt(2);label=('p' if sx>0 else 'n')+'x_'+('p' if sy>0 else 'n')+'y'
            witness=choose(family,d,targeted.selected_coefficients(profile,d));pid=family+'_diag_'+label;poses[pid]=witness
            add('diagonal',pid,label,d,profile,False,'asymmetric',witness)
    for label,d in directions[:4]:
        p=np.zeros(6);i=int(np.argmax(np.abs(d)));p[2*i+int(d[i]>0)]=1
        for family in ('ample','restricted'):
            witness=choose(family,d,targeted.selected_coefficients(p,d),family=='restricted');pid=family+'_'+label;poses[pid]=witness
            for role,profile in [('yielding',p),('protected',np.zeros(6))]:
                for base_on in (False,True):add('recruitment',pid,label,d,profile,base_on,role,witness)
    return rows,poses


def create_manifest(cfg,c,root,midpoints,seeds,repetitions,choose=None):
    rows,poses=scenarios(c,choose or pose_selector(cfg,c,root))
    trials={}
    for seed in seeds:
        rng=np.random.default_rng(seed);trials[str(seed)]=[]
        for index in range(repetitions):
            init=targeted.initialization(index)
            # Recorded seed-specific small perturbation, shared by every condition.
            init['initial_xy_m']=(np.asarray(init['initial_xy_m'])+rng.uniform(-.002,.002,2)).tolist()
            for row in rows:
                trials[str(seed)].append(dict(row,**init,seed=seed,trial_id=index,
                    pair_id=f'seed:{seed}:trial:{index}',pair_hash=digest(init)))
    document=dict(version=1,protocol=c,physics=physics_contract(cfg,root,midpoints),
        scenarios=rows,poses=poses,seeds=seeds,repetitions=repetitions,trials=trials,
        selection='Fixed geometry grid and predefined pose bands; no policy results used',
        setup_thresholds=dict(low_gate=.15,high_joint_gate=.6,tracking_error_m=c['settle_tracking_tolerance_m']))
    document['sha256']=digest(document)
    return document


def validate_manifest(m,physics,seeds,repetitions,force):
    payload={k:v for k,v in m.items() if k!='sha256'}
    if m.get('version')!=1 or digest(payload)!=m.get('sha256'):raise ValueError('Manifest integrity/version mismatch')
    if m['physics']!=physics:raise ValueError('Evaluation physics differs from frozen manifest; inspect checkpoint configuration')
    if m['seeds']!=seeds or m['repetitions']!=repetitions or m['protocol']['force_n']!=force:
        raise ValueError('Seeds/trials/force must match the frozen manifest')
    names=[r['condition'] for r in m['scenarios']]
    if len(set(names))!=len(names):raise ValueError('Duplicate scenario names')
    for r in m['scenarios']:
        f=np.asarray(r['force_vector_task_n'])
        if not np.isclose(np.linalg.norm(f),force if r['loaded'] else 0.):raise ValueError('Incorrect resultant force')
    return m


def extra_rows(data,trial,c,dt,summary,rows):
    """Add physical-frame and recruitment diagnostics to existing signed XYZ rows."""
    valid=data['alive_for_metrics'].astype(bool);pre=valid&targeted.window_mask(data['time'],c['windows']['baseline'])
    baseline=lambda key:data[key][pre].mean(0) if pre.any() else np.full(data[key].shape[1:],np.nan)
    world=data['ee_world']-baseline('ee_world');reference=data['reference_world']-baseline('reference_world')
    p=pre;requested=trial['loaded_direction'];axis=int(np.argmax(np.abs(requested)))
    low=.15;high=.6
    j=targeted.mean(data['preload_joint_probe'][p,axis]);w=targeted.mean(data['preload_workspace_probe'][p,axis]);cl=targeted.mean(data['preload_collision_probe'][p,axis])
    ample=j is not None and max(j,w,cl)<low
    restricted=j is not None and max(j,w,cl)>.6
    adequate=trial['pose_geometry_adequate'] and not summary['setup_tracking_failed']
    if trial['group']=='recruitment':adequate &= restricted if trial['pose_id'].startswith('restricted') else ample
    summary.update(setup_adequate=bool(adequate),preload_joint_gate=j,preload_workspace_gate=w,preload_collision_gate=cl,
        actual_restriction='joint_dominant' if j is not None and j>high and max(w,cl)<low else 'combined_or_other' if restricted else 'ample' if ample else 'intermediate')
    for row in rows:
        i='xyz'.index(row['axis']);mask=valid&targeted.window_mask(data['time'],c['windows'][row['window']])
        avg=lambda a:targeted.mean(a[mask])
        row.update(group=trial['group'],pose_id=trial['pose_id'],direction_id=trial['direction_id'],role=trial['role'],
            base_enabled=trial['base_enabled'],loaded=trial['loaded'],control_condition=trial['control_condition'],
            contrast_id=trial['contrast_id'],setup_adequate=bool(adequate),actual_restriction=summary['actual_restriction'],
            world_displacement_m=avg(world[:,i]) if pre.any() else None,
            world_reference_displacement_m=avg(reference[:,i]) if pre.any() else None,
            world_reference_rmse_m=float(np.sqrt(avg((data['ee_world'][:,i]-data['reference_world'][:,i])**2))) if mask.any() else None,
            recruited_force_n=avg(data['recruited_force_task'][:,i]),
            stiffness_gate=avg(data['stiffness_gate'][:,i]),base_requested_velocity=avg(data['base_requested'][:,i]),
            base_accepted_velocity=avg(data['base_reference'][:,i]),base_achieved_velocity=avg(data['base_measured'][:,i]),
            base_saturation_fraction=avg(data['base_saturated'][:,i]),
            base_abs_speed=avg(np.abs(data['base_measured'][:,i])),
            direct_reference_wrench=avg(data['direct_reference_wrench'][:,i]),
            recruited_reference_wrench=avg(data['recruited_reference_wrench'][:,i]),
            preload_joint_gate=targeted.mean(data['preload_joint_probe'][pre,i]),
            preload_workspace_gate=targeted.mean(data['preload_workspace_probe'][pre,i]),
            preload_collision_gate=targeted.mean(data['preload_collision_probe'][pre,i]))
        raw=row['raw_offset_m'];accepted=row['accepted_offset_m']
        row['accepted_raw_fraction']=accepted/raw if raw is not None and abs(raw)>1e-4 else None
        row['accepted_raw_denominator_valid']=raw is not None and abs(raw)>1e-4
    return summary,rows


def preload_probes(env):
    """Read-only local capability probes at the actual preload state, not nominal FK."""
    import torch
    from legged_gym.envs.b1z1.directional_compliance import heading,rotate_yaw,task_position,directional_probe,workspace_gate,collision_approach
    from legged_gym.utils.math_utils import quat_apply
    task=env.compliance;s=env.simulator;c=env.cfg.compliance;g=task.geometry
    full=s.dof_pos;yaw=heading(s.base_quat);q=full.index_select(1,task.arm_ids)
    limits=getattr(s,'dof_pos_limits_hard',s.dof_pos_limits)
    if limits.ndim==2:limits=limits[None].expand(env.num_envs,-1,-1)
    limits=limits.index_select(1,task.arm_ids)
    _,jac,arm,legs=g.forward(full)
    quat=s.base_quat[:,None].expand(-1,jac.shape[-1],-1).reshape(-1,4)
    jac=rotate_yaw(quat_apply(quat,jac.transpose(1,2).reshape(-1,3)).reshape(env.num_envs,-1,3),yaw,True).transpose(1,2)
    d=env.eval_probe_direction
    probes=torch.cat((torch.diag_embed(d.sign())*c.probe_distance,d[:,None]*c.probe_distance),1)
    dq,joint,_=directional_probe(jac[:,None],q[:,None],limits[:,None],probes,c)
    measured=task_position(s.ee_pos,s.base_pos,yaw)
    workspace=workspace_gate(measured[:,None],probes,task.center()[:,None],task.bounds,c.workspace_margin)
    start=g.clearance_pairs(q,full,legs)
    fractions=torch.linspace(1/c.collision_probe_steps,1,c.collision_probe_steps,device=q.device)
    probeq=(q[:,None,None]+dq[:,:,None]*fractions[None,None,:,None]).flatten(1,2)
    clear=g.clearance_pairs(probeq,full,legs).reshape(env.num_envs,4,c.collision_probe_steps,-1)
    collision=collision_approach(start[:,None,None],clear,c.collision_margin).amax(-1)
    collision=torch.maximum(collision,g.handoff_paths(probes,measured,measured,arm,legs,s.base_pos,s.base_quat,yaw,c.collision_margin))
    return {name:torch.maximum(value[:,:3],value[:,3:]).detach() for name,value in
        [('preload_joint_probe',joint),('preload_workspace_probe',workspace),('preload_collision_probe',collision)]}
