"""Evaluation-only mechanics and scenario helpers; no simulator imports at module load."""
import copy
import hashlib
import json
import zipfile
import numpy as np


def continuation_settings(state, method=None):
    """Validate the saved migration/counters, without constructing an optimizer."""
    if 'pilot_profile_finetune' not in state:return None
    from rsl_rl.utils.pilot_profile_finetune import validate_resume
    saved,schedule=validate_resume(state)
    identity=saved.get('method',{})
    expected=(11,'b1z1_pact',34) if method is None else (method['variant'],method['task'],method['action_dim'])
    if (identity.get('variant'),identity.get('task'),identity.get('action_dim'))!=expected:
        raise ValueError('These frozen diagnostics require full coupled PILOT')
    cfg=state['training_state']['contract']['environment'].get('profile_finetune',{})
    if cfg.get('version')!=1 or cfg.get('schedule')!=saved['schedule']:
        raise ValueError('Missing/inconsistent saved targeted sampler configuration')
    return dict(completed_updates=saved['completed_updates'],origin_iteration=saved['origin_iteration'],
        next_global_iteration=state['iteration'],source_sha256=identity['source_sha256'],
        schedule=schedule.at(saved['completed_updates']),film_input_features=52,
        targeted_sampler=copy.deepcopy(cfg))


def verify_bundle(checkpoint, bundle, continuation=None):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with zipfile.ZipFile(bundle) as archive:
        names = [n for n in archive.namelist() if n.endswith('results/metadata.json')]
        if len(names) != 1:
            raise ValueError('Expected exactly one prior evaluation metadata record')
        previous = json.loads(archive.read(names[0]))
    descendant=(continuation is not None and continuation['source_sha256']==previous['checkpoint_sha256'])
    if digest != previous['checkpoint_sha256'] and not descendant:
        raise ValueError('Checkpoint differs from prior evaluation bundle')
    return dict(checkpoint_sha256=digest, prior_bundle=str(bundle),
                prior_checkpoint=previous['checkpoint'], matched=digest==previous['checkpoint_sha256'],
                verified_continuation=descendant,prior_checkpoint_sha256=previous['checkpoint_sha256'],
                prior_nominal_sphere=previous['pose_witnesses']['nominal_sphere'])


def configure_joint_midpoints(cfg, saved):
    """Freeze ONLY joint properties. Lab selects final ranges when curriculum is off.

    The installed sampler has scalar ranges shared by joints; reject unsupported
    structured ranges rather than silently applying a global midpoint to them.
    """
    dr = cfg.domain_rand
    result = {}
    specifications = (
        ('armature', 'joint_armature_range', 'randomize_joint_armature'),
        ('friction', 'joint_friction_range_end', 'randomize_joint_friction'),
        ('damping', 'joint_damping_range_end', 'randomize_joint_damping'),
        ('stiffness', 'joint_stiffness_range_end', 'randomize_joint_stiffness'),
        ('kp_multiplier', 'kp_range', 'randomize_pd_gain'),
        ('kd_multiplier', 'kd_range', 'randomize_pd_gain'),
        ('motor_multiplier', 'motor_strength_range', 'randomize_motor_strength'))
    for name, key, flag in specifications:
        bounds = np.asarray(saved[key], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError(f'Unsupported joint range/mapping: {key}={saved[key]}')
        value = float(bounds.mean())
        if name == 'stiffness' and not saved[flag]:
            if value != 0:
                raise ValueError('Disabled nonzero passive stiffness requires explicit asset audit')
            setattr(dr, flag, False)
        else:
            setattr(dr, flag, True)
        setattr(dr, key, [value, value])
        if key.endswith('_end'):
            setattr(dr, key.replace('_end', '_start'), [value, value])
        result[name] = dict(value=value, saved_range=bounds.tolist(), source=key)
    return result


def read_joint_properties(sim, expected, label):
    """Read PhysX articulation order, then map explicitly to configured joint order."""
    import torch
    view = sim._robot.root_physx_view
    indices = list(sim._dof_indices)
    report = dict(label=label, joint_names=list(sim._cfg.asset.dof_names), values={}, unavailable={})
    getters = dict(armature='get_dof_armatures', friction='get_dof_friction_coefficients',
                   damping='get_dof_dampings', stiffness='get_dof_stiffnesses')
    for name, method in getters.items():
        if name == 'friction' and hasattr(view, 'get_dof_friction_properties'):
            # Isaac Sim 5 writes the new friction-property array. Its legacy
            # coefficient getter can still expose the imported USD coefficients.
            value = view.get_dof_friction_properties()[..., 0]
            report['friction_source'] = 'PhysX friction_properties static component'
            report['friction_dynamic_viscous'] = view.get_dof_friction_properties()[...,1:].cpu().tolist()
        else:
            if not hasattr(view, method):
                report['unavailable'][name] = f'Missing PhysX {method}'; continue
            value = getattr(view, method)()
        value = torch.as_tensor(value)[:, indices].cpu()
        target = expected[name]['value']
        if not torch.allclose(value, torch.full_like(value, target), atol=2e-6, rtol=1e-6):
            raise AssertionError(f'{label}: effective {name} differs from {target}: {value}')
        report['values'][name] = value.tolist()
    for name, field in [('kp_multiplier', '_kp_scale'), ('kd_multiplier', '_kd_scale'),
                        ('motor_multiplier', '_motor_strength')]:
        value = getattr(sim, field).detach().cpu()
        if not torch.allclose(value, torch.full_like(value, expected[name]['value']), atol=1e-6, rtol=0):
            raise AssertionError(f'{label}: {field} not fixed')
        report['values'][name] = value.tolist()
    for name, field, scale in [('effective_pd_kp','_p_gains','_kp_scale'),
                               ('effective_pd_kd','_d_gains','_kd_scale')]:
        if hasattr(sim,field):
            report['values'][name]=(getattr(sim,field)*getattr(sim,scale)).detach().cpu().tolist()
    report['verified'] = not report['unavailable']
    return report


def inference_parity(actor, inference, obs, history):
    """Independent copies advance once each, including a partial reset boundary."""
    import torch
    a, b = copy.deepcopy(actor), copy.deepcopy(actor)
    errors = {}
    with torch.inference_mode():
        for step in range(7):
            if step == 3:
                done = torch.arange(len(obs), device=obs.device) % 2 == 0
                a.reset(done); b.reset(done)
            x, y = a.act_inference(obs, history), inference(b, obs, history)
            values = {'actions': (x, y), 'position_mean': (a.last_position_mean, b.last_position_mean),
                      'torque_mean': (a.last_torque_mean, b.last_torque_mean),
                      'film_history': (a._film_history, b._film_history)}
            values.update({k: (v, b.last_context[k]) for k, v in a.last_context.items() if torch.is_tensor(v)})
            for key, (v, w) in values.items():
                if v is None: continue
                error = float((v-w).abs().max())
                errors[key] = max(errors.get(key, 0.), error)
                torch.testing.assert_close(v, w, atol=1e-7, rtol=1e-6)
    return dict(passed=True, steps=7, partial_reset_step=3, maximum_errors=errors)


def matrix_scenarios(targeted, config):
    rows = []
    for pose_id, pose in enumerate(([.55, 0., 0.], [.6553704, .7300515, 0.])):
        for base_on in (False, True):
            for profile_id, ee in [('X', [0,1,0,0,0,0]), ('Z', [0,0,0,0,0,1]), ('S', [0]*6)]:
                axes = ['px'] if profile_id == 'X' else ['pz'] if profile_id == 'Z' else ['px','pz']
                for axis in [*axes, 'unloaded']:
                    direction = [1,0,0] if axis == 'px' else [0,0,1] if axis == 'pz' else [0,0,0]
                    force = config['force_n'] if axis != 'unloaded' else 0.
                    rows.append(dict(condition=f'pose{pose_id}_base{int(base_on)}_{profile_id}_{axis}',
                        profile_id=profile_id, profile=ee + ([.5]*4+[0.,0.] if base_on else [0.]*6),
                        force_heading_direction=direction, force_amplitude_n=force,
                        force_vector_task_n=(np.array(direction)*force).tolist(), nominal_sphere=pose,
                        pose_id=pose_id, base_enabled=base_on))
    return rows


def policy_step(actor, obs, history, latent_sample, action_sample, generator):
    """Isolated policy RNG; native estimated inputs and history semantics retained.

    Do not call update_distribution: it clamps std parameters in-place. Apply the
    same clamp to a detached value instead, keeping checkpoint weights immutable.
    """
    import torch
    context = actor.context_encoder(history, sample=False)
    if latent_sample:
        noise = torch.randn(context['mean'].shape, device=obs.device, generator=generator)
        context['z'] = context['mean'] + noise * torch.exp(.5*context['logvar'])
        context['latent_noise'] = noise
    context = actor.decode_context(context)
    actor._condition_history(obs, context, None, True)
    pos, torque = actor.actor_forward(obs, context, context)
    actor.last_context = context; actor.last_position_mean = pos; actor.last_torque_mean = torque
    mean = torch.cat((pos, torque), -1)
    if action_sample:
        std = torch.maximum(torch.minimum(actor.std.detach(), actor._std_clip_upr), actor._std_clip_lwr)
        return mean + std*torch.randn(mean.shape, device=obs.device, generator=generator)
    return mean


def actor_record(actor):
    result = {'position_mean': actor.last_position_mean, 'feedforward_mean': actor.last_torque_mean}
    result.update({'prediction_'+k: v for k,v in actor.last_context.items()
                   if k in ('z','mean','logvar','base_velocity','ee_position','base_wrench','ee_force','film_tracking_history')})
    return {k:v.detach().clone() for k,v in result.items()}


def link_velocity_world(data):
    """Invert the recorded mixed-coordinate derivative; no differentiation/model.

    Heading-frame base xy velocity and Euler yaw rate are already measured in
    base_measured. World z is retained directly by task_velocity().
    """
    p=data['ee_task'];v=data['ee_velocity_task'];base=data['base_measured']
    x,y,z,w=data['base_quat_xyzw'].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    vx=v[:,0]+base[:,0]-base[:,2]*p[:,1]
    vy=v[:,1]+base[:,1]+base[:,2]*p[:,0]
    return np.stack((np.cos(yaw)*vx-np.sin(yaw)*vy,
                     np.sin(yaw)*vx+np.cos(yaw)*vy,v[:,2]),-1)


def restore_playback_progress(env, state):
    """Restore scalar schedules, not training storage, old physics or optimizer state."""
    import torch
    from legged_gym.envs.b1z1.force_task_utils import load_staged_force_curriculum_state_dict
    from rsl_rl.utils.simulator_diagnostics import load_domain_rand_state
    progress = state['training_state']['progress']
    for name, value in progress['environment'].items():
        current = getattr(env, name)
        if torch.is_tensor(current):
            # Per-robot schedule counters: deterministic leading rows, not states.
            current.copy_(value[:len(current)].to(current.device))
        else:
            setattr(env, name, copy.deepcopy(value))
    for name in ('feedforward_tau_weight_clean', 'feedback_tau_weight_clean'):
        if name in progress['simulator']:
            getattr(env.simulator,name).copy_(progress['simulator'][name][:env.num_envs].to(env.device))
    load_domain_rand_state(env.simulator,state.get('domain_rand_curriculum_state'))
    load_staged_force_curriculum_state_dict(env,state.get('force_curriculum_state'))
    env.set_training_iteration(state['training_state']['next_iteration'])


def native_summary(data, dt):
    valid = data['alive_for_metrics'].astype(bool)
    force = np.linalg.norm(data['applied_force_world'],axis=-1)
    error = data['ee_task']-data['reference_task']
    x,y,z,w=data['base_quat_xyzw'].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    world_error=np.stack((np.cos(yaw)*error[:,0]-np.sin(yaw)*error[:,1],
        np.sin(yaw)*error[:,0]+np.cos(yaw)*error[:,1],error[:,2]),-1)
    base = data['base_measured']-data['base_reference']
    result = dict(failed=bool(data['failure_reasons'][:,:7].any()),
        completed_episode=bool(data['failure'].any()),
        episode_reward=float(data['reward'].sum()),
        episode_ee_l1_m=float(np.abs(world_error[valid]).sum(-1).mean()) if valid.any() else None,
        episode_task_ee_l1_m=float(np.abs(error[valid]).sum(-1).mean()) if valid.any() else None,
        episode_base_planar_l1_m_s=float(np.abs(base[valid,:2]).sum(-1).mean()) if valid.any() else None,
        episode_yaw_rate_mae_rad_s=float(np.abs(base[valid,2]).mean()) if valid.any() else None,
        breakdown=[])
    release=np.maximum.accumulate(force>.5)&(force<=.5)
    offset=data['reference_stage_accepted_position']-data['reference_stage_nominal_position']
    for family in np.unique(data['interaction_family']):
        for phase, mask in [('all',valid),('loaded',valid&(force>.5)),('recovery',valid&release)]:
            m=mask&(data['interaction_family']==family)
            result['breakdown'].append(dict(family=int(family),phase=phase,samples=int(m.sum()),
                duration_s=float(m.sum()*dt),ee_l1_m=float(np.abs(error[m]).sum(-1).mean()) if m.any() else None,
                accepted_ge15_fraction=float((np.linalg.norm(offset[m],axis=-1)>=.15).mean()) if m.any() else None))
    return result


def native_axis_rows(data, trial, dt):
    valid=data['alive_for_metrics'].astype(bool)
    active=(np.linalg.norm(data['applied_force_world'],axis=-1)>.5)|(
        np.linalg.norm(data['base_force_world'],axis=-1)>.5)|(
        np.linalg.norm(data['base_moment_world'],axis=-1)>.1)
    recovery=np.maximum.accumulate(active)&~active
    rows=[]
    for family in np.unique(data['interaction_family']):
        for phase,selector in [('all',valid),('loaded',valid&active),('recovery',valid&recovery),('unloaded',valid&~active)]:
            mask=selector&(data['interaction_family']==family)
            for axis,label in enumerate('xyz'):
                error=(data['ee_task']-data['reference_task'])[mask,axis]
                rows.append(dict(condition='native',profile_id=f'family_{family}',trial_id=trial['trial_id'],
                    seed=trial['seed'],pair_id=trial['pair_id'],axis=label,window=phase,axis_role='native',
                    failed=bool(data['failure_reasons'][:,:7].any()),samples=int(mask.sum()),duration_s=float(mask.sum()*dt),
                    reference_mae_m=float(np.abs(error).mean()) if len(error) else None,
                    reference_rmse_m=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                    signed_error_m=float(error.mean()) if len(error) else None))
    return rows
