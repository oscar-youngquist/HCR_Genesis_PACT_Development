"""Short oracle-load diagnostic, never called by production training."""
import torch
from legged_gym.dynamics.b1z1_joint_mechanics import correct,stiction_uncertain


@torch.no_grad()
def compare(env,backend,steps=24):
    """Compare old/corrected M,h on identical observed transitions and loads.

    This intentionally changes joint properties in an isolated oracle process.
    Foot resultants use existing foot-frame Jacobians (not contact-point moments).
    Both predictions use the same interval-averaged executed torque and GRFs.
    """
    if backend is None:raise ValueError('Oracle requires a physics-enabled method')
    sim=env.simulator;rows=[]
    ids=torch.arange(env.num_envs,device=env.device)
    groups={'base_linear':slice(0,3),'base_angular':slice(3,6),'legs':slice(6,18),
            'controlled_arm':slice(18,23),'held_wrist_gripper':slice(23,25)}
    for name,armature,damping,friction in (('low',0.,0.,0.),('mid',.015,.4,.1),('high',.03,.8,.2)):
        env.reset()
        values=torch.full((env.num_envs,19),armature,device=env.device)
        sim._robot.write_joint_armature_to_sim(values,joint_ids=sim._dof_indices)
        sim._robot.write_joint_damping_to_sim(torch.full_like(values,damping),joint_ids=sim._dof_indices)
        sim._robot.write_joint_friction_coefficient_to_sim(torch.full_like(values,friction),joint_ids=sim._dof_indices)
        sim._kp_scale.fill_(1);sim._kd_scale.fill_(1);sim._motor_strength.fill_(1)
        sim._joint_armature.fill_(armature);sim._joint_damping.fill_(damping);sim._joint_friction.fill_(friction)
        view=sim._robot.root_physx_view
        readback=dict(armature=view.get_dof_armatures()[:,sim._dof_indices].cpu().tolist(),
            damping=view.get_dof_dampings()[:,sim._dof_indices].cpu().tolist(),
            friction=view.get_dof_friction_properties()[:,sim._dof_indices].cpu().tolist())
        errors=[[],[]];uncertain=[];done_count=0
        for step in range(steps):
            initial=env.get_pact_rollout_initial_state().clone()
            packet=env.get_pact_dynamics_state().clone()
            action=torch.zeros(env.num_envs,env.cfg.env.num_policy_actions,device=env.device)
            action[:,12:17]=.03*torch.sin(torch.arange(5,device=env.device)+step*.2)
            result=env.step(action)
            done=result[5].bool().flatten();done_count+=int(done.sum())
            end=env.get_pact_dynamics_state()
            force=env.ee_force_ext_world
            bf,bt,point=sim.applied_torso_wrench_source()
            moment=bt+torch.cross(point-initial[:,:3],bf,dim=-1)
            terms=backend.evaluate(initial[:,:3],initial[:,3:7],initial[:,7:26],
                initial[:,26:29],initial[:,29:32],initial[:,32:51],
                sim.bard_interval_grf.reshape(-1,4,3),force,torch.cat((bf,moment),-1),
                packet[:,175:176],packet[:,176:179],packet[:,179:180])
            m,h=correct(terms.mass_matrix,terms.bias,initial[:,7:26],initial[:,26:51],packet[:,180:])
            applied=terms.generalized_contacts.clone()
            applied[:,6:]+=sim.interval_executed_torque
            valid=~done & torch.isfinite(end).all(-1)
            for dest,mass,bias in zip(errors,(terms.mass_matrix,m),(terms.bias,h)):
                prediction=initial[:,26:51]+env.dt*torch.linalg.solve(mass,(applied-bias)[...,None]).squeeze(-1)
                dest.append((prediction-end[:,26:51])[valid])
            uncertain.append(stiction_uncertain(packet[:,180:],initial[:,26:51])[valid])
            # Reset rows would acquire new random mechanics. Exclude all their
            # subsequent transitions rather than treating them as endpoint cases.
            if done.any():break
        old,new=map(torch.cat,errors)
        rows.append(dict(level=name,armature_kgm2=armature,passive_damping_Nms=damping,
            static_friction_Nm=friction,valid_transitions=len(old),terminated_rows=done_count,
            readback=readback,
            near_rest_static_fraction=float(torch.cat(uncertain).float().mean()) if len(old) else None,
            metrics={key:dict(old_rmse=float(old[:,sl].square().mean().sqrt()),
                             corrected_rmse=float(new[:,sl].square().mean().sqrt())) for key,sl in groups.items()}))
    return dict(rows=rows,dt=env.dt,steps_per_level_max=steps,
        note='Oracle loads, identical transitions; not learned prediction accuracy. First reset stops each level. '
             'Implicit stiction/drive/contact impulses and foot-center moment approximation remain. '
             'Base-linear units m/s; all remaining blocks rad/s.')
