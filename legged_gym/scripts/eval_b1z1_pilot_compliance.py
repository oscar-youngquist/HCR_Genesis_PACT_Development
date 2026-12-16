"""Frozen PILOT-only RSS compliance evaluation; native termination and resets."""
import argparse
import ast
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
# Load numerical utilities without selecting a simulator through utils/__init__.
spec=importlib.util.spec_from_file_location('pilot_compliance_eval',ROOT/'legged_gym/utils/pilot_compliance_eval.py')
util=importlib.util.module_from_spec(spec);spec.loader.exec_module(util)
EVAL_CONFIG=copy.deepcopy(util.EVAL_CONFIG)  # Editable protocol; no training defaults modified.
spec=importlib.util.spec_from_file_location('pilot_targeted_eval',ROOT/'legged_gym/utils/pilot_targeted_eval.py')
targeted=importlib.util.module_from_spec(spec);spec.loader.exec_module(targeted)
spec=importlib.util.spec_from_file_location('pilot_frozen_diagnostics',ROOT/'legged_gym/utils/pilot_frozen_diagnostics.py')
diagnostics=importlib.util.module_from_spec(spec);spec.loader.exec_module(diagnostics)
spec=importlib.util.spec_from_file_location('pilot_dico_eval',ROOT/'legged_gym/utils/pilot_dico_eval.py')
dico=importlib.util.module_from_spec(spec);spec.loader.exec_module(dico)


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run',type=Path)
    p.add_argument('--targeted',action='store_true',help='Explicit 26-condition XYZ study with fixed paired initializations')
    p.add_argument('--diagnostic-mode',choices=['original-controls','matrix','native','dico'])
    p.add_argument('--method',default='b1z1_pact',help='Registered task; multi-method support requires --diagnostic-mode dico')
    p.add_argument('--manifest',type=Path,help='DiCo shared manifest: create once if absent, otherwise validate and replay exactly')
    p.add_argument('--scenario-names',nargs='+',help='Explicit subset of diagnostic scenario records')
    p.add_argument('--scenario-groups',nargs='+',choices=['response','diagonal','recruitment'],
                   help='DiCo groups, including their matched unloaded controls; manifest remains unchanged')
    p.add_argument('--plateau-s',type=float,default=2.)
    p.add_argument('--native-episodes',type=int,default=32)
    p.add_argument('--latent',choices=['mean','sample'],default='mean')
    p.add_argument('--actions',choices=['mean','sample'],default='mean')
    p.add_argument('--native-environment',action='store_true',help='Saved non-joint settings with scripted commands/loads')
    p.add_argument('--prior-bundle',type=Path,default=ROOT/'analysis/pilot_targeted_nov26_results.zip')
    p.add_argument('--repetitions','--trials-per-condition',type=int,default=3)
    p.add_argument('--force-n',type=float,default=40.)
    p.add_argument('--compliant-coefficient',type=float,default=1.)
    p.add_argument('--checkpoint');p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--episodes-per-condition',type=int,default=100)
    p.add_argument('--calibration-episodes',type=int,default=10,help='Per force level per seed; 0 disables the separate calibration')
    p.add_argument('--conditions',nargs='+',choices=['nominal',*util.CONDITIONS,*util.CALIBRATIONS,*util.EXTRA_CALIBRATIONS],default=list(util.CONDITIONS))
    p.add_argument('--config',type=Path);p.add_argument('--gpu',default='cuda:1')
    p.add_argument('--num-envs',type=int,default=64);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--headless',action='store_true');p.add_argument('--validate-only',action='store_true')
    p.add_argument('--candidate',action='store_true',help='Explicit continuation experiment gains/clock and diagnostics')
    return p


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False))


def restore_sections(obj,saved):
    """Restore resolved scalars/sections without converting gain dictionaries to objects."""
    for k,v in saved.items():
        current=getattr(obj,k,None)
        if isinstance(v,dict) and current is not None and not isinstance(current,dict):
            restore_sections(current,v)
        else: setattr(obj,k,copy.deepcopy(v))


def diagnostic_free_ast(source):
    """Audit that saved reference dynamics differ ONLY by opt-in snapshot statements."""
    class Strip(ast.NodeTransformer):
        def visit_If(self,node):
            if isinstance(node.test,ast.Attribute) and ast.unparse(node.test)=='self.collect_diagnostics': return None
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if any(ast.unparse(t) in ('self.collect_diagnostics','self.diagnostics') for t in node.targets): return None
            return self.generic_visit(node)
    return ast.dump(Strip().visit(ast.parse(source)),include_attributes=False)


def witness_poses(cfg,c):
    """Finite FK grid certifies candidate geometry, not policy reachability or full-arm IK."""
    import torch
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from legged_gym.envs.b1z1.compliance_geometry import RobotGeometry
    from legged_gym.envs.b1z1.directional_compliance import spherical,directional_probe
    names=cfg.asset.dof_names;ids=list(range(12,18))
    cc=SimpleNamespace(**vars(cfg.compliance));cc.compile_geometry=False
    path=cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(ROOT))
    root=ET.parse(path).getroot()
    limits=torch.tensor([[float(root.find(f"joint[@name='{n}']/limit").get(k)) for k in ('lower','upper')] for n in names])
    geometry=RobotGeometry(path,names,ids,cfg.asset.base_name,cfg.asset.gripper_name,cfg.asset.foot_name,cc,'cpu')
    q=torch.tensor([[cfg.init_state.default_joint_angles[n] for n in names]])
    grid=torch.cartesian_prod(*[torch.linspace(float(limits[i,0])+.06,float(limits[i,1])-.06,c['witness_grid']) for i in (13,14,15)])
    q=q.repeat(len(grid),1);q[:,13:16]=grid
    pos,j,arm,legs=geometry.forward(q)
    center=torch.tensor([cfg.goal_ee.sphere_center.x_offset,cfg.goal_ee.sphere_center.y_offset,
                        cfg.goal_ee.sphere_center.z_invariant_offset-cfg.init_state.pos[2]])
    sphere=spherical(pos-center)
    bounds=torch.tensor([cfg.goal_ee.ranges.pos_l,cfg.goal_ee.ranges.pos_p,cfg.goal_ee.ranges.pos_y])
    clearance=geometry.point_clearance(pos,arm,legs).amin(-1)
    valid=((sphere>bounds[:,0])&(sphere<bounds[:,1])).all(1)&(clearance>cc.collision_margin)
    local=pos-center
    valid &= ~((local>torch.tensor(cfg.goal_ee.collision_lower_limits))&(local<torch.tensor(cfg.goal_ee.collision_upper_limits))).all(1)
    valid &= local[:,2]>cfg.goal_ee.underground_limit
    if not valid.any(): raise ValueError('No feasible finite-grid pose witnesses')
    report={}
    for key in ('vertical_sphere','ample_sphere','restricted_sphere'):
        distances=(sphere-torch.tensor(c[key])).square().sum(1);distances[~valid]=float('inf')
        i=int(distances.argmin());selected=sphere[i]
        if distances[i]>.08**2: raise ValueError(f'No nearby feasible FK witness for {key}')
        direction=torch.tensor([[cc.probe_distance,0.,0.]])
        _,gate,progress=directional_probe(j[i:i+1],q[i:i+1,ids],limits[ids][None],direction,cc)
        c[key]=selected.tolist()
        report[key]=dict(sphere=c[key],joint_witness=q[i,ids].tolist(),ee_body_m=pos[i].tolist(),
            clearance_m=float(clearance[i]),forward_gate=float(gate[0]),forward_progress=float(progress[0]),
            spherical_margins=torch.minimum(selected-bounds[:,0],bounds[:,1]-selected).tolist())
    # Explicit vertical geometric travel checks for the maximum requested yield.
    r=report['vertical_sphere'];p=torch.tensor(r['ee_body_m'])-center
    extent=c['force_n']*max(c['amplitude_fraction'])*c['yielding_coefficient']*cc.ee_gain[2]
    for sign in (-1,1):
        s=spherical((p+torch.tensor([0,0,sign*extent]))[None])[0]
        if not ((s>bounds[:,0])&(s<bounds[:,1])).all(): raise ValueError('Vertical yielding envelope exceeds spherical bounds')
    report['vertical_requested_equilibrium_extent_m']=extent
    return report


def make_environment_class(base,c):
    import torch
    from legged_gym.envs.b1z1.directional_compliance import heading,rotate_yaw,task_position,spherical
    from legged_gym.utils.math_utils import quat_from_euler_xyz

    class RSSComplianceEnv(base):
        ready=False;capture=False;eval_time=0.

        def _resample_commands(self,ids):
            if c.get('native_playback'): return super()._resample_commands(ids)
            self.commands[ids,:3]=0

        def _resample_ee_goal(self,ids,is_init=False):
            if c.get('native_playback'): return super()._resample_ee_goal(ids,is_init)
            if not self.ready: return super()._resample_ee_goal(ids,is_init)
            if not is_init: return
            self.ee_start_sphere[ids]=self.init_start_ee_sphere
            self.ee_goal_sphere[ids]=self.eval_spheres[ids]
            self.curr_ee_goal_sphere[ids]=self.init_start_ee_sphere
            self.commands[ids,3:6]=self.init_start_ee_sphere
            self.goal_timer[ids]=0;self.traj_timesteps[ids]=c['trajectory_s']/self.dt
            self.traj_total_timesteps[ids]=1e9

        def _reset_dofs(self,ids):
            if c.get('native_playback'): return super()._reset_dofs(ids)
            if not self.ready: return super()._reset_dofs(ids)
            q=self.simulator.default_dof_pos.repeat(len(ids),1)
            q[:,:17]+=self.eval_joint_delta[ids]
            self.simulator.reset_dofs(ids,q,torch.zeros_like(q))

        def _reset_root_states(self,ids):
            if c.get('native_playback'): return super()._reset_root_states(ids)
            if not self.ready: return super()._reset_root_states(ids)
            s=self.simulator;p=s.base_init_pos.reshape(1,3)+s._env_origins[ids]
            p[:,:2]+=self.eval_xy[ids];yaw=self.eval_yaw[ids];zero=torch.zeros_like(yaw)
            quat=quat_from_euler_xyz(zero,zero,yaw)
            s.reset_root_states(ids,p,quat,torch.zeros_like(p),torch.zeros_like(p))

        def reset_idx(self,ids):
            super().reset_idx(ids)
            if self.ready and len(ids) and not c.get('native_playback'):
                # Override only newly sampled coefficients, before first observations.
                # Reference/filter/action/history clearing remains the native reset.
                self.compliance.reference.profile[ids]=self.eval_profiles[ids]
                self.compliance.reference.family_ids[ids]=6

        def _post_physics_step_callback(self):
            if c.get('native_playback'): return super()._post_physics_step_callback()
            self._step_contact_targets();self.update_curr_ee_goal()

        def _push_gripper(self,ids):
            if c.get('native_playback'):
                super()._push_gripper(ids)
            elif not self.ready:
                self.ee_force_ext_world.zero_()
            else:
                yaw=heading(self.simulator.base_quat)
                local=self.eval_force_direction*self.eval_amplitude[:,None]*float(util.force_scale(self.eval_time,c))
                local*=self.eval_active[:,None]
                self.ee_force_ext_world.copy_(rotate_yaw(local,yaw))
            if not c.get('native_playback'): self.simulator.apply_ee_force(self.ee_force_ext_world)
            if self.capture:
                if c.get('diagnostic_mode')=='dico':
                    self.dico_eta_start=self.compliance.reference.eta.clone()
                    if c['windows']['baseline'][0]<=self.eval_time<c['windows']['baseline'][1]:
                        self.dico_probes=dico.preload_probes(self)
                self.before_reference_count=self.compliance.wrench_count.clone()
                self.force_start=self.ee_force_ext_world.clone()
                self.ee_start=self.simulator.ee_pos.clone()
                self.base_start=self.simulator.base_pos.clone()
                self.force_start_yaw=heading(self.simulator.base_quat).clone()
                self.force_task_requested=rotate_yaw(self.ee_force_ext_world,self.force_start_yaw,inverse=True).clone()

        def check_termination(self):
            super().check_termination()
            if not self.capture: return
            s=self.simulator;ref=self.compliance.target;yaw=heading(s.base_quat)
            finite=torch.isfinite(s.dof_pos).all(1)&torch.isfinite(s.dof_vel).all(1)&torch.isfinite(s.ee_pos).all(1)&torch.isfinite(ref.position).all(1)
            # Only nonfinite infrastructure failures add a terminal condition;
            # all native physical and compliance-recovery checks remain intact.
            self.fail_buf |= ~finite;self.reset_buf |= ~finite
            nominal=self.compliance.nominal(0)[0]
            measured=task_position(s.ee_pos,s.base_pos,yaw)
            sphere=spherical(measured-self.compliance.center());bounds=self.compliance.bounds
            margin=torch.minimum(sphere-bounds[:,0],bounds[:,1]-sphere)
            limits=getattr(s,'dof_pos_limits_hard',s.dof_pos_limits)
            if limits.ndim==2: limits=limits[None]
            joint_margin=torch.minimum(s.dof_pos[:,12:18]-limits[:,12:18,0],limits[:,12:18,1]-s.dof_pos[:,12:18]).amin(1)
            reasons=torch.stack((self.contact_fail_buf,self.roll_fail_buf,self.pitch_fail_buf,
                self.height_min_fail_buf,self.height_max_fail_buf,self.compliance.recovery_failed,~finite,self.time_out_buf),-1)
            applied=s._external_force_world[:,s._gripper_index]
            # Capture all rows BEFORE native reset_idx mutates terminal state/targets.
            self.transition={k:v.detach().clone() for k,v in dict(
                valid_transition=self.eval_active,alive_for_metrics=self.eval_active&~self.reset_buf,
                failure=self.reset_buf,failure_reasons=reasons,base_world=s.base_pos,base_quat_xyzw=s.base_quat,
                ee_world=s.ee_pos,ee_world_start=self.ee_start,base_world_start=self.base_start,
                ee_task=measured,ee_velocity_task=self.compliance.measured_velocity(),
                reference_task=ref.position,reference_velocity_task=ref.velocity,nominal_task=nominal,
                base_measured=self.compliance.measured_base(),base_reference=ref.base,
                nominal_commands=self.commands,profile=self.compliance.profile,
                applied_force_world=applied,force_start_world=self.force_start,
                force_start_yaw=self.force_start_yaw,force_task_requested=self.force_task_requested,
                base_force_world=s._external_force_world[:,s._base_link_index],
                base_moment_world=s._external_torque_world[:,s._base_link_index],
                gates=ref.gates,workspace_gate=ref.workspace,joint_gate=ref.joint,collision_gate=ref.collision,
                workspace_margin=margin,joint_margin=joint_margin,q=s.dof_pos,qd=s.dof_vel,
                executed_torque=s.torques,clipped=ref.clipped,recovering=self.compliance.reference.recovering,
                reference_advances=self.compliance.wrench_count-self.before_reference_count).items()}
            if c.get('diagnostic_mode'):
                self.transition['interaction_family']=self.interactions.family.detach().clone()
                if hasattr(self.interactions,'target_family'):
                    family=self.interactions.target_family.detach().clone()
                    self.transition['legacy_interaction_family']=self.transition['interaction_family'].clone()
                    self.transition['profile_finetune_family']=family
                    self.transition['profile_finetune_bin']=self.interactions.bin.detach().clone()
                    self.transition['interaction_family']=torch.where(family>=0,5+family,self.transition['interaction_family'])
                self.transition['gait_phase']=self.gait_indices.detach().clone()
                self.transition['ee_velocity_world']=s._robot.data.body_lin_vel_w[:,s._gripper_index].detach().clone()
                # Lab's legacy body_lin_vel_w alias is CoM velocity. Preserve it
                # as recorded, but expose the link-origin velocity separately.
                self.transition['ee_link_velocity_world']=s.ee_vel.detach().clone()
                self.transition['arm_joint_margins']=torch.minimum(s.dof_pos[:,12:18]-limits[:,12:18,0],limits[:,12:18,1]-s.dof_pos[:,12:18]).detach().clone()
            if c.get('diagnostic_mode')=='dico':
                import math
                from legged_gym.envs.b1z1.directional_compliance import signed_response,smooth,world_position
                cc=self.cfg.compliance
                eq=signed_response(ref.combined_wrench,self.compliance.profile[:,6:],cc.base_gain)
                requested=self.commands[:,:3]+self.dico_eta_start*math.exp(-self.dt/cc.base_time_constant)+eq*(-math.expm1(-self.dt/cc.base_time_constant))
                selected=self.compliance.reference.diagnostics['selected_coefficients']
                stiffness=smooth(1-selected/cc.stiffness_threshold) if cc.stiffness_gate else torch.zeros_like(selected)
                stiffness*=self.force_task_requested.abs()>cc.force_threshold
                self.transition.update({k:v.detach().clone() for k,v in dict(
                    reference_world=world_position(ref.position,s.base_pos,yaw),
                    recruited_force_task=self.force_task_requested*ref.gates,stiffness_gate=stiffness,
                    direct_reference_wrench=ref.torso_wrench,recruited_reference_wrench=ref.ee_wrench,
                    combined_reference_wrench=ref.combined_wrench,base_requested=requested,
                    base_saturated=(requested-ref.base).abs()>1e-6,**self.dico_probes).items()})
            if self.compliance.reference.collect_diagnostics:
                self.transition.update({'reference_stage_'+k:v.detach().clone()
                    for k,v in self.compliance.reference.diagnostics.items()})
    return RSSComplianceEnv


def main(argv=None):
    args=parser().parse_args(argv)
    if args.diagnostic_mode:
        args.targeted=True
    if args.seeds is None:args.seeds=[0] if args.targeted and args.diagnostic_mode!='dico' else [0,1,2]
    if args.method!='b1z1_pact' and args.diagnostic_mode!='dico':raise ValueError('Other methods require the explicit DiCo protocol')
    if args.diagnostic_mode=='dico' and (args.manifest is None or args.candidate or args.config or args.native_environment or args.latent!='mean' or args.actions!='mean'):
        raise ValueError('DiCo requires --manifest and deterministic controlled playback without protocol overrides')
    if args.diagnostic_mode=='dico' and (args.compliant_coefficient!=1 or args.plateau_s!=2):
        raise ValueError('The shared DiCo protocol fixes coefficients to 0/1 and the plateau to 2 s')
    if args.targeted and args.candidate: raise ValueError('Targeted evaluation restores production settings; --candidate is forbidden')
    if args.targeted:
        if args.repetitions<1: raise ValueError('Positive repetitions required')
        if not args.diagnostic_mode:args.seeds=[0]  # Legacy targeted protocol has three fixed paired states.
    if args.run is None: args.run=ROOT/'logs/b1z1/b1z1_pact_lab'/(targeted.DEFAULT_RUN if args.targeted else util.DEFAULT_RUN)
    if min(args.num_envs,args.episodes_per_condition)<1 or args.calibration_episodes<0 or len(set(args.seeds))!=len(args.seeds) or len(set(args.conditions))!=len(args.conditions):
        raise ValueError('Positive counts and unique seeds/conditions required')
    if args.output_dir.exists() and any(args.output_dir.iterdir()): raise FileExistsError('Use a new output directory')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    os.environ['SIMULATOR']='isaaclab_b1z1_pact'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
    import numpy as np
    import torch
    torch.manual_seed(args.seeds[0]);np.random.seed(args.seeds[0])
    import legged_gym.envs
    from legged_gym.utils.helpers import class_to_dict
    from legged_gym.scripts.eval_b1z1_exp1 import build_actor,inference,model_hash,util as shared
    from legged_gym.envs.b1z1.b1z1_pact.b1z1_pact import B1Z1PACT
    path,iteration=util.resolve_checkpoint(args.run,args.checkpoint)
    state=torch.load(path,map_location='cpu',weights_only=False)  # Trusted local checkpoint; never resume its training state.
    method=dico.method_contract(state,args.method) if args.diagnostic_mode=='dico' else None
    continuation=diagnostics.continuation_settings(state,method)
    if continuation and args.candidate:raise ValueError('Continuation evaluation restores its saved contract; do not use --candidate')
    bundle_verification=diagnostics.verify_bundle(path,args.prior_bundle,continuation) if args.diagnostic_mode and args.diagnostic_mode!='dico' else None
    contract=state.get('training_state',{}).get('contract')
    if not contract: raise ValueError('Resolved checkpoint contract required; do not infer semantic compatibility from tensor dimensions')
    if method:
        from legged_gym.utils.task_registry import task_registry
        cfg=shared.materialize(task_registry.env_cfgs[args.method]);training=shared.materialize(task_registry.train_cfgs[args.method])
        B1Z1PACT=task_registry.task_classes[args.method]
        if B1Z1PACT.__name__!=('B1Z1PPOPos' if method['action_dim']==17 else 'B1Z1PACT'):
            raise ValueError('Unsupported registered physical action adapter')
    else:
        archive_path=path.parent/'b1z1_pact_config.py'
        spec=importlib.util.spec_from_file_location('rss_archive',archive_path);archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
        cfg=shared.materialize(archive.B1Z1PACTCfg());training=shared.materialize(archive.B1Z1PACTCfgPPO())
    from legged_gym.envs.b1z1.pilot_interactions import prepare_restore
    prepare_restore(cfg,contract['environment'])
    restore_sections(cfg,contract['environment']);restore_sections(training,contract['training'])
    if continuation:
        # Saved contract contains the initial sigma; restore the checkpoint-time
        # schedule explicitly rather than replaying the recovery phase.
        cfg.rewards.tracking_ee_sigma=continuation['schedule']['tracking_ee_sigma']
    cfg._compliance_layout_added=True  # Saved dimensions already include the 12 coefficients.
    action_dim=method['action_dim'] if method else 34
    if cfg.env.num_observations!=93 or cfg.env.num_policy_actions!=action_dim or training.runner_class_name!='B1Z1PACTRunner' or not cfg.compliance.enabled:
        raise ValueError('Unsupported saved PILOT observation/action/compliance contract')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    saved_revision=state['training_state'].get('source_revision')
    if method and method['action_dim']==17:
        filename='legged_gym/envs/b1z1/b1z1_ppo_pos/b1z1_ppo_pos.py'
        if subprocess.check_output(['git','show',f'{saved_revision}:{filename}'],cwd=ROOT)!=(ROOT/filename).read_bytes():
            raise ValueError('Saved position-only execution implementation differs')
    if continuation:
        for filename in ('legged_gym/envs/b1z1/pilot_profile_finetune.py','rsl_rl/utils/pilot_profile_finetune.py'):
            if subprocess.check_output(['git','show',f'{saved_revision}:{filename}'],cwd=ROOT)!=(ROOT/filename).read_bytes():
                raise ValueError('Continuation sampler/schedule source differs: '+filename)
    critical=['legged_gym/envs/b1z1/b1z1_pact/b1z1_pact.py','legged_gym/envs/b1z1/compliance_task.py',
        'rsl_rl/modules/actor_critic_b1z1_pact.py']
    production=contract['environment'].get('pilot_interactions',{})
    source_hashes=production.get('source_hashes') or {}
    import hashlib
    production_source_ok=(production.get('enabled',False) and production.get('version')==1 and
        all(f in source_hashes for f in critical[:2]) and
        'legged_gym/envs/b1z1/directional_compliance.py' in source_hashes and
        all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in source_hashes.items()) and
        subprocess.check_output(['git','show',f'{saved_revision}:{critical[2]}'],cwd=ROOT)==(ROOT/critical[2]).read_bytes())
    if args.targeted and not production_source_ok: raise ValueError('Targeted evaluation requires the matching saved production contract and source hashes')
    source_diff=subprocess.check_output(['git','diff',saved_revision,'--',*critical],cwd=ROOT)
    # Candidate runs explicitly retain the existing local reward-threshold edit;
    # it affects rewards only, not inference. No general source-audit bypass.
    def audited_source(source):
        return source.replace('torch.norm(command[:, :2], dim=1) > 0.10','torch.norm(command[:, :2], dim=1) > 0.15')
    candidate_source_ok=args.candidate and saved_revision and all(
        audited_source(subprocess.check_output(['git','show',f'{saved_revision}:{f}'],cwd=ROOT,text=True))==
        audited_source((ROOT/f).read_text()) for f in critical)
    if not saved_revision or (source_diff and not candidate_source_ok and not production_source_ok):
        raise ValueError('Policy/observation/compliance source differs from the saved revision; explicit semantic audit required')
    reference_path='legged_gym/envs/b1z1/directional_compliance.py'
    original=subprocess.check_output(['git','show',f'{saved_revision}:{reference_path}'],cwd=ROOT,text=True)
    if not production_source_ok and diagnostic_free_ast(original)!=diagnostic_free_ast((ROOT/reference_path).read_text()):
        raise ValueError('Reference dynamics changed beyond the audited opt-in diagnostics')
    if production.get('enabled',False) and args.diagnostic_mode!='native':
        cfg.pilot_interactions.sample_scenarios=False
    c=targeted.config(args.force_n,args.compliant_coefficient) if args.targeted else copy.deepcopy(EVAL_CONFIG)
    if args.diagnostic_mode=='dico':c=dico.protocol(args.force_n)
    if args.config:
        override=json.loads(args.config.read_text())
        if override.keys()-c.keys(): raise ValueError('Unknown evaluation configuration fields')
        c.update(override)
    manifest=None
    if args.diagnostic_mode=='dico':
        midpoint_cfg=copy.deepcopy(cfg)
        midpoints=diagnostics.configure_joint_midpoints(midpoint_cfg,contract['environment']['domain_rand'])
        if args.manifest.exists():manifest=json.loads(args.manifest.read_text())
        else:
            manifest=dico.create_manifest(cfg,c,ROOT,midpoints,args.seeds,args.repetitions)
            args.manifest.parent.mkdir(parents=True,exist_ok=True);dump(args.manifest,manifest)
        dico.validate_manifest(manifest,dico.physics_contract(cfg,ROOT,midpoints),args.seeds,args.repetitions,args.force_n)
        c=copy.deepcopy(manifest['protocol']);pose_report=manifest['poses']
        dump(args.output_dir/'scenario_manifest.json',manifest)
    elif args.diagnostic_mode:
        c['diagnostic_mode']=args.diagnostic_mode;c['native_playback']=args.diagnostic_mode=='native'
    if args.diagnostic_mode=='matrix':
        c.update(force_on_s=8.,ramp_up_s=.5,force_off_s=8.5+args.plateau_s,ramp_down_s=.5,
                 horizon_s=14.+args.plateau_s)
        off=c['force_off_s'];end=c['horizon_s']
        c['windows']=dict(baseline=[7.,8.],loading=[8.,off+.5],ramp_up=[8.,8.5],
            plateau=[8.5,off],settled_plateau=[9.,off],ramp_down=[off,off+.5],
            recovery=[off+.5,end],late_recovery=[end-2,end])
    if args.diagnostic_mode=='native':
        c['horizon_s']=cfg.env.episode_length_s+cfg.control.dt*cfg.control.decimation*2 if hasattr(cfg.control,'decimation') else cfg.env.episode_length_s+.1
    util.validate_config(c)
    if manifest:
        pass  # Geometry and scenarios were frozen before any actor inference.
    elif args.diagnostic_mode:
        # The prior pose is fixed evidence, never reselected after seeing behavior.
        pose_report=dict(nominal_sphere=bundle_verification['prior_nominal_sphere'],source='previous frozen evaluation bundle')
    else: pose_report=targeted.select_pose(cfg,c,ROOT) if args.targeted else witness_poses(cfg,c)
    scenario_records=manifest['scenarios'] if manifest else targeted.scenarios(c,pose_report['nominal_sphere']) if args.targeted else None
    if args.diagnostic_mode=='original-controls': scenario_records=[r for r in scenario_records if r['force_amplitude_n']==0]
    if args.diagnostic_mode=='matrix': scenario_records=diagnostics.matrix_scenarios(targeted,c)
    if args.diagnostic_mode=='native':
        scenario_records=[dict(scenario_records[0],condition='native',force_amplitude_n=0.,force_vector_task_n=[0.,0.,0.])]
        args.repetitions=args.native_episodes
    if args.scenario_groups:
        if args.diagnostic_mode!='dico':raise ValueError('--scenario-groups requires DiCo mode')
        scenario_records=[r for r in scenario_records if r['group'] in args.scenario_groups]
    if args.scenario_names:
        if set(args.scenario_names)-{r['condition'] for r in scenario_records}: raise ValueError('Unknown scenario name')
        scenario_records=[r for r in scenario_records if r['condition'] in args.scenario_names]
    if args.targeted:
        args.conditions=[r['condition'] for r in scenario_records]
        args.episodes_per_condition=args.repetitions;args.calibration_episodes=0
    if c['yielding_coefficient']<=cfg.compliance.stiffness_threshold: raise ValueError('EE coefficient must exceed stiffness recruitment threshold')
    if c['force_n']*max(c['amplitude_fraction'])>min(abs(x) for x in cfg.commands.max_push_force_xyz_gripper_ext):
        raise ValueError('Requested load exceeds trained per-axis range')
    calibration_conditions=list(util.CALIBRATIONS) if args.calibration_episodes and args.conditions!=['nominal'] else []
    if args.candidate and calibration_conditions:calibration_conditions+=list(util.EXTRA_CALIBRATIONS)
    calibration_conditions=[n for n in calibration_conditions if n not in args.conditions]
    profiles=[r['profile'] for r in scenario_records] if args.targeted else [util.condition(name,c)['profile'] for name in [*args.conditions,*calibration_conditions]]
    for p in profiles:
        lo=cfg.compliance.ee_profile_low+cfg.compliance.base_profile_low
        hi=cfg.compliance.ee_profile_high+cfg.compliance.base_profile_high
        if not all(a<=b<=d for a,b,d in zip(lo,p,hi)): raise ValueError('Profile outside saved training domain')
    native_cfg=copy.deepcopy(cfg)
    cfg.env.num_envs=args.num_envs;cfg.env.env_spacing=3.
    cfg.env.episode_length_s=c['horizon_s']+2
    cfg.env.render_ee_goal_debug=False;cfg.env.render_ee_frame_debug=False
    cfg.terrain.mesh_type='plane';cfg.terrain.curriculum=False
    cfg.commands.curriculum=False;cfg.commands.heading_command=False
    cfg.commands.push_gripper_stators=True;cfg.commands.apply_ee_external_forces=True
    cfg.commands.push_robot_base=False;cfg.commands.apply_base_external_forces=False;cfg.commands.apply_base_external_torques=False
    cfg.commands.compliance_disturbance_mode_weights=None
    cfg.commands.use_shared_rejection_curriculum=False
    cfg.control.use_tradeoff_curriculum=False;cfg.control.randomize_pact_weights=False
    cfg.noise.add_noise=False  # Controlled mechanics/observations; only manifest initialization varies.
    cfg.domain_rand.use_domainrand_curriculum=False;cfg.domain_rand.push_robots=False
    for key in vars(cfg.domain_rand):
        if key.startswith('randomize_'): setattr(cfg.domain_rand,key,False)
    cfg.domain_rand.isaacgym_use_final_domain_rand_ranges=True
    cfg.domain_rand.randomize_ctrl_delay=not args.targeted;cfg.domain_rand.ctrl_delay_step_range=[0,0]
    cfg.compliance.compile_geometry=c['compile_geometry']
    cfg.compliance.ee_profile_low=cfg.compliance.ee_profile_high=[0.]*6
    cfg.compliance.base_profile_low=cfg.compliance.base_profile_high=[0.]*6
    if args.diagnostic_mode=='native' or args.native_environment:
        cfg.domain_rand=copy.deepcopy(native_cfg.domain_rand);cfg.noise=copy.deepcopy(native_cfg.noise)
        cfg.terrain=copy.deepcopy(native_cfg.terrain)
        if args.native_environment and args.diagnostic_mode!='native':
            cfg.domain_rand.push_robots=False  # Scripted comparison still owns all disturbances.
        if args.diagnostic_mode=='native':
            cfg.commands=copy.deepcopy(native_cfg.commands);cfg.control=copy.deepcopy(native_cfg.control)
            cfg.compliance=copy.deepcopy(native_cfg.compliance)
            cfg.env.episode_length_s=native_cfg.env.episode_length_s
    joint_midpoints=diagnostics.configure_joint_midpoints(cfg,contract['environment']['domain_rand'])
    if args.candidate:
        from legged_gym.envs.b1z1.pilot_continuation import configure,environment_class
        configure(cfg)
        B1Z1PACT=environment_class(B1Z1PACT,training=False)
    if continuation and args.diagnostic_mode=='native':
        from legged_gym.envs.b1z1.pilot_profile_finetune import environment_class
        B1Z1PACT=environment_class(B1Z1PACT)
    # No optimizer, runner, BARD or training storage is constructed.
    from types import SimpleNamespace
    stub=SimpleNamespace(cfg=cfg,device='cpu',num_obs=cfg.env.num_observations,num_privileged_obs=cfg.env.num_privileged_obs,
        num_crit_obs_stack=cfg.env.num_priv_stack,num_actions=cfg.env.num_actions,
        num_obs_hist=cfg.env.num_obs_hist,num_exp_labels=cfg.env.num_explicit_recon_obs)
    actor=build_actor(stub,training,state)
    actor.requires_grad_(False);before=model_hash(actor)
    with torch.inference_mode():
        action=inference(actor,torch.zeros(2,stub.num_obs),torch.zeros(2,stub.num_obs*stub.num_obs_hist))
    if action.shape!=(2,action_dim) or not torch.isfinite(action).all(): raise ValueError('Invalid strict native inference')
    actor.reset()
    parity=diagnostics.inference_parity(actor,inference,torch.randn(4,stub.num_obs),torch.randn(4,stub.num_obs*stub.num_obs_hist))
    metadata=dict(task=args.method,method_contract=method,manifest_sha256=manifest['sha256'] if manifest else None,
        checkpoint=str(path),checkpoint_iteration=iteration,checkpoint_sha256=shared.file_hash(path),
        checkpoint_iteration_kind='continuation_updates' if continuation else 'model_filename_iteration',
        continuation=continuation,
        interaction_family_labels=['native_yielding','native_protected','native_ample','native_restricted','native',
            'finetune_yielding','finetune_protected','finetune_recruitment','finetune_mixed','finetune_unloaded'],
        command=[sys.executable,*sys.argv],schema_version=2,
        evaluator_sha256=shared.file_hash(Path(__file__)),utility_sha256=shared.file_hash(ROOT/'legged_gym/utils/pilot_compliance_eval.py'),
        urdf_sha256=shared.file_hash(Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(ROOT)))),
        git_revision=revision,saved_revision=saved_revision,dirty_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        saved_contract=contract,resolved_environment=class_to_dict(cfg),resolved_training=class_to_dict(training),
        evaluation_config=c,pose_witnesses=pose_report,training_seed=contract['training'].get('seed'),
        evaluation_seeds=args.seeds,conditions=args.conditions,episodes_per_condition=args.episodes_per_condition,
        calibration_conditions=calibration_conditions,calibration_episodes=args.calibration_episodes,
        reference_diagnostics=c['reference_diagnostics'],
        reference_ast_parity=diagnostic_free_ast(original)==diagnostic_free_ast((ROOT/reference_path).read_text()),
        production_source_hash_match=bool(production_source_ok),
        policy_hash_before=before,strict_weights_load=True,semantic_source_match=not bool(source_diff),
        candidate_settings=args.candidate,candidate_source_audit=bool(candidate_source_ok),
        targeted=args.targeted,scenario_records=scenario_records,
        diagnostic_mode=args.diagnostic_mode,latent_mode=args.latent,action_mode=args.actions,
        native_environment=args.native_environment,bundle_verification=bundle_verification,
        joint_midpoints=joint_midpoints,joint_readbacks=[],inference_parity=parity,
        frames=dict(ee_task='base-heading-relative xy, world absolute z; m',ee_velocity_task='mixed-coordinate derivative including base/yaw transport; m/s',
            base_measured='heading vx/vy [m/s], Euler yaw rate [rad/s]',force='world N, ON robot, gripper link origin; held over exact interval',
            time='successor seconds; interval_start is force/action time',workspace_margin='radius m, elevation/azimuth rad',
            profile_order='EE [-x,+x,-y,+y,-z,+z], base [-x,+x,-y,+y,-yaw,+yaw]',phase=['settling','ramp_up','sustained','ramp_down','recovery']),
        limitations=['Fixed nominal mechanics, zero observation noise/delay for controlled force experiments; not broad domain-randomization robustness.',
                    'FK witnesses certify only sampled EE geometry, not learned reachability or full articulated collision freedom.',
                    'Exactly one trained checkpoint; seeds are evaluation repetitions.'])
    dump(args.output_dir/'metadata.json',metadata)
    print(f'PINNED {path} sha256={metadata["checkpoint_sha256"]}',flush=True)
    if args.validate_only: return
    all_manifests={seed:targeted.manifests(c,scenario_records,args.repetitions,seed=seed) for seed in args.seeds} if args.targeted else {seed:util.manifests(seed,args.episodes_per_condition,args.conditions,c)+
        util.manifests(seed,args.calibration_episodes,calibration_conditions,c) for seed in args.seeds}
    if manifest:
        all_manifests={seed:[copy.deepcopy(r) for r in manifest['trials'][str(seed)] if r['condition'] in args.conditions] for seed in args.seeds}
    dump(args.output_dir/'trial_manifest.json',all_manifests)
    env=None;episodes=[];axis_rows=[];initial_states={};started=time.perf_counter()
    try:
        env=make_environment_class(B1Z1PACT,c)(cfg,class_to_dict(cfg.sim),args.gpu,args.headless)
        metadata['joint_readbacks'].append(diagnostics.read_joint_properties(env.simulator,joint_midpoints,'creation'))
        if args.diagnostic_mode=='native':
            diagnostics.restore_playback_progress(env,state)
            if continuation:env.finetune_schedule=copy.deepcopy(continuation['schedule'])
            metadata['playback_progress']=dict(iteration=env.training_iteration,force_beta=float(env._staged_force_curriculum.beta),
                note='Saved curricula, fresh physical episodes, midpoint joint dynamics; no optimizer or runner.')
        env.compliance.reference.collect_diagnostics=c['reference_diagnostics']
        actor=actor.to(env.device);env.ready=True
        n=env.num_envs;steps=int(round(c['horizon_s']/env.dt))
        metadata['control_dt']=env.dt;metadata['physics_dt']=env.simulator._sim_params['dt']
        metadata['gpu']=args.gpu;metadata['gpu_name']=torch.cuda.get_device_name(env.device)
        metadata['nonjoint_creation_parameters']={name:getattr(env.simulator,name).detach().cpu().tolist()
            for name in ('_added_base_mass','_added_gripper_mass','_base_com_bias','_friction_values')}
        metadata['prediction_scales']={name:getattr(env,name).detach().cpu().tolist() for name in
            ('base_velocity_scale','ee_sphere_scale','base_wrench_scale')}
        metadata['prediction_scales']['ee_force']=float(env.obs_scales.ee_force)
        dump(args.output_dir/'metadata.json',metadata)
        for seed in args.seeds:
            for batch_index,batch in enumerate(util.batches(all_manifests[seed],n)):
                padded=batch+[batch[-1]]*(n-len(batch));device=env.device
                tensor=lambda key:torch.tensor([x[key] for x in padded],device=device,dtype=torch.float32)
                env.eval_profiles=tensor('profile');env.eval_spheres=tensor('nominal_sphere')
                env.eval_joint_delta=tensor('joint_delta_rad');env.eval_xy=tensor('initial_xy_m')
                env.eval_yaw=tensor('initial_yaw_rad');env.eval_amplitude=tensor('force_amplitude_n')
                env.eval_force_direction=tensor('force_heading_direction')
                if manifest:
                    env.eval_probe_direction=tensor('loaded_direction')
                    env.dico_probes={k:torch.zeros(n,3,device=device) for k in ('preload_joint_probe','preload_workspace_probe','preload_collision_probe')}
                env.eval_active=torch.arange(n,device=device)<len(batch)
                env.capture=False;env.eval_time=0.
                for slot,trial in enumerate(batch):trial.update(environment_index=slot,batch_index=batch_index)
                # Identical environment RNG per native batch; policy draws use a separate generator.
                if args.diagnostic_mode=='native':
                    torch.manual_seed(1000+10000*seed+batch_index);np.random.seed(1000+10000*seed+batch_index)
                policy_rng=torch.Generator(device=env.device).manual_seed(9000+10000*seed+batch_index)
                # Native stepping creates inference tensors: manual inter-batch resets
                # must use the same scope as automatic resets inside env.step().
                with torch.inference_mode():
                    env.reset_idx(env.all_env_ids);actor.reset()
                    if args.targeted:
                        for key in ('actions','last_actions','gait_indices','last_obs_buf','llast_obs_buf'):
                            assert not torch.any(getattr(env,key)), f'Native reset did not clear {key}'
                    # Refresh kinematics without advancing physics or compliance.
                    sim=env.simulator;sim._sim.forward();sim._robot.update(0.);sim.post_physics_step()
                    env._refresh_curr_ee_goal_world();env.compute_observations()
                    obs,hist,_,_=env.get_observations()
                metadata['joint_readbacks'].append(diagnostics.read_joint_properties(env.simulator,joint_midpoints,f'batch_{batch_index}_reset'))
                if args.diagnostic_mode and batch_index==0:
                    metadata['inference_parity_actual_reset_packet']=diagnostics.inference_parity(actor,inference,obs,hist)
                dump(args.output_dir/'metadata.json',metadata)
                if args.diagnostic_mode!='native':
                    assert torch.equal(env.compliance.profile,env.eval_profiles)
                    assert torch.equal(obs[:,-18:-6],env.eval_profiles)
                assert actor._film_history is None
                if args.targeted and args.diagnostic_mode!='native':
                    initial=torch.cat((sim.dof_pos,sim.dof_vel,sim.base_pos-sim._env_origins,sim.base_quat),-1).cpu().numpy()
                    for i,trial in enumerate(batch):
                        old=initial_states.setdefault(trial['pair_id'],initial[i].copy())
                        if not np.allclose(initial[i],old,rtol=0,atol=1e-5): raise RuntimeError('Paired physical initializations differ')
                        trial['actual_initial_state']=initial[i].tolist()
                elif args.diagnostic_mode=='native':
                    initial=torch.cat((sim.dof_pos,sim.dof_vel,sim.base_pos-sim._env_origins,sim.base_quat),-1).cpu().numpy()
                    for i,trial in enumerate(batch):
                        trial['actual_initial_state']=initial[i].tolist()
                        trial['initial_profile']=env.compliance.profile[i].cpu().tolist()
                        trial['initial_commands']=env.commands[i].cpu().tolist()
                        trial['environment_rng_seed']=1000+10000*seed+batch_index
                env.capture=True;records=[]
                with torch.inference_mode():
                    for step in range(steps):
                        env.eval_time=step*env.dt
                        action=diagnostics.policy_step(actor,obs,hist,args.latent=='sample',args.actions=='sample',policy_rng) if args.diagnostic_mode=='native' else inference(actor,obs,hist)
                        actor_data=diagnostics.actor_record(actor) if args.diagnostic_mode and not manifest else {}
                        if args.diagnostic_mode and not manifest:
                            actor_data['explicit_labels_at_action']=env.explicit_labels_buf.clone()
                            actor_data['observation_at_action']=obs.clone()
                        if not torch.isfinite(action).all(): raise RuntimeError('Nonfinite native inference; infrastructure failure')
                        action=torch.where(env.eval_active[:,None],action,torch.zeros_like(action))
                        obs,_,hist,_,reward,dones,_,_=env.step(action)
                        row=env.transition;row['raw_action']=action.clone();row.update(actor_data)
                        row['reward']=reward.clone();records.append(row)
                        if args.candidate:
                            row.update(env.candidate_snapshot)
                        env.eval_active &= ~row['failure']
                        actor.reset(dones)
                        if (step+1)%200==0:
                            print(f'seed={seed} batch={batch_index+1} time={(step+1)*env.dt:.1f}s alive={int(env.eval_active.sum())}/{len(batch)}',flush=True)
                # One transfer per channel/batch, not per robot or physics substep.
                arrays={k:torch.stack([r[k] for r in records]).cpu().numpy() for k in records[0]}
                env.capture=False
                if not np.all(arrays['reference_advances']==1): raise RuntimeError('Reference advanced other than once per interval')
                if not np.allclose(arrays['applied_force_world'],arrays['force_start_world'],rtol=0,atol=1e-6):
                    raise RuntimeError('Reference input and actual simulator EE force differ')
                if args.diagnostic_mode!='native' and (np.any(arrays['base_force_world']) or np.any(arrays['base_moment_world'])): raise RuntimeError('Forbidden torso load')
                if args.targeted:
                    if args.diagnostic_mode not in ('matrix','native','dico') and (np.any(arrays['base_reference']) or np.any(arrays['nominal_commands'][...,:3])): raise RuntimeError('Nonzero base reference')
                    if not np.allclose(targeted.world_force(arrays['force_task_requested'],arrays['force_start_yaw']),arrays['applied_force_world'],atol=1e-5,rtol=0): raise RuntimeError('Task/world force mismatch')
                    if not np.allclose(arrays['reference_stage_force_task'],arrays['force_task_requested'],atol=1e-5,rtol=0): raise RuntimeError('Force/reference task-frame mismatch')
                for key,value in arrays.items():
                    if value.dtype.kind=='f' and not np.isfinite(value[arrays['valid_transition']]).all():
                        raise RuntimeError(f'Nonfinite recorded field: {key}')
                for i,trial in enumerate(batch):
                    mask=arrays['valid_transition'][:,i]
                    data={k:v[mask,i] for k,v in arrays.items()}
                    data['time']=(np.flatnonzero(mask)+1)*env.dt;data['interval_start']=np.flatnonzero(mask)*env.dt
                    data['phase']=util.phase(data['interval_start'],c)
                    if args.targeted:
                        summary,rows=targeted.analyze_trial(data,trial,c,env.dt)
                        if manifest:summary,rows=dico.extra_rows(data,trial,c,env.dt,summary,rows)
                        if args.diagnostic_mode=='native':
                            summary.update(diagnostics.native_summary(data,env.dt))
                            rows=diagnostics.native_axis_rows(data,trial,env.dt)
                        axis_rows.extend(rows)
                    else: summary=util.summarize(data,trial,c,env.dt)
                    folder=args.output_dir/f'seed_{seed}'/trial['condition'];folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f'trial_{trial["trial_id"]:04d}.npz',**data)
                    dump(folder/f'trial_{trial["trial_id"]:04d}.json',summary);episodes.append(summary)
                dump(args.output_dir/'episodes.json',episodes)
                if args.targeted: targeted.export(args.output_dir,episodes,axis_rows)
                print(f'seed={seed} batch={batch_index+1} completed={len(episodes)}/{sum(map(len,all_manifests.values()))} elapsed={time.perf_counter()-started:.1f}s failures={sum(x["failed"] for x in episodes)}',flush=True)
        expected=sum(map(len,all_manifests.values()))
        if len(episodes)!=expected: raise RuntimeError('Episode accounting mismatch')
        if model_hash(actor)!=before: raise RuntimeError('Policy weights changed')
        metadata['joint_readbacks'].append(diagnostics.read_joint_properties(env.simulator,joint_midpoints,'completion_after_native_resets'))
        metadata.update(policy_hash_after=model_hash(actor),elapsed_seconds=time.perf_counter()-started,
            reference_advances_verified=True,applied_force_alignment_verified=True,completed_episodes=len(episodes))
        dump(args.output_dir/'metadata.json',metadata)
        if args.targeted: targeted.export(args.output_dir,episodes,axis_rows)
        else: dump(args.output_dir/'summary.json',util.aggregate([e for e in episodes if e['condition'] in args.conditions]))
        if calibration_conditions: dump(args.output_dir/'calibration_summary.json',util.aggregate([e for e in episodes if e['condition'] in calibration_conditions]))
        if not args.targeted: dump(args.output_dir/'paired_contrasts.json',util.paired_contrasts(episodes,c['bootstrap_samples']))
        with (args.output_dir/'episodes.csv').open('w') as f:
            keys=[k for k,v in episodes[0].items() if not isinstance(v,(dict,list))]
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(episodes)
        (args.output_dir/'COMPLETE').write_text('All scheduled trials counted; inspect setup/reference/policy outcomes.\n')
    except BaseException:
        import traceback
        (args.output_dir/'ERROR.txt').write_text(traceback.format_exc())
        traceback.print_exc();sys.stderr.flush();raise
    finally:
        if env is not None: env.simulator._app_launcher.app.close()


if __name__=='__main__': main()
