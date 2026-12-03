"""Bounded evaluation-only physics/control capture. Never routes truth to policy."""
from dataclasses import replace
from types import SimpleNamespace
import time
import torch
from .rss_storage import TensorChunkWriter
from .rss_scenarios import atomic_json


class CohortTelemetry:
    def __init__(self,env,policy,qp,liquid,output,args,episodes):
        self.e,self.s,self.policy,self.qp,self.liquid=env,env.simulator,policy,qp,liquid
        self.output=output;self.n=env.num_envs;self.device=env.device
        self.episode_ids=torch.tensor([x['episode_id'] for x in episodes],device=self.device)
        self.active=self.episode_ids>=0;self.done=torch.zeros_like(self.active)
        self.step=0;self.substep=0;self.action=None;self.data=self.result=self.build=None
        self.physics=TensorChunkWriter(output/'physics',block=args.block_steps, max_bytes=args.buffer_mb*1024**2)
        self.controls=TensorChunkWriter(output/'control',block=args.block_steps,max_bytes=args.buffer_mb*1024**2)
        self.times={'physics_with_capture_s':0.,'record_enqueue_s':0.}
        self.qp_events=[];self.sph_events=[];self.inference_events=[]
        self.position_lower,self.position_upper=self.s._robot.get_dofs_limit(self.s._dof_indices)
        self.last_liquid=liquid.state()
        self.gravity=liquid.sph._gravity.to_torch(device=self.device).clone()
        self.objectives=('torque','grf','stance','attitude','height','planar','yaw',
            'torque_residual','grf_residual','stance_residual','attitude_residual','height_residual','planar_error','yaw_error')
        original=self.s._scene.step
        def physics_step(*a,**kw):
            before=self.state();executed=self.s.hard_pact_executed_torque().clone()
            nominal=getattr(self.e,'_hard_pact_bounded_nominal_torque',executed).clone()
            self.liquid.begin();started=time.perf_counter()
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record();result=original(*a,**kw);end.record();self.sph_events.append((begin,end))
            after=self.state();reaction=self.liquid.state()
            duration=self.e.cfg.sim.dt
            momentum_balance=reaction['mass'][:,None]*self.gravity*duration-(reaction['momentum_W']-self.last_liquid['momentum_W'])
            row={**self.identities(),**{'before_'+k:v for k,v in before.items()},
                 **{'after_'+k:v for k,v in after.items()},**{'liquid_'+k:v for k,v in reaction.items()},
                 'command':env.commands[:,:3].clone(),'nominal_torque_Nm':nominal,'executed_torque_Nm':executed,
                 'applied_actuator_readback_Nm':self.s._robot.get_dofs_control_force(self.s._dof_indices),
                 'internal_joint_force_readback_Nm':self.s._robot.get_dofs_force(self.s._dof_indices),
                 'position_target_rad':self.e._hard_pact_q_d.clone(),
                 'nominal_feedforward_Nm':self.e._hard_pact_tau_ff.clone(),
                 'requested_total_torque_Nm':self.e._hard_pact_requested_torque.clone(),
                 'nominal_PD_Nm':self.e._hard_pact_requested_feedback.clone(),
                 'nominal_physical_feedforward_Nm':self.e._hard_pact_requested_feedforward.clone(),
                 'executed_equivalent_feedforward_Nm':executed-self.e._hard_pact_requested_feedback,
                 'velocity_target_rad_s':torch.zeros_like(executed),
                 'measured_interval_acceleration_world_m_s2':(after['velocity_world_m_s']-before['velocity_world_m_s'])/duration,
                 'measured_interval_angular_acceleration_world_rad_s2':(after['omega_world_rad_s']-before['omega_world_rad_s'])/duration,
                 'measured_grf_world_N':self.s.hard_pact_foot_forces_world(),
                 'feet_position_world_m':self.s._robot.get_links_pos()[:,self.s._feet_indices],
                 'feet_velocity_world_m_s':self.s._robot.get_links_vel()[:,self.s._feet_indices]}
            row['liquid_total_reaction_impulse_world']=self.liquid.all_impulse.clone()
            row['liquid_momentum_balance_impulse_world']=momentum_balance
            row['liquid_momentum_conservation_error']=momentum_balance-self.liquid.all_impulse[:,:3]
            self.last_liquid=reaction
            self.qp_fields(row,executed,nominal)
            self.times['physics_with_capture_s']+=time.perf_counter()-started
            started=time.perf_counter();self.physics.append(row);self.times['record_enqueue_s']+=time.perf_counter()-started
            self.substep+=1;self.data=self.result=self.build=None
            return result
        self.s._scene.step=physics_step
        if qp is not None:
            solve=qp.solve;build=qp._build
            def assembly(data):
                result=build(data)
                # Full-frequency small batches normally contain all real rows.
                # If invalid rows were compacted, do not invent a row mapping.
                self.build=result if len(data['tau_nom'])==self.n else None
                return result
            def solving(**kw):
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();result=solve(**kw);end.record();self.qp_events.append((begin,end))
                self.data=kw;self.result=result;return result
            qp._build=assembly;qp.solve=solving

    def identities(self):
        return dict(episode_id=self.episode_ids,assigned=self.episode_ids>=0,valid_episode=self.active.clone(),
            control_id=torch.full((self.n,),self.step,device=self.device,dtype=torch.long),
            substep_id=torch.full((self.n,),self.substep,device=self.device,dtype=torch.long),
            timestamp_s=torch.full((self.n,),self.step*self.e.dt+self.substep*self.e.cfg.sim.dt,device=self.device,dtype=torch.float64))

    def state(self):
        s=self.s;q,v=s.hard_pact_joint_state()
        return dict(position_world_m=s._robot.get_pos().clone(),quaternion_wxyz=s._robot.get_quat().clone(),
            velocity_world_m_s=s._robot.get_vel().clone(),omega_world_rad_s=s._robot.get_ang().clone(),
            joint_position_rad=q.clone(),joint_velocity_rad_s=v.clone())

    def qp_fields(self,row,executed,nominal):
        nan=lambda *shape:executed.new_full((self.n,*shape),float('nan'))
        r,d=self.result,self.data
        row.update(qp_valid=torch.full((self.n,),r is not None,device=self.device,dtype=torch.bool),
            qp_stage=torch.full((self.n,),-1,device=self.device,dtype=torch.int64),
            qp_candidate_torque_Nm=nan(12),qp_candidate_force_world_N=nan(4,3),qp_candidate_qdd=nan(18),
            qp_wrench_world_N_Nm=nan(6),grf_prediction_world_N=nan(4,3),contact_probability=nan(4),
            recovery_slack=nan(12),qp_equality_residual=nan(),qp_inequality_residual=nan(),
            execution_alpha=nan(),execution_correction_Nm=executed-nominal,correction_clipped=torch.zeros(self.n,device=self.device,dtype=torch.bool),
            explicit_estimate=nan(12),wrench_prediction_yaw_N_Nm=nan(6),prediction_age_s=nan(),
            decoder_previous_executed_torque_Nm=nan(12),qp_execution_qdd_model=nan(18),
            qp_execution_inequality_violation_model=nan(),qp_iterations=nan(),qp_iterations_valid=torch.zeros(self.n,device=self.device,dtype=torch.bool))
        diagnostic_keys=('full/duality_gap','full/duality_gap_rel','selected/stationarity_max','selected/complementarity_max',
                         'failure/nonfinite_input','failure/mechanics','full/solver_exception')
        for name in diagnostic_keys:row['qp_diagnostic__'+name.replace('/','__')]=nan()
        for stage in ('nominal','candidate','execution'):
            for name in self.objectives:row['objective_'+stage+'_'+name]=nan()
        row['objective_valid']=torch.zeros(self.n,device=self.device,dtype=torch.bool)
        if r is None:return
        rows=d['environment_ids'];accepted=r.differentiated_mask|r.recovery_mask
        row['qp_stage'][rows]=r.stage;row['qp_candidate_torque_Nm'][rows]=r.tau_safe
        row['qp_candidate_force_world_N'][rows]=r.force_world;row['qp_candidate_qdd'][rows]=r.qdd
        row['qp_wrench_world_N_Nm'][rows]=d['wrench_pred_world'];row['grf_prediction_world_N'][rows]=d['force_pred_world']
        row['contact_probability'][rows]=d['contact_probability']
        row['qp_equality_residual'][rows]=r.diagnostics['selected/equality_max'].to(executed.dtype)
        row['qp_inequality_residual'][rows]=r.diagnostics['selected/inequality_max'].to(executed.dtype)
        if r.recovery_slack is not None:row['recovery_slack'][rows]=r.recovery_slack
        row['execution_alpha'][rows]=1.
        caps=self.qp.execution_correction_limits(executed)
        baseline=d.get('execution_base',nominal[rows])
        if caps is not None:row['correction_clipped'][rows]=((r.tau_safe-baseline).abs()>caps).any(-1)&accepted
        row['explicit_estimate']=self.e._hard_pact_policy_explicit.clone()
        row['wrench_prediction_yaw_N_Nm']=self.e._qp_control_wrench.clone()
        row['prediction_age_s'].fill_(self.substep*self.e.cfg.sim.dt)
        row['decoder_previous_executed_torque_Nm']=self.e._hard_pact_decoder_torque.clone()
        for name in diagnostic_keys:
            if name in r.diagnostics:row['qp_diagnostic__'+name.replace('/','__')][rows]=r.diagnostics[name].to(executed.dtype)
        if self.build is not None and len(rows)==self.n:
            # Reuse the existing evaluator's normalized objective definitions.
            # Cached assembly maps, no extra QP or inverse-dynamics solve.
            from scripts.eval_hard_pact_tradeoff import Observer
            typed={k:v.to(self.build.Q.dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in d.items()}
            def record(name,value):
                if name in row:row[name]=value.to(executed.dtype)
            helper=SimpleNamespace(e=self.e,qp=self.qp,build=self.build,probe=None,record=record,
                assembly_weights=[getattr(self.qp.cfg,k) for k in ('torque_tracking_weight','force_tracking_weight',
                    'contact_acceleration_weight','attitude_weight','height_weight','planar_velocity_weight','yaw_rate_weight')])
            typed_result=replace(r,tau_safe=r.tau_safe.to(self.build.Q.dtype),force_world=r.force_world.to(self.build.Q.dtype))
            Observer.costs(helper,typed,typed_result)
            helper.record=lambda name,value:record(name.replace('objective_candidate_','objective_execution_'),value) if name.startswith('objective_candidate_') else None
            Observer.costs(helper,typed,replace(typed_result,tau_safe=executed.to(self.build.Q.dtype)))
            row['objective_valid']=accepted.clone()
            x=torch.cat((executed.to(self.build.Q.dtype),typed_result.force_world.flatten(1)),-1)
            row['qp_execution_qdd_model']=((self.build.acceleration_map[:,:,:24]@x[...,None]).squeeze(-1)+self.build.acceleration_offset).to(executed.dtype)
            row['qp_execution_inequality_violation_model']=((self.build.physical_G@x[...,None]).squeeze(-1)-self.build.physical_h).clamp_min(0.).amax(-1).to(executed.dtype)

    def start_control(self,step):
        self.step=step;self.substep=0;self.done.zero_()

    def control(self,physical):
        e,s=self.e,self.s
        from rsl_rl.modules.hard_pact_physics import terrain_relative_torso_height
        row={**self.identities(),**self.state(), 'failure':physical.clone() & self.active,
            'timeout':e.time_out_buf.bool().clone() & ~physical & self.active,
            'terminal':e.reset_buf.bool().clone() & self.active,
            'terrain_boundary':s._base_pos_out_of_bounds_buf.clone(),
            'nonfailure_reset':e.non_failure_reset_buf.clone() & ~physical & ~e.time_out_buf.bool() & self.active,
            'terrain_height_samples_m':s.measured_heights.clone(),
            'height_uniform_m':(s.base_pos[:,2:3]-s.measured_heights).mean(-1),
            'height_estimator_label_m':terrain_relative_torso_height(s.base_pos,s.measured_heights,
                getattr(e,'_explicit_height_weights',None)),
            'rpy_rad':s._base_euler.clone(),'velocity_body_m_s':s.base_lin_vel.clone(),
            'omega_body_rad_s':s.base_ang_vel.clone(),'command':e.commands[:,:3].clone(),
            'raw_action':self.action,'actor_observation':self.policy.observation,
            'link_contact_force_world_N':s.link_contact_forces.clone(),
            'measured_contact':e.grf_processor.contacts.clone(),
            'failure_contact':(s.link_contact_forces[:,s.termination_contact_indices].norm(dim=-1)>10.).any(-1),
            'failure_roll':s._base_euler[:,0].abs()>e.cfg.termination.roll_threshold,
            'failure_pitch':s._base_euler[:,1].abs()>e.cfg.termination.pitch_threshold,
            'failure_low_height':(s.base_pos[:,2:3]-s.measured_heights).mean(-1)<e.cfg.termination.height_min,
            'failure_high_height':(s.base_pos[:,2:3]-s.measured_heights).mean(-1)>e.cfg.termination.height_max,
            'joint_position_violation':((s.dof_pos<self.position_lower)|(s.dof_pos>self.position_upper)).clone(),
            'joint_speed_violation':(s.dof_vel.abs()>s.dof_vel_limits).clone(),
            'torque_violation':(s.hard_pact_executed_torque().abs()>s.torque_limits+1e-5).clone()}
        if hasattr(self.policy,'nominal'):
            row['nominal_action']=self.policy.nominal;row['adaptive_action']=self.policy.adaptive
            row['adaptive_alpha']=torch.full((self.n,),getattr(self.policy.model,'adaptive_alpha',0.),device=self.device)
        transition=getattr(e,'_pending_action_replay_transition',{}) or {}
        for name in ('sampled_action_delay','delayed_action','delayed_action_source_valid'):
            if name in transition:row[name]=transition[name].clone()
        for name,value in getattr(e,'_hard_pact_control_parameters',{}).items():
            if torch.is_tensor(value):row[name]=value.expand(self.n,-1).clone()
        self.controls.append(row)
        self.done.copy_(e.reset_buf.bool() & self.active)

    def end_control(self):
        self.active &= ~self.done

    def finish(self,metadata):
        self.physics.finish();self.controls.finish()
        qp_ms=[a.elapsed_time(b) for a,b in self.qp_events]
        physics_ms=[a.elapsed_time(b) for a,b in self.sph_events]
        inference_ms=[a.elapsed_time(b) for a,b in self.inference_events]
        atomic_json(self.output/'gpu_timing.json',dict(qp_batch_ms=qp_ms,physics_with_capture_interval_ms=physics_ms,
            inference_control_interval_ms=inference_ms,decimation=self.e.cfg.control.decimation,
            indexing='chronological control/substep order; batch timings are not per-environment solver latency'))
        self.times.update(qp_gpu_ms=sum(qp_ms),
            sph_with_impulse_capture_gpu_ms=sum(physics_ms),
            policy_inference_gpu_ms=sum(inference_ms),
            qp_calls=len(self.qp_events),physics_intervals=len(self.sph_events))
        metadata.update(timing=self.times,recording=dict(physics_write_s=self.physics.write_seconds,
            control_write_s=self.controls.write_seconds,backpressure_s=self.physics.backpressure_seconds+self.controls.backpressure_seconds))
        atomic_json(self.output/'metadata.json',metadata)
        atomic_json(self.output/'complete.json',dict(status='complete',checkpoint_sha256=metadata['checkpoint_sha256'],
            manifest_sha256=metadata['manifest_sha256'],evaluation_settings=metadata['evaluation_settings'],
            episode_ids=self.episode_ids[self.episode_ids>=0].cpu().tolist()))
