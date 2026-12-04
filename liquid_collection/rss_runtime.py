"""Single-cohort frozen inference. Imported only by the evaluation entrypoint."""
import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import genesis as gs
from .rss_scenarios import FAMILIES, atomic_json, sha, evaluation_settings, randomization_overrides,cohort_name,source_contract


def run_cohort(args, manifest, cohort):
    startup={}
    from legged_gym.utils.helpers import class_to_dict, set_seed
    from legged_gym.utils import task_registry
    import legged_gym.envs
    import legged_gym.simulator as simulator_module
    from scripts.eval_hard_pact_frozen import apply_config
    from legged_gym.scripts.play_go2_hard_pact_genesis import configure
    from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
    from legged_gym.utils.terrain import Terrain
    from rsl_rl.hard_pact_ablations import resolve_hard_pact_features
    from .rss_physics import GenesisRSSSPH, LiquidImpulseCapture
    from .rss_policies import HardPACTPolicy, PositionPolicy
    from .rss_telemetry import CohortTelemetry

    root=Path(__file__).resolve().parents[1]
    startup['imports_and_cli_s']=time.perf_counter()-args.process_entry
    load_start=time.perf_counter()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    startup['checkpoint_load_s']=time.perf_counter()-load_start
    cfg=copy.deepcopy(task_registry.env_cfgs['go2_hard_pact_rss_full_isaaclab'])
    if args.approach.startswith('rss_'):
        config_path=args.config or args.checkpoint.parent/'hard_pact_resolved_config.json'
        saved=json.loads(config_path.read_text());training=saved['training']['resolved']
        apply_config(cfg,saved['environment']['resolved'])
        features=resolve_hard_pact_features(cfg.ablation_variant)
        if features.variant_id!=args.approach:raise ValueError('Checkpoint ablation does not match requested approach')
        config_identity=dict(path=str(config_path),sha256=sha(config_path))
    else:
        resolved=checkpoint.get('resolved_configuration')
        if resolved is None:raise ValueError('BR/MULE require saved resolved physical configuration')
        physical=resolved.environment if args.approach=='br' else resolved.shared
        # Physical settings only; native policy packing is owned by PositionPolicy.
        for name in ('terrain','commands','init_state','control','sim','noise','domain_rand','normalization','asset','termination'):
            if hasattr(physical,name):apply_config(getattr(cfg,name),class_to_dict(getattr(physical,name)))
        cfg.ablation_variant='rss_pos_ppo';cfg.action_mode='position';cfg.env.num_actions=12
        features=resolve_hard_pact_features('rss_pos_ppo');training=None
        config_identity=dict(source='checkpoint.resolved_configuration')
    reference=manifest.get('physical_reference')
    if reference:
        apply_config(cfg.terrain,reference['terrain']);apply_config(cfg.noise,reference['noise'])
        apply_config(cfg.init_state,reference.get('initial_state',{}))
        for name,bounds in reference['joint_ranges'].items():setattr(cfg.domain_rand,'joint_'+name+'_range_end',bounds)
    configure(cfg,SimpleNamespace(num_envs=args.num_envs,seed=cohort['seed'],noise=args.noise,
        fixed_cmd=(0.,0.,0.),terrain='flat' if args.terrain=='flat' else 'saved',video=False))
    from .rss_experiment import randomization_settings,result_name
    overrides=randomization_settings(args)
    for key,value in overrides.items():
        if not hasattr(cfg.domain_rand,key):raise ValueError(f'Saved task lacks randomization setting {key}')
        setattr(cfg.domain_rand,key,value)
    # YAML ranges supersede the legacy play helper's midpoint defaults.
    # Pin curriculum aliases to the same ranges: evaluation has no progression.
    passive_properties={}
    for name in ('friction','damping','stiffness','armature'):
        key='joint_'+name+'_range'
        bounds=overrides[key]
        for suffix in ('_start','_end'):
            if key+suffix in overrides and overrides[key+suffix]!=bounds:
                raise ValueError('Evaluation passive ranges must not contain a curriculum')
            setattr(cfg.domain_rand,key+suffix,bounds)
        setattr(cfg.domain_rand,key,bounds)
        passive_properties[name]=dict(effective_bounds=bounds,enabled=getattr(cfg.domain_rand,'randomize_joint_'+name))
    cfg.env.episode_length_s=args.episode_length_s
    outcomes=manifest['outcomes']
    for key in ('termination_terms','roll_threshold','pitch_threshold','height_min','height_max'):
        setattr(cfg.termination,key,copy.deepcopy(outcomes[key]))
    cfg.env.fail_to_terminal_time_s=outcomes['grace_s']
    cfg.asset.terminate_after_contacts_on=list(outcomes['contact_bodies'])
    control_dt=cfg.sim.dt*cfg.control.decimation
    if not np.isclose(round(args.episode_length_s/control_dt)*control_dt,args.episode_length_s):
        raise ValueError('Episode length must be an exact multiple of the saved control interval')
    cfg.terrain.max_init_terrain_level=0
    if args.terrain!='flat':
        cfg.terrain.mesh_type='heightfield';cfg.terrain.curriculum=True;cfg.terrain.selected=False
        cfg.terrain.num_rows=args.experiment['terrain']['shared']['num_rows']
        cfg.terrain.num_cols=len(FAMILIES)
        # Explicit evaluation family columns replace training distribution and
        # difficulty selection. These are implementation-derived, not knobs.
        cfg.terrain.terrain_proportions=[1./len(FAMILIES)]*len(FAMILIES)
        cfg.terrain.curriculum_upward_delay_iterations=0
        cfg.terrain.terrain_kwargs=None
        cfg.terrain.num_sub_terrains=cfg.terrain.num_rows*cfg.terrain.num_cols
        cfg.terrain.num_subterrains=cfg.terrain.num_sub_terrains
    cfg.liquid=SimpleNamespace(liquid_tank='default',liquid_type='water',liquid_volume=10,
        sampled_payload=cohort['payload'],mount_height=manifest['mount_height'],lid_overlap=manifest['lid_overlap'],
        particle_size=manifest['particle_size'],safety_margin=.001,substeps=manifest['native_substeps'],
        collection=True,contact_geometry='boxes',cavity_coupling='planes',contact_softness_m=.006,
        contact_sdf_cell_m=.002,tank_opacity=.2,fluid_color=(.1,.4,.9),particle_markers=False,
        base_link='base',domain_margin=3.,resample_terrain_on_reset=False)
    for key,value in args.experiment['physics'].items():
        if key=='control_dt_s':continue  # validated against the checkpoint controller below
        if key=='native_substeps':cfg.liquid.substeps=value
        else:setattr(cfg.liquid,key,value)
    if not np.isclose(cfg.sim.dt/cfg.liquid.substeps,.000125):
        raise ValueError('Manifest native step does not match saved control timing; no fidelity change allowed')
    # Freeze all evaluation progression, without writing any production config.
    cfg.domain_rand.use_domain_rand_curriculum=False
    from .rss_rounds import EpisodeQueue
    all_episodes=[copy.deepcopy(manifest['episodes'][i]) for i in cohort['episodes']]
    queue=EpisodeQueue(all_episodes,args.num_envs,args.skip_episode_ids)
    episodes=[e if e is not None else dict(all_episodes[0],episode_id=-1) for e in queue.slots]

    class MidpointTerrain(Terrain):
        def __init__(self,*a,**kw):
            state=np.random.get_state();np.random.seed(cohort['seed'])
            try:super().__init__(*a,**kw)
            finally:np.random.set_state(state)
        def curiculum(self):
            for col in range(len(FAMILIES)):
                from .rss_terrain import make_experiment_terrain
                for row in range(self.cfg.num_rows):
                    self.add_terrain_to_map(make_experiment_terrain(self,FAMILIES[col],args.experiment['terrain']),row,col)

    class EvaluationEnv(Go2HardPACT):
        telemetry=None
        sensor_noise_tape=None
        _rss_observation_tick=0
        policy=None
        defer_resets=False
        def _update_command_curriculum(self,ids):pass
        def compute_reward(self):
            # Frozen deployment never consumes rewards; do not evaluate legacy
            # Pinocchio/privileged training rewards just to discard them.
            self.rew_buf.zero_()
        def _update_terrain_curriculum(self,ids):pass
        def _resample_commands(self,ids):pass  # immutable per-episode tapes below
        def _reset_dofs(self,ids):
            s=self.simulator;q=s.default_dof_pos.expand(len(ids),-1).clone()
            s.reset_dofs(ids,q,torch.zeros_like(q))
        def _reset_root_states(self,ids):
            s=self.simulator;pos=s.base_init_pos.reshape(1,3)+s.env_origins[ids]
            offsets=torch.tensor([e['initial_xy'] for e in episodes],device=self.device)
            yaw=torch.tensor([e['initial_yaw'] for e in episodes],device=self.device)[ids]
            pos=pos.clone();pos[:,:2]+=offsets[ids]
            quat=torch.zeros(len(ids),4,device=self.device);quat[:,2]=torch.sin(yaw/2);quat[:,3]=torch.cos(yaw/2)
            zero=torch.zeros_like(pos);s.reset_root_states(ids,pos,quat,zero,zero)
        def rss_noise(self):
            ticks=self.episode_length_buf.clamp(max=self.sensor_noise_tape.shape[0]-1)
            return self.sensor_noise_tape[ticks,torch.arange(self.num_envs,device=self.device)]
        def actor_observation(self):
            # Exact actor packing, no unused critic or training-label pipeline.
            s=self.simulator
            observation=torch.cat((self.commands[:,:3]*self.commands_scale,s.projected_gravity,
                s.base_ang_vel*self.obs_scales.ang_vel,(s.dof_pos-s.default_dof_pos)*self.obs_scales.dof_pos,
                s.dof_vel*self.obs_scales.dof_vel,self.actions[:,:12],self.actions[:,12:24]),-1)
            if self.add_noise and self.sensor_noise_tape is not None:
                canonical=self.rss_noise()
                # Same SI sensor draws as the native BR/MULE observation order;
                # map into HardPACT's command/gravity/gyro ordering before scale.
                noise=torch.zeros_like(observation)
                noise[:,3:6]=canonical[:,3:6];noise[:,6:9]=canonical[:,:3]
                noise[:,9:33]=canonical[:,9:33]
                observation=observation+noise*self.noise_scale_vec
            return observation.clamp(-self.cfg.normalization.clip_observations,self.cfg.normalization.clip_observations)
        def compute_observations(self):
            self.obs_buf=self.actor_observation()
            self.obs_history_deque.append(self.obs_buf)
            self.obs_history=torch.cat(list(self.obs_history_deque),-1)
        def check_termination(self):
            from .rss_outcomes import classify,finite_rows,termination_reasons
            from legged_gym.utils.math_utils import wrap_to_pi
            s=self.simulator;rpy=wrap_to_pi(s._base_euler)
            height=(s.base_pos[:,2:3]-s.measured_heights).mean(-1)
            tray=[link for entity,_ in s.liquid_attachment_targets for link in range(entity.link_start,entity.link_end)]
            reasons=termination_reasons(rpy,height,s.link_contact_forces[:,s.termination_contact_indices],s.ground_contacts.total[:,tray],outcomes)
            violating=reasons['contact'].clone()
            for term in outcomes['termination_terms']:violating |= reasons[term]
            self.fail_buf.copy_(torch.where(violating,self.fail_buf+1,0))
            physical=self.fail_buf>outcomes['grace_s']/self.dt
            invalid=~finite_rows(s.base_pos,s._base_quat,s.base_lin_vel,s.base_ang_vel,s.dof_pos,s.dof_vel,
                                 s.link_contact_forces,s.hard_pact_executed_torque())
            if self.telemetry is not None:invalid |= self.telemetry.invalid
            if hasattr(s,'ground_contacts'):invalid |= s.ground_contacts.invalid.bool()
            self.rss_outcome=classify(physical,self.episode_length_buf>=self.max_episode_length,
                s._base_pos_out_of_bounds_buf,invalid,outcomes['boundary_policy'])
            self.rss_reasons=reasons
            self.time_out_buf=self.rss_outcome['timeout']
            self.non_failure_reset_buf=self.rss_outcome['boundary_censored']
            self.reset_buf=self.rss_outcome['terminal']
            physical=self.rss_outcome['physical_failure']
            if self.telemetry is not None:self.telemetry.control(physical)
        def reset_idx(self,ids):
            if self.defer_resets:return # terminal telemetry already owns the old episode
            super().reset_idx(ids)
            if self.policy is not None:self.policy.reset(ids)
        def restart_slots(self,ids):
            self.defer_resets=False
            try:self.reset_idx(ids)
            finally:self.defer_resets=True
            self.simulator.post_physics_step(advance=False)
            self.commands[ids]=0
            # Fill only reset rows; untouched histories must not advance twice.
            observation=self.actor_observation()
            self.obs_buf[ids]=observation[ids]
            self.obs_history_deque[-1][ids]=observation[ids]
            self.obs_history[ids]=torch.cat(list(self.obs_history_deque),-1)[ids]
            if self.telemetry is not None:self.telemetry.reset_slots(ids)

    output=args.output/result_name(cohort,args.approach,args.seed);output.mkdir(parents=True,exist_ok=False)
    import shutil
    metadata=dict(version='rss_sph_evaluation_v3',source_contract=dict(file='source_contract.json',sha256=sha(args.output/'source_contract.json')),checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),
        evaluation_settings=evaluation_settings(args),experiment_yaml_sha256=sha(args.output/'experiment.yaml'),experiment_yaml_file='../experiment.yaml',
        manifest_sha256=sha(args.manifest),config_identity=config_identity,approach=args.approach,cohort={'cohort_id':cohort['cohort_id']},
        code_commit=(os.environ['TRAINING_GIT_SHA'] if 'TRAINING_GIT_SHA' in os.environ else subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()),
        code_dirty=(os.environ['TRAINING_GIT_STATUS'] if 'TRAINING_GIT_STATUS' in os.environ else subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True)),
        image_sha256=os.environ.get('RSS_IMAGE_SHA256'),
        effective_environment={'sim':{'dt':cfg.sim.dt},'control':{'decimation':cfg.control.decimation}},passive_properties=passive_properties,
        timing='native SPH impulses accumulated over each saved physics interval; endpoint base origin/axes',
        reaction='collection particle momentum jump; nonrobot coupling excluded using signed native per-link audit',
        unavailable=['independent torso pose estimate (network predicts velocity/height, not pose)',
            'true instantaneous SPH force (only interval impulse/duration exists)'],
        no_training=True,episode_reset='one scene per payload; completed slots receive next immutable episode, terminal snapshots owned before reset')
    atomic_json(output/'metadata.json',metadata)
    set_seed(cohort['seed']);gs_start=time.perf_counter()
    gs.init(backend=gs.gpu,seed=cohort['seed'],logging_level='warning')
    startup['gs_init_s']=time.perf_counter()-gs_start
    from .rss_memory import DeviceMemorySampler
    memory=DeviceMemorySampler();memory.start()
    started=time.perf_counter();env=None;capture=None
    try:
        original_build=gs.Scene.build
        def timed_build(scene,*a,**kw):
            start=time.perf_counter();result=original_build(scene,*a,**kw)
            startup['scene_build_s']=time.perf_counter()-start
            return result
        with patch.object(simulator_module,'GenesisSimulator_PACT',GenesisRSSSPH),patch('legged_gym.utils.terrain.Terrain',MidpointTerrain),patch.object(gs.Scene,'build',timed_build):
            env=EvaluationEnv(cfg,class_to_dict(cfg.sim),'cuda:0',True)
        s=env.simulator
        s.rss_reset_seeds=[e['randomization_seed'] for e in episodes]
        names=[link.name for link in s._robot.links]
        s._feet_indices=[names.index(name) for name in s._feet_names]
        if args.terrain=='flat':
            s._height_samples=torch.zeros(3,3,device=env.device);s._edge_mask=torch.zeros(3,3,device=env.device,dtype=torch.bool)
        else:
            types=torch.tensor([FAMILIES.index(e['terrain_family']) for e in episodes],device=env.device)
            s._terrain_types.copy_(types);s._terrain_levels.zero_();s._env_origins.copy_(s._terrain_origins[0,types])
            tile=torch.tensor([cfg.terrain.terrain_length,cfg.terrain.terrain_width],device=env.device)
            # Tile centers in XY are geometric grid centers, not spawn-origin Z.
            from .rss_terrain import corridor_bounds
            s.assigned_tile_bounds=corridor_bounds(s._env_origins,tile,cfg.terrain.num_rows)
            s.assigned_tile_departed=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
            terrain_spec=args.experiment['terrain']
            metadata['terrain']=dict(rows=cfg.terrain.num_rows,columns=cfg.terrain.num_cols,
                boundary_scope='same-family corridor across all rows; no teleport',slope=terrain_spec['slope_grade'],
                stairs_down=terrain_spec['stairs_down'],stairs_up=terrain_spec['stairs_up'],
                obstacle_height_m=terrain_spec['obstacle_amplitude_m'],rough_amplitude_m=terrain_spec['rough_amplitude_m'],
                generated_heightfield_sha256=__import__('hashlib').sha256(s._terrain.height_field_raw.tobytes()).hexdigest(),
                types=types.cpu().tolist(),origins=s._env_origins.cpu().tolist(),
                tile_bounds=[v.cpu().tolist() for v in s.assigned_tile_bounds])
        s.init_ground_contacts()
        import shutil
        robot_path=Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=root))
        shutil.copyfile(robot_path,output/'robot.urdf')
        metadata['fk_model']=dict(file='robot.urdf',sha256=sha(robot_path),joint_names=list(s._dof_names),foot_names=list(s._feet_names),
            alignment='target FK at pre-substep base pose; compare simultaneous pre-state and next-state foot positions')
        metadata['pinocchio_workers']='disabled; evaluation state refresh and rewards bypass legacy worker path'
        metadata['grf_semantics']=dict(version=2,mode=getattr(cfg.sim.grf,'force_mode','normal_only'),
            source='Genesis native rigid contact_data after constraint solve, on link_b force / on link_a -force',
            filtering='ground link pairs only; robot self/tank/fluid excluded',frame='world',units='N',
            aggregation='sum(force_N * native_dt) / completed_physics_interval_s',
            normal='projection onto actual native contact normal per pair',overflow='numerical-invalid at capacity exhaustion',
            foot_order=list(s._feet_names),processor=class_to_dict(cfg.sim.grf))
        policy=(HardPACTPolicy(env,training,checkpoint,features) if args.approach.startswith('rss_') else
                PositionPolicy(args.approach,env,checkpoint,episodes,args.noise))
        if args.approach in ('br','mule'):
            schema=policy.config.input_schema if args.approach=='br' else policy.config.schema
            if tuple(s._dof_names)!=tuple(schema.joint_order):
                raise ValueError('Native policy joint ordering differs from named simulator mapping')
        env.policy=policy
        # Index by physical control timestamp, never reset count or number of
        # observation calls. All methods use these same canonical sensor draws.
        ticks=round(args.episode_length_s/env.dt)+1
        if not np.isclose(env.dt,manifest['control_dt_s']):raise ValueError('Manifest noise/command timing differs from controller')
        from .rss_scenarios import verify_noise_tape
        with np.load(verify_noise_tape(manifest,args.manifest),allow_pickle=False) as archive:
            canonical=archive['canonical']
            if list(canonical.shape)!=manifest['noise_tape']['shape']:raise ValueError('Noise tape shape mismatch')
            noise_bank=torch.as_tensor(canonical[cohort['episodes']].transpose(1,0,2).copy(),device=env.device)
        index_by_id={e['episode_id']:i for i,e in enumerate(all_episodes)}
        env.sensor_noise_tape=noise_bank[:,[index_by_id.get(e['episode_id'],0) for e in episodes]].clone()
        metadata['sensor_noise_tape_sha256']=__import__('hashlib').sha256(
            noise_bank.cpu().numpy().tobytes()).hexdigest()
        command_bank=torch.tensor([[[e['commands'][min(int(step*env.dt/manifest['commands']['cadence_s']),len(e['commands'])-1)][k]
            for k in ('vx','vy','heading')] for e in all_episodes] for step in range(ticks)],device=env.device)
        slot_indices=torch.tensor([index_by_id.get(e['episode_id'],0) for e in episodes],device=env.device)
        def assign_slots(slots):
            ids=torch.tensor(slots,device=env.device,dtype=torch.long)
            for slot in slots:
                episodes[slot]=queue.slots[slot] or dict(episodes[slot],episode_id=-1)
                s.rss_reset_seeds[slot]=episodes[slot]['randomization_seed']
                slot_indices[slot]=index_by_id.get(episodes[slot]['episode_id'],0)
            env.sensor_noise_tape[:,ids]=noise_bank[:,slot_indices[ids]]
            if args.terrain!='flat':
                types=torch.tensor([FAMILIES.index(episodes[i]['terrain_family']) for i in slots],device=env.device)
                s._terrain_types[ids]=types;s._env_origins[ids]=s._terrain_origins[0,types]
                lower,upper=corridor_bounds(s._env_origins[ids],tile,cfg.terrain.num_rows)
                s.assigned_tile_bounds[0][ids]=lower
                s.assigned_tile_bounds[1][ids]=upper
            return ids
        qp=None
        if features.execution_qp:
            from legged_gym.dynamics import create_go2_dynamics
            from rsl_rl.algorithms.hard_pact_qp import HardPACTQPConfig,HardPACTDifferentiableQP
            qc=replace(HardPACTQPConfig.from_dict(training['algorithm']['hard_pact_qp']),enabled=True,
                qp_update_mode='every_substep',warmup_iterations=0,correction_ramp_enabled=False,
                objective_curriculum_enabled=False,torso_stability_curriculum_enabled=False,
                height_target=cfg.rewards.base_height_target,height_velocity_obs_scale=cfg.normalization.obs_scales.lin_vel)
            def limits(value,width):
                rows=value.reshape(-1,12,width);torch.testing.assert_close(rows,rows[:1].expand_as(rows));return rows[0]
            # Batched Genesis returns (lower[B,J], upper[B,J]); the legacy
            # stacked cache is [B,2,J], not [B,J,2]. Read the named API directly.
            position=limits(torch.stack(s._robot.get_dofs_limit(s._dof_indices),dim=-1),2)
            qp=HardPACTDifferentiableQP(qc,limits(s.torque_limits,1).flatten(),position[:,0],position[:,1],limits(s.dof_vel_limits,1).flatten())
            dynamics=create_go2_dynamics('bard',str(root/training['algorithm'].get('bard_urdf_path','resources/robots/go2/urdf/go2.urdf')),
                device=env.device,batch_capacity=args.num_envs,default_joint_position=s.default_dof_pos.reshape(-1,12)[0])
            env.configure_hard_pact_substep_qp(policy.model,dynamics,qp)
            env._cache_qp_replay_mechanics=False;env._qp_execution_alpha=1.;env.set_hard_pact_qp_enabled(True)
            metadata['effective_qp']=asdict(qc)
        with torch.no_grad():
            # Model construction consumes different amounts of RNG by method;
            # initial physical resampling must not depend on that consumption.
            import random
            random.seed(cohort['seed']);np.random.seed(cohort['seed']);torch.manual_seed(cohort['seed'])
            env.reset_idx(torch.arange(env.num_envs,device=env.device))
            s.post_physics_step()
            # Initial observation has no completed interval. Populate the native
            # zero/invalid disturbance frame, without an unrecorded physics step.
            env._capture_bard_pre_state();env._capture_bard_post_state()
            env._pending_disturbance_transition=env._end_disturbance_interval()
            env.compute_observations()
            if args.smoke_checks and env.num_envs>1:
                owned=[s._robot.get_pos().clone(),s._robot.get_dofs_position(s._dof_indices).clone(),
                       s._liquid.get_particles_pos().clone(),s._liquid.get_particles_vel().clone()]
                # Exercise the same reset/cache refresh as slot reassignment;
                # raw reset_idx alone intentionally clears histories but does
                # not construct the first fresh observation.
                env.restart_slots(torch.tensor([0],device=env.device))
                for before,after in zip(owned,[s._robot.get_pos(),s._robot.get_dofs_position(s._dof_indices),
                        s._liquid.get_particles_pos(),s._liquid.get_particles_vel()]):
                    torch.testing.assert_close(before[1:],after[1:],rtol=0,atol=0)
                metadata['partial_reset_check']='env 0 reset; untouched robot/particle positions and velocities bitwise unchanged'
            for name,spec in passive_properties.items():
                actual=getattr(s._robot,'get_dofs_'+('frictionloss' if name=='friction' else name))(s._dof_indices)
                lo,hi=spec['effective_bounds']
                if getattr(cfg.domain_rand,'randomize_joint_'+name) and not bool(((actual>=lo-1e-6)&(actual<=hi+1e-6)).all()):
                    raise AssertionError(f'Realized joint {name} outside requested bounds')
                spec['readback']=actual.cpu().tolist()
            capture=LiquidImpulseCapture(s)
            metadata['particle_count']=s._liquid.n_particles
            metadata['realized_robot_link_masses_kg']=s._robot.get_links_inertial_mass().cpu().tolist()
            metadata['realized_tank_link_masses_kg']=[entity.get_links_inertial_mass().cpu().tolist()
                for entity,_ in s.liquid_attachment_targets]
            metadata['realized_base_com_offset_world_m']=(
                s._robot.get_links_pos([s._base_link_index],ref='link_com')-
                s._robot.get_links_pos([s._base_link_index],ref='link_origin')).cpu().tolist()
            metadata['actual_mass_kg']=float(capture.mass.sum())
            metadata['particle_rest_volume_l']=float((capture.mass/capture.rho).sum()*1000)
            metadata['particle_density_range_kg_m3']=[float(capture.rho.min()),float(capture.rho.max())]
            metadata['initialization_seconds']=time.perf_counter()-started
            startup.update(getattr(s,'rss_startup_times',{}))
            startup['other_robot_assets_and_rest_validation_s']=startup['assets_build_and_rest_validation_s']-startup['scene_build_s']-startup['liquid_tank_asset_creation_s']
            startup['to_collection_from_process_entry_s']=time.perf_counter()-args.process_entry
            metadata['startup']=startup
            metadata['versions']=dict(torch=torch.__version__,genesis=getattr(gs,'__version__','unknown'))
            import inspect
            metadata['native_solver_source_sha256']={type(obj).__name__:sha(inspect.getfile(type(obj)))
                for obj in (capture.coupler,capture.rigid,capture.sph)}
            metadata['native_impulse_interop']='Genesis ti_to_torch zero-copy views + owned before buffers' if capture.views is not None else 'Genesis ti_to_torch owned-copy fallback'
            atomic_json(output/'metadata.json',metadata)
            telemetry=CohortTelemetry(env,policy,qp,capture,output,args,episodes)
            metadata['terrain_travel']=dict(**args.experiment['recording']['terrain_travel'],
                effective_window_s=telemetry.terrain_travel.duration,
                codes={'unavailable':-1,'stationary':0,'level':1,'ascending':2,'descending':3},
                surface='triangle-interpolated heightfield [x,y], diagonal 00-11; world origin (-border_size,-border_size)',
                displacement='net horizontal displacement between window endpoints; all samples must be valid')
            env.telemetry=telemetry
            env.defer_resets=True
            def owned_reset_state():
                return [s._robot.get_pos().clone(),s._robot.get_quat().clone(),s._robot.get_vel().clone(),s._robot.get_ang().clone(),
                        s._robot.get_dofs_position(s._dof_indices).clone(),s._robot.get_dofs_velocity(s._dof_indices).clone(),
                        torch.stack([entity.get_pos() for entity,_ in s.liquid_attachment_targets],1),
                        s._liquid.get_particles_pos().clone(),s._liquid.get_particles_vel().clone(),
                        s.ground_contacts.total.clone(),s.ground_contacts.normal.clone()]
            initial_reset_state=owned_reset_state() if args.smoke_checks else None
            reset_audits=[]
            frozen={name:value.detach().clone() for name,value in policy.model.named_parameters()}
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
            from .rss_progress import EpisodeProgress
            progress=EpisodeProgress(f'{args.approach} cohort={cohort["cohort_id"]} '
                f'{cohort["requested_fill_volume_l"]:g}L {cohort["material_profile"]}',
                len(all_episodes)-len(args.skip_episode_ids),env.num_envs,ticks-1,env.dt,
                interval=args.progress_interval_s)
            progress.emit(force=True)
            # Worst case all episodes sequential; early failures reuse capacity.
            for step in range((ticks-1)*len(all_episodes)):
                telemetry.start_control(step)
                # Heading targets are exogenous; yaw-rate command depends on actual heading.
                targets=command_bank[env.episode_length_buf.clamp(max=ticks-1),slot_indices]
                q=s.hard_pact_base_quat_xyzw();yaw=torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2))
                env.commands[:,:2]=targets[:,:2]
                env.commands[:,3]=targets[:,2]
                env.commands[:,2]=(.5*torch.remainder(targets[:,2]-yaw+torch.pi,2*torch.pi)-.5*torch.pi).clamp(-1.,1.)
                telemetry.command=env.commands[:,:3].clone()
                telemetry.heading_target=targets[:,2].clone()
                # Refresh command channels only; do not advance observation history twice.
                from .rss_rounds import sync_command_observations
                sync_command_observations(env)
                if args.smoke_checks:
                    torch.testing.assert_close(env.obs_history,torch.cat(list(env.obs_history_deque),-1),rtol=0,atol=0)
                    torch.testing.assert_close(env.obs_history_deque[-1][:,:3],env.obs_buf[:,:3],rtol=0,atol=0)
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();telemetry.action=policy.act(step);end.record()
                telemetry.inference_events.append((begin,end))
                from .rss_outcomes import finite_rows
                telemetry.invalid |= ~finite_rows(telemetry.action,policy.observation)
                # Retain raw invalid outputs and fail this episode. Never pass
                # NaNs into native physics or call it a successful timeout.
                safe_action=torch.where(telemetry.invalid[:,None],torch.zeros_like(telemetry.action),telemetry.action)
                env._rss_observation_tick=step+1
                env.step(safe_action);telemetry.end_control()
                if step==0:
                    torch.cuda.synchronize()
                    startup['first_control_step_including_compilation_s']=time.perf_counter()-started
                finished=telemetry.done.nonzero().flatten().tolist()
                progress.advance([e is not None for e in queue.slots],finished)
                progress.emit(force=progress.completed==progress.total)
                if finished:
                    if args.smoke_checks:
                        # Reset the JUST completed scenario to its saved fresh
                        # state before assigning a different scenario to this slot.
                        ids=torch.tensor(finished,device=env.device,dtype=torch.long)
                        keep=torch.ones(env.num_envs,device=env.device,dtype=torch.bool);keep[ids]=False
                        before_reset=owned_reset_state();history=env.obs_history.clone()
                        env.restart_slots(ids)
                        after_reset=owned_reset_state()
                        for before,after,fresh in zip(before_reset,after_reset,initial_reset_state):
                            torch.testing.assert_close(after[keep],before[keep],rtol=0,atol=0)
                            torch.testing.assert_close(after[ids],fresh[ids],rtol=1e-6,atol=2e-5)
                        torch.testing.assert_close(env.obs_history[keep],history[keep],rtol=0,atol=0)
                        reset_audits.append(dict(control=step,slots=finished,untouched='bitwise equal',fresh_state_atol=2e-5,rtol=1e-6))
                    queue.finish(finished)
                    if not queue.active:break
                    ids=assign_slots(finished)
                    env.restart_slots(ids)
                    telemetry.episode_ids[ids]=torch.tensor([episodes[i]['episode_id'] for i in finished],device=env.device)
                    telemetry.active[ids]=telemetry.episode_ids[ids]>=0
                    if args.smoke_checks:
                        fresh=owned_reset_state()
                        for target,value in zip(initial_reset_state,fresh):target[ids]=value[ids]
            if queue.active:raise RuntimeError('Episode queue did not drain')
            torch.cuda.synchronize();metadata['collection_seconds']=time.perf_counter()-started
            metadata['peak_torch_allocated_bytes']=torch.cuda.max_memory_allocated()
            metadata['peak_torch_reserved_bytes']=torch.cuda.max_memory_reserved()
            metadata['memory_scope']='Torch allocator only; excludes Genesis/native allocations; not total device VRAM'
            metadata['device_memory']=memory.finish()
            metadata['startup']['steady_collection_wall_s']=metadata['collection_seconds']-startup['first_control_step_including_compilation_s']
            metadata['completed_episode_ids']=queue.completed
            metadata['round_reset_audits']=reset_audits
            metadata['command_history_audit']='all three views matched before every inference, including post-rebuild/reassignment' if args.smoke_checks else 'not enabled'
            if qp is not None and len(telemetry.qp_events)!=(step+1)*cfg.control.decimation:
                raise AssertionError('Expected one rollout QP batch per physics step')
            for name,value in policy.model.named_parameters():
                torch.testing.assert_close(value,frozen[name],rtol=0,atol=0)
                if value.grad is not None:raise AssertionError('Frozen evaluation acquired gradients')
            metadata['frozen_parameter_check']='unchanged, no gradients'
            telemetry.finish(metadata)
            print(f'COMPLETE cohort={cohort["cohort_id"]} output={output}',flush=True)
    finally:
        if memory.thread.is_alive():memory.finish()
        if capture is not None:capture.close()
        if env is not None and hasattr(env.simulator,'async_pino_manager'):
            env.simulator.async_pino_manager.shutdown()
        gs.destroy()
