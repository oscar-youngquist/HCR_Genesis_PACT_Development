"""Frozen deployment adapters. No runner, optimizer, critic input or truth routing."""
import torch

class HardPACTPolicy:
    def __init__(self,env,training,checkpoint,features):
        from rsl_rl.modules.actor_critic_hard_pact import ActorCritic_HardPACT
        from legged_gym.envs.go2.go2_hard_pact.deployment import calculate_physics_head_gains
        from rsl_rl.modules.hard_pact_physics import GRFSwingConfig
        p=training['policy'];g=calculate_physics_head_gains(env.cfg)
        self.model=ActorCritic_HardPACT(env.num_obs,env.num_privileged_obs*env.num_crit_obs_stack,
            env.num_actions,p['actor_layers'],p['critic_layers'],env.num_obs*env.num_obs_hist,
            p['cenet_enc_latent_dim'],p['cenet_velo_dim'],p['cenet_enc_layers'],p['activation'],p['init_noise_std'],
            cenet_explicit_head_layers=p.get("cenet_explicit_head_layers"), cenet_explicit_layers=p['cenet_explicit_layers'],grf_decoder_layers=p['grf_decoder_layers'],
            wrench_decoder_layers=p['wrench_decoder_layers'],grf_scale_n=g.grf_scale_n,
            wrench_scale=g.wrench_scale_n_nm,wrench_qp_clip=g.wrench_qp_clip_n_nm,
            contact_epsilon=p['contact_epsilon'],ablation_features=features,
            grf_swing=GRFSwingConfig.from_task(env.cfg),
            height_label_mode=getattr(env.cfg.deployment_physics,'height_label_mode','uniform'),
            height_label_sigma_m=getattr(env.cfg.deployment_physics,'height_label_sigma_m',.20)).to(env.device)
        self.model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        self.model.eval().requires_grad_(False);self.env=env
        self._pre_sim_step = env._pre_sim_step
        env._pre_sim_step = self._prepare_shadow_predictions

    def act(self,step):
        obs,hist,*_=self.env.get_observations()
        self.observation=obs.detach();action=self.model.act_inference(obs,hist)
        return action

    def _prepare_shadow_predictions(self, actions):
        # Run after delay selection and k=0 nominal construction, once per
        # control interval. Do not peek at the completed interval's labels.
        selected = self._pre_sim_step(actions)
        if not self.env._hard_pact_rollout_qp_enabled and self.model.cenet_z is not None:
            packet = self.env._pending_action_replay_transition
            torque = packet['previous_executed_torque']
            heads = self.model.physics_estimator
            latent, explicit = self.model.cenet_z, self.model.cenet_torso_velo
            self.shadow_predictions = dict(explicit=explicit.detach(), torque=torque,
                grf=heads.grf_to_physical(heads.predict_grf(
                    latent, explicit, torque, packet['nominal_torque'])).reshape(-1,4,3),
                wrench=heads.wrench_to_physical(heads.predict_wrench(latent,explicit,torque)))
        return selected

    def reset(self,ids):pass  # The owning HardPACT environment resets its histories.

class PositionPolicy:
    """BR student / MULE saved adaptive composition on a shared physical scene.

    Native 45-D inputs are built from named physical quantities, not sliced
    from the HardPACT observation. Clean liquid truth never enters this path.
    """
    def __init__(self,kind,env,checkpoint,episodes,noise):
        self.kind,self.env=kind,env;alg=checkpoint['algorithm']
        if kind=='br':
            from rsl_rl.beyond_robustness_config import BeyondRobustnessConfig
            from rsl_rl.modules.actor_critic_beyond_robustness import ActorCriticBeyondRobustness
            self.config=BeyondRobustnessConfig(**alg['config'])
            self.model=ActorCriticBeyondRobustness(self.config).to(env.device)
            if 'input_contract' in alg and alg['input_contract']!=self.model.input_contract():
                raise ValueError('BR checkpoint input semantics do not match its resolved configuration')
            self.model.load_state_dict(alg['model_state_dict'],strict=True)
            self.model.load_estimator.register_forward_hook(self._capture_load)
            length=self.config.history_length
        else:
            from legged_gym.envs.go2.go2_mule.go2_mule_config import Go2MULECfgPPO
            from rsl_rl.modules.actor_critic_mule import ActorCriticMULE
            self.config=Go2MULECfgPPO(**alg['config'])
            self.model=ActorCriticMULE(self.config).to(env.device)
            self.model.load_state_dict(alg['model'],strict=True) # includes saved phase/alpha
            if self.model.phase!=alg['phase']:raise ValueError('MULE saved phase disagreement')
            length=self.config.schema.history_length
            if (env.cfg.control.action_scale!=self.config.action_scale or
                    env.cfg.normalization.clip_actions!=self.config.clip_actions):
                raise ValueError('MULE saved action scaling/clipping differs from physical controller')
        self.model.eval().requires_grad_(False)
        n=env.num_envs;self.history=torch.zeros(n,length,45,device=env.device)
        self.history_valid=torch.zeros(n,length,device=env.device,dtype=torch.bool)
        self.adaptive_history=torch.zeros(n,length,57,device=env.device)
        self.previous=torch.zeros(n,12,device=env.device)
        self.generators=[torch.Generator(device=env.device).manual_seed(e['noise_seed']) for e in episodes]
        self.noise=noise;self.nominal=self.previous.clone();self.adaptive=self.previous.clone()

    def _capture_load(self,module,inputs,output):
        self.load_prediction=output.detach().clone()

    def reset(self,ids):
        for value in (self.history,self.history_valid,self.adaptive_history,self.previous):value[ids]=0

    def act(self,step):
        from legged_gym.utils.math_utils import quat_rotate_inverse
        s=self.env.simulator;q=s.hard_pact_base_quat_xyzw();j,v=s.hard_pact_joint_state()
        physical=dict(angular_velocity_B=quat_rotate_inverse(q,s._robot.get_ang()),
            gravity_B=quat_rotate_inverse(q,s._global_gravity),command_B=self.env.commands[:,:3],
            joint_position=j,joint_velocity=v,previous_action=self.previous)
        values=list(physical.values())
        clean=(self.config.input_schema.pack('observations',physical) if self.kind=='br'
               else self.config.schema.pack('actor',physical))
        amp=clean.new_zeros(45);ns=self.env.cfg.noise.noise_scales;level=self.env.cfg.noise.noise_level
        for sl,name in ((slice(0,3),'ang_vel'),(slice(3,6),'gravity'),(slice(9,21),'dof_pos'),(slice(21,33),'dof_vel')):
            amp[sl]=getattr(ns,name)*level
        if self.kind=='mule':
            sch=self.config.schema;amp[:3]*=sch.angular_velocity_scale;amp[9:21]*=sch.joint_position_scale;amp[21:33]*=sch.joint_velocity_scale
        if self.noise:
            tape=getattr(self.env,'sensor_noise_tape',None)
            noise=((self.env.rss_noise() if hasattr(self.env,'rss_noise') else tape[step]) if tape is not None else
                torch.stack([torch.rand(45,device=clean.device,generator=g)*2-1 for g in self.generators]))
            clean=clean+noise*amp
        bound=self.config.input_schema.actor_clip if self.kind=='br' else sch.clip_observations
        clean=clean.clamp(-bound,bound)
        self.observation=clean
        self.history[:,:-1]=self.history[:,1:].clone();self.history[:,-1]=clean
        self.history_valid[:,:-1]=self.history_valid[:,1:].clone();self.history_valid[:,-1]=True
        if self.kind=='br':
            action=self.model.act_inference(clean,self.history.flatten(1),self.history_valid)
            self.nominal=action;self.adaptive=torch.zeros_like(action)
        else:
            from legged_gym.envs.go2.go2_mule.mule_schema import estimate_foot_forces
            matrices=[]
            for foot,link in enumerate(s._feet_indices):
                jac=s._robot.get_jacobian(s._robot.links[link])[:,:3,s._dof_indices[3*foot:3*foot+3]]
                jb=quat_rotate_inverse(q[:,None,:].expand(-1,3,-1).reshape(-1,4),jac.transpose(1,2).reshape(-1,3)).reshape(-1,3,3).transpose(1,2)
                matrices.append(jb)
            proxy=estimate_foot_forces(s.hard_pact_executed_torque(),torch.stack(matrices,1))
            self.adaptive_history[:,:-1]=self.adaptive_history[:,1:].clone()
            self.adaptive_history[:,-1]=torch.cat((clean,proxy.force_b.flatten(1)*sch.force_scale),-1)
            sample=self.model.inference(clean,self.history.flatten(1),self.adaptive_history.flatten(1))
            self.velocity_prediction=sample.context.velocity_b.detach().clone()
            self.nominal,self.adaptive=sample.nominal_raw,sample.adaptive_raw
            cmd=self.model.compose_actions(self.nominal,self.adaptive,s.default_dof_pos.reshape(-1,12)[0])
            action=cmd.combined_clipped
        self.previous=action.clamp(-self.env.cfg.normalization.clip_actions,self.env.cfg.normalization.clip_actions).detach()
        return self.previous
