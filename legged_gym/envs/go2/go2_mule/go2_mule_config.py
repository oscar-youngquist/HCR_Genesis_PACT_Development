"""Selective experimental inheritance; MULE architecture/losses are independent.

Go2 MULE's environment and learning configurations live together here.
Resolving configuration does not construct a simulator or register a task.
See docs/mule_stage1.rst for source evidence and explicit reproduction choices.
"""
from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import ClassVar
import math
from .mule_schema import MULESchema

PHASES = ('nominal_only', 'joint_adaptation')
SHARED_OPTIMIZATION = ('learning_rate', 'auxiliary_learning_rate', 'num_learning_epochs',
    'num_mini_batches', 'clip_param', 'gamma', 'lam', 'value_loss_coef', 'entropy_coef',
    'max_grad_norm', 'use_clipped_value_loss', 'schedule', 'desired_kl',
    'use_adaptive_entropy', 'adaptive_ent_bounds', 'adaptive_ent_lin_threshold',
    'adaptive_ent_ang_threshold', 'adaptive_ent_ter_threshold', 'adaptive_ent_softmax_temp')


def get(obj, key):
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


@dataclass(frozen=True)
class Go2MULECfgPPO:
    # Production inherits HardPACT for shared settings. Only names listed here
    # replace inherited values with the defaults declared below. CLI overrides win.
    # Method-owned fields (e.g. student budget / adaptive ramp) need no entry.
    hardpact_override_fields: ClassVar[tuple[str, ...]] = ()

    schema: MULESchema = field(default_factory=MULESchema)
    optimization_phase: str = 'nominal_only'
    latent_dim: int = 32
    beta: float = 0.001  # Reproduction choice, NOT copied from HardPACT's VAE schedule.
    logvar_bounds: tuple = (-10., 10.)  # Numerical safeguard; explicit assumption.
    action_scale: float = .25
    clip_actions: float = 100.
    init_noise_std: tuple = (1.,)*12
    min_noise_std: tuple = (.01,)*12
    max_noise_std: tuple = (2.,)*12
    adaptive_init_noise_std: tuple = (.10,)*12
    adaptive_min_noise_std: tuple = (.02,)*12
    adaptive_max_noise_std: tuple = (.30,)*12
    nominal_warmup_iterations: int = 7000
    adaptive_ramp_iterations: int = 1000
    learning_rate: float = 3e-4
    auxiliary_learning_rate: float = 2e-4
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    auxiliary_epochs: int = 5
    num_steps_per_env: int = 24
    num_envs: int = 4096
    control_dt: float = .02
    clip_param: float = .2
    gamma: float = .99
    lam: float = .95
    value_loss_coef: float = 1.
    entropy_coef: float = .01
    max_grad_norm: float = 1.
    use_clipped_value_loss: bool = True
    schedule: str = 'adaptive'
    desired_kl: float = .01
    use_adaptive_entropy: bool = True
    adaptive_ent_bounds: tuple = (.005, .01)
    adaptive_ent_lin_threshold: float = .75
    adaptive_ent_ang_threshold: float = .35
    adaptive_ent_ter_threshold: float = 6.
    adaptive_ent_softmax_temp: float = 2.
    seed: int = 1
    max_iterations: int = 16000
    save_interval: int = 500

    def __post_init__(self):
        if isinstance(self.schema, dict): object.__setattr__(self, 'schema', MULESchema(**self.schema))
        if self.optimization_phase not in PHASES: raise ValueError('Unknown MULE optimization phase')
        if isinstance(self.latent_dim, bool) or not isinstance(self.latent_dim, int) or self.latent_dim < 1:
            raise ValueError('latent_dim must be a positive integer')
        for name in ('init_noise_std', 'min_noise_std', 'max_noise_std', 'adaptive_init_noise_std','adaptive_min_noise_std','adaptive_max_noise_std'):
            x = getattr(self, name)
            x = (float(x),)*12 if isinstance(x, (float, int)) else tuple(x)
            if len(x) != 12 or not all(math.isfinite(v) and v > 0 for v in x):
                raise ValueError(f'{name} requires 12 positive values or a scalar')
            object.__setattr__(self, name, x)
        if any(not lo <= init <= hi for lo, init, hi in zip(self.min_noise_std, self.init_noise_std, self.max_noise_std)):
            raise ValueError('Exploration must satisfy min <= initial <= max')
        if any(not lo<=init<=hi for lo,init,hi in zip(self.adaptive_min_noise_std,self.adaptive_init_noise_std,self.adaptive_max_noise_std)):
            raise ValueError('Adaptive exploration must satisfy min <= initial <= max')
        for key in ('nominal_warmup_iterations','adaptive_ramp_iterations'):
            if not isinstance(getattr(self,key),int) or getattr(self,key)<0: raise ValueError('Invalid '+key)
        for key in ('action_scale', 'clip_actions', 'learning_rate', 'auxiliary_learning_rate', 'control_dt'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0: raise ValueError(f'Invalid {key}')
        if not math.isfinite(self.beta) or self.beta < 0: raise ValueError('beta must be nonnegative')
        object.__setattr__(self, 'logvar_bounds', tuple(self.logvar_bounds))
        object.__setattr__(self, 'adaptive_ent_bounds', tuple(self.adaptive_ent_bounds))
        if len(self.logvar_bounds) != 2 or not all(math.isfinite(x) for x in self.logvar_bounds) or self.logvar_bounds[0] >= self.logvar_bounds[1]:
            raise ValueError('Invalid logvar bounds')
        for key in ('num_learning_epochs', 'num_mini_batches', 'auxiliary_epochs', 'num_steps_per_env', 'num_envs'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1: raise ValueError(f'Invalid {key}')
        for key in ('gamma', 'lam'):
            if not math.isfinite(getattr(self, key)) or not 0 <= getattr(self, key) <= 1: raise ValueError(f'Invalid {key}')
        for key in ('clip_param', 'max_grad_norm', 'desired_kl', 'adaptive_ent_softmax_temp'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0: raise ValueError(f'Invalid {key}')
        for key in ('value_loss_coef', 'entropy_coef', 'adaptive_ent_lin_threshold',
                    'adaptive_ent_ang_threshold', 'adaptive_ent_ter_threshold'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0: raise ValueError(f'Invalid {key}')
        if self.schedule not in ('fixed', 'adaptive'): raise ValueError('Unknown learning-rate schedule')
        if (len(self.adaptive_ent_bounds) != 2 or not all(math.isfinite(x) for x in self.adaptive_ent_bounds)
                or not 0 <= self.adaptive_ent_bounds[0] <= self.adaptive_ent_bounds[1]):
            raise ValueError('Invalid entropy bounds')
        for key in ('seed', 'max_iterations', 'save_interval'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < (1 if key == 'save_interval' else 0):
                raise ValueError(f'Invalid {key}')
        if self.num_mini_batches > self.num_envs * self.num_steps_per_env:
            raise ValueError('More minibatches than rollout rows')

    @classmethod
    def file_training_overrides(cls):
        """Explicit opt-ins only; never treat all diagnostic defaults as overrides."""
        declared={f.name:f for f in fields(cls)}
        result={}
        for name in cls.hardpact_override_fields:
            if name not in declared or declared[name].default is MISSING:
                raise ValueError('Invalid HardPACT override field: '+str(name))
            result[name]=deepcopy(getattr(cls,name))
        return result

    @classmethod
    def from_shared(cls, env_cfg, train_cfg, **overrides):
        env, terrain, control = (get(env_cfg, k) for k in ('env', 'terrain', 'control'))
        alg, policy, runner = (get(train_cfg, k) for k in ('algorithm', 'policy', 'runner'))
        normal = get(env_cfg, 'normalization'); scales = get(normal, 'obs_scales')
        heights = get(terrain, 'measure_heights')
        schema = MULESchema(history_length=get(env, 'num_obs_hist'),
            clip_observations=get(normal, 'clip_observations'),
            terrain_points_x=get(terrain, 'measured_points_x') if heights else (),
            terrain_points_y=get(terrain, 'measured_points_y') if heights else (),
            joint_order=get(get(env_cfg, 'asset'), 'dof_names'),
            angular_velocity_scale=get(scales, 'ang_vel'), linear_velocity_scale=get(scales, 'lin_vel'),
            joint_position_scale=get(scales, 'dof_pos'), joint_velocity_scale=get(scales, 'dof_vel'),
            terrain_height_scale=get(scales, 'height_measurements'))
        values = {k: deepcopy(get(alg, k)) for k in SHARED_OPTIMIZATION}
        values.update(schema=schema, num_envs=get(env, 'num_envs'), action_scale=get(control, 'action_scale'),
            clip_actions=get(normal, 'clip_actions'), control_dt=get(control, 'dt'),
            num_steps_per_env=get(runner, 'num_steps_per_env'), auxiliary_epochs=get(alg, 'num_learning_epochs'),
            seed=get(train_cfg, 'seed'), max_iterations=get(runner, 'max_iterations'), save_interval=get(runner, 'save_interval'))
        for key in ('init_noise_std', 'min_noise_std', 'max_noise_std'):
            x = deepcopy(get(policy, key))
            if isinstance(x, (tuple, list)):
                if len(x) not in (12, 24): raise ValueError(f'{key}: expected 12 position or 24 coupled channels')
                x = tuple(x[:12])
            values[key] = x
        # MULE introduction timing is independent of the shared disturbance warmup.
        values.update(cls.file_training_overrides())
        values.update(overrides)
        return cls(**values)

    def resolved(self): return asdict(self)

    def contract(self):
        result = {k: self.resolved()[k] for k in ('schema', 'latent_dim', 'logvar_bounds',
            'action_scale', 'clip_actions', 'min_noise_std', 'max_noise_std',
            'adaptive_init_noise_std','adaptive_min_noise_std','adaptive_max_noise_std','adaptive_ramp_iterations','nominal_warmup_iterations')}
        return dict(version=3, config=result, adaptive_composition="nominal_raw + alpha * adaptive_raw; clip then scale", adaptive_initial_mean="last two linear layers: normal std=0.001 weights, zero biases", schema=self.schema.contract(),
                    actor_critic_widths=(512,256,128), encoder_widths=(128,64), decoder_widths=(64,128),
                    activation='ELU', decoder_input='estimated velocity_B * linear_velocity_scale, sampled z',
                    routing='auxiliary-only context; detached shared rollout context for both actors')

    def learning_contract(self):
        """Only budget/save interval and runner log location may change on resume.

        Initial phase is not a resume override: the saved phase wins. Changing
        phase requires the runner's explicit clean-boundary transition API.
        """
        return {k: v for k, v in self.resolved().items()
                if k not in ('optimization_phase', 'max_iterations', 'save_interval')}

    def accepts_model_contract(self, contract):
        if not isinstance(contract, dict): return False
        contract = dict(contract)
        # Initialization metadata does not change the semantics of saved weights.
        if contract.get('adaptive_initial_mean') == 'zero final layer':
            contract['adaptive_initial_mean'] = self.contract()['adaptive_initial_mean']
        return contract == self.contract()



@dataclass(frozen=True)
class Go2MULECfg:
    schema: MULESchema
    num_envs: int
    control_dt: float
    decimation: int
    action_scale: float
    clip_actions: float
    standing_position: tuple

    @property
    def num_observations(self): return self.schema.observation_dim
    @property
    def num_actions(self): return 12
    @property
    def num_privileged_obs(self): return self.schema.critic_dim

    def __post_init__(self):
        if not isinstance(self.decimation,int) or self.decimation<1: raise ValueError('Invalid decimation')
        if len(self.standing_position)!=12 or not all(math.isfinite(x) for x in self.standing_position):
            raise ValueError('Expected twelve finite named standing joint positions')


def resolve_go2_mule_configs(env_cfg=None, train_cfg=None, **learning_overrides):
    """Owned learning contracts; use resolve_go2_mule for physical settings."""
    if (env_cfg is None)!=(train_cfg is None): raise ValueError('Supply both shared configs or neither')
    if env_cfg is None:
        from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs
        E,T=make_hard_pact_backend_configs('isaaclab'); env_cfg,train_cfg=E(),T()
    training=Go2MULECfgPPO.from_shared(env_cfg,train_cfg,**learning_overrides)
    angles=get(get(env_cfg,'init_state'),'default_joint_angles')
    environment=Go2MULECfg(training.schema, training.num_envs, training.control_dt,
        get(get(env_cfg,'control'),'decimation'), training.action_scale, training.clip_actions,
        tuple(angles[name] for name in training.schema.joint_order))
    return environment,training


@dataclass
class ResolvedGo2MULE:
    environment: Go2MULECfg
    training: Go2MULECfgPPO
    shared: object
    payload: object
    manifest: dict

    @property
    def sim_params(self):
        from rsl_rl.beyond_robustness_config import settings_dict
        return settings_dict(self.shared.sim)


def resolve_go2_mule(env_cfg=None, train_cfg=None, *, environment_overrides=None,
                     training_overrides=None, payload_overrides=None, reward_overrides=None,
                     curriculum_overrides=None):
    """Owned physical/reward/curriculum factory for the resolved MULE task.

    Only generic owned-settings conversion is reused from BR, not its factory,
    observation schema, payload ranges or learning/reward configuration.
    """
    from types import SimpleNamespace
    from rsl_rl.beyond_robustness_config import _owned_settings, settings_dict
    from .rolling_payload import RollingPayloadConfig
    from .mule_rewards import PARAMETERS, resolve_reward_spec
    if (env_cfg is None)!=(train_cfg is None): raise ValueError('Supply both shared configs or neither')
    if env_cfg is None:
        from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_hard_pact_backend_configs
        E,T=make_hard_pact_backend_configs('isaaclab'); env_cfg,train_cfg=E(),T()
    # Own the complete live terrain section, including initial difficulty and
    # type proportions. The simulator uses HardPACT's inherited origin sampler;
    # do not replace these with nominal-stage/payload-specific terrain defaults.
    sections=('terrain','commands','init_state','normalization','noise','domain_rand',
              'termination','asset','sim','viewer','sensor')
    cfg=SimpleNamespace(**{k:_owned_settings(get(env_cfg,k)) for k in sections})
    # Four moving bodies per robot require more broadphase bookkeeping. This
    # is allocator capacity only, not a change to contact/solver tolerances.
    cfg.sim.physx.gpu_found_lost_pairs_capacity=getattr(cfg.sim.physx,'gpu_found_lost_pairs_capacity',2**21)
    allow=dict(env=('num_envs','num_obs_hist','episode_length_s','env_spacing','fail_to_terminal_time_s',
                   'send_timeouts','lateral_push_only','debug','debug_viz'),
        control=('stiffness','damping','action_scale','dt','decimation'),
        rewards=('soft_dof_pos_limit','soft_dof_vel_limit','soft_torque_limit',
                 'edge_clearance_forward_cells','edge_clearance_lateral_cells','feet_edge_threshold'))
    for group,names in allow.items():
        setattr(cfg,group,SimpleNamespace(**{k:deepcopy(get(get(env_cfg,group),k)) for k in names}))
    for key in PARAMETERS:
        setattr(cfg.rewards,key,deepcopy(get(get(env_cfg,'rewards'),key)))
    cfg.mule=SimpleNamespace(follow_disturbance_curriculum=True,auto_joint_adaptation=True,nominal_push_scale=.01,adaptive_blend_severity=.20)
    for key,value in (curriculum_overrides or {}).items():
        if not hasattr(cfg.mule,key): raise ValueError('Unknown MULE curriculum setting: '+key)
        setattr(cfg.mule,key,value)
    if (not isinstance(cfg.mule.follow_disturbance_curriculum,bool) or not isinstance(cfg.mule.auto_joint_adaptation,bool)
            or not math.isfinite(cfg.mule.nominal_push_scale) or not 0<=cfg.mule.nominal_push_scale<=1
            or not math.isfinite(cfg.mule.adaptive_blend_severity) or not 0<=cfg.mule.adaptive_blend_severity<=1):
        raise ValueError('Invalid MULE curriculum settings')
    cfg.seed=int((training_overrides or {}).get('seed',
        Go2MULECfgPPO.file_training_overrides().get('seed',get(train_cfg,'seed'))))
    cfg.env.num_actions=12; cfg.env.num_observations=45
    cfg.control.control_type='P'; cfg.control.use_tradeoff_curriculum=False; cfg.control.randomize_pact_weights=False
    cfg.sensor.add_depth=False
    # MULE-specific nominal gains; explicit runtime environment overrides win.
    cfg.control.stiffness = {'joint': 20.0}
    cfg.control.damping = {'joint': 0.5}
    overrides=deepcopy(environment_overrides or {})
    for path,value in overrides.items():
        parts=path.split('.'); node=cfg
        for part in parts[:-1]: node=getattr(node,part)
        if not hasattr(node,parts[-1]): raise ValueError('Unknown MULE environment setting: '+path)
        setattr(node,parts[-1],_owned_settings(value))
    if overrides.get('domain_rand.persistent_disturbance',False):
        raise ValueError('MULE rolling stage uses real payloads, not persistent torso wrenches')
    cfg.domain_rand.persistent_disturbance=False
    cfg.domain_rand.disturbance_sequence_enabled=False  # MULE supplies adaptive-ramp completion to the shared neutral gate.
    if 'sim.physx.gpu_found_lost_pairs_capacity' not in overrides:
        cfg.sim.physx.gpu_found_lost_pairs_capacity=max(cfg.sim.physx.gpu_found_lost_pairs_capacity,
            1 << max(0,(1024*cfg.env.num_envs-1).bit_length()))
    if not isinstance(cfg.sim.physx.gpu_found_lost_pairs_capacity,int) or cfg.sim.physx.gpu_found_lost_pairs_capacity<1:
        raise ValueError('Positive integer broadphase capacity required')
    cfg.sim.physx.gpu_total_aggregate_pairs_capacity=getattr(cfg.sim.physx,'gpu_total_aggregate_pairs_capacity',2**22)
    if cfg.control.control_type!='P' or cfg.env.num_actions!=12 or cfg.env.num_observations!=45 or cfg.sensor.add_depth:
        raise ValueError('MULE requires native 45-D proprioception and 12-D position PD')
    if not isinstance(cfg.control.decimation,int) or cfg.control.decimation<1 or not math.isfinite(cfg.control.dt) or cfg.control.dt<=0:
        raise ValueError('Invalid physics/control timing')
    dt=cfg.control.dt/cfg.control.decimation
    if 'sim.dt' in overrides and not math.isclose(cfg.sim.dt,dt): raise ValueError('Mismatched physics dt')
    cfg.sim.dt=dt; cfg.terrain.num_subterrains=cfg.terrain.num_rows*cfg.terrain.num_cols
    for gains in (cfg.control.stiffness,cfg.control.damping):
        if any(not math.isfinite(v) or v<0 for v in gains.values()) or any(not any(k in j for k in gains) for j in cfg.asset.dof_names):
            raise ValueError('Named PD gains must cover all joints')
    for v in (cfg.env.episode_length_s,cfg.commands.resampling_time):
        if not math.isfinite(v) or v<=0: raise ValueError('Positive episode/command periods required')
    delay=cfg.domain_rand.ctrl_delay_step_range
    if len(delay)!=2 or any(not isinstance(v,int) or v<0 for v in delay) or delay[1]<delay[0]: raise ValueError('Invalid control delay')
    environment,training=resolve_go2_mule_configs(cfg,train_cfg,**(training_overrides or {}))
    if training.num_envs!=cfg.env.num_envs or training.schema.history_length!=cfg.env.num_obs_hist:
        raise ValueError('Set environment sizing/history through environment_overrides')
    if training.schema.clip_observations!=cfg.normalization.clip_observations:
        raise ValueError('Observation clipping must match shared normalization.clip_observations')
    if tuple(cfg.asset.foot_name)!=tuple(f'{f}_foot' for f in ('FR','FL','RR','RL')):
        raise ValueError('Canonical named feet required')
    payload=RollingPayloadConfig(**{'seed':cfg.seed,**(payload_overrides or {})})
    if payload.seed!=cfg.seed: raise ValueError('Payload seed must match run seed')
    cfg.mule_reward=resolve_reward_spec(get(env_cfg,'rewards'),cfg.control.dt,reward_overrides)
    from rsl_rl.utils.curriculum_evidence import ReadinessSurvivalGate
    gate=ReadinessSurvivalGate(cfg.domain_rand)  # Validate before simulator construction.
    return ResolvedGo2MULE(environment,training,cfg,payload,dict(version=2,
        inherited_sections=sections,inherited_fields=allow,shared=settings_dict(cfg),
        source='live Go2 HardPACT Isaac Lab physical/optimization settings only',
        training_precedence=['HardPACT','method file explicit overrides','runtime overrides'],
        file_training_overrides=Go2MULECfgPPO.file_training_overrides(),
        file_control_overrides={'stiffness': {'joint': 20.0}, 'damping': {'joint': 0.5}},
        overrides=dict(environment=overrides,training=training_overrides or {},payload=payload_overrides or {},
            rewards=reward_overrides or {},curriculum=curriculum_overrides or {}),
        reward=deepcopy(cfg.mule_reward),
        adaptive_introduction=dict(version=1,warmup_iterations=training.nominal_warmup_iterations,
            ramp_iterations=training.adaptive_ramp_iterations,schedule='0.5*(1-cos(pi*completed_ramp_updates/duration))',
            blend_disturbance_severity=cfg.mule.adaptive_blend_severity,
            hold='raise to blend severity at introduction (never lower); hold through ramp and settling; eligible reset sampling'),
        performance_gate=dict(implementation='rsl_rl.utils.curriculum_evidence.ReadinessSurvivalGate',
            readiness='adaptive ramp completion; independent of payload activation and QP',
            settling_iterations=gate.settling,window_iterations=gate.window,min_env_seconds=gate.min_exposure,
            tracking_floor=gate.min_tracking,tracking_recovery_ratio=gate.tracking_ratio,
            survival_ratio=gate.failure_ratio,failure_allowance_per_env_second=gate.failure_allowance),
        method='MULE native context/dual PPO; shared disturbance clock drives reset-boundary rolling payloads'))
