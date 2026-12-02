"""Frozen, batched liquid load. Quaternions at this boundary are XYZW.

The prediction for the current observed endpoint is applied by zero-order hold
on the following physics interval. There is no lookahead to its endpoint.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch


@dataclass
class LiquidConfig:
    bundle_path: str = 'container_exports/go2_hardpact_finetune_tcn_bundle'
    tcn_warmup_seconds: float = .75
    fade_seconds: float = .15
    warmup_iterations: int = 500
    ramp_iterations: int = 3000
    total_iterations: int = 8000
    warmup_gain: float = .1
    minimum_mass_kg: float = 2.
    maximum_mass_kg: float = 8.
    mass_increment_kg: float = 1.
    mass_step_iterations: int = 500

    def validate(self):
        if not .5 <= self.tcn_warmup_seconds <= 1. or self.fade_seconds < 0:
            raise ValueError('Episode TCN warmup must be 0.5–1.0 seconds; fade must be nonnegative')
        if not 0 <= self.warmup_gain <= 1 or self.warmup_iterations < 0 or self.ramp_iterations <= 0:
            raise ValueError('Invalid liquid gain/iteration schedule')
        if self.total_iterations < self.warmup_iterations+self.ramp_iterations or self.mass_step_iterations <= 0:
            raise ValueError('Liquid total must cover warmup and ramp')
        if not 0 < self.minimum_mass_kg < self.maximum_mass_kg or self.mass_increment_kg <= 0:
            raise ValueError('Invalid mass bounds')
        if math.ceil((self.maximum_mass_kg-self.minimum_mass_kg)/self.mass_increment_kg)*self.mass_step_iterations > self.ramp_iterations:
            raise ValueError('Mass staircase must reach its maximum by the end of the ramp')
        if not all(math.isfinite(x) for x in asdict(self).values() if isinstance(x,(int,float))):
            raise ValueError('Nonfinite liquid configuration')


def rotate(q, v):
    uv = torch.cross(q[..., :3], v, dim=-1)
    return v + 2*(q[..., 3:]*uv + torch.cross(q[..., :3], uv, dim=-1))


def inverse_rotate(q, v):
    return rotate(torch.cat((-q[..., :3],q[..., 3:]),-1),v)


def wrench_to_world(q, wrench):
    # Force and explicit moment are both already about the BASE ORIGIN.
    return torch.cat((rotate(q,wrench[:,:3]),rotate(q,wrench[:,3:6])), -1)


def curriculum(config, iteration, supported_minimum):
    i = max(0, int(iteration))
    ramp = max(0, i-config.warmup_iterations)
    fraction = min(1., ramp/config.ramp_iterations)
    cap = min(config.maximum_mass_kg, config.minimum_mass_kg +
              (ramp//config.mass_step_iterations)*config.mass_increment_kg)
    return dict(phase='warmup' if i < config.warmup_iterations else
                'loading' if ramp < config.ramp_iterations else 'settling',
                local_iteration=i, gain=config.warmup_gain+(1-config.warmup_gain)*fraction,
                mass_cap_kg=max(supported_minimum, cap))


def remaining_liquid_iterations(config, next_iteration, origin_iteration):
    """Absolute next-update counter, not the last collected schedule snapshot."""
    if next_iteration < origin_iteration:
        raise ValueError('Liquid origin is after the next training update')
    return max(0, config.total_iterations - (next_iteration-origin_iteration))


@torch.inference_mode()
def initialize_liquid_episode_ages(env, enabled=True):
    """Stagger fresh-physics timeouts once; never age the TCN's real history.

    Called after checkpoint restoration/reset, before collection. The shared
    runner deliberately skips random ages on full-state loads, so liquid's
    fresh-physics entrypoint opts in here without changing resume globally.
    This is startup policy, not restorable PhysX/episode state.
    """
    if hasattr(env, '_liquid_episode_startup'):
        return dict(env._liquid_episode_startup)
    maximum = int(env.max_episode_length)
    if maximum <= 0:
        raise ValueError('Liquid episode length must be positive')
    if enabled:
        env.episode_length_buf.copy_(torch.randint_like(env.episode_length_buf, high=maximum))
    report = dict(randomized_initial_episode_age=bool(enabled),
                  timeout_age_range_steps=[0, maximum-1] if enabled else [0, 0],
                  tcn_age='fresh real physics steps; independent of timeout age',
                  tcn_warmup_seconds=env.liquid.config.tcn_warmup_seconds,
                  tcn_fade_seconds=env.liquid.config.fade_seconds)
    env._liquid_episode_startup = report
    return dict(report)


def assert_full_liquid_qp(schedule, iteration, physics_dt, decimation):
    """Fail closed; preserve restored schedules instead of silently replacing them.

    RSS ablations do not call this full-method assertion. No sampling/RNG or
    solver call is needed; begin() is the production iteration snapshot API.
    """
    from rsl_rl.algorithms.hard_pact_qp_curriculum import extra_intervention_strength
    cfg, alpha = schedule.begin(iteration)
    if decimation != 4 or abs(physics_dt-.005) > 1e-10:
        raise ValueError('Full liquid finetuning requires four 5 ms physics substeps')
    if not cfg.enabled or iteration < cfg.warmup_iterations or alpha != 1.:
        raise ValueError('Full liquid finetuning requires active QP with execution alpha=1')
    if cfg.qp_update_mode == 'curriculum_substeps':
        probabilities = schedule.intervention.begin(iteration)
        extra = extra_intervention_strength(cfg, schedule.intervention.snapshot_progress)
        if tuple(probabilities) != (0., 0., 1.) or extra != 1.:
            raise ValueError('Full liquid transfer requires completed intervention/strength ramps')
    elif cfg.qp_update_mode == 'every_substep':
        probabilities, extra = (0., 0., 1.), 1.
    else:
        raise ValueError('Full liquid transfer requires four solves per control interval')
    return dict(mode=cfg.qp_update_mode, solves_per_interval=4,
                baseline_alpha=alpha, additional_alpha=alpha*extra,
                probabilities=list(probabilities), override=None)


def validate_properties(bank):
    if bank.ndim != 2 or bank.shape[1] != 24 or not np.isfinite(bank).all() or len(bank)==0:
        raise ValueError('Expected a finite, nonempty 24-field property bank')
    if (bank[:,[0,3,4]]<=0).any() or (bank[:,6:12]<=0).any():
        raise ValueError('Nonpositive physical properties')
    if not np.allclose(bank[:,0]*bank[:,4],bank[:,3],rtol=2e-6,atol=1e-6):
        raise ValueError('Mass/density/volume mismatch')
    if (bank[:,4]>np.prod(bank[:,6:9],axis=1)).any() or (bank[:,9:12]>bank[:,6:9]).any():
        raise ValueError('Liquid exceeds container capacity')
    if not np.allclose(np.linalg.norm(bank[:,15:19],axis=1),1.,atol=1e-6):
        raise ValueError('Invalid mount quaternion')


def restore_configuration(obj, values):
    """Restore saved config values without replacing nested config objects."""
    for key, value in values.items():
        old = getattr(obj, key, None)
        if isinstance(value, dict) and old is not None and not isinstance(old, dict):
            restore_configuration(old, value)
        else:
            setattr(obj, key, value)


def configuration_from_saved(template, values):
    """Own the exact saved fields; don't leak newly inherited class defaults.

    Use the existing template only to distinguish nested config objects from
    dictionaries (e.g. controller gains). No semantic migration is performed.
    Missing optional fields keep their code-level legacy behavior.
    """
    from copy import deepcopy
    from types import SimpleNamespace
    result = SimpleNamespace()
    for key, value in values.items():
        old = getattr(template, key, None)
        if isinstance(value, dict) and old is not None and not isinstance(old, dict):
            value = configuration_from_saved(old, value)
        else:
            value = deepcopy(value)
        setattr(result, key, value)
    return result


class LiquidSurrogate:
    def __init__(self, config, environments, device, physics_dt, control_dt, seed=1,
                 *, fast_reset=True, reset_chunk_size=64):
        config.validate()
        self.config, self.device = config, torch.device(device)
        self.physics_dt, self.control_dt = float(physics_dt), float(control_dt)
        root = Path(config.bundle_path).resolve()
        self.metadata = json.loads((root/'metadata.json').read_text())
        if abs(self.physics_dt-.005)>1e-10 or abs(self.physics_dt-self.metadata['sample_seconds'])>1e-10:
            raise ValueError('Liquid inference requires 200 Hz physics')
        # The bundle owns an unmodified, licensed, installable inference package.
        sys.path.insert(0,str(root/'src'))
        from liquid_tcn.inference import load_export
        from liquid_tcn.metadata import PROPERTY_FIELDS
        if list(PROPERTY_FIELDS)!=self.metadata['property_fields']:
            raise ValueError('Property ordering mismatch')
        self.cache = load_export(root/'model.pt',environments,device)
        self.cache.model.requires_grad_(False).eval()
        bank=np.load(root/'properties.npz')['properties']
        validate_properties(bank)
        bank=bank[(bank[:,3]>=config.minimum_mass_kg)&(bank[:,3]<=config.maximum_mass_kg)]
        if len(bank)==0: raise ValueError('No training payloads in requested mass range')
        self.bank = torch.as_tensor(bank,device=device,dtype=torch.float32)
        from rsl_rl.liquid_tcn_reset import BatchedLiquidReset
        self.reset_prefill = (BatchedLiquidReset(self.cache,self.bank,reset_chunk_size)
                             if fast_reset else None)
        self.minimum_mass=float(bank[:,3].min())
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.indices=torch.zeros(environments,device=device,dtype=torch.long)
        self.steps=torch.zeros_like(self.indices)
        self.anchor=torch.zeros(environments,6,device=device)
        self.held=torch.zeros_like(self.anchor)
        self.valid=torch.zeros(environments,device=device,dtype=torch.bool)
        self.rejected=torch.zeros_like(self.steps)
        self.last_output=torch.zeros(environments,12,device=device)
        self.last_wrench=torch.zeros(environments,6,device=device)
        self.origin_iteration=0
        self.local_iteration=0
        self._set_curriculum()
        self.provenance={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                         for name in ('model.pt','properties.npz','metadata.json')}

    def _set_curriculum(self):
        self.schedule=curriculum(self.config,self.local_iteration,self.minimum_mass)
        self.eligible=(self.bank[:,3]<=self.schedule['mass_cap_kg']+1e-6).nonzero().flatten()

    def begin_iteration(self, global_iteration):
        self.local_iteration=max(0,int(global_iteration)-self.origin_iteration)
        self._set_curriculum()

    def contract(self):
        cfg=asdict(self.config);cfg.pop('bundle_path')
        return dict(version=1,config=cfg,assets=self.provenance,
            timing='causal completed-control-interval world acceleration; endpoint prediction held over next physics interval',
            wrench='liquid-on-robot; base-origin moment; axes-only rotation')

    def state_dict(self):
        return dict(contract=self.contract(), origin_iteration=self.origin_iteration,
                    local_iteration=self.local_iteration, rng=self.rng.get_state())

    def validate_state(self,state):
        if state['contract']!=self.contract(): raise ValueError('Incompatible liquid curriculum/model contract')
        if min(state['origin_iteration'],state['local_iteration'])<0: raise ValueError('Negative liquid progress')
        torch.Generator(device=self.device).set_state(state['rng'].cpu())

    def load_state_dict(self,state):
        self.validate_state(state)
        self.origin_iteration=state['origin_iteration'];self.local_iteration=state['local_iteration']
        self.rng.set_state(state['rng'].cpu());self._set_curriculum()

    def start_stage(self, origin):
        self.origin_iteration=int(origin);self.local_iteration=0;self._set_curriculum()

    def motion(self,q,velocity,rows=None):
        held=self.held if rows is None else self.held[rows]
        gravity=torch.zeros_like(velocity[:,:3]);gravity[:,2]=-9.81
        return torch.cat(tuple(inverse_rotate(q,x) for x in
            (gravity,velocity[:,:3],velocity[:,3:6],held[:,:3],held[:,3:6])), -1)

    @torch.inference_mode()
    def reset(self,ids,q,velocity):
        if len(ids)==0:return
        self.indices[ids]=self.eligible[torch.randint(len(self.eligible),(len(ids),),generator=self.rng,device=self.device)]
        if self.reset_prefill is None:
            self.cache.set_properties(self.bank,self.indices)
        self.anchor[ids]=velocity;self.held[ids]=0;self.steps[ids]=0
        self.valid[ids]=False;self.last_wrench[ids]=0;self.last_output[ids]=0
        motion=self.motion(q,velocity,ids)
        if self.reset_prefill is None:
            self.cache.initialize_reset(motion,ids)
        else:
            self.reset_prefill.reset(ids,self.indices[ids],motion)

    @torch.inference_mode()
    def complete_control(self,velocity):
        self.held.copy_((velocity-self.anchor)/self.control_dt)
        self.anchor.copy_(velocity)

    @torch.inference_mode()
    def step(self,q,velocity):
        motion=self.motion(q,velocity)
        finite_input=torch.isfinite(motion).all(-1)
        # Invalid rows receive zero load and remain flagged; no nonfinite values
        # enter the cache. A genuine reset restores their measured prehistory.
        output,valid=self.cache.step(torch.nan_to_num(motion))
        self.valid.copy_(valid & finite_input & torch.isfinite(output).all(-1))
        self.rejected.add_((~self.valid).long())
        self.last_output.copy_(output)
        elapsed=self.steps.to(output.dtype)*self.physics_dt
        gate=(elapsed-self.config.tcn_warmup_seconds).clamp_min(0)
        gate=gate.div(self.config.fade_seconds).clamp_max(1) if self.config.fade_seconds else (elapsed>=self.config.tcn_warmup_seconds).to(output.dtype)
        gain=gate*self.schedule['gain']
        body=torch.where(self.valid[:,None],output[:,:6],0.)*gain[:,None]
        self.last_wrench.copy_(torch.nan_to_num(wrench_to_world(q,body)))
        self.steps.add_(1)
        return self.last_wrench
