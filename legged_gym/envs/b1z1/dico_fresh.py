"""Opt-in fresh DiCo configuration; no checkpoint migration or warm-start phases."""
from dataclasses import dataclass
import math


@dataclass
class FreshCfg:
    version: int = 1
    enabled: bool = True
    targeted_fraction: float = .60
    # Nominal tracking curriculum already uses normalized tracking quality.
    tracking_start: float = .50
    tracking_end: float = .85
    sigma_initial: float = 1.0
    sigma_final: float = .5
    fk_initial: float = .025
    fk_final: float = .010
    plateau_range: tuple = (3., 5.)
    smoke: bool = False
    smoke_schedule_updates: int = 8

    def validate(self):
        values=(self.targeted_fraction,self.tracking_start,self.tracking_end,
                self.sigma_initial,self.sigma_final,self.fk_initial,self.fk_final,*self.plateau_range)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Nonfinite fresh DiCo schedule')
        if not 0 <= self.targeted_fraction <= 1 or not 0 <= self.tracking_start < self.tracking_end <= 1:
            raise ValueError('Invalid fraction/tracking thresholds')
        if min(self.sigma_initial,self.sigma_final,self.fk_initial,self.fk_final)<=0:
            raise ValueError('Positive tracking tolerances required')
        if not 3 <= self.plateau_range[0] <= self.plateau_range[1]:
            raise ValueError('DiCo plateaus must be at least three seconds')


def schedule(cfg, tracking_quality):
    cfg.validate()
    progress=max(0.,min(1.,(float(tracking_quality)-cfg.tracking_start)/(cfg.tracking_end-cfg.tracking_start)))
    return dict(progress=progress,targeted_fraction=cfg.targeted_fraction*progress,
                tracking_ee_sigma=cfg.sigma_initial+(cfg.sigma_final-cfg.sigma_initial)*progress,
                fk_deadband=cfg.fk_initial+(cfg.fk_final-cfg.fk_initial)*progress)


def configure(env, train, settings=None):
    """Call on materialized registered configs, before environment construction.

    In particular this never re-enables an ablated loss or changes action mode.
    Unconditioned/concat variants retain their intended conditioning architecture.
    """
    settings=settings or FreshCfg();settings.validate()
    if not env.compliance.enabled:
        raise ValueError('Fresh DiCo requires the signed compliance task')
    env.dico_fresh=settings
    if getattr(train.algorithm,'dynamics_backend','bard')!='bard':
        raise ValueError('Fresh DiCo realized-mechanics supervision requires BARD')
    if train.policy.conditioning_mode=='film':
        if not train.policy.film_v02_enabled:
            raise ValueError('Fresh profile FiLM requires V02')
        train.policy.film_profile_conditioning=True
    env.pilot_interactions.continuous_clock=True
    env.pilot_interactions.reference_air_time=True
    env.pilot_interactions.ee_gain=[.005]*3
    env.pilot_interactions.planar_base_gain=[.060,.040]
    env.pilot_interactions.max_offset_norm=.30
    env.pilot_interactions.plateau_range=list(settings.plateau_range)
    # The unselected 40% uses the original unconstrained/native distribution,
    # not a second +X-only controlled sampler underneath the new mixture.
    env.pilot_interactions.mixture_weights=[0.,0.,0.,0.,1.]
    env.profile_finetune=dict(version=2,smoke=settings.smoke,family_weights=[.3,.3,.2,.1,.1],
        elevation_bins=3,radius_bins=2,pose_attempts=8,settle_tolerance_m=.08,
        onset_s=1.5 if settings.smoke else 8.,settling_timeout_s=10.,
        coefficient_range=[.4,1.],recovery_s=3.,realized_qualification=True)
    env.compliance.full_travel_check=True
    env.compliance.full_travel_tolerance=.025
    env.rewards.tracking_ee_sigma=settings.sigma_initial
    train.algorithm.actor_phys_pos_fk_deadband=settings.fk_initial
    train.policy.pretrained_path=None
    train.runner.resume=False
    train.runner.experiment_name += '_dico_fresh'
    train.runner.run_name='dico_fresh_v1'


def environment_class(parent):
    from .pilot_profile_finetune import environment_class as sampled
    class FreshDiCoEnv(sampled(parent)):
        def observe_dico_estimates(self,context):
            import torch
            from .directional_compliance import cartesian
            with torch.no_grad():
                sampler=self.interactions
                ids=sampler.targeted.nonzero().flatten()
                if not len(ids):return
                label=self.explicit_labels_buf[ids]
                velocity=(context['base_velocity'][ids].detach()-label[:,:3])/self.base_velocity_scale
                estimated=cartesian(context['ee_position'][ids].detach()/self.ee_sphere_scale)
                measured=cartesian(label[:,3:6]/self.ee_sphere_scale)
                force=(context['ee_force'][ids].detach()-label[:,12:15])/self.obs_scales.ee_force
                error=torch.cat((velocity,estimated-measured,force),-1)
                active=self.ee_force_ext_world[ids].norm(dim=-1)>.5
                released=self.episode_length_buf[ids]*self.dt>sampler.onset[ids]+2*sampler.cfg.ramp_s+sampler.plateau[ids]
                phase=torch.where(released,2,active.long())
                values=torch.cat((torch.ones(len(ids),1,device=self.device),error.abs(),error.square()),-1)
                sampler.estimator_sums.index_put_((sampler.target_family[ids],phase),values,accumulate=True)

        def set_training_iteration(self,iteration):
            super().set_training_iteration(iteration)
            cfg=self.cfg.dico_fresh
            # Use the existing nominal-tracking curriculum statistic, not a
            # force-dependent accepted-reference score. No actor observation change.
            quality=float(getattr(self,'dico_tracking_quality',0.))
            if cfg.smoke:
                quality=cfg.tracking_start+(cfg.tracking_end-cfg.tracking_start)*min(1.,iteration/cfg.smoke_schedule_updates)
            self.finetune_schedule=schedule(cfg,quality)
            self.cfg.rewards.tracking_ee_sigma=self.finetune_schedule['tracking_ee_sigma']
            callback=getattr(self,'dico_callback',None)
            if callback is not None:callback(iteration)

        def get_pact_dynamics_state(self):
            import torch
            state=super().get_pact_dynamics_state()
            return torch.cat((state,self.simulator.dico_joint_mechanics()),-1)
    return FreshDiCoEnv
