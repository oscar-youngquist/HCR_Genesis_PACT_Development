"""PACT tracking curriculum and training-only environment integration."""
import math


def validate(cfg):
    """Validate B1Z1PACTCfg.tracking_curriculum; defaults live in that config."""
    values=(cfg.targeted_fraction,cfg.tracking_start,cfg.tracking_end,
            cfg.sigma_initial,cfg.sigma_final,cfg.fk_initial,cfg.fk_final,*cfg.plateau_range)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite PACT tracking schedule')
    if not 0 <= cfg.targeted_fraction <= 1 or not 0 <= cfg.tracking_start < cfg.tracking_end <= 1:
        raise ValueError('Invalid fraction/tracking thresholds')
    if min(cfg.sigma_initial,cfg.sigma_final,cfg.fk_initial,cfg.fk_final)<=0:
        raise ValueError('Positive tracking tolerances required')
    if not 3 <= cfg.plateau_range[0] <= cfg.plateau_range[1]:
        raise ValueError('PACT plateaus must be at least three seconds')


def schedule(cfg, tracking_quality):
    validate(cfg)
    progress=max(0.,min(1.,(float(tracking_quality)-cfg.tracking_start)/(cfg.tracking_end-cfg.tracking_start)))
    return dict(progress=progress,targeted_fraction=cfg.targeted_fraction*progress,
                tracking_ee_sigma=cfg.sigma_initial+(cfg.sigma_final-cfg.sigma_initial)*progress,
                fk_deadband=cfg.fk_initial+(cfg.fk_final-cfg.fk_initial)*progress)


def configure(env, train):
    """Call on materialized registered configs, before environment construction.

    In particular this never re-enables an ablated loss or changes action mode.
    Unconditioned/concat variants retain their intended conditioning architecture.
    """
    settings=env.tracking_curriculum
    validate(settings)
    if not env.compliance.enabled:
        raise ValueError('PACT compliance training requires the signed compliance task')
    if getattr(train.algorithm,'dynamics_backend','bard')!='bard':
        raise ValueError('PACT realized-mechanics supervision requires BARD')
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
    improvements=settings if hasattr(settings,'relative_exposure_enabled') else None
    if improvements is not None:
        from legged_gym.utils.helpers import class_to_dict
        from rsl_rl.b1z1_training_supervision import validate_settings
        options={key:value for key,value in class_to_dict(improvements).items()
                 if key.startswith(('relative_exposure','exposure_','random_ramps','ramp_range',
                     'protected_','transient_','recruitment_','reconstruction_','diagnostics_'))}
        validate_settings(options)
        env.profile_finetune.update(options)
        for key,value in options.items():
            if key.startswith('reconstruction_'):
                setattr(train.algorithm,key,value)
        if improvements.protected_transient_enabled:
            env.rewards.scales.protected_ee_transient = (
                -improvements.protected_penalty_fraction*abs(env.rewards.scales.tracking_ee_force_world))
    env.compliance.full_travel_check=True
    env.compliance.full_travel_tolerance=.025
    env.rewards.tracking_ee_sigma=settings.sigma_initial
    train.algorithm.actor_phys_pos_fk_deadband=settings.fk_initial
    train.policy.pretrained_path=None
    train.runner.resume=False


def environment_class(parent):
    from ..pilot_profile_finetune import environment_class as sampled
    class PACTTrainingEnv(sampled(parent)):
        def observe_pact_estimates(self,context):
            import torch
            from ..directional_compliance import cartesian
            with torch.no_grad():
                sampler=self.interactions
                ids=sampler.targeted_indices
                if not len(ids):return
                label=self.explicit_labels_buf[ids]
                velocity=(context['base_velocity'][ids].detach()-label[:,:3])/self.base_velocity_scale
                estimated=cartesian(context['ee_position'][ids].detach()/self.ee_sphere_scale)
                measured=cartesian(label[:,3:6]/self.ee_sphere_scale)
                force=(context['ee_force'][ids].detach()-label[:,12:15])/self.obs_scales.ee_force
                error=torch.cat((velocity,estimated-measured,force),-1)
                active=self.ee_force_ext_world[ids].norm(dim=-1)>.5
                released=self.episode_length_buf[ids]*self.dt>sampler.onset[ids]+2*sampler.ramp[ids]+sampler.plateau[ids]
                phase=torch.where(released,2,active.long())
                values=torch.cat((torch.ones(len(ids),1,device=self.device),error.abs(),error.square()),-1)
                sampler.estimator_sums.index_put_((sampler.target_family[ids],phase),values,accumulate=True)

        def set_training_iteration(self,iteration):
            super().set_training_iteration(iteration)
            cfg=self.cfg.tracking_curriculum
            # Use the existing nominal-tracking curriculum statistic, not a
            # force-dependent accepted-reference score. No actor observation change.
            quality=float(getattr(self,'pact_tracking_quality',0.))
            if cfg.smoke:
                quality=cfg.tracking_start+(cfg.tracking_end-cfg.tracking_start)*min(1.,iteration/cfg.smoke_schedule_updates)
            self.finetune_schedule=schedule(cfg,quality)
            self.cfg.rewards.tracking_ee_sigma=self.finetune_schedule['tracking_ee_sigma']
            callback=getattr(self,'pact_curriculum_callback',None)
            if callback is not None:callback(iteration)

        def get_pact_dynamics_state(self):
            import torch
            state=super().get_pact_dynamics_state()
            return torch.cat((state,self.simulator.pact_joint_mechanics()),-1)
    return PACTTrainingEnv
