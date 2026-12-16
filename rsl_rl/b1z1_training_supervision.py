"""Batched training-only supervision; no actor inputs or physical-force edits."""
import torch
import math
from .b1z1_tracking_coordinates import sphere2cart


def validate_settings(cfg):
    for key in ('exposure_smoothing_s','protected_position_scale_m',
                'protected_velocity_scale_mps','reconstruction_cartesian_scale_m'):
        if not math.isfinite(cfg[key]) or cfg[key]<=0:
            raise ValueError('Positive finite '+key+' required')
    for key in ('exposure_weight_bounds','reconstruction_weight_bounds'):
        lo,hi=cfg[key]
        if not 0<lo<=1<=hi or not math.isfinite(hi):
            raise ValueError('Weight bounds must bracket one: '+key)
    lo,hi=cfg['ramp_range_s']
    if not 0<lo<=hi or not math.isfinite(hi):raise ValueError('Invalid ramp range')
    for key in ('protected_penalty_fraction','transient_tail_s',
                'reconstruction_cartesian_gradient_ratio','reconstruction_cartesian_weight_max'):
        if not math.isfinite(cfg[key]) or cfg[key]<0:raise ValueError('Invalid '+key)
    if not 0<=cfg['protected_penalty_fraction']<=1:raise ValueError('Penalty fraction exceeds tracking reward')
    if not 1<=cfg['reconstruction_onset_boost']<=2:raise ValueError('Onset boost must be modest')
    if type(cfg['recruitment_retry_rounds']) is not int or not 0<=cfg['recruitment_retry_rounds']<=1:
        raise ValueError('Recruitment retry rounds must be zero or one (all 18 directions)')
    if type(cfg['recruitment_retry_max_pairs']) is not int or cfg['recruitment_retry_max_pairs']<1:
        raise ValueError('Positive integer retry pair budget required')
    if type(cfg['diagnostics_interval']) is not int or cfg['diagnostics_interval']<1:
        raise ValueError('Positive integer diagnostics interval required')


def relative_exposure_weights(seconds, smoothing=1., bounds=(.5, 2.)):
    """Normalize within the last (direction) dimension, including empty strata."""
    smoothed = seconds + smoothing
    return (smoothed.mean(-1, keepdim=True) / smoothed).sqrt().clamp(*bounds)


def protection_weights(force, profile, threshold=.5):
    index = 2 * torch.arange(3, device=force.device) + (force > 0).long()
    return (1 - profile.gather(1, index)).clamp(0, 1) * (force.abs() > threshold)


def protected_penalty(position_error, velocity_error, force, profile, transient,
                      position_scale=.05, velocity_scale=.5):
    weight = protection_weights(force, profile) * transient
    error = .5 * ((position_error / position_scale).square()
                  + (velocity_error / velocity_scale).square())
    # At most one unit of penalty even under simultaneous three-axis loading.
    return (weight * error.clamp_max(1)).sum(-1) / (force.abs() > .5).sum(-1).clamp_min(1)


def balanced_sample_weights(loaded, onset, bounds=(.5, 2.), onset_boost=1.25):
    """Bounded AND mean-one weights, without a host reduction or root search.

    Shrinking a centered positive proposal enforces both bounds exactly, unlike
    clamp-then-normalize (which can violate the bounds on an imbalanced batch).
    """
    fraction = loaded.float().mean()
    frequency = torch.where(loaded, fraction, 1 - fraction)
    proposal = (frequency + .05).rsqrt() * torch.where(onset, onset_boost, 1.)
    centered = proposal / proposal.mean().clamp_min(1e-12) - 1
    upper = (bounds[1] - 1) / centered.max().clamp_min(1e-12)
    lower = (1 - bounds[0]) / (-centered.min()).clamp_min(1e-12)
    return 1 + centered * torch.minimum(upper, lower).clamp_max(1)


def reconstruction_terms(prediction, labels, cfg, onset=None):
    """Keep original spherical loss; Cartesian labels are measured, never goals."""
    pred_pos, pred_base, pred_ee = (prediction[k] for k in ('ee_position','base_wrench','ee_force'))
    position, base, ee = labels[:,3:6], labels[:,6:12], labels[:,12:15]
    sphere_scale = labels.new_tensor(cfg['ee_sphere_scale'])
    base_scale = labels.new_tensor(cfg['base_wrench_scale'])
    ee_scale = cfg['ee_force_scale']
    force_label, base_label = ee / ee_scale, base / base_scale
    loaded_ee = force_label.norm(dim=-1) > cfg.get('reconstruction_load_threshold_n', .5)
    loaded_base = ((base_label[:,:3].norm(dim=-1) > .5)
                   | (base_label[:,3:].norm(dim=-1) > .05))
    onset = torch.zeros_like(loaded_ee) if onset is None else onset.bool()
    weighted = cfg.get('reconstruction_balance_enabled', False)
    def weights(active):
        return (balanced_sample_weights(active, onset & active,
                    cfg.get('reconstruction_weight_bounds', (.5,2.)),
                    cfg.get('reconstruction_onset_boost', 1.25)) if weighted
                else torch.ones_like(active, dtype=labels.dtype))
    wp, wb, we = weights(loaded_ee | loaded_base), weights(loaded_base), weights(loaded_ee)
    def mse(a,b,w):
        return ((a-b).square().mean(-1)*w).mean()
    spherical = mse(pred_pos, position, wp)
    error = sphere2cart(pred_pos/sphere_scale) - sphere2cart(position/sphere_scale)
    cartesian = (error / cfg.get('reconstruction_cartesian_scale_m', .1)).square().mean(-1)
    cartesian = (cartesian*wp).mean()
    return dict(ee_position=spherical, base_wrench=mse(pred_base,base,wb),
                ee_force=mse(pred_ee,ee,we), cartesian=cartesian,
                cartesian_error=error, ee_force_error=(pred_ee-ee)/ee_scale,
                base_wrench_error=(pred_base-base)/base_scale,
                sample_weights=torch.stack((wp,wb,we),-1), loaded=loaded_ee|loaded_base,
                onset=onset)


@torch.no_grad()
def calibrate_cartesian_weight(predicted, target, weights, cfg):
    """One-time output-gradient calibration, without another encoder backward.

    This controls reconstruction gradients at the shared spherical estimate;
    downstream parameter-gradient norms need not have the same ratio.
    """
    scale = predicted.new_tensor(cfg['ee_sphere_scale'])
    sphere = predicted.detach()/scale
    r,p,y = sphere.unbind(-1)
    cp,sp,cy,sy = p.cos(),p.sin(),y.cos(),y.sin()
    jac = torch.stack((torch.stack((cp*cy,cp*sy,sp),-1),
                       torch.stack((-r*sp*cy,-r*sp*sy,r*cp),-1),
                       torch.stack((-r*cp*sy,r*cp*cy,torch.zeros_like(r)),-1)),-1)/scale
    error = sphere2cart(sphere)-sphere2cart(target/scale)
    gc = torch.bmm(jac.transpose(1,2),error.unsqueeze(-1)).squeeze(-1)
    gc = gc * weights[:,None] / cfg.get('reconstruction_cartesian_scale_m',.1)**2
    gs = (predicted-target)*weights[:,None]
    ratio = cfg.get('reconstruction_cartesian_gradient_ratio',.25)
    return (ratio*gs.norm()/gc.norm().clamp_min(1e-12)).clamp(0,cfg.get('reconstruction_cartesian_weight_max',.1))
