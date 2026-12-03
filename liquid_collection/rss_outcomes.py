"""Shared evaluation outcome contract. Never changes production termination."""
import math
import torch

def validate_outcomes(c):
    if c['boundary_policy'] not in ('censor','record'):raise ValueError('boundary_policy must be censor or record')
    if set(c['termination_terms'])-{'roll','pitch','height_min','height_max'}:raise ValueError('Unknown termination term')
    for name in ('roll_threshold','pitch_threshold','height_min','height_max','grace_s','contact_threshold_n'):
        if not math.isfinite(c[name]):raise ValueError(f'Nonfinite {name}')
    if c['grace_s']<0 or c['contact_threshold_n']<0 or c['height_min']>=c['height_max']:raise ValueError('Invalid thresholds')

def classify(physical, timeout, boundary, invalid, boundary_policy='censor'):
    """Invalid > physical failure > boundary censor > timeout, disjoint outcomes."""
    failed=physical & ~invalid
    censored=boundary & ~invalid & ~failed & (boundary_policy=='censor')
    timed=timeout & ~invalid & ~failed & ~censored
    return dict(numerical_invalid=invalid,physical_failure=failed,boundary_censored=censored,
                timeout=timed,terminal=invalid|failed|censored|timed)

def finite_rows(*values):
    return torch.stack([torch.isfinite(v).reshape(len(v),-1).all(-1) for v in values]).all(0)

def active_liquid_aggregates(x,v,mass,active,origin,quat,velocity,omega,lower,upper):
    from .physics import aggregates,rotate
    mask=active.bool()
    # where BEFORE multiplication: zero * NaN does not mask inactive particles.
    clean_x=torch.where(mask[...,None],x,0.)
    clean_v=torch.where(mask[...,None],v,0.)
    m=torch.where(mask,mass,0.)
    has_mass=m.sum(-1)>0
    # Keep aggregate physics helper unchanged for data collection. Empty rows
    # receive explicit unavailable aggregates, not invented finite CoMs.
    safe=m.clone();safe[:,0]=torch.where(has_mass,safe[:,0],torch.ones_like(safe[:,0]))
    result=aggregates(clean_x,clean_v,safe,origin,quat,velocity,omega)
    for key,value in result.items():
        result[key]=torch.where(has_mass.reshape(-1,*([1]*(value.ndim-1))),value,float('nan'))
    local=rotate(quat[:,None],clean_x-origin[:,None],True)
    inside=((local>=lower)&(local<=upper)).all(-1)&mask
    result.update(mass=m.sum(-1),active_mass_kg=m.sum(-1),contained_mass_kg=torch.where(inside,m,0.).sum(-1),
        lost_mass_kg=mass.sum(-1)-torch.where(inside,m,0.).sum(-1),
        inactive_mass_kg=torch.where(~mask,mass,0.).sum(-1),aggregate_valid=has_mass & finite_rows(clean_x,clean_v),
        contained_fraction=inside.float().mean(-1),active_fraction=mask.float().mean(-1))
    return result
