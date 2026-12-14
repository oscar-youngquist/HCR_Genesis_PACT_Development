"""Configurable family-shared physical joint parameters (SI units).

Sampling is independent across environment, parameter and configured family.
This engineering robustness distribution is NOT experimental uncertainty.
No robot names or anatomical assumptions belong in this module.
"""
import math
import re

PARAMETERS = ('armature', 'friction', 'damping')


def validate_profile(profile):
    if profile['name'] != 'sysid_family_v1':
        raise ValueError('Unknown joint dynamics profile: ' + profile['name'])
    width = float(profile['relative_width'])
    if not math.isfinite(width) or not 0 <= width <= 1:
        raise ValueError('relative_width must be finite in [0,1]')
    start = float(profile.get('relative_width_start', width))
    if not math.isfinite(start) or not 0 <= start <= width:
        raise ValueError('relative_width_start must be finite in [0, relative_width]')
    families = profile['families']
    if not families or len(set(families)) != len(families):
        raise ValueError('Family names must be unique and nonempty')
    if set(profile['joint_patterns']) != set(families):
        raise ValueError('Each family requires a joint pattern')
    for parameter in PARAMETERS:
        values = profile['nominal'][parameter]
        if len(values) != len(families) or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Expected positive finite nominal values per family: ' + parameter)
    lo, hi = profile['stiffness_range']
    if not 0 <= lo <= hi or not math.isfinite(hi):
        raise ValueError('Invalid passive stiffness bounds')
    if not math.isfinite(profile['stiffness_reference_rad']):
        raise ValueError('Invalid passive elastic reference')
    return profile


def family_indices(profile, joint_names):
    """Map an arbitrary articulation ordering to exactly one configured family."""
    validate_profile(profile)
    indices = []
    for joint in joint_names:
        matches = [i for i, family in enumerate(profile['families'])
                   if re.fullmatch(profile['joint_patterns'][family], joint)]
        if len(matches) != 1:
            raise ValueError(f'Joint {joint!r} must match exactly one family: {matches}')
        indices.append(matches[0])
    if set(indices) != set(range(len(profile['families']))):
        raise ValueError('Every declared family must contain at least one joint')
    return indices


def bounds(profile, parameter, *, width=None):
    width = profile['relative_width'] if width is None else width
    return [(value * (1-width), value * (1+width)) for value in profile['nominal'][parameter]]


def sample(profile, parameter, count, device, *, randomize=True, width=None):
    import torch
    nominal = torch.tensor(profile['nominal'][parameter], device=device)
    width = (profile['relative_width'] if width is None else width) if randomize else 0.
    return nominal * (1 + width * (2 * torch.rand(count, len(nominal), device=device) - 1))


def normalized(values, profile, parameter):
    """Nominal-relative critic coordinates: nominal=0, ±20% becomes ±0.2.

    Division by nominal (not width) remains defined at zero-width and keeps
    very small armature values observable without amplifying roundoff by 1/w.
    Raw SI values are retained in simulator buffers and transition records.
    """
    return values / values.new_tensor(profile['nominal'][parameter]) - 1


def initial_width(profile, domain_rand):
    """Mirror the curriculum's initial/disabled endpoint before its first publish."""
    use_final = (not domain_rand.use_joint_dynamics_curriculum
                 and getattr(domain_rand, 'disabled_curriculum_use_final_bounds', False))
    return profile['relative_width'] if use_final else profile.get('relative_width_start', profile['relative_width'])
