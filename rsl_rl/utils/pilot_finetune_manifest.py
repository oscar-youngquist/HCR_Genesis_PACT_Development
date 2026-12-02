"""Simulator-free manifest/contract checks, shared by local and Unity continuation."""
import json
from pathlib import Path

from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / 'containers/isaaclab/pilot_profile_finetune_manifest.json'


def manifest_entry(variant, path=DEFAULT_MANIFEST):
    document = json.loads(Path(path).read_text())
    if document.get('version') != 1 or str(variant) not in document['methods']:
        raise ValueError('Unsupported fine-tuning manifest/method')
    entry = dict(document['methods'][str(variant)])
    relative = Path(entry['checkpoint'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Manifest checkpoint must be relative to root')
    entry.update(variant=int(variant), task=B1Z1_PACT_ABLATIONS[int(variant)].task_name,
                 root=document['root'], iteration=int(relative.stem.removeprefix('model_')))
    return entry


def validate_method(checkpoint, entry, path, *, resume=False):
    """Saved settings are authoritative; reject wrong variants, not different weights.

    Full PILOT predates explicit variant/action/representation-enable keys. Only
    its documented defaults are accepted when those keys are absent.
    """
    variant = entry['variant']; feature = B1Z1_PACT_ABLATIONS[variant]
    try:
        contract = checkpoint['training_state']['contract']
        train, env = contract['training'], contract['environment']
        policy, algorithm, dims = train['policy'], train['algorithm'], env['env']
        weights = checkpoint['model_state_dict']
    except KeyError as error:
        raise ValueError('Full saved training contract is required') from error
    for config in (env, train):
        if config.get('ablation_variant', 11) != variant:
            raise ValueError('Saved method does not match selected manifest variant')
    mode = policy.get('action_mode', 'coupled')
    actions = 17 if mode == 'position' else 34
    if mode != feature.action_mode or env.get('action_mode', 'coupled') != mode:
        raise ValueError('Saved action mode differs from registered variant')
    if dims['num_actions'] != 17 or dims['num_policy_actions'] != actions or weights['std'].numel() != actions:
        raise ValueError('Saved action dimensions differ')
    if dims['num_observations'] != 93 or not env['compliance']['enabled']:
        raise ValueError('Expected the signed-profile 93-D observation layout')
    if (policy.get('conditioning_mode') != 'film' or not policy.get('film_v02_enabled')
            or policy.get('film_history_steps') != 5):
        raise ValueError('Expected five-frame V02 FiLM conditioning')
    if weights['position_head.weight'].shape[0] != 17 or ('torque_head.weight' in weights) != (mode == 'coupled'):
        raise ValueError('Action-head weights disagree with action contract')
    flags = {key: algorithm.get(key, default) for key, default in (
        ('representation_pinn_enabled', True), ('actor_phys_enabled', False),
        ('actor_phys_pos_fk_enabled', True), ('actor_phys_arm_feedforward_enabled', False),
        ('actor_phys_arm_feedforward_compliant_local_enabled', False))}
    if (flags['representation_pinn_enabled'] != feature.representation_pinn_enabled
            or flags['actor_phys_enabled'] != feature.actor_phys_enabled):
        raise ValueError('Saved physics enablement differs from manifest variant')
    if variant == 15 and (flags['actor_phys_pos_fk_enabled'] or flags['actor_phys_arm_feedforward_enabled']):
        raise ValueError('ID15 must disable both channel-specific physics losses')
    if (mode == 'position' or not feature.actor_phys_enabled) and flags['actor_phys_arm_feedforward_enabled']:
        raise ValueError('Unexpected feedforward teacher for position/actor-disabled variant')
    if not any(key.startswith('explicit_decoder.') for key in weights):
        raise ValueError('Supervised estimator heads must be retained')
    expected = Path(entry['checkpoint'])
    if resume:
        meta = checkpoint.get('pilot_profile_finetune', {})
        identity = meta.get('method')
        if identity is None and variant != 11:
            raise ValueError('Missing continuation method identity')
        if identity is not None and (identity['variant'] != variant or identity['task'] != entry['task']
                or identity['source_checkpoint'] != entry['checkpoint']):
            raise ValueError('Continuation source/variant differs from manifest')
        if meta.get('origin_iteration') != entry['iteration'] + 1:
            raise ValueError('Continuation origin iteration differs from manifest')
    else:
        if Path(path).name != expected.name or Path(path).parent.name != expected.parent.name:
            raise ValueError('Checkpoint run/filename differs from manifest')
        if checkpoint['iteration'] != entry['iteration'] + 1:
            raise ValueError('Checkpoint iteration differs from manifest (saved counter is next update)')
    return dict(variant=variant, task=entry['task'], action_mode=mode, action_dim=actions,
                observation_dim=dims['num_observations'], history_frames=dims['num_obs_hist'],
                physics=flags, source_checkpoint=entry['checkpoint'])


def validate_optimizer_shapes(checkpoint, actor):
    """Validate saved ownership/moments without creating BARD or a simulator."""
    import torch
    state = checkpoint['training_state']
    if state.get('version') != 1 or checkpoint.get('optimizer_partition_version') != 3:
        raise ValueError('Full continuation requires training state v1 / optimizer partition v3')
    if state['next_iteration'] != checkpoint['iteration']:
        raise ValueError('Checkpoint iteration fields disagree')
    parameters = {'actor.'+name: p for name, p in actor.named_parameters()}
    parameters.update({'decoder.'+name: value for name, value in checkpoint['privileged_decoder_state_dict'].items()})
    for key in ('actor_optimizer', 'auxiliary_optimizer', 'decoder_optimizer'):
        optimizer = checkpoint[key]
        owners = state['contract']['ownership'][key]
        if len(owners) != len(optimizer['param_groups']):
            raise ValueError('Optimizer group ownership differs: '+key)
        for names, group in zip(owners, optimizer['param_groups']):
            if len(names) != len(group['params']):
                raise ValueError('Optimizer parameter ownership differs: '+key)
            for name, index in zip(names, group['params']):
                if name not in parameters:
                    raise ValueError('Unknown optimizer parameter: '+name)
                for moment, value in optimizer['state'].get(index, {}).items():
                    if torch.is_tensor(value) and moment != 'step' and value.shape != parameters[name].shape:
                        raise ValueError('Optimizer moment shape differs: '+name)
