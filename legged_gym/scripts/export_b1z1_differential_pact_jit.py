#!/usr/bin/env python3
"""Export a trusted local, saved-contract PILOT checkpoint without a simulator."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch

import export_b1z1_legacy_pact_jit as legacy

ROOT = Path(__file__).resolve().parents[2]


def build(checkpoint):
    # Only use trusted local checkpoints: the training-state payload is not weights-only.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    contract = saved['training_state']['contract']
    env, policy = contract['environment'], contract['training']['policy']
    if (env['env']['num_observations'], env['env']['num_obs_hist'],
            env['env']['num_policy_actions']) != (93, 32, 34):
        raise ValueError('Requires the saved 93-D, 32-frame, coupled 34-action contract')
    if not (policy['film_v02_enabled'] and policy['film_history_steps'] == 5
            and policy['conditioning_mode'] == 'film'):
        raise ValueError('Requires V02 FiLM with five tracking frames')
    if not env['compliance']['enabled'] or not env['pilot_interactions']['continuous_clock']:
        raise ValueError('Requires differential compliance and continuous gait clock')
    weights = saved['model_state_dict']
    kwargs = {key: policy[key] for key in (
        'actor_layers', 'critic_layers', 'explicit_decoder_layers', 'force_decoder_layers',
        'grf_decoder_layers', 'film_hidden_dim', 'grf_torque_scale', 'activation',
        'film_base_error_soft_scale', 'film_ee_error_soft_scale')}
    with contextlib.redirect_stdout(io.StringIO()):
        actor = legacy.reference_class()(num_actor_obs=93,
            num_critic_obs=weights['critic.0.weight'].shape[1], num_actions=17,
            history_dim=2976, latent_dim=policy['cenet_latent_dim'],
            context_layers=policy['cenet_enc_layers'], film_v02_enabled=True,
            film_history_steps=5,
            film_profile_conditioning=policy.get('film_profile_conditioning', False),
            film_ee_error_coordinates=policy.get('film_ee_error_coordinates', 'spherical'),
            film_ee_spherical_scale=[env['normalization']['obs_scales']['ee_sphe_'+k+'_cmd']
                                     for k in ('radius', 'pitch', 'yaw')],
            film_ee_cartesian_scale=policy.get('film_ee_cartesian_scale', [1., 1., 1.]), **kwargs)
    actor.load_state_dict(weights, strict=True)
    actor.eval().requires_grad_(False)
    names = env['asset']['dof_names']
    control, norm = env['control'], env['normalization']
    scales = norm['obs_scales']
    def gains(key):
        values = []
        for name in names:
            matches = [v for k, v in control[key].items() if k in name]
            if len(matches) != 1:
                raise ValueError('Ambiguous controller joint: '+name)
            values.append(matches[0])
        return values
    settings = dict(base_soft=policy['film_base_error_soft_scale'],
        film_ee_error_coordinates=policy.get('film_ee_error_coordinates', 'spherical'),
        film_ee_spherical_scale=[scales['ee_sphe_'+k+'_cmd'] for k in ('radius', 'pitch', 'yaw')],
        film_ee_cartesian_scale=policy.get('film_ee_cartesian_scale', [1., 1., 1.]),
        ee_soft=policy['film_ee_error_soft_scale'], clip_obs=norm['clip_observations'],
        clip_action=norm['clip_actions'], position_scale=control['action_scale'],
        angular_scale=scales['ang_vel'], q_scale=scales['dof_pos'], qd_scale=scales['dof_vel'],
        dt=control['dt'], cycle=env['rewards']['cycle_time'],
        q_default=[env['init_state']['default_joint_angles'][n] for n in names],
        kp=gains('stiffness'), kd=gains('damping'),
        ff_scale=[control['torque_scale_overrides'].get(n, control['torque_scale']) for n in names[:17]],
        command_scale=[scales['lin_vel'], scales['lin_vel'], scales['ang_vel']] +
            [scales['ee_sphe_'+k+'_cmd'] for k in ('radius', 'pitch', 'yaw')])
    module = legacy.load_file('_differential_pact_export', ROOT/'rsl_rl/b1z1_differential_deployment.py')
    core = module.DifferentialPACTCore(actor, settings).eval().requires_grad_(False)
    examples = (torch.zeros(2,93), torch.zeros(2,2976), torch.zeros(2,5,6))
    traced = torch.jit.trace(core, examples, strict=True, check_trace=True)
    deployment = torch.jit.script(module.DifferentialPACTDeployment(traced, settings).eval().requires_grad_(False))
    return actor, traced, deployment, contract, settings


@torch.no_grad()
def validate(actor, deployment):
    torch.manual_seed(23200)
    maxima = dict(action=0., latent=0., explicit=0., force=0., film_history=0.)
    for batch in (1, 3, 7):
        actor.reset()
        history, tracking, previous = deployment.initial_state(batch)
        phase = torch.zeros(batch)
        for t in range(40):
            reset = torch.zeros(batch, dtype=torch.bool)
            if t == 0:
                reset[:] = True
            elif t in (13, 29):
                reset[::2] = True
            actor.reset(reset)
            previous[reset] = 0
            phase[reset] = 0
            obs = deployment.build_observation(.1*torch.randn(batch,2), torch.randn(batch,3),
                deployment.q_default + .1*torch.randn(batch,19), torch.randn(batch,19), phase,
                previous, torch.rand(batch,12), torch.randn(batch,6)*.2)
            native_history = torch.cat((torch.where(reset[:,None], 0., history)[:,93:], obs), -1)
            expected = actor.act_inference(obs.clamp(-100,100), native_history)
            raw, previous, target, ff, history, tracking, z, explicit, force = deployment.step(obs, history, tracking, reset)
            context = actor.decode_context(actor.context_encoder.forward_inf(native_history))
            pairs = dict(action=(raw, expected), latent=(z,context['z']),
                explicit=(explicit,context['explicit_condition']),
                force=(force,torch.cat((context['base_wrench'],context['ee_force']),-1)),
                film_history=(tracking,actor._film_history))
            for key, (got, want) in pairs.items():
                torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)
                maxima[key] = max(maxima[key], float((got-want).abs().max()))
            torch.testing.assert_close(history, native_history)
            torch.testing.assert_close(target[:,17:], deployment.q_default[17:].expand(batch,-1))
            assert not ff[:,17:].count_nonzero()
            phase = deployment.advance_phase(phase, torch.zeros_like(reset))
    return dict(batch_sizes=[1,3,7], sequence_steps_per_batch=40,
        partial_resets=[13,29], max_absolute_errors=maxima, atol=3e-5, rtol=3e-5,
        simulator_initialized=False, training_started=False,
        parameters_frozen=all(not p.requires_grad for p in deployment.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--test-report', type=Path, help='Optional focused pytest JUnit XML to bundle')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Choose a new handoff directory; existing exports are preserved')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    before = legacy.sha(args.checkpoint)
    actor, core, deployment, contract, settings = build(args.checkpoint)
    checks = validate(actor, deployment)
    if args.test_report:
        suites = ET.parse(args.test_report).getroot()
        checks['focused_pytest'] = {key:sum(int(s.attrib.get(key,0)) for s in suites.iter('testsuite'))
            for key in ('tests','failures','errors','skipped')}
        if checks['focused_pytest']['failures'] or checks['focused_pytest']['errors']:
            raise ValueError('Do not publish an artifact with a failing supplied test report')
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    env = contract['environment']
    metadata = dict(schema='pilot_differential_deployment_v1',
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=before,
        filename_iteration=int(args.checkpoint.stem.split('_')[-1]),
        saved_next_update=torch.load(args.checkpoint,map_location='cpu',weights_only=False)['iteration'],
        source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True).strip(),
        checkpoint_selection='Explicit checkpoint supplied to exporter; no run substitution.',
        torch_version=torch.__version__, numpy_version=np.__version__, python_version=sys.version,
        settings=settings, joint_names=env['asset']['dof_names'],
        learned_joint_indices=list(range(17)), held_joint_indices=[17,18],
        foot_names=env['asset']['foot_name'], profile_order=['EE -x','EE +x','EE -y','EE +y','EE -z','EE +z',
            'base -x','base +x','base -y','base +y','base -yaw','base +yaw'],
        observation_fields=[['roll_pitch_rad',0,2],['omega_body_scaled',2,5],
            ['q_minus_default_scaled',5,22],['qd_scaled',22,39],['phase_sin_cos',39,41],
            ['previous_issued_action',41,75],['signed_compliance_profiles',75,87],['nominal_commands_scaled',87,93]],
        effective_control_dt=settings['dt'], effective_pd_dt=settings['dt']/env['control']['decimation'],
        simulator_dt_note='B1Z1 Isaac Lab overrides generic sim.dt using control.dt/decimation.',
        history='32 frames oldest first, current pre-clipped observation included; zero padding',
        inference='posterior mean + deterministic action-head means; no runtime statistical normalization',
        compliance_targets_are_policy_inputs=False, learned_physical_safety_guarantee=False,
        profile_film_conditioning=actor.film_profile_conditioning,
        film_input_features=actor.film.network[0].in_features,
        reference_cap_m=env['compliance']['max_offset_norm'],
        validation=checks, unavailable_checks=['Synthesis integration: checkout not provided',
            'Physical robot safety and behavior', 'Matching real-recording action replay', 'GPU/LibTorch runtime parity'])
    extra = {'metadata.json':json.dumps(metadata)}
    torch.jit.save(core, str(out/'policy_traced.pt'), _extra_files=extra)
    torch.jit.save(deployment, str(out/'deployment.pt'), _extra_files=extra)
    checks['reloaded'] = validate(actor, torch.jit.load(str(out/'deployment.pt')))
    torch.manual_seed(407)
    obs, history, tracking = torch.randn(3,93)*.1, torch.randn(3,2976)*.1, torch.randn(3,5,6)*.1
    obs[:,75:87] = torch.rand(3,12)
    reset = torch.tensor([False,True,False])
    with torch.no_grad():
        expected = deployment.step(obs,history,tracking,reset)
        core_expected = core(obs,history,tracking)
    np.savez_compressed(out/'golden_vectors.npz', obs=obs.numpy(), history=history.numpy(),
        tracking=tracking.numpy(), reset=reset.numpy(),
        **{'step_'+str(i):v.numpy() for i,v in enumerate(expected)},
        **{'core_'+str(i):v.numpy() for i,v in enumerate(core_expected)})
    files = {
        'README.md':ROOT/'docs/b1z1_differential_deployment.md',
        'verify_package.py':ROOT/'legged_gym/scripts/verify_b1z1_deployment_package.py',
        'example_inference.py':ROOT/'legged_gym/scripts/example_b1z1_differential_inference.py',
        'deployment_source.py':ROOT/'rsl_rl/b1z1_differential_deployment.py',
        'tracking_coordinates_source.py':ROOT/'rsl_rl/b1z1_tracking_coordinates.py',
        'export_source.py':Path(__file__),
        'legacy_export_helpers.py':ROOT/'legged_gym/scripts/export_b1z1_legacy_pact_jit.py',
        'z1_frame_conventions.md':ROOT/'docs/b1z1_isaaclab_z1_frame_fix.md',
        'robot_kinematics.urdf':ROOT/'resources/robots/b1z1_current/urdf/b1z1_unitree.urdf',
        'deployment_tests.py':ROOT/'tests/test_b1z1_differential_deployment.py',
    }
    if args.test_report:
        files['focused_tests.xml'] = args.test_report
    for name, source in files.items():
        shutil.copyfile(source,out/name)
    (out/'saved_contract.json').write_text(json.dumps(contract,indent=2,allow_nan=False)+'\n')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    (out/'validation.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
    (out/'requirements.txt').write_text('torch=='+torch.__version__.split('+')[0]+'\nnumpy=='+np.__version__+'\n')
    (out/'export_command.txt').write_text(' '.join(sys.argv)+'\n')
    (out/'source.diff').write_text(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT,text=True))
    assert before == legacy.sha(args.checkpoint), 'Source checkpoint changed during export'
    (out/'SHA256SUMS.json').write_text(json.dumps({p.name:legacy.sha(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2)+'\n')
    subprocess.run([sys.executable,str(out/'verify_package.py'),str(out)],check=True,cwd=out)
    archive = out.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(archive)
    partial_archive = archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial_archive,'x',compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(out.iterdir()):
            zipped.write(path,arcname=out.name+'/'+path.name)
    # Validate the actual distributable with repository imports and cwd removed.
    with tempfile.TemporaryDirectory(prefix='pilot_handoff_verify_') as directory:
        with zipfile.ZipFile(partial_archive) as zipped:
            zipped.extractall(directory)
        unpacked = Path(directory)/out.name
        subprocess.run([sys.executable,'-I',str(unpacked/'verify_package.py'),str(unpacked)],
            cwd=directory,check=True)
        subprocess.run([sys.executable,'-I',str(unpacked/'example_inference.py')],
            cwd=directory,check=True,stdout=subprocess.DEVNULL)
    partial_archive.rename(archive)
    print(json.dumps(dict(package=str(archive), bytes=archive.stat().st_size, validation=checks),indent=2))


if __name__ == '__main__':
    main()
