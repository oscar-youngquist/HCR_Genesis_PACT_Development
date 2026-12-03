"""Fresh bounded-mass SPH collection, independent of TCN replay infrastructure."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liquid_collection.launch import campaign_plan, run_campaign
from liquid_collection.payload import sample_payload, geometry
from liquid_collection.storage import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mass-bounds-kg', type=float, nargs=2, default=[2., 8.])
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    low, high = args.mass_bounds_kg
    if not all(math.isfinite(x) for x in (low, high)) or not 0 < low < high:
        parser.error('Require finite 0 < minimum mass < maximum mass')
    destination = args.output.resolve()
    manifest = destination/'prepared_campaign.json'
    if manifest.exists():
        campaign = json.loads(manifest.read_text())
        if campaign['plans']['go2-dact']['long_trajectory']['mass_bounds_kg'] != args.mass_bounds_kg:
            parser.error('Saved mass bounds differ; choose a new directory')
    else:
        import genesis as gs
        from genesis.utils.particle import box_to_particles
        gs.init(backend=gs.cpu, logging_level='warning')
        campaign = campaign_plan(['go2-dact'], 1, 1, 10, 20., seed=2026120101,
                                 max_seconds=14400., gpu=0)
        plan = campaign['plans']['go2-dact']
        plan['long_trajectory'] = dict(mass_bounds_kg=args.mass_bounds_kg, terrain_tiles_per_axis=8,
            contact_reset_exclusions=['base', 'head', 'thigh'], boundary_resets=False,
            boundary_teleports=False, other_termination='unchanged tilt/height; 20 s timeout')
        # 0.002/16 = 0.000125 s: below the installed SPH viscosity criterion
        # for these sampled liquids. Keep the 100 Hz controller and 200 Hz labels.
        plan['substeps'] = 16
        sampler = gs.materials.SPH.Liquid().sampler
        if sampler == 'pbs':
            sampler = 'pbs-32'  # SPHEntity.init_sampler's installed default.
        for row in plan['rounds']:
            rng = random.Random(f"bounded-liquid:{row['seed']}")
            for attempt in range(1000):
                payload = row['payload'] if attempt == 0 else sample_payload(rng,
                    plan['particle_size'], plan['safety_margin'],
                    property_expansion=plan['property_expansion'], geometry_expansion=plan['geometry_expansion'])
                shape = geometry(payload, 0.)
                # Cheap prefilter only. Eligibility uses the installed sampler
                # and its actual particle count; the worker verifies readback.
                estimate = .8*payload['rho']*math.prod(shape['fill_size'])
                if not .9*low <= estimate <= 1.1*high:
                    continue
                particles = box_to_particles(p_size=plan['particle_size'],
                    pos=(0., 0., 0.), size=tuple(shape['fill_size']), sampler=sampler)
                mass = len(particles)*.8*plan['particle_size']**3*payload['rho']
                stable_dt = .01*(2*plan['particle_size'])**2/payload['mu']
                if .002/plan['substeps'] > stable_dt:
                    raise ValueError('Selected native dt exceeds installed SPH viscosity criterion')
                if low <= mass <= high:
                    row.update(payload=payload, mass_preflight_kg=mass,
                        particle_count_preflight=len(particles), sampling_attempts=attempt+1,
                        sph_viscosity_timestep_limit_s=stable_dt)
                    print(f"ROUND {row['round']} mass={mass:.6f} kg particles={len(particles)}", flush=True)
                    break
            else:
                raise ValueError('Could not sample a safe bounded-mass liquid')
        destination.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest, campaign)
        gs.destroy()
    if not args.prepare_only:
        raise SystemExit(run_campaign(campaign, destination/'collection', args.resume))


if __name__ == '__main__':
    main()
