"""Small GPU SPH/rigid-floor runtime check, not a policy evaluation."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.steps <= 200:
        parser.error("smoke steps must be in [1,200]")
    import genesis as gs
    import torch
    gs.init(backend=gs.gpu, seed=1, logging_level="warning")
    scene = gs.Scene(show_viewer=False,
                     sim_options=gs.options.SimOptions(dt=.005, substeps=2),
                     sph_options=gs.options.SPHOptions(particle_size=.025,
                         lower_bound=(-.5, -.5, -.1), upper_bound=(.5, .5, .6)))
    scene.add_entity(morph=gs.morphs.Box(size=(.5, .5, .04), pos=(0, 0, -.02), fixed=True),
                     material=gs.materials.Rigid(needs_coup=True, coup_softness=.005))
    liquid = scene.add_entity(morph=gs.morphs.Box(size=(.15, .15, .1), pos=(0, 0, .16)),
                             material=gs.materials.SPH.Liquid(rho=1000., mu=.001, gamma=.072))
    started = time.perf_counter()
    scene.build()
    initial = liquid.get_particles_pos().clone()
    torch.cuda.synchronize()
    built = time.perf_counter()
    for _ in range(args.steps):
        scene.step()
    final = liquid.get_particles_pos()
    torch.cuda.synchronize()
    assert torch.isfinite(final).all()
    assert final[..., 2].mean() < initial[..., 2].mean(), "Liquid did not fall under gravity"
    assert final[..., 2].min() > -.03, "Liquid penetrated the rigid floor"
    result = {"steps": args.steps, "dt": .005, "particles": initial.numel() // 3,
              "initial_mean_z": initial[..., 2].mean().item(), "final_mean_z": final[..., 2].mean().item(),
              "minimum_z": final[..., 2].min().item(), "build_seconds": built-started,
              "step_seconds_including_first_kernel_compilation": time.perf_counter()-built,
              "gpu": torch.cuda.get_device_name(0),
              "scope": "SPH gravity and rigid-floor coupling only; no robot or policy"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    gs.destroy()


if __name__ == "__main__":
    main()
