# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Adapted from scripts/pace/plot_trajectory.py: explicit files, actual timestamps,
# encoder-frame arrays, position/velocity panels, no latest-mean guessing.
from pathlib import Path
import numpy as np
from .data import Recording


def plot(c, recording_path, trajectory_path, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = Recording.load(recording_path).canonical(c)
    with np.load(trajectory_path, allow_pickle=False) as tr:
        Path(out).mkdir(parents=True, exist_ok=True)
        for j, name in enumerate(c["joint_names"]):
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
            for ax, key, unit in zip(axes, ("q", "dq"), ("rad", "rad/s")):
                ax.plot(r.arrays["state_t"], r.arrays[key][:, j], label="measured")
                ax.plot(tr["t"], tr[key][:, j], label="evaluated model")
                if key == "q":
                    ax.step(
                        r.arrays["command_t"],
                        r.arrays["q_des"][:, j],
                        where="post",
                        alpha=0.5,
                        label="published target",
                    )
                ax.set_ylabel(unit)
                ax.legend()
                ax.grid()
            axes[-1].set_xlabel("Monotonic seconds (no alignment)")
            fig.suptitle(name + " — " + r.meta["source"])
            fig.tight_layout()
            fig.savefig(Path(out) / f"joint_{j:03d}.png")
            plt.close(fig)
