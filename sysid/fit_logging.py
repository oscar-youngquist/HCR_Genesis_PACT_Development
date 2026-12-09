# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Adapted from PACE CMAESOptimizer._log/_print_iteration; grouped parameters,
# persistent text/JSON progress, explicit optional TensorBoard dependency.
"""Fit-only diagnostics. Search histograms never represent physical uncertainty."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings
from .data import write_json


class FitLog:
    def __init__(self, out, labels, start_generation, tensorboard=True):
        self.out, self.labels = Path(out), labels
        self.stream = (self.out / "fit.log").open("a", buffering=1)
        self.writer = None
        self.last_progress = 0.0
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(
                    str(self.out / "tensorboard"), purge_step=start_generation + 1
                )
            except ImportError:
                warnings.warn(
                    "TensorBoard unavailable; install the sysid extra. Text/JSON logging remains active."
                )
        self.message(
            f"TensorBoard={'enabled' if self.writer else 'disabled'}; resume generation={start_generation}"
        )

    def message(self, text):
        line = f"{datetime.now(timezone.utc).isoformat()} {text}"
        print(line, flush=True)
        self.stream.write(line + "\n")

    def progress(self, trial, count, recording, elapsed, total):
        now = time.monotonic()
        if elapsed == 0 or elapsed >= total or now - self.last_progress >= 5:
            self.message(
                f"trial={trial+1}/{count} session={recording.meta['session_id']} "
                f"trial_id={recording.meta['trial_id']} replay={min(elapsed,total):.2f}/{total:.2f}s"
            )
            self.last_progress = now

    def generation(self, state, parameters, scores):
        row = state["progress"][-1]
        self.message(
            f"generation={row['generation']} best_fit={row['best_fit']:.7g} "
            f"min={row['min_score']:.7g} mean={row['mean_score']:.7g} "
            f"max={row['max_score']:.7g} spread={row['relative_spread']:.7g} "
            f"elapsed={row['generation_seconds']:.1f}s"
        )
        self.message(
            "Best parameters: "
            + json.dumps(dict(zip(self.labels, state["best"]["parameters"])))
        )
        if self.writer:
            step = row["generation"]
            for key in (
                "best_fit",
                "min_score",
                "max_score",
                "mean_score",
                "relative_spread",
                "generation_seconds",
            ):
                self.writer.add_scalar("fit/" + key, row[key], step)
            self.writer.add_histogram("search/scores", scores, step)
            for i, label in enumerate(self.labels):
                self.writer.add_histogram("search/" + label, parameters[:, i], step)
                self.writer.add_scalar(
                    "best/" + label, state["best"]["parameters"][i], step
                )
            self.writer.flush()

    def close(self):
        if self.writer:
            self.writer.close()
        self.stream.close()


def write_progress(out, state):
    """Checkpoint is authoritative; regenerate JSON snapshots on resume.

    A crash between files cannot duplicate an optimizer update. JSONL contains
    exactly the generations in the last complete checkpoint, with one row per
    generation, and is atomically replaced for safe concurrent monitoring.
    """
    keys = (
        "version",
        "fingerprint",
        "provenance",
        "settings",
        "generation",
        "best",
        "archive",
        "history",
        "convergence",
        "coverage",
        "progress",
        "stop_reason",
        "trajectory_export",
    )
    write_json(Path(out) / "fit.json", {k: state[k] for k in keys if k in state})
    path = Path(out) / "progress.jsonl"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in state["progress"])
    )
    tmp.replace(path)
