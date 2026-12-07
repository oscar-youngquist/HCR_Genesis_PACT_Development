# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified from PACE optim/cma_es.py: numpy orchestration, complete resumable
# state, immutable provenance, evaluated candidates paired with trajectories.
"""Bounded normalized CMA-ES; covariance describes search, not uncertainty."""
from pathlib import Path
import hashlib
from copy import deepcopy
import importlib.metadata
import pickle
import platform
import random
import sys
import numpy as np
from .config import ROOT, ParameterSpace, digest, file_digest
from .replay import evaluate
from .data import write_json
from .protocol import require_coverage, condition_weights


def provenance(c, manifest):
    # Include implementation and every asset dependency, not only the URDF text.
    asset = Path(c["asset_path"])
    if not asset.is_absolute():
        asset = ROOT / asset
    files = list((ROOT / "sysid").rglob("*.py")) + [
        p
        for p in asset.parent.parent.rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    ]
    versions = {}
    for name in ("isaaclab", "isaacsim", "torch", "cmaes", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    runtime_sources = {}
    for name in (
        "isaaclab.assets.articulation.articulation",
        "isaaclab.actuators.actuator_pd",
    ):
        if name in sys.modules:
            runtime_sources[name] = file_digest(sys.modules[name].__file__)
    return dict(
        versions=versions,
        runtime_sources=runtime_sources,
        config=c,
        config_hash=digest(c),
        manifest=manifest,
        manifest_hash=digest(manifest),
        files={
            str(p.relative_to(ROOT))
            if p.is_relative_to(ROOT)
            else str(p): file_digest(p)
            for p in sorted(files)
        },
        python=platform.python_version(),
        numpy=np.__version__,
        cmaes=importlib.metadata.version("cmaes"),
    )


def rng_state():
    state = dict(numpy=np.random.get_state(), python=random.getstate())
    if "torch" in sys.modules:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "torch" in state:
        import torch

        torch.set_rng_state(state["torch"])
        if "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)


def optimizer_converged(optimizer):
    # should_stop also reports divergence/ill-conditioning. Only positive
    # function/step-size termination is admissible as a convergence signal.
    # Inspect a copy: its eigendecomposition may mutate C, breaking exact resume
    # if a diagnostic changes cached optimizer state before pickling.
    probe = deepcopy(optimizer)
    probe.should_stop()
    flat = (
        probe.generation > probe._funhist_term
        and np.ptp(probe._funhist_values) < probe._tolfun
    )
    small = np.all(probe._sigma * np.diag(probe._C) < probe._tolx) and np.all(
        np.abs(probe._sigma * probe._pc) < probe._tolx
    )
    return bool(flat or small)


def convergence_diagnostic(history, c, optimizer_stop=False):
    """Search progress is a gate on bootstrap interpretation, not uncertainty.

    Plateau alone can be premature. Require CMA's termination criterion as well
    as a minimum budget and a stable recent best. Short budget-limited refits
    remain explicitly unresolved and cannot establish experimental variability.
    """
    cfg = c.get("convergence", {})
    window = int(cfg.get("window", 10))
    minimum = int(cfg.get("minimum_generations", 30))
    tolerance = float(cfg.get("relative_improvement", 0.001))
    if window < 2 or minimum < window or not 0 <= tolerance < 1:
        raise ValueError("Invalid convergence assessment settings")
    best = np.minimum.accumulate(np.min(np.asarray(history), axis=1))
    improvement = (
        float((best[-window] - best[-1]) / max(abs(best[-window]), 1e-15))
        if len(best) >= window
        else None
    )
    assessed = (
        len(best) >= minimum
        and improvement is not None
        and improvement <= tolerance
        and optimizer_stop
    )
    return dict(
        assessed_converged=bool(assessed),
        generations=len(best),
        optimizer_stop=bool(optimizer_stop),
        recent_relative_improvement=improvement,
        criteria=dict(
            window=window, minimum_generations=minimum, relative_improvement=tolerance
        ),
        status="termination and plateau observed; local optimum not guaranteed"
        if assessed
        else "optimizer error unresolved; do not interpret refit spread as experimental uncertainty",
    )


def fit(
    backend,
    c,
    recordings,
    out,
    provenance_data,
    generations=30,
    population=16,
    seed=0,
    resume=False,
    velocity_weight=0.0,
    velocity_scale=1.0,
    allow_incomplete=False,
):
    try:
        from cmaes import CMA
    except ImportError as exc:
        raise RuntimeError("Install the sysid extra: cmaes==0.12.0") from exc
    if generations < 1 or population < 4 or velocity_weight < 0 or velocity_scale <= 0:
        raise ValueError("Invalid optimizer/objective settings")
    coverage = require_coverage(c, [r.meta for r in recordings], allow_incomplete)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "checkpoint.pkl"
    space = ParameterSpace(c)
    settings = dict(
        population=population,
        seed=seed,
        velocity_weight=velocity_weight,
        velocity_scale=velocity_scale,
        condition_weights=condition_weights(c),
        allow_incomplete=allow_incomplete,
    )
    fingerprint = digest(
        dict(
            provenance=provenance_data,
            settings=settings,
            trials=[(r.meta["session_id"], r.meta["trial_id"]) for r in recordings],
        )
    )
    if resume:
        # Pickle checkpoints are executable: only load your own local artifacts.
        state = pickle.loads(path.read_bytes())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume dataset/config/code/objective provenance mismatch")
        optimizer = state["optimizer"]
        optimizer._rng.set_state(state["optimizer_rng"])
        restore_rng(state["rng"])
    else:
        if path.exists():
            raise ValueError(
                "Checkpoint exists; use --resume or a new output directory"
            )
        optimizer = CMA(
            mean=np.zeros(len(space.entries)),
            sigma=0.5,
            bounds=np.tile([-1.0, 1.0], (len(space.entries), 1)),
            seed=seed,
            population_size=population,
        )
        state = dict(
            version=1,
            fingerprint=fingerprint,
            provenance=provenance_data,
            settings=settings,
            generation=0,
            coverage=coverage,
            best=None,
            archive=[],
            history=[],
            optimizer=optimizer,
        )
    while state["generation"] < generations:
        x = np.array([optimizer.ask() for _ in range(population)])
        p = space.decode(x)
        scores, trajectories, _ = evaluate(
            backend, c, recordings, p, velocity_weight, velocity_scale
        )
        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Nonfinite objective; checkpoint remains at last complete generation"
            )
        optimizer.tell([(xi, float(score)) for xi, score in zip(x, scores)])
        best_i = int(np.argmin(scores))
        candidate = dict(
            parameters=p[best_i].tolist(),
            score=float(scores[best_i]),
            generation=state["generation"],
        )
        state["archive"].append(candidate)
        if state["best"] is None or candidate["score"] < state["best"]["score"]:
            state["best"] = candidate
            state["best_trajectories"] = [
                {k: (v[best_i] if k != "t" else v) for k, v in tr.items()}
                for tr in trajectories
            ]
        state["history"].append(scores.tolist())
        state["generation"] += 1
        state.update(optimizer_rng=optimizer._rng.get_state(), rng=rng_state())
        state["convergence"] = convergence_diagnostic(
            state["history"], c, optimizer_converged(optimizer)
        )
        save_checkpoint(path, state)
        print(
            f"generation={state['generation']} best_fit={state['best']['score']:.7g}",
            flush=True,
        )
    write_json(
        out / "fit.json",
        {
            k: state[k]
            for k in (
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
            )
        },
    )
    save_trajectories(
        out / "best_fit_trajectories.npz",
        state["best"]["parameters"],
        state["best_trajectories"],
    )
    return state


def save_trajectories(path, parameters, trajectories):
    np.savez_compressed(
        path,
        parameters=np.asarray(parameters),
        **{
            f"trial_{i}_{k}": v
            for i, tr in enumerate(trajectories)
            for k, v in tr.items()
        },
    )
