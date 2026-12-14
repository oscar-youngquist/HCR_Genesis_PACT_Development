# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified from PACE optim/cma_es.py: numpy orchestration, complete resumable
# state, immutable provenance, evaluated candidates paired with trajectories.
"""Bounded normalized CMA-ES; covariance describes search, not uncertainty."""
from pathlib import Path
from copy import deepcopy
import importlib.metadata
import pickle
import platform
import random
import sys
import time
import numpy as np
from .config import ROOT, ParameterSpace, digest, file_digest
from .replay import evaluate, evaluate_scores
from .fit_logging import FitLog, write_progress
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
    generations=200,
    population=4096,
    seed=0,
    resume=False,
    velocity_weight=0.0,
    velocity_scale=1.0,
    allow_incomplete=False,
    *,
    sigma=0.5,
    epsilon=0.01,
    tensorboard=True,
    save_optimization_process=False,
):
    try:
        from cmaes import CMA
    except ImportError as exc:
        raise RuntimeError("Install the sysid extra: cmaes==0.12.0") from exc
    if generations < 1 or population < 4 or velocity_weight < 0 or velocity_scale <= 0:
        raise ValueError("Invalid optimizer/objective settings")
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Invalid CMA sigma/epsilon")
    coverage = require_coverage(c, [r.meta for r in recordings], allow_incomplete)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Persist native numerical readbacks separately from fitted physical values.
    # Resume still checks the complete immutable config/source fingerprint below.
    if hasattr(backend, "audit"):
        from .data import write_json
        write_json(out / "backend_audit.json", backend.audit)
    path = out / "checkpoint.pkl"
    space = ParameterSpace(c)
    settings = dict(
        population=population,
        sigma=sigma,
        epsilon=epsilon,
        scoring="streaming-timestamp-quadrature-v1",
        save_optimization_process=save_optimization_process,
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
            sigma=sigma,
            bounds=np.tile([-1.0, 1.0], (len(space.entries), 1)),
            seed=seed,
            population_size=population,
        )
        state = dict(
            version=2,
            fingerprint=fingerprint,
            provenance=provenance_data,
            settings=settings,
            generation=0,
            coverage=coverage,
            best=None,
            archive=[],
            history=[],
            progress=[],
            stop_reason="running",
            trajectory_export="pending",
            optimizer=optimizer,
        )
    log = FitLog(out, space.labels, state["generation"], tensorboard)
    try:
        log.message(
            f"PACE CMA-ES population={population} generations={generations} "
            f"sigma={sigma} epsilon={epsilon} trials={len(recordings)}"
        )
        if resume:
            write_progress(out, state)
        while state["generation"] < generations:
            # PACE's relative population spread is an optimization stop, not an
            # uncertainty estimate. A stopped run remains stopped on resume.
            if state.get("stop_reason") == "pace_relative_spread":
                break
            started = time.monotonic()
            x = np.array([optimizer.ask() for _ in range(population)])
            p = space.decode(x)
            scores = evaluate_scores(
                backend,
                c,
                recordings,
                p,
                velocity_weight,
                velocity_scale,
                progress=log.progress,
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
            state["history"].append(scores.tolist())
            state["generation"] += 1
            state["trajectory_export"] = "pending"
            spread = relative_score_spread(scores)
            state["stop_reason"] = (
                "pace_relative_spread"
                if epsilon > 0 and spread < epsilon
                else "generation_budget"
                if state["generation"] >= generations
                else "running"
            )
            state["progress"].append(
                dict(
                    generation=state["generation"],
                    min_score=float(scores.min()),
                    mean_score=float(scores.mean()),
                    max_score=float(scores.max()),
                    best_fit=state["best"]["score"],
                    relative_spread=spread,
                    generation_seconds=time.monotonic() - started,
                    best_parameters=state["best"]["parameters"],
                    population_mean=p.mean(axis=0).tolist(),
                    population_std=p.std(axis=0).tolist(),
                )
            )
            # Keep the stronger pre-existing convergence assessment for bootstrap
            # evidence. A PACE spread stop alone must not certify uncertainty.
            state["convergence"] = convergence_diagnostic(
                state["history"], c, optimizer_converged(optimizer)
            )
            if save_optimization_process:
                folder = out / "generations"
                folder.mkdir(exist_ok=True)
                # Small O(population * parameter_count) file, never trajectories.
                target = folder / f"{state['generation']:06d}.npz"
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream, parameters=p, normalized=x, scores=scores
                    )
                tmp.replace(target)
            state.update(optimizer_rng=optimizer._rng.get_state(), rng=rng_state())
            save_checkpoint(path, state)
            write_progress(out, state)
            log.generation(state, p, scores)
        # Replay only the evaluated winner for export. Never pair an unevaluated
        # CMA mean with another candidate's trajectory (an upstream inconsistency).
        log.message("Replaying the evaluated best model for trajectory export")
        score, trajectories, _ = evaluate(
            backend,
            c,
            recordings,
            [state["best"]["parameters"]],
            velocity_weight,
            velocity_scale,
        )
        if not np.isclose(score[0], state["best"]["score"], rtol=1e-3, atol=1e-9):
            raise RuntimeError(
                f"Best-model replay score {score[0]} differs from scored candidate "
                f"{state['best']['score']}; refusing mismatched trajectory export"
            )
        state["best_trajectories"] = [
            {k: (v[0] if k != "t" else v) for k, v in tr.items()} for tr in trajectories
        ]
        save_trajectories(
            out / "best_fit_trajectories.npz",
            state["best"]["parameters"],
            state["best_trajectories"],
        )
        # The exact trajectory score is recorded separately from the search score
        # so rounding differences do not change resume's candidate selection.
        state["best"]["trajectory_score"] = float(score[0])
        state["trajectory_export"] = "complete"
        write_progress(out, state)
        log.message(
            f"Finished: {state['stop_reason']}; best_fit={state['best']['score']:.7g}"
        )
        return state
    except BaseException as error:
        log.message(
            f"Fit interrupted: {type(error).__name__}: {error}; resume last complete checkpoint"
        )
        raise
    finally:
        log.close()


def relative_score_spread(scores):
    """PACE (max-min)/min, defined at a perfect-zero population as well."""
    minimum, maximum = float(np.min(scores)), float(np.max(scores))
    return (maximum - minimum) / max(abs(minimum), 1e-15)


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
