"""Held-out selection, grouped bootstrap refits, identifiability and frozen export.

No function interprets CMA covariance or optimizer-seed spread as uncertainty.
A plausible ensemble is an empirical distribution over complete vectors.
"""
from pathlib import Path
import json
import numpy as np
from .config import ParameterSpace, UNITS, digest
from .data import load_split, write_json
from .optim import fit, provenance, save_trajectories
from .replay import evaluate
from .protocol import trial_weights, condition_key, condition_weights


def batched_evaluate(backend, c, recordings, parameters, **kwargs):
    scores, trajectories, reports = [], [], []
    for start in range(0, len(parameters), backend.capacity):
        s, t, r = evaluate(
            backend,
            c,
            recordings,
            parameters[start : start + backend.capacity],
            **kwargs,
        )
        scores.extend(s)
        trajectories.append(t)
        reports.append(r)
    return np.asarray(scores), trajectories, reports


def bootstrap(
    backend,
    c,
    manifest_path,
    out,
    repeats=20,
    generations=200,
    population=4096,
    seed=1,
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
    if repeats < 1:
        raise ValueError("Bootstrap repeat count must be positive")
    manifest, recordings = load_split(manifest_path, c, "fit", allow_incomplete)
    group_by = manifest["group_by"]

    def group(r):
        return (
            r.meta["session_id"]
            if group_by == "session_id"
            else (r.meta["session_id"], r.meta["trial_id"])
        )

    groups = sorted({group(r) for r in recordings})
    if len(groups) < 2:
        raise ValueError(
            "Bootstrap needs >=2 independent fit groups; retain prior uncertainty"
        )
    rng = np.random.default_rng(seed)
    results = []
    for i in range(repeats):
        indices = rng.integers(len(groups), size=len(groups))
        sample = [r for j in indices for r in recordings if group(r) == groups[j]]
        run = Path(out) / f"refit_{i:04d}"
        state = fit(
            backend,
            c,
            sample,
            run,
            provenance(c, manifest),
            generations,
            population,
            seed + i,
            resume=resume and (run / "checkpoint.pkl").exists(),
            velocity_weight=velocity_weight,
            velocity_scale=velocity_scale,
            allow_incomplete=allow_incomplete,
            sigma=sigma,
            epsilon=epsilon,
            tensorboard=tensorboard,
            save_optimization_process=save_optimization_process,
        )
        results.append(
            dict(
                groups=[groups[j] for j in indices],
                parameters=state["best"]["parameters"],
                score=state["best"]["score"],
                checkpoint_fingerprint=state["fingerprint"],
                convergence=state["convergence"],
                coverage=state["coverage"],
                trial_modes=[r.meta["excitation_mode"] for r in sample],
            )
        )
        write_json(
            Path(out) / "bootstrap.json",
            dict(
                version=1,
                method="whole-group refit",
                seed=seed,
                manifest_hash=digest(manifest),
                config_hash=digest(c),
                independent_groups=len(groups),
                coverage=manifest["coverage"],
                objective=dict(
                    velocity_weight=velocity_weight, velocity_scale=velocity_scale
                ),
                refits=results,
            ),
        )
    # Refit each operating condition rather than interpret optimizer seed spread.
    condition_refits = []
    for i, condition in enumerate(sorted({r.meta["condition"] for r in recordings})):
        subset = [r for r in recordings if r.meta["condition"] == condition]
        run = Path(out) / f"condition_{i:04d}"
        state = fit(
            backend,
            c,
            subset,
            run,
            provenance(c, manifest),
            generations,
            population,
            seed + i,
            resume=resume and (run / "checkpoint.pkl").exists(),
            velocity_weight=velocity_weight,
            velocity_scale=velocity_scale,
            allow_incomplete=allow_incomplete,
            sigma=sigma,
            epsilon=epsilon,
            tensorboard=tensorboard,
            save_optimization_process=save_optimization_process,
        )
        condition_refits.append(
            dict(
                condition=condition,
                convergence=state["convergence"],
                coverage=state["coverage"],
                independent_groups=len({group(r) for r in subset}),
                parameters=state["best"]["parameters"],
                score=state["best"]["score"],
            )
        )
    evidence = json.loads((Path(out) / "bootstrap.json").read_text())
    evidence["condition_refits"] = condition_refits
    write_json(Path(out) / "bootstrap.json", evidence)
    return results


def sensitivity(backend, c, recordings, parameters):
    """Finite-difference residual Jacobian in normalized parameter coordinates.

    Delay perturbations span >=one physics step. SVD right vectors expose
    joint parameter tradeoffs; all null directions are retained, including
    underdetermined cases. This is a local diagnostic, not a confidence interval.
    """
    space = ParameterSpace(c)
    x = space.encode(parameters)
    weights = trial_weights(c, [r.meta for r in recordings])
    columns = []
    for j, (kind, _, _) in enumerate(space.entries):
        h = (
            max(0.02, 2 * c["timing"]["physics_dt"] / np.ptp(space.bounds[j]))
            if kind == "delay"
            else 0.02
        )
        plus, minus = x.copy(), x.copy()
        plus[j] = min(1, x[j] + h)
        minus[j] = max(-1, x[j] - h)
        _, trs, _ = evaluate(backend, c, recordings, space.decode([minus, plus]))
        # Weight by state hold duration and trial duration (position objective).
        chunks = []
        for r, tr, weight in zip(recordings, trs, weights):
            t = r.arrays["state_t"]
            dt = np.diff(t)
            w = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2] / (t[-1] - t[0])
            chunks.append(
                (
                    (tr["q"][1] - tr["q"][0])
                    * np.sqrt(weight * w[:, None])
                    / (plus[j] - minus[j])
                ).ravel()
            )
        columns.append(np.concatenate(chunks))
    jac = np.stack(columns, axis=1)
    _, s, v = np.linalg.svd(jac, full_matrices=jac.shape[0] < jac.shape[1])
    s = np.pad(s, (0, max(0, jac.shape[1] - len(s))))
    norms = np.linalg.norm(jac, axis=0)
    correlation = (jac.T @ jac) / np.maximum(norms[:, None] * norms[None, :], 1e-20)
    return dict(
        labels=space.labels,
        singular_values=s.tolist(),
        right_vectors=v.tolist(),
        sensitivity_norms=norms.tolist(),
        residual_column_cosines=correlation.tolist(),
        weak_rank=int(np.sum(s <= max(s[0] * 1e-3, 1e-10))),
        boundary_hits=[space.labels[j] for j in np.flatnonzero(np.abs(x) >= 0.98)],
        caveat="Local finite differences; delays are step-quantized. Not parameter uncertainty.",
    )


def timing_mismatch(r, tr, max_lag=0.04):
    """Diagnostic only: compare derivative residual over lags, never realign scores."""
    t = r.arrays["state_t"]
    lags = np.linspace(-max_lag, max_lag, 41)
    valid = (t >= t[0] + max_lag) & (t <= t[-1] - max_lag)
    if valid.sum() < 3:
        return [None] * len(r.meta["joint_names"])
    result = []
    for j in range(len(r.meta["joint_names"])):
        if np.std(r.arrays["dq"][valid, j]) < 1e-4:
            result.append(None)
            continue
        scores = [
            np.mean(
                (
                    np.interp(t[valid] + lag, t, tr["dq"][:, j])
                    - r.arrays["dq"][valid, j]
                )
                ** 2
            )
            for lag in lags
        ]
        result.append(float(lags[np.argmin(scores)]))
    return result


def comparison(backend, c, recordings, parameters):
    space = ParameterSpace(c)
    _, trs, reports = evaluate(
        backend, c, recordings, np.array([space.nominal, parameters])
    )
    results = []
    for r, tr, m in zip(recordings, trs, reports):
        row = dict(
            session_id=r.meta["session_id"],
            trial_id=r.meta["trial_id"],
            condition=r.meta["condition"],
            source=r.meta["source"],
            excitation_mode=r.meta["excitation_mode"],
            gain_profile=r.meta["gain_profile"],
            gain_excitation=condition_key(
                r.meta["gain_profile"], r.meta["excitation_mode"]
            ),
            joint_names=c["joint_names"],
        )
        for i, label in enumerate(("nominal", "identified")):
            row[label] = dict(
                position_rmse=np.sqrt(m["position_mse"][i]).tolist(),
                velocity_rmse=np.sqrt(m["velocity_mse"][i]).tolist(),
                timing_mismatch_s=timing_mismatch(
                    r, {k: v[i] if k != "t" else v for k, v in tr.items()}
                ),
            )
        results.append(row)
    return results


def acceptable_models(fit_scores, val_scores, tolerance, absolute_tolerance):
    """Intersect predeclared fit AND validation criteria; never exempt a winner."""
    if not np.isfinite(fit_scores).all() or not np.isfinite(val_scores).all():
        raise ValueError("Nonfinite selection scores")
    fit_limit = float(np.min(fit_scores) * (1 + tolerance) + absolute_tolerance)
    val_limit = float(np.min(val_scores) * (1 + tolerance) + absolute_tolerance)
    mask = (fit_scores <= fit_limit) & (val_scores <= val_limit)
    if not mask.any():
        raise ValueError(
            "Empty acceptable model set: fit and validation criteria conflict; collect evidence or revise predeclared criteria in a new experiment"
        )
    best = int(np.flatnonzero(mask)[np.argmin(val_scores[mask])])
    return mask, best, dict(fit_limit=fit_limit, validation_limit=val_limit)


def grouped_metrics(rows, c):
    """Condition-balanced per-joint metrics, with deployment gains highlighted.

    Squared per-trial RMSE is time-averaged MSE. Applying the same cell weights
    as fitting makes the aggregate consistent with the position objective.
    Timing diagnostics remain unaligned and individually inspectable.
    """

    def summarize(subset):
        weights = trial_weights(c, subset)
        result = {}
        for label in ("nominal", "identified"):
            result[label] = {
                metric: np.sqrt(
                    np.sum(
                        np.square([r[label][metric] for r in subset])
                        * weights[:, None],
                        axis=0,
                    )
                ).tolist()
                for metric in ("position_rmse", "velocity_rmse")
            }
            result[label]["timing_mismatch_s_by_trial"] = [
                r[label]["timing_mismatch_s"] for r in subset
            ]
        return result

    result = {
        "aggregate": summarize(rows),
        "aggregation": "balanced gain/excitation cell means",
    }
    for field in (
        "gain_excitation",
        "gain_profile",
        "excitation_mode",
        "condition",
        "session_id",
    ):
        result[field] = {
            value: summarize([r for r in rows if r[field] == value])
            for value in sorted({r[field] for r in rows})
        }
    deployment = c["deployment_gain_profile"]
    result["deployment"] = dict(
        gain_profile=deployment,
        gains=c["gain_profiles"][deployment],
        metrics=result["gain_profile"].get(deployment),
        status="reported"
        if deployment in result["gain_profile"]
        else "MISSING: deployment gains untested",
    )
    return result


def ensemble_validation(backend, c, recordings, parameters):
    """Evaluate every frozen vector without selecting or pruning on these data.

    The ensemble is discrete: predictive ranges and coverage are empirical
    diagnostics, not calibrated confidence intervals or hardware validation.
    """
    rows, predictions = [], []
    for i, p in enumerate(parameters):
        comparison_rows = comparison(backend, c, recordings, p)
        rows.append(
            dict(
                index=i,
                parameter_hash=digest(p),
                results=comparison_rows,
                grouped_metrics=grouped_metrics(comparison_rows, c),
            )
        )
        _, tr, _ = evaluate(backend, c, recordings, [p])
        predictions.append(tr)
    coverage = []
    for j, r in enumerate(recordings):
        row = dict(
            session_id=r.meta["session_id"],
            trial_id=r.meta["trial_id"],
            condition=r.meta["condition"],
            excitation_mode=r.meta["excitation_mode"],
            gain_profile=r.meta["gain_profile"],
            gain_excitation=condition_key(
                r.meta["gain_profile"], r.meta["excitation_mode"]
            ),
        )
        for k in ("q", "dq"):
            values = np.stack([trs[j][k][0] for trs in predictions])
            low, high = np.quantile(values, [0.05, 0.95], axis=0)
            row[k] = dict(
                empirical_90pct_range_mean_width=np.mean(high - low, axis=0).tolist(),
                observed_sample_coverage=np.mean(
                    (r.arrays[k] >= low) & (r.arrays[k] <= high), axis=0
                ).tolist(),
            )
        coverage.append(row)
    return dict(
        models=rows,
        predictive_diagnostics=coverage,
        calibrated=False,
        note="Complete frozen ensemble evaluated; no test-based selection or pruning",
    )


def empirical_dependence(models):
    centered = models - models.mean(axis=0)
    covariance = centered.T @ centered / max(len(models) - 1, 1)
    scale = np.sqrt(np.diag(covariance))
    denominator = scale[:, None] * scale[None, :]
    correlation = np.divide(
        covariance, denominator, out=np.zeros_like(covariance), where=denominator > 0
    )
    return dict(
        covariance=covariance.tolist(),
        correlation=[
            [
                float(correlation[i, j]) if denominator[i, j] > 0 else None
                for j in range(len(scale))
            ]
            for i in range(len(scale))
        ],
        source="retained complete plausible parameter vectors, NOT CMA covariance",
    )


def freeze(
    backend,
    c,
    manifest_path,
    fit_dir,
    out,
    bootstrap_path=None,
    tolerance=0.25,
    absolute_tolerance=1e-5,
    allow_incomplete=False,
):
    """Select using validation, then freeze content-addressed model before test."""
    if tolerance < 0 or absolute_tolerance < 0:
        raise ValueError("Invalid predeclared plausibility tolerance")
    manifest, val = load_split(manifest_path, c, "validation", allow_incomplete)
    _, train = load_split(manifest_path, c, "fit", allow_incomplete)
    f = json.loads((Path(fit_dir) / "fit.json").read_text())
    if f["provenance"] != provenance(c, manifest):
        raise ValueError("Fit provenance differs from current data/config/code/runtime")
    candidates = [row["parameters"] for row in f["archive"]] + [
        ParameterSpace(c).nominal.tolist()
    ]
    evidence = None
    if bootstrap_path:
        evidence = json.loads(Path(bootstrap_path).read_text())
        if evidence["manifest_hash"] != digest(manifest) or evidence[
            "config_hash"
        ] != digest(c):
            raise ValueError("Bootstrap provenance mismatch")
        if evidence["objective"] != {
            k: f["settings"][k] for k in ("velocity_weight", "velocity_scale")
        }:
            raise ValueError("Bootstrap objective differs from fit")
        candidates += [row["parameters"] for row in evidence["refits"]]
        candidates += [
            row["parameters"] for row in evidence.get("condition_refits", [])
        ]
    # Evaluated generation winners and complete refits preserve dependence. No
    # independent marginal resampling or covariance-as-uncertainty shortcut.
    candidates = np.unique(np.asarray(candidates), axis=0)
    settings = f["settings"]
    scores, _, _ = batched_evaluate(
        backend,
        c,
        val,
        candidates,
        velocity_weight=settings["velocity_weight"],
        velocity_scale=settings["velocity_scale"],
    )
    best = int(np.argmin(scores))
    p = candidates[best]
    diag = sensitivity(backend, c, train, p)
    # Explore whole-vector tradeoff directions across the configured domain.
    # This broadens weak directions without destroying parameter dependence.
    # Keep only models whose FULL fit and validation replays remain plausible.
    space = ParameterSpace(c)
    center = space.encode(p)
    profiles = []
    for direction in np.asarray(diag["right_vectors"]):
        for sign in (-1.0, 1.0):
            d = direction * sign
            room = np.where(
                d > 1e-12,
                (1 - center) / np.maximum(d, 1e-12),
                np.where(d < -1e-12, (-1 - center) / np.minimum(d, -1e-12), np.inf),
            )
            distance = float(np.min(room))
            for fraction in (0.5, 1.0):
                profiles.append(
                    space.decode(np.clip(center + fraction * distance * d, -1, 1))
                )
    candidates = np.unique(np.vstack([candidates, profiles]), axis=0)
    objective = {k: settings[k] for k in ("velocity_weight", "velocity_scale")}
    scores, _, _ = batched_evaluate(backend, c, val, candidates, **objective)
    fit_scores, _, _ = batched_evaluate(backend, c, train, candidates, **objective)
    mask, best, limits = acceptable_models(
        fit_scores, scores, tolerance, absolute_tolerance
    )
    p = candidates[best]
    plausible = candidates[mask]
    diag = sensitivity(backend, c, train, p)
    diag["profile_candidate_count"] = len(candidates)
    diag["plausible_count"] = len(plausible)
    diag["condition_variation"] = (
        evidence.get("condition_refits", []) if evidence else []
    )
    sufficient = (
        evidence is not None
        and manifest["coverage"]["complete"]
        and f["coverage"]["complete"]
        and all(
            row["coverage"]["complete"]
            for row in evidence["refits"] + evidence.get("condition_refits", [])
        )
        and evidence["independent_groups"] >= 5
        and len(evidence["refits"]) >= 20
        and f.get("convergence", {}).get("assessed_converged", False)
        and all(
            row.get("convergence", {}).get("assessed_converged", False)
            for row in evidence["refits"]
        )
        and all(
            row.get("convergence", {}).get("assessed_converged", False)
            for row in evidence.get("condition_refits", [])
        )
        and diag["weak_rank"] == 0
        and not diag["boundary_hits"]
        and len(plausible) >= 3
    )
    space = ParameterSpace(c)
    validation = comparison(backend, c, val, p)
    bundle = dict(
        version=1,
        config=c,
        robot_id=manifest["robot_id"],
        manifest_hash=digest(manifest),
        provenance=f["provenance"],
        parameter_labels=space.labels,
        units=UNITS,
        nominal=space.nominal.tolist(),
        identified=p.tolist(),
        ensemble=plausible.tolist(),
        sampler="uniform_complete_vector",
        dependence=empirical_dependence(plausible),
        empirical_bounds=np.stack(
            [plausible.min(axis=0), plausible.max(axis=0)], axis=1
        ).tolist(),
        empirical_bounds_status="range of retained vectors; not confidence bounds; never replace priors",
        prior_bounds=space.bounds.tolist(),
        tested_conditions=sorted({r.meta["condition"] for r in train + val}),
        excitation_modes=sorted({r.meta["excitation_mode"] for r in train + val}),
        condition_weights=condition_weights(c),
        gain_profiles=c["gain_profiles"],
        deployment_gain_profile=c["deployment_gain_profile"],
        coverage=manifest["coverage"],
        coverage_status="complete"
        if manifest["coverage"]["complete"]
        else "INCOMPLETE: exploratory override; missing conditions unvalidated",
        optimizer_convergence=f.get("convergence"),
        simulator_mappings=dict(
            armature="PhysX joint armature kg m^2",
            damping="PhysX viscous friction N m s/rad; drive damping zero",
            friction="PhysX equal static/dynamic joint Coulomb friction N m; not ground friction",
            delay="seconds; first physics step at or after delayed publication",
            bias="physical q = encoder q + bias; PD uses encoder q",
            controller="one explicit PD + FF effort calculation; fixed gains and nominal link inertias",
        ),
        marginal_bounds=space.bounds.tolist(),
        marginal_bounds_status="conservative configured prior; never sample independently",
        uncertainty_status="empirical bootstrap ensemble; no coverage guarantee"
        if sufficient
        else "insufficient evidence; retain full configured prior, ensemble may under-cover",
        source_status="synthetic"
        if all(r.meta["source"] != "hardware" for r in train + val)
        else "hardware in-air; final test pending",
        validated=False,
        scope="Only tested fixed-base in-air conditions; no ground-contact fidelity claim",
        validation=validation,
        validation_grouped_metrics=grouped_metrics(validation, c),
        validation_ensemble=ensemble_validation(backend, c, val, plausible.tolist()),
        diagnostics=diag,
        bootstrap=evidence,
        validation_selection=dict(
            score=float(scores[best]),
            fit_score=float(fit_scores[best]),
            **limits,
            retained_fit_scores=fit_scores[mask].tolist(),
            retained_validation_scores=scores[mask].tolist(),
            relative_tolerance=tolerance,
            absolute_tolerance=absolute_tolerance,
        ),
        fit_fingerprint=f["fingerprint"],
    )
    bundle["model_hash"] = digest(bundle)
    if Path(out).exists():
        raise ValueError("Frozen model already exists")
    write_json(out, bundle)
    _, trs, _ = evaluate(backend, c, val, [p])
    save_trajectories(
        Path(out).with_suffix(".trajectories.npz"),
        p,
        [{k: v[0] if k != "t" else v for k, v in tr.items()} for tr in trs],
    )
    return bundle


def read_bundle(path, c):
    b = json.loads(Path(path).read_text())
    check = dict(b)
    expected = check.pop("model_hash")
    if digest(check) != expected or digest(b["config"]) != digest(c):
        raise ValueError("Frozen bundle integrity/config mismatch")
    return b


def final_test(backend, c, manifest_path, bundle_path, out, allow_incomplete=False):
    b = read_bundle(bundle_path, c)
    manifest, recordings = load_split(manifest_path, c, "test", allow_incomplete)
    if digest(manifest) != b["manifest_hash"]:
        raise ValueError("Final-test split mismatch")
    if provenance(c, manifest) != b["provenance"]:
        raise ValueError(
            "Final-test code/runtime/config provenance differs from frozen model"
        )
    if Path(out).exists():
        raise ValueError("Final-test report exists; do not reuse it for selection")
    rows = comparison(backend, c, recordings, b["identified"])
    result = dict(
        model_hash=b["model_hash"],
        manifest_hash=b["manifest_hash"],
        scope=b["scope"],
        status="synthetic check"
        if all(r.meta["source"] != "hardware" for r in recordings)
        else "held-out in-air comparison; inspect metrics",
        results=rows,
        grouped_metrics=grouped_metrics(rows, c),
        ensemble=ensemble_validation(backend, c, recordings, b["ensemble"]),
        frozen_ensemble_hash=digest(b["ensemble"]),
        tested_conditions=sorted({r.meta["condition"] for r in recordings}),
        physical_validation=False,
        evidence_status=b["uncertainty_status"],
        coverage=manifest["coverage"],
        coverage_status=b["coverage_status"],
    )
    write_json(out, result)
    return result


def sample_ensemble(bundle, count, seed=0, allow_insufficient=False):
    if "insufficient" in bundle["uncertainty_status"] and not allow_insufficient:
        raise ValueError(
            "Insufficient uncertainty evidence; explicit exploratory opt-in required"
        )
    models = np.asarray(bundle["ensemble"])
    if count < 1 or models.ndim != 2 or not np.isfinite(models).all():
        raise ValueError("Invalid ensemble/count")
    return models[np.random.default_rng(seed).integers(len(models), size=count)].copy()
