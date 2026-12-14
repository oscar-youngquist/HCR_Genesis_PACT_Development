"""Audited fixed-vector offline factorial replay, with no fitting/test-data path.

Original fit provenance is checked against its archived source and current assets.
Numerical experiment code changes are explicit, allowlisted, diffed and frozen
in a separate ledger. The original fit/recording/config hashes are never rewritten.
"""
import argparse
import difflib
import json
from pathlib import Path
import shutil
import tarfile
import numpy as np
from .config import ROOT, load_config, file_digest, digest, ParameterSpace
from .data import load_split, write_json, Recording
from .simulation_settings import CASES
from .offline_replay import replay_recordings, recording_windows, window_metrics

# Only numerical backend/replay changes are permitted relative to the fit. All
# other original algorithm/controller/asset files must still match byte-for-byte.
CHANGED = {"sysid/adapters/isaaclab.py", "sysid/replay.py"}
ADDED = {
    "sysid/simulation_settings.py",
    "sysid/offline_replay.py",
    "sysid/offline_experiment.py",
    "sysid/offline_report.py",
}


def source_audit(fit, archive):
    changes = {}
    patch = []
    with tarfile.open(archive, "r:gz") as tar:
        for name, expected in fit["provenance"]["files"].items():
            path = ROOT / name
            if name.startswith("sysid/"):
                old = tar.extractfile(name).read()
                import hashlib

                if hashlib.sha256(old).hexdigest() != expected:
                    raise ValueError("Archived fit source hash mismatch: " + name)
            else:
                if file_digest(path) != expected:
                    raise ValueError("Fit asset changed: " + name)
                continue
            new = path.read_bytes()
            if new != old:
                if name not in CHANGED:
                    raise ValueError("Unapproved fit source change: " + name)
                changes[name] = dict(
                    fit_sha256=expected, current_sha256=file_digest(path)
                )
                patch.extend(
                    difflib.unified_diff(
                        old.decode().splitlines(True),
                        new.decode().splitlines(True),
                        fromfile="fit/" + name,
                        tofile="experiment/" + name,
                    )
                )
    sources = {
        str(p.relative_to(ROOT)): file_digest(p)
        for p in sorted((ROOT / "sysid").rglob("*.py"))
    }
    extra = set(sources) - set(fit["provenance"]["files"])
    if not extra <= ADDED:
        raise ValueError(f"Unexpected experiment source files: {extra-ADDED}")
    return dict(changed=changes, added=sorted(extra), source_hashes=sources), "".join(
        patch
    )


def training_audit():
    """Static task-adapter resolution, complemented by live PhysX readback.

    Do not import the training task registry (which creates task configs and
    imports policy/QP modules). Read the actual class assignments via AST instead.
    """
    import ast

    files = [
        "legged_gym/envs/go2/go2_hard_pact/go2_hard_pact_config.py",
        "legged_gym/envs/go2/go2_hard_pact/ablation_configs.py",
        "legged_gym/envs/base/legged_robot_config.py",
        "legged_gym/simulator/isaaclab_simulator.py",
        "legged_gym/simulator/isaaclab_simulator_pact.py",
    ]

    def values(path, classes):
        node = ast.parse((ROOT / path).read_text())
        for name in classes:
            node = next(
                x for x in node.body if isinstance(x, ast.ClassDef) and x.name == name
            )
        return {
            x.targets[0].id: ast.literal_eval(x.value)
            for x in node.body
            if isinstance(x, ast.Assign)
            and isinstance(x.targets[0], ast.Name)
            and isinstance(x.value, (ast.Constant, ast.Dict))
        }

    control = values(files[0], ["GO2HardPACTCfg", "control"])
    physx = values(files[2], ["LeggedRobotCfg", "sim", "physx"])
    # Fail if the inheritance/cap route changes rather than silently assuming it.
    adapter = (ROOT / files[1]).read_text()
    sim = (ROOT / files[3]).read_text()
    assert "class physx(LeggedRobotCfg.sim.physx)" in adapter
    assert (
        "GO2HardPACTCfg.sim.dt = GO2HardPACTCfg.control.dt / GO2HardPACTCfg.control.decimation"
        in (ROOT / files[0]).read_text()
    )
    for k in ["position", "velocity"]:
        assert (
            f'max_{k}_iteration_count=self._sim_params["physx"]["num_{k}_iterations"]'
            in sim
        )
    return dict(
        method="AST config assignments + inspected backend inheritance/cap setters; no training launched",
        files={p: file_digest(ROOT / p) for p in files},
        command_dt=control["dt"],
        decimation=control["decimation"],
        physics_dt=control["dt"] / control["decimation"],
        kp=control["stiffness"],
        kd=control["damping"],
        solver_type=physx["solver_type"],
        position_iterations=physx["num_position_iterations"],
        velocity_iterations=physx["num_velocity_iterations"],
        scene_max_position_iterations=physx["num_position_iterations"],
        scene_max_velocity_iterations=physx["num_velocity_iterations"],
    )


def prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    fit = json.loads(Path(args.fit).read_text())
    c = load_config(args.config)
    m = json.loads(Path(args.manifest).read_text())
    if c != fit["provenance"]["config"] or m != fit["provenance"]["manifest"]:
        raise ValueError("Original fit config/manifest required")
    frozen = json.loads(Path(args.frozen).read_text())
    best = fit["best"]
    assert (
        frozen["models"][0]["model"] == "top_01"
        and frozen["models"][0]["parameters"] == best["parameters"]
    )
    assert frozen["fit_sha256"] == file_digest(args.fit) and best["generation"] == 85
    assert c["timing"]["command_dt"] == 0.02
    ledger, patch = source_audit(fit, args.fit_source)
    for split in ("fit", "validation"):
        load_split(
            args.manifest, c, split
        )  # Strict immutable data check; test files never opened.
    audit = training_audit()
    assert audit["physics_dt"] == 0.005 and (
        audit["position_iterations"],
        audit["velocity_iterations"],
    ) == (4, 0)
    inputs = {
        k: dict(
            path=str(Path(getattr(args, k)).resolve()),
            sha256=file_digest(getattr(args, k)),
        )
        for k in ["fit", "config", "manifest", "frozen", "fit_source"]
    }
    plan = dict(
        version=1,
        inputs=inputs,
        parameters=best["parameters"],
        generation_zero_based=85,
        cases={k: v.to_dict() for k, v in CASES.items()},
        sources=ledger,
        training=audit,
        splits=["fit", "validation"],
        test_data_used=False,
        decision_rule="Inspect paired D-A changes vs between-session variability, joint/mode consistency; do not infer ground fidelity. No automatic refit.",
        phase_convention="first published command update timestamp + max delay prior +20ms prehistory; phase-only approximation, no trajectory realignment; active bounds sensitivity +/-20ms",
    )
    write_json(out / "plan.json", plan)
    write_json(out / "training_settings.json", audit)
    (out / "source_changes.patch").write_text(patch)
    shutil.copyfile(args.fit_source, out / "fit_time_source.tar.gz")
    print(f"Prepared {out}: fixed generation 85, fit+validation only", flush=True)


def verify_plan(out):
    plan = json.loads((out / "plan.json").read_text())
    for name, item in plan["inputs"].items():
        if file_digest(item["path"]) != item["sha256"]:
            raise ValueError("Experiment input changed: " + name)
    fit = json.loads(Path(plan["inputs"]["fit"]["path"]).read_text())
    audit, _ = source_audit(fit, plan["inputs"]["fit_source"]["path"])
    if audit != plan["sources"]:
        raise ValueError("Experiment source changed after preparation")
    if training_audit() != plan["training"]:
        raise ValueError("Training settings changed after preparation")
    return plan, fit


def run(args):
    from .adapters.isaaclab import IsaacLabBackend
    from .optim import provenance
    from .replay import replay
    from .cli import simulator_failure

    out = Path(args.out)
    plan, fit = verify_plan(out)
    c = load_config(plan["inputs"]["config"]["path"])
    manifest = plan["inputs"]["manifest"]["path"]
    m = json.loads(Path(manifest).read_text())
    entries = []
    records = []
    for split in plan["splits"]:
        _, rr = load_split(manifest, c, split)
        records.extend(rr)
        entries.extend(
            [
                dict(
                    split=split,
                    session_id=r.meta["session_id"],
                    trial_id=r.meta["trial_id"],
                    gain_profile=r.meta["gain_profile"],
                    excitation_mode=r.meta["excitation_mode"],
                    condition=r.meta["condition"],
                )
                for r in rr
            ]
        )
    target = out / ("check_" + args.case if args.check else args.case)
    target.mkdir(exist_ok=False)
    if not args.check and args.case != "A":
        if not json.loads((out / "A" / "results.json").read_text())[
            "baseline_reproduced"
        ]:
            raise ValueError(
                "A must reproduce validation baseline before other experiments"
            )
    backend = None
    try:
        backend = IsaacLabBackend(
            c, capacity=len(records), device=args.device, simulation=CASES[args.case]
        )
        current = provenance(c, m)
        # Runtime, config, manifest and every asset must equal original provenance.
        # Only the audited source delta has a separate explicit experiment ledger.
        for key, value in fit["provenance"].items():
            if key != "files" and current[key] != value:
                raise ValueError("Fit provenance mismatch: " + key)
        for name, h in fit["provenance"]["files"].items():
            if not name.startswith("sysid/") and current["files"][name] != h:
                raise ValueError("Asset provenance mismatch")
        write_json(
            target / "provenance.json",
            dict(
                original_fit=fit["provenance"],
                experiment=current,
                source_ledger=plan["sources"],
                simulation=backend.audit,
            ),
        )
        if args.check:
            short = []
            for r in records[:2]:
                mask = r.arrays["state_t"] <= r.arrays["state_t"][0] + 0.3
                # Retain full command history; shorten only state observations for
                # this explicitly labeled correctness test, never experiment data.
                arrays = {
                    k: (
                        v[mask]
                        if k
                        in [
                            "state_t",
                            "state_seq",
                            "q",
                            "dq",
                            "source_tick",
                            "base_quaternion_wxyz",
                            "base_gyro",
                            "base_accel",
                            "temperature",
                            "voltage",
                            "tau_est",
                        ]
                        else v
                    )
                    for k, v in r.arrays.items()
                }
                short.append(Recording(r.meta, arrays))
            batch = replay_recordings(backend, c, short, plan["parameters"])
            errors = []
            for r, tr in zip(short, batch):
                serial = replay(backend, c, r, [plan["parameters"]])
                errors.append(
                    {k: float(np.max(abs(tr[k] - serial[k][0]))) for k in ("q", "dq")}
                )
                for k in ("q", "dq"):
                    np.testing.assert_allclose(
                        tr[k], serial[k][0], atol=2e-5, rtol=2e-5
                    )
            write_json(
                target / "checks.json",
                dict(
                    status="PASS",
                    batched_vs_serial_max_errors=errors,
                    audit=backend.audit,
                ),
            )
        else:
            if (
                not (out / "check_A" / "checks.json").exists()
                or not (out / "check_D" / "checks.json").exists()
            ):
                raise ValueError("Run focused native checks A and D before full replay")
            print(
                f"{args.case}: replaying {len(records)} independent fit/validation trials in parallel",
                flush=True,
            )
            trajectories = replay_recordings(
                backend,
                c,
                records,
                plan["parameters"],
                lambda i, n: print(f"{args.case} step {i}/{n}", flush=True),
            )
            results = []
            for i, (entry, r, tr) in enumerate(zip(entries, records, trajectories)):
                assert all(np.isfinite(v).all() for v in tr.values())
                windows = recording_windows(r)
                metrics = {
                    k: window_metrics(r, tr, interval)
                    for k, interval in windows.items()
                }
                path = target / (
                    entry["session_id"] + "__" + entry["trial_id"] + ".npz"
                )
                np.savez_compressed(
                    path,
                    **tr,
                    measured_q=r.arrays["q"],
                    measured_dq=r.arrays["dq"],
                    parameters=np.array(plan["parameters"]),
                )
                results.append(
                    dict(
                        **entry,
                        windows=windows,
                        metrics=metrics,
                        trajectory=path.name,
                        trajectory_sha256=file_digest(path),
                    )
                )
            baseline = None
            if args.case == "A":
                rows = [x for x in results if x["split"] == "validation"]
                from .protocol import trial_weights

                weights = trial_weights(c, rows)
                q = float(
                    np.degrees(
                        np.sqrt(
                            np.sum(
                                [
                                    w
                                    * np.mean(
                                        np.square(r["metrics"]["full"]["position_rmse"])
                                    )
                                    for w, r in zip(weights, rows)
                                ]
                            )
                        )
                    )
                )
                dq = float(
                    np.sqrt(
                        np.sum(
                            [
                                w
                                * np.mean(
                                    np.square(r["metrics"]["full"]["velocity_rmse"])
                                )
                                for w, r in zip(weights, rows)
                            ]
                        )
                    )
                )
                baseline = (
                    abs(q - 0.3827013809893609) < 0.0001
                    and abs(dq - 0.1409567848819894) < 0.0001
                )
                if not baseline:
                    raise RuntimeError(f"A baseline mismatch: q={q}, dq={dq}")
            verify_plan(out)
            write_json(
                target / "results.json",
                dict(
                    case=args.case,
                    simulation=backend.audit["simulation"],
                    results=results,
                    baseline_reproduced=baseline,
                    test_data_used=False,
                    complete=True,
                ),
            )
            print(f"{args.case}: COMPLETE", flush=True)
    except BaseException:
        simulator_failure()
    else:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    for key in ["fit", "config", "manifest", "frozen", "fit-source"]:
        p.add_argument("--" + key, required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    else:
        from .offline_report import report

        report(Path(args.out))


if __name__ == "__main__":
    main()
