"""Phase-1 CLI; simulator/SDK dependencies are lazy and hardware is opt-in."""
import argparse
from pathlib import Path
import json
import numpy as np
from .config import ROOT, DEFAULT_CONFIG, ParameterSpace, load_config, validate_config
from .data import Recording, split_recordings, load_split, write_json
from .collection import metadata, dry_run, hardware_authorization, collect_hardware
from .replay import replay, evaluate


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = p.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument(
        "--mode", choices=["dry-run", "isaaclab", "hardware"], default="dry-run"
    )
    collect.add_argument(
        "--out",
        required=True,
        help="Dataset root for automatic sessions; directory for explicit sessions; file for diagnostics",
    )
    collect.add_argument("--robot-id", default="synthetic")
    collect.add_argument(
        "--session",
        help="Explicit session ID (for sessions, also supply --session-index)",
    )
    collect.add_argument(
        "--trial",
        help="Explicit single-trial diagnostic; default is a complete session",
    )
    collect.add_argument(
        "--gain-profile", help="Declared profile for a single diagnostic trial"
    )
    collect.add_argument(
        "--session-index",
        type=int,
        help="Explicit schedule index (also supply --session); default: allocate next",
    )
    collect.add_argument("--allow-incomplete", action="store_true")
    collect.add_argument(
        "--protocol", help="Paired protocol JSON; automatic --out is a dataset root"
    )
    collect.add_argument(
        "--preview",
        action="store_true",
        help="Validate and write a command preview without transport",
    )
    collect.add_argument("--condition", default="ambient")
    collect.add_argument("--joints", nargs="+")
    collect.add_argument("--kind", choices=["sine", "chirp"], default="chirp")
    collect.add_argument("--feedforward", type=float, default=0.0)
    collect.add_argument("--enable-hardware", action="store_true")
    collect.add_argument("--fixture-confirmed", action="store_true")
    collect.add_argument("--interface")
    collect.add_argument("--estop-file")
    collect.add_argument("--device", default="cuda:0")
    split = sub.add_parser("split")
    split.add_argument("recordings", nargs="+")
    split.add_argument("--out", required=True)
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--allow-incomplete", action="store_true")
    split.add_argument(
        "--group", choices=["session_id", "trial_id"], default="session_id"
    )
    for name in ("fit", "bootstrap", "freeze", "validate", "replay", "smoke"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--device", default="cuda:0")
        s.add_argument(
            "--population",
            type=int,
            default=4096 if name in ("fit", "bootstrap") else 16,
        )
        if name in ("fit", "bootstrap", "freeze", "validate"):
            s.add_argument("--manifest", required=True)
            s.add_argument("--allow-incomplete", action="store_true")
        if name in ("fit", "bootstrap"):
            s.add_argument("--generations", type=int, default=200)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--resume", action="store_true")
        if name in ("fit", "bootstrap"):
            s.add_argument("--velocity-weight", type=float, default=0.0)
            s.add_argument("--velocity-scale", type=float, default=1.0)
            s.add_argument("--sigma", type=float, default=0.5)
            s.add_argument(
                "--epsilon",
                type=float,
                default=0.01,
                help="PACE relative score-spread stop; 0 disables",
            )
            s.add_argument("--no-tensorboard", action="store_true")
            s.add_argument("--save-optimization-process", action="store_true")
        if name == "bootstrap":
            s.add_argument("--repeats", type=int, default=20)
        if name == "freeze":
            s.add_argument("--fit-dir", required=True)
            s.add_argument("--bootstrap")
            s.add_argument("--tolerance", type=float, default=0.25)
            s.add_argument("--absolute-tolerance", type=float, default=1e-5)
        if name in ("validate", "replay"):
            s.add_argument("--model", required=name == "validate")
        if name == "replay":
            s.add_argument("--recording", required=True)
    export = sub.add_parser("export")
    export.add_argument("--model", required=True)
    export.add_argument("--report")
    export.add_argument("--out", required=True)
    plot = sub.add_parser("plot")
    plot.add_argument("--recording", required=True)
    plot.add_argument("--trajectory", required=True)
    plot.add_argument("--out", required=True)
    return p


def smoke(backend, c, out):
    """Real IsaacLab collection -> fit -> bootstrap -> freeze -> final test.

    Small synthetic exercise, never evidence about a physical robot. Five
    independent fixture sessions permit a deliberately tiny bootstrap run.
    """
    from .optim import fit, provenance
    from .analysis import bootstrap, freeze, final_test

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    space = ParameterSpace(c)
    truth = space.decode(np.full(len(space.entries), -0.7))
    paths = []
    from .protocol import expand_protocol, required_conditions

    # Same four-condition scheduler as collection, shortened only for this
    # synthetic check. Both profiles share position and independently seeded FF.
    protocol = dict(
        version=2,
        gain_profiles=list(c["gain_profiles"]),
        order="williams",
        pairs=[
            dict(
                id="smoke",
                kind="chirp",
                feedforward=dict(
                    amplitude=0.2, f0=1.1, f1=2.3, phase=0.7, seed=101, slew_limit=4.0
                ),
            )
        ],
    )
    for i in range(5):
        for tc, trial in expand_protocol(c, protocol, i):
            r = dry_run(
                tc,
                metadata(
                    tc,
                    "synthetic-smoke",
                    f"s{i}",
                    trial["trial_id"],
                    "isaaclab-synthetic",
                    f"fixture-{i}",
                ),
                trial=trial,
            )
            r.arrays["dq"][0] = 0.03 * (i + 1)
            tr = replay(backend, c, r, [truth])
            r.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
            repeated = replay(backend, c, r, [truth])
            np.testing.assert_allclose(repeated["q"], tr["q"], atol=2e-5, rtol=1e-5)
            np.testing.assert_allclose(repeated["dq"], tr["dq"], atol=2e-4, rtol=1e-4)
            np.testing.assert_allclose(repeated["dq"][0, 0], 0.03 * (i + 1), atol=1e-6)
            if i == 0:
                # Exercise device-resident online scoring against the established
                # replay+metrics reference for all four excitation conditions.
                from .replay import score_replay, metrics

                candidates = np.stack([truth, space.nominal])
                reference = metrics(r, replay(backend, c, r, candidates), 0.1, 2.0)
                streamed = score_replay(backend, c, r, candidates, 0.1, 2.0)
                for key in ("position_mse", "velocity_mse", "score"):
                    np.testing.assert_allclose(
                        streamed[key], reference[key], rtol=2e-3, atol=1e-6
                    )
            r.meta.update(source="isaaclab-synthetic", synthetic_truth=truth.tolist())
            path = out / f"s{i}-{trial['trial_id']}.npz"
            r.save(path)
            paths.append(path)
    manifest_path = out / "split.json"
    split_recordings(paths, c, manifest_path)
    m, rs = load_split(manifest_path, c, "fit")
    fit(backend, c, rs, out / "fit", provenance(c, m), generations=2, population=4)
    bootstrap(
        backend,
        c,
        manifest_path,
        out / "bootstrap",
        repeats=2,
        generations=1,
        population=4,
    )
    freeze(
        backend,
        c,
        manifest_path,
        out / "fit",
        out / "model.json",
        out / "bootstrap/bootstrap.json",
    )
    final_test(backend, c, manifest_path, out / "model.json", out / "final_test.json")
    write_json(
        out / "smoke.json",
        dict(
            status="PASS: synthetic IsaacLab only",
            api_audit=backend.audit,
            modes=["position_only", "position_ff"],
            synthetic_truth=truth.tolist(),
            session_count=5,
            trial_count=len(paths),
            streaming_scoring_verified=True,
            required_conditions=required_conditions(c),
            physics_dt=c["timing"]["physics_dt"],
            hardware_executed=False,
            rl_executed=False,
        ),
    )


def collect(args, c):
    """Preflight the full session before reserving an index or opening transport.

    One call collects one configured session. Automatic allocation changes only
    identity, output location and condition ordering, never trajectory settings.
    The diagnostic --trial path intentionally keeps its previous file semantics.
    """
    from .protocol import expand_protocol, trial_config
    from .config import digest
    from .sessions import SessionStore, Reservation
    from .adapters import validate_adapter

    is_session = bool(args.protocol or not args.trial)
    automatic = is_session and args.session is None and args.session_index is None
    if args.session_index is not None and args.session_index < 0:
        raise ValueError("--session-index must be nonnegative")
    if (
        is_session
        and not automatic
        and (args.session is None or args.session_index is None)
    ):
        raise ValueError(
            "Supply both --session and --session-index, or omit both for automatic allocation"
        )
    if not is_session and not args.session:
        raise ValueError("Single-trial diagnostics require --session")
    index, name, out = args.session_index, args.session, Path(args.out)
    store = SessionStore(out, args.robot_id, args.mode) if automatic else None
    if store:
        # Merely inspecting the next index consumes nothing. Another process can
        # reserve it during preflight; the authoritative order is set after reserve.
        index, name, out = store.preview()
    if is_session:
        if args.trial or args.joints or args.feedforward or args.gain_profile:
            raise ValueError("Protocol owns trial ids, selected joints and feedforward")
        protocol_path = (
            Path(args.protocol) if args.protocol else ROOT / c["default_protocol"]
        )
        protocol = json.loads(protocol_path.read_text())
        trials = expand_protocol(c, protocol, index, args.allow_incomplete)
        jobs = [(tc, spec, out / f"{spec['trial_id']}.npz") for tc, spec in trials]
        if len({path for _, _, path in jobs}) != len(jobs) or any(
            path.parent != out for _, _, path in jobs
        ):
            raise ValueError(
                "Trial IDs must produce distinct filenames within the session"
            )
    else:
        protocol = None
        spec = {"gain_profile": args.gain_profile or c["default_gain_profile"]}
        jobs = [(trial_config(c, spec), spec, out)]

    recordings = []
    for tc, spec, path in jobs:
        meta = metadata(
            tc,
            args.robot_id,
            name,
            spec.get("trial_id", args.trial),
            args.mode,
            spec.get("condition", args.condition),
        )
        if is_session:
            meta.update(
                protocol=protocol, protocol_hash=digest(protocol), session_index=index
            )
        # All waveform, processed-command, limits and recording-contract validation
        # happens here, before allocation. No transport or simulator is opened.
        r = dry_run(tc, meta, args.joints, args.kind, args.feedforward, trial=spec)
        recordings.append((tc, meta, spec, path, r))
    if args.mode == "hardware":
        validate_adapter(c)
    if args.preview:
        # A diagnostic uses a file path rather than a session directory. Never
        # replace a prior recording with its preview, even before reservation.
        if not is_session and out.exists():
            raise ValueError("Preview output already exists")
        preview = []
        for tc, meta, spec, path, r in recordings:
            a = r.arrays
            preview.append(
                dict(
                    session_id=name,
                    session_index=index,
                    output_directory=str(out),
                    trial=r.meta["trial_spec"],
                    duration_s=float(a["command_t"][-1]),
                    q_min=a["q_des"].min(axis=0).tolist(),
                    q_max=a["q_des"].max(axis=0).tolist(),
                    ff_peak=np.abs(a["tau_ff"]).max(axis=0).tolist(),
                    published_ff_integral=np.sum(
                        a["tau_ff"][:-1] * np.diff(a["command_t"])[:, None], axis=0
                    ).tolist(),
                    source="kinematic preview; no physical validation",
                )
            )
        write_json(Path(args.out) / "preview.json" if is_session else args.out, preview)
        print(
            f"Preview session {name}, index {index}, prospective output {out} (not reserved)"
        )
        print("Trial order: " + " -> ".join(r.meta["trial_id"] for *_, r in recordings))
        print("Preview written; no transport opened and no index consumed", flush=True)
        return
    # Check authorization, paths and every trial before any persistent reservation.
    if not automatic and any(
        path.exists() or path.with_suffix(".journal.jsonl").exists()
        for _, _, _, path, _ in recordings
    ):
        raise ValueError("Collection output already exists")
    if is_session and not automatic and (out / "session_status.json").exists():
        raise ValueError("Session status already exists; use a new output directory")
    if args.mode == "hardware":
        hardware_authorization(
            args.enable_hardware,
            args.robot_id,
            args.fixture_confirmed,
            args.interface,
            args.estop_file,
        )

    reservation = None
    simulator_started = False
    try:
        if is_session:
            reservation = (
                store.reserve()
                if automatic
                else Reservation.explicit(out, name, index, args.robot_id, args.mode)
            )
            index, name, out = reservation.index, reservation.name, reservation.out
            # Reorder preflighted recordings using the *reserved* index. This also
            # handles two invocations that previewed the same index concurrently.
            by_id = {
                r.meta["trial_id"]: (tc, meta, r) for tc, meta, _, _, r in recordings
            }
            recordings = []
            for _, spec in expand_protocol(c, protocol, index, args.allow_incomplete):
                tc, meta, r = by_id[spec["trial_id"]]
                identity = dict(
                    session_id=name,
                    session_index=index,
                    session_status_path=str(reservation.status_path.resolve()),
                )
                meta.update(identity)
                r.meta.update(identity)
                r.meta["trial_spec"]["schedule"] = spec["schedule"]
                recordings.append((tc, meta, spec, out / f"{spec['trial_id']}.npz", r))
        print(f"Session: {name}; index: {index}; output: {out}", flush=True)
        print(
            "Trial order: " + " -> ".join(r.meta["trial_id"] for *_, r in recordings),
            flush=True,
        )
        if args.mode == "hardware":
            tc, meta, spec, path, _ = recordings[0]
            collect_hardware(
                tc,
                meta,
                path,
                args.interface,
                args.estop_file,
                args.joints,
                args.kind,
                args.feedforward,
                enabled=args.enable_hardware,
                fixture_confirmed=args.fixture_confirmed,
                trial=spec,
                session_trials=[
                    (tc, meta, spec, path) for tc, meta, spec, path, _ in recordings
                ],
            )
        elif args.mode == "dry-run":
            for tc, meta, spec, path, r in recordings:
                r.save(path)
            print(
                "Saved dry-run kinematic recordings; not physical validation",
                flush=True,
            )
        else:
            from .adapters.isaaclab import IsaacLabBackend

            simulator_started = True
            backend = IsaacLabBackend(c, capacity=4, device=args.device)
            for tc, meta, spec, path, r in recordings:
                tr = replay(backend, c, r, [ParameterSpace(c).nominal])
                r.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
                r.meta["source"] = "isaaclab-synthetic"
                r.meta["backend_audit"] = backend.audit
                r.validate(c).save(path)
        if reservation:
            reservation.finish("completed")
    except BaseException as error:
        # Includes Ctrl-C. Partial recordings/journals remain for diagnosis; the
        # whole session is incomplete and its index is never returned to the pool.
        if reservation:
            try:
                reservation.finish("aborted", f"{type(error).__name__}: {error}")
            except Exception as status_error:
                # A failed disk may prevent status updates, but the earlier durable
                # 'reserved' entry still burns the index and means incomplete.
                print(f"Could not record abort status: {status_error}", flush=True)
        if simulator_started:
            simulator_failure()
        raise
    else:
        if simulator_started:
            # Kit may terminate the process during close. Persist completion first.
            backend.close()


def simulator_failure():
    """Preserve failure status before native Kit teardown can mask an exception."""
    import os
    import sys
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def main(argv=None):
    args = parser().parse_args(argv)
    c = load_config(args.config)
    if args.action == "collect":
        collect(args, c)
        return
    if args.action == "split":
        split_recordings(
            args.recordings, c, args.out, args.seed, args.group, args.allow_incomplete
        )
        return
    if args.action == "export":
        from .analysis import read_bundle

        b = read_bundle(args.model, c)
        report = json.loads(Path(args.report).read_text()) if args.report else None
        if report and report["model_hash"] != b["model_hash"]:
            raise ValueError("Validation report belongs to another frozen model")
        write_json(
            args.out,
            dict(
                model=b,
                final_test=report,
                validation_claim="None: inspect held-out in-air metrics; no ground-contact claim",
            ),
        )
        return
    if args.action == "plot":
        from .plot import plot

        plot(c, args.recording, args.trajectory, args.out)
        return
    if args.action == "smoke":
        c["excitation"].update(
            duration=0.16, ramp_s=0.12, settle_s=0.02, f0=0.1, f1=0.5
        )
        c["excitation_amplitude"] = [0.01] * len(c["joint_names"])
        validate_config(c)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        write_json(Path(args.out) / "config.json", c)
    from .adapters.isaaclab import IsaacLabBackend

    try:
        backend = IsaacLabBackend(
            c, capacity=max(4, getattr(args, "population", 4)), device=args.device
        )
        if args.action == "replay":
            from .analysis import read_bundle

            p = (
                read_bundle(args.model, c)["identified"]
                if args.model
                else ParameterSpace(c).nominal
            )
            r = Recording.load(args.recording).canonical(c)
            tr = replay(backend, c, r, [p])
            np.savez_compressed(
                args.out,
                parameters=p,
                **{k: v[0] if k != "t" else v for k, v in tr.items()},
            )
        elif args.action == "fit":
            from .optim import fit, provenance

            m, rs = load_split(args.manifest, c, "fit", args.allow_incomplete)
            fit(
                backend,
                c,
                rs,
                args.out,
                provenance(c, m),
                args.generations,
                args.population,
                args.seed,
                args.resume,
                args.velocity_weight,
                args.velocity_scale,
                allow_incomplete=args.allow_incomplete,
                sigma=args.sigma,
                epsilon=args.epsilon,
                tensorboard=not args.no_tensorboard,
                save_optimization_process=args.save_optimization_process,
            )
        elif args.action == "bootstrap":
            from .analysis import bootstrap

            bootstrap(
                backend,
                c,
                args.manifest,
                args.out,
                args.repeats,
                args.generations,
                args.population,
                args.seed,
                args.resume,
                args.velocity_weight,
                args.velocity_scale,
                allow_incomplete=args.allow_incomplete,
                sigma=args.sigma,
                epsilon=args.epsilon,
                tensorboard=not args.no_tensorboard,
                save_optimization_process=args.save_optimization_process,
            )
        elif args.action == "freeze":
            from .analysis import freeze

            freeze(
                backend,
                c,
                args.manifest,
                args.fit_dir,
                args.out,
                args.bootstrap,
                args.tolerance,
                args.absolute_tolerance,
                allow_incomplete=args.allow_incomplete,
            )
        elif args.action == "validate":
            from .analysis import final_test

            final_test(
                backend, c, args.manifest, args.model, args.out, args.allow_incomplete
            )
        elif args.action == "smoke":
            smoke(backend, c, args.out)
    except BaseException:
        # SimulationApp.close() can terminate the process with status zero, even
        # while Python is unwinding an exception. Graceful Kit teardown also
        # crashes in some supported binary builds. At this simulator-only CLI
        # boundary, retain the traceback and nonzero status explicitly; the OS
        # releases native/GPU resources. Last complete checkpoints remain valid.
        simulator_failure()
    else:
        backend.close()


if __name__ == "__main__":
    main()
