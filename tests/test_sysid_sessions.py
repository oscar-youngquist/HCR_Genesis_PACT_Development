"""Session scheduling/persistence regressions; no SDK, physics or hardware motion."""
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sysid.cli import main
from sysid.config import ROOT, load_config
from sysid.data import Recording, write_json
from sysid.protocol import expand_protocol
from sysid.sessions import SessionStore
from sysid.trajectory import Excitation


@pytest.fixture(params=["williams", "random"])
def collection_args(tmp_path, request):
    """Use the same four-condition CLI with short, small-motion test waveforms."""
    c = load_config()
    c["excitation"].update(duration=0.12, ramp_s=0.12, settle_s=0.02)
    c["excitation_amplitude"] = [0.005] * len(c["joint_names"])
    protocol = dict(
        version=2,
        order=request.param,
        gain_profiles=list(c["gain_profiles"]),
        pairs=[
            dict(
                id="test",
                kind="chirp",
                feedforward=dict(
                    amplitude=0.1, f0=0.7, f1=1.3, phase=0.2, seed=2301, slew_limit=2.0
                ),
            )
        ],
    )
    if request.param == "random":
        protocol["order_seed"] = 2302
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, protocol)
    c["default_protocol"] = str(protocol_path)
    config_path = tmp_path / "config.json"
    write_json(config_path, c)
    return (
        [
            "--config",
            str(config_path),
            "collect",
            "--robot-id",
            "serial-one",
            "--out",
            str(tmp_path / "dataset"),
        ],
        c,
        protocol,
    )


def ledger(store):
    return json.loads(store.path.read_text())


def test_random_order_reproducible_complete_and_waveforms_unchanged(collection_args):
    _, c, protocol = collection_args
    balanced = dict(protocol, order="williams")
    balanced.pop("order_seed", None)
    baseline = {spec["trial_id"]: spec for _, spec in expand_protocol(c, balanced)}
    shuffled = dict(protocol, order="random", order_seed=2302)
    orders = []
    for index in range(8):
        trials = expand_protocol(c, shuffled, index)
        order = [s["trial_id"] for _, s in trials]
        orders.append(tuple(order))
        assert set(order) == set(baseline) and len(order) == 4
        assert order == [s["trial_id"] for _, s in expand_protocol(c, shuffled, index)]
        for ordinal, (_, spec) in enumerate(trials):
            schedule = spec["schedule"]
            assert schedule["method"] == "random"
            assert schedule["ordinal"] == ordinal
            assert schedule["seed_entropy"] == [2302, index]
            assert schedule["condition_order"] == [
                f"{s['gain_profile']}/{s['excitation_mode']}" for _, s in trials
            ]
            # Ordering must not change gains, position waves or FF realizations.
            assert {k: v for k, v in spec.items() if k != "schedule"} == {
                k: v for k, v in baseline[spec["trial_id"]].items() if k != "schedule"
            }
    assert len(set(orders)) > 1


@pytest.mark.parametrize("seed", [None, -1, True, 1.5])
def test_random_order_requires_explicit_valid_seed(collection_args, seed):
    _, c, protocol = collection_args
    protocol = dict(protocol, order="random", order_seed=seed)
    with pytest.raises(ValueError, match="order_seed"):
        expand_protocol(c, protocol)


def test_default_durations_and_protocol_override():
    c = load_config()
    protocol = json.loads((ROOT / c["default_protocol"]).read_text())
    assert c["excitation"]["duration"] == 30.0
    assert protocol["pairs"][0]["position"]["duration"] == 30.0
    for tc, spec in expand_protocol(c, protocol):
        assert tc["excitation"]["ramp_s"] == 3.0
        assert tc["excitation"]["settle_s"] == 1.0
        assert tc["excitation"]["f0"] == 0.1
        assert tc["excitation"]["f1"] == 1.5
        assert tc["excitation_amplitude"] == c["excitation_amplitude"]
        assert Excitation(tc, tc["home"], trial=spec).duration == 39.0
    # Protocol duration deliberately takes precedence; config-only changes must
    # not accidentally lengthen a user-supplied short diagnostic protocol.
    overridden = copy.deepcopy(protocol)
    overridden["pairs"][0]["position"]["duration"] = 2.0
    for tc, spec in expand_protocol(c, overridden):
        assert tc["excitation"]["duration"] == 2.0
        assert Excitation(tc, tc["home"], trial=spec).duration == 11.0
    assert c["excitation"]["duration"] == 30.0
    assert protocol["pairs"][0]["feedforward"]["seed"] == 2301


def test_persistent_increment_and_unfinished_reservation(tmp_path):
    store = SessionStore(tmp_path, "serial", "dry-run")
    assert store.preview()[0:2] == (0, "session_0000")
    assert not store.scope.exists()
    first = store.reserve()
    first.finish("completed")
    # Emulate abrupt termination: no finish call, even an empty session burns 1.
    second = SessionStore(tmp_path, "serial", "dry-run").reserve()
    third = SessionStore(tmp_path, "serial", "dry-run").reserve()
    assert [first.index, second.index, third.index] == [0, 1, 2]
    third.finish("aborted", "test interruption")
    state = ledger(store)
    assert state["next_index"] == 3
    assert [entry["status"] for entry in state["sessions"].values()] == [
        "completed",
        "reserved",
        "aborted",
    ]
    assert len(list(store.scope.glob("session_*"))) == 3


def _reserve_process(root):
    """Separate processes exercise actual OS locks, including concurrent finishes."""
    reservation = SessionStore(root, "serial", "dry-run").reserve()
    reservation.finish("completed")
    return reservation.index, str(reservation.out)


def test_concurrent_atomic_allocation(tmp_path):
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(_reserve_process, [str(tmp_path)] * 12))
    assert sorted(index for index, _ in results) == list(range(12))
    assert len({path for _, path in results}) == 12
    state = ledger(SessionStore(tmp_path, "serial", "dry-run"))
    assert state["next_index"] == 12
    assert all(entry["status"] == "completed" for entry in state["sessions"].values())


def test_source_robot_and_dataset_separation(tmp_path):
    stores = [
        SessionStore(tmp_path, "serial", mode)
        for mode in ("dry-run", "isaaclab", "hardware")
    ]
    stores += [
        SessionStore(tmp_path, "different-serial", "dry-run"),
        SessionStore(tmp_path / "different-dataset", "serial", "dry-run"),
        SessionStore(tmp_path, "../serial", "dry-run"),
    ]
    reservations = [store.reserve() for store in stores]
    assert all(r.index == 0 for r in reservations)
    assert len({r.out for r in reservations}) == len(stores)
    assert all(r.out.is_relative_to(tmp_path) for r in reservations)
    stores[0].reserve()
    assert [ledger(s)["next_index"] for s in stores] == [2, 1, 1, 1, 1, 1]
    # This test only allocates filesystem names; no hardware adapter is created.


def test_never_overwrite_and_missing_counter_fails_closed(tmp_path):
    store = SessionStore(tmp_path, "serial", "dry-run")
    first = store.reserve()
    first.finish("completed")
    unexpected = store.scope / "session_0001"
    unexpected.mkdir()
    marker = unexpected / "keep.txt"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        store.reserve()
    assert ledger(store)["sessions"]["1"]["status"] == "aborted"
    assert marker.read_text() == "preserve"
    assert store.reserve().index == 2
    store.path.unlink()
    with pytest.raises(ValueError, match="counter is missing"):
        store.reserve()


def test_auto_cli_increment_order_metadata_and_exactly_one_session(
    collection_args, tmp_path, capsys
):
    args, c, protocol = collection_args
    for index in range(2):
        main(args)
        store = SessionStore(tmp_path / "dataset", "serial-one", "dry-run")
        state = ledger(store)
        assert state["next_index"] == index + 1
        entry = state["sessions"][str(index)]
        assert entry["status"] == "completed"
        paths = list(Path(entry["output"]).glob("*.npz"))
        assert len(paths) == 4
        expected = {
            spec["trial_id"]: spec for _, spec in expand_protocol(c, protocol, index)
        }
        for path in paths:
            r = Recording.load(path).validate(c)
            spec = expected[r.meta["trial_id"]]
            assert r.meta["session_id"] == f"session_{index:04d}"
            assert r.meta["session_index"] == index
            assert r.meta["trial_spec"]["schedule"] == spec["schedule"]
            assert r.meta["session_status_path"] == str(store.path)
            np.testing.assert_allclose(
                r.arrays["kp"], c["gain_profiles"][spec["gain_profile"]]["kp"]
            )
        output = capsys.readouterr().out
        assert f"Session: session_{index:04d}; index: {index}" in output
        assert " -> ".join(expected) in output
    assert len(list(store.scope.glob("session_*"))) == 2


def test_order_uses_reserved_index_if_preflight_races(
    collection_args, tmp_path, monkeypatch
):
    args, c, protocol = collection_args
    original = SessionStore.reserve

    def raced_reserve(store):
        other = original(store)
        other.finish("aborted", "other concurrent invocation")
        return original(store)

    monkeypatch.setattr(SessionStore, "reserve", raced_reserve)
    main(args)
    store = SessionStore(tmp_path / "dataset", "serial-one", "dry-run")
    entry = ledger(store)["sessions"]["1"]
    for path in Path(entry["output"]).glob("*.npz"):
        r = Recording.load(path)
        assert r.meta["session_index"] == 1
        assert r.meta["trial_spec"]["schedule"]["session_index"] == 1
        assert (
            r.meta["trial_spec"]["schedule"]["condition_order"]
            == expand_protocol(c, protocol, 1)[0][1]["schedule"]["condition_order"]
        )


@pytest.mark.parametrize(
    "error", [OSError("injected disk failure"), KeyboardInterrupt()]
)
def test_aborted_cli_burns_index_and_preserves_partial_data(
    collection_args, tmp_path, monkeypatch, error
):
    args, _, _ = collection_args
    original = Recording.save
    calls = []

    def fail_second(recording, path):
        calls.append(path)
        if len(calls) == 2:
            raise error
        return original(recording, path)

    with monkeypatch.context() as m:
        m.setattr(Recording, "save", fail_second)
        with pytest.raises(type(error)):
            main(args)
    store = SessionStore(tmp_path / "dataset", "serial-one", "dry-run")
    entry = ledger(store)["sessions"]["0"]
    assert entry["status"] == "aborted"
    assert type(error).__name__ in entry["error"]
    original_bytes = calls[0].read_bytes()
    assert len(list(Path(entry["output"]).glob("*.npz"))) == 1
    main(args)
    assert ledger(store)["sessions"]["1"]["status"] == "completed"
    assert calls[0].read_bytes() == original_bytes


def test_preview_and_help_do_not_consume_indices(collection_args, tmp_path):
    args, _, _ = collection_args
    store = SessionStore(tmp_path / "dataset", "serial-one", "dry-run")
    for _ in range(2):
        main(args + ["--preview"])
    assert not store.scope.exists()
    preview = json.loads((tmp_path / "dataset/preview.json").read_text())
    assert len(preview) == 4
    assert all(p["session_index"] == 0 for p in preview)
    with pytest.raises(SystemExit) as result:
        main(args + ["--help"])
    assert result.value.code == 0
    assert not store.scope.exists()
    main(args)
    before = store.path.read_bytes()
    main(args + ["--preview"])
    assert store.path.read_bytes() == before
    preview = json.loads((tmp_path / "dataset/preview.json").read_text())
    assert all(p["session_index"] == 1 for p in preview)
    main(args + ["--mode", "hardware", "--preview"])
    assert not SessionStore(
        tmp_path / "dataset", "serial-one", "hardware"
    ).scope.exists()


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--session", "manual"], "Supply both"),
        (["--session-index", "3"], "Supply both"),
        (["--session-index", "-1", "--session", "bad"], "nonnegative"),
        (["--joints", "unknown"], "Protocol owns"),
        (["--mode", "hardware"], "hardware"),
    ],
)
def test_argument_and_authorization_failures_precede_reservation(
    collection_args, monkeypatch, extra, match
):
    args, _, _ = collection_args

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Reservation must follow all argument/preflight/authorization checks"
        )

    monkeypatch.setattr(SessionStore, "reserve", forbidden)
    with pytest.raises((ValueError, PermissionError), match=match):
        main(args + extra)


def test_bad_waveform_precedes_reservation(collection_args, monkeypatch, tmp_path):
    args, _, protocol = collection_args
    protocol["pairs"][0]["position"] = {"duration": -1}
    bad_path = tmp_path / "bad.json"
    write_json(bad_path, protocol)

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid waveform must not reserve an index")

    monkeypatch.setattr(SessionStore, "reserve", forbidden)
    with pytest.raises(ValueError):
        main(args + ["--protocol", str(bad_path)])


def test_explicit_overrides_and_diagnostic_keep_original_layout(
    collection_args, tmp_path
):
    args, c, protocol = collection_args
    out = tmp_path / "dataset"
    main(args + ["--session", "operator-session", "--session-index", "7"])
    paths = list(out.glob("*.npz"))
    assert len(paths) == 4
    for path in paths:
        r = Recording.load(path)
        assert r.meta["session_id"] == "operator-session"
        assert r.meta["session_index"] == 7
        assert r.meta["trial_spec"]["schedule"]["session_index"] == 7
    assert (
        json.loads((out / "session_status.json").read_text())["status"] == "completed"
    )
    assert not SessionStore(out, "serial-one", "dry-run").scope.exists()
    original = {p: p.read_bytes() for p in paths}
    with pytest.raises(ValueError, match="already exists"):
        main(args + ["--session", "operator-session", "--session-index", "7"])
    assert original == {p: p.read_bytes() for p in paths}
    diagnostic = tmp_path / "diagnostic.npz"
    main(
        args
        + [
            "--session",
            "diagnostic-session",
            "--trial",
            "diagnostic",
            "--out",
            str(diagnostic),
        ]
    )
    assert Recording.load(diagnostic).meta["session_id"] == "diagnostic-session"
    assert not (tmp_path / "session_status.json").exists()


def test_status_write_failure_leaves_burned_incomplete_index(tmp_path, monkeypatch):
    import sysid.sessions as sessions

    store = SessionStore(tmp_path, "serial", "dry-run")
    reservation = store.reserve()

    def broken(*args):
        raise OSError("disk disconnected")

    with monkeypatch.context() as m:
        m.setattr(sessions, "_atomic_json", broken)
        with pytest.raises(OSError):
            reservation.finish("completed")
    assert ledger(store)["sessions"]["0"]["status"] == "reserved"
    assert store.reserve().index == 1


def test_diagnostic_preview_cannot_overwrite_recording(collection_args, tmp_path):
    args, _, _ = collection_args
    out = tmp_path / "diagnostic.npz"
    command = args + ["--trial", "test", "--session", "diagnostic", "--out", str(out)]
    main(command)
    before = out.read_bytes()
    with pytest.raises(ValueError, match="Preview output already exists"):
        main(command + ["--preview"])
    assert out.read_bytes() == before


def test_legacy_wrapper_inherits_automatic_collection(collection_args, tmp_path):
    args, _, _ = collection_args
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "legged_gym/scripts/sysid/run_go2_sysid.py"),
            *args,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    store = SessionStore(tmp_path / "dataset", "serial-one", "dry-run")
    state = ledger(store)
    assert state["next_index"] == 1
    assert state["sessions"]["0"]["status"] == "completed"
    assert len(list(store.scope.glob("session_*/*.npz"))) == 4
