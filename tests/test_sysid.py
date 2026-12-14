"""Focused synthetic contract tests. The mock rotor is NOT an IsaacLab substitute."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from sysid.config import (
    load_config,
    validate_config,
    ParameterSpace,
    permutation,
    digest,
    gains,
)
from sysid.collection import metadata, dry_run, SafetyGuard, hardware_authorization
from sysid.data import (
    Recording,
    COMMAND_FIELDS,
    split_recordings,
    load_split,
    write_json,
)
from sysid.trajectory import Excitation, CommandProcessor, trapezoid
from sysid.replay import held_commands, replay, metrics, evaluate
from sysid.adapters.isaaclab import apply_parameters, audit_articulation, pd_effort
from sysid.analysis import sample_ensemble, sensitivity


@pytest.fixture
def cfg():
    # Artificial two-joint contract; no additional physical robot is implemented.
    c = load_config()
    c.pop("physical_limits_source")  # This fixture is not the Go2 URDF.
    old = c["joint_names"]
    c["joint_names"] = ["axis_z", "axis_a"]
    for key, value in list(c.items()):
        if isinstance(value, list) and len(value) == len(old):
            c[key] = value[:2]
    c["motor_ids"] = [5, 2]
    c["sign"] = [-1, 1]
    c["phase"] = [0, 1]
    c["excitation_center_offset"] = [0.0, 0.0]
    c["velocity_limit"] = [4.0, 4.0]
    c["ff_limit"] = [1.0, 1.0]
    c["excitation"].update(duration=0.12, ramp_s=0.12, settle_s=0.0, f0=0.1, f1=0.5)
    c["excitation_amplitude"] = [0.005, 0.005]
    for key, spec in c["parameters"].items():
        g = copy.deepcopy(spec["groups"][0])
        g.update(name="shared", joints=c["joint_names"])
        spec["groups"] = [g]
    return validate_config(c)


@pytest.fixture
def record(cfg):
    return dry_run(
        cfg, metadata(cfg, "serial-one", "session", "trial", "synthetic", "cold")
    )


class Rotor:
    """Tiny deterministic fixture for testing orchestration, not robot dynamics."""

    capacity = 16

    def __init__(self, c):
        self.c = c
        self.commands = []

    def reset(self, p, q, dq, quat):
        self.p = p
        self.q = q.copy()
        self.dq = dq.copy()
        self.quat = quat
        self.initial = (q.copy(), dq.copy())

    def state(self):
        return self.q.copy(), self.dq.copy()

    def step(self, command, bias):
        self.commands.append(copy.deepcopy(command))
        tau = pd_effort(
            self.q,
            self.dq,
            command,
            bias,
            np.array(self.c["effort_limit"]),
            np.array(self.c["motor_velocity_limit"]),
        )
        acc = (
            tau - self.p["damping"] * self.dq - self.p["friction"] * np.sign(self.dq)
        ) / (0.1 + self.p["armature"])
        self.dq += self.c["timing"]["physics_dt"] * acc
        self.q += self.c["timing"]["physics_dt"] * self.dq


def test_non12_parameter_groups(cfg):
    s = ParameterSpace(cfg)
    assert len(s.entries) == 4
    p = s.expand(s.nominal)
    assert p["armature"].shape == (1, 2)
    assert permutation(["axis_a", "axis_z"], cfg["joint_names"]) == [1, 0]
    np.testing.assert_allclose(s.decode(s.encode(s.nominal)), s.nominal)


@pytest.mark.parametrize("legacy_tolerance", [None, 0.01, 0.15])
def test_legacy_startup_tolerance_is_ignored_and_metadata_preserved(cfg, legacy_tolerance):
    cfg["startup_position_tolerance_rad"] = legacy_tolerance
    before = digest(cfg)
    validate_config(cfg)
    trajectory = Excitation(cfg, cfg["home"])
    measured = np.asarray(cfg["home"]) + 0.2
    trajectory.check_startup(measured)
    assert digest(cfg) == before
    r = dry_run(cfg, metadata(cfg, "serial", "session", "trial", "synthetic", "cold"))
    r.validate(cfg)


def test_go2_hardware_limits_and_nominal_startup():
    c = load_config()
    np.testing.assert_array_equal(c["q_min"], [-1.0472, -1.5708, -2.7227] * 2 + [-1.0472, -0.5236, -2.7227] * 2)
    np.testing.assert_array_equal(c["q_max"], [1.0472, 3.4907, -0.83776] * 2 + [1.0472, 4.5379, -0.83776] * 2)
    initial = np.asarray(c["home"]).copy()
    initial[9] = -0.574655  # Recorded rear-left hip: outside old collection box.
    trajectory = Excitation(c, c["home"], selected=["FR_thigh_joint"])
    trajectory.bind_initial(initial)
    processor = CommandProcessor(c, initial)
    end = c["excitation"]["ramp_s"] + c["excitation"]["settle_s"]
    for t in np.arange(0, end + 1e-9, c["timing"]["command_dt"]):
        q, ff = trajectory.at(t)
        cmd = processor.update(q, ff)
        assert not np.any(ff)
        SafetyGuard(c).check(t, dict(t=t, q=q, dq=np.zeros(12)), t, cmd)
    np.testing.assert_allclose(q, c["home"])
    trajectory.check_startup(q)
    trajectory.check_startup(initial)
    np.testing.assert_allclose(trajectory.at(trajectory.duration)[0], initial)
    for j, name in enumerate(c["joint_names"]):
        for key, delta in (("q_min", -1e-5), ("q_max", 1e-5)):
            invalid = np.asarray(c["home"]).copy()
            invalid[j] = c[key][j] + delta
            with pytest.raises(ValueError, match=name):
                trajectory.bind_initial(invalid)
            with pytest.raises(ValueError, match=name):
                trajectory.check_startup(invalid)
            with pytest.raises(ValueError, match=name):
                CommandProcessor(c, invalid).update(invalid, np.zeros(12))
            cmd = CommandProcessor(c, c["home"]).update(c["home"], np.zeros(12))
            with pytest.raises(RuntimeError, match=name):
                SafetyGuard(c).check(0, dict(t=0, q=invalid, dq=np.zeros(12)), 0, cmd)


def test_vectorized_feedforward_matches_per_joint_interpolation():
    c = load_config()
    trajectory = Excitation(c, c["home"], feedforward=0.5)
    start = c["excitation"]["ramp_s"] + c["excitation"]["settle_s"]
    samples = np.r_[trajectory.ff_times, np.random.default_rng(42).uniform(
        0, c["excitation"]["duration"], 100)]
    for u in samples:
        _, actual = trajectory.at(start + u)
        expected = [np.interp(u, trajectory.ff_times, trajectory.ff_values[:, j])
                    for j in range(len(c["joint_names"]))]
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-12)


def test_cached_command_gains_do_not_alias_returned_packets(cfg):
    processor = CommandProcessor(cfg, cfg["home"])
    first = processor.update(cfg["home"], [0, 0])
    first["kp"][:] = 0
    first["kd"][:] = 0
    second = processor.update(cfg["home"], [0, 0])
    assert np.all(second["kp"] > 0) and np.all(second["kd"] > 0)


@pytest.mark.parametrize(
    "kind",
    ["unknown", "duplicate", "groups", "units", "nan", "motor", "limits", "timing"],
)
def test_invalid_config(cfg, kind):
    if kind == "unknown":
        cfg["parameters"]["damping"]["groups"][0]["joints"] = ["missing"]
    elif kind == "duplicate":
        cfg["joint_names"] = ["a", "a"]
    elif kind == "groups":
        cfg["parameters"]["friction"]["groups"] *= 2
    elif kind == "units":
        cfg["parameters"]["armature"]["unit"] = "N m s/rad"
    elif kind == "nan":
        cfg["gain_profiles"]["deployment_30"]["kp"] = float("nan")
    elif kind == "motor":
        cfg["motor_ids"] = [1, 1]
    elif kind == "limits":
        cfg["excitation_amplitude"][0] = 5
    elif kind == "timing":
        cfg["timing"]["physics_dt"] = 0
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_permuted_recording(cfg, record):
    original = replay(Rotor(cfg), cfg, record, [ParameterSpace(cfg).nominal])
    record.meta["joint_names"] = record.meta["joint_names"][::-1]
    for k in ("q", "dq") + COMMAND_FIELDS:
        record.arrays[k] = record.arrays[k][:, ::-1]
    changed = replay(Rotor(cfg), cfg, record, [ParameterSpace(cfg).nominal])
    np.testing.assert_allclose(original["q"], changed["q"])


def test_record_roundtrip_and_drops(cfg, record, tmp_path):
    record.arrays["state_seq"][3:] += 2
    p = tmp_path / "r.npz"
    record.save(p)
    r = Recording.load(p).validate(cfg)
    assert r.dropped()["state"] == 2
    with pytest.raises(FileExistsError):
        record.save(p)


@pytest.mark.parametrize("key", ["state_t", "command_t"])
def test_monotonic_timestamps(cfg, record, key):
    record.arrays[key][3] = record.arrays[key][2]
    with pytest.raises(ValueError, match="timestamps"):
        record.validate(cfg)


def test_delay_hold_actual_publication(cfg, record):
    a = record.arrays
    a["q_des"][:] = np.arange(len(a["q_des"]))[:, None]
    t = a["command_t"][23] + 0.0001
    cmd = held_commands(record, t, np.array([[0.003, 0.007]]))
    np.testing.assert_array_equal(cmd["q_des"], [[21, 19]])
    with pytest.raises(ValueError, match="prehistory"):
        held_commands(record, 0, np.array([[0.1, 0.1]]))


def test_nonzero_initial_velocity_bias_sign(cfg, record):
    cfg["parameters"]["bias"] = dict(
        unit="rad",
        groups=[
            dict(
                name="all", joints=cfg["joint_names"], bounds=[-0.1, 0.1], nominal=0.03
            )
        ],
    )
    record.arrays["dq"][0] = [0.8, -0.4]
    b = Rotor(cfg)
    tr = replay(b, cfg, record, [ParameterSpace(cfg).nominal])
    np.testing.assert_allclose(b.initial[0], record.arrays["q"][0][None] + 0.03)
    np.testing.assert_allclose(b.initial[1], [[0.8, -0.4]])
    np.testing.assert_allclose(tr["q"][0, 0], record.arrays["q"][0])
    np.testing.assert_allclose(tr["dq"][0, 0], [0.8, -0.4])
    assert np.max(np.abs(tr["q"][0, 1] - tr["q"][0, 0])) > 0


def test_time_weighted_objective(cfg, record):
    a = record.arrays
    t = np.array([0.05, 0.06, 0.09])
    a.update(state_t=t, q=np.zeros((3, 2)), dq=np.zeros((3, 2)))
    tr = dict(
        q=np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]]), dq=np.ones((1, 3, 2)), t=t
    )
    m = metrics(record, tr, velocity_weight=0.5, velocity_scale=2)
    assert m["position_mse"][0, 0] == pytest.approx(2)
    assert m["score"][0] == pytest.approx(2.25)


class Spy:
    def __init__(self):
        self.calls = []

    def write_joint_armature_to_sim(self, *a, **kw):
        self.calls.append(("armature", a, kw))

    def write_joint_friction_coefficient_to_sim(self, *a, **kw):
        self.calls.append(("friction", a, kw))

    def write_joint_viscous_friction_coefficient_to_sim(self, *a, **kw):
        pass

    def write_joint_dynamic_friction_coefficient_to_sim(self, *a, **kw):
        pass

    def write_joint_stiffness_to_sim(self, *a, **kw):
        self.calls.append(("stiffness", a, kw))

    def write_joint_damping_to_sim(self, *a, **kw):
        self.calls.append(("drive_damping", a, kw))


def test_physical_parameter_application(cfg):
    p = ParameterSpace(cfg).expand(ParameterSpace(cfg).decode(np.zeros(4)))
    robot = Spy()
    apply_parameters(robot, [1, 0], p, 5)
    assert robot.calls[0][1] == (0.0,) and robot.calls[1][1] == (0.0,)
    assert robot.calls[-1][2]["joint_ids"] == [1, 0]
    np.testing.assert_array_equal(
        robot.calls[-1][2]["joint_viscous_friction_coeff"], p["damping"]
    )
    np.testing.assert_array_equal(
        robot.calls[-1][2]["joint_dynamic_friction_coeff"], p["friction"]
    )
    with pytest.raises(RuntimeError, match=">=5"):
        audit_articulation(robot, 4)
    with pytest.raises(RuntimeError):
        audit_articulation(object(), 5)


def test_dc_envelope_braking():
    q = np.zeros((1, 1))
    dq = np.array([[45.0]])
    cmd = dict(q_des=q, dq_des=q, kp=q, kd=q, tau_ff=np.array([[10.0]]))
    np.testing.assert_allclose(
        pd_effort(q, dq, cmd, q, np.array([20.0]), np.array([30.0])), [[-10.0]]
    )


def test_smooth_selected_and_feedforward(cfg):
    tr = Excitation(cfg, cfg["home"], ["axis_z"], "chirp", 0.5)
    for t in np.linspace(0, tr.duration, 200):
        q, ff = tr.at(t)
        assert q[1] == cfg["home"][1]
        assert ff[1] == 0
        assert np.all(np.abs(ff) <= cfg["ff_limit"])
    np.testing.assert_allclose(tr.at(0)[0], cfg["home"])
    np.testing.assert_allclose(tr.at(tr.duration)[0], cfg["home"])
    with pytest.raises(ValueError):
        Excitation(cfg, cfg["home"], ["missing"])


def test_filter_applied_once(cfg):
    cfg["filter_alpha"] = 0.5
    p = CommandProcessor(cfg, [0, 0.8])
    cmd = p.update([0.02, 0.8], [0, 0])
    assert cmd["q_des"][0] == 0.01
    assert cmd["dq_des"].sum() == 0


def save_sessions(cfg, record, tmp_path, count=5):
    paths = []
    for i in range(count):
        for profile in cfg["gain_profiles"]:
            for mode in ("position_only", "position_ff"):
                r = dry_run(
                    cfg,
                    metadata(
                        cfg,
                        record.meta["robot_id"],
                        f"s{i}",
                        f"{profile}-{mode}",
                        "synthetic",
                        record.meta["condition"],
                    ),
                    feedforward=0.1 if mode == "position_ff" else 0.0,
                    trial={"gain_profile": profile},
                )
                path = tmp_path / f"{i}-{profile}-{mode}.npz"
                r.save(path)
                paths.append(path)
    return paths


def test_splits_no_leakage_and_identity(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    p = tmp_path / "split.json"
    m = split_recordings(paths, cfg, p)
    seen = []
    for name in ("fit", "validation", "test"):
        _, rows = load_split(p, cfg, name)
        seen.extend(r.meta["session_id"] for r in rows)
    assert len(seen) == 20 and len(set(seen)) == 5
    m["recordings"][1]["group"] = m["recordings"][0]["group"]
    m["recordings"][1]["split"] = (
        "test" if m["recordings"][0]["split"] != "test" else "fit"
    )
    write_json(p, m)
    with pytest.raises(ValueError, match="leakage"):
        load_split(p, cfg, "fit")


def test_mixed_robots_rejected(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    r = Recording.load(paths[0])
    r.meta["robot_id"] = "another"
    paths[0].unlink()
    r.save(paths[0])
    with pytest.raises(ValueError, match="separately"):
        split_recordings(paths, cfg, tmp_path / "split.json")


def test_final_test_not_opened_by_fit(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    p = tmp_path / "split.json"
    m = split_recordings(paths, cfg, p)
    test = next(row for row in m["recordings"] if row["split"] == "test")
    Path(test["path"]).unlink()
    load_split(p, cfg, "fit")
    with pytest.raises(FileNotFoundError):
        load_split(p, cfg, "test")


def test_correlated_sampling():
    bundle = dict(
        ensemble=[[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]], uncertainty_status="empirical"
    )
    s = sample_ensemble(bundle, 1000, seed=1)
    np.testing.assert_allclose(s[:, 1], 10 * (s[:, 0] + 1))
    bundle["uncertainty_status"] = "insufficient"
    with pytest.raises(ValueError):
        sample_ensemble(bundle, 3)
    assert sample_ensemble(bundle, 3, allow_insufficient=True).shape == (3, 2)


@pytest.mark.parametrize(
    "problem",
    ["stale_state", "stale_command", "estop", "q", "dq", "nan", "effort", "ff"],
)
def test_hardware_guards(cfg, problem):
    g = SafetyGuard(cfg)
    state = dict(t=1.0, q=np.array(cfg["home"]), dq=np.zeros(2))
    cmd = CommandProcessor(cfg, cfg["home"]).update(cfg["home"], [0, 0])
    updated = 1.0
    if problem == "stale_state":
        state["t"] = 0.5
    elif problem == "stale_command":
        updated = 0.5
    elif problem == "estop":
        g.stopped.set()
    elif problem == "q":
        state["q"][0] = 10
    elif problem == "dq":
        state["dq"][0] = 10
    elif problem == "nan":
        state["q"][0] = float("nan")
    elif problem == "effort":
        cmd["kp"][0] = 10000
        cmd["q_des"][0] += 0.1
    elif problem == "ff":
        cmd["tau_ff"][0] = 50
    with pytest.raises(RuntimeError):
        g.check(1.01, state, updated, cmd)


def test_hardware_authorization(tmp_path):
    with pytest.raises(ValueError):
        hardware_authorization(False, "serial", True, "eth0", tmp_path / "stop")
    with pytest.raises(ValueError):
        hardware_authorization(True, "synthetic", True, "eth0", tmp_path / "stop")
    hardware_authorization(True, "serial", True, "eth0", tmp_path / "stop")
    (tmp_path / "stop").touch()
    with pytest.raises(ValueError):
        hardware_authorization(True, "serial", True, "eth0", tmp_path / "stop")


@pytest.mark.parametrize(
    "state_age,command_age,error",
    [(0.10, 0.10, None), (0.14, 0.24, None),
     (0.151, 0.10, "state"), (0.10, 0.251, "command"),
     (-0.001, 0.10, "state"), (0.10, -0.001, "command")],
)
def test_go2_widened_watchdog_boundaries(state_age, command_age, error):
    c = load_config()
    command = CommandProcessor(c, c["home"]).update(c["home"], np.zeros(12))
    state = dict(t=1.0 - state_age, q=c["home"], dq=np.zeros(12))
    guard = SafetyGuard(c)
    if error:
        with pytest.raises(RuntimeError, match=f"{error} timestamp: age=.*limit="):
            guard.check(1.0, state, 1.0 - command_age, command)
    else:
        guard.check(1.0, state, 1.0 - command_age, command)


def test_cma_resume_and_evaluated_pair(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.optim import fit

    b = Rotor(cfg)
    params = ParameterSpace(cfg).decode(np.zeros(4))
    tr = replay(b, cfg, record, [params])
    record.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
    ff = dry_run(
        cfg,
        metadata(cfg, "serial-one", "session", "ff", "synthetic", "cold"),
        feedforward=0.1,
    )
    ff_tr = replay(b, cfg, ff, [params])
    ff.arrays.update(q=ff_tr["q"][0], dq=ff_tr["dq"][0])
    records = [record, ff]
    for mode in ("position_only", "position_ff"):
        r = dry_run(
            cfg,
            metadata(
                cfg, "serial-one", "session", f"reference-{mode}", "synthetic", "cold"
            ),
            feedforward=0.1 if mode == "position_ff" else 0.0,
            trial={"gain_profile": "reference_20"},
        )
        tr = replay(b, cfg, r, [params])
        r.arrays.update(q=tr["q"][0], dq=tr["dq"][0])
        records.append(r)
    a = fit(b, cfg, records, tmp_path / "all", {"data": "fixture"}, 3, 4, 42)
    fit(b, cfg, records, tmp_path / "resume", {"data": "fixture"}, 1, 4, 42)
    r = fit(
        b,
        cfg,
        records,
        tmp_path / "resume",
        {"data": "fixture"},
        3,
        4,
        42,
        resume=True,
    )
    assert a["history"] == r["history"]
    assert len(r["best_trajectories"]) == 4
    assert a["best"] == r["best"]
    score, trs, _ = evaluate(b, cfg, records, [r["best"]["parameters"]])
    assert score[0] == pytest.approx(r["best"]["score"])
    np.testing.assert_allclose(trs[0]["q"][0], r["best_trajectories"][0]["q"])
    with pytest.raises(ValueError, match="provenance"):
        fit(
            b,
            cfg,
            records,
            tmp_path / "resume",
            {"data": "changed"},
            4,
            4,
            42,
            resume=True,
        )


def test_sensitivity_diagnostic(cfg, record):
    result = sensitivity(Rotor(cfg), cfg, [record], ParameterSpace(cfg).nominal)
    assert len(result["singular_values"]) == 4
    assert len(result["boundary_hits"]) == 4


def test_parameter_order_survives_sorted_json(cfg):
    original = ParameterSpace(cfg)
    roundtrip = ParameterSpace(json.loads(json.dumps(cfg, sort_keys=True)))
    assert original.labels == roundtrip.labels
    vector = original.decode(np.linspace(-0.8, 0.8, len(original.labels)))
    for key, value in original.expand(vector).items():
        np.testing.assert_array_equal(value, roundtrip.expand(vector)[key])


def test_missing_publication_rejected(cfg, record):
    record.arrays["command_seq"][2:] += 1
    with pytest.raises(ValueError, match="published"):
        record.validate(cfg)


def test_bootstrap_complete_group_refits(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.analysis import bootstrap

    paths = save_sessions(cfg, record, tmp_path)
    manifest = tmp_path / "split.json"
    split_recordings(paths, cfg, manifest)
    bootstrap(
        Rotor(cfg),
        cfg,
        manifest,
        tmp_path / "boot",
        repeats=2,
        generations=1,
        population=4,
    )
    b = json.loads((tmp_path / "boot/bootstrap.json").read_text())
    assert b["independent_groups"] == 3 and len(b["refits"]) == 2
    assert all(len(row["groups"]) == 3 for row in b["refits"])
    assert all(row["trial_modes"].count("position_ff") == 6 for row in b["refits"])
    assert all(not row["convergence"]["assessed_converged"] for row in b["refits"])
    assert len(b["condition_refits"]) == 1
    assert b["condition_refits"][0]["independent_groups"] == 3


def test_frozen_model_test_provenance(cfg, record, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.optim import fit, provenance
    from sysid.analysis import freeze, read_bundle, final_test

    paths = save_sessions(cfg, record, tmp_path)
    manifest = tmp_path / "split.json"
    split_recordings(paths, cfg, manifest)
    m, rs = load_split(manifest, cfg, "fit")
    b = Rotor(cfg)
    fit(b, cfg, rs, tmp_path / "fit", provenance(cfg, m), 1, 4)
    model = tmp_path / "model.json"
    freeze(b, cfg, manifest, tmp_path / "fit", model)
    frozen = read_bundle(model, cfg)
    assert frozen["validated"] is False
    assert "insufficient" in frozen["uncertainty_status"]
    result = final_test(b, cfg, manifest, model, tmp_path / "final.json")
    assert result["model_hash"] == frozen["model_hash"]
    assert result["frozen_ensemble_hash"] == digest(frozen["ensemble"])
    assert len(result["ensemble"]["models"]) == len(frozen["ensemble"])
    assert set(result["grouped_metrics"]["excitation_mode"]) == {
        "position_only",
        "position_ff",
    }
    assert result["physical_validation"] is False
    assert read_bundle(model, cfg) == frozen
    selection = frozen["validation_selection"]
    assert max(selection["retained_fit_scores"]) <= selection["fit_limit"]
    assert max(selection["retained_validation_scores"]) <= selection["validation_limit"]
    with pytest.raises(ValueError):
        final_test(b, cfg, manifest, model, tmp_path / "final.json")
    changed = json.loads(model.read_text())
    changed["identified"][0] += 0.001
    write_json(model, changed)
    with pytest.raises(ValueError, match="integrity"):
        read_bundle(model, cfg)


def test_transport_mapping_actual_packet_and_estop(cfg):
    from types import SimpleNamespace as NS
    import threading
    from sysid.adapters.go2_transport import Go2Transport

    transport = Go2Transport.__new__(Go2Transport)
    transport.c = cfg
    transport.ids = cfg["motor_ids"]
    transport.sign = np.array(cfg["sign"])
    transport.offset = np.array([0.12, -0.05])
    transport.lock = threading.Lock()
    transport.estop = False
    transport.on_stop = None
    transport.cmd = NS(motor_cmd=[NS(q=0, dq=0, kp=0, kd=0, tau=0) for _ in range(6)])
    transport.crc = NS(Crc=lambda _: 123)
    transmitted = []
    transport.publisher = NS(Write=lambda cmd: transmitted.append(copy.deepcopy(cmd)))
    cmd = CommandProcessor(cfg, cfg["home"]).update([0.0123456789, 0.8], [0.2, -0.1])
    actual = transport.publish(cmd)
    assert len(transmitted) == 1
    for j, i in enumerate(transport.ids):
        motor = transmitted[0].motor_cmd[i]
        assert actual["q_des"][j] == transport.sign[j] * (motor.q - transport.offset[j])
        assert actual["tau_ff"][j] == transport.sign[j] * motor.tau
    assert actual["write_end_t"] >= actual["t"]
    transport.stop()
    assert len(transmitted) == 4
    assert all(m.kp == m.kd == m.tau == 0 for m in transmitted[-1].motor_cmd)
    with pytest.raises(RuntimeError, match="latched"):
        transport.publish(cmd)


def test_hardware_api_requires_enablement(cfg, tmp_path):
    from sysid.collection import collect_hardware

    with pytest.raises(ValueError, match="enable-hardware"):
        collect_hardware(
            cfg,
            metadata(cfg, "serial", "s", "t", "hardware", "cold"),
            tmp_path / "r.npz",
            "eth0",
            tmp_path / "stop",
        )
    assert not list(tmp_path.iterdir())


def test_cli_hardware_denied_before_sdk(tmp_path):
    from sysid.cli import main

    with pytest.raises(ValueError, match="enable-hardware"):
        main(
            [
                "collect",
                "--mode",
                "hardware",
                "--out",
                str(tmp_path / "r.npz"),
                "--session",
                "s",
                "--trial",
                "t",
            ]
        )
    assert not list(tmp_path.iterdir())


def test_independent_update_publication_periods(cfg):
    cfg["timing"]["command_dt"] = 0.001
    cfg["timing"]["publish_dt"] = 0.003
    r = dry_run(cfg, metadata(cfg, "robot", "s", "t", "synthetic", "condition"))
    assert np.max(np.diff(r.arrays["command_update_seq"])) == 3
    assert np.all(r.arrays["command_update_t"] <= r.arrays["command_t"] + 1e-9)


def test_fixture_motion_guard(cfg):
    g = SafetyGuard(cfg)
    state = dict(t=1.0, q=cfg["home"], dq=[0, 0], base_quaternion_wxyz=[1, 0, 0, 0])
    cmd = CommandProcessor(cfg, cfg["home"]).update(cfg["home"], [0, 0])
    g.check(1.0, state, 1.0, cmd)
    state["base_quaternion_wxyz"] = [np.cos(0.1), np.sin(0.1), 0, 0]
    with pytest.raises(RuntimeError, match="fixture"):
        g.check(1.01, state, 1.0, cmd)


def test_go2_excitation_and_motor_configuration_match_nominal_urdf():
    import xml.etree.ElementTree as ET
    from sysid.config import ROOT

    c = load_config()
    tree = ET.parse(ROOT / c["asset_path"])
    joints = {
        j.attrib["name"]: j.find("limit")
        for j in tree.findall("joint")
        if j.attrib["type"] == "revolute"
    }
    assert set(c["joint_names"]) == set(joints)
    for i, name in enumerate(c["joint_names"]):
        limit = joints[name].attrib
        # Hardware ranges are supplied independently of the nominal simulation
        # asset. Require the planned chirp, not the full hardware ROM, to fit it.
        assert (
            float(limit["lower"])
            <= c["home"][i] + c["excitation_center_offset"][i] - c["excitation_amplitude"][i]
            < c["home"][i] + c["excitation_center_offset"][i] + c["excitation_amplitude"][i]
            <= float(limit["upper"])
        )
        assert c["motor_velocity_limit"][i] == float(limit["velocity"])
        assert c["velocity_limit"][i] == float(limit["velocity"])
        assert c["effort_limit"][i] == float(limit["effort"])
        assert c["ff_limit"][i] == float(limit["effort"])
        assert c["q_min"][i] == float(limit["lower"])
        assert c["q_max"][i] == float(limit["upper"])


def test_simulator_cli_exception_cannot_exit_zero(tmp_path):
    import subprocess
    import sys

    # A fake native close that exits zero reproduces Kit's dangerous finally
    # behavior. Failed replay must never call this success-only shutdown.
    script = """
from types import SimpleNamespace
import sysid.adapters.isaaclab as adapter
from sysid.cli import main
adapter.IsaacLabBackend=lambda *a,**k: SimpleNamespace(close=lambda:exit(0))
main(['replay','--recording','/definitely-missing-sysid-record.npz','--out','/tmp/unused.npz'])
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "FileNotFoundError" in result.stderr


def test_recorded_center_offset_is_trial_configuration(cfg, record):
    # Robot-side collection may shift excitation centers between sessions. Its
    # compatibility contract excludes this setting, while the immutable config
    # retains it. No recording bytes need rewriting to replay actual q_des.
    record.meta["config"]["excitation_center_offset"] = [0.0, 0.045]
    record.meta["config_hash"] = digest(record.meta["config"])
    before = copy.deepcopy(record.meta)
    record.validate(cfg)
    assert record.meta == before
    record.meta["config"]["excitation_center_offset"][1] = -0.045
    with pytest.raises(ValueError, match="integrity"):
        record.validate(cfg)


def test_trial_variation_compatible_but_contract_immutable(cfg, record):
    varied = copy.deepcopy(cfg)
    varied["phase"] = [0.2, -0.7]
    varied["excitation_amplitude"] = [0.004, 0.003]
    varied["excitation"]["f1"] = 0.8
    record.validate(varied)
    assert record.meta["config_hash"] == digest(record.meta["config"])
    varied["gain_profiles"]["deployment_30"]["kp"] += 1
    with pytest.raises(ValueError, match="gain profile"):
        record.validate(varied)
    record.meta["config"]["phase"][0] += 1
    with pytest.raises(ValueError, match="integrity"):
        record.validate(cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("units", {}),
        ("sign", [1, 1]),
        ("desired_velocity", "derivative"),
        ("filter_alpha", 0.5),
        ("joint_names", ["axis_a", "axis_z"]),
        ("model_version", "other"),
    ],
)
def test_compatibility_strict(cfg, record, key, value):
    varied = copy.deepcopy(cfg)
    varied[key] = value
    with pytest.raises(ValueError, match="compatibility"):
        record.validate(varied)


def test_independent_zero_mean_ff_and_protocol(cfg):
    from sysid.protocol import expand_protocol

    spec = dict(
        id="pair",
        joints=["axis_z"],
        kind="chirp",
        position=dict(duration=1.0, ramp_s=0.12, settle_s=0.04),
        feedforward=dict(
            amplitude=[0.3, 0.2],
            f0=1.3,
            f1=2.1,
            phase=[0.4, -0.2],
            seed=99,
            slew_limit=1.5,
        ),
    )
    jobs = expand_protocol(cfg, dict(version=2, pairs=[spec]))
    assert [s["excitation_mode"] for _, s in jobs] == [
        "position_only",
        "position_ff",
        "position_ff",
        "position_only",
    ]
    c, ff_spec = jobs[1]
    tr = Excitation(c, c["home"], trial=ff_spec)
    np.testing.assert_allclose(
        trapezoid(tr.ff_values, tr.ff_times, axis=0), 0, atol=1e-15
    )
    assert (
        np.max(np.abs(np.diff(tr.ff_values, axis=0)) / np.diff(tr.ff_times)[:, None])
        <= 1.5 + 1e-10
    )
    assert np.max(np.abs(tr.ff_values[:, 0])) <= 0.3 + 1e-10
    other = copy.deepcopy(c)
    other["phase"] = [1.7, 0.1]
    other["excitation"]["f1"] = 1.2
    different_position = Excitation(other, other["home"], trial=ff_spec)
    np.testing.assert_array_equal(tr.ff_values, different_position.ff_values)
    ff_spec["feedforward"]["seed"] += 1
    assert not np.allclose(
        tr.ff_values, Excitation(c, c["home"], trial=ff_spec).ff_values
    )
    r = dry_run(
        c, metadata(c, "serial", "s", "ff", "synthetic", "cold"), trial=jobs[1][1]
    )
    assert np.all(r.arrays["tau_ff"][:, 1] == 0)
    assert r.meta["trial_spec"]["feedforward"]["seed"] == 100
    impulse = np.sum(
        r.arrays["tau_ff"][:-1] * np.diff(r.arrays["command_t"])[:, None], axis=0
    )
    np.testing.assert_allclose(impulse, 0, atol=1e-12)
    position = dry_run(
        jobs[0][0],
        metadata(jobs[0][0], "serial", "s", "p", "synthetic", "cold"),
        trial=jobs[0][1],
    )
    assert np.all(position.arrays["tau_ff"] == 0)


def test_split_rejects_unpaired_sessions(cfg, record, tmp_path):
    paths = save_sessions(cfg, record, tmp_path)
    with pytest.raises(ValueError, match="condition coverage"):
        split_recordings(paths[:-1], cfg, tmp_path / "missing.json")
    with pytest.raises(ValueError, match="whole session"):
        split_recordings(paths, cfg, tmp_path / "trial.json", group="trial_id")
    m = split_recordings(paths, cfg, tmp_path / "good.json")
    for row in m["recordings"]:
        if row["split"] == "validation":
            row["excitation_mode"] = "position_only"
    write_json(tmp_path / "bad.json", m)
    with pytest.raises(ValueError, match="condition coverage"):
        load_split(tmp_path / "bad.json", cfg, "fit")


def test_mode_weighting_not_trial_count(cfg, record):
    ff = dry_run(
        cfg, metadata(cfg, "serial", "s", "ff", "synthetic", "cold"), feedforward=0.1
    )
    p = [ParameterSpace(cfg).nominal]
    cfg["mode_weights"] = dict(position_only=3.0, position_ff=1.0)
    a, _, _ = evaluate(Rotor(cfg), cfg, [record], p)
    b, _, _ = evaluate(Rotor(cfg), cfg, [ff], p)
    combined, _, _ = evaluate(Rotor(cfg), cfg, [record, ff, ff, ff], p)
    np.testing.assert_allclose(combined, (3 * a + b) / 4)


def test_no_unconditional_best_override():
    from sysid.analysis import acceptable_models

    with pytest.raises(ValueError, match="Empty acceptable"):
        acceptable_models(np.array([100.0, 1.0]), np.array([1.0, 100.0]), 0.1, 0)
    mask, best, _ = acceptable_models(
        np.array([100.0, 1.0, 1.01]), np.array([1.0, 1.05, 1.1]), 0.1, 0
    )
    assert not mask[0] and best == 1


def test_convergence_is_not_bootstrap_uncertainty(cfg):
    from sysid.optim import convergence_diagnostic

    short = convergence_diagnostic([[1.0, 1.0]] * 2, cfg, True)
    assert not short["assessed_converged"]
    stalled = convergence_diagnostic([[1.0, 1.0]] * 40, cfg, False)
    assert not stalled["assessed_converged"]
    progressing = convergence_diagnostic(
        [[1.0 / i, 1.0 / i] for i in range(1, 41)], cfg, True
    )
    assert not progressing["assessed_converged"]


def test_adapter_selection_rejects_unknown_before_sdk(cfg):
    from sysid.adapters import create_transport

    cfg["transport"]["adapter"] = "not_implemented"
    with pytest.raises(ValueError, match="Unsupported transport"):
        create_transport(cfg, "unopened", lambda _: None)


@pytest.mark.parametrize(
    "fault",
    [
        "blocked_log",
        "overflow",
        "write_failure",
        "stale_state",
        "stalled_producer",
        "transport_failure",
        "stalled_transport",
        "estop",
    ],
)
def test_collection_fault_injection(cfg, tmp_path, monkeypatch, fault):
    """All transports below are in-memory fakes; no DDS/SDK/hardware is opened."""
    import threading
    import time
    import io
    import sysid.collection as collection
    import sysid.adapters as adapters

    stopped, release = threading.Event(), threading.Event()
    transports = []

    class FakeTransport:
        def __init__(self, c, interface, on_state, on_stop=None):
            self.estop = False
            self.diagnostics = dict(missed_publication_slots=0)
            self.count = 0
            self.on_stop = on_stop
            transports.append(self)

            def receive():
                seq = 0
                while not stopped.is_set():
                    on_state(
                        dict(
                            t=time.monotonic(),
                            seq=seq,
                            q=c["home"],
                            dq=[0.1] * len(c["home"]),
                            base_quaternion_wxyz=[1, 0, 0, 0],
                        )
                    )
                    seq += 1
                    if fault == "stale_state":
                        return
                    stopped.wait(0.002)

            threading.Thread(target=receive, daemon=True).start()

        def publish(self, cmd):
            self.count += 1
            if self.count == 3:
                if fault == "transport_failure":
                    raise RuntimeError("injected DDS rejection")
                if fault == "stalled_transport":
                    release.wait(2)
                if fault == "estop":
                    self.estop = True
            return dict(
                t=time.monotonic(),
                write_end_t=time.monotonic(),
                **{k: np.asarray(v, dtype=np.float32).tolist() for k, v in cmd.items()},
            )

        def stop(self):
            self.estop = True
            stopped.set()

        def close(self):
            pass

    monkeypatch.setattr(adapters, "create_transport", FakeTransport)
    if fault in ("blocked_log", "overflow", "write_failure"):
        original = collection.AsyncJournal

        class Sink(io.StringIO):
            def write(self, text):
                if fault == "write_failure":
                    raise OSError("injected disk failure")
                release.wait(2)
                return super().write(text)

        def journal(path, on_failure, capacity, timeout):
            return original(
                path,
                on_failure,
                1 if fault == "overflow" else 10000,
                0.03,
                opener=lambda: Sink(),
            )

        monkeypatch.setattr(collection, "AsyncJournal", journal)
    if fault == "stalled_producer":
        update = CommandProcessor.update
        calls = [0]

        def stall(self, *args):
            calls[0] += 1
            if calls[0] == 3:
                release.wait(2)
            return update(self, *args)

        monkeypatch.setattr(CommandProcessor, "update", stall)
    failures = []

    def run():
        try:
            collection.collect_hardware(
                cfg,
                metadata(cfg, "fake-serial", "s", "t", "mock", "cold"),
                tmp_path / "r.npz",
                "fake",
                tmp_path / "estop",
                enabled=True,
                fixture_confirmed=True,
            )
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        # Stop must happen while the producer/writer/transport remains blocked.
        assert stopped.wait(1.0), f"No independent stop for {fault}"
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()
    assert failures and "aborted" in str(failures[0])
    assert not (tmp_path / "r.npz").exists()


def test_paired_cli_preview_and_default_dry_run(cfg, tmp_path, monkeypatch):
    from sysid.cli import main
    import sysid.adapters as adapters

    def never_transport(*args, **kwargs):
        pytest.fail("Preview/dry-run must never open transport")

    monkeypatch.setattr(adapters, "create_transport", never_transport)
    config = tmp_path / "config.json"
    write_json(config, cfg)
    protocol = tmp_path / "protocol.json"
    write_json(
        protocol,
        dict(
            version=2,
            pairs=[
                dict(
                    id="pair",
                    kind="sine",
                    feedforward=dict(
                        amplitude=0.1, f0=0.7, f1=1.3, phase=0.2, seed=4, slew_limit=2.0
                    ),
                )
            ],
        ),
    )
    args = [
        "--config",
        str(config),
        "collect",
        "--protocol",
        str(protocol),
        "--session",
        "s",
        "--session-index",
        "0",
    ]
    main(args + ["--out", str(tmp_path / "preview"), "--preview", "--mode", "hardware"])
    preview = json.loads((tmp_path / "preview/preview.json").read_text())
    assert len(preview) == 4
    assert not list((tmp_path / "preview").glob("*.npz"))
    main(args + ["--out", str(tmp_path / "dry")])
    rs = [Recording.load(p).validate(cfg) for p in (tmp_path / "dry").glob("*.npz")]
    assert {r.meta["excitation_mode"] for r in rs} == {"position_only", "position_ff"}
    assert all(r.meta["source"] == "dry-run-kinematic" for r in rs)
    assert all(r.meta["protocol_hash"] == digest(r.meta["protocol"]) for r in rs)


def test_async_journal_success_preserves_actual_packets(tmp_path):
    import threading
    from sysid.collection import AsyncJournal

    failures = []
    caller = threading.get_ident()

    def opener():
        assert threading.get_ident() != caller
        assert threading.current_thread().name == "sysid-journal"
        return (tmp_path / "stream.jsonl").open("x")

    logger = AsyncJournal(
        tmp_path / "stream.jsonl", failures.append, timeout=1.0, opener=opener
    )
    packet = dict(
        t=1.1234,
        seq=17,
        q_des=[float(np.float32(0.123456789))],
        dq_des=[0.0],
        tau_ff=[0.27],
        kp=[20.0],
        kd=[0.5],
        update_seq=4,
        update_t=1.12,
    )
    original = copy.deepcopy(packet)
    assert logger.submit("command", packet)
    packet["q_des"][0] = 999
    assert logger.close()
    assert not failures
    assert logger.commands == [original]
    saved = json.loads((tmp_path / "stream.jsonl").read_text())
    assert saved == dict(type="command", **original)


def test_async_journal_batches_preserve_order_and_drain_partial_batch(tmp_path):
    import threading
    from sysid.collection import AsyncJournal

    ready = threading.Event()
    chunks, flushes, failures = [], [], []

    class Sink:
        def __enter__(self):
            assert ready.wait(2)
            return self

        def __exit__(self, *args):
            pass

        def write(self, text):
            chunks.append(text)

        def flush(self):
            flushes.append(1)

    journal = AsyncJournal(tmp_path / "unused", failures.append, timeout=1, opener=Sink)
    for i in range(130):
        assert journal.submit("command", dict(seq=i, q_des=[float(i)]))
    ready.set()
    assert journal.close()
    rows = [json.loads(line) for line in "".join(chunks).splitlines()]
    assert [r["seq"] for r in rows] == list(range(130))
    assert [r["seq"] for r in journal.commands] == list(range(130))
    assert journal.packets_written == 130
    assert 1 < journal.max_batch_packets <= 64
    assert len(flushes) == journal.batches_written < 130
    assert not failures


def test_async_journal_blocked_batch_flush_remains_watched(tmp_path):
    import threading
    import time
    from sysid.collection import AsyncJournal

    entered, release = threading.Event(), threading.Event()
    failures = []

    class Sink:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, text):
            pass

        def flush(self):
            entered.set()
            release.wait(2)

    journal = AsyncJournal(tmp_path / "unused", failures.append, timeout=0.03, opener=Sink)
    try:
        assert journal.submit("command", dict(seq=0))
        assert entered.wait(1)
        time.sleep(0.04)
        assert not journal.check()
        assert "stage=flush" in failures[0]
        assert "queued=0" in failures[0]
        assert "written=0" in failures[0]
    finally:
        release.set()
        journal.close()
        journal.thread.join(1)
    assert journal.failed.is_set()


def test_collection_success_with_fake_serialized_transport(cfg, tmp_path, monkeypatch):
    import gc
    import threading
    import time
    import sysid.adapters as adapters
    from sysid.collection import collect_hardware

    caller = threading.get_ident()
    gc_before = gc.isenabled()

    class Fake:
        def __init__(self, c, interface, on_state, on_stop=None):
            self.estop = False
            self.done = threading.Event()
            self.diagnostics = dict(missed_publication_slots=0)
            self.seq = 0

            def receive():
                while not self.done.is_set():
                    on_state(
                        dict(
                            t=time.monotonic(),
                            seq=self.seq,
                            q=c["home"],
                            dq=[0.1, -0.1],
                            base_quaternion_wxyz=[1, 0, 0, 0],
                            temperature=[25, 26],
                            voltage=28.0,
                        )
                    )
                    self.seq += 1
                    self.done.wait(0.002)

            self.thread = threading.Thread(target=receive, daemon=True)
            self.thread.start()

        def publish(self, cmd):
            assert threading.get_ident() != caller
            assert threading.current_thread().name == "sysid-publisher"
            assert not gc.isenabled()
            return dict(
                t=time.monotonic(),
                write_end_t=time.monotonic(),
                **{k: np.asarray(v, dtype=np.float32).tolist() for k, v in cmd.items()},
            )

        def stop(self):
            self.estop = True
            self.done.set()

        def close(self):
            self.thread.join(0.1)

    monkeypatch.setattr(adapters, "create_transport", Fake)
    out = tmp_path / "r.npz"
    record = collect_hardware(
        cfg,
        metadata(cfg, "fake-serial", "s", "t", "mock", "cold"),
        out,
        "fake",
        tmp_path / "stop",
        enabled=True,
        fixture_confirmed=True,
        feedforward=0.1,
    )
    np.testing.assert_array_equal(record.arrays["dq"][0], [0.1, -0.1])
    assert gc.isenabled() == gc_before
    np.testing.assert_array_equal(record.arrays["q"][0], cfg["home"])
    assert record.arrays["temperature"][0].tolist() == [25, 26]
    assert record.meta["excitation_mode"] == "position_ff"
    assert "drained" in record.meta["logging_status"]
    rows = [
        json.loads(line)
        for line in out.with_suffix(".journal.jsonl").read_text().splitlines()
    ]
    commands = [r for r in rows if r["type"] == "command"]
    np.testing.assert_array_equal(
        [r["q_des"] for r in commands], record.arrays["q_des"]
    )
    np.testing.assert_array_equal(
        [r["tau_ff"] for r in commands], record.arrays["tau_ff"]
    )
    assert rows[0]["fit_ready"] is False


def four_trial_records(cfg, session="s"):
    from sysid.protocol import expand_protocol

    spec = dict(
        version=2,
        pairs=[
            dict(
                id="matched",
                kind="chirp",
                feedforward=dict(
                    amplitude=0.1, f0=1.1, f1=2.1, phase=0.4, seed=17, slew_limit=2.0
                ),
            )
        ],
    )
    return [
        dry_run(
            tc,
            metadata(tc, "serial", session, trial["trial_id"], "synthetic", "cold"),
            trial=trial,
        )
        for tc, trial in expand_protocol(cfg, spec)
    ]


def test_four_condition_counterbalancing_and_matched_waveforms(cfg):
    from sysid.protocol import counterbalanced_order, required_conditions, condition_key

    orders = np.array([counterbalanced_order(4, i) for i in range(4)])
    for column in orders.T:
        assert sorted(column) == list(range(4))
    transitions = [(a, b) for row in orders for a, b in zip(row[:-1], row[1:])]
    assert len(set(transitions)) == 12  # Every directed carryover pair exactly once.
    assert counterbalanced_order(4, 4) == counterbalanced_order(4, 0)
    records = four_trial_records(cfg)
    assert {
        condition_key(r.meta["gain_profile"], r.meta["excitation_mode"])
        for r in records
    } == set(required_conditions(cfg))
    for r in records:
        assert r.meta["trial_spec"]["schedule"]["session_index"] == 0
        np.testing.assert_array_equal(r.arrays["q_des"], records[0].arrays["q_des"])
        expected = gains(cfg, r.meta["gain_profile"])
        np.testing.assert_allclose(
            r.arrays["kp"], np.broadcast_to(expected["kp"], r.arrays["kp"].shape)
        )
        np.testing.assert_allclose(
            r.arrays["kd"], np.broadcast_to(expected["kd"], r.arrays["kd"].shape)
        )
    ff = [r for r in records if r.meta["excitation_mode"] == "position_ff"]
    np.testing.assert_array_equal(ff[0].arrays["tau_ff"], ff[1].arrays["tau_ff"])
    assert any(np.any(r.arrays["tau_ff"]) for r in records)
    assert all(
        not np.any(r.arrays["tau_ff"])
        for r in records
        if r.meta["excitation_mode"] == "position_only"
    )


@pytest.mark.parametrize("profile", ["reference_20", "deployment_30"])
def test_per_trial_gains_replay_and_safety(cfg, profile):
    from sysid.protocol import trial_config

    tc = trial_config(cfg, dict(gain_profile=profile))
    r = dry_run(tc, metadata(tc, "serial", "s", "t", "synthetic", "cold"))
    r.validate(cfg)  # Analysis config need not select the trial's active profile.
    backend = Rotor(cfg)
    replay(backend, cfg, r, [ParameterSpace(cfg).nominal])
    for cmd in backend.commands:
        np.testing.assert_array_equal(cmd["kp"][0], gains(cfg, profile)["kp"])
        np.testing.assert_array_equal(cmd["kd"][0], gains(cfg, profile)["kd"])
    guard = SafetyGuard(tc)
    cmd = CommandProcessor(tc, tc["home"]).update(tc["home"], [0, 0])
    state = dict(t=1.0, q=tc["home"], dq=[0, 0])
    guard.check(1.0, state, 1.0, cmd)
    cmd["kp"][0] += 1
    with pytest.raises(RuntimeError, match="gain"):
        guard.check(1.0, state, 1.0, cmd)
    r.arrays["kp"][3, 0] += 1
    with pytest.raises(ValueError, match="gain profile"):
        r.validate(cfg)


def test_gain_profile_labels_cannot_silently_relabel_packets(cfg):
    r = four_trial_records(cfg)[0]
    r.meta["gain_profile"] = "deployment_30"
    with pytest.raises(ValueError, match="metadata mismatch"):
        r.validate(cfg)
    r.meta["gain_profile"] = "undeclared"
    with pytest.raises(ValueError, match="undeclared"):
        r.validate(cfg)


def test_nonuniform_joint_profile_and_global_gain_rejection(cfg):
    cfg["gain_profiles"]["reference_20"] = dict(kp=[19.0, 21.0], kd=[0.4, 0.6])
    r = four_trial_records(cfg)[0]
    r.meta["joint_names"] = r.meta["joint_names"][::-1]
    for k in ("q", "dq") + COMMAND_FIELDS:
        r.arrays[k] = r.arrays[k][:, ::-1]
    canonical = r.canonical(cfg)
    np.testing.assert_array_equal(canonical.arrays["kp"][0], [19.0, 21.0])
    cfg["kp"] = [20.0, 20.0]
    with pytest.raises(ValueError, match="not global"):
        validate_config(cfg)


def test_four_condition_balanced_aggregation(cfg):
    from sysid.analysis import comparison, grouped_metrics

    records = four_trial_records(cfg)
    params = [ParameterSpace(cfg).nominal]
    scores = [evaluate(Rotor(cfg), cfg, [r], params)[0] for r in records]
    duplicated = records + [records[1]] * 7
    score, _, _ = evaluate(Rotor(cfg), cfg, duplicated, params)
    np.testing.assert_allclose(score, np.mean(scores, axis=0))
    rows = comparison(Rotor(cfg), cfg, duplicated, params[0])
    summary = grouped_metrics(rows, cfg)
    assert len(summary["gain_excitation"]) == 4
    assert summary["deployment"]["gain_profile"] == "deployment_30"
    assert summary["deployment"]["gains"] == dict(kp=30.0, kd=0.75)
    np.testing.assert_allclose(
        np.sum(np.square(summary["aggregate"]["identified"]["position_rmse"])), score[0]
    )


def test_incomplete_requires_explicit_override_and_reports_missing(
    cfg, record, tmp_path
):
    from sysid.optim import fit, provenance
    from sysid.analysis import freeze, final_test

    paths = save_sessions(cfg, record, tmp_path)
    # Remove one condition from every session; never move it to another split.
    paths = [p for p in paths if "reference_20-position_ff" not in p.name]
    manifest = tmp_path / "split.json"
    with pytest.raises(ValueError, match="allow-incomplete"):
        split_recordings(paths, cfg, manifest)
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        m = split_recordings(paths, cfg, manifest, allow_incomplete=True)
    assert not m["coverage"]["complete"]
    assert m["coverage"]["missing"] == ["reference_20/position_ff"]
    with pytest.raises(ValueError, match="allow-incomplete"):
        load_split(manifest, cfg, "fit")
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        _, records = load_split(manifest, cfg, "fit", allow_incomplete=True)
    with pytest.raises(ValueError, match="allow-incomplete"):
        fit(Rotor(cfg), cfg, records, tmp_path / "fit", provenance(cfg, m), 1, 4)
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        state = fit(
            Rotor(cfg),
            cfg,
            records,
            tmp_path / "fit",
            provenance(cfg, m),
            1,
            4,
            allow_incomplete=True,
        )
    assert not state["coverage"]["complete"]
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        bundle = freeze(
            Rotor(cfg),
            cfg,
            manifest,
            tmp_path / "fit",
            tmp_path / "model.json",
            allow_incomplete=True,
        )
    assert (
        "INCOMPLETE" in bundle["coverage_status"]
        and "insufficient" in bundle["uncertainty_status"]
    )
    with pytest.raises(ValueError, match="allow-incomplete"):
        final_test(
            Rotor(cfg), cfg, manifest, tmp_path / "model.json", tmp_path / "test.json"
        )
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        report = final_test(
            Rotor(cfg),
            cfg,
            manifest,
            tmp_path / "model.json",
            tmp_path / "test.json",
            allow_incomplete=True,
        )
    assert "INCOMPLETE" in report["coverage_status"]


def test_default_cli_session_runs_four_conditions(tmp_path):
    from sysid.cli import main

    main(
        [
            "collect",
            "--session",
            "default-0",
            "--session-index",
            "0",
            "--out",
            str(tmp_path),
        ]
    )
    paths = list(tmp_path.glob("*.npz"))
    assert len(paths) == 4
    records = [Recording.load(p) for p in paths]
    assert {r.meta["gain_profile"] for r in records} == {
        "reference_20",
        "deployment_30",
    }
    assert all(r.meta["source"] == "dry-run-kinematic" for r in records)


@pytest.mark.parametrize("startup_offset, follows", [(0.0, True), (0.08, True), (0.08, False)])
def test_four_trial_hardware_orchestration_keeps_pd_active_with_fake(
    cfg, tmp_path, monkeypatch, startup_offset, follows
):
    """Exercise the hardware orchestration with an in-memory transport only."""
    import threading, time
    import sysid.adapters as adapters
    from sysid.collection import collect_hardware
    from sysid.protocol import expand_protocol

    instances = []
    cfg["startup_position_tolerance_rad"] = 0.01

    class Fake:
        def __init__(self, c, interface, on_state, on_stop=None):
            self.estop = False
            self.stop_count = 0
            self.packets = []
            self.q = np.asarray(c["home"]) + startup_offset
            self.done = threading.Event()
            self.diagnostics = dict(missed_publication_slots=0)
            instances.append(self)

            def receive():
                seq = 0
                while not self.done.is_set():
                    on_state(
                        dict(
                            t=time.monotonic(),
                            seq=seq,
                            q=self.q.tolist(),
                            dq=[0.0, 0.0],
                            base_quaternion_wxyz=[1, 0, 0, 0],
                        )
                    )
                    seq += 1
                    self.done.wait(0.002)

            self.thread = threading.Thread(target=receive, daemon=True)
            self.thread.start()

        def publish(self, cmd):
            assert not self.estop
            assert np.all(cmd["kp"] > 0) and np.all(cmd["kd"] > 0)
            packet = dict(
                t=time.monotonic(),
                write_end_t=time.monotonic(),
                **{k: v.tolist() for k, v in cmd.items()},
            )
            self.packets.append(packet)
            if follows:
                self.q = np.asarray(cmd["q_des"]).copy()
            return packet

        def stop(self):
            self.stop_count += 1
            self.estop = True
            self.done.set()

        def close(self):
            self.thread.join(0.1)

    monkeypatch.setattr(adapters, "create_transport", Fake)
    protocol = dict(
        version=2,
        pairs=[
            dict(
                id="matched",
                feedforward=dict(
                    amplitude=0.1, f0=0.7, f1=1.3, seed=2, phase=0.0, slew_limit=2.0
                ),
            )
        ],
    )
    jobs = []
    for tc, spec in expand_protocol(cfg, protocol, session_index=2):
        jobs.append(
            (
                tc,
                metadata(tc, "fake-serial", "s", spec["trial_id"], "mock", "cold"),
                spec,
                tmp_path / (spec["trial_id"] + ".npz"),
            )
        )
    tc, meta, spec, out = jobs[0]
    rs = collect_hardware(
        tc,
        meta,
        out,
        "fake",
        tmp_path / "estop",
        enabled=True,
        fixture_confirmed=True,
        trial=spec,
        session_trials=jobs,
    )
    assert len(instances) == 1 and instances[0].stop_count == 1
    assert len(rs) == 4
    assert len(list(tmp_path.glob("*.journal.jsonl"))) == 1
    for r in rs:
        r.validate(cfg)
        assert r.meta["trial_spec"]["schedule"]["session_index"] == 2
        assert np.all(r.arrays["kp"] > 0) and np.all(r.arrays["kd"] > 0)
    packets = instances[0].packets
    assert np.max(np.diff([p["t"] for p in packets])) < cfg["timing"]["command_timeout"]
    # Each trial keeps its own publication prehistory; zero-effort stop appears
    # only after all four, never among fit-ready commands or between profiles.
    assert len(packets) == sum(len(r.arrays["command_t"]) for r in rs)


@pytest.mark.parametrize("epoch", [0.0, 1000000.0])
def test_streaming_scores_match_timestamped_replay(cfg, record, epoch):
    from sysid.replay import score_replay

    c = copy.deepcopy(cfg)
    c["parameters"]["bias"] = dict(
        unit="rad",
        groups=[
            dict(name="shared", joints=c["joint_names"], bounds=[-0.1, 0.1], nominal=0)
        ],
    )
    for key in ("command_t", "state_t", "command_update_t", "command_write_end_t"):
        record.arrays[key] += epoch
    # Irregular observation times, a nonzero initial velocity, encoder bias, and
    # per-candidate delay expose row-based timing or sample-average regressions.
    record.arrays["state_t"][1:-1:2] += 0.0003
    record.arrays["dq"][0] = [0.3, -0.2]
    space = ParameterSpace(c)
    candidates = space.decode(
        np.array([[-0.8] * len(space.entries), [0.2] * len(space.entries)])
    )
    reference = metrics(record, replay(Rotor(c), c, record, candidates), 0.3, 2.5)
    streamed = score_replay(Rotor(c), c, record, candidates, 0.3, 2.5)
    for key in reference:
        np.testing.assert_allclose(
            streamed[key], reference[key], rtol=1e-11, atol=1e-12
        )


def _four_fit_records(cfg):
    return [
        dry_run(
            cfg,
            metadata(cfg, "serial-one", "s", profile + mode, "synthetic", "cold"),
            feedforward=0.1 if mode == "position_ff" else 0,
            trial={"gain_profile": profile},
        )
        for profile in cfg["gain_profiles"]
        for mode in ("position_only", "position_ff")
    ]


def test_pace_cli_defaults():
    from sysid.cli import parser

    for action in ("fit", "bootstrap"):
        args = parser().parse_args([action, "--manifest", "split.json", "--out", "fit"])
        assert (args.population, args.generations, args.sigma, args.epsilon) == (
            4096,
            200,
            0.5,
            0.01,
        )
        assert not args.no_tensorboard


def test_fit_streams_population_and_keeps_analysis_logs(cfg, tmp_path, monkeypatch):
    pytest.importorskip("cmaes")
    import sysid.optim as optim

    original = optim.evaluate
    captures = []

    def capture_only_winner(backend, c, records, parameters, *args):
        assert len(parameters) == 1, "Population trajectories must never be retained"
        captures.append(parameters)
        return original(backend, c, records, parameters, *args)

    monkeypatch.setattr(optim, "evaluate", capture_only_winner)
    records = _four_fit_records(cfg)
    state = optim.fit(
        Rotor(cfg),
        cfg,
        records,
        tmp_path,
        {},
        generations=2,
        population=4,
        epsilon=0,
        tensorboard=False,
        save_optimization_process=True,
    )
    assert len(captures) == 1
    saved = json.loads((tmp_path / "fit.json").read_text())
    rows = [
        json.loads(line)
        for line in (tmp_path / "progress.jsonl").read_text().splitlines()
    ]
    assert [r["generation"] for r in rows] == [1, 2]
    assert saved["stop_reason"] == "generation_budget"
    assert saved["trajectory_export"] == "complete"
    assert saved["best"]["trajectory_score"] == pytest.approx(saved["best"]["score"])
    assert len(saved["history"]) == 2
    assert "trial=1/4" in (tmp_path / "fit.log").read_text()
    assert "Best parameters:" in (tmp_path / "fit.log").read_text()
    import pickle

    checkpoint = pickle.loads((tmp_path / "checkpoint.pkl").read_bytes())
    assert "best_trajectories" not in checkpoint
    assert checkpoint["version"] == 2
    assert checkpoint["trajectory_export"] == "pending"
    with np.load(tmp_path / "generations/000002.npz") as samples:
        assert samples["parameters"].shape == (4, len(ParameterSpace(cfg).entries))
        np.testing.assert_allclose(samples["scores"], state["history"][-1])
    # Crash after a checkpoint/log update must not duplicate progress on resume.
    with (tmp_path / "progress.jsonl").open("a") as f:
        f.write('{"generation":999}\n')
    resumed = optim.fit(
        Rotor(cfg),
        cfg,
        records,
        tmp_path,
        {},
        generations=3,
        population=4,
        resume=True,
        epsilon=0,
        tensorboard=False,
        save_optimization_process=True,
    )
    assert resumed["generation"] == 3
    assert [
        json.loads(x)["generation"]
        for x in (tmp_path / "progress.jsonl").read_text().splitlines()
    ] == [1, 2, 3]


def test_pace_spread_stop_is_not_bootstrap_uncertainty(cfg, tmp_path):
    pytest.importorskip("cmaes")
    from sysid.optim import fit, relative_score_spread

    class ConstantFixture(Rotor):
        def step(self, command, bias):
            pass  # Deliberately unidentifiable: every model has identical output.

    records = _four_fit_records(cfg)
    state = fit(
        ConstantFixture(cfg),
        cfg,
        records,
        tmp_path,
        {},
        generations=5,
        population=4,
        tensorboard=False,
    )
    assert state["generation"] == 1
    assert state["stop_reason"] == "pace_relative_spread"
    assert not state["convergence"]["assessed_converged"]
    assert relative_score_spread(np.zeros(4)) == 0
    assert np.isfinite(relative_score_spread(np.array([0.0, 1.0])))


def test_importer_cleanup_only_removes_dangling_visual_references(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace as NS
    from sysid.adapters.usd_cleanup import repair_visual_references

    missing = NS(assetPath="physics.usd", primPath="/visuals/merged_link")
    valid = NS(assetPath="physics.usd", primPath="/visuals/existing")
    physics = NS(assetPath="physics.usd", primPath="/physics/missing")
    absent_file = NS(assetPath="absent.usd", primPath="/visuals/missing")
    internal = NS(assetPath="", primPath="/visuals/merged_internal")
    refs = [missing, valid, physics, absent_file, internal]
    proxy = NS(GetAppliedItems=lambda: refs.copy(), RemoveItemEdits=refs.remove)
    prim = NS(name="visuals", HasInfo=lambda k: k == "references", referenceList=proxy)
    saved = []
    source = NS(
        Traverse=lambda p, fn: fn("/Robot/visuals"),
        GetPrimAtPath=lambda p: prim
        if p == "/Robot/visuals"
        else NS()
        if p == "/visuals"
        else None,
        Save=lambda: saved.append(True),
    )
    target = NS(GetPrimAtPath=lambda p: p == "/visuals/existing")
    (tmp_path / "base.usd").touch()
    layers = {str(tmp_path / "base.usd"): source, "physics.usd": target}
    sdf = NS(
        Layer=NS(FindOrOpen=lambda p: layers.get(p)),
        Path=NS(absoluteRootPath="/"),
        ComputeAssetPathRelativeToLayer=lambda layer, asset: asset,
    )
    monkeypatch.setitem(sys.modules, "pxr", NS(Sdf=sdf))
    removed = repair_visual_references(tmp_path)
    assert len(removed) == 2 and removed[0]["target"] == "/visuals/merged_link"
    assert refs == [valid, physics, absent_file]
    assert saved == [True]


def test_usd_warning_filter_is_scoped_and_restored(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from sysid.adapters.usd_cleanup import quiet_usd_import

    changes = []
    logger = NS(
        get_channel_level=lambda channel: (0, "warn", "inherit"),
        set_channel_level=lambda *args: changes.append(args),
    )
    module = NS(
        get_log=lambda: logger,
        Level=NS(ERROR="error", WARN="warn"),
        SettingBehavior=NS(OVERRIDE="override", INHERIT="inherit"),
    )
    monkeypatch.setitem(sys.modules, "omni", NS(log=module))
    monkeypatch.setitem(sys.modules, "omni.log", module)
    with pytest.raises(RuntimeError):
        with quiet_usd_import():
            assert changes == [("omni.usd", "error", "override")]
            raise RuntimeError("import failed")
    assert changes[-1] == ("omni.usd", "warn", "inherit")
