"""Numerical-override correctness; toy rotor tests do not validate real physics."""
import copy
import hashlib
import io
import tarfile
import numpy as np
import pytest
from test_sysid import cfg, record, Rotor
from sysid.simulation_settings import SimulationOverrides, CASES
from sysid.offline_replay import replay_recordings, recording_windows
from sysid.replay import replay
from sysid.config import ParameterSpace, digest
from sysid.data import Recording
from sysid.offline_report import factorial, delta
from sysid.offline_experiment import source_audit


class OverrideRotor(Rotor):
    def __init__(self, c, dt):
        c = copy.deepcopy(c)
        c["timing"]["physics_dt"] = dt
        super().__init__(c)
        self.physics_dt = dt


@pytest.mark.parametrize("dt", [0.002, 0.005])
def test_batch_matches_serial_preserving_metadata_and_initial_velocity(cfg, record, dt):
    records = [copy.deepcopy(record), copy.deepcopy(record)]
    records[0].arrays["dq"][0] = [0.1, -0.2]
    records[1].arrays["dq"][0] = [-0.3, 0.2]
    # Different absolute clock epochs must not become a common command clock.
    for k in ["state_t", "command_t"]:
        records[1].arrays[k] += 1000000.123
    snapshots = [
        (digest(r.meta), {k: v.copy() for k, v in r.arrays.items()}) for r in records
    ]
    params = ParameterSpace(cfg).nominal
    batch = replay_recordings(OverrideRotor(cfg, dt), cfg, records, params)
    for r, b, (meta, arrays) in zip(records, batch, snapshots):
        s = replay(OverrideRotor(cfg, dt), cfg, r, [params])
        for k in ["q", "dq"]:
            np.testing.assert_allclose(b[k], s[k][0], atol=1e-12)
        np.testing.assert_array_equal(b["dq"][0], r.arrays["dq"][0])
        np.testing.assert_array_equal(b["t"], r.arrays["state_t"])
        assert digest(r.meta) == meta
        for k, v in arrays.items():
            np.testing.assert_array_equal(r.arrays[k], v)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"physics_dt": 0},
        {"physics_dt": float("nan")},
        {"physics_dt": 0.005, "scene_max_velocity_iterations": 0},
        {"physics_dt": 0.005, "position_iterations": 4.0},
        {"physics_dt": 0.005, "solver_type": 2},
    ],
)
def test_invalid_overrides_fail(kwargs):
    with pytest.raises(ValueError):
        SimulationOverrides(**kwargs)


def test_scene_caps_and_factorial():
    assert CASES["D"].scene_max_velocity_iterations == 0
    assert CASES["A"].scene_max_velocity_iterations == 255
    effect = factorial(dict(A=1, B=3, C=4, D=8))
    assert effect["timestep_at_8_4"] == 2 and effect["solver_at_2ms"] == 3
    assert effect["interaction"] == 2 and effect["total_D_minus_A"] == 7
    assert delta(1, 0)["percent"] is None


def test_source_audit_requires_original_hash_and_explicit_change_list(
    tmp_path, monkeypatch
):
    import sysid.offline_experiment as mod

    monkeypatch.setattr(mod, "ROOT", tmp_path)
    folder = tmp_path / "sysid"
    folder.mkdir()
    p = folder / "replay.py"
    p.write_text("old\n")
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(p, arcname="sysid/replay.py")
    fit = {
        "provenance": {
            "files": {"sysid/replay.py": hashlib.sha256(p.read_bytes()).hexdigest()}
        }
    }
    p.write_text("new\n")
    ledger, patch = source_audit(fit, archive)
    assert ledger["changed"] and "-old" in patch and "+new" in patch
    (folder / "unexpected.py").write_text("bad")
    with pytest.raises(ValueError, match="Unexpected"):
        source_audit(fit, archive)
    (folder / "unexpected.py").unlink()
    fit["provenance"]["files"]["sysid/replay.py"] = "bad"
    with pytest.raises(ValueError, match="Archived"):
        source_audit(fit, archive)


def test_override_streaming_matches_observed_metrics(cfg, record):
    from sysid.replay import score_replay, metrics
    p = ParameterSpace(cfg).nominal
    tr = replay(OverrideRotor(cfg, .005), cfg, record, [p])
    scored = score_replay(OverrideRotor(cfg, .005), cfg, record, [p])
    expected = metrics(record, tr)
    for key in ('position_mse', 'velocity_mse', 'score'):
        np.testing.assert_allclose(scored[key], expected[key], rtol=1e-12, atol=1e-12)


def test_batch_unequal_lengths_does_not_score_terminal_padding(cfg, record):
    short = copy.deepcopy(record)
    for key in ('state_t', 'state_seq', 'q', 'dq'):
        short.arrays[key] = short.arrays[key][:len(short.arrays[key])//2]
    p = ParameterSpace(cfg).nominal
    batch = replay_recordings(OverrideRotor(cfg, .005), cfg, [record, short], p)
    serial = replay(OverrideRotor(cfg, .005), cfg, short, [p])
    np.testing.assert_array_equal(batch[1]['t'], short.arrays['state_t'])
    for key in ('q', 'dq'):
        np.testing.assert_allclose(batch[1][key], serial[key][0], atol=1e-12)
