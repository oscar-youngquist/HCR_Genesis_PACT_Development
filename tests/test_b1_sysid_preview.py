"""Motion preview must use collected position commands, not a second waveform."""
import importlib.util
import numpy as np
import pytest

from sysid.config import ROOT, load_config


def test_preview_matches_both_conditions_and_thirty_second_protocol():
    path = ROOT / "legged_gym/scripts/sysid/preview_b1_sysid.py"
    spec = importlib.util.spec_from_file_location("b1_motion_preview", path)
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    c = load_config(ROOT / "sysid/configs/b1.json")
    a, pre, duration, trials = preview.command_preview(c)
    assert duration == 30 and pre == .05
    assert len(trials) == 2
    assert {s["excitation_mode"] for s in trials} == {"position_only", "position_ff"}
    assert a["q_des"].shape[1] == 12
    assert np.isfinite(a["q_des"]).all()
    assert np.all(a["q_des"] >= c["q_min"])
    assert np.all(a["q_des"] <= c["q_max"])
    np.testing.assert_allclose(a["q_des"][0], c["home"])
    np.testing.assert_allclose(a["q_des"][-1], c["home"])
    assert np.max(np.ptp(a["q_des"], axis=0)) > .2
    assert preview.phase(c, 0) == "Startup / settling"
    assert "Joint chirp" in preview.phase(c, 12)
    assert preview.phase(c, 29) == "Settling / return"


def test_calf_override_only_changes_preview_calf_motion():
    spec = importlib.util.spec_from_file_location("b1_motion_preview", ROOT / "legged_gym/scripts/sysid/preview_b1_sysid.py")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    original = load_config(ROOT / "sysid/configs/b1.json")
    changed = preview.preview_config(original, .24)
    a = preview.command_preview(original)[0]["q_des"]
    b = preview.command_preview(changed)[0]["q_des"]
    calf = np.array([n.endswith("_calf_joint") for n in original["joint_names"]])
    home = np.array(original["home"])
    np.testing.assert_array_equal(a[:, ~calf], b[:, ~calf])
    np.testing.assert_allclose(b[:, calf] - home[calf], 2 * (a[:, calf] - home[calf]), atol=1e-14)
    assert np.array(original["excitation_amplitude"])[calf].tolist() == [.12] * 4
    assert np.all(b >= changed["q_min"]) and np.all(b <= changed["q_max"])
    for invalid in (-1, float("nan"), 10):
        with pytest.raises(ValueError):
            preview.preview_config(original, invalid)


def test_z1_preview_uses_actual_paired_commands():
    spec = importlib.util.spec_from_file_location("b1_motion_preview", ROOT / "legged_gym/scripts/sysid/preview_b1_sysid.py")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    c = load_config(ROOT / "sysid/configs/z1.json")
    a, pre, duration, trials = preview.command_preview(c)
    assert duration == 30 and pre == .05
    assert len(trials) == 2 and a["q_des"].shape[1] == 6
    assert np.isfinite(a["q_des"]).all()
    assert np.all(a["q_des"] >= c["q_min"])
    assert np.all(a["q_des"] <= c["q_max"])
    assert np.all(np.ptp(a["q_des"], axis=0) > .09)
    # Only the first three joint excursions change relative to the earlier preview.
    old = dict(c, excitation_amplitude=[.05] * 6)
    previous = preview.command_preview(old)[0]["q_des"]
    home = np.array(c["home"])
    np.testing.assert_allclose(a["q_des"][:, :3] - home[:3],
                               1.6 * (previous[:, :3] - home[:3]), atol=1e-14)
    np.testing.assert_array_equal(a["q_des"][:, 3:], previous[:, 3:])
    np.testing.assert_allclose(a["q_des"][[0, -1]], np.tile(c["home"], (2, 1)))
    with pytest.raises(ValueError, match="only to B1"):
        preview.preview_config(c, .24)
