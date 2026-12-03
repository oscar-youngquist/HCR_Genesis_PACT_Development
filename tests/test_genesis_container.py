"""Launcher contract tests require neither Apptainer nor a GPU."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, *args, visibility="1"):
    image = tmp_path / "runtime.sif"
    image.touch()
    env = dict(os.environ, IMAGE=str(image), REPO=str(ROOT), RUN_DIR=str(tmp_path / "outputs"),
               CUDA_VISIBLE_DEVICES=visibility)
    return subprocess.run(["bash", str(ROOT / "containers/genesis/run.sh"), "--dry-run", *args],
                          env=env, text=True, capture_output=True)


def test_dry_run_live_checkout_preserves_gpu_and_writes_nothing(tmp_path):
    p = launch(tmp_path, "check")
    assert p.returncode == 0, p.stderr
    assert "Physical visibility: 1" in p.stdout
    assert f"{ROOT}:/workspace/repo" in p.stdout
    assert "/opt/env/bin/python" in p.stdout and "--nv" in p.stdout
    assert not (tmp_path / "outputs").exists()


def test_script_forwarding_and_single_gpu(tmp_path):
    p = launch(tmp_path, "script", "legged_gym/scripts/play_go2_hard_pact_genesis.py",
               "--gpu", "cuda:0", "--headless", "--steps", "20")
    assert p.returncode == 0, p.stderr
    assert "--gpu cuda:0 --headless --steps 20" in p.stdout
    assert launch(tmp_path, "check", visibility="0,1").returncode != 0


def test_reject_outside_checkout(tmp_path):
    assert launch(tmp_path, "script", "../../../../tmp/outside.py").returncode != 0
