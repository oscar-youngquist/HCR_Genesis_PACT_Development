"""Snapshot/verify patched Genesis sources; optional bounded CUDA import check."""
import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import sys

PACKAGES = ("genesis-world", "torch", "warp-lang", "cupy-cuda12x", "cupiqp", "bard", "pin", "gstaichi")


def snapshot():
    root = Path(importlib.util.find_spec("genesis").origin).parent
    return {"versions": {p: md.version(p) for p in PACKAGES},
            "genesis_python_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(root.rglob("*.py"))}}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("/opt/hcr/source-manifest.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    actual = snapshot()
    if args.snapshot:
        args.snapshot.write_text(json.dumps(actual, indent=2) + "\n")
        return
    assert actual == json.loads(args.manifest.read_text()), "Installed package/source identity mismatch"
    import genesis, torch, warp, cupy, cupiqp, bard, pinocchio  # noqa: F401
    import legged_gym
    report = {"versions": actual["versions"], "patched_source_files_verified": len(actual["genesis_python_sha256"]),
              "python": sys.executable, "live_checkout": legged_gym.__file__}
    assert str(legged_gym.__file__).startswith("/workspace/repo/"), "Not importing the mounted checkout"
    if args.gpu:
        assert torch.cuda.is_available()
        x = torch.ones(16, device="cuda:0")
        assert x.sum().item() == 16
        assert float(cupy.ones(16).sum()) == 16
        warp.init()
        assert warp.get_device("cuda:0").is_cuda
        report["gpu"] = torch.cuda.get_device_name(0)
        report["torch_cuda"] = torch.version.cuda
        report["torch_cuda_architectures"] = torch.cuda.get_arch_list()
        report["device_capability"] = list(torch.cuda.get_device_capability(0))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
