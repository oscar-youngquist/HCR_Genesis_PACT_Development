"""Standalone B1 collection/replay entry point; no RL or hardware imports."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sysid.cli import main

if __name__ == "__main__":
    main(["--config", str(ROOT / "sysid/configs/b1.json"), *sys.argv[1:]])
