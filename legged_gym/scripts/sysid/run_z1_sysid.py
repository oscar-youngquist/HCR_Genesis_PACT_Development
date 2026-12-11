"""Standalone Z1 collection/fitting; hardware is opt-in, never imported here."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sysid.cli import main

if __name__ == "__main__":
    main(["--config", str(ROOT / "sysid/configs/z1.json"), *sys.argv[1:]])
