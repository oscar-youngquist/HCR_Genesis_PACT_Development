"""Compatibility entry point for the standalone IsaacLab sysid pipeline.

The obsolete Genesis task/CSV path has been retired. No environment registry,
policy, RL runner, or simulator is imported for dry-run collection.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from sysid.cli import main

if __name__ == "__main__":
    main()
