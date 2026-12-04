"""Offline RSS results entrypoint; does not import a simulator."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liquid_collection.rss_analysis import main

if __name__ == '__main__':
    main()
