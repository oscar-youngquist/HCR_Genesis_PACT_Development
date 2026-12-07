"""Compatibility entrypoint for the RSS joint-magnitude analysis."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liquid_collection.rss_joint_severity import main, export_magnitude_table

if __name__ == '__main__':
    main()
