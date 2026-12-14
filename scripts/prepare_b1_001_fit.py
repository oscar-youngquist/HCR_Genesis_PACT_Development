"""Prepare recorded-contract B1 fit inputs; never initialize a simulator or fit."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sysid.config import digest, file_digest, validate_config
from sysid.data import Recording, write_json, split_recordings


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--recordings", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new setup directory; existing inputs are never overwritten")
    paths = sorted(args.recordings.resolve().glob("session_*/*.npz"))
    if not paths:
        p.error("No recordings found")
    records = [Recording.load(path) for path in paths]
    c = deepcopy(records[0].meta["config"])
    if any(r.meta["config_hash"] != digest(r.meta["config"]) for r in records):
        p.error("Recorded config integrity failure")
    if len({r.meta["config_hash"] for r in records}) != 1:
        p.error("Multiple saved configurations; explicit review required")
    if {r.meta["robot_id"] for r in records} != {"B1_001"}:
        p.error("Unexpected robot identity")
    expected = records[0].meta["compatibility"]["asset_sha256"]
    asset = ROOT / c["asset_path"]
    blockers = []
    if not asset.is_file():
        blockers.append(f"Missing recorded asset: {asset}; required SHA256 {expected}")
    elif file_digest(asset) != expected:
        blockers.append("Recorded asset SHA256 does not match local file")
    rows = [dict(path=str(path), sha256=file_digest(path), session=r.meta["session_id"],
                 trial=r.meta["trial_id"], mode=r.meta["excitation_mode"],
                 config_hash=r.meta["config_hash"]) for path, r in zip(paths, records)]
    args.out.mkdir(parents=True)
    write_json(args.out / "config.json", c)
    write_json(args.out / "recordings.json", rows)
    split = None
    if not blockers:
        try:
            validate_config(c)
            split = split_recordings(paths, c, args.out / "split.json", seed=17)
        except (ValueError, TypeError, FileNotFoundError) as exc:
            blockers.append(f"Recording/split validation failed: {exc}")
    report = dict(
        status="blocked" if blockers else "ready", blockers=blockers,
        fit_started=False, recordings=len(paths), sessions=len({r["session"] for r in rows}),
        modes=dict(Counter(r["mode"] for r in rows)),
        expected_asset_sha256=expected, timing=c["timing"], simulation=c.get("simulation"),
        settings=dict(device="cuda:0", population=4096, generations=200, seed=0,
                      sigma=.5, epsilon=.0001, velocity_weight=0., velocity_scale=1.,
                      split_seed=17, tensorboard=True, save_optimization_process=False),
        reference_fit="HCR_HardPact/sysid/data/fitting/unitre_go2_edu_02/deployment_only_longer/fit/fit.json",
        reference_epsilon=.00001,
        split_counts=None if split is None else dict(Counter(r["split"] for r in split["recordings"])),
    )
    write_json(args.out / "setup_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
