"""Versioned recordings: independent state/actual-publication streams, no CSV alignment."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .config import digest, file_digest, permutation, compatibility, gains, gain_profile
from .protocol import MODES, require_coverage

COMMAND_FIELDS = ("q_des", "dq_des", "kp", "kd", "tau_ff")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


@dataclass
class Recording:
    meta: dict
    arrays: dict

    def validate(self, c):
        m, a = self.meta, self.arrays
        if m["schema_version"] not in (1, 2, 3) or m["config_hash"] != digest(
            m["config"]
        ):
            raise ValueError("Recording schema/config integrity mismatch")
        if m["schema_version"] == 1:
            # Legacy files lack an asset-content pin; require their exact config.
            if m["config_hash"] != digest(c):
                raise ValueError("Legacy recording requires exact config")
        elif (
            m["compatibility_hash"] != digest(m["compatibility"])
            or m["compatibility"] != compatibility(c)
            or m["compatibility"] != compatibility(m["config"])
        ):
            raise ValueError("Recording robot/model/controller compatibility mismatch")
        if m["units"] != c["units"]:
            raise ValueError("Recording units mismatch")
        mode = m.get("excitation_mode")
        if mode not in MODES:
            raise ValueError("Recording must declare its excitation mode")
        if mode == "position_only" and np.any(a["tau_ff"] != 0):
            raise ValueError("Position-only recording contains feedforward torque")
        if mode == "position_ff" and not np.any(a["tau_ff"] != 0):
            raise ValueError("Position+FF recording has no feedforward excitation")
        for k in (
            "robot_id",
            "session_id",
            "trial_id",
            "model_version",
            "source",
            "clock",
            "condition",
        ):
            if not m.get(k):
                raise ValueError(f"Missing recording metadata: {k}")
        if (
            m["clock"] != "host_monotonic_seconds"
            or m["model_version"] != c["model_version"]
        ):
            raise ValueError("Unsupported clock/model version")
        permutation(m["joint_names"], c["joint_names"])
        n = len(c["joint_names"])
        for stream, fields in (("state", ("q", "dq")), ("command", COMMAND_FIELDS)):
            t, seq = a[stream + "_t"], a[stream + "_seq"]
            if (
                len(t) < 2
                or t.ndim != 1
                or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0)
            ):
                raise ValueError(f"{stream} timestamps must strictly increase")
            if (
                seq.shape != t.shape
                or not np.isfinite(seq).all()
                or np.any(seq != np.floor(seq))
                or np.any(np.diff(seq) <= 0)
            ):
                raise ValueError(f"Invalid {stream} sequence")
            for field in fields:
                if a[field].shape != (len(t), n) or not np.isfinite(a[field]).all():
                    raise ValueError(f"Invalid {field}")
        if a["command_update_seq"].shape != a["command_t"].shape or np.any(
            np.diff(a["command_update_seq"]) < 0
        ):
            raise ValueError("Invalid command-update sequence")
        max_delay = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"])
        if a["command_t"][0] > a["state_t"][0] - max_delay + 1e-9:
            raise ValueError(
                "Insufficient published command prehistory for delay bounds"
            )
        if a["command_t"][-1] + c["timing"]["command_timeout"] < a["state_t"][-1]:
            raise ValueError("Recording ends with a stale command")
        if np.any(np.diff(a["command_seq"]) != 1):
            raise ValueError(
                "Missing published packets: cannot reconstruct command holds"
            )
        if np.max(np.diff(a["command_t"])) > c["timing"]["command_timeout"]:
            raise ValueError("Command gap exceeds watchdog")
        quat = np.array(m["fixed_base_quaternion_wxyz"])
        if quat.shape != (4,) or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4):
            raise ValueError("Invalid measured/declared fixture orientation")
        if np.max(np.diff(a["state_t"])) > c["timing"]["state_timeout"]:
            raise ValueError(
                "State gap exceeds watchdog; repair collection, do not interpolate across it"
            )
        order = permutation(m["joint_names"], c["joint_names"])
        # Different declared profiles are compatible, but silently changing gains
        # within a trial is not. Validate header, trial spec, embedded config and
        # every transmitted packet against the analysis registry's known profile.
        profile = m.get("gain_profile")
        if profile not in c["gain_profiles"]:
            raise ValueError("Missing/undeclared recording gain profile")
        if (
            m.get("trial_spec", {}).get("gain_profile") != profile
            or gain_profile(m["config"]) != profile
        ):
            raise ValueError("Trial gain profile metadata mismatch")
        expected = gains(c, profile)
        recorded = gains(m["config"], profile)
        for field in ("kp", "kd"):
            if (
                not np.array_equal(expected[field], recorded[field])
                or not np.array_equal(
                    m.get("expected_gains", {}).get(field), expected[field]
                )
                or not np.array_equal(
                    m["trial_spec"].get("expected_gains", {}).get(field),
                    expected[field],
                )
                or not np.allclose(
                    a[field][:, order], expected[field], rtol=1e-6, atol=1e-8
                )
            ):
                raise ValueError(
                    f"Recorded {field} does not match declared trial gain profile {profile}"
                )
        if not np.allclose(a["dq_des"], 0):
            raise ValueError(
                "Recording violates configured zero desired-velocity convention"
            )
        return self

    def canonical(self, c):
        self.validate(c)
        order = permutation(self.meta["joint_names"], c["joint_names"])
        a = {k: v.copy() for k, v in self.arrays.items()}
        for k in ("q", "dq", "tau_est", "temperature") + COMMAND_FIELDS:
            if k in a:
                a[k] = a[k][:, order]
        m = dict(self.meta, joint_names=c["joint_names"])
        return Recording(m, a)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # NPZ uses no pickle; JSON carries all identity/convention/provenance fields.
        with path.open("xb") as f:
            np.savez_compressed(
                f, metadata=json.dumps(self.meta, allow_nan=False), **self.arrays
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(
                json.loads(str(z["metadata"])),
                {k: z[k].copy() for k in z.files if k != "metadata"},
            )

    def dropped(self):
        return {
            s: int(np.maximum(0, np.diff(self.arrays[s + "_seq"]) - 1).sum())
            for s in ("state", "command")
        }


def split_recordings(
    paths, c, output, seed=0, group="session_id", allow_incomplete=False
):
    """Assign complete sessions (default) before optimization. Never split time rows."""
    if Path(output).exists():
        raise ValueError(
            "Split manifest already exists; use a new experiment directory"
        )
    if group != "session_id":
        raise ValueError("Paired trials must split/bootstrap by whole session_id")
    rows, identities, trial_ids = [], set(), set()
    for p in paths:
        r = Recording.load(p).validate(c)
        identities.add(r.meta["robot_id"])
        key = (r.meta["session_id"], r.meta["trial_id"])
        if key in trial_ids:
            raise ValueError("Duplicate trial identity")
        trial_ids.add(key)
        rows.append(
            dict(
                path=str(Path(p).resolve()),
                sha256=file_digest(p),
                session_id=key[0],
                trial_id=key[1],
                condition=r.meta["condition"],
                source=r.meta["source"],
                excitation_mode=r.meta["excitation_mode"],
                gain_profile=r.meta["gain_profile"],
                pair_id=r.meta.get("trial_spec", {}).get("pair_id"),
                group=key[0] if group == "session_id" else "/".join(key),
            )
        )
    if len(identities) != 1:
        raise ValueError("Fit each physical robot separately")
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 3:
        raise ValueError(
            "At least three independent groups are needed for fit/validation/final test"
        )
    np.random.default_rng(seed).shuffle(groups)
    count = max(1, len(groups) // 5)
    assign = {
        g: ("test" if i < count else "validation" if i < 2 * count else "fit")
        for i, g in enumerate(groups)
    }
    for r in rows:
        r["split"] = assign[r["group"]]
    coverage = require_coverage(c, rows, allow_incomplete)
    manifest = dict(
        version=2,
        coverage=coverage,
        allow_incomplete=allow_incomplete,
        config_hash=digest(c),
        robot_id=identities.pop(),
        group_by=group,
        seed=seed,
        recordings=rows,
    )
    write_json(output, manifest)
    return manifest


def load_split(path, c, split, allow_incomplete=False):
    m = json.loads(Path(path).read_text())
    if m["config_hash"] != digest(c) or m["version"] != 2:
        raise ValueError("Split provenance mismatch")
    if m["group_by"] != "session_id":
        raise ValueError("Paired trials require session grouping")
    groups, identities, sessions = {}, set(), {}
    for row in m["recordings"]:
        key = (row["session_id"], row["trial_id"])
        if key in identities or (
            row["group"] in groups and groups[row["group"]] != row["split"]
        ):
            raise ValueError("Split leakage/duplicate identity")
        if row["group"] != row["session_id"] or (
            row["session_id"] in sessions
            and sessions[row["session_id"]] != row["split"]
        ):
            raise ValueError("Session split leakage")
        sessions[row["session_id"]] = row["split"]
        identities.add(key)
        groups[row["group"]] = row["split"]
    if set(groups.values()) != {"fit", "validation", "test"}:
        raise ValueError("All three splits must be nonempty")
    coverage = require_coverage(c, m["recordings"], allow_incomplete)
    if coverage != m["coverage"]:
        raise ValueError("Manifest coverage provenance mismatch")
    result = []
    for row in m["recordings"]:
        if row["split"] != split:
            continue  # Final-test data is not opened during fitting or selection.
        if file_digest(row["path"]) != row["sha256"]:
            raise ValueError("Recording modified after split")
        r = Recording.load(row["path"]).canonical(c)
        if r.meta["robot_id"] != m["robot_id"] or (
            r.meta["session_id"],
            r.meta["trial_id"],
        ) != (row["session_id"], row["trial_id"]):
            raise ValueError("Recording identity mismatch")
        if any(
            r.meta[k] != row[k]
            for k in ("excitation_mode", "gain_profile", "condition", "source")
        ):
            raise ValueError("Recording condition/profile metadata mismatch")
        if r.meta.get("trial_spec", {}).get("pair_id") != row["pair_id"]:
            raise ValueError("Recording pair identity mismatch")
        result.append(r)
    return m, result
