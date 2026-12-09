"""Declarative gain × excitation protocol and balanced condition aggregation.

The protocol expands the same position/FF specification across known controller
profiles. Physical parameters remain shared. Robot topology never appears here.
"""
from copy import deepcopy
import warnings
import numpy as np
from .config import validate_config, gain_profile, gains

MODES = ("position_only", "position_ff")


def condition_key(profile, mode):
    return f"{profile}/{mode}"


def required_conditions(c):
    return [condition_key(p, m) for p in c["gain_profiles"] for m in MODES]


def trial_config(c, trial):
    result = deepcopy(c)
    result["gain_profile"] = trial.get("gain_profile", gain_profile(c))
    position = trial.get("position", {})
    unknown = set(position) - {
        "f0",
        "f1",
        "duration",
        "ramp_s",
        "settle_s",
        "amplitude",
        "phase",
        "center_offset",
    }
    if unknown:
        raise ValueError(f"Unknown position trial settings: {unknown}")
    for key, value in position.items():
        if key in ("amplitude", "phase", "center_offset"):
            target = {"amplitude": "excitation_amplitude", "phase": "phase",
                      "center_offset": "excitation_center_offset"}[key]
            result[target] = value
        else:
            result["excitation"][key] = value
    return validate_config(result)


def counterbalanced_order(count, session_index):
    """Williams design: balance ordinal position and first-order carryover.

    Use consecutive session indices, recorded explicitly (never Python hash()).
    Even condition counts need N sessions; odd counts need 2N with reverse rows.
    This is ordering, not permission to split trials from the same session.
    """
    if count < 1 or not isinstance(session_index, int) or session_index < 0:
        raise ValueError("Nonnegative integer session_index required")
    base = [0]
    for i in range(1, count):
        base.append((i + 1) // 2 if i % 2 else count - i // 2)
    row = [(i + session_index % count) % count for i in base]
    return row[::-1] if count % 2 and (session_index // count) % 2 else row


def expand_protocol(c, protocol, session_index=0, allow_incomplete=False):
    if protocol.get("version") != 2 or not protocol.get("pairs"):
        raise ValueError("Protocol requires version 2 and nonempty pairs")
    profiles = protocol.get("gain_profiles", list(c["gain_profiles"]))
    if (
        not profiles
        or len(set(profiles)) != len(profiles)
        or any(p not in c["gain_profiles"] for p in profiles)
    ):
        raise ValueError("Invalid protocol gain profiles")
    method = protocol.get("order", "williams")
    if method not in ("williams", "random"):
        raise ValueError("Supported protocol orders: williams, random")
    if set(profiles) != set(c["gain_profiles"]) and not allow_incomplete:
        raise ValueError(
            "Incomplete protocol conditions; explicit --allow-incomplete required"
        )
    conditions = [(p, m) for p in profiles for m in MODES]
    order = counterbalanced_order(len(conditions), session_index)
    schedule_extra = {}
    if method == "random":
        seed = protocol.get("order_seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Random protocol order requires a nonnegative integer order_seed")
        # Use the reserved session index, not process/global RNG state. Preview,
        # concurrent allocation and replay of the same session agree exactly.
        entropy = [seed, session_index]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
        order = rng.permutation(len(conditions)).tolist()
        schedule_extra = dict(order_seed=seed, seed_entropy=entropy, rng="PCG64")
    elif "order_seed" in protocol:
        raise ValueError("order_seed is only used with random protocol order")
    result, ids = [], set()
    for pair in protocol["pairs"]:
        if set(pair) - {"id", "kind", "joints", "position", "feedforward", "condition"}:
            raise ValueError("Unknown paired trial setting")
        name = pair["id"]
        if (
            not isinstance(name, str)
            or not name
            or name in ids
            or "/" in name
            or "\\" in name
        ):
            raise ValueError("Invalid/duplicate protocol pair id")
        ids.add(name)
        for ordinal, index in enumerate(order):
            profile, mode = conditions[index]
            trial = deepcopy(pair)
            trial.update(
                pair_id=name,
                trial_id=f"{name}-{profile}-{mode}",
                gain_profile=profile,
                excitation_mode=mode,
                schedule=dict(
                    method=method,
                    session_index=session_index,
                    ordinal=ordinal,
                    condition_order=[condition_key(*conditions[j]) for j in order],
                    **schedule_extra,
                ),
            )
            if mode == "position_only":
                trial["feedforward"] = dict(pair["feedforward"], amplitude=0.0)
            tc = trial_config(c, trial)
            from .trajectory import Excitation

            trajectory = Excitation(tc, tc["home"], trial=trial)
            result.append((tc, trajectory.spec))
    return result


def mode_weights(c):
    weights = c.get("mode_weights", dict.fromkeys(MODES, 1.0))
    if set(weights) != set(MODES) or any(
        not np.isfinite(v) or v <= 0 for v in weights.values()
    ):
        raise ValueError(
            "Both excitation modes require finite positive objective weights"
        )
    return weights


def condition_weights(c):
    """Explicit profile × mode weights (uniform by default)."""
    profiles = c.get("gain_profile_weights", dict.fromkeys(c["gain_profiles"], 1.0))
    if set(profiles) != set(c["gain_profiles"]) or any(
        not np.isfinite(v) or v <= 0 for v in profiles.values()
    ):
        raise ValueError(
            "Every gain profile requires a finite positive objective weight"
        )
    return {
        condition_key(p, m): w * mode_weights(c)[m]
        for p, w in profiles.items()
        for m in MODES
    }


def trial_weights(c, rows):
    """Equal trials within cells, then weighted cell means, irrespective of counts."""
    keys = [condition_key(r["gain_profile"], r["excitation_mode"]) for r in rows]
    weights = condition_weights(c)
    if not keys or not set(keys) <= set(weights):
        raise ValueError("Empty or undeclared fit conditions")
    total = sum(weights[k] for k in set(keys))
    return np.array([weights[k] / (total * keys.count(k)) for k in keys])


def coverage_report(c, rows):
    """Metadata-only coverage check: never read final-test arrays to inspect design."""
    required = set(required_conditions(c))

    def coverage(subset):
        observed = {
            condition_key(r["gain_profile"], r["excitation_mode"]) for r in subset
        }
        if not observed <= required:
            raise ValueError("Undeclared gain/excitation condition")
        return dict(observed=sorted(observed), missing=sorted(required - observed))

    result = dict(required=sorted(required), **coverage(rows))
    result["sessions"] = {
        s: coverage([r for r in rows if r["session_id"] == s])
        for s in sorted({r["session_id"] for r in rows})
    }
    result["splits"] = {
        s: coverage([r for r in rows if r.get("split") == s])
        for s in sorted({r["split"] for r in rows if "split" in r})
    }
    # Each declared matched waveform block must include all gain/mode cells.
    pairs = {
        (r["session_id"], r.get("pair_id") or r.get("trial_spec", {}).get("pair_id"))
        for r in rows
    }
    result["pairs"] = {
        f"{s}/{p}": coverage(
            [
                r
                for r in rows
                if r["session_id"] == s
                and (r.get("pair_id") or r.get("trial_spec", {}).get("pair_id")) == p
            ]
        )
        for s, p in sorted(pairs, key=str)
        if p
    }
    result["complete"] = not result["missing"] and all(
        not item["missing"]
        for group in ("sessions", "splits", "pairs")
        for item in result[group].values()
    )
    return result


def require_coverage(c, rows, allow_incomplete=False):
    report = coverage_report(c, rows)
    if not report["complete"]:
        if not allow_incomplete:
            raise ValueError(
                "Incomplete gain/excitation condition coverage (all four required by default); explicit --allow-incomplete required"
            )
        warnings.warn(
            "INCOMPLETE condition coverage: exploratory result; inspect coverage report",
            RuntimeWarning,
            stacklevel=2,
        )
    return report
