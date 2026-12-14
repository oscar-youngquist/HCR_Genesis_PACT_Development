"""Condition-balanced factorial effects and paired whole-session diagnostics.

Only fixed fit/validation replay artifacts are consumed. Bootstrap here measures
variation of paired numerical-setting effects over observed sessions, NOT physical
parameter uncertainty and NOT new data independent of those sessions.
"""
from pathlib import Path
import csv
import json
import math
import numpy as np
from .config import load_config, file_digest
from .data import write_json
from .protocol import trial_weights


def aggregate(rows, c):
    weights = trial_weights(c, rows)
    result = {}
    for key in ("position_rmse", "velocity_rmse"):
        result[key] = np.sqrt(
            np.sum(np.square([r[key] for r in rows]) * weights[:, None], axis=0)
        ).tolist()
    timing = np.array(
        [[np.nan if v is None else v for v in r["timing_mismatch_s"]] for r in rows]
    )
    result["median_absolute_timing_mismatch_ms"] = float(
        np.nanmedian(abs(timing)) * 1000
    )
    result["median_signed_timing_mismatch_ms_by_joint"] = np.nanmedian(
        timing, axis=0
    ).tolist()
    result["median_absolute_timing_mismatch_ms_by_joint"] = (
        np.nanmedian(abs(timing), axis=0) * 1000
    ).tolist()
    # Fix units explicitly: stored per-joint residuals remain SI radians/rad/s.
    result["median_signed_timing_mismatch_ms_by_joint"] = (
        np.nanmedian(timing, axis=0) * 1000
    ).tolist()
    result["position_rmse_deg"] = float(
        np.degrees(np.sqrt(np.mean(np.square(result["position_rmse"]))))
    )
    result["velocity_rmse_rad_s"] = float(
        np.sqrt(np.mean(np.square(result["velocity_rmse"])))
    )
    return result


def delta(value, baseline):
    return dict(
        absolute=float(value - baseline),
        percent=float(100 * (value - baseline) / baseline) if baseline else None,
    )


def factorial(values):
    """RMSE contrasts, not an ANOVA p-value; effects retain outcome units."""
    a, b, c, d = [values[k] for k in "ABCD"]
    return dict(
        timestep_at_8_4=b - a,
        solver_at_2ms=c - a,
        timestep_at_4_0=d - c,
        solver_at_5ms=d - b,
        interaction=d - b - c + a,
        mean_timestep_effect=((b - a) + (d - c)) / 2,
        mean_solver_effect=((c - a) + (d - b)) / 2,
        total_D_minus_A=d - a,
    )


def report(out):
    from .offline_experiment import verify_plan

    plan, fit = verify_plan(out)
    c = load_config(plan["inputs"]["config"]["path"])
    names = c["joint_names"]
    reports = {k: json.loads((out / k / "results.json").read_text()) for k in "ABCD"}
    assert all(r["complete"] and not r["test_data_used"] for r in reports.values())
    ids = lambda r: [(x["split"], x["session_id"], x["trial_id"]) for x in r["results"]]
    assert all(ids(r) == ids(reports["A"]) for r in reports.values())
    tables = {}
    flat = []
    bytrial = []
    windows = list(reports["A"]["results"][0]["metrics"])
    for case, report_data in reports.items():
        tables[case] = {}
        for split in plan["splits"]:
            tables[case][split] = {}
            rows = [r for r in report_data["results"] if r["split"] == split]
            for window in windows:
                merged = [{**r, **r["metrics"][window]} for r in rows]
                grouped = {"aggregate": aggregate(merged, c)}
                for field in ("excitation_mode", "session_id"):
                    grouped[field] = {
                        v: aggregate([r for r in merged if r[field] == v], c)
                        for v in sorted({r[field] for r in rows})
                    }
                tables[case][split][window] = grouped
                for r in merged:
                    common = {
                        key: r[key]
                        for key in [
                            "split",
                            "session_id",
                            "trial_id",
                            "excitation_mode",
                            "gain_profile",
                        ]
                    }
                    common.update(case=case, window=window)
                    bytrial.append(
                        dict(
                            **common,
                            position_rmse_deg=float(
                                np.degrees(
                                    np.sqrt(np.mean(np.square(r["position_rmse"])))
                                )
                            ),
                            velocity_rmse_rad_s=float(
                                np.sqrt(np.mean(np.square(r["velocity_rmse"])))
                            ),
                        )
                    )
                    for j, joint in enumerate(names):
                        flat.append(
                            dict(
                                **common,
                                joint=joint,
                                position_rmse_deg=float(
                                    np.degrees(r["position_rmse"][j])
                                ),
                                velocity_rmse_rad_s=r["velocity_rmse"][j],
                                timing_mismatch_ms=1000 * r["timing_mismatch_s"][j]
                                if r["timing_mismatch_s"][j] is not None
                                else None,
                            )
                        )
    changes = {}
    effects = {}
    scalar_metrics = [
        "position_rmse_deg",
        "velocity_rmse_rad_s",
        "median_absolute_timing_mismatch_ms",
    ]
    for split in plan["splits"]:
        changes[split] = {}
        effects[split] = {}
        for window in windows:
            base = tables["A"][split][window]["aggregate"]
            changes[split][window] = {
                case: {
                    k: delta(tables[case][split][window]["aggregate"][k], base[k])
                    for k in scalar_metrics
                }
                for case in "BCD"
            }
            effects[split][window] = {
                k: factorial(
                    {
                        case: tables[case][split][window]["aggregate"][k]
                        for case in "ABCD"
                    }
                )
                for k in scalar_metrics
            }
    # Also export paired absolute/% changes at the finest reported resolution.
    keys = [
        "split",
        "session_id",
        "trial_id",
        "excitation_mode",
        "gain_profile",
        "window",
        "joint",
    ]
    lookup = {tuple(row[k] for k in keys): row for row in flat if row["case"] == "A"}
    for row in flat:
        base = lookup[tuple(row[k] for k in keys)]
        for metric in [
            "position_rmse_deg",
            "velocity_rmse_rad_s",
            "timing_mismatch_ms",
        ]:
            if row[metric] is None or base[metric] is None:
                row[metric + "_change"] = None
                row[metric + "_change_percent"] = None
            else:
                change = delta(row[metric], base[metric])
                row[metric + "_change"] = change["absolute"]
                row[metric + "_change_percent"] = change["percent"]
    # Resample complete sessions together for A/D, keeping both modes paired.
    rng = np.random.default_rng(17)
    variability = {}
    for split in plan["splits"]:
        variability[split] = {}
        for window in ["full", "active", "return_ramp"]:
            a = tables["A"][split][window]["session_id"]
            d = tables["D"][split][window]["session_id"]
            sessions = sorted(a)
            variability[split][window] = {}
            for metric in ["position_rmse_deg", "velocity_rmse_rad_s"]:
                av = np.array([a[s][metric] for s in sessions])
                dv = np.array([d[s][metric] for s in sessions])
                diff = dv - av
                draws = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
                variability[split][window][metric] = dict(
                    sessions=sessions,
                    baseline_session_values=av.tolist(),
                    D_session_values=dv.tolist(),
                    paired_changes=diff.tolist(),
                    baseline_session_sd=float(np.std(av, ddof=1)),
                    mean_paired_change=float(diff.mean()),
                    bootstrap_mean_change_percentile95=np.percentile(
                        draws, [2.5, 97.5]
                    ).tolist(),
                    positive_session_count=int((diff > 0).sum()),
                    session_count=len(sessions),
                    caution="Descriptive paired whole-session resampling; only 3 validation sessions, not a population confidence guarantee or parameter uncertainty",
                )
    write_json(out / "summary.json", tables)
    write_json(out / "changes_vs_A.json", changes)
    write_json(out / "factorial_effects.json", effects)
    write_json(out / "session_variability.json", variability)
    for name, rows in [("per_joint.csv", flat), ("per_trial.csv", bytrial)]:
        with (out / name).open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # Representative trajectories: all validation trials plus one fit trial per
    # mode; the session_0005 return view is diagnostic, never an exclusion.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    colors = dict(A="#2878b5", B="#e27617", C="#49a078", D="#b34b9a")
    selected = [
        i for i, r in enumerate(reports["A"]["results"]) if r["split"] == "validation"
    ]
    for mode in c["mode_weights"]:
        selected.append(
            next(
                i
                for i, r in enumerate(reports["A"]["results"])
                if r["split"] == "fit" and r["excitation_mode"] == mode
            )
        )
    pages = []
    with PdfPages(out / "representative_overlays.pdf") as pdf:
        for i in selected:
            row = reports["A"]["results"][i]
            traces = {}
            for case in "ABCD":
                rr = reports[case]["results"][i]
                p = out / case / rr["trajectory"]
                assert file_digest(p) == rr["trajectory_sha256"]
                with np.load(p) as z:
                    traces[case] = {k: z[k] for k in z.files}
                np.testing.assert_array_equal(
                    traces[case]["parameters"], plan["parameters"]
                )
            t = traces["A"]["t"]
            indices = np.arange(0, len(t), max(1, len(t) // 2500))
            elapsed = t[indices] - t[0]
            for quantity, scale, unit in [
                ("q", 180 / np.pi, "deg"),
                ("dq", 1, "rad/s"),
            ]:
                fig, axes = plt.subplots(
                    math.ceil(len(names) / 3),
                    3,
                    figsize=(14, 10),
                    squeeze=False,
                    layout="constrained",
                )
                for j, ax in enumerate(axes.flat):
                    if j >= len(names):
                        ax.axis("off")
                        continue
                    ax.plot(
                        elapsed,
                        traces["A"]["measured_" + quantity][indices, j] * scale,
                        color="black",
                        lw=0.7,
                        label="Measured",
                        rasterized=True,
                    )
                    for case in "ABCD":
                        ax.plot(
                            elapsed,
                            traces[case][quantity][indices, j] * scale,
                            color=colors[case],
                            lw=0.7,
                            ls="--" if case in "BC" else "-",
                            label=case,
                            rasterized=True,
                        )
                    ax.set(title=names[j], xlabel="Time (s)", ylabel=unit)
                    ax.grid(alpha=0.2)
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="outside lower center", ncol=5)
                fig.suptitle(
                    f'{row["split"]} | {row["session_id"]} | {row["excitation_mode"]} | {quantity}'
                )
                pdf.savefig(fig, dpi=100)
                plt.close(fig)
                pages.append(
                    dict(
                        page=len(pages) + 1,
                        recording=row["trajectory"],
                        quantity=quantity,
                    )
                )
            if row["session_id"] == "session_0005":
                # Named joints come from this Go2 analysis request, never replay mechanics.
                hips = [
                    j
                    for j, name in enumerate(names)
                    if name in ("FR_hip_joint", "FL_hip_joint")
                ]
                fig, axes = plt.subplots(
                    len(hips), 2, figsize=(12, 6), squeeze=False, layout="constrained"
                )
                indices = np.flatnonzero(t >= row["windows"]["post_excitation"][0])
                elapsed = t[indices] - t[0]
                for n, j in enumerate(hips):
                    axes[n, 0].plot(
                        elapsed,
                        np.degrees(traces["A"]["measured_q"][indices, j]),
                        color="black",
                        label="Measured",
                    )
                    for case in "ABCD":
                        axes[n, 0].plot(
                            elapsed,
                            np.degrees(traces[case]["q"][indices, j]),
                            color=colors[case],
                            label=case,
                        )
                        axes[n, 1].plot(
                            elapsed,
                            np.degrees(
                                traces[case]["q"][indices, j]
                                - traces[case]["measured_q"][indices, j]
                            ),
                            color=colors[case],
                            label=case,
                        )
                    axes[n, 0].set(
                        title=names[j], ylabel="Position (deg)", xlabel="Time (s)"
                    )
                    axes[n, 1].set(
                        title=names[j] + " residual",
                        ylabel="Simulated − measured (deg)",
                        xlabel="Time (s)",
                    )
                axes[0, 0].legend(ncol=5)
                fig.suptitle("session_0005 return: " + row["excitation_mode"])
                fig.savefig(
                    out / ("return_" + row["excitation_mode"] + ".png"), dpi=140
                )
                plt.close(fig)
    write_json(out / "plot_pages.json", pages)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, split in enumerate(plan["splits"]):
        for ax, metric in [
            (axes[0, col], "position_rmse_deg"),
            (axes[1, col], "velocity_rmse_rad_s"),
        ]:
            for n, window in enumerate(["full", "active"]):
                ax.bar(
                    np.arange(4) + (n - 0.5) * 0.36,
                    [tables[k][split][window]["aggregate"][metric] for k in "ABCD"],
                    0.36,
                    label=window,
                )
            ax.set_xticks(range(4), list("ABCD"))
            ax.set(title=split, ylabel=metric)
            ax.legend()
            ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for col, split in enumerate(plan["splits"]):
        for ax, metric, scale in [
            (axes[0, col], "position_rmse", 180 / np.pi),
            (axes[1, col], "velocity_rmse", 1),
        ]:
            for case in "ABCD":
                ax.plot(
                    range(len(names)),
                    np.array(tables[case][split]["active"]["aggregate"][metric])
                    * scale,
                    "o-",
                    label=case,
                    color=colors[case],
                )
            ax.set_xticks(
                range(len(names)), [x.replace("_joint", "") for x in names], rotation=60
            )
            ax.set(
                title=split + " active",
                ylabel=metric + (" (deg)" if scale != 1 else " (rad/s)"),
            )
            ax.legend()
            ax.grid(alpha=0.2)
    fig.savefig(out / "per_joint_comparison.png", dpi=150)
    plt.close(fig)
    # Export descriptive conclusions without silently turning numerical error
    # into a parameter confidence interval or launching another optimizer.
    lines = [
        "Controlled Go2 offline physics comparison",
        "=========================================",
        "",
        "Fixed top_01, generation 85 (zero-based). Fit and validation only; no test recordings opened.",
        "A=2ms 8/4, B=5ms 8/4, C=2ms 4/0, D=5ms 4/0. Known 50Hz commands and 500Hz publications retain their actual timestamps.",
        "",
        "Aggregate metrics (condition-balanced)",
        "--------------------------------------",
        "",
    ]
    for split in plan["splits"]:
        for window in ["full", "active", "return_ramp"]:
            lines.append(f"{split} / {window}:")
            for case in "ABCD":
                x = tables[case][split][window]["aggregate"]
                lines.append(
                    f"  {case}: position {x['position_rmse_deg']:.6f} deg; velocity {x['velocity_rmse_rad_s']:.6f} rad/s; median absolute timing {x['median_absolute_timing_mismatch_ms']:.3f} ms"
                )
    lines += [
        "",
        "Interpretation safeguards",
        "-------------------------",
        "",
        "Timing mismatch is the existing +/-40ms velocity alignment diagnostic on a 2ms grid, not a fitted delay; residuals are never aligned.",
        plan["phase_convention"]
        + ". Full errors include startup, settling and return. The +/−20ms variants test active-window labeling only.",
        "Paired session bootstrap intervals describe numerical-setting effects in these observed sessions. Only three validation sessions exist. They are not physical-parameter uncertainty.",
        "Fixed-base, no contact: any recommendation is limited to these in-air conditions and says nothing about ground-contact solver accuracy.",
        "Raw replay trajectories, full per-joint/trial CSVs, all grouped summaries, factorial contrasts, native solver readback, original fit provenance and explicit source changes are retained. No CMA-ES, hardware motion, QP/policy execution or training was run.",
    ]
    (out / "report.rst").write_text("\n".join(lines) + "\n")
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Go2 physics comparison</title><h1>Controlled Go2 physics comparison</h1><p><a href="report.rst">Results and interpretation</a> | <a href="representative_overlays.pdf">Trajectory overlays</a> | <a href="summary.json">Grouped metrics</a> | <a href="factorial_effects.json">Factorial effects</a> | <a href="changes_vs_A.json">Changes vs A</a> | <a href="per_joint.csv">Per-joint CSV</a> | <a href="session_variability.json">Session variability</a></p><img width="1000" src="comparison.png"><img width="1000" src="per_joint_comparison.png"><img width="1000" src="return_position_only.png"><img width="1000" src="return_position_ff.png">'
    )
    write_json(
        out / "report_checks.json",
        dict(
            status="PASS",
            cases=4,
            recordings_per_case=len(ids(reports["A"])),
            test_data_used=False,
            parameter_vectors_verified=True,
            baseline_reproduced=reports["A"]["baseline_reproduced"],
        ),
    )
    print("\n".join(lines))
