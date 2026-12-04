# Offline RSS SPH analysis

No simulator, optimizer, policy inference, or collection changes are involved.
The reader recursively discovers saved `metadata.json` + control/physics streams;
method identity comes from `approach`, not directory names. MULE `results/` and
position-PPO `collection/` nesting require no special handling.

## Run

From the `rescaled_qp_exps` checkout, with Python, NumPy and pandas:

```bash
python scripts/analyze_rss_sph.py \
  --input diagnostics/rss_initial_results \
  --output diagnostics/rss_initial_analysis --bootstrap 1000
python -m pytest -q tests/test_rss_analysis.py
jupyter nbconvert --to notebook --execute notebooks/rss_sph_results.ipynb \
  --output rss_sph_results.executed.ipynb \
  --output-dir diagnostics/rss_initial_analysis \
  --ExecutePreprocessor.timeout=600
```

Notebook configuration is in one cell. It reads derived CSV/JSON only, never raw
trajectories. Select methods/breakdowns there. CLI filters:
`--approach rss_full mule`, `--condition 'water|4L|slope'`. `--fk` enables optional
CPU Pinocchio target FK using each recording's hash-verified URDF; it is slower
and is not required for the principal comparisons. This flag never writes into
the source recordings. `--rebuild-cache` revalidates/recomputes all raw inputs.

Each NPZ is hash/schema/dtype/shape checked and decompressed once. Memory holds
one chunk plus per-episode accumulators for one payload cohort, not the full
dataset. A bounded uniform-priority reservoir retains at most 4096 scalar values
per metric/episode for quantiles (exact below that count). Moments/extrema/counts
are exact. Derived caches are keyed by analysis source, configuration overrides,
source metadata and input size/mtime. Treat raw inputs as immutable; use
`--rebuild-cache` if content was changed without updating filesystem timestamps.

## Tables

### Compact tables, SDs and Full comparisons

The notebook regenerates these from derived CSVs only; no raw trajectories are
reloaded. To refresh independently:

```bash
PYTHONPATH=. python -m liquid_collection.rss_analysis_tables \
  --results diagnostics/rss_initial_analysis --bootstrap 5000
```

- `main_table.csv`: image-style performance/energy metrics.
- `physical_limits_table.csv`: requested position, measured position, requested
  torque, measured torque and measured velocity violation percentages. Each
  percentage is valid physics time with **any joint** outside physical limits.
  Requested position is the recorded issued/clipped/delayed target; an earlier
  unclipped position request is not available. Requested torque is pre-clipping;
  measured torque uses actuator readback. Existing limit sources/tolerances apply.
- `qp_results_table.csv`: Full and QP-no-post environment-level solve outcomes,
  applied torque-correction L2 magnitude (Nm), primary/recovery acceptance and stage-2 analytic
  clipping fallback. Correction-cap clipping is an additional, separate column;
  it is not solver fallback. Counts are not batched solver calls or iterations.
  Correction magnitude is `norm(executed_torque_Nm - nominal_torque_Nm)` on
  QP-selected substeps, after blending/clipping/actuator limits. The table uses
  episode time means, then condition-balanced mean ± episode SD—not alpha.
- Each table has a `_display.csv` companion with `mean ± SD` strings. The numeric
  tables preserve separate mean/SD/count/coverage columns. Counts include raw
  totals and per-episode mean ± SD. SD is the condition-balanced **population
  spread of episode metrics**, including between-condition variation—not SE,
  substep variability, or training-seed uncertainty.
- `full_vs_others_bootstrap.csv`: Full minus every comparator for every metric,
  with 95% percentile intervals from 5,000 paired episode bootstrap draws within
  each fixed condition. Pairing uses campaign, episode and scenario-seed IDs.
  Conditions retain equal weight; episode pairs are drawn jointly, not substeps.
  Count differences are standardized to the matched episode budget (the raw
  count difference for balanced complete conditions). Missing metrics/non-QP
  comparators stay N/A. Each contrast reports its finite pair/condition count.
  These are individual intervals without multiplicity correction, not evidence
  across multiple training seeds. Negative differences mean lower values; not
  every lower metric is necessarily better.
- `table_metric_statistics.csv` and `table_statistics_definitions.json` retain
  long-form numeric statistics and exact reduction/availability conventions.

The notebook configuration exposes bootstrap draw count and deterministic seed.
Its headline tables use material × volume × terrain matching as before.

`paper_metrics.csv` and the notebook's first performance table implement the
provided image columns. Each metric is a time mean within an episode, then an
equal-episode mean within each condition, then an equal-condition mean:

- `# Fail`: physical failure count on the matched episodes (not a rate).
- Height: mean absolute error of center-weighted estimator-label terrain-relative
  height against the explicitly selected common **0.38 m** comparison target,
  in m, for every method. Uniform-height metrics remain separate. This analysis
  choice does not change training settings or QP targets. Errors are recomputed
  from individual recorded heights, not from episode mean height.
- Planar/yaw: mean planar velocity-error L2 norm (m/s), mean absolute yaw-rate
  error (rad/s). Existing RMSE outputs remain separate.
- Gravity: mean horizontal L2 norm of body-frame projected **unit** gravity
  (dimensionless), confirmed by the user; not the constant full-vector norm.
- Vertical speed: mean absolute body-z speed (m/s). Angular motion: mean L2 norm
  of body roll/pitch angular velocity (rad/s).
- J.P.: adopted interpretation is mean sum of absolute per-joint mechanical
  power (W), using applied actuator torque and mean pre/post interval velocity.
- FF/PD: mean L2 norm of physical executed-equivalent feedforward and nominal
  PD torques (Nm). This is not normalized policy action magnitude; it includes
  the recorded execution decomposition, including corrections where applicable.
- P.C. (Eq. 19): define `pPD = tauPD dot dq`, `pFF = tauFF dot dq`, then compute
  `sum(abs(pPD)+abs(pFF)-abs(pPD+pFF)) / sum(abs(pPD)+abs(pFF))` per episode.
  Joint powers are summed **before** absolute values; no factor 1/2 is applied.
  Only paired finite rows enter numerator and denominator. Zero denominator
  means unavailable, not zero cancellation. Pooled P.C. uses sums across episodes;
  the headline averages episode ratios using the condition weighting above.

These reduction choices are explicit interpretations of the table shorthand;
P.C. follows the supplied equation. They do not represent electrical consumption.
The focused CPU suite includes Eq. 19 cancellation/no-cancellation, paired invalid
samples, robot-level dot-product ordering, gravity/velocity norms and the existing
recording/accounting checks (36 passing tests).

- `per_episode.csv`: one started episode per method/checkpoint/scenario identity.
- `per_condition.csv`: equal-episode metrics and counts/totals for each material,
  requested volume, and assigned terrain.
- `overall.csv`: equal-common-condition headline and separately labeled pooled
  exposure results. Failure/success percentages always use started episodes.
  Matching uses material × requested fill volume × assigned terrain.
- `joint_constraints.csv`: per-condition, signal, joint (and ALL) summaries;
  `joint_constraints_per_episode.csv` retains episode detail.
- `joint_effort.csv`: per-joint applied/executed torque, PD/feedforward and QP
  correction statistics.
- `qp_summary.csv`: per-episode QP metrics with unavailable values blank;
  `qp_timing.csv`: separately identifiable cohort batch timing/calls.
- `coverage.csv`, `metric_dictionary.json`, `limitations.json`, `audit.json`:
  denominators, missingness, formulas, identity/limit sources and compatibility.

Terminal observations are included. Padding/unassigned slots are excluded.
Recovered archives include only explicitly retained episode IDs; empty recovered
archives are skipped. Incomplete started episodes remain distinct from success.
Retained complete episodes require terminal control and final-substep physics.
Duplicate intervals and conflicting episode copies fail; identical copies do
not add exposure. Scenario identity includes campaign seed/checkpoint/method.

## Definitions and safeguards

- Planar vector RMSE is `sqrt(mean(ex²+ey²))`; MAE is `mean(norm(e_xy))`.
  Axis biases are realized minus commanded. Heading error is wrapped to ±π.
  Balanced headline RMSE averages **episode RMSEs**, not all substeps. Pooled
  RMSE uses pooled sums of squares/counts. Bootstrap resamples episodes *within*
  each condition with fixed seed 1234; it does not estimate training-seed spread.
- Uniform patch and center-weighted estimator-label heights remain separate.
  Height error uses the explicitly requested common comparison target of 0.38 m,
  regardless of saved-config availability. The saved QP target remains a
  separately named reference. Spawn/termination heights are not targets.
  Existing derived results can be refreshed from control chunks with
  `python -m liquid_collection.rss_analysis_tables --results diagnostics/rss_initial_analysis --height-target 0.38`.
- Physical bounds come from the pinned URDF, named in recorded joint order;
  saved `asset.dof_vel_limits` overrides URDF velocity when recoverable. Missing
  runtime override evidence is exposed in `audit.json`; these are not tightened
  QP constraints. Explicit JSON overrides are keyed by method and require a
  `reason`; supported fields are `lower`, `upper`, `velocity`, `torque`, and
  `height_target_m`. Limits must be finite 12-element lists or scalar bounds.
- Constraint tolerance defaults to `1e-5` in the channel's physical units
  (rad, rad/s, Nm). Excess is `max(lower-x,x-upper)-tolerance`, clipped at zero.
  ALL any-joint time fraction differs from joint-time fraction (12× denominator).
  Position targets, recorded zero explicit velocity targets, pre-clipping
  requests, executed torque, actuator readback and measured joints are separate.
  Target slew is a separate within-episode finite difference, not velocity target.
- Mechanical power uses applied actuator readback × mean(pre/post joint velocity)
  at each physics interval. Positive/negative powers split per joint before
  summing. Energy integrates actual physics dt; energy/distance is unavailable
  below 0.1 m traveled XY path. This is not electrical consumption.
- QP stages 0/1/2 denote primary/recovery/fallback. `qp_valid` and real row IDs
  control update counts. Backend status/iteration masks give **observed** attempts,
  not assumed missing attempts. Batch timings are neither per-robot solve latency
  nor hardware deployment benchmarks. Objective execution diagnostics retain the
  collector's optimized-GRF assumption; model violations are not measured ones.
- Raw GRF errors compare recorded solve-frame predictions to completed-interval
  ground-total force, not clipped/EMA label targets. Wrench errors rotate held
  yaw predictions using the recorded solve quaternion against interval liquid
  reaction at the same base origin. These are interval/availability comparisons,
  not instantaneous forces. Explicit velocity is de-normalized only when its
  scale is verified; height uses a prior completed control state at the next
  update, excluding initial/reset intervals. Contact threshold comes from saved
  GRF settings. Native velocity estimates use their body-frame physical units.
- Optional FK compares position-target FK at pre-substep base pose to both
  simultaneous and next-state feet. Slip uses ground-contact-conditioned planar
  foot speed. Ascent/descent uses recorded valid terrain-height travel classes,
  never an inference from a pyramid tile's name.

Unavailable values are not fabricated zeros. Numerical-invalid episodes stay in
outcome denominators and have unavailable headline tracking (finite prefixes are
not promoted as good performance). Quantile and missing-metric coverage must be
reported alongside comparisons. Requested liters, geometric fill volume, native
particle rest volume and actual mass are distinct fields.

Full hashes/runtime details stay in `audit.json`, not the main notebook. The
headline is a **condition-matched** comparison, not a claim of identical dynamics.
Episode scenarios can still diverge dynamically after failures; no paired causal
or multi-training-seed significance is claimed.

