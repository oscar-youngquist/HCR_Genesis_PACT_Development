# Finite-Travel Witnesses and FiLM Coordinates

This update changes only the finite-travel feasibility check and optional FiLM
EE-error coordinates. Existing rewards, reconstruction losses, sampler,
curricula, randomization, action interfaces, and ablation switches are retained.
The checkout's existing `tracking_curriculum.sigma_final = .25` is not changed.
There is no separate DiCo training path.

## Feasibility

`RobotGeometry._travel_step()` now computes exactly
`dq = W J.T solve(J W J.T + lambda^2 I, demand)`. Previously the final
displacement was multiplied by W a second time. Directional headroom remains
nonnegative and joint-margin-aware.

`ComplianceCfg.full_travel_refinements = 3` adds up to three corrections for
initial FK residual failures only. Zero disables refinement, not the DLS fix.
`full_travel_refinement_step = .25` bounds each correction's largest joint
component in radians. Every iteration recomputes body-frame FK, its analytic
Jacobian, and signed headroom; only residual improvements are retained. The
existing endpoint tolerance remains .025 m. Joint margins are unchanged.
Compaction happens outside compiled collision kernels. This introduces up to
three dynamic subset selections; it is not a fixed-latency 4096-environment
benchmark or a global IK solver.

An endpoint witness still passes through the existing joint-configuration
probes, EE path/collision checks, workspace, displacement cap, filtering, and
antiwindup. Newly recovered recovery-anchor witnesses also pass path checks.
The separate .04 m recruitment probe is unchanged. Solver nonconvergence means
**no witness found**, not proof of unreachability. EE-only primitive guidance
is not full articulated collision certification.

`last_travel_diagnostics` contains detached last-call rows: initial/final
residual in meters, recovered initial failures, no-witness mask, joint-margin
validity, nonfinite mask, and residual-above-tolerance mask. These are candidate
checks, not episode counts; prefix/recovery checks may revisit an environment.
The offline benchmark separately counts workspace and path/collision rejects.

## FiLM Contract

In `B1Z1PACTCfgPPO.policy`:

- `film_ee_error_coordinates = "spherical"` retains the exact old subtraction.
- `film_ee_cartesian_scale = [1., 1., 1.]` specifies positive XYZ multipliers
  in 1/m before the existing soft-L1 direction and tanh-magnitude calculation.
- Cartesian mode divides both nominal commands and spherical estimates by
  the actual observation scales (currently `[.5, 1., 1.3]`), applies the shared
  B1Z1 radius/elevation/azimuth conversion, then subtracts commanded minus
  estimated XYZ and multiplies by the Cartesian scale.

Both positions share the heading-aligned task frame and spherical origin;
the common offset cancels. No world pose, terrain height, physical force, or
accepted compliant target is needed. Estimator outputs and actor observations
remain spherical. Base error, five-frame zero-padded history, compliance-profile
inputs, and 40/52 FiLM input widths are unchanged. Non-FiLM ablations keep their
old preprocessing even if the option is present in an inherited config.

Collection and PPO/action replay use the actor's single error builder and
stored histories; replay does not advance them. Evaluation passes the resolved
observation scales to the actor. Both deployment cores use the same converter;
the differential exporter supports both 40-input and 52-input FiLM and records
the coordinate convention and scales in its settings and embedded metadata.
The conversion routine was extracted unchanged from the PACT environment.

Cartesian weights contain a coordinate/scale contract buffer. Loading those
weights into spherical mode, or changing their scales, fails even with
`strict=False`. Legacy weights without this key remain spherical and cannot
silently initialize a Cartesian model. Full training resumes retain existing
strict saved-configuration checks; this is not a migration/bypass mechanism.

## Matched Fresh Runs

Use the usual PACT entry point, changing only the final coordinate argument:

```bash
SIMULATOR=isaaclab_b1z1_pact python -u legged_gym/scripts/train.py --task b1z1_pact --seed 1 --gpu cuda:1 --headless --film_ee_error_coordinates spherical
SIMULATOR=isaaclab_b1z1_pact python -u legged_gym/scripts/train.py --task b1z1_pact --seed 1 --gpu cuda:1 --headless --film_ee_error_coordinates cartesian
```

Both include the feasibility correction. Environment counts, iteration budgets,
and other production settings come from the existing configuration. Unity's
unchanged `b1z1_pact_unity.sh` forwards the same coordinate argument; use its
existing scheduler/container dispatch. No production job was launched here.

## Verification

Focused tests cover nonbinary weights with positive/negative/combined demands,
FK/Jacobian finite differences, margin preservation, refined elevated +X .20 m
travel, rejection by forbidden geometry, scale/origin arithmetic, five-frame
replay and resets, finite gradients, non-FiLM parity, incompatible checkpoint
rejection, and saved/reloaded traced deployment parity for both modes.

The deterministic CPU URDF benchmark uses 1,024 perturbed configurations,
actual URDF joint limits, and +X .20 m requests. It is not a policy evaluation:

| Initial torso-relative height | Count | One-step endpoint | Refined endpoint | One-step all checks | Refined all checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| <= .30 m | 385 | 29 | 383 | 9 | 174 |
| > .30 m | 639 | 1 | 637 | 1 | 465 |

Mean endpoint residual decreases from 55.0 to 5.43 mm and from 58.5 to 5.09 mm,
respectively. Four endpoint searches remain unresolved; 385 sampled requests
fail the workspace test. Do not interpret endpoint acceptance as executed
tracking or infer population performance from this artificial pose distribution.

Reproduce the benchmark:

```bash
SIMULATOR=isaaclab_b1z1_pact PYTHONPATH=.:tests OMP_NUM_THREADS=1 python tests/benchmark_b1z1_travel.py
```

The compact machine-readable report is `b1z1_travel_film_validation.json` next
to this document. It records actual smoke commands, update counts, timings,
limitations, and test results. Smoke runs use fresh untrained policies, 64
environments, two PPO updates, seed 42, GPU 1, and the pre-existing smoke-only
schedule overrides. They do not assess compliance learning or sustained-load
performance. No existing checkpoint or production run was changed.
