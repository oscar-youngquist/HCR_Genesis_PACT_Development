PACE source provenance and reuse
===============================

Upstream: https://github.com/leggedrobotics/pace-sim2real
Reviewed revision: 7ad0f45db5ed01103543ddc25a812fef61a998ab
Copyright 2025 ETH Zurich, Robotic Systems Lab; author Filip Bjelonic.
License: Apache-2.0. LICENSE and NOTICE are retained verbatim here, alongside
the five reviewed reference source files. They are not imported at runtime.

Adaptations in this repository
------------------------------

* optim/cma_es.py -> sysid/optim.py and ParameterSpace.decode in config.py:
  reuse the cmaes.CMA bounded [-1,1] search and affine physical decoding;
  time-averaged squared position error and batched candidate evaluation.
  Replace anatomy/index slices with configured groups and giant trajectory
  buffers with device-side streaming residuals. Restore PACE-style TensorBoard
  score/parameter diagnostics, adding durable text and JSON progress.
  Match the pinned environment defaults: population 4096, max_iteration 200,
  sigma 0.5, epsilon 0.01 and optimizer seed 0. Relative-spread stopping is
  separate from the stronger bootstrap evidence/convergence gate.
  Save the complete optimizer AND its RNG (upstream cmaes pickling discards it),
  progress, candidate history and provenance each generation; export matching
  evaluated-best trajectories at completion. Optional generation NPZ files
  retain all sampled parameters and scores, never population trajectories.
  Never report the unevaluated optimizer mean as the best candidate.
* utils/pace_actuator.py -> adapters/isaaclab.py and replay.py:
  adapt encoder-frame PD and command delay. Delay is timestamped seconds,
  including all packet fields, with measured q/dq initialization. Preserve
  the executable upstream convention q_physical=q_encoder+bias; correct the
  contradictory upstream prose. Do not use effort-delay mode.
* scripts/pace/data_collection.py -> trajectory.py and collection.py:
  reuse the linear chirp phase equation. Replace hardcoded anatomy/amplitudes
  with validated config; add smooth startup/return/envelope and selected joints,
  optional bounded FF, guards, independent command/state streams, and logging
  after transport conversion. No RL/gym environment is used.
* scripts/pace/fit.py -> cli.py, replay.py and optim.py:
  adapt parallel fixed-base rollout/evaluation. Replace row-number stepping
  with timestamp holds and irregular-time quadrature; keep known PD gains and
  URDF inertias fixed; add optional explicitly normalized velocity residuals.
* scripts/pace/plot_trajectory.py -> plot.py:
  adapt named-joint measured/model/command overlays. Require explicit files,
  retain timestamps, plot velocities and label synthetic data. No latest-mean
  heuristic and no mismatched mean/trajectory pair.

The surrounding recording, splitting, bootstrap, diagnostics, export and
transport safety machinery is new. Adapted modules carry attribution and
modification notices. Additional implementation details are in
../../docs/go2_sysid_phase1.rst. No ground refinement or RL code is reused.
