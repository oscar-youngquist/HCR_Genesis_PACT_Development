HardPACT Genesis checkpoint smoke
================================

Run from the ``HCR_HardPact`` worktree (``rescaled_qp_exps``)::

    conda activate genesis_hardpact_qp
    python legged_gym/scripts/play_go2_hard_pact_genesis.py \
      --headless --gpu cuda:1 --num_envs 2 --steps 250 \
      --output diagnostics/genesis_nov26_flat_new

The default checkpoint is Nov26_11-50-42/model_16000.pt in the worktree's
HardPACT log tree. Override with ``--checkpoint /absolute/path/model.pt``;
the saved resolved JSON is discovered beside it (or use ``--config``).
The script never automatically substitutes a later checkpoint. It refuses
to overwrite an existing output directory. ``--gpu`` selects a physical GPU
when CUDA_VISIBLE_DEVICES is absent, otherwise an index into that visibility
list; Genesis always sees the selected device as cuda:0.

Defaults and boundaries
-----------------------

* Frozen deterministic actor/estimators, no optimizer or training runner.
* Flat ground, fixed command (0.5, 0, 0), deterministic root/joint resets.
* Saved observation noise enabled; ``--no-noise`` disables it.
* Fixed midpoint of each saved final armature/friction/stiffness/damping range,
  verified against Genesis property readback after reset. Unit Kp/Kd/motor
  multipliers; no control delay, property randomization, pushes or payload.
* Every-substep QP at execution alpha=1, retaining saved QP weights, numerical
  settings and correction limits. ``--no-qp`` uses the nominal coupled actor.
* Normal saved termination conditions; resets are counted, not disabled.
* No liquid or SPH is created by this entrypoint.

``--terrain rough`` selects a bounded 2x2 heightfield with 4 m cells, a 1 m
border, 0.1 m grid and heights [-0.03,0.03] m. ``--terrain saved`` preserves
saved terrain generation and seeded initial assignment, but disables subsequent
promotions. It does NOT restore a training run's empirical terrain occupancy.
Saved large meshes may be expensive to preprocess in Genesis. Saved trimesh
support is backend/version-dependent and is not validated by the smoke.
Omit ``--headless`` for the standard viewer (viewer rendering is not part of
the headless validation). ``--fixed_cmd VX VY WZ`` changes the constant command.
Add ``--video`` for an offscreen env-0 follow-camera MP4, streamed to disk at
25 fps for a 50 Hz controller. Playback is real-time, regardless of collection
speed. ``--steps 1000 --video`` records 20 simulated seconds; normal resets
remain enabled and are counted separately from timeouts in the summary.

Outputs are ``summary.json`` (identity hashes, effective config, realized
properties, reset count, non-reset tracking RMSE, solve-count checks, timing)
and ``steps.csv``. Per-step finite checks and CSV copies synchronize the GPU;
reported timing is not deployment latency. Short startup RMSE is not an
assessment of tracking performance or Isaac Lab/Genesis equivalence.

Evaluation-only Genesis compatibility handling
----------------------------------------------

The script resolves batched actuator limits for the QP, initializes at most two
legacy Pinocchio diagnostic workers, supplies zero plane-height samples for the
legacy foot sensor, and maps foot indices by exact canonical names. It does
not change the shared production controller. The separate configure,
load_policy and run functions follow the existing PACT play-script structure.

SPH infrastructure port
-----------------------

The reusable liquid adapter, configuration factory, geometry/physics/terrain
sampling helpers were ported from liquid_wrench_surrogate commit c1798769.
The copied presets live in ``liquid_collection/presets.py`` so legacy water
tasks keep their previous presets. Only optional scene-creation hooks were
added to the no-PINN Genesis adapter; they are inert without a payload subclass.
The port does not register a new training task or replace HardPACT observations.
This is support infrastructure, not yet a validated HardPACT+SPH environment:
the liquid adapter still inherits the legacy no-PINN adapter. Connecting its
scene/reset lifecycle to HardPACT's canonical state and substep-QP hooks,
auditing payload mass/contact/wrench labels, and testing particle partial resets
under the real policy remain required. Keep the modified Genesis package in
the cloned environment; do not replace it with a vanilla pip installation.

Focused checks::

    SIMULATOR=genesis_pact PYTHONPATH="$PWD" python -m pytest -q \
      tests/test_hardpact_genesis_play.py tests/test_liquid_terrain_sampling.py

Observed initial validation: seven focused CPU tests passed (including liquid
partial-reset isolation). A two-environment flat
50-control-step QP smoke passed with four solves per non-reset interval, finite
outputs, unchanged weights, and zero resets. It used physical GPU 1 and no
liquid. See diagnostics/genesis_nov26_flat/summary.json for the exact manifest.
Two further two-environment/20-step smokes passed on the small rough heightfield
with QP and on the plane without QP, both with zero resets. Their manifests are
diagnostics/genesis_nov26_rough_small/summary.json and
diagnostics/genesis_nov26_noqp/summary.json. These short startup checks do not
validate long-term locomotion, the full saved terrain grid, or SPH coupling.
