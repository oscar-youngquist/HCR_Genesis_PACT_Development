Additional 12/14/16 L RSS SPH evaluations
=======================================

Use ``liquid_collection/rss_experiment_extra_volumes.yaml``. The original
4--10 L experiment is unchanged. This self-contained configuration selects
two unchanged material profiles, three volumes, five terrain families, and
five repetitions: 150 episodes per approach, in six fixed-payload cohorts.

All additional payloads use scales [1.7, 2.4, 1.9], within the existing
supported bounds. Mount offsets retain each material's previous 10 L value.
These are enlarged containers, not fixed-container fill-only comparisons.

Native PBS sampling at the unchanged 12 mm particle size gives:

========= ============ =========== =========== ===========
Target L  Offset m     Particles   Rest vol. L Geometric L
========= ============ =========== =========== ===========
12        0.0623515625  8686        12.0075264  14.7878797
14        0.0497773438  10126       13.9981824  17.1946482
16        0.0372031250  11589       16.0206336  19.8478066
========= ============ =========== =========== ===========

The targets refer to native particle rest volume, not geometric fill-box
volume; both quantities remain separately recorded. Water mass in kg equals
rest volume in L. High-viscosity mass is rest volume times 0.7662783459103483.
Offsets pass the existing fill-clearance checks. This is geometric and
initial-volume validation, not a guarantee against dynamic spilling.

Calibration is reproducible with ``scripts/calibrate_rss_sph_fill.py``;
its reports are in ``diagnostics/rss_extra_volumes_20261204/calibration*.json``.

Local collection from the repository root::

  CUDA_VISIBLE_DEVICES=1 \
  PYTHON_BIN=/home/oyoungquist/.conda/envs/genesis_hardpact_blackwell/bin/python \
  bash scripts/eval_liquid_sph_rss_full.sh \
    --experiment-config liquid_collection/rss_experiment_extra_volumes.yaml \
    --device cuda:0 --output diagnostics/rss_full_extra12_14_16_seed1

Apptainer collection::

  CUDA_VISIBLE_DEVICES=1 \
  IMAGE="$PWD/container_exports/genesis-hardpact-blackwell-v2.sif" \
  RUN_DIR="$PWD/diagnostics/rss_full_extra12_14_16_container_seed1" \
  bash scripts/eval_liquid_sph_rss_full.sh --apptainer \
    --experiment-config liquid_collection/rss_experiment_extra_volumes.yaml \
    --device cuda:0 --output /output/collection

Use a new output directory, not the old campaign directory: the effective
configuration has changed. Append ``--resume`` to the same command to resume
this additional campaign. Replace the approach launcher for another method;
its selected checkpoint must be populated or explicitly supplied as usual.
No full campaign was launched during setup.

Focused validation::

  NUMBA_CACHE_DIR=/tmp/rss_extra_numba SIMULATOR=genesis_pact PYTHONPATH=. \
  /home/oyoungquist/.conda/envs/genesis_hardpact_blackwell/bin/python \
    -m pytest -q -p no:cacheprovider \
    tests/test_rss_extra_volumes.py tests/test_rss_sph_experiment.py

Result: 16 passed. Local smoke used 16 L water, five environments (one per
terrain), 0.2 s episodes and ``--smoke-checks``; all five completed and were
verified by the campaign reader. Actual native mass was 16.0206337 kg.
Artifacts: ``diagnostics/rss_extra_volumes_20261204/local16_water``.
Apptainer blackwell-v2 also completed and verified five episodes, using
16 L high-viscosity liquid and the same bounded protocol. Artifacts:
``diagnostics/rss_extra_volumes_20261204/apptainer16_high/collection``.
Both runs used physical GPU 1, the YAML-selected finetuned ``model_24000.pt``
(SHA256 ``b43b581fc1e924723dce2ff79fa55f29c80d4d1ed1d3b84f76772c06c66784cf``),
and production SPH/QP execution. The container emitted an optional native
SPH log-file warning but completed recording and report validation.
The 12/14 L settings received native particle calibration and configuration
checks, not separate coupled rollout smokes.
These short smokes do not establish long-duration stability or performance.
