Export validation — December 1, 2026
==================================

Executed (no training, no simulator constructed):

* Strict checkpoint model load, including physics-input v2, wrench-origin v3,
  and center-weighted height semantic buffers. Saved environment and training
  config match checkpoint envelope (ignoring nonsemantic init_member_classes).
* TorchScript versus original deterministic actor: max absolute action error
  exactly zero, batch 1 and 8; both physics decoder outputs checked separately.
* Isolated Python ``-I`` JIT reload from /tmp, no repository-module imports.
* Nonunit motor/branch conversion, zero FF gain fallback indication, accepted
  correction clipping, rejected fallback identity and zero-alpha identity.
* Ninety-degree yaw force/moment conversion and explicit-height velocity rotation.
* Actual BARD/cuPIQP on physical GPU1, synthetic states: three primary-accepted
  rows and one soft-joint recovery; separate nonfinite mechanics fallback.
* Offline scaled/canonical matrix consistency, normalized feasibility,
  objective reconstruction, and eliminated acceleration reconstruction.
  Extreme recovery dot products use a float32 forward-rounding error bound
  (32*epsilon*sum(abs(products)) + 1e-5), because large terms can cancel.
  This is a verification tolerance, NOT a production solver tolerance change.
* Standalone C++17 LibTorch load/forward/physics executable compiled and ran.
  CMake discovery of the installed CUDA-enabled Torch failed because this shell
  lacked a discoverable CUDA compiler. Direct CPU LibTorch linkage worked.

Reference invocations (run from HardPACT worktree)::

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" \
    /home/oyoungquist/.conda/envs/genesis_hardpact_qp/bin/python deployments/nov29/export.py \
    --checkpoint logs/hardpact_iclr/go2_hard_pact_rss_full/Nov29_15-05-37_hard_pact_rss_full_isaaclab/model_14000.pt \
    --output deployments/nov29/artifacts/nov29_14000_handoff --device cuda:0

  /home/oyoungquist/.conda/envs/genesis_hardpact_qp/bin/python -I \
    deployments/nov29/verify.py deployments/nov29/artifacts/nov29_14000_handoff

Direct CPU C++ build used the environment's Torch include paths
``torch/include`` and ``torch/include/torch/csrc/api/include``, C++17,
``-D_GLIBCXX_USE_CXX11_ABI=1``, library directory/RPATH ``torch/lib``, and
``-ltorch_cpu -lc10``. Consult ``torch._C._GLIBCXX_USE_CXX11_ABI`` for another
installation rather than copying the ABI flag blindly.

Not executed: new closed-loop simulator rollout of this Nov29 checkpoint,
native C++ QP implementation, hardware control, CPU/GPU deadline qualification,
or transfer validation of a replacement base-state estimator. URDF mesh paths
are not bundled (inertial/kinematic XML is sufficient for dynamics; visualization
requires the repository mesh assets). Fixtures are deliberately synthetic and
must not be presented as observed locomotion performance.
