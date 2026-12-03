# 🦿 LeggedGym-Ex

A [legged_gym](https://github.com/leggedrobotics/legged_gym) based framework for training legged robots in [Genesis](https://github.com/Genesis-Embodied-AI/Genesis/tree/main), [IsaacGym](https://developer.nvidia.com/isaac-gym) and [IsaacSim](https://developer.nvidia.com/isaac/sim).

## 🌟 Features

- **Totally based on [legged_gym](https://github.com/leggedrobotics/legged_gym)**

  This framework keeps most apis and conventions consistent with legged_gym, providing good readability and better control over training pipeline.

- **Integration of multiple simulators**
  
  We support training in either of three simulators: IsaacGym, Genesis and IsaacSim.
  
  Quick tips for choosing among three simulators: 
  
  - Faster training but worse rendering -> IsaacGym
  - Both training speed and support for fluid, soft materials -> Genesis 
  - More realistic rendering at the cost of training speed -> IsaacSim.

- **Incorporation of various methods in published RL papers**
  
  | Method | Paper Link | Code |
  |--------|------------|----------|
  | Periodic Gait Reward | [Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition](https://arxiv.org/abs/2011.01387) | [go2_wtw](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw/go2_wtw.py#L322) |
  | Walk These Ways | [Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior](https://gmargo11.github.io/walk-these-ways/) | [go2_wtw](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw) |
  | System Identification | [Learning Agile Bipedal Motions on a Quadrupedal Robot](https://arxiv.org/abs/2311.05818) | [go2_sysid](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_sysid) |
  | Teacher-Student | [Rapid Locomotion via Reinforcement Learning](https://agility.csail.mit.edu/) | [go2_ts](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_ts) |
  | Explicit Estimator | [Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion](https://arxiv.org/abs/2202.05481) | [go2_ee](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_ee) |
  | Constraints as Terminations | [CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning](https://constraints-as-terminations.github.io/) | [go2_cat](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_cat) |
  | DreamWaQ | [DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning](https://arxiv.org/abs/2301.10602) | [go2_dreamwaq](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_dreamwaq) |
  | SPO (Simple Policy Optimization) | [Simple Policy Optimization](https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://github.com/MyRepositories-hub/Simple-Policy-Optimization&ved=2ahUKEwjL9vLX7auSAxVZlFYBHWkFBkIQFnoECBgQAQ&usg=AOvVaw1nGHIXtdYwpu3WV9lUgRWN) | [`legged_robot_config.py`](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/base/legged_robot_config.py) |
  | CTS (Concurrent Teacher Student) | [CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion](https://clearlab-sustech.github.io/concurrentTS/) | [go2_cts](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_cts) |

## 🛠 Installation and Usage

Please refer to the [doc of this repo](https://genesis-lr-doc.readthedocs.io/en/latest/).

### BR and MULE training with Apptainer

See the [Apptainer setup and training guide](containers/isaaclab/COMPARISONS.md)
for running Beyond Robustness and MULE locally, on another machine, or on Unity.
It covers obtaining/transferring the runtime and source bundle, GPU selection,
preflight/smoke checks, full training, persistent host-side checkpoints and
TensorBoard logs, and checkpoint resume. No host Conda environment is required.

### HardPACT TorchScript and native-QP handoff

For the separate patched Genesis/SPH runtime with live-checkout mounting, see
the [Genesis Apptainer guide](containers/genesis/README.md).

For frozen RSS/BR/MULE evaluation with real SPH reactions, shared scenarios,
vectorized impulse telemetry and multi-machine sharding, see the
[RSS SPH evaluation guide](docs/rss_sph_evaluation.rst).

See the [Nov29 deployment export guide](deployments/nov29/README.rst) for the
scripted policy API, full-substep QP equations, native solver conformance vectors,
and C++ integration example. Generated models/bundles are intentionally gitignored.

The guide reuses the private `isaaclab-hcr-v2.sif` runtime; it does not download
or build the image automatically. See [executed validation and limitations](containers/isaaclab/COMPARISONS_VALIDATION.md)
for the tested versions and bounded GPU smoke results.

## 🖼️ Gallery

| Robot | Sim | Real |
|--- | --- | --- |
| Unitree Go2 | ![](https://raw.githubusercontent.com/lupinjia/demo_imgs/refs/heads/master/ee_demo.gif) | [video](https://www.bilibili.com/video/BV1FPedzZEdi/) |
| TRON1_PF | ![](https://github.com/lupinjia/genesis_lr_doc/blob/main/source/_static/images/tron1_pf_ee_demo.gif?raw=true) | [video](https://www.bilibili.com/video/BV1MdePzcEvk/?spm_id_from=333.1387.homepage.video_card.click&vd_source=50fc92fb0e7291031bbb72e3c05b2edc) |
| TRON1_SF | ![](https://github.com/lupinjia/genesis_lr_doc/blob/main/source/_static/images/tron1_sf_demo.gif?raw=true) | |


## 🙏 Acknowledgements

- [Genesis](https://github.com/Genesis-Embodied-AI/Genesis/tree/main)
- [Genesis-backflip](https://github.com/ziyanx02/Genesis-backflip)
- [legged_gym](https://github.com/leggedrobotics/legged_gym)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
- [tron1-rl-isaacgym](https://github.com/limxdynamics/tron1-rl-isaacgym)
- [isaaclab](https://github.com/isaac-sim/IsaacLab/tree/8e15af9f2ca18a0c3940b44e36fdc128995ecf16)

## TODO

- [x] Add go2 deploy demos and instructions (2025/07/25)
- [x] Add explicit estimator support (2025/09/29)
- [x] Add teacher-student implementation (2025/08/02)
- [x] Add Constraints as Terminations implementation (2025/10/23)
- [x] Add support for TRON1_PF (flat and rough)
- [x] Add DreamWaQ implementation (2025/11/27)
- [x] Add support for TRON1_SF (2026/02/13)
- [x] Add support for IsaacSim simulator
- [ ] Add support for TRON1_WF
- [ ] Add support for warp-based depth camera
- [ ] Add support for DeepMimic Implementation
