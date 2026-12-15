# Unitree B1 and Z1 models

The source is [unitreerobotics/unitree_ros at 42af0795621533717003885bdcbe1c88266a1ce4](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots).
The original BSD 3-Clause terms are in LICENSE.

* The two reference URDFs here are verbatim copies from robots/{b1,z1}_description/xacro. They contain ROS package paths.
* The five updated B1 visual DAE files from robots/b1_description/meshes live under resources/robots/b1/meshes/unitree. The existing Z1 visual meshes already match the pinned release.
* Run `python scripts/update_unitree_models.py` from the repository root to rebuild the runtime assets offline. Run `python -m pytest -q tests/test_unitree_models.py` to check them.

The generator uses existing simulator-specific URDFs as templates. It retains their collision shapes, foot and end-effector links, arm mount, gripper, joint names and frame conventions. It imports B1 inertial blocks and visual meshes, including the mass and transforms of the fixed rotor and camera links. It omits the demonstrative rotor cylinders and Gazebo plugins. Fixed rotor masses do not implement a geared motor armature model.

The Z1 arm uses Unitree's inertial coefficients and six limits, matched by child link. The standalone upstream arm has no gripper. The project gripper remains articulated for training and fixed for standalone system identification. The original models remain available for old configurations. Use the original revision to reproduce historical training runs.
