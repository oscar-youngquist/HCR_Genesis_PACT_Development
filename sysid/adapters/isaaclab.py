# © 2025 ETH Zurich, Robotic Systems Lab; Author: Filip Bjelonic
# SPDX-License-Identifier: Apache-2.0
# Modified from PACE optimizer/actuator: explicit runtime audit, batched name
# mapping, shared parameter application, no training environment or policy.
"""Isaac Sim >=5 native Coulomb/viscous friction; zero implicit drive gains.

PD is computed once in encoder coordinates; PhysX owns passive losses once.
Armature is reflected joint inertia, not link inertia. Nominal URDF inertias
are never modified. No ground plane is spawned.
"""
from pathlib import Path
import inspect
import numpy as np
from ..config import ROOT, permutation


def audit_articulation(robot, sim_major):
    required = (
        "write_joint_armature_to_sim",
        "write_joint_friction_coefficient_to_sim",
        "write_joint_viscous_friction_coefficient_to_sim",
        "write_joint_dynamic_friction_coefficient_to_sim",
        "write_joint_stiffness_to_sim",
        "write_joint_damping_to_sim",
    )
    missing = [k for k in required if not callable(getattr(robot, k, None))]
    if sim_major < 5 or missing:
        raise RuntimeError(
            f"Native SI friction requires Isaac Sim >=5 and modern IsaacLab; missing={missing}. "
            "Drive damping, legacy dimensionless friction and stiffness are not substitutes."
        )
    return {name: str(inspect.signature(getattr(robot, name))) for name in required}


def apply_parameters(robot, joint_ids, p, sim_major):
    """Shared replay/training application. p tensors are [environments,joints].

    Configured friction is equal static/dynamic Coulomb effort (N m), not the
    pre-5.0 load-dependent coefficient. Drive gains stay zero. Only use with an
    explicit-effort actuator with zero internal PD, and disable other passive
    loss/randomization code in any opt-in integration.
    """
    audit_articulation(robot, sim_major)
    robot.write_joint_stiffness_to_sim(0.0, joint_ids=joint_ids)
    robot.write_joint_damping_to_sim(0.0, joint_ids=joint_ids)
    robot.write_joint_armature_to_sim(p["armature"], joint_ids=joint_ids)
    # Set both coefficients atomically: avoids intermediate dynamic > static.
    robot.write_joint_friction_coefficient_to_sim(
        p["friction"],
        joint_dynamic_friction_coeff=p["friction"],
        joint_viscous_friction_coeff=p["damping"],
        joint_ids=joint_ids,
    )


def pd_effort(q, dq, command, bias, effort_limit, velocity_limit):
    """PACE encoder-frame PD with the same DC torque-speed envelope as training.

    Works on numpy arrays or torch tensors; saturation happens before native
    passive losses, matching IsaacLab DCMotor. kp/kd come from published packets.
    """
    torque = (
        command["kp"] * (command["q_des"] - (q - bias))
        + command["kd"] * (command["dq_des"] - dq)
        + command["tau_ff"]
    )
    # Equivalent to DCMotor._clip_effort: positive/negative envelope asymmetry
    # allows braking while preventing motoring beyond no-load speed.
    if isinstance(q, np.ndarray):
        dq = np.clip(dq, -2 * velocity_limit, 2 * velocity_limit)
        upper = np.minimum(effort_limit * (1 - dq / velocity_limit), effort_limit)
        lower = np.maximum(effort_limit * (-1 - dq / velocity_limit), -effort_limit)
        return np.clip(torque, lower, upper)
    dq = dq.maximum(-2 * velocity_limit).minimum(2 * velocity_limit)
    upper = (effort_limit * (1 - dq / velocity_limit)).minimum(effort_limit)
    lower = (effort_limit * (-1 - dq / velocity_limit)).maximum(-effort_limit)
    return torque.maximum(lower).minimum(upper)


class IsaacLabBackend:
    """One fixed-base articulation instance per parallel candidate."""

    def __init__(self, c, capacity=8, device="cuda:0"):
        # AppLauncher MUST run before importing anything that depends on Kit.
        try:
            from isaaclab.app import AppLauncher
        except ImportError as exc:
            raise RuntimeError(
                "IsaacLab unavailable: run this command with IsaacLab's Python runtime"
            ) from exc
        # Kit's supported fast shutdown avoids native extension-destructor crashes
        # in the installed runtime. The CLI NEVER calls close() from a finally
        # block: it flushes errors and exits nonzero before this success-only path.
        self.launcher = AppLauncher(headless=True, device=device, fast_shutdown=True)
        self.app = self.launcher.app
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.asset.importer.urdf")
        import torch
        import isaaclab.sim as sim
        from isaaclab.assets import ArticulationCfg
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass
        from isaaclab.utils.version import get_isaac_sim_version

        self.torch, self.c, self.capacity, self.device = torch, c, capacity, device
        self.major = get_isaac_sim_version().major
        if self.major < 5:
            raise RuntimeError(
                "Isaac Sim >=5 required for physical viscous/Coulomb friction"
            )
        self.sim = sim.SimulationContext(
            sim.SimulationCfg(dt=c["timing"]["physics_dt"], device=device)
        )
        asset = Path(c["asset_path"])
        if not asset.is_absolute():
            asset = ROOT / asset
        urdf_cfg = sim.UrdfConverterCfg(
            asset_path=str(asset),
            fix_base=True,
            merge_fixed_joints=True,
            force_usd_conversion=True,
            joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
                gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0, damping=0.0
                )
            ),
        )
        # Local IsaacLab is newer than the installed 5.1 URDF importer. Build
        # its supported import config explicitly, preserving ALL nominal inertia
        # tensors while merging fixed links. Never patch the installed library or ignore
        # inertia to make the import succeed.
        from isaaclab.sim.converters import UrdfConverter
        import omni.kit.commands

        class NominalUrdfConverter(UrdfConverter):
            def _get_urdf_import_config(self):
                _, config = omni.kit.commands.execute("URDFCreateImportConfig")
                settings = dict(
                    distance_scale=1.0,
                    make_default_prim=True,
                    create_physics_scene=False,
                    density=0.0,
                    convex_decomp=False,
                    collision_from_visuals=False,
                    merge_fixed_joints=True,
                    fix_base=True,
                    self_collision=False,
                    parse_mimic=False,
                    replace_cylinders_with_capsules=False,
                    import_inertia_tensor=True,
                )
                for name, value in settings.items():
                    setter = getattr(config, "set_" + name, None)
                    if setter is None:
                        raise RuntimeError(
                            f"Unsupported URDF importer: cannot set {name}"
                        )
                    setter(value)
                if hasattr(config, "set_merge_fixed_ignore_inertia"):
                    config.set_merge_fixed_ignore_inertia(False)
                return config

        from .usd_cleanup import repair_visual_references, quiet_usd_import

        with quiet_usd_import():
            converted = NominalUrdfConverter(urdf_cfg)
            repaired_visuals = repair_visual_references(Path(converted.usd_path).parent)
        if repaired_visuals:
            print(
                f"Removed {len(repaired_visuals)} dangling importer visual references before cloning; "
                "physics and valid visuals unchanged",
                flush=True,
            )
        spawn = sim.UsdFileCfg(
            usd_path=converted.usd_path,
            articulation_props=sim.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            rigid_props=sim.RigidBodyPropertiesCfg(
                linear_damping=0.0, angular_damping=0.0, disable_gravity=False
            ),
        )
        cfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(c["fixed_base"]["position"]),
                rot=tuple(c["fixed_base"]["quaternion_wxyz"]),
                joint_pos=dict(zip(c["joint_names"], c["home"])),
            ),
            actuators={
                "effort": IdealPDActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=0.0,
                    damping=0.0,
                    armature=0.0,
                    friction=0.0,
                    effort_limit=1e6,
                    effort_limit_sim=1e6,
                    velocity_limit_sim=1e3,
                )
            },
        )

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = cfg

        self.scene = InteractiveScene(
            SceneCfg(num_envs=capacity, env_spacing=3.0, replicate_physics=False)
        )
        self.robot = self.scene["robot"]
        self.sim.reset()
        self.scene.update(c["timing"]["physics_dt"])
        # Same headless STOP-handler fix as IsaacLabSimulator_PACT. Otherwise
        # close() enters an interactive render loop waiting for a Play button.
        handle = getattr(self.sim, "_app_control_on_stop_handle", None)
        if handle is not None:
            handle.unsubscribe()
            self.sim._app_control_on_stop_handle = None
        self.ids = permutation(self.robot.joint_names, c["joint_names"])
        self.audit = audit_articulation(self.robot, self.major)
        self.audit["repaired_visual_references"] = repaired_visuals
        import xml.etree.ElementTree as ET

        nominal_mass = sum(
            float(node.attrib["value"])
            for node in ET.parse(asset).findall(".//inertial/mass")
        )
        actual_mass = self.robot.root_physx_view.get_masses().sum(dim=1).cpu().numpy()
        if not np.allclose(actual_mass, nominal_mass, rtol=1e-4, atol=1e-5):
            raise RuntimeError(
                f"URDF mass was not preserved: nominal={nominal_mass}, imported={actual_mass}"
            )
        self.audit["nominal_total_mass_kg"] = nominal_mass
        self.audit["imported_total_mass_kg"] = actual_mass.tolist()
        self.limit = torch.tensor(c["effort_limit"], device=device)
        self.speed = torch.tensor(c["motor_velocity_limit"], device=device)
        self.active = capacity

    def tensor(self, x):
        return self.torch.as_tensor(x, dtype=self.torch.float32, device=self.device)

    def pad(self, x):
        x = np.asarray(x)
        return self.tensor(
            np.concatenate([x, np.repeat(x[:1], self.capacity - len(x), axis=0)])
        )

    def reset(self, p, q, dq, quaternion):
        self.active = len(q)
        if self.active > self.capacity:
            raise ValueError("Candidate batch exceeds simulator capacity")
        self.scene.reset()
        tensors = {k: self.pad(v) for k, v in p.items()}
        apply_parameters(self.robot, self.ids, tensors, self.major)
        # Read back physical property tensors after application; zero PD drive
        # gains and exact mappings are a runtime invariant, not an assumption.
        for key, attr in (
            ("armature", "joint_armature"),
            ("damping", "joint_viscous_friction_coeff"),
            ("friction", "joint_friction_coeff"),
        ):
            if not self.torch.allclose(
                getattr(self.robot.data, attr)[:, self.ids], tensors[key], atol=1e-6
            ):
                raise RuntimeError(f"IsaacLab rejected {key} mapping")
        native_armature = (
            self.robot.root_physx_view.get_dof_armatures()[:, self.ids].cpu().numpy()
        )
        native_friction = (
            self.robot.root_physx_view.get_dof_friction_properties()[:, self.ids]
            .cpu()
            .numpy()
        )
        for actual, key in (
            (native_armature, "armature"),
            (native_friction[:, :, 0], "friction"),
            (native_friction[:, :, 1], "friction"),
            (native_friction[:, :, 2], "damping"),
        ):
            if not np.allclose(actual, tensors[key].cpu().numpy(), atol=1e-6):
                raise RuntimeError(f"PhysX native readback differs for {key}")
        root = self.robot.data.default_root_state.clone()
        root[:, :3] = (
            self.tensor(self.c["fixed_base"]["position"]) + self.scene.env_origins
        )
        root[:, 3:7] = self.tensor(quaternion)
        root[:, 7:] = 0
        self.robot.write_root_pose_to_sim(root[:, :7])
        self.robot.write_root_velocity_to_sim(root[:, 7:])
        self.robot.write_joint_state_to_sim(
            self.pad(q), self.pad(dq), joint_ids=self.ids
        )
        self.robot.set_joint_effort_target(
            self.torch.zeros_like(self.robot.data.joint_pos)
        )
        self.scene.write_data_to_sim()
        self.scene.update(self.c["timing"]["physics_dt"])

    def state(self):
        return tuple(
            x[: self.active, self.ids].detach().cpu().numpy().copy()
            for x in (self.robot.data.joint_pos, self.robot.data.joint_vel)
        )

    def state_tensor(self):
        """Device snapshots for population scoring; no per-step CPU transfer."""
        return tuple(
            x[: self.active, self.ids].detach().clone()
            for x in (self.robot.data.joint_pos, self.robot.data.joint_vel)
        )

    def step(self, command, bias):
        self.step_tensor(
            {k: self.tensor(v) for k, v in command.items()}, self.tensor(bias)
        )
        if not self.torch.isfinite(self.robot.data.joint_pos).all():
            raise RuntimeError("Nonfinite IsaacLab trajectory")

    def step_tensor(self, command, bias):
        # A smaller final winner replay pads inactive environments with the same
        # candidate. All physics tensors remain float32 as required by PhysX.
        def pad_device(value):
            value = value.to(dtype=self.torch.float32)
            if len(value) < self.capacity:
                value = self.torch.cat(
                    (value, value[:1].expand(self.capacity - len(value), -1))
                )
            return value

        q, dq = (
            self.robot.data.joint_pos[:, self.ids],
            self.robot.data.joint_vel[:, self.ids],
        )
        effort = pd_effort(
            q,
            dq,
            {k: pad_device(v) for k, v in command.items()},
            pad_device(bias),
            self.limit,
            self.speed,
        )
        self.robot.set_joint_effort_target(effort, joint_ids=self.ids)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.c["timing"]["physics_dt"])

    def close(self):
        self.app.close()
