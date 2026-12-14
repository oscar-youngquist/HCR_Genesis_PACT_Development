"""CPU-render prescribed B1/Z1 joint targets; not a dynamics/safety validation.

Optional rendering dependencies: pybullet==3.2.7, trimesh[collada], Pillow,
imageio and imageio-ffmpeg. No training simulator, policy, or hardware transport
is opened; PyBullet is used only for FK and CPU rendering, never dynamics steps.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from sysid.collection import dry_run, metadata
from sysid.config import load_config, file_digest, validate_config
from sysid.protocol import expand_protocol
from sysid.trajectory import Excitation


def preview_config(c, calf_amplitude=None):
    """Override only this preview; leave the hardware collection config untouched."""
    c = copy.deepcopy(c)
    if calf_amplitude is not None:
        if c["robot_type"] != "B1":
            raise ValueError("Calf overrides apply only to B1")
        if not np.isfinite(calf_amplitude) or calf_amplitude < 0:
            raise ValueError("Calf amplitude must be finite and nonnegative")
        for i, name in enumerate(c["joint_names"]):
            if name.endswith("_calf_joint"):
                c["excitation_amplitude"][i] = calf_amplitude
    return validate_config(c)


def command_preview(c):
    protocol = json.loads((ROOT / c["default_protocol"]).read_text())
    trials = expand_protocol(c, protocol)
    records = [dry_run(tc, metadata(tc, "preview", "preview", s["trial_id"],
                                    "dry-run-kinematic", "visual-preview"), trial=s)
               for tc, s in trials]
    a = records[0].arrays
    for r in records[1:]:
        np.testing.assert_array_equal(a["q_des"], r.arrays["q_des"])
        np.testing.assert_array_equal(a["command_t"], r.arrays["command_t"])
    duration = Excitation(trials[0][0], c["home"], trial=trials[0][1]).duration
    pre = max(g["bounds"][1] for g in c["parameters"]["delay"]["groups"]) + 2 * c["timing"]["publish_dt"]
    return a, pre, duration, [s for _, s in trials]


def render_asset(source, directory):
    import trimesh
    tree = ET.parse(source)
    meshes = {}
    for node in tree.getroot().iter("mesh"):
        path = (source.parent / node.get("filename")).resolve()
        if path not in meshes:
            target = directory / (hashlib.sha256(str(path).encode()).hexdigest()[:12] + ".stl")
            # Resolve the DAE scene graph/units once; keep the URDF visual origin.
            trimesh.load(str(path), force="mesh", process=False).export(target)
            meshes[path] = target
        node.set("filename", str(meshes[path]))
    result = directory / "b1_preview.urdf"
    tree.write(result, encoding="utf-8", xml_declaration=True)
    return result


def phase(c, t):
    e = c["excitation"]
    start = e["ramp_s"] + e["settle_s"]
    if t < start:
        return "Startup / settling"
    if t <= start + e["duration"]:
        return "Joint chirp: %.2f Hz" % (e["f0"] + (e["f1"] - e["f0"]) * (t - start) / e["duration"])
    return "Settling / return"


def main(default_config="b1.json"):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--config", type=Path, default=ROOT / "sysid/configs" / default_config)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--calf-amplitude", type=float, help="Preview-only calf excursion in radians about home")
    args = p.parse_args()
    c = preview_config(load_config(args.config), args.calf_amplitude)
    if c["robot_type"] not in {"B1", "Z1"} or args.fps < 1 or args.fps > 60:
        p.error("This preview requires B1/Z1 and 1..60 fps")
    is_arm = c["robot_type"] == "Z1"
    video_name = f'{c["robot_type"].lower()}_sysid_joint_motion.mp4'
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Use a new/empty output directory")
    a, pre, duration, specs = command_preview(c)
    import pybullet as pb
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    args.out.mkdir(parents=True, exist_ok=True)
    source = (ROOT / c["asset_path"]).resolve()
    times = np.arange(round(duration * args.fps)) / args.fps
    ids = np.searchsorted(a["command_t"], times + pre + 1e-9, side="right") - 1
    q = a["q_des"][ids]
    assert np.isfinite(q).all()
    assert np.all(q >= c["q_min"]) and np.all(q <= c["q_max"])
    fontpath = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(fontpath, 22)
    small = ImageFont.truetype(fontpath, 17)
    client = pb.connect(pb.DIRECT)
    try:
        with tempfile.TemporaryDirectory(prefix="b1-preview-") as tmp:
            asset = render_asset(source, Path(tmp))
            qw, qx, qy, qz = c["fixed_base"]["quaternion_wxyz"]
            robot = pb.loadURDF(str(asset), c["fixed_base"]["position"], [qx, qy, qz, qw],
                                useFixedBase=True, flags=pb.URDF_USE_INERTIA_FROM_FILE)
            joints = {pb.getJointInfo(robot, j)[1].decode(): j for j in range(pb.getNumJoints(robot))}
            joint_ids = [joints[name] for name in c["joint_names"]]
            leg_colors = {"FR": [0.16, .53, .68, 1], "FL": [.24, .68, .76, 1],
                          "RR": [.81, .38, .18, 1], "RL": [.95, .61, .25, 1]}
            for j in range(-1, pb.getNumJoints(robot)):
                name = "trunk" if j < 0 else pb.getJointInfo(robot, j)[12].decode()
                color = next((v for k, v in leg_colors.items() if name.startswith(k)), [.28, .31, .34, 1])
                if is_arm:
                    color = [.18, .60, .69, 1] if j % 2 else [.85, .48, .22, 1]
                pb.changeVisualShape(robot, j, rgbaColor=color)
            floor = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[2, 2, .01], rgbaColor=[.88, .9, .91, 1])
            pb.createMultiBody(baseMass=0, baseVisualShapeIndex=floor, basePosition=[0, 0, -.02])
            views = [pb.computeViewMatrixFromYawPitchRoll([0, 0, .68], 1.85, yaw, -16, 0, 2)
                     for yaw in (45, 90)]
            if is_arm:
                # Frame the entire prescribed motion, including the fixed gripper.
                bounds = []
                for sample in q[::args.fps]:
                    for j, value in zip(joint_ids, sample):
                        pb.resetJointState(robot, j, float(value))
                    bounds.extend(pb.getAABB(robot, j) for j in range(-1, pb.getNumJoints(robot)))
                bounds = np.asarray(bounds)
                low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
                center = (low + high) / 2
                distance = max(1., float(np.linalg.norm(high - low)) * 1.6)
                views = [pb.computeViewMatrixFromYawPitchRoll(center, distance, yaw, -12, 0, 2)
                         for yaw in (40, 0)]
            projection = pb.computeProjectionMatrixFOV(49, 640 / 536, .05, 10)
            image_min, image_max = 255, 0
            displacement = 0.
            previous = None
            with imageio.get_writer(args.out / video_name, fps=args.fps,
                                    codec="libx264", quality=8, macro_block_size=1) as writer:
                for i, t in enumerate(times):
                    for j, value in zip(joint_ids, q[i]):
                        pb.resetJointState(robot, j, float(value))
                    canvas = Image.new("RGB", (1280, 720), "#fafafa")
                    for k, view in enumerate(views):
                        pixels = pb.getCameraImage(640, 536, viewMatrix=view, projectionMatrix=projection,
                                                   renderer=pb.ER_TINY_RENDERER, shadow=1,
                                                   lightDirection=[1, -2, 3])[2]
                        rgb = np.asarray(pixels, dtype=np.uint8)[:, :, :3]
                        image_min, image_max = min(image_min, int(rgb.min())), max(image_max, int(rgb.max()))
                        if k == 0:
                            if previous is not None:
                                displacement += float(np.abs(rgb.astype(float) - previous).mean())
                            previous = rgb.astype(float)
                        canvas.paste(Image.fromarray(rgb), (640 * k, 82))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((24, 12), f'{c["robot_type"]} system-ID | prescribed joint motion | real-time', fill="#1c2630", font=font)
                    support = "Fixed arm base and gripper." if is_arm else "Fixed torso, feet clear."
                    draw.text((24, 46), support + " Commanded-target playback, NOT a dynamics or safety validation.", fill="#454545", font=small)
                    draw.text((24, 94), "Three-quarter view", fill="#202020", font=small)
                    draw.text((664, 94), "Side view" if is_arm else "Front view", fill="#202020", font=small)
                    draw.text((24, 624), f"{t:05.2f} / {duration:.0f} s     {phase(c, t)}", fill="#1c2630", font=font)
                    amplitudes = ", ".join(f"{name.split('_')[1]} +/-{amp:.2f}" for name, amp in zip(c["joint_names"][:3], c["excitation_amplitude"][:3]))
                    label = f"Excursion (rad): {amplitudes} | cyan: front legs | orange: rear legs"
                    if is_arm:
                        label = "Six joint excursions (rad): " + ", ".join(f"+/-{v:.2f}" for v in c["excitation_amplitude"])
                    draw.text((24, 659), label, fill="#454545", font=small)
                    draw.text((24, 687), "Both collection conditions share these targets; feedforward-induced deviations are not simulated.", fill="#454545", font=small)
                    writer.append_data(np.asarray(canvas))
                    if i in {0, round(12 * args.fps), round(18 * args.fps)}:
                        canvas.save(args.out / f"frame_{t:05.2f}s.png")
                    if i % (5 * args.fps) == 0:
                        print(f"Rendered {t:.1f}/{duration:.1f} seconds", flush=True)
            if image_max - image_min < 30 or displacement <= 0:
                raise RuntimeError("Rendered frames are blank or stationary")
    finally:
        pb.disconnect(client)
    np.savez_compressed(args.out / "rendered_joint_targets.npz", time_s=times, q_des_rad=q,
                        joint_names=np.array(c["joint_names"]))
    report = dict(kind="kinematic prescribed-target preview; no dynamics/hardware",
                  duration_s=duration, fps=args.fps, frames=len(times), resolution=[1280, 720],
                  initial_pose="configured home; measured hardware startup may differ",
                  checkpoint=None, source_urdf=str(source), source_sha256=file_digest(source),
                  code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  command=sys.argv, config=c, trial_specs=specs,
                  q_min_rad=q.min(axis=0).tolist(), q_max_rad=q.max(axis=0).tolist(),
                  nonblank_pixel_range=[image_min, image_max], accumulated_frame_difference=displacement,
                  both_conditions_have_identical_position_targets=True, hardware_commands_sent=False)
    (args.out / "preview_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out / video_name)


if __name__ == "__main__":
    main()
