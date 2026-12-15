"""Reproducible arm-only extraction; never modify the source robot asset."""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from .config import ROOT

SOURCE = ROOT / "resources/robots/b1z1_current/urdf/b1z1_unitree_genesis.urdf"
DESTINATION = ROOT / "sysid/assets/z1_unitree_fixed.urdf"


def asset_text():
    source = ET.parse(SOURCE).getroot()
    # Load only the dependency-free asset helper, not legged_gym/__init__ or a simulator.
    spec = importlib.util.spec_from_file_location(
        "z1_frame_helper", ROOT / "legged_gym/simulator/b1z1_lab_assets.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper._correct_z1_frames(source)
    names = {"link00"}
    joints = []
    pending = list(source.findall("joint"))
    while pending:
        found = [j for j in pending if j.find("parent").get("link") in names]
        if not found:
            break
        for joint in found:
            names.add(joint.find("child").get("link"))
            joints.append(deepcopy(joint))
            pending.remove(joint)
    root = ET.Element("robot", name="z1_fixed_sysid")
    root.append(ET.Comment(" Derived by sysid.z1_asset.asset_text; fixed gripper at 0 rad. "))
    for link in source.findall("link"):
        if link.get("name") in names:
            root.append(deepcopy(link))
    for joint in joints:
        if joint.get("name") == "z1_jointGripper":
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                for child in joint.findall(tag):
                    joint.remove(child)
        root.append(joint)
    for mesh in root.iter("mesh"):
        mesh.set("filename", os.path.relpath(
            (SOURCE.parent / mesh.get("filename")).resolve(), DESTINATION.parent))
    indent_xml(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def indent_xml(root):
    if hasattr(ET, "indent"):
        ET.indent(root, space="  ")
    else:
        # Python 3.8 lacks ET.indent. Preserve non-whitespace URDF content.
        def indent(element, prefix="\n"):
            if not len(element):
                return
            inner = prefix + "  "
            if not (element.text or "").strip():
                element.text = inner
            for i, child in enumerate(element):
                indent(child, inner)
                if not (child.tail or "").strip():
                    child.tail = prefix if i == len(element) - 1 else inner

        indent(root)
