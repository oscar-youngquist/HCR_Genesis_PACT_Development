"""Offline checks for training and sysid URDF provenance, without simulators."""
import ast
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.update_unitree_models import MODELS, ROOT, UPSTREAM, build
from sysid.config import load_config


@pytest.mark.parametrize("source,filename", MODELS.items())
def test_unitree_training_model(source, filename):
    path = source.with_name(filename)
    assert path.read_text() == build(source)
    model = ET.parse(path).getroot()
    original = ET.parse(source).getroot()
    b1 = ET.parse(UPSTREAM / "b1.urdf").getroot()
    z1 = ET.parse(UPSTREAM / "z1.urdf").getroot()
    links = {link.get("name"): link for link in model.findall("link")}
    assert len(links) == len(model.findall("link"))
    assert len(model.findall("joint")) + 1 == len(links)
    assert [j.get("name") for j in model.findall("joint[@type='revolute']")] == [
        j.get("name") for j in original.findall("joint[@type='revolute']")]
    for mesh in model.iter("mesh"):
        assert (path.parent / mesh.get("filename")).is_file()
    for src in [b1] + ([z1] if "link00" in links else []):
        for link in src.findall("link"):
            if link.find("inertial") is None:
                continue
            target = links[link.get("name")]
            for tag in ("inertial/mass", "inertial/inertia"):
                assert target.find(tag).attrib == link.find(tag).attrib
            origin = link.find("inertial/origin")
            if origin is None:
                assert target.find("inertial/origin") is None
            else:
                assert target.find("inertial/origin").get("xyz") == origin.get("xyz")
        for joint in src.findall("joint[@type='revolute']"):
            child = joint.find("child").get("link")
            actual = next(j for j in model.findall("joint") if j.find("child").get("link") == child)
            for tag in ("limit", "axis", "origin", "parent"):
                assert actual.find(tag).attrib == joint.find(tag).attrib
    masses = [float(m.get("value")) for m in model.findall("link/inertial/mass")]
    assert sum(masses) == pytest.approx(67.80196983 if "link00" in links else 62.58)
    for tensor in model.findall("link/inertial/inertia"):
        xx, xy, xz, yy, yz, zz = (float(tensor.get(k)) for k in ("ixx","ixy","ixz","iyy","iyz","izz"))
        assert np.all(np.linalg.eigvalsh([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]]) > 0)


def test_training_and_collection_use_updated_models():
    paths = {src.with_name(name) for src, name in MODELS.items()}
    assert ROOT / load_config(ROOT / "sysid/configs/b1.json")["asset_path"] in paths
    for task in ("b1_unifp", "b1z1_unifp", "b1z1_pact", "b1z1_pact_pos"):
        config = ROOT / "legged_gym/envs" / task.split("_")[0] / task / (task + "_config.py")
        urdfs = {Path(node.value.format(LEGGED_GYM_ROOT_DIR=ROOT))
                 for node in ast.walk(ast.parse(config.read_text()))
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and node.value.endswith(".urdf")}
        assert urdfs == {p for p in paths if ("b1z1" in p.name) == task.startswith("b1z1")}
