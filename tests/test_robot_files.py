from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from cobot_sim.robot_files import BUNDLED, LOCAL_URDF, LOCAL_USD, default_urdf, default_usd


class RobotFiles(unittest.TestCase):
    def test_bundle_is_portable(self):
        root = ET.parse(BUNDLED / "cobot.urdf")
        meshes = {Path(e.attrib["filename"]) for e in root.findall(".//mesh")}
        self.assertEqual(len(meshes), 28)
        for name in meshes:
            self.assertFalse(name.is_absolute())
            self.assertTrue((BUNDLED / name).resolve().is_relative_to(BUNDLED.resolve()))
            self.assertTrue((BUNDLED / name).is_file(), name)
        with (BUNDLED / "cobot.usd").open("rb") as f:
            self.assertEqual(f.read(8), b"PXR-USDC")
        report = json.loads((BUNDLED / "cobot.json").read_text())
        self.assertEqual(report["pose_source"], "nominal")
        active = {e.attrib["name"] for e in root.findall("joint") if e.attrib["type"] != "fixed"}
        self.assertEqual(len(active), 16)
        self.assertEqual(active, set(report["active_joints"]))

    def test_local_overrides_require_a_pair(self):
        with TemporaryDirectory() as d, chdir(d):
            local = (LOCAL_USD, LOCAL_URDF)
            bundled = (BUNDLED / "cobot.usd", BUNDLED / "cobot.urdf")
            self.assertEqual((default_usd(), default_urdf()), bundled)
            LOCAL_USD.parent.mkdir(parents=True)
            LOCAL_URDF.touch()
            self.assertEqual((default_usd(), default_urdf()), bundled)
            LOCAL_USD.touch()
            self.assertEqual((default_usd(), default_urdf()), local)
            self.assertEqual(default_urdf(bundled[0].resolve()), bundled[1])
            LOCAL_URDF.unlink()
            self.assertEqual((default_usd(), default_urdf()), bundled)
