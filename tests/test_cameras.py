import unittest
from xml.etree import ElementTree as ET

import numpy as np

from cobot_sim.assets import joint_pose
from cobot_sim.cameras import default_optical_pose
from cobot_sim.robot_files import BUNDLED


class Cameras(unittest.TestCase):
    def test_default_camera_framing(self):
        tree = ET.parse(BUNDLED / "cobot.urdf").getroot()
        joints = {j.find("child").get("link"): j for j in tree.findall("joint")}

        def rest_pose(link):
            matrix = np.eye(4)
            while link in joints:
                joint = joints[link]
                xyz, rot = joint_pose(joint)
                local = np.eye(4)
                local[:3, 3], local[:3, :3] = xyz, rot.as_matrix()
                matrix = local @ matrix
                link = joint.find("parent").get("link")
            return matrix

        mounts = dict(cam_high="mid_camera_link", cam_left_wrist="fl_camera_link", cam_right_wrist="fr_camera_link")

        def project(name, points):
            camera = rest_pose(mounts[name]) @ default_optical_pose(name)
            xyz = (np.asarray(points) - camera[:3, 3]) @ camera[:3, :3]
            self.assertTrue((xyz[:, 2] > 0).all())
            return xyz[:, :2] / xyz[:, 2:] * (1243 * 640 / 1632) + [320, 240]

        # In the high view both ready grippers and the task area must be visible.
        left, right, cube, goal = project("cam_high", [
            [.50, .22, .87], [.50, -.22, .87], [.63, .26, .775], [.61, .15, .757],
        ])
        for x, y in (left, right, cube, goal):
            self.assertTrue(0 < x < 640 and 0 < y < 480)
        self.assertTrue(left[0] < 320 < right[0])
        self.assertLess(cube[1], left[1])
        # Allow the slight yaw of the measured middle-arm base.
        edge = project("cam_high", [[1.1905, .4855, .7569], [1.1905, -.4855, .7569]])
        dx, dy = edge[1] - edge[0]
        self.assertLess(abs(np.degrees(np.arctan2(dy, dx))), .5)

        # At a 40 mm opening the two inner tip corners should be level,
        # centred left/right and below the image centre on both wrists.
        for side, name in (("fl", "cam_left_wrist"), ("fr", "cam_right_wrist")):
            tool = rest_pose(side + "_link6")
            tips = [(tool @ [x, .01, .14, 1])[:3] for x in (.02, -.02)]
            pixels = project(name, tips)
            np.testing.assert_allclose(pixels, [[233, 314], [407, 314]], atol=10)
