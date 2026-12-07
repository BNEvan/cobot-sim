from contextlib import chdir
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from cobot_sim.assets import aligned_middle, fixed_poses, freeze, joint_pose
from cobot_sim.cameras import REVIEW_CAMERAS
from cobot_sim.control import command, physical_targets, robot_state
from cobot_sim.policy import CAMERAS, observation, sample_frame
from cobot_sim.recording import Episode, replay_frames


class ControlContracts(unittest.TestCase):
    def test_station_poses_are_optional_but_partial_archives_fail(self):
        left, right = np.array([.2, .3, .8]), np.array([.2, -.3, .8])
        with tempfile.TemporaryDirectory() as root, chdir(root):
            center, rotation, delta, mid, rear = fixed_poses(None, left, right)
            np.testing.assert_allclose(center, [.15, 0., 1.12])
            np.testing.assert_allclose(rotation.as_matrix(), np.eye(3))
            self.assertIsNone(delta)
            self.assertEqual(len(mid), 6)
            self.assertEqual(set(rear), {"rear_left", "rear_right"})
            with self.assertRaises(FileNotFoundError):
                fixed_poses(Path("missing"), left, right)
            Path("real2sim_trans").mkdir()
            Path("real2sim_trans/task2-sources.tar.gz").touch()
            with self.assertRaisesRegex(FileNotFoundError, "task2-supplement"):
                fixed_poses(None, left, right)

    def test_gripper_sign_and_joint_order(self):
        state = np.arange(14, dtype=np.float32) / 100
        state[13] = .08
        physical = physical_targets(state)
        np.testing.assert_allclose(physical[[6, 7, 14, 15]], [.03, -.03, .04, -.04])
        np.testing.assert_allclose(robot_state(physical), state)
        limits = (([-2] * 6 + [0]) * 2, [2] * 6 + [.08] + [2] * 6 + [.08])
        limited = command(np.ones(14), np.zeros(14), limits)
        np.testing.assert_allclose(limited[[0, 6, 7, 13]], [.01, .08, .01, .08])
        with self.assertRaises(ValueError):
            command(np.full(14, np.nan), limited, limits)

    def test_fixed_joint_composes_origin_rotation(self):
        joint = ET.fromstring("""
            <joint type="prismatic"><parent link="a"/><child link="b"/>
            <origin xyz="0 0 1" rpy="0 0 1.5707963267949"/><axis xyz="1 0 0"/>
            <limit lower="0" upper="1"/></joint>
        """)
        freeze(joint, .2)
        self.assertEqual(joint.get("type"), "fixed")
        np.testing.assert_allclose(joint_pose(joint)[0], [0, .2, 1], atol=1e-9)
        self.assertIsNone(joint.find("limit"))

    def test_mid_alignment_preserves_measured_vertical_increment(self):
        def transform(xyz):
            matrix = np.eye(4)
            matrix[:3, 3] = xyz
            return {"matrix": matrix.tolist()}
        touch = {"left": transform([0, .30, 0]), "right": transform([0, -.30, 0]),
                 "mid": transform([-.04, -.026, .317])}
        p, rotation, _ = aligned_middle(touch, np.array([.23, .30, .775]),
                                        np.array([.23, -.30, .775]))
        np.testing.assert_allclose(p, [.19, -.026, 1.092])
        np.testing.assert_allclose(rotation.as_matrix(), Rotation.identity().as_matrix())

    def test_recording_replays_absolute_targets(self):
        state = np.zeros(14, dtype=np.float32)
        requested = np.full(14, 1., dtype=np.float32)
        applied = np.full(14, .01, dtype=np.float32)
        frames = {name: np.zeros((8, 12, 3), dtype=np.uint8) for name in CAMERAS}
        for value, name in enumerate(REVIEW_CAMERAS, 1):
            frames[name] = np.full((8, 12, 3), value, dtype=np.uint8)
        policy_images = observation(state, frames, "move")["images"]
        self.assertEqual(set(policy_images), set(CAMERAS))
        self.assertEqual(policy_images["cam_high"].shape, (3, 8, 12))
        with tempfile.TemporaryDirectory() as staging:
            episode = Path(staging) / "test.hdf5"
            with Episode(episode, 30, {"seed": 8}) as recording:
                recording.append(0, state, requested, applied, frames)
                recording.append(1, state, requested, applied, frames)
            with patch("cobot_sim.launch.registry", return_value={"other": {"prompt": "fallback"}}):
                self.assertEqual(sample_frame(episode, model="other")["prompt"], "fallback")
                with h5py.File(episode, "r+") as f:
                    f.attrs["metadata_json"] = '{"prompt": "recorded"}'
                self.assertEqual(sample_frame(episode, model="other")["prompt"], "recorded")
                self.assertEqual(sample_frame(episode, prompt="override")["prompt"], "override")
            restored, t, action, valid = replay_frames(episode)
            np.testing.assert_allclose(restored, state)
            np.testing.assert_allclose(t, [0, 1/30])
            np.testing.assert_allclose(action, [applied, applied])
            self.assertTrue(valid.all())
            with h5py.File(episode) as recorded:
                self.assertEqual(set(recorded["observations/images"]), set(CAMERAS))
                previews = recorded["rollout/preview_images"]
                self.assertEqual(set(previews), set(REVIEW_CAMERAS))
                for name in REVIEW_CAMERAS:
                    np.testing.assert_array_equal(previews[name][:], [frames[name]] * 2)


if __name__ == "__main__":
    unittest.main()
