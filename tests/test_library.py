import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cobot_sim.library import catalog, recordings, video_output


class RecordingLibrary(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runs"
        self.root.mkdir()

    def put(self, name, data=""):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)
        return path

    def test_batches_and_repeated_numbers(self):
        for batch in ("实验一", "实验二"):
            self.put(f"Project A/{batch}/episodes/episode_000003.hdf5")
            self.put(f"Project A/{batch}/previews/03_demo.mp4")
            self.put(f"Project A/{batch}/summary.json")
        self.put("Project A/实验一/episodes/episode_000010.hdf5")
        self.put("Project A/实验一/videos/episode_000003/cam_high.mp4")
        self.put("Project A/实验一/previews/12_unmatched.mp4")
        listing = catalog(self.root)
        self.assertEqual(len(listing["folders"]), 2)
        result = recordings(self.root, "Project A/实验一")
        self.assertEqual(result["reports"], ["summary.json"])
        rows = result["entries"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["videos"], ["previews/03_demo.mp4", "videos/episode_000003/cam_high.mp4"])
        self.assertFalse(rows[1]["videos"])
        self.assertTrue(rows[2]["video_only"])
        self.assertEqual(len(recordings(self.root, "Project A/实验二")["entries"]), 1)

    def test_legacy_and_new_camera_directories(self):
        source = self.put("run/episode_1000.hdf5")
        self.put("run/episode_1001.hdf5")
        self.put("run/video_1000/cam_high.mp4")
        self.put("run/video_1000/cam_right_wrist.mp4")
        out = video_output(self.root, source, "123456")
        self.assertEqual(out, self.root / "run/videos/episode_1000/123456")
        self.put("run/videos/episode_1000/123456/cam_left_wrist.mp4")
        self.put("run/videos/episode_1001.mp4")
        a, b = recordings(self.root, "run")["entries"]
        self.assertEqual(len(a["videos"]), 3)
        self.assertEqual(b["videos"], ["videos/episode_1001.mp4"])
        self.assertEqual(len(catalog(self.root)["folders"]), 1)

    def test_metadata_is_optional_and_folder_scoped(self):
        self.put("archive/data/alpha.hdf5")
        self.put("archive/videos/alpha.mp4")
        self.put("archive/project.json", json.dumps(dict(name="实验", replay=False, labels={"data/alpha.hdf5": "试验一"})))
        self.put("other/alpha.hdf5")
        self.put("other/project.json", "{")
        self.put("other/recording/summary.json")
        self.put("clips/one.mp4")
        index = catalog(self.root)
        self.assertEqual(index["replay"], [str(self.root / "other/alpha.hdf5")])
        self.assertEqual(recordings(self.root, "archive")["entries"][0]["label"], "试验一")
        self.assertEqual(recordings(self.root, "other")["entries"][0]["videos"], [])
        self.assertEqual(recordings(self.root, "other")["reports"], [])
        self.assertTrue(recordings(self.root, "clips")["entries"][0]["video_only"])

    def test_no_cross_directory_or_hidden_files(self):
        episode = self.put("demo/episodes/episode_1.hdf5")
        self.put("demo/.partial/recording.hdf5")
        self.put("demo/episodes/.tmp.hdf5")
        (self.root / "link").symlink_to(self.root / "demo")
        (self.root / "demo/videos").symlink_to(self.root.parent)
        (self.root / "demo/linked.hdf5").symlink_to(episode)
        self.assertEqual(catalog(self.root)["episodes"], [str(episode)])
        for key in ("../", "demo/../demo", "/tmp", "link", "demo/.partial"):
            with self.assertRaises(ValueError):
                recordings(self.root, key)
        with self.assertRaises(FileNotFoundError):
            recordings(self.root, "missing")
        with self.assertRaises(ValueError):
            video_output(self.root, episode, "1")
