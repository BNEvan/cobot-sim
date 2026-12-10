import asyncio
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi import HTTPException

from cobot_sim import ipc
from cobot_sim.console import Action, Start, action, view, start, probe, Probe
from cobot_sim.devices import Hub, Reader, rf_units
from cobot_sim.pads import Pad, bound
from cobot_sim.placement import placement_masks, placement_summary
from cobot_sim.policy import CUBE_PROMPT, policy_context
from cobot_sim.preview import CAMERAS, REVIEW_CAMERAS, Frames, Reviews
from cobot_sim.session import Capture
from cobot_sim.rollout import draw, scene_profile


class Console(unittest.TestCase):
    def test_reconstructed_table_is_optional(self):
        with tempfile.TemporaryDirectory() as folder:
            table = Path(folder) / "workbench.usda"
            with patch("cobot_sim.workbench.WORKBENCH", table):
                cfg = Start(mode="script")
                self.assertNotIn("--workbench", cfg.command("test", "runs/test"))
                table.touch()
                cmd = cfg.command("test", "runs/test")
                self.assertEqual(cmd[cmd.index("--workbench") + 1], str(table))

    def test_duration_is_per_policy_episode_only(self):
        for options, expected in [({}, "60"), ({"policy_seconds": 97}, "97")]:
            cmd = Start(mode="policy", **options).command("test", "runs/test")
            self.assertEqual(cmd[cmd.index("--policy-seconds") + 1], expected)
        for invalid in (0, -1, 1.25, True):
            with self.assertRaises(ValueError):
                Start(mode="policy", policy_seconds=invalid)
        for mode in ("script", "gamepad", "train"):
            self.assertNotIn("--policy-seconds", Start(mode=mode).command("test", "runs/test"))

    def test_center_and_full_placement_share_release_and_stability(self):
        offset = np.array([[0, 0], [43, 0], [43.4, 0], [0, 61], [0, 61.1], [40, 0], [0, 0]])
        extent = np.full_like(offset, 18)
        extent[5] = 18 * np.sqrt(2)
        settled = np.array([True] * 6 + [False])
        center, full = placement_masks(offset, extent, 61, settled)
        np.testing.assert_array_equal(center, [True, True, True, True, False, True, False])
        np.testing.assert_array_equal(full, [True, True, False, False, False, False, False])

    def test_placement_summary_counts_attempts_once(self):
        rows = [{"center_success": True, "full_success": True},
                {"center_success": True, "full_success": False, "result": "timeout"},
                {"result": "connection_failed"}]
        self.assertIsNone(placement_summary([])["center_success_rate"])
        stats = placement_summary(rows)
        self.assertEqual(stats["attempts"], 3)
        self.assertEqual(stats["center_success_rate"], 2/3)
        self.assertEqual(stats["full_success_rate"], 1/3)

    def test_model_prompt_and_cube_scene_are_independent(self):
        models = {"pot": {"task": "in_the_pot", "prompt": "open lid"},
                  "cube": {"task": "cube_placement", "prompt": "place cube"}}
        with patch("cobot_sim.launch.registry", return_value=models), \
             patch("cobot_sim.console.running", return_value=True), \
             patch("cobot_sim.console.model_id", "pot"):
            def prompt(mode, text=""):
                cmd = Start(mode=mode, prompt=text).command("test", "runs/test")
                return cmd[cmd.index("--prompt") + 1]

            self.assertEqual(prompt("policy"), CUBE_PROMPT)
            self.assertEqual(prompt("policy", "   "), CUBE_PROMPT)
            self.assertEqual(prompt("policy", "open lid"), "open lid")
            self.assertEqual(prompt("policy", "test override"), "test override")
            self.assertEqual(prompt("gamepad"), CUBE_PROMPT)
            self.assertEqual(prompt("script"), CUBE_PROMPT)
            info = policy_context("pot", CUBE_PROMPT)
            self.assertEqual(info["evaluation_scope"], "cross_task")
            self.assertEqual(info["success_metric"], "cube_placed_on_target")
            self.assertEqual(policy_context("cube")["evaluation_scope"], "same_task")
            self.assertEqual(policy_context("external")["evaluation_scope"], "unknown_model_task")

    def test_policy_uses_teaching_scene_without_manual_termination(self):
        layout, _ = scene_profile("teleop", gamepad=True)
        self.assertEqual(scene_profile("policy"), (layout, "policy_ready"))
        self.assertEqual(scene_profile("policy", "center-left"), (layout, "policy_ready"))
        self.assertEqual(scene_profile("policy", "original"), ("original", "joint"))
        self.assertEqual(scene_profile("replay"), ("original", "joint"))
        self.assertEqual(scene_profile("replay", recorded={"layout": layout}, manual_replay=True),
                         (layout, "gamepad"))

    def test_web_model_load_passes_page_prompt(self):
        with patch("cobot_sim.console.registry", return_value={"pot": {"prompt": "open lid"}}), \
             patch("cobot_sim.console.model_id", ""), patch("cobot_sim.console.GPU", {}), \
             patch("cobot_sim.console.running", return_value=False), patch("cobot_sim.console.spawn") as spawn:
            for text, expected in (("", CUBE_PROMPT), ("custom instruction", "custom instruction")):
                asyncio.run(action(Action(op="model", on=True, model="pot", prompt=text)))
                cmd = spawn.call_args.args[1]
                self.assertEqual(cmd[cmd.index("--prompt") + 1], expected)

    def test_joycon_reconnect_preserves_live_g7_but_new_usb_session_unbinds(self):
        hub = Hub()
        packet = dict(pid="10a7", time=time.monotonic(), session=1)
        inputs = []
        uid = "3537-10a7-usb"
        with patch("cobot_sim.devices.nodes", side_effect=lambda: iter(inputs)), \
             patch("cobot_sim.devices.ipc.read", return_value=packet), \
             patch("cobot_sim.devices.Reader") as reader:
            reader.side_effect = lambda n, p: MagicMock(fd=n["node"], pad=p, info=n)
            hub.scan()
            hub.command(dict(id=uid, op="bind", slot="left"))
            original, generation = hub.pads[uid], hub.generation
            original.imu_ready = True
            for imu in (False, True):
                inputs.append(dict(id="joyR", kind="joyR", node=str(imu), imu=imu,
                                   readable=True, pid="2007"))
            hub.scan()
            hub.invalid.add("joyR")
            inputs.clear()
            hub.scan()
            self.assertIs(hub.pads[uid], original)
            self.assertTrue(original.imu_ready)
            self.assertEqual(hub.generation, generation)
            packet.update(session=2, time=time.monotonic())
            hub.scan()
            self.assertFalse(hub.pads[uid].slot)
            self.assertFalse(hub.pads[uid].imu_ready)
            self.assertNotEqual(hub.generation, generation)

    def test_telemetry_keeps_wired_and_wireless_profiles_separate(self):
        hub = Hub()
        with patch("cobot_sim.devices.nodes", return_value=[]), \
             patch("cobot_sim.devices.ipc.read") as read:
            for pid, suffix in (("10a7", "usb"), ("10a8", "rf")):
                read.return_value = dict(pid=pid, time=time.monotonic())
                hub.scan()
                self.assertEqual(list(hub.pads), [f"3537-{pid}-{suffix}"])
            read.return_value = dict(pid="1022", time=time.monotonic())
            hub.scan()
            self.assertFalse(hub.pads)

    def test_headless_render_publishes_poses_before_camera_read(self):
        calls = []
        env, kit = MagicMock(), MagicMock()
        env.sim.forward.side_effect = lambda: calls.append("publish")
        settings = kit.carb.settings.get_settings.return_value
        settings.get.return_value = True
        settings.set_bool.side_effect = lambda name, enabled: calls.append(("play", enabled))
        with patch.dict(sys.modules, {"omni": kit, "omni.kit": kit.kit, "omni.kit.app": kit.kit.app,
                                      "carb": kit.carb, "carb.settings": kit.carb.settings}), \
             patch("cobot_sim.rollout.read_rgb", side_effect=lambda *_: calls.append("read") or {}):
            kit.kit.app.get_app.return_value.update.side_effect = lambda: calls.append("pump")
            draw(env, {}, MagicMock(gui=False, runtime=None))
        self.assertEqual(calls, ["publish", ("play", False), "pump", ("play", True), "read"])

    def test_camera_warmup_does_not_publish_or_step_physics(self):
        env, kit, args = MagicMock(), MagicMock(), MagicMock(gui=False)
        with patch.dict(sys.modules, {"omni": kit, "omni.kit": kit.kit, "omni.kit.app": kit.kit.app,
                                      "carb": kit.carb, "carb.settings": kit.carb.settings}), \
             patch("cobot_sim.rollout.read_rgb", return_value={}):
            draw(env, {}, args, advancing=False, publish=False)
        env.sim.forward.assert_called_once()
        env.step.assert_not_called()
        args.runtime.show.assert_not_called()
        args.runtime.review.begin.assert_not_called()

    def test_policy_requires_handshake_before_spawning_isaac(self):
        with patch("cobot_sim.console.Policy", side_effect=ConnectionRefusedError) as client, \
             patch("cobot_sim.console.spawn") as spawn, patch("cobot_sim.console.jobs", {}):
            for endpoint in ("ws://127.0.0.1:8000", "ws://localhost:9800"):
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(start(Start(mode="policy", endpoint=endpoint)))
                self.assertEqual(error.exception.status_code, 409)
                client.assert_called_with(endpoint, 4)
            spawn.assert_not_called()

    def test_probe_uses_configured_endpoint(self):
        with patch("cobot_sim.console.Policy") as client:
            client.return_value.metadata = {"rtc_protocol_version": 1}
            self.assertTrue(probe(Probe(endpoint="ws://localhost:9800"))["ready"])
            client.assert_called_once_with("ws://localhost:9800", 4)
            client.return_value.close.assert_called_once()

    def test_writer_failure_does_not_publish_partial_capture(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "test.hdf5"
            c = Capture()
            c.begin(target, 30, {})
            with patch.object(c.writer, "_write", side_effect=OSError("disk full")):
                c.writer.append(0, [], [], [], dict.fromkeys(CAMERAS))
                with self.assertRaisesRegex(OSError, "disk full"):
                    c.stack.close()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_g7_hid_stick_and_trigger_codes_are_independent(self):
        reader = Reader.__new__(Reader)
        reader.info = dict(pid="1022")
        reader.pad = Pad("test", "g7")
        reader.values = {0: 127, 1: 128, 2: 0, 5: 255, 9: 51, 10: 102}
        reader.axes = dict.fromkeys(reader.values, MagicMock(min=0, max=255))
        reader.update_axes()
        self.assertEqual([reader.pad.raw[k] for k in ("rx", "ry", "lt", "rt")], [-1., 1., .4, .2])

    def test_usb_hotplug_preserves_unaffected_joycon_and_xbox(self):
        def node(uid, imu=False):
            return dict(id=uid, kind=uid, node=uid + str(imu), imu=imu, readable=True, pid="2007")

        inputs = [node("joyR"), node("joyR", True), node("xbox")]
        hub = Hub()
        with patch("cobot_sim.devices.nodes", side_effect=lambda: iter(inputs)), \
             patch("cobot_sim.devices.ipc.read", return_value={}), \
             patch("cobot_sim.devices.Reader") as reader:
            reader.side_effect = lambda n, p: MagicMock(fd=n["node"], pad=p, info=n)
            hub.scan()
            hub.command(dict(id="joyR", op="bind", slot="right"))
            hub.command(dict(id="xbox", op="bind", slot="left"))
            original = hub.pads["joyR"]
            version = hub.generation
            inputs.append(node("g7"))
            hub.scan()
            self.assertIs(original, hub.pads["joyR"])
            self.assertEqual(hub.generation, version)
            self.assertEqual(hub.pads["joyR"].slot, "right")
            self.assertEqual(hub.pads["xbox"].slot, "left")
            inputs.pop(1)
            hub.scan()
            self.assertNotEqual(hub.generation, version)
            self.assertFalse(hub.pads["joyR"].slot)
            hub.close()

    def test_idle_stream_finishes_first_image(self):
        async def check():
            response = await view("three")
            stream = response.body_iterator
            try:
                part = await asyncio.wait_for(anext(stream), timeout=1)
                self.assertTrue(part.startswith(b"--frame\r\n"))
                self.assertIn(b"Content-Length: 4\r\n", part)
                self.assertTrue(part.endswith(b"\r\n\r\nJPEG\r\n--frame\r\n"))
            finally:
                await stream.aclose()

        with tempfile.TemporaryDirectory() as d, patch.object(ipc, "ROOT", Path(d)):
            (ipc.ROOT / "three.jpg").write_bytes(b"JPEG")
            asyncio.run(check())

    def test_export_passes_selected_registry_entry(self):
        with patch("cobot_sim.console.registry", return_value={"first": {}, "second": {}}), \
             patch("cobot_sim.console.path_in_runs", return_value=Path("sample.hdf5")), \
             patch("cobot_sim.console.spawn") as spawn:
            asyncio.run(action(Action(op="export", model="second", episode="sample.hdf5")))
            cmd = spawn.call_args.args[1]
            self.assertEqual(cmd[cmd.index("--model") + 1], "second")
            with self.assertRaises(HTTPException):
                asyncio.run(action(Action(op="export", model="missing", episode="sample.hdf5")))
            spawn.assert_called_once()

    def test_camera_rates_and_cleanup(self):
        views = Reviews(MagicMock(), None)
        slow, fast = REVIEW_CAMERAS[:2]
        views.settings = {slow: dict(hz=1), fast: dict(hz=10)}
        views.deadlines = {slow: 0, fast: 0}
        pairs = [(MagicMock(), MagicMock()) for _ in range(2)]
        views.products = dict(zip((slow, fast), pairs))
        for _, ann in pairs:
            ann.get_data.return_value = np.ones((48, 64, 4), np.uint8)
        with patch("cobot_sim.preview.time.monotonic", side_effect=[1, 1.05, 1.12]):
            self.assertTrue(views.begin())
            self.assertEqual(views.due, [slow, fast])
            views.finish(1)
            self.assertFalse(views.begin())
            self.assertTrue(views.begin())
            self.assertEqual(views.due, [fast])
            self.assertAlmostEqual(views.deadlines[fast], 1.2)
            views.finish(1.12)
        self.assertEqual(views.rates(1.12)[fast], 8.3)
        self.assertEqual(views.rates(5)[fast], 0)
        for product, _ in pairs:
            product.hydra_texture.set_updates_enabled.assert_not_called()
        views.close()
        self.assertFalse(views.captures)
        self.assertFalse(views.products or views.deadlines or views.settings)
        for product, annotator in pairs:
            annotator.detach.assert_called_once_with([product.path])
            product.destroy.assert_called_once()

    def test_profiles(self):
        for mode in ("train", "evaluate", "keyboard", "script", "replay", "policy", "gamepad"):
            cfg = Start(
                mode=mode,
                checkpoint="runs/ppo/recovery-fixed/model_final.pt",
                replay="runs/cube/center-left/episode_1000.hdf5",
            )
            if (
                mode in ("replay", "train", "evaluate")
                and not Path(cfg.checkpoint if mode != "replay" else cfg.replay).is_file()
            ):
                continue
            cmd = cfg.command("test-run", "runs/test-run")
            self.assertIn("--channel", cmd)
            self.assertEqual("--gui" in cmd, mode == "keyboard")
            self.assertNotIn("--review-views", cmd)
            if mode == "gamepad":
                self.assertIn("--input", cmd)
            if mode == "replay":
                self.assertNotIn("--seed", cmd)

    def test_combinations(self):
        for left, right in [("g7", "xbox"), ("xbox", "xbox"), ("joyL", "joyR")]:
            hub = Hub()
            hub.pads = {"1": Pad("1", left), "2": Pad("2", right)}
            hub.command(dict(op="bind", id="1", slot="left"))
            hub.command(dict(op="bind", id="2", slot="right"))

            def read():
                return bound([p.state(0) for p in hub.pads.values()])

            self.assertEqual([p["kind"] for p in read()], [left, right])
            hub.command(dict(op="bind", id="1", slot="single"))
            self.assertIsNone(read()[1])
        _, a = rf_units(np.array([0, 0, 0, 0, 8192, 0]))
        np.testing.assert_array_equal(a, [0, 0, 1])

    def test_capture_discard(self):
        with tempfile.TemporaryDirectory() as d:
            c = Capture()
            p = Path(d) / "test.hdf5"
            c.begin(p, 30, {})
            c.finish(False)
            self.assertFalse(list(Path(d).iterdir()))

    def test_encoder_and_twenty_releases(self):
        def wait(test):
            deadline = time.monotonic() + 6
            while not test() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(test())

        with tempfile.TemporaryDirectory() as d:
            old = ipc.ROOT
            ipc.ROOT = Path(d)
            writer = Frames()
            child = subprocess.Popen(
                [sys.executable, "-m", "cobot_sim.preview"], env=dict(os.environ, COBOT_IPC=d)
            )
            try:
                for name in CAMERAS:
                    writer.put(name, np.full((48, 64, 3), 80, np.uint8))
                wait((ipc.ROOT / "three.jpg").exists)
                for i in range(20):
                    for name in REVIEW_CAMERAS:
                        writer.put(name, np.full((24, 32, 3), 100 + i, np.uint8))
                    path = ipc.ROOT / "six.jpg"
                    wait(path.exists)
                    self.assertEqual(cv2.imread(str(path)).shape, (600, 1200, 3))
                    writer.drop(REVIEW_CAMERAS)
                    wait(lambda: not path.exists())
                    self.assertEqual(len(list(ipc.ROOT.glob("*.rgb"))), 3)
            finally:
                child.terminate()
                child.wait(timeout=3)
                writer.close()
                ipc.ROOT = old
