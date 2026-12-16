"""CPU tests. No model weights, simulator assets, credentials or network needed."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harness_loop import HarnessConfig, _ThreeClockEpisode
from local_qwen import bridge
from local_qwen.scene import short_list
from local_qwen.summarize import row
from streaming_otg import QueuedPhase, SharedControlState

LEFT = {"id": 17, "x": 0.4, "y": 0.1, "dx": 0.06, "dy": 0.06, "top": 0.08, "box": [0, 0, 16, 16]}
RIGHT = {**LEFT, "id": 3, "x": 0.46, "box": [16, 0, 32, 16]}
BASKET = {"id": 9, "x": 0.6, "y": -0.2, "dx": 0.18, "dy": 0.18, "top": 0.15}
IMAGE = np.zeros((32, 32, 3), dtype=np.uint8)


class TestPlanning(unittest.IsolatedAsyncioTestCase):
    async def choose(self, scene, answer):
        outputs = iter(["can", answer])

        def respond(_handle, _query):
            yield {"delta": next(outputs)}
            yield {"done": True, "input_tokens": 11, "generated": 1}

        with patch.object(bridge, "exchange", respond):
            planner = bridge.LocalPlanner("pair")
            try:
                h = planner.plan_stream(
                    task_instruction="pick up the beans and place it in the basket",
                    scene_3d=scene,
                    images={"full_view": IMAGE},
                )
                plan = await asyncio.wait_for(h.final_plan, 3)
                return plan, planner.records[0]
            finally:
                planner.close()

    async def test_visual_choice_drives_geometry_and_gripper(self):
        plan, log = await self.choose([LEFT, RIGHT, BASKET], "Right")
        self.assertTrue(plan.parse_ok)
        self.assertEqual(log["ids"], [3, 9])
        self.assertEqual((plan.prompt_tokens, plan.completion_tokens), (22, 2))
        phases = plan.args["phases"]
        self.assertEqual(
            [p["name"] for p in phases],
            ["approach", "descend", "grasp", "lift", "move", "descend", "release", "lift"],
        )
        self.assertEqual([p["gripper"] for p in phases], [1, 1, 0, 0, 0, 0, 1, 1])
        self.assertEqual(phases[2]["tcp_pose"][:3], [0.46, 0.1, 0.044])
        self.assertEqual(phases[6]["tcp_pose"][:2], [0.6, -0.2])
        self.assertGreater(phases[4]["tcp_pose"][2], BASKET["top"])

    async def test_single_candidate_requires_confirmation(self):
        accepted, _ = await self.choose([LEFT, BASKET], "yes")
        rejected, log = await self.choose([LEFT, BASKET], "no")
        self.assertTrue(accepted.parse_ok)
        self.assertFalse(rejected.parse_ok)
        self.assertEqual(log["streamed"], 0)

    def test_reject_wrong_ids_and_ambiguous_scenes(self):
        for pair in ["[17,17]", "[true,9]", "[7,9]", "[9,17]", "[17,3]"]:
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                bridge.compile_pick(pair, [LEFT, RIGHT, BASKET])
        for scene in [[LEFT], [BASKET], [LEFT, RIGHT, LEFT, BASKET], [LEFT, BASKET, BASKET]]:
            with self.assertRaises(ValueError):
                short_list(scene, "can")

    async def test_abort_discards_unfinished_direct_plan(self):
        import threading

        release = threading.Event()

        def streaming(h, query):
            h.register_stream_closer(release.set)
            yield {"delta": '{"phases":["a,0.45,0.1,0.22,0,1,f",'}
            release.wait(3)
            yield {"delta": '"g,0.45,0.1,0.05,0,0,p"]}'}
            yield {"done": True}

        with patch.object(bridge, "exchange", streaming):
            planner = bridge.LocalPlanner("direct")
            try:
                h = planner.plan_stream(
                    task_instruction="pick up the beans",
                    scene_3d=[LEFT, BASKET],
                    robot_tcp=[0.4, 0, 0.2, 3.14, 0, 0],
                    gripper_width_m=0.08,
                    receipt={},
                    images={"third_person": IMAGE},
                )
                first = await asyncio.wait_for(h.phase_queue.get(), 2)
                self.assertEqual(first.phase["name"], "approach")
                h.abort()
                await asyncio.wait_for(h.final_plan, 2)
                self.assertTrue(release.is_set())
                self.assertIsNone(await asyncio.wait_for(h.phase_queue.get(), 2))
            finally:
                release.set()
                planner.close()
            self.assertTrue(planner.records[0]["aborted"])
            self.assertEqual(planner.records[0]["streamed"], 1)


class TestOverride(unittest.TestCase):
    def episode(self, name="approach", locked=False):
        tcp = [0.42, 0.0, 0.22, 3.14, 0, 0]
        ctrl = SharedControlState(tcp)
        ph = QueuedPhase(name, (0.6, 0.1, 0.2, 3.14, 0, 0), phase_id=16, commit_lock=locked)
        ctrl.overwrite_plan([ph], current_tcp=tcp)
        return SimpleNamespace(
            ctrl=ctrl,
            tcp=tcp,
            grip=1.0,
            width=0.078,
            gw_at_grasp=0.0,
            empty=0.003,
            steps=4,
            ms=lambda: 100.0,
            events=[],
        )

    def test_optional_hold_retains_phase_id(self):
        self.assertFalse(HarnessConfig().slow_on_approach_override)
        e = self.episode()
        _ThreeClockEpisode._slow_open_approach(e)
        ph = e.ctrl.snapshot().active_phase
        self.assertEqual((ph.phase_id, ph.speed, ph.gripper), (16, "precise", 1.0))
        self.assertEqual(ph.tcp_pose, tuple(e.tcp))
        self.assertFalse(e.events[0]["blocked"])

    def test_never_retarget_contact_carry_or_closed_gripper(self):
        guarded = self.episode()
        guarded.ctrl.enter_contact_commit(duration_s=5.0)
        loaded, closing, narrow = self.episode(), self.episode(), self.episode()
        loaded.gw_at_grasp = 0.03
        closing.grip = 0.0
        narrow.width = 0.04
        for e in [
            guarded,
            loaded,
            closing,
            narrow,
            self.episode("grasp"),
            self.episode("move"),
            self.episode("release"),
            self.episode(locked=True),
        ]:
            initial = e.ctrl.snapshot()
            _ThreeClockEpisode._slow_open_approach(e)
            self.assertEqual(e.ctrl.snapshot(), initial)
            self.assertEqual(e.events, [])

    def test_peak_drift_includes_braking_and_excludes_new_motion(self):
        sample = {
            "task_id": 0,
            "init": 0,
            "mode": "pair",
            "env_success": False,
            "steps": 4,
            "policy_wall_s": 1.0,
            "calls": [],
            "events": [],
            "status": "end_after_macro",
            "turns": [{"sim_steps": 3}, {"t_first_cmd_ms": 375.0}],
            "changes": [{"step": 1, "tcp": [0, 0, 0], "at_ms": 100.0, "stream_active": False}],
            "trajectory": [{"tcp": [x, 0, 0], "command": 1} for x in (0, 0.03, 0.01, 0.8)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            path.write_text(json.dumps(sample), encoding="utf-8")
            data = row(path, Path(tmp))
        self.assertEqual((data["peak_cm"], data["net_cm"], data["next_cmd_ms"]), (3.0, 1.0, 275.0))
        self.assertEqual(data["passed"], 0)


if __name__ == "__main__":
    unittest.main()
