"""Exercise the original client over HTTP without loading weights or a simulator."""

import json
import secrets
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from serve_local_responses import Handler, ToolStream, messages

from prompts import STATIC_SYSTEM_PROMPT
from vlm_client import AstraVLMClient


class FixtureBackend:
    """Use the actual server's streaming parser with controlled token fragments."""

    def __init__(self):
        self.paused = threading.Event()
        self.resume = threading.Event()
        self.cancelled = threading.Event()
        self.pause = False
        self.output = (
            '<tool_call>{"name":"execute_trajectory","arguments":{"phases":['
            '"a,0.42,0.0,0.21,0,1,f","l,0.42,0.0,0.25,0,1,n"]}}</tool_call>'
        )

    def predict(self, chat, tools, limit, emit, check):
        self.chat = chat
        self.names = {t["function"]["name"] for t in tools}
        stream = ToolStream(self.names, emit)
        try:
            for i in range(1, len(self.output) + 1):
                check()
                stream.update(self.output[:i])
                if self.pause and self.output[:i].endswith('1,f",'):
                    self.paused.set()
                    if not self.resume.wait(4):
                        raise TimeoutError("test did not resume")
            return stream.finish(), 20, 15
        except ConnectionError:
            self.cancelled.set()
            raise


class TestLocalAPI(unittest.TestCase):
    def setUp(self):
        self.backend = FixtureBackend()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.key = secrets.token_hex(12)
        self.server.model_name = "fixture"
        self.server.backend = self.backend
        t = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def client(self, stream=True):
        c = AstraVLMClient(
            base_url=f"http://127.0.0.1:{self.server.server_port}/v1/responses",
            api_key=self.server.key,
            model="fixture",
            stream=stream,
            proxy="off",
            timeout_s=5,
            max_retries=1,
        )
        self.addCleanup(c.close)
        self.addCleanup(self.backend.resume.set)
        return c

    def test_first_phase_is_available_while_generation_is_paused(self):
        self.backend.pause = True
        c = self.client()
        h = c.plan_stream(
            task_instruction="move",
            step=1,
            images={"third_person": Image.new("RGB", (160, 120)), "wrist": Image.new("RGB", (64, 64))},
        )
        self.assertTrue(self.backend.paused.wait(3))
        first = h.pop_phase(timeout=2)
        self.assertEqual(first.phase["name"], "approach")
        self.assertFalse(h.final_plan.done())
        self.backend.resume.set()
        plan = h.final_plan.result(timeout=4)
        self.assertTrue(plan.parse_ok)
        self.assertEqual([first.phase, h.pop_phase(timeout=1).phase], plan.args["phases"])
        self.assertEqual(self.backend.names, {"execute_trajectory", "finish_task", "query_3d_point"})
        self.assertEqual(self.backend.chat[0]["content"][0]["text"], STATIC_SYSTEM_PROMPT)
        parts = self.backend.chat[1]["content"]
        self.assertEqual(json.loads(parts[0]["text"])["task"], "move")
        self.assertEqual(sum(p["type"] == "image" for p in parts), 2)

    def test_cancel_stops_server_and_allows_next_request(self):
        c = self.client()
        self.backend.pause = True
        h = c.stream_phases(task_instruction="move")
        self.assertIsNotNone(h.pop_phase(timeout=3))
        h.abort()
        self.backend.resume.set()
        self.assertTrue(h.final_plan.result(timeout=3).aborted)
        self.assertTrue(self.backend.cancelled.wait(3))
        self.assertIsNone(h.pop_phase(timeout=1))
        self.backend.pause = False
        self.assertTrue(c.plan(task_instruction="next").parse_ok)

    def test_non_streaming_tools(self):
        c = self.client(stream=False)
        for name, args in (
            ("query_3d_point", {"camera_id": "wrist", "u": 4, "v": 8}),
            ("finish_task", {"status": "success", "reason": 'done } and "quoted"'}),
        ):
            self.backend.output = json.dumps({"name": name, "arguments": args})
            plan = c.plan()
            self.assertTrue(plan.parse_ok)
            self.assertEqual((plan.tool, plan.args), (name, args))

    def test_incomplete_and_unrequested_tools_do_not_fabricate_actions(self):
        c = self.client()
        for text in (
            '<tool_call>{"name":"execute_trajectory","arguments":{"phases":[',
            '{"name":"unrequested","arguments":{}}',
            "no tool call",
        ):
            self.backend.output = text
            h = c.plan_stream()
            plan = h.final_plan.result(timeout=3)
            self.assertFalse(plan.parse_ok)
            self.assertTrue(h.faulted)
            self.assertIsNone(h.pop_phase(timeout=1))

    def test_reject_remote_images(self):
        with self.assertRaises(ValueError):
            messages(
                {
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": "https://example.org/image.jpg"}
                            ],
                        }
                    ]
                }
            )

    def test_truncated_stream_after_first_phase_marks_plan_faulted(self):
        self.backend.output = self.backend.output.split('"l,')[0]
        h = self.client().plan_stream()
        self.assertEqual(h.pop_phase(timeout=2).phase["name"], "approach")
        plan = h.final_plan.result(timeout=3)
        self.assertTrue(h.faulted)
        self.assertFalse(plan.parse_ok)
        self.assertEqual(plan.finish_status, "incomplete")

    def test_invalid_pose_is_rejected_by_original_client(self):
        self.backend.output = json.dumps(
            {
                "name": "execute_trajectory",
                "arguments": {"phases": [{"name": "move", "tcp_pose": [0.4, 0.1, 0.2], "gripper": 1}]},
            }
        )
        h = self.client().plan_stream()
        self.assertFalse(h.final_plan.result(timeout=3).parse_ok)
        self.assertIsNone(h.pop_phase(timeout=1))


if __name__ == "__main__":
    unittest.main()
