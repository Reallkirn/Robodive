"""Robodive adapter for an offline Qwen3-VL process on the same node."""

import asyncio
import base64
import json
import os
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from vlm_client import (
    StreamedPhaseEvent,
    StreamingPlanHandle,
    VLMPlan,
    _IncrementalPhasesParser,
    _validate_and_normalize_tool_call,
)

from .scene import pair_image, short_list


def request(mode, rgb, scene, task, tcp, width, receipt):
    # No environment labels or ground-truth object poses.
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    context = {
        "task": task,
        "robot_tcp": [round(v, 4) for v in tcp],
        "gripper_width_m": round(width, 4),
        "receipt": receipt,
        "objects": scene,
    }
    common = (
        "The top image is the scene. Below it are numbered crops of the same items. "
        "Match the exact requested item by package appearance, label and shape. "
        "Use only the numbers on the crops. Output JSON only. "
    )
    if mode == "select":
        system = "You control a robot. Select pick and place by packaging type first. Distinguish upright metal cans, dairy cartons, bottles and thin wrapped packets using the heights. The bottom panel is the numbered gallery of crops. Return only a JSON pair [source_id,destination_id]."
        user = (
            task
            + "\nDetected items (centers x,y, height top and footprint dx,dy, all in meters): "
            + json.dumps(scene, separators=(",", ":"))
        )
    elif mode == "rgb":
        system = common + (
            "Return a JSON array of exactly two integers, [item to pick, destination container]. "
            "No markdown or explanation. If uncertain, choose the best visual match."
        )
        user = task
    elif mode == "direct":
        system = common + (
            'You are a tabletop robot. Emit {"phases":["a,x,y,z,0,1,f",...],"end_after_macro":true}. '
            "Substitute actual decimal x,y,z in meters, yaw 0. CSV codes a=approach above, "
            "d=descend to half object height, g=grasp at that height, l=lift, m=move above destination, "
            "r=release there, l=retract. Grip 1 open, 0 closed. Keep closed when carrying. "
            "f fast, n normal, p precise. For pick and place, use 7 phases a,d,g,l,m,r,l. "
            "x,y are calibrated object centers. top,dx,dy are object height and spans in meters. "
            "Keep the grasped item clear of all objects during travel. Do not use pixel coordinates."
        )
        user = json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    else:
        raise ValueError(mode)
    return {
        "rgb": base64.b64encode(jpg).decode(),
        "system": system,
        "user": user,
        "limit": 360 if mode == "direct" else 24,
    }


def stream(sock, data):
    sock.settimeout(60)
    sock.connect(os.environ["RD_SOCK"])
    sock.sendall(json.dumps(data).encode() + b"\n")
    with sock.makefile("rb") as fp:
        for line in fp:
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            yield msg
            if msg.get("done"):
                return
    raise EOFError("Qwen worker closed before final result")


def exchange(handle, data):
    with socket.socket(socket.AF_UNIX) as sock:

        def cancel():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        handle.register_stream_closer(cancel)
        if not handle.aborted:
            yield from stream(sock, data)


def compare_products(handle, kw, rec, elapsed):
    """One language query followed by one visual query. No benchmark class map."""
    m = re.fullmatch(
        r"pick up (?:the )?(.+?) and place it in (?:the )?basket[.]?",
        kw["task_instruction"].lower().strip(),
    )
    if not m:
        raise ValueError("pair only supports a single product into a basket")
    product = m[1]
    query = {
        "system": "Assistant in a grocery store. What is the most typical packaging for this food? Choose from a sealed metal can, a tall bottle/carton, a thin flat wrapper. Just output can, tall, flat or unknown.",
        "user": product,
        "limit": 6,
    }
    kind = ""
    for msg in exchange(handle, query):
        if msg.get("done"):
            rec["package_meta"] = msg
        else:
            kind += msg["delta"]
    kind = kind.strip().lower()
    rec.update(package=kind, package_ms=elapsed())
    sources, basket = short_list(kw["scene_3d"], kind)
    rec.update(candidate_ids=[o["id"] for o in sources], basket_id=basket["id"])
    picture = pair_image(kw["images"]["full_view"], sources)
    query = request("rgb", picture, [], product, [], 0, {})
    query.update(
        system="You identify products from images.",
        user=f"Which product is more likely to contain {product}? Answer left or right.",
        limit=6,
    )
    if len(sources) == 1:
        query.update(
            user=f"Could this product contain {product}? Use the colors and graphics as clues. Answer yes or no.",
            limit=5,
        )
    return query


def compile_pick(raw, scene):
    """Compile an upright tabletop pick. Distances use robot-frame meters."""
    ids = json.loads(raw)
    if not (
        type(ids) is list and len(ids) == 2 and all(type(i) is int for i in ids) and ids[0] != ids[1]
    ):
        raise ValueError("expected two different integer IDs")
    items = {o["id"]: o for o in scene}
    if not all(i in items for i in ids):
        raise ValueError("unrecognized candidate ID")
    a, b = [items[i] for i in ids]
    if not (0 < min(a["dx"], a["dy"]) <= 0.078 and min(b["dx"], b["dy"]) >= 0.085):
        raise ValueError("item or container size rejected")
    z = max(0.019, 0.55 * a["top"])
    carry = max(o["top"] for o in scene) + z + 0.046
    release = b["top"] + z + 0.029

    def stage(name, obj, height, g, speed):
        return [name, obj["x"], obj["y"], round(height, 4), 0, g, speed]

    seq = [
        stage("a", a, carry, 1, "f"),
        stage("d", a, z, 1, "p"),
        stage("g", a, z, 0, "p"),
        stage("l", a, carry, 0, "n"),
        stage("m", b, carry, 0, "n"),
        stage("d", b, release, 0, "p"),
        stage("r", b, release, 1, "p"),
        stage("l", b, carry + 0.04, 1, "n"),
    ]
    return {"phases": [",".join(map(str, row)) for row in seq], "end_after_macro": True}


class LocalPlanner:
    """Keep the stock three-clock event loop. Only this producer is replaced."""

    http_protocol = "local-unix"

    def __init__(self, mode, first_mode=None):
        self.mode = mode
        self.first_mode = first_mode
        self.records = []
        self.pool = ThreadPoolExecutor(max_workers=2)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def plan_stream(self, **kwargs):
        loop = asyncio.get_running_loop()
        handle = StreamingPlanHandle(phase_queue=asyncio.Queue(), final_plan=loop.create_future())
        current_mode = self.first_mode or self.mode
        self.first_mode = None
        self.pool.submit(self._generate, handle, kwargs, current_mode)
        return handle

    def _generate(self, h, kw, mode):
        start = time.monotonic()

        def elapsed():
            return round(1000 * (time.monotonic() - start), 2)

        h.req_start_monotonic = start
        h.tool_name = "execute_trajectory"
        rec = {"mode": mode, "task": kw["task_instruction"], "scene": kw["scene_3d"], "text": ""}
        self.records.append(rec)
        raw = ""
        meta = {}
        parser = _IncrementalPhasesParser()
        sent = 0

        def publish(phase):
            nonlocal sent
            now = time.monotonic()
            if sent == 0:
                h.first_phase_ms = elapsed()
                h.first_phase_monotonic = now
            h._publish(StreamedPhaseEvent(sent, phase, elapsed(), now))
            sent += 1

        try:
            if mode == "pair":
                data = compare_products(h, kw, rec, elapsed)
            else:
                data = request(
                    mode,
                    kw["images"]["third_person"],
                    kw["scene_3d"],
                    kw["task_instruction"],
                    kw["robot_tcp"],
                    kw["gripper_width_m"],
                    kw["receipt"],
                )
            if h.aborted:
                return
            for msg in exchange(h, data):
                if h.aborted:
                    return
                if msg.get("done"):
                    meta = msg
                    break
                if not raw:
                    h.ttft_ms = elapsed()
                    h.ttft_monotonic = time.monotonic()
                delta = msg["delta"]
                raw += delta
                if mode == "direct":
                    phases = parser.feed(delta)
                    if parser.faulted:
                        raise ValueError(parser.fault_reason)
                    for phase in phases:
                        publish(phase)
            payload = raw
            if mode == "pair":
                answers = ["yes"] if len(rec["candidate_ids"]) == 1 else ["left", "right"]
                choice = raw.lower().strip().rstrip(".")
                if choice not in answers:
                    raise ValueError("model did not confirm a candidate")
                side = answers.index(choice)
                rec["ids"] = [rec["candidate_ids"][side], rec["basket_id"]]
                payload = json.dumps(rec["ids"])
            args = compile_pick(payload, kw["scene_3d"]) if mode != "direct" else json.loads(payload)
            _, args, valid, _ = _validate_and_normalize_tool_call("execute_trajectory", args)
            if not valid:
                raise ValueError(args)
            if mode != "direct":
                for phase in args["phases"]:
                    publish(phase)
            rec["valid"] = True
        except Exception as exc:  # noqa: BLE001 - always resolve the controller's waiting future
            if h.aborted:
                return
            args = {"error": str(exc)[:300]}
            rec.update(valid=False, error=args["error"])
            h._mark_fault(args["error"])
        finally:
            rec.update(
                text=raw,
                meta=meta,
                aborted=h.aborted,
                ttft_ms=h.ttft_ms,
                first_phase_ms=h.first_phase_ms,
                elapsed_ms=elapsed(),
                streamed=sent,
            )
        h.decode_done_monotonic = time.monotonic()
        package = rec.get("package_meta", {})
        h._finish(
            VLMPlan(
                "execute_trajectory",
                args,
                "none",
                elapsed(),
                h.ttft_ms,
                meta.get("input_tokens", 0) + package.get("input_tokens", 0),
                0,
                meta.get("generated", 0) + package.get("generated", 0),
                "Qwen3-VL-4B-Instruct",
                rec["valid"],
                first_phase_ms=h.first_phase_ms,
            )
        )
