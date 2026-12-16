"""Run Qwen-backed LIBERO simulations and grade after control returns."""

import argparse
import asyncio
import json
import shutil
import subprocess
import time
from functools import wraps
from pathlib import Path

import numpy as np
from PIL import Image

from harness_loop import HarnessConfig, run_episode
from libero_env import LiberoHarnessEnv

from .bridge import LocalPlanner
from .scene import RGBD, pair_image


def encode(path, frames, elapsed):
    fps = 25
    h, w = frames[0][1].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg required")
    args = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as p:
        index = 0
        for i in range(max(1, int(np.ceil(elapsed * fps)))):
            while index + 1 < len(frames) and frames[index + 1][0] <= i / fps:
                index += 1
            p.stdin.write(frames[index][1].tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg failed")


async def rollout(args, mode, init):
    out = args.output / f"{mode}-s{init}"
    out.mkdir(parents=True, exist_ok=False)
    planner = LocalPlanner(mode, first_mode="direct" if args.start_direct else None)
    env = LiberoHarnessEnv(
        suite_name="libero_object",
        task_id=args.task,
        init_state_idx=init,
        seed=0,
        allow_sim_oracle=False,
    )
    try:
        initial = env.reset()
        print(
            "TASK",
            mode,
            init,
            env.task_instruction,
            "initial tcp",
            initial["robot_tcp"],
            "jaw",
            initial["gripper_width_m"],
            "calibrated",
            env.support_plane_valid,
            flush=True,
        )
        Image.fromarray(initial["agentview_rgb"]).save(out / "initial.png")
        trace = []
        frames = [(0.0, initial["agentview_rgb"].copy())]
        step = env.step_controller

        @wraps(step)
        def record(target_pose, gripper, **kwargs):
            state = step(target_pose, gripper, **kwargs)
            now = time.perf_counter() - start
            trace.append(
                {
                    "s": round(now, 5),
                    "target": list(target_pose),
                    "tcp": state.tcp_pose,
                    "command": gripper,
                    "width": state.gripper_width_m,
                }
            )
            if args.video and (len(trace) == 1 or now - frames[-1][0] >= 0.035):
                rgb = env.get_observation(render_wrist=False, render_depth=False)["agentview_rgb"]
                frames.append((time.perf_counter() - start, rgb.copy()))
            return state

        env.step_controller = record
        changes = []

        def change(state):
            if changes or state["phase_name"].lower() != "approach" or state["step"] < args.switch_step:
                return None
            changes.append(
                {
                    "step": state["step"],
                    "at_ms": round(state["elapsed_s"] * 1000, 3),
                    "old": state["active_instruction"],
                    "new": env.task_instruction,
                    "phase": state["phase_name"],
                    "stream_active": state["stream_active"],
                    "tcp": state["tcp_pos"],
                }
            )
            return env.task_instruction

        limit = 2 if args.start_with else 1
        config = HarnessConfig(
            enable_async_3clock=True,
            enable_active_3d=True,
            slow_on_approach_override=args.on_change == "slow",
            enable_midflight_hotswap=False,
            async_enable_medium_roi=False,
            async_enable_cruise_prefetch=False,
            async_max_vlm_calls=limit,
            max_turns=limit,
            max_sim_steps=env.horizon,
            async_max_episode_s=60.0,
        )
        start = time.perf_counter()
        result = await run_episode(
            args.start_with or env.task_instruction,
            env,
            RGBD(),
            planner,
            config=config,
            intent_override_callback=change if args.start_with else None,
        )
        elapsed = time.perf_counter() - start
        # Join any aborted decode before we snapshot its metrics.
        planner.close()
        solved = bool(env.check_success())
        final = env.get_observation(render_wrist=False, render_depth=False)["agentview_rgb"]
        Image.fromarray(final).save(out / "final.png")
        if planner.records and "candidate_ids" in planner.records[0]:
            items = {o["id"]: o for o in planner.records[0]["scene"]}
            pair = [items[i] for i in planner.records[0]["candidate_ids"]]
            Image.fromarray(pair_image(initial["agentview_rgb"], pair)).save(out / "candidates.png")
        summary = {
            "suite": "libero_object",
            "task_id": args.task,
            "init": init,
            "task": env.task_instruction,
            "changes": changes,
            "requested_start": args.start_with,
            "intent_overrides": result.intent_overrides,
            "on_change": args.on_change,
            "abort_times_ms": result.stream_abort_ms_list,
            "mode": mode,
            "model": "Qwen3-VL-4B-Instruct",
            "allow_sim_oracle": False,
            "env_success": solved,
            "policy_wall_s": round(elapsed, 4),
            "steps": len(trace),
            "first_step_s": trace[0]["s"] if trace else None,
            "status": result.finish_status,
            "calls": planner.records,
            "turns": result.turns,
            "events": result.events,
            "trajectory": trace,
        }
        (out / "result.json").write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
                default=lambda a: a.tolist() if hasattr(a, "tolist") else str(a),
            ),
            encoding="utf-8",
        )
        print(
            "RESULT",
            mode,
            init,
            solved,
            round(elapsed, 3),
            len(trace),
            result.finish_status,
            [
                (r.get("receipt_status"), r.get("receipt_reason"), r.get("completed_phases"))
                for r in result.turns
            ],
            [(r.get("text"), r.get("first_phase_ms"), r.get("meta")) for r in planner.records],
            flush=True,
        )
        if args.video:
            encode(out / "wall.mp4", frames, elapsed)
    finally:
        planner.close()
        env.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--states", type=int, nargs="+", default=[0])
    ap.add_argument("--modes", nargs="+", choices=["direct", "rgb", "select", "pair"], default=["pair"])
    ap.add_argument(
        "--start-with", help="Launch with this instruction and switch to the benchmark goal in approach."
    )
    ap.add_argument("--switch-step", type=int, default=4)
    ap.add_argument("--on-change", choices=["stock", "slow"], default="stock")
    ap.add_argument(
        "--start-direct",
        action="store_true",
        help="For cancellation tests only, first stream raw phases.",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    if args.on_change == "slow" and not args.start_with:
        ap.error("--on-change slow needs --start-with")
    if args.start_direct and not args.start_with:
        ap.error("--start-direct needs --start-with")
    if args.switch_step < 1:
        ap.error("--switch-step must be positive")
    for init in args.states:
        for mode in args.modes:
            await rollout(args, mode, init)


if __name__ == "__main__":
    asyncio.run(main())
