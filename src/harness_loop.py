"""Skydive-RUA v5 Asynchronous Streaming Main Loop.

Zero-oracle closed-loop embodied execution engine implementing:
1. SSE First-Phase Streaming Liftoff (`vlm_client.stream_phases()`): robot starts executing
   Phase 0 immediately after first-phase arrival (~200ms post-TTFT) while Phases 1..N continue
   decoding concurrently; cooperative `handle.abort()` cancels remaining decode on Watchdog abort.
2. Persistent C2 SmoothHotSwapOTG Servo (`streaming_otg.py`): velocity- and acceleration-continuous
   trajectory generation consuming `SharedControlState` revisions across phases without hard stops.
3. Live Mid-Flight RGB-D Target Hot-Swap (`perception.track_target_midflight()`): asynchronous
   visual re-tracking during approach flights that redirects `SharedControlState` mid-air after
   Gateway Preview verification, shifting downstream grasp phases in the same VLM turn.
4. Parachute Watchdog (pure proprioceptive force/stall + gripper-width verification) & Lookahead
   Async Prefetch for multi-turn horizons.

Strictly ZERO simulator success-oracle calls anywhere in this module:
the policy terminates solely on `finish_task`, clean `end_after_macro` completion, `max_turns`,
or safety abort; external evaluators assess task success strictly AFTER `run_episode()` returns.
"""

from __future__ import annotations

import asyncio
import inspect
import weakref
import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hud_renderer import HUDRecorder, HUDState

try:
    from streaming_otg import OTGConfig, SafetyEnvelope, SharedControlState, SmoothHotSwapOTG
except Exception:  # pragma: no cover - optional fallback if module unavailable
    OTGConfig = None  # type: ignore[assignment]
    SafetyEnvelope = None  # type: ignore[assignment]
    SharedControlState = None  # type: ignore[assignment]
    SmoothHotSwapOTG = None  # type: ignore[assignment]

_GENERIC_DISCOVERY_LABELS = frozenset({
    "object",
    "container",
    "box",
    "bottle",
    "can",
    "carton",
    "jar",
    "package",
    "block",
    "cylinder",
    "tool",
})

DEFAULT_MAX_TURNS = 25
DEFAULT_EMPTY_GRASP_WIDTH = 0.003


def _resolve_episode_provenance(env: Any, perception: Any, enable_active_3d: bool) -> Tuple[str, bool]:
    """Derive authoritative (perception_mode, sim_oracle_allowed) consistently across batch/streaming/async."""
    sim_oracle_allowed = bool(_safe_getattr(env, "allow_sim_oracle", False))
    perc_mode = getattr(perception, "perception_mode", None) if perception is not None else None
    env_mode = _safe_getattr(env, "perception_mode", None)
    if sim_oracle_allowed:
        mode = str(perc_mode or env_mode or "oracle_sim")
    elif not enable_active_3d:
        mode = "raw_rgb"
    else:
        mode = str(perc_mode or env_mode or "visual_rgbd")
    return mode, sim_oracle_allowed


def _attach_ready_pose_tcp(receipt: Dict[str, Any], obs: Any) -> None:
    """Attach calibrated ready_pose_tcp identically across batch, streaming_v4, and async_3clock turns."""
    if isinstance(obs, Mapping) and obs.get("ready_pose_tcp") is not None:
        receipt["ready_pose_tcp"] = obs["ready_pose_tcp"]


def _phases_equivalent(p_a: Mapping[str, Any], p_b: Mapping[str, Any]) -> bool:
    """Compare two normalized trajectory phases on action, 6D tcp_pose, gripper, speed, expect_holding, and anchor."""
    if str(p_a.get("name", "")).strip().lower() != str(p_b.get("name", "")).strip().lower():
        return False
    if str(p_a.get("speed", "normal")).strip().lower() != str(p_b.get("speed", "normal")).strip().lower():
        return False
    if p_a.get("expect_holding") != p_b.get("expect_holding"):
        return False
    if str(p_a.get("anchor_id") or "").strip() != str(p_b.get("anchor_id") or "").strip():
        return False
    try:
        if abs(float(p_a.get("gripper", 1.0)) - float(p_b.get("gripper", 1.0))) > 1e-4:
            return False
        ta = [float(x) for x in (p_a.get("tcp_pose") or [])]
        tb = [float(x) for x in (p_b.get("tcp_pose") or [])]
        if len(ta) != len(tb) or len(ta) < 3:
            return False
        return all(abs(a - b) <= 1e-4 for a, b in zip(ta, tb))
    except Exception:
        return False


def _snapshot_raw_phase(phase: Mapping[str, Any]) -> Dict[str, Any]:
    """Return an immutable shallow copy of a decoded VLM phase (with copied tcp_pose) before mutation."""
    snap = dict(phase)
    if isinstance(snap.get("tcp_pose"), (list, tuple)):
        snap["tcp_pose"] = [float(x) for x in snap["tcp_pose"]]
    return snap


def _execute_query_3d_point(
    perception: Any,
    plan_args: Mapping[str, Any],
    env: Any,
    cfg: "HarnessConfig",
    queried_points_buf: List[Dict[str, Any]],
    consec_query_turns: int,
    obs: Any = None,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Shared camera-aware query_3d_point execution across batch, streaming_v4, and async_3clock."""
    cam_id = str(plan_args.get("camera_id", "third_person") or "third_person")
    u_raw = plan_args.get("u")
    v_raw = plan_args.get("v")
    try:
        pt_3d = None
        unproj = getattr(perception, "unproject_pixel", None)
        if callable(unproj):
            sig_q = inspect.signature(unproj)
            if len(sig_q.parameters) == 1:
                pt_3d = unproj(plan_args)
            else:
                pt_3d = unproj(cam_id, int(round(float(u_raw))), int(round(float(v_raw))))
        else:
            q_fn = getattr(perception, "query_3d_point", None)
            if callable(q_fn):
                q_raw = q_fn(obs, float(u_raw), float(v_raw))
                if isinstance(q_raw, Mapping):
                    if q_raw.get("error"):
                        raise RuntimeError(str(q_raw["error"]))
                    pt_3d = q_raw.get("point_3d")
                else:
                    pt_3d = q_raw
            else:
                raise RuntimeError("Perception backend exposes neither unproject_pixel nor query_3d_point.")
        if pt_3d is None:
            raise ValueError("Unprojected 3D point is unavailable (missing or invalid depth at pixel).")
        pt_vals = [float(x) for x in pt_3d]
        if len(pt_vals) < 3 or not all(math.isfinite(x) for x in pt_vals[:3]):
            raise ValueError(f"Non-finite or incomplete 3D point returned: {pt_3d!r}")
        pt_list = [round(x, 4) for x in pt_vals[:3]]
        q_entry = {
            "camera_id": cam_id,
            "u": u_raw,
            "v": v_raw,
            "point_3d": pt_list,
        }
        queried_points_buf.append(q_entry)
        if len(queried_points_buf) > 6:
            del queried_points_buf[:-6]
        live_z_min = _resolve_calibrated_z_floor(env, cfg)
        rec_out: Dict[str, Any] = {
            "status": "QUERY_OK",
            **q_entry,
            "safe_z_min": (round(float(live_z_min), 4) if live_z_min is not None else None),
            "support_floor_available": bool(live_z_min is not None),
            "consecutive_queries": consec_query_turns,
            "queried_points": list(queried_points_buf),
        }
        if consec_query_turns >= 2:
            rec_out["note"] = (
                "Multiple point queries completed; all recent queried_points are attached above. "
                "Proceed directly to execute_trajectory."
            )
        return rec_out, live_z_min
    except Exception as exc:
        return (
            {
                "status": "QUERY_ERROR",
                "camera_id": cam_id,
                "u": u_raw,
                "v": v_raw,
                "reason": str(exc),
                "consecutive_queries": consec_query_turns,
                "queried_points": list(queried_points_buf),
            },
            None,
        )


def _safe_getattr(obj: Any, attr: str, default: Any = None) -> Any:
    if obj is None:
        return default
    try:
        return getattr(obj, attr, default)
    except (AttributeError, PermissionError, RuntimeError):
        return default


def _resolve_calibrated_z_floor(env: Any, cfg: Optional["HarnessConfig"] = None) -> Optional[float]:
    """Return calibrated support-plane floor z_min, or None if unavailable (never invents a default floor)."""
    if cfg is not None and _safe_getattr(cfg, "z_table_safe", None) is not None:
        try:
            v = float(cfg.z_table_safe)
            if math.isfinite(v):
                return v
        except Exception:
            return None
    if _safe_getattr(env, "support_plane_valid", False) is not True:
        return None
    raw = _safe_getattr(env, "z_table_safe", None)
    if raw is None:
        return None
    try:
        v = float(raw)
        if not math.isfinite(v):
            return None
        wz = _safe_getattr(env, "workspace_z_min", None)
        if wz is not None:
            wzf = float(wz)
            if math.isfinite(wzf):
                v = min(v, wzf)
        return v
    except Exception:
        return None


def _get_episode_step_horizon(env: Any, cfg: Optional["HarnessConfig"] = None) -> Optional[int]:
    """Resolve official episode action-step horizon from config/adapter (None if unbounded)."""
    candidates: List[int] = []
    if cfg is not None and _safe_getattr(cfg, "max_sim_steps", None) is not None:
        try:
            h = int(cfg.max_sim_steps)
            if h > 0:
                candidates.append(h)
        except Exception:
            pass
    for obj in (env, _safe_getattr(env, "_env", None), _safe_getattr(env, "_backend", None)):
        if obj is None:
            continue
        for attr in ("horizon", "max_steps", "max_episode_steps", "step_lim"):
            val = _safe_getattr(obj, attr, None)
            if val is not None and not callable(val):
                try:
                    h = int(val)
                    if h > 0:
                        candidates.append(h)
                except Exception:
                    pass
    return min(candidates) if candidates else None


def _require_horizon_if_enforced(env: Any, cfg: Optional["HarnessConfig"] = None) -> Optional[int]:
    """Return positive finite official step horizon; raise ValueError if enforce_horizon=True and none is set."""
    horizon = _get_episode_step_horizon(env, cfg)
    if horizon is None and (cfg is None or bool(getattr(cfg, "enforce_horizon", True))):
        raise ValueError(
            "Missing positive official step horizon (set HarnessConfig.max_sim_steps or env.horizon/step_lim)."
        )
    return horizon


def _is_horizon_exhausted(env: Any, current_steps: int, cfg: Optional["HarnessConfig"] = None) -> bool:
    """Return True strictly once the official action-step horizon is reached so no post-horizon step runs."""
    if bool(_safe_getattr(env, "horizon_reached", False)):
        return True
    backend = _safe_getattr(env, "_backend", None)
    if backend is not None and bool(_safe_getattr(backend, "horizon_reached", False)):
        return True
    horizon = _require_horizon_if_enforced(env, cfg)
    if horizon is None:
        return False
    steps_now = int(current_steps)
    for obj in (env, _safe_getattr(env, "_env", None), backend):
        if obj is None:
            continue
        for attr in ("step_count", "timestep"):
            val = _safe_getattr(obj, attr, None)
            if val is not None and not callable(val):
                try:
                    steps_now = max(steps_now, int(val))
                except Exception:
                    pass
    return steps_now >= horizon
DEFAULT_TRACKING_ERR_MAX = 0.060
SHORT_STOP_THRESHOLD_M = 0.025


@dataclass
class HarnessConfig:
    """Configuration & ablation switches for run_episode() (zero sim-oracle flags)."""

    max_turns: int = DEFAULT_MAX_TURNS
    max_sim_steps: Optional[int] = None
    enforce_horizon: bool = True
    enable_preview: bool = True
    enable_watchdog: bool = True
    enable_escalation: bool = True
    enable_lookahead: bool = True
    enable_active_3d: bool = True
    enable_streaming_liftoff: bool = True
    enable_otg_servo: bool = True
    enable_midflight_hotswap: bool = True
    max_phases_per_turn: int = 16

    # Safety & watchdog thresholds (synced with env calibration when available)
    z_table_safe: Optional[float] = None
    empty_grasp_width: Optional[float] = None
    tracking_err_max: float = 0.060

    # OTG & Mid-Flight Hot-Swap SI-unit physical limits & timeouts (zero hardcoded tick counts)
    otg_dt: float = 0.05
    otg_v_max: float = 0.60
    otg_a_max: float = 4.00
    otg_j_max: float = 50.0
    otg_max_plant_lead_m: float = 0.055
    otg_phase_timeout_s: float = 4.5
    gripper_timeout_s: float = 1.50
    gripper_min_settle_s: float = 0.25
    gripper_stall_vel_mps: float = 0.020
    gripper_stall_confirm_s: float = 0.15
    gripper_open_width_m: float = 0.078
    gripper_open_tol_m: float = 0.010
    stall_confirm_s: float = 0.95
    touchdown_confirm_s: float = 0.25
    touchdown_max_rem_m: float = 0.065
    hotswap_shift_threshold_m: float = 0.025
    hotswap_check_interval_ticks: int = 8

    # Async Lookahead prefetch trigger criteria (for multi-turn horizons)
    lookahead_min_steps: int = 40
    lookahead_min_dist_m: float = 0.15
    lookahead_trigger_frac: float = 0.75
    lookahead_lift_trigger_frac: float = 0.25

    # VLM settings
    max_tokens: int = 950
    force_effort: Optional[str] = None  # optional override ("minimal", "low", "high")

    # HUD & Diagnostics
    hud_stride: int = 2
    hud_hold_key_frames: int = 10
    close_hud: bool = True
    verbose: bool = False

    enable_async_3clock: bool = False
    enable_before_after_diff: bool = False
    enable_rtc_handover: bool = False
    rtc_blend_s: float = 0.20
    enable_proprio_stream_feed: bool = False
    proprio_stream_samples: int = 7
    proprio_stream_window_s: float = 1.8
    async_medium_hz: float = 15.0
    async_sam_refresh_s: float = 0.20
    async_slow_min_horizon_s: float = 1.5
    async_commit_guard_s: float = 0.25
    async_max_episode_s: float = 240.0
    async_max_vlm_calls: int = 12
    async_enable_medium_roi: bool = False
    async_enable_cruise_prefetch: bool = True
    async_cruise_max_tokens: int = 640
    # Opt in only for open, empty, pre-grasp approaches. Keep transit and contact unchanged.
    slow_on_approach_override: bool = False


@dataclass
class TurnTelemetry:
    """Per-turn structured telemetry record with monotonic milestone timestamps (ms from ep start)."""

    turn: int
    reasoning_effort: str = "low"
    tool: str = ""
    subgoal_summary: str = ""
    num_phases_planned: int = 0

    perception_ms: float = 0.0
    preview_ms: float = 0.0
    vlm_wall_ms: float = 0.0
    vlm_client_ms: float = 0.0
    vlm_ttft_ms: float = 0.0
    ttfa_ms: Optional[float] = None
    exec_wall_ms: float = 0.0

    # Monotonic episode-relative milestone timestamps (ms)
    t_obs_ms: float = 0.0
    t_vlm_req_ms: float = 0.0
    t_first_phase_ms: float = 0.0
    t_first_cmd_ms: Optional[float] = None
    t_vlm_done_ms: float = 0.0
    t_turn_end_ms: float = 0.0

    # Streaming Liftoff & Mid-Flight Hot-Swap metrics
    streaming_liftoff_used: bool = False
    streaming_decode_hidden_ms: float = 0.0
    streaming_queue_wait_ms: float = 0.0
    stream_aborted: bool = False
    otg_servo_used: bool = False
    midflight_hotswaps: int = 0
    midflight_reaction_ms: float = 0.0

    # Next-turn Lookahead Prefetch metrics
    lookahead_triggered: bool = False
    lookahead_used: bool = False
    lookahead_cancelled: bool = False
    lookahead_motion_tail_ms: float = 0.0
    lookahead_hidden_ms: float = 0.0
    visible_pause_ms: float = 0.0
    rtc_handover_used: bool = False
    rtc_prefix_pruned: int = 0
    rtc_blend_used: bool = False
    rtc_pred_delay_ms: float = 0.0
    proprio_samples_sent: int = 0

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    receipt_status: str = ""
    completed_phases: List[str] = field(default_factory=list)
    aborted_phase: Optional[str] = None
    receipt_reason: str = ""
    sim_steps: int = 0
    belief: str = ""
    phases: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def elapsed_s(self) -> float:
        return self.total_wall_s

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Complete episode outcome, honest monotonic latency metrics, and per-turn telemetry.

    NOTE: `env_success` and `strict_finish_success` are intentionally left `None` by
    `run_episode()`. An external evaluator MUST compute them strictly AFTER the policy stops.
    """

    task_instruction: str
    agent_declared_success: bool
    finish_status: str
    finish_reason: str
    total_turns: int
    total_sim_steps: int
    total_wall_s: float  # raw unadjusted monotonic wall time
    policy_wall_s: float  # raw monotonic wall time minus synchronous HUD overhead
    hud_overhead_s: float
    sim_motion_s: float

    avg_perception_ms: float
    avg_preview_ms: float
    avg_vlm_wall_ms: float
    avg_vlm_ttft_ms: float
    avg_ttfa_ms: float
    avg_lookahead_hidden_ms: float
    avg_visible_pause_ms: float
    total_lookahead_hidden_ms: float
    total_streaming_decode_hidden_ms: float

    total_prompt_tokens: int
    total_cached_tokens: int
    prompt_cache_hit_ratio: float

    low_tier_turns: int
    high_tier_turns: int
    preview_rejections: int
    watchdog_empty_grasp_count: int
    watchdog_collision_count: int
    lookahead_triggers: int
    lookahead_hits: int
    lookahead_cancels: int

    streaming_liftoff_turns: int = 0
    stream_abort_count: int = 0
    total_midflight_hotswaps: int = 0
    minimal_tier_turns: int = 0
    perception_mode: str = "visual_rgbd"
    sim_oracle_allowed: bool = False
    env_success: Optional[bool] = None
    strict_finish_success: Optional[bool] = None
    config: Dict[str, Any] = field(default_factory=dict)
    turns: List[Dict[str, Any]] = field(default_factory=list)
    hud_info: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    async_3clock_mode: bool = False
    fast_hz_avg: float = 0.0
    medium_hz_avg: float = 0.0
    slow_calls: int = 0
    queue_revisions: int = 0
    roi_anchor_updates: int = 0
    commit_guard_activations: int = 0
    intent_overrides: int = 0
    stream_abort_ms_list: List[float] = field(default_factory=list)
    inter_turn_pause_ms_total: float = 0.0
    min_turn_speed_mps: Optional[float] = None
    vlm_http_protocol: str = ""
    three_clock_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


EpisodeTelemetry = EpisodeResult


@dataclass
class _PrefetchHandle:
    task: asyncio.Task[Any]
    dispatch_ts: float
    dispatch_hud_ov_s: float
    motion_end_ts: float
    motion_end_hud_ov_s: float
    perception_ms: float
    effort: str
    trigger_turn: int
    trigger_phase: str


@dataclass
class _HotSwapContext:
    """Tracks a visual object across a single turn so mid-flight shifts update downstream phases."""

    concept: str
    obj_id: int
    center: np.ndarray
    rim_offset_xy: np.ndarray
    grasp_point: Optional[np.ndarray] = None
    grasp_yaw: Optional[float] = None
    delta_xyz: Optional[np.ndarray] = None
    rim_delta_xy: Optional[np.ndarray] = None
    shifted: bool = False
    passed_grasp_stage: bool = False
    passed_lift_stage: bool = False
    released: bool = False
    orig_center: Optional[np.ndarray] = None
    orig_grasp_point: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.orig_center is None and self.center is not None:
            self.orig_center = np.asarray(self.center, dtype=np.float64).copy()
        if self.orig_grasp_point is None and self.orig_center is not None:
            _r0 = (
                np.asarray(self.rim_offset_xy, dtype=np.float64)[:2]
                if self.rim_offset_xy is not None
                else np.zeros(2, dtype=np.float64)
            )
            self.orig_grasp_point = np.array(
                [
                    float(self.orig_center[0] + _r0[0]),
                    float(self.orig_center[1] + _r0[1]),
                    float(self.orig_center[2]),
                ],
                dtype=np.float64,
            )


def default_select_reasoning_effort(
    turn: int,
    consecutive_failures: int,
    receipt: Dict[str, Any],
) -> str:
    """Bounded Dual-Tier routing (`low` on Turn 1-2 & nominal turns, `medium` cap on >=2 consecutive failures/escalations)."""
    if turn <= 1 and consecutive_failures < 2:
        return "low"
    if consecutive_failures >= 2:
        return "medium"
    if receipt.get("status") in {"EARLY_STOP_COLLISION", "EARLY_STOP_ALIGNMENT", "EARLY_STOP_TIMEOUT"} and turn >= 2:
        return "medium"
    return "low"


def _get_robot_tcp(obs: Any, env: Any) -> List[float]:
    """Read validated 6-DoF robot TCP proprioception; raise if absent or non-finite."""
    raw: Any = None
    if isinstance(obs, dict):
        for key in ("robot_tcp", "tcp_pose", "eef_pose"):
            if key in obs and obs[key] is not None:
                raw = obs[key]
                break
    if raw is None and hasattr(env, "get_tcp_pose"):
        raw = env.get_tcp_pose()
    if raw is None and hasattr(env, "tcp_pose"):
        raw = env.tcp_pose
    if raw is None:
        raise RuntimeError("Missing robot TCP proprioception from both observation and env.")
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 6 or not np.all(np.isfinite(arr[:6])):
        raise RuntimeError(f"Invalid or non-finite robot TCP proprioception: {raw!r}")
    return [float(x) for x in arr[:6]]


def _get_gripper_width(obs: Any, env: Any) -> float:
    """Read validated gripper aperture proprioception (meters); raise if absent or non-finite."""
    val: Optional[float] = None
    if hasattr(env, "get_gripper_width"):
        res = env.get_gripper_width()
        if res is not None:
            val = float(res)
    if val is None and isinstance(obs, dict):
        for key in ("gripper_width_m", "gripper_width"):
            if key in obs and obs[key] is not None:
                val = float(obs[key])
                break
    if val is None or not np.isfinite(val) or val < -0.01:
        raise RuntimeError(f"Missing or non-finite robot gripper width proprioception: {val!r}")
    return float(max(0.0, val))


def _get_planning_obs(env: Any, *, render_wrist: bool = True, render_depth: bool = True) -> Any:
    """Fetch RGB-D observation for planning with deterministic camera flags (independent of HUD)."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        kwargs: Dict[str, Any] = {}
        if "render_wrist" in sig.parameters:
            kwargs["render_wrist"] = render_wrist
        if "render_depth" in sig.parameters:
            kwargs["render_depth"] = render_depth
        return fn(**kwargs)
    except Exception:
        return fn()


def _get_fast_hud_obs(env: Any) -> Any:
    """Fetch RGB observation strictly for offline HUD rendering (never alters policy inputs)."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        if "render_depth" in sig.parameters:
            return fn(render_depth=False)
    except Exception:
        pass
    return fn()


def _extract_camera_views(obs: Any, annotated_imgs: Any = None) -> Tuple[Any, Any]:
    """Extract (agentview, wrist) visual frames for HUD display."""
    agent_img = None
    wrist_img = None

    if isinstance(annotated_imgs, dict):
        for k in ("third_person_rgb", "agentview_rgb", "third_person", "agentview"):
            if k in annotated_imgs and annotated_imgs[k] is not None:
                agent_img = annotated_imgs[k]
                break
        for k in ("wrist_rgb", "eye_in_hand_rgb", "wrist", "robot0_eye_in_hand"):
            if k in annotated_imgs and annotated_imgs[k] is not None:
                wrist_img = annotated_imgs[k]
                break

    if isinstance(obs, dict):
        if agent_img is None:
            for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person", "agentview"):
                if k in obs and obs[k] is not None:
                    agent_img = obs[k]
                    break
        if wrist_img is None:
            for k in ("wrist_rgb", "robot0_eye_in_hand_image", "eye_in_hand_rgb", "wrist", "robot0_eye_in_hand"):
                if k in obs and obs[k] is not None:
                    wrist_img = obs[k]
                    break

    return agent_img, wrist_img


def _render_hud_views(obs: Any, perception: Any = None, annotated_imgs: Any = None) -> Tuple[Any, Any]:
    """Return (agentview_with_som_and_sam3, wrist) for crisp live HUD rendering."""
    ag_img, wr_img = _extract_camera_views(obs, annotated_imgs)
    if (
        annotated_imgs is None
        and ag_img is not None
        and isinstance(ag_img, np.ndarray)
        and perception is not None
        and getattr(perception, "last_scene_3d", None)
    ):
        try:
            if hasattr(perception, "_render_som_and_contours"):
                ag_img = perception._render_som_and_contours(
                    ag_img,
                    perception.last_scene_3d,
                    getattr(perception, "last_masks", None) or [],
                )
            elif hasattr(perception, "_render_som_overlay"):
                ag_img = perception._render_som_overlay(ag_img, perception.last_scene_3d)
        except Exception:
            pass
    return ag_img, wr_img


def _build_raw_images_for_ablation(obs: Any) -> Dict[str, bytes]:
    """Construct clean non-SoM images exclusively from raw camera arrays in `obs`.

    Never invokes perception or falls back to SoM-annotated frames, even when wrist is omitted.
    """
    import io
    from PIL import Image

    def _encode_jpeg(img: Any, size: Tuple[int, int]) -> bytes:
        if isinstance(img, (bytes, bytearray)):
            return bytes(img)
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = (
                (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                if arr.max() <= 1.0
                else np.clip(arr, 0, 255).astype(np.uint8)
            )
        pil = Image.fromarray(arr[:, :, :3], mode="RGB")
        if pil.size != size:
            pil = pil.resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    if not isinstance(obs, dict):
        raise RuntimeError("Observation must be a dict with raw camera arrays for no-active-3D ablation.")

    out: Dict[str, bytes] = {}
    for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person"):
        if k in obs and obs[k] is not None:
            out["third_person"] = _encode_jpeg(obs[k], (640, 480))
            break
    for k in ("wrist_rgb", "robot0_eye_in_hand_image", "eye_in_hand_rgb", "wrist"):
        if k in obs and obs[k] is not None:
            out["wrist"] = _encode_jpeg(obs[k], (512, 512))
            break
    if "third_person" not in out:
        raise RuntimeError("Missing raw third-person camera image in observation for no-active-3D ablation.")
    return out


def _extract_affordance_vectors(scene_3d: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract pure-visual 3D affordance vectors (e.g. RGB-D drawer pull_axis) for HUD."""
    vecs: List[Dict[str, Any]] = []
    for obj in scene_3d:
        if not isinstance(obj, dict):
            continue
        hp = obj.get("handle_point")
        pa = obj.get("pull_axis")
        if hp is not None and pa is not None and len(hp) >= 3 and len(pa) >= 3:
            vecs.append({
                "origin_3d": [float(hp[0]), float(hp[1]), float(hp[2])],
                "dir_3d": [float(pa[0]), float(pa[1]), float(pa[2])],
                "label": f"PULL AXIS #{obj.get('id', '')}".strip(),
                "color": (34, 211, 238),
                "length_m": 0.14,
            })
    return vecs


def _run_perception(
    perception: Any,
    obs: Any,
    enable_active_3d: bool,
    task_instruction: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Any, float]:
    """Run local 3D perception & SoM rendering, or build pure raw-camera images when ablated."""
    t0 = time.perf_counter()
    if not enable_active_3d:
        # Strict ablation: do NOT run active 3D perception or SoM overlays at all.
        clean_imgs = _build_raw_images_for_ablation(obs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [], clean_imgs, elapsed_ms

    fn = perception.extract_3d_and_som
    kwargs: Dict[str, Any] = {}
    if task_instruction is not None:
        try:
            sig = inspect.signature(fn)
            if "task_instruction" in sig.parameters:
                kwargs["task_instruction"] = task_instruction
        except Exception:
            pass

    res = fn(obs, **kwargs)
    scene_3d, imgs = res[0], res[1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return list(scene_3d), imgs, elapsed_ms


def _clamp_phase_z(phase: Dict[str, Any], floor: Optional[float]) -> None:
    """Correct small floor undershoots when a calibrated floor is available; leave deeper requests to preview."""
    if floor is None or not math.isfinite(float(floor)):
        return
    fval = float(floor)
    pose = phase["tcp_pose"]
    if fval - 0.008 <= float(pose[2]) < fval:
        if isinstance(pose, tuple):
            phase["tcp_pose"] = pose = list(pose)
        pose[2] = fval


def _wrap_angle_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _call_resolve_reachable_pose(
    resolve_fn: Any,
    pose: Any,
    gripper: float,
    *,
    allow_jaw_symmetry: bool = True,
) -> Optional[List[float]]:
    """Invoke adapter resolve_reachable_pose() with explicit allow_jaw_symmetry when supported."""
    if not callable(resolve_fn) or not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) < 6:
        return None
    try:
        sig = inspect.signature(resolve_fn)
        params = sig.parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: Dict[str, Any] = {}
        if accepts_kw or "gripper" in params:
            kwargs["gripper"] = float(gripper)
        if accepts_kw or "allow_jaw_symmetry" in params:
            kwargs["allow_jaw_symmetry"] = bool(allow_jaw_symmetry)
        if "gripper" in kwargs:
            resolved = resolve_fn(pose, **kwargs)
        else:
            resolved = resolve_fn(pose, float(gripper), **kwargs)
    except TypeError:
        try:
            resolved = resolve_fn(pose, float(gripper))
        except Exception:
            return None
    except Exception:
        return None
    if resolved is not None and len(resolved) >= 6:
        r_arr = np.asarray(resolved[:6], dtype=np.float64)
        if np.all(np.isfinite(r_arr)):
            return [float(x) for x in r_arr]
    return None


def _resolve_pose_preserving_grasp_yaw(
    resolve_fn: Any,
    pose: Any,
    gripper: float,
    *,
    allow_jaw_symmetry: bool,
    holding_now: bool,
    grasp_yaw_delta: float = 0.0,
) -> Optional[List[float]]:
    """Invoke resolve_reachable_pose while preserving a persisted +/-pi grasp branch on stateless per-pose resolvers
    without double-flipping stateful latching resolvers (RoboDojo/RoboTwin)."""
    res = _call_resolve_reachable_pose(resolve_fn, pose, gripper, allow_jaw_symmetry=allow_jaw_symmetry)
    if res is None:
        return None
    if holding_now and abs(float(grasp_yaw_delta)) > 1.5 and isinstance(pose, (list, tuple, np.ndarray)) and len(pose) >= 6:
        planned_yaw = float(pose[5])
        expected_yaw = _wrap_angle_pi(planned_yaw + float(grasp_yaw_delta))
        d_shifted = abs(_wrap_angle_pi(float(res[5]) - expected_yaw))
        d_raw = abs(_wrap_angle_pi(float(res[5]) - planned_yaw))
        if d_raw + 0.35 < d_shifted:
            shifted_pose = [float(x) for x in pose[:6]]
            shifted_pose[5] = expected_yaw
            res_alt = _call_resolve_reachable_pose(resolve_fn, shifted_pose, gripper, allow_jaw_symmetry=False)
            if res_alt is not None:
                return res_alt
    return res


def _unwrap_parallel_jaw_phase_yaw(
    phase: Dict[str, Any],
    ref_tcp: Sequence[float],
    *,
    holding_now: bool,
    carry_yaw_shift_pi: float = 0.0,
) -> float:
    """Pure SO(3) top-down parallel-jaw pi-symmetry branch unwrap (for envs without resolve_reachable_pose).

    - Unloaded open transit & pre-hold grasp: selects yaw vs yaw +/- pi closest to ref_tcp[5].
    - Held carry/release: applies only the rigid carry_yaw_shift_pi chosen at grasp (never flips a held object).
    - Non-vertical poses (R[2, 2] > -0.92) and rotate phases are never modified.
    """
    pose = phase.get("tcp_pose")
    if not isinstance(pose, (list, tuple)) or len(pose) < 6 or len(ref_tcp) < 6:
        return carry_yaw_shift_pi
    pname = str(phase.get("name", "")).lower()
    if pname == "rotate":
        return carry_yaw_shift_pi
    try:
        arr = [float(x) for x in pose[:6]]
        ref_yaw = float(ref_tcp[5])
        if not (all(math.isfinite(x) for x in arr) and math.isfinite(ref_yaw)):
            return carry_yaw_shift_pi
        from streaming_otg import euler_xyz_to_mat
        r_mat = euler_xyz_to_mat(arr[3:6])
        if float(r_mat[2, 2]) > -0.92:
            return carry_yaw_shift_pi
    except Exception:
        return carry_yaw_shift_pi

    g_cmd = float(phase.get("gripper", 1.0))
    is_open = g_cmd > 0.5
    if holding_now:
        if abs(carry_yaw_shift_pi) > 1e-6:
            arr[5] = round(_wrap_angle_pi(arr[5] + carry_yaw_shift_pi), 5)
            phase["tcp_pose"] = arr
        return 0.0 if (is_open or pname == "release") else carry_yaw_shift_pi

    yaw_orig = _wrap_angle_pi(arr[5])
    yaw_alt = _wrap_angle_pi(arr[5] + math.pi)
    d_orig = abs(_wrap_angle_pi(yaw_orig - ref_yaw))
    d_alt = abs(_wrap_angle_pi(yaw_alt - ref_yaw))
    delta_pi = math.pi if (d_alt + 1e-3 < d_orig) else 0.0
    if delta_pi > 0.0:
        arr[5] = round(yaw_alt, 5)
        phase["tcp_pose"] = arr
    if not is_open:
        return delta_pi
    return 0.0


_ENV_PLAN_CAPS_CACHE: "weakref.WeakKeyDictionary[Any, Tuple[bool, bool, bool]]" = weakref.WeakKeyDictionary()


def _inspect_env_plan_caps(env: Any) -> Tuple[bool, bool, bool]:
    """Inspect (has_plan_id_kw, has_phase_id_kw, has_cancel_active_plan) once per env (#976/#977)."""
    try:
        cached = _ENV_PLAN_CAPS_CACHE.get(env)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    has_plan = False
    has_phase = False
    try:
        sig = inspect.signature(env.step_controller)
        params = sig.parameters
        has_plan = "plan_id" in params
        has_phase = "phase_id" in params
    except Exception:
        pass
    has_cancel = callable(_safe_getattr(env, "cancel_active_plan", None))
    caps = (has_plan, has_phase, has_cancel)
    try:
        _ENV_PLAN_CAPS_CACHE[env] = caps
    except TypeError:
        pass
    return caps


def _call_step_controller(
    env: Any,
    tcp: Any,
    grip: float,
    *,
    plan_id: Any = None,
    phase_id: Any = None,
    caps: Optional[Tuple[bool, bool, bool]] = None,
) -> Any:
    """Invoke env.step_controller, forwarding explicit (plan_id, phase_id) when adapter supports them (#976/#977)."""
    has_plan, has_phase, _ = caps if caps is not None else _inspect_env_plan_caps(env)
    kw: Dict[str, Any] = {}
    if has_plan and plan_id is not None:
        kw["plan_id"] = plan_id
    if has_phase and phase_id is not None:
        kw["phase_id"] = phase_id
    if kw:
        return env.step_controller(tcp, grip, **kw)
    return env.step_controller(tcp, grip)


def _cancel_env_active_plan(env: Any, *, caps: Optional[Tuple[bool, bool, bool]] = None) -> None:
    """Notify adapter to clear any queued active plan on abort/invalidation/replan (#976/#977)."""
    has_cancel = caps[2] if caps is not None else _inspect_env_plan_caps(env)[2]
    if has_cancel:
        try:
            env.cancel_active_plan()
        except Exception:
            pass


def _run_gateway_preview(
    env: Any,
    phases: List[Dict[str, Any]],
    z_min: Optional[float] = None,
    max_phases: int = 16,
) -> Tuple[Optional[str], float]:
    """Invoke env.gateway_preview, preserving adapter-stamped (_plan_id, _phase_id) (#976/#977)."""
    t0 = time.perf_counter()
    eff_z_min: Optional[float] = None
    if z_min is not None and math.isfinite(float(z_min)):
        eff_z_min = float(z_min)
    else:
        eff_z_min = _resolve_calibrated_z_floor(env, None)
    if eff_z_min is None:
        return "Support plane floor unavailable (uncalibrated_support_plane); motion rejected.", (time.perf_counter() - t0) * 1000.0
    sig = inspect.signature(env.gateway_preview)
    kwargs: Dict[str, Any] = {}
    if "z_min" in sig.parameters:
        kwargs["z_min"] = eff_z_min
    if "max_phases" in sig.parameters:
        kwargs["max_phases"] = max_phases
    res = env.gateway_preview(phases, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res is None or res is True or res == "":
        return None, elapsed_ms
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool):
        ok, msg = res
        return (None if ok else (str(msg) or "PREVIEW_REJECTED")), elapsed_ms
    if isinstance(res, dict):
        if res.get("ok", False):
            # Support both in-place adapter stamping and dict-receipt plan_id / phase_ids (#976)
            _pid_top = res.get("plan_id")
            if _pid_top is not None:
                for ph in phases:
                    if isinstance(ph, dict):
                        ph.setdefault("_plan_id", _pid_top)
            _pids = res.get("phase_ids")
            if isinstance(_pids, (list, tuple)) and len(_pids) == len(phases):
                for ph, _ph_id in zip(phases, _pids):
                    if isinstance(ph, dict) and _ph_id is not None:
                        ph.setdefault("_phase_id", _ph_id)
            return None, elapsed_ms
        return str(res.get("reason") or res.get("error") or res), elapsed_ms
    return str(res), elapsed_ms


def _filter_tools_for_config(tools: Optional[List[Dict[str, Any]]], cfg: "HarnessConfig") -> Optional[List[Dict[str, Any]]]:
    """Strip 3D depth-unprojection tools (query_3d_point) when enable_active_3d is False."""
    if tools is None or getattr(cfg, "enable_active_3d", True):
        return tools
    filtered: List[Dict[str, Any]] = []
    for t in tools:
        tname = ""
        if isinstance(t, Mapping):
            tname = str(t.get("name") or (t.get("function") or {}).get("name") or "")
        if tname == "query_3d_point":
            continue
        filtered.append(t)
    return filtered


def _filter_vlm_kwargs(fn: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return {k: v for k, v in candidate_kwargs.items() if v is not None or k in ("prev_key_image",)}
    filtered: Dict[str, Any] = {}
    for k, v in candidate_kwargs.items():
        if k in sig.parameters:
            if v is None and sig.parameters[k].default is not inspect.Parameter.empty:
                continue
            filtered[k] = v
    return filtered


async def _invoke_vlm(
    vlm_client: Any,
    *,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    belief: str,
    receipt: Dict[str, Any],
    scene_3d: List[Dict[str, Any]],
    robot_tcp: Sequence[float],
    gripper_width_m: float,
    step: int,
    task_instruction: str,
    images: Any,
    reasoning_effort: str,
    max_tokens: int,
    prev_key_image: Any = None,
    turn: int = 0,
) -> Any:
    """Call vlm_client.call_with_cache while adapting gracefully to optional keyword args."""
    candidate_kwargs: Dict[str, Any] = {
        "system_prompt": system_prompt,
        "tools": tools,
        "belief": belief,
        "receipt": receipt,
        "scene_3d": scene_3d,
        "robot_tcp": list(robot_tcp),
        "gripper_width_m": float(gripper_width_m),
        "step": int(step),
        "turn": int(turn),
        "task_instruction": task_instruction,
        "images": images,
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(max_tokens),
        "prev_key_image": prev_key_image,
    }
    fn = vlm_client.call_with_cache
    filtered = _filter_vlm_kwargs(fn, candidate_kwargs)
    res = fn(**filtered)
    if inspect.isawaitable(res):
        return await res
    return res


def _start_vlm_stream(
    vlm_client: Any,
    *,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    belief: str,
    receipt: Dict[str, Any],
    scene_3d: List[Dict[str, Any]],
    robot_tcp: Sequence[float],
    gripper_width_m: float,
    step: int,
    task_instruction: str,
    images: Any,
    reasoning_effort: str,
    max_tokens: int,
    prev_key_image: Any = None,
    turn: int = 0,
) -> Any:
    """Launch vlm_client.stream_phases(...) returning a StreamingPlanHandle."""
    candidate_kwargs: Dict[str, Any] = {
        "system_prompt": system_prompt,
        "tools": tools,
        "belief": belief,
        "receipt": receipt,
        "scene_3d": scene_3d,
        "robot_tcp": list(robot_tcp),
        "gripper_width_m": float(gripper_width_m),
        "step": int(step),
        "turn": int(turn),
        "task_instruction": task_instruction,
        "images": images,
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(max_tokens),
        "prev_key_image": prev_key_image,
    }
    fn = vlm_client.stream_phases
    filtered = _filter_vlm_kwargs(fn, candidate_kwargs)
    return fn(**filtered)


def _get_step_attr(state: Any, name: str, default: Any) -> Any:
    if isinstance(state, dict):
        return state.get(name, default)
    return getattr(state, name, default)


def _interpolate_phase(env: Any, phase: Dict[str, Any]) -> List[Any]:
    fn = env.interpolate_40hz
    sig = inspect.signature(fn)
    kwargs: Dict[str, Any] = {}
    if "speed" in sig.parameters:
        kwargs["speed"] = phase.get("speed", "normal")
    if "gripper" in sig.parameters and "gripper" in phase:
        kwargs["gripper"] = float(phase["gripper"])
    traj = fn(phase["tcp_pose"], **kwargs)
    return list(traj)


def _ctrl_snapshot(ctrl_state: Any) -> Tuple[List[float], float, float, int]:
    """Read (target_tcp, target_gripper, speed_scale, revision) coherently from SharedControlState."""
    if hasattr(ctrl_state, "snapshot"):
        snap = ctrl_state.snapshot()
        return (
            list(snap.target_tcp),
            float(snap.target_gripper),
            float(snap.speed_scale),
            int(snap.revision),
        )
    return (
        list(ctrl_state.target_tcp),
        float(ctrl_state.target_gripper),
        float(ctrl_state.speed_scale),
        int(ctrl_state.revision),
    )


def _build_safety_envelope(obs: Any, env: Any, z_min: Optional[float]) -> Any:
    """Build a calibrated SafetyEnvelope; fails closed (support_plane_valid=False) on error or invalid calibration."""
    if hasattr(env, "get_safety_envelope"):
        try:
            env_saf = env.get_safety_envelope()
            if env_saf is not None:
                return env_saf
        except Exception:
            if SafetyEnvelope is not None:
                return SafetyEnvelope(support_plane_valid=False)
            return None
    if SafetyEnvelope is None:
        return None
    obs_dict: Dict[str, Any] = dict(obs) if isinstance(obs, dict) else {}
    if "support_plane_valid" not in obs_dict and hasattr(env, "support_plane_valid"):
        obs_dict["support_plane_valid"] = bool(_safe_getattr(env, "support_plane_valid", False))
    if obs_dict.get("support_plane_valid") is not True:
        return SafetyEnvelope(support_plane_valid=False)
    wb = obs_dict.get("workspace_bounds") if isinstance(obs_dict.get("workspace_bounds"), Mapping) else {}
    raw_z = obs_dict.get("z_table_safe") if obs_dict.get("z_table_safe") is not None else wb.get("z_min")
    if raw_z is None or not math.isfinite(float(raw_z)):
        return SafetyEnvelope(support_plane_valid=False)
    _wz_env = wb.get("workspace_z_min")
    if _wz_env is None:
        _wz_env = obs_dict.get("workspace_z_min")
    if _wz_env is None:
        _wz_env = _safe_getattr(env, "workspace_z_min", None)
    if _wz_env is not None:
        try:
            _wzf_e = float(_wz_env)
            if math.isfinite(_wzf_e) and _wzf_e < float(raw_z):
                obs_dict["z_table_safe"] = _wzf_e
        except (TypeError, ValueError):
            pass
    if "shoulder_pos_frame" not in obs_dict and hasattr(env, "shoulder_pos_frame"):
        sp = _safe_getattr(env, "shoulder_pos_frame", None)
        if sp is not None:
            obs_dict["shoulder_pos_frame"] = [float(x) for x in np.asarray(sp, dtype=np.float64).reshape(-1)[:3]]
    if "frame_id" not in obs_dict and hasattr(env, "frame_id"):
        obs_dict["frame_id"] = str(_safe_getattr(env, "frame_id", "robot_base"))

    if hasattr(SafetyEnvelope, "from_observation"):
        try:
            return SafetyEnvelope.from_observation(obs_dict, env=env)
        except Exception:
            return SafetyEnvelope(support_plane_valid=False)
    return SafetyEnvelope(support_plane_valid=False)


def _sync_otg_safety_envelope(otg: Any, obs: Any, env: Any, z_min: float) -> None:
    """Sync live calibrated SafetyEnvelope (frame_id, shoulder_pos_frame, z_table_safe) onto OTG."""
    if otg is None:
        return
    saf = _build_safety_envelope(obs, env, z_min)
    if saf is None:
        return
    if hasattr(otg, "update_safety_envelope"):
        otg.update_safety_envelope(saf)
    elif hasattr(otg, "config") and hasattr(otg.config, "safety"):
        otg.config.safety = saf


def _compute_scene_deltas(
    prev_scene_3d: Sequence[Dict[str, Any]],
    cur_scene_3d: Sequence[Dict[str, Any]],
    *,
    min_move_m: float = 0.015,
    max_match_m: float = 0.45,
) -> List[Dict[str, Any]]:
    """Compute pure RGB-D 3D object displacement deltas between consecutive visual scans (0% sim oracle)."""
    if not prev_scene_3d or not cur_scene_3d:
        return []
    prev_valid = [
        (idx, o, np.asarray(o["center"], dtype=np.float64)[:3])
        for idx, o in enumerate(prev_scene_3d)
        if isinstance(o, dict) and o.get("center") is not None and len(o["center"]) >= 3
    ]
    if not prev_valid:
        return []

    used_prev: set[int] = set()
    deltas: List[Dict[str, Any]] = []
    for cur in cur_scene_3d:
        if not isinstance(cur, dict) or cur.get("center") is None or len(cur["center"]) < 3:
            continue
        cur_c = np.asarray(cur["center"], dtype=np.float64)[:3]
        cur_lbl = str(cur.get("label", "")).strip().lower()
        cur_col = str(cur.get("color", "")).strip().lower()

        best_p: Optional[Tuple[int, Dict[str, Any], np.ndarray]] = None
        best_score = float("inf")
        for p_idx, po, p_c in prev_valid:
            if p_idx in used_prev:
                continue
            d = float(np.linalg.norm(cur_c - p_c))
            if d > max_match_m:
                continue
            p_lbl = str(po.get("label", "")).strip().lower()
            p_col = str(po.get("color", "")).strip().lower()
            # Prefer exact label+color match, then label match, then fallback nearest
            penalty = 0.0
            if cur_lbl != p_lbl:
                penalty += 0.15
            elif cur_col and p_col and cur_col != p_col:
                penalty += 0.05
            sc = d + penalty
            if sc < best_score:
                best_score = sc
                best_p = (p_idx, po, p_c)

        if best_p is None:
            continue
        used_prev.add(best_p[0])
        diff = cur_c - best_p[2]
        moved = float(np.linalg.norm(diff))
        if moved >= min_move_m:
            deltas.append({
                "id": cur.get("id"),
                "label": cur.get("label", ""),
                "moved_m": round(moved, 3),
                "delta_xyz": [round(float(diff[0]), 3), round(float(diff[1]), 3), round(float(diff[2]), 3)],
            })

    deltas.sort(key=lambda x: float(x["moved_m"]), reverse=True)
    return deltas[:6]


def _ensure_candidate_crops(
    annotated_imgs: Any,
    obs: Any,
    scene_3d: Sequence[Dict[str, Any]],
    perception: Any,
) -> Any:
    """Attach zoomed candidate_crops whenever >=2 tabletop objects or generic discovery labels appear."""
    if not isinstance(annotated_imgs, dict) or annotated_imgs.get("candidate_crops") is not None:
        return annotated_imgs
    non_fixtures = [o for o in scene_3d if isinstance(o, dict) and not o.get("is_fixture", False)]
    has_generic = any(
        str(o.get("label", "")).strip().lower() in _GENERIC_DISCOVERY_LABELS for o in non_fixtures
    )
    if len(non_fixtures) < 2 and not has_generic:
        return annotated_imgs
    render_fn = getattr(perception, "_render_candidate_crops", None)
    if render_fn is None or not isinstance(obs, dict):
        return annotated_imgs
    ag_rgb = None
    for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person"):
        if k in obs and obs[k] is not None:
            ag_rgb = obs[k]
            break
    if ag_rgb is None:
        return annotated_imgs
    try:
        masks_meta = getattr(perception, "last_masks", None) or []
        crop_img = render_fn(ag_rgb, list(scene_3d), masks_meta)
        if crop_img is not None:
            out = dict(annotated_imgs)
            out["candidate_crops"] = crop_img
            return out
    except Exception:
        pass
    return annotated_imgs


def _nearest_visual_object(scene_3d: Sequence[Dict[str, Any]], target_xy: Sequence[float]) -> Optional[Dict[str, Any]]:
    """Match an approach/grasp XY pose to the nearest observed visual non-fixture object."""
    txy = np.asarray(target_xy[:2], dtype=np.float64)
    best_obj: Optional[Dict[str, Any]] = None
    best_d = 0.14  # within 14cm match gate
    for obj in scene_3d:
        if not isinstance(obj, dict) or obj.get("is_fixture", False):
            continue
        c = obj.get("center")
        gp = obj.get("grasp_point") if obj.get("grasp_point") is not None else c
        if c is None or gp is None:
            continue
        d = min(
            float(np.linalg.norm(np.asarray(c[:2], dtype=np.float64) - txy)),
            float(np.linalg.norm(np.asarray(gp[:2], dtype=np.float64) - txy)),
        )
        if d < best_d:
            best_d = d
            best_obj = obj
    return best_obj


def _can_honor_end_after_macro(is_holding: bool, completed_phases: Sequence[Any]) -> bool:
    """#756/#768 B6: Unified end_after_macro safety predicate across all loops & decode orderings."""
    if is_holding or not completed_phases:
        return False
    last = completed_phases[-1]
    last_name = str(last.get("name", "") if isinstance(last, Mapping) else last).strip().lower()
    return last_name != "release"


def _match_visual_target(
    scene_3d: Sequence[Dict[str, Any]],
    target_xy: Sequence[float],
    already_holding: bool = False,
    anchor_id: Any = None,
) -> Optional[_HotSwapContext]:
    if anchor_id is not None:
        best_obj = None
        for obj in scene_3d:
            oid = obj.get("id")
            if oid is None:
                continue
            try:
                if int(oid) == int(anchor_id):
                    best_obj = obj
                    break
            except (TypeError, ValueError):
                if str(oid) == str(anchor_id):
                    best_obj = obj
                    break
        if best_obj is None or best_obj.get("center") is None:
            return None
    else:
        best_obj = _nearest_visual_object(scene_3d, target_xy)
    if best_obj is None:
        return None
    label = str(best_obj.get("label") or "").strip()
    if not label:
        return None
    rim_off = best_obj.get("rim_offset_xy") or [0.0, 0.0]
    _ctr_m = np.asarray(best_obj["center"], dtype=np.float64)[:3]
    _rim_m = np.asarray(rim_off, dtype=np.float64)[:2]
    _raw_gp = best_obj.get("grasp_point")
    _orig_gp_m = (
        np.asarray(_raw_gp, dtype=np.float64)[:3].copy()
        if _raw_gp is not None and len(_raw_gp) >= 3
        else np.array([float(_ctr_m[0] + _rim_m[0]), float(_ctr_m[1] + _rim_m[1]), float(_ctr_m[2])], dtype=np.float64)
    )
    return _HotSwapContext(
        concept=label,
        obj_id=int(best_obj.get("id", -1)),
        center=_ctr_m,
        rim_offset_xy=_rim_m,
        grasp_point=_orig_gp_m.copy(),
        orig_grasp_point=_orig_gp_m.copy(),
        passed_grasp_stage=bool(already_holding),
        passed_lift_stage=bool(already_holding),
    )


def _check_gripper_tcp_arrived(
    otg: Any,
    target_pose: Sequence[float],
    cur_tcp: Sequence[float],
    grip_cmd: float,
    touchdown_max_rem_m: float,
    symmetric_jaw: bool,
    vertical_slack_allowed: bool = False,
) -> Tuple[bool, float, float, float]:
    """Check gripper-phase TCP arrival (#702 B3 + #768 B1).

    Closing (grasp): isotropic 15mm pos / 0.22 rad rot / 0.12 m/s vel.
    Opening (release): STRICT lateral XY <= 15mm, rot <= 0.25 rad, vel <= 0.25 m/s;
    vertical |dz| <= 15mm in free air, permitting touchdown_max_rem_m ONLY with
    positive support-contact/settle evidence (vertical_slack_allowed=True).
    Returns (arrived, rem_dist, xy_err, g_rot_tol).
    """
    is_opening = float(grip_cmd) >= 0.5
    g_rot_tol = 0.25 if is_opening else 0.22
    g_vel_tol = 0.25 if is_opening else 0.12
    dx = float(cur_tcp[0]) - float(target_pose[0])
    dy = float(cur_tcp[1]) - float(target_pose[1])
    dz = float(cur_tcp[2]) - float(target_pose[2])
    xy_err = math.hypot(dx, dy)
    rem_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if is_opening:
        z_tol = float(touchdown_max_rem_m) if vertical_slack_allowed else 0.015
        xy_z_ok = (xy_err <= 0.015) and (abs(dz) <= z_tol)
        pos_envelope = math.hypot(0.015, z_tol) + 1e-6
        arrived = bool(
            xy_z_ok
            and otg.is_at_target(
                target_pose,
                pos_tol_m=pos_envelope,
                rot_tol_rad=g_rot_tol,
                vel_tol_mps=g_vel_tol,
                measured_tcp=cur_tcp,
                symmetric_jaw=symmetric_jaw,
            )
        )
    else:
        arrived = bool(
            otg.is_at_target(
                target_pose,
                pos_tol_m=0.015,
                rot_tol_rad=g_rot_tol,
                vel_tol_mps=g_vel_tol,
                measured_tcp=cur_tcp,
                symmetric_jaw=symmetric_jaw,
            )
        )
    return arrived, rem_dist, xy_err, g_rot_tol


def _env_open_width_m(cfg: HarnessConfig, env: Any = None) -> float:
    """Return effective calibrated open-jaw width (m) without exceeding env physical max_gripper_width."""
    open_w = float(cfg.gripper_open_width_m)
    if env is not None:
        for attr in ("max_gripper_width_m", "max_gripper_width"):
            val = _safe_getattr(env, attr, None)
            if val is not None:
                try:
                    fv = float(val)
                    if math.isfinite(fv) and fv > 0.01:
                        open_w = min(open_w, fv)
                        break
                except Exception:
                    pass
    return open_w


def _env_expected_aperture_m(grip_cmd: float, cfg: HarnessConfig, env: Any = None) -> float:
    """Return calibrated unloaded gripper aperture (m) for normalized command `grip_cmd`."""
    g = float(grip_cmd)
    if env is not None:
        exp_fn = _safe_getattr(env, "_expected_unloaded_gripper_width", None)
        if callable(exp_fn):
            try:
                _tw = exp_fn(g)
                if _tw is not None and math.isfinite(float(_tw)):
                    return float(_tw)
            except TypeError:
                _arm = _safe_getattr(env, "_active_arm", None)
                if _arm is not None:
                    try:
                        _tw = exp_fn(_arm, g)
                        if _tw is not None and math.isfinite(float(_tw)):
                            return float(_tw)
                    except Exception:
                        pass
            except Exception:
                pass
    return g * _env_open_width_m(cfg, env)


def _check_jaw_settled(
    grip_cmd: float,
    cur_width: float,
    start_width: float,
    stable_s: float,
    cfg: HarnessConfig,
    *,
    prior_hold_ok: bool = False,
    env: Any = None,
) -> Tuple[bool, bool]:
    """Unified jaw-settling verification shared by streaming_v4 (OTG & non-OTG) and async_3clock (#945 B3).

    Returns (settled, reached_full_open):
    - Full close (g <= 0.15): stall-confirmed closure >= 4mm (or prior verified hold).
    - Full open  (g >= 0.85): measured width >= open_thresh.
    - Proportional intermediate (0.15 < g < 0.85): within 8mm of calibrated target aperture OR
      contact-limited stall when closing toward a narrower target aperture.
    """
    g = float(grip_cmd)
    open_thresh = max(0.010, _env_open_width_m(cfg, env) - float(cfg.gripper_open_tol_m))
    if g >= 0.85:
        opened = float(cur_width) >= open_thresh
        return opened, opened
    if g <= 0.15:
        closed_enough = ((float(start_width) - float(cur_width)) >= 0.004) or bool(prior_hold_ok)
        return (float(stable_s) >= float(cfg.gripper_stall_confirm_s)) and closed_enough, False
    # Intermediate proportional target aperture (0.15 < g < 0.85)
    target_w = _env_expected_aperture_m(g, cfg, env)
    pos_ok = abs(float(cur_width) - target_w) <= 0.008
    contact_close_ok = (
        target_w < float(start_width)
        and float(stable_s) >= float(cfg.gripper_stall_confirm_s)
        and ((float(start_width) - float(cur_width)) >= 0.004)
    )
    return bool(pos_ok or contact_close_ok), False


def _nonjaw_aperture_settled(
    grip_cmd: float,
    prev_grip_cmd: Optional[float],
    cur_width: float,
    start_width: float,
    stable_s: float,
    cfg: HarnessConfig,
    *,
    prior_hold_ok: bool = False,
    env: Any = None,
) -> bool:
    """Verify live measured encoder jaw width against grip_cmd on non-jaw motion phases (#962 B1 + #971 B1).

    Never short-circuits on `prev_grip_cmd == grip_cmd`: an interrupted prior command that left
    `prev_grip_cmd` updated while jaws are physically off-target MUST still wait for live encoder agreement.
    """
    del prev_grip_cmd  # Intentionally unused: always verify live measured encoder width (#971 B1).
    g = float(grip_cmd)
    w_cur = float(cur_width)
    if not math.isfinite(w_cur):
        return False
    open_thresh = max(0.010, _env_open_width_m(cfg, env) - float(cfg.gripper_open_tol_m))
    if g >= 0.85:
        return w_cur >= open_thresh
    if 0.15 < g < 0.85:
        settled, _ = _check_jaw_settled(
            g, w_cur, start_width, stable_s, cfg, prior_hold_ok=prior_hold_ok, env=env
        )
        return bool(settled)
    # Closed non-jaw move (g <= 0.15): require verified active hold OR measured closed floor OR stall-confirmed close.
    empty_w = (
        float(cfg.empty_grasp_width)
        if cfg.empty_grasp_width is not None
        else float(_safe_getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH) or DEFAULT_EMPTY_GRASP_WIDTH)
    )
    if bool(prior_hold_ok) and (empty_w <= w_cur < open_thresh):
        return True
    exp_closed_w = _env_expected_aperture_m(g, cfg, env)
    closed_floor = max(empty_w, exp_closed_w) + 0.004
    if w_cur <= closed_floor and (float(start_width) <= closed_floor or float(stable_s) >= float(cfg.gripper_stall_confirm_s)):
        return True
    settled, _ = _check_jaw_settled(
        g, w_cur, start_width, stable_s, cfg, prior_hold_ok=False, env=env
    )
    return bool(settled)


def _anchor_matches_hotswap(phase: Mapping[str, Any], hs_ctx: Optional[_HotSwapContext]) -> bool:
    """Return True iff phase is compatible with hs_ctx.obj_id (no explicit mismatched anchor_id)."""
    if hs_ctx is None:
        return False
    ph_aid = phase.get("anchor_id")
    if ph_aid is None or hs_ctx.obj_id is None or int(hs_ctx.obj_id) < 0:
        return True
    try:
        return int(ph_aid) == int(hs_ctx.obj_id)
    except (TypeError, ValueError):
        return str(ph_aid) == str(hs_ctx.obj_id)


def _apply_hotswap_to_downstream_phase(phase: Dict[str, Any], hs_ctx: Optional[_HotSwapContext]) -> Dict[str, Any]:
    """Propagate an active mid-flight visual target shift into downstream phases of the bound pick-place only."""
    if hs_ctx is None or not hs_ctx.shifted or hs_ctx.grasp_point is None or hs_ctx.released:
        return phase
    if not _anchor_matches_hotswap(phase, hs_ctx):
        return phase
    out = dict(phase)
    pose = [float(x) for x in out["tcp_pose"]]
    pname = str(out.get("name", "move")).lower()
    # #758 B1 + #919 B1: Shift pre-grasp phases by measured anchor displacement delta_xyz
    # (preserving planned staging heights & lateral standoffs; never overwrite post-grasp 'descend'!).
    _d_xyz = hs_ctx.delta_xyz
    if _d_xyz is None:
        _ogp = (
            hs_ctx.orig_grasp_point
            if hs_ctx.orig_grasp_point is not None
            else np.array([
                float(hs_ctx.center[0] + (hs_ctx.rim_offset_xy[0] if hs_ctx.rim_offset_xy is not None else 0.0)),
                float(hs_ctx.center[1] + (hs_ctx.rim_offset_xy[1] if hs_ctx.rim_offset_xy is not None else 0.0)),
                float(hs_ctx.center[2]),
            ], dtype=np.float64)
        )
        _d_xyz = np.asarray(hs_ctx.grasp_point, dtype=np.float64)[:3] - np.asarray(_ogp, dtype=np.float64)[:3]
    if (not hs_ctx.passed_grasp_stage) and (not hs_ctx.passed_lift_stage) and pname in ("approach", "descend", "grasp"):
        pose[0] = round(pose[0] + float(_d_xyz[0]), 4)
        pose[1] = round(pose[1] + float(_d_xyz[1]), 4)
        if pname in ("descend", "grasp"):
            pose[2] = round(pose[2] + float(_d_xyz[2]), 4)
        if hs_ctx.grasp_yaw is not None:
            pose[5] = float(hs_ctx.grasp_yaw)
        out["tcp_pose"] = pose
    elif (not hs_ctx.passed_lift_stage) and pname == "lift":
        pose[0] = round(pose[0] + float(_d_xyz[0]), 4)
        pose[1] = round(pose[1] + float(_d_xyz[1]), 4)
        if hs_ctx.grasp_yaw is not None:
            pose[5] = float(hs_ctx.grasp_yaw)
        out["tcp_pose"] = pose
        hs_ctx.passed_lift_stage = True
    elif hs_ctx.passed_grasp_stage or hs_ctx.passed_lift_stage:
        if hs_ctx.rim_delta_xy is not None and pname in ("move", "descend", "release"):
            # #886 B1: Rotate rim_delta_xy into destination orientation by (place_yaw - grasp_yaw).
            dx_r = float(hs_ctx.rim_delta_xy[0])
            dy_r = float(hs_ctx.rim_delta_xy[1])
            if hs_ctx.grasp_yaw is not None and len(pose) >= 6:
                dyaw = float(pose[5]) - float(hs_ctx.grasp_yaw)
                c_y, s_y = math.cos(dyaw), math.sin(dyaw)
                dx_r, dy_r = (c_y * dx_r - s_y * dy_r), (s_y * dx_r + c_y * dy_r)
            pose[0] = round(pose[0] + dx_r, 4)
            pose[1] = round(pose[1] + dy_r, 4)
            out["tcp_pose"] = pose
        if pname == "release":
            # End payload hot-swap binding once released so subsequent objects/placements are untouched
            hs_ctx.released = True
    return out


async def _execute_single_phase(
    *,
    env: Any,
    phase: Dict[str, Any],
    phase_idx: int,
    total_phases_hint: int,
    completed: List[str],
    next_phase_name_hint: Optional[str],
    is_final_phase_fn: Callable[[], bool],
    can_prefetch_fn: Callable[[], bool],
    perception: Any,
    vlm_client: Any,
    belief: str,
    task_instruction: str,
    turn: int,
    step_counter: List[int],
    config: HarnessConfig,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    select_effort_fn: Optional[Callable[[int, int, Dict[str, Any]], str]],
    hud: Optional[HUDRecorder],
    hud_state: HUDState,
    ep_start_ts: float,
    z_min: Optional[float],
    empty_grasp_w: float,
    otg: Any = None,
    ctrl_state: Any = None,
    hs_ctx: Optional[_HotSwapContext] = None,
    step_hook: Optional[Callable[..., Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    hud_overhead_ref: Optional[List[float]] = None,
    first_cmd_ts_ref: Optional[List[Optional[float]]] = None,
    hotswap_stats_ref: Optional[Dict[str, float]] = None,
    holding_state: Optional[Dict[str, Any]] = None,
    on_tick_yield: Optional[Callable[[], None]] = None,
    prev_scene_3d: Optional[List[Dict[str, Any]]] = None,
    stream_invalid_fn: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[_PrefetchHandle], int]:
    """Execute one validated phase with either persistent SmoothHotSwapOTG or interpolate_40hz.

    Returns (abort_receipt_or_none, prefetch_handle_or_none, sim_steps_executed).
    """
    pname = str(phase.get("name", "move"))
    pname_l = pname.lower()
    target_pose = [float(x) for x in phase["tcp_pose"]]
    _raw_planned_yaw_sp = float(target_pose[5]) if len(target_pose) >= 6 else 0.0
    grip_cmd = float(phase.get("gripper", 1.0))
    speed_lbl = str(phase.get("speed", "normal"))
    resolve_pose_fn = _safe_getattr(env, "resolve_reachable_pose", None)
    if callable(resolve_pose_fn):
        _holding_entry_sp = bool(
            holding_state is not None and (holding_state.get("holding") or holding_state.get("verified"))
        )
        _grasp_y_delta_sp = float(holding_state.get("grasp_yaw_delta", 0.0) or 0.0) if holding_state is not None else 0.0
        # #890/#892 + #919 B2: Pre-hold grasp allows symmetry; held phases forbid symmetry and preserve +/-pi branch on stateless resolvers!
        _allow_sym_sp = bool((not _holding_entry_sp) and (pname_l != "rotate"))
        _resolved_sp = _resolve_pose_preserving_grasp_yaw(
            resolve_pose_fn,
            target_pose,
            grip_cmd,
            allow_jaw_symmetry=_allow_sym_sp,
            holding_now=_holding_entry_sp,
            grasp_yaw_delta=_grasp_y_delta_sp,
        )
        if _resolved_sp is not None:
            target_pose = _resolved_sp

    start_tcp = _get_robot_tcp(None, env)
    move_dist_m = float(np.linalg.norm(np.asarray(target_pose[:3]) - np.asarray(start_tcp[:3])))
    project_fn = _safe_getattr(env, "project_3d_to_agentview", None)

    use_otg = bool(config.enable_otg_servo and otg is not None and ctrl_state is not None)

    def _is_cal_valid_now() -> bool:
        if _safe_getattr(env, "support_plane_valid", False) is not True:
            return False
        raw_zs = _safe_getattr(env, "z_table_safe", None)
        if raw_zs is None:
            return False
        try:
            if not math.isfinite(float(raw_zs)):
                return False
        except Exception:
            return False
        if otg is not None and getattr(getattr(otg, "cfg", None), "safety", None) is not None:
            _s = otg.cfg.safety
            if getattr(_s, "support_plane_valid", False) is not True:
                return False
            try:
                if not math.isfinite(float(_s.z_min)):
                    return False
            except Exception:
                return False
        return True

    if not _is_cal_valid_now():
        return (
            {
                "status": "EARLY_STOP_UNCALIBRATED",
                "aborted_phase": pname,
                "reason": "Support plane calibration is invalid; actuator motion inhibited.",
                "completed_phases": list(completed),
            },
            None,
            0,
        )
    _step_caps = _inspect_env_plan_caps(env)
    ph_plan_id = phase.get("_plan_id")
    ph_phase_id = phase.get("_phase_id")
    nonjaw_hold_s = 0.0
    dt_s = max(float(config.otg_dt), 1e-3)
    traj: List[Any] = []
    if holding_state is not None and "last_grip_cmd" in holding_state:
        _prev_g_cmd = float(holding_state["last_grip_cmd"])
    elif ctrl_state is not None and str(getattr(ctrl_state, "phase_name", "") or "") not in ("", "init"):
        _prev_g_cmd = float(getattr(ctrl_state, "target_gripper", 1.0))
    else:
        # #754B: Initialize turn-start prev_g_cmd from live encoder open threshold (never hardcoded 1.0 on shut jaws!)
        _open_thr_prev = config.gripper_open_width_m - config.gripper_open_tol_m
        _prev_g_cmd = (
            0.0
            if (holding_state is not None and (holding_state.get("verified") or holding_state.get("holding")))
            else (1.0 if _get_gripper_width(None, env) >= (_open_thr_prev if _open_thr_prev > 0.0 else 0.04) else 0.0)
        )
    _grip_crosses_half = (grip_cmd < 0.5) != (_prev_g_cmd < 0.5)
    _hold_grip_init = _prev_g_cmd
    if use_otg:
        # #758 B4 / #755: Classify gripper phases strictly by explicit gripper phase name or command crossing 0.5!
        is_gripper_phase = pname_l in ("grasp", "release", "open", "close") or _grip_crosses_half
        speed_scale_est = 1.0 if speed_lbl == "fast" else (0.35 if speed_lbl == "precise" else 0.65)
        transit_est_s = move_dist_m / max(config.otg_v_max * speed_scale_est, 0.05) + 0.35
        phase_est_s = (transit_est_s + config.gripper_timeout_s) if is_gripper_phase else transit_est_s
        phase_timeout_s = max(
            config.otg_phase_timeout_s,
            (transit_est_s + config.gripper_timeout_s + 0.5) if is_gripper_phase else (transit_est_s + 1.0),
        )
        est_steps = max(1, int(math.ceil(min(phase_est_s, phase_timeout_s) / dt_s)))
        max_ticks = max(1, int(math.ceil(phase_timeout_s / dt_s)))
        ctrl_state.hot_swap(
            target_pose,
            target_gripper=(_hold_grip_init if is_gripper_phase else grip_cmd),
            speed_label=speed_lbl,
            phase_name=pname,
        )
    else:
        # #768 B7: Interpolate toward the exact IK-resolved target_pose used by arrival checks!
        _phase_resolved = dict(phase, tcp_pose=list(target_pose))
        traj = _interpolate_phase(env, _phase_resolved)
        est_steps = max(len(traj), 1)
        max_ticks = len(traj)
        is_gripper_phase = pname_l in ("grasp", "release", "open", "close") or _grip_crosses_half

    # Determine Lookahead Prefetch eligibility (#743 B4 + #768 B4: require measured hold / observed prior release!)
    _holding_measured_pf = bool(
        holding_state is not None
        and (holding_state.get("verified") or holding_state.get("holding"))
        and _get_gripper_width(None, env) >= empty_grasp_w
    )
    _has_prior_release_pf = any(str(c).lower() == "release" for c in completed)
    is_post_grasp_lift = pname_l == "lift" and grip_cmd < 0.5 and _holding_measured_pf
    is_post_release_lift = pname_l in ("lift", "retract") and grip_cmd > 0.5 and (not _holding_measured_pf) and _has_prior_release_pf

    def _should_trigger_prefetch(step_i: int, n_est: int) -> bool:
        if not config.enable_lookahead or not is_final_phase_fn() or not can_prefetch_fn():
            return False
        # #850 B1: Never prefetch before jaw actuation completes on any gripper phase!
        if is_gripper_phase or pname_l == "release" or n_est < 5:
            return False
        qualifies = (
            is_post_grasp_lift
            or is_post_release_lift
            or n_est >= config.lookahead_min_steps
            or move_dist_m >= config.lookahead_min_dist_m
        )
        if not qualifies:
            return False
        if is_post_release_lift:
            # Overlap post-action RGB-D capture + perception during final non-contact retract settling
            trig = max(2, min(n_est - 2, int(n_est * max(0.35, config.lookahead_lift_trigger_frac))))
        elif is_post_grasp_lift:
            trig = max(1, min(n_est - 2, int(n_est * config.lookahead_lift_trigger_frac)))
        else:
            trig = max(1, min(n_est - 2, int(n_est * config.lookahead_trigger_frac)))
        return step_i >= trig

    hud_state.active_phase_idx = phase_idx
    hud_state.active_phase_progress = 0.0
    hud_state.aborted_phase = None
    if not hud_state.lookahead_active:
        hud_state.gateway_status = f"EXECUTING · PHASE {phase_idx + 1}/{max(total_phases_hint, phase_idx + 1)} ({pname})"
        hud_state.gateway_detail = (
            f"dist={move_dist_m*100:.1f}cm, servo={'C2-OTG' if use_otg else '40Hz'}, speed={speed_lbl}"
        )
        hud_state.gateway_level = "info"

    fast_ctrl = _safe_getattr(env, "fast_ctrl", None)
    conv_tracker = (
        fast_ctrl.create_convergence_tracker(phase)
        if (fast_ctrl is not None and hasattr(fast_ctrl, "create_convergence_tracker"))
        else None
    )

    prefetch_handle: Optional[_PrefetchHandle] = None
    track_task: Optional[asyncio.Task[Any]] = None
    track_dispatch_ts = 0.0
    turn_sim_steps = 0
    stall_s = 0.0
    touchdown_s = 0.0
    unloaded_touch_s = 0.0
    mech_stop_s = 0.0
    pos_settle_s = 0.0
    grip_stable_s = 0.0
    grip_actuate_s = 0.0
    _init_gw_phase = _get_gripper_width(None, env)
    jaw_start_width: Optional[float] = None
    jaw_vertical_slack_allowed: bool = False
    tcp_arrived = False
    phase_converged = False
    drop_s = 0.0
    prev_tcp_pos: Optional[np.ndarray] = None
    prev_tcp_rpy: Optional[List[float]] = None
    prev_gw: Optional[float] = None
    last_force = 0.0
    _actual_last_grip_sent: Optional[float] = None

    # #721 B2: Preserve prior measured holding state during release transit so release arrival
    # NEVER enables empty-jaw 180-deg symmetry while still holding; clear ONLY after physical opening!
    _was_holding_at_start = bool(
        holding_state is not None
        and (holding_state.get("verified") or holding_state.get("holding"))
    )
    explicit_expect_hold = phase.get("expect_holding")
    gw_at_grasp = float(holding_state.get("gw_at_grasp", 0.0)) if holding_state is not None else 0.0
    # #780 B1: Monitor closed-jaw transport drops whenever verified holding OR expect_holding (independent of omitted 'h'!)
    monitor_midtransit_drop = (
        config.enable_watchdog
        and grip_cmd <= 0.15
        and (not is_gripper_phase)
        and pname_l not in ("grasp", "pull", "push", "rotate")
        and (
            (_was_holding_at_start and (gw_at_grasp == 0.0 or gw_at_grasp >= empty_grasp_w))
            or (bool(explicit_expect_hold) and (gw_at_grasp == 0.0 or gw_at_grasp >= empty_grasp_w))
        )
    )

    try:
        for step_i in range(max_ticks):
            if on_tick_yield is not None:
                on_tick_yield()
            if stream_invalid_fn is not None:
                _sinv = stream_invalid_fn()
                if _sinv is not None:
                    return _sinv, prefetch_handle, turn_sim_steps

            # Optional external demo/test hook (e.g. external disturbance injection)
            if step_hook is not None:
                hook_res = step_hook(
                    turn=turn,
                    phase_idx=phase_idx,
                    phase=phase,
                    step_i=step_i,
                    n_steps=est_steps,
                    env=env,
                    hud=hud,
                    hud_state=hud_state,
                )
                if inspect.isawaitable(hook_res):
                    await hook_res

            # Check asynchronous mid-flight visual tracker completion (ZERO blocking pause!)
            if track_task is not None and track_task.done():
                try:
                    track_res = track_task.result()
                except Exception:
                    track_res = None
                track_task = None
                if (
                    isinstance(track_res, dict)
                    and track_res.get("found")
                    and track_res.get("grasp_point") is not None
                    and track_res.get("center") is not None
                    and hs_ctx is not None
                    and _anchor_matches_hotswap(phase, hs_ctx)
                    and float(track_res.get("shift_m", 0.0)) >= config.hotswap_shift_threshold_m
                ):
                    t_sw0 = time.perf_counter()
                    new_gp = np.asarray(track_res["grasp_point"], dtype=np.float64)[:3]
                    new_yaw = float(track_res.get("grasp_yaw", target_pose[5]))
                    new_ctr = np.asarray(track_res["center"], dtype=np.float64)[:3]
                    new_rim = np.asarray(track_res.get("rim_offset_xy") or [0.0, 0.0], dtype=np.float64)[:2]
                    z_top = float(track_res.get("z_top", new_gp[2]))
                    app_clr = float(
                        track_res["approach_clearance_m"]
                        if track_res.get("approach_clearance_m") is not None
                        else 0.10
                    )
                    app_z_lim = z_top + app_clr
                    if use_otg and otg is not None:
                        app_z_lim = min(app_z_lim, float(otg.config.safety.z_max))
                    if pname_l == "approach":
                        _hs_z = min(
                            max(float(target_pose[2]), app_z_lim),
                            float(otg.config.safety.z_max) if (use_otg and otg is not None) else app_z_lim,
                        )
                    elif pname_l == "move":
                        # #689 B1: Preserve planned transit altitude on 'move' (never drop to contact grasp_z!)
                        _hs_z = float(target_pose[2])
                    else:
                        _hs_z = float(new_gp[2])
                    # #909 B1 + #945 B1: Shift planned target_pose[:2] by exact grasp-point displacement
                    # (includes both center motion and any rim-side switch, consistent with post-grasp placement!)
                    _prev_gp_hs = (
                        hs_ctx.grasp_point[:2]
                        if hs_ctx.grasp_point is not None
                        else (hs_ctx.center[:2] + hs_ctx.rim_offset_xy[:2])
                    )
                    _delta_xy_hs = new_gp[:2] - _prev_gp_hs
                    new_target = [
                        float(target_pose[0] + _delta_xy_hs[0]),
                        float(target_pose[1] + _delta_xy_hs[1]),
                        _hs_z,
                        float(target_pose[3]),
                        float(target_pose[4]),
                        float(target_pose[5]) if pname_l == "move" else new_yaw,
                    ]
                    preview_ok = True
                    _hs_preview_ph = {"name": pname, "tcp_pose": new_target, "gripper": grip_cmd, "speed": speed_lbl}
                    if ph_plan_id is not None:
                        _hs_preview_ph["_plan_id"] = ph_plan_id
                    if ph_phase_id is not None:
                        _hs_preview_ph["_phase_id"] = ph_phase_id
                    if config.enable_preview and hasattr(env, "gateway_preview"):
                        p_err, _ = _run_gateway_preview(
                            env,
                            [_hs_preview_ph],
                            z_min=config.z_table_safe,
                            max_phases=1,
                        )
                        preview_ok = p_err is None
                        if preview_ok:
                            if _hs_preview_ph.get("_plan_id") is not None:
                                ph_plan_id = _hs_preview_ph["_plan_id"]
                                phase["_plan_id"] = ph_plan_id
                            if _hs_preview_ph.get("_phase_id") is not None:
                                ph_phase_id = _hs_preview_ph["_phase_id"]
                                phase["_phase_id"] = ph_phase_id
                    if preview_ok and use_otg and ctrl_state is not None:
                        old_ctr = hs_ctx.center.copy()
                        ctrl_state.hot_swap(
                            new_target,
                            target_gripper=(_hold_grip_init if (is_gripper_phase and not tcp_arrived) else grip_cmd),
                            speed_label=speed_lbl,
                            phase_name=f"{pname}_chase",
                        )
                        target_pose = list(new_target)
                        phase["tcp_pose"] = list(new_target)
                        hs_ctx.rim_delta_xy = new_rim - hs_ctx.rim_offset_xy
                        # #933 B2 + #945 B1: Cumulative grasp-point displacement from immutable orig_grasp_point!
                        _orig_gp_ref = (
                            hs_ctx.orig_grasp_point
                            if hs_ctx.orig_grasp_point is not None
                            else np.array([
                                float(old_ctr[0] + hs_ctx.rim_offset_xy[0]),
                                float(old_ctr[1] + hs_ctx.rim_offset_xy[1]),
                                float(old_ctr[2]),
                            ], dtype=np.float64)
                        )
                        hs_ctx.delta_xyz = new_gp - _orig_gp_ref
                        hs_ctx.center = new_ctr
                        hs_ctx.grasp_point = new_gp
                        hs_ctx.grasp_yaw = new_yaw
                        hs_ctx.shifted = True

                        react_ms = (time.perf_counter() - track_dispatch_ts) * 1000.0
                        sw_ms = (time.perf_counter() - t_sw0) * 1000.0
                        if hotswap_stats_ref is not None:
                            hotswap_stats_ref["count"] = hotswap_stats_ref.get("count", 0.0) + 1.0
                            hotswap_stats_ref["reaction_ms"] = react_ms
                        _, _, sp_sc, rev = _ctrl_snapshot(ctrl_state)
                        shift_cm = float(track_res["shift_m"]) * 100.0
                        hud_state.hotswap_count += 1
                        hud_state.hotswap_old_pt_3d = old_ctr.tolist()
                        hud_state.hotswap_new_pt_3d = new_ctr.tolist()
                        hud_state.hotswap_label = f"HOT-SWAP +{shift_cm:.1f}cm ({react_ms:.0f}ms)"
                        hud_state.gateway_status = f"C2 OTG MID-FLIGHT HOT-SWAP (+{shift_cm:.1f}cm)"
                        hud_state.gateway_detail = f"rev={rev} | track+admit={react_ms:.0f}ms (swap={sw_ms:.2f}ms)"
                        hud_state.gateway_level = "prefetch"
                        if hasattr(otg, "preview_arc"):
                            hud_state.otg_arc_3d = [
                                [float(x) for x in p[:3]]
                                for p in otg.preview_arc(target_pose, n_points=12, dt=config.otg_dt, speed_scale=sp_sc)
                            ]
                        if events is not None:
                            events.append({
                                "event": "MIDFLIGHT_HOTSWAP",
                                "turn": turn,
                                "phase": pname,
                                "step": step_counter[0],
                                "target_revision": rev,
                                "shift_m": round(float(track_res["shift_m"]), 4),
                                "reaction_ms": round(react_ms, 2),
                                "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                            })

            # Launch asynchronous mid-flight visual target tracker during approach/move flights
            if (
                use_otg
                and config.enable_midflight_hotswap
                and hs_ctx is not None
                and _anchor_matches_hotswap(phase, hs_ctx)
                and not hs_ctx.passed_grasp_stage
                and pname_l in ("approach", "move")
                and hasattr(perception, "track_target_midflight")
                and track_task is None
                and step_i > 0
                and (step_i % max(1, config.hotswap_check_interval_ticks) == 0)
            ):
                cur_now = _get_robot_tcp(None, env)
                rem_d = float(np.linalg.norm(np.asarray(cur_now[:3]) - np.asarray(target_pose[:3])))
                if rem_d > 0.055:
                    obs_tr = _get_planning_obs(env, render_wrist=False, render_depth=True)
                    track_dispatch_ts = time.perf_counter()
                    track_task = asyncio.create_task(
                        asyncio.to_thread(
                            perception.track_target_midflight,
                            obs_tr,
                            hs_ctx.concept,
                            hs_ctx.center.tolist(),
                        )
                    )

            # Compute next actuator command (C2 OTG persistent servo or pre-interpolated 40Hz)
            if first_cmd_ts_ref is not None and first_cmd_ts_ref[0] is None:
                first_cmd_ts_ref[0] = time.perf_counter()

            if not _is_cal_valid_now():
                return (
                    {
                        "status": "EARLY_STOP_UNCALIBRATED",
                        "aborted_phase": pname,
                        "reason": "Support plane calibration invalidated mid-phase; actuator motion inhibited.",
                        "completed_phases": list(completed),
                    },
                    None,
                    turn_sim_steps,
                )
            if _is_horizon_exhausted(env, step_counter[0], config):
                return (
                    {
                        "status": "EARLY_STOP_HORIZON",
                        "aborted_phase": pname,
                        "reason": "Episode action-step horizon reached; motion frozen.",
                        "completed_phases": list(completed),
                    },
                    None,
                    turn_sim_steps,
                )
            if use_otg:
                cur_tcp_before = _get_robot_tcp(None, env)
                nxt_tcp, nxt_grip = otg.step_shared_state(
                    ctrl_state,
                    current_tcp=cur_tcp_before,
                    cur_force_n=last_force,
                    z_min=z_min,
                    dt=config.otg_dt,
                )
                _actual_last_grip_sent = float(nxt_grip)
                state = _call_step_controller(
                    env, nxt_tcp, float(nxt_grip),
                    plan_id=ph_plan_id, phase_id=ph_phase_id, caps=_step_caps,
                )
            else:
                if is_gripper_phase:
                    _cur_nonotg = _get_robot_tcp(None, env)
                    _dx_no = float(_cur_nonotg[0]) - float(target_pose[0])
                    _dy_no = float(_cur_nonotg[1]) - float(target_pose[1])
                    _dz_no = float(_cur_nonotg[2]) - float(target_pose[2])
                    _xy_no = math.hypot(_dx_no, _dy_no)
                    _d_nonotg = math.sqrt(_dx_no * _dx_no + _dy_no * _dy_no + _dz_no * _dz_no)
                    _rot_no = 0.0
                    try:
                        from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                        _rot_no = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(_cur_nonotg[3:6]).T @ euler_xyz_to_mat(target_pose[3:6]))))
                    except Exception:
                        pass
                    # #768 B1: No last-4-ticks bypass; require measured arrival (vertical slack only on contact settle)!
                    _nonotg_contact = bool(pos_settle_s >= 0.25 or last_force >= 8.0)
                    if grip_cmd > 0.5:
                        _z_tol_no = float(config.touchdown_max_rem_m) if _nonotg_contact else 0.015
                        _nonotg_arr = (_xy_no <= 0.015) and (abs(_dz_no) <= _z_tol_no) and (_rot_no <= 0.25)
                    else:
                        _nonotg_arr = (_d_nonotg <= 0.015) and (_rot_no <= 0.22)
                    if _nonotg_arr and jaw_start_width is None:
                        jaw_start_width = _get_gripper_width(None, env)
                    _g_nonotg = grip_cmd if _nonotg_arr else _hold_grip_init
                else:
                    _g_nonotg = grip_cmd
                _actual_last_grip_sent = float(_g_nonotg)
                state = _call_step_controller(
                    env, traj[step_i], _g_nonotg,
                    plan_id=ph_plan_id, phase_id=ph_phase_id, caps=_step_caps,
                )

            step_counter[0] += 1
            turn_sim_steps += 1

            pos_error = float(_get_step_attr(state, "pos_error", 0.0))
            force_exceeded = bool(_get_step_attr(state, "force_exceeded", False))
            last_force = float(_get_step_attr(state, "max_contact_force_n", 0.0))
            otg_overloaded = bool(
                use_otg and (getattr(otg, "safety_latched", False) or getattr(otg, "overload_latched", False))
            )

            cur_tcp_raw = _get_step_attr(state, "tcp_pose", None)
            cur_tcp = (
                [float(x) for x in np.asarray(cur_tcp_raw, dtype=np.float64).reshape(-1)[:6]]
                if cur_tcp_raw is not None
                else _get_robot_tcp(None, env)
            )
            cur_gw_raw = _get_step_attr(state, "gripper_width_m", None)
            cur_gw = float(cur_gw_raw) if cur_gw_raw is not None else _get_gripper_width(None, env)

            # Physical progress-stall & compliant loaded-descend touch-down detection (0% sim oracle!)
            cur_tcp_xyz = np.asarray(cur_tcp[:3], dtype=np.float64)
            tgt_xyz = np.asarray(target_pose[:3], dtype=np.float64)
            rem_dist_now = float(np.linalg.norm(cur_tcp_xyz - tgt_xyz))
            xy_err_now = float(np.linalg.norm(cur_tcp_xyz[:2] - tgt_xyz[:2]))
            step_disp = float(np.linalg.norm(cur_tcp_xyz - prev_tcp_pos)) if prev_tcp_pos is not None else 1.0
            prev_tcp_pos = cur_tcp_xyz
            rot_err_now = 0.0
            rot_disp = 0.0
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _r_c = euler_xyz_to_mat(cur_tcp[3:6])
                _r_t = euler_xyz_to_mat(target_pose[3:6])
                rot_err_now = float(np.linalg.norm(rotmat_to_rotvec(_r_c.T @ _r_t)))
                if prev_tcp_rpy is not None:
                    _r_p = euler_xyz_to_mat(prev_tcp_rpy)
                    rot_disp = float(np.linalg.norm(rotmat_to_rotvec(_r_p.T @ _r_c)))
            except Exception:
                pass
            prev_tcp_rpy = list(cur_tcp[3:6])

            is_loaded_descend = (pname_l == "descend") and (grip_cmd <= 0.5)
            # #825 B1: Require positive measured contact force (>=5.0N) for early touchdown beyond pos_tol.
            is_vertical_touchdown = (
                is_loaded_descend
                and (not force_exceeded)
                and (not otg_overloaded)
                and last_force >= 5.0
                and rem_dist_now <= config.touchdown_max_rem_m
                and xy_err_now <= 0.030
            )
            if is_vertical_touchdown and step_disp < 0.0020 and rot_disp < 0.020:
                touchdown_s += dt_s
            else:
                touchdown_s = 0.0

            # #886 B3: Reserve MECHANICAL_STOP strictly for explicit contact actuation primitives (never free-space 'move').
            is_mech_actuate = pname_l in ("push", "slide", "close", "pull", "actuate")
            is_mech_stop_candidate = (
                is_mech_actuate
                and (not force_exceeded)
                and (not otg_overloaded)
                and last_force >= 12.0
                and rem_dist_now <= 0.080
            )
            if is_mech_stop_candidate and step_disp < 0.0020 and rot_disp < 0.020:
                mech_stop_s += dt_s
            else:
                mech_stop_s = 0.0
            _f_lim_loop = (
                float(getattr(getattr(getattr(otg, "config", None), "safety", None), "force_limit_n", 40.0))
                if otg is not None
                else 40.0
            )
            _stall_contact_thresh = min(38.0, max(15.0, 0.45 * _f_lim_loop))
            # #825 B1: Require positive measured contact force ([5.0N, _stall_contact_thresh)) for unloaded descend settle beyond pos_tol.
            is_unloaded_descend = (
                (pname_l == "descend")
                and (grip_cmd > 0.5)
                and (not force_exceeded)
                and (not otg_overloaded)
                and (5.0 <= last_force < _stall_contact_thresh)
                and rem_dist_now <= config.touchdown_max_rem_m
                and xy_err_now <= 0.030
            )
            if is_unloaded_descend and step_disp < 0.0020 and rot_disp < 0.020:
                unloaded_touch_s += dt_s
            else:
                unloaded_touch_s = 0.0

            is_pos_settle_cand = (
                ((not is_gripper_phase) or (not tcp_arrived))
                and pname_l not in ("align", "rotate")
                and (not force_exceeded)
                and (not otg_overloaded)
                and rem_dist_now <= 0.025
                and step_disp < 0.0020
                and rot_disp < 0.020
            )
            if is_pos_settle_cand:
                pos_settle_s += dt_s
            else:
                pos_settle_s = 0.0

            pos_tol_loop = 0.015 if speed_lbl == "fast" else (0.008 if speed_lbl == "precise" else 0.012)
            _settle_pos_tol_loop = max(
                pos_tol_loop, 0.018 if pname_l in ("approach", "move", "lift", "retract") else 0.015
            )
            rot_tol_loop = 0.14 if speed_lbl == "fast" else 0.09
            _pre_jaw_stuck = (
                is_gripper_phase
                and (not tcp_arrived)
                and rem_dist_now > 0.025
                and step_disp < 0.0018
            )
            _motion_stuck = (
                (not is_gripper_phase)
                and (not is_vertical_touchdown)
                and (not is_unloaded_descend)
                and (not is_mech_stop_candidate)
                and (nonjaw_hold_s <= 0.0)
                and step_disp < 0.0018
                and rot_disp < 0.020
                and (
                    rem_dist_now > _settle_pos_tol_loop
                    or rot_err_now > rot_tol_loop
                    or pos_error > config.tracking_err_max
                    or rem_dist_now > config.tracking_err_max
                )
            )
            if _pre_jaw_stuck or _motion_stuck:
                stall_s += dt_s
            else:
                stall_s = 0.0

            if prev_gw is not None and (abs(cur_gw - prev_gw) / dt_s) < config.gripper_stall_vel_mps:
                grip_stable_s += dt_s
            else:
                grip_stable_s = 0.0
            prev_gw = cur_gw

            # #790 B4: Physically empty jaws (< empty_grasp_w) during closed carry always count toward drop.
            if monitor_midtransit_drop and cur_gw < empty_grasp_w:
                drop_s += dt_s
            else:
                drop_s = 0.0

            # Periodic HUD recording (strictly tracked in hud_overhead_ref; never alters policy inputs)
            if hud is not None and (
                step_i == 0 or step_i == max_ticks - 1 or (step_i % max(1, config.hud_stride) == 0)
            ):
                _h0 = time.perf_counter()
                obs_hud = _get_fast_hud_obs(env)
                ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                hud_state.sim_step = step_counter[0]
                _ov = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0
                hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - _ov)
                hud_state.active_phase_progress = min(0.99, (step_i + 1) / max(est_steps, 1))
                hud_state.robot_tcp = list(cur_tcp)
                hud_state.gripper_width_m = cur_gw
                hud_state.pos_error_m = pos_error
                if use_otg and hud_state.hotswap_count > 0 and hasattr(otg, "preview_arc"):
                    _, _, sp_sc, _ = _ctrl_snapshot(ctrl_state)
                    hud_state.otg_arc_3d = [
                        [float(x) for x in p[:3]]
                        for p in otg.preview_arc(target_pose, n_points=10, dt=config.otg_dt, speed_scale=sp_sc)
                    ]
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn)
                if hud_overhead_ref is not None:
                    hud_overhead_ref[0] += time.perf_counter() - _h0

            # 1) Hardware-level Watchdog Early-Stop (force spike, OTG overload latch, or sustained contact stall)
            tracking_abort = stall_s >= config.stall_confirm_s
            if config.enable_watchdog and tracking_abort and (not force_exceeded) and (not otg_overloaded) and last_force < _stall_contact_thresh:
                # #790 B3 + #875(b): Sub-threshold kinematic stall beyond pos_tol/rot_tol NEVER silently completes as OK!
                reason = (
                    f"Zero-contact kinematic limit: pos_err={pos_error:.3f}m, rem_dist={rem_dist_now:.3f}m, "
                    f"rot_err={rot_err_now:.3f}rad, stall_s={stall_s:.2f}s, "
                    f"force={last_force:.1f}N (<{_stall_contact_thresh:.1f}N)"
                )
                hud_state.aborted_phase = pname
                hud_state.gateway_status = "WATCHDOG: EARLY_STOP_KINEMATIC_LIMIT"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.episode_status = "RECOVERY"
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_KINEMATIC_LIMIT",
                        "turn": turn,
                        "phase": pname,
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                        "reason": reason,
                    })
                return (
                    {
                        "status": "EARLY_STOP_KINEMATIC_LIMIT",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                        "tcp_pose_at_abort": [round(float(v), 4) for v in cur_tcp],
                        "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                        "peak_force_n": round(float(last_force), 2),
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            if config.enable_watchdog and (force_exceeded or otg_overloaded or (tracking_abort and last_force >= _stall_contact_thresh)):
                # #825 B2: Over-limit force / force_exceeded / OTG overload ALWAYS triggers EARLY_STOP_COLLISION!
                # Compliant push end-stop is permitted ONLY on sustained sub-limit contact (< force_limit_n) and ALWAYS marks short_stop.
                _f_lim_v4 = float(getattr(getattr(getattr(otg, "config", None), "safety", None), "force_limit_n", 40.0)) if otg is not None else 40.0
                if (
                    pname_l == "push"
                    and (not force_exceeded)
                    and (not otg_overloaded)
                    and (not getattr(otg, "safety_latched", False))
                    and math.isfinite(last_force)
                    and (12.0 <= last_force < _f_lim_v4)
                    and rem_dist_now <= 0.035
                    and rot_err_now <= 0.25
                ):
                    if holding_state is not None:
                        holding_state["mechanical_stop"] = True
                        holding_state["had_short_stop_settle"] = True
                    phase_converged = True
                    break
                reason = (
                    f"pos_err={pos_error:.3f}m, rem_dist={rem_dist_now:.3f}m, stall_s={stall_s:.2f}s, "
                    f"force={last_force:.1f}N, force_spike={force_exceeded}, otg_overload={otg_overloaded}"
                )
                hud_state.aborted_phase = pname
                hud_state.gateway_status = "WATCHDOG: EARLY_STOP_COLLISION"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.watchdog_saves += 1
                hud_state.episode_status = "RECOVERY"
                if hud is not None:
                    _h0 = time.perf_counter()
                    obs_hud = _get_fast_hud_obs(env)
                    ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                    hud_state.alert_banner = f"WATCHDOG EARLY_STOP_COLLISION ({pname})"
                    hud_state.alert_banner_level = "alert"
                    hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=config.hud_hold_key_frames)
                    hud_state.alert_banner = ""
                    if hud_overhead_ref is not None:
                        hud_overhead_ref[0] += time.perf_counter() - _h0
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_COLLISION",
                        "turn": turn,
                        "phase": pname,
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                        "reason": reason,
                    })
                return (
                    {
                        "status": "EARLY_STOP_COLLISION",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                        "tcp_pose_at_abort": [round(float(v), 4) for v in cur_tcp],
                        "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                        "peak_force_n": round(float(last_force), 2),
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # 1b) Pure-Proprioceptive Mid-Transit Slip / Drop Watchdog (0% sim oracle!)
            if monitor_midtransit_drop and drop_s >= 0.15:
                reason = (
                    f"Mid-transit slip/drop during '{pname}': gripper closed to {cur_gw:.4f}m "
                    f"(< {empty_grasp_w:.4f}m threshold) while commanded closed"
                )
                if holding_state is not None:
                    holding_state["verified"] = False
                    holding_state["gw_at_grasp"] = 0.0
                hud_state.aborted_phase = pname
                hud_state.gripper_width_m = cur_gw
                hud_state.gateway_status = "PARACHUTE WATCHDOG: EARLY_STOP_OBJECT_DROPPED"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.watchdog_saves += 1
                hud_state.episode_status = "RECOVERY"
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_OBJECT_DROPPED",
                        "turn": turn,
                        "phase": pname,
                        "gripper_width_m": round(cur_gw, 5),
                        "threshold_m": empty_grasp_w,
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                    })
                return (
                    {
                        "status": "EARLY_STOP_OBJECT_DROPPED",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # 2) Async Lookahead Prefetch (only on verified final phase of multi-turn horizons)
            if prefetch_handle is None and _should_trigger_prefetch(step_i, est_steps):
                obs_mid = _get_planning_obs(env, render_wrist=True, render_depth=True)
                scene_3d_mid, imgs_mid, perc_ms_mid = _run_perception(
                    perception,
                    obs_mid,
                    enable_active_3d=config.enable_active_3d,
                    task_instruction=task_instruction,
                )
                mid_tcp = _get_robot_tcp(obs_mid, env)
                mid_gw = _get_gripper_width(obs_mid, env)
                prefetch_receipt: Dict[str, Any] = {
                    "status": "IN_FLIGHT_PREFETCH",
                    "completed_phases": list(completed),
                    "in_flight_phase": pname,
                    "target_tcp": list(target_pose),
                }
                _attach_ready_pose_tcp(prefetch_receipt, obs_mid)
                if prev_scene_3d and scene_3d_mid:
                    pf_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d_mid)
                    if pf_deltas:
                        prefetch_receipt["scene_deltas"] = pf_deltas
                if is_post_grasp_lift:
                    prefetch_receipt["note"] = (
                        "Grasp verified; lifting object to target_tcp. Plan next transport and placement from target_tcp."
                    )
                elif is_post_release_lift:
                    prefetch_receipt["note"] = (
                        "Object released and lifting clear to target_tcp. Inspect scene: call finish_task if all goals are met, otherwise plan the next subgoal."
                    )
                if config.force_effort in ("minimal", "none", "low", "medium", "high"):
                    prefetch_effort = config.force_effort
                elif select_effort_fn is not None:
                    prefetch_effort = select_effort_fn(turn, 0, prefetch_receipt)
                else:
                    prefetch_effort = "low"
                dispatch_ts = time.perf_counter()
                dispatch_ov = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0
                prefetch_task = asyncio.create_task(
                    _invoke_vlm(
                        vlm_client,
                        system_prompt=system_prompt,
                        tools=tools,
                        belief=belief,
                        receipt=prefetch_receipt,
                        scene_3d=scene_3d_mid,
                        robot_tcp=mid_tcp,
                        gripper_width_m=mid_gw,
                        step=step_counter[0],
                        turn=turn,
                        task_instruction=task_instruction,
                        images=imgs_mid,
                        reasoning_effort=prefetch_effort,
                        max_tokens=config.max_tokens,
                    )
                )
                prefetch_handle = _PrefetchHandle(
                    task=prefetch_task,
                    dispatch_ts=dispatch_ts,
                    dispatch_hud_ov_s=dispatch_ov,
                    motion_end_ts=dispatch_ts,
                    motion_end_hud_ov_s=dispatch_ov,
                    perception_ms=perc_ms_mid,
                    effort=prefetch_effort,
                    trigger_turn=turn,
                    trigger_phase=pname,
                )
                hud_state.lookahead_active = True
                hud_state.gateway_status = f"LOOKAHEAD PREFETCH ACTIVE ({pname.upper()})"
                hud_state.gateway_detail = f"Async Astra-{prefetch_effort} overlapping remaining motion"
                hud_state.gateway_level = "prefetch"
                if events is not None:
                    events.append({
                        "event": "LOOKAHEAD_DISPATCH",
                        "turn": turn,
                        "phase": pname,
                        "step_i": step_i,
                        "move_dist_m": round(move_dist_m, 4),
                        "wall_ms": round((dispatch_ts - ep_start_ts) * 1000.0, 2),
                    })
                await asyncio.sleep(0.002)

            # Yield every tick so concurrent SSE streaming, prefetch HTTP, and async tracker make progress!
            await asyncio.sleep(0)

            # 3) Kinematic & Proprioceptive Phase Convergence Check (SI-unit time/velocity, ZERO sim oracle!)
            if use_otg:
                _is_holding_now = bool(
                    holding_state and (holding_state.get("verified") or holding_state.get("holding"))
                )
                if is_gripper_phase:
                    if not tcp_arrived:
                        _rel_contact_ev = bool(pos_settle_s >= 0.25 or last_force >= 8.0)
                        tcp_arrived, _g_rem_now, _g_xy_now, g_rot_tol = _check_gripper_tcp_arrived(
                            otg,
                            target_pose,
                            cur_tcp,
                            grip_cmd,
                            config.touchdown_max_rem_m,
                            symmetric_jaw=bool(not _is_holding_now),
                            vertical_slack_allowed=_rel_contact_ev,
                        )
                        _g_strict_pos_tol = 0.015
                        if tcp_arrived:
                            jaw_vertical_slack_allowed = bool(_rel_contact_ev)
                            if grip_cmd >= 0.5 and _g_rem_now > 0.015 and holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                        if (not tcp_arrived) and pos_settle_s >= 0.35:
                            if grip_cmd >= 0.5:
                                # #721 B1 + #790 B2 + #945 B2: Enforce mandatory opening XY/Z/rot envelope!
                                _dz_rel = abs(float(cur_tcp[2]) - float(target_pose[2]))
                                _z_tol_settle = float(config.touchdown_max_rem_m) if _rel_contact_ev else 0.015
                                _rel_env_ok = (_g_xy_now <= 0.015) and (_dz_rel <= _z_tol_settle) and (rot_err_now <= g_rot_tol)
                                if not _rel_env_ok:
                                    if holding_state is not None:
                                        holding_state["had_short_stop_settle"] = True
                                    break
                            else:
                                # #780 B2: Closing grasp requires measured <=15mm pos AND <=0.22 rad rot 鈥?never close misaligned!
                                if rem_dist_now > _g_strict_pos_tol or rot_err_now > g_rot_tol:
                                    if holding_state is not None:
                                        holding_state["had_short_stop_settle"] = True
                                    break
                            tcp_arrived = True
                            jaw_vertical_slack_allowed = bool(_rel_contact_ev)
                            if holding_state is not None and (rem_dist_now > _g_strict_pos_tol or rot_err_now > g_rot_tol):
                                holding_state["had_short_stop_settle"] = True
                    if tcp_arrived:
                        if jaw_start_width is None:
                            if stream_invalid_fn is not None:
                                _sinv_jaw = stream_invalid_fn()
                                if _sinv_jaw is not None:
                                    return _sinv_jaw, prefetch_handle, turn_sim_steps
                            jaw_start_width = cur_gw
                            ctrl_state.hot_swap(
                                target_pose,
                                target_gripper=grip_cmd,
                                speed_label=speed_lbl,
                                phase_name=pname,
                            )
                        grip_actuate_s += dt_s
                        is_opening = grip_cmd >= 0.5
                        grip_done, open_reached = _check_jaw_settled(
                            grip_cmd, cur_gw, jaw_start_width, grip_stable_s, config,
                            prior_hold_ok=bool(_is_holding_now), env=env,
                        )
                        if open_reached and holding_state is not None:
                            # #721 B2: Clear verified holding ONLY after opening physically actuates!
                            holding_state["verified"] = False
                            holding_state["holding"] = False
                            holding_state["gw_at_grasp"] = 0.0
                            holding_state["grasp_yaw_delta"] = 0.0
                        if grip_actuate_s >= config.gripper_min_settle_s and grip_done:
                            # #933 B3 + #945 B2: Enforce exact admission pose-and-contact envelope at jaw completion!
                            _dz_now_j = abs(float(cur_tcp[2]) - float(target_pose[2]))
                            if is_opening:
                                _z_lim_j = float(config.touchdown_max_rem_m) if jaw_vertical_slack_allowed else 0.015
                                _env_ok_j = (xy_err_now <= 0.015) and (_dz_now_j <= _z_lim_j) and (rot_err_now <= 0.25)
                            else:
                                _env_ok_j = (rem_dist_now <= 0.015) and (rot_err_now <= 0.22)
                            if not _env_ok_j:
                                if holding_state is not None:
                                    holding_state["had_short_stop_settle"] = True
                                _ot_reason = (
                                    f"TCP drifted outside contact pose envelope during jaw actuation "
                                    f"(xy_err={xy_err_now:.3f}m, dz={_dz_now_j:.3f}m, rot_err={rot_err_now:.3f}rad)"
                                )
                                return (
                                    {
                                        "status": "EARLY_STOP_OFF_TARGET_JAW",
                                        "completed_phases": list(completed),
                                        "aborted_phase": pname,
                                        "reason": _ot_reason,
                                        "had_short_stop_settle": True,
                                    },
                                    prefetch_handle,
                                    turn_sim_steps,
                                )
                            phase_converged = True
                            break
                        if grip_actuate_s >= config.gripper_timeout_s:
                            break
                else:
                    pos_tol = 0.015 if speed_lbl == "fast" else (0.008 if speed_lbl == "precise" else 0.012)
                    rot_tol = 0.14 if speed_lbl == "fast" else 0.09
                    vel_tol = 0.18 if speed_lbl == "fast" else 0.10
                    _nj_jaw_ok = _nonjaw_aperture_settled(
                        grip_cmd, _prev_g_cmd, cur_gw, _init_gw_phase, grip_stable_s, config,
                        prior_hold_ok=bool(_is_holding_now), env=env,
                    )
                    if is_unloaded_descend and unloaded_touch_s >= 0.35:
                        # #971 B2: Never let contact-settle complete cleanly with an unsettled aperture!
                        if _nj_jaw_ok:
                            phase_converged = True
                            if holding_state is not None and (rem_dist_now > pos_tol or rot_err_now > 0.25):
                                holding_state["had_short_stop_settle"] = True
                            break
                        nonjaw_hold_s += dt_s
                        if nonjaw_hold_s >= config.gripper_timeout_s:
                            if holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                            break
                        continue
                    if is_loaded_descend and touchdown_s >= config.touchdown_confirm_s:
                        # #758 B2 + #971 B2: Compliant placement touch-down also requires settled aperture!
                        if _nj_jaw_ok:
                            phase_converged = True
                            if holding_state is not None and (rem_dist_now > pos_tol or rot_err_now > 0.25):
                                holding_state["had_short_stop_settle"] = True
                            break
                        nonjaw_hold_s += dt_s
                        if nonjaw_hold_s >= config.gripper_timeout_s:
                            if holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                            break
                        continue
                    if is_mech_stop_candidate and mech_stop_s >= 0.35:
                        # Guarded push/slide/articulated motion reached physical mechanical end-stop!
                        if _nj_jaw_ok:
                            phase_converged = True
                            if holding_state is not None:
                                holding_state["mechanical_stop"] = True
                                # #825 B2 + #886 B3: Mark short-stop whenever remaining > pos_tol (or rot_err > 0.25 or push)!
                                if pname_l == "push" or rem_dist_now > pos_tol or rot_err_now > 0.25:
                                    holding_state["had_short_stop_settle"] = True
                            break
                        nonjaw_hold_s += dt_s
                        if nonjaw_hold_s >= config.gripper_timeout_s:
                            if holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                            break
                        continue
                    if _nj_jaw_ok and ((step_i + 1) * dt_s) >= (2.0 * dt_s) and otg.is_at_target(
                        target_pose,
                        pos_tol_m=pos_tol,
                        rot_tol_rad=rot_tol,
                        vel_tol_mps=vel_tol,
                        measured_tcp=cur_tcp,
                        symmetric_jaw=bool((not _is_holding_now) and (not monitor_midtransit_drop)),
                    ):
                        phase_converged = True
                        break
                    if pos_settle_s >= 0.35:
                        _settle_pos_tol = max(
                            pos_tol, 0.018 if pname_l in ("approach", "move", "lift", "retract") else 0.015
                        )
                        if rem_dist_now <= _settle_pos_tol and rot_err_now <= rot_tol:
                            if _nj_jaw_ok:
                                phase_converged = True
                                if holding_state is not None and rem_dist_now > pos_tol:
                                    holding_state["had_short_stop_settle"] = True
                                break
                            # #971 B5: TCP is within settle envelope and only aperture is still moving ->
                            # hold guarded until aperture settles or gripper_timeout_s expires (never KINEMATIC_LIMIT)!
                            nonjaw_hold_s += dt_s
                            if nonjaw_hold_s >= config.gripper_timeout_s:
                                if holding_state is not None:
                                    holding_state["had_short_stop_settle"] = True
                                break
                            continue
                        # #874 B1: Free-space settle outside pos_tol or rot_tol MUST NOT complete as OK!
                        if holding_state is not None:
                            holding_state["had_short_stop_settle"] = True
                        _st_settle = "EARLY_STOP_KINEMATIC_LIMIT" if config.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                        reason = (
                            f"Free-space pose settle outside tolerance: rem_dist={rem_dist_now:.3f}m "
                            f"(tol={pos_tol:.3f}m), rot_err={rot_err_now:.3f}rad (tol={rot_tol:.3f}rad), "
                            f"settle_s={pos_settle_s:.2f}s"
                        )
                        hud_state.aborted_phase = pname
                        hud_state.gateway_status = f"WATCHDOG: {_st_settle}"
                        hud_state.gateway_detail = reason
                        hud_state.gateway_level = "alert"
                        hud_state.episode_status = "RECOVERY"
                        if events is not None:
                            events.append({
                                "event": _st_settle,
                                "turn": turn,
                                "phase": pname,
                                "step": step_counter[0],
                                "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                                "reason": reason,
                            })
                        return (
                            {
                                "status": _st_settle,
                                "completed_phases": list(completed),
                                "aborted_phase": pname,
                                "reason": reason,
                                "tcp_pose_at_abort": [round(float(v), 4) for v in cur_tcp],
                                "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                                "peak_force_n": round(float(last_force), 2),
                            },
                            prefetch_handle,
                            turn_sim_steps,
                        )
                    nonjaw_hold_s = 0.0
            elif conv_tracker is not None and (_safe_getattr(env, "_get_tcp_pos_and_mat", None) is not None):
                if prefetch_handle is not None or not _should_trigger_prefetch(est_steps - 1, est_steps):
                    try:
                        p_now, R_now = env._get_tcp_pos_and_mat()
                        if conv_tracker.check_converged(p_now, R_now, cur_gw, step_i):
                            phase_converged = True
                            break
                    except Exception:
                        pass

        # #886 B2: For non-OTG (A0/A1) gripper phases, once TCP enters the arrival envelope
        # (including on the final waypoint), execute a bounded post-arrival jaw-actuation & settling
        # loop holding target_pose with grip_cmd, charging every tick to the official horizon.
        if (not use_otg) and is_gripper_phase and (not phase_converged):
            _f_tcp_pre = _get_robot_tcp(None, env)
            _dx_p = float(_f_tcp_pre[0]) - float(target_pose[0])
            _dy_p = float(_f_tcp_pre[1]) - float(target_pose[1])
            _dz_p = float(_f_tcp_pre[2]) - float(target_pose[2])
            _xy_p = math.hypot(_dx_p, _dy_p)
            _d_p = math.sqrt(_dx_p * _dx_p + _dy_p * _dy_p + _dz_p * _dz_p)
            _rot_p = 0.0
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _rot_p = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(_f_tcp_pre[3:6]).T @ euler_xyz_to_mat(target_pose[3:6]))))
            except Exception:
                pass
            _nonotg_contact_p = bool(pos_settle_s >= 0.25 or last_force >= 8.0)
            if grip_cmd >= 0.5:
                _z_tol_p = float(config.touchdown_max_rem_m) if _nonotg_contact_p else 0.015
                _arr_post = (_xy_p <= 0.015) and (abs(_dz_p) <= _z_tol_p) and (_rot_p <= 0.25)
            else:
                _arr_post = (_d_p <= 0.015) and (_rot_p <= 0.22)
            if _arr_post:
                tcp_arrived = True
                jaw_vertical_slack_allowed = bool(_nonotg_contact_p)
                if jaw_start_width is None:
                    jaw_start_width = _get_gripper_width(None, env)
                _was_hold_p = bool(holding_state and (holding_state.get("verified") or holding_state.get("holding")))
                _jaw_max_ticks = max(1, int(math.ceil(config.gripper_timeout_s / dt_s)))
                _prev_gw_p = _get_gripper_width(None, env)
                for _ in range(_jaw_max_ticks):
                    if _is_horizon_exhausted(env, step_counter[0], config):
                        return (
                            {
                                "status": "EARLY_STOP_HORIZON",
                                "completed_phases": list(completed),
                                "aborted_phase": pname,
                                "reason": f"Official episode step horizon reached ({step_counter[0]}).",
                            },
                            prefetch_handle,
                            turn_sim_steps,
                        )
                    _actual_last_grip_sent = float(grip_cmd)
                    _st_j = _call_step_controller(
                        env, target_pose, float(grip_cmd),
                        plan_id=ph_plan_id, phase_id=ph_phase_id, caps=_step_caps,
                    )
                    step_counter[0] += 1
                    turn_sim_steps += 1
                    _jf_exc = bool(_get_step_attr(_st_j, "force_exceeded", False))
                    _jf_val = float(_get_step_attr(_st_j, "max_contact_force_n", 0.0) or 0.0)
                    _jf_lim = (
                        float(getattr(getattr(getattr(otg, "config", None), "safety", None), "force_limit_n", 40.0))
                        if otg is not None
                        else 40.0
                    )
                    if config.enable_watchdog and (_jf_exc or (not math.isfinite(_jf_val)) or _jf_val >= _jf_lim):
                        _jf_tcp = _get_robot_tcp(None, env)
                        _jf_reason = f"Non-OTG jaw settle collision: force={_jf_val:.1f}N (limit={_jf_lim:.1f}N), spike={_jf_exc}"
                        if holding_state is not None:
                            holding_state["had_short_stop_settle"] = True
                        return (
                            {
                                "status": "EARLY_STOP_COLLISION",
                                "completed_phases": list(completed),
                                "aborted_phase": pname,
                                "reason": _jf_reason,
                                "tcp_pose_at_abort": [round(float(v), 4) for v in _jf_tcp],
                                "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                                "peak_force_n": round(float(_jf_val), 2),
                            },
                            prefetch_handle,
                            turn_sim_steps,
                        )
                    grip_actuate_s += dt_s
                    if config.enable_watchdog and bool(_get_step_attr(_st_j, "force_exceeded", False)):
                        return (
                            {
                                "status": "EARLY_STOP_COLLISION",
                                "completed_phases": list(completed),
                                "aborted_phase": pname,
                                "reason": "Contact force exceeded limit during non-OTG jaw actuation.",
                            },
                            prefetch_handle,
                            turn_sim_steps,
                        )
                    _gw_raw_p = _get_step_attr(_st_j, "gripper_width_m", None)
                    cur_gw = float(_gw_raw_p) if _gw_raw_p is not None else _get_gripper_width(None, env)
                    if (abs(cur_gw - _prev_gw_p) / dt_s) < config.gripper_stall_vel_mps:
                        grip_stable_s += dt_s
                    else:
                        grip_stable_s = 0.0
                    _prev_gw_p = cur_gw
                    _grip_done_p, _open_ok_p = _check_jaw_settled(
                        grip_cmd, cur_gw, jaw_start_width, grip_stable_s, config,
                        prior_hold_ok=_was_hold_p, env=env,
                    )
                    if _open_ok_p and holding_state is not None:
                        holding_state["verified"] = False
                        holding_state["holding"] = False
                        holding_state["gw_at_grasp"] = 0.0
                        holding_state["grasp_yaw_delta"] = 0.0
                    if grip_actuate_s >= config.gripper_min_settle_s and _grip_done_p:
                        # #933 B3 + #945 B2: Enforce exact admission pose-and-contact envelope at jaw completion!
                        _jtcp = _get_robot_tcp(None, env)
                        _jxy = math.hypot(float(_jtcp[0]) - float(target_pose[0]), float(_jtcp[1]) - float(target_pose[1]))
                        _jdz = abs(float(_jtcp[2]) - float(target_pose[2]))
                        _jrem = math.sqrt(_jxy * _jxy + _jdz * _jdz)
                        _jrot = 0.0
                        try:
                            from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                            _jrot = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(_jtcp[3:6]).T @ euler_xyz_to_mat(target_pose[3:6]))))
                        except Exception:
                            pass
                        if grip_cmd >= 0.5:
                            _jz_lim = float(config.touchdown_max_rem_m) if jaw_vertical_slack_allowed else 0.015
                            _j_env_ok = (_jxy <= 0.015) and (_jdz <= _jz_lim) and (_jrot <= 0.25)
                        else:
                            _j_env_ok = (_jrem <= 0.015) and (_jrot <= 0.22)
                        if not _j_env_ok:
                            if holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                            return (
                                {
                                    "status": "EARLY_STOP_OFF_TARGET_JAW",
                                    "completed_phases": list(completed),
                                    "aborted_phase": pname,
                                    "reason": f"TCP drifted outside contact pose envelope during non-OTG jaw actuation (xy={_jxy:.3f}m, dz={_jdz:.3f}m, rot={_jrot:.3f}rad)",
                                    "had_short_stop_settle": True,
                                },
                                prefetch_handle,
                                turn_sim_steps,
                            )
                        phase_converged = True
                        break
                    if grip_actuate_s >= config.gripper_timeout_s:
                        break

        # #894 B2 + #909 B3: Non-OTG motion convergence uses the exact speed-appropriate (pos_tol, rot_tol)
        # as OTG; outside tolerance fails closed (never promotes 30mm / 0.25 rad misses to clean convergence!).
        if (not use_otg) and (not phase_converged) and (not is_gripper_phase):
            _f_tcp = _get_robot_tcp(None, env)
            _f_pos_err = float(np.linalg.norm(np.asarray(_f_tcp[:3]) - np.asarray(target_pose[:3])))
            _f_rot_err = 0.0
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _f_rot_err = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(_f_tcp[3:6]).T @ euler_xyz_to_mat(target_pose[3:6]))))
            except Exception:
                pass
            _no_pos_tol = 0.015 if speed_lbl == "fast" else (0.008 if speed_lbl == "precise" else 0.012)
            _no_rot_tol = 0.14 if speed_lbl == "fast" else 0.09
            if _f_pos_err <= _no_pos_tol and _f_rot_err <= _no_rot_tol:
                _no_hold_ok = bool(holding_state and (holding_state.get("verified") or holding_state.get("holding")))
                _no_cur_gw = _get_gripper_width(None, env)
                if _nonjaw_aperture_settled(
                    grip_cmd, _prev_g_cmd, _no_cur_gw, _init_gw_phase, grip_stable_s, config,
                    prior_hold_ok=_no_hold_ok, env=env,
                ):
                    phase_converged = True
                else:
                    # #962 B1 + #971 B3: Bounded post-arrival aperture-settling ticks with per-tick force/collision
                    # guard AND simultaneous final TCP pose (<= _no_pos_tol, <= _no_rot_tol) + aperture recheck!
                    _nj_ticks = max(1, int(math.ceil(config.gripper_timeout_s / dt_s)))
                    _nj_prev_gw = _no_cur_gw
                    _nj_f_lim = (
                        float(getattr(getattr(getattr(otg, "config", None), "safety", None), "force_limit_n", 40.0))
                        if otg is not None
                        else 40.0
                    )
                    for _ in range(_nj_ticks):
                        if _is_horizon_exhausted(env, step_counter[0], config):
                            return (
                                {
                                    "status": "EARLY_STOP_HORIZON",
                                    "completed_phases": list(completed),
                                    "aborted_phase": pname,
                                    "reason": f"Official episode step horizon reached ({step_counter[0]}).",
                                },
                                prefetch_handle,
                                turn_sim_steps,
                            )
                        _actual_last_grip_sent = float(grip_cmd)
                        _st_nj = _call_step_controller(
                            env, target_pose, float(grip_cmd),
                            plan_id=ph_plan_id, phase_id=ph_phase_id, caps=_step_caps,
                        )
                        step_counter[0] += 1
                        turn_sim_steps += 1
                        _nj_f_exc = bool(_get_step_attr(_st_nj, "force_exceeded", False))
                        _nj_f_val = float(_get_step_attr(_st_nj, "max_contact_force_n", 0.0) or 0.0)
                        _nj_tcp_raw = _get_step_attr(_st_nj, "tcp_pose", None)
                        _nj_tcp = list(_nj_tcp_raw) if _nj_tcp_raw is not None else _get_robot_tcp(None, env)
                        if config.enable_watchdog and (_nj_f_exc or (not math.isfinite(_nj_f_val)) or _nj_f_val >= _nj_f_lim):
                            _nj_c_reason = (
                                f"Non-OTG aperture settle collision: force={_nj_f_val:.1f}N "
                                f"(limit={_nj_f_lim:.1f}N), spike={_nj_f_exc}"
                            )
                            if holding_state is not None:
                                holding_state["had_short_stop_settle"] = True
                            hud_state.aborted_phase = pname
                            hud_state.gateway_status = "WATCHDOG: EARLY_STOP_COLLISION"
                            hud_state.gateway_detail = _nj_c_reason
                            hud_state.gateway_level = "alert"
                            hud_state.watchdog_saves += 1
                            hud_state.episode_status = "RECOVERY"
                            if events is not None:
                                events.append({
                                    "event": "EARLY_STOP_COLLISION",
                                    "turn": turn,
                                    "phase": pname,
                                    "step": step_counter[0],
                                    "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                                    "reason": _nj_c_reason,
                                })
                            return (
                                {
                                    "status": "EARLY_STOP_COLLISION",
                                    "completed_phases": list(completed),
                                    "aborted_phase": pname,
                                    "reason": _nj_c_reason,
                                    "tcp_pose_at_abort": [round(float(v), 4) for v in _nj_tcp],
                                    "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                                    "peak_force_n": round(float(_nj_f_val), 2),
                                },
                                prefetch_handle,
                                turn_sim_steps,
                            )
                        _nj_pos_err = float(np.linalg.norm(np.asarray(_nj_tcp[:3], dtype=np.float64) - np.asarray(target_pose[:3], dtype=np.float64)))
                        _nj_rot_err = 0.0
                        try:
                            from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                            _nj_rot_err = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(_nj_tcp[3:6]).T @ euler_xyz_to_mat(target_pose[3:6]))))
                        except Exception:
                            pass
                        _gw_nj_raw = _get_step_attr(_st_nj, "gripper_width_m", None)
                        _nj_gw = float(_gw_nj_raw) if _gw_nj_raw is not None else _get_gripper_width(None, env)
                        if (abs(_nj_gw - _nj_prev_gw) / dt_s) < config.gripper_stall_vel_mps:
                            grip_stable_s += dt_s
                        else:
                            grip_stable_s = 0.0
                        _nj_prev_gw = _nj_gw
                        if (
                            _nj_pos_err <= _no_pos_tol
                            and _nj_rot_err <= _no_rot_tol
                            and _nonjaw_aperture_settled(
                                grip_cmd, _prev_g_cmd, _nj_gw, _init_gw_phase, grip_stable_s, config,
                                prior_hold_ok=_no_hold_ok, env=env,
                            )
                        ):
                            phase_converged = True
                            break
            elif holding_state is not None:
                holding_state["had_short_stop_settle"] = True

        # End-of-phase convergence verification (#678 B2: non-converged phase NEVER reports OK even if watchdog off!)
        hud_state.otg_arc_3d = None
        if not phase_converged:
            final_tcp = _get_robot_tcp(None, env)
            rem_dist = float(np.linalg.norm(np.asarray(final_tcp[:3]) - np.asarray(target_pose[:3])))
            if holding_state is not None:
                holding_state["had_short_stop_settle"] = True
            _nc_status = "EARLY_STOP_TIMEOUT" if config.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
            reason = (
                f"Phase '{pname}' ended without SE(3)/gripper convergence "
                f"(tcp_arrived={tcp_arrived}, rem_dist={rem_dist:.3f}m, "
                f"grip_actuate_s={grip_actuate_s:.2f}s, grip_stable_s={grip_stable_s:.2f}s)"
            )
            hud_state.aborted_phase = pname
            hud_state.gateway_status = f"WATCHDOG: {_nc_status}"
            hud_state.gateway_detail = reason
            hud_state.gateway_level = "alert"
            if config.enable_watchdog:
                hud_state.watchdog_saves += 1
            hud_state.episode_status = "RECOVERY"
            if events is not None:
                events.append({
                    "event": _nc_status,
                    "turn": turn,
                    "phase": pname,
                    "tcp_arrived": tcp_arrived,
                    "rem_dist_m": round(rem_dist, 4),
                    "step": step_counter[0],
                    "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                })
            return (
                {
                    "status": _nc_status,
                    "completed_phases": list(completed),
                    "aborted_phase": pname,
                    "reason": reason,
                    "tcp_pose_at_abort": [round(float(v), 4) for v in final_tcp],
                    "failed_target_tcp": [round(float(v), 4) for v in target_pose],
                    "peak_force_n": round(float(last_force), 2),
                },
                prefetch_handle,
                turn_sim_steps,
            )

        # End-of-phase hard proprioceptive verification: Empty-Grasp / Slip Watchdog!
        cur_gw = _get_gripper_width(None, env)
        # #837 B1 + #879: Verify closing grasp (g<=0.15) when expect_holding is True or (None on 'grasp'),
        # never falsely aborting non-grasp closed-jaw phases (move/lift/align/push) with omitted 'h'!
        expect_hold_now = (
            (phase.get("expect_holding") is not False)
            if (pname_l == "grasp" and grip_cmd <= 0.15)
            else bool(phase.get("expect_holding") is True)
        ) or monitor_midtransit_drop
        if config.enable_watchdog and expect_hold_now and cur_gw < empty_grasp_w:
            if holding_state is not None:
                holding_state["verified"] = False
                holding_state["holding"] = False
                holding_state["grasp_yaw_delta"] = 0.0
            # #894 B3: Record the actual failed phase as aborted; never mark failed grasp completed or fabricate 'lift'!
            aborted_name = pname
            comp_out = list(completed)
            reason = (
                f"expect_holding=true but gripper closed to {cur_gw:.4f}m "
                f"(< {empty_grasp_w:.4f}m threshold)"
            )
            hud_state.completed_phases = list(comp_out)
            hud_state.aborted_phase = aborted_name
            hud_state.gripper_width_m = cur_gw
            hud_state.gateway_status = "PARACHUTE WATCHDOG: EARLY_STOP_EMPTY_GRASP"
            hud_state.gateway_detail = f"Aborted '{aborted_name}' ({cur_gw*1000:.1f}mm < {empty_grasp_w*1000:.1f}mm)"
            hud_state.gateway_level = "alert"
            hud_state.watchdog_saves += 1
            hud_state.episode_status = "RECOVERY"
            if hud is not None:
                _h0 = time.perf_counter()
                obs_hud = _get_fast_hud_obs(env)
                ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                hud_state.alert_banner = f"PARACHUTE WATCHDOG: EARLY_STOP_EMPTY_GRASP -> ABORTED '{aborted_name.upper()}'"
                hud_state.alert_banner_level = "alert"
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=config.hud_hold_key_frames)
                hud.save_snapshot(f"watchdog_empty_grasp_t{turn:02d}")
                hud_state.alert_banner = ""
                if hud_overhead_ref is not None:
                    hud_overhead_ref[0] += time.perf_counter() - _h0
            if events is not None:
                events.append({
                    "event": "EARLY_STOP_EMPTY_GRASP",
                    "turn": turn,
                    "phase": pname,
                    "aborted_phase": aborted_name,
                    "gripper_width_m": round(cur_gw, 5),
                    "threshold_m": empty_grasp_w,
                    "step": step_counter[0],
                    "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                })
            return (
                {
                    "status": "EARLY_STOP_EMPTY_GRASP",
                    "completed_phases": comp_out,
                    "aborted_phase": aborted_name,
                    "reason": reason,
                },
                prefetch_handle,
                turn_sim_steps,
            )

        if holding_state is not None:
            holding_state["last_grip_cmd"] = float(grip_cmd)
            _sp_grasp_latch = (
                grip_cmd <= 0.15
                and (
                    phase.get("expect_holding") is True
                    or (phase.get("expect_holding") is None and pname_l == "grasp")
                )
            )
            if (pname_l == "grasp" or is_gripper_phase) and _sp_grasp_latch and cur_gw >= empty_grasp_w:
                holding_state["verified"] = True
                holding_state["gw_at_grasp"] = float(cur_gw)
                # #919 B2: Persist realized +/-pi grasp yaw delta regardless of whether resolve_reachable_pose was used!
                _y_applied = float(phase.get("_yaw_shift_applied", 0.0) or 0.0)
                try:
                    _real_yaw = float(_get_robot_tcp(None, env)[5])
                    _tot_dy = _wrap_angle_pi(_real_yaw - _raw_planned_yaw_sp + _y_applied)
                    holding_state["grasp_yaw_delta"] = math.pi if abs(abs(_tot_dy) - math.pi) < 0.35 else 0.0
                except Exception:
                    holding_state["grasp_yaw_delta"] = math.pi if abs(abs(_y_applied) - math.pi) < 0.35 else 0.0
            elif grip_cmd > 0.5:
                holding_state["verified"] = False
                holding_state["holding"] = False
                holding_state["gw_at_grasp"] = 0.0
                holding_state["grasp_yaw_delta"] = 0.0

        if prefetch_handle is not None:
            prefetch_handle.motion_end_ts = time.perf_counter()
            prefetch_handle.motion_end_hud_ov_s = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0

        return None, prefetch_handle, turn_sim_steps
    finally:
        if holding_state is not None and _actual_last_grip_sent is not None:
            holding_state["last_grip_cmd"] = float(_actual_last_grip_sent)
        if track_task is not None and not track_task.done():
            track_task.cancel()
            try:
                await track_task
            except (asyncio.CancelledError, Exception):
                pass


async def execute_with_watchdog_and_prefetch(
    *,
    env: Any,
    phases: List[Dict[str, Any]],
    perception: Any,
    vlm_client: Any,
    belief: str,
    task_instruction: str,
    turn: int,
    step_counter: List[int],
    config: HarnessConfig,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    select_effort_fn: Optional[Callable[[int, int, Dict[str, Any]], str]],
    hud: Optional[HUDRecorder],
    hud_state: HUDState,
    ep_start_ts: float,
    z_min: Optional[float] = None,
    otg: Any = None,
    ctrl_state: Any = None,
    scene_3d: Optional[Sequence[Dict[str, Any]]] = None,
    step_hook: Optional[Callable[..., Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    hud_overhead_ref: Optional[List[float]] = None,
    first_cmd_ts_ref: Optional[List[Optional[float]]] = None,
    hotswap_stats_ref: Optional[Dict[str, float]] = None,
    allow_prefetch: bool = True,
    holding_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[_PrefetchHandle], int]:
    """Execute a pre-validated list of phases sequentially with Watchdog, C2 OTG, and Lookahead Prefetch."""
    completed: List[str] = []
    prefetch_handle: Optional[_PrefetchHandle] = None
    turn_sim_steps = 0
    empty_grasp_w = (
        config.empty_grasp_width
        if config.empty_grasp_width is not None
        else float(_safe_getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH))
    )

    # Identify visual target object for mid-flight hot-swap tracking
    hs_ctx: Optional[_HotSwapContext] = None
    if holding_state is None:
        holding_state = {"verified": False, "gw_at_grasp": 0.0}
    else:
        holding_state.pop("had_short_stop_settle", None)
        holding_state.pop("mechanical_stop", None)
    if config.enable_midflight_hotswap and scene_3d:
        ref_phase = next(
            (p for p in phases if str(p.get("name", "")).lower() in ("grasp", "approach")),
            phases[0] if phases else None,
        )
        if ref_phase is not None and "tcp_pose" in ref_phase:
            _init_hold_b = bool(holding_state.get("holding") or holding_state.get("verified"))
            hs_ctx = _match_visual_target(scene_3d, ref_phase["tcp_pose"], already_holding=_init_hold_b, anchor_id=ref_phase.get("anchor_id"))

    for idx, raw_phase in enumerate(phases):
        phase = _apply_hotswap_to_downstream_phase(raw_phase, hs_ctx)
        phases[idx] = phase
        next_hint = str(phases[idx + 1].get("name", "")) if idx + 1 < len(phases) else None
        is_last = idx == len(phases) - 1

        abort_receipt, pf, p_steps = await _execute_single_phase(
            env=env,
            phase=phase,
            phase_idx=idx,
            total_phases_hint=len(phases),
            completed=completed,
            next_phase_name_hint=next_hint,
            is_final_phase_fn=(lambda _last=is_last: _last),
            can_prefetch_fn=(lambda: allow_prefetch),
            perception=perception,
            vlm_client=vlm_client,
            belief=belief,
            task_instruction=task_instruction,
            turn=turn,
            step_counter=step_counter,
            config=config,
            system_prompt=system_prompt,
            tools=tools,
            select_effort_fn=select_effort_fn,
            hud=hud,
            hud_state=hud_state,
            ep_start_ts=ep_start_ts,
            z_min=z_min,
            empty_grasp_w=empty_grasp_w,
            otg=otg,
            ctrl_state=ctrl_state,
            hs_ctx=hs_ctx,
            step_hook=step_hook,
            events=events,
            hud_overhead_ref=hud_overhead_ref,
            first_cmd_ts_ref=first_cmd_ts_ref,
            hotswap_stats_ref=hotswap_stats_ref,
            holding_state=holding_state,
            prev_scene_3d=list(scene_3d) if scene_3d else None,
        )
        turn_sim_steps += p_steps
        if pf is not None:
            prefetch_handle = pf
        if abort_receipt is not None:
            if holding_state.get("had_short_stop_settle"):
                abort_receipt["had_short_stop_settle"] = True
            _cancel_env_active_plan(env)
            return abort_receipt, prefetch_handle, turn_sim_steps

        completed.append(str(phase.get("name", "move")))
        if hs_ctx is not None:
            _bn = str(phase.get("name", "")).lower()
            if _bn == "grasp":
                hs_ctx.passed_grasp_stage = True
            elif _bn == "lift":
                hs_ctx.passed_lift_stage = True
            elif _bn == "release":
                hs_ctx.released = True
        hud_state.completed_phases = list(completed)
        if holding_state.get("had_short_stop_settle") and idx + 1 < len(phases):
            # #909 B4 + #976: Mirror async_3clock motion_epoch tail purge 鈥?abort remaining tail & cancel adapter plan!
            _cancel_env_active_plan(env)
            _ss_rec: Dict[str, Any] = {
                "status": "OK",
                "completed_phases": list(completed),
                "had_short_stop_settle": True,
            }
            if holding_state.get("mechanical_stop"):
                _ss_rec["mechanical_stop"] = True
            return _ss_rec, prefetch_handle, turn_sim_steps

    ok_receipt: Dict[str, Any] = {
        "status": "OK",
        "completed_phases": completed,
    }
    if holding_state.get("mechanical_stop"):
        ok_receipt["mechanical_stop"] = True
    if holding_state.get("had_short_stop_settle"):
        ok_receipt["had_short_stop_settle"] = True
    return ok_receipt, prefetch_handle, turn_sim_steps


async def run_episode(
    task_instruction: str,
    env: Any,
    perception: Any,
    vlm_client: Any,
    *,
    config: Optional[HarnessConfig] = None,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    select_effort_fn: Optional[Callable[[int, int, Dict[str, Any]], str]] = None,
    hud: Optional[HUDRecorder] = None,
    step_hook: Optional[Callable[..., Any]] = None,
    disturbance_callback: Optional[Callable[..., Any]] = None,
    intent_override_channel: Optional[Any] = None,
    intent_override_callback: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> EpisodeResult:
    """Run one complete zero-oracle Skydive-RUA v4 streaming episode and return telemetry."""
    cfg = config or HarnessConfig()
    if cfg.enable_async_3clock:
        return await run_episode_async_3clock(
            env, perception, vlm_client, task_instruction, cfg, hud, tools=tools,
            disturbance_callback=disturbance_callback or step_hook,
            intent_override_channel=intent_override_channel,
            intent_override_callback=intent_override_callback,
        )
    tools = _filter_tools_for_config(tools, cfg)
    effort_selector = select_effort_fn or default_select_reasoning_effort

    _require_horizon_if_enforced(env, cfg)
    z_min = _resolve_calibrated_z_floor(env, cfg)
    empty_grasp_w = (
        cfg.empty_grasp_width
        if cfg.empty_grasp_width is not None
        else float(_safe_getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH))
    )
    control_hz = float(_safe_getattr(env, "control_freq", 1.0 / max(cfg.otg_dt, 1e-3)))
    project_fn = _safe_getattr(env, "project_3d_to_agentview", None)

    # Initialize persistent C2 SmoothHotSwapOTG servo once with calibrated SafetyEnvelope
    otg: Any = None
    ctrl_state: Any = None
    if cfg.enable_otg_servo and SmoothHotSwapOTG is not None and SharedControlState is not None:
        init_obs_cal = _get_planning_obs(env, render_wrist=False, render_depth=False)
        init_tcp = _get_robot_tcp(init_obs_cal, env)
        init_gw = _get_gripper_width(init_obs_cal, env)
        safety_env = _build_safety_envelope(init_obs_cal, env, z_min)
        otg_cfg_kwargs: Dict[str, Any] = {
            "v_max": cfg.otg_v_max,
            "a_max": cfg.otg_a_max,
            "j_max": cfg.otg_j_max,
            "max_plant_lead_m": cfg.otg_max_plant_lead_m,
        }
        if safety_env is not None and "safety" in inspect.signature(OTGConfig).parameters:
            otg_cfg_kwargs["safety"] = safety_env
        otg = SmoothHotSwapOTG(OTGConfig(**otg_cfg_kwargs))
        otg.reset(init_tcp)
        ctrl_state = SharedControlState(
            target_tcp=list(init_tcp),
            target_gripper=1.0 if init_gw > 0.04 else -1.0,
            speed_scale=1.0,
            phase_name="init",
        )

    belief = f"Task: {task_instruction}. No steps completed yet."
    consecutive_failures = 0
    consec_query_turns = 0
    total_query_turns = 0
    max_query_turns = 4
    episode_holding_state: Dict[str, Any] = {"verified": False, "gw_at_grasp": 0.0}
    proprio_buf_v4 = None
    if cfg.enable_proprio_stream_feed:
        from async_clocks import ProprioTelemetryRingBuffer
        proprio_buf_v4 = ProprioTelemetryRingBuffer(window_s=max(2.0, cfg.proprio_stream_window_s + 0.2))
    queried_points_buf: List[Dict[str, Any]] = []
    prev_scene_3d: List[Dict[str, Any]] = []
    last_receipt: Dict[str, Any] = {"status": "INIT"}
    prefetched: Optional[_PrefetchHandle] = None
    prev_key_image: Any = None

    step_counter = [0]
    hud_overhead_ref = [0.0]
    ep_start_ts = time.perf_counter()
    turn_records: List[TurnTelemetry] = []
    init_av_rgb_v4: Optional[np.ndarray] = None
    last_target_xyz_v4: Optional[List[float]] = None
    events: List[Dict[str, Any]] = []

    preview_rejections = 0
    watchdog_empty_grasp_count = 0
    watchdog_collision_count = 0
    lookahead_triggers = 0
    lookahead_hits = 0
    lookahead_cancels = 0
    streaming_liftoff_turns = 0
    stream_abort_count = 0
    total_midflight_hotswaps = 0
    minimal_tier_turns = 0
    low_tier_turns = 0
    high_tier_turns = 0

    perception_mode, sim_oracle_allowed = _resolve_episode_provenance(env, perception, cfg.enable_active_3d)

    agent_declared_success = False
    finish_status = "max_turns_reached"
    finish_reason = "Reached max_turns without finish_task or end_after_macro."

    hud_state = HUDState(
        task_instruction=task_instruction,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        empty_grasp_threshold_m=empty_grasp_w,
        belief=belief,
    )

    def _rel_ms(ts: float) -> float:
        return round((ts - ep_start_ts) * 1000.0, 2)

    try:
        action_turns_used = 0
        for turn in range(cfg.max_turns + max_query_turns):
            if action_turns_used >= cfg.max_turns:
                break
            turn_start_ts = time.perf_counter()
            hud_state.turn = turn + 1
            hud_state.sim_step = step_counter[0]
            hud_state.elapsed_wall_s = max(0.0, turn_start_ts - ep_start_ts - hud_overhead_ref[0])
            hud_state.consecutive_failures = consecutive_failures
            hud_state.last_receipt_status = str(last_receipt.get("status", "INIT"))
            hud_state.last_receipt_reason = str(last_receipt.get("reason", ""))

            t_rec = TurnTelemetry(turn=turn + 1, t_obs_ms=_rel_ms(turn_start_ts))
            _used_prefetch_turn = False
            annotated_imgs_for_hud: Any = None
            obs_cur: Any = None
            scene_3d: List[Dict[str, Any]] = []
            plan: Any = None
            effort = "low"
            base_pause_ms = 0.0
            streamed_executed = False
            receipt: Dict[str, Any] = {"status": "OK", "completed_phases": []}
            next_prefetch: Optional[_PrefetchHandle] = None
            turn_steps = 0
            proposed_belief = ""

            # Enforce hard per-episode query_3d_point cap (max_query_turns=2) symmetrically across batch & streaming
            turn_tools = tools
            if total_query_turns >= max_query_turns or consec_query_turns >= 3:
                _base_tools = tools
                if _base_tools is None:
                    from prompts import build_tools
                    _base_tools = build_tools(cfg.max_phases_per_turn)
                filtered_tools = [
                    t for t in _base_tools
                    if isinstance(t, dict) and t.get("function", t).get("name") != "query_3d_point"
                ]
                if filtered_tools:
                    turn_tools = filtered_tools

            # ==============================================================
            # PATH A: SSE First-Phase Streaming Liftoff (`vlm_client.stream_phases`)
            # ==============================================================
            can_stream = (
                cfg.enable_streaming_liftoff
                and prefetched is None
                and hasattr(vlm_client, "stream_phases")
            )
            if can_stream:
                want_wrist = (turn > 0) or (last_receipt.get("status", "INIT") != "INIT")
                obs_cur = _get_planning_obs(env, render_wrist=want_wrist, render_depth=True)
                _sync_otg_safety_envelope(otg, obs_cur, env, z_min)
                scene_3d, annotated_imgs, perc_ms = _run_perception(
                    perception,
                    obs_cur,
                    enable_active_3d=cfg.enable_active_3d,
                    task_instruction=task_instruction,
                )
                if cfg.enable_active_3d:
                    annotated_imgs = _ensure_candidate_crops(annotated_imgs, obs_cur, scene_3d, perception)
                annotated_imgs_for_hud = annotated_imgs
                hud_state.sam_masks = (
                    None
                    if hasattr(perception, "_render_som_and_contours")
                    else (getattr(perception, "last_masks", None) or getattr(perception, "last_sam_masks", None))
                )
                hud_state.affordance_vectors = _extract_affordance_vectors(scene_3d)

                if cfg.force_effort in ("minimal", "none", "low", "medium", "high"):
                    effort = cfg.force_effort
                elif cfg.enable_escalation:
                    effort = effort_selector(turn, consecutive_failures, last_receipt)
                else:
                    effort = effort_selector(turn, 0, {"status": "INIT"})

                hud_state.reasoning_effort = effort
                hud_state.perception_ms = perc_ms
                hud_state.lookahead_used = False

                vlm_req_ts = time.perf_counter()
                t_rec.t_vlm_req_ms = _rel_ms(vlm_req_ts)
                t_rec.perception_ms = round(perc_ms, 2)
                if otg is not None:
                    _sync_otg_safety_envelope(otg, obs_cur, env, z_min)

                _cur_av = obs_cur.get("agentview_rgb") if isinstance(obs_cur, dict) else None
                if init_av_rgb_v4 is None and _cur_av is not None and hasattr(_cur_av, "copy"):
                    init_av_rgb_v4 = _cur_av.copy()
                _diff_img_v4 = prev_key_image
                if cfg.enable_before_after_diff and turn >= 2 and init_av_rgb_v4 is not None and _cur_av is not None:
                    try:
                        from visual_perception import build_before_after_diff_crop
                        _focus_v4 = last_target_xyz_v4
                        if _focus_v4 is None and turn_records and turn_records[-1].phases:
                            _focus_v4 = turn_records[-1].phases[-1].get("tcp_pose", [0, 0, 0])[:3]
                        _cam_v4 = (obs_cur.get("cameras") or {}).get("third_person") if isinstance(obs_cur, dict) else None
                        _tile_v4 = build_before_after_diff_crop(init_av_rgb_v4, _cur_av, focus_xyz=_focus_v4, cam_meta=_cam_v4)
                        if _tile_v4 is not None:
                            _diff_img_v4 = _tile_v4
                    except Exception:
                        pass
                turn_receipt = dict(last_receipt)
                _attach_ready_pose_tcp(turn_receipt, obs_cur)
                if cfg.enable_proprio_stream_feed and proprio_buf_v4 is not None:
                    _p_rows_v4 = proprio_buf_v4.export_compact(max_samples=cfg.proprio_stream_samples, window_s=cfg.proprio_stream_window_s)
                    if _p_rows_v4:
                        turn_receipt["proprio_stream"] = _p_rows_v4
                        t_rec.proprio_samples_sent = len(_p_rows_v4)
                if prev_scene_3d and scene_3d and last_receipt.get("status", "INIT") != "INIT":
                    s_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d)
                    if s_deltas:
                        turn_receipt["scene_deltas"] = s_deltas
                if scene_3d:
                    prev_scene_3d = list(scene_3d)

                stream_handle = _start_vlm_stream(
                    vlm_client,
                    system_prompt=system_prompt,
                    tools=turn_tools,
                    belief=belief,
                    receipt=turn_receipt,
                    scene_3d=scene_3d,
                    robot_tcp=_get_robot_tcp(obs_cur, env),
                    gripper_width_m=_get_gripper_width(obs_cur, env),
                    step=step_counter[0],
                    turn=turn,
                    task_instruction=task_instruction,
                    images=annotated_imgs,
                    reasoning_effort=effort,
                    max_tokens=cfg.max_tokens,
                    prev_key_image=_diff_img_v4,
                )

                if isinstance(annotated_imgs, dict) and "third_person" in annotated_imgs:
                    prev_key_image = annotated_imgs["third_person"]

                # Await Phase 0 arrival (or None if tool is finish_task / query_3d_point / error)
                first_ev = await stream_handle.phase_queue.get()
                if first_ev is not None:
                    streamed_executed = True
                    streaming_liftoff_turns += 1
                    t_rec.streaming_liftoff_used = True
                    t_rec.otg_servo_used = bool(otg is not None)

                    first_phase_ts = time.perf_counter()
                    t_rec.t_first_phase_ms = _rel_ms(first_phase_ts)
                    events.append({
                        "event": "STREAM_PHASE0_ARRIVED",
                        "turn": turn + 1,
                        "arrival_ms": round((first_phase_ts - vlm_req_ts) * 1000.0, 2),
                        "wall_ms": _rel_ms(first_phase_ts),
                    })

                    streamed_phases: List[Dict[str, Any]] = []
                    raw_streamed_phases: List[Dict[str, Any]] = []
                    completed_stream: List[str] = []
                    total_preview_ms = 0.0
                    total_queue_wait_ms = 0.0
                    stream_aborted = False
                    stream_eof = False
                    pending_ev: Any = None
                    has_pending = False
                    first_cmd_ts_ref: List[Optional[float]] = [None]
                    hotswap_stats: Dict[str, float] = {"count": 0.0, "reaction_ms": 0.0}
                    stream_holding_state = episode_holding_state
                    stream_holding_state.pop("had_short_stop_settle", None)
                    stream_holding_state.pop("mechanical_stop", None)
                    _init_hold_s = bool(stream_holding_state.get("holding") or stream_holding_state.get("verified"))
                    hs_ctx = (
                        _match_visual_target(scene_3d, first_ev.phase["tcp_pose"], already_holding=_init_hold_s, anchor_id=first_ev.phase.get("anchor_id"))
                        if (cfg.enable_midflight_hotswap and scene_3d and "tcp_pose" in first_ev.phase)
                        else None
                    )

                    def _peek_queue_nonblocking() -> None:
                        nonlocal stream_eof, pending_ev, has_pending
                        if stream_eof or has_pending:
                            return
                        try:
                            nxt = stream_handle.phase_queue.get_nowait()
                            if nxt is None:
                                stream_eof = True
                            else:
                                pending_ev = nxt
                                has_pending = True
                        except asyncio.QueueEmpty:
                            pass

                    def _check_stream_invalid() -> Optional[Dict[str, Any]]:
                        # #780 B3 + #790 B5: Mid-phase stream invalidation check before every tick & jaw actuation!
                        if bool(getattr(stream_handle, "faulted", False)):
                            return {
                                "status": "PARSE_ERROR",
                                "completed_phases": list(completed_stream),
                                "reason": str(
                                    getattr(stream_handle, "fault_reason", "")
                                    or "Incremental stream parser faulted mid-phase."
                                ),
                            }
                        if not stream_handle.final_plan.done():
                            return None
                        if stream_handle.final_plan.cancelled():
                            return {
                                "status": "PARSE_ERROR",
                                "completed_phases": list(completed_stream),
                                "reason": "Stream producer cancelled mid-phase.",
                            }
                        try:
                            _fp_m = stream_handle.final_plan.result()
                        except Exception as _exc_m:
                            return {
                                "status": "PARSE_ERROR",
                                "completed_phases": list(completed_stream),
                                "reason": f"Streamed plan raised mid-phase: {_exc_m}",
                            }
                        _args_m = getattr(_fp_m, "args", None) or {}
                        _tool_m = str(getattr(_fp_m, "tool", "execute_trajectory") or "execute_trajectory")
                        if not bool(getattr(_fp_m, "parse_ok", True)):
                            return {
                                "status": "PARSE_ERROR",
                                "completed_phases": list(completed_stream),
                                "reason": str(_args_m.get("error", "Streamed plan failed final validation mid-phase.")),
                            }
                        _ph_m = _args_m.get("phases") if isinstance(_args_m, Mapping) else None
                        _n_m = len(raw_streamed_phases)
                        _ok_m = (
                            _tool_m == "execute_trajectory"
                            and isinstance(_ph_m, list)
                            and len(_ph_m) >= _n_m
                            and all(_phases_equivalent(raw_streamed_phases[i], _ph_m[i]) for i in range(_n_m))
                        )
                        if not _ok_m:
                            return {
                                "status": "STREAM_PLAN_MISMATCH",
                                "completed_phases": list(completed_stream),
                                "reason": f"Streamed prefix ({_n_m} phases) diverged mid-phase from final plan (tool={_tool_m}).",
                            }
                        return None

                    exec_t0 = time.perf_counter()
                    hud_ov_stream_start = hud_overhead_ref[0]
                    cur_ev: Any = first_ev

                    try:
                        while cur_ev is not None:
                            if len(streamed_phases) >= max(1, int(cfg.max_phases_per_turn)):
                                stream_handle.abort()
                                stream_aborted = True
                                break

                            raw_ev_snap = _snapshot_raw_phase(cur_ev.phase)
                            # #790 B5: Immediately reject any buffered/pending phase once parser faults!
                            if bool(getattr(stream_handle, "faulted", False)):
                                stream_handle.abort()
                                stream_aborted = True
                                receipt = {
                                    "status": "PARSE_ERROR",
                                    "completed_phases": list(completed_stream),
                                    "reason": str(
                                        getattr(stream_handle, "fault_reason", "")
                                        or "Incremental stream parser faulted."
                                    ),
                                }
                                break
                            # #702 B4: If producer already finished, validate final_plan BEFORE admitting next buffered phase!
                            if stream_handle.final_plan.done():
                                if stream_handle.final_plan.cancelled():
                                    stream_handle.abort()
                                    stream_aborted = True
                                    receipt = {
                                        "status": "PARSE_ERROR",
                                        "completed_phases": list(completed_stream),
                                        "reason": "Stream producer cancelled before draining buffered phases.",
                                    }
                                    break
                                try:
                                    _fp_done = stream_handle.final_plan.result()
                                except Exception as _fp_exc:
                                    stream_handle.abort()
                                    stream_aborted = True
                                    receipt = {
                                        "status": "PARSE_ERROR",
                                        "completed_phases": list(completed_stream),
                                        "reason": f"Streamed plan raised before buffered phase: {_fp_exc}",
                                    }
                                    break
                                _fp_args = getattr(_fp_done, "args", None) or {}
                                _fp_tool = str(getattr(_fp_done, "tool", "execute_trajectory") or "execute_trajectory")
                                if not bool(getattr(_fp_done, "parse_ok", True)):
                                    stream_handle.abort()
                                    stream_aborted = True
                                    receipt = {
                                        "status": "PARSE_ERROR",
                                        "completed_phases": list(completed_stream),
                                        "reason": str(_fp_args.get("error", "Streamed plan failed final validation.")),
                                    }
                                    break
                                _fp_phases = _fp_args.get("phases") if isinstance(_fp_args, Mapping) else None
                                _cand_idx = len(raw_streamed_phases)
                                _buf_ok = (
                                    _fp_tool == "execute_trajectory"
                                    and isinstance(_fp_phases, list)
                                    and len(_fp_phases) > _cand_idx
                                    and all(
                                        _phases_equivalent(raw_streamed_phases[i], _fp_phases[i])
                                        for i in range(_cand_idx)
                                    )
                                    and _phases_equivalent(raw_ev_snap, _fp_phases[_cand_idx])
                                )
                                if not _buf_ok:
                                    stream_handle.abort()
                                    stream_aborted = True
                                    receipt = {
                                        "status": "STREAM_PLAN_MISMATCH",
                                        "completed_phases": list(completed_stream),
                                        "reason": (
                                            f"Buffered streamed phase #{_cand_idx} diverged from completed final plan "
                                            f"(tool={_fp_tool}, final_phases={len(_fp_phases) if isinstance(_fp_phases, list) else 0})."
                                        ),
                                    }
                                    break
                            phase_dict = _apply_hotswap_to_downstream_phase(_snapshot_raw_phase(cur_ev.phase), hs_ctx)
                            # Refine hs_ctx if Phase 0 was distant and a later grasp phase reveals exact target
                            if (
                                hs_ctx is None
                                and cfg.enable_midflight_hotswap
                                and scene_3d
                                and str(phase_dict.get("name", "")).lower() in ("approach", "grasp")
                                and "tcp_pose" in phase_dict
                            ):
                                _init_hold_r = bool(stream_holding_state.get("holding") or stream_holding_state.get("verified"))
                                hs_ctx = _match_visual_target(scene_3d, phase_dict["tcp_pose"], already_holding=_init_hold_r, anchor_id=phase_dict.get("anchor_id"))

                            # #933 B1: Mirror batch/async_3clock unloaded yaw unwrap & persisted carry shift in streaming_v4!
                            if not callable(_safe_getattr(env, "resolve_reachable_pose", None)):
                                _h_st = bool(stream_holding_state.get("verified") or stream_holding_state.get("holding"))
                                _ys_st = float(stream_holding_state.get("grasp_yaw_delta", 0.0) or 0.0) if _h_st else 0.0
                                _ys_out = _unwrap_parallel_jaw_phase_yaw(
                                    phase_dict, _get_robot_tcp(None, env), holding_now=_h_st, carry_yaw_shift_pi=_ys_st
                                )
                                phase_dict["_yaw_shift_applied"] = float(_ys_out)

                            # Incremental Gateway Preview (<= 1ms per phase)
                            p_err: Optional[str] = None
                            p_ms = 0.0
                            if cfg.enable_preview and hasattr(env, "gateway_preview"):
                                p_err, p_ms = _run_gateway_preview(
                                    env, [phase_dict], z_min=cfg.z_table_safe, max_phases=cfg.max_phases_per_turn
                                )
                            total_preview_ms += p_ms
                            if p_err:
                                stream_handle.abort()
                                stream_aborted = True
                                _cancel_env_active_plan(env)
                                preview_rejections += 1
                                receipt = {
                                    "status": "PREVIEW_REJECTED",
                                    "completed_phases": list(completed_stream),
                                    "aborted_phase": str(phase_dict.get("name", "move")),
                                    "reason": p_err,
                                }
                                hud_state.preview_rejects = preview_rejections
                                hud_state.gateway_status = f"STREAM PREVIEW REJECTED ({p_ms:.1f}ms)"
                                hud_state.gateway_detail = p_err
                                hud_state.gateway_level = "alert"
                                break

                            raw_streamed_phases.append(raw_ev_snap)
                            streamed_phases.append(phase_dict)
                            hud_state.phases = list(streamed_phases)
                            hud_state.completed_phases = list(completed_stream)
                            if len(streamed_phases) == 1:
                                # Sync OTG to current resting pose (and clear any prior safety latch) on fresh admitted turn
                                if otg is not None:
                                    if getattr(otg, "safety_latched", False) and hasattr(otg, "reset_safety_latch"):
                                        otg.reset_safety_latch()
                                    otg.reset(_get_robot_tcp(None, env))
                                hud_state.gateway_status = f"STREAM LIFTOFF ({(first_phase_ts - vlm_req_ts)*1000:.0f}ms)"
                                hud_state.gateway_detail = "Phase 0 flying while Phases 1..N decode in-flight!"
                                hud_state.gateway_level = "prefetch"

                            def _can_stream_prefetch() -> bool:
                                if not cfg.enable_lookahead or (turn + 1) >= cfg.max_turns:
                                    return False
                                if not (stream_eof and not has_pending and stream_handle.final_plan.done()):
                                    return False
                                try:
                                    fp = stream_handle.final_plan.result()
                                    f_args = getattr(fp, "args", None) or {}
                                    if f_args.get("end_after_macro") is True:
                                        return False
                                except Exception:
                                    return False
                                return True

                            # Execute phase immediately while remaining phases decode in background!
                            abort_rec, pf, p_steps = await _execute_single_phase(
                                env=env,
                                phase=phase_dict,
                                phase_idx=len(streamed_phases) - 1,
                                total_phases_hint=len(streamed_phases) + (0 if stream_eof else 1),
                                completed=completed_stream,
                                next_phase_name_hint=(
                                    str(pending_ev.phase.get("name", "")) if (has_pending and pending_ev is not None) else None
                                ),
                                is_final_phase_fn=(lambda: stream_eof and not has_pending),
                                can_prefetch_fn=_can_stream_prefetch,
                                perception=perception,
                                vlm_client=vlm_client,
                                belief=belief,
                                task_instruction=task_instruction,
                                turn=turn + 1,
                                step_counter=step_counter,
                                config=cfg,
                                system_prompt=system_prompt,
                                tools=tools,
                                select_effort_fn=effort_selector if cfg.enable_escalation else None,
                                hud=hud,
                                hud_state=hud_state,
                                ep_start_ts=ep_start_ts,
                                z_min=z_min,
                                empty_grasp_w=empty_grasp_w,
                                otg=otg,
                                ctrl_state=ctrl_state,
                                hs_ctx=hs_ctx,
                                step_hook=step_hook,
                                events=events,
                                hud_overhead_ref=hud_overhead_ref,
                                first_cmd_ts_ref=first_cmd_ts_ref,
                                hotswap_stats_ref=hotswap_stats,
                                holding_state=stream_holding_state,
                                on_tick_yield=_peek_queue_nonblocking,
                                prev_scene_3d=prev_scene_3d,
                                stream_invalid_fn=_check_stream_invalid,
                            )
                            turn_steps += p_steps
                            if pf is not None:
                                next_prefetch = pf
                            if abort_rec is not None:
                                # Cooperative SSE abort right when Watchdog fires!
                                if not stream_eof:
                                    stream_handle.abort()
                                    stream_aborted = True
                                    events.append({
                                        "event": "STREAM_ABORTED_BY_WATCHDOG",
                                        "turn": turn + 1,
                                        "status": abort_rec.get("status"),
                                        "wall_ms": _rel_ms(time.perf_counter()),
                                    })
                                _cancel_env_active_plan(env)
                                receipt = abort_rec
                                break

                            completed_stream.append(str(phase_dict.get("name", "move")))
                            if hs_ctx is not None:
                                _sn = str(phase_dict.get("name", "")).lower()
                                if _sn == "grasp":
                                    hs_ctx.passed_grasp_stage = True
                                elif _sn == "lift":
                                    hs_ctx.passed_lift_stage = True
                                elif _sn == "release":
                                    hs_ctx.released = True
                            hud_state.completed_phases = list(completed_stream)
                            if stream_holding_state.get("had_short_stop_settle"):
                                # #909 B4 + #976: Mirror async_3clock motion_epoch tail purge 鈥?abort stream & cancel adapter plan!
                                if not stream_eof:
                                    stream_handle.abort()
                                    stream_aborted = True
                                _cancel_env_active_plan(env)
                                break

                            # Fetch next streamed phase (either already buffered or await arrival)
                            if has_pending:
                                cur_ev = pending_ev
                                pending_ev = None
                                has_pending = False
                            elif stream_eof:
                                cur_ev = None
                            else:
                                q_t0 = time.perf_counter()
                                cur_ev = await stream_handle.phase_queue.get()
                                total_queue_wait_ms += (time.perf_counter() - q_t0) * 1000.0
                                if cur_ev is None:
                                    stream_eof = True

                        if receipt.get("status") == "OK":
                            receipt = {
                                "status": "OK",
                                "completed_phases": completed_stream,
                            }
                            if stream_holding_state.get("mechanical_stop"):
                                receipt["mechanical_stop"] = True
                        if stream_holding_state.get("had_short_stop_settle"):
                            receipt["had_short_stop_settle"] = True
                    finally:
                        if not stream_eof and not stream_handle.final_plan.done():
                            # Ensure aborted stream cleans up cleanly if an exception occurred
                            if receipt.get("status") != "OK":
                                stream_handle.abort()
                                stream_aborted = True

                    exec_end_ts = time.perf_counter()
                    # Await final_plan for full usage, subgoal, updated_belief, and end_after_macro
                    plan = await stream_handle.final_plan
                    await_done_ts = time.perf_counter()
                    exec_hud_ov = hud_overhead_ref[0] - hud_ov_stream_start

                    # Cat-C14: Use true producer-side decode completion timestamp (never inflated by motion tail!)
                    prod_done_raw = getattr(stream_handle, "decode_done_monotonic", None)
                    if prod_done_raw is None:
                        prod_done_raw = getattr(plan, "decode_done_monotonic", None)
                    if prod_done_raw is not None and float(prod_done_raw) >= vlm_req_ts:
                        vlm_done_producer_ts = float(prod_done_raw)
                    else:
                        client_lat_s = max(0.0, float(getattr(plan, "latency_ms", 0.0) or 0.0)) / 1000.0
                        vlm_done_producer_ts = (
                            min(await_done_ts, vlm_req_ts + client_lat_s) if client_lat_s > 0.0 else await_done_ts
                        )

                    t_rec.t_vlm_done_ms = _rel_ms(vlm_done_producer_ts)
                    t_rec.vlm_wall_ms = round(max(0.0, (vlm_done_producer_ts - vlm_req_ts) * 1000.0), 2)
                    t_rec.vlm_client_ms = round(float(getattr(plan, "latency_ms", 0.0) or 0.0), 2)
                    t_rec.vlm_ttft_ms = round(float(getattr(plan, "ttft_ms", 0.0) or 0.0), 2)
                    t_rec.preview_ms = round(total_preview_ms, 2)
                    t_rec.streaming_queue_wait_ms = round(total_queue_wait_ms, 2)

                    if first_cmd_ts_ref[0] is not None:
                        t_rec.t_first_cmd_ms = _rel_ms(first_cmd_ts_ref[0])
                        t_rec.ttfa_ms = round((first_cmd_ts_ref[0] - vlm_req_ts) * 1000.0, 2)
                        ov_start = max(first_cmd_ts_ref[0], first_phase_ts)
                        ov_end = min(exec_end_ts, vlm_done_producer_ts)
                        raw_ov_ms = max(0.0, (ov_end - ov_start) * 1000.0)
                        t_rec.streaming_decode_hidden_ms = round(
                            max(0.0, raw_ov_ms - total_queue_wait_ms - exec_hud_ov * 1000.0),
                            2,
                        )
                        t_rec.visible_pause_ms = round(perc_ms + t_rec.ttfa_ms + total_queue_wait_ms, 2)
                    else:
                        # Phase 0 was rejected before any actuator command was sent
                        t_rec.t_first_cmd_ms = None
                        t_rec.ttfa_ms = None
                        t_rec.streaming_decode_hidden_ms = 0.0
                        t_rec.visible_pause_ms = round(perc_ms + (await_done_ts - vlm_req_ts) * 1000.0 + total_preview_ms, 2)

                    t_rec.exec_wall_ms = round(max(0.0, (exec_end_ts - exec_t0 - exec_hud_ov) * 1000.0), 2)
                    t_rec.stream_aborted = bool(stream_aborted or getattr(plan, "aborted", False))
                    if t_rec.stream_aborted:
                        stream_abort_count += 1
                    t_rec.midflight_hotswaps = int(hotswap_stats["count"])
                    t_rec.midflight_reaction_ms = round(float(hotswap_stats["reaction_ms"]), 2)
                    total_midflight_hotswaps += t_rec.midflight_hotswaps

                    plan_args = getattr(plan, "args", None) or {}
                    t_rec.tool = str(getattr(plan, "tool", "execute_trajectory") or "execute_trajectory")
                    t_rec.subgoal_summary = str(plan_args.get("subgoal_summary", "") or "")
                    t_rec.num_phases_planned = len(streamed_phases)
                    t_rec.phases = streamed_phases
                    proposed_belief = str(plan_args.get("updated_belief", "") or "").strip()
                    hud_state.subgoal_summary = t_rec.subgoal_summary
                    if not bool(getattr(plan, "parse_ok", True)) and not t_rec.stream_aborted and receipt.get("status") == "OK":
                        receipt = {
                            "status": "PARSE_ERROR",
                            "completed_phases": list(completed_stream),
                            "reason": str(plan_args.get("error", "Streamed plan failed final validation.")),
                        }
                    elif (
                        bool(getattr(plan, "parse_ok", True))
                        and not t_rec.stream_aborted
                        and receipt.get("status") == "OK"
                    ):
                        final_phases = plan_args.get("phases") if isinstance(plan_args, Mapping) else None
                        prefix_ok = (
                            t_rec.tool == "execute_trajectory"
                            and isinstance(final_phases, list)
                            and len(final_phases) >= len(raw_streamed_phases)
                            and all(
                                _phases_equivalent(raw_streamed_phases[i], final_phases[i])
                                for i in range(len(raw_streamed_phases))
                            )
                        )
                        if not prefix_ok:
                            _cancel_env_active_plan(env)
                            receipt = {
                                "status": "STREAM_PLAN_MISMATCH",
                                "completed_phases": list(completed_stream),
                                "reason": (
                                    f"Streamed prefix ({len(raw_streamed_phases)} phases) diverged from validated "
                                    f"final plan (tool={t_rec.tool}, phases={len(final_phases) if isinstance(final_phases, list) else 0})."
                                ),
                            }
                        elif len(final_phases) > len(raw_streamed_phases) and not stream_holding_state.get("had_short_stop_settle"):
                            # B4: Discard any speculative pre-tail lookahead prefetch before running tail phases!
                            if next_prefetch is not None:
                                next_prefetch.task.cancel()
                                try:
                                    await next_prefetch.task
                                except (asyncio.CancelledError, Exception):
                                    pass
                                t_rec.lookahead_cancelled = True
                                lookahead_cancels += 1
                                hud_state.lookahead_active = False
                                next_prefetch = None
                            # #702 B1: Apply hotswap per tail phase right before preview/execution (not pre-loop comprehension!)
                            raw_tail_phases = [_snapshot_raw_phase(p) for p in final_phases[len(raw_streamed_phases):]]
                            for tail_idx, raw_tail_ph in enumerate(raw_tail_phases):
                                tail_ph = _apply_hotswap_to_downstream_phase(raw_tail_ph, hs_ctx)
                                if not callable(_safe_getattr(env, "resolve_reachable_pose", None)):
                                    _h_tl = bool(stream_holding_state.get("verified") or stream_holding_state.get("holding"))
                                    _ys_tl = float(stream_holding_state.get("grasp_yaw_delta", 0.0) or 0.0) if _h_tl else 0.0
                                    _ys_tl_out = _unwrap_parallel_jaw_phase_yaw(
                                        tail_ph, _get_robot_tcp(None, env), holding_now=_h_tl, carry_yaw_shift_pi=_ys_tl
                                    )
                                    tail_ph["_yaw_shift_applied"] = float(_ys_tl_out)
                                live_z_tail = _resolve_calibrated_z_floor(env, cfg)
                                if live_z_tail is None:
                                    receipt = {
                                        "status": "PREVIEW_REJECTED",
                                        "completed_phases": list(completed_stream),
                                        "aborted_phase": str(tail_ph.get("name", "move")),
                                        "reason": "Support plane floor unavailable (uncalibrated_support_plane)",
                                    }
                                    break
                                _clamp_phase_z(tail_ph, live_z_tail)
                                if cfg.enable_preview:
                                    t_err, t_pms = _run_gateway_preview(env, [tail_ph], live_z_tail, cfg.max_phases_per_turn)
                                    t_rec.preview_ms = round(t_rec.preview_ms + t_pms, 2)
                                    if t_err is not None:
                                        _cancel_env_active_plan(env)
                                        receipt = {
                                            "status": "PREVIEW_REJECTED",
                                            "completed_phases": list(completed_stream),
                                            "aborted_phase": str(tail_ph.get("name", "move")),
                                            "reason": t_err,
                                        }
                                        break
                                streamed_phases.append(tail_ph)
                                t_abort, _, t_steps = await _execute_single_phase(
                                    env=env,
                                    phase=tail_ph,
                                    phase_idx=len(streamed_phases) - 1,
                                    total_phases_hint=len(final_phases),
                                    completed=completed_stream,
                                    next_phase_name_hint=(
                                        str(raw_tail_phases[tail_idx + 1].get("name", ""))
                                        if tail_idx + 1 < len(raw_tail_phases)
                                        else None
                                    ),
                                    is_final_phase_fn=(lambda _last=(tail_idx == len(raw_tail_phases) - 1): _last),
                                    can_prefetch_fn=(lambda: False),
                                    perception=perception,
                                    vlm_client=vlm_client,
                                    belief=belief,
                                    task_instruction=task_instruction,
                                    turn=turn + 1,
                                    step_counter=step_counter,
                                    config=cfg,
                                    system_prompt=system_prompt,
                                    tools=turn_tools,
                                    select_effort_fn=effort_selector if cfg.enable_escalation else None,
                                    hud=hud,
                                    hud_state=hud_state,
                                    ep_start_ts=ep_start_ts,
                                    z_min=live_z_tail,
                                    empty_grasp_w=empty_grasp_w,
                                    otg=otg,
                                    ctrl_state=ctrl_state,
                                    hs_ctx=hs_ctx,
                                    step_hook=step_hook,
                                    events=events,
                                    hud_overhead_ref=hud_overhead_ref,
                                    first_cmd_ts_ref=first_cmd_ts_ref,
                                    hotswap_stats_ref=hotswap_stats,
                                    holding_state=stream_holding_state,
                                    prev_scene_3d=prev_scene_3d,
                                )
                                turn_steps += t_steps
                                if t_abort is not None:
                                    _cancel_env_active_plan(env)
                                    receipt = t_abort
                                    break
                                completed_stream.append(str(tail_ph.get("name", "move")))
                                if hs_ctx is not None:
                                    _tn = str(tail_ph.get("name", "")).lower()
                                    if _tn == "grasp":
                                        hs_ctx.passed_grasp_stage = True
                                    elif _tn == "lift":
                                        hs_ctx.passed_lift_stage = True
                                    elif _tn == "release":
                                        hs_ctx.released = True
                                hud_state.completed_phases = list(completed_stream)
                                if stream_holding_state.get("had_short_stop_settle"):
                                    # #919 B3 + #976: Parity with streamed-prefix loop 鈥?abort suffix tail & cancel adapter plan!
                                    _cancel_env_active_plan(env)
                                    break
                            t_rec.num_phases_planned = len(streamed_phases)
                            t_rec.phases = streamed_phases
                            if receipt.get("status") == "OK":
                                receipt = {
                                    "status": "OK",
                                    "completed_phases": list(completed_stream),
                                }
                                if stream_holding_state.get("mechanical_stop"):
                                    receipt["mechanical_stop"] = True
                            if stream_holding_state.get("had_short_stop_settle"):
                                receipt["had_short_stop_settle"] = True
                else:
                    # Stream produced no phases (finish_task, query_3d_point, or parse error)
                    plan = await stream_handle.final_plan
                    vlm_done_ts = time.perf_counter()
                    t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                    t_rec.vlm_wall_ms = round((vlm_done_ts - vlm_req_ts) * 1000.0, 2)
                    t_rec.vlm_client_ms = round(float(getattr(plan, "latency_ms", 0.0) or 0.0), 2)
                    t_rec.vlm_ttft_ms = round(float(getattr(plan, "ttft_ms", 0.0) or 0.0), 2)
                    base_pause_ms = perc_ms + t_rec.vlm_wall_ms

            # ==============================================================
            # PATH B: Prefetched or Synchronous Batch VLM Plan
            # ==============================================================
            elif prefetched is not None:
                _used_prefetch_turn = True
                await_start_ts = time.perf_counter()
                await_ov = hud_overhead_ref[0]
                motion_tail_ms = max(
                    0.0,
                    ((await_start_ts - prefetched.dispatch_ts) - (await_ov - prefetched.dispatch_hud_ov_s)) * 1000.0,
                )
                plan = await prefetched.task
                vlm_done_ts = time.perf_counter()
                await_wait_ms = (vlm_done_ts - await_start_ts) * 1000.0
                vlm_wall_ms = (vlm_done_ts - prefetched.dispatch_ts) * 1000.0
                vlm_client_ms = float(getattr(plan, "latency_ms", 0.0) or 0.0)
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)
                hidden_ms = max(0.0, min(motion_tail_ms, vlm_wall_ms - await_wait_ms))

                effort = str(getattr(plan, "effort", prefetched.effort) or prefetched.effort)
                t_rec.t_vlm_req_ms = _rel_ms(prefetched.dispatch_ts)
                t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                t_rec.perception_ms = round(prefetched.perception_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_client_ms = round(vlm_client_ms, 2)
                t_rec.vlm_ttft_ms = round(vlm_ttft_ms, 2)
                t_rec.lookahead_used = True
                t_rec.lookahead_motion_tail_ms = round(motion_tail_ms, 2)
                t_rec.lookahead_hidden_ms = round(hidden_ms, 2)
                base_pause_ms = await_wait_ms

                lookahead_hits += 1
                hud_state.lookahead_hits = lookahead_hits
                hud_state.lookahead_active = False
                hud_state.lookahead_used = True
                hud_state.gateway_status = f"PREFETCH HIT · SAVED {hidden_ms:.0f}ms"
                hud_state.gateway_detail = f"VLM {vlm_wall_ms:.0f}ms total -> {await_wait_ms:.0f}ms visible wait"
                hud_state.gateway_level = "prefetch"

                events.append({
                    "event": "LOOKAHEAD_HIT",
                    "turn": turn + 1,
                    "vlm_wall_ms": round(vlm_wall_ms, 2),
                    "motion_tail_ms": round(motion_tail_ms, 2),
                    "await_wait_ms": round(await_wait_ms, 2),
                    "lookahead_hidden_ms": round(hidden_ms, 2),
                })
                prefetched = None
                obs_cur = _get_planning_obs(env, render_wrist=True, render_depth=False)
            else:
                want_wrist = (turn > 0) or (last_receipt.get("status", "INIT") != "INIT")
                obs_cur = _get_planning_obs(env, render_wrist=want_wrist, render_depth=True)
                _sync_otg_safety_envelope(otg, obs_cur, env, z_min)
                scene_3d, annotated_imgs, perc_ms = _run_perception(
                    perception,
                    obs_cur,
                    enable_active_3d=cfg.enable_active_3d,
                    task_instruction=task_instruction,
                )
                if cfg.enable_active_3d:
                    annotated_imgs = _ensure_candidate_crops(annotated_imgs, obs_cur, scene_3d, perception)
                annotated_imgs_for_hud = annotated_imgs
                hud_state.sam_masks = (
                    None
                    if hasattr(perception, "_render_som_and_contours")
                    else (getattr(perception, "last_masks", None) or getattr(perception, "last_sam_masks", None))
                )
                hud_state.affordance_vectors = _extract_affordance_vectors(scene_3d)

                if cfg.force_effort in ("minimal", "none", "low", "medium", "high"):
                    effort = cfg.force_effort
                elif cfg.enable_escalation:
                    effort = effort_selector(turn, consecutive_failures, last_receipt)
                else:
                    effort = effort_selector(turn, 0, {"status": "INIT"})

                hud_state.reasoning_effort = effort
                hud_state.perception_ms = perc_ms
                hud_state.lookahead_used = False

                vlm_req_ts = time.perf_counter()
                t_rec.t_vlm_req_ms = _rel_ms(vlm_req_ts)
                turn_receipt = dict(last_receipt)
                _attach_ready_pose_tcp(turn_receipt, obs_cur)
                if prev_scene_3d and scene_3d and last_receipt.get("status", "INIT") != "INIT":
                    s_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d)
                    if s_deltas:
                        turn_receipt["scene_deltas"] = s_deltas
                if scene_3d:
                    prev_scene_3d = list(scene_3d)
                plan = await _invoke_vlm(
                    vlm_client,
                    system_prompt=system_prompt,
                    tools=turn_tools,
                    belief=belief,
                    receipt=turn_receipt,
                    scene_3d=scene_3d,
                    robot_tcp=_get_robot_tcp(obs_cur, env),
                    gripper_width_m=_get_gripper_width(obs_cur, env),
                    step=step_counter[0],
                    turn=turn,
                    task_instruction=task_instruction,
                    images=annotated_imgs,
                    reasoning_effort=effort,
                    max_tokens=cfg.max_tokens,
                    prev_key_image=prev_key_image,
                )
                vlm_done_ts = time.perf_counter()
                t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                vlm_wall_ms = (vlm_done_ts - vlm_req_ts) * 1000.0
                vlm_client_ms = float(getattr(plan, "latency_ms", 0.0) or 0.0)
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)

                t_rec.perception_ms = round(perc_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_client_ms = round(vlm_client_ms, 2)
                t_rec.vlm_ttft_ms = round(vlm_ttft_ms, 2)
                t_rec.lookahead_hidden_ms = 0.0
                base_pause_ms = perc_ms + vlm_wall_ms

                if isinstance(annotated_imgs, dict) and "third_person" in annotated_imgs:
                    prev_key_image = annotated_imgs["third_person"]

            # Populate VLM usage & routing stats
            t_rec.reasoning_effort = effort
            if effort in ("medium", "high"):
                high_tier_turns += 1
            elif effort in ("minimal", "none"):
                minimal_tier_turns += 1
            else:
                low_tier_turns += 1

            t_rec.prompt_tokens = int(getattr(plan, "prompt_tokens", 0) or 0)
            t_rec.cached_tokens = int(getattr(plan, "cached_tokens", 0) or 0)
            t_rec.completion_tokens = int(getattr(plan, "completion_tokens", 0) or 0)
            if not streamed_executed:
                t_rec.tool = str(getattr(plan, "tool", "") or "")

            hud_state.reasoning_effort = effort
            hud_state.perception_ms = t_rec.perception_ms
            hud_state.vlm_wall_ms = t_rec.vlm_wall_ms
            hud_state.vlm_ttft_ms = t_rec.vlm_ttft_ms
            hud_state.ttfa_ms = float(t_rec.ttfa_ms or 0.0)
            hud_state.lookahead_hidden_ms = t_rec.lookahead_hidden_ms + t_rec.streaming_decode_hidden_ms
            hud_state.prompt_tokens = t_rec.prompt_tokens
            hud_state.cached_tokens = t_rec.cached_tokens

            plan_args = getattr(plan, "args", None) or {}
            parse_ok = bool(getattr(plan, "parse_ok", True))

            if not streamed_executed:
                if not parse_ok or not t_rec.tool:
                    consecutive_failures += 1
                    last_receipt = {
                        "status": "PARSE_ERROR",
                        "reason": str(plan_args.get("error", "Model returned invalid or empty tool call.")),
                    }
                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "PARSE_ERROR"
                    t_rec.receipt_reason = last_receipt["reason"]
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    action_turns_used += 1
                    continue

                # ----------------------------------------------------------
                # Handle finish_task and query_3d_point tools
                # ----------------------------------------------------------
                if t_rec.tool == "finish_task":
                    # #768 B4: Never accept a speculative prefetched finish_task without post-motion observation!
                    if _used_prefetch_turn:
                        last_receipt = {
                            "status": "STALE_PREFETCH_FINISH",
                            "reason": "Prefetched finish_task predated motion completion; re-observing post-motion scene.",
                        }
                        t_rec.visible_pause_ms = round(base_pause_ms, 2)
                        t_rec.receipt_status = "STALE_PREFETCH_FINISH"
                        t_rec.receipt_reason = last_receipt["reason"]
                        t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                        turn_records.append(t_rec)
                        continue
                    st_val = str(plan_args.get("status", "")).strip().lower()
                    if st_val not in ("success", "failure", "unrecoverable"):
                        consecutive_failures += 1
                        last_receipt = {
                            "status": "PARSE_ERROR",
                            "reason": f"Invalid finish_task status: {plan_args.get('status')!r}",
                        }
                        t_rec.visible_pause_ms = round(base_pause_ms, 2)
                        t_rec.receipt_status = "PARSE_ERROR"
                        t_rec.receipt_reason = last_receipt["reason"]
                        t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                        turn_records.append(t_rec)
                        action_turns_used += 1
                        continue

                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "FINISH_TASK"
                    t_rec.receipt_reason = str(plan_args.get("reason", ""))
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)

                    finish_status = st_val
                    finish_reason = str(plan_args.get("reason", ""))
                    agent_declared_success = (st_val == "success")
                    break

                if t_rec.tool == "query_3d_point":
                    if not cfg.enable_active_3d:
                        last_receipt = {
                            "status": "QUERY_ERROR",
                            "reason": "query_3d_point is disabled when enable_active_3d=False (RGB-only ablation).",
                        }
                        t_rec.receipt_status = "QUERY_ERROR"
                        t_rec.receipt_reason = last_receipt["reason"]
                        t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                        turn_records.append(t_rec)
                        consecutive_failures += 1
                        action_turns_used += 1
                        continue
                    if total_query_turns >= max_query_turns:
                        last_receipt = {
                            "status": "QUERY_LIMIT_REACHED",
                            "reason": f"query_3d_point cap ({max_query_turns}/episode) reached; emit execute_trajectory directly.",
                        }
                        t_rec.receipt_status = "QUERY_LIMIT_REACHED"
                        t_rec.receipt_reason = last_receipt["reason"]
                        t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                        turn_records.append(t_rec)
                        consecutive_failures += 1
                        action_turns_used += 1
                        continue
                    q_t0 = time.perf_counter()
                    consec_query_turns += 1
                    total_query_turns += 1
                    last_receipt, live_z_min = _execute_query_3d_point(
                        perception, plan_args, env, cfg, queried_points_buf, consec_query_turns, obs=obs_cur
                    )
                    if live_z_min is not None:
                        z_min = live_z_min
                    q_ms = (time.perf_counter() - q_t0) * 1000.0
                    t_rec.visible_pause_ms = round(base_pause_ms + q_ms, 2)
                    t_rec.receipt_status = last_receipt["status"]
                    t_rec.receipt_reason = str(last_receipt.get("reason", ""))
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    continue

                # ----------------------------------------------------------
                # Batch execute_trajectory: Gateway Preview -> Execute
                # ----------------------------------------------------------
                raw_phases = list(plan_args.get("phases") or [])
                if not raw_phases:
                    consecutive_failures += 1
                    last_receipt = {"status": "PREVIEW_REJECTED", "reason": "Empty phases list."}
                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "PREVIEW_REJECTED"
                    t_rec.receipt_reason = last_receipt["reason"]
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    action_turns_used += 1
                    continue

                phases = [dict(p) for p in raw_phases[: max(1, int(cfg.max_phases_per_turn))]]
                if not callable(_safe_getattr(env, "resolve_reachable_pose", None)):
                    _ref_sync = _get_robot_tcp(None, env)
                    _h_sync = bool(
                        episode_holding_state.get("verified") or episode_holding_state.get("holding")
                    )
                    _yshift_sync = float(episode_holding_state.get("grasp_yaw_delta", 0.0) or 0.0) if _h_sync else 0.0
                    for _p_s in phases:
                        _yshift_sync = _unwrap_parallel_jaw_phase_yaw(
                            _p_s, _ref_sync, holding_now=_h_sync, carry_yaw_shift_pi=_yshift_sync
                        )
                        _p_s["_yaw_shift_applied"] = float(_yshift_sync)
                        _tp_s = _p_s.get("tcp_pose")
                        if isinstance(_tp_s, (list, tuple)) and len(_tp_s) >= 6:
                            _ref_sync = [float(v) for v in _tp_s[:6]]
                        _g_s = float(_p_s.get("gripper", 1.0))
                        _n_s = str(_p_s.get("name", "")).lower()
                        _eh_s = _p_s.get("expect_holding")
                        if _g_s <= 0.15 and (_eh_s is True or (_eh_s is None and _n_s == "grasp")):
                            _h_sync = True
                        elif _g_s > 0.5:
                            _h_sync = False
                subgoal = str(plan_args.get("subgoal_summary", "") or "")
                proposed_belief = str(plan_args.get("updated_belief", "") or "").strip()

                t_rec.subgoal_summary = subgoal
                t_rec.num_phases_planned = len(phases)
                t_rec.phases = phases
                t_rec.otg_servo_used = bool(otg is not None)

                hud_state.subgoal_summary = subgoal
                hud_state.phases = phases
                hud_state.completed_phases = []
                hud_state.aborted_phase = None

                preview_err: Optional[str] = None
                preview_ms = 0.0
                if cfg.enable_preview and hasattr(env, "gateway_preview"):
                    preview_err, preview_ms = _run_gateway_preview(
                        env, phases, z_min=cfg.z_table_safe, max_phases=cfg.max_phases_per_turn
                    )

                t_rec.preview_ms = round(preview_ms, 2)
                t_rec.visible_pause_ms = round(base_pause_ms + preview_ms, 2)
                hud_state.preview_ms = t_rec.preview_ms
                hud_state.visible_pause_ms = t_rec.visible_pause_ms

                if preview_err:
                    _cancel_env_active_plan(env)
                    consecutive_failures += 1
                    preview_rejections += 1
                    last_receipt = {"status": "PREVIEW_REJECTED", "reason": preview_err}
                    t_rec.receipt_status = "PREVIEW_REJECTED"
                    t_rec.receipt_reason = preview_err
                    t_rec.belief = belief
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    action_turns_used += 1

                    hud_state.preview_rejects = preview_rejections
                    hud_state.gateway_status = f"PREVIEW REJECTED ({preview_ms:.1f}ms)"
                    hud_state.gateway_detail = preview_err
                    hud_state.gateway_level = "alert"
                    if hud is not None:
                        _h0 = time.perf_counter()
                        obs_hud = _get_fast_hud_obs(env)
                        ag_img, wr_img = _render_hud_views(obs_hud, perception=perception, annotated_imgs=annotated_imgs_for_hud)
                        hud_state.robot_tcp = _get_robot_tcp(obs_hud, env)
                        hud_state.gripper_width_m = _get_gripper_width(obs_hud, env)
                        hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=6)
                        hud_overhead_ref[0] += time.perf_counter() - _h0
                    continue

                if not t_rec.lookahead_used:
                    hud_state.gateway_status = f"PREVIEW OK ({preview_ms:.1f}ms)"
                    hud_state.gateway_detail = f"Admitted {len(phases)} phase(s) -> {'C2-OTG' if otg is not None else '40Hz'}"
                    hud_state.gateway_level = "ok"
                if hud is not None:
                    _h0 = time.perf_counter()
                    obs_hud = _get_fast_hud_obs(env)
                    ag_img, wr_img = _render_hud_views(obs_hud, perception=perception, annotated_imgs=annotated_imgs_for_hud)
                    hud_state.robot_tcp = _get_robot_tcp(obs_hud, env)
                    hud_state.gripper_width_m = _get_gripper_width(obs_hud, env)
                    hud_state.active_phase_idx = 0
                    hud_state.active_phase_progress = 0.0
                    hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - hud_overhead_ref[0])
                    hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=2)
                    if turn == 0:
                        hud.save_snapshot("01_initial_plan")
                    hud_overhead_ref[0] += time.perf_counter() - _h0

                # Sync OTG to current resting pose (and clear any prior safety latch) on fresh admitted turn
                if otg is not None:
                    if getattr(otg, "safety_latched", False) and hasattr(otg, "reset_safety_latch"):
                        otg.reset_safety_latch()
                    otg.reset(_get_robot_tcp(None, env))

                will_end_after_macro = plan_args.get("end_after_macro") is True
                first_cmd_ts_ref = [None]
                hotswap_stats = {"count": 0.0, "reaction_ms": 0.0}
                exec_t0 = time.perf_counter()
                hud_ov_before_exec = hud_overhead_ref[0]
                receipt, next_prefetch, turn_steps = await execute_with_watchdog_and_prefetch(
                    env=env,
                    phases=phases,
                    perception=perception,
                    vlm_client=vlm_client,
                    belief=belief,
                    task_instruction=task_instruction,
                    turn=turn + 1,
                    step_counter=step_counter,
                    config=cfg,
                    system_prompt=system_prompt,
                    tools=tools,
                    select_effort_fn=effort_selector if cfg.enable_escalation else None,
                    hud=hud,
                    hud_state=hud_state,
                    ep_start_ts=ep_start_ts,
                    z_min=z_min,
                    otg=otg,
                    ctrl_state=ctrl_state,
                    scene_3d=scene_3d,
                    step_hook=step_hook,
                    events=events,
                    hud_overhead_ref=hud_overhead_ref,
                    first_cmd_ts_ref=first_cmd_ts_ref,
                    hotswap_stats_ref=hotswap_stats,
                    allow_prefetch=(not will_end_after_macro),
                    holding_state=episode_holding_state,
                )
                exec_hud_ov = hud_overhead_ref[0] - hud_ov_before_exec
                t_rec.exec_wall_ms = round(max(0.0, (time.perf_counter() - exec_t0 - exec_hud_ov) * 1000.0), 2)
                if first_cmd_ts_ref[0] is not None:
                    t_rec.t_first_cmd_ms = _rel_ms(first_cmd_ts_ref[0])
                    t_rec.ttfa_ms = round(max(0.0, t_rec.t_first_cmd_ms - t_rec.t_vlm_req_ms), 2)
                t_rec.midflight_hotswaps = int(hotswap_stats["count"])
                t_rec.midflight_reaction_ms = round(float(hotswap_stats["reaction_ms"]), 2)
                total_midflight_hotswaps += t_rec.midflight_hotswaps

            # ==============================================================
            # Post-Execution Receipt Processing (Deferred Belief Commit + end_after_macro)
            # ==============================================================
            consec_query_turns = 0
            queried_points_buf.clear()
            if proprio_buf_v4 is not None:
                try:
                    _p_tcp = _get_robot_tcp(None, env)
                    _p_gw = _get_gripper_width(None, env)
                    _p_fn = _safe_getattr(env, "get_external_force_norm", None)
                    _p_f = float(_p_fn()) if callable(_p_fn) else 0.0
                    _p_ph = str((receipt.get("completed_phases") or [""])[-1] if receipt.get("completed_phases") else (receipt.get("aborted_phase") or ""))
                    proprio_buf_v4.record(tcp_xyz=_p_tcp[:3], speed_mps=0.0, grip_mm=_p_gw * 1000.0, effort_n=_p_f, phase=_p_ph)
                except Exception:
                    pass
            t_rec.sim_steps = turn_steps
            t_rec.receipt_status = str(receipt.get("status", "OK"))
            t_rec.completed_phases = list(receipt.get("completed_phases") or [])
            t_rec.aborted_phase = receipt.get("aborted_phase")
            t_rec.receipt_reason = str(receipt.get("reason", ""))

            if next_prefetch is not None:
                t_rec.lookahead_triggered = True
                lookahead_triggers += 1

            # #790 B3: Only commit proposed_belief and prefetch on a clean macro (never after short-stop settle).
            clean_macro = receipt.get("status") == "OK" and not receipt.get("had_short_stop_settle")
            if receipt.get("status") == "OK":
                consecutive_failures = 0
                if clean_macro and proposed_belief:
                    belief = proposed_belief
                    hud_state.belief = belief
                hud_state.episode_status = "RUNNING"
            else:
                consecutive_failures += 1
                if receipt.get("status") in ("EARLY_STOP_EMPTY_GRASP", "EARLY_STOP_OBJECT_DROPPED"):
                    watchdog_empty_grasp_count += 1
                elif receipt.get("status") == "EARLY_STOP_COLLISION":
                    watchdog_collision_count += 1
            if clean_macro:
                prefetched = next_prefetch
            else:
                if next_prefetch is not None:
                    next_prefetch.task.cancel()
                    try:
                        await next_prefetch.task
                    except (asyncio.CancelledError, Exception):
                        pass
                    t_rec.lookahead_cancelled = True
                    lookahead_cancels += 1
                    hud_state.lookahead_active = False
                prefetched = None

            action_turns_used += 1
            t_rec.belief = belief
            t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
            last_receipt = receipt
            turn_records.append(t_rec)

            # Real-robot fast termination: strictly boolean, fully-executed end_after_macro (ZERO oracle!)
            # Checked before exact-step-H horizon status when all phases completed cleanly (parity with async_3clock).
            end_after_macro = plan_args.get("end_after_macro") is True
            _validated_phases = plan_args.get("phases") if isinstance(plan_args, Mapping) else None
            _all_validated_done = (
                not isinstance(_validated_phases, list)
                or len(t_rec.completed_phases) == len(_validated_phases)
            )
            # #756/#768 B6: Unified end_after_macro guard across all loops
            _holding_after_macro = bool(
                episode_holding_state.get("verified") or episode_holding_state.get("holding")
            )
            _macro_end_safe = _can_honor_end_after_macro(_holding_after_macro, t_rec.completed_phases)
            if (
                receipt.get("status") != "EARLY_STOP_HORIZON"
                and end_after_macro
                and clean_macro
                and _all_validated_done
                and _macro_end_safe
            ):
                agent_declared_success = True
                finish_status = "end_after_macro"
                finish_reason = (
                    f"All {len(t_rec.completed_phases)} planned phases completed cleanly with end_after_macro=True."
                )
                break

            if receipt.get("status") == "EARLY_STOP_HORIZON" or _is_horizon_exhausted(env, step_counter[0], cfg):
                finish_status = "horizon_reached"
                finish_reason = "Episode action-step horizon reached; motion frozen."
                break

    finally:
        if prefetched is not None and not prefetched.task.done():
            prefetched.task.cancel()
            try:
                await prefetched.task
            except (asyncio.CancelledError, Exception):
                pass
            lookahead_cancels += 1

    raw_wall_s = time.perf_counter() - ep_start_ts
    hud_ov_s = hud_overhead_ref[0]
    policy_wall_s = max(0.0, raw_wall_s - hud_ov_s)
    sim_motion_s = step_counter[0] / max(control_hz, 1.0)

    hud_info: Optional[Dict[str, Any]] = None
    if hud is not None and cfg.close_hud:
        obs_end = _get_fast_hud_obs(env)
        ag_img, wr_img = _render_hud_views(obs_end, perception=perception)
        hud_state.elapsed_wall_s = policy_wall_s
        hud_state.sim_step = step_counter[0]
        hud_state.robot_tcp = _get_robot_tcp(obs_end, env)
        hud_state.gripper_width_m = _get_gripper_width(obs_end, env)
        if agent_declared_success:
            hud_state.episode_status = "COMPLETE"
            hud_state.gateway_status = f"AGENT COMPLETE ({finish_status})"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "ok"
        else:
            hud_state.episode_status = "ENDED"
            hud_state.gateway_status = f"EPISODE ENDED ({finish_status})"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "warn"
        hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=max(12, hud.fps // 2))
        hud.save_snapshot("final_episode_state")
        hud_info = hud.close()
        hud_info["hud_render_overhead_s"] = round(hud_ov_s, 3)

    return EpisodeResult(
        task_instruction=task_instruction,
        agent_declared_success=agent_declared_success,
        finish_status=finish_status,
        finish_reason=finish_reason,
        total_turns=len(turn_records),
        total_sim_steps=step_counter[0],
        total_wall_s=round(raw_wall_s, 3),
        policy_wall_s=round(policy_wall_s, 3),
        hud_overhead_s=round(hud_ov_s, 3),
        sim_motion_s=round(sim_motion_s, 3),
        low_tier_turns=low_tier_turns,
        high_tier_turns=high_tier_turns,
        minimal_tier_turns=minimal_tier_turns,
        preview_rejections=preview_rejections,
        watchdog_empty_grasp_count=watchdog_empty_grasp_count,
        watchdog_collision_count=watchdog_collision_count,
        lookahead_triggers=lookahead_triggers,
        lookahead_hits=lookahead_hits,
        lookahead_cancels=lookahead_cancels,
        streaming_liftoff_turns=streaming_liftoff_turns,
        stream_abort_count=stream_abort_count,
        total_midflight_hotswaps=total_midflight_hotswaps,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        env_success=None,
        strict_finish_success=None,
        config=asdict(cfg),
        turns=[t.to_dict() for t in turn_records],
        hud_info=hud_info,
        events=events,
        **_turn_stats(turn_records, lookahead_hits),
    )


def _turn_stats(turn_records: List[TurnTelemetry], lookahead_hits: int) -> Dict[str, Any]:
    # Preserve cancelled calls in the event history without averaging empty requests.
    measured = [t for t in turn_records if not (
        (t.lookahead_cancelled or (t.lookahead_triggered and t.stream_aborted))
        and not (t.prompt_tokens or t.completion_tokens)
    )]
    if len(measured) != len(turn_records):
        lookahead_hits = sum(t.lookahead_used for t in measured)
    turn_records = measured
    n_t = max(len(turn_records), 1)
    total_prompt_tokens = sum(t.prompt_tokens for t in turn_records)
    total_cached_tokens = sum(t.cached_tokens for t in turn_records)
    cache_ratio = (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
    total_la_hidden = sum(t.lookahead_hidden_ms for t in turn_records)
    total_stream_hidden = sum(t.streaming_decode_hidden_ms for t in turn_records)
    ttfa_turns = [t.ttfa_ms for t in turn_records if t.ttfa_ms is not None and t.ttfa_ms > 0.0]

    return dict(
        avg_perception_ms=round(sum(t.perception_ms for t in turn_records) / n_t, 2),
        avg_preview_ms=round(sum(t.preview_ms for t in turn_records) / n_t, 2),
        avg_vlm_wall_ms=round(sum(t.vlm_wall_ms for t in turn_records) / n_t, 2),
        avg_vlm_ttft_ms=round(sum(t.vlm_ttft_ms for t in turn_records) / n_t, 2),
        avg_ttfa_ms=round(sum(ttfa_turns) / len(ttfa_turns), 2) if ttfa_turns else 0.0,
        avg_lookahead_hidden_ms=round(total_la_hidden / max(lookahead_hits, 1), 2) if lookahead_hits else 0.0,
        avg_visible_pause_ms=round(sum(t.visible_pause_ms for t in turn_records) / n_t, 2),
        total_lookahead_hidden_ms=round(total_la_hidden, 2),
        total_streaming_decode_hidden_ms=round(total_stream_hidden, 2),
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached_tokens,
        prompt_cache_hit_ratio=round(cache_ratio, 4),
    )


@dataclass
class _SlowCall:
    record: TurnTelemetry
    handle: Any = None
    scene: List[Dict[str, Any]] = field(default_factory=list)
    task: Optional[asyncio.Task] = None
    decoded_at: float = 0.0
    snapshot_gripper_epoch: int = 0
    is_override: bool = False
    req_tcp: Optional[List[float]] = None
    handled_phase_count: int = 0
    streamed_phases: List[Dict[str, Any]] = field(default_factory=list)
    deferred_rtc_prune: Optional[Dict[str, Any]] = None
    obs_epoch: int = 0
    obs_step_count: int = 0
    yaw_shift_pi: float = 0.0

    async def produce(self, client: Any, perception: Any, frame: Any, cfg: HarnessConfig,
                      kwargs: Dict[str, Any], start: float) -> Any:
        rec = self.record
        self.scene, images, rec.perception_ms = await asyncio.to_thread(
            _run_perception, perception, frame.obs, cfg.enable_active_3d, kwargs["task_instruction"]
        )
        kwargs.update(scene_3d=self.scene, images=images, robot_tcp=list(frame.tcp_pose),
                      gripper_width_m=frame.gripper_width_m)
        stream = getattr(client, "plan_stream", None) or getattr(client, "stream_phases", None)
        fn = stream or getattr(client, "plan", None) or client.call_with_cache
        args = _filter_vlm_kwargs(fn, kwargs)
        rec.t_vlm_req_ms = (time.perf_counter() - start) * 1000
        try:
            # Stream factories bind their queue/future to the running event loop.
            if stream or inspect.iscoroutinefunction(fn):
                result = fn(**args)
            else:
                result = await asyncio.to_thread(fn, **args)
            if inspect.isawaitable(result):
                result = await result
            if stream:
                self.handle = result
                rec.streaming_liftoff_used = True
                return await asyncio.shield(result.final_plan)
            return result
        finally:
            self.decoded_at = time.perf_counter()

    def finish_timing(self, start: float) -> None:
        rec = self.record
        done = getattr(self.handle, "decode_done_monotonic", None) or self.decoded_at or time.perf_counter()
        rec.t_vlm_done_ms = (done - start) * 1000
        if rec.t_vlm_req_ms:
            rec.vlm_client_ms = max(0., rec.t_vlm_done_ms - rec.t_vlm_req_ms)
            rec.vlm_wall_ms = rec.vlm_client_ms
        rec.t_turn_end_ms = max(rec.t_turn_end_ms, rec.t_vlm_done_ms)
        if rec.t_first_cmd_ms is not None and self.handle is not None:
            rec.streaming_decode_hidden_ms = max(0., min(
                rec.t_vlm_done_ms - rec.t_first_cmd_ms, rec.exec_wall_ms
            ))


def _bound_phase(raw, scene, phase_id, previous, speed, live_anchor=None, prev_gripper=None):
    from async_clocks import AnchorBinding, QueuedPhase, ROI_PHASES

    name = raw["name"].lower()
    g_tgt = float(raw.get("gripper", 1.0))
    grip_transition = (prev_gripper is not None) and ((g_tgt < 0.5) != (float(prev_gripper) < 0.5))
    data = dict(raw, commit_lock=name in ("grasp", "release") or grip_transition or bool(raw.get("commit_lock")),
                phase_id=phase_id)
    # #669 B2: Bind ALL pre-contact phases (approach, descend, grasp) to anchor_id (frozen once commit_guard_active)
    if name == "release" or (name not in ("approach", "descend", "grasp") and name not in ROI_PHASES):
        data.pop("anchor_binding", None)
        return QueuedPhase.from_mapping(data, prev_xyz=previous, v_nom_mps=speed)
    pose = [float(x) for x in raw["tcp_pose"]]
    key = raw.get("anchor_id")
    obj = None
    if key is not None:
        obj = next((o for o in scene if str(key) in
                    (str(o.get("id")), str(o.get("anchor_id")), o.get("label"))), None)
    else:
        obj = _nearest_visual_object(scene, pose)
        if obj:
            key = obj.get("anchor_id", obj.get("id", obj.get("label")))
    if key is not None:
        obj = obj or {}
        center = tuple(map(float, obj.get("center", pose)[:3]))
        local_off = tuple(float(x) - y for x, y in zip(pose[:3], center))
        anchor_xyz = center
        if live_anchor is not None and getattr(live_anchor, "anchor_id", None) == str(key):
            la_xyz = tuple(map(float, live_anchor.anchor_xyz[:3]))
            _la_shift = math.sqrt(sum((la_xyz[i] - center[i]) ** 2 for i in range(3)))
            if _la_shift <= 0.080:
                anchor_xyz = la_xyz
                pose[0] = la_xyz[0] + local_off[0]
                pose[1] = la_xyz[1] + local_off[1]
                pose[2] = la_xyz[2] + local_off[2]
                data["tcp_pose"] = list(pose)
        data["anchor_binding"] = AnchorBinding(
            str(key), str(obj.get("label", key)), anchor_xyz,
            local_off, tuple(pose[3:6]),
            bbox_size=tuple(obj.get("bbox_size", (0.06,) * 3)),
            z_top=float(obj.get("z_top", anchor_xyz[2])),
        )
    return QueuedPhase.from_mapping(data, prev_xyz=previous, v_nom_mps=speed)


@dataclass
class _PhaseProgress:
    phase_id: int = -1
    elapsed: float = 0.
    jaw_s: float = 0.
    stable_s: float = 0.
    stall_s: float = 0.
    touch_s: float = 0.
    mechanical_s: float = 0.
    short_stop: bool = False
    drop_s: float = 0.
    pos_settle_s: float = 0.
    unloaded_touch_s: float = 0.
    jaw_start_width: Optional[float] = None
    jaw_vertical_slack_allowed: bool = False
    init_grip_cmd: Optional[float] = None
    init_width_m: Optional[float] = None
    nonjaw_hold_s: float = 0.0
    prev_rpy: Optional[List[float]] = None

    def observe(self, cfg, dt, otg, snap, state, tcp, speed, width, prev_width,
                gw_at_grasp, empty_width, force, env=None, prev_grip_cmd=None):
        """Return a receipt status or None while motion is still in progress."""
        self.elapsed += dt
        ph = snap.active_phase
        name = ph.name.lower()
        delta = np.asarray(tcp[:3]) - snap.target_tcp[:3]
        remaining = np.linalg.norm(delta)
        slow = speed < 0.04
        closed = ph.gripper < 0.5
        _rot_err_obs = 0.0
        _rot_disp_obs = 0.0
        try:
            from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
            _rc_o = euler_xyz_to_mat(tcp[3:6])
            _rt_o = euler_xyz_to_mat(snap.target_tcp[3:6])
            _rot_err_obs = float(np.linalg.norm(rotmat_to_rotvec(_rc_o.T @ _rt_o)))
            if self.prev_rpy is not None:
                _rot_disp_obs = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(self.prev_rpy).T @ _rc_o)))
        except Exception:
            pass
        self.prev_rpy = list(tcp[3:6])
        # #825 B2: Over-limit force (>= force_limit_n), force_exceeded, non-finite force, or safety_latched
        # ALWAYS has unconditional EARLY_STOP_COLLISION priority (never overridden by push!).
        if (otg.safety_latched or not math.isfinite(force) or force >= otg.config.safety.force_limit_n
                or _get_step_attr(state, "force_exceeded", False)):
            return "EARLY_STOP_COLLISION"
        # #790 B4: Monitor empty-jaw drop whenever holding is expected or witnessed (no 6mm/4mm bypass).
        carrying = (
            ph.gripper <= 0.15
            and (not ph.commit_lock)
            and name not in ("grasp", "push", "pull", "rotate")
            and (ph.expect_holding is True or gw_at_grasp >= empty_width)
        )
        slip = carrying and (width < empty_width)
        self.drop_s = self.drop_s + dt if slip else 0.
        if cfg.enable_watchdog and self.drop_s >= 0.15:
            return "EARLY_STOP_OBJECT_DROPPED"

        _f_lim_obs = float(getattr(getattr(getattr(otg, "config", None), "safety", None), "force_limit_n", 40.0))
        _stall_contact_thresh = min(38.0, max(15.0, 0.45 * _f_lim_obs))
        if ph.commit_lock and not snap.commit_guard_active:
            _pre_settled = (remaining <= 0.025 and slow and speed * dt < 0.002 and _rot_disp_obs < 0.020 and force < _stall_contact_thresh)
            self.pos_settle_s = self.pos_settle_s + dt if _pre_settled else 0.
            if self.pos_settle_s >= 0.35:
                _g_pt = 0.015
                _g_rt = 0.25 if not closed else 0.22
                if not closed:
                    # #721 B1 + #790 B2: Enforce mandatory opening XY/Z/rot envelope whether holding or not!
                    _xy_obs = float(np.linalg.norm(delta[:2]))
                    _dz_obs = abs(float(delta[2]))
                    if _xy_obs > 0.015 or _dz_obs > float(cfg.touchdown_max_rem_m) or _rot_err_obs > _g_rt:
                        self.short_stop = True
                        return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                elif remaining > _g_pt or _rot_err_obs > _g_rt:
                    # #780 B2: Never close a misaligned or >15mm-off hand on grasp settle!
                    self.short_stop = True
                    return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                if remaining > _g_pt or _rot_err_obs > _g_rt:
                    self.short_stop = True
        if ph.commit_lock and snap.commit_guard_active:
            if self.jaw_start_width is None:
                # #874 B2: Latch pre-step width so single-tick jaw closure onto an object is measured!
                self.jaw_start_width = prev_width
                if (not closed) and remaining > 0.015:
                    self.short_stop = True
            self.jaw_s += dt
            stable = abs(width - prev_width) / dt < cfg.gripper_stall_vel_mps
            self.stable_s = self.stable_s + dt if stable else 0.
            _prior_hold_ok = bool(gw_at_grasp >= empty_width and width >= empty_width)
            settled, _ = _check_jaw_settled(
                ph.gripper, width, self.jaw_start_width, self.stable_s, cfg,
                prior_hold_ok=_prior_hold_ok, env=env,
            )
            if self.jaw_s >= cfg.gripper_min_settle_s and settled:
                _expect_hold_jaw = (ph.expect_holding is True) or (ph.expect_holding is None and name == "grasp")
                if cfg.enable_watchdog and ph.gripper <= 0.15 and _expect_hold_jaw and width < empty_width:
                    return "EARLY_STOP_EMPTY_GRASP"
                # #933 B3 + #945 B2: Enforce exact admission pose-and-contact envelope at jaw completion!
                _xy_j_obs = float(np.linalg.norm(delta[:2]))
                _dz_j_obs = abs(float(delta[2]))
                if not closed:
                    _z_lim_3c = float(cfg.touchdown_max_rem_m) if self.jaw_vertical_slack_allowed else 0.015
                    _env_ok_3c = (_xy_j_obs <= 0.015) and (_dz_j_obs <= _z_lim_3c) and (_rot_err_obs <= 0.25)
                else:
                    _env_ok_3c = (remaining <= 0.015) and (_rot_err_obs <= 0.22)
                if not _env_ok_3c:
                    self.short_stop = True
                    return "EARLY_STOP_OFF_TARGET_JAW"
                return "OK"
            if self.jaw_s >= cfg.gripper_timeout_s:
                return "EARLY_STOP_TIMEOUT"
        elif not ph.commit_lock:
            if self.init_width_m is None:
                self.init_width_m = prev_width
            if self.init_grip_cmd is None and prev_grip_cmd is not None:
                self.init_grip_cmd = float(prev_grip_cmd)
            _nj_stable = abs(width - prev_width) / dt < cfg.gripper_stall_vel_mps
            self.stable_s = self.stable_s + dt if _nj_stable else 0.
            # #825 B1: Require positive measured contact force (>=5.0N) for early descend touchdown beyond pos_tol.
            touch = (name == "descend" and closed and remaining <= cfg.touchdown_max_rem_m
                     and np.linalg.norm(delta[:2]) <= 0.03 and force >= 5.0)
            # #886 B3: Reserve MECHANICAL_STOP strictly for explicit contact actuation primitives (never free-space 'move').
            pos_tol = 0.015 if ph.speed == "fast" else (0.008 if ph.speed == "precise" else 0.012)
            mech = (name in ("push", "slide", "close", "pull", "actuate")) and (12.0 <= force < otg.config.safety.force_limit_n) and remaining <= 0.08
            self.touch_s = self.touch_s + dt if touch and speed * dt < 0.002 and _rot_disp_obs < 0.020 else 0.
            self.mechanical_s = self.mechanical_s + dt if mech and slow and _rot_disp_obs < 0.020 else 0.
            rot_tol = 0.14 if ph.speed == "fast" else 0.09
            vel_tol = 0.18 if ph.speed == "fast" else 0.10
            is_rot_phase = name in ("align", "rotate")
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _r_cur = euler_xyz_to_mat(tcp[3:6])
                _r_tgt = euler_xyz_to_mat(snap.target_tcp[3:6])
                rot_err = float(np.linalg.norm(rotmat_to_rotvec(_r_cur.T @ _r_tgt)))
            except Exception:
                rot_err = 0.0
            # #825 B1 + #875(b): Require positive measured contact force ([5.0N, _stall_contact_thresh)) for unloaded descend settle beyond pos_tol.
            unloaded_descend = (
                name == "descend" and (not closed)
                and remaining <= cfg.touchdown_max_rem_m
                and np.linalg.norm(delta[:2]) <= 0.030
                and (5.0 <= force < _stall_contact_thresh)
            )
            self.unloaded_touch_s = (
                self.unloaded_touch_s + dt if (unloaded_descend and slow and speed * dt < 0.002 and _rot_disp_obs < 0.020) else 0.
            )
            _ok_or_drop = "EARLY_STOP_OBJECT_DROPPED" if (cfg.enable_watchdog and carrying and width < empty_width) else "OK"
            _nj_jaw_ok_3c = _nonjaw_aperture_settled(
                ph.gripper, self.init_grip_cmd, width, self.init_width_m, self.stable_s, cfg,
                prior_hold_ok=bool(gw_at_grasp >= empty_width and width >= empty_width), env=env,
            )
            if self.mechanical_s >= 0.35:
                # #825 B2 + #886 B3 + #971 B2: Mechanical stop also requires settled aperture!
                if _nj_jaw_ok_3c:
                    self.short_stop = bool(name == "push" or remaining > pos_tol or _rot_err_obs > 0.25)
                    return "MECHANICAL_STOP"
                self.nonjaw_hold_s += dt
                if self.nonjaw_hold_s >= cfg.gripper_timeout_s:
                    self.short_stop = True
                    return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                return None
            if self.unloaded_touch_s >= 0.35:
                # #971 B2: Unloaded descend contact-settle requires settled aperture!
                if _nj_jaw_ok_3c:
                    self.short_stop = bool(remaining > pos_tol or rot_err > 0.25)
                    return _ok_or_drop
                self.nonjaw_hold_s += dt
                if self.nonjaw_hold_s >= cfg.gripper_timeout_s:
                    self.short_stop = True
                    return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                return None
            if _nj_jaw_ok_3c and self.elapsed >= 2 * dt and otg.is_at_target(
                snap.target_tcp, measured_tcp=tcp, pos_tol_m=pos_tol,
                rot_tol_rad=rot_tol, vel_tol_mps=vel_tol,
                symmetric_jaw=bool((not carrying) and (not (closed and gw_at_grasp >= empty_width))),
            ):
                return _ok_or_drop
            if touch and self.touch_s >= cfg.touchdown_confirm_s:
                # #971 B2: Loaded descend touch-down requires settled aperture!
                if _nj_jaw_ok_3c:
                    self.short_stop = bool(remaining > pos_tol or rot_err > rot_tol)
                    return _ok_or_drop
                self.nonjaw_hold_s += dt
                if self.nonjaw_hold_s >= cfg.gripper_timeout_s:
                    self.short_stop = True
                    return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                return None
            settled_close = (
                (not is_rot_phase) and remaining <= 0.025
                and slow and speed * dt < 0.002 and _rot_disp_obs < 0.020
            )
            self.pos_settle_s = self.pos_settle_s + dt if settled_close else 0.
            if self.pos_settle_s >= 0.35:
                _settle_pos_tol_3c = max(
                    pos_tol, 0.018 if name in ("approach", "move", "lift", "retract") else 0.015
                )
                if remaining <= _settle_pos_tol_3c and rot_err <= rot_tol:
                    if _nj_jaw_ok_3c:
                        self.short_stop = bool(remaining > pos_tol)
                        return _ok_or_drop
                    # #971 B5: TCP pose is within tolerance and only aperture is still moving ->
                    # hold guarded until aperture settles or gripper_timeout_s expires (never KINEMATIC_LIMIT)!
                    self.nonjaw_hold_s += dt
                    if self.nonjaw_hold_s >= cfg.gripper_timeout_s:
                        self.short_stop = True
                        return "EARLY_STOP_TIMEOUT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
                    return None
                # #874 B1 + #898: Free-space settle outside settle envelope or rot_tol MUST NOT complete as OK!
                self.short_stop = True
                return "EARLY_STOP_KINEMATIC_LIMIT" if cfg.enable_watchdog else "EARLY_STOP_NOT_CONVERGED"
            self.nonjaw_hold_s = 0.0
        pos_tol_fb = 0.015 if ph.speed == "fast" else (0.008 if ph.speed == "precise" else 0.012)
        rot_tol_fb = 0.14 if ph.speed == "fast" else 0.09
        _step_small = (speed * dt < 0.0018 and _rot_disp_obs < 0.020)
        _rem_stuck_thresh = (
            0.025
            if ph.commit_lock
            else max(pos_tol_fb, 0.018 if name in ("approach", "move", "lift", "retract") else 0.015)
        )
        _rot_stuck = (not ph.commit_lock) and (_rot_err_obs > rot_tol_fb)
        stuck = (
            slow and _step_small
            and not self.jaw_s and not self.touch_s and not self.unloaded_touch_s and not self.nonjaw_hold_s
            and (remaining > _rem_stuck_thresh or _rot_stuck or _get_step_attr(state, "pos_error", 0.) > cfg.tracking_err_max)
        )
        self.stall_s = self.stall_s + dt if stuck else 0.
        if cfg.enable_watchdog and self.stall_s >= cfg.stall_confirm_s:
            if force >= _stall_contact_thresh:
                # #825 B2: Sub-limit (< force_limit_n) compliant push stop within <=35mm & <=0.25 rad; ALWAYS short_stop!
                if (
                    (not otg.safety_latched)
                    and math.isfinite(force)
                    and force < otg.config.safety.force_limit_n
                    and name == "push"
                    and remaining <= 0.035
                    and _rot_err_obs <= 0.25
                ):
                    self.short_stop = True
                    return "MECHANICAL_STOP"
                return "EARLY_STOP_COLLISION"
            # #790 B3: Low-force kinematic stall beyond pos_tol NEVER silently completes as OK!
            return "EARLY_STOP_KINEMATIC_LIMIT"
        if self.elapsed >= cfg.otg_phase_timeout_s:
            return "EARLY_STOP_TIMEOUT"
        return None


class _ThreeClockEpisode:
    """The event loop owns phase transitions. Producers only publish frames, phases and ROI updates."""

    max_consecutive_queries = 3

    def __init__(self, env, perception, client, instruction, cfg, hud, channel, tools=None):
        from async_clocks import ThreeClockRuntime

        self.start = time.perf_counter()
        self.env, self.perception, self.client = env, perception, client
        self._step_caps = _inspect_env_plan_caps(env)
        self.original = self.instruction = instruction
        self.cfg, self.hud = cfg, hud
        self.dt = 1. / float(_safe_getattr(env, "control_freq", 1. / cfg.otg_dt))
        _require_horizon_if_enforced(env, cfg)
        self.floor = _resolve_calibrated_z_floor(env, cfg)
        self.explicit_finish: bool = False
        self.horizon_hit: bool = False
        self.empty = cfg.empty_grasp_width if cfg.empty_grasp_width is not None else getattr(
            env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH)
        obs = _get_planning_obs(env, render_wrist=False, render_depth=cfg.enable_active_3d)
        self.tcp = _get_robot_tcp(obs, env)
        self.width = _get_gripper_width(obs, env)
        self.grip = float(self.width > 0.04)
        self.gw_at_grasp = 0.0
        self.otg = SmoothHotSwapOTG(OTGConfig(
            v_max=cfg.otg_v_max, a_max=cfg.otg_a_max, j_max=cfg.otg_j_max,
            max_plant_lead_m=cfg.otg_max_plant_lead_m,
            safety=_build_safety_envelope(obs, env, self.floor)))
        self.otg.reset(self.tcp, initial_gripper=self.grip)
        # #703: Match streaming_v4 鈥?only run Medium-Clock ROI target shifts when enable_midflight_hotswap=True!
        roi = cfg.enable_active_3d and cfg.enable_midflight_hotswap and cfg.async_enable_medium_roi and callable(
            getattr(perception, "track_anchor_roi", None))
        self.rt = ThreeClockRuntime(
            self.tcp, otg=self.otg, perception=perception if roi else None,
            medium_hz=cfg.async_medium_hz, sam_refresh_interval_s=cfg.async_sam_refresh_s,
            slow_min_horizon_s=cfg.async_slow_min_horizon_s)
        if channel is not None:
            self.rt.override_channel = self.rt.slow_coord.override_channel = channel
        self.rt.ring_buffer.publish(obs, self.tcp, self.width)
        _av0 = obs.get("agentview_rgb") if isinstance(obs, dict) else None
        self.init_av_rgb = _av0.copy() if _av0 is not None and hasattr(_av0, "copy") else None
        self.last_target_xyz = None
        self.ctrl = self.rt.ctrl_state
        self.calls: List[_SlowCall] = []
        self.tools = _filter_tools_for_config(tools, cfg)
        self.consecutive_queries = 0
        self.queried_points_buf: List[Dict[str, Any]] = []
        self.call_limit = (min(cfg.async_max_vlm_calls, cfg.max_turns)
                           if cfg.max_turns > 0 else cfg.async_max_vlm_calls)
        self.regular_calls = 0
        self.last_completed: Optional[TurnTelemetry] = None
        self.active: Optional[_SlowCall] = None
        self.owners: Dict[int, TurnTelemetry] = {}
        self.phase_obs_epoch: Dict[int, int] = {}
        self.phase_yaw_shift: Dict[int, float] = {}
        self.grasp_yaw_delta: float = 0.0
        self.events: List[Dict[str, Any]] = []
        self.abort_times: List[float] = []
        self.progress = _PhaseProgress()
        self.pending_finish = None
        self.pending_finish_turn: Optional[int] = None
        self.superseded_jaw = None
        self.receipt = {"status": "INIT"}
        self.needs_confirmation = False
        self.watchdog_turns: set[int] = set()
        self.short_stop_turns: set[int] = set()
        self.consec_failures = 0
        self.last_phase_sig = ()
        self.repeat_sig_count = 0
        self.override = self.belief = ""
        self.speed = self.force = self.pause_ms = self.hud_s = 0.
        self.wait_since = self.min_speed = self.curve_until = None
        self.ghost_arc = self.ghost_target = self.hud_info = None
        self.guards = self.overrides = self.steps = 0
        self.gripper_epoch = 0
        self.motion_epoch = 0
        self.servo_active_s = 0.0

    @property
    def had_any_watchdog(self) -> bool:
        return bool(self.watchdog_turns)

    def ms(self):
        return (time.perf_counter() - self.start) * 1000

    def horizon(self):
        # SharedControlState caches the horizon at queue mutations. Account for
        # travel since the last mutation without creating synthetic revisions.
        snap = self.ctrl.snapshot()
        return self.ctrl._compute_horizon_s(
            snap.active_phase, snap.phase_queue, self.tcp, self.cfg.otg_v_max)

    def _select_effort(self, cruise: bool = False, override: Any = None) -> str:
        return str(self.cfg.force_effort) if self.cfg.force_effort else "low"

    def launch(self, cruise=False, override=None):
        if not override:
            if self.regular_calls >= self.call_limit:
                return
            self.regular_calls += 1
        cfg = self.cfg
        rec = TurnTelemetry(len(self.calls) + 1, reasoning_effort=self._select_effort(cruise=cruise, override=override),
                            t_obs_ms=self.ms(), lookahead_triggered=cruise and not override)
        self.active = call = _SlowCall(rec, snapshot_gripper_epoch=self.gripper_epoch, is_override=bool(override), req_tcp=list(self.tcp), obs_epoch=self.motion_epoch, obs_step_count=self.steps)
        self.calls.append(call)
        limit = cfg.async_cruise_max_tokens if cruise else cfg.max_tokens
        kwargs = dict(task_instruction=self.instruction, turn=rec.turn, step=self.steps,
                      belief=self.belief, receipt=dict(self.receipt), reasoning_effort=rec.reasoning_effort,
                      max_tokens=limit, max_tokens_override=limit if cruise else None,
                      cruise_mode=cruise, in_flight_cruise=cruise, user_intent_override=override,
                      tcp_velocity_mps=self.speed, queue_horizon_s=self.horizon())
        tools = self.tools
        if getattr(self, "total_queries", 0) >= 4 or self.consecutive_queries >= self.max_consecutive_queries:
            from prompts import build_tools
            tools = [t for t in (tools or build_tools(cfg.max_phases_per_turn))
                     if t.get("function", t).get("name") != "query_3d_point"]
        if tools is not None:
            kwargs["tools"] = tools
        kwargs["receipt"].update(
            holding_object=bool(self.gw_at_grasp >= self.empty and self.width >= self.empty),
            gripper_width_m=round(float(self.width), 4))
        if cfg.enable_proprio_stream_feed:
            _p_rows = self.rt.proprio_buffer.export_compact(
                max_samples=cfg.proprio_stream_samples,
                window_s=cfg.proprio_stream_window_s,
            )
            if _p_rows:
                kwargs["receipt"]["proprio_stream"] = _p_rows
                rec.proprio_samples_sent = len(_p_rows)
        if cfg.enable_rtc_handover and cruise:
            from streaming_otg import predict_handover_state
            _snap_rtc = self.ctrl.snapshot()
            _d_est = self.rt.delay_estimator.delay_s
            kwargs["receipt"]["rtc_handover"] = predict_handover_state(
                _snap_rtc.active_phase,
                _snap_rtc.phase_queue,
                self.tcp,
                delay_s=_d_est,
                v_nom_mps=cfg.otg_v_max,
            )
            rec.rtc_handover_used = True
            rec.rtc_pred_delay_ms = round(_d_est * 1000.0, 1)
        if self.needs_confirmation:
            kwargs["receipt"]["had_short_stop_settle"] = True
            if not self.ctrl.active_phase:
                self.needs_confirmation = False
        obs = _get_planning_obs(self.env, render_wrist=cfg.enable_active_3d,
                                render_depth=cfg.enable_active_3d)
        self.floor = _resolve_calibrated_z_floor(self.env, self.cfg)
        _sync_otg_safety_envelope(self.otg, obs, self.env, self.floor)
        _attach_ready_pose_tcp(kwargs["receipt"], obs)
        frame = self.rt.ring_buffer.publish(obs, self.tcp, self.width)
        if cfg.enable_before_after_diff and rec.turn >= 2 and self.init_av_rgb is not None and isinstance(obs, dict) and obs.get("agentview_rgb") is not None:
            try:
                from visual_perception import build_before_after_diff_crop
                _focus = self.last_target_xyz
                if _focus is None and self.calls and len(self.calls) >= 2:
                    _prev_ph = self.calls[-2].record.phases
                    if _prev_ph:
                        _focus = _prev_ph[-1].get("tcp_pose", [0, 0, 0])[:3]
                _cam_meta = (obs.get("cameras") or {}).get("third_person")
                _diff_tile = build_before_after_diff_crop(
                    self.init_av_rgb, obs["agentview_rgb"], focus_xyz=_focus, cam_meta=_cam_meta
                )
                if _diff_tile is not None:
                    kwargs["prev_key_image"] = _diff_tile
            except Exception:
                pass
        call.task = asyncio.create_task(call.produce(
            self.client, self.perception, frame, cfg, kwargs, self.start))

    def abort(self, reason):
        call, self.active = self.active, None
        if call is None:
            return
        rec = call.record
        if not call.task.done():
            latency = self.rt.slow_coord.abort_stream_now(call.handle)
            if call.handle is not None:
                self.abort_times.append(latency)
                rec.stream_aborted = True
            cancel = getattr(self.client, "abort_active_streams", None)
            if cancel:
                cancel()
            call.task.cancel()
        rec.receipt_status = reason
        rec.lookahead_cancelled = rec.lookahead_triggered
        if reason in ("STALE_MOTION_EPOCH", "STALE_GRIPPER_EPOCH"):
            self._purge_record_phases(rec)
        call.finish_timing(self.start)

    def redirect(self, instruction):
        snap = self.ctrl.snapshot()
        self.ghost_target = list(snap.target_tcp[:3])
        self.ghost_arc = self.otg.preview_arc(snap.target_tcp, dt=self.dt, speed_scale=snap.speed_scale)
        self.abort("INTENT_OVERRIDE")
        self.override = self.instruction = instruction
        setter = getattr(self.perception, 'set_task_instruction', None)
        if callable(setter):
            setter(instruction)
        elif hasattr(self.perception, 'task_instruction'):
            self.perception.task_instruction = instruction
        self.overrides += 1
        self.pending_finish = None
        self.pending_finish_turn = None
        self.receipt = {"status": "INTENT_OVERRIDE"}
        # While awaiting the splice, keep flying but never start an obsolete jaw action.
        if snap.active_phase and snap.active_phase.commit_lock and not self.progress.jaw_s:
            self.superseded_jaw = snap.active_phase.phase_id
            self.ctrl.exit_contact_commit()
        if snap.phase_queue:
            keep = [] if self.ctrl.is_contact_commit_active() else [snap.active_phase]
            self.ctrl.overwrite_plan(keep, current_tcp=self.tcp)
            if not keep:
                _cancel_env_active_plan(self.env, caps=self._step_caps)
            if snap.active_phase.phase_id == self.superseded_jaw:
                self.ctrl.exit_contact_commit()
        if snap.active_phase and self.speed > 0 and not self.ctrl.is_contact_commit_active():
            self.curve_until = math.inf
        self.launch(True, instruction)
        if self.cfg.slow_on_approach_override:
            self._slow_open_approach()

    def _slow_open_approach(self) -> None:
        """Retarget free approach to the measured pose while replacement planning runs."""
        phase = self.ctrl.snapshot().active_phase
        if (phase is None or phase.name != "approach" or phase.commit_lock
                or self.ctrl.is_contact_commit_active()
                or not (self.grip >= 0.9 and self.width >= 0.06 and self.gw_at_grasp < self.empty)):
            return
        # Preserve controller continuity and phase ownership. Remove the stale visual
        # anchor so a tracking update cannot pull this temporary target forward.
        target = replace(phase, tcp_pose=tuple(self.tcp), speed="precise",
                         anchor_binding=None, gripper=self.grip)
        _, blocked = self.ctrl.overwrite_plan([target], current_tcp=self.tcp)
        self.events.append(dict(event="SLOW_ON_CHANGE", step=self.steps,
                                blocked=blocked, tcp=list(self.tcp), at_ms=self.ms()))

    def _purge_record_phases(self, rec: TurnTelemetry) -> None:
        """Immediately remove any active/queued phases admitted by a rejected/aborted stream call."""
        snap = self.ctrl.snapshot()
        act = snap.active_phase
        q = list(snap.phase_queue)
        act_is_bad = act is not None and self.owners.get(act.phase_id) is rec
        bad_in_q = any(self.owners.get(qp.phase_id) is rec for qp in q)
        if not act_is_bad and not bad_in_q:
            return
        if act_is_bad:
            self.ctrl.overwrite_plan([], current_tcp=self.tcp, force_preempt_commit=True)
            self.otg.reset(self.tcp, initial_gripper=self.grip)
            _cancel_env_active_plan(self.env, caps=self._step_caps)
        else:
            keep = ([act] if act is not None else []) + [qp for qp in q if self.owners.get(qp.phase_id) is not rec]
            self.ctrl.overwrite_plan(keep, current_tcp=self.tcp)

    def _purge_stale_motion_phases(self) -> None:
        """#850 B3: Purge all queued phases observed before the current motion_epoch (decode-order independent!)."""
        snap = self.ctrl.snapshot()
        q = list(snap.phase_queue)
        if not q:
            return
        fresh_q = [qp for qp in q if self.phase_obs_epoch.get(qp.phase_id, -1) >= self.motion_epoch]
        if len(fresh_q) == len(q):
            return
        act = snap.active_phase
        keep = ([act] if act is not None else []) + fresh_q
        self.ctrl.overwrite_plan(keep, current_tcp=self.tcp)

    def _can_rtc_prune_candidate(self, cand: Mapping[str, Any], successor: Optional[Mapping[str, Any]], call: Any) -> bool:
        """Delegate directly to shared streaming_otg.can_rtc_prune_phase for exact batch/incremental parity (#971 B4)."""
        if not self.cfg.enable_rtc_handover or call.req_tcp is None:
            return False
        from streaming_otg import can_rtc_prune_phase
        return can_rtc_prune_phase(
            cand,
            successor,
            req_tcp=call.req_tcp,
            current_tcp=self.tcp,
            current_gripper=self.grip,
            current_speed_mps=self.speed,
            current_gripper_width_m=self.width,
            empty_grasp_width_m=self.empty,
            gripper_open_width_m=_env_open_width_m(self.cfg, self.env),
            gripper_open_tol_m=self.cfg.gripper_open_tol_m,
            expected_unloaded_width_fn=(lambda g: _env_expected_aperture_m(g, self.cfg, self.env)),
            gripper_epoch_changed=(self.gripper_epoch != call.snapshot_gripper_epoch),
            commit_guard_active=self.ctrl.is_contact_commit_active(),
        )

    def accept(self, raw, *, allow_rtc_prune: bool = True, count_streamed: bool = True):
        call = self.active
        if call is None:
            return
        if (not call.is_override) and (self.gripper_epoch > call.snapshot_gripper_epoch):
            self.abort("STALE_GRIPPER_EPOCH")
            return
        # #837 B2: Reject pre-short-stop speculative calls before admitting any streamed phase!
        if (not call.is_override) and (call.obs_epoch < self.motion_epoch):
            self.abort("STALE_MOTION_EPOCH")
            return
        rec = call.record
        if count_streamed:
            call.handled_phase_count += 1
            call.streamed_phases.append(_snapshot_raw_phase(raw))
        first = not rec.phases
        if first:
            rec.t_first_phase_ms = self.ms()
            # #962 B2: Before discarding any previously deferred staging candidate, re-validate BOTH
            # live (tcp, speed, grip, width) AND successor compatibility (no gripper/jaw transition!).
            if call.deferred_rtc_prune is not None:
                _prev_def = call.deferred_rtc_prune
                call.deferred_rtc_prune = None
                if allow_rtc_prune and self._can_rtc_prune_candidate(_prev_def, raw, call):
                    rec.rtc_prefix_pruned += 1
                else:
                    # Re-enqueue preserved staging waypoint FIRST before admitting successor raw!
                    self.accept(_prev_def, allow_rtc_prune=False, count_streamed=False)
                    if not self.active:
                        return
                    first = not rec.phases
            # Opt-in RTC SSE prefix reconciliation: buffer one prune candidate until a successor arrives
            # so a 1-phase near plan (or all-near stream) NEVER prunes its final phase into PARSE_ERROR!
            if first and allow_rtc_prune and self._can_rtc_prune_candidate(raw, None, call):
                call.deferred_rtc_prune = _snapshot_raw_phase(raw)
                return
        rec.num_phases_planned += 1
        if first:
            self.consecutive_queries = 0
        snap = self.ctrl.snapshot()
        # #678 B3 + #703: Scope live_anchor inheritance strictly to SAME scan (rec) when enable_midflight_hotswap=True!
        same_scan_anchor = (
            snap.active_anchor
            if (
                self.cfg.enable_midflight_hotswap
                and snap.active_anchor is not None
                and snap.active_phase is not None
                and self.owners.get(snap.active_phase.phase_id) is rec
            )
            else None
        )
        prev = (snap.phase_queue[-1].tcp_pose if snap.phase_queue else snap.target_tcp)
        prev_g_cmd = (
            float(snap.phase_queue[-1].gripper)
            if (not first and snap.phase_queue)
            else (
                float(snap.active_phase.gripper)
                if (not first and snap.active_phase is not None)
                else float(self.grip)
            )
        )
        # #689 B3 + #702 B2: Single anchor-offset shift + detect gripper command transitions across 0.5!
        ph_pre = _bound_phase(
            raw, call.scene, len(self.owners), self.tcp if first else prev,
            self.cfg.otg_v_max, live_anchor=same_scan_anchor, prev_gripper=prev_g_cmd,
        )
        raw_exec = dict(raw)
        if same_scan_anchor is not None and ph_pre.anchor_binding is not None:
            raw_exec["tcp_pose"] = list(ph_pre.tcp_pose)
        # #877 + #875(a): Track projected holding state across active/queued phases so queued carry phases
        # NEVER receive allow_jaw_symmetry=True before an earlier queued grasp executes!
        _h_proj_3c = bool(self.gw_at_grasp >= self.empty and self.width >= self.empty)
        if not first:
            _queued_prior = []
            if snap.active_phase is not None:
                _queued_prior.append(snap.active_phase)
            if snap.phase_queue:
                _queued_prior.extend(snap.phase_queue)
            for _qp in _queued_prior:
                _qg = float(getattr(_qp, "gripper", 1.0))
                _qexp = getattr(_qp, "expect_holding", None)
                _qname = str(getattr(_qp, "name", "")).lower()
                if _qg <= 0.15 and (_qexp is True or (_qexp is None and _qname == "grasp")):
                    _h_proj_3c = True
                elif _qg > 0.5:
                    _h_proj_3c = False
        _g_req_3c = float(raw_exec.get("gripper", self.grip))
        _pname_3c = str(raw_exec.get("name", "")).lower()
        # #890/#892: Unloaded open transit AND pre-hold grasp (not holding yet) allow 180-deg parallel-jaw
        # symmetry so descend -> grasp stays on the same branch; ONLY post-grasp held phases forbid symmetry!
        _allow_sym_3c = bool((not _h_proj_3c) and (_pname_3c != "rotate"))
        _raw_yaw_3c = (
            float(raw_exec["tcp_pose"][5])
            if isinstance(raw_exec.get("tcp_pose"), (list, tuple)) and len(raw_exec["tcp_pose"]) >= 6
            else None
        )
        if first:
            call.yaw_shift_pi = float(self.grasp_yaw_delta) if _h_proj_3c else 0.0
        _res_fn_3c = _safe_getattr(self.env, "resolve_reachable_pose", None)
        if callable(_res_fn_3c) and isinstance(raw_exec.get("tcp_pose"), (list, tuple)) and len(raw_exec["tcp_pose"]) >= 6:
            _r_pose_3c = _resolve_pose_preserving_grasp_yaw(
                _res_fn_3c,
                raw_exec["tcp_pose"],
                _g_req_3c,
                allow_jaw_symmetry=_allow_sym_3c,
                holding_now=_h_proj_3c,
                grasp_yaw_delta=call.yaw_shift_pi,
            )
            if _r_pose_3c is not None:
                raw_exec["tcp_pose"] = _r_pose_3c
            if (not _h_proj_3c) and _g_req_3c <= 0.15 and _raw_yaw_3c is not None:
                _dy_3c = _wrap_angle_pi(float(raw_exec["tcp_pose"][5]) - _raw_yaw_3c)
                call.yaw_shift_pi = math.pi if abs(abs(_dy_3c) - math.pi) < 0.35 else 0.0
            elif _h_proj_3c and (_g_req_3c > 0.5 or _pname_3c == "release"):
                call.yaw_shift_pi = 0.0
        elif isinstance(raw_exec.get("tcp_pose"), (list, tuple)) and len(raw_exec["tcp_pose"]) >= 6:
            call.yaw_shift_pi = _unwrap_parallel_jaw_phase_yaw(
                raw_exec,
                self.tcp if first else prev,
                holding_now=_h_proj_3c,
                carry_yaw_shift_pi=call.yaw_shift_pi,
            )
        live_floor = _resolve_calibrated_z_floor(self.env, self.cfg)
        self.floor = live_floor
        error = None
        if live_floor is None:
            error = "Support plane floor unavailable (uncalibrated_support_plane)"
        else:
            _clamp_phase_z(raw_exec, live_floor)
            if rec.num_phases_planned > self.cfg.max_phases_per_turn:
                error = "Phase limit exceeded"
            elif self.cfg.enable_preview:
                error, cost = _run_gateway_preview(self.env, [raw_exec], live_floor, self.cfg.max_phases_per_turn)
                rec.preview_ms += cost
        if error:
            rec.receipt_reason = error
            self.watchdog_turns.add(rec.turn)
            self.consec_failures += 1
            self.receipt = {"status": "PREVIEW_REJECTED", "reason": error}
            self.abort("PREVIEW_REJECTED")
            self._purge_record_phases(rec)
            if self.ctrl.snapshot().active_phase is None:
                _cancel_env_active_plan(self.env, caps=self._step_caps)
            return
        # Reuse the exact single-shifted anchor_binding from ph_pre with previewed/clamped tcp_pose (zero 2x shift!)
        import dataclasses as _dc
        _final_pose = tuple(float(x) for x in raw_exec["tcp_pose"][:6])
        _ab = ph_pre.anchor_binding
        if _ab is not None:
            _ab = _dc.replace(
                _ab,
                local_offset_xyz=tuple(_final_pose[i] - _ab.anchor_xyz[i] for i in range(3)),
                local_rpy=_final_pose[3:6],
            )
        ph = _dc.replace(
            ph_pre,
            tcp_pose=_final_pose,
            anchor_binding=_ab,
            plan_id=raw_exec.get("_plan_id"),
            adapter_phase_id=raw_exec.get("_phase_id"),
        )
        raw = raw_exec
        self.owners[ph.phase_id] = rec
        self.phase_obs_epoch[ph.phase_id] = int(call.obs_epoch)
        self.phase_yaw_shift[ph.phase_id] = float(call.yaw_shift_pi)
        rec.phases.append(dict(raw))
        rec.receipt_status = ""
        rec.tool = "execute_trajectory"
        opts = dict(current_tcp=self.tcp, v_nom_mps=self.cfg.otg_v_max,
                    commit_duration_s=self.cfg.async_commit_guard_s)
        if first:
            if self.cfg.enable_rtc_handover and rec.t_vlm_req_ms > 0.0 and rec.t_first_phase_ms >= rec.t_vlm_req_ms:
                self.rt.delay_estimator.update((rec.t_first_phase_ms - rec.t_vlm_req_ms) / 1000.0)
            if self.otg.safety_latched:
                self.otg.reset_safety_latch(self.tcp)
            _, frozen = self.ctrl.overwrite_plan([ph], **opts)
            if self.cfg.enable_rtc_handover and snap.active_phase is not None and not frozen and self.speed > 0.02:
                self.otg.start_rtc_blend(snap.target_tcp, blend_duration_s=self.cfg.rtc_blend_s)
                rec.rtc_blend_used = True
            rec.lookahead_used = rec.lookahead_triggered and snap.active_phase is not None
            if rec.lookahead_used:
                rec.lookahead_motion_tail_ms = self.ms() - rec.t_obs_ms
                rec.lookahead_hidden_ms = max(0., rec.t_first_phase_ms - rec.t_vlm_req_ms)
            if not snap.active_phase:
                self.curve_until = None
            if snap.active_phase and not frozen:
                old = self.owners[snap.active_phase.phase_id]
                old.receipt_status = old.receipt_status or "SUPERSEDED"
                old.t_turn_end_ms = self.ms()
                rec.midflight_hotswaps += 1
                rec.midflight_reaction_ms = self.ms() - rec.t_obs_ms
                if self.speed > 0:
                    self.curve_until = self.ms() + 1000 * self.cfg.otg_a_max / self.cfg.otg_j_max
            if frozen:
                self.events.append(dict(event="COMMIT_DEFERRED", turn=rec.turn, phase=snap.phase_name))
        else:
            self.ctrl.append_phase(ph, **opts)

    def drain(self):
        call = self.active
        if not call:
            return
        rec = call.record
        # #790 B5: Immediately reject faulted incremental stream before admitting any queued phase.
        if call.handle is not None and bool(getattr(call.handle, "faulted", False)):
            err_msg = str(getattr(call.handle, "fault_reason", "") or "Incremental stream parser faulted.")
            rec.receipt_reason = err_msg
            rec.receipt_status = "PARSE_ERROR"
            self.pending_finish = None
            self.pending_finish_turn = None
            self.watchdog_turns.add(rec.turn)
            self._purge_record_phases(rec)
            self.receipt = {"status": "PARSE_ERROR", "reason": err_msg}
            try:
                call.handle.abort(reason="stream_parser_faulted")
            except Exception:
                pass
            self.active = None
            return
        _fp_handle = getattr(call.handle, "final_plan", None) if call.handle is not None else None

        def _producer_done() -> bool:
            if _fp_handle is not None and _fp_handle.done():
                return True
            return bool(call.task is not None and call.task.done())

        # #743 B2: Check handle.final_plan.done() OR task.done() FIRST before admitting ANY buffered SSE phase!
        if not _producer_done():
            if call.handle is not None:
                queue = call.handle.phase_queue
                while not queue.empty():
                    if _producer_done():
                        break
                    event = queue.get_nowait()
                    if event is None:
                        break
                    self.accept(getattr(event, "phase", event))
                    if not self.active:
                        return
            if not _producer_done():
                return
        buffered_raw: List[Dict[str, Any]] = []
        if call.handle is not None:
            queue = call.handle.phase_queue
            while not queue.empty():
                event = queue.get_nowait()
                if event is None:
                    break
                buffered_raw.append(_snapshot_raw_phase(getattr(event, "phase", event)))
        self.rt.slow_coord.record_stream_complete()
        call.finish_timing(self.start)
        try:
            if _fp_handle is not None and _fp_handle.done():
                plan = _fp_handle.result()
            elif call.task is not None and call.task.done():
                plan = call.task.result()
            else:
                plan = None
        except Exception as exc:
            rec.receipt_reason = str(exc)
            plan = None
        if call.task is not None and not call.task.done():
            call.task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        if (not call.is_override) and (self.gripper_epoch > call.snapshot_gripper_epoch):
            self.abort("STALE_GRIPPER_EPOCH")
            return
        # #837 B2: Reject pre-short-stop speculative calls (both execute_trajectory and finish_task)!
        if (not call.is_override) and (call.obs_epoch < self.motion_epoch):
            self.abort("STALE_MOTION_EPOCH")
            return
        if plan is None or not getattr(plan, "parse_ok", True) or getattr(plan, "aborted", False):
            if getattr(plan, "aborted", False):
                rec.stream_aborted = True
                rec.lookahead_cancelled = rec.lookahead_triggered
            err_msg = rec.receipt_reason or (str(getattr(plan, "args", {}).get("error", "")) if plan is not None else "no_plan")
            rec.receipt_reason = err_msg
            rec.receipt_status = "PARSE_ERROR"
            self.pending_finish = None
            self.pending_finish_turn = None
            self.watchdog_turns.add(rec.turn)
            self._purge_record_phases(rec)
            self.receipt = {"status": rec.receipt_status, "reason": err_msg}
            self.active = None
            return
        rec.tool = plan.tool
        args = plan.args
        rec.vlm_ttft_ms = getattr(plan, "ttft_ms", 0.)
        for attr in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            setattr(rec, attr, getattr(plan, attr, 0))
        self.last_completed = rec
        rec.subgoal_summary = args.get("subgoal_summary", "")
        rec.belief = args.get("updated_belief", "")
        all_phases = list(args.get("phases", []))
        # #743 B3: Track admitted_count SEPARATELY from buffered_raw so validated buffered phases are ALWAYS admitted!
        n_admitted = len(call.streamed_phases)
        combined_streamed = list(call.streamed_phases) + buffered_raw
        n_checked = len(combined_streamed)
        if n_checked > 0:
            prefix_ok = (
                rec.tool == "execute_trajectory"
                and len(all_phases) >= n_checked
                and all(
                    _phases_equivalent(combined_streamed[i], all_phases[i])
                    for i in range(n_checked)
                )
            )
            if not prefix_ok:
                rec.receipt_status = "STREAM_PLAN_MISMATCH"
                rec.receipt_reason = (
                    f"Streamed prefix ({n_checked} phases) diverged from validated final plan "
                    f"(tool={rec.tool}, phases={len(all_phases)})."
                )
                self.watchdog_turns.add(rec.turn)
                self.pending_finish = None
                self.pending_finish_turn = None
                self._purge_record_phases(rec)
                if self.ctrl.snapshot().active_phase is None:
                    _cancel_env_active_plan(self.env, caps=self._step_caps)
                self.receipt = {"status": "STREAM_PLAN_MISMATCH", "reason": rec.receipt_reason}
                self.active = None
                return
        already_handled = min(len(all_phases), max(int(call.handled_phase_count), n_admitted, len(rec.phases)))
        rem_phases = all_phases[already_handled:]
        _batch_pruned_already = False
        if (
            self.cfg.enable_rtc_handover
            and already_handled == 0
            and not rec.phases
            and len(rem_phases) > 1
            and call.req_tcp is not None
        ):
            from streaming_otg import prune_traversed_prefix
            rem_phases, _n_pruned = prune_traversed_prefix(
                rem_phases,
                req_tcp=call.req_tcp,
                current_tcp=self.tcp,
                current_gripper=self.grip,
                current_speed_mps=self.speed,
                current_gripper_width_m=self.width,
                empty_grasp_width_m=self.empty,
                gripper_open_width_m=_env_open_width_m(self.cfg, self.env),
                gripper_open_tol_m=self.cfg.gripper_open_tol_m,
                expected_unloaded_width_fn=(lambda g: _env_expected_aperture_m(g, self.cfg, self.env)),
                gripper_epoch_changed=(self.gripper_epoch != call.snapshot_gripper_epoch),
                commit_guard_active=self.ctrl.is_contact_commit_active(),
            )
            rec.rtc_prefix_pruned += _n_pruned
            _batch_pruned_already = True
        for raw in rem_phases:
            self.accept(raw, allow_rtc_prune=(not _batch_pruned_already))
            if not self.active:
                return
        # B6: Never let a 1-phase near plan (or all-near stream) prune its final phase into PARSE_ERROR!
        if call.deferred_rtc_prune is not None and not rec.phases:
            _last_cand = call.deferred_rtc_prune
            call.deferred_rtc_prune = None
            self.accept(_last_cand, allow_rtc_prune=False, count_streamed=False)
            if not self.active:
                return
        self.active = None
        if rec.phases and len(rec.completed_phases) == len(rec.phases) and rec.turn not in self.short_stop_turns:
            self.belief = rec.belief or self.belief
        if rec.tool == "finish_task":
            status = str(args.get("status", "")).lower()
            if status in ("success", "failure", "unrecoverable"):
                # #689 B4 + #780 B4: Reject cruise finish_task whenever motion stepped or active phases remain after observation!
                if call.obs_epoch < self.motion_epoch or call.obs_step_count != self.steps or self.ctrl.active_phase is not None:
                    rec.receipt_status = "STALE_PRE_STOP_FINISH"
                    rec.receipt_reason = "Observation predated actuator motion; requesting fresh post-motion verification."
                    self.receipt = {"status": "STALE_PRE_STOP_FINISH", "reason": rec.receipt_reason}
                    return
                self.pending_finish = status, args.get("reason", "")
                self.explicit_finish = True
                rec.receipt_status = "FINISH_TASK"
                self.ctrl.overwrite_plan([], current_tcp=self.tcp)
                self.abort("FINISH_TASK")
                return
        if rec.tool == "query_3d_point":
            if not self.cfg.enable_active_3d:
                rec.receipt_status = "QUERY_ERROR"
                self.receipt = {
                    "status": "QUERY_ERROR",
                    "reason": "query_3d_point is disabled when enable_active_3d=False (RGB-only ablation).",
                }
                return
            if getattr(self, "total_queries", 0) >= 4:
                rec.receipt_status = "QUERY_LIMIT_REACHED"
                self.receipt = {
                    "status": "QUERY_LIMIT_REACHED",
                    "reason": "query_3d_point cap (4/episode) reached; emit execute_trajectory directly.",
                }
                return
            self.consecutive_queries += 1
            self.total_queries = getattr(self, "total_queries", 0) + 1
            if self.total_queries <= 4 and self.regular_calls > 0:
                self.regular_calls -= 1
            frame_q = self.rt.ring_buffer.latest()
            q_rec, live_z_q = _execute_query_3d_point(
                self.perception,
                args,
                self.env,
                self.cfg,
                self.queried_points_buf,
                self.consecutive_queries,
                obs=(frame_q.obs if frame_q is not None else None),
            )
            if live_z_q is not None:
                self.floor = live_z_q
            rec.receipt_status = str(q_rec["status"])
            if rec.receipt_status != "QUERY_OK":
                rec.receipt_reason = str(q_rec.get("reason", ""))
            self.receipt = q_rec
            return
        if not rec.phases:
            rec.receipt_status = "PARSE_ERROR"
            self.receipt = {"status": rec.receipt_status}
        elif (
            (args.get("end_after_macro") is True)
            and (rec.turn not in self.watchdog_turns)
            and str(rec.phases[-1].get("name", "")).lower() != "release"
        ):
            self.pending_finish = "end_after_macro", "Final macro completed cleanly."
            self.pending_finish_turn = rec.turn

    def update_guard(self):
        ph = self.ctrl.active_phase
        if not ph:
            return
        if self.progress.phase_id != ph.phase_id:
            # #850 B2: Preserve cumulative empty-jaw drop_s across consecutive closed-carry phases!
            _carry_drop_s = (
                self.progress.drop_s
                if (ph.gripper <= 0.15 and (not ph.commit_lock) and ph.name.lower() not in ("grasp", "push", "pull", "rotate"))
                else 0.0
            )
            self.progress = _PhaseProgress(ph.phase_id, drop_s=_carry_drop_s, init_grip_cmd=float(self.grip), init_width_m=float(self.width))
        if not ph.commit_lock:
            return
        # Queue activation arms a provisional lock. Keep the previous grip
        # during travel, then freeze the contact prefix until measured settle.
        _holding_3c = bool(self.gw_at_grasp >= self.empty and self.width >= self.empty)
        _rel_contact_3c = bool(self.progress.pos_settle_s >= 0.25 or self.force >= 8.0)
        _arr_3c, _rem_3c, _xy_3c, _rot_tol_3c = _check_gripper_tcp_arrived(
            self.otg,
            self.ctrl.target_tcp,
            self.tcp,
            ph.gripper,
            self.cfg.touchdown_max_rem_m,
            symmetric_jaw=bool(not _holding_3c),
            vertical_slack_allowed=_rel_contact_3c,
        )
        if _arr_3c and ph.gripper > 0.5 and _rem_3c > 0.015:
            self.progress.short_stop = True
        _settle_ok_3c = self.progress.pos_settle_s >= 0.35
        if _settle_ok_3c:
            _dz_3c = abs(float(self.tcp[2]) - float(self.ctrl.target_tcp[2]))
            _rot_err_3c = 0.0
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _rot_err_3c = float(np.linalg.norm(rotmat_to_rotvec(
                    euler_xyz_to_mat(self.tcp[3:6]).T @ euler_xyz_to_mat(self.ctrl.target_tcp[3:6])
                )))
            except Exception:
                pass
            if ph.gripper > 0.5:
                _settle_ok_3c = (_xy_3c <= 0.015) and (_dz_3c <= float(self.cfg.touchdown_max_rem_m)) and (_rot_err_3c <= _rot_tol_3c)
            else:
                # #780 B2: Closing grasp requires measured <=15mm pos AND <=0.22 rad rot!
                _settle_ok_3c = (_rem_3c <= 0.015) and (_rot_err_3c <= _rot_tol_3c)
        arrived = bool(_arr_3c or _settle_ok_3c)
        if ph.phase_id == self.superseded_jaw or (not arrived and not self.progress.jaw_s):
            if self.ctrl.snapshot().commit_guard_active:
                self.ctrl.exit_contact_commit()
        elif (not self.progress.jaw_s or
              self.ctrl.snapshot().commit_guard_until_s <= time.perf_counter() + self.dt):
            self.ctrl.enter_contact_commit(duration_s=self.cfg.async_commit_guard_s)
            if not self.progress.jaw_s:
                self.progress.jaw_vertical_slack_allowed = bool(_rel_contact_3c)
                self.guards += 1

    def finish_phase(self, rec, ph, status):
        if ph.commit_lock:
            self.ctrl.exit_contact_commit()
        rec.t_turn_end_ms = self.ms()
        if status in ("OK", "MECHANICAL_STOP"):
            if self.progress.short_stop:
                self.needs_confirmation = True
                self.motion_epoch += 1
                self.short_stop_turns.add(rec.turn)
                # #837 B2 + #850 B3: Cancel any in-flight pre-short-stop call AND purge all queued phases
                # observed before self.motion_epoch (independent of whether decoding finished earlier!).
                if self.active is not None and (not self.active.is_override) and (self.active.obs_epoch < self.motion_epoch):
                    self.abort("STALE_MOTION_EPOCH")
                self._purge_stale_motion_phases()
            rec.completed_phases.append(ph.name)
            if ph.commit_lock or ((ph.gripper < 0.5) != (self.grip < 0.5)):
                _ph_name_l = ph.name.lower()
                _is_grasp_latch = (
                    ph.gripper <= 0.15
                    and (ph.expect_holding is True or (ph.expect_holding is None and _ph_name_l == "grasp"))
                )
                if ph.gripper > 0.5:
                    self.gw_at_grasp = 0.
                    self.grasp_yaw_delta = 0.0
                elif _is_grasp_latch:
                    self.gw_at_grasp = self.width
                    self.grasp_yaw_delta = float(self.phase_yaw_shift.get(ph.phase_id, 0.0))
                self.gripper_epoch += 1
                if self.active is not None:
                    if rec is self.active.record:
                        self.active.snapshot_gripper_epoch = self.gripper_epoch
                    elif (not self.active.is_override) and (self.active.snapshot_gripper_epoch < self.gripper_epoch):
                        self.abort("STALE_GRIPPER_EPOCH")
            self.receipt = dict(status="OK", completed_phases=list(rec.completed_phases))
            if status == "MECHANICAL_STOP":
                self.receipt["mechanical_stop"] = True
            if rec.turn in self.short_stop_turns:
                self.receipt["had_short_stop_settle"] = True
            self.ctrl.pop_next_phase(current_tcp=self.tcp, v_nom_mps=self.cfg.otg_v_max,
                                     commit_duration_s=self.cfg.async_commit_guard_s)
            if self.progress.short_stop and self.ctrl.snapshot().active_phase is None:
                _cancel_env_active_plan(self.env, caps=self._step_caps)
            if len(rec.completed_phases) == len(rec.phases) and not rec.receipt_status:
                rec.receipt_status = "OK"
                if rec.turn not in self.short_stop_turns:
                    self.belief = rec.belief or self.belief
                self.consec_failures = 0
                sig = tuple(rec.completed_phases)
                if sig and sig == self.last_phase_sig:
                    self.repeat_sig_count += 1
                else:
                    self.last_phase_sig = sig
                    self.repeat_sig_count = 0
            return
        self.pending_finish = self.curve_until = None
        self.pending_finish_turn = None
        self.watchdog_turns.add(rec.turn)
        self.consec_failures += 1
        self.abort("WATCHDOG_ABORT")
        rec.aborted_phase = ph.name
        rec.receipt_status = status
        self.receipt = dict(
            status=status, aborted_phase=ph.name,
            completed_phases=list(rec.completed_phases),
            tcp_pose_at_abort=[round(float(v), 4) for v in self.tcp],
            failed_target_tcp=[round(float(v), 4) for v in ph.tcp_pose],
            peak_force_n=round(float(self.force), 2),
        )
        self.events.append(dict(event=status, turn=rec.turn, phase=ph.name, wall_ms=self.ms()))
        self.ctrl.overwrite_plan([], force_preempt_commit=True)
        _cancel_env_active_plan(self.env, caps=self._step_caps)
        self.otg.reset(self.tcp, initial_gripper=self.grip)
        self.force = 0.
        if self.grip > 0.5 or self.width < self.empty:
            self.gw_at_grasp = 0.
            self.grasp_yaw_delta = 0.0
        self.launch()

    def render(self, obs, snap, rec, hud_state):
        t = time.perf_counter()
        metrics = self.rt.telemetry_snapshot()
        anchor = snap.active_anchor
        # Streaming phases can start before the call reports latency and usage.
        timing = rec if rec.vlm_wall_ms else (self.last_completed or rec)
        usage = rec if rec.prompt_tokens else (self.last_completed or rec)
        hud_state.__dict__.update(
            perception_ms=rec.perception_ms, preview_ms=rec.preview_ms,
            vlm_wall_ms=timing.vlm_wall_ms, vlm_ttft_ms=timing.vlm_ttft_ms,
            lookahead_hidden_ms=rec.lookahead_hidden_ms, visible_pause_ms=rec.visible_pause_ms,
            prompt_tokens=usage.prompt_tokens, cached_tokens=usage.cached_tokens,
            subgoal_summary=rec.subgoal_summary or self.instruction,
            belief_board=self.belief or rec.belief, last_receipt=dict(self.receipt),
            reasoning_effort=rec.reasoning_effort, gateway_level="ok",
            gateway_detail=f"Rev #{snap.revision} | {len(rec.completed_phases)}/{max(1, len(rec.phases))} phases",
            async_3clock_mode=True, fast_hz=metrics.fast_hz, medium_hz=metrics.medium_hz,
            slow_hz=metrics.slow_hz, slow_status="STREAMING" if self.active else "IDLE",
            vlm_thinking=bool(self.active), queue_revision=snap.revision,
            queue_horizon_s=self.horizon(), v_tcp_mps=self.speed, min_turn_speed_mps=self.min_speed,
            commit_guard_active=metrics.commit_guard_active, active_anchor_id=anchor.anchor_id if anchor else "",
            anchor_locked=bool(anchor), anchor_roi_ms=metrics.roi_track_ms,
            intent_override_text=self.override, intent_override_active=bool(self.override),
            stream_abort_ms=metrics.stream_abort_ms, inter_turn_pause_ms=self.pause_ms,
            ghost_arc_3d=self.ghost_arc, ghost_target_3d=self.ghost_target,
            locked_target_3d=list(snap.target_tcp[:3]), robot_tcp=self.tcp,
            gripper_width_m=self.width, phases=rec.phases, completed_phases=list(rec.completed_phases),
            otg_arc_3d=self.otg.preview_arc(snap.target_tcp, dt=self.dt, speed_scale=snap.speed_scale),
            sim_step=self.steps, elapsed_wall_s=max(0.0, (t - self.start) - self.hud_s), gateway_status=snap.phase_name)
        self.hud.add_frame(*_extract_camera_views(obs), hud_state,
                           project_fn=_safe_getattr(self.env, "project_3d_to_agentview", None))
        self.hud_s += time.perf_counter() - t

    async def step(self, callback):
        t_servo_0 = time.perf_counter()
        hud_before = self.hud_s
        snap = self.ctrl.snapshot()
        ph = snap.active_phase
        rec = self.owners[ph.phase_id]
        progress = self.progress
        hud_state = HUDState(task_instruction=self.instruction, turn=rec.turn,
                             active_phase_idx=len(rec.completed_phases))
        if callback:
            args = dict(env=self.env, phase=rec.phases[len(rec.completed_phases)],
                        phase_idx=len(rec.completed_phases), step_i=round(progress.elapsed/self.dt),
                        n_steps=math.ceil(ph.estimated_duration_s/self.dt), turn=rec.turn,
                        hud=self.hud, hud_state=hud_state, sim_step=self.steps)
            result = callback(**_filter_vlm_kwargs(callback, args))
            if inspect.isawaitable(result):
                await result
        _safety = getattr(getattr(self.otg, "cfg", None), "safety", None)
        _raw_zs = _safe_getattr(self.env, "z_table_safe", None)
        try:
            _zs_ok = (_raw_zs is not None) and math.isfinite(float(_raw_zs))
        except Exception:
            _zs_ok = False
        _cal_ok = (
            _safe_getattr(self.env, "support_plane_valid", False) is True
            and _zs_ok
            and (_safety is not None and getattr(_safety, "support_plane_valid", False) is True)
            and math.isfinite(float(_safety.z_min))
        )
        if not _cal_ok:
            self.finish_phase(rec, ph, "EARLY_STOP_UNCALIBRATED")
            self.servo_active_s += max(0.0, (time.perf_counter() - t_servo_0) - (self.hud_s - hud_before))
            await asyncio.sleep(0)
            return
        if _is_horizon_exhausted(self.env, self.steps, self.cfg):
            self.horizon_hit = True
            self.ctrl.overwrite_plan([], current_tcp=self.tcp)
            _cancel_env_active_plan(self.env, caps=self._step_caps)
            self.abort("HORIZON_REACHED")
            rec.receipt_status = "EARLY_STOP_HORIZON"
            rec.aborted_phase = ph.name
            self.servo_active_s += max(0.0, (time.perf_counter() - t_servo_0) - (self.hud_s - hud_before))
            await asyncio.sleep(0)
            return
        cmd, grip = self.otg.step_shared_state(self.ctrl, current_tcp=self.tcp, dt=self.dt,
                                               cur_force_n=self.force, z_min=self.floor)
        prev_grip_step = self.grip
        if ph.phase_id != self.superseded_jaw and (not ph.commit_lock or snap.commit_guard_active):
            self.grip = grip
        if rec.t_first_cmd_ms is None:
            rec.t_first_cmd_ms = self.ms()
            rec.ttfa_ms = max(0., rec.t_first_cmd_ms - rec.t_vlm_req_ms)
            rec.otg_servo_used = True
        try:
            state = _call_step_controller(
                self.env, cmd, self.grip,
                plan_id=ph.plan_id, phase_id=ph.adapter_phase_id, caps=self._step_caps,
            )
        except ValueError as exc:
            # #870: Fail-closed safety-veto recovery (never execute rejected cmd; stop & force re-observation!).
            self.grip = prev_grip_step
            rec.receipt_reason = str(exc)
            self.finish_phase(rec, ph, "EARLY_STOP_COLLISION")
            self.receipt["reason"] = str(exc)
            self.servo_active_s += max(0.0, (time.perf_counter() - t_servo_0) - (self.hud_s - hud_before))
            await asyncio.sleep(0)
            return
        self.steps += 1
        rec.sim_steps += 1
        self.force = float(_get_step_attr(state, "max_contact_force_n", 0.))
        prev, prev_w = self.tcp, self.width
        pose = _get_step_attr(state, "tcp_pose", None)
        width = _get_step_attr(state, "gripper_width_m", None)
        self.tcp = _get_robot_tcp({"robot_tcp": pose}, self.env)
        self.width = float(width) if width is not None else _get_gripper_width(None, self.env)
        self.speed = float(np.linalg.norm(np.subtract(self.tcp[:3], prev[:3]))) / self.dt
        roi_stride = max(8, int(round((1.0 / self.dt) / min(max(self.cfg.async_medium_hz, 1.0), 3.0))))
        need_roi = bool(self.cfg.enable_active_3d and self.cfg.enable_midflight_hotswap and self.cfg.async_enable_medium_roi
                        and snap.active_anchor is not None
                        and ph.name in ("approach", "move", "transit", "carry")
                        and (self.steps % roi_stride == 0 or self.steps <= 2))
        hud_stride = max(1, int(getattr(self.cfg, "hud_record_stride", 1)))
        need_hud = bool(self.hud is not None and (self.steps % hud_stride == 0 or self.steps <= 2))
        if need_roi:
            obs = _get_planning_obs(self.env, render_wrist=need_hud, render_depth=True)
        elif need_hud:
            t_hud_obs = time.perf_counter()
            obs = _get_fast_hud_obs(self.env)
            self.hud_s += time.perf_counter() - t_hud_obs
        else:
            obs = None
        self.rt.record_fast_tick(self.tcp, self.width, obs=(obs if need_roi else None), dt_s=self.dt, force_n=self.force, phase_name=ph.name)
        rec.exec_wall_ms = self.ms() - rec.t_first_cmd_ms
        if self.curve_until is not None and not snap.commit_guard_active:
            self.min_speed = self.speed if self.min_speed is None else min(self.min_speed, self.speed)
            if self.ms() >= self.curve_until:
                self.curve_until = None
        status = progress.observe(self.cfg, self.dt, self.otg, snap, state, self.tcp, self.speed,
                                  self.width, prev_w, self.gw_at_grasp, self.empty, self.force,
                                  env=self.env, prev_grip_cmd=self.grip)
        if need_hud:
            self.render(obs, snap, rec, hud_state)
        if status:
            self.finish_phase(rec, ph, status)
        elif ph.phase_id == self.superseded_jaw and self.otg.is_at_target(snap.target_tcp, measured_tcp=self.tcp):
            # An override arrived during approach. Never initiate obsolete contact.
            self.ctrl.pop_next_phase(current_tcp=self.tcp)
            rec.t_turn_end_ms = self.ms()
            rec.receipt_status = rec.receipt_status or "SUPERSEDED"
        self.servo_active_s += max(0.0, (time.perf_counter() - t_servo_0) - (self.hud_s - hud_before))
        await asyncio.sleep(0)

    def poll_override(self, callback):
        if callback and self.ctrl.active_phase:
            info = self.rt.telemetry_snapshot().to_dict()
            info.update(tcp_pose=self.tcp.copy(), robot_tcp=self.tcp.copy(), sim_step=self.steps,
                        turn=self.owners[self.ctrl.active_phase.phase_id].turn,
                        target_tcp=self.ctrl.target_tcp, dt_s=self.dt, step_count=self.steps,
                        step=self.steps, elapsed_s=self.ms()/1000, phase_name=self.ctrl.phase_name,
                        gripper_width_m=self.width, queue_horizon_s=self.horizon(),
                        stream_active=bool(self.active), active_instruction=self.instruction,
                        intent_overrides=self.overrides,
                        holding=bool(self.gw_at_grasp >= self.empty and self.width >= self.empty),
                        tcp_pos=[float(v) for v in self.tcp[:3]],
                        completed_phases=sum(len(c.record.completed_phases) for c in self.calls))
            text = callback(info)
            if text:
                self.rt.override_channel.inject_override(text)
        event = self.rt.override_channel.poll_latest()
        if event and event.instruction:
            self.redirect(event.instruction)

    def account_wait(self):
        if self.wait_since is not None:
            delay = self.ms() - self.wait_since
            rec = self.calls[-1].record
            if rec.sim_steps:
                rec.streaming_queue_wait_ms += delay
            else:
                if len(self.calls) >= 2:
                    self.pause_ms += delay
                rec.visible_pause_ms += delay
            self.wait_since = None

    async def run(self, disturbance, override):
        cfg = self.cfg
        try:
            self.rt.start_medium_clock()
            self.launch()
            while (self.ms() / 1000.0 - self.hud_s) < cfg.async_max_episode_s:
                self.update_guard()
                self.poll_override(override)
                # #768 B6: Evaluate unified end_after_macro safety identically before AND after drain()!
                if (not self.ctrl.active_phase and self.pending_finish
                        and not self.rt.override_channel.has_pending()
                        and (not self.active or not self.active.is_override)):
                    _holding_pre = bool(self.gw_at_grasp >= self.empty and self.width >= self.empty)
                    _pf_rec_pre = next((c.record for c in reversed(self.calls) if c.record.turn == self.pending_finish_turn), None)
                    _pf_phases_pre = (_pf_rec_pre.completed_phases if _pf_rec_pre and _pf_rec_pre.completed_phases else (_pf_rec_pre.phases if _pf_rec_pre else []))
                    _pf_pre_ok = (
                        self.pending_finish[0] in ("success", "failure", "unrecoverable")
                        or (
                            (not self.needs_confirmation)
                            and (self.pending_finish_turn not in self.watchdog_turns)
                            and _can_honor_end_after_macro(_holding_pre, _pf_phases_pre)
                        )
                    )
                    if _pf_pre_ok:
                        if self.active:
                            self.abort("MACRO_COMPLETE")
                        return self.pending_finish
                    self.pending_finish = None
                    self.pending_finish_turn = None
                self.drain()
                if self.explicit_finish and self.pending_finish:
                    if self.active:
                        self.abort("FINISH_TASK")
                    self.ctrl.overwrite_plan([], current_tcp=self.tcp)
                    return self.pending_finish
                # #780 B5: Reconcile completed pending_finish after drain() BEFORE horizon check for decode-order parity!
                if (not self.ctrl.active_phase and self.pending_finish
                        and not self.rt.override_channel.has_pending()
                        and (not self.active or not self.active.is_override)):
                    _holding_mid = bool(self.gw_at_grasp >= self.empty and self.width >= self.empty)
                    _pf_rec_mid = next((c.record for c in reversed(self.calls) if c.record.turn == self.pending_finish_turn), None)
                    _pf_phases_mid = (_pf_rec_mid.completed_phases if _pf_rec_mid and _pf_rec_mid.completed_phases else (_pf_rec_mid.phases if _pf_rec_mid else []))
                    _pf_mid_ok = (
                        self.pending_finish[0] in ("success", "failure", "unrecoverable")
                        or (
                            (not self.needs_confirmation)
                            and (self.pending_finish_turn not in self.watchdog_turns)
                            and _can_honor_end_after_macro(_holding_mid, _pf_phases_mid)
                        )
                    )
                    if _pf_mid_ok:
                        if self.active:
                            self.abort("MACRO_COMPLETE")
                        return self.pending_finish
                    self.pending_finish = None
                    self.pending_finish_turn = None
                if self.horizon_hit or _is_horizon_exhausted(self.env, self.steps, cfg):
                    if self.active:
                        self.abort("HORIZON_REACHED")
                    self.ctrl.overwrite_plan([], current_tcp=self.tcp)
                    return "horizon_reached", "Episode action-step horizon reached."
                if not self.ctrl.active_phase:
                    if not self.active:
                        if self.rt.override_channel.has_pending():
                            continue
                        if self.pending_finish:
                            _holding_end_3c = bool(self.gw_at_grasp >= self.empty and self.width >= self.empty)
                            _pf_rec_post = next((c.record for c in reversed(self.calls) if c.record.turn == self.pending_finish_turn), None)
                            _pf_phases_post = (_pf_rec_post.completed_phases if _pf_rec_post and _pf_rec_post.completed_phases else (_pf_rec_post.phases if _pf_rec_post else []))
                            _pf_clean = (
                                (not self.needs_confirmation)
                                and (self.pending_finish_turn not in self.watchdog_turns)
                                and _can_honor_end_after_macro(_holding_end_3c, _pf_phases_post)
                            )
                            if _pf_clean or self.pending_finish[0] in ("success", "failure", "unrecoverable"):
                                return self.pending_finish
                            self.pending_finish = None
                            self.pending_finish_turn = None
                        if self.regular_calls >= self.call_limit:
                            return "max_vlm_calls", "Slow clock call budget reached."
                        self.launch()
                    if self.steps and self.wait_since is None:
                        self.wait_since = self.ms()
                    await asyncio.sleep(min(0.002, self.dt))
                    continue
                self.account_wait()
                if self.progress.phase_id != self.ctrl.active_phase.phase_id:
                    self.update_guard()
                snap_cur = self.ctrl.snapshot()
                has_pending_commit = bool(
                    (snap_cur.active_phase and snap_cur.active_phase.commit_lock)
                    or any(qp.commit_lock for qp in snap_cur.phase_queue)
                )
                # drain keeps the call active until decoding finishes and publishes
                # pending_finish before another plan can be requested.
                last_rec = self.calls[-1].record if self.calls else None
                last_failed = bool(last_rec and last_rec.receipt_status in ("PARSE_ERROR", "PREVIEW_REJECTED"))
                replenish_ready = (not last_failed) or ((self.ms() - last_rec.t_obs_ms) >= 1500.0)
                if (not self.active and not self.pending_finish and not self.needs_confirmation
                        and cfg.async_enable_cruise_prefetch
                        and not has_pending_commit
                        and replenish_ready
                        and self.owners[self.ctrl.active_phase.phase_id].sim_steps
                        and (self.rt.slow_coord.should_replenish()
                             or self.horizon() < self.rt.slow_coord.min_horizon_s)):
                    self.launch(True)
                await self.step(disturbance)
            return "timeout", "Episode wall time limit reached."
        finally:
            self.account_wait()
            self.abort("EPISODE_ENDED")
            await self.rt.stop()
            await asyncio.gather(*(c.task for c in self.calls), return_exceptions=True)
            if self.hud is not None and cfg.close_hud:
                t = time.perf_counter()
                self.hud_info = self.hud.close()
                self.hud_s += time.perf_counter() - t

    def result(self, status, reason):
        wall = self.ms()/1000
        records = [c.record for c in self.calls]
        for c in self.calls:
            c.finish_timing(self.start)
        med = self.rt.medium_servo
        summary = self.rt.telemetry_snapshot().to_dict()
        summary["queue_horizon_s"] = self.horizon()
        hits = sum(r.lookahead_used for r in records)
        perception_mode, sim_oracle_allowed = _resolve_episode_provenance(
            self.env, self.perception, self.cfg.enable_active_3d
        )
        return EpisodeResult(
            task_instruction=self.original, config=asdict(self.cfg), turns=[r.to_dict() for r in records],
            events=self.events, agent_declared_success=status in ("success", "end_after_macro"),
            finish_status=status, finish_reason=reason, total_sim_steps=self.steps, total_turns=len(records),
            total_wall_s=wall, policy_wall_s=wall-self.hud_s, hud_overhead_s=self.hud_s,
            sim_motion_s=self.steps*self.dt, hud_info=self.hud_info,
            perception_mode=perception_mode, sim_oracle_allowed=sim_oracle_allowed,
            **_turn_stats(records, hits),
            low_tier_turns=sum(r.reasoning_effort == "low" for r in records),
            high_tier_turns=sum(r.reasoning_effort in ("medium", "high") for r in records),
            minimal_tier_turns=sum(r.reasoning_effort == "minimal" for r in records),
            preview_rejections=sum(r.receipt_status == "PREVIEW_REJECTED" for r in records),
            watchdog_empty_grasp_count=sum(r.receipt_status in (
                "EARLY_STOP_EMPTY_GRASP", "EARLY_STOP_OBJECT_DROPPED") for r in records),
            watchdog_collision_count=sum(r.receipt_status == "EARLY_STOP_COLLISION" for r in records),
            lookahead_triggers=sum(r.lookahead_triggered for r in records),
            lookahead_hits=hits,
            lookahead_cancels=sum(r.lookahead_cancelled for r in records),
            streaming_liftoff_turns=sum(r.streaming_liftoff_used for r in records),
            stream_abort_count=len(self.abort_times),
            total_midflight_hotswaps=sum(r.midflight_hotswaps for r in records),
            async_3clock_mode=True, fast_hz_avg=round(self.steps / max(self.servo_active_s, 1e-6), 2),
            medium_hz_avg=med.rate_meter.total_ticks/wall if med else 0.,
            slow_calls=len(records), queue_revisions=self.ctrl.revision,
            roi_anchor_updates=med.updates_applied if med else 0,
            commit_guard_activations=self.guards, intent_overrides=self.overrides,
            stream_abort_ms_list=self.abort_times, inter_turn_pause_ms_total=self.pause_ms,
            min_turn_speed_mps=self.min_speed, vlm_http_protocol=getattr(self.client, "http_protocol", ""),
            three_clock_summary=summary)


async def run_episode_async_3clock(
    env: Any,
    perception: Any,
    vlm_client: Any,
    task_instruction: str,
    config: Optional[HarnessConfig] = None,
    hud: Optional[Any] = None,
    *,
    disturbance_callback: Optional[Callable[..., Any]] = None,
    intent_override_channel: Optional[Any] = None,
    intent_override_callback: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> EpisodeTelemetry:
    """Run concurrent ROI tracking and planning against one persistent motion controller."""
    episode = _ThreeClockEpisode(env, perception, vlm_client, task_instruction,
                                 config or HarnessConfig(enable_async_3clock=True), hud,
                                 intent_override_channel, tools)
    status, reason = await episode.run(disturbance_callback, intent_override_callback)
    return episode.result(status, reason)
