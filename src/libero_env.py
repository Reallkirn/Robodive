"""LIBERO 7-DoF Franka Panda Environment Adapter & Admission Gateway (Skydive-RUA v3 · Real2Real).

Real-Robot Deployable Design (`allow_sim_oracle: bool = False` by default):
- When `allow_sim_oracle=False` (default):
  - ZERO simulator object/fixture/site/joint oracle access (`get_scene_entities()` raises `PermissionError`).
  - Uses ONLY real-robot sensors & URDF kinematics:
    1. Calibrated RGB-D cameras (`agentview` 640x480 RGB+Depth + `wrist` 512x512 RGB+Depth, `K`, `T_frame_cam`)
    2. Robot proprioception (`robot_qpos`, `robot_tcp`, `gripper_width_m`, external arm contact wrench)
    3. Franka Panda URDF self-kinematics (known table plane `z=0.000m`, FK, scratch-`MjData` arm-only IK preview)
- Unified Coordinate Frame (`robot_base`, tabletop `z = 0.000m`):
  - `+X`: forward from robot base `[0.10, 0.96]m`, `+Y`: left `[-0.58, 0.58]m`, `+Z`: up from table.
  - Orientation `[roll, pitch, yaw]` (rad): scipy `"xyz"` Euler of `R_eef = ee_ori_mat @ Rz(+90 deg)`.
    Nominal top-down `[3.1416, 0.0, 0.0]` (fingers open along `Y` at `yaw=0`, along `X` at `yaw=pi/2`).
  - Normalized gripper: `1.0` = open (`~0.0795m`), `0.0` = closed (`EMPTY_GRASP_WIDTH = 0.0030m`).
- Fast Real-Robot Reflex Profile (v3):
  - Safe Franka Cartesian speeds (`fast=0.026m/step`, `normal=0.017m/step`, `precise=0.009m/step`),
    minimal mid-air settle (`1` tick on `fast`, `2` on `normal`, `4` on `precise`), and `10`-tick gripper dwell,
    cutting pick-and-place execution from ~5.3s down to ~1.7-2.2s!
"""
from __future__ import annotations

import math
import os
import pathlib
import re
import sys
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Ensure PyTorch 2.6+ can load official LIBERO numpy-pickled init_states cleanly
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))

_LIBERO_REPO_ENV = os.getenv("LIBERO_REPO", "")
if _LIBERO_REPO_ENV and os.path.isdir(_LIBERO_REPO_ENV) and _LIBERO_REPO_ENV not in sys.path:
    sys.path.insert(0, _LIBERO_REPO_ENV)

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
    get_real_depth_map,
)

try:
    from fast_controller import (
        FastReflexController,
        disable_step_observables,
        optimize_offscreen_render,
    )
except ImportError:
    try:
        from src.fast_controller import (
            FastReflexController,
            disable_step_observables,
            optimize_offscreen_render,
        )
    except ImportError:
        FastReflexController = None  # type: ignore[assignment]
        disable_step_observables = None  # type: ignore[assignment]
        optimize_offscreen_render = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Calibrated Constants (Franka Panda URDF & Tabletop Workspace)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
OFFICIAL_LIBERO_SUITE_HORIZONS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
DEFAULT_LIBERO_HORIZON: int = 600
DEFAULT_TOP_DOWN_RPY = (math.pi, 0.0, 0.0)
Z_TABLE_SAFE = 0.015
EMPTY_GRASP_WIDTH = 0.0030
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0795

SHOULDER_POS_BASE = np.array([0.0, 0.0, 0.333], dtype=np.float64)
MAX_ARM_REACH_M = 0.96
MIN_BASE_RADIUS_M = 0.14
WORKSPACE_X_BOUNDS = (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
WORKSPACE_Y_BOUNDS = (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
WORKSPACE_Z_MAX = float(SHOULDER_POS_BASE[2] + MAX_ARM_REACH_M)

_RZ_P90 = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


@dataclass
class ControllerStepState:
    """Pure hardware-equivalent proprioceptive state returned by `step_controller` on every tick."""

    pos_error: float
    rot_error: float
    force_exceeded: bool
    gripper_width_m: float
    tcp_pose: List[float]
    holding_object_hint: bool
    max_contact_force_n: float = 0.0


def _clean_object_label(raw_name: str) -> str:
    """Strip instance suffixes (`_1`, `_main`) for diagnostic oracle mode only."""
    s = re.sub(r"(_\d+|_main)+$", "", raw_name.strip().lower())
    return s or raw_name.strip().lower()


class LiberoHarnessEnv:
    """Unified LIBERO environment adapter for Skydive-RUA (Real2Real default: `allow_sim_oracle=False`)."""

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        task_id: int = 0,
        init_state_idx: int = 0,
        init_state_id: Optional[int] = None,
        seed: int = 0,
        agentview_size: Tuple[int, int] = (640, 480),
        wrist_size: Tuple[int, int] = (512, 512),
        settle_steps: int = 10,
        z_table_safe: float = Z_TABLE_SAFE,
        empty_grasp_width: float = EMPTY_GRASP_WIDTH,
        calibrated_table_z_world: Optional[float] = None,
        workspace_bounds: Optional[Dict[str, Any]] = None,
        allow_sim_oracle: bool = False,
        enable_fast_controller: bool = True,
        optimize_render: bool = True,
    ) -> None:
        self.suite_name = suite_name
        self.task_id = int(task_id)
        self.init_state_idx = int(init_state_id if init_state_id is not None else init_state_idx)
        self.seed_val = int(seed)
        self.agentview_w, self.agentview_h = int(agentview_size[0]), int(agentview_size[1])
        self.wrist_w, self.wrist_h = int(wrist_size[0]), int(wrist_size[1])
        self.settle_steps = int(settle_steps)
        self.allow_sim_oracle: bool = bool(allow_sim_oracle)
        self._calibrated_table_z_world: Optional[float] = (
            float(calibrated_table_z_world) if calibrated_table_z_world is not None else None
        )
        self._user_workspace_bounds: Dict[str, Any] = dict(workspace_bounds or {})
        self.workspace_x_bounds: Tuple[float, float] = (
            tuple(float(v) for v in self._user_workspace_bounds["x"])  # type: ignore[assignment]
            if "x" in self._user_workspace_bounds
            else (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
        )
        self.workspace_y_bounds: Tuple[float, float] = (
            tuple(float(v) for v in self._user_workspace_bounds["y"])  # type: ignore[assignment]
            if "y" in self._user_workspace_bounds
            else (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
        )
        self.workspace_z_max: float = (
            float(self._user_workspace_bounds["z_max"])
            if "z_max" in self._user_workspace_bounds
            else float(SHOULDER_POS_BASE[2] + MAX_ARM_REACH_M)
        )

        # Exposed calibrated thresholds read by harness_loop.py
        self._z_table_safe_nominal = float(z_table_safe)
        self.z_table_safe = float(z_table_safe)
        self.empty_grasp_width = float(empty_grasp_width)
        self.coordinate_frame = COORDINATE_FRAME_NAME
        self.default_top_down_rpy = list(DEFAULT_TOP_DOWN_RPY)

        # Load LIBERO benchmark task definition
        bench_dict = benchmark.get_benchmark_dict()
        if suite_name not in bench_dict:
            raise ValueError(f"Unknown LIBERO suite '{suite_name}'. Available: {sorted(bench_dict.keys())}")
        self._task_suite = bench_dict[suite_name]()
        self._task = self._task_suite.get_task(self.task_id)
        self._init_states = self._task_suite.get_task_init_states(self.task_id)
        self.task_name: str = str(self._task.name)
        self.task_instruction: str = str(self._task.language)
        self.language_instruction: str = self.task_instruction

        bddl_path = (
            pathlib.Path(get_libero_path("bddl_files"))
            / self._task.problem_folder
            / self._task.bddl_file
        )
        self._bddl_path = str(bddl_path)
        self._init_states_path = str(
            pathlib.Path(get_libero_path("init_states"))
            / self._task.problem_folder
            / self._task.init_states_file
        )

        self.horizon: int = int(
            OFFICIAL_LIBERO_SUITE_HORIZONS.get(self.suite_name, DEFAULT_LIBERO_HORIZON)
        )
        # OffScreenRenderEnv with high-res agentview (640x480) & wrist (512x512) RGB-D
        self._env = OffScreenRenderEnv(
            bddl_file_name=self._bddl_path,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=[self.agentview_h, self.wrist_h],
            camera_widths=[self.agentview_w, self.wrist_w],
            camera_depths=True,
            horizon=self.horizon,
            ignore_done=True,
        )
        self._disable_per_step_camera_observables()
        self.optimize_render: bool = bool(optimize_render)
        if self.optimize_render and optimize_offscreen_render is not None:
            optimize_offscreen_render(self.sim, offsamples=0)
        self.enable_fast_controller: bool = bool(enable_fast_controller)
        self._fast_ctrl = (
            FastReflexController(self)
            if (self.enable_fast_controller and FastReflexController is not None)
            else None
        )
        self.fast_ctrl = self._fast_ctrl

        # Robot base mounting & RGB-D calibrated support plane origin (calibrated on reset)
        self.frame_origin = np.zeros(3, dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.shoulder_pos_frame = SHOULDER_POS_BASE.copy()
        self.table_z_world: float = 0.0
        self.support_plane_confidence: float = 0.0
        self.support_plane_residual_std: float = 0.0
        self.support_plane_uncertainty_m: float = 1.0
        self.support_plane_xy_extent_m: Tuple[float, float] = (0.0, 0.0)
        self.support_plane_valid: bool = False
        self._support_plane_valid: bool = False

        # Franka Panda URDF kinematics & proprioceptive references (robot-only, zero scene state)
        self._eef_site_id: int = -1
        self._arm_joint_qpos_idx: np.ndarray = np.arange(7, dtype=np.int32)
        self._arm_joint_dof_idx: np.ndarray = np.arange(7, dtype=np.int32)
        self._finger_qpos_idx: np.ndarray = np.array([], dtype=np.int32)
        self._finger_dof_idx: np.ndarray = np.array([], dtype=np.int32)
        self._arm_qmin: np.ndarray = np.full(7, -2.8, dtype=np.float64)
        self._arm_qmax: np.ndarray = np.full(7, 2.8, dtype=np.float64)
        self._home_arm_qpos: Optional[np.ndarray] = None
        self._prev_arm_qvel: Optional[np.ndarray] = None
        self._prev_arm_time: float = -1.0
        self._robot_link_body_ids: List[int] = []
        self._ik_data: Optional[mujoco.MjData] = None
        self._ik_lock = threading.Lock()

        # Cached camera calibration for agentview
        self._K_av: Optional[np.ndarray] = None
        self._T_w_c_av: Optional[np.ndarray] = None
        self._T_f_c_av: Optional[np.ndarray] = None
        self._T_c_f_av: Optional[np.ndarray] = None

        # Oracle-mode-only geometry caches (never populated when allow_sim_oracle=False)
        self._geom_aabb_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._body_subtree_cache: Dict[int, set] = {}

        self._last_gripper_cmd: float = -1.0
        self._sim_steps_total: int = 0
        self._is_reset: bool = False

    # ------------------------------------------------------------------
    # Properties & Low-level Accessors
    # ------------------------------------------------------------------
    @property
    def sim(self):
        return self._env.sim

    @property
    def raw_env(self):
        return self._env.env

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    def _disable_per_step_camera_observables(self) -> None:
        """Disable automatic robosuite observables on every physics step (render on demand)."""
        if disable_step_observables is not None:
            disable_step_observables(self._env.env)
            return
        for obs_name, observable in self._env.env._observables.items():
            if "image" in obs_name or "depth" in obs_name or "segmentation" in obs_name:
                observable.set_enabled(False)

    # ------------------------------------------------------------------
    # Frame Transforms (`world` <-> `robot_base` with tabletop z=0)
    # ------------------------------------------------------------------
    def world_to_frame(self, pts_world: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_world, dtype=np.float64)
        if arr.ndim == 1:
            return self.frame_rot.T @ (arr - self.frame_origin)
        return (arr - self.frame_origin[None, :]) @ self.frame_rot

    def frame_to_world(self, pts_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_frame, dtype=np.float64)
        if arr.ndim == 1:
            return self.frame_rot @ arr + self.frame_origin
        return arr @ self.frame_rot.T + self.frame_origin[None, :]

    def _estimate_support_plane_z_from_rgbd(
        self, base_pos_w: np.ndarray, base_rot_w: np.ndarray, K_av: np.ndarray, T_w_c_av: np.ndarray
    ) -> Tuple[float, float, float, float, Tuple[float, float], bool]:
        """Estimate horizontal support plane Z from live calibrated RGB-D across the full reach sphere.

        Validates spatial XY extent (>=0.25m x 0.25m), inlier ratio (>=0.12), residual std (<=6mm),
        and height uncertainty (<=4mm). Returns
        `(z_plane, inlier_ratio, residual_std, height_uncertainty_m, xy_extent_m, plane_valid)`.
        """
        _, depth_up = self._render_camera_rgbd(
            "agentview", self.agentview_w, self.agentview_h, render_depth=True
        )
        if depth_up is None:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        step = 4
        ds = depth_up[::step, ::step].astype(np.float64)
        h_s, w_s = ds.shape
        us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
        vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
        valid = np.isfinite(ds) & (ds > 0.15) & (ds < 5.0)
        if int(np.count_nonzero(valid)) < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        fx, fy = float(K_av[0, 0]), float(K_av[1, 1])
        cx, cy = float(K_av[0, 2]), float(K_av[1, 2])
        z_c = ds[valid]
        x_c = (us.repeat(h_s, axis=0)[valid] - cx) * z_c / fx
        y_c = (vs.repeat(w_s, axis=1)[valid] - cy) * z_c / fy
        pts_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_c @ T_w_c_av[:3, :3].T + T_w_c_av[:3, 3][None, :]
        pts_b = (pts_w - base_pos_w[None, :]) @ base_rot_w

        # Full symmetric robot reach sphere (no frontal-X or Z-window prior; works on any side/pedestal)
        sh_dist = np.linalg.norm(pts_b - SHOULDER_POS_BASE[None, :], axis=1)
        xy_rad = np.hypot(pts_b[:, 0], pts_b[:, 1])
        ws_mask = (xy_rad >= MIN_BASE_RADIUS_M) & (sh_dist <= 1.25)
        if "x" in self._user_workspace_bounds:
            ws_mask &= (pts_b[:, 0] >= self.workspace_x_bounds[0]) & (
                pts_b[:, 0] <= self.workspace_x_bounds[1]
            )
        if "y" in self._user_workspace_bounds:
            ws_mask &= (pts_b[:, 1] >= self.workspace_y_bounds[0]) & (
                pts_b[:, 1] <= self.workspace_y_bounds[1]
            )
        pts_b_ws = pts_b[ws_mask]
        z_ws = pts_w[ws_mask, 2]
        if z_ws.size < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        quantiles = np.linspace(5.0, 90.0, 35)
        cand_zs = np.percentile(z_ws, quantiles)
        z_low_ref = float(np.percentile(z_ws, 10))
        tol = 0.0045
        best_z = float(np.median(z_ws))
        best_score = -1.0
        n_tot = float(z_ws.size)
        for z0 in cand_zs:
            inliers = np.abs(z_ws - z0) <= tol
            frac = float(np.count_nonzero(inliers)) / n_tot
            if frac >= 0.08:
                z_ref = float(np.median(z_ws[inliers]))
                score = frac - 0.08 * max(0.0, z_ref - z_low_ref)
                if score > best_score:
                    best_score = score
                    best_z = z_ref

        if best_score < 0.0:
            return float(base_pos_w[2]), 0.0, float(np.std(z_ws)), 1.0, (0.0, 0.0), False

        inlier_mask = np.abs(z_ws - best_z) <= tol
        n_in = int(np.count_nonzero(inlier_mask))
        if n_in < 20:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        inlier_ratio = float(n_in) / n_tot
        resid_std = float(np.std(z_ws[inlier_mask]))
        height_unc = float(1.96 * resid_std / math.sqrt(float(n_in)) + 0.5 * resid_std)
        in_xy = pts_b_ws[inlier_mask, :2]
        xy_span_x = float(np.percentile(in_xy[:, 0], 95) - np.percentile(in_xy[:, 0], 5))
        xy_span_y = float(np.percentile(in_xy[:, 1], 95) - np.percentile(in_xy[:, 1], 5))
        plane_valid = bool(
            inlier_ratio >= 0.12
            and resid_std <= 0.006
            and height_unc <= 0.004
            and xy_span_x >= 0.25
            and xy_span_y >= 0.25
        )
        return (
            best_z,
            round(inlier_ratio, 3),
            round(resid_std, 5),
            round(height_unc, 5),
            (round(xy_span_x, 3), round(xy_span_y, 3)),
            plane_valid,
        )

    @staticmethod
    def _cam_intrinsic_from_model(mj_model: Any, cam_id: int, height: int, width: int) -> np.ndarray:
        """Compute pinhole intrinsic matrix strictly from static camera fovy/resolution (zero live sim reads)."""
        fovy_deg = float(mj_model.cam_fovy[int(cam_id)])
        f = 0.5 * float(height) / math.tan(0.5 * math.radians(fovy_deg))
        return np.array(
            [[f, 0.0, 0.5 * float(width)], [0.0, f, 0.5 * float(height)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @staticmethod
    def _cam_extrinsic_from_mjdata(d: Any, cam_id: int) -> np.ndarray:
        """Compute OpenCV-convention T_world_cam strictly from scratch MjData (zero live sim reads)."""
        T = np.eye(4, dtype=np.float64)
        R_gl = np.asarray(d.cam_xmat[int(cam_id)], dtype=np.float64).reshape(3, 3)
        # MuJoCo OpenGL camera (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
        T[:3, :3] = R_gl @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = np.asarray(d.cam_xpos[int(cam_id)], dtype=np.float64).reshape(3)
        return T

    def _run_encoder_fk_locked(
        self,
        arm_qpos: Optional[np.ndarray] = None,
        gw: Optional[float] = None,
    ) -> Any:
        """Populate isolated scratch MjData strictly from robot arm & gripper joint encoders (all scene qpos=0)."""
        mj_model = self.sim.model._model
        d = self._ik_data
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        if arm_qpos is None:
            arm_qpos = np.asarray(self.get_robot_qpos(), dtype=np.float64)
        d.qpos[self._arm_joint_qpos_idx] = arm_qpos
        if self._finger_qpos_idx.size == 2:
            if gw is None:
                gw = self.get_gripper_width()
            d.qpos[self._finger_qpos_idx[0]] = 0.5 * float(gw)
            d.qpos[self._finger_qpos_idx[1]] = -0.5 * float(gw)
        mujoco.mj_fwdPosition(mj_model, d)
        return d

    @property
    def horizon_reached(self) -> bool:
        return int(getattr(self, "_sim_steps_total", 0)) >= int(getattr(self, "horizon", DEFAULT_LIBERO_HORIZON))

    def _calibrate_frame_and_kinematics(self) -> None:
        """Calibrate robot URDF kinematics, cameras, and RGB-D support plane (zero object/fixture reads)."""
        sim = self.sim
        model = sim.model
        data = sim.data

        # 1. Calibrated robot base mounting & static camera extrinsics strictly from zeroed scratch MjData (0 live scene reads)
        mj_model = model._model
        self._ik_data = mujoco.MjData(mj_model)
        self._av_cam_id = int(model.camera_name2id("agentview"))
        self._wrist_cam_id = int(model.camera_name2id("robot0_eye_in_hand"))
        base_bid = int(model.body_name2id("robot0_base"))
        with self._ik_lock:
            self._ik_data.qpos[:] = 0.0
            self._ik_data.qvel[:] = 0.0
            mujoco.mj_fwdPosition(mj_model, self._ik_data)
            base_pos = np.asarray(self._ik_data.xpos[base_bid], dtype=np.float64).copy()
            self.frame_rot = np.asarray(self._ik_data.xmat[base_bid], dtype=np.float64).reshape(3, 3).copy()
            self._T_w_c_av = self._cam_extrinsic_from_mjdata(self._ik_data, self._av_cam_id)
        self._K_av = self._cam_intrinsic_from_model(mj_model, self._av_cam_id, self.agentview_h, self.agentview_w)
        self._K_wr = self._cam_intrinsic_from_model(mj_model, self._wrist_cam_id, self.wrist_h, self.wrist_w)

        # 2. Calibrate horizontal support plane Z (explicit calibration OR live RGB-D plane validation)
        if self._calibrated_table_z_world is not None:
            self.table_z_world = float(self._calibrated_table_z_world)
            self.support_plane_confidence = 1.0
            self.support_plane_residual_std = 0.0
            self.support_plane_uncertainty_m = 0.0
            self.support_plane_xy_extent_m = (0.8, 0.8)
            self.support_plane_valid = True
        else:
            table_z, inlier_ratio, resid_std, height_unc, xy_ext, plane_valid = (
                self._estimate_support_plane_z_from_rgbd(
                    base_pos, self.frame_rot, self._K_av, self._T_w_c_av
                )
            )
            self.table_z_world = table_z
            self.support_plane_confidence = inlier_ratio
            self.support_plane_residual_std = resid_std
            self.support_plane_uncertainty_m = height_unc
            self.support_plane_xy_extent_m = xy_ext
            self.support_plane_valid = plane_valid
        self._support_plane_valid = bool(self.support_plane_valid)
        self.z_table_safe = self._z_table_safe_nominal
        self.frame_origin = np.array([base_pos[0], base_pos[1], self.table_z_world], dtype=np.float64)
        # Exact robot shoulder position in `robot_base` frame (invariant to pedestal/table offset!)
        self.shoulder_pos_frame = self.world_to_frame(base_pos) + SHOULDER_POS_BASE
        # Derive default Z ceiling directly from calibrated shoulder height + URDF arm reach (no fixed tabletop ceiling)
        if "z_max" not in self._user_workspace_bounds:
            self.workspace_z_max = float(self.shoulder_pos_frame[2] + MAX_ARM_REACH_M)
        self._T_f_c_av = self._world_cam_to_frame_cam(self._T_w_c_av)
        self._T_c_f_av = np.linalg.inv(self._T_f_c_av)

        # 3. Franka Panda URDF arm & gripper joint indices, limits, and robot-only home seed (ZERO scene qpos!)
        robot = self.raw_env.robots[0]
        # Single-arm Panda uses a per-arm gripper map in robosuite 1.5.
        gripper = robot.gripper["right"] if isinstance(robot.gripper, dict) else robot.gripper
        prefix = gripper.naming_prefix
        self._finger_joint_names = (prefix + "finger_joint1", prefix + "finger_joint2")
        self._eef_site_id = int(model.site_name2id(prefix + "grip_site"))
        self._arm_joint_qpos_idx = np.asarray(robot._ref_joint_pos_indexes, dtype=np.int32)
        self._arm_joint_dof_idx = np.asarray(robot._ref_joint_vel_indexes, dtype=np.int32)
        finger_q_idx = []
        finger_v_idx = []
        for fn in self._finger_joint_names:
            try:
                finger_q_idx.append(int(model.get_joint_qpos_addr(fn)))
                finger_v_idx.append(int(model.get_joint_qvel_addr(fn)))
            except Exception:
                pass
        self._finger_qpos_idx = np.asarray(finger_q_idx, dtype=np.int32)
        self._finger_dof_idx = np.asarray(finger_v_idx, dtype=np.int32)

        qmin_list, qmax_list = [], []
        for jname in robot.robot_joints:
            jid = model.joint_name2id(jname)
            lo, hi = model.jnt_range[jid]
            qmin_list.append(float(lo))
            qmax_list.append(float(hi))
        self._arm_qmin = np.asarray(qmin_list, dtype=np.float64)
        self._arm_qmax = np.asarray(qmax_list, dtype=np.float64)
        self._home_arm_qpos = np.asarray(
            [float(data.qpos[i]) for i in self._arm_joint_qpos_idx], dtype=np.float64
        )

        # 4. Known Franka Panda URDF link body IDs ONLY (for pure-FK robot self-masking; zero scene enumeration)
        self._robot_link_body_ids = []
        for bname in (
            "robot0_base", "robot0_link0", "robot0_link1", "robot0_link2", "robot0_link3",
            "robot0_link4", "robot0_link5", "robot0_link6", "robot0_link7",
            prefix + "hand", prefix + "eef", prefix + "leftfinger", prefix + "rightfinger",
        ):
            try:
                self._robot_link_body_ids.append(int(model.body_name2id(bname)))
            except Exception:
                pass

        self._prev_arm_qvel = np.asarray(
            [float(data.qvel[i]) for i in self._arm_joint_dof_idx], dtype=np.float64
        )
        self._prev_arm_time = float(getattr(self.raw_env, "cur_time", 0.0))
        if hasattr(self, "_geom_aabb_cache") and isinstance(self._geom_aabb_cache, dict):
            self._geom_aabb_cache.clear()
        else:
            self._geom_aabb_cache = {}
        if hasattr(self, "_body_subtree_cache") and isinstance(self._body_subtree_cache, dict):
            self._body_subtree_cache.clear()
        else:
            self._body_subtree_cache = {}

    def _world_cam_to_frame_cam(self, T_w_c: np.ndarray) -> np.ndarray:
        T_f_c = np.eye(4, dtype=np.float64)
        T_f_c[:3, :3] = self.frame_rot.T @ T_w_c[:3, :3]
        T_f_c[:3, 3] = self.world_to_frame(T_w_c[:3, 3])
        return T_f_c

    # ------------------------------------------------------------------
    # Reset / Close / Proprioceptive State Queries
    # ------------------------------------------------------------------
    def reset(
        self,
        init_state_id: Optional[int] = None,
        init_state_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        idx = self.init_state_idx
        if init_state_idx is not None:
            idx = int(init_state_idx)
        elif init_state_id is not None:
            idx = int(init_state_id)
        if not (0 <= idx < len(self._init_states)):
            raise IndexError(f"init_state_idx={idx} out of range [0, {len(self._init_states)})")
        self.init_state_idx = idx

        self.support_plane_valid = False
        self._support_plane_valid = False
        self._env.seed(self.seed_val)
        self._env.reset()
        self._disable_per_step_camera_observables()
        if self.optimize_render and optimize_offscreen_render is not None:
            optimize_offscreen_render(self.sim, offsamples=0)
        self._env.set_init_state(self._init_states[idx])

        # Official LIBERO 10-step neutral settle with open gripper (-1.0)
        neutral = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        for _ in range(self.settle_steps):
            self._env.step(neutral)

        self._last_gripper_cmd = -1.0
        self._sim_steps_total = 0
        self._calibrate_frame_and_kinematics()
        if self._fast_ctrl is not None:
            self._fast_ctrl.sync_after_reset()
        self._is_reset = True
        if self.allow_sim_oracle:
            self.get_scene_entities()
        return self.get_observation()

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def get_robot_qpos(self) -> List[float]:
        """Return 7-DoF Franka Panda arm joint angles (rad) — pure proprioception."""
        return [float(self.sim.data.qpos[i]) for i in self._arm_joint_qpos_idx]

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute TCP pose strictly via isolated encoder-only URDF FK (zero live sim body/site reads)."""
        arm_qpos = np.asarray(self.get_robot_qpos(), dtype=np.float64)
        gw = self.get_gripper_width()
        with self._ik_lock:
            d = self._run_encoder_fk_locked(arm_qpos=arm_qpos, gw=gw)
            pos_w = np.asarray(d.site_xpos[self._eef_site_id], dtype=np.float64).copy()
            R_site_w = np.asarray(d.site_xmat[self._eef_site_id], dtype=np.float64).reshape(3, 3).copy()
        pos_f = self.world_to_frame(pos_w)
        R_eef_w = R_site_w @ _RZ_P90
        R_eef_f = self.frame_rot.T @ R_eef_w
        return pos_f, R_eef_f

    def get_tcp_pose(self) -> List[float]:
        pos_f, R_eef_f = self._get_tcp_pos_and_mat()
        euler = R.from_matrix(R_eef_f).as_euler("xyz")
        if euler[0] < -2.8:
            euler[0] += 2.0 * math.pi
        return [
            round(float(pos_f[0]), 5),
            round(float(pos_f[1]), 5),
            round(float(pos_f[2]), 5),
            round(float(euler[0]), 5),
            round(float(euler[1]), 5),
            round(float(euler[2]), 5),
        ]

    def get_gripper_width(self) -> float:
        data = self.sim.data
        j1 = float(data.get_joint_qpos(self._finger_joint_names[0]))
        j2 = float(data.get_joint_qpos(self._finger_joint_names[1]))
        return max(0.0, j1 - j2)

    def get_robot_link_positions(self) -> List[List[float]]:
        """Return 3D positions of robot URDF links in `robot_base` frame via pure arm FK (zero scene reads)."""
        if self._ik_data is None or not self._robot_link_body_ids:
            return [self.get_tcp_pose()[:3]]
        mj_model = self.sim.model._model
        arm_qpos = np.asarray(self.get_robot_qpos(), dtype=np.float64)
        gw = self.get_gripper_width()
        with self._ik_lock:
            d = self._ik_data
            d.qpos[:] = 0.0
            d.qvel[:] = 0.0
            d.qpos[self._arm_joint_qpos_idx] = arm_qpos
            if self._finger_qpos_idx.size == 2:
                d.qpos[self._finger_qpos_idx[0]] = 0.5 * gw
                d.qpos[self._finger_qpos_idx[1]] = -0.5 * gw
            mujoco.mj_kinematics(mj_model, d)
            pts = [self.world_to_frame(d.xpos[bid]).tolist() for bid in self._robot_link_body_ids]
            pts.append(self.world_to_frame(d.site_xpos[self._eef_site_id]).tolist())
        return pts

    def check_success(self) -> bool:
        """Evaluator-only benchmark success predicate (NEVER called by policy/controller/perception)."""
        return bool(self._env.check_success())

    # ------------------------------------------------------------------
    # Calibrated RGB-D Camera Rendering & Projection
    # ------------------------------------------------------------------
    def _render_camera_rgbd(
        self, camera_name: str, width: int, height: int, render_depth: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if render_depth:
            rgb_raw, depth_raw = self.sim.render(
                width=width, height=height, camera_name=camera_name, depth=True
            )
            depth_m = get_real_depth_map(self.sim, depth_raw).astype(np.float32)
            rgb_up = np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8)
            depth_up = np.ascontiguousarray(depth_m[::-1, :], dtype=np.float32)
            if depth_up.ndim == 3:
                depth_up = depth_up[:, :, 0]
            return rgb_up, depth_up
        rgb_raw = self.sim.render(
            width=width, height=height, camera_name=camera_name, depth=False
        )
        rgb_up = np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8)
        return rgb_up, None

    def get_camera_matrices(self, camera_id: str) -> Dict[str, Any]:
        if camera_id in ("third_person", "agentview"):
            if self._K_av is None:
                self._calibrate_frame_and_kinematics()
            return {
                "camera_name": "agentview",
                "width": self.agentview_w,
                "height": self.agentview_h,
                "K": self._K_av.copy(),
                "T_world_cam": self._T_w_c_av.copy(),
                "T_frame_cam": self._T_f_c_av.copy(),
                "T_cam_frame": self._T_c_f_av.copy(),
            }
        if camera_id in ("wrist", "robot0_eye_in_hand", "eye_in_hand"):
            arm_qpos = np.asarray(self.get_robot_qpos(), dtype=np.float64)
            gw = self.get_gripper_width()
            with self._ik_lock:
                d = self._run_encoder_fk_locked(arm_qpos=arm_qpos, gw=gw)
                T_w_c = self._cam_extrinsic_from_mjdata(d, self._wrist_cam_id)
            K_wr = self._K_wr.copy() if getattr(self, "_K_wr", None) is not None else self._cam_intrinsic_from_model(
                self.sim.model._model, self._wrist_cam_id, self.wrist_h, self.wrist_w
            )
            T_f_c = self._world_cam_to_frame_cam(T_w_c)
            return {
                "camera_name": "robot0_eye_in_hand",
                "width": self.wrist_w,
                "height": self.wrist_h,
                "K": K_wr,
                "T_world_cam": T_w_c,
                "T_frame_cam": T_f_c,
                "T_cam_frame": np.linalg.inv(T_f_c),
            }
        raise ValueError(f"Unknown camera_id: {camera_id}")

    def get_observation(
        self, render_depth: bool = True, render_wrist: bool = True
    ) -> Dict[str, Any]:
        """Return ONLY real-robot sensor modalities (calibrated RGB-D + robot proprioception)."""
        av_rgb, av_depth = self._render_camera_rgbd(
            "agentview", self.agentview_w, self.agentview_h, render_depth=render_depth
        )
        if render_wrist:
            wr_rgb, wr_depth = self._render_camera_rgbd(
                "robot0_eye_in_hand", self.wrist_w, self.wrist_h, render_depth=render_depth
            )
        else:
            wr_rgb, wr_depth = None, None
        cam_av = self.get_camera_matrices("third_person")
        cam_wr = self.get_camera_matrices("wrist")
        tcp = self.get_tcp_pose()
        gw = self.get_gripper_width()

        return {
            "agentview_rgb": av_rgb,
            "agentview_image": av_rgb,
            "third_person_rgb": av_rgb,
            "agentview_depth": av_depth,
            "third_person_depth": av_depth,
            "wrist_rgb": wr_rgb,
            "robot0_eye_in_hand_image": wr_rgb,
            "wrist_depth": wr_depth,
            "robot0_eye_in_hand_depth": wr_depth,
            "robot_tcp": tcp,
            "robot_qpos": self.get_robot_qpos(),
            "robot_link_positions": self.get_robot_link_positions(),
            "gripper_width_m": gw,
            "cameras": {
                "third_person": cam_av,
                "agentview": cam_av,
                "wrist": cam_wr,
                "robot0_eye_in_hand": cam_wr,
            },
            "coordinate_frame": self.coordinate_frame,
            "frame_origin": self.frame_origin.tolist(),
            "shoulder_pos_frame": self.shoulder_pos_frame.tolist(),
            "z_table_safe": (self.z_table_safe if self.support_plane_valid else None),
            "support_plane_z": (0.0 if self.support_plane_valid else None),
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": (self.z_table_safe if self.support_plane_valid else None),
                "z_max": self.workspace_z_max,
                "max_arm_reach_m": MAX_ARM_REACH_M,
                "min_base_radius_m": MIN_BASE_RADIUS_M,
            },
        }

    def project_3d_to_agentview(
        self, pts_3d: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(pts_3d, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :3]
        else:
            arr = arr[:, :3]

        if self._K_av is None:
            self._calibrate_frame_and_kinematics()

        pts_c = (arr @ self._T_c_f_av[:3, :3].T) + self._T_c_f_av[:3, 3][None, :]
        z = pts_c[:, 2]
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        uv_h = (pts_c @ self._K_av.T) / safe_z[:, None]
        uv = uv_h[:, :2]
        valid = (
            (z > 0.05)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < float(self.agentview_w))
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < float(self.agentview_h))
        )
        return uv, valid

    # ------------------------------------------------------------------
    # Gateway Preview (<= 15ms, 1..8 phases, Arm-Only Franka URDF IK)
    # ------------------------------------------------------------------
    def _run_dls_ik_once(
        self,
        target_pos_w: np.ndarray,
        R_des_site_w: np.ndarray,
        init_arm_qpos: np.ndarray,
        max_iters: int = 16,
        rot_weight: float = 0.45,
    ) -> Tuple[bool, float, np.ndarray]:
        mj_model = self.sim.model._model
        arm_q = self._arm_joint_qpos_idx
        arm_v = self._arm_joint_dof_idx
        nv = int(mj_model.nv)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        lam = 0.04
        eye6 = np.eye(6, dtype=np.float64)

        with self._ik_lock:
            d = self._ik_data
            # Strictly zero ALL scene qpos — populate ONLY the 7 robot arm joint angles (zero scene state!)
            d.qpos[:] = 0.0
            d.qvel[:] = 0.0
            d.qpos[arm_q] = np.asarray(init_arm_qpos, dtype=np.float64)[:7]
            if self._finger_qpos_idx.size == 2:
                d.qpos[self._finger_qpos_idx[0]] = 0.04
                d.qpos[self._finger_qpos_idx[1]] = -0.04

            pos_err = 999.0
            for _ in range(max_iters):
                mujoco.mj_kinematics(mj_model, d)
                mujoco.mj_comPos(mj_model, d)
                cur_p = d.site_xpos[self._eef_site_id]
                cur_R = d.site_xmat[self._eef_site_id].reshape(3, 3)
                dp = target_pos_w - cur_p
                pos_err = float(np.linalg.norm(dp))
                drot = R.from_matrix(R_des_site_w @ cur_R.T).as_rotvec()
                if pos_err < 0.012 and float(np.linalg.norm(drot)) < 0.14:
                    return True, pos_err, d.qpos[arm_q].copy()

                mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)
                J = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
                err = np.concatenate([dp, rot_weight * drot])
                A = J @ J.T + (lam * lam) * eye6
                dq = J.T @ np.linalg.solve(A, err)
                dq = np.clip(dq, -0.5, 0.5)
                d.qpos[arm_q] = np.clip(d.qpos[arm_q] + dq, self._arm_qmin, self._arm_qmax)

            mujoco.mj_kinematics(mj_model, d)
            pos_err = float(np.linalg.norm(target_pos_w - d.site_xpos[self._eef_site_id]))
            return pos_err < 0.032, pos_err, d.qpos[arm_q].copy()

    def _check_ik_reachable(
        self,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        if self._ik_data is None:
            return True, 0.0, seed_qpos

        target_pos_w = self.frame_to_world(target_pos_f)
        R_des_f = R.from_euler("xyz", target_rpy).as_matrix()
        R_des_site_w = self.frame_rot @ R_des_f @ _RZ_P90.T

        first_seed = (
            np.asarray(self.get_robot_qpos(), dtype=np.float64)
            if seed_qpos is None
            else np.asarray(seed_qpos, dtype=np.float64)
        )
        ok, err, q_out = self._run_dls_ik_once(
            target_pos_w, R_des_site_w, first_seed, max_iters=14, rot_weight=0.45
        )
        if ok:
            return True, err, q_out

        if self._home_arm_qpos is not None:
            ok2, err2, q_out2 = self._run_dls_ik_once(
                target_pos_w, R_des_site_w, self._home_arm_qpos, max_iters=18, rot_weight=0.35
            )
            if ok2 or err2 < err:
                return ok2, err2, q_out2

        return ok, err, q_out

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast single-seed robot-only Franka URDF IK reachability probe (~0.3ms)."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - self.shoulder_pos_frame)) > MAX_ARM_REACH_M:
            return False, 0.5
        if self._ik_data is None:
            return True, 0.0
        target_pos_w = self.frame_to_world(p)
        R_des_site_w = self.frame_rot @ R.from_euler("xyz", rpy).as_matrix() @ _RZ_P90.T
        seed = (
            self._home_arm_qpos
            if self._home_arm_qpos is not None
            else np.asarray(self.get_robot_qpos(), dtype=np.float64)
        )
        ok, err, _ = self._run_dls_ik_once(target_pos_w, R_des_site_w, seed, max_iters=10, rot_weight=0.35)
        return ok, err

    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases in <= 15ms using pure Franka URDF kinematics & workspace safety."""
        # Strictly fail closed whenever support-plane calibration is invalid (even if a caller passes z_min),
        # unless an explicit calibrated work-surface height was provided at environment initialization.
        if not self._support_plane_valid:
            return (
                "support_plane_uncalibrated: RGB-D support plane validation failed "
                "(insufficient inliers/extent or excessive residual); refusing table-relative motion."
            )
        z_floor = float(self.z_table_safe if z_min is None else z_min)
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return "Empty phases list: expected 1 to 16 trajectory phases."
        if len(phases) > int(max_phases):
            return f"Too many phases ({len(phases)} > {int(max_phases)})."

        ik_seed: Optional[np.ndarray] = None
        for idx, ph in enumerate(phases):
            pname = str(ph.get("name", f"phase_{idx}"))
            pose = ph.get("tcp_pose")
            if not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) != 6:
                return f"Phase {idx} ({pname}): tcp_pose must have 6 finite floats [x,y,z,r,p,y]."
            arr = np.asarray(pose, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return f"Phase {idx} ({pname}): non-finite tcp_pose {pose}."

            gripper = ph.get("gripper", 1.0)
            try:
                gval = float(gripper)
            except Exception:
                return f"Phase {idx} ({pname}): invalid gripper value {gripper!r}."
            if not (0.0 <= gval <= 1.0):
                return f"Phase {idx} ({pname}): gripper={gval:.3f} out of normalized [0.0, 1.0] range."

            x, y, z, roll, pitch, yaw = arr.tolist()

            if z < z_floor:
                return (
                    f"Phase {idx} ({pname}): z={z:.4f}m violates tabletop safety floor "
                    f"z_min={z_floor:.4f}m."
                )
            if not (self.workspace_x_bounds[0] <= x <= self.workspace_x_bounds[1]):
                return (
                    f"Phase {idx} ({pname}): x={x:.3f}m outside workcell bounds "
                    f"[{self.workspace_x_bounds[0]:.2f}, {self.workspace_x_bounds[1]:.2f}]m."
                )
            if not (self.workspace_y_bounds[0] <= y <= self.workspace_y_bounds[1]):
                return (
                    f"Phase {idx} ({pname}): y={y:.3f}m outside workcell bounds "
                    f"[{self.workspace_y_bounds[0]:.2f}, {self.workspace_y_bounds[1]:.2f}]m."
                )
            if z > self.workspace_z_max:
                return (
                    f"Phase {idx} ({pname}): z={z:.3f}m exceeds shoulder-derived max height "
                    f"{self.workspace_z_max:.2f}m."
                )

            shoulder_dist = float(np.linalg.norm(arr[:3] - self.shoulder_pos_frame))
            if shoulder_dist > MAX_ARM_REACH_M:
                return (
                    f"Phase {idx} ({pname}): target {np.round(arr[:3], 3).tolist()} exceeds "
                    f"Franka Panda arm reach ({shoulder_dist:.3f}m > {MAX_ARM_REACH_M:.2f}m)."
                )
            xy_rad = math.hypot(x, y)
            if xy_rad < MIN_BASE_RADIUS_M:
                return f"Phase {idx} ({pname}): xy radius {xy_rad:.3f}m too close to robot base."

            # Orientation feasibility is admitted purely via full 6-DoF Franka URDF IK (no fixed upward-axis veto)
            reachable, ik_err, ik_seed = self._check_ik_reachable(arr[:3], arr[3:6], seed_qpos=ik_seed)
            if not reachable:
                return (
                    f"Phase {idx} ({pname}): IK unreachable at {np.round(arr[:3], 3).tolist()} "
                    f"(residual={ik_err:.3f}m)."
                )

        return None

    # ------------------------------------------------------------------
    # Fast Real-Robot Reflex Controller (v3: Bit-Exact FastOSCStepper + L_inf Waypoints)
    # ------------------------------------------------------------------
    def _wrap_topdown_yaw_symmetry(
        self,
        target_pose: Sequence[float],
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> np.ndarray:
        """Apply exact pi-symmetry of an unloaded, open parallel-jaw gripper to avoid unnecessary wrist wrap.

        Strictly disabled whenever the gripper is closed/closing or holding a load so intentional
        in-hand reorientations and mechanism rotations are always executed faithfully.
        """
        tgt = np.asarray(target_pose, dtype=np.float64).copy()
        if allow_jaw_symmetry is False:
            return tgt
        if allow_jaw_symmetry is None:
            # Apply 180-deg parallel-jaw symmetry ONLY when commanding open AND currently open/unloaded
            if gripper is None or float(gripper) < 0.5:
                return tgt
            if self._last_gripper_cmd > 0.0 or self.get_gripper_width() < 0.055:
                return tgt
        if abs(tgt[3]) < 2.75 or abs(tgt[4]) > 0.25:
            return tgt
        cur_pose = self.get_tcp_pose()
        if abs(cur_pose[3]) < 2.75 or abs(cur_pose[4]) > 0.25:
            return tgt
        cur_yaw = float(cur_pose[5])
        dy = (float(tgt[5]) - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(dy) > (0.5 * math.pi):
            alt_yaw = float(tgt[5]) - math.pi if dy > 0.0 else float(tgt[5]) + math.pi
            alt_yaw = (alt_yaw + math.pi) % (2.0 * math.pi) - math.pi
            tgt[5] = alt_yaw
        return tgt

    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> List[np.ndarray]:
        """Generate time-parameterized TCP waypoints from SI-unit physical speeds & control `dt`.

        Delegates to `FastReflexController.interpolate_40hz` when enabled; pure-Python fallback
        uses the identical SI-unit `RobotMotionConfig` (m/s, rad/s, seconds) derived dynamically
        from `control_timestep` with zero hardcoded tick counts.
        """
        tgt = self._wrap_topdown_yaw_symmetry(
            target_pose, gripper=gripper, allow_jaw_symmetry=allow_jaw_symmetry
        )
        if self._fast_ctrl is not None:
            return self._fast_ctrl.interpolate_40hz(tgt, speed=speed, gripper=gripper)

        from fast_controller import DEFAULT_MOTION_CONFIG

        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        tgt_pos = tgt[:3]
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        dt = max(1e-4, float(getattr(self.raw_env, "control_timestep", DEFAULT_MOTION_CONFIG.control_dt_s)))

        dp = tgt_pos - cur_pos
        pos_dist = float(np.linalg.norm(dp))
        rel_rotvec = R.from_matrix(R_tgt @ R_cur.T).as_rotvec()
        rot_dist = float(np.linalg.norm(rel_rotvec))

        # Keep in-place gripper actuation dwell distinct from TCP transit, derived purely from SI durations
        if pos_dist < 0.025 and rot_dist < 0.15:
            dwell_s = (
                DEFAULT_MOTION_CONFIG.release_max_s
                if (gripper is not None and float(gripper) >= 0.5)
                else DEFAULT_MOTION_CONFIG.grasp_max_s
            )
            n_dwell = max(1, int(math.ceil(dwell_s / dt)))
            return [tgt.copy() for _ in range(n_dwell)]

        prof = DEFAULT_MOTION_CONFIG.get_profile(speed)
        linf_dist = float(np.max(np.abs(dp)))
        dur_s = max(
            prof.min_move_s,
            linf_dist / max(prof.axis_speed_mps, 1e-6),
            pos_dist / max(prof.l2_speed_mps, 1e-6),
            rot_dist / max(prof.rot_speed_radps, 1e-6),
        )
        n_move = max(1, int(math.ceil(dur_s / dt)))
        settle_n = max(0, int(round(prof.settle_s / dt)))

        waypoints: List[np.ndarray] = []
        inv_n = 1.0 / float(n_move)
        for i in range(1, n_move + 1):
            alpha = i * inv_n
            p_i = cur_pos + alpha * dp
            R_i = R.from_rotvec(alpha * rel_rotvec).as_matrix() @ R_cur
            euler_i = R.from_matrix(R_i).as_euler("xyz")
            if euler_i[0] < -2.8:
                euler_i[0] += 2.0 * math.pi
            waypoints.append(np.concatenate([p_i, euler_i]))

        for _ in range(settle_n):
            waypoints.append(tgt.copy())

        return waypoints

    def _compute_arm_external_force(self) -> float:
        """Estimate external EEF force (N) via a pure robot-only inverse-dynamics torque residual observer.

        Computes `tau_ext = tau_id_robot(q, dq, ddq) - tau_actuator` on an isolated robot-only
        scratch `MjData` populated strictly from robot joint encoders (`q`, `dq`, consecutive
        encoder finite-difference `ddq`, and measured motor effort `qfrc_actuator[arm_v]`),
        excluding internal mechanical joint stops within 0.08 rad of `[qmin, qmax]` and mapping
        `tau_ext` through the damped robot-only arm Jacobian pseudoinverse (`lam = 0.18`).
        Matches real `libfranka` `O_F_ext_hat_K` with zero solver contact/constraint oracle reads.
        """
        mj_model = self.sim.model._model
        mj_data = self.sim.data._data
        arm_q = self._arm_joint_qpos_idx
        arm_v = self._arm_joint_dof_idx
        q_arm = np.asarray(mj_data.qpos[arm_q], dtype=np.float64)
        dq_arm = np.asarray(mj_data.qvel[arm_v], dtype=np.float64)
        tau_act = np.asarray(mj_data.qfrc_actuator[arm_v], dtype=np.float64)

        cur_time = float(getattr(self.raw_env, "cur_time", 0.0))
        cur_step = int(getattr(self.raw_env, "timestep", -1))
        stepper = getattr(self._fast_ctrl, "stepper", None) if self._fast_ctrl is not None else None
        if (
            stepper is not None
            and getattr(stepper, "last_arm_ddq_enc", None) is not None
            and int(getattr(stepper, "last_arm_step_id", -2)) == cur_step
        ):
            ddq_arm = np.asarray(stepper.last_arm_ddq_enc, dtype=np.float64)
        elif self._prev_arm_qvel is not None and (cur_time - self._prev_arm_time) > 1e-6:
            ddq_arm = (dq_arm - self._prev_arm_qvel) / (cur_time - self._prev_arm_time)
        else:
            ddq_arm = np.zeros(7, dtype=np.float64)

        self._prev_arm_qvel = dq_arm.copy()
        self._prev_arm_time = cur_time

        if self._ik_data is None:
            return 0.0

        nv = int(mj_model.nv)
        tau_rne = np.zeros(nv, dtype=np.float64)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        with self._ik_lock:
            d = self._ik_data
            d.qpos[:] = 0.0
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            d.qpos[arm_q] = q_arm
            d.qvel[arm_v] = dq_arm
            d.qacc[arm_v] = ddq_arm
            if self._finger_qpos_idx.size == 2:
                d.qpos[self._finger_qpos_idx] = mj_data.qpos[self._finger_qpos_idx]
            if self._finger_dof_idx.size == 2:
                d.qvel[self._finger_dof_idx] = mj_data.qvel[self._finger_dof_idx]
            mujoco.mj_kinematics(mj_model, d)
            mujoco.mj_comPos(mj_model, d)
            mujoco.mj_crb(mj_model, d)
            mujoco.mj_comVel(mj_model, d)
            mujoco.mj_rne(mj_model, d, 1, tau_rne)
            mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)

        tau_id = (
            tau_rne[arm_v]
            + np.asarray(mj_model.dof_armature[arm_v], dtype=np.float64) * ddq_arm
            + np.asarray(mj_model.dof_damping[arm_v], dtype=np.float64) * dq_arm
        )
        tau_ext = tau_id - tau_act

        # Exclude internal mechanical joint-limit stops (not external Cartesian contact)
        near_limit = (q_arm <= self._arm_qmin + 0.08) | (q_arm >= self._arm_qmax - 0.08)
        tau_ext[near_limit] = 0.0

        if float(np.linalg.norm(tau_ext)) < 1e-4:
            return 0.0

        J_arm = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
        lam = 0.18
        A = J_arm @ J_arm.T + (lam * lam) * np.eye(6, dtype=np.float64)
        wrench = np.linalg.solve(A, J_arm @ tau_ext)
        return float(np.linalg.norm(wrench[:3]))

    def step_controller(
        self, target_pose: Sequence[float], gripper: float
    ) -> ControllerStepState:
        """Run one closed-loop OSC_POSE servo step toward `target_pose` with normalized `gripper`."""
        if not self._support_plane_valid:
            raise RuntimeError("support_plane_uncalibrated: refusing actuator step.")
        if self.horizon_reached:
            cur_pos, R_cur = self._get_tcp_pos_and_mat()
            euler_cur = R.from_matrix(R_cur).as_euler("xyz")
            if euler_cur[0] < -2.8:
                euler_cur[0] += 2.0 * math.pi
            gw = self.get_gripper_width()
            tgt = np.asarray(target_pose, dtype=np.float64)
            R_des = R.from_euler("xyz", tgt[3:6]).as_matrix()
            return ControllerStepState(
                tcp_pose=[round(float(cur_pos[0]), 5), round(float(cur_pos[1]), 5), round(float(cur_pos[2]), 5),
                          round(float(euler_cur[0]), 5), round(float(euler_cur[1]), 5), round(float(euler_cur[2]), 5)],
                gripper_width_m=round(float(gw), 5),
                pos_error=round(float(np.linalg.norm(tgt[:3] - cur_pos)), 5),
                rot_error=round(float(np.linalg.norm(R.from_matrix(R_des @ R_cur.T).as_rotvec())), 5),
                max_contact_force_n=0.0,
                force_exceeded=False,
                holding_object_hint=bool(gw >= self.empty_grasp_width and gw < 0.078),
            )
        if self._fast_ctrl is not None:
            return self._fast_ctrl.step_controller(target_pose, gripper)

        tgt = np.asarray(target_pose, dtype=np.float64)
        tgt_pos = tgt[:3]
        R_des = R.from_euler("xyz", tgt[3:6]).as_matrix()

        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        dp_f = tgt_pos - cur_pos
        drot_f = R.from_matrix(R_des @ R_cur.T).as_rotvec()

        dp_w = self.frame_rot @ dp_f
        drot_w = self.frame_rot @ drot_f

        # High-responsiveness proportional OSC_POSE control
        a_pos = np.clip(dp_w / 0.05 * 5.0, -1.0, 1.0)
        a_rot = np.clip(drot_w / 0.50 * 3.0, -1.0, 1.0)

        g_norm = float(np.clip(gripper, 0.0, 1.0))
        grip_cmd = 1.0 if g_norm < 0.5 else -1.0
        self._last_gripper_cmd = grip_cmd

        action = np.concatenate([a_pos, a_rot, [grip_cmd]]).astype(np.float64)
        self._env.step(action)
        self._sim_steps_total += 1

        new_pos, new_R = self._get_tcp_pos_and_mat()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
        gw = self.get_gripper_width()
        max_f = self._compute_arm_external_force()
        force_exceeded = bool((max_f > 350.0 and pos_error > 0.015) or max_f > 600.0)
        holding_hint = bool(grip_cmd > 0.0 and gw >= self.empty_grasp_width and gw < 0.078)

        euler_new = R.from_matrix(new_R).as_euler("xyz")
        if euler_new[0] < -2.8:
            euler_new[0] += 2.0 * math.pi
        tcp_list = [
            round(float(new_pos[0]), 5),
            round(float(new_pos[1]), 5),
            round(float(new_pos[2]), 5),
            round(float(euler_new[0]), 5),
            round(float(euler_new[1]), 5),
            round(float(euler_new[2]), 5),
        ]

        return ControllerStepState(
            pos_error=pos_error,
            rot_error=rot_error,
            force_exceeded=force_exceeded,
            gripper_width_m=gw,
            tcp_pose=tcp_list,
            holding_object_hint=holding_hint,
            max_contact_force_n=max_f,
        )

    # ------------------------------------------------------------------
    # Diagnostic Oracle-Sim Only Methods (STRICTLY BLOCKED when allow_sim_oracle=False!)
    # ------------------------------------------------------------------
    def _assert_oracle_allowed(self, method_name: str) -> None:
        if not self.allow_sim_oracle:
            raise PermissionError(
                f"LiberoHarnessEnv.{method_name}() is FORBIDDEN when allow_sim_oracle=False "
                f"(Real2Real pure visual RGB-D mode). Use VisualRGBDPerception instead!"
            )

    def _body_subtree_ids(self, root_bid: int) -> set:
        self._assert_oracle_allowed("_body_subtree_ids")
        cached = self._body_subtree_cache.get(root_bid)
        if cached is not None:
            return cached
        model = self.sim.model
        ids = {root_bid}
        for bid in range(model.nbody):
            p = bid
            while p > 0:
                if p == root_bid:
                    ids.add(bid)
                    break
                p = int(model.body_parentid[p])
        self._body_subtree_cache[root_bid] = ids
        return ids

    def _compute_aabb_for_bodies(
        self,
        body_ids: set,
        geom_name_filter: Optional[str] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        self._assert_oracle_allowed("_compute_aabb_for_bodies")
        model = self.sim.model
        data = self.sim.data
        mins = np.array([1e9, 1e9, 1e9], dtype=np.float64)
        maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
        found = False

        for gi in range(model.ngeom):
            if int(model.geom_bodyid[gi]) not in body_ids:
                continue
            if geom_name_filter is not None:
                gname = (model.geom_id2name(gi) or "").lower()
                if geom_name_filter not in gname:
                    continue
            gpos = data.geom_xpos[gi]
            gmat = data.geom_xmat[gi].reshape(3, 3)
            gtype = int(model.geom_type[gi])
            if gtype == 7:
                cached_g = self._geom_aabb_cache.get(gi)
                if (
                    cached_g is not None
                    and np.allclose(cached_g[0], gpos, atol=1e-4)
                    and np.allclose(cached_g[1], gmat, atol=1e-4)
                ):
                    g_min, g_max = cached_g[2], cached_g[3]
                else:
                    mid = int(model.geom_dataid[gi])
                    v_adr = int(model.mesh_vertadr[mid])
                    v_num = int(model.mesh_vertnum[mid])
                    if v_num <= 0:
                        continue
                    verts = model.mesh_vert[v_adr : v_adr + v_num]
                    w_verts = verts @ gmat.T + gpos
                    g_min = w_verts.min(axis=0)
                    g_max = w_verts.max(axis=0)
                    self._geom_aabb_cache[gi] = (gpos.copy(), gmat.copy(), g_min, g_max)
                mins = np.minimum(mins, g_min)
                maxs = np.maximum(maxs, g_max)
                found = True
            elif gtype == 6:
                sx, sy, sz = model.geom_size[gi]
                ext = np.abs(gmat) @ np.array([sx, sy, sz], dtype=np.float64)
                mins = np.minimum(mins, gpos - ext)
                maxs = np.maximum(maxs, gpos + ext)
                found = True
            elif gtype in (2, 3, 5):
                r = float(model.geom_size[gi][0])
                h = float(model.geom_size[gi][1]) if gtype != 2 else 0.0
                ext = np.abs(gmat) @ np.array([r, r, r + h], dtype=np.float64)
                mins = np.minimum(mins, gpos - ext)
                maxs = np.maximum(maxs, gpos + ext)
                found = True

        if not found:
            return None
        return self.world_to_frame(mins), self.world_to_frame(maxs)

    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Diagnostic oracle-only scene entity query (FORBIDDEN when allow_sim_oracle=False)."""
        self._assert_oracle_allowed("get_scene_entities")
        entities: List[Dict[str, Any]] = []
        raw = self.raw_env
        model = self.sim.model

        for name, obj in getattr(raw, "objects_dict", {}).items():
            try:
                rbid = int(model.body_name2id(obj.root_body))
            except Exception:
                continue
            aabb = self._compute_aabb_for_bodies(self._body_subtree_ids(rbid))
            if aabb is None:
                continue
            mn, mx = aabb
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 1e-4)
            entities.append(
                {
                    "mujoco_name": name,
                    "label": _clean_object_label(name),
                    "center": ctr,
                    "bbox_size": sz,
                    "z_min": float(mn[2]),
                    "z_top": float(mx[2]),
                    "aabb_min": mn,
                    "aabb_max": mx,
                    "is_fixture": False,
                }
            )

        for name, fix in getattr(raw, "fixtures_dict", {}).items():
            try:
                rbid = int(model.body_name2id(fix.root_body))
            except Exception:
                continue
            sub_ids = self._body_subtree_ids(rbid)
            aabb = self._compute_aabb_for_bodies(sub_ids)
            if aabb is None:
                continue
            mn, mx = aabb
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 1e-4)
            entities.append(
                {
                    "mujoco_name": name,
                    "label": _clean_object_label(name),
                    "center": ctr,
                    "bbox_size": sz,
                    "z_min": float(mn[2]),
                    "z_top": float(mx[2]),
                    "aabb_min": mn,
                    "aabb_max": mx,
                    "is_fixture": True,
                }
            )

        return entities


def __getattr__(name: str) -> Any:
    """Lazy re-export of standalone evaluator-only `EvaluatorDisturbanceHandle` from `eval_disturbance`."""
    if name == "EvaluatorDisturbanceHandle":
        try:
            from eval_disturbance import EvaluatorDisturbanceHandle
        except ImportError:
            from src.eval_disturbance import EvaluatorDisturbanceHandle
        return EvaluatorDisturbanceHandle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
