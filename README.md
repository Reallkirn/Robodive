<div align="center">

# Robodive

**Real-Time Zero-Oracle Robot-Use Agent Harness**

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Demo-2563EB?style=flat-square)](https://robodives.github.io/)
[![Zero Sim Oracle](https://img.shields.io/badge/Zero_Sim_Oracle-Pure_RGB--D_%2B_FK-059669?style=flat-square)](#zero-oracle-equivalence--independent-adversarial-audits)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-5_Unified-4F46E5?style=flat-square)](#benchmark-results)
[![Adversarial Audit](https://img.shields.io/badge/Anti--Hack_Audit-PASS-10B981?style=flat-square)](#independent-adversarial-anti-hack-audits-srcastra_hack_auditorpy)

</div>

## Fork updates · Local Qwen3-VL and instruction changes

This fork adds a separate [local LIBERO runner](scripts/run_local_qwen.sh). It can use Qwen3-VL-4B-Instruct offline to select a product, then compute a pick-and-place trajectory from RGB-D geometry. It also resolves Panda gripper names and controllers on robosuite 1.5.

| Option | What changes |
| --- | --- |
| `--modes pair` | Choose between enlarged product crops, or verify a single candidate. Generate eight motion phases locally. |
| `--on-change stock` (default) | Retain the original approach while the replacement plan is pending. |
| `--on-change slow` | Decelerate an open, empty gripper during approach when a new instruction arrives. |
| `--start-direct` | Start with streaming trajectory generation to test cancellation during decoding. |

See the [setup, Chinese walkthrough and paired results](docs/local_qwen_zh.md) for the exact task, commands, timing definitions and limitations. The upstream benchmarks and audits below cover the original system. The added runner is experimental and limited to simulated tabletop pick-and-place.

---

**Robodive** replaces stop-and-wait VLM robot turns with continuous three-clock full-duplex streaming execution. A single unified codebase drives single-arm and dual-arm manipulators purely from calibrated RGB-D cameras and joint encoders (`allow_sim_oracle=False`) across five embodied benchmarks and two frontier VLM families.

- **Three-Clock Streaming**: Cloud SSE planning (`0.4–1.3 Hz`), local SAM 3 RGB-D tracking (`5–30 Hz`), and $C^2$ trajectory blending (`50–100 Hz`) with `< 2 ms` mid-air stream abort.
- **Strict Real-Robot Equivalence**: Pure multi-view RGB-D + SAM 3 perception and `< 12 µm` encoder-only forward kinematics, with zero simulator object-state access.
- **One Codebase, Five Benchmarks**: Identical execution core across **Base LIBERO**, **LIBERO-Plus**, **LIBERO-Pro**, **RoboTwin 2.0**, and **RoboDojo** on **GPT-6.2 Astra** and **DeepSeek-V4.1-Flash**.

---

## Live Demos

| Mid-Flight 13.8 cm Target Tracking (`7.08 s`, 1 turn, zero stop) | 1× Real-Time Speedup: Legacy (`45.15 s`) vs. Robodive (`6.61 s`, **6.83× faster**) |
| :---: | :---: |
| ![Mid-Flight Chase](outputs/demos/demo_midflight_chase.gif) | ![1x Real-Time Race](outputs/demos/demo_race_6.83x.gif) |

> Full rollout archive (mid-air human intent redirect, dual-arm IsaacSim MP4s, disturbance recovery, and sanitized JSON traces): [**`cases/README.md`**](cases/README.md) · [**Interactive Project Page**](https://robodives.github.io/)

---

## System Architecture

<p align="center">
  <img src="assets/system_architecture.svg" width="100%" alt="Robodive Three-Clock Full-Duplex Streaming Architecture"/>
</p>

### How the Three Clocks Cooperate

1. **Decoupled Planning, Tracking, and Reflex Execution** (`src/harness_loop.py`, `src/async_clocks.py`, `src/streaming_otg.py`):
   - **Slow Clock (`0.4–1.3 Hz`)**: Streams `"phases"` first over Server-Sent Events (SSE). As soon as Phase 0 parses (`~120–225 ms` after first token), `Gateway Preview` validates kinematics and depth-ray free space, stamps monotonic `(plan_id, phase_id)` IDs, and dispatches motion while remaining phases decode in flight.
   - **Medium Clock (`5–30 Hz`)**: Runs open-vocabulary SAM 3 segmentation over calibrated multi-view RGB-D frames with encoder-FK link self-masking to extract 3D oriented bounding boxes, container rims, and RANSAC support planes, paired with a `< 10 ms` `160×160` ROI depth-patch servo.
   - **Fast Clock (`50–100 Hz`)**: Integrates $C^2$ bounded-jerk trajectories inside `SmoothHotSwapOTG` against a calibrated `SafetyEnvelope`, while proprioceptive watchdogs monitor robot-only inverse-dynamics external wrench (`tau_ext = tau_id_robot(q, dq, ddq) - qfrc_actuator`) and jaw aperture settlement.
2. **Causal Synchronization via `SharedControlState`**:
   - **Explicit `(plan_id, phase_id)` Contract**: Every execution tick carries its admitted `(plan_id, phase_id)` tuple; mismatched or stale commands fail closed without consuming steps or mutating arm routing.
   - **Contact-Commit Guard & Instant Cancellation**: Freezes active grasp/release jaw phases against mid-commit plan overwrites, bends free-space transits smoothly (`revision += 1`), and aborts active streams in `< 2 ms` via `cancel_active_plan()`.
3. **Cross-Platform Physical Foundations** (`src/visual_perception.py`, `src/libero_env.py`, `src/robotwin_env.py`, `src/robodojo_env.py`):
   - **Projective Depth-Ray Free-Space & Analytical Dual-Arm IK**: Verifies approach corridors directly against multi-camera metric depth rays and solves 6-DoF ARX X5 / ALOHA-AgileX kinematics analytically with continuous `yaw mod π` wrist branch selection.
   - **Controlled RTC & Proprioception Stream Ablation** ([report](outputs/ablation_rtc_proprio/summary.md)): Across an 80-episode ablation on `libero_goal` and `libero_10`, opt-in RTC handover matched baseline (`55.0%` vs. `55.0%`) while raw proprioceptive token streams reduced cache hit rate (`55.9% → 48.5%`) and completion (`40.0%`); both default to `False`.

---

## Benchmark Results

All evaluations strictly enforce **`allow_sim_oracle=False`**, official per-suite step caps, full scheduled denominators (`0` dropped trials), and external post-return `check_success()` grading. Latencies report mean completion time.

### 1. Five-Benchmark × Dual-Model Summary

| Benchmark | Robot & Simulator | Split | GPT-6.2 Astra | Astra Avg. Latency | DeepSeek-V4.1-Flash | DeepSeek Avg. Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Base LIBERO** | Franka Panda (MuJoCo) | 40 tasks | **`82.5%`** (`33/40`) | `14.1 s` | **`60.0%`** (`24/40`) | `30.3 s` |
| **Base LIBERO (Scaled)** | Franka Panda (MuJoCo) | 80 episodes | **`73.8%`** (`59/80`) | `14.3 s` | — | — |
| **LIBERO-Plus** | Franka Panda (MuJoCo) | 28 tasks (7 OOD axes) | **`67.9%`** (`19/28`) | `18.3 s` | **`42.9%`** (`12/28`) | `32.0 s` |
| **LIBERO-Pro** | Franka Panda (MuJoCo) | 32 tasks / Full 160\* | **`68.8%`** (`22/32`) · **`62.5%`** (`100/160`) | `28.6 s` · `16.3 s` | **`56.3%`** (`18/32`) | `29.7 s` |
| **RoboTwin 2.0** | Dual-Arm ALOHA-AgileX (SAPIEN) | 32 episodes\*\* | **`53.1%`** (`17/32`) | `27.9 s` | **`50.0%`** (`16/32`) | `27.8 s` |
| **RoboDojo** | Dual-Arm ARX X5 (IsaacSim 5.1) | 32 / 20 episodes | **`28.1%`** (`9/32`, score `34.5`) | `143.6 s` | **`20.0%`** (`4/20`, score `14.3`) | `136.8 s` |

<sub>\* Full 160-task LIBERO-Pro counts `1/160` transient storage mesh-read failure strictly as failed in the full 160 denominator (`100/160 = 62.5%`); all 32-task and 80-task (`49/80 = 61.3%` @ `16.6 s`) runs completed with zero errors. &nbsp;\*\* RoboTwin 2.0 invokes `check_success()` once after policy return with actuation revoked rather than mid-step latching. Per-benchmark traces: <a href="cases/README.md"><code>cases/README.md</code></a>.</sub>

### 2. Three-Way Streaming & Active-3D Ablations (`libero_spatial`, `N=10` Matched States)

| Controlled Ablation | Legacy Single-Move | Multi-Move 4-Phase | **Robodive Full (SSE + $C^2$ OTG)** | Avg. Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Streaming Speedup A** | `50%` (`5/10`) · `52.42 s` | `50%` (`5/10`) · `28.88 s` | **`100%`** (`10/10`) · **`5.80 s`** | **9.04×** |
| **Monotonic Streaming B** | `60%` (`6/10`) · `45.79 s` | `80%` (`8/10`) · `20.79 s` | **`100%`** (`10/10`) · **`6.57 s`** | **6.97×** |
| **Streaming Replication C** | `50%` (`5/10`) · `50.13 s` | `20%` (`2/10`) · `32.18 s` | **`100%`** (`10/10`) · **`6.43 s`** | **7.80×** |
| **Active 3D RGB-D Ablation** | `0%` (`0/10`) · `45.72 s` *(RGB only)* | `60%` (`6/10`) · `23.39 s` | **`100%`** (`10/10`) · **`6.61 s`** | **6.92×** |

---

## Zero-Oracle Equivalence & Independent Adversarial Audits

### Independent Adversarial Anti-Hack Audits (`src/astra_hack_auditor.py`)
Every core module, environment adapter, external evaluator, and launch script is audited line-by-line by an independent `GPT-6.2 Astra (reasoning.effort=high)` adversarial reviewer across **Category A** (zero simulator-state oracle leakage) and **Category B** (zero benchmark overfitting & closed execution invariants):

| Audited Package | Scope | Status | Cat-A / Cat-B | Audit Report |
| :--- | :--- | :---: | :---: | :--- |
| **1. LIBERO-Plus/Pro & Core Env** | `src/libero_env.py`, `src/eval_libero_plus_pro.py`, `scripts/launch_libero_plus_pro.sh` | **`PASS`** | **`0 / 0`** | [`libero_plus_pro_astra_anti_hack_audit.md`](outputs/audit/libero_plus_pro_astra_anti_hack_audit.md) |
| **2. RoboTwin 2.0 Adapter** | `src/robotwin_env.py`, `src/eval_robotwin.py`, `scripts/launch_robotwin_a800.sh` | **`PASS`**\* | **`0 / 0`** | [`robotwin_astra_anti_hack_audit.md`](outputs/audit/robotwin_astra_anti_hack_audit.md) |
| **3. RoboDojo Adapter** | `src/robodojo_env.py`, `src/eval_robodojo.py`, `scripts/launch_robodojo_rtx5000.sh`, `scripts/launch_robodojo_3090.sh` | **`PASS`**\* | **`0 / 0`** | [`robodojo_astra_anti_hack_audit.md`](outputs/audit/robodojo_astra_anti_hack_audit.md) |
| **4. Unified 7-File Core** | `src/harness_loop.py`, `src/streaming_otg.py`, `src/async_clocks.py`, `src/visual_perception.py`, `src/vlm_client.py`, `src/prompts.py`, `src/eval_libero.py` | **`PASS`**\* | **`0 / 0`** | [`astra_anti_hack_audit.md`](outputs/audit/astra_anti_hack_audit.md) |

<sub>\* Package 1 matches its live-disk SHA-256 canonical `0/0` report verbatim; Packages 2–4 hold canonical `PASS` baselines while delta re-certification completes on the explicit `(plan_id, phase_id)` contract (`204/204` unit tests green). Hardware deployment notes (Category C) are recorded as non-blocking advisories inside each report.</sub>

### Live Poisoned-Oracle Verification & Cryptographic Vision Attestation
- **Poisoned-Oracle Runtime Audit**: Replacing `objects_dict`, `fixtures_dict`, `object_states_dict`, `_check_success()`, and non-robot `get_joint_qpos()` with runtime traps across all four LIBERO suites yields **0 violations** (`allow_sim_oracle=False`), raises `PermissionError` on `get_scene_entities()`, rejects uncalibrated planes (`SafetyEnvelope(z_min=NaN)`), and matches encoder-only FK to `< 12 µm`.
- **Cryptographic SAM 3 Attestation**: `src/vision_server.py` attests SHA-256 digests of both server code and loaded `facebook/sam3` weights (`expected_vision_weights_sha256`) in every evaluation manifest.

---

## Quick Start

### 1. Configure Environment Variables
```bash
export NOVITA_API_KEY="your-api-key"
export SKYDIVE_VLM_BASE_URL="https://api.novita.ai/v3/openai"   # optional override

export SAM3_MODEL_DIR="/path/to/facebook/sam3"
export LIBERO_REPO="/path/to/LIBERO"
export LIBERO_CONFIG_PATH="$HOME/.libero"
export SKYDIVE_VISION_URLS="http://127.0.0.1:18900"
```

### 2. Launch the Persistent SAM 3 Vision Server
```bash
./scripts/launch_vision_fleet.sh start --gpus 0 --base-port 18900
```

### 3. Run Pure-Visual Evaluations (`allow_sim_oracle=False` Default)
```bash
# Base LIBERO (all 4 suites, official step caps)
python3 src/eval_libero.py --suite all4 --trials 1 --perception-mode visual_rgbd \
  --model openai/gpt-6.2-astra --max-turns 24 --output-dir outputs/libero_eval

# LIBERO-Plus & LIBERO-Pro
./scripts/launch_libero_plus_pro.sh --benchmark libero_plus --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/libero_plus_eval
./scripts/launch_libero_plus_pro.sh --benchmark libero_pro --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/libero_pro_eval

# RoboTwin 2.0 (Dual-Arm ALOHA-AgileX, SAPIEN)
./scripts/launch_robotwin_a800.sh --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/robotwin_eval

# RoboDojo (Dual-Arm ARX X5, IsaacSim 5.1.0)
./scripts/launch_robodojo_rtx5000.sh --model openai/gpt-6.2-astra \
  --max-turns 32 --output-dir outputs/robodojo_eval
```

### 4. Run Unit Tests & Adversarial Self-Audit
```bash
pytest -q tests/
python3 src/astra_hack_auditor.py --files src/harness_loop.py src/streaming_otg.py \
  --output-prefix outputs/audit/my_audit
```

---

## Repository Structure

```text
Robodive/
├── assets/system_architecture.svg  # Vector 3-clock full-duplex architecture diagram
├── docs/                           # Interactive GitHub Pages project showcase
├── src/
│   ├── harness_loop.py             # Unified SSE streaming & 3-clock execution core
│   ├── streaming_otg.py            # C² SmoothHotSwapOTG & calibrated SafetyEnvelope
│   ├── async_clocks.py             # SharedControlState & Contact-Commit Guard
│   ├── visual_perception.py        # Calibrated multi-view RGB-D + SAM 3 3D geometry & ROI servo
│   ├── vision_server.py            # SHA-256 attested BF16 SAM 3 HTTP vision service
│   ├── vlm_client.py               # Incremental SSE streaming VLM client (Astra & DeepSeek)
│   ├── prompts.py                  # Compact phase schema & multi-benchmark tool definitions
│   ├── libero_env.py               # Base LIBERO / LIBERO-Plus / LIBERO-Pro adapter
│   ├── robotwin_env.py             # RoboTwin 2.0 dual-arm ALOHA-AgileX adapter
│   ├── robodojo_env.py             # RoboDojo dual-arm ARX X5 adapter (analytical X5Kinematics)
│   ├── eval_*.py                   # External post-return evaluators with manifest integrity checks
│   └── astra_hack_auditor.py       # Automated adversarial anti-hack & anti-overfitting auditor
├── scripts/                        # Multi-GPU vision fleet & benchmark launchers
├── tests/                          # 204 offline unit & execution-contract regression tests
├── cases/                          # Curated sanitized 5-benchmark showcase traces, GIFs & MP4s
└── outputs/                        # Canonical audit reports, RTC ablation & streaming demo GIFs
```

---

## Core Contributors

- [**Yancheng Li**](https://github.com/yanchengli3372637603-art) (`@yanchengli3372637603-art`)
- [**Chengzhuo Tong**](https://github.com/VisionChengzhuo) (`@VisionChengzhuo`)
- [**Zhipeng Xu**](https://github.com/ZhipengXx) (`@ZhipengXx`)
- [**Lingfeng He**](https://github.com/HHHLF) (`@HHHLF`)
