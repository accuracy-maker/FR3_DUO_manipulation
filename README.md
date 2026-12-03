# FR3 Duo Bimanual 3-Floor Shelf Manipulation (MuJoCo)

> **Note:** This project is an experimental trial built with **Google's Robotics Plugin** for Antigravity (`fr3-duo-control`, `mujoco-studio-sidecar`, `mujoco-studio`, `mujoco-gui`, and MuJoCo asset standards).

## Demo

[![FR3 Duo Bimanual 3-Floor Shelf Manipulation Demo](https://img.youtube.com/vi/m4uBR5v1aXE/hqdefault.jpg)](https://youtu.be/m4uBR5v1aXE)

*Click the image above to watch the full simulation demo on [YouTube](https://youtu.be/m4uBR5v1aXE).*

## Overview

A MuJoCo 4.1 physics simulation of a **Franka Research 3 Duo (`fr3_duo`)** dual-arm robot (two 7-DoF FR3 arms with Robotiq 2F-85 grippers) cooperatively grasping a `64 mm` cube and transporting it across a **3-floor shelving unit** while avoiding a toggleable shelf-front obstacle.

### Key Features
- **Collision-Aware Sampling-Based Motion Planning**: Selectable **`RRT-Connect`** and **`Bi-RRT*`** for closed-chain bimanual cube transport, plus **14-DoF joint-space `RRT-Connect`** for free-space approach and retract—with zero hardcoded intermediate shelf corridors.
- **Exact MuJoCo Collision Checking**: Runs native C `mj_collision` on a private margin-inflated `MjModel` copy (`15 mm` shelf margin, `22 mm` obstacle margin, `8 mm` cube margin) using settled 4-bar Robotiq 2F-85 open/pinched gripper states.
- **Redundant 7-DoF Arm IK**: 6-DoF damped-least-squares (DLS) `pinch_site` IK (`6 × 7` Jacobian per arm) with nullspace posture regularization (`DEFAULT_REST_POSE_RAD`) and mirror-symmetric elbow-up grasp frames.
- **Open-Jaw Pinch & Closed-Loop Force Control**: Both Robotiq 2F-85 grippers open wide (`85.2 mm`), straddle the cube's `+X`/`-X` faces, close until pad contact, and regulate clamping force via an asymmetric PI force controller (`mj_contactForce` feedback with a slip-safe closure floor).
- **3D Ghost Motion Preview Before Execution**: Animates a full-mesh translucent ghost FR3 Duo (with animated open/closing 4-bar jaws), ghost cube, and planned 3D trajectory ribbon while the real robot holds stationary—supporting **Plan Only (Ghost)**, **Plan + Execute**, **Execute Plan**, **Replay Ghost**, **Scrub Ghost**, **Reset**, and live **Enable/Disable Shelf Obstacle** controls via GUI panels.

---

## Setup

Create a Python virtual environment (Python 3.12 tested) and install dependencies:

```bash
cd /home/haitao/dual_arms_project
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install "mujoco>=4.0.1" numpy scipy pillow
```

*`mujoco_menagerie` (`franka_fr3_duo` and `robotiq_2f85`) is sparse-cloned and cached automatically in `~/.cache/mujoco_menagerie` on first run via the `fr3-duo-control` skill helper.*

---

## How to Run

### 1. Classic `mujoco.viewer` + GUI Control Panel (Recommended for Local Desktop)
Opens the native `mujoco.viewer` 3D window together with a companion Tkinter control panel (no keyboard shortcuts needed):

```bash
cd /home/haitao/dual_arms_project
.venv/bin/python run_viewer.py
```

Optional flags:
```bash
.venv/bin/python run_viewer.py --algorithm RRT* --ghost-speed 2.0
.venv/bin/python run_viewer.py --no-obstacle
```

### 2. MuJoCo Studio Viewer (Browser or Native, Built-In Dear ImGui Panel)
```bash
cd /home/haitao/dual_arms_project
# Web viewer (browser):
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=sim_plugin.py,viewer_plugin.py \
  --gfx=web --port=0 --hot_reload=all

# Native desktop window (OpenGL / Vulkan):
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=sim_plugin.py,viewer_plugin.py \
  --gfx=opengl --hot_reload=all
```
Open the printed `http://localhost:<port>/` URL when using `--gfx=web`.

### 3. Headless End-to-End Verification
Runs a full `Floor 1 -> Floor 2 -> Floor 3` RRT-Connect plan, ghost-preview hold check, and physical execution check without opening a window:

```bash
cd /home/haitao/dual_arms_project
.venv/bin/python verify_simulation.py
```

---

## GUI Panel Controls
- **Goal**: `3-Floor Tour`, `Floor 1 (Bottom)`, `Floor 2 (Middle)`, `Floor 3 (Top)`
- **Planner**: `RRT-Connect` / `RRT*`
- **Plan Only (Ghost)**: Plans a collision-free path and loops the 3D ghost preview without moving the real robot
- **Plan + Execute**: Plans, previews the ghost once, then executes on the real FR3 Duo
- **Execute Plan / Replay Ghost / Replan / Pause / Reset**: Full workflow control
- **Enable / Disable Shelf Obstacle & Obstacle Y**: Live obstacle toggling and repositioning
- **Sliders**: Ghost Scrub, Ghost Speed, Exec Speed, Target Grasp Force (`10–50 N`)

---

## File Structure

```text
dual_arms_project/
├── README.md                 # Project documentation
├── scene_builder.py          # Procedural MjSpec builder (FR3 Duo + 3-floor shelves + obstacle + cube)
├── bimanual_planner.py       # 6-DoF DLS IK, MuJoCo collision checker, RRT-Connect, Bi-RRT*, 14-DoF joint RRT, smoothing
├── bimanual_controller.py    # Async planner worker, preview/execute state machine, closed-loop PI gripper force control
├── ghost_renderer.py         # Translucent full-mesh ghost FR3 Duo (animated 4-bar jaws) & 3D path ribbon overlay
├── messages.py               # Studio Snapshot/Event IPC dataclasses
├── sim_plugin.py             # MuJoCo Studio simulation-thread plugin (hot-reloadable)
├── viewer_plugin.py          # MuJoCo Studio viewer-thread Dear ImGui panel & ghost overlay (hot-reloadable)
├── run_viewer.py             # Classic mujoco.viewer launcher with companion Tkinter GUI control panel
├── verify_simulation.py      # Headless verification script (metrics + keyframe sheet export)
└── .venv/                    # Local Python virtual environment
```

---

## Verification Benchmark (Active Shelf Obstacle)
Tested across 10 seeds (`5× RRT-Connect` + `5× Bi-RRT*`, full `Floor 1 -> 2 -> 3` tour):
- **Success rate**: `10/10` (`5/5` RRT-Connect, `5/5` Bi-RRT\*)
- **Solve time**: `0.8–1.3 s` (`RRT-Connect`), `1.0–2.2 s` (`Bi-RRT*`)
- **Final Floor 3 placement error**: `0.20–1.30 mm` (`0.00°` final tilt, `0.00000 m/s` settled speed)
- **Max cube tilt while carried**: `0.25°–2.85°`
- **Collisions**: `0` cube–obstacle hits, `0` arm–shelf hits
