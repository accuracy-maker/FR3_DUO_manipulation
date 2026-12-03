"""Headless end-to-end verification of RRT-Connect planning, Ghost Preview, and Execution.

Verifies:
  1. Collision-aware RRT-Connect plans a complete Floor 1 -> Floor 2 -> Floor 3
     mission around the red shelf front baffle with zero hardcoded corridors.
  2. Ghost Preview renders the translucent cyan ghost FR3 Duo + ghost cube +
     glowing 3D planned RRT path BEFORE the real robot moves an inch.
  3. Real FR3 Duo robot executes that exact planned trajectory with zero drops,
     zero shelf/obstacle contacts, and clean final placement on Floor 3.
  4. Saves a 2x3 inspection sheet showing BOTH Ghost Preview frames (top row)
     and Real Robot Execution frames (bottom row)!
"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from bimanual_controller import BimanualShelfController
from ghost_renderer import GhostSceneBuilder, append_geoms_to_renderer_scene
from scene_builder import ShelfSceneParams, build_shelf_cube_spec, reset_to_ready_pose


def _render_with_ghost(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam_name: str,
    label: str,
    extra_geoms: list[mujoco.MjvGeom] | None = None,
) -> Image.Image:
  renderer.update_scene(data, camera=cam_name)
  if extra_geoms:
    append_geoms_to_renderer_scene(renderer.scene, extra_geoms)
  rgb = renderer.render()
  img = Image.fromarray(rgb)
  draw = ImageDraw.Draw(img)
  draw.rectangle([8, 8, 520, 38], fill=(18, 22, 28))
  draw.text((16, 15), label, fill=(245, 248, 252))
  return img


def main() -> None:
  params = ShelfSceneParams(enable_obstacle=True)
  spec = build_shelf_cube_spec(params)
  model = spec.compile()
  data = mujoco.MjData(model)
  reset_to_ready_pose(model, data, params)

  ctrl = BimanualShelfController(
      model,
      params,
      algorithm="RRT-Connect",
      speed_scale=1.0,
      ghost_speed=2.5,
      target_grasp_force_n=25.0,
      auto_execute_after_ghost=True,
      continuous_loop=False,
      async_planning=False,  # Deterministic synchronous solve for verification.
      seed=2,
  )
  ctrl.start_three_floor_tour(data, direction=1)

  if ctrl.mission is None or not ctrl.mission.stats.solved:
    raise RuntimeError(f"Planning failed: {ctrl._last_stats}")

  st = ctrl.mission.stats
  print(
      f"=== Planner Result ===\n"
      f"Algorithm:      {st.algorithm}\n"
      f"Solve time:     {st.planning_time_ms:.1f} ms\n"
      f"Nodes explored: {st.nodes_explored}\n"
      f"Waypoints:      {st.raw_waypoints} raw -> {st.smoothed_waypoints} smoothed\n"
      f"Path length:    {st.path_length_m:.3f} m\n"
      f"Min clearance:  {st.min_clearance_mm:.1f} mm\n"
      f"Obstacle:       {st.obstacle_active}"
  )

  renderer = None
  for gl_backend in ("egl", "osmesa"):
    try:
      renderer = mujoco.Renderer(model, height=480, width=640)
      break
    except Exception:
      os.environ["MUJOCO_GL"] = gl_backend

  ghost_builder = GhostSceneBuilder(model)
  dt = float(model.opt.timestep)
  t0_wall = time.perf_counter()

  # Capture 3 Ghost Preview frames (BEFORE robot moves!) + 3 Real Execution frames.
  ghost_shots: list[Image.Image] = []
  exec_shots: list[Image.Image] = []
  ghost_targets = [0.28, 0.52, 0.78]
  exec_targets = [0.30, 0.56, 0.99]
  ghost_idx = 0
  exec_idx = 0
  robot_moved_during_ghost = False
  q_start_ref = np.array(
      [data.qpos[a] for a in ctrl._qpos_addrs["left"] + ctrl._qpos_addrs["right"]]
  )

  total_shelf_arm_contacts = 0
  max_tilt_while_held = 0.0
  visited_floors: set[int] = set()
  stage_transitions: list[str] = []
  last_stage = ""

  max_steps = int(32.0 / dt)
  for step in range(max_steps):
    ctrl.step_control(data)
    mujoco.mj_step(model, data)

    if step % 20 == 0:
      tel = ctrl.read_telemetry(data)
      if tel.stage != last_stage:
        last_stage = tel.stage
        stage_transitions.append(f"t={tel.sim_time:5.2f}s -> {tel.stage} ({tel.phase})")

      if tel.stage == "previewing_ghost":
        q_now = np.array(
            [data.qpos[a] for a in ctrl._qpos_addrs["left"] + ctrl._qpos_addrs["right"]]
        )
        if float(np.max(np.abs(q_now - q_start_ref))) > 0.02:
          robot_moved_during_ghost = True
        if renderer is not None and ghost_idx < len(ghost_targets) and tel.ghost_progress >= ghost_targets[ghost_idx]:
          gf = ctrl.current_ghost_frame()
          assert gf is not None
          extra = ghost_builder.build_extra_geoms(
              show_ghost_robot=True,
              q_left=gf.q_left,
              q_right=gf.q_right,
              cube_pos=gf.cube_pos,
              gripper_cmd=gf.gripper_cmd,
              cube_path_xyz=ctrl.mission.cube_path_xyz,
              raw_cube_path_xyz=ctrl.mission.raw_cube_path_xyz,
              show_path_ribbon=True,
              show_raw_rrt_path=True,
              ghost_alpha=0.38,
          )
          lbl = f"GHOST PREVIEW {ghost_idx + 1}/3 ({int(tel.ghost_progress * 100)}%) — Robot Still"
          ghost_shots.append(_render_with_ghost(renderer, data, "shelf_overview_cam", lbl, extra))
          ghost_idx += 1

      elif tel.stage == "executing":
        total_shelf_arm_contacts += tel.shelf_arm_contacts
        visited_floors.add(tel.current_floor)
        if tel.holding_cube:
          max_tilt_while_held = max(max_tilt_while_held, tel.cube_tilt_deg)
        if renderer is not None and exec_idx < len(exec_targets) and tel.exec_progress >= exec_targets[exec_idx]:
          extra = ghost_builder.build_extra_geoms(
              show_ghost_robot=False,
              q_left=None,
              q_right=None,
              cube_pos=None,
              cube_path_xyz=ctrl.mission.cube_path_xyz,
              show_path_ribbon=True,
          )
          lbl = f"REAL EXECUTION {exec_idx + 1}/3 ({int(tel.exec_progress * 100)}%) — Floor {tel.current_floor}"
          exec_shots.append(_render_with_ghost(renderer, data, "shelf_overview_cam", lbl, extra))
          exec_idx += 1

      elif tel.stage == "complete":
        visited_floors.add(tel.current_floor)
        if renderer is not None and len(exec_shots) < 3:
          extra = ghost_builder.build_extra_geoms(
              show_ghost_robot=False,
              q_left=None,
              q_right=None,
              cube_pos=None,
              cube_path_xyz=ctrl.mission.cube_path_xyz,
              show_path_ribbon=True,
          )
          exec_shots.append(
              _render_with_ghost(renderer, data, "shelf_overview_cam", "REAL EXECUTION 3/3 — Placed on Floor 3", extra)
          )
        break

  # Passive settle check (0.5 s).
  for _ in range(250):
    ctrl.step_control(data)
    mujoco.mj_step(model, data)

  final_tel = ctrl.read_telemetry(data)
  cube_speed = float(np.linalg.norm(data.cvel[ctrl._cube_body_id]))
  f3_target = params.floor_cube_center(3)
  final_err = float(np.linalg.norm(np.array(final_tel.cube_pos) - f3_target))
  wall_s = time.perf_counter() - t0_wall

  print("\n=== Stage Transitions ===")
  for line in stage_transitions:
    print(" ", line)

  print("\n=== End-to-End Verification ===")
  print(f"Sim duration:              {final_tel.sim_time:.2f} s  (wall {wall_s:.2f} s)")
  print(f"Robot held still in ghost: {not robot_moved_during_ghost}")
  print(f"Visited floors:            {sorted(visited_floors)}")
  print(f"Final cube pos:            ({final_tel.cube_pos[0]:.4f}, {final_tel.cube_pos[1]:+.4f}, {final_tel.cube_pos[2]:.4f})")
  print(f"Floor 3 target pos:        ({f3_target[0]:.4f}, {f3_target[1]:+.4f}, {f3_target[2]:.4f})")
  print(f"Final placement error:     {final_err * 1000:.2f} mm")
  print(f"Final cube tilt:           {final_tel.cube_tilt_deg:.2f} deg")
  print(f"Final cube speed:          {cube_speed:.5f} m/s")
  print(f"Max tilt while held:       {max_tilt_while_held:.2f} deg")
  print(f"Arm-shelf/obs contacts:    {total_shelf_arm_contacts}")

  if renderer is not None and ghost_shots and exec_shots:
    out_dir = Path("/home/haitao/.gemini/antigravity-cli/brain/94679175-ddfb-4f66-a551-fc17054871b3/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = ghost_shots[0].size
    sheet = Image.new("RGB", (3 * w, 2 * h), (20, 22, 26))
    for i, im in enumerate(ghost_shots[:3]):
      sheet.paste(im, (i * w, 0))
    for i, im in enumerate(exec_shots[:3]):
      sheet.paste(im, (i * w, h))
    out_path = out_dir / "ghost_and_exec_sheet.png"
    sheet.save(out_path)
    print(f"Saved ghost + execution inspection sheet: {out_path}")
    renderer.close()

  passed = (
      not robot_moved_during_ghost
      and visited_floors == {1, 2, 3}
      and final_tel.current_floor == 3
      and final_err < 0.025
      and final_tel.cube_tilt_deg < 3.0
      and cube_speed < 0.01
      and total_shelf_arm_contacts == 0
  )
  print("RESULT:", "PASS" if passed else "FAIL")
  if not passed:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
