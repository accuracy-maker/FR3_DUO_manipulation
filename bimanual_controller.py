"""Bimanual FR3 Duo planned-trajectory controller with Ghost Preview state machine.

Orchestrates:
  PLANNING (async RRT-Connect / RRT* worker)
    -> PREVIEWING_GHOST (real robot holds still while ghost animates the plan!)
    -> EXECUTING (real FR3 Duo executes the exact planned collision-free path)
    -> COMPLETE (loops or waits for next target floor command)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
import threading

import mujoco
import numpy as np

_FR3_SCRIPTS_DIR = (
    Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "robotics"
    / "skills"
    / "fr3-duo-control"
    / "scripts"
)
if _FR3_SCRIPTS_DIR.is_dir() and str(_FR3_SCRIPTS_DIR) not in sys.path:
  sys.path.insert(0, str(_FR3_SCRIPTS_DIR))

from bimanual_planner import (  # noqa: E402
    AlgorithmName,
    BimanualMotionPlanner,
    GRIPPER_CMD_CLAMP,
    GRIPPER_CMD_OPEN,
    PlannedFrame,
    PlannedMission,
    PlanningStats,
)
from fr3_mjcf import (  # noqa: E402
    DEFAULT_REST_POSE_RAD,
    arm_joint_qpos_and_dof_addrs,
)
from scene_builder import ShelfSceneParams  # noqa: E402


@dataclasses.dataclass
class ControllerTelemetry:
  """Snapshot of live simulation, planner, and ghost preview state."""

  stage: str = "idle"  # idle | planning | previewing_ghost | executing | complete | failed
  phase: str = "ready"
  algorithm: str = "RRT-Connect"
  current_floor: int = 1
  target_floor: int = 3
  holding_cube: bool = False
  completed_tours: int = 0
  cube_pos: tuple[float, float, float] = (0.66, 0.0, 0.087)
  cube_tilt_deg: float = 0.0
  left_pad_force_n: float = 0.0
  right_pad_force_n: float = 0.0
  target_grasp_force_n: float = 25.0
  shelf_arm_contacts: int = 0
  sim_time: float = 0.0
  running: bool = True
  ghost_progress: float = 0.0
  exec_progress: float = 0.0
  plan_time_ms: float = 0.0
  plan_nodes: int = 0
  plan_raw_wp: int = 0
  plan_smooth_wp: int = 0
  plan_length_m: float = 0.0
  plan_min_clearance_mm: float = 0.0
  plan_message: str = ""


class BimanualShelfController:
  """Plans collision-free trajectories, previews ghost motion, then executes."""

  def __init__(
      self,
      model: mujoco.MjModel,
      params: ShelfSceneParams,
      *,
      algorithm: AlgorithmName = "RRT-Connect",
      speed_scale: float = 1.0,
      ghost_speed: float = 2.2,
      target_grasp_force_n: float = 25.0,
      auto_execute_after_ghost: bool = True,
      continuous_loop: bool = True,
      async_planning: bool = True,
      seed: int = 42,
  ) -> None:
    self.model = model
    self.params = params
    self.algorithm: AlgorithmName = algorithm
    self.speed_scale = float(np.clip(speed_scale, 0.25, 2.5))
    self.ghost_speed = float(np.clip(ghost_speed, 0.5, 5.0))
    self.target_grasp_force_n = float(np.clip(target_grasp_force_n, 8.0, 60.0))
    self.auto_execute_after_ghost = bool(auto_execute_after_ghost)
    self.continuous_loop = bool(continuous_loop)
    self.async_planning = bool(async_planning)
    self._seed = int(seed)

    self._qpos_addrs = {
        "left": arm_joint_qpos_and_dof_addrs(model, "left")[0],
        "right": arm_joint_qpos_and_dof_addrs(model, "right")[0],
    }
    self._cube_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "target_cube"
    )
    self._cube_geoms = self._find_geom_ids("target_cube")
    self._shelf_geoms = self._find_geom_ids("shelf_")
    self._left_pad_geoms = self._find_geom_ids("left/robotiq_gripper_left/")
    self._right_pad_geoms = self._find_geom_ids("right/robotiq_gripper_right/")
    self._arm_geoms = self._find_geom_ids("left/") | self._find_geom_ids("right/")

    self._q_cmd = {
        "left": np.array(DEFAULT_REST_POSE_RAD["left"], dtype=np.float64),
        "right": np.array(DEFAULT_REST_POSE_RAD["right"], dtype=np.float64),
    }
    self._grip_cmd_left: float = GRIPPER_CMD_OPEN
    self._grip_cmd_right: float = GRIPPER_CMD_OPEN
    self._grip_floor_left: float = 0.0
    self._grip_floor_right: float = 0.0
    self._filt_force_left: float = 0.0
    self._filt_force_right: float = 0.0
    self._force_int_left: float = 0.0
    self._force_int_right: float = 0.0

    # Mission & preview state.
    self.stage: str = "idle"
    self.running = True
    self.active_mode: str = "tour"
    self.target_floor: int = 3
    self.completed_tours: int = 0
    self._tour_direction: int = 1
    self._last_phase: str = "ready"
    self._holding_cube: bool = False
    self._plan_execute_after: bool = bool(auto_execute_after_ghost)

    self.mission: PlannedMission | None = None
    self._mission_version: int = 0
    self._ghost_time_s: float = 0.0
    self._ghost_manual_progress: float | None = None
    self._exec_time_s: float = 0.0
    self._post_complete_wait_s: float = 0.0
    self._last_stats: PlanningStats = PlanningStats(algorithm=algorithm)

    # Async planner worker state.
    self._plan_lock = threading.Lock()
    self._plan_thread: threading.Thread | None = None
    self._pending_mission: PlannedMission | None = None
    self._plan_token: int = 0
    self._last_request: tuple[int, list[int]] | None = None

  def _find_geom_ids(self, substring: str) -> set[int]:
    ids: set[int] = set()
    for gid in range(self.model.ngeom):
      name = self.model.geom(gid).name
      if name and substring in name:
        ids.add(gid)
    return ids

  def _read_current_q(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    ql = np.array([data.qpos[a] for a in self._qpos_addrs["left"]], dtype=np.float64)
    qr = np.array([data.qpos[a] for a in self._qpos_addrs["right"]], dtype=np.float64)
    return ql, qr

  def detect_cube_floor(self, data: mujoco.MjData) -> int:
    cube_z = float(data.xpos[self._cube_body_id][2])
    floor_centers = [
        z + 0.5 * self.params.cube_size for z in self.params.floor_top_zs
    ]
    return int(np.argmin([abs(cube_z - zc) for zc in floor_centers])) + 1

  def reset_idle(self, data: mujoco.MjData) -> None:
    """Cancels any active plan/motion and holds cleanly in IDLE."""
    self._plan_token += 1
    with self._plan_lock:
      self._pending_mission = None
    ql_now, qr_now = self._read_current_q(data)
    self._q_cmd["left"] = ql_now.copy()
    self._q_cmd["right"] = qr_now.copy()
    self._grip_cmd_left = GRIPPER_CMD_OPEN
    self._grip_cmd_right = GRIPPER_CMD_OPEN
    self._grip_floor_left = 0.0
    self._grip_floor_right = 0.0
    self._filt_force_left = 0.0
    self._filt_force_right = 0.0
    self._force_int_left = 0.0
    self._force_int_right = 0.0
    self.mission = None
    self.stage = "idle"
    self._last_phase = "idle (ready)"
    self._holding_cube = False
    self._ghost_time_s = 0.0
    self._ghost_manual_progress = None
    self._exec_time_s = 0.0
    self._post_complete_wait_s = 0.0
    self._last_stats = PlanningStats(
        algorithm=self.algorithm,
        src_floor=self.detect_cube_floor(data),
        dst_floor=self.detect_cube_floor(data),
        obstacle_active=bool(self.params.enable_obstacle),
        message="Reset complete. Click Plan Only or Plan + Execute.",
    )

  def plan_target(
      self,
      data: mujoco.MjData,
      target: str,
      *,
      execute_after_preview: bool,
  ) -> None:
    """Plans a mission for `target` ('tour' | 'floor_1' | 'floor_2' | 'floor_3').

    If `execute_after_preview` is False, enters Plan-Only mode (ghost preview
    loops while the real robot stays still until Execute Plan is clicked).
    If True, previews the ghost once and then automatically executes.
    """
    self._plan_execute_after = bool(execute_after_preview)
    self.running = True
    if target == "tour":
      self.start_three_floor_tour(data)
    elif target in ("floor_1", "floor_2", "floor_3"):
      floor_idx = int(target.split("_")[1])
      self.start_move_to_floor(data, floor_idx)
    else:
      self.start_three_floor_tour(data)

  def start_three_floor_tour(
      self,
      data: mujoco.MjData,
      *,
      direction: int | None = None,
      execute_after_preview: bool | None = None,
  ) -> None:
    """Plans a collision-free multi-floor tour (1 -> 2 -> 3 or 3 -> 2 -> 1)."""
    if execute_after_preview is not None:
      self._plan_execute_after = bool(execute_after_preview)
    self.active_mode = "tour"
    src_floor = self.detect_cube_floor(data)
    if direction is None:
      direction = 1 if src_floor <= 2 else -1
    self._tour_direction = direction
    if direction > 0:
      if src_floor == 1:
        visit = [2, 3]
      elif src_floor == 2:
        visit = [3]
      else:
        visit = [2, 1]
        self._tour_direction = -1
    else:
      visit = [2, 1] if src_floor == 3 else [1]
    self.target_floor = visit[-1]
    self._launch_planning(data, src_floor, visit)

  def start_move_to_floor(
      self,
      data: mujoco.MjData,
      dst_floor: int,
      *,
      execute_after_preview: bool | None = None,
  ) -> None:
    """Plans a collision-free transfer to `dst_floor` (1, 2, or 3)."""
    if dst_floor not in (1, 2, 3):
      return
    if execute_after_preview is not None:
      self._plan_execute_after = bool(execute_after_preview)
    self.active_mode = "goto"
    src_floor = self.detect_cube_floor(data)
    self.target_floor = dst_floor
    self._launch_planning(data, src_floor, [dst_floor])

  def replan_current(self, data: mujoco.MjData) -> None:
    """Re-runs the sampling-based planner with a new random seed."""
    self._seed += 1
    if self._last_request is not None:
      _, visit = self._last_request
      src_floor = self.detect_cube_floor(data)
      self._launch_planning(data, src_floor, list(visit))
    else:
      self.start_three_floor_tour(data)

  def approve_execute(self) -> None:
    """Begins physical robot execution of the currently previewed plan."""
    if self.mission is not None and self.mission.stats.solved:
      self._ghost_manual_progress = None
      self._exec_time_s = 0.0
      self.stage = "executing"

  def replay_ghost(self) -> None:
    """Replays the ghost preview from the start while holding the robot still."""
    if self.mission is not None and self.mission.stats.solved:
      self._ghost_manual_progress = None
      self._ghost_time_s = 0.0
      self.stage = "previewing_ghost"

  def set_manual_ghost_progress(self, progress: float | None) -> None:
    """Lets the user scrub the ghost preview timeline manually."""
    if progress is None:
      self._ghost_manual_progress = None
    else:
      self._ghost_manual_progress = float(np.clip(progress, 0.0, 1.0))
      if self.mission is not None and self.mission.total_duration_s > 0.0:
        self._ghost_time_s = self._ghost_manual_progress * self.mission.total_duration_s

  def _launch_planning(
      self, data: mujoco.MjData, src_floor: int, visit_floors: list[int]
  ) -> None:
    ql_now, qr_now = self._read_current_q(data)
    cube_now = data.xpos[self._cube_body_id].copy()
    self._q_cmd["left"] = ql_now.copy()
    self._q_cmd["right"] = qr_now.copy()
    self._last_request = (src_floor, list(visit_floors))

    self._plan_token += 1
    token = self._plan_token
    algo = self.algorithm
    seed = self._seed
    self._seed += 1

    self.stage = "planning"
    self._last_phase = f"planning_{algo.lower().replace('*', 'star')}"
    self._holding_cube = False
    self._ghost_time_s = 0.0
    self._ghost_manual_progress = None
    self._exec_time_s = 0.0
    self._post_complete_wait_s = 0.0
    self._last_stats = PlanningStats(
        algorithm=algo,
        src_floor=src_floor,
        dst_floor=visit_floors[-1],
        obstacle_active=bool(self.params.enable_obstacle),
        message=f"Running {algo} collision-aware search...",
    )

    def _worker() -> None:
      # Retry once with an alternate seed if a random tree gets unlucky.
      best: PlannedMission | None = None
      for attempt in range(3):
        planner = BimanualMotionPlanner(
            self.model,
            self.params,
            safety_margin_m=0.015,
            obstacle_margin_m=0.022,
            seed=seed + 17 * attempt,
        )
        m = planner.plan_mission(
            ql_now,
            qr_now,
            cube_now,
            src_floor=src_floor,
            visit_floors=visit_floors,
            algorithm=algo,
        )
        best = m
        if m.stats.solved:
          break
      with self._plan_lock:
        if token == self._plan_token:
          self._pending_mission = best

    if self.async_planning:
      self._plan_thread = threading.Thread(target=_worker, daemon=True)
      self._plan_thread.start()
    else:
      _worker()
      self._poll_pending_mission()

  def _poll_pending_mission(self) -> None:
    with self._plan_lock:
      pending = self._pending_mission
      self._pending_mission = None
    if pending is None:
      return
    self._last_stats = pending.stats
    if pending.stats.solved and pending.frames:
      self.mission = pending
      self._mission_version += 1
      self._ghost_time_s = 0.0
      self._exec_time_s = 0.0
      self.stage = "previewing_ghost"
      self._last_phase = f"ghost_preview ({pending.stats.algorithm})"
    else:
      self.mission = None
      self.stage = "failed"
      self._last_phase = "planning_failed"

  def sample_mission_frame(self, t_s: float) -> PlannedFrame | None:
    """Linearly interpolates `self.mission` at time `t_s`."""
    m = self.mission
    if m is None or not m.frames:
      return None
    frames = m.frames
    if t_s <= frames[0].time_s:
      return frames[0]
    if t_s >= frames[-1].time_s:
      return frames[-1]

    # Binary search on monotonic frame times.
    lo, hi = 0, len(frames) - 1
    while lo + 1 < hi:
      mid = (lo + hi) // 2
      if frames[mid].time_s <= t_s:
        lo = mid
      else:
        hi = mid
    fa, fb = frames[lo], frames[hi]
    dt = max(fb.time_s - fa.time_s, 1e-9)
    alpha = float(np.clip((t_s - fa.time_s) / dt, 0.0, 1.0))
    return PlannedFrame(
        time_s=t_s,
        phase=fb.phase,
        q_left=(1.0 - alpha) * fa.q_left + alpha * fb.q_left,
        q_right=(1.0 - alpha) * fa.q_right + alpha * fb.q_right,
        gripper_cmd=(1.0 - alpha) * fa.gripper_cmd + alpha * fb.gripper_cmd,
        cube_pos=(1.0 - alpha) * fa.cube_pos + alpha * fb.cube_pos,
        holding_cube=fb.holding_cube,
    )

  def current_ghost_frame(self) -> PlannedFrame | None:
    """Returns the current animated ghost pose (during preview) or goal pose."""
    if self.mission is None or not self.mission.frames:
      return None
    if self.stage == "previewing_ghost":
      return self.sample_mission_frame(self._ghost_time_s)
    return self.mission.frames[-1]

  def step_control(self, data: mujoco.MjData) -> None:
    """Advances state machine and writes `data.ctrl` (`PreStepEvent`)."""
    dt = float(self.model.opt.timestep)
    self._poll_pending_mission()

    if not self.running:
      self._apply_ctrl(data)
      return

    if self.stage == "idle":
      # Stay parked and ready until the user triggers Plan Only or Plan + Execute.
      self._apply_ctrl(data)
      return

    if self.stage == "planning" or self.stage == "failed":
      # Real robot holds safely still while RRT plans.
      self._apply_ctrl(data)
      return

    if self.stage == "previewing_ghost":
      # Real robot holds completely still while the ghost animates the motion!
      self._apply_ctrl(data)
      if self.mission is not None and self.mission.total_duration_s > 0.0:
        if self._ghost_manual_progress is None:
          self._ghost_time_s += dt * self.ghost_speed
          if self._ghost_time_s >= self.mission.total_duration_s:
            if self._plan_execute_after:
              self._ghost_time_s = self.mission.total_duration_s
              self._exec_time_s = 0.0
              self.stage = "executing"
            else:
              # Loop the ghost preview cleanly while waiting for user approval.
              self._ghost_time_s = 0.0
        gf = self.sample_mission_frame(self._ghost_time_s)
        if gf is not None:
          self._last_phase = f"ghost: {gf.phase}"
      return

    if self.stage == "executing":
      if self.mission is None or not self.mission.frames:
        self.stage = "complete"
        self._apply_ctrl(data)
        return
      self._exec_time_s += dt * self.speed_scale
      frame = self.sample_mission_frame(self._exec_time_s)
      if frame is not None:
        self._q_cmd["left"] = frame.q_left.copy()
        self._q_cmd["right"] = frame.q_right.copy()
        self._last_phase = frame.phase
        self._holding_cube = frame.holding_cube
        self._update_gripper_force_control(data, dt, holding=frame.holding_cube)
      self._apply_ctrl(data)
      if self._exec_time_s >= self.mission.total_duration_s:
        self.stage = "complete"
        self._holding_cube = False
        self._last_phase = "complete"
        self._post_complete_wait_s = 0.0
      return

    if self.stage == "complete":
      self._apply_ctrl(data)
      self._post_complete_wait_s += dt
      if (
          self.active_mode == "tour"
          and self.continuous_loop
          and self._plan_execute_after
          and self._post_complete_wait_s >= 0.8
      ):
        self.completed_tours += 1
        self.start_three_floor_tour(
            data, direction=-self._tour_direction, execute_after_preview=True
        )

  def _measure_pad_forces(self, data: mujoco.MjData) -> tuple[float, float]:
    """Returns `(left_normal_force_n, right_normal_force_n)` on target_cube."""
    left_force = 0.0
    right_force = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for idx in range(data.ncon):
      con = data.contact[idx]
      g1, g2 = int(con.geom1), int(con.geom2)
      if (g1 in self._cube_geoms and g2 in self._left_pad_geoms) or (
          g2 in self._cube_geoms and g1 in self._left_pad_geoms
      ):
        mujoco.mj_contactForce(self.model, data, idx, cf)
        left_force += max(0.0, float(cf[0]))
      elif (g1 in self._cube_geoms and g2 in self._right_pad_geoms) or (
          g2 in self._cube_geoms and g1 in self._right_pad_geoms
      ):
        mujoco.mj_contactForce(self.model, data, idx, cf)
        right_force += max(0.0, float(cf[0]))
    return left_force, right_force

  def _update_gripper_force_control(
      self, data: mujoco.MjData, dt: float, *, holding: bool
  ) -> None:
    """Closed-loop asymmetric PI gripper force controller with slip-safe floor."""
    if not holding:
      # Smoothly open both Robotiq 2F-85 jaws wide to 85 mm.
      open_rate = 240.0 * dt
      self._grip_cmd_left = max(GRIPPER_CMD_OPEN, self._grip_cmd_left - open_rate)
      self._grip_cmd_right = max(GRIPPER_CMD_OPEN, self._grip_cmd_right - open_rate)
      self._grip_floor_left = 0.0
      self._grip_floor_right = 0.0
      self._filt_force_left = 0.0
      self._filt_force_right = 0.0
      self._force_int_left = 0.0
      self._force_int_right = 0.0
      return

    fl_raw, fr_raw = self._measure_pad_forces(data)
    alpha = min(1.0, dt / 0.030)
    self._filt_force_left += alpha * (fl_raw - self._filt_force_left)
    self._filt_force_right += alpha * (fr_raw - self._filt_force_right)

    f_ref = self.target_grasp_force_n
    # Two-stage closed-loop gripper control per arm:
    #   1) Before contact (F < 1.5 N): close smoothly until pads touch cube.
    #   2) In contact: asymmetric PI force regulation around target_grasp_force_n
    #      with a slip-safe closure floor so transient inertial force spikes
    #      never accidentally open the jaws wider than the cube in mid-air.
    for side in ("left", "right"):
      f_meas = self._filt_force_left if side == "left" else self._filt_force_right
      cmd = self._grip_cmd_left if side == "left" else self._grip_cmd_right
      floor = self._grip_floor_left if side == "left" else self._grip_floor_right
      f_int = self._force_int_left if side == "left" else self._force_int_right

      if f_meas < 1.5:
        cmd = min(215.0, cmd + 185.0 * dt)
        f_int = 0.0
      else:
        if floor <= 1.0 and f_meas >= 0.5 * f_ref:
          floor = max(45.0, cmd - 1.5)
        err = f_ref - f_meas
        if err >= 0.0:
          f_int = float(np.clip(f_int + err * dt, -10.0, 15.0))
          rate = float(np.clip(2.0 * err + 0.8 * f_int, 0.0, 90.0))
        else:
          # Gentle compliant back-off (never snap open on dynamic spikes).
          f_int = float(np.clip(f_int + 0.3 * err * dt, -6.0, 15.0))
          rate = float(np.clip(0.25 * err + 0.2 * f_int, -12.0, 0.0))
        cmd = float(np.clip(cmd + rate * dt, max(45.0, floor), 215.0))

      if side == "left":
        self._grip_cmd_left = cmd
        self._grip_floor_left = floor
        self._force_int_left = f_int
      else:
        self._grip_cmd_right = cmd
        self._grip_floor_right = floor
        self._force_int_right = f_int

  def _apply_ctrl(self, data: mujoco.MjData) -> None:
    data.ctrl[0:7] = self._q_cmd["left"]
    data.ctrl[7:14] = self._q_cmd["right"]
    data.ctrl[14] = self._grip_cmd_left
    data.ctrl[15] = self._grip_cmd_right

  def read_telemetry(self, data: mujoco.MjData) -> ControllerTelemetry:
    cube_pos = data.xpos[self._cube_body_id].copy()
    cube_mat = data.xmat[self._cube_body_id].reshape(3, 3)
    tilt_deg = float(np.degrees(np.arccos(float(np.clip(cube_mat[2, 2], -1.0, 1.0)))))

    left_force = 0.0
    right_force = 0.0
    shelf_arm_contacts = 0
    cf = np.zeros(6, dtype=np.float64)

    for idx in range(data.ncon):
      con = data.contact[idx]
      g1, g2 = int(con.geom1), int(con.geom2)
      if (g1 in self._cube_geoms and g2 in self._left_pad_geoms) or (
          g2 in self._cube_geoms and g1 in self._left_pad_geoms
      ):
        mujoco.mj_contactForce(self.model, data, idx, cf)
        left_force += float(cf[0])
      elif (g1 in self._cube_geoms and g2 in self._right_pad_geoms) or (
          g2 in self._cube_geoms and g1 in self._right_pad_geoms
      ):
        mujoco.mj_contactForce(self.model, data, idx, cf)
        right_force += float(cf[0])
      elif (g1 in self._arm_geoms and g2 in self._shelf_geoms) or (
          g2 in self._arm_geoms and g1 in self._shelf_geoms
      ):
        shelf_arm_contacts += 1

    dur = self.mission.total_duration_s if self.mission is not None else 0.0
    ghost_prog = (
        float(np.clip(self._ghost_time_s / dur, 0.0, 1.0)) if dur > 1e-6 else 0.0
    )
    exec_prog = (
        float(np.clip(self._exec_time_s / dur, 0.0, 1.0)) if dur > 1e-6 else 0.0
    )
    st = self._last_stats

    return ControllerTelemetry(
        stage=self.stage,
        phase=self._last_phase,
        algorithm=self.algorithm,
        current_floor=self.detect_cube_floor(data),
        target_floor=self.target_floor,
        holding_cube=self._holding_cube,
        completed_tours=self.completed_tours,
        cube_pos=(float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])),
        cube_tilt_deg=tilt_deg,
        left_pad_force_n=left_force,
        right_pad_force_n=right_force,
        target_grasp_force_n=self.target_grasp_force_n,
        shelf_arm_contacts=shelf_arm_contacts,
        sim_time=float(data.time),
        running=self.running,
        ghost_progress=ghost_prog,
        exec_progress=exec_prog,
        plan_time_ms=st.planning_time_ms,
        plan_nodes=st.nodes_explored,
        plan_raw_wp=st.raw_waypoints,
        plan_smooth_wp=st.smoothed_waypoints,
        plan_length_m=st.path_length_m,
        plan_min_clearance_mm=st.min_clearance_mm,
        plan_message=st.message,
    )
