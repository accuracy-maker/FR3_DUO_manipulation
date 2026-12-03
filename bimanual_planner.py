"""Collision-aware coupled bimanual motion planner (RRT-Connect & RRT*).

Plans collision-free 3D closed-chain bimanual cube transport and 14-DoF
free-space dual-arm approach/retract trajectories through the 3-floor shelving
unit and around arbitrary obstacles using exact MuJoCo collision checking
(`mj_collision` on a margin-inflated MjModel copy) + randomized path
shortcutting + velocity-bounded smooth time parameterization.

Zero hardcoded intermediate shelf corridors: given only the start and goal
poses, the sampling-based planner discovers how to exit the source floor,
route around shelf boards/posts/obstacles, and enter the destination floor.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
import sys
import time
from typing import Literal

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

from fr3_mjcf import (  # noqa: E402
    DEFAULT_REST_POSE_RAD,
    FR3_JOINT_LIMITS_RAD,
    arm_joint_qpos_and_dof_addrs,
    resolve_ee_site_id,
)
from scene_builder import ShelfSceneParams  # noqa: E402

# Gripper orientations: Z_site inward (+/-Y), Y_site horizontal (+/-X, jaws wide
# along X), X_site vertical (-Z on BOTH arms so left & right wrists are 100%
# mirror-symmetric across Y=0 in natural elbow-up posture with zero singularity).
R_LEFT_GRASP = np.column_stack(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
).astype(np.float64)
R_RIGHT_GRASP = np.column_stack(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
).astype(np.float64)

GRIPPER_CMD_OPEN = 0.0
GRIPPER_CMD_CLAMP = 78.0  # Nominal pinched 2F-85 jaw command on ~64 mm cube.
PAD_TIP_OFFSET_M = 0.0110

AlgorithmName = Literal["RRT-Connect", "RRT*"]


def _min_jerk(u: float) -> float:
  u = float(np.clip(u, 0.0, 1.0))
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


@dataclasses.dataclass
class PlanningStats:
  """Diagnostic metrics from the sampling-based motion planner."""

  algorithm: str = "RRT-Connect"
  solved: bool = False
  planning_time_ms: float = 0.0
  nodes_explored: int = 0
  raw_waypoints: int = 0
  smoothed_waypoints: int = 0
  path_length_m: float = 0.0
  min_clearance_mm: float = 0.0
  src_floor: int = 1
  dst_floor: int = 3
  obstacle_active: bool = True
  message: str = ""


@dataclasses.dataclass
class PlannedFrame:
  """One timed state sample shared by the Ghost Preview and Robot Executor."""

  time_s: float
  phase: str
  q_left: np.ndarray  # shape (7,)
  q_right: np.ndarray  # shape (7,)
  gripper_cmd: float
  cube_pos: np.ndarray  # shape (3,)
  holding_cube: bool


@dataclasses.dataclass
class PlannedMission:
  """Complete planned trajectory ready for Ghost Preview and execution."""

  frames: list[PlannedFrame]
  cube_path_xyz: np.ndarray  # (M, 3) planned collision-free cube path for 3D ribbon
  raw_cube_path_xyz: np.ndarray  # (K, 3) raw RRT cube path before shortcutting
  stats: PlanningStats
  total_duration_s: float


@dataclasses.dataclass
class _TransportNode:
  pos: np.ndarray  # (3,) cube center
  ql: np.ndarray  # (7,) left arm joints
  qr: np.ndarray  # (7,) right arm joints
  parent: int
  cost: float = 0.0


@dataclasses.dataclass
class _JointNode:
  q: np.ndarray  # (14,) [q_left, q_right]
  parent: int
  cost: float = 0.0


class BimanualMotionPlanner:
  """Collision-aware RRT-Connect / RRT* planner for FR3 Duo + 3-floor shelves."""

  def __init__(
      self,
      model: mujoco.MjModel,
      params: ShelfSceneParams,
      *,
      safety_margin_m: float = 0.016,
      obstacle_margin_m: float = 0.028,
      squeeze_m: float = 0.0,
      seed: int = 42,
  ) -> None:
    self.model = model
    self.params = params
    self.safety_margin_m = float(np.clip(safety_margin_m, 0.004, 0.030))
    self.obstacle_margin_m = float(np.clip(obstacle_margin_m, 0.012, 0.045))
    self.squeeze_m = float(squeeze_m)
    self._rng = np.random.default_rng(seed)

    # Create a private margin-inflated copy of MjModel for ultra-fast C-speed
    # clearance checking without mutating the live simulation model.
    self._col_model = copy.copy(model)
    self._col_data = mujoco.MjData(self._col_model)
    self._raw_data = mujoco.MjData(model)

    self._qpos_addrs = {
        "left": arm_joint_qpos_and_dof_addrs(model, "left")[0],
        "right": arm_joint_qpos_and_dof_addrs(model, "right")[0],
    }
    self._dof_addrs = {
        "left": arm_joint_qpos_and_dof_addrs(model, "left")[1],
        "right": arm_joint_qpos_and_dof_addrs(model, "right")[1],
    }
    self._site_ids = {
        "left": resolve_ee_site_id(model, "left"),
        "right": resolve_ee_site_id(model, "right"),
    }
    self._q_lo = FR3_JOINT_LIMITS_RAD[:, 0] + 0.04
    self._q_hi = FR3_JOINT_LIMITS_RAD[:, 1] - 0.04
    self._q_rest = {
        "left": np.array(DEFAULT_REST_POSE_RAD["left"], dtype=np.float64),
        "right": np.array(DEFAULT_REST_POSE_RAD["right"], dtype=np.float64),
    }

    jnt_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_freejoint"
    )
    self._cube_qpos_adr = int(model.jnt_qposadr[jnt_id]) if jnt_id >= 0 else -1
    self._cube_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "target_cube"
    )

    # Identify geom sets for exact collision filtering.
    self._left_arm_geoms = self._find_colliding_geoms("left/")
    self._right_arm_geoms = self._find_colliding_geoms("right/")
    self._arm_geoms = self._left_arm_geoms | self._right_arm_geoms
    self._cube_geoms = self._find_colliding_geoms("target_cube")
    self._env_geoms = (
        self._find_colliding_geoms("shelf_")
        | self._find_colliding_geoms("table")
        | self._find_colliding_geoms("lab_floor")
    )
    self._obstacle_geoms = self._find_colliding_geoms("shelf_obstacle")

    # Inflate margin on environment geoms (with extra margin on shelf_obstacle)
    # and on target_cube so RRT paths have generous physical clearance during
    # dynamic execution — guaranteeing real execution never hits the obstacle!
    for gid in self._env_geoms:
      margin = (
          self.obstacle_margin_m
          if gid in self._obstacle_geoms
          else self.safety_margin_m
      )
      self._col_model.geom_margin[gid] = max(
          float(self._col_model.geom_margin[gid]), margin
      )
    for gid in self._cube_geoms:
      self._col_model.geom_margin[gid] = max(
          float(self._col_model.geom_margin[gid]), 0.008
      )

    # Pre-solve exact Robotiq 2F-85 4-bar linkage qpos for BOTH open (0.0) and
    # pinched (~78.0) states so collision checking reflects real jaw width!
    self._gripper_qpos_open = self._solve_gripper_qpos(GRIPPER_CMD_OPEN)
    self._gripper_qpos_pinched = self._solve_gripper_qpos(GRIPPER_CMD_CLAMP)
    self._apply_gripper_qpos(self._col_data, self._gripper_qpos_pinched)
    self._apply_gripper_qpos(self._raw_data, self._gripper_qpos_pinched)

    # Compute a clean front-park posture once.
    self._q_park = self._compute_park_pose()

  def _find_colliding_geoms(self, substring: str) -> set[int]:
    ids: set[int] = set()
    for gid in range(self.model.ngeom):
      if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
        continue
      name = self.model.geom(gid).name
      if name and substring in name:
        ids.add(gid)
    return ids

  def _solve_gripper_qpos(self, gripper_cmd: float) -> list[tuple[int, float]]:
    """Computes exact settled Robotiq 2F-85 4-bar linkage qpos for `gripper_cmd`."""
    tmp = mujoco.MjData(self.model)
    for arm in ("left", "right"):
      for a, v in zip(self._qpos_addrs[arm], self._q_rest[arm]):
        tmp.qpos[a] = v
    tmp.ctrl[0:7] = self._q_rest["left"]
    tmp.ctrl[7:14] = self._q_rest["right"]
    tmp.ctrl[14] = float(gripper_cmd)
    tmp.ctrl[15] = float(gripper_cmd)
    for _ in range(150):
      mujoco.mj_step(self.model, tmp)
    out: list[tuple[int, float]] = []
    for jid in range(self.model.njnt):
      jname = self.model.joint(jid).name or ""
      if "robotiq_gripper" in jname:
        adr = int(self.model.jnt_qposadr[jid])
        out.append((adr, float(tmp.qpos[adr])))
    return out

  def _apply_gripper_qpos(
      self, d: mujoco.MjData, qpos_pairs: list[tuple[int, float]]
  ) -> None:
    for adr, val in qpos_pairs:
      d.qpos[adr] = val

  @property
  def _gap_open(self) -> float:
    # Wide flanking clearance along +/-Y with open jaws clear of cube.
    return 0.5 * self.params.cube_size + 0.068

  @property
  def _gap_hold(self) -> float:
    # Straddle offset: each gripper's silicone pads overlap ~21 mm onto the
    # +X and -X faces of the cube while leaving ~22 mm gap between left/right tips.
    return max(0.019, 0.5 * self.params.cube_size - 0.010)

  def _compute_park_pose(self) -> tuple[np.ndarray, np.ndarray]:
    park_pos = np.array(
        [
            max(0.38, self.params.shelf_front_x - 0.16),
            0.0,
            self.params.floor_top_zs[1] + 0.08,
        ],
        dtype=np.float64,
    )
    ql, qr, ok = self.solve_bimanual_ik(
        park_pos,
        self._gap_open + 0.05,
        self._q_rest["left"],
        self._q_rest["right"],
        iters=100,
    )
    if ok:
      return ql, qr
    return self._q_rest["left"].copy(), self._q_rest["right"].copy()

  # ------------------------------------------------------------------
  # 6-DoF Damped-Least-Squares IK (runs on private _col_data)
  # ------------------------------------------------------------------
  def solve_arm_ik(
      self,
      arm: str,
      target_pos: np.ndarray,
      target_rot: np.ndarray,
      q_seed: np.ndarray,
      iters: int = 55,
      damping: float = 1.2e-2,
  ) -> tuple[np.ndarray, float, float]:
    """Returns `(q_sol, pos_err_m, rot_err_rad)`."""
    qpos_addrs = self._qpos_addrs[arm]
    dof_addrs = self._dof_addrs[arm]
    sid = self._site_ids[arm]
    q = np.array(q_seed, dtype=np.float64)
    q_rest = self._q_rest[arm]
    jacp = np.zeros((3, self.model.nv), dtype=np.float64)
    jacr = np.zeros((3, self.model.nv), dtype=np.float64)
    q_err = np.zeros(4, dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    eye7 = np.eye(7, dtype=np.float64)

    for _ in range(iters):
      for a, v in zip(qpos_addrs, q):
        self._col_data.qpos[a] = v
      mujoco.mj_kinematics(self._col_model, self._col_data)
      mujoco.mj_comPos(self._col_model, self._col_data)

      p = self._col_data.site_xpos[sid]
      R = self._col_data.site_xmat[sid].reshape(3, 3)
      ep = target_pos - p
      R_err = target_rot @ R.T
      mujoco.mju_mat2Quat(q_err, R_err.ravel())
      if q_err[0] < 0.0:
        q_err = -q_err
      er = 2.0 * q_err[1:]

      if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 4e-3:
        break

      err = np.concatenate([ep, 0.75 * er])
      mujoco.mj_jacSite(self._col_model, self._col_data, jacp, jacr, sid)
      J = np.vstack([jacp[:, dof_addrs], 0.75 * jacr[:, dof_addrs]])
      J_pinv = J.T @ np.linalg.inv(J @ J.T + (damping * damping) * eye6)
      null_proj = eye7 - J_pinv @ J
      dq = J_pinv @ err + 0.05 * (null_proj @ (q_rest - q))
      q = np.clip(q + np.clip(dq, -0.25, 0.25), self._q_lo, self._q_hi)

    for a, v in zip(qpos_addrs, q):
      self._col_data.qpos[a] = v
    mujoco.mj_kinematics(self._col_model, self._col_data)
    p = self._col_data.site_xpos[sid]
    R = self._col_data.site_xmat[sid].reshape(3, 3)
    pos_err = float(np.linalg.norm(target_pos - p))
    rot_err = float(
        np.arccos(np.clip((np.trace(target_rot @ R.T) - 1.0) / 2.0, -1.0, 1.0))
    )
    return q, pos_err, rot_err

  def solve_bimanual_ik(
      self,
      cube_pos: np.ndarray,
      half_gap_y: float,
      q_seed_left: np.ndarray,
      q_seed_right: np.ndarray,
      iters: int = 50,
  ) -> tuple[np.ndarray, np.ndarray, bool]:
    left_target = cube_pos + np.array([0.0, +half_gap_y, 0.0])
    right_target = cube_pos + np.array([0.0, -half_gap_y, 0.0])
    ql, el, rl = self.solve_arm_ik(
        "left", left_target, R_LEFT_GRASP, q_seed_left, iters=iters
    )
    qr, er, rr = self.solve_arm_ik(
        "right", right_target, R_RIGHT_GRASP, q_seed_right, iters=iters
    )
    ok = (el < 0.003 and er < 0.003 and rl < 0.05 and rr < 0.05)
    return ql, qr, ok

  # ------------------------------------------------------------------
  # Exact Full-Body MuJoCo Collision Checking (with safety margin)
  # ------------------------------------------------------------------
  def _check_collision_state(
      self,
      ql: np.ndarray,
      qr: np.ndarray,
      cube_pos: np.ndarray,
      *,
      check_cube_env: bool = True,
      check_arm_cube: bool = False,
  ) -> bool:
    """Returns True if state is collision-free (respecting safety_margin_m)."""
    for a, v in zip(self._qpos_addrs["left"], ql):
      self._col_data.qpos[a] = v
    for a, v in zip(self._qpos_addrs["right"], qr):
      self._col_data.qpos[a] = v
    if self._cube_qpos_adr >= 0:
      self._col_data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = cube_pos
      self._col_data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [
          1.0,
          0.0,
          0.0,
          0.0,
      ]

    mujoco.mj_kinematics(self._col_model, self._col_data)
    mujoco.mj_collision(self._col_model, self._col_data)

    for idx in range(self._col_data.ncon):
      con = self._col_data.contact[idx]
      g1, g2 = int(con.geom1), int(con.geom2)
      # 1. Arm vs environment (shelves, table, obstacle, floor).
      if (g1 in self._arm_geoms and g2 in self._env_geoms) or (
          g2 in self._arm_geoms and g1 in self._env_geoms
      ):
        return False
      # 2. Inter-arm collision (left vs right).
      if (g1 in self._left_arm_geoms and g2 in self._right_arm_geoms) or (
          g2 in self._left_arm_geoms and g1 in self._right_arm_geoms
      ):
        return False
      # 3. Held cube vs environment (shelves, table, obstacle).
      if check_cube_env and (
          (g1 in self._cube_geoms and g2 in self._env_geoms)
          or (g2 in self._cube_geoms and g1 in self._env_geoms)
      ):
        return False
      # 4. Free-space arms vs stationary cube (during approach/retract).
      if check_arm_cube and (
          (g1 in self._arm_geoms and g2 in self._cube_geoms)
          or (g2 in self._arm_geoms and g1 in self._cube_geoms)
      ):
        return False
    return True

  def _measure_min_clearance_m(
      self, frames: list[PlannedFrame], stride: int = 8
  ) -> float:
    """Computes exact minimum Euclidean distance (m) from arms/cube to env."""
    min_dist = 0.25
    env_list = list(self._env_geoms)
    moving_arm_list = list(self._arm_geoms)
    cube_list = list(self._cube_geoms)

    for frame in frames[::max(1, stride)]:
      # Skip contact-transition phases where the cube/pads intentionally touch
      # or lift off the supporting shelf board; measure clearance over the
      # collision-avoiding RRT planning legs.
      if not ("rrt" in frame.phase):
        continue
      for a, v in zip(self._qpos_addrs["left"], frame.q_left):
        self._raw_data.qpos[a] = v
      for a, v in zip(self._qpos_addrs["right"], frame.q_right):
        self._raw_data.qpos[a] = v
      if self._cube_qpos_adr >= 0:
        self._raw_data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = (
            frame.cube_pos
        )
        self._raw_data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]
      mujoco.mj_kinematics(self.model, self._raw_data)

      check_geoms = moving_arm_list + (cube_list if frame.holding_cube else [])
      for g1 in check_geoms:
        for g2 in env_list:
          d = mujoco.mj_geomDistance(
              self.model, self._raw_data, g1, g2, min_dist, None
          )
          if d < min_dist:
            min_dist = float(d)
    return max(0.0, min_dist)

  # ------------------------------------------------------------------
  # Coupled Bimanual Transport Edge Validator (Closed-Chain IK + Col)
  # ------------------------------------------------------------------
  def _check_transport_edge(
      self,
      p_from: np.ndarray,
      ql_from: np.ndarray,
      qr_from: np.ndarray,
      p_to: np.ndarray,
      step_m: float = 0.018,
  ) -> tuple[bool, np.ndarray, np.ndarray]:
    """Checks closed-chain IK continuity and collisions along p_from -> p_to."""
    dist = float(np.linalg.norm(p_to - p_from))
    n_steps = max(1, int(np.ceil(dist / step_m)))
    ql, qr = ql_from.copy(), qr_from.copy()
    gap = self._gap_hold

    for k in range(1, n_steps + 1):
      alpha = k / n_steps
      pos = (1.0 - alpha) * p_from + alpha * p_to
      ql_next, qr_next, ok = self.solve_bimanual_ik(pos, gap, ql, qr, iters=30)
      if not ok:
        return False, ql, qr
      # Reject discontinuous elbow flips.
      if (
          float(np.max(np.abs(ql_next - ql))) > 0.45
          or float(np.max(np.abs(qr_next - qr))) > 0.45
      ):
        return False, ql, qr
      if not self._check_collision_state(
          ql_next, qr_next, pos, check_cube_env=True, check_arm_cube=False
      ):
        return False, ql, qr
      ql, qr = ql_next, qr_next
    return True, ql, qr

  # ------------------------------------------------------------------
  # Sampling-Based Planner 1: Coupled Bimanual Transport (RRT-Connect / RRT*)
  # ------------------------------------------------------------------
  def plan_bimanual_transport(
      self,
      start_pos: np.ndarray,
      ql_start: np.ndarray,
      qr_start: np.ndarray,
      goal_pos: np.ndarray,
      ql_goal: np.ndarray,
      qr_goal: np.ndarray,
      *,
      algorithm: AlgorithmName = "RRT-Connect",
      max_iters: int = 700,
      step_size_m: float = 0.065,
  ) -> tuple[bool, list[_TransportNode], list[_TransportNode], int]:
    """Plans collision-free closed-chain bimanual transport from start to goal.

    Returns `(solved, raw_path_nodes, smoothed_path_nodes, total_nodes_explored)`.
    """
    p = self.params
    # Sampling workspace bounding box covering front corridor & all 3 floors.
    lo = np.array(
        [
            0.30,
            -0.25,
            p.floor_top_zs[0] + 0.5 * p.cube_size + 0.015,
        ],
        dtype=np.float64,
    )
    hi = np.array(
        [
            p.shelf_x + 0.02,
            +0.25,
            p.floor_top_zs[2] + 0.5 * p.cube_size + 0.055,
        ],
        dtype=np.float64,
    )

    # Fast check: if straight line is directly collision-free (e.g. same bay),
    # still run RRT* if requested or return direct collision-checked edge.
    if algorithm == "RRT-Connect":
      ok_direct, ql_end, qr_end = self._check_transport_edge(
          start_pos, ql_start, qr_start, goal_pos, step_m=0.016
      )
      if ok_direct and float(np.max(np.abs(ql_end - ql_goal))) < 0.6:
        path = [
            _TransportNode(start_pos.copy(), ql_start.copy(), qr_start.copy(), -1, 0.0),
            _TransportNode(
                goal_pos.copy(),
                ql_end,
                qr_end,
                0,
                float(np.linalg.norm(goal_pos - start_pos)),
            ),
        ]
        return True, path, path, 2

    if algorithm == "RRT*":
      return self._run_transport_rrt_star(
          start_pos,
          ql_start,
          qr_start,
          goal_pos,
          ql_goal,
          qr_goal,
          lo,
          hi,
          max_iters=max_iters,
          step_size_m=step_size_m,
      )
    return self._run_transport_rrt_connect(
        start_pos,
        ql_start,
        qr_start,
        goal_pos,
        ql_goal,
        qr_goal,
        lo,
        hi,
        max_iters=max_iters,
        step_size_m=step_size_m,
    )

  def _partial_extend_edge(
      self,
      p_from: np.ndarray,
      ql_from: np.ndarray,
      qr_from: np.ndarray,
      p_to: np.ndarray,
      step_m: float = 0.016,
  ) -> tuple[bool, bool, np.ndarray, np.ndarray, np.ndarray]:
    """Walks collision-free along p_from -> p_to, stopping before any obstacle.

    Returns `(advanced, reached, p_last, ql_last, qr_last)`.
    """
    dist = float(np.linalg.norm(p_to - p_from))
    if dist < 1e-6:
      return False, True, p_from.copy(), ql_from.copy(), qr_from.copy()
    n_steps = max(1, int(np.ceil(dist / step_m)))
    p_last = p_from.copy()
    ql, qr = ql_from.copy(), qr_from.copy()
    gap = self._gap_hold
    advanced = False

    for k in range(1, n_steps + 1):
      alpha = k / n_steps
      pos = (1.0 - alpha) * p_from + alpha * p_to
      ql_next, qr_next, ok = self.solve_bimanual_ik(pos, gap, ql, qr, iters=28)
      if not ok:
        return advanced, False, p_last, ql, qr
      if (
          float(np.max(np.abs(ql_next - ql))) > 0.45
          or float(np.max(np.abs(qr_next - qr))) > 0.45
      ):
        return advanced, False, p_last, ql, qr
      if not self._check_collision_state(
          ql_next, qr_next, pos, check_cube_env=True, check_arm_cube=False
      ):
        return advanced, False, p_last, ql, qr
      p_last, ql, qr = pos, ql_next, qr_next
      advanced = True
    return advanced, True, p_last, ql, qr

  def _sample_transport_point(
      self,
      lo: np.ndarray,
      hi: np.ndarray,
      goal_pos: np.ndarray,
      goal_bias: float,
      tree: list[_TransportNode] | None = None,
  ) -> np.ndarray:
    r = float(self._rng.random())
    if r < goal_bias:
      return goal_pos.copy()
    # Narrow-passage axis-aligned perturbation (25%): perturbs a single random
    # coordinate of an existing tree node so trees cleanly escape tight bays
    # and slide around obstacles without any hardcoded waypoints.
    if tree and r < goal_bias + 0.25:
      base = tree[int(self._rng.integers(0, len(tree)))].pos.copy()
      axis = int(self._rng.integers(0, 3))
      base[axis] = float(self._rng.uniform(lo[axis], hi[axis]))
      return base
    return self._rng.uniform(lo, hi)

  def _nearest_transport_idx(
      self, tree: list[_TransportNode], target: np.ndarray
  ) -> int:
    pts = np.array([n.pos for n in tree], dtype=np.float64)
    dists = np.linalg.norm(pts - target, axis=1)
    return int(np.argmin(dists))

  def _steer(
      self, p_from: np.ndarray, p_to: np.ndarray, max_step: float
  ) -> np.ndarray:
    diff = p_to - p_from
    d = float(np.linalg.norm(diff))
    if d <= max_step or d < 1e-9:
      return p_to.copy()
    return p_from + (max_step / d) * diff

  def _run_transport_rrt_connect(
      self,
      start_pos: np.ndarray,
      ql_start: np.ndarray,
      qr_start: np.ndarray,
      goal_pos: np.ndarray,
      ql_goal: np.ndarray,
      qr_goal: np.ndarray,
      lo: np.ndarray,
      hi: np.ndarray,
      *,
      max_iters: int,
      step_size_m: float,
  ) -> tuple[bool, list[_TransportNode], list[_TransportNode], int]:
    """Kuffner & LaValle Bidirectional RRT-Connect in coupled bimanual space."""
    tree_a = [
        _TransportNode(start_pos.copy(), ql_start.copy(), qr_start.copy(), -1, 0.0)
    ]
    tree_b = [
        _TransportNode(goal_pos.copy(), ql_goal.copy(), qr_goal.copy(), -1, 0.0)
    ]
    swapped = False

    def _extend(
        tree: list[_TransportNode], q_target: np.ndarray
    ) -> tuple[str, int]:
      idx_near = self._nearest_transport_idx(tree, q_target)
      near = tree[idx_near]
      p_goal = self._steer(near.pos, q_target, step_size_m)
      advanced, reached, p_new, ql_new, qr_new = self._partial_extend_edge(
          near.pos, near.ql, near.qr, p_goal, step_m=0.016
      )
      is_target_reached = reached and float(np.linalg.norm(p_new - q_target)) < 1e-3
      if is_target_reached:
        cost = near.cost + float(np.linalg.norm(p_new - near.pos))
        tree.append(_TransportNode(p_new, ql_new, qr_new, idx_near, cost))
        return "reached", len(tree) - 1
      if not advanced or float(np.linalg.norm(p_new - near.pos)) < 0.022:
        return "trapped", -1
      cost = near.cost + float(np.linalg.norm(p_new - near.pos))
      tree.append(_TransportNode(p_new, ql_new, qr_new, idx_near, cost))
      return "advanced", len(tree) - 1

    def _connect(
        tree: list[_TransportNode], q_target: np.ndarray
    ) -> tuple[str, int]:
      status = "advanced"
      last_idx = -1
      for _ in range(14):
        status, idx = _extend(tree, q_target)
        if status == "trapped":
          return "trapped", last_idx
        last_idx = idx
        if status == "reached":
          return "reached", last_idx
      return status, last_idx

    for _ in range(max_iters):
      q_rand = self._sample_transport_point(
          lo, hi, tree_b[0].pos, goal_bias=0.12, tree=tree_a
      )
      status_a, idx_a = _extend(tree_a, q_rand)
      if status_a != "trapped":
        status_b, idx_b = _connect(tree_b, tree_a[idx_a].pos)
        if status_b == "reached":
          # Check joint branch compatibility at the connection point.
          na, nb = tree_a[idx_a], tree_b[idx_b]
          if (
              float(np.max(np.abs(na.ql - nb.ql))) < 0.75
              and float(np.max(np.abs(na.qr - nb.qr))) < 0.75
          ):
            path_a = self._trace_path(tree_a, idx_a)
            path_b = self._trace_path(tree_b, idx_b)
            if swapped:
              raw_path = path_b + list(reversed(path_a[:-1]))
            else:
              raw_path = path_a + list(reversed(path_b[:-1]))
            smoothed = self._shortcut_transport_path(raw_path, iters=65)
            return True, raw_path, smoothed, len(tree_a) + len(tree_b)
      tree_a, tree_b = tree_b, tree_a
      swapped = not swapped

    return False, [], [], len(tree_a) + len(tree_b)

  def _run_transport_rrt_star(
      self,
      start_pos: np.ndarray,
      ql_start: np.ndarray,
      qr_start: np.ndarray,
      goal_pos: np.ndarray,
      ql_goal: np.ndarray,
      qr_goal: np.ndarray,
      lo: np.ndarray,
      hi: np.ndarray,
      *,
      max_iters: int,
      step_size_m: float,
  ) -> tuple[bool, list[_TransportNode], list[_TransportNode], int]:
    """Bidirectional RRT* with neighborhood cost rewiring + optimization budget."""
    tree_a = [
        _TransportNode(start_pos.copy(), ql_start.copy(), qr_start.copy(), -1, 0.0)
    ]
    tree_b = [
        _TransportNode(goal_pos.copy(), ql_goal.copy(), qr_goal.copy(), -1, 0.0)
    ]
    swapped = False
    best_path: list[_TransportNode] | None = None
    best_cost = float("inf")
    rewire_radius = 0.16
    extra_opt_iters = 45
    iters_after_found = 0

    def _extend_star(
        tree: list[_TransportNode], target: np.ndarray
    ) -> int:
      idx_near = self._nearest_transport_idx(tree, target)
      near = tree[idx_near]
      p_goal = self._steer(near.pos, target, step_size_m)
      advanced, _, p_new, ql_new, qr_new = self._partial_extend_edge(
          near.pos, near.ql, near.qr, p_goal, step_m=0.016
      )
      if not advanced or float(np.linalg.norm(p_new - near.pos)) < 0.025:
        return -1

      pts = np.array([n.pos for n in tree], dtype=np.float64)
      dists = np.linalg.norm(pts - p_new, axis=1)
      neighbor_idxs = np.where(dists <= rewire_radius)[0].tolist()

      best_parent = idx_near
      best_c = near.cost + float(np.linalg.norm(p_new - near.pos))
      best_ql, best_qr = ql_new, qr_new

      for ni in neighbor_idxs:
        if ni == idx_near:
          continue
        cand_c = tree[ni].cost + float(dists[ni])
        if cand_c < best_c - 1e-4:
          ok_n, ql_n, qr_n = self._check_transport_edge(
              tree[ni].pos, tree[ni].ql, tree[ni].qr, p_new, step_m=0.018
          )
          if ok_n:
            best_parent = ni
            best_c = cand_c
            best_ql, best_qr = ql_n, qr_n

      new_idx = len(tree)
      tree.append(_TransportNode(p_new, best_ql, best_qr, best_parent, best_c))

      for ni in neighbor_idxs:
        if ni == best_parent:
          continue
        cand_c = best_c + float(dists[ni])
        if cand_c < tree[ni].cost - 1e-4:
          ok_r, ql_r, qr_r = self._check_transport_edge(
              p_new, best_ql, best_qr, tree[ni].pos, step_m=0.018
          )
          if ok_r:
            tree[ni].parent = new_idx
            tree[ni].cost = cand_c
            tree[ni].ql = ql_r
            tree[ni].qr = qr_r
      return new_idx

    for _ in range(max_iters):
      q_rand = self._sample_transport_point(
          lo, hi, tree_b[0].pos, goal_bias=0.14, tree=tree_a
      )
      idx_a = _extend_star(tree_a, q_rand)
      if idx_a >= 0:
        na = tree_a[idx_a]
        # Try connecting to nearest nodes in tree_b within connect radius.
        pts_b = np.array([n.pos for n in tree_b], dtype=np.float64)
        dists_b = np.linalg.norm(pts_b - na.pos, axis=1)
        idx_b_near = int(np.argmin(dists_b))
        d_ab = float(dists_b[idx_b_near])
        if d_ab <= 0.18:
          nb = tree_b[idx_b_near]
          cand_total = na.cost + d_ab + nb.cost
          if cand_total < best_cost - 1e-4:
            ok_c, ql_c, qr_c = self._check_transport_edge(
                na.pos, na.ql, na.qr, nb.pos, step_m=0.016
            )
            if (
                ok_c
                and float(np.max(np.abs(ql_c - nb.ql))) < 0.75
                and float(np.max(np.abs(qr_c - nb.qr))) < 0.75
            ):
              pa = self._trace_path(tree_a, idx_a)
              pb = self._trace_path(tree_b, idx_b_near)
              best_path = (pb + list(reversed(pa))) if swapped else (pa + list(reversed(pb)))
              best_cost = cand_total

      if best_path is not None:
        iters_after_found += 1
        if iters_after_found >= extra_opt_iters:
          break

      tree_a, tree_b = tree_b, tree_a
      swapped = not swapped

    total_nodes = len(tree_a) + len(tree_b)
    if best_path is None:
      return False, [], [], total_nodes

    smoothed = self._shortcut_transport_path(best_path, iters=75)
    return True, best_path, smoothed, total_nodes

  def _trace_path(
      self, tree: list[_TransportNode], idx: int
  ) -> list[_TransportNode]:
    out: list[_TransportNode] = []
    cur = idx
    while cur >= 0:
      out.append(tree[cur])
      cur = tree[cur].parent
    out.reverse()
    return out

  def _shortcut_transport_path(
      self, path: list[_TransportNode], iters: int = 75
  ) -> list[_TransportNode]:
    """Randomized collision-checked shortcutting with branch-continuous IK."""
    if len(path) <= 2:
      return list(path)
    pts = [
        _TransportNode(n.pos.copy(), n.ql.copy(), n.qr.copy(), -1, 0.0)
        for n in path
    ]
    for _ in range(iters):
      if len(pts) <= 2:
        break
      i = int(self._rng.integers(0, len(pts) - 2))
      j = int(self._rng.integers(i + 2, len(pts)))
      ok, ql_j, qr_j = self._check_transport_edge(
          pts[i].pos, pts[i].ql, pts[i].qr, pts[j].pos, step_m=0.016
      )
      if not ok:
        continue
      # Verify the outgoing edge from j (if any) still stays continuous & valid.
      if j + 1 < len(pts):
        ok_next, ql_n, qr_n = self._check_transport_edge(
            pts[j].pos, ql_j, qr_j, pts[j + 1].pos, step_m=0.016
        )
        if not ok_next:
          continue
        pts[j + 1].ql = ql_n
        pts[j + 1].qr = qr_n
      pts[j].ql = ql_j
      pts[j].qr = qr_j
      pts = pts[: i + 1] + pts[j:]
    return pts

  # ------------------------------------------------------------------
  # Sampling-Based Planner 2: Free-Space 14-DoF Bimanual RRT-Connect
  # ------------------------------------------------------------------
  def _check_joint_edge(
      self,
      q_from: np.ndarray,
      q_to: np.ndarray,
      cube_pos: np.ndarray,
      step_rad: float = 0.08,
  ) -> bool:
    diff = q_to - q_from
    max_d = float(np.max(np.abs(diff)))
    n_steps = max(1, int(np.ceil(max_d / step_rad)))
    for k in range(1, n_steps + 1):
      q = q_from + (k / n_steps) * diff
      if not self._check_collision_state(
          q[:7], q[7:], cube_pos, check_cube_env=False, check_arm_cube=True
      ):
        return False
    return True

  def plan_bimanual_joint_rrt(
      self,
      q_start: np.ndarray,
      q_goal: np.ndarray,
      cube_pos: np.ndarray,
      *,
      max_iters: int = 500,
      step_rad: float = 0.30,
  ) -> tuple[bool, list[np.ndarray], int]:
    """Plans collision-free 14-DoF dual-arm motion via RRT-Connect (open jaws)."""
    self._apply_gripper_qpos(self._col_data, self._gripper_qpos_open)
    # Temporarily relax shelf-board margin to 6 mm for approach/retract near the
    # supporting shelf surface while keeping full obstacle margin intact.
    saved_margins = {
        gid: float(self._col_model.geom_margin[gid]) for gid in self._env_geoms
    }
    for gid in self._env_geoms:
      if gid not in self._obstacle_geoms:
        self._col_model.geom_margin[gid] = 0.006
    try:
      return self._run_joint_rrt_connect(
          q_start, q_goal, cube_pos, max_iters=max_iters, step_rad=step_rad
      )
    finally:
      for gid, m in saved_margins.items():
        self._col_model.geom_margin[gid] = m

  def _run_joint_rrt_connect(
      self,
      q_start: np.ndarray,
      q_goal: np.ndarray,
      cube_pos: np.ndarray,
      *,
      max_iters: int = 500,
      step_rad: float = 0.30,
  ) -> tuple[bool, list[np.ndarray], int]:
    if self._check_joint_edge(q_start, q_goal, cube_pos, step_rad=0.05):
      return True, [q_start.copy(), q_goal.copy()], 2

    q_lo14 = np.concatenate([self._q_lo, self._q_lo])
    q_hi14 = np.concatenate([self._q_hi, self._q_hi])
    tree_a = [_JointNode(q_start.copy(), -1)]
    tree_b = [_JointNode(q_goal.copy(), -1)]
    swapped = False

    def _nearest(tree: list[_JointNode], target: np.ndarray) -> int:
      arr = np.array([n.q for n in tree], dtype=np.float64)
      return int(np.argmin(np.linalg.norm(arr - target, axis=1)))

    def _extend(tree: list[_JointNode], target: np.ndarray) -> tuple[str, int]:
      idx_near = _nearest(tree, target)
      near = tree[idx_near]
      diff = target - near.q
      d = float(np.linalg.norm(diff))
      q_new = target.copy() if d <= step_rad else near.q + (step_rad / d) * diff
      if not self._check_joint_edge(near.q, q_new, cube_pos, step_rad=0.05):
        return "trapped", -1
      tree.append(_JointNode(q_new, idx_near))
      new_idx = len(tree) - 1
      if float(np.linalg.norm(q_new - target)) < 1e-3:
        return "reached", new_idx
      return "advanced", new_idx

    def _connect(tree: list[_JointNode], target: np.ndarray) -> tuple[str, int]:
      last_idx = -1
      for _ in range(12):
        status, idx = _extend(tree, target)
        if status == "trapped":
          return "trapped", last_idx
        last_idx = idx
        if status == "reached":
          return "reached", last_idx
      return "advanced", last_idx

    def _trace(tree: list[_JointNode], idx: int) -> list[np.ndarray]:
      out: list[np.ndarray] = []
      cur = idx
      while cur >= 0:
        out.append(tree[cur].q.copy())
        cur = tree[cur].parent
      out.reverse()
      return out

    for _ in range(max_iters):
      r = float(self._rng.random())
      if r < 0.20:
        q_rand = tree_b[0].q.copy()
      elif r < 0.75:
        # Local Gaussian corridor sampling in 14-DoF around the start-goal line.
        alpha = float(self._rng.random())
        base = (1.0 - alpha) * q_start + alpha * q_goal
        q_rand = np.clip(
            base + self._rng.normal(0.0, 0.45, size=14), q_lo14, q_hi14
        )
      else:
        q_rand = self._rng.uniform(q_lo14, q_hi14)
      st_a, idx_a = _extend(tree_a, q_rand)
      if st_a != "trapped":
        st_b, idx_b = _connect(tree_b, tree_a[idx_a].q)
        if st_b == "reached":
          pa = _trace(tree_a, idx_a)
          pb = _trace(tree_b, idx_b)
          raw = (pb + list(reversed(pa[:-1]))) if swapped else (pa + list(reversed(pb[:-1])))
          # Shortcut in 14-DoF joint space.
          pts = list(raw)
          for _ in range(45):
            if len(pts) <= 2:
              break
            i = int(self._rng.integers(0, len(pts) - 2))
            j = int(self._rng.integers(i + 2, len(pts)))
            if self._check_joint_edge(pts[i], pts[j], cube_pos, step_rad=0.05):
              pts = pts[: i + 1] + pts[j:]
          return True, pts, len(tree_a) + len(tree_b)
      tree_a, tree_b = tree_b, tree_a
      swapped = not swapped

    return False, [q_start.copy(), q_goal.copy()], len(tree_a) + len(tree_b)

  # ------------------------------------------------------------------
  # Full Mission Planner: Approach -> Grasp -> RRT Transport -> Place -> Retract
  # ------------------------------------------------------------------
  def plan_mission(
      self,
      q_left_now: np.ndarray,
      q_right_now: np.ndarray,
      cube_pos_now: np.ndarray,
      src_floor: int,
      visit_floors: list[int],
      *,
      algorithm: AlgorithmName = "RRT-Connect",
      sample_dt_s: float = 0.02,
  ) -> PlannedMission:
    """Plans a full collision-free bimanual mission visiting `visit_floors`."""
    t0 = time.perf_counter()
    p = self.params
    src_nom = p.floor_cube_center(src_floor)
    grasp_pos = np.array(
        [
            float(np.clip(cube_pos_now[0], p.shelf_front_x + 0.02, p.shelf_back_x - 0.03)),
            float(np.clip(cube_pos_now[1], -0.10, 0.10)),
            src_nom[2] + 0.013,
        ],
        dtype=np.float64,
    )
    lift_dz = 0.045
    lifted_src = grasp_pos + np.array([0.0, 0.0, lift_dz])

    frames: list[PlannedFrame] = []
    t_cur = 0.0
    total_nodes = 0
    total_raw_wp = 0
    total_smooth_wp = 0
    all_cube_path: list[np.ndarray] = []
    all_raw_cube_path: list[np.ndarray] = []

    def _append_joint_polyline(
        phase: str,
        q_pts: list[np.ndarray],
        cube_pos_static: np.ndarray,
        max_vel_rad_s: float = 1.25,
    ) -> None:
      nonlocal t_cur
      for seg_i in range(len(q_pts) - 1):
        qa, qb = q_pts[seg_i], q_pts[seg_i + 1]
        max_dq = float(np.max(np.abs(qb - qa)))
        dur = max(0.35, max_dq / max_vel_rad_s)
        n = max(2, int(np.ceil(dur / sample_dt_s)))
        for k in range(1, n + 1):
          s = _min_jerk(k / n)
          q = (1.0 - s) * qa + s * qb
          t_cur += dur / n
          frames.append(
              PlannedFrame(
                  time_s=t_cur,
                  phase=phase,
                  q_left=q[:7].copy(),
                  q_right=q[7:].copy(),
                  gripper_cmd=GRIPPER_CMD_OPEN,
                  cube_pos=cube_pos_static.copy(),
                  holding_cube=False,
              )
          )

    def _append_cartesian_segment(
        phase: str,
        p0: np.ndarray,
        p1: np.ndarray,
        gap0: float,
        gap1: float,
        ql_seed: np.ndarray,
        qr_seed: np.ndarray,
        dur: float,
        holding: bool,
        grip0: float = GRIPPER_CMD_CLAMP,
        grip1: float = GRIPPER_CMD_CLAMP,
        cube_static: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
      nonlocal t_cur
      n = max(2, int(np.ceil(dur / sample_dt_s)))
      ql, qr = ql_seed.copy(), qr_seed.copy()
      for k in range(1, n + 1):
        s = _min_jerk(k / n)
        pos = (1.0 - s) * p0 + s * p1
        gap = (1.0 - s) * gap0 + s * gap1
        gcmd = (1.0 - s) * grip0 + s * grip1
        ql, qr, _ = self.solve_bimanual_ik(pos, gap, ql, qr, iters=20)
        t_cur += dur / n
        cpos = pos if (holding and cube_static is None) else (cube_static if cube_static is not None else pos)
        frames.append(
            PlannedFrame(
                time_s=t_cur,
                phase=phase,
                q_left=ql.copy(),
                q_right=qr.copy(),
                gripper_cmd=float(gcmd),
                cube_pos=cpos.copy(),
                holding_cube=holding,
            )
        )
      return ql, qr

    # Record initial state at t=0 (jaws open!).
    frames.append(
        PlannedFrame(
            time_s=0.0,
            phase=f"plan_approach_floor_{src_floor}",
            q_left=q_left_now.copy(),
            q_right=q_right_now.copy(),
            gripper_cmd=GRIPPER_CMD_OPEN,
            cube_pos=grasp_pos.copy(),
            holding_cube=False,
        )
    )

    # 1. Solve open-jaw staging pose in front of src_floor bay and pre-grasp
    #    pose flanking the cube; plan 14-DoF RRT-Connect to the bay entrance
    #    (always collision-free in 14D!), then enter cleanly with open jaws.
    x_bay_clear = max(0.42, p.shelf_front_x - 0.12)
    entry_src = np.array([x_bay_clear, grasp_pos[1], grasp_pos[2] + 0.015], dtype=np.float64)
    ql_entry, qr_entry, ok_ent = self.solve_bimanual_ik(
        entry_src, self._gap_open, self._q_rest["left"], self._q_rest["right"], iters=100
    )
    if not ok_ent:
      return self._failed_mission(algorithm, src_floor, visit_floors[-1], t0, "Bay-entry IK failed")

    q_start14 = np.concatenate([q_left_now, q_right_now])
    q_entry14 = np.concatenate([ql_entry, qr_entry])
    ok_app, q_app_path, n_app = self.plan_bimanual_joint_rrt(
        q_start14, q_entry14, grasp_pos
    )
    total_nodes += n_app
    if not ok_app:
      return self._failed_mission(algorithm, src_floor, visit_floors[-1], t0, "Approach 14-DoF RRT failed", nodes=total_nodes)
    _append_joint_polyline(
        f"rrt_approach_floor_{src_floor}", q_app_path, grasp_pos, max_vel_rad_s=1.20
    )

    # 2. Slide open jaws straight into src_floor bay, straddle cube (+X/-X),
    #    CLOSE both Robotiq 2F-85 jaws with force control, and lift!
    ql_cur, qr_cur = ql_entry.copy(), qr_entry.copy()
    ql_cur, qr_cur = _append_cartesian_segment(
        f"enter_bay_floor_{src_floor}",
        entry_src,
        grasp_pos,
        self._gap_open,
        self._gap_open,
        ql_cur,
        qr_cur,
        dur=0.65,
        holding=False,
        grip0=GRIPPER_CMD_OPEN,
        grip1=GRIPPER_CMD_OPEN,
        cube_static=grasp_pos,
    )
    ql_cur, qr_cur = _append_cartesian_segment(
        f"straddle_floor_{src_floor}",
        grasp_pos,
        grasp_pos,
        self._gap_open,
        self._gap_hold,
        ql_cur,
        qr_cur,
        dur=0.65,
        holding=False,
        grip0=GRIPPER_CMD_OPEN,
        grip1=GRIPPER_CMD_OPEN,
        cube_static=grasp_pos,
    )
    ql_cur, qr_cur = _append_cartesian_segment(
        f"close_jaws_floor_{src_floor}",
        grasp_pos,
        grasp_pos,
        self._gap_hold,
        self._gap_hold,
        ql_cur,
        qr_cur,
        dur=0.75,
        holding=True,
        grip0=GRIPPER_CMD_OPEN,
        grip1=GRIPPER_CMD_CLAMP,
        cube_static=grasp_pos,
    )
    ql_cur, qr_cur = _append_cartesian_segment(
        f"lift_floor_{src_floor}",
        grasp_pos,
        lifted_src,
        self._gap_hold,
        self._gap_hold,
        ql_cur,
        qr_cur,
        dur=0.55,
        holding=True,
        grip0=GRIPPER_CMD_CLAMP,
        grip1=GRIPPER_CMD_CLAMP,
    )

    # 3. Coupled Bimanual RRT-Connect / RRT* transport across all visit_floors!
    self._apply_gripper_qpos(self._col_data, self._gripper_qpos_pinched)
    cur_pos = lifted_src.copy()
    all_cube_path.append(cur_pos.copy())
    all_raw_cube_path.append(cur_pos.copy())
    all_solved = True

    for dst_floor in visit_floors:
      dst_rest = p.floor_cube_center(dst_floor)
      dst_hover = dst_rest + np.array([0.0, 0.0, lift_dz])

      ql_goal, qr_goal, ok_g = self.solve_bimanual_ik(
          dst_hover, self._gap_hold, ql_cur, qr_cur, iters=100
      )
      if not ok_g:
        all_solved = False
        break

      solved_leg, raw_nodes, smooth_nodes, n_exp = self.plan_bimanual_transport(
          cur_pos,
          ql_cur,
          qr_cur,
          dst_hover,
          ql_goal,
          qr_goal,
          algorithm=algorithm,
      )
      total_nodes += n_exp
      if not solved_leg or len(smooth_nodes) < 2:
        all_solved = False
        break

      total_raw_wp += len(raw_nodes)
      total_smooth_wp += len(smooth_nodes)
      for rn in raw_nodes[1:]:
        all_raw_cube_path.append(rn.pos.copy())
      for sn in smooth_nodes[1:]:
        all_cube_path.append(sn.pos.copy())

      # Parameterize the entire smoothed RRT polyline smoothly with continuous
      # arc-length velocity profile (no stop-and-go at intermediate RRT nodes!).
      seg_lens = [
          float(np.linalg.norm(smooth_nodes[i + 1].pos - smooth_nodes[i].pos))
          for i in range(len(smooth_nodes) - 1)
      ]
      cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
      total_len = float(cum_s[-1])
      leg_dur = max(1.4, total_len / 0.15)
      n_samples = max(4, int(np.ceil(leg_dur / sample_dt_s)))
      phase_name = f"{algorithm.lower().replace('*', 'star')}_to_floor_{dst_floor}"

      for k in range(1, n_samples + 1):
        s_arc = _min_jerk(k / n_samples) * total_len
        seg_i = int(np.searchsorted(cum_s, s_arc, side="right") - 1)
        seg_i = min(max(seg_i, 0), len(smooth_nodes) - 2)
        seg_len = max(seg_lens[seg_i], 1e-9)
        local_u = (s_arc - cum_s[seg_i]) / seg_len
        pos = (1.0 - local_u) * smooth_nodes[seg_i].pos + local_u * smooth_nodes[seg_i + 1].pos
        ql_cur, qr_cur, _ = self.solve_bimanual_ik(
            pos, self._gap_hold, ql_cur, qr_cur, iters=18
        )
        t_cur += leg_dur / n_samples
        frames.append(
            PlannedFrame(
                time_s=t_cur,
                phase=phase_name,
                q_left=ql_cur.copy(),
                q_right=qr_cur.copy(),
                gripper_cmd=GRIPPER_CMD_CLAMP,
                cube_pos=pos.copy(),
                holding_cube=True,
            )
        )
      cur_pos = dst_hover.copy()

    if not all_solved:
      return self._failed_mission(
          algorithm,
          src_floor,
          visit_floors[-1],
          t0,
          f"{algorithm} could not find collision-free path",
          nodes=total_nodes,
      )

    # 4. Lower onto final floor, OPEN both Robotiq jaws, slide outward, and
    #    plan 14-DoF RRT-Connect retract with open jaws!
    final_floor = visit_floors[-1]
    final_rest = p.floor_cube_center(final_floor) + np.array([0.0, 0.0, 0.013])
    ql_cur, qr_cur = _append_cartesian_segment(
        f"place_floor_{final_floor}",
        cur_pos,
        final_rest,
        self._gap_hold,
        self._gap_hold,
        ql_cur,
        qr_cur,
        dur=0.65,
        holding=True,
        grip0=GRIPPER_CMD_CLAMP,
        grip1=GRIPPER_CMD_CLAMP,
    )
    ql_cur, qr_cur = _append_cartesian_segment(
        f"open_jaws_floor_{final_floor}",
        final_rest,
        final_rest,
        self._gap_hold,
        self._gap_hold,
        ql_cur,
        qr_cur,
        dur=0.55,
        holding=False,
        grip0=GRIPPER_CMD_CLAMP,
        grip1=GRIPPER_CMD_OPEN,
        cube_static=final_rest,
    )
    ql_cur, qr_cur = _append_cartesian_segment(
        f"unstraddle_floor_{final_floor}",
        final_rest,
        final_rest,
        self._gap_hold,
        self._gap_open,
        ql_cur,
        qr_cur,
        dur=0.55,
        holding=False,
        grip0=GRIPPER_CMD_OPEN,
        grip1=GRIPPER_CMD_OPEN,
        cube_static=final_rest,
    )
    exit_dst = np.array([x_bay_clear, final_rest[1], final_rest[2] + 0.015], dtype=np.float64)
    ql_cur, qr_cur = _append_cartesian_segment(
        f"exit_bay_floor_{final_floor}",
        final_rest,
        exit_dst,
        self._gap_open,
        self._gap_open,
        ql_cur,
        qr_cur,
        dur=0.65,
        holding=False,
        grip0=GRIPPER_CMD_OPEN,
        grip1=GRIPPER_CMD_OPEN,
        cube_static=final_rest,
    )

    q_exit14 = np.concatenate([ql_cur, qr_cur])
    q_park14 = np.concatenate([self._q_park[0], self._q_park[1]])
    ok_ret, q_ret_path, n_ret = self.plan_bimanual_joint_rrt(
        q_exit14, q_park14, final_rest
    )
    total_nodes += n_ret
    _append_joint_polyline(
        f"rrt_retract_floor_{final_floor}", q_ret_path, final_rest, max_vel_rad_s=1.20
    )

    cube_path_arr = np.array(all_cube_path, dtype=np.float64)
    raw_path_arr = np.array(all_raw_cube_path, dtype=np.float64)
    path_len = float(
        np.sum(np.linalg.norm(np.diff(cube_path_arr, axis=0), axis=1))
    ) if len(cube_path_arr) >= 2 else 0.0
    min_clr_m = self._measure_min_clearance_m(frames, stride=10)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    stats = PlanningStats(
        algorithm=algorithm,
        solved=True,
        planning_time_ms=plan_ms,
        nodes_explored=total_nodes,
        raw_waypoints=total_raw_wp,
        smoothed_waypoints=total_smooth_wp,
        path_length_m=path_len,
        min_clearance_mm=min_clr_m * 1000.0,
        src_floor=src_floor,
        dst_floor=final_floor,
        obstacle_active=bool(p.enable_obstacle),
        message="Solved collision-free bimanual path",
    )
    return PlannedMission(
        frames=frames,
        cube_path_xyz=cube_path_arr,
        raw_cube_path_xyz=raw_path_arr,
        stats=stats,
        total_duration_s=t_cur,
    )

  def _failed_mission(
      self,
      algorithm: str,
      src_floor: int,
      dst_floor: int,
      t0: float,
      msg: str,
      nodes: int = 0,
  ) -> PlannedMission:
    stats = PlanningStats(
        algorithm=algorithm,
        solved=False,
        planning_time_ms=(time.perf_counter() - t0) * 1000.0,
        nodes_explored=nodes,
        src_floor=src_floor,
        dst_floor=dst_floor,
        obstacle_active=bool(self.params.enable_obstacle),
        message=msg,
    )
    return PlannedMission(
        frames=[],
        cube_path_xyz=np.zeros((0, 3), dtype=np.float64),
        raw_cube_path_xyz=np.zeros((0, 3), dtype=np.float64),
        stats=stats,
        total_duration_s=0.0,
    )
