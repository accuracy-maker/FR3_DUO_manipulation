"""Translucent ghost robot + 3D planned trajectory ribbon overlay builder.

Produces `list[mujoco.MjvGeom]` suitable for both MuJoCo Studio's
`viewer.extra_geoms` (WebViewer / NativeViewer) and offscreen `mujoco.Renderer`
scene injection (`renderer.scene`).
"""

from __future__ import annotations

from pathlib import Path
import sys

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
    arm_joint_qpos_and_dof_addrs,
)


class GhostSceneBuilder:
  """Caches scratch MjData/MjvScene to build ghost overlays at 60 Hz."""

  def __init__(
      self,
      model: mujoco.MjModel,
      open_cmd: float = 0.0,
      closed_cmd: float = 78.0,
  ) -> None:
    self.model = model
    self._open_cmd = float(open_cmd)
    self._closed_cmd = float(max(closed_cmd, open_cmd + 1.0))
    self._data = mujoco.MjData(model)
    self._scene = mujoco.MjvScene(model, maxgeom=1000)
    self._opt = mujoco.MjvOption()
    self._pert = mujoco.MjvPerturb()
    self._cam = mujoco.MjvCamera()

    self._qpos_addrs = {
        "left": arm_joint_qpos_and_dof_addrs(model, "left")[0],
        "right": arm_joint_qpos_and_dof_addrs(model, "right")[0],
    }
    jnt_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_freejoint"
    )
    self._cube_qpos_adr = int(model.jnt_qposadr[jnt_id]) if jnt_id >= 0 else -1

    # Settle the Robotiq 2F-85 4-bar linkage at BOTH open and pinched commands
    # so the ghost animates real jaw opening and closing!
    self._open_finger_qpos = self._settle_gripper_qpos(self._open_cmd)
    self._closed_finger_qpos = self._settle_gripper_qpos(self._closed_cmd)

    # Pre-cache which geom IDs belong to the robot arms vs target cube.
    self._arm_geom_ids: set[int] = set()
    self._cube_geom_ids: set[int] = set()
    for gid in range(model.ngeom):
      bname = model.body(model.geom_bodyid[gid]).name or ""
      if bname.startswith(("left/", "right/")):
        self._arm_geom_ids.add(gid)
      elif bname == "target_cube":
        self._cube_geom_ids.add(gid)

  def _settle_gripper_qpos(self, grip_cmd: float) -> list[tuple[int, float]]:
    tmp = mujoco.MjData(self.model)
    for arm in ("left", "right"):
      for a, v in zip(self._qpos_addrs[arm], DEFAULT_REST_POSE_RAD[arm]):
        tmp.qpos[a] = v
    tmp.ctrl[0:7] = DEFAULT_REST_POSE_RAD["left"]
    tmp.ctrl[7:14] = DEFAULT_REST_POSE_RAD["right"]
    tmp.ctrl[14] = float(grip_cmd)
    tmp.ctrl[15] = float(grip_cmd)
    for _ in range(150):
      mujoco.mj_step(self.model, tmp)
    out: list[tuple[int, float]] = []
    for jid in range(self.model.njnt):
      jname = self.model.joint(jid).name or ""
      if "robotiq_gripper" in jname:
        adr = int(self.model.jnt_qposadr[jid])
        out.append((adr, float(tmp.qpos[adr])))
    return out

  def build_extra_geoms(
      self,
      *,
      show_ghost_robot: bool,
      q_left: np.ndarray | None,
      q_right: np.ndarray | None,
      cube_pos: np.ndarray | None,
      gripper_cmd: float = 0.0,
      cube_path_xyz: np.ndarray | None = None,
      raw_cube_path_xyz: np.ndarray | None = None,
      show_path_ribbon: bool = True,
      show_raw_rrt_path: bool = False,
      ghost_alpha: float = 0.34,
  ) -> list[mujoco.MjvGeom]:
    """Returns decorative MjvGeoms for the ghost robot, ghost cube, and path."""
    geoms: list[mujoco.MjvGeom] = []

    # 1. Translucent full-mesh ghost FR3 Duo + ghost cube (with animated jaws!).
    if show_ghost_robot and q_left is not None and q_right is not None:
      mujoco.mj_resetData(self.model, self._data)
      blend = float(
          np.clip(
              (gripper_cmd - self._open_cmd)
              / (self._closed_cmd - self._open_cmd),
              0.0,
              1.0,
          )
      )
      for (adr, v_open), (_, v_closed) in zip(
          self._open_finger_qpos, self._closed_finger_qpos
      ):
        self._data.qpos[adr] = (1.0 - blend) * v_open + blend * v_closed
      for a, v in zip(self._qpos_addrs["left"], q_left):
        self._data.qpos[a] = float(v)
      for a, v in zip(self._qpos_addrs["right"], q_right):
        self._data.qpos[a] = float(v)
      if self._cube_qpos_adr >= 0 and cube_pos is not None:
        self._data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = cube_pos
        self._data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]

      mujoco.mj_kinematics(self.model, self._data)
      mujoco.mjv_updateScene(
          self.model,
          self._data,
          self._opt,
          self._pert,
          self._cam,
          int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
          self._scene,
      )

      arm_rgba = np.array([0.16, 0.84, 1.0, float(ghost_alpha)], dtype=np.float32)
      cube_rgba = np.array(
          [1.0, 0.62, 0.14, min(0.75, float(ghost_alpha) + 0.18)], dtype=np.float32
      )

      for i in range(self._scene.ngeom):
        g = self._scene.geoms[i]
        if g.objtype != int(mujoco.mjtObj.mjOBJ_GEOM) or g.objid < 0:
          continue
        gid = int(g.objid)
        if gid in self._arm_geom_ids:
          rgba = arm_rgba
        elif gid in self._cube_geom_ids:
          rgba = cube_rgba
        else:
          continue
        ng = mujoco.MjvGeom()
        ng.type = g.type
        ng.dataid = g.dataid
        ng.matid = -1
        ng.pos = g.pos
        ng.mat = g.mat
        ng.size = g.size
        ng.rgba = rgba
        ng.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
        geoms.append(ng)

    # 2. Optional raw (pre-shortcut) RRT path polyline in soft gold.
    if (
        show_raw_rrt_path
        and raw_cube_path_xyz is not None
        and len(raw_cube_path_xyz) >= 2
    ):
      raw_rgba = np.array([0.98, 0.80, 0.18, 0.55], dtype=np.float32)
      for i in range(len(raw_cube_path_xyz) - 1):
        p0 = np.asarray(raw_cube_path_xyz[i], dtype=np.float64)
        p1 = np.asarray(raw_cube_path_xyz[i + 1], dtype=np.float64)
        if float(np.linalg.norm(p1 - p0)) < 1e-4:
          continue
        cg = mujoco.MjvGeom()
        mujoco.mjv_initGeom(
            cg,
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            raw_rgba,
        )
        mujoco.mjv_connector(cg, int(mujoco.mjtGeom.mjGEOM_CAPSULE), 0.0035, p0, p1)
        cg.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
        geoms.append(cg)

    # 3. Smoothed collision-free planned cube path ribbon + waypoint markers.
    if (
        show_path_ribbon
        and cube_path_xyz is not None
        and len(cube_path_xyz) >= 2
    ):
      ribbon_rgba = np.array([0.10, 0.92, 1.0, 0.88], dtype=np.float32)
      node_rgba = np.array([0.15, 1.0, 0.72, 0.95], dtype=np.float32)
      goal_rgba = np.array([0.20, 0.98, 0.45, 0.95], dtype=np.float32)

      for i in range(len(cube_path_xyz) - 1):
        p0 = np.asarray(cube_path_xyz[i], dtype=np.float64)
        p1 = np.asarray(cube_path_xyz[i + 1], dtype=np.float64)
        if float(np.linalg.norm(p1 - p0)) < 1e-4:
          continue
        cg = mujoco.MjvGeom()
        mujoco.mjv_initGeom(
            cg,
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            ribbon_rgba,
        )
        mujoco.mjv_connector(cg, int(mujoco.mjtGeom.mjGEOM_CAPSULE), 0.006, p0, p1)
        cg.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
        geoms.append(cg)

      for idx, pt in enumerate(cube_path_xyz):
        p = np.asarray(pt, dtype=np.float64)
        is_end = idx == len(cube_path_xyz) - 1
        sg = mujoco.MjvGeom()
        mujoco.mjv_initGeom(
            sg,
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            np.array([0.014 if is_end else 0.009, 0.0, 0.0]),
            p,
            np.eye(3).flatten(),
            goal_rgba if is_end else node_rgba,
        )
        sg.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
        geoms.append(sg)

    return geoms


def append_geoms_to_renderer_scene(
    scene: mujoco.MjvScene, extra_geoms: list[mujoco.MjvGeom]
) -> None:
  """Copies decorative ghost MjvGeoms into an offscreen Renderer's MjvScene."""
  for g in extra_geoms:
    if scene.ngeom >= scene.maxgeom:
      break
    dst = scene.geoms[scene.ngeom]
    dst.type = g.type
    dst.dataid = g.dataid
    dst.matid = g.matid
    dst.pos = g.pos
    dst.mat = g.mat
    dst.size = g.size
    dst.rgba = g.rgba
    dst.category = g.category
    dst.objtype = int(mujoco.mjtObj.mjOBJ_UNKNOWN)
    dst.objid = -1
    dst.segid = -1
    scene.ngeom += 1
