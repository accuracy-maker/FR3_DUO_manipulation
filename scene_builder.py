"""Procedural MjSpec scene builder for FR3 Duo + 3-floor shelves + cube.

Composes the canonical Menagerie FR3 Duo (dual 7-DoF FR3 arms + Robotiq 2F-85
grippers + tilted spine + ALOHA tabletop + calibrated cameras) with a
physically calibrated 3-floor shelving unit and a graspable cube following
MuJoCo asset standards (separated group=2 visual, group=3 collision, group=4
affordance sites).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys

import mujoco
import numpy as np

# Ensure fr3-duo-control scripts are importable regardless of PYTHONPATH.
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
    build_fr3_duo_spec,
)


@dataclasses.dataclass(frozen=True)
class ShelfSceneParams:
  """Tunable physical parameters for the 3-floor shelf manipulation scene."""

  shelf_x: float = 0.68  # Shelf center X in robot base frame (m).
  shelf_y: float = 0.00  # Shelf center Y in robot base frame (m).
  shelf_width: float = 0.32  # Shelf span along Y (m), clear of wrists when straddling 64 mm cube.
  shelf_depth: float = 0.20  # Shelf span along X (m).
  board_thickness: float = 0.018  # Horizontal shelf board thickness (m).
  floor_spacing: float = 0.220  # Vertical pitch between floor top surfaces (m).
  base_clearance: float = 0.042  # Raised stand legs so Floor 1 sits in FR3 sweet spot.
  cube_size: float = 0.064  # Cube edge length (m, fits inside 85mm 2F-85 jaws).
  cube_mass: float = 0.22  # Cube mass (kg).
  start_floor: int = 1  # Initial cube floor (1, 2, or 3).
  enable_obstacle: bool = True  # Toggleable obstacle baffle mounted on shelf front.
  obstacle_y: float = 0.00  # Lateral position of obstacle (m).
  obstacle_z: float = 0.260  # Vertical center of obstacle (m, protrudes under Floor 2 lip).

  @property
  def floor_top_zs(self) -> tuple[float, float, float]:
    """Top surface Z coordinates (m) of Floor 1, Floor 2, and Floor 3."""
    z1 = self.base_clearance + self.board_thickness
    z2 = z1 + self.floor_spacing
    z3 = z2 + self.floor_spacing
    return (z1, z2, z3)

  @property
  def roof_top_z(self) -> float:
    """Top surface Z coordinate (m) of the top roof cap."""
    return self.floor_top_zs[2] + self.floor_spacing

  @property
  def shelf_front_x(self) -> float:
    """Front (-X) edge of the shelf boards (m)."""
    return self.shelf_x - 0.5 * self.shelf_depth

  @property
  def shelf_back_x(self) -> float:
    """Back (+X) edge of the shelf boards (m)."""
    return self.shelf_x + 0.5 * self.shelf_depth

  def floor_cube_center(self, floor_idx: int, y_offset: float = 0.0) -> np.ndarray:
    """Resting cube center [x, y, z] on `floor_idx` (1, 2, or 3)."""
    if floor_idx not in (1, 2, 3):
      raise ValueError(f"floor_idx must be 1, 2, or 3; got {floor_idx}")
    z_top = self.floor_top_zs[floor_idx - 1]
    return np.array(
        [self.shelf_x - 0.01, self.shelf_y + y_offset, z_top + 0.5 * self.cube_size],
        dtype=np.float64,
    )


def _add_box_part(
    body: mujoco.MjsBody,
    name: str,
    pos: list[float],
    half_size: list[float],
    vis_material: str | None = None,
    vis_rgba: list[float] | None = None,
    col_rgba: list[float] = (0.20, 0.75, 0.35, 0.45),
    friction: list[float] = (0.9, 0.02, 0.005),
    condim: int = 4,
    solref: list[float] = (0.005, 1.0),
    solimp: list[float] = (0.95, 0.99, 0.001, 0.5, 2.0),
    mass: float | None = None,
    density: float | None = None,
) -> None:
  """Adds paired group=2 visual (zero mass) and group=3 collision box geoms."""
  vis_kwargs = dict(
      name=f"{name}_visual",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=list(pos),
      size=list(half_size),
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  if vis_material is not None:
    vis_kwargs["material"] = vis_material
  if vis_rgba is not None:
    vis_kwargs["rgba"] = list(vis_rgba)
  body.add_geom(**vis_kwargs)

  col_kwargs = dict(
      name=f"{name}_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=list(pos),
      size=list(half_size),
      group=3,
      contype=1,
      conaffinity=1,
      condim=condim,
      friction=list(friction),
      solref=list(solref),
      solimp=list(solimp),
      rgba=list(col_rgba),
  )
  if mass is not None:
    col_kwargs["mass"] = float(mass)
  elif density is not None:
    col_kwargs["density"] = float(density)
  body.add_geom(**col_kwargs)


def _add_scene_materials(spec: mujoco.MjSpec) -> None:
  """Adds clean procedural PBR textures and materials for shelves and cube."""
  spec.add_texture(
      name="studio_skybox",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.78, 0.84, 0.90],
      rgb2=[0.22, 0.27, 0.33],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name="lab_floor_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.24, 0.27, 0.31],
      rgb2=[0.19, 0.22, 0.26],
      markrgb=[0.35, 0.38, 0.42],
      width=256,
      height=256,
  )
  spec.add_texture(
      name="shelf_wood_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.74, 0.59, 0.41],
      rgb2=[0.66, 0.51, 0.34],
      width=128,
      height=128,
  )
  spec.add_texture(
      name="cube_grid_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.91, 0.40, 0.16],
      rgb2=[0.84, 0.33, 0.12],
      markrgb=[0.98, 0.88, 0.76],
      width=128,
      height=128,
  )

  floor_mat = spec.add_material(
      name="lab_floor_mat",
      texrepeat=[8, 8],
      texuniform=True,
      roughness=0.75,
      metallic=0.0,
      reflectance=0.08,
  )
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_floor_tex"

  wood_mat = spec.add_material(
      name="shelf_wood_mat",
      texrepeat=[2, 1],
      roughness=0.55,
      metallic=0.0,
  )
  wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "shelf_wood_tex"

  spec.add_material(
      name="shelf_steel_mat",
      rgba=[0.20, 0.22, 0.26, 1.0],
      roughness=0.38,
      metallic=0.65,
  )
  spec.add_material(
      name="shelf_back_mat",
      rgba=[0.28, 0.31, 0.36, 1.0],
      roughness=0.60,
      metallic=0.30,
  )

  cube_mat = spec.add_material(
      name="cube_body_mat",
      texrepeat=[2, 2],
      roughness=0.45,
      metallic=0.0,
  )
  cube_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cube_grid_tex"

  spec.add_material(
      name="cube_grip_pad_mat",
      rgba=[0.18, 0.20, 0.24, 1.0],
      roughness=0.85,
      metallic=0.0,
  )

  # Color-coded floor trim accents (Floor 1 = teal, Floor 2 = amber, Floor 3 = emerald).
  spec.add_material(
      name="floor_1_accent_mat",
      rgba=[0.14, 0.56, 0.78, 1.0],
      roughness=0.40,
      metallic=0.0,
  )
  spec.add_material(
      name="floor_2_accent_mat",
      rgba=[0.90, 0.65, 0.14, 1.0],
      roughness=0.40,
      metallic=0.0,
  )
  spec.add_material(
      name="floor_3_accent_mat",
      rgba=[0.18, 0.68, 0.42, 1.0],
      roughness=0.40,
      metallic=0.0,
  )
  spec.add_material(
      name="obstacle_mat",
      rgba=[0.86, 0.19, 0.22, 1.0],
      roughness=0.35,
      metallic=0.15,
  )


def _add_three_floor_shelves(
    spec: mujoco.MjSpec, params: ShelfSceneParams
) -> None:
  """Adds a cantilevered 3-floor shelving unit standing flush on z=0."""
  shelf_body = spec.worldbody.add_body(
      name="three_floor_shelf",
      pos=[params.shelf_x, params.shelf_y, 0.0],
  )

  half_d = 0.5 * params.shelf_depth
  half_w = 0.5 * params.shelf_width
  half_t = 0.5 * params.board_thickness
  floor_zs = params.floor_top_zs
  roof_z = params.roof_top_z
  accent_mats = (
      "floor_1_accent_mat",
      "floor_2_accent_mat",
      "floor_3_accent_mat",
  )

  # 1. Three shelf floor boards + top roof cap.
  board_specs = [
      ("shelf_floor_1_board", floor_zs[0] - half_t, accent_mats[0]),
      ("shelf_floor_2_board", floor_zs[1] - half_t, accent_mats[1]),
      ("shelf_floor_3_board", floor_zs[2] - half_t, accent_mats[2]),
      ("shelf_roof_board", roof_z - half_t, None),
  ]
  for name, z_center, accent_mat in board_specs:
    _add_box_part(
        shelf_body,
        name=name,
        pos=[0.0, 0.0, z_center],
        half_size=[half_d, half_w, half_t],
        vis_material="shelf_wood_mat",
        col_rgba=[0.20, 0.75, 0.35, 0.45],
        friction=[0.85, 0.02, 0.005],
    )
    if accent_mat is not None:
      # Thin front-edge color trim strip (visual only, flush on -X face).
      shelf_body.add_geom(
          name=f"{name}_trim_visual",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[-half_d - 0.0015, 0.0, z_center],
          size=[0.0015, half_w - 0.004, half_t * 0.55],
          material=accent_mat,
          group=2,
          contype=0,
          conaffinity=0,
          density=0.0,
          mass=0.0,
      )
      # Subtle visual landing pad on top of each floor (2 mm proud, no z-fighting).
      pad_half = 0.5 * params.cube_size + 0.012
      shelf_body.add_geom(
          name=f"{name}_pad_visual",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[-0.01, 0.0, z_center + half_t + 0.001],
          size=[pad_half, pad_half, 0.001],
          material=accent_mat,
          group=2,
          contype=0,
          conaffinity=0,
          density=0.0,
          mass=0.0,
      )

  # 2. Rear vertical steel uprights (+X back corners so sides/front stay open
  #    for dual-arm wrists while keeping realistic structural support).
  post_half_x = 0.014
  post_half_y = 0.014
  post_h = roof_z + 0.01
  post_x = half_d + post_half_x
  for side_name, sign in (("left", 1.0), ("right", -1.0)):
    post_y = sign * (half_w - post_half_y)
    _add_box_part(
        shelf_body,
        name=f"shelf_rear_post_{side_name}",
        pos=[post_x, post_y, 0.5 * post_h],
        half_size=[post_half_x, post_half_y, 0.5 * post_h],
        vis_material="shelf_steel_mat",
        col_rgba=[0.25, 0.55, 0.90, 0.45],
    )
    # Sturdy base foot runner extending forward underneath Floor 1.
    _add_box_part(
        shelf_body,
        name=f"shelf_base_foot_{side_name}",
        pos=[0.01, post_y, 0.5 * params.base_clearance],
        half_size=[half_d + post_half_x, post_half_y, 0.5 * params.base_clearance],
        vis_material="shelf_steel_mat",
        col_rgba=[0.25, 0.55, 0.90, 0.45],
    )
    # Rear gusset support strips under Floors 2, 3, and Roof (kept near +X back
    # so dual-arm grippers entering from -X have full clearance).
    for idx, z_top in enumerate((floor_zs[1], floor_zs[2], roof_z), start=2):
      _add_box_part(
          shelf_body,
          name=f"shelf_bracket_{side_name}_f{idx}",
          pos=[half_d - 0.032, post_y, z_top - params.board_thickness - 0.016],
          half_size=[0.032, 0.008, 0.016],
          vis_material="shelf_steel_mat",
          col_rgba=[0.25, 0.55, 0.90, 0.45],
      )

  # 3. Rear slatted cross-bars (backstop behind each floor).
  back_x = half_d + 2.0 * post_half_x - 0.004
  for idx, z_top in enumerate(floor_zs, start=1):
    _add_box_part(
        shelf_body,
        name=f"shelf_back_rail_f{idx}",
        pos=[back_x, 0.0, z_top + 0.055],
        half_size=[0.005, half_w - post_half_y, 0.022],
        vis_material="shelf_back_mat",
        col_rgba=[0.25, 0.55, 0.90, 0.45],
    )

  # 4. Semantic affordance sites (group=4, visible when Shift+4 is toggled).
  half_c = 0.5 * params.cube_size
  for idx, z_top in enumerate(floor_zs, start=1):
    shelf_body.add_site(
        name=f"floor_{idx}_target_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.01, 0.0, z_top + half_c],
        size=[half_c, half_c, half_c],
        rgba=[0.15, 0.80, 0.85, 0.30],
    )


def _add_shelf_obstacle(
    spec: mujoco.MjSpec, params: ShelfSceneParams
) -> None:
  """Adds a toggleable red obstacle baffle protruding from the shelf front.

  Physically mounted to the front (-X) edge of the middle shelf so any tight
  vertical transfer collides with it and the sampling-based motion planner must
  discover a wider collision-free 3D detour around it.
  """
  if not params.enable_obstacle:
    return
  obs_x = params.shelf_front_x - 0.025
  obs_body = spec.worldbody.add_body(
      name="shelf_obstacle",
      pos=[obs_x, params.obstacle_y, params.obstacle_z],
  )
  _add_box_part(
      obs_body,
      name="shelf_obstacle_block",
      pos=[0.0, 0.0, 0.0],
      half_size=[0.025, 0.065, 0.024],
      vis_material="obstacle_mat",
      col_rgba=[0.95, 0.20, 0.20, 0.50],
  )


def _add_manipulation_cube(
    spec: mujoco.MjSpec, params: ShelfSceneParams
) -> None:
  """Adds the free-floating manipulation cube on `params.start_floor`."""
  half_c = 0.5 * params.cube_size
  start_pos = params.floor_cube_center(params.start_floor)

  cube_body = spec.worldbody.add_body(
      name="target_cube",
      pos=start_pos.tolist(),
  )
  cube_body.add_freejoint(name="target_cube_freejoint")

  # Core cube visual + collider (group=2 visual, group=3 collision).
  _add_box_part(
      cube_body,
      name="target_cube_body",
      pos=[0.0, 0.0, 0.0],
      half_size=[half_c, half_c, half_c],
      vis_material="cube_body_mat",
      col_rgba=[0.95, 0.55, 0.15, 0.50],
      friction=[1.35, 0.03, 0.008],
      condim=6,
      solref=[0.004, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      mass=params.cube_mass,
  )

  # Subtle visual rubber grip inlays on the +X (back) and -X (front) faces
  # where both Robotiq 2F-85 jaws physically pinch the cube!
  inlay_r = half_c * 0.72
  for side_name, sign in (("front", -1.0), ("back", 1.0)):
    cube_body.add_geom(
        name=f"target_cube_grip_inlay_{side_name}_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sign * (half_c - 0.0005), 0.0, 0.0],
        size=[0.001, inlay_r, inlay_r],
        material="cube_grip_pad_mat",
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
    )
    cube_body.add_site(
        name=f"cube_grasp_site_{side_name}",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sign * half_c, 0.0, 0.0],
        size=[0.003, inlay_r * 0.8, inlay_r * 0.8],
        rgba=[0.95, 0.25, 0.25, 0.35],
    )


def _enhance_gripper_pad_contact(spec: mujoco.MjSpec) -> None:
  """Increases silicone pad friction on Robotiq 2F-85 finger tips for clean hold."""
  for geom in spec.geoms:
    if "pad" in str(geom.name):
      geom.friction = [1.4, 0.03, 0.008]
      geom.condim = 6
      geom.solref = [0.004, 1.0]
      geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]


def build_shelf_cube_spec(params: ShelfSceneParams | None = None) -> mujoco.MjSpec:
  """Builds the complete FR3 Duo + 3-floor shelves + cube `MjSpec`."""
  p = params or ShelfSceneParams()
  # Disable the 30 mm inter-arm clearance gap padding so Robotiq finger pads
  # contact the cube flush at real geometry during dynamic grasping.
  spec = build_fr3_duo_spec(
      config={"min_inter_arm_clearance_m": 0.0},
      include_arena=True,
      add_gravcomp=True,
  )
  spec.modelname = "fr3_duo_three_floor_shelves"
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 15

  # Studio visual framing and lighting.
  spec.visual.headlight.diffuse = [0.55, 0.55, 0.58]
  spec.visual.headlight.ambient = [0.28, 0.28, 0.30]
  spec.visual.headlight.specular = [0.15, 0.15, 0.15]
  spec.visual.global_.azimuth = 142
  spec.visual.global_.elevation = -22

  _add_scene_materials(spec)

  # Add lab floor plane beneath pedestal/table.
  if spec.geom("lab_floor") is None:
    spec.worldbody.add_geom(
        name="lab_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.75],
        size=[0.0, 0.0, 0.05],
        material="lab_floor_mat",
        group=0,
        contype=1,
        conaffinity=1,
    )

  # Add warm key + cool fill lights for crisp 3D depth on the shelves.
  spec.worldbody.add_light(
      name="shelf_key_light",
      pos=[-0.35, -0.85, 1.55],
      dir=[0.55, 0.45, -0.70],
      diffuse=[0.70, 0.68, 0.65],
      castshadow=True,
  )
  spec.worldbody.add_light(
      name="shelf_fill_light",
      pos=[0.25, 1.05, 1.25],
      dir=[0.25, -0.65, -0.60],
      diffuse=[0.35, 0.38, 0.45],
      castshadow=False,
  )

  # Add an angled overview camera for inspection and recording.
  spec.worldbody.add_camera(
      name="shelf_overview_cam",
      pos=[-0.05, -1.18, 0.80],
      xyaxes=[0.84, -0.54, 0.0, 0.22, 0.35, 0.91],
      fovy=46.0,
  )
  spec.worldbody.add_camera(
      name="shelf_side_cam",
      pos=[0.62, -1.20, 0.46],
      xyaxes=[1.0, 0.0, 0.0, 0.0, 0.14, 0.99],
      fovy=44.0,
  )

  _add_three_floor_shelves(spec, p)
  _add_shelf_obstacle(spec, p)
  _add_manipulation_cube(spec, p)
  _enhance_gripper_pad_contact(spec)
  return spec


def reset_to_ready_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    params: ShelfSceneParams | None = None,
    gripper_cmd: float = 0.0,
) -> None:
  """Resets robot joints to canonical rest pose and cube to `start_floor`."""
  p = params or ShelfSceneParams()
  mujoco.mj_resetData(model, data)

  for arm in ("left", "right"):
    qpos_addrs, _ = arm_joint_qpos_and_dof_addrs(model, arm)
    for addr, val in zip(qpos_addrs, DEFAULT_REST_POSE_RAD[arm]):
      data.qpos[addr] = val

  # Set cube freejoint pose cleanly onto start_floor.
  jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_freejoint")
  if jnt_id >= 0:
    qadr = int(model.jnt_qposadr[jnt_id])
    data.qpos[qadr : qadr + 3] = p.floor_cube_center(p.start_floor)
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

  data.ctrl[0:7] = DEFAULT_REST_POSE_RAD["left"]
  data.ctrl[7:14] = DEFAULT_REST_POSE_RAD["right"]
  data.ctrl[14] = float(gripper_cmd)
  data.ctrl[15] = float(gripper_cmd)
  mujoco.mj_forward(model, data)
