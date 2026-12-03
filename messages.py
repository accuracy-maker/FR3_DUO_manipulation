"""Shared Snapshot and Event messages between sim_plugin.py and viewer_plugin.py."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """UI -> sim: geometric scene parameters; changes rebuild the MjSpec scene."""

  shelf_x: float = 0.68
  floor_spacing: float = 0.220
  cube_size: float = 0.064
  start_floor: int = 1
  enable_obstacle: bool = True
  obstacle_y: float = 0.00


@dataclasses.dataclass(frozen=True)
class ControlConfig(messages.Snapshot):
  """UI -> sim: live planner, ghost preview, and force-control parameters."""

  algorithm: str = "RRT-Connect"
  speed_scale: float = 1.0
  ghost_speed: float = 2.2
  target_grasp_force_n: float = 25.0
  auto_execute_after_ghost: bool = False
  continuous_loop: bool = False
  running: bool = True


@dataclasses.dataclass(frozen=True)
class GhostScrubSnapshot(messages.Snapshot):
  """UI -> sim: optional manual scrub progress in [0, 1] (None = auto play)."""

  progress: float | None = None


@dataclasses.dataclass(frozen=True)
class CommandEvent(messages.Event):
  """UI -> sim: discrete action and optional target ('tour' | 'floor_1/2/3')."""

  action: str = "plan_only"
  target: str = "tour"


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: write the current MjSpec scene to scene.xml and load it."""


@dataclasses.dataclass(frozen=True)
class GhostStateSnapshot(messages.Snapshot):
  """sim -> UI: live ghost robot pose + planned 3D cube path for overlay."""

  visible: bool = False
  stage: str = "idle"
  mission_version: int = 0
  ghost_progress: float = 0.0
  q_left: tuple[float, ...] = ()
  q_right: tuple[float, ...] = ()
  gripper_cmd: float = 0.0
  cube_pos: tuple[float, float, float] = (0.66, 0.0, 0.064)
  cube_path_xyz: tuple[tuple[float, float, float], ...] = ()
  raw_cube_path_xyz: tuple[tuple[float, float, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class SimTelemetry(messages.Snapshot):
  """sim -> UI: latest-wins physics, planner, and preview telemetry."""

  stage: str = "idle"
  phase: str = "ready"
  algorithm: str = "RRT-Connect"
  current_floor: int = 1
  target_floor: int = 3
  holding_cube: bool = False
  completed_tours: int = 0
  cube_x: float = 0.66
  cube_y: float = 0.0
  cube_z: float = 0.087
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
