"""Simulation-side MuJoCo Studio plugin for FR3 Duo 3-floor shelf planning."""

from __future__ import annotations

import os
import pathlib
import sys

_WORKSPACE_DIR = str(pathlib.Path(os.path.abspath(__file__)).parent)
if _WORKSPACE_DIR not in sys.path:
  sys.path.insert(0, _WORKSPACE_DIR)

import bimanual_controller
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import scene_builder

SCENE_XML = os.path.join(_WORKSPACE_DIR, "scene.xml")


class SimPlugin(plugin.SimPlugin):
  """Builds the FR3 Duo shelf scene and drives RRT planning + ghost preview."""

  # Scene parameters (class-level defaults survive hot-reload).
  shelf_x: float = 0.68
  floor_spacing: float = 0.220
  cube_size: float = 0.064
  start_floor: int = 1
  enable_obstacle: bool = True
  obstacle_y: float = 0.00

  # Live planner & controller parameters.
  algorithm: str = "RRT-Connect"
  speed_scale: float = 1.0
  ghost_speed: float = 2.2
  target_grasp_force_n: float = 25.0
  auto_execute_after_ghost: bool = False
  continuous_loop: bool = False
  running: bool = True

  # Runtime state.
  spec: mujoco.MjSpec | None = None
  controller: bimanual_controller.BimanualShelfController | None = None
  reset_requested: bool = True
  pending_cmd: tuple[str, str] | None = None
  _telemetry_tick: int = 0
  _total_shelf_contacts: int = 0
  _cached_path_version: int = -1
  _cached_cube_path: tuple[tuple[float, float, float], ...] = ()
  _cached_raw_path: tuple[tuple[float, float, float], ...] = ()

  def _current_params(self) -> scene_builder.ShelfSceneParams:
    return scene_builder.ShelfSceneParams(
        shelf_x=float(self.shelf_x),
        floor_spacing=float(self.floor_spacing),
        cube_size=float(self.cube_size),
        start_floor=int(self.start_floor),
        enable_obstacle=bool(self.enable_obstacle),
        obstacle_y=float(self.obstacle_y),
    )

  def _init_controller(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      *,
      start_ghost_preview: bool = True,
  ) -> None:
    params = self._current_params()
    algo = "RRT*" if self.algorithm == "RRT*" else "RRT-Connect"
    self.controller = bimanual_controller.BimanualShelfController(
        model,
        params,
        algorithm=algo,
        speed_scale=self.speed_scale,
        ghost_speed=self.ghost_speed,
        target_grasp_force_n=self.target_grasp_force_n,
        auto_execute_after_ghost=self.auto_execute_after_ghost,
        continuous_loop=self.continuous_loop,
        async_planning=True,
    )
    self.controller.running = self.running
    if start_ghost_preview:
      # Start with a Plan-Only 3-floor tour ghost preview so the user sees the
      # planned motion immediately without the robot running away.
      self.controller.plan_target(data, "tour", execute_after_preview=False)
    else:
      self.controller.reset_idle(data)
    self._cached_path_version = -1

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    params = self._current_params()
    self.spec = scene_builder.build_shelf_cube_spec(params)
    self.handle.set_model(self.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    params = self._current_params()
    if self.reset_requested:
      self.reset_requested = False
      scene_builder.reset_to_ready_pose(event.model, event.data, params)
    self._total_shelf_contacts = 0
    self._telemetry_tick = 0
    self._init_controller(event.model, event.data, start_ghost_preview=True)
    self._publish_viewer_state(event.data)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    self.shelf_x = float(snapshot.shelf_x)
    self.floor_spacing = float(snapshot.floor_spacing)
    self.cube_size = float(snapshot.cube_size)
    self.start_floor = int(snapshot.start_floor)
    self.enable_obstacle = bool(snapshot.enable_obstacle)
    self.obstacle_y = float(snapshot.obstacle_y)
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_control_config(self, snapshot: user_messages.ControlConfig) -> None:
    self.algorithm = "RRT*" if snapshot.algorithm == "RRT*" else "RRT-Connect"
    self.speed_scale = float(snapshot.speed_scale)
    self.ghost_speed = float(snapshot.ghost_speed)
    self.target_grasp_force_n = float(snapshot.target_grasp_force_n)
    self.auto_execute_after_ghost = bool(snapshot.auto_execute_after_ghost)
    self.continuous_loop = bool(snapshot.continuous_loop)
    self.running = bool(snapshot.running)
    if self.controller is not None:
      self.controller.algorithm = self.algorithm
      self.controller.speed_scale = max(0.25, min(2.5, self.speed_scale))
      self.controller.ghost_speed = max(0.5, min(5.0, self.ghost_speed))
      self.controller.target_grasp_force_n = max(8.0, min(60.0, self.target_grasp_force_n))
      self.controller.auto_execute_after_ghost = self.auto_execute_after_ghost
      self.controller.continuous_loop = self.continuous_loop
      self.controller.running = self.running

  @messages.handler
  def on_ghost_scrub(self, snapshot: user_messages.GhostScrubSnapshot) -> None:
    if self.controller is not None:
      self.controller.set_manual_ghost_progress(snapshot.progress)

  @messages.handler
  def on_command(self, event: user_messages.CommandEvent) -> None:
    self.pending_cmd = (str(event.action), str(event.target))

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, "w", encoding="utf-8") as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  def _handle_pending_cmd(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    if self.pending_cmd is None:
      return
    action, target = self.pending_cmd
    self.pending_cmd = None

    if action == "reset":
      scene_builder.reset_to_ready_pose(model, data, self._current_params())
      self._total_shelf_contacts = 0
      self._init_controller(model, data, start_ghost_preview=False)
      return

    if self.controller is None:
      self._init_controller(model, data, start_ghost_preview=False)
    assert self.controller is not None

    if action == "plan_only":
      self.running = True
      self.controller.plan_target(data, target, execute_after_preview=False)
    elif action == "plan_and_execute":
      self.running = True
      self.controller.plan_target(data, target, execute_after_preview=True)
    elif action == "execute":
      self.running = True
      self.controller.running = True
      self.controller.approve_execute()
    elif action == "replay_ghost":
      self.running = True
      self.controller.running = True
      self.controller.replay_ghost()
    elif action == "replan":
      self.running = True
      self.controller.running = True
      self.controller.replan_current(data)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self.controller is None:
      self._init_controller(event.model, event.data, start_ghost_preview=True)
    self._handle_pending_cmd(event.model, event.data)
    if self.controller is not None:
      self.controller.step_control(event.data)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    self._telemetry_tick += 1
    if self._telemetry_tick % 8 != 0:
      return
    self._publish_viewer_state(event.data)

  def _publish_viewer_state(self, data: mujoco.MjData) -> None:
    ctrl = self.controller
    if ctrl is None:
      return
    tel = ctrl.read_telemetry(data)
    self._total_shelf_contacts += tel.shelf_arm_contacts

    self.handle.send_to_viewer(
        user_messages.SimTelemetry(
            stage=tel.stage,
            phase=tel.phase,
            algorithm=tel.algorithm,
            current_floor=tel.current_floor,
            target_floor=tel.target_floor,
            holding_cube=tel.holding_cube,
            completed_tours=tel.completed_tours,
            cube_x=tel.cube_pos[0],
            cube_y=tel.cube_pos[1],
            cube_z=tel.cube_pos[2],
            cube_tilt_deg=tel.cube_tilt_deg,
            left_pad_force_n=tel.left_pad_force_n,
            right_pad_force_n=tel.right_pad_force_n,
            target_grasp_force_n=tel.target_grasp_force_n,
            shelf_arm_contacts=self._total_shelf_contacts,
            sim_time=tel.sim_time,
            running=tel.running,
            ghost_progress=tel.ghost_progress,
            exec_progress=tel.exec_progress,
            plan_time_ms=tel.plan_time_ms,
            plan_nodes=tel.plan_nodes,
            plan_raw_wp=tel.plan_raw_wp,
            plan_smooth_wp=tel.plan_smooth_wp,
            plan_length_m=tel.plan_length_m,
            plan_min_clearance_mm=tel.plan_min_clearance_mm,
            plan_message=tel.plan_message,
        )
    )

    m = ctrl.mission
    gf = ctrl.current_ghost_frame()
    if m is not None and gf is not None:
      if ctrl._mission_version != self._cached_path_version:
        self._cached_path_version = ctrl._mission_version
        self._cached_cube_path = tuple(
            (float(pt[0]), float(pt[1]), float(pt[2])) for pt in m.cube_path_xyz
        )
        self._cached_raw_path = tuple(
            (float(pt[0]), float(pt[1]), float(pt[2])) for pt in m.raw_cube_path_xyz
        )
      self.handle.send_to_viewer(
          user_messages.GhostStateSnapshot(
              visible=True,
              stage=ctrl.stage,
              mission_version=ctrl._mission_version,
              ghost_progress=tel.ghost_progress,
              q_left=tuple(float(x) for x in gf.q_left),
              q_right=tuple(float(x) for x in gf.q_right),
              gripper_cmd=float(gf.gripper_cmd),
              cube_pos=(
                  float(gf.cube_pos[0]),
                  float(gf.cube_pos[1]),
                  float(gf.cube_pos[2]),
              ),
              cube_path_xyz=self._cached_cube_path,
              raw_cube_path_xyz=self._cached_raw_path,
          )
      )
    else:
      self.handle.send_to_viewer(
          user_messages.GhostStateSnapshot(visible=False, stage=ctrl.stage)
      )
