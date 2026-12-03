"""Viewer-side Dear ImGui Studio plugin + 3D Ghost Preview renderer."""

from __future__ import annotations

import os
import pathlib
import sys

_WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent
if str(_WORKSPACE_DIR) not in sys.path:
  sys.path.insert(0, str(_WORKSPACE_DIR))

import ghost_renderer
import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
import numpy as np

imgui = app_plugins.imgui

EDITABLE_FILES = (
    "scene_builder.py",
    "bimanual_planner.py",
    "bimanual_controller.py",
    "ghost_renderer.py",
    "messages.py",
    "sim_plugin.py",
    "viewer_plugin.py",
)

ALGORITHMS = ("RRT-Connect", "RRT*")
TARGETS = (
    ("3-Floor Tour", "tour"),
    ("Floor 1 (Bottom)", "floor_1"),
    ("Floor 2 (Middle)", "floor_2"),
    ("Floor 3 (Top)", "floor_3"),
)


def _short_path(path: pathlib.Path) -> str:
  home = pathlib.Path.home()
  return (
      "~/" + str(path.relative_to(home))
      if path.is_relative_to(home)
      else str(path)
  )


class ViewerPlugin(plugin.ViewerPlugin):
  """FR3 Duo Motion Planning, Ghost Preview, and 3-Floor Shelf Control Panel."""

  # Scene parameters.
  shelf_x: float = 0.68
  floor_spacing: float = 0.220
  cube_size: float = 0.064
  start_floor: int = 1
  enable_obstacle: bool = True
  obstacle_y: float = 0.00

  # Planner & controller parameters.
  target_idx: int = 0  # 0 = 3-Floor Tour, 1..3 = Floor 1..3
  algorithm_idx: int = 0  # 0 = RRT-Connect, 1 = RRT*
  speed_scale: float = 1.0
  ghost_speed: float = 2.2
  target_grasp_force_n: float = 25.0
  auto_execute_after_ghost: bool = False
  continuous_loop: bool = False
  running: bool = True

  # Ghost visualization options (viewer-only).
  show_ghost_during_preview: bool = True
  show_goal_ghost_during_exec: bool = False
  show_path_ribbon: bool = True
  show_raw_rrt_path: bool = False
  ghost_alpha: float = 0.34
  manual_scrub_active: bool = False
  manual_scrub_val: float = 0.0

  telemetry: user_messages.SimTelemetry = user_messages.SimTelemetry()
  ghost_state: user_messages.GhostStateSnapshot = user_messages.GhostStateSnapshot()
  _ghost_builder: ghost_renderer.GhostSceneBuilder | None = None
  window_open: bool = True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._ghost_builder = ghost_renderer.GhostSceneBuilder(event.model)

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.SimTelemetry) -> None:
    self.telemetry = snapshot

  @messages.handler
  def on_ghost_state(self, snapshot: user_messages.GhostStateSnapshot) -> None:
    self.ghost_state = snapshot

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    """Injects translucent ghost FR3 Duo + planned RRT path into extra_geoms."""
    del event
    self.viewer.extra_geoms.clear()
    if self.viewer.model is None:
      return
    if (
        self._ghost_builder is None
        or self._ghost_builder.model is not self.viewer.model
    ):
      self._ghost_builder = ghost_renderer.GhostSceneBuilder(self.viewer.model)

    gs = self.ghost_state
    if not gs.visible or not gs.q_left or not gs.q_right:
      return

    show_robot = (
        (gs.stage == "previewing_ghost" and self.show_ghost_during_preview)
        or (gs.stage == "executing" and self.show_goal_ghost_during_exec)
    )
    if not show_robot and not self.show_path_ribbon and not self.show_raw_rrt_path:
      return

    extra = self._ghost_builder.build_extra_geoms(
        show_ghost_robot=show_robot,
        q_left=np.asarray(gs.q_left, dtype=np.float64),
        q_right=np.asarray(gs.q_right, dtype=np.float64),
        cube_pos=np.asarray(gs.cube_pos, dtype=np.float64),
        gripper_cmd=float(gs.gripper_cmd),
        cube_path_xyz=(
            np.asarray(gs.cube_path_xyz, dtype=np.float64)
            if gs.cube_path_xyz
            else None
        ),
        raw_cube_path_xyz=(
            np.asarray(gs.raw_cube_path_xyz, dtype=np.float64)
            if gs.raw_cube_path_xyz
            else None
        ),
        show_path_ribbon=self.show_path_ribbon,
        show_raw_rrt_path=self.show_raw_rrt_path,
        ghost_alpha=self.ghost_alpha,
    )
    self.viewer.extra_geoms.extend(extra)

  def _send_scene_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SceneConfig(
            shelf_x=self.shelf_x,
            floor_spacing=self.floor_spacing,
            cube_size=self.cube_size,
            start_floor=self.start_floor,
            enable_obstacle=self.enable_obstacle,
            obstacle_y=self.obstacle_y,
        )
    )

  def _send_control_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.ControlConfig(
            algorithm=ALGORITHMS[self.algorithm_idx],
            speed_scale=self.speed_scale,
            ghost_speed=self.ghost_speed,
            target_grasp_force_n=self.target_grasp_force_n,
            auto_execute_after_ghost=self.auto_execute_after_ghost,
            continuous_loop=self.continuous_loop,
            running=self.running,
        )
    )

  def _send_command(self, action: str, target: str | None = None) -> None:
    self.manual_scrub_active = False
    self.viewer.send_to_sim(user_messages.GhostScrubSnapshot(progress=None))
    tgt = target if target is not None else TARGETS[self.target_idx][1]
    self.viewer.send_to_sim(user_messages.CommandEvent(action=action, target=tgt))

  def _build_workflow_gui(self) -> None:
    t = self.telemetry
    imgui.SeparatorText("Plan & Execute Control")

    stage_labels = {
        "idle": "IDLE (Ready)",
        "planning": f"PLANNING ({t.algorithm})...",
        "previewing_ghost": "GHOST PREVIEW (Robot Holding Still)",
        "executing": "EXECUTING PLANNED MOTION",
        "complete": "COMPLETE",
        "failed": "PLANNING FAILED",
    }
    imgui.TextUnformatted(f"Status: {stage_labels.get(t.stage, t.stage.upper())}")
    if t.stage == "previewing_ghost":
      imgui.ProgressBar(
          t.ghost_progress, (-1.0, 0.0), f"Ghost Preview {int(t.ghost_progress * 100)}%"
      )
    elif t.stage == "executing":
      imgui.ProgressBar(
          t.exec_progress, (-1.0, 0.0), f"Robot Execution {int(t.exec_progress * 100)}%"
      )

    # Target & Algorithm selection table.
    form_flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##target_algo", 2, form_flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Goal:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      _, self.target_idx = imgui.Combo(
          "##target_goal", self.target_idx, [lbl for lbl, _ in TARGETS]
      )

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Planner:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      c_alg, self.algorithm_idx = imgui.Combo(
          "##algo", self.algorithm_idx, list(ALGORITHMS)
      )
      if c_alg:
        self._send_control_config()
      imgui.EndTable()

    # Primary workflow row: Plan Only (Ghost) | Plan + Execute
    btn_flags = int(imgui.TableFlags.SizingStretchSame) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##primary_actions", 2, btn_flags):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      if imgui.Button("Plan Only (Ghost)###PlanOnlyBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("plan_only")
      imgui.SetItemTooltip(
          "Run motion planning and loop the\n"
          "3D ghost preview without moving\n"
          "the real robot."
      )
      imgui.TableNextColumn()
      if imgui.Button("Plan + Execute###PlanExecBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("plan_and_execute")
      imgui.SetItemTooltip(
          "Run motion planning, preview the\n"
          "ghost once, then automatically\n"
          "execute on the real FR3 Duo."
      )
      imgui.EndTable()

    # Secondary action row: Execute Plan | Replay Ghost | Reset
    if imgui.BeginTable("##secondary_actions", 3, btn_flags):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      if imgui.Button("Execute Plan###ExecuteBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("execute")
      imgui.SetItemTooltip("Execute the currently previewed\nghost plan on the real robot.")
      imgui.TableNextColumn()
      if imgui.Button("Replay Ghost###ReplayGhostBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("replay_ghost")
      imgui.SetItemTooltip("Replay the ghost preview from 0%\nwhile holding the robot still.")
      imgui.TableNextColumn()
      if imgui.Button("Reset###ResetBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("reset")
      imgui.SetItemTooltip("Reset robot and cube to initial\npose and wait in IDLE.")
      imgui.EndTable()

    # Tertiary row: Pause/Resume | Replan (New Seed)
    if imgui.BeginTable("##tertiary_actions", 2, btn_flags):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      pause_lbl = "Pause###ToggleRunBtn" if self.running else "Resume###ToggleRunBtn"
      if imgui.Button(pause_lbl, (-1.0, 0.0)):
        self.running = not self.running
        self._send_control_config()
      imgui.TableNextColumn()
      if imgui.Button("Replan (New Seed)###ReplanBtn", (-1.0, 0.0)):
        self.running = True
        self._send_control_config()
        self._send_command("replan")
      imgui.EndTable()

    # Manual ghost timeline scrubber when previewing.
    if t.stage == "previewing_ghost":
      scrub_val = self.manual_scrub_val if self.manual_scrub_active else t.ghost_progress
      imgui.SetNextItemWidth(-1.0)
      changed, new_val = imgui.SliderFloat(
          "##ghost_scrub", scrub_val, 0.0, 1.0, "Scrub Ghost: %.2f"
      )
      if changed:
        self.manual_scrub_active = True
        self.manual_scrub_val = new_val
        self.viewer.send_to_sim(user_messages.GhostScrubSnapshot(progress=new_val))

    loop_changed, self.continuous_loop = imgui.Checkbox(
        "Continuous 3-floor loop (in Plan + Execute)", self.continuous_loop
    )
    if loop_changed:
      self._send_control_config()
    _, self.show_path_ribbon = imgui.Checkbox("Show planned 3D path ribbon", self.show_path_ribbon)
    _, self.show_raw_rrt_path = imgui.Checkbox("Show raw pre-shortcut RRT path", self.show_raw_rrt_path)
    _, self.show_goal_ghost_during_exec = imgui.Checkbox(
        "Keep goal ghost during execution", self.show_goal_ghost_during_exec
    )

  def _build_tuning_gui(self) -> None:
    imgui.SeparatorText("Speed, Obstacle & Scene Parameters")
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##params_table", 2, flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

      ctrl_changed = False
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Ghost speed:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      c_gs, self.ghost_speed = imgui.SliderFloat("##gspeed", self.ghost_speed, 0.5, 4.5, "%.1fx")
      ctrl_changed |= c_gs

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Exec speed:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      c_es, self.speed_scale = imgui.SliderFloat("##speed", self.speed_scale, 0.35, 2.0, "%.2fx")
      ctrl_changed |= c_es

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Ghost opacity:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      _, self.ghost_alpha = imgui.SliderFloat("##galpha", self.ghost_alpha, 0.15, 0.70, "%.2f")

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Grasp force:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      c_sq, self.target_grasp_force_n = imgui.SliderFloat(
          "##gforce", self.target_grasp_force_n, 10.0, 50.0, "%.0f N"
      )
      ctrl_changed |= c_sq
      if ctrl_changed:
        self._send_control_config()

      scene_changed = False
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Shelf obstacle:")
      imgui.TableNextColumn()
      s_obs, self.enable_obstacle = imgui.Checkbox("##obs_en", self.enable_obstacle)
      scene_changed |= s_obs

      if self.enable_obstacle:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Obstacle Y:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1.0)
        s_oy, self.obstacle_y = imgui.SliderFloat("##obs_y", self.obstacle_y, -0.14, 0.14, "%+.3f m")
        scene_changed |= s_oy

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Shelf X:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      s1, self.shelf_x = imgui.SliderFloat("##shelf_x", self.shelf_x, 0.63, 0.71, "%.3f m")
      scene_changed |= s1

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Floor spacing:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      s2, self.floor_spacing = imgui.SliderFloat("##spacing", self.floor_spacing, 0.210, 0.245, "%.3f m")
      scene_changed |= s2

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Cube size:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1.0)
      s3, self.cube_size = imgui.SliderFloat("##cube_size", self.cube_size, 0.050, 0.074, "%.3f m")
      scene_changed |= s3

      if scene_changed:
        self._send_scene_config()

      imgui.EndTable()

  def _build_telemetry_gui(self) -> None:
    t = self.telemetry
    imgui.SeparatorText("Planner & Physics Telemetry")
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##telemetry_table", 2, flags):
      imgui.TableSetupColumn("Key", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Value", int(imgui.TableColumnFlags.WidthStretch))

      rows = (
          ("Phase:", t.phase),
          ("Plan solve:", f"{t.plan_time_ms:.0f} ms  |  {t.plan_nodes} RRT nodes"),
          ("Path smooth:", f"{t.plan_raw_wp} -> {t.plan_smooth_wp} wp  ({t.plan_length_m:.2f} m)"),
          ("Min clearance:", f"{t.plan_min_clearance_mm:.1f} mm"),
          ("Cube floor:", f"Floor {t.current_floor}  ->  Floor {t.target_floor}"),
          ("Cube XYZ:", f"({t.cube_x:.3f}, {t.cube_y:+.3f}, {t.cube_z:.3f}) m"),
          ("Cube tilt:", f"{t.cube_tilt_deg:.2f} deg"),
          ("Pad forces:", f"L {t.left_pad_force_n:.1f} N | R {t.right_pad_force_n:.1f} N (ref {t.target_grasp_force_n:.0f} N)"),
          ("Shelf contacts:", f"{t.shelf_arm_contacts}  |  {t.completed_tours} tours"),
      )
      for key, val in rows:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(key)
        imgui.TableNextColumn()
        imgui.TextUnformatted(val)
      imgui.EndTable()

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        "FR3 Duo Motion Planner###Fr3DuoShelfWindow", self.window_open
    )
    try:
      if not expanded:
        return
      imgui.TextUnformatted(f"Workspace: {_short_path(_WORKSPACE_DIR)}")
      imgui.SetItemTooltip(
          "Edit and save any workspace file to\n"
          "hot-reload the live simulation:\n"
          + "\n".join(f"  {name}" for name in EDITABLE_FILES)
      )
      self._build_workflow_gui()
      self._build_tuning_gui()
      self._build_telemetry_gui()

      imgui.Separator()
      if imgui.Button("Bake to scene.xml###BakeSceneBtn"):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip(
          "Write the current Python MjSpec scene\n"
          "to scene.xml and show that file."
      )
    finally:
      imgui.End()
