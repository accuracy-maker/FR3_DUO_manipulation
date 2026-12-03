"""Launch FR3 Duo 3-floor shelf RRT + Ghost Preview in mujoco.viewer with a GUI panel.

Opens both the `mujoco.viewer` 3D window and a companion dark-themed Tkinter
Control Panel window so every action (Plan Only, Plan + Execute, Execute Plan,
Replay Ghost, Reset, Replan, Target Floor, RRT-Connect/RRT*, Ghost Scrub) is
controlled by clicking buttons—no keyboard shortcuts required.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
import tkinter as tk
from tkinter import ttk

import mujoco
import mujoco.viewer

from bimanual_controller import BimanualShelfController
from ghost_renderer import GhostSceneBuilder, append_geoms_to_renderer_scene
from scene_builder import ShelfSceneParams, build_shelf_cube_spec, reset_to_ready_pose


TARGETS = (
    ("3-Floor Tour", "tour"),
    ("Floor 1 (Bottom)", "floor_1"),
    ("Floor 2 (Middle)", "floor_2"),
    ("Floor 3 (Top)", "floor_3"),
)


class ControlPanelWindow:
  """Dark-themed companion GUI panel polled from the main simulation loop."""

  def __init__(
      self,
      ctrl: BimanualShelfController,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      params: ShelfSceneParams,
  ) -> None:
    self.ctrl = ctrl
    self.model = model
    self.data = data
    self.params = params
    self.closed = False
    self.total_shelf_contacts = 0

    self.root = tk.Tk()
    self.root.title("FR3 Duo Motion Planner Control Panel")
    self.root.geometry("360x740+40+40")
    self.root.configure(bg="#181c22")
    self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # Cache obstacle body & geom IDs for live ON/OFF toggling without reload.
    self._obs_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "shelf_obstacle"
    )
    self._obs_col_gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "shelf_obstacle_block_col"
    )
    self._obs_vis_gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "shelf_obstacle_block_visual"
    )
    self._obs_enabled = bool(params.enable_obstacle)

    # Viewer-side overlay toggles.
    self.show_path_ribbon = tk.BooleanVar(value=True)
    self.show_raw_rrt = tk.BooleanVar(value=False)
    self.continuous_loop = tk.BooleanVar(value=False)
    self.target_var = tk.StringVar(value=TARGETS[0][0])
    self.algo_var = tk.StringVar(value=ctrl.algorithm)
    self.ghost_speed_var = tk.DoubleVar(value=ctrl.ghost_speed)
    self.exec_speed_var = tk.DoubleVar(value=ctrl.speed_scale)
    self.grasp_force_var = tk.DoubleVar(value=ctrl.target_grasp_force_n)
    self.obs_y_var = tk.DoubleVar(value=params.obstacle_y)
    self.scrub_var = tk.DoubleVar(value=0.0)
    self._scrub_updating_from_sim = False

    self._build_ui()
    self._apply_obstacle_state(replan=False)

  def _on_close(self) -> None:
    self.closed = True
    try:
      self.root.destroy()
    except tk.TclError:
      pass

  def _selected_target_key(self) -> str:
    label = self.target_var.get()
    for lbl, key in TARGETS:
      if lbl == label:
        return key
    return "tour"

  def _btn(
      self, parent: tk.Widget, text: str, cmd, bg: str = "#2a313c", fg: str = "#f0f4f8"
  ) -> tk.Button:
    return tk.Button(
        parent,
        text=text,
        command=cmd,
        bg=bg,
        fg=fg,
        activebackground="#3b4656",
        activeforeground="#ffffff",
        relief=tk.FLAT,
        padx=8,
        pady=7,
        font=("Sans", 9, "bold"),
        cursor="hand2",
    )

  def _section_label(self, parent: tk.Widget, text: str) -> None:
    tk.Label(
        parent,
        text=text,
        bg="#181c22",
        fg="#7ad7f0",
        font=("Sans", 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, padx=12, pady=(10, 4))

  def _build_ui(self) -> None:
    style = ttk.Style()
    try:
      style.theme_use("clam")
    except tk.TclError:
      pass
    style.configure("Dark.Horizontal.TProgressbar", troughcolor="#252b34", background="#24b8d8")

    # Header & Live Stage Banner
    hdr = tk.Frame(self.root, bg="#1f252e", padx=12, pady=8)
    hdr.pack(fill=tk.X)
    tk.Label(
        hdr,
        text="FR3 Duo — 3-Floor Shelf Planner",
        bg="#1f252e",
        fg="#ffffff",
        font=("Sans", 11, "bold"),
        anchor="w",
    ).pack(fill=tk.X)
    self.stage_lbl = tk.Label(
        hdr,
        text="Status: IDLE",
        bg="#1f252e",
        fg="#4ce0b3",
        font=("Sans", 9, "bold"),
        anchor="w",
    )
    self.stage_lbl.pack(fill=tk.X, pady=(2, 4))
    self.progress_bar = ttk.Progressbar(
        hdr, mode="determinate", maximum=100.0, style="Dark.Horizontal.TProgressbar"
    )
    self.progress_bar.pack(fill=tk.X)

    # Goal & Algorithm dropdowns
    self._section_label(self.root, "GOAL & PLANNER")
    form = tk.Frame(self.root, bg="#181c22", padx=12)
    form.pack(fill=tk.X)
    form.columnconfigure(1, weight=1)

    tk.Label(form, text="Target:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=0, column=0, sticky="w", pady=3, padx=(0, 8)
    )
    target_box = ttk.Combobox(
        form,
        textvariable=self.target_var,
        values=[lbl for lbl, _ in TARGETS],
        state="readonly",
    )
    target_box.grid(row=0, column=1, sticky="ew", pady=3)

    tk.Label(form, text="Algorithm:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=1, column=0, sticky="w", pady=3, padx=(0, 8)
    )
    algo_box = ttk.Combobox(
        form,
        textvariable=self.algo_var,
        values=("RRT-Connect", "RRT*"),
        state="readonly",
    )
    algo_box.grid(row=1, column=1, sticky="ew", pady=3)
    algo_box.bind("<<ComboboxSelected>>", lambda _: self._on_algo_change())

    # Primary workflow buttons
    self._section_label(self.root, "PLAN & EXECUTE CONTROLS")
    row1 = tk.Frame(self.root, bg="#181c22", padx=12)
    row1.pack(fill=tk.X, pady=3)
    row1.columnconfigure(0, weight=1)
    row1.columnconfigure(1, weight=1)
    self._btn(row1, "Plan Only (Ghost)", self._cmd_plan_only, bg="#1c5d7a").grid(
        row=0, column=0, sticky="ew", padx=(0, 4)
    )
    self._btn(row1, "Plan + Execute", self._cmd_plan_and_exec, bg="#1f7a4c").grid(
        row=0, column=1, sticky="ew", padx=(4, 0)
    )

    row2 = tk.Frame(self.root, bg="#181c22", padx=12)
    row2.pack(fill=tk.X, pady=3)
    row2.columnconfigure(0, weight=1)
    row2.columnconfigure(1, weight=1)
    row2.columnconfigure(2, weight=1)
    self._btn(row2, "Execute Plan", self._cmd_execute, bg="#2c6e49").grid(
        row=0, column=0, sticky="ew", padx=(0, 3)
    )
    self._btn(row2, "Replay Ghost", self._cmd_replay_ghost, bg="#2c496e").grid(
        row=0, column=1, sticky="ew", padx=3
    )
    self._btn(row2, "Reset", self._cmd_reset, bg="#7d2c2c").grid(
        row=0, column=2, sticky="ew", padx=(3, 0)
    )

    row3 = tk.Frame(self.root, bg="#181c22", padx=12)
    row3.pack(fill=tk.X, pady=3)
    row3.columnconfigure(0, weight=1)
    row3.columnconfigure(1, weight=1)
    self.pause_btn = self._btn(row3, "Pause", self._cmd_toggle_pause, bg="#3a414d")
    self.pause_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
    self._btn(row3, "Replan (New Seed)", self._cmd_replan, bg="#3a414d").grid(
        row=0, column=1, sticky="ew", padx=(4, 0)
    )

    # Shelf Obstacle toggle button & Y offset slider
    self._section_label(self.root, "SHELF OBSTACLE")
    obs_frame = tk.Frame(self.root, bg="#181c22", padx=12)
    obs_frame.pack(fill=tk.X, pady=2)
    obs_frame.columnconfigure(1, weight=1)
    self.obs_btn = self._btn(
        obs_frame,
        "Disable Shelf Obstacle" if self._obs_enabled else "Enable Shelf Obstacle",
        self._cmd_toggle_obstacle,
        bg="#8a2c2c" if self._obs_enabled else "#2a5d45",
    )
    self.obs_btn.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))

    tk.Label(obs_frame, text="Obstacle Y:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=1, column=0, sticky="w", padx=(0, 6)
    )
    tk.Scale(
        obs_frame,
        variable=self.obs_y_var,
        from_=-0.14,
        to=0.14,
        resolution=0.01,
        orient=tk.HORIZONTAL,
        command=lambda _: self._apply_obstacle_state(replan=False),
        bg="#181c22",
        fg="#d4dce6",
        troughcolor="#2a313c",
        highlightthickness=0,
    ).grid(row=1, column=1, sticky="ew")

    # Ghost preview & speed sliders
    self._section_label(self.root, "GHOST PREVIEW & SPEED")
    sliders = tk.Frame(self.root, bg="#181c22", padx=12)
    sliders.pack(fill=tk.X)
    sliders.columnconfigure(1, weight=1)

    tk.Label(sliders, text="Scrub Ghost:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=0, column=0, sticky="w"
    )
    tk.Scale(
        sliders,
        variable=self.scrub_var,
        from_=0.0,
        to=1.0,
        resolution=0.01,
        orient=tk.HORIZONTAL,
        command=self._on_scrub,
        bg="#181c22",
        fg="#d4dce6",
        troughcolor="#2a313c",
        highlightthickness=0,
        showvalue=False,
    ).grid(row=0, column=1, sticky="ew")

    tk.Label(sliders, text="Ghost Speed:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=1, column=0, sticky="w"
    )
    tk.Scale(
        sliders,
        variable=self.ghost_speed_var,
        from_=0.5,
        to=4.5,
        resolution=0.1,
        orient=tk.HORIZONTAL,
        command=lambda _: setattr(self.ctrl, "ghost_speed", float(self.ghost_speed_var.get())),
        bg="#181c22",
        fg="#d4dce6",
        troughcolor="#2a313c",
        highlightthickness=0,
    ).grid(row=1, column=1, sticky="ew")

    tk.Label(sliders, text="Exec Speed:", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=2, column=0, sticky="w"
    )
    tk.Scale(
        sliders,
        variable=self.exec_speed_var,
        from_=0.35,
        to=2.0,
        resolution=0.05,
        orient=tk.HORIZONTAL,
        command=lambda _: setattr(self.ctrl, "speed_scale", float(self.exec_speed_var.get())),
        bg="#181c22",
        fg="#d4dce6",
        troughcolor="#2a313c",
        highlightthickness=0,
    ).grid(row=2, column=1, sticky="ew")

    tk.Label(sliders, text="Grasp Force (N):", bg="#181c22", fg="#d4dce6", font=("Sans", 9)).grid(
        row=3, column=0, sticky="w"
    )
    tk.Scale(
        sliders,
        variable=self.grasp_force_var,
        from_=10.0,
        to=50.0,
        resolution=1.0,
        orient=tk.HORIZONTAL,
        command=lambda _: setattr(
            self.ctrl, "target_grasp_force_n", float(self.grasp_force_var.get())
        ),
        bg="#181c22",
        fg="#d4dce6",
        troughcolor="#2a313c",
        highlightthickness=0,
    ).grid(row=3, column=1, sticky="ew")

    checks = tk.Frame(self.root, bg="#181c22", padx=12)
    checks.pack(fill=tk.X, pady=(4, 0))
    for text, var, cmd in (
        ("Show planned 3D path ribbon", self.show_path_ribbon, None),
        ("Show raw pre-shortcut RRT path", self.show_raw_rrt, None),
        (
            "Continuous 3-floor loop (Plan + Execute)",
            self.continuous_loop,
            lambda: setattr(self.ctrl, "continuous_loop", bool(self.continuous_loop.get())),
        ),
    ):
      tk.Checkbutton(
          checks,
          text=text,
          variable=var,
          command=cmd,
          bg="#181c22",
          fg="#d4dce6",
          selectcolor="#252b34",
          activebackground="#181c22",
          activeforeground="#ffffff",
          font=("Sans", 9),
          anchor="w",
      ).pack(fill=tk.X)

    # Telemetry box
    self._section_label(self.root, "LIVE TELEMETRY")
    self.telemetry_txt = tk.Label(
        self.root,
        text="",
        bg="#12151a",
        fg="#cfe3f5",
        font=("Monospace", 8),
        justify=tk.LEFT,
        anchor="nw",
        padx=10,
        pady=8,
    )
    self.telemetry_txt.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

  def _on_algo_change(self) -> None:
    self.ctrl.algorithm = "RRT*" if self.algo_var.get() == "RRT*" else "RRT-Connect"

  def _on_scrub(self, val_str: str) -> None:
    if self._scrub_updating_from_sim:
      return
    if self.ctrl.stage == "previewing_ghost":
      self.ctrl.set_manual_ghost_progress(float(val_str))

  def _cmd_plan_only(self) -> None:
    self._on_algo_change()
    self.ctrl.plan_target(self.data, self._selected_target_key(), execute_after_preview=False)

  def _cmd_plan_and_exec(self) -> None:
    self._on_algo_change()
    self.ctrl.plan_target(self.data, self._selected_target_key(), execute_after_preview=True)

  def _cmd_execute(self) -> None:
    self.ctrl.running = True
    self.ctrl.approve_execute()

  def _cmd_replay_ghost(self) -> None:
    self.ctrl.running = True
    self.ctrl.replay_ghost()

  def _cmd_replan(self) -> None:
    self._on_algo_change()
    self.ctrl.running = True
    self.ctrl.replan_current(self.data)

  def _cmd_reset(self) -> None:
    reset_to_ready_pose(self.model, self.data, self.params)
    self.total_shelf_contacts = 0
    self.ctrl.reset_idle(self.data)

  def _cmd_toggle_pause(self) -> None:
    self.ctrl.running = not self.ctrl.running
    self.pause_btn.configure(text="Pause" if self.ctrl.running else "Resume")

  def _cmd_toggle_obstacle(self) -> None:
    self._obs_enabled = not self._obs_enabled
    self._apply_obstacle_state(replan=True)

  def _apply_obstacle_state(self, *, replan: bool) -> None:
    obs_y = float(self.obs_y_var.get())
    self.params = dataclasses.replace(
        self.params, enable_obstacle=self._obs_enabled, obstacle_y=obs_y
    )
    self.ctrl.params = self.params

    if self._obs_body_id >= 0:
      obs_x = self.params.shelf_front_x - 0.025
      if self._obs_enabled:
        self.model.body_pos[self._obs_body_id] = [obs_x, obs_y, self.params.obstacle_z]
        if self._obs_col_gid >= 0:
          self.model.geom_contype[self._obs_col_gid] = 1
          self.model.geom_conaffinity[self._obs_col_gid] = 1
        if self._obs_vis_gid >= 0:
          self.model.geom_rgba[self._obs_vis_gid, 3] = 1.0
      else:
        # Park obstacle out of sight & disable collisions in live MjModel.
        self.model.body_pos[self._obs_body_id] = [obs_x, obs_y, -5.0]
        if self._obs_col_gid >= 0:
          self.model.geom_contype[self._obs_col_gid] = 0
          self.model.geom_conaffinity[self._obs_col_gid] = 0
        if self._obs_vis_gid >= 0:
          self.model.geom_rgba[self._obs_vis_gid, 3] = 0.0
      mujoco.mj_forward(self.model, self.data)

    if self._obs_enabled:
      self.obs_btn.configure(text="Disable Shelf Obstacle", bg="#8a2c2c")
    else:
      self.obs_btn.configure(text="Enable Shelf Obstacle", bg="#2a5d45")

    if replan and self.ctrl.stage in ("previewing_ghost", "complete", "failed"):
      self.ctrl.plan_target(
          self.data, self._selected_target_key(), execute_after_preview=False
      )

  def update_ui(self) -> None:
    if self.closed:
      return
    tel = self.ctrl.read_telemetry(self.data)
    self.total_shelf_contacts += tel.shelf_arm_contacts

    stage_map = {
        "idle": ("IDLE — Click Plan Only or Plan + Execute", "#9aa7b8"),
        "planning": (f"PLANNING ({tel.algorithm})...", "#ffd166"),
        "previewing_ghost": ("GHOST PREVIEW — Robot Holding Still", "#4cc9f0"),
        "executing": ("EXECUTING PLANNED PATH", "#4ce0b3"),
        "complete": ("COMPLETE", "#6ee7b7"),
        "failed": ("PLANNING FAILED", "#f87171"),
    }
    text, color = stage_map.get(tel.stage, (tel.stage.upper(), "#ffffff"))
    self.stage_lbl.configure(text=text, fg=color)
    self.pause_btn.configure(text="Pause" if self.ctrl.running else "Resume")

    if tel.stage == "previewing_ghost":
      self.progress_bar["value"] = tel.ghost_progress * 100.0
      self._scrub_updating_from_sim = True
      self.scrub_var.set(round(tel.ghost_progress, 2))
      self._scrub_updating_from_sim = False
    elif tel.stage == "executing":
      self.progress_bar["value"] = tel.exec_progress * 100.0
    elif tel.stage == "complete":
      self.progress_bar["value"] = 100.0
    else:
      self.progress_bar["value"] = 0.0

    info = (
        f"Phase:         {tel.phase}\n"
        f"Plan solve:    {tel.plan_time_ms:.0f} ms | {tel.plan_nodes} nodes\n"
        f"Path smooth:   {tel.plan_raw_wp} -> {tel.plan_smooth_wp} wp ({tel.plan_length_m:.2f} m)\n"
        f"Min clearance: {tel.plan_min_clearance_mm:.1f} mm\n"
        f"Cube floor:    Floor {tel.current_floor} -> Floor {tel.target_floor}\n"
        f"Cube XYZ:      ({tel.cube_pos[0]:.3f}, {tel.cube_pos[1]:+.3f}, {tel.cube_pos[2]:.3f}) m\n"
        f"Cube tilt:     {tel.cube_tilt_deg:.2f} deg\n"
        f"Pad forces:    L {tel.left_pad_force_n:4.1f} N | R {tel.right_pad_force_n:4.1f} N (ref {tel.target_grasp_force_n:.0f} N)\n"
        f"Shelf contact: {self.total_shelf_contacts} | Tours: {tel.completed_tours}"
    )
    self.telemetry_txt.configure(text=info)

    try:
      self.root.update_idletasks()
      self.root.update()
    except tk.TclError:
      self.closed = True


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Run FR3 Duo RRT planner + ghost preview in mujoco.viewer with GUI panel."
  )
  parser.add_argument(
      "--algorithm",
      choices=("RRT-Connect", "RRT*"),
      default="RRT-Connect",
      help="Initial motion planning algorithm.",
  )
  parser.add_argument(
      "--no-obstacle",
      action="store_true",
      help="Disable the red shelf-front obstacle.",
  )
  parser.add_argument(
      "--ghost-speed",
      type=float,
      default=2.2,
      help="Initial ghost preview playback speed multiplier.",
  )
  args = parser.parse_args()

  # Always include the obstacle body in the compiled model so the panel button
  # can enable/disable it live without restarting mujoco.viewer.
  build_params = ShelfSceneParams(enable_obstacle=True)
  params = ShelfSceneParams(enable_obstacle=not args.no_obstacle)
  spec = build_shelf_cube_spec(build_params)
  model = spec.compile()
  data = mujoco.MjData(model)
  reset_to_ready_pose(model, data, params)

  ctrl = BimanualShelfController(
      model,
      params,
      algorithm=args.algorithm,
      ghost_speed=args.ghost_speed,
      auto_execute_after_ghost=False,
      continuous_loop=False,
      async_planning=True,
  )
  # Start with a Plan-Only 3-floor ghost preview right away!
  ctrl.plan_target(data, "tour", execute_after_preview=False)
  ghost_builder = GhostSceneBuilder(model)
  panel = ControlPanelWindow(ctrl, model, data, params)

  dt = float(model.opt.timestep)

  with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.55, 0.0, 0.30]
    viewer.cam.distance = 1.65
    viewer.cam.azimuth = 142.0
    viewer.cam.elevation = -22.0

    step_count = 0
    while viewer.is_running() and not panel.closed:
      step_start = time.perf_counter()

      ctrl.step_control(data)
      mujoco.mj_step(model, data)
      step_count += 1

      # Update ghost overlay, viewer, and Tkinter control panel at ~60 Hz.
      if step_count % 8 == 0:
        with viewer.lock():
          viewer.user_scn.ngeom = 0
          m = ctrl.mission
          gf = ctrl.current_ghost_frame()
          if m is not None and gf is not None:
            show_ghost = ctrl.stage == "previewing_ghost"
            extra = ghost_builder.build_extra_geoms(
                show_ghost_robot=show_ghost,
                q_left=gf.q_left,
                q_right=gf.q_right,
                cube_pos=gf.cube_pos,
                gripper_cmd=gf.gripper_cmd,
                cube_path_xyz=m.cube_path_xyz,
                raw_cube_path_xyz=m.raw_cube_path_xyz,
                show_path_ribbon=bool(panel.show_path_ribbon.get()),
                show_raw_rrt_path=bool(panel.show_raw_rrt.get()),
                ghost_alpha=0.35,
            )
            append_geoms_to_renderer_scene(viewer.user_scn, extra)
        viewer.sync()
        panel.update_ui()

      elapsed = time.perf_counter() - step_start
      if elapsed < dt:
        time.sleep(dt - elapsed)

  if not panel.closed:
    panel._on_close()


if __name__ == "__main__":
  main()
