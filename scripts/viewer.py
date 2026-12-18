"""Interactive policy rollout viewer (web GUI, CPU MuJoCo).

  uv run python scripts/viewer.py [--port 8080]        then open http://localhost:8080

Set-up (before a run)
  * choose an object (the YCB training objects and the lab scans),
  * drag / rotate it with the gizmo, or use "Stand upright" and "Drop on table",
  * click a point on the object to set the grasp anchor; the heatmap colours and the three-point
    interface (thumb red, index green, middle blue) follow it,
  * orbit / pan / zoom the view with the mouse.
Run
  * "Start" runs reach (QP) -> close (policy) -> lift -> place, as on the robot,
  * the impact buttons kick the object while it runs; the anchor can be changed mid-reach.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import os
import threading
import time
from pathlib import Path

# One thread for the linear algebra: the default (one per core) made an idle viewer busy on every
# core for small matrices that gain nothing from it.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_var, "1")

import mujoco
import numpy as np
import trimesh
import viser
from mjviser import ViserMujocoScene
from scipy.spatial import cKDTree

from tpg.deploy.pipeline import Pipeline, RunConfig
from tpg.deploy.policy import NumpyPolicy
from tpg.deploy.sim_backend import SimWorld, placed_pose, upright_rotation
from tpg.objects import lab, ycb
from tpg.reach.approach import choose_reach_direction
from tpg.sim import scene

ROOT = Path(__file__).resolve().parents[1]
IDLE_PERIOD = 0.2  # [s] between preview updates while nothing runs
POLICY = ROOT / "deploy" / "policy" / "g1_base_s1_999.npz"
LEVER_POLICY = ROOT / "deploy" / "policy" / "r8_lever.npz"  # pan handle: thumb on top, fingers underneath
HANDLE_POLICY = ROOT / "deploy" / "policy" / "r11_jug.npz"  # handles of standing objects (the jug)
ARM_NOISE = np.array([0.5, 0.35, 0.35, 0.5, 0.35, 0.6])
FINGER_COLORS = ((235, 50, 50), (40, 200, 70), (60, 110, 255))
PHASE_LABEL = {
  "wait": "waiting for pose", "reach": "reach (QP)", "close": "close (policy)", "lift": "lift",
  "hold": "hold", "lower": "lower", "open": "open", "retreat": "retreat",
}


def _viridis(x: np.ndarray) -> np.ndarray:
  """Small viridis approximation, x in [0, 1] -> uint8 RGB."""
  stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=float)
  t = np.clip(x, 0.0, 1.0) * (len(stops) - 1)
  i = np.minimum(t.astype(int), len(stops) - 2)
  f = (t - i)[:, None]
  return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def _quat(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
  return q


def _rot(wxyz) -> np.ndarray:
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, np.asarray(wxyz, dtype=float) / np.linalg.norm(wxyz))
  return R.reshape(3, 3)


def object_catalog() -> dict[str, tuple[str, str]]:
  """Display name -> (set, object name): YCB objects with handoff states, then lab scans."""
  out = {}
  handoff = ROOT / "assets" / "handoff" / "ycb.npz"
  if handoff.exists():
    data = np.load(handoff)
    present = set(np.unique(data["object_id"]).tolist())
    for i, n in enumerate(data["object_names"]):
      if i in present:
        out[f"ycb / {n}"] = ("ycb", str(n))
  for p in sorted((ycb.ROOT / "lab").glob("*/heatmap.npz")):
    out[f"lab / {p.parent.name}"] = ("lab", p.parent.name)
  return out


CANON = ROOT / "assets" / "objects" / "lab_raw" / "unseen_canon.json"


def box_axes(asset, kind: str) -> np.ndarray:
  """Canonical <- mesh transform (4x4) whose rotation rows are the object's box axes.

  Lab scans have arbitrary mesh axes; their canonical frames (minimum-volume box) come from the
  existing deployment's ``unseen_canon.json``, or from an oriented bounding box if an object is
  not listed there. The YCB meshes are already upright in their own frame.
  """
  if kind != "lab":
    return np.eye(4)
  import json

  canon = json.loads(CANON.read_text())["objects"] if CANON.exists() else {}
  if asset.name in canon:
    return np.asarray(canon[asset.name]["T_canon"], dtype=float)
  return np.linalg.inv(np.asarray(asset.mesh().bounding_box_oriented.primitive.transform, dtype=float))


def gizmo_frame(asset, T_canon: np.ndarray, R_upright: np.ndarray | None) -> np.ndarray:
  """Pose of the drag gizmo in the object (mesh) frame: box-aligned axes, origin at the box
  centre, z along the box axis that is vertical when the object stands upright."""
  T = np.eye(4)
  axes = T_canon[:3, :3]
  up = (R_upright.T @ np.array([0.0, 0.0, 1.0])) if R_upright is not None else axes[2]
  k = int(np.argmax(np.abs(axes @ up)))
  z = axes[k] * np.sign(axes[k] @ up)
  x = axes[(k + 1) % 3]
  T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
  box = np.asarray(asset.mesh().vertices) @ axes.T
  T[:3, 3] = axes.T @ (0.5 * (box.min(axis=0) + box.max(axis=0)))
  return T


class _Stop(KeyboardInterrupt):
  """Raised inside the pipeline when the user stops a run (the pipeline treats it as Ctrl-C)."""


class Viewer:
  def __init__(self, port: int, host: str = "0.0.0.0"):
    self.server = viser.ViserServer(host=host, port=port)
    self.server.gui.configure_theme(control_width="large", dark_mode=True)
    self.server.initial_camera.position = (1.0, -0.75, 0.6)
    self.server.initial_camera.look_at = (0.33, 0.0, 0.12)
    self.catalog = object_catalog()
    self.policy = NumpyPolicy(POLICY)
    self.lever_policy = NumpyPolicy(LEVER_POLICY)
    self.handle_policy = NumpyPolicy(HANDLE_POLICY)
    self.lock = threading.Lock()
    self.requests: list[tuple] = []
    self.running = False
    self.paused = False
    self.stop = False
    self.anchor = None  # object frame
    self.impulse = None
    self.result = ""
    self._start = self._reset = False
    self._build_gui()
    first = "ycb / tomato_soup_can" if "ycb / tomato_soup_can" in self.catalog else next(iter(self.catalog))
    self.g_object.value = first
    self._load(first)

  # -- GUI ---------------------------------------------------------------------------------------
  def _build_gui(self) -> None:
    gui = self.server.gui
    gui.add_markdown("### Three-point grasp viewer")
    self.g_status = gui.add_markdown("")
    with gui.add_folder("Object"):
      self.g_object = gui.add_dropdown("Object", tuple(self.catalog))
      self.g_object.on_update(lambda _: self._request("load", self.g_object.value))
      row = gui.add_button_group("Pose", ("Stand upright", "Lay down", "Drop on table"))
      row.on_click(lambda e: self._request("pose", e.target.value))
      self.g_gizmo = gui.add_checkbox("Show drag gizmo", True)
      self.g_gizmo.on_update(lambda _: self._request("gizmo"))
      gui.add_markdown("Drag the arrows / rings to move and rotate the object.")
    with gui.add_folder("Grasp anchor"):
      gui.add_markdown("Click a point on the object to steer the grasp there.")
      self.g_sigma = gui.add_slider("Anchor radius [mm]", 10, 80, 5, 30)
      self.g_sigma.on_update(lambda _: self._request("anchor", self.anchor))
      gui.add_button("Clear anchor (centre of mass)").on_click(lambda _: self._request("anchor", None))
      self.g_heat = gui.add_checkbox("Colour object by grasp score", True)
      self.g_heat.on_update(lambda _: self._request("recolor"))
    with gui.add_folder("Run"):
      row = gui.add_button_group("Control", ("Start", "Pause / resume", "Stop", "Reset"))
      row.on_click(lambda e: self._request("control", e.target.value))
      self.g_stage = gui.add_dropdown("Stop after", ("lift", "close", "reach"))
      self.g_policy = gui.add_checkbox("Learned policy (off: scripted closing only)", True)
      self.g_lever = gui.add_checkbox("Pan handle: lever grasp (r8_lever; off: tilt and hang)", False)
      self.g_handle = gui.add_checkbox("Jug handle policy (r11_jug)", True)
      self.g_contact = gui.add_dropdown("Contact signal", ("effort (as on the robot)", "true (simulator)"))
      self.g_speed = gui.add_slider("Playback speed", 0.1, 2.0, 0.1, 1.0)
      self.g_start = gui.add_dropdown("Arm start", tuple(scene.ARM_STARTS))
      self.g_start.on_update(lambda _: self._request("arm", "home"))
      gui.add_button("Randomise arm start").on_click(lambda _: self._request("arm", "random"))
      gui.add_button("Arm to start posture").on_click(lambda _: self._request("arm", "home"))
    with gui.add_folder("Server"):
      gui.add_markdown("Stops this viewer process (restart: `uv run python scripts/viewer.py`).")
      gui.add_button("Shut down the viewer server", color="red").on_click(lambda _: self._shutdown())
    with gui.add_folder("Perturb the object"):
      self.g_kick = gui.add_slider("Impact (velocity change) [m/s]", 0.05, 1.0, 0.05, 0.25)
      row = gui.add_button_group("Direction", ("+X", "-X", "+Y", "-Y", "Up", "Random"))
      row.on_click(lambda e: self._kick(e.target.value))
    with gui.add_folder("Legend", expand_by_default=False):
      gui.add_markdown(
        "Three-point interface: **thumb** red, **index** green, **middle** blue, joined by the yellow "
        "triangle. Magenta: anchor. Object colour: grasp score (yellow high)."
      )

  def _request(self, kind: str, value=None) -> None:
    with self.lock:
      self.requests.append((kind, value))

  def _kick(self, direction: str) -> None:
    vec = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "Up": (0, 0, 1)}.get(direction)
    if vec is None:
      a = np.random.uniform(0, 2 * np.pi)
      vec = (np.cos(a), np.sin(a), 0.0)
    with self.lock:
      self.impulse = self.g_kick.value * np.asarray(vec, dtype=float)

  # -- scene -------------------------------------------------------------------------------------
  def _load(self, display: str) -> None:
    kind, name = self.catalog[display]
    self.asset = lab.load(name) if kind == "lab" else ycb.load(name)
    self.kind = kind
    self.world = SimWorld(self.asset)
    m = self.world.model
    m.geom_group[m.geom("object_visual").id] = 5  # drawn by this viewer instead (colours, clicks)
    self.server.scene.reset()
    self.mj_scene = ViserMujocoScene(self.server, m, num_envs=1)
    self.mj_scene.camera_tracking_enabled = False  # it would shift the robot relative to our overlays
    self.pipe = None
    self.anchor = None
    self.q_arm0 = scene.ARM_STARTS[self.g_start.value].copy()
    mesh = self.asset.mesh()
    self.mesh_v, self.mesh_f = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)
    self.ray_mesh = trimesh.Trimesh(self.mesh_v, self.mesh_f, process=False)
    self._make_pipeline()
    _, self.vertex_of_candidate = cKDTree(self.pipe.reach.heatmap.thumb).query(self.mesh_v)
    self.obj_frame = self.server.scene.add_frame("/object", show_axes=False)
    self.gizmo = self.server.scene.add_transform_controls("/gizmo", scale=0.14, line_width=3.0)
    self.gizmo.on_update(lambda _: self._request("gizmo_moved"))
    self.markers = [
      self.server.scene.add_icosphere(f"/interface/{i}", radius=0.008, color=c, visible=False)
      for i, c in enumerate(FINGER_COLORS)
    ]
    self.anchor_marker = self.server.scene.add_icosphere("/object/anchor", radius=0.007, color=(255, 0, 220), visible=False)
    T_canon = box_axes(self.asset, kind)
    self.R_upright = upright_rotation(self.asset, axes=T_canon[:3, :3]) if kind == "lab" else None
    self.T_obj_gizmo = gizmo_frame(self.asset, T_canon, self.R_upright)
    self._recolor()
    self._place("Stand upright" if kind == "lab" else "Lay down")
    self.result = ""

  def _make_pipeline(self) -> None:
    cfg = RunConfig(
      stop_after=self.g_stage.value,
      contact="true" if self.g_contact.value.startswith("true") else "effort",
      reach_timeout=40.0,
      lever_grasp=bool(self.g_policy.value and self.g_lever.value),
    )
    policy = self.policy if self.g_policy.value else None
    lever = self.lever_policy if cfg.lever_grasp else None
    handle = self.handle_policy if (self.g_policy.value and self.g_handle.value) else None
    self.pipe = Pipeline(self, self.asset, policy, cfg, log=self._log, lever_policy=lever, handle_policy=handle)
    self._apply_anchor()

  def _log(self, *parts) -> None:
    self.result = " ".join(str(p) for p in parts)

  def _recolor(self) -> None:
    if self.g_heat.value:
      scores = np.asarray(self.pipe.reach._scores)[self.vertex_of_candidate]
      colors = _viridis(scores / max(float(scores.max()), 1e-6))
    else:
      colors = np.tile(np.array([[205, 130, 60]], dtype=np.uint8), (len(self.mesh_v), 1))
    mesh = trimesh.Trimesh(self.mesh_v, self.mesh_f, vertex_colors=colors, process=False)
    handle = self.server.scene.add_mesh_trimesh("/object/mesh", mesh)
    handle.on_click(self._on_object_click)

  def _on_object_click(self, event) -> None:
    T = self.world.object_pose()
    origin = (np.asarray(event.ray_origin) - T[:3, 3]) @ T[:3, :3]
    direction = np.asarray(event.ray_direction) @ T[:3, :3]
    hits, _, _ = self.ray_mesh.ray.intersects_location([origin], [direction], multiple_hits=True)
    if len(hits):
      self._request("anchor", hits[int(np.argmin(np.linalg.norm(hits - origin, axis=1)))])

  def _apply_anchor(self) -> None:
    ctrl = self.pipe.reach
    ctrl.set_anchor(self.anchor, None if self.anchor is None else 1e-3 * self.g_sigma.value)

  def _place(self, how: str) -> None:
    xy = [0.42, 0.0]
    if how == "Drop on table":
      self.world.settle()
    else:
      T = (
        placed_pose(self.asset, self.R_upright if self.R_upright is not None else upright_rotation(self.asset), xy, 0.0)
        if how == "Stand upright"
        else scene.resting_pose(self.asset, xy, 0.0)
      )
      self.world.set_state(self.q_arm0, scene.nominal_hand_pose(), T)
      self.world.settle(1.5)
    self.T_setup = self.world.object_pose()
    self._sync_gizmo()

  def _sync_gizmo(self) -> None:
    T = self.world.object_pose() @ self.T_obj_gizmo
    self.gizmo.position, self.gizmo.wxyz = T[:3, 3], _quat(T[:3, :3])
    self.gizmo.visible = self.g_gizmo.value and not self.running

  def _render(self, phase: str = "") -> None:
    w = self.world
    self.mj_scene.update_from_mjdata(w.data)
    T = w.object_pose()
    self.obj_frame.position, self.obj_frame.wxyz = T[:3, 3], _quat(T[:3, :3])
    pts = self.pipe.target_points if self.pipe is not None else None
    for i, marker in enumerate(self.markers):
      marker.visible = pts is not None
      if pts is not None:
        marker.position = pts[i]
    if pts is not None:
      seg = np.stack([[pts[0], pts[1]], [pts[1], pts[2]], [pts[2], pts[0]]])
      self.server.scene.add_line_segments("/interface/triangle", seg, colors=(255, 220, 30), line_width=3.0)
    self.anchor_marker.visible = self.anchor is not None
    if self.anchor is not None:
      self.anchor_marker.position = self.anchor
    rise = 1e3 * (T[2, 3] - self.T_setup[2, 3])
    contacts = "".join(c for c, on in zip("TIM", w.contacts(), strict=True) if on) or "-"
    state = "paused" if self.paused else ("running" if self.running else "set-up")
    self.g_status.content = (
      f"**{state}**  {PHASE_LABEL.get(phase, phase)}  \n"
      f"time {w.t:5.2f} s · contacts {contacts} · object rise {rise:5.0f} mm  \n"
      f"{self.result}"
    )

  # -- backend interface used by the pipeline ----------------------------------------------------
  def read(self):
    return self.world.read()

  def tracked_pose(self):
    return self.world.tracked_pose()

  def contacts(self):
    return self.world.contacts()

  def fault(self):
    return None

  def wait_tick(self) -> None:
    pass

  def command(self, q_arm, q_hand) -> None:
    w = self.world
    self._handle_requests()
    while self.paused and not self.stop:
      self._handle_requests()
      time.sleep(0.03)
    if self.stop:
      raise _Stop
    with self.lock:
      kick, self.impulse = self.impulse, None
    if kick is not None:
      adr = w.model.jnt_dofadr[w.model.joint(scene.OBJECT_JOINT).id]
      w.data.qvel[adr : adr + 3] += kick
    w.command(q_arm, q_hand)
    self._tick += 1
    if self._tick % 3 == 0:
      phase = self.pipe.rows[-1]["phase"] if self.pipe.rows else "reach"
      self._peak = max(self._peak, w.object_pose()[2, 3] - self.T_setup[2, 3]) if phase == "hold" else self._peak
      self._render(phase)
    self._clock += w.dt / max(self.g_speed.value, 0.05)
    delay = self._clock - time.monotonic()
    if delay > 0:
      time.sleep(delay)
    else:
      self._clock = time.monotonic()

  # -- main loop ---------------------------------------------------------------------------------
  def _handle_requests(self) -> None:
    with self.lock:
      todo, self.requests = self.requests, []
    for kind, value in todo:
      if kind == "anchor":
        self.anchor = None if value is None else np.asarray(value, dtype=float)
        self._apply_anchor()
        self._recolor()
      elif kind == "recolor":
        self._recolor()
      elif kind == "gizmo":
        self._sync_gizmo()
      elif kind == "control":
        if value == "Pause / resume":
          self.paused = not self.paused
        elif value == "Stop":
          self.stop = True
        elif value == "Start" and not self.running:
          self._start = True
        elif value == "Reset":
          self.stop = True
          self._reset = True
      elif self.running:
        continue  # the remaining requests change the set-up; ignored during a run
      elif kind == "load":
        self._load(value)
      elif kind == "pose":
        self._place(value)
      elif kind == "arm":
        noise = 0.6 * np.random.uniform(-ARM_NOISE, ARM_NOISE) if value == "random" else 0.0
        self.q_arm0 = scene.ARM_STARTS[self.g_start.value] + noise
        self.world.set_state(self.q_arm0, scene.nominal_hand_pose(), self.T_setup)
      elif kind == "gizmo_moved":
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rot(self.gizmo.wxyz), np.asarray(self.gizmo.position, dtype=float)
        T = T @ np.linalg.inv(self.T_obj_gizmo)
        self.world.set_state(self.q_arm0, scene.nominal_hand_pose(), T)
        self.T_setup = T

  def _preview(self) -> None:
    """Three-point interface for the current hand and object pose (no motion)."""
    ctrl = self.pipe.reach
    q_arm, q_hand, _ = self.world.read()
    T = self.world.object_pose()
    q = np.concatenate([q_arm, q_hand[:12]])
    ctrl.reset()
    if choose_reach_direction(ctrl, self.asset, T, q) is None:  # top or side, as the run will choose
      ctrl.reach_dir_object = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    _, st = ctrl.step(q, T)
    self.pipe.target_points = None if st.target is None else st.target.points.copy()
    if st.target is None:
      self.result = "no admissible grasp for this pose: click the object to set an anchor (e.g. on a handle)"
    elif self.result.startswith("no admissible"):
      self.result = ""

  def _run(self) -> None:
    self.running, self.stop, self.paused = True, False, False
    self._tick, self._peak, self._clock = 0, 0.0, time.monotonic()
    self.world.set_state(self.q_arm0, scene.nominal_hand_pose(), self.world.object_pose())
    self.T_setup = self.world.object_pose()
    self._make_pipeline()
    self.gizmo.visible = False
    self.result = ""
    res = self.pipe.run()
    held = self._peak >= 0.10
    if res.get("reason") == "interrupted":
      self.result = "stopped"
    elif res["outcome"] == "aborted":
      self.result = f"aborted: {res['reason']}"
    elif res["outcome"] == "lifted":
      self.result = f"lifted, peak rise {1e3 * self._peak:.0f} mm: " + ("**held**" if held else "**not held**")
    else:
      self.result = f"finished: {res['outcome']}"
    self.running = False
    self._render()

  def _shutdown(self) -> None:
    """Ends the process from the GUI: the idle loop keeps solving the preview and rendering."""
    print("viewer: shut down from the GUI", flush=True)
    self.stop = True
    try:
      self.server.stop()
    finally:
      os._exit(0)

  def loop(self) -> None:
    while True:
      self._handle_requests()
      if self._reset:
        self._reset = self.stop = False
        self.world.set_state(self.q_arm0, scene.nominal_hand_pose(), self.T_setup)
        self.result = ""
        self._sync_gizmo()
      if self._start:
        self._start = False
        self._run()
        self._sync_gizmo()
        continue
      self.stop = False
      self._preview()
      self._render()
      time.sleep(IDLE_PERIOD)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--port", type=int, default=8080)
  parser.add_argument("--host", default="0.0.0.0", help="0.0.0.0: reachable over Tailscale / the LAN; 127.0.0.1: this machine only")
  parser.add_argument("--autostart", action="store_true", help="start a run immediately (for testing)")
  args = parser.parse_args()
  viewer = Viewer(args.port, args.host)
  print(f"viewer ready: http://localhost:{args.port}", flush=True)
  if args.autostart:
    viewer._request("control", "Start")
  viewer.loop()


if __name__ == "__main__":
  main()
