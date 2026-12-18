"""Synthetic U-trap regression for the carry QP (``tpg.deploy.move.Mover`` / ``tpg.reach.carry.CarryController``).

The real controller and ``Mover`` run on a kinematic backend (commanded joints are the measured joints, the held
can rigidly in the hand, ``is_isaac_sim = True`` so that the opt-in supervisor may attach). The scene is a small
U-shaped bracket of three boxes: a wall across the path and two lips pointing back at the hand. The goal is behind
the bracket and to its side, so the straight attraction slides the hand along the wall into the corner between
the wall and a lip, where the QP has no admissible direction that reduces the error: it stalls. A single
intermediate goal within 10 cm of the stall point (back out of the lip, a few cm to the side) gets the hand around;
the fixture's own check (``verify``) proves that with the same ``Mover`` and no other change.

Modes (one subprocess each, environment isolated):

  A  legacy   TPG_SUPERVISOR unset, default CarryParams / QP rate
  B  fast     TPG_SUPERVISOR unset, QP at 100 Hz (TPG_QP_RATE=100) and 0.4 m/s: a faster reactive loop alone
  C  local    TPG_SUPERVISOR=local  (rollout worker, predictive local recovery)
  D  agent    TPG_SUPERVISOR=mock   (rollouts + mock file agent, TPG_MOCK_DELAY=0.1), paced in real time
  V  verify   fixture proof only, NOT an evaluated mode: move(waypoint) then move(goal), waypoint from ``search``

A/B/C/D all make the same single call ``Mover.move(T_goal)``; nothing in this script steers them.

  uv run python scripts/qp_trap.py all                 # modes A B C D V, report + comparative MP4
  uv run python scripts/qp_trap.py run --mode C        # one mode -> outputs/overnight/trap/mode_C.{npz,json}
  uv run python scripts/qp_trap.py search              # re-derive the verified waypoint candidates
  uv run python scripts/qp_trap.py render              # MP4 from the saved mode_*.npz

Outputs: outputs/overnight/trap/ (report.json, README.md, trap_compare.mp4, mode_*/ supervisor event dirs).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "overnight" / "trap"
# Evaluated modes are paced to wall time (as the Isaac simulator runs about real time), so that the supervisor's
# asynchronous rollout / agent threads see the timing they would see there. V is a synchronous proof.
MODES = {
  "A": dict(label="A legacy", env={}, realtime=True),
  "B": dict(label="B fast (QP 100 Hz, 0.4 m/s)", env={"TPG_QP_RATE": "100"}, speed=0.4, realtime=True),
  "C": dict(label="C local supervisor", env={"TPG_SUPERVISOR": "local"}, realtime=True),
  "D": dict(label="D agent supervisor (mock)", env={"TPG_SUPERVISOR": "mock", "TPG_MOCK_DELAY": "0.1"}, realtime=True),
  "V": dict(label="V fixture proof (scripted waypoint)", env={}),
}
SUPERVISOR_VARS = ("TPG_SUPERVISOR", "TPG_OUT", "TPG_MOCK_DELAY", "TPG_QP_RATE")


# -- fixture ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fixture:
  """Everything in the robot base frame [m]. The controlled frame is the can's frame (held upright, its orientation
  kept). ``q_start`` puts the palm at ``palm_start`` with the home palm-down orientation."""

  object: str = "tomato_soup_can"
  q_start: tuple = (-0.3287, -0.715, -0.592, 2.1947, 0.4206, 2.4839)  # IK result, see ``start_q`` (checked in test)
  palm_start: tuple = (0.32, -0.12, 0.45)
  can_in_palm: tuple = (0.075, 0.0, -0.075)  # can frame relative to the palm site, base axes, at the start
  advance: float = 0.27  # goal: this far along +x ...
  side: float = 0.155  # ... and this far along +y from the start (can frame): hand and wrist clear of the wall there
  wall_gap: float = 0.07  # wall face this far in front of the start fingertips
  wall_half_y: tuple = (0.065, 0.085)  # wall extent from the palm, -y / +y (the hand spans about -0.038 / +0.054)
  wall_z: tuple = (-0.12, 0.12)  # wall extent about the palm height
  lip: float = 0.045  # lips' length back towards the hand
  thickness: float = 0.012
  margin: float = 0.010  # robot points (Box default)
  object_margin: float = 0.005
  waypoint_budget: float = 0.10  # [m] the recovery's waypoint must lie within this of the stall point
  timeout: float = 12.0
  stall_time: float = 1.0


FIX = Fixture()


@dataclass
class World:
  fx: Fixture
  reach: object
  backend: object
  mover: object
  boxes: list
  T_start: np.ndarray  # can frame at the start
  T_goal: np.ndarray
  extras: dict = field(default_factory=dict)


def _imports():
  from tpg.deploy.move import Mover, pose
  from tpg.heatmap.affordance import Heatmap
  from tpg.objects import ycb
  from tpg.reach.carry import Box, CarryParams
  from tpg.reach.controller import ReachController
  from tpg.sim import scene

  return Mover, pose, Heatmap, ycb, Box, CarryParams, ReachController, scene


class KinematicBackend:
  """Commanded joints become the measured ones at once; the held object follows the palm rigidly. Logs every
  command (sim time, arm, hand). ``realtime`` paces commands to wall time (for asynchronous agents)."""

  is_isaac_sim = True  # opt-in hook of tpg.deploy.supervisor for kinematic test doubles (supervisor.md)

  def __init__(self, model, palm_site: int, arm_adr, hand_adr, qa, qh, dt: float = 0.01, realtime: bool = False):
    import mujoco

    self._mj = mujoco
    self.m, self.d = model, mujoco.MjData(model)  # own data: never disturbs the controller's
    self.site, self.arm_adr, self.hand_adr = palm_site, arm_adr, hand_adr
    self.qa, self.qh = np.array(qa, float), np.array(qh, float)
    self.T_attach = np.eye(4)
    self.dt, self.t, self.realtime = dt, 0.0, realtime
    self._wall0 = None
    self.log_t, self.log_qa, self.log_qh = [], [], []

  def palm_pose(self, qa=None, qh=None) -> np.ndarray:
    self.d.qpos[self.arm_adr] = self.qa if qa is None else qa
    self.d.qpos[self.hand_adr] = self.qh if qh is None else qh
    self._mj.mj_kinematics(self.m, self.d)
    T = np.eye(4)
    T[:3, :3] = self.d.site_xmat[self.site].reshape(3, 3)
    T[:3, 3] = self.d.site_xpos[self.site]
    return T

  def read(self):
    return self.qa.copy(), self.qh.copy(), np.zeros(len(self.qh))

  def tracked_pose(self):
    return self.palm_pose() @ self.T_attach, 0.0

  def command(self, qa, qh):
    self.qa, self.qh = np.array(qa, float), np.array(qh, float)
    self.t += self.dt
    self.log_t.append(self.t)
    self.log_qa.append(self.qa.copy())
    self.log_qh.append(self.qh.copy())
    if self.realtime:
      if self._wall0 is None:
        self._wall0 = time.monotonic() - self.t
      ahead = self._wall0 + self.t - time.monotonic()
      if ahead > 0:
        time.sleep(ahead)


def trap_boxes(fx: Fixture, Box, palm: np.ndarray, tip_x: float) -> list:
  xw = tip_x + fx.wall_gap
  y0, z0, th = palm[1], palm[2], fx.thickness
  ylo, yhi = y0 - fx.wall_half_y[0], y0 + fx.wall_half_y[1]
  zlo, zhi = z0 + fx.wall_z[0], z0 + fx.wall_z[1]
  zc, zh = 0.5 * (zlo + zhi), 0.5 * (zhi - zlo)

  def box(name, x0, x1, ya, yb):
    return Box((0.5 * (x0 + x1), 0.5 * (ya + yb), zc), (0.5 * (x1 - x0), 0.5 * (yb - ya), zh), fx.margin, fx.object_margin, name)

  return [box("trap_wall", xw, xw + th, ylo - th, yhi + th),
          box("trap_lip_left", xw - fx.lip, xw, ylo - th, ylo),
          box("trap_lip_right", xw - fx.lip, xw, yhi, yhi + th)]


def start_q(fx: Fixture = FIX):
  """IK for the start palm pose (home orientation): how ``Fixture.q_start`` was found."""
  Mover, pose, Heatmap, ycb, Box, CarryParams, ReachController, scene = _imports()
  asset = ycb.load(fx.object)
  reach = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
  from tpg.robot import xarm6_wuji as rw

  m = reach.model
  b = KinematicBackend(m, m.site(rw.PALM_SITE).id, rw.joint_qpos_adr(m, rw.ARM_JOINTS), rw.joint_qpos_adr(m, rw.HAND_JOINTS),
                       scene.ARM_HOME_PALM_DOWN, scene.nominal_hand_pose())
  mv = Mover(b, reach, [], log=lambda *a: None)
  R = mv.palm_pose()[:3, :3]
  q, e_pos, e_rot = mv._ik(pose(R, np.array(fx.palm_start)), scene.ARM_HOME_PALM_DOWN)
  return q, e_pos, e_rot


def build(fx: Fixture = FIX, params=None, realtime: bool = False) -> World:
  Mover, pose, Heatmap, ycb, Box, CarryParams, ReachController, scene = _imports()
  from tpg.robot import xarm6_wuji as rw

  asset = ycb.load(fx.object)
  reach = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
  m = reach.model
  qa, qh = np.array(fx.q_start, float), scene.nominal_hand_pose()
  b = KinematicBackend(m, m.site(rw.PALM_SITE).id, rw.joint_qpos_adr(m, rw.ARM_JOINTS), rw.joint_qpos_adr(m, rw.HAND_JOINTS),
                       qa, qh, realtime=realtime)
  T_palm = b.palm_pose()
  T_can = np.eye(4)
  centroid = reach.object_points.mean(axis=0)  # the mesh origin is not the can's centre
  T_can[:3, 3] = T_palm[:3, 3] + np.array(fx.can_in_palm) - centroid
  b.T_attach = np.linalg.inv(T_palm) @ T_can
  # Fingertip extent (hand sphere sets) at the start: where the wall goes.
  reach.data.qpos[b.arm_adr], reach.data.qpos[b.hand_adr] = qa, qh
  import mujoco

  mujoco.mj_kinematics(m, reach.data)
  tip_x = max(float((reach._world_points(e)[1][:, 0] + reach._world_points(e)[2]).max()) for e in reach.hand_points)
  boxes = trap_boxes(fx, Box, T_palm[:3, 3], tip_x)
  mv = Mover(b, reach, boxes, params or CarryParams(), log=lambda *a: None)
  mv.holding = True  # rigid kinematic grip: no GraspCore, the hand targets stay as they are
  T_goal = T_can.copy()
  T_goal[:3, 3] += np.array([fx.advance, fx.side, 0.0])
  return World(fx, reach, b, mv, boxes, T_can, T_goal, dict(tip_x=tip_x))


# -- one mode ----------------------------------------------------------------------------------------------------
def _record_goals(world: World) -> list:
  """Wrap the controller's step to log the goal actually in force each tick (shows a supervisor's waypoint)."""
  ctrl, goals = world.mover.ctrl, []
  inner = ctrl.step

  def step(q_arm, q_hand, T_goal, *a, **k):
    goals.append(np.asarray(T_goal, float)[:3, 3].copy())
    return inner(q_arm, q_hand, T_goal, *a, **k)

  ctrl.step = step
  return goals


def _supervisor_state(world: World, out_dir: Path) -> dict:
  b = world.backend
  sup = getattr(b, "supervisor", None)
  if sup is not None and hasattr(sup, "close"):
    sup.close()
  try:
    import importlib

    importlib.import_module("tpg.deploy.supervisor")
    importable = True
  except Exception as exc:  # noqa: BLE001
    importable = f"{type(exc).__name__}: {exc}"
  events = []
  log = out_dir / "supervisor.jsonl"
  if log.exists():
    for line in log.read_text().splitlines():
      try:
        events.append(json.loads(line))
      except json.JSONDecodeError:
        pass
  return dict(module_importable=importable, attached=sup is not None, events=events,
              agent_files=sorted(p.name for p in (out_dir / "agent_async").glob("*.json")) if (out_dir / "agent_async").exists() else [])


def run_mode(mode: str, out: Path = OUT, waypoint=None, stall_time: float | None = None) -> dict:
  """``stall_time``: diagnostic override of the final Mover.move's give-up time (default the fixture's 1.0 s, as
  legacy). Use another ``out`` for diagnostics so that the regression's files stay as they are."""
  from tpg.deploy.move import pose
  from tpg.reach.carry import CarryParams

  spec = MODES[mode]
  ev_dir = out / f"mode_{mode}"
  ev_dir.mkdir(parents=True, exist_ok=True)
  for f in ev_dir.glob("*.jsonl"):
    f.unlink()
  for f in (ev_dir / "agent_async").glob("*") if (ev_dir / "agent_async").exists() else ():
    f.unlink()
  # The mode's environment only (also when this is run directly rather than through ``all``).
  for k in SUPERVISOR_VARS:
    if k not in spec["env"] and k != "TPG_OUT":
      os.environ.pop(k, None)
  os.environ.update(spec["env"])
  if "TPG_SUPERVISOR" in spec["env"]:
    os.environ.setdefault("TPG_OUT", str(ev_dir))
    import importlib.util

    missing = [n for n in ("tpg.deploy.supervisor", "tpg.deploy.rollout") if importlib.util.find_spec(n) is None]
    if missing:
      summary = dict(mode=mode, label=spec["label"], env=spec["env"], status="pending", missing=missing,
                     note="supervisor modules not available yet; rerun `uv run python scripts/qp_trap.py all` once they are")
      (out / f"mode_{mode}.json").write_text(json.dumps(summary, indent=1))
      (out / f"mode_{mode}.npz").unlink(missing_ok=True)
      return summary
  world = build(params=CarryParams(), realtime=bool(spec.get("realtime")))
  goals = _record_goals(world)
  speed = float(spec.get("speed", 0.3))
  fx, mv = world.fx, world.mover
  t0 = time.monotonic()
  segments = []
  if mode == "V":  # the legacy stall, then the verified offset from the stall point, then the goal again
    r0 = mv.move(world.T_goal, speed=speed, timeout=fx.timeout, stall_time=fx.stall_time)
    segments.append(dict(goal="goal (direct)", xyz=world.T_goal[:3, 3].tolist(), **r0.summary()))
    off = np.asarray(waypoint if waypoint is not None else json.loads((out / "candidates.json").read_text())["best"]["offset"], float)
    wp = world.backend.tracked_pose()[0][:3, 3] + off
    r1 = mv.move(pose(world.T_goal[:3, :3], wp), speed=speed, timeout=fx.timeout, stall_time=fx.stall_time)
    segments.append(dict(goal="waypoint", xyz=wp.tolist(), offset=off.tolist(), **r1.summary()))
  res = mv.move(world.T_goal, speed=speed, timeout=fx.timeout, stall_time=stall_time or fx.stall_time)
  segments.append(dict(goal="goal", xyz=world.T_goal[:3, 3].tolist(), **res.summary()))
  wall = time.monotonic() - t0
  b = world.backend
  qa = np.array(b.log_qa)
  frames = np.array([(b.palm_pose(q, h) @ b.T_attach)[:3, 3] for q, h in zip(b.log_qa, b.log_qh, strict=True)])
  T_final = b.tracked_pose()[0]
  err = float(np.linalg.norm(T_final[:3, 3] - world.T_goal[:3, 3]))
  sup = _supervisor_state(world, ev_dir)
  goals = np.array(goals) if goals else np.zeros((0, 3))
  off_goal = np.linalg.norm(goals - world.T_goal[:3, 3], axis=1) > 1e-6 if len(goals) else np.zeros(0, bool)
  summary = dict(mode=mode, label=spec["label"], env=spec["env"], speed=speed, stall_time=stall_time or fx.stall_time,
                 reached=bool(err < 0.03), final_error_mm=round(1e3 * err, 1), sim_seconds=round(b.t, 2),
                 wall_seconds=round(wall, 1), segments=segments, intervention_ticks=int(off_goal.sum()),
                 waypoints_seen=_unique_rows(goals[off_goal]) if off_goal.any() else [],
                 supervisor=dict(module_importable=sup["module_importable"], attached=sup["attached"],
                                 n_events=len(sup["events"]), events=[e.get("event") for e in sup["events"]],
                                 agent_files=sup["agent_files"]))
  np.savez_compressed(out / f"mode_{mode}.npz", t=np.array(b.log_t), qa=qa, qh=np.array(b.log_qh), frame=frames,
                      goal_in_force=goals, T_goal=world.T_goal, T_attach=b.T_attach, summary=json.dumps(summary),
                      events=json.dumps(sup["events"], default=str))
  (out / f"mode_{mode}.json").write_text(json.dumps(summary, indent=1, default=str))
  return summary


def _unique_rows(a: np.ndarray, tol: float = 1e-4) -> list:
  out = []
  for r in a:
    if not out or np.linalg.norm(np.array(out[-1]) - r) > tol:
      out.append([round(float(v), 4) for v in r])
  return out[:20]


# -- fixture search / proof --------------------------------------------------------------------------------------
def search(out: Path = OUT, budget: float | None = None) -> dict:
  """Direct move (must stall), then every waypoint on a grid within ``budget`` of the stall point: move(waypoint),
  move(goal). Writes candidates.json with each verified waypoint and the best (smallest offset)."""
  from tpg.deploy.move import pose

  fx = FIX
  budget = fx.waypoint_budget if budget is None else budget
  world = build()
  res = world.mover.move(world.T_goal, timeout=fx.timeout, stall_time=fx.stall_time)
  stall = world.backend.tracked_pose()[0][:3, 3].copy()
  q_stall = world.backend.qa.copy()
  base = dict(direct=res.summary(), stall_point=stall.round(4).tolist(), q_stall=q_stall.round(4).tolist(),
              boxes=[dict(name=b.name, centre=list(b.centre), half=list(b.half)) for b in world.boxes],
              goal=world.T_goal[:3, 3].round(4).tolist(), start=world.T_start[:3, 3].round(4).tolist())
  print("direct:", res.summary())
  cands = []
  grid = [np.array([dx, dy, dz]) for dx in (-0.07, -0.05, -0.03, 0.0) for dy in (-0.03, 0.0, 0.03, 0.05, 0.07, 0.09)
          for dz in (-0.04, 0.0, 0.04) if 0 < np.linalg.norm([dx, dy, dz]) <= budget + 1e-9]
  for off in grid:
    w = build()
    w.backend.qa, w.mover.qa = q_stall.copy(), q_stall.copy()  # from the direct move's stall (deterministic)
    wp = stall + off
    r1 = w.mover.move(pose(w.T_goal[:3, :3], wp), timeout=fx.timeout, stall_time=fx.stall_time)
    r2 = w.mover.move(w.T_goal, timeout=fx.timeout, stall_time=fx.stall_time)
    err = float(np.linalg.norm(w.backend.tracked_pose()[0][:3, 3] - w.T_goal[:3, 3]))
    ok = bool(r2.reached and err < 0.03)
    print(f"offset {np.round(off, 3).tolist()} |{np.linalg.norm(off):.3f}| wp {'ok' if r1.reached else 'miss'} goal {err * 1e3:.1f} mm {'OK' if ok else ''}")
    cands.append(dict(offset=off.round(4).tolist(), norm=round(float(np.linalg.norm(off)), 4), waypoint=wp.round(4).tolist(),
                      waypoint_reached=r1.reached, goal_error_mm=round(1e3 * err, 1), recovers=ok))
  good = sorted((c for c in cands if c["recovers"]), key=lambda c: (c["norm"], c["goal_error_mm"]))
  base.update(budget=budget, tried=len(cands), verified=good, best=good[0] if good else None,
              failed=[c["offset"] for c in cands if not c["recovers"]])
  out.mkdir(parents=True, exist_ok=True)
  (out / "candidates.json").write_text(json.dumps(base, indent=1))
  return base


# -- rendering (CPU only: EGL / OSMesa are unavailable here) -----------------------------------------------------
class SplatRenderer:
  """Projects the model's own visual meshes (arm links, hand, held object), sampled as surface points with their
  face normals, through a pinhole camera into a z-buffer; the trap boxes are drawn the same way, translucent."""

  ARM_RGB, HAND_RGB, OBJ_RGB = (0.86, 0.87, 0.90), (0.30, 0.32, 0.36), (0.80, 0.18, 0.14)
  BOX_RGB = {"trap_wall": (0.25, 0.55, 0.90), "trap_lip_left": (0.15, 0.45, 0.85), "trap_lip_right": (0.15, 0.45, 0.85)}

  def __init__(self, model, width=480, height=360, density=2.5e5, seed=0):
    import mujoco

    self.mj, self.m, self.d = mujoco, model, mujoco.MjData(model)
    self.W, self.H = width, height
    rng = np.random.default_rng(seed)
    pts, nrm, col, gid = [], [], [], []
    for g in range(model.ngeom):
      if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] not in (1, 2):
        continue
      body = model.body(model.geom_bodyid[g]).name
      if body in ("world", "link_base"):
        continue
      mid = model.geom_dataid[g]
      v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
      f = model.mesh_face[model.mesh_faceadr[mid]: model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
      a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
      cr = np.cross(b - a, c - a)
      area = 0.5 * np.linalg.norm(cr, axis=1)
      n = int(np.clip(area.sum() * density, 200, 30000))
      k = rng.choice(len(f), n, p=area / area.sum())
      u, w = rng.random((2, n))
      flip = u + w > 1
      u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
      p = a[k] + u[:, None] * (b[k] - a[k]) + w[:, None] * (c[k] - a[k])
      pts.append(p)
      nrm.append(cr[k] / np.maximum(np.linalg.norm(cr[k], axis=1, keepdims=True), 1e-12))
      rgb = self.OBJ_RGB if body == "object" else self.HAND_RGB if body.startswith("right_") else self.ARM_RGB
      col.append(np.tile(rgb, (n, 1)))
      gid.append(np.full(n, g))
    self.local, self.normal, self.colour, self.geom = np.vstack(pts), np.vstack(nrm), np.vstack(col), np.concatenate(gid)
    self.groups = [(g, np.flatnonzero(self.geom == g)) for g in np.unique(self.geom)]

  def set_state(self, qa, qh, T_obj, arm_adr, hand_adr):
    from tpg.sim import scene

    self.d.qpos[arm_adr], self.d.qpos[hand_adr] = qa, qh
    scene.set_object_pose(self.m, self.d, T_obj)
    self.mj.mj_kinematics(self.m, self.d)

  def _camera(self, lookat, distance, azimuth, elevation, fovy=40.0):
    az, el = np.radians(azimuth), np.radians(elevation)
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.asarray(lookat, float) - distance * f, f, r, u, (self.H / 2) / np.tan(np.radians(fovy) / 2)

  def project(self, P, cam):
    eye, f, r, u, fl = cam
    q = np.asarray(P, float) - eye
    z = q @ f
    return np.stack([self.W / 2 + fl * (q @ r) / z, self.H / 2 - fl * (q @ u) / z], -1), z

  def _zbuffer(self, P, N, C, cam, splat=2):
    xy, z = self.project(P, cam)
    shade = 0.35 + 0.65 * np.abs(N @ cam[1])
    rgb = np.clip(C * shade[:, None], 0, 1)
    ix, iy = np.floor(xy[:, 0]).astype(int), np.floor(xy[:, 1]).astype(int)
    depth = np.full(self.H * self.W, np.inf)
    img = np.zeros((self.H * self.W, 3))
    for dx in range(splat):
      for dy in range(splat):
        x, y = ix + dx, iy + dy
        ok = (z > 0.05) & (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
        pix, zz = y[ok] * self.W + x[ok], z[ok]
        order = np.lexsort((zz, pix))
        pix, zz, cc = pix[order], zz[order], rgb[ok][order]
        first = np.concatenate([[True], pix[1:] != pix[:-1]])
        pix, zz, cc = pix[first], zz[first], cc[first]
        closer = zz < depth[pix]
        depth[pix[closer]], img[pix[closer]] = zz[closer], cc[closer]
    return depth, img

  def _box_points(self, boxes, step=0.004):
    P, N, C = [], [], []
    for b in boxes:
      c, h = np.asarray(b.centre, float), np.asarray(b.half, float)
      rgb = self.BOX_RGB.get(b.name, (0.5, 0.5, 0.5))
      for ax in range(3):
        o = [i for i in range(3) if i != ax]
        g1 = np.arange(-h[o[0]], h[o[0]] + 1e-9, step)
        g2 = np.arange(-h[o[1]], h[o[1]] + 1e-9, step)
        A, B = np.meshgrid(g1, g2, indexing="ij")
        for s in (-1.0, 1.0):
          p = np.zeros((A.size, 3))
          p[:, o[0]], p[:, o[1]], p[:, ax] = A.ravel(), B.ravel(), s * h[ax]
          n = np.zeros_like(p)
          n[:, ax] = s
          edge = (np.abs(np.abs(p[:, o[0]]) - h[o[0]]) < step) | (np.abs(np.abs(p[:, o[1]]) - h[o[1]]) < step)
          col = np.where(edge[:, None], np.array(rgb) * 0.55, np.array(rgb))
          P.append(p + c)
          N.append(n)
          C.append(col)
    return np.vstack(P), np.vstack(N), np.vstack(C)

  def render(self, cam_spec, boxes, box_cache=None):
    cam = self._camera(*cam_spec)
    xpos, xmat = self.d.geom_xpos, self.d.geom_xmat.reshape(-1, 3, 3)
    P, N = np.empty_like(self.local), np.empty_like(self.normal)
    for g, idx in self.groups:
      P[idx] = self.local[idx] @ xmat[g].T + xpos[g]
      N[idx] = self.normal[idx] @ xmat[g].T
    depth, img = self._zbuffer(P, N, self.colour, cam)
    bp = box_cache if box_cache is not None else self._box_points(boxes)
    bdepth, bimg = self._zbuffer(*bp, cam, splat=2)
    bg = np.ones(3) * 0.96
    out = np.where(np.isfinite(depth)[:, None], img, bg)
    has_box = np.isfinite(bdepth)
    front = has_box & (bdepth < depth)
    behind = has_box & ~front
    out[front] = 0.45 * bimg[front] + 0.55 * out[front]  # box in front of the robot: see through it
    free = has_box & ~np.isfinite(depth)
    out[free] = 0.75 * bimg[free] + 0.25 * bg
    out[behind & np.isfinite(depth)] = out[behind & np.isfinite(depth)]
    return (np.clip(out, 0, 1).reshape(self.H, self.W, 3) * 255).astype(np.uint8), cam


def _status_track(data: dict) -> list:
  """Per logged tick: (label, colour). STALL from the move's own result (its last ``stall_time`` without
  progress), SUPERVISOR WAYPOINT while the goal in force is not the original goal."""
  s = json.loads(str(data["summary"]))
  t, frame, goals = data["t"], data["frame"], data["goal_in_force"]
  T_goal = data["T_goal"]
  n = len(t)
  labels = [("moving", (60, 60, 60))] * n
  # Segment boundaries: V has two moves; time of the switch is where the goal in force changes to the final goal.
  if len(goals) == n:
    wp = np.linalg.norm(goals - T_goal[:3, 3], axis=1) > 1e-6
  else:
    wp = np.zeros(n, bool)
  for i in range(n):
    if wp[i]:
      labels[i] = ("SCRIPTED WAYPOINT (fixture proof)" if s["mode"] == "V" else "SUPERVISOR WAYPOINT", (230, 120, 0))
  last = s["segments"][-1]
  if last.get("stalled"):
    # Stall onset: from the last time the frame moved more than 2 mm over 0.3 s.
    k = max(1, int(0.3 / 0.01))
    move = np.r_[np.full(k, np.inf), np.linalg.norm(frame[k:] - frame[:-k], axis=1)]
    still = move < 0.002
    onset = n
    while onset > 0 and still[onset - 1]:
      onset -= 1
    for i in range(onset, n):
      labels[i] = ("STALLED (no progress)", (200, 20, 20))
  if s.get("reached"):
    labels[-1] = ("REACHED GOAL", (20, 140, 40))
  return labels


def render_all(out: Path = OUT, modes: str = "ABCDV", fps: int = 25, tile=(480, 360)) -> Path:
  import imageio.v2 as imageio
  from PIL import Image, ImageDraw, ImageFont

  datas = {m: dict(np.load(out / f"mode_{m}.npz", allow_pickle=True)) for m in modes if (out / f"mode_{m}.npz").exists()}
  if not datas:
    raise SystemExit("no mode_*.npz to render")
  world = build()
  rnd = SplatRenderer(world.reach.model, *tile)
  boxes = world.boxes
  bcache = rnd._box_points(boxes)
  b = world.backend
  wall = np.array(boxes[0].centre)
  cam_main = (wall + np.array([-0.10, 0.03, -0.06]), 0.95, 215.0, -52.0)
  try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    small = ImageFont.truetype("DejaVuSans.ttf", 13)
  except OSError:
    font = small = ImageFont.load_default()
  tracks = {m: _status_track(d) for m, d in datas.items()}
  events = {m: json.loads(str(d.get("events", "[]"))) for m, d in datas.items()}
  T_end = max(float(d["t"][-1]) for d in datas.values()) + 1.0
  times = np.arange(0.0, T_end, 1.0 / fps)
  cols = 3
  rows = int(np.ceil(len(datas) / cols))
  path = out / "trap_compare.mp4"
  writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8)
  key = {}
  T_goal = world.T_goal
  shift = T_goal[:3, :3] @ world.reach.object_points.mean(axis=0)
  for ti, tt in enumerate(times):
    canvas = Image.new("RGB", (cols * tile[0], rows * tile[1]), (255, 255, 255))
    for j, (m, d) in enumerate(datas.items()):
      i = int(np.clip(np.searchsorted(d["t"], tt), 0, len(d["t"]) - 1))
      T_obj = b.palm_pose(d["qa"][i], d["qh"][i]) @ d["T_attach"]
      rnd.set_state(d["qa"][i], d["qh"][i], T_obj, b.arm_adr, b.hand_adr)
      img, cam = rnd.render(cam_main, boxes, bcache)
      im = Image.fromarray(img)
      dr = ImageDraw.Draw(im, "RGBA")
      # Markers at the can's centre (the controlled frame is the mesh origin; its orientation is held).
      path_xy, z = rnd.project(d["frame"][: i + 1:3] + shift, cam)
      if len(path_xy) > 1:
        dr.line([tuple(p) for p in path_xy], fill=(220, 30, 160, 255), width=2)
      for P, colr, r in ((T_goal[:3, 3], (20, 160, 40, 255), 7), (world.T_start[:3, 3], (90, 90, 90, 255), 5)):
        (x, y) = rnd.project((P + shift)[None], cam)[0][0]
        dr.ellipse((x - r, y - r, x + r, y + r), outline=colr, width=3)
      gi = d["goal_in_force"]
      if len(gi) > i and np.linalg.norm(gi[i] - T_goal[:3, 3]) > 1e-6:
        (x, y) = rnd.project((gi[i] + shift)[None], cam)[0][0]
        dr.rectangle((x - 6, y - 6, x + 6, y + 6), outline=(240, 130, 0, 255), width=3)
      label, colour = tracks[m][i]
      if tt > d["t"][-1] + 1e-9 and label == "moving":
        label = "ended"
      s = json.loads(str(d["summary"]))
      dr.rectangle((0, 0, tile[0], 46), fill=(255, 255, 255, 220))
      dr.text((8, 4), s["label"], fill=(20, 20, 20), font=font)
      dr.text((8, 25), f"t = {min(tt, d['t'][-1]):4.1f} s   {label}", fill=colour, font=font)
      evs = [e for e in events[m] if e.get("event") not in ("rollout",) and float(e.get("t", 0) or 0) <= tt]
      if evs:
        txt = "events: " + ", ".join(str(e.get("event")) for e in evs[-4:])
        dr.rectangle((0, tile[1] - 22, tile[0], tile[1]), fill=(255, 255, 255, 220))
        dr.text((8, tile[1] - 19), txt[:70], fill=(40, 40, 120), font=small)
      dr.rectangle((0, 0, tile[0] - 1, tile[1] - 1), outline=(180, 180, 180), width=1)
      canvas.paste(im, ((j % cols) * tile[0], (j // cols) * tile[1]))
      key.setdefault(m, {})[label.split(" ")[0]] = im.copy()
    if len(datas) < rows * cols:  # legend tile
      lg = Image.new("RGB", tile, (255, 255, 255))
      dl = ImageDraw.Draw(lg)
      lines = [("U-trap carry regression (kinematic, real CarryController + Mover)", (20, 20, 20)),
               ("magenta: path of the held can", (220, 30, 160)), ("green ring: goal   grey ring: start", (20, 160, 40)),
               ("orange square: waypoint in force", (240, 130, 0)), ("blue: wall + lips (translucent)", (40, 90, 200)),
               ("A/B/C/D: one Mover.move(goal) call each", (20, 20, 20)), ("V: fixture proof, scripted waypoint", (20, 20, 20))]
      pending = [m for m in modes if m not in datas]
      if pending:
        lines.append((f"not run yet (supervisor pending): {', '.join(pending)}", (200, 20, 20)))
      for k2, (txt, c) in enumerate(lines):
        dl.text((10, 12 + 26 * k2), txt, fill=c, font=small if k2 else font)
      canvas.paste(lg, ((len(datas) % cols) * tile[0], (len(datas) // cols) * tile[1]))
    writer.append_data(np.asarray(canvas))
    if ti == len(times) - 1:
      canvas.save(out / "trap_final.png")
  writer.close()
  sheet = [im for m in datas for k3, im in key[m].items() if k3 in ("STALLED", "SUPERVISOR", "SCRIPTED", "REACHED")]
  if sheet:
    W = Image.new("RGB", (min(len(sheet), 4) * tile[0], int(np.ceil(len(sheet) / 4)) * tile[1]), (255, 255, 255))
    for k4, im in enumerate(sheet):
      W.paste(im, ((k4 % 4) * tile[0], (k4 // 4) * tile[1]))
    W.save(out / "trap_keyframes.png")
  print("wrote", path)
  return path


# -- driver ------------------------------------------------------------------------------------------------------
def _subprocess_mode(mode: str, out: Path) -> dict:
  env = {k: v for k, v in os.environ.items() if k not in SUPERVISOR_VARS}
  env.update(MODES[mode]["env"])
  ev = out / f"mode_{mode}"
  if mode in ("C", "D"):
    env["TPG_OUT"] = str(ev)
  cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--mode", mode, "--out", str(out)]
  p = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
  (out / f"mode_{mode}.log").write_text(p.stdout + p.stderr)
  if p.returncode != 0:
    return dict(mode=mode, label=MODES[mode]["label"], error=p.stderr[-2000:])
  return json.loads((out / f"mode_{mode}.json").read_text())


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  r = sub.add_parser("run")
  r.add_argument("--mode", choices=tuple(MODES), required=True)
  r.add_argument("--out", type=Path, default=OUT)
  r.add_argument("--stall-time", type=float, default=None, help="diagnostic: Mover.move stall_time (default 1.0, legacy)")
  s = sub.add_parser("search")
  s.add_argument("--out", type=Path, default=OUT)
  a = sub.add_parser("all")
  a.add_argument("--out", type=Path, default=OUT)
  a.add_argument("--modes", default="ABCDV")
  a.add_argument("--no-render", action="store_true")
  v = sub.add_parser("render")
  v.add_argument("--out", type=Path, default=OUT)
  v.add_argument("--modes", default="ABCDV")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  if args.cmd == "run":
    print(json.dumps(run_mode(args.mode, args.out, stall_time=args.stall_time), indent=1, default=str))
  elif args.cmd == "search":
    search(args.out)
  elif args.cmd == "all":
    if not (args.out / "candidates.json").exists():
      search(args.out)
    report = {m: _subprocess_mode(m, args.out) for m in args.modes}
    report["fixture"] = json.loads((args.out / "candidates.json").read_text())
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    for m in args.modes:
      s = report[m]
      if "error" in s:
        status = "ERROR " + s["error"][-600:]
      elif s.get("status") == "pending":
        status = f"PENDING (missing {s['missing']})"
      else:
        sup = s["supervisor"]
        status = (f"reached={s['reached']} err={s['final_error_mm']} mm sim={s['sim_seconds']} s waypoint_ticks={s['intervention_ticks']} "
                  f"supervisor_attached={sup['attached']} events={sup['n_events']}")
      print(f"{m}: {s.get('label')}: {status}")
    if not args.no_render:
      render_all(args.out, args.modes)
  elif args.cmd == "render":
    render_all(args.out, args.modes)


if __name__ == "__main__":
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  main()
