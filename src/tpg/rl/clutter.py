"""Cluttered pre-grasp scenes: the hand at the end of a reach (a row of a ``tpg.rl.handoff_reach`` dataset) with
the target, plus 4-5 neighbouring objects dropped around it and settled.

Neighbours come from YCB and the DexBench retail boxes. Each is dropped in one of three ways:
  pile        on the floor against the target (0-5 cm from its outline)
  at_contact  beside one of the three target contacts, pressed against the target's surface sideways from the finger
              at the contact's height (its inner side crowds the contact patch)
  on_target   on top of the target (pinning it)
The pile is built without the hand (its geoms do not collide): each neighbour is placed low and raised in 1 cm
steps until it overlaps nothing, then all settle 1.5 s with some rolling resistance. Then the hand collides again:
a neighbour that overlaps it is slid sideways (beside a contact: further along the surface, away from the finger;
otherwise away from the palm) in 3 mm steps (up to 4.5 cm) until free, else left
out, and the scene settles another 0.5 s with the robot holding the handoff posture. This leaves neighbours packed
against the fingers and the contact patches (the grasp has to work although contacts are crowded) without
starting inside the hand. A neighbour more than 30 cm away is left out; a scene is kept when at least 3 remain,
the target moved less than 10 mm / 10 degrees (the shift acts as pose error) and the grasp fingers were pushed
less than 0.1 rad.

  uv run python -m tpg.rl.clutter --scenes 32 --out assets/clutter/clutter_v0.npz --jobs 4
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

MODES = ("pile", "at_contact", "on_target")
MODE_P = (0.35, 0.45, 0.20)
COLOURS = [(0.35, 0.55, 0.85, 1.0), (0.45, 0.75, 0.45, 1.0), (0.80, 0.45, 0.70, 1.0), (0.55, 0.55, 0.60, 1.0),
           (0.85, 0.75, 0.35, 1.0), (0.40, 0.75, 0.80, 1.0)]
DEXBENCH = ["dexbench_r3t1", "dexbench_r3t2", "dexbench_r3t3", "dexbench_r3t4", "dexbench_r3e1", "dexbench_r3e2",
            "dexbench_r3e4", "dexbench_r3e5", "dexbench_r3e6"]
HANDOFF = Path(__file__).resolve().parents[3] / "assets" / "handoff" / "reach_v4.npz"


def ycb_rows(data) -> np.ndarray:
  """Rows whose target is a YCB object."""
  sets = data["object_sets"]
  return np.flatnonzero(np.array([sets[i] == "ycb" for i in data["object_id"]]))


def neighbour_pool(data) -> list[str]:
  return [str(n) for n, s in zip(data["object_names"], data["object_sets"], strict=True) if s == "ycb"] + DEXBENCH


def _pool_weights(pool: list[str]) -> np.ndarray:
  """DexBench boxes longer than 20 cm are drawn a third as often (they dwarf YCB-sized targets)."""
  from tpg.objects import ycb

  w = np.array([0.33 if n.startswith("dexbench") and float(np.max(ycb.load(n).bbox_max - ycb.load(n).bbox_min)) > 0.20
                else 1.0 for n in pool])
  return w / w.sum()


# DexBench retail tote (layouts/e1_retail_fc_layout.py): interior 550 x 350 mm, walls 176 mm high above its floor.
TOTE_HALF = (0.275, 0.175)
TOTE_HEIGHT = 0.176
TOTE_WALL = 0.012


def tote_boxes(centre_xy, yaw: float) -> list[tuple]:
  """The tote's four walls as boxes ``(centre, half, R)`` (base frame, R the 3x3 rotation), standing on the floor."""
  c, s = np.cos(yaw), np.sin(yaw)
  R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  hx, hy, hz, w = TOTE_HALF[0], TOTE_HALF[1], 0.5 * TOTE_HEIGHT, TOTE_WALL
  local = [((hx + w, 0.0), (w, hy + 2 * w)), ((-hx - w, 0.0), (w, hy + 2 * w)),
           ((0.0, hy + w), (hx + 2 * w, w)), ((0.0, -hy - w), (hx + 2 * w, w))]
  out = []
  for (x, y), (ex, ey) in local:
    centre = np.array([centre_xy[0], centre_xy[1], hz]) + R @ np.array([x, y, 0.0])
    out.append((centre, np.array([ex, ey, hz]), R))
  return out


def build(target: str, neighbours: list[str], tote=None):
  """Model: robot, plane, target body ``object``, neighbour bodies ``n<k>_object`` and optionally the walls of a
  tote (``tote_boxes`` output)."""
  from tpg.objects import ycb
  from tpg.sim import scene

  spec = scene.build_scene(ycb.load(target))
  for k, (centre, half, R) in enumerate(tote or []):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    spec.worldbody.add_geom(name=f"tote_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, quat=q, size=half,
                            contype=3, conaffinity=3, friction=scene.OBJECT_FRICTION, rgba=(0.80, 0.30, 0.25, 0.6))
  for k, name in enumerate(neighbours):
    frame = spec.worldbody.add_frame()
    spec.attach(scene.object_spec(ycb.load(name), rgba=COLOURS[k % len(COLOURS)]), frame=frame, prefix=f"n{k}_")
  m = spec.compile()
  m.opt.timestep = 0.002
  m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  m.opt.iterations, m.opt.ls_iterations = 20, 20
  m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  m.opt.impratio = 10
  return m


def _free_adr(m, body: str) -> int:
  return int(m.jnt_qposadr[m.body(body).jntadr[0]])


def _set_pose(m, d, body: str, pos, quat) -> None:
  a = _free_adr(m, body)
  d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = pos, quat


def _random_quat(rng) -> np.ndarray:
  q = rng.normal(size=4)
  return q / np.linalg.norm(q)


_SURFACE: dict[str, np.ndarray] = {}


def _surface(asset, n: int = 600) -> np.ndarray:
  """Points spread over an object's surface (mesh frame), for distances to it."""
  if asset.name not in _SURFACE:
    import trimesh

    pts, _ = trimesh.sample.sample_surface_even(asset.mesh(), n, seed=0)
    _SURFACE[asset.name] = np.asarray(pts)
  return _SURFACE[asset.name]


def _penetrating(m, d, body: int, tol: float = 0.001) -> bool:
  """True if ``body`` overlaps anything by more than ``tol``."""
  mujoco.mj_forward(m, d)
  for c in d.contact[: d.ncon]:
    if body in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) and c.dist < -tol:
      return True
  return False


def make_scene(row: int, seed: int, data, pool: list[str], settle: float = 1.5) -> dict | None:
  from tpg.objects import ycb
  from tpg.robot import xarm6_wuji as rw

  rng = np.random.default_rng(seed)
  target = str(data["object_names"][data["object_id"][row]])
  k_n = int(rng.integers(4, 6))
  neighbours = [str(x) for x in rng.choice(pool, size=k_n, replace=True, p=_pool_weights(pool))]
  modes = [str(x) for x in rng.choice(MODES, size=k_n, p=MODE_P)]
  m = build(target, neighbours)
  # Some rolling resistance while settling, so that round objects come to rest near where they were put.
  for g in range(m.ngeom):
    if m.geom_contype[g] == 3:
      m.geom_condim[g] = 6
      m.geom_friction[g, 1:] = (0.01, 0.002)
  d = mujoco.MjData(m)
  arm_adr, hand_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS), rw.joint_qpos_adr(m, rw.HAND_JOINTS)
  q_arm, q_hand = data["q_arm"][row], data["q_hand"][row]
  d.qpos[arm_adr], d.qpos[hand_adr] = q_arm, q_hand
  act = np.array([m.actuator(n).id for n in list(rw.ARM_JOINTS) + list(rw.HAND_JOINTS)])
  d.ctrl[act] = np.concatenate([q_arm, q_hand])
  T = data["object_pose"][row]
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, T[:3, :3].ravel())
  _set_pose(m, d, "object", T[:3, 3], quat)
  pts = data["targets_object"][row] @ T[:3, :3].T + T[:3, 3]
  nrm = data["normals_object"][row] @ T[:3, :3].T
  t_asset = ycb.load(target)
  verts_w = np.asarray(t_asset.mesh().vertices) @ T[:3, :3].T + T[:3, 3]
  top = float(verts_w[:, 2].max())
  centre = T[:3, 3] + T[:3, :3] @ (0.5 * (t_asset.bbox_min + t_asset.bbox_max))
  def park(k):  # on the floor, far from the robot (below the floor would be pushed up violently: it is a half-space)
    _set_pose(m, d, f"n{k}_object", [3.0 + 0.6 * k, 3.0, 0.2], [1, 0, 0, 0])

  for k in range(k_n):  # all neighbours out of the way first
    park(k)
  placed = [False] * k_n
  # 1. Pile without the hand: its geoms do not collide while the neighbours are placed and settle.
  robot_geoms = np.array([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("right_", "link"))])
  saved = (m.geom_contype[robot_geoms].copy(), m.geom_conaffinity[robot_geoms].copy())
  m.geom_contype[robot_geoms] = 0
  m.geom_conaffinity[robot_geoms] = 0
  r_target = 0.5 * float(np.linalg.norm((t_asset.bbox_max - t_asset.bbox_min)[:2]))
  contact_side = {}
  for k, (name, mode) in enumerate(zip(neighbours, modes, strict=True)):
    a = ycb.load(name)
    ext = a.bbox_max - a.bbox_min
    q = _random_quat(rng)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    half_w = 0.5 * np.abs(R) @ ext  # world half extents of the turned neighbour
    if mode == "at_contact":
      # Beside a contact, against the target's surface: sideways from the finger (along the surface,
      # horizontal), at the contact's height. Its inner side then crowds the contact patch.
      i = int(rng.integers(0, 3))
      side = np.cross(nrm[i], [0.0, 0.0, 1.0])
      side = side / max(np.linalg.norm(side), 1e-6) * rng.choice([-1.0, 1.0])
      span = float(np.abs(side) @ half_w)
      c = pts[i] + side * (span + rng.uniform(0.004, 0.012)) + nrm[i] * float(np.abs(nrm[i]) @ half_w) * rng.uniform(0.3, 1.0)
      c[2] = max(pts[i, 2], half_w[2] + 0.002)
      contact_side[k] = side
    elif mode == "on_target":
      c = np.array([*(centre[:2] + rng.normal(0, 0.015, 2)), top + half_w[2] + 0.005])
    else:
      th = rng.uniform(-np.pi, np.pi)
      r = r_target + float(half_w[:2].min()) + rng.uniform(0.0, 0.05)
      c = np.array([*(centre[:2] + r * np.array([np.cos(th), np.sin(th)])), half_w[2] + 0.002])
    body = m.body(f"n{k}_object").id
    c_local = 0.5 * (a.bbox_min + a.bbox_max)
    for _ in range(25):  # raise in 1 cm steps until it overlaps nothing
      _set_pose(m, d, f"n{k}_object", c - R @ c_local, q)
      if not _penetrating(m, d, body):
        placed[k] = True
        break
      c[2] += 0.01
    else:
      park(k)
  for _ in range(int(settle / m.opt.timestep)):
    d.ctrl[act] = np.concatenate([q_arm, q_hand])
    mujoco.mj_step(m, d)
  # 2. Hand back in: a neighbour that overlaps it is slid sideways (away from the hand) until free, else left out.
  m.geom_contype[robot_geoms], m.geom_conaffinity[robot_geoms] = saved
  d.qvel[:] = 0.0
  mujoco.mj_forward(m, d)
  palm = d.site_xpos[m.site(rw.PALM_SITE).id].copy()
  for k in range(k_n):
    if not placed[k]:
      continue
    body = m.body(f"n{k}_object").id
    adr = _free_adr(m, f"n{k}_object")
    if k in contact_side:  # beside a contact: slide further sideways, away from the finger
      away = contact_side[k].copy()
    else:
      away = d.xpos[body] - palm
      away[2] = 0.0
      away /= max(np.linalg.norm(away), 1e-6)
    for _ in range(15):
      if not _penetrating(m, d, body, tol=0.001):
        break
      d.qpos[adr : adr + 3] += 0.003 * away
    else:
      park(k)
      placed[k] = False
  for _ in range(int(0.5 / m.opt.timestep)):
    d.ctrl[act] = np.concatenate([q_arm, q_hand])
    mujoco.mj_step(m, d)
  tb = m.body("object").id
  moved = float(np.linalg.norm(d.xpos[tb] - T[:3, 3]))
  R1 = d.xmat[tb].reshape(3, 3)
  turned = float(np.degrees(np.arccos(np.clip((np.trace(R1 @ T[:3, :3].T) - 1) / 2, -1, 1))))
  pushed = float(np.abs(d.qpos[hand_adr][:12] - q_hand[:12]).max())
  poses, near = [], []
  for k in range(k_n):
    b = m.body(f"n{k}_object").id
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
    poses.append(P)
    near.append(bool(np.linalg.norm(P[:2, 3] - centre[:2]) < 0.30 and P[2, 3] > -0.05))
  robot_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(("right_", "link"))}
  touch_hand = touch_target = 0
  for c in d.contact[: d.ncon]:
    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
    for x, y in ((b1, b2), (b2, b1)):
      if m.body(x).name.startswith("n") and m.body(x).name.endswith("_object"):
        touch_hand += y in robot_bodies
        touch_target += y == tb
  gaps = []
  for i in range(3):
    best = np.inf
    for k in range(k_n):
      if near[k]:
        w = _surface(ycb.load(neighbours[k])) @ poses[k][:3, :3].T + poses[k][:3, 3]
        best = min(best, float(np.linalg.norm(w - pts[i], axis=1).min()))
    gaps.append(best)
  ok = moved < 0.010 and turned < 10.0 and pushed < 0.10 and sum(near) >= 3
  return dict(row=int(row), seed=int(seed), target=target, neighbours=neighbours, modes=modes, near=np.array(near),
              placed=np.array(placed),
              neighbour_poses=np.array(poses), ok=bool(ok), moved=moved, turned=turned, pushed=pushed,
              contact_gap=np.array(gaps), touch_hand=int(touch_hand), touch_target=int(touch_target),
              q_arm=q_arm, q_hand=q_hand, q_hand_settled=d.qpos[hand_adr].copy(), target_pose=T,
              target_pose_settled=np.block([[R1, d.xpos[tb][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]),
              contacts_w=pts)


def _work(args):
  row, seed = args
  data = np.load(HANDOFF, allow_pickle=True)
  try:
    return make_scene(row, seed, data, neighbour_pool(data))
  except Exception as error:  # noqa: BLE001
    return dict(row=int(row), seed=int(seed), ok=False, error=repr(error))


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--scenes", type=int, default=32)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--jobs", type=int, default=4)
  ap.add_argument("--out", type=Path, default=Path("assets/clutter/clutter_v0.npz"))
  args = ap.parse_args()
  data = np.load(HANDOFF, allow_pickle=True)
  rng = np.random.default_rng(args.seed)
  rows = rng.choice(ycb_rows(data), size=args.scenes, replace=False)
  jobs = [(int(r), args.seed * 100000 + i) for i, r in enumerate(rows)]
  with mp.get_context("spawn").Pool(args.jobs) as pool:
    out = pool.map(_work, jobs)
  kept = [s for s in out if s.get("ok")]
  print(f"{len(kept)} of {len(out)} scenes kept")
  for s in out:
    if "error" in s:
      print("error", s["row"], s["error"])
  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.save(args.out.with_suffix(".npy"), np.array(out, dtype=object), allow_pickle=True)
  print("wrote", args.out.with_suffix(".npy"))


if __name__ == "__main__":
  main()


def make_pile(names: list[str], rng, centre=(0.46, 0.0), spread: float = 0.07, settle: float = 1.5, tote=None):
  """A loose pile of ``names`` on the floor around ``centre`` (no robot in the way): each object placed with a
  random orientation, low, raised in 1 cm steps until it overlaps nothing, then all settle with some rolling
  resistance. Returns the settled poses (4x4, base frame) in the order of ``names``; the first is the default
  target. Objects that end more than 25 cm from the centre are reported as None. ``tote``: (centre_xy, yaw) of a
  tote standing on the floor; the pile is built inside it (positions kept within its interior)."""
  walls = tote_boxes(*tote) if tote is not None else None
  m = build(names[0], list(names[1:]), tote=walls)
  for g in range(m.ngeom):
    if m.geom_contype[g] == 3:
      m.geom_condim[g] = 6
      m.geom_friction[g, 1:] = (0.01, 0.002)
  robot_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("right_", "link"))]
  m.geom_contype[robot_geoms] = 0
  m.geom_conaffinity[robot_geoms] = 0
  d = mujoco.MjData(m)
  from tpg.objects import ycb
  from tpg.sim import scene

  d.qpos[:6] = scene.ARM_HOME  # out of the way (its geoms do not collide anyway)
  bodies = ["object"] + [f"n{k}_object" for k in range(len(names) - 1)]
  for k, b in enumerate(bodies):
    _set_pose(m, d, b, [3.0 + 0.6 * k, 3.0, 0.2], [1, 0, 0, 0])
  for b, name in zip(bodies, names, strict=True):
    a = ycb.load(name)
    q = _random_quat(rng)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    half_w = 0.5 * np.abs(R) @ (a.bbox_max - a.bbox_min)
    c = np.array([centre[0] + rng.normal(0, spread), centre[1] + rng.normal(0, spread), half_w[2] + 0.002])
    if tote is not None:  # inside the interior, in the tote's frame
      cy, sy = np.cos(tote[1]), np.sin(tote[1])
      Rt = np.array([[cy, -sy], [sy, cy]])
      local = Rt.T @ (c[:2] - np.asarray(tote[0]))
      room = np.array(TOTE_HALF) - 0.5 * float(np.min(a.bbox_max - a.bbox_min)) - 0.005
      c[:2] = np.asarray(tote[0]) + Rt @ np.clip(local, -np.maximum(room, 0.0), np.maximum(room, 0.0))
    body = m.body(b).id
    for _ in range(40):
      _set_pose(m, d, b, c - R @ (0.5 * (a.bbox_min + a.bbox_max)), q)
      if not _penetrating(m, d, body):
        break
      c[2] += 0.01
  for _ in range(int(settle / m.opt.timestep)):
    mujoco.mj_step(m, d)
  out = []
  for b in bodies:
    i = m.body(b).id
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.xmat[i].reshape(3, 3), d.xpos[i]
    out.append(T if np.linalg.norm(T[:2, 3] - np.asarray(centre)) < (0.35 if tote is not None else 0.25) and T[2, 3] > -0.02 else None)
  return out
