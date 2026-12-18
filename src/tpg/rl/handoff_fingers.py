"""Pre-grasps for other finger sets (policy v2), derived from a thumb/index/middle pre-grasp dataset.

For every row and every other finger set (thumb plus two of index, middle, ring, little; ``rw.FINGER_SETS``), the
two chosen fingers take over the index's and the middle's control points: inverse kinematics over the arm, the thumb
and the two fingers puts the three control sites where the original row had them, with the same pad directions, and
curls the unused fingers (``scene.hand_pose_for``). The object, its pose and the target contacts stay as they were. A
set is kept when the sites land within ``tol`` and the robot touches neither the object, the ground nor itself.

Output: the input's rows (``fingers`` = (1, 2, 3)) followed by the derived ones, every per-row field copied, with
``fingers`` (M, 3) and ``source_row`` added.

  uv run python -m tpg.rl.handoff_fingers --src reach_v1.npz --out reach_v1_fingers.npz --jobs 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from tpg.objects import ycb
from tpg.robot import xarm6_wuji as rw
from tpg.sim import scene

HANDOFF_DIR = Path(__file__).resolve().parents[3] / "assets" / "handoff"
W_DIR = 0.02  # [m] weight of the pad direction relative to position (as ``handoff.IkParams.w_normal``)
W_POSTURE = 0.002  # [m/rad] pull towards the start guess
# Poses tried for the unused fingers, first to last (joints 1, 3, 4; the abduction from ``scene.curl_pose``): the curl,
# folded at the base only, half bent, straight.
TUCKS = ((1.45, 1.45, 0.6), (1.45, 0.1, 0.1), (0.8, 0.8, 0.6), (0.0, 0.0, 0.0))


class FingerSolver:
  """IK and collision checks for one object, with the control sites of one kind ("tip" or "pad")."""

  def __init__(self, asset: ycb.ObjectAsset, kind: str, model: mujoco.MjModel | None = None):
    self.model = scene.build_scene(asset).compile() if model is None else model
    self.data = mujoco.MjData(self.model)
    m = self.model
    root = m.body_rootid[m.jnt_bodyid[m.joint(rw.ARM_JOINTS[0]).id]]
    self.robot_geom = m.body_rootid[m.geom_bodyid] == root
    self.kind = kind
    self.arm_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS)
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.arm_range = np.array([m.joint(n).range for n in rw.ARM_JOINTS])
    self.hand_lo, self.hand_hi = rw.hand_soft_limits()
    self.object_body = m.body(scene.OBJECT_BODY).id
    self.ground = m.geom(scene.GROUND_GEOM).id

  def sites(self, fingers) -> list[int]:
    names = rw.tips_of(fingers) if self.kind == "tip" else rw.pads_of(fingers)
    return [self.model.site(s).id for s in names]

  def set(self, q_arm, q_hand, T_object=None) -> None:
    self.data.qpos[self.arm_adr] = q_arm
    self.data.qpos[self.hand_adr] = q_hand
    if T_object is not None:
      scene.set_object_pose(self.model, self.data, T_object)
    mujoco.mj_kinematics(self.model, self.data)

  def frames(self, sites) -> tuple[np.ndarray, np.ndarray]:
    pos = np.stack([self.data.site_xpos[s] for s in sites])
    pad = np.stack([self.data.site_xmat[s].reshape(3, 3)[:, 0] for s in sites])
    return pos, pad

  def solve(self, q_arm0, q_hand0, fingers, pos_goal, pad_goal):
    """Arm, thumb and finger joints putting ``fingers``' sites at ``pos_goal`` with pads along ``pad_goal``."""
    from scipy.optimize import least_squares

    free = np.concatenate([np.arange(6), 6 + np.concatenate([np.arange(4 * (f - 1), 4 * f) for f in fingers])])
    lo = np.concatenate([self.arm_range[:, 0], self.hand_lo])[free]
    hi = np.concatenate([self.arm_range[:, 1], self.hand_hi])[free]
    q_full = np.concatenate([q_arm0, q_hand0])
    x0 = np.clip(q_full[free], lo + 1e-6, hi - 1e-6)
    sites = self.sites(fingers)

    def residual(x):
      q = q_full.copy()
      q[free] = x
      self.set(q[:6], q[6:])
      pos, pad = self.frames(sites)
      return np.concatenate([(pos - pos_goal).ravel(), W_DIR * (pad - pad_goal).ravel(), W_POSTURE * (x - x0)])

    sol = least_squares(residual, x0, bounds=(lo, hi), method="trf", max_nfev=300, xtol=1e-10, ftol=1e-12)
    q = q_full.copy()
    q[free] = sol.x
    self.set(q[:6], q[6:])
    pos, pad = self.frames(sites)
    err = float(np.linalg.norm(pos - pos_goal, axis=1).max())
    ang = float(np.degrees(np.arccos(np.clip((pad * pad_goal).sum(1), -1, 1))).max())
    return q[:6], q[6:], err, ang

  def collides(self, q_arm, q_hand, T_object, margin: float = 0.002) -> bool:
    """The robot touches anything: the object, the ground, itself, or in a pile the neighbours and the tote
    (contacts between the objects, the ground and the tote are fine)."""
    self.set(q_arm, q_hand, T_object)
    mujoco.mj_forward(self.model, self.data)
    for c in self.data.contact[: self.data.ncon]:
      if c.dist <= margin and (self.robot_geom[c.geom1] or self.robot_geom[c.geom2]):
        return True
    return False


def finger_spacing(solver: FingerSolver) -> dict[tuple[int, int], float]:
  """Distance between the control sites of two fingers (2-5) with all fingers in the open pose."""
  solver.set(np.zeros(6), np.clip(scene.hand_pose_for((1, 2, 3, 4, 5)), solver.hand_lo, solver.hand_hi))
  pos, _ = solver.frames(solver.sites((2, 3, 4, 5)))
  return {(a, b): float(np.linalg.norm(pos[a - 2] - pos[b - 2])) for a in range(2, 6) for b in range(a + 1, 6)}


def spread_targets(targets, normals, want, surf, surf_n):
  """Wrap contacts (rows 1, 2) moved apart along their line to ``want`` apart, then onto the nearest surface sample."""
  t, n = targets.copy(), normals.copy()
  u = t[2] - t[1]
  d0 = float(np.linalg.norm(u))
  delta = (want - d0) / 2
  if delta <= 0.002 or d0 < 1e-6:
    return t, n
  u = u / d0
  for k, sign in ((1, -1.0), (2, 1.0)):
    p = t[k] + sign * delta * u
    i = int(np.argmin(((surf - p) ** 2).sum(1)))
    t[k], n[k] = surf[i], surf_n[i]
  return t, n


def _object_rows(args):
  name, rows, data, kind, tol, max_ang, sets = args
  from tpg.heatmap.affordance import Heatmap

  asset = ycb.load(name)
  solver = FingerSolver(asset, kind)
  spacing = finger_spacing(solver)
  pile = "neighbour_ids" in data
  hm = Heatmap.load(asset.dir / "heatmap.npz")
  surf, surf_n = hm.thumb, hm.thumb_normal / np.linalg.norm(hm.thumb_normal, axis=1, keepdims=True)
  out = []
  stats = {s: [0, 0] for s in sets}
  for r in rows:
    if pile:  # this row's neighbours and tote are obstacles as well
      solver = pile_solver(data, r, name, asset, kind)
    q_arm, q_hand, T = data["q_arm"][r], data["q_hand"][r], data["object_pose"][r]
    solver.set(q_arm, q_hand, T)
    pos_orig, pad_orig = solver.frames(solver.sites((1, 2, 3)))
    for fs in sets:
      stats[fs][0] += 1
      hit = _try_set(solver, data, r, fs, spacing, surf, surf_n, pos_orig, pad_orig, tol, max_ang, True)
      if hit is None:
        hit = _try_set(solver, data, r, fs, spacing, surf, surf_n, pos_orig, pad_orig, tol, max_ang, False)
      if hit is not None:
        stats[fs][1] += 1
        out.append(hit)
  return name, out, stats


def pile_solver(data, r: int, name: str, asset, kind: str) -> FingerSolver:
  """Solver for one clutter row (``tpg.rl.handoff_clutter``): its neighbours at their poses and its tote."""
  from tpg.rl import clutter

  names = [str(x) for x in data["object_names"]]
  ids = [int(j) for j in data["neighbour_ids"][r] if j >= 0]
  tote = None
  if float(data["has_tote"][r]) > 0:
    x, y, yaw = data["tote_pose"][r]
    tote = clutter.tote_boxes((x, y), yaw)
  model = clutter.build(name, [names[j] for j in ids], tote)
  solver = FingerSolver(asset, kind, model)
  for k in range(len(ids)):
    T = data["neighbour_poses"][r][k]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, T[:3, :3].ravel())
    clutter._set_pose(model, solver.data, f"n{k}_{scene.OBJECT_BODY}", T[:3, 3], quat)
  return solver


def _try_set(solver, data, r, fs, spacing, surf, surf_n, pos_orig, pad_orig, tol, max_ang, spread):
  q_arm, q_hand, T = data["q_arm"][r], data["q_hand"][r], data["object_pose"][r]
  R = T[:3, :3]
  # Fingers further apart than index and middle get contacts as far apart (``spread``); the sites move with them.
  want = spacing[fs[1], fs[2]] if spread else 0.0
  tgt, nrm = spread_targets(data["targets_object"][r], data["normals_object"][r], want, surf, surf_n)
  pos0 = pos_orig + (tgt - data["targets_object"][r]) @ R.T
  pad0 = pad_orig - (nrm - data["normals_object"][r]) @ R.T
  pad0 = pad0 / np.linalg.norm(pad0, axis=1, keepdims=True)
  guess = scene.hand_pose_for(fs)
  guess[:4] = q_hand[:4]  # the thumb as it was
  guess[4 * (fs[1] - 1) : 4 * fs[1]] = q_hand[4:8]  # the two fingers start where index and middle were
  guess[4 * (fs[2] - 1) : 4 * fs[2]] = q_hand[8:12]
  guess = np.clip(guess, solver.hand_lo, solver.hand_hi)
  qa, qh, err, ang = solver.solve(q_arm, guess, fs, pos0, pad0)
  if err > tol or ang > max_ang:
    return None
  # The unused fingers do not move the control sites: try their tuck poses in turn, the first clear one wins.
  for tuck in TUCKS:
    qt = qh.copy()
    for f in range(2, 6):
      if f not in fs:
        base = scene.curl_pose(f, fs)
        qt[4 * (f - 1) : 4 * f] = (tuck[0], base[1], tuck[1], tuck[2])
    qt = np.clip(qt, solver.hand_lo, solver.hand_hi)
    if not solver.collides(qa, qt, T):
      return (r, fs, qa, qt, tgt, nrm)
  return None


def derive(data, jobs: int, tol: float = 0.003, max_ang: float = 25.0, sets=None, limit: int | None = None):
  import multiprocessing as mp

  sets = sets or [s for s in rw.FINGER_SETS if s != (1, 2, 3)]
  kind = "pad" if "pad_misalignment" in data.files else "tip"
  d = {k: data[k] for k in data.files}
  names = [str(x) for x in d["object_names"]]
  tasks = []
  for i, name in enumerate(names):
    rows = np.flatnonzero(d["object_id"] == i)[:limit]
    if len(rows):
      tasks.append((name, rows, d, kind, tol, max_ang, sets))
  derived = []
  total = {s: [0, 0] for s in sets}
  with mp.get_context("spawn").Pool(jobs) as pool:
    for name, out, stats in pool.imap_unordered(_object_rows, tasks):
      derived.extend(out)
      for s, (a, b) in stats.items():
        total[s][0] += a
        total[s][1] += b
      print(f"{name:22s} " + " ".join(f"{''.join(map(str, s))}:{b}/{a}" for s, (a, b) in stats.items()), flush=True)
  derived.sort(key=lambda x: (x[0], x[1]))
  n = len(d["object_id"])
  per_row = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.shape[:1] == (n,)]
  src = np.array([x[0] for x in derived], dtype=int)
  res = {}
  for k in per_row:
    res[k] = np.concatenate([d[k], d[k][src]]) if len(src) else d[k]
  if len(src):
    res["q_arm"][n:] = np.stack([x[2] for x in derived])
    res["q_hand"][n:] = np.stack([x[3] for x in derived])
    res["targets_object"][n:] = np.stack([x[4] for x in derived])
    res["normals_object"][n:] = np.stack([x[5] for x in derived])
  res["fingers"] = np.concatenate([np.tile([1, 2, 3], (n, 1)), np.array([x[1] for x in derived], dtype=int).reshape(-1, 3)])
  res["source_row"] = np.concatenate([np.arange(n), src])
  for k, v in d.items():
    if k not in res:
      res[k] = v
  return res, total


def balance(data, cap: float = 4.0, seed: int = 0) -> dict:
  """Rows resampled so that, for every object, each finger set it has rows for appears as often as its original
  thumb/index/middle rows (a set with fewer rows is repeated, at most ``cap`` times each)."""
  rng = np.random.default_rng(seed)
  n = len(data["object_id"])
  keep = []
  for obj in np.unique(data["object_id"]):
    rows = np.flatnonzero(data["object_id"] == obj)
    sets = [tuple(x) for x in data["fingers"][rows]]
    want = sum(s == (1, 2, 3) for s in sets)
    for fs in sorted(set(sets)):
      r = rows[[s == fs for s in sets]]
      k = int(min(want, cap * len(r)))
      keep.append(rng.choice(r, size=k, replace=k > len(r)))
  keep = np.sort(np.concatenate(keep))
  return {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in data.items()}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--src", default="reach_v1.npz")
  parser.add_argument("--out", default="reach_v1_fingers.npz")
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--tol", type=float, default=0.003)
  parser.add_argument("--limit", type=int, default=None, help="rows per object (smoke tests)")
  parser.add_argument("--balance", default=None, help="only write a set-balanced copy of --src to this file")
  parser.add_argument("--cap", type=float, default=4.0, help="with --balance: most repeats of one row")
  args = parser.parse_args()
  if args.balance:
    src = Path(args.src) if "/" in args.src else HANDOFF_DIR / args.src
    d = np.load(src)
    res = balance({k: d[k] for k in d.files}, cap=args.cap)
    out = Path(args.balance) if "/" in args.balance else HANDOFF_DIR / args.balance
    np.savez_compressed(out, **res)
    sets, counts = np.unique(res["fingers"], axis=0, return_counts=True)
    print(f"wrote {out}: " + ", ".join(f"{''.join(map(str, s))} {c}" for s, c in zip(sets, counts, strict=True)))
    return
  src = Path(args.src) if "/" in args.src else HANDOFF_DIR / args.src
  out = Path(args.out) if "/" in args.out else HANDOFF_DIR / args.out
  res, total = derive(np.load(src), args.jobs, args.tol, limit=args.limit)
  np.savez_compressed(out, **res)
  print("kept per set: " + ", ".join(f"{''.join(map(str, s))} {b}/{a}" for s, (a, b) in total.items()))
  print(f"wrote {out}: {len(res['fingers'])} rows")


if __name__ == "__main__":
  main()
