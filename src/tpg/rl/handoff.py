"""Handoff dataset (Sec. II-D1): pre-grasp states that the RL policy starts from.

For a sampled object pose and heatmap candidate, inverse kinematics places the thumb tip
25 mm and the index/middle tips 40 mm from their target contacts, measured outward along the
surface normals. States that collide with the object or the support are rejected.

  uv run python -m tpg.rl.handoff --per-object 40 --out assets/handoff/ycb.npz
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from tpg.heatmap.affordance import Heatmap, axis_distance
from tpg.objects import ycb
from tpg.robot import xarm6_wuji as rw
from tpg.select import pinch
from tpg.select.three_point import SelectParams, select_target
from tpg.sim import scene

# Nominal standoffs (paper). They are measured along the pinch axis and scaled down together
# when the object is too wide for the hand to open that far with the thumb pad still aligned.
THUMB_STANDOFF = 0.025
WRAP_STANDOFF = 0.040
MIN_STANDOFF = 0.012  # [m] smallest accepted total opening beyond the object width
MAX_THUMB_MISALIGN = np.radians(50.0)  # thumb pad to inward contact normal at the pre-grasp
UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class IkParams:
  iters: int = 200
  # [m] weight of fingertip-pad alignment relative to position. At 0.02 the pads turn as far as
  # the hand allows for about 2.5 mm of position error, which is small against the 25-40 mm
  # standoff (0.005 was used first and left the pads essentially unaligned).
  w_normal: float = 0.02
  w_posture: float = 0.002  # [m/rad] pull towards the nominal posture
  tol: float = 5e-3  # [m] accepted fingertip position error


class HandoffSolver:
  """IK and collision checking for one object."""

  def __init__(self, asset: ycb.ObjectAsset, ik: IkParams | None = None):
    self.asset = asset
    self.ik = ik or IkParams()
    self.model = scene.build_scene(asset).compile()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.arm_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS)
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.grasp_adr = rw.joint_qpos_adr(m, rw.GRASP_JOINTS)
    self.free_adr = np.concatenate([self.arm_adr, self.grasp_adr])
    self.free_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in rw.ARM_JOINTS + rw.GRASP_JOINTS])
    self.tips = [m.site(s).id for s in rw.GRASP_PAD_SITES]
    self.palm = m.site(rw.PALM_SITE).id
    lo, hi = rw.hand_soft_limits()
    arm_range = np.array([m.joint(n).range for n in rw.ARM_JOINTS])
    self.lower = np.concatenate([arm_range[:, 0], lo[:12]])
    self.upper = np.concatenate([arm_range[:, 1], hi[:12]])
    self.q_hand_nominal = scene.nominal_hand_pose()
    self.q_nominal = np.concatenate([scene.ARM_HOME, self.q_hand_nominal[:12]])
    self.object_body = m.body(scene.OBJECT_BODY).id
    self.ground = m.geom(scene.GROUND_GEOM).id

  # -- kinematics ---------------------------------------------------------------------------
  def _set(self, q_free: np.ndarray) -> None:
    self.data.qpos[self.hand_adr] = self.q_hand_nominal
    self.data.qpos[self.free_adr] = q_free
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

  def tip_positions(self) -> np.ndarray:
    return np.stack([self.data.site_xpos[s] for s in self.tips])

  def solve_palm(self, T_palm: np.ndarray, q_arm0: np.ndarray, q_fingers: np.ndarray):
    """Arm joints that bring the palm site to ``T_palm``. Returns (q_arm, position error)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def residual(q_arm):
      self._set(np.concatenate([q_arm, q_fingers]))
      R = self.data.site_xmat[self.palm].reshape(3, 3)
      rot = Rotation.from_matrix(T_palm[:3, :3].T @ R).as_rotvec()
      return np.concatenate([self.data.site_xpos[self.palm] - T_palm[:3, 3], 0.1 * rot])

    lo, hi = self.lower[:6], self.upper[:6]
    sol = least_squares(
      residual, np.clip(q_arm0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=60
    )
    return sol.x, float(np.linalg.norm(residual(sol.x)[:3]))

  def hand_clear(
    self, T_object_palm: np.ndarray, q_fingers: np.ndarray, margin: float = 0.002
  ) -> bool:
    """True if the hand, with its palm at ``T_object_palm`` (object frame), clears the object."""
    self._set(np.concatenate([self.q_nominal[:6], q_fingers]))
    T_world_palm = np.eye(4)
    T_world_palm[:3, :3] = self.data.site_xmat[self.palm].reshape(3, 3)
    T_world_palm[:3, 3] = self.data.site_xpos[self.palm]
    scene.set_object_pose(self.model, self.data, T_world_palm @ np.linalg.inv(T_object_palm))
    mujoco.mj_forward(self.model, self.data)
    m = self.model
    for c in self.data.contact[: self.data.ncon]:
      if c.dist > margin:
        continue
      b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
      other = b2 if b1 == self.object_body else b1 if b2 == self.object_body else None
      if other is not None and m.body(other).name.startswith("right_"):
        return False
    return True

  def pad_misalignment(self, q_free: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Angle [rad] between each fingertip pad (tip +x) and the inward contact normal."""
    self._set(q_free)
    pads = np.stack([self.data.site_xmat[s].reshape(3, 3)[:, 0] for s in self.tips])
    return np.arccos(np.clip(-(pads * normals).sum(axis=1), -1.0, 1.0))

  def palm_finger_axis(self) -> np.ndarray:
    return self.data.site_xmat[self.palm].reshape(3, 3)[:, 2].copy()

  def _residual(self, q, targets, normals, want_jac: bool):
    p = self.ik
    self._set(q)
    jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
    rows, res = [], []
    for site, target, normal in zip(self.tips, targets, normals, strict=True):
      pad = self.data.site_xmat[site].reshape(3, 3)[:, 0]
      res.append(self.data.site_xpos[site] - target)
      res.append(p.w_normal * (pad + normal))
      if want_jac:
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site)
        rows.append(jacp[:, self.free_dof].copy())
        # d(pad)/dt = w x pad  ->  J_pad = -[pad]x J_r
        skew = np.array([[0, -pad[2], pad[1]], [pad[2], 0, -pad[0]], [-pad[1], pad[0], 0]])
        rows.append(-p.w_normal * skew @ jacr[:, self.free_dof])
    res.append(p.w_posture * (q - self.q_nominal))
    if want_jac:
      rows.append(p.w_posture * np.eye(len(q)))
      return np.vstack(rows)
    return np.concatenate(res)

  def solve(self, targets: np.ndarray, normals: np.ndarray, q0: np.ndarray):
    """Bounded least squares for the three fingertip positions.

    ``targets``: (3,3) world positions of the fingertip frames. ``normals``: outward surface
    normals; each fingertip pad (tip +x axis) is softly turned to face ``-normal``.
    Returns (q_free, max position error).
    """
    from scipy.optimize import least_squares

    sol = least_squares(
      lambda q: self._residual(q, targets, normals, False),
      np.clip(q0, self.lower + 1e-6, self.upper - 1e-6),
      jac=lambda q: self._residual(q, targets, normals, True),
      bounds=(self.lower, self.upper),
      method="trf",
      max_nfev=self.ik.iters,
      xtol=1e-10,
      ftol=1e-12,
    )
    q = sol.x
    self._set(q)
    err = np.linalg.norm(self.tip_positions() - targets, axis=1).max()
    return q, float(err)

  # -- collisions ---------------------------------------------------------------------------
  def collides(self, q_free: np.ndarray, T_object: np.ndarray, margin: float = 0.002) -> bool:
    """True if the robot touches the object or the support, or the hand self-collides."""
    self._set(q_free)
    scene.set_object_pose(self.model, self.data, T_object)
    mujoco.mj_forward(self.model, self.data)
    m = self.model
    for c in self.data.contact[: self.data.ncon]:
      if c.dist > margin:
        continue
      b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
      obj1, obj2 = b1 == self.object_body, b2 == self.object_body
      ground1, ground2 = c.geom1 == self.ground, c.geom2 == self.ground
      if (obj1 and ground2) or (obj2 and ground1):
        continue  # the object rests on the support
      return True
    return False


def _pregrasp(points: np.ndarray, lib: pinch.PinchLibrary):
  """Template index and palm pose for a contact triple, or None if the hand cannot span it."""
  v = points[1:].mean(axis=0) - points[0]
  width = float(np.linalg.norm(v))
  k = lib.lookup(width)
  if k is None:
    return None
  return k, lib.palm_pose(k, points[0], v / width, points[1] - points[2])


def feasible_candidates(
  solver: HandoffSolver,
  heatmap: Heatmap,
  rng: np.random.Generator,
  n: int = 400,
  min_score: float = 0.5,
) -> list[dict]:
  """Contact triples the hand can hold with the thumb pad facing inward (object frame).

  For a random subset of the admissible heatmap candidates, and both index/middle assignments,
  the hand is placed in its pinch-template posture around the triple and tested against the
  object. Ground and arm reachability depend on the object pose and are checked later.
  """
  lib = pinch.library()
  pool = np.flatnonzero(heatmap.base >= min_score)
  if len(pool) == 0:
    return []
  out = []
  far = np.full((3, 3), 10.0)
  for cand in rng.choice(pool, size=min(n, len(pool)), replace=False):
    masked = np.zeros_like(heatmap.base)
    masked[cand] = max(heatmap.base[cand], min_score)
    target = select_target(
      heatmap,
      masked,
      np.eye(4),
      far,
      -UP,
      reach_dir_object=UP,
      ground_z=-10.0,
      params=SelectParams(min_score=min_score),
    )
    if target is None:
      continue
    for order in ((0, 1, 2), (0, 2, 1)):
      pts, nrm = target.points[list(order)], target.normals[list(order)]
      pre = _pregrasp(pts, lib)
      if pre is None:
        continue
      k, T_palm = pre
      if solver.hand_clear(T_palm, lib.q_open[k]):
        out.append({"cand": int(cand), "points": pts, "normals": nrm, "k": k, "T_palm": T_palm})
  return out


def sample_handoff(
  solver: HandoffSolver,
  heatmap: Heatmap,
  rng: np.random.Generator,
  feasible: list[dict],
  *,
  xy_range=((0.33, 0.50), (-0.12, 0.12)),
  com_sigma: float = 0.06,
  ground_clearance: float = 0.012,
  ik_restarts: int = 3,
):
  """Try one random object pose and hand-feasible triple. Returns a dict or None if rejected."""
  asset = solver.asset
  lib = pinch.library()
  xy = [rng.uniform(*xy_range[0]), rng.uniform(*xy_range[1])]
  T = scene.resting_pose(asset, xy, yaw=rng.uniform(-np.pi, np.pi))
  R, t = T[:3, :3], T[:3, 3]

  # Draw a triple, favouring contacts near the centre of mass.
  cands = np.array([f["cand"] for f in feasible])
  weight = heatmap.base[cands] * np.exp(
    -((axis_distance(heatmap.com, heatmap.thumb, heatmap.axis)[cands] / com_sigma) ** 2)
  )
  item = feasible[int(rng.choice(len(feasible), p=weight / weight.sum()))]
  pts, nrm = item["points"] @ R.T + t, item["normals"] @ R.T
  if pts[:, 2].min() < ground_clearance:
    return None
  k = item["k"]
  T_palm = T @ item["T_palm"]

  q0 = solver.q_nominal.copy()
  q0[0] = np.arctan2(xy[1], xy[0])
  best, best_cost = None, np.inf
  for attempt in range(ik_restarts):
    arm0 = q0[:6].copy()
    if attempt:
      arm0 += rng.normal(0, 0.4, 6)
    q_arm, palm_err = solver.solve_palm(T_palm, arm0, lib.q_open[k])
    if palm_err > 0.003:
      continue
    # The template posture is used as is: it already is the hand's best compromise between
    # the pad positions and their orientations, and a further IK refinement towards the
    # surface normals would trade the thumb alignment away again.
    q = np.concatenate([q_arm, lib.q_open[k]])
    err = palm_err
    if err >= solver.ik.tol or solver.collides(q, T):
      continue
    misalign = solver.pad_misalignment(q, nrm)
    if misalign[0] > MAX_THUMB_MISALIGN:
      continue
    cost = 2.0 * misalign[0] + misalign[1] + misalign[2]  # the thumb carries half the grasp
    if cost < best_cost:
      best, best_cost = (q, err, misalign), cost
  if best is None:
    return None
  q, err, misalign = best
  q_hand = solver.q_hand_nominal.copy()
  q_hand[:12] = q[6:]
  reach = -T_palm[:3, 2]  # the hand approaches along its palm-to-finger axis
  return {
    "q_arm": q[:6],
    "q_hand": q_hand,
    "object_pose": T,
    "targets_object": item["points"],  # contacts in the object frame
    "normals_object": item["normals"],
    "candidate": item["cand"],
    "score": float(heatmap.score[item["cand"]]),
    "reach_object": R.T @ reach,
    "ik_error": err,
    "pad_misalignment": misalign,
  }


def _generate_one(args) -> tuple[str, list[dict], int]:
  name, per_object, seed, max_tries_factor = args
  rng = np.random.default_rng(seed)
  asset = ycb.load(name)
  heatmap = Heatmap.load(asset.dir / "heatmap.npz")
  solver = HandoffSolver(asset)
  feasible = feasible_candidates(solver, heatmap, rng)
  print(f"{name:22s} {len(feasible):4d} hand-feasible triples", flush=True)
  if not feasible:
    return name, [], 0
  samples, tries = [], 0
  while len(samples) < per_object and tries < per_object * max_tries_factor:
    if tries >= 10 * max_tries_factor and not samples:
      break  # nothing reachable on this object
    tries += 1
    sample = sample_handoff(solver, heatmap, rng, feasible)
    if sample is not None:
      samples.append(sample)
  return name, samples, tries


def generate(
  names: list[str], per_object: int, seed: int = 0, max_tries_factor: int = 50, jobs: int = 1
):
  """Returns the dataset dict; objects are processed in parallel with ``jobs`` workers."""
  import multiprocessing as mp

  tasks = [(name, per_object, seed + i, max_tries_factor) for i, name in enumerate(names)]
  out: dict[str, list] = {}
  results = {}
  with mp.get_context("spawn").Pool(jobs) as pool:
    for name, samples, tries in pool.imap_unordered(_generate_one, tasks):
      results[name] = samples
      print(f"{name:22s} {len(samples):4d} states from {tries:5d} tries", flush=True)
  for obj_id, name in enumerate(names):
    for sample in results[name]:
      sample["object_id"] = obj_id
      for k, v in sample.items():
        out.setdefault(k, []).append(v)
  data = {k: np.asarray(v) for k, v in out.items()}
  data["object_names"] = np.array(names)
  return data


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--only", nargs="*", default=None)
  parser.add_argument("--per-object", type=int, default=40)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=Path("assets/handoff/ycb.npz"))
  parser.add_argument("--jobs", type=int, default=8)
  args = parser.parse_args()
  names = args.only or [n for n in ycb.available() if (ycb.load(n).dir / "heatmap.npz").exists()]
  data = generate(names, args.per_object, args.seed, jobs=args.jobs)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.out, **data)
  print(f"wrote {args.out}: {len(data.get('object_id', []))} states over {len(names)} objects")


if __name__ == "__main__":
  main()
