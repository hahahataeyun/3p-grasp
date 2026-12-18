"""Reactive reaching (Sec. II-C of the grasping paper; controller of arXiv 2509.01044).

Higher layer: task-space velocity fields for the three fingertips (linear field towards the
pre-grasp targets with the speed profile of eq. 5, an angular field that turns each fingertip
pad towards its contact, and a posture field for the fingers). Lower layer: one joint-space QP
per tick (eq. 11) that tracks these fields under linearised collision, joint-limit and
velocity-limit constraints.

Kinematics, Jacobians and signed distances come from MuJoCo on the same model the simulator
uses (the paper uses Pinocchio and FCL); the QP is solved with OSQP.

This first version uses the straight-line fingertip field. The 3D path optimisation of
2509.01044 Sec. II-A is not implemented; it is only needed when the straight line is blocked
(concave objects).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial import cKDTree

from tpg.heatmap.affordance import Heatmap
from tpg.heatmap.runtime import MeshTarget, for_asset, runtime_key
from tpg.objects.ycb import ObjectAsset
from tpg.reach.box_jacobian import normal_rows
from tpg.rl.handoff import THUMB_STANDOFF, WRAP_STANDOFF
from tpg.robot import xarm6_wuji as rw
from tpg.select.three_point import SelectParams, ThreePointTarget, select_target
from tpg.sim import scene


@dataclass(frozen=True)
class ReachParams:
  dt: float = 0.01  # control period [s]
  # QP rate [Hz]: the QP is solved every round(1 / (qp_rate dt)) ticks and its joint velocity held in between
  # (TPG_QP_RATE overrides). At 100 Hz the numpy QP took longer than the tick (4-6x slower than real time in
  # the Isaac demo); 50 Hz halves that.
  qp_rate: float = 50.0
  ground_z: float = 0.0  # height of the support surface in the robot base frame [m]
  horizon: float = 0.05  # H of eq. 11 [s]
  v_const: float = 0.20  # fingertip speed far from the target [m/s]
  delta_x: float = 0.06  # speed-modulation distance of eq. 5 [m]
  # Single via point per fingertip (the initialisation of the path optimisation in
  # 2509.01044): approach a point ``via_dist`` back along the reach direction first.
  via_dist: float = 0.07  # [m]
  via_tol: float = 0.025  # switch to the final targets once every tip is this close [m]
  rot_gain: float = 3.0  # angular field gain [1/s]
  eta_g: float = 0.35  # pad misalignment [rad] above which orientation is tracked
  temp_g: float = 0.15
  # [m/rad]^2 scale of the angular term. Too weak to turn the pads (median 30-55 degrees off at
  # handoff). Raising it trades directly against the position targets: 3e-3 keeps every pad
  # under 70 degrees but drops handoffs from 45 to 41 of 48 and breaks the moved-object test;
  # 1e-2 halves the handoff rate. The fingertip-end targets and square pads are not jointly
  # reachable, so ``handoff_pad_max`` blocks the worst cases instead.
  w_rot: float = 5e-4
  # Hand orientation. Three fingertip positions leave the hand free to roll over, and about a
  # third of the reaches ended with the palm facing up. Forcing the fingers to point down
  # (``w_palm``) fixes that but wrecks the index / middle contact and halves the grasp success,
  # so it is off; ``w_palm_up`` only turns the palm back when its normal points upwards.
  eta_p: float = 0.45  # finger-direction tilt [rad] above which ``w_palm`` acts
  temp_p: float = 0.15
  w_palm: float = 0.0  # [m/rad]^2
  w_palm_up: float = 0.01  # [m/rad]^2
  palm_up_eta: float = 0.25  # upward component of the palm normal above which it acts
  palm_up_temp: float = 0.10
  # Pad weight of the index / middle fingers. Raising it from 5e-4 brings their median pad angle
  # at handoff from about 40 to 20 degrees at the cost of the thumb (44 -> 57 degrees), with the
  # same grasp success in the simulated pipeline; raising the thumb's weight as well lowers it.
  w_rot_wrap: float | None = 2e-3
  eta_h: float = 0.08  # fingertip error [m] above which the posture field is active
  temp_h: float = 0.03
  posture_speed: float = 1.0  # [rad/s]
  w_posture: float = 0.002
  w_damp: float = 1e-4
  margin_object: float = 0.006  # epsilon_O [m]
  # Neighbouring objects (``ReachController.set_neighbours``): hand and wrist points are kept this far from them,
  # and grasp candidates with a contact covered by one keep this fraction of their score (not 0: in a pile
  # the reach may have to take a partly covered contact).
  margin_neighbour: float = 0.006  # [m]
  neighbour_block_score: float = 0.2
  neighbour_fingertips: bool = True  # False: the distal links of the grasp fingers may touch neighbours
  margin_ground: float = 0.010  # epsilon_Gamma [m]
  # The grasp fingers' two distal links against the support plane and the boxes (a bin's walls): None = the same
  # ``margin_ground``. 10 mm kept the fingertips from going down beside a 50 mm carton lying on a tote floor or
  # between it and a wall (they stopped 15-40 mm short of their contacts).
  margin_tip_ground: float | None = None
  # Static boxes the hand and wrist are kept clear of (the walls of a bin, other objects), each
  # ((cx, cy, cz), (hx, hy, hz)) axis-aligned in the robot base frame, or ((c), (h), R) with R the box's rotation
  # (3x3 or 9 values); kept ``margin_ground`` away like the support plane.
  boxes: tuple = ()
  margin_self: float = 0.004
  # Arm self-collision: wrist links and hand against the base column / upper arm, and the hand
  # against the forearm. (Without it the reach folded the arm through its own base.)
  margin_arm: float = 0.015
  margin_finger: float = 0.003  # between neighbouring fingers
  # The arm pairs are slowed down from further away and over a longer horizon than the object
  # (0.05 s): at 1.5 rad/s with the acceleration bound the arm needs about 0.1 s to stop, and a
  # constraint that only bites 50 ms ahead cannot be met.
  arm_dist_max: float = 0.20
  arm_horizon: float = 0.30
  # Arm joint limits used by the reach: the model's (UFactory) ranges shrunk by ``limit_margin``,
  # with joint 1 further restricted as on this rig (the existing deployment uses +-90 degrees to
  # keep the arm in front of the cameras).
  limit_margin: float = 0.05  # [rad]
  # The fingers stay this far inside their soft limits while reaching: on the robot a joint
  # commanded onto its limit leans on the end stop at full current.
  hand_limit_margin: float = 0.06  # [rad]
  joint1_range: float = 1.5708  # [rad]
  # Wrist joints 4 and 6 within +-wrist_range during the reach (None: their full +-2 pi). A grasp made with a wrist
  # wound near its limit leaves no room to turn the object afterwards (five-carton demo: joint 4 at -6.09 rad, the
  # carry hit the limit turning the carton and dropped it).
  wrist_range: float | None = None
  # Arm posture: a weak pull of the arm joints towards their configuration at the start of the
  # reach. Fingertip targets alone leave the arm's redundancy free, and the wrist joints (range
  # +-360 degrees) otherwise wind by 100-220 degrees into folded postures.
  w_arm_posture: float = 0.0  # off: 1e-3 cut the excursion from 105 to 75 deg but handoffs from 45 to 36 of 48
  arm_posture_gain: float = 1.0  # [1/s]
  # Wrist branch. Joint 5 has the range -97..180 degrees. From the palm-down start (joint 5 at
  # +18) the nearest way to point the fingers down bends it negative, ending around -50 with 45
  # degrees left; a pull towards ``j5_pref`` makes the reach use the positive side instead.
  contact_access: float = 0.012  # [m] a contact needs this much free space along its normal
  # [1/m] selection cost on the centre-of-mass distance while an anchor is set. Off: on the frying pan the
  # grasps nearer the pan (110-150 mm from the centre of mass) held 2 of 23 times, those further out 16 of 40.
  anchor_w_com: float = 0.0
  w_j5: float = 3e-3  # [m/rad]^2 (0: off)
  j5_pref: float = 1.2  # [rad]
  # Wrist winding. Joints 4 and 6 have +-360 degrees and nothing else stops the reach from
  # winding them: 36 % of 3280 reaches ended with joint 4 beyond 180 degrees, 21 % beyond 270
  # and 1.5 % within 10 degrees of the limit, from where the lift or the next reach has no room.
  # Beyond ``wrap_free`` the joint is pulled back towards the band.
  w_wrap: float = 3e-2  # [m/rad]^2 (0: off); with the band below joint 4 ended at 301 deg at most instead of 357, for 4 % more rollouts per handoff
  wrap_free: float = 4.4  # [rad]; 2.6 with a weight of 1e-2 kept joint 4 within 200 deg but cost 25 % more rollouts and drove joint 5 to its limit
  arm_acc_max: float = 15.0  # [rad/s^2] bound on the change of the commanded joint velocity
  hand_acc_max: float = 120.0
  dist_max: float = 0.08  # ignore pairs farther apart than this [m]
  arm_vel_max: float = 1.5  # [rad/s]
  hand_vel_max: float = 4.0
  # Handoff rule (Sec. III-A/B).
  handoff_tol: float = 0.020  # every fingertip within this distance [m]
  handoff_speed: float = 0.025  # ... while moving slower than this [m/s]
  fine_start: float = 0.140  # fine-adjustment timer runs while the largest error is below this
  fine_budget: float = 3.0  # [s]
  timeout_tol: float = 0.050  # at timeout: hand off if the largest error is below this
  handoff_pad_max: float = 1.22  # [rad] never hand off with a pad further than this off its normal
  # Scale only the desired linear fingertip field, using the nearest tip's standoff error.
  far_speed_scale: float = 1.0
  far_speed_near: float = 0.10  # [m] original speed up to this distance
  far_speed_full: float = 0.22  # [m] full multiplier beyond this distance

  neighbour_standoff: bool = False  # shorten individual pre-grasp offsets only in clutter
  pinch_standoff: float = 0.0  # blend nominal offsets toward the width-specific Wuji pad retreat
  thumb_pad_weight: float = 0.0  # tangential centring relative to the unit fingertip position cost
  wrist_flex_deg: float | None = None  # RB right_arm_5 soft preference during approach

  def __post_init__(self):
    if type(self.thumb_pad_weight) not in (float, int) or not 0 <= self.thumb_pad_weight <= 2:
      raise ValueError("thumb_pad_weight must be a number in [0, 2]")
    if type(self.pinch_standoff) not in (float, int) or not 0 <= self.pinch_standoff <= 1:
      raise ValueError("pinch_standoff must be a number in [0, 1]")
    if self.wrist_flex_deg is not None and (
        type(self.wrist_flex_deg) not in (float, int) or not 0 <= self.wrist_flex_deg <= 110):
      raise ValueError("wrist_flex_deg must be a number in [0, 110] degrees")
    if not isinstance(self.neighbour_standoff, bool):
      raise ValueError("neighbour_standoff must be a boolean")
    if not 1.0 <= self.far_speed_scale <= 1.5:
      raise ValueError("far_speed_scale must be finite and in [1, 1.5]")
    if not 0.0 <= self.far_speed_near < self.far_speed_full < np.inf:
      raise ValueError("far_speed distances must be finite with 0 <= far_speed_near < far_speed_full")


def _thumb_pad_cost(H, g, jac, delta, normal, weight):
  """Centre the pad in the tangent plane without prescribing penetration or retreat."""
  J = jac - np.outer(normal, normal @ jac)
  tangent = delta - normal * (normal @ delta)
  velocity = tangent * min(3., .06 / max(float(np.linalg.norm(tangent)), 1e-9))
  H += weight * (J.T @ J)
  g -= weight * (J.T @ velocity)


def _reach_wrist_cost(H, g, q, arm_joints, p):
  """Slow flexion near the preferred band, with a bounded return speed outside it."""
  if p.wrist_flex_deg is None:
    return
  if "right_arm_5" not in arm_joints:
    raise ValueError("wrist_flex_deg requires right_arm_5")
  j = arm_joints.index("right_arm_5")
  excess = abs(q[j]) - np.deg2rad(p.wrist_flex_deg)
  u = min(1., 1. + excess / np.deg2rad(12.))
  if u <= 0:
    return
  weight = 6. * p.w_damp * u * u * (3. - 2. * u)
  H[j, j] += weight
  g[j] += weight * np.copysign(min(.25, max(0., excess)), q[j])


@dataclass
class ReachStatus:
  target: ThreePointTarget | None
  tip_error: np.ndarray  # (3,) distance of each fingertip to its pre-grasp target [m]
  midpoint_error: float  # error of the weighted fingertip midpoint [m]
  tip_speed: float  # largest fingertip speed [m/s]
  fine_time: float
  converged: bool
  handoff: bool  # converged, or timed out within ``timeout_tol``
  reselect: bool  # timed out too far from the targets
  min_distance: float  # smallest robot-object / robot-ground distance [m]
  via_error: float | None = None  # largest fingertip distance to the offset goals while ``set_via_offset`` is active


def _speed(err: np.ndarray, v_const: float, delta: float) -> np.ndarray:
  """Eq. 5 of 2509.01044: constant speed far away, quadratic decay to zero at the target."""
  r = np.clip(err / delta, 0.0, 1.0)
  return v_const * (1.0 - (1.0 - r) ** 2)


def far_speed_factor(p: ReachParams, tip_error: np.ndarray, via_error: np.ndarray | None = None) -> float:
  """Smoothly boost the request only while all fingertips are far from both sets of goals."""
  if p.far_speed_scale == 1.0:
    return 1.0
  nearest = np.min(tip_error)
  if via_error is not None:
    nearest = np.minimum(nearest, np.min(via_error))
  if not np.isfinite(nearest) or nearest <= p.far_speed_near:
    return 1.0
  if nearest >= p.far_speed_full:
    return p.far_speed_scale
  t = float((nearest - p.far_speed_near) / (p.far_speed_full - p.far_speed_near))
  return 1.0 + (p.far_speed_scale - 1.0) * t * t * (3.0 - 2.0 * t)


def _gate(x: float, eta: float, temp: float) -> float:
  return 0.5 + 0.5 * np.tanh((x - eta) / temp)


def _box_distance(pts: np.ndarray, centre: np.ndarray, half: np.ndarray) -> tuple[float, np.ndarray, int]:
  """Signed distance of the closest of ``pts`` to an axis-aligned box, the outward normal there, and its index."""
  q = np.abs(pts - centre) - half
  outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
  d = outside + np.minimum(q.max(axis=1), 0.0)
  j = int(np.argmin(d))
  if outside[j] > 0.0:
    normal = pts[j] - np.clip(pts[j], centre - half, centre + half)
  else:
    k = int(np.argmax(q[j]))
    normal = np.zeros(3)
    normal[k] = np.sign(pts[j, k] - centre[k]) or 1.0
  return float(d[j]), normal / max(np.linalg.norm(normal), 1e-9), j


def _oriented_box_distance(pts: np.ndarray, box) -> tuple[float, np.ndarray, int]:
  """``_box_distance`` for a box ``(centre, half)`` (axis-aligned) or ``(centre, half, R)`` (R: 3x3 rotation, box
  frame -> base frame, or 9 values)."""
  centre, half = np.asarray(box[0], float), np.asarray(box[1], float)
  if len(box) < 3 or box[2] is None:
    return _box_distance(pts, centre, half)
  R = np.asarray(box[2], float).reshape(3, 3)
  d, n_local, j = _box_distance((pts - centre) @ R, np.zeros(3), half)
  return d, R @ n_local, j


def _bounding_sphere(pts: np.ndarray) -> tuple[np.ndarray, float]:
  c = pts.mean(axis=0)
  return c, float(np.sqrt(((pts - c) ** 2).sum(axis=1).max()))


def _oriented_box_rows(pts: np.ndarray, box, dist_max: float, k: int = 3, spacing: float = 0.04, sphere=None):
  """Up to ``k`` points of ``pts`` closer than ``dist_max`` to a box ``(centre, half[, R])``, at least ``spacing``
  apart, with their signed distances and outward normals: [(distance, normal, index), ...], closest first.

  One row per point set and box (the closest point only) let a long link turn about it and swing another part
  through a board's edge; a few spread-out rows hold the whole link. A bounding-sphere test skips boxes that are
  far away."""
  centre, half = np.asarray(box[0], float), np.asarray(box[1], float)
  R = None if len(box) < 3 or box[2] is None else np.asarray(box[2], float).reshape(3, 3)
  c, rad = sphere if sphere is not None else _bounding_sphere(pts)
  lc = (c - centre) if R is None else (c - centre) @ R
  if np.linalg.norm(np.maximum(np.abs(lc) - half, 0.0)) - rad > dist_max:
    return []
  local = (pts - centre) if R is None else (pts - centre) @ R
  q = np.abs(local) - half
  outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
  d = outside + np.minimum(q.max(axis=1), 0.0)
  out = []
  for j in np.argsort(d):
    if d[j] >= dist_max or len(out) >= k:
      break
    if any(np.linalg.norm(pts[j] - pts[o[2]]) < spacing for o in out):
      continue
    if outside[j] > 0.0:
      n = local[j] - np.clip(local[j], -half, half)
    else:
      a = int(np.argmax(q[j]))
      n = np.zeros(3)
      n[a] = np.sign(local[j, a]) or 1.0
    n = n / max(np.linalg.norm(n), 1e-9)
    out.append((float(d[j]), n if R is None else R @ n, int(j)))
  return out


def _inside_planes(points, A, b):
  """Classify probes against one hull. Bound temporary work for highly tessellated meshes."""
  if len(points) * len(A) <= 262144 or os.getenv("TPG_FULL_HULL_PLANES") != "1":
    return np.all(points @ A.T <= b, axis=1)
  # Each block intersects the preceding half-spaces. A rejected point cannot
  # become valid again. Keep at most 2 MiB of float64 products at a time.
  inside = np.ones(len(points), dtype=bool)
  for first in range(0, len(A), 256):
    planes = A[first:first + 256]
    indices = np.flatnonzero(inside)
    if not len(indices):
      break
    for start in range(0, len(indices), 1024):
      subset = indices[start:start + 1024]
      inside[subset] = np.all(points[subset] @ planes.T <= b[first:first + 256], axis=1)
  return inside


def _object_collision_cloud(asset, heatmap, bridge_dist: float = 0.008):
  """Points with outward normals covering the object, and the half-spaces of its convex parts.

  The parts are the CoACD hulls the simulator collides with. They add two things to the scanned
  surface: a reliable sign for the distance (the nearest surface normal is wrong around a hollow
  or open scan), and the places where a hull bridges a concavity (a jug's handle loop), which
  the hand cannot enter in simulation.
  """
  import trimesh

  paths = list(getattr(asset, "collision_paths", []))
  points, normals, hulls = [], [], []
  for path in paths:
    hull = trimesh.load(path, process=False, force="mesh").convex_hull
    count = int(np.clip(hull.area / 0.005**2, 50, 3000))
    pts, faces = trimesh.sample.sample_surface(hull, count, seed=0)
    points.append(np.asarray(pts))
    normals.append(hull.face_normals[faces])
    if os.getenv("TPG_FULL_HULL_PLANES") == "1":
      # trimesh facets describe only *groups* of coplanar triangles. A
      # triangular face with no coplanar neighbour still bounds the solid.
      # Drop exact duplicates only, preserving even very shallow bevels.
      A = hull.face_normals
      b = np.sum(A * hull.triangles_center, axis=1)
      planes = np.unique(np.column_stack((A, b)), axis=0)
      hulls.append((planes[:, :3].copy(), planes[:, 3].copy()))
    else:
      eq = hull.facets_normal, hull.facets_origin
      A = np.asarray(eq[0]) if len(eq[0]) else hull.face_normals
      o = np.asarray(eq[1]) if len(eq[0]) else hull.triangles_center
      hulls.append((A, np.sum(A * o, axis=1)))
  surface, surface_normals = np.asarray(heatmap.thumb), np.asarray(heatmap.thumb_normal)
  if not hulls:
    return surface, surface_normals, []
  # Hull samples are kept only where a hull bridges a concavity (far from the scanned surface);
  # elsewhere the surface itself is the tighter and more accurate boundary for the fingertips.
  points, normals = np.vstack(points), np.vstack(normals)
  bridge = cKDTree(surface).query(points)[0] > bridge_dist
  return np.vstack([surface, points[bridge]]), np.vstack([surface_normals, normals[bridge]]), hulls


_QP_FRESH = os.environ.get("TPG_QP_FRESH") == "1"


def _hold_ticks(p) -> int:
  """Ticks per QP solve: round(1 / (qp_rate dt)), at least 1."""
  rate = float(os.environ.get("TPG_QP_RATE", p.qp_rate))
  return max(1, int(round(1.0 / (rate * p.dt))))  # set up OSQP from scratch every tick (no warm start), for comparison


class WarmQP:
  """An OSQP problem kept from tick to tick: min x'Hx + 2g'x s.t. lo <= [I; A] x <= hi over ``n`` variables.

  P (upper triangle) and the constraint matrix are stored with a fixed dense pattern, so each tick only updates
  their values and OSQP starts from the last tick's primal and dual solution (warm start) instead of being set up
  from scratch. The number of distance rows changes from tick to tick: the rows are padded (zero rows, free
  bounds) up to a capacity that doubles when exceeded (one new setup then)."""

  SETTINGS = dict(verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=2000, polishing=False, warm_starting=True)

  def __init__(self, n: int, rows: int = 64):
    self.n, self.cap, self.solver = n, rows, None
    rr, cc = np.triu_indices(n)
    order = np.lexsort((rr, cc))  # CSC: column by column, rows ascending
    self._p_rows, self._p_cols = rr[order], cc[order]
    self._p_indptr = np.concatenate([[0], np.cumsum(np.bincount(self._p_cols, minlength=n))])

  def _A_pattern(self, m: int):
    indices = np.tile(np.arange(m), self.n)
    indptr = np.arange(0, m * self.n + 1, m)
    return indices, indptr

  def solve(self, H: np.ndarray, g: np.ndarray, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """``rows`` (k, n) below the identity; ``lo`` / ``hi`` (n + k). Returns OSQP's result and a re-solve function
    taking new (lo, hi), for the caller's fallback with relaxed bounds. ``TPG_QP_SOLVER=daqp`` (opt-in) tries a
    dense solver first, with this OSQP path as its fallback (``tpg.reach.dense_qp``)."""
    if os.environ.get("TPG_QP_SOLVER", "osqp").strip().lower() not in ("", "osqp"):
      from tpg.reach.dense_qp import dense_solve

      return dense_solve(self, H, g, rows, lo, hi)
    return self._solve_osqp(H, g, rows, lo, hi)

  def _solve_osqp(self, H: np.ndarray, g: np.ndarray, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    n, k = self.n, len(rows)
    if k > self.cap or self.solver is None or _QP_FRESH:
      while k > self.cap:
        self.cap *= 2
      self.solver = None
    m = n + self.cap
    A = np.zeros((m, n))
    A[:n] = np.eye(n)
    if k:
      A[n : n + k] = rows
    l_full = np.full(m, -np.inf)
    u_full = np.full(m, np.inf)
    l_full[: n + k], u_full[: n + k] = lo, hi
    Px = (2.0 * H)[self._p_rows, self._p_cols]
    Ax = A.T.ravel()  # column-major, the dense pattern's order
    if self.solver is None:
      indices, indptr = self._A_pattern(m)
      # (explicit zeros are kept: OSQP takes a CSC matrix's arrays as they are)
      P_csc = sparse.csc_matrix((Px, self._p_rows, self._p_indptr), shape=(n, n))
      A_csc = sparse.csc_matrix((Ax, indices, indptr), shape=(m, n))
      self.solver = osqp.OSQP()
      self.solver.setup(P=P_csc, q=2.0 * g, A=A_csc, l=l_full, u=u_full, **self.SETTINGS)
    else:
      self.solver.update(Px=Px, Ax=Ax, q=2.0 * g, l=l_full, u=u_full)
    res = self.solver.solve()

    def resolve(lo2, hi2):
      l_full[: n + k], u_full[: n + k] = lo2, hi2
      self.solver.update(l=l_full, u=u_full)
      return self.solver.solve()

    return res, resolve


class BoxArray:
  """The static boxes of a scene as arrays, for a vectorised broadphase: which boxes a bounding sphere can be
  within ``dist_max`` of (the test ``_oriented_box_rows`` applies to one box, applied to all at once). With 223
  scene boxes the per-box Python loop was two thirds of a control tick."""

  def __init__(self, boxes):
    self.n = len(boxes)
    self.centre = np.array([np.asarray(b[0], float) for b in boxes]).reshape(-1, 3)
    self.half = np.array([np.asarray(b[1], float) for b in boxes]).reshape(-1, 3)
    self.R = np.array([np.eye(3) if len(b) < 3 or b[2] is None else np.asarray(b[2], float).reshape(3, 3) for b in boxes]).reshape(-1, 3, 3)

  def near(self, c: np.ndarray, rad: float, dist_max: float) -> np.ndarray:
    """Indices of the boxes whose surface is within ``dist_max`` of the sphere (centre ``c``, radius ``rad``)."""
    if self.n == 0:
      return np.zeros(0, int)
    lc = np.einsum("ni,nij->nj", c - self.centre, self.R)
    gap = np.linalg.norm(np.maximum(np.abs(lc) - self.half, 0.0), axis=1) - rad
    return np.nonzero(gap <= dist_max)[0]


def _box_array(cache: dict, boxes) -> BoxArray:
  """``BoxArray`` of ``boxes``, rebuilt when the list object or its length changes (boxes are appended to and
  replaced, never edited in place)."""
  key = (id(boxes), len(boxes))
  if cache.get("key") != key:
    cache["key"], cache["arr"] = key, BoxArray([(b.centre, b.half, b.rot) if hasattr(b, "centre") else b[:3] for b in boxes])
  return cache["arr"]


QP_BACKENDS = ("legacy", "fast", "bvh", "esdf")


def qp_backend() -> str:
  """Box-geometry backend of the QPs (``TPG_QP_BACKEND``): ``legacy`` (default: ``BoxArray`` + ``_oriented_box_rows``)
  or a ``tpg.reach.geometry.Scene`` backend (``fast``, ``bvh``, ``esdf``)."""
  b = os.environ.get("TPG_QP_BACKEND", "legacy").strip().lower() or "legacy"
  if b not in QP_BACKENDS:
    raise ValueError(f"TPG_QP_BACKEND={b!r}: expected one of {QP_BACKENDS}")
  return b


def qp_reduce() -> bool:
  """``TPG_QP_REDUCE=1``: solve with the tightest box rows only and verify against all (``tpg.reach.qp_reduce``)."""
  return os.environ.get("TPG_QP_REDUCE", "0").strip() not in ("", "0", "false", "False")


def _box_scene(cache: dict, boxes, backend: str):
  """``tpg.reach.geometry.Scene`` of ``boxes``, rebuilt when the list object, its length or the backend changes.
  The cache keeps a reference to the list, so its id cannot be reused by another list while cached."""
  ref = cache.get("scene_ref")
  if ref is not boxes or cache.get("scene_len") != len(boxes) or cache.get("scene_backend") != backend:
    from tpg.reach.geometry import Scene  # lazy: only the non-legacy backends need it

    cache["scene"] = Scene(list(boxes), backend)
    cache["scene_ref"], cache["scene_len"], cache["scene_backend"] = boxes, len(boxes), backend
  return cache["scene"]


def _cloud_distance(local: np.ndarray, points: np.ndarray, normals: np.ndarray, tree, hulls,
                    bound: float = np.inf) -> tuple[int | None, float, np.ndarray | None]:
  """Closest of ``local`` (points in the cloud's frame) to an object cloud: its index, the signed distance
  (negative inside) and the outward direction there, in the cloud's frame.

  Inside means behind the nearest surface point and within a convex part. The second test matters for open
  scans, where the nearest normal alone reads points far above an open end as deep inside.

  ``bound``: points farther than this from every cloud point are not searched (the KD-tree query stops early);
  if none is closer, returns ``(None, inf, None)``."""
  dist, idx = tree.query(local, distance_upper_bound=bound)
  i = int(np.argmin(dist))
  if not np.isfinite(dist[i]):
    return None, np.inf, None
  return _cloud_contact(local, points, normals, hulls, i, idx[i], dist[i])


def _cloud_contact(local, points, normals, hulls, i, j, distance):
  """Sign and outward normal for the closest pair, shared by scipy and native search."""
  delta = local[i] - points[j]
  outside = delta @ normals[j] >= 0.0
  if not outside and hulls:
    outside = not any(np.all(A @ local[i] <= b) for A, b in hulls)
  normal = delta / max(distance, 1e-9) if outside else normals[j]
  return i, float(distance if outside else -distance), normal


def _neighbour_standoff(target, neighbours):
  """Sweep a fingertip proxy outwards to the nominal pre-grasp pose.

  The 11 mm radius approximates the widest Wuji pad offset (10.5 mm)
  plus 0.5 mm. This is a goal preference, not a collision guarantee.
  """
  offsets = np.array([THUMB_STANDOFF, WRAP_STANDOFF, WRAP_STANDOFF])
  radius, minimum = .011, .006
  for nb in neighbours:
    local = (target.points - nb["t"]) @ nb["R"]
    directions = target.normals @ nb["R"]
    mid = local + .5 * offsets[:, None] * directions
    # All samples that could touch the swept sphere are inside this ball.
    nearby = nb["tree"].query_ball_point(mid, .5 * offsets + radius)
    for i, indices in enumerate(nearby):
      if offsets[i] <= minimum:
        continue
      # A subset of legacy hull planes can describe an unbounded region.
      tree = nb["tree"]
      if (nb["hulls"] and np.all(local[i] >= tree.mins) and np.all(local[i] <= tree.maxes)
          and any(np.all(A @ local[i] <= b) for A, b in nb["hulls"])):
        offsets[i] = minimum
        continue
      if not indices:
        continue
      delta = nb["points"][indices] - local[i]
      axial = delta @ directions[i]
      perpendicular_sq = np.einsum("ij,ij->i", delta, delta) - axial**2
      hit = perpendicular_sq <= radius**2
      half = np.sqrt(radius**2 - perpendicular_sq[hit])
      ahead = axial[hit] + half >= 0
      entry = (axial[hit] - half)[ahead].min(initial=offsets[i])
      offsets[i] = max(minimum, entry)
  return offsets


_NEIGHBOUR_CLOUDS: dict[tuple, tuple] = {}


def _neighbour_cloud(asset):
  """Cache per asset directory or independent in-memory geometry, and plane mode."""
  source = asset.dir if hasattr(asset, "dir") else runtime_key(asset)
  key = (source, os.getenv("TPG_FULL_HULL_PLANES") == "1")
  if key not in _NEIGHBOUR_CLOUDS:
    hm = for_asset(asset)
    pts, nrm, hulls = _object_collision_cloud(asset, hm)
    if len(_NEIGHBOUR_CLOUDS) >= 64:
      _NEIGHBOUR_CLOUDS.pop(next(iter(_NEIGHBOUR_CLOUDS)))
    _NEIGHBOUR_CLOUDS[key] = (pts, nrm, hulls, cKDTree(pts))
  return _NEIGHBOUR_CLOUDS[key]


def _probe_coverage(local, nb, radius):
  """Exact access probe test. Reject only if both the hull and distance tests are impossible."""
  tree = nb["tree"]
  if not nb["hulls"]:
    # Without hulls even a remote probe can be behind its nearest normal.
    dist, idx = tree.query(local)
    return (np.einsum("ij,ij->i", local - nb["points"][idx], nb["normals"][idx]) < 0) | (dist < radius)

  # Plane lists can describe open polyhedra. A mesh AABB is safe for the
  # distance test alone, not for the sign test. Use actual half-spaces to
  # cheaply reject most probes before evaluating all the planes.
  inside = np.zeros(len(local), dtype=bool)
  for A, b in nb["hulls"]:
    if len(A) <= 12:
      inside |= _inside_planes(local, A, b)
      continue
    extrema = np.r_[A.argmax(axis=0), A.argmin(axis=0)]
    outer = np.all(local @ A[extrema].T <= b[extrema] + 1e-10, axis=1)
    cand = np.flatnonzero(outer & ~inside)
    if len(cand):
      # Keep a single point on the matrix-matrix path near a boundary.
      if len(cand) == 1 and len(local) > 1:
        cand = np.repeat(cand, 2)
      inside[cand] = _inside_planes(local[cand], A, b)
  near = np.all((local >= tree.mins - radius - 1e-10) & (local <= tree.maxes + radius + 1e-10), axis=1)
  ids = np.flatnonzero(inside | near)
  if len(ids):
    dist, idx = tree.query(local[ids])
    behind = np.einsum("ij,ij->i", local[ids] - nb["points"][idx], nb["normals"][idx]) < 0
    inside[ids] = (inside[ids] & behind) | (dist < radius)
  return inside


class ReachController:
  """Reactive reaching for one object. The model holds the robot, a ground plane and the
  object; the caller supplies the tracked object pose every tick."""

  def __init__(self, asset: ObjectAsset | MeshTarget, heatmap: Heatmap, params: ReachParams | None = None):
    self.p = params or ReachParams()
    if self.p.pinch_standoff:
      from tpg.select import pinch

      if not pinch.CACHE.is_file():
        raise FileNotFoundError(f"pinch_standoff requires precomputed templates at {pinch.CACHE}")
      self._pinch = pinch.library()
    self.heatmap = heatmap
    # The reach QP uses the posed surface cloud for object constraints. A mesh
    # from an external backend has no MuJoCo body or offline convex parts.
    self._has_object_body = not isinstance(asset, MeshTarget)
    self.model = scene.build_scene(asset if self._has_object_body else None).compile()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.robot_spec = scene.selected_robot()
    self.arm_joints = self.robot_spec.arm_joints if self.robot_spec else rw.ARM_JOINTS
    self.n_arm = len(self.arm_joints)
    names = self.arm_joints + rw.GRASP_JOINTS
    self.qadr = rw.joint_qpos_adr(m, names)
    self.dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.n = len(names)
    self.tips = [m.site(s).id for s in rw.GRASP_TIP_SITES]
    if self.p.thumb_pad_weight:
      self.thumb_pad = m.site(rw.GRASP_PAD_SITES[0]).id
    self.palm = m.site(rw.PALM_SITE).id

    lo, hi = rw.hand_soft_limits()
    arm_range = np.array([m.joint(j).range for j in self.arm_joints])
    arm_lo, arm_hi = arm_range[:, 0] + self.p.limit_margin, arm_range[:, 1] - self.p.limit_margin
    if self.robot_spec is None:
      arm_lo[0], arm_hi[0] = max(arm_lo[0], -self.p.joint1_range), min(arm_hi[0], self.p.joint1_range)
    if self.robot_spec is None and self.p.wrist_range is not None:
      for j in (3, 5):
        arm_lo[j], arm_hi[j] = max(arm_lo[j], -self.p.wrist_range), min(arm_hi[j], self.p.wrist_range)
    hand_lo, hand_hi = lo[:12] + self.p.hand_limit_margin, hi[:12] - self.p.hand_limit_margin
    nominal = scene.nominal_hand_pose()[:12]
    hand_lo, hand_hi = np.minimum(hand_lo, nominal), np.maximum(hand_hi, nominal)  # never exclude the open posture
    self.q_min = np.concatenate([arm_lo, hand_lo])
    self.q_max = np.concatenate([arm_hi, hand_hi])
    self.a_max = np.concatenate([np.full(self.n_arm, self.p.arm_acc_max), np.full(12, self.p.hand_acc_max)])
    self._qdot_prev = np.zeros(self.n)
    self._q_arm_ref = None
    self._box_cache = {}
    self._qp = None
    self._held = None
    self.qp_backend = qp_backend()  # read once; the attributes may be changed afterwards
    self.qp_reduce = qp_reduce()
    self._rqp = None  # ReducedQP (TPG_QP_REDUCE)
    self.last_solve = (False, "not solved", 0)
    self.via_offset = None  # (3,) base frame [m]: set_via_offset
    self.v_max = np.concatenate([np.full(self.n_arm, self.p.arm_vel_max), np.full(12, self.p.hand_vel_max)])
    self.q_hand_nominal = scene.nominal_hand_pose()

    # Collision model, as in 2509.01044: the robot is a set of points with radii (sampled on
    # the capsule axes and on the collision meshes), the object is its surface point cloud with
    # normals, queried through a KD-tree. (mj_geomDistance was tried first and returns wrong
    # distances for some mesh pairs.)
    hand = [g for g in range(m.ngeom) if m.geom(g).name.startswith("right_") and m.geom(g).name.endswith("_col")]
    self.hand_points = [self._geom_points(g) for g in hand]  # (body, local points, radius)
    tip = {f: self._geom_points(m.geom(f"right_finger{f}_link4_col").id) for f in rw.GRASP_FINGERS}
    self.self_pairs = [(tip[1], tip[2]), (tip[1], tip[3])]
    self._torso_pairs = []
    if self.robot_spec:
      from tpg.robot.rby1_collision import collision_sets, torso_mesh_pairs

      if "torso_4" in self.arm_joints:
        self._torso_pairs = torso_mesh_pairs(m)

      self.arm_points, self.upper_arm_points, self.arm_pairs = collision_sets(m, self.hand_points)
    else:
      link = {i: self._geom_points(m.geom(f"link{i}_collision").id) for i in range(1, 7)}
      link[0] = self._geom_points(m.geom("link_base_collision").id)
      # The upper arm and elbow against the scene boxes only (shelf boards above the slot): without them the upper
      # arm swung through the board above in the five-carton demo.
      self.upper_arm_points = [link[2], link[3]]
      # (obstacle entries, moving entries): each moving geom is kept clear of the obstacle set.
      self.arm_pairs = [
        ([link[0], link[1], link[2]], [link[5], link[6], *self.hand_points], None),
        ([link[3], link[4]], list(self.hand_points), None),
      ]
      self.arm_points = [link[i] for i in (4, 5, 6)]
    # Neighbouring fingers. On the robot the middle finger was driven sideways into the curled
    # ring finger during a reach (its abduction motor at the current limit); the index and
    # middle fingers can meet the same way.
    def finger(f, links=(2, 3, 4)):
      return [self._geom_points(m.geom(f"right_finger{f}_link{k}_col").id) for k in links]

    self.arm_pairs += [
      (finger(4), finger(3), p_finger := (self.p.margin_finger, 0.03, self.p.horizon)),
      (finger(3), finger(2), p_finger),
    ]
    if self.robot_spec:
      # Lateral approach to the tote sweeps the thumb under the palm.
      palm = self._geom_points(m.geom("right_palm_col").id)
      self.arm_pairs += [
        ([palm], finger(1, (3, 4)), (0.002, 0.015, self.p.horizon)),
        (finger(2, (3,)) + finger(3, (3,)), finger(1, (4,)), p_finger),
      ]
    self.object_points, self.object_normals, self.object_hulls = _object_collision_cloud(asset, heatmap)
    self.object_tree = cKDTree(self.object_points)
    self._cloud_cache = {}
    self._object_sphere = _bounding_sphere(self.object_points)  # (object frame)
    # Candidates with a contact under a convex part (inside a handle loop the hull fills): the
    # fingertip cannot get there in simulation, and reaching for it pushes the object over.
    self._open = np.ones(len(heatmap.thumb), dtype=bool)
    off = self.p.contact_access
    probes = [heatmap.thumb + off * heatmap.thumb_normal] + [heatmap.wrap[:, k] + off * heatmap.wrap_normal[:, k] for k in range(2)]
    for A, b in self.object_hulls:
      for pts in probes:
        self._open &= ~_inside_planes(pts, A, b)

    self._open_object = self._open.copy()  # access from the object's own shape only
    self._access = np.ones(len(heatmap.thumb))  # score factor from neighbours (set_neighbours)
    self.covered = np.zeros(len(heatmap.thumb), dtype=bool)  # candidates whose contacts a neighbour covers
    self.neighbours: list[dict] = []
    self._standoffs = {}
    self.anchor_object = None
    self._anchor_sigma = None

    self._prev_index: int | None = None
    self._via_index: int | None = None
    self._via_done = False
    self._fine_time = 0.0
    self._scores = heatmap.score * self._open
    self.reach_dir_object = np.array([0.0, 0.0, 1.0])
    self.select_params = SelectParams()

  # -- configuration ---------------------------------------------------------------------------
  def tightest_rows(self, k: int = 3) -> list[str]:
    """The ``k`` collision rows with the least slack (distance minus margin) at the last step, for logs."""
    labels, d, m = getattr(self, "_last_rows", ([], [], []))
    order = np.argsort(np.array(d) - np.array(m))[:k] if d else []
    return [f"{labels[i]} {1e3 * (d[i] - m[i]):.0f} mm" for i in order]

  def set_anchor(self, anchor_object: np.ndarray | None, sigma: float | None = None) -> None:
    """Steer the heatmap towards an anchor (object frame); ``None`` restores the default."""
    self.anchor_object = None if anchor_object is None else np.asarray(anchor_object, float).copy()
    self._anchor_sigma = sigma
    self._scores = self.heatmap.score if anchor_object is None else self.heatmap.steered(anchor_object, sigma)
    self._scores = self._scores * self._open * self._access
    self.anchor_w_com = 0.0 if anchor_object is None else self.p.anchor_w_com
    self.select_params = replace(self.select_params, w_com=self.anchor_w_com)
    self._prev_index = None

  def set_neighbours(self, items, T_object: np.ndarray | None = None) -> None:
    """Other objects near the target, each ``(asset, T)`` (pose in the base frame, held fixed): the hand and the
    wrist are kept ``margin_neighbour`` clear of them, and with ``T_object`` (the target's pose) grasp candidates
    whose contacts they cover (a contact's access probe inside a neighbour) keep ``neighbour_block_score`` of
    their score. An empty list restores the single-object behaviour."""
    self.neighbours = []
    self._standoffs = {}
    for asset, T in items:
      pts, nrm, hulls, tree = _neighbour_cloud(asset)
      R_nb, t_nb = np.asarray(T, float)[:3, :3].copy(), np.asarray(T, float)[:3, 3].copy()
      c_nb, r_nb = _bounding_sphere(pts)
      self.neighbours.append(dict(name=asset.name, points=pts, normals=nrm, hulls=hulls, tree=tree, R=R_nb, t=t_nb,
                                  sphere=(R_nb @ c_nb + t_nb, r_nb)))
    self._access = np.ones(len(self.heatmap.thumb))
    self.covered = np.zeros(len(self.heatmap.thumb), dtype=bool)
    if T_object is not None and self.neighbours:
      h, off = self.heatmap, self.p.contact_access
      probes = [h.thumb + off * h.thumb_normal] + [h.wrap[:, k] + off * h.wrap_normal[:, k] for k in range(2)]
      covered = np.zeros(len(h.thumb), dtype=bool)
      fast = os.getenv("TPG_FAST_ACCESS") == "1"
      world = [pts @ T_object[:3, :3].T + T_object[:3, 3] for pts in probes]
      for nb in self.neighbours:
        for w in world:
          local = (w - nb["t"]) @ nb["R"]
          if fast:
            covered |= _probe_coverage(local, nb, 0.5 * off)
            continue
          dist, idx = nb["tree"].query(local)
          inside = np.einsum("ij,ij->i", local - nb["points"][idx], nb["normals"][idx]) < 0.0
          if nb["hulls"]:
            in_hull = np.zeros(len(local), dtype=bool)
            for A, b in nb["hulls"]:
              in_hull |= _inside_planes(local, A, b)
            inside &= in_hull
          covered |= inside | (dist < 0.5 * off)
      self.covered = covered
      self._access = np.where(covered, self.p.neighbour_block_score, 1.0)
    base = self.heatmap.score if self.anchor_object is None else self.heatmap.steered(self.anchor_object, self._anchor_sigma)
    self._scores = base * self._open * self._access
    self._prev_index = None

  def exclude(self, index: int, radius: float = 0.03) -> None:
    """Rule out the candidates around one that could not be reached (same side of the object,
    thumb contact within ``radius``), so that a reselection picks a different grasp."""
    h = self.heatmap
    near = (np.linalg.norm(h.thumb - h.thumb[index], axis=1) < radius) & (h.axis @ h.axis[index] > 0.5)
    self._scores = np.where(near, 0.0, self._scores)

  def reset(self) -> None:
    self._standoffs = {}
    self._prev_index = None
    self._via_index, self._via_done = None, False
    self._fine_time = 0.0
    self._qdot_prev = np.zeros(self.n)
    self._q_arm_ref = None
    self._box_cache = {}
    self._qp = None  # WarmQP, made at the first solve (its OSQP state is the warm start)
    self._rqp = None
    self._held = None  # [ticks held, qdot, status] of the last solve (qp_rate)
    self.via_offset = None

  def set_via_offset(self, offset) -> None:
    """Track the selected target's fingertip goals plus ``offset`` (3,) [m, robot base axes] instead of the goals
    themselves; ``None`` resumes the goals. While an offset is set the status never hands off or asks for a
    reselection (``ReachStatus.via_error`` is the largest fingertip distance to the offset goals) and the default
    via point (``via_dist`` back along the reach direction) is skipped: after the offset is cleared the fingertips
    go straight to their goals, unless the target changes. The held command (``qp_rate``) is dropped, so the next
    ``step`` solves. ``reset`` clears the offset."""
    if offset is None:
      if self.via_offset is not None:
        self._via_done = True
      self.via_offset = None
    else:
      off = np.asarray(offset, float).reshape(3)
      if not np.all(np.isfinite(off)):
        raise ValueError("via offset must be finite")
      self.via_offset = off.copy()
    self._fine_time = 0.0
    self._held = None

  def qp_stats(self) -> dict:
    """Counters of the reduced QP (``TPG_QP_REDUCE``): solves, retries, rows_added, fallbacks, fail_closed, ...;
    empty on the legacy path."""
    return dict(self._rqp.stats) if self._rqp is not None else {}

  # -- kinematics --------------------------------------------------------------------------------
  def _set_state(self, q: np.ndarray, T_object: np.ndarray) -> None:
    self.data.qpos[self.hand_adr] = self.q_hand_nominal
    self.data.qpos[self.qadr] = q
    if self._has_object_body:
      scene.set_object_pose(self.model, self.data, T_object)
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

  def _standoff(self, target, rotation):
    offsets = np.array([THUMB_STANDOFF, WRAP_STANDOFF, WRAP_STANDOFF])
    if self.p.pinch_standoff:
      # Training selects the open hand by thumb-to-wrap midpoint distance.
      # Use its pad retreat as a length prior along the individual contact
      # normals, not as an IK pose. Preserve any tighter obstacle cap.
      width = np.linalg.norm((target.points[1] + target.points[2]) * .5 - target.points[0])
      k = self._pinch.lookup(width)
      if k is not None:
        offsets += self.p.pinch_standoff * np.minimum(0., self._pinch.scale[k] - offsets)
    if not self.p.neighbour_standoff or not self.neighbours:
      return offsets
    # A candidate's two wrap contacts may swap index/middle assignments.
    # Cache in split-axis order so the offset follows the physical contact.
    split = np.cross(rotation @ self.reach_dir_object, target.axis)
    swapped = split @ (target.points[1] - target.points[2]) < 0
    if target.index not in self._standoffs:
      cap = _neighbour_standoff(target, self.neighbours)
      self._standoffs[target.index] = cap[[0, 2, 1]] if swapped else cap
    cap = self._standoffs[target.index]
    return np.minimum(offsets, cap[[0, 2, 1]] if swapped else cap)

  def tip_positions(self) -> np.ndarray:
    return np.stack([self.data.site_xpos[s] for s in self.tips])

  def _point_jac(self, point: np.ndarray, body: int) -> np.ndarray:
    jacp = np.zeros((3, self.model.nv))
    mujoco.mj_jac(self.model, self.data, jacp, None, point, body)
    return jacp[:, self.dof]

  def _geom_points(self, geom: int) -> tuple[int, np.ndarray, float]:
    """Sample a collision geom as points (in its body frame) with a common radius."""
    m = self.model
    kind, size = m.geom_type[geom], m.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      pts = np.zeros((5, 3))
      pts[:, 2] = np.linspace(-size[1], size[1], 5)
      radius = float(size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
      mesh = m.geom_dataid[geom]
      verts = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
      # MuJoCo collides the convex hull of a mesh geom. Cover that hull with spheres: points
      # spaced 0.6 radius apart on its surface, moved one radius inwards. (A subsample of the
      # mesh vertices with zero radius was used before; it left gaps of up to 12 mm on the
      # fingertips and 28 mm on the palm, through which the hand touched the object while the
      # constraint still read a 6 mm clearance.)
      import trimesh

      hull = trimesh.Trimesh(np.array(verts, dtype=float), process=False).convex_hull
      radius = float(np.clip(0.2 * hull.extents.min(), 0.003, 0.012))
      count = int(np.clip(6.0 * hull.area / radius**2, 100, 4000))
      import logging

      logging.getLogger("trimesh").setLevel(logging.ERROR)  # rejection sampling warns that it keeps fewer points
      surf, faces = trimesh.sample.sample_surface_even(hull, count, radius=0.6 * radius, seed=0)
      pts = np.asarray(surf) - radius * hull.face_normals[faces]
    else:
      raise ValueError(f"unsupported collision geom type on {m.geom(geom).name}")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[geom])
    return int(m.geom_bodyid[geom]), pts @ R.reshape(3, 3).T + m.geom_pos[geom], radius

  def _world_points(self, entry) -> tuple[int, np.ndarray, float]:
    body, local, radius = entry
    R = self.data.xmat[body].reshape(3, 3)
    return body, local @ R.T + self.data.xpos[body], radius

  # Non-legacy backends: build a body's box rows from one mj_jac call (``_add_box_rows``); False: one per row.
  _batch_box_rows = True

  def _add_box_rows(self, body, pts, radius, margin, tip, hits, rows, dists, margins) -> None:
    """The box rows of one point set (``hits`` of ``Scene.query``), appended as ``add`` in ``_distance_rows``
    would (same order, labels, groups, keys, distances and margins); the Jacobian rows come from one ``mj_jac``
    call for the body (``tpg.reach.box_jacobian``) instead of one per row."""
    p = self.p
    if not len(hits):
      return
    if isinstance(hits, np.ndarray):
      # Fast path: use native hit columns directly instead of constructing
      # (box, distance, normal, point) tuples and immediately unpacking them.
      keep = hits
      if (hits[:, 2] - radius >= p.dist_max).any():
        keep = hits[hits[:, 2] - radius < p.dist_max]
      indices = keep[:, 0].astype(int).tolist()
      points = pts[keep[:, 1].astype(int)]
      normals = keep[:, 3:].copy()
      dists.extend((keep[:, 2] - radius).tolist())
    else:
      keep = [h for h in hits if h[1] - radius < p.dist_max]
      indices = [h[0] for h in keep]
      points = pts[[h[3] for h in keep]]
      normals = np.array([h[2] for h in keep], float)
      dists.extend(float(h[1] - radius) for h in keep)
    if not indices:
      return
    labels = self._box_cache.setdefault("labels", {})
    names = self._box_cache.setdefault("names", {})
    name = names.get(body)
    if name is None:
      name = names[body] = self.model.body(body).name
    a = normal_rows(self.model, self.data, body, points, normals, self.dof) * (p.horizon / p.horizon)
    rows.extend(a)
    group = int(body)
    self._row_group.extend([group] * len(indices))
    for k in indices:
      lk = labels.get((body, k))
      if lk is None:
        lk = labels[(body, k)] = (f"{name} vs box {k}", (group, int(k)))
      box = p.boxes[k]  # (centre, half[, R[, margin]]): a box's own margin, if any, except at the fingertips
      self.row_labels.append(lk[0])
      self._row_key.append(lk[1])
      margins.append(box[3] if len(box) > 3 and box[3] is not None and not tip else margin)

  def _distance_rows(self, T_object: np.ndarray) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Linearised distance constraints: rows a, distances d and margins eps with
    d + a . qdot * H >= eps. One row per robot geom and obstacle (its closest point)."""
    p = self.p
    rows, dists, margins = [], [], []
    self.row_labels = []  # what each row keeps apart (for diagnosis: ``closest_rows``)
    R_obj, t_obj = T_object[:3, :3], T_object[:3, 3]
    body_name = self.model.body
    # Each point set's world points and bounding sphere, once per tick (the loops below visit a set up to four times).
    legacy = self.qp_backend == "legacy"
    robot = None
    if not legacy:
      from importlib import import_module

      geometry = import_module("tpg.reach.geometry")
      if hasattr(geometry, "robot_geometry"):
        robot = geometry.robot_geometry(self)
    world_cache = robot.update(self.data) if robot is not None else {}

    def wp(entry):
      w = world_cache.get(id(entry))
      if w is None:
        w = world_cache[id(entry)] = (*self._world_points(entry), None)
      return w[:3]

    def sphere_of(entry):
      w = world_cache.get(id(entry)) or (*self._world_points(entry), None)
      if w[3] is None:
        w = (*w[:3], _bounding_sphere(w[1]))
      world_cache[id(entry)] = w
      return w[3]

    # Per row: the group of a box row (its robot body) and its identity across ticks (body, box), for the
    # reduced QP; -1 / None for the other rows (always kept).
    self._row_group, self._row_key = [], []

    def add(body, point, normal, d, margin, other=None, dist_max=p.dist_max, horizon=p.horizon, what="", box=None):
      if d >= dist_max:
        return
      self.row_labels.append(f"{body_name(body).name} vs {what}" + (f" ({body_name(other[0]).name})" if other is not None else ""))
      self._row_group.append(-1 if box is None else int(body))
      self._row_key.append(None if box is None else (int(body), int(box)))
      a = normal @ self._point_jac(point, body)
      if other is not None:
        a = a - normal @ self._point_jac(other[1], other[0])
      rows.append(a * (horizon / p.horizon))
      dists.append(float(d))
      margins.append(margin)

    tip_bodies = ({self.model.body(f"right_finger{f}_link{k}").id for f in rw.GRASP_FINGERS for k in (3, 4)}
                  if p.margin_tip_ground is not None else set())
    for entry in self.hand_points + self.arm_points:
      body, pts, radius = wp(entry)
      margin = p.margin_tip_ground if body in tip_bodies else p.margin_ground
      # On the RB the table is a local work surface. The torso, parked arm
      # and mobile base live below it. Table/tote solids are explicit boxes.
      plane_z = p.ground_z if self.robot_spec is None or body_name(body).name.startswith("right_") else 0.0
      i = int(np.argmin(pts[:, 2]))
      add(body, pts[i], np.array([0.0, 0.0, 1.0]), pts[i, 2] - plane_z - radius, margin, what="ground")
    if p.boxes:
      if legacy:
        boxes = _box_array(self._box_cache, p.boxes)
      else:
        scene_boxes = _box_scene(self._box_cache, p.boxes, self.qp_backend)
    for entry in self.hand_points + self.arm_points + self.upper_arm_points if p.boxes else ():
      body, pts, radius = wp(entry)
      margin = p.margin_tip_ground if body in tip_bodies else p.margin_ground
      sphere = sphere_of(entry)
      if legacy:
        hits = ((k, d, normal, j) for k in boxes.near(sphere[0], sphere[1], p.dist_max + radius)
                for d, normal, j in _oriented_box_rows(pts, p.boxes[k][:3], p.dist_max + radius, sphere=sphere))
      else:
        if self._batch_box_rows and getattr(scene_boxes, "supports_packed", False):
          hits = scene_boxes.query(pts, radius, p.dist_max, sphere=sphere, packed=True)
        else:
          hits = scene_boxes.query(pts, radius, p.dist_max, sphere=sphere)
        if self._batch_box_rows:
          self._add_box_rows(body, pts, radius, margin, body in tip_bodies, hits, rows, dists, margins)
          continue
      for k, d, normal, j in hits:
        box = p.boxes[k]  # (centre, half[, R[, margin]]): a box's own margin, if any, except at the fingertips
        box_margin = box[3] if len(box) > 3 and box[3] is not None and body not in tip_bodies else margin
        add(body, pts[j], np.asarray(normal, float), d - radius, box_margin, what=f"box {k}", box=k)
    if legacy:
      closest = _cloud_distance
    else:
      from functools import partial

      from tpg.reach.geometry import cloud_distance

      closest = partial(cloud_distance, self._cloud_cache)
    c_obj = R_obj @ self._object_sphere[0] + t_obj
    for entry in self.hand_points + (self.arm_points if self.robot_spec else []):
      body, pts, radius = wp(entry)
      c_set, r_set = sphere_of(entry)
      if np.linalg.norm(c_set - c_obj) - r_set - self._object_sphere[1] > p.dist_max + radius:
        continue  # (the bounded KD-tree query would find nothing)
      i, d, normal_o = closest((pts - t_obj) @ R_obj, self.object_points, self.object_normals, self.object_tree,
                                       self.object_hulls, bound=p.dist_max + radius)
      if i is not None:
        add(body, pts[i], R_obj @ normal_o, d - radius, p.margin_object, what="object")
    distal = {self.model.body(f"right_finger{f}_link{k}").id for f in rw.GRASP_FINGERS for k in (3, 4)}
    nb_entries = [e for e in self.hand_points if p.neighbour_fingertips or e[0] not in distal] + self.arm_points
    near = robot.nearby(nb_entries, self.neighbours, p.dist_max) if robot is not None else None
    for n_k, nb in enumerate(self.neighbours):  # other objects: the hand and the wrist links
      for entry in nb_entries if near is None else (nb_entries[i] for i in near[n_k]):
        c_set, r_set = sphere_of(entry)
        body, pts, radius = wp(entry)
        if near is None and np.linalg.norm(c_set - nb["sphere"][0]) - r_set - nb["sphere"][1] > p.dist_max + radius:
          continue  # (the KD-tree query would find nothing within the bound)
        i, d, normal_n = closest((pts - nb["t"]) @ nb["R"], nb["points"], nb["normals"], nb["tree"], nb["hulls"],
                                         bound=p.dist_max + radius)
        if i is not None:
          add(body, pts[i], nb["R"] @ normal_n, d - radius, p.margin_neighbour, what=f"neighbour {n_k}")
    if self._torso_pairs:
      from tpg.robot.rby1_collision import torso_rows

      torso_rows(self.model, self.data, self._torso_pairs, add)
    if robot is not None and robot.count >= 0:
      robot.append_rows(add)
      return rows, dists, margins
    for obstacles, movers, spec in self.arm_pairs:
      margin, dist_max, horizon = spec or (p.margin_arm, p.arm_dist_max, p.arm_horizon)
      # Movers whose bounding sphere is farther than dist_max (after the point radii) from every obstacle set's
      # cannot give a row: skip them, and the KD-tree when none is left (they are usually all far).
      obs_spheres = [(*sphere_of(e), e[2]) for e in obstacles]

      def may_reach(entry, obs_spheres=obs_spheres, dist_max=dist_max):
        c1, R1 = sphere_of(entry)
        return any(np.linalg.norm(c1 - c2) - R1 - R2 - entry[2] - r2 < dist_max for c2, R2, r2 in obs_spheres)

      movers = [e for e in movers if may_reach(e)]
      if not movers:
        continue
      world = [wp(e) for e in obstacles]
      cloud = np.vstack([w[1] for w in world])
      owner = np.concatenate([np.full(len(w[1]), k) for k, w in enumerate(world)])
      radii = np.concatenate([np.full(len(w[1]), w[2]) for w in world])
      tree = cKDTree(cloud)
      r_max = float(radii.max())
      for entry in movers:
        b1, p1, r1 = wp(entry)
        if legacy:
          dist, idx = tree.query(p1)
        else:
          # Bounded query (exact): a point farther than dist_max + r1 + r_max from every obstacle point cannot
          # give a row, nor be the closest one when another can.
          dist, idx = tree.query(p1, distance_upper_bound=dist_max + r1 + r_max)
          if not np.isfinite(dist).any():
            continue
          idx = np.minimum(idx, len(cloud) - 1)  # (missing neighbours: index len(cloud), distance inf)
        i = int(np.argmin(dist - radii[idx]))
        b2, _, r2 = world[owner[idx[i]]]
        normal = (p1[i] - cloud[idx[i]]) / max(dist[i], 1e-9)
        add(b1, p1[i], normal, dist[i] - r1 - r2, margin, other=(b2, cloud[idx[i]]),
            dist_max=dist_max, horizon=horizon, what="arm")
    for e1, e2 in self.self_pairs:
      (c1, R1), (c2, R2) = sphere_of(e1), sphere_of(e2)
      if np.linalg.norm(c1 - c2) - R1 - R2 - e1[2] - e2[2] >= p.dist_max:
        continue  # (no row: farther than dist_max)
      b1, p1, r1 = wp(e1)
      b2, p2, r2 = wp(e2)
      if legacy:
        dist, idx = cKDTree(p2).query(p1)
      else:
        dist, idx = cKDTree(p2).query(p1, distance_upper_bound=p.dist_max + r1 + r2)  # (exact, as above)
        if not np.isfinite(dist).any():
          continue
      i = int(np.argmin(dist))
      normal = (p1[i] - p2[idx[i]]) / max(dist[i], 1e-9)
      add(b1, p1[i], normal, dist[i] - r1 - r2, p.margin_self, other=(b2, p2[idx[i]]), what="finger")
    return rows, dists, margins

  # -- one control tick --------------------------------------------------------------------------
  def step(self, q: np.ndarray, T_object: np.ndarray) -> tuple[np.ndarray, ReachStatus]:
    """Returns the joint velocity command (n_arm + 12,) for arm + grasp fingers and the status. The QP is solved at
    ``qp_rate``; on the ticks in between the last command and status are returned (zero-order hold)."""
    hold = _hold_ticks(self.p)
    if self._held is not None and self._held[0] < hold - 1:
      self._held[0] += 1
      return self._held[1].copy(), self._held[2]
    qdot, status = self._solve(q, T_object, hold * self.p.dt)
    self._held = [0, qdot.copy(), status]
    return qdot, status

  def _solve(self, q: np.ndarray, T_object: np.ndarray, period: float) -> tuple[np.ndarray, ReachStatus]:
    p = self.p
    self._set_state(q, T_object)
    tips = self.tip_positions()
    R_obj = T_object[:3, :3]
    palm_axis = self.data.site_xmat[self.palm].reshape(3, 3)[:, 2]

    target = select_target(
      self.heatmap,
      self._scores,
      T_object,
      tips,
      palm_axis,
      self.reach_dir_object,
      ground_z=p.ground_z,
      params=self.select_params,
      prev_index=self._prev_index,
    )
    if target is None:
      status = ReachStatus(None, np.full(3, np.inf), np.inf, 0.0, self._fine_time, False, False, True, np.inf)
      return np.zeros(self.n), status
    self._prev_index = target.index
    standoff = self._standoff(target, R_obj)[:, None]
    goals = target.points + standoff * target.normals

    # Velocity fields. Until the via points have been reached, track them instead of the goals
    # so the fingers come in along the reach direction rather than sweeping across the object.
    err_vec = goals - tips
    err = np.linalg.norm(err_vec, axis=1)
    if self._via_index != target.index:
      self._via_index, self._via_done = target.index, False
    track_vec, track_err = err_vec, err
    via_error = None
    if self.via_offset is not None:  # set_via_offset: an intermediate goal, approached with the usual slowdown
      track_vec = goals + self.via_offset - tips
      track_err = np.linalg.norm(track_vec, axis=1)
      via_error = float(track_err.max())
    elif not self._via_done:
      via_vec = goals + p.via_dist * (R_obj @ self.reach_dir_object) - tips
      via_err = np.linalg.norm(via_vec, axis=1)
      if via_err.max() < p.via_tol or err.max() < p.via_tol:
        self._via_done = True
      else:
        track_vec, track_err = via_vec, np.maximum(via_err, p.delta_x)  # no slowdown at the via point
    v_const = p.v_const
    if p.far_speed_scale != 1.0:
      v_const *= far_speed_factor(p, err, track_err if self.via_offset is not None else None)
    v_des = _speed(track_err, v_const, p.delta_x)[:, None] * track_vec / np.maximum(np.linalg.norm(track_vec, axis=1), 1e-9)[:, None]
    beta = _gate(float(np.linalg.norm(err)), p.eta_h, p.temp_h)

    H = p.w_damp * np.eye(self.n)
    g = np.zeros(self.n)
    jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
    J_tips = []
    pad_misalign = []
    for f, site in enumerate(self.tips):
      mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site)
      Jp, Jr = jacp[:, self.dof].copy(), jacr[:, self.dof].copy()
      J_tips.append(Jp)
      H += Jp.T @ Jp
      g -= Jp.T @ v_des[f]
      pad = self.data.site_xmat[site].reshape(3, 3)[:, 0]
      want = -target.normals[f]
      misalign = float(np.arccos(np.clip(pad @ want, -1.0, 1.0)))
      pad_misalign.append(misalign)
      w_pad = p.w_rot if f == 0 or p.w_rot_wrap is None else p.w_rot_wrap
      alpha = w_pad * _gate(misalign, p.eta_g, p.temp_g)
      w_des = p.rot_gain * np.cross(pad, want)
      H += alpha * Jr.T @ Jr
      g -= alpha * Jr.T @ w_des
    # Only bias the final approach. Leave via tracking, the normal component
    # of the fingertip field, and all collision constraints intact.
    if p.thumb_pad_weight and self._via_done and self.via_offset is None:
      mujoco.mj_jacSite(self.model, self.data, jacp, None, self.thumb_pad)
      _thumb_pad_cost(H, g, jacp[:, self.dof], target.points[0] - self.data.site_xpos[self.thumb_pad],
                      target.normals[0], p.thumb_pad_weight * (1. - beta))
    # Hand orientation field (rotation about the finger direction itself stays free).
    mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.palm)
    Jr = jacr[:, self.dof].copy()
    want = -(R_obj @ self.reach_dir_object)
    tilt = float(np.arccos(np.clip(palm_axis @ want, -1.0, 1.0)))
    axis = np.cross(palm_axis, want)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    gamma = p.w_palm * _gate(tilt, p.eta_p, p.temp_p)
    H += gamma * Jr.T @ Jr
    g -= gamma * Jr.T @ (p.rot_gain * tilt * axis)
    normal = self.data.site_xmat[self.palm].reshape(3, 3)[:, 0]  # palm normal (flexion side)
    up = float(normal[2])
    gamma = p.w_palm_up * _gate(up, p.palm_up_eta, p.palm_up_temp)
    spin = np.cross(normal, np.array([0.0, 0.0, -1.0]))  # turns the palm normal downwards
    H += gamma * Jr.T @ Jr
    g -= gamma * Jr.T @ (p.rot_gain * spin)
    na = self.n_arm
    if self._q_arm_ref is None:
      self._q_arm_ref = q[:na].copy()
    H[:na, :na] += p.w_arm_posture * np.eye(na)
    g[:na] -= p.w_arm_posture * p.arm_posture_gain * (self._q_arm_ref - q[:na])
    if p.wrist_flex_deg is not None:
      _reach_wrist_cost(H, g, q, self.arm_joints, p)
    if self.robot_spec is None and p.w_wrap > 0.0:
      for j in (3, 5):
        excess = q[j] - float(np.clip(q[j], -p.wrap_free, p.wrap_free))
        if excess != 0.0:
          H[j, j] += p.w_wrap
          g[j] -= p.w_wrap * float(np.clip(-p.arm_posture_gain * excess, -1.0, 1.0))
    if self.robot_spec is None and p.w_j5 > 0.0:
      H[4, 4] += p.w_j5
      g[4] -= p.w_j5 * float(np.clip(p.arm_posture_gain * (p.j5_pref - q[4]), -1.0, 1.0))
    # Posture field on the grasp fingers.
    dq = self.q_hand_nominal[:12] - q[na:]
    dist = np.linalg.norm(dq)
    v_post = _speed(np.array([dist]), p.posture_speed, 0.5)[0] * dq / max(dist, 1e-9)
    S = np.zeros((12, self.n))
    S[:, na:] = np.eye(12)
    H += p.w_posture * beta * S.T @ S
    g -= p.w_posture * beta * S.T @ v_post

    # Constraints: distances, then joint limits and velocity limits as bounds on qdot.
    rows, dists, margins = self._distance_rows(T_object)
    self._last_rows = (list(self.row_labels), list(dists), list(margins))  # (diagnosis: tightest_rows)
    lower = np.maximum(-self.v_max, (self.q_min - q) / p.horizon)
    upper = np.minimum(self.v_max, (self.q_max - q) / p.horizon)
    lower, upper = np.minimum(lower, 0.0), np.maximum(upper, 0.0)  # keep qdot = 0 feasible at limits
    limit_lower, limit_upper = lower.copy(), upper.copy()
    # Acceleration: the command may change by at most a_max * dt per tick (never excluding a
    # move back inside a position limit).
    step = self.a_max * period
    lower = np.minimum(np.maximum(lower, self._qdot_prev - step), upper)
    upper = np.maximum(np.minimum(upper, self._qdot_prev + step), lower)
    A = [np.eye(self.n)]
    lo, hi = [lower], [upper]
    if rows:
      a = np.array(rows) * p.horizon
      A.append(a)
      # If already inside a margin, only require not getting closer faster than recovering.
      lo.append(np.minimum(np.array(margins) - np.array(dists), 0.0) + np.maximum(np.array(margins) - np.array(dists), 0.0) * 0.5)
      hi.append(np.full(len(rows), np.inf))
    A, lo, hi = np.vstack(A), np.concatenate(lo), np.concatenate(hi)

    if self.qp_reduce:
      if self._rqp is None:
        from tpg.reach.qp_reduce import ReducedQP

        self._rqp = ReducedQP(self.n, rows=64, full_rows=128)
      slack = np.array(dists, float) - np.array(margins, float)
      qdot, solved, status_str, _ = self._rqp.solve(H, g, A[self.n :], lo[self.n :], (lower, upper),
                                                    (limit_lower, limit_upper), self._row_group, self._row_key, slack)
      self.last_solve = (bool(solved), status_str, len(rows))
    else:
      if self._qp is None:
        self._qp = WarmQP(self.n, rows=128)
      res, resolve = self._qp.solve(H, g, A[self.n :], lo, hi)
      solved = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
      if not solved:
        # The acceleration bound can make the distance constraints infeasible; braking wins.
        lo[: self.n], hi[: self.n] = limit_lower, limit_upper
        res = resolve(lo, hi)
        solved = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
        lower, upper = limit_lower, limit_upper
      qdot = np.clip(res.x, lower, upper) if solved else np.zeros(self.n)
      self.last_solve = (bool(solved), str(res.info.status), len(rows))
    self._qdot_prev = qdot.copy()

    # Handoff bookkeeping.
    tip_speed = max(float(np.linalg.norm(J @ qdot)) for J in J_tips)
    weights = np.array([0.5, 0.25, 0.25])  # thumb opposes the two wrap fingers
    midpoint_error = float(np.linalg.norm(weights @ err_vec))
    if err.max() < p.fine_start and via_error is None:
      self._fine_time += period
    else:
      self._fine_time = 0.0  # (no fine-adjustment timer while an intermediate goal is tracked)
    pads_ok = max(pad_misalign) < p.handoff_pad_max
    converged = bool(err.max() < p.handoff_tol and tip_speed < p.handoff_speed and pads_ok and via_error is None)
    timed_out = self._fine_time >= p.fine_budget
    status = ReachStatus(
      target=target,
      tip_error=err,
      midpoint_error=midpoint_error,
      tip_speed=tip_speed,
      fine_time=self._fine_time,
      converged=converged,
      handoff=converged or (timed_out and err.max() <= p.timeout_tol and pads_ok),
      reselect=timed_out and not (err.max() <= p.timeout_tol and pads_ok),
      min_distance=min(
        (d for d, mg in zip(dists, margins, strict=True) if mg in (p.margin_object, p.margin_ground)), default=np.inf
      ),
      via_error=via_error,
    )
    self.last_status = status
    return qdot, status
