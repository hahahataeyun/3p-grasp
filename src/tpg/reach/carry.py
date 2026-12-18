"""Reactive QP for moving a held object (or the empty hand) among static obstacles: the carry counterpart of
``ReachController``.

Each 10 ms tick solves, over the active arm and torso joint velocities,

    min  |J_p qdot - v_des|^2 + w_rot |J_r qdot - w_des|^2 + damping + wrist-winding / joint-5 terms
    s.t. joint position, velocity and acceleration bounds
         d_i + a_i . qdot * H >= eps_i   for every robot point set and carried-object point set against every box
         arm self-collision pairs (as in the reach)

where the controlled frame is the object attached to the palm (its pose in the palm measured when the carry
starts), ``v_des`` the reach's speed-modulated field towards the current goal position and ``w_des`` a
proportional turn towards the goal orientation. Robot points are the reach controller's sphere sets (hand
collision geoms, links 3-6); the carried object is the reach controller's object point cloud, subsampled and
moved with the palm. Obstacles are axis-aligned boxes in the base frame, each with its own margin (a shelf board
the object is set on needs millimetres, a neighbouring product centimetres).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

from tpg.reach.controller import (
  ReachController,
  WarmQP,
  _bounding_sphere,
  _box_array,
  _box_scene,
  _hold_ticks,
  _oriented_box_rows,
  _speed,
  qp_backend,
  qp_reduce,
)
from tpg.robot import xarm6_wuji as rw


@dataclass(frozen=True)
class Box:
  centre: tuple
  half: tuple
  margin: float = 0.010  # robot points
  object_margin: float = 0.005  # carried-object points
  name: str = ""
  rot: tuple | None = None  # box rotation (9 values, box frame -> base frame); None: axis-aligned


@dataclass(frozen=True)
class CarryParams:
  dt: float = 0.01
  qp_rate: float = 50.0  # [Hz] QP solves per second, the command held in between (ReachParams.qp_rate)
  horizon: float = 0.05  # [s] H of the distance constraints
  v_const: float = 0.18  # [m/s] far from the goal (0.12 was slow to watch; 0.22 with a 0.7 rad/s turn shook the carton loose in the CPU check)
  delta_x: float = 0.05  # [m] speed-modulation distance
  rot_gain: float = 2.0  # [1/s]
  w_max: float = 0.5  # [rad/s] cap on the commanded turn rate (2 rad/s on a 90 degree turn flung the carton)
  w_rot: float = 0.2  # [m/rad]^2 (0.02 left the carton 22 degrees short of its placing yaw at the slot)
  w_damp: float = 1e-4
  dist_max: float = 0.10  # [m] pairs further apart are ignored
  arm_vel_max: float = 1.5  # [rad/s]
  arm_acc_max: float = 10.0  # [rad/s^2]
  limit_margin: float = 0.05  # [rad]
  w_wrap: float = 0.0  # wrist winding pull (ReachParams uses 3e-2; here it held joint 6 back at 5 rad and left the carton 6 degrees and 26 mm short)
  wrap_free: float = 4.4  # [rad]
  w_j5: float = 1e-3
  j5_pref: float = 1.2  # [rad]
  object_points: int = 300  # subsample of the object's cloud carried along
  # The grasp fingers' two distal links against the boxes: at most this margin (None = each box's own). They hold
  # the object at its sides, so they reach its bottom: the board it is set on is within millimetres of them.
  tip_margin: float | None = None
  # Joint-space reference (``step(q_ref=...)``): a pull of the joints towards a configuration that reaches the goal
  # within the joint limits. The Cartesian terms alone turn the held object along the shortest rotation, which
  # winds a wrist joint into its limit when the grasp left it near one (five-carton demo: joint 4 from 4.7 to its
  # 6.23 limit on the way to the shelf, then stalls); following the reference unwinds it on the way instead.
  w_joint: float = 0.05
  joint_gain: float = 1.5  # [1/s]
  joint_vel_ref_max: float = 1.0  # [rad/s]
  torso_vel_max: float = 0.8
  torso_posture_weight: float = 16.0  # relative to arm, except yaw
  rb_retry: bool = True  # allow a joint-reference retry only after a successful rigid prediction
  lead_damping: bool = False  # brake near the measured command lead bound during transport


def lead_penalty(ratio):
  """Extra joint velocity damping as a smooth function of the consumed tracking allowance.

  Leave the first 65% free. At the clip boundary, regularize a lagging joint more strongly
  than the usual torso damping (0.0016), so other joints can contribute before integration.
  The penalty is positive semidefinite and adds no motion when the joint is stationary.
  """
  x = np.clip((np.abs(ratio) - 0.65) / 0.35, 0., 1.)
  return 0.02 * x * x * (3. - 2. * x)


@dataclass
class CarryStatus:
  pos_error: float  # [m]
  rot_error: float  # [rad]
  speed: float  # [m/s] of the controlled point
  min_distance: float  # [m] closest robot/object point to a box, minus its margin
  closest: str
  raw_distance: float = np.inf  # before subtracting margins, incl. monitored self pairs
  raw_pair: str = ""


class _ArmBounds:
  """Broad phase for the robot's fixed collision samples. Each link gets a local bounding box."""

  def __init__(self, pairs):
    entries = {}
    self.groups = []
    for obstacles, movers, spec in pairs:
      if spec is None and obstacles and movers:
        entries.update((id(e), e) for e in obstacles + movers)
        self.groups.append((obstacles, movers))
    self.indices = {key: i for i, key in enumerate(entries)}
    if entries:
      bodies, clouds, radii = zip(*entries.values(), strict=True)
      self.bodies = np.asarray(bodies)
      self.radii = np.asarray(radii)
      low = np.array([p.min(axis=0) for p in clouds])
      high = np.array([p.max(axis=0) for p in clouds])
      self.center = (high + low) * .5
      self.half = (high - low) * .5

  def candidates(self, data, cutoff):
    if not self.groups:
      return
    rot = data.xmat[self.bodies].reshape(-1, 3, 3)
    center = np.einsum("ijk,ik->ij", rot, self.center) + data.xpos[self.bodies]
    half = np.einsum("ijk,ik->ij", np.abs(rot), self.half)
    for obstacles, movers in self.groups:
      a = [self.indices[id(e)] for e in obstacles]
      b = [self.indices[id(e)] for e in movers]
      gap = np.maximum(np.abs(center[a, None] - center[b]) - half[a, None] - half[b], 0.)
      # The tree chooses nearest *centres* before subtracting radii. Even a smaller obstacle can
      # win that search, so use the largest obstacle radius in the original group for every pair.
      bound = cutoff + self.radii[a].max() + self.radii[b] + 1e-9
      near = np.einsum("ijk,ijk->ij", gap, gap) <= bound ** 2
      if near.any():
        subset = [obstacles[i] for i in np.flatnonzero(near.any(axis=1))]
        yield subset, [movers[i] for i in np.flatnonzero(near.any(axis=0))], obstacles if len(subset) < len(obstacles) else None


def _arm_nearest(obstacles, movers, original, world_points, cutoff, legacy):
  """Nearest contact for each mover, in the original constraint order."""
  from scipy.spatial import cKDTree

  world = [world_points(e) for e in obstacles]
  cloud = np.vstack([w[1] for w in world])
  owner = np.concatenate([np.full(len(w[1]), k) for k, w in enumerate(world)])
  radii = np.concatenate([np.full(len(w[1]), w[2]) for w in world])
  tree = cKDTree(cloud)
  r_max = float(radii.max())
  for entry in movers:
    b1, p1, r1 = world_points(entry)
    bound = np.inf if legacy else cutoff + r1 + r_max
    if original is not None:
      # cKDTree tie-breaking depends on its partition. Reproduce the original partition when
      # two obstacle centres tie, even if the obstacles have different radii or Jacobians.
      dist, idx = tree.query(p1, k=2, distance_upper_bound=bound)
      if np.any((dist[:, 0] == dist[:, 1]) & np.isfinite(dist[:, 0])):
        yield from _arm_nearest(original, [entry], None, world_points, cutoff, legacy)
        continue
      dist, idx = dist[:, 0], idx[:, 0]
    else:
      dist, idx = tree.query(p1, distance_upper_bound=bound)
    if not legacy:
      if not np.isfinite(dist).any():
        continue
      idx = np.minimum(idx, len(cloud) - 1)
    i = int(np.argmin(dist - radii[idx]))
    b2, _, r2 = world[owner[idx[i]]]
    normal = (p1[i] - cloud[idx[i]]) / max(dist[i], 1e-9)
    yield b1, p1[i], b2, cloud[idx[i]], normal, dist[i] - r1 - r2


class CarryController:
  def __init__(self, reach: ReachController, boxes: list[Box], params: CarryParams | None = None):
    """``reach``: a ``ReachController`` for the same object (its model, sphere sets and object cloud)."""
    self.r, self.p = reach, params or CarryParams()
    self.boxes = list(boxes)
    m = reach.model
    self.m, self.d = m, reach.data
    self.robot_spec = getattr(reach, "robot_spec", None)
    self.rb = self.robot_spec is not None
    joints = self.robot_spec.arm_joints if self.rb else rw.ARM_JOINTS
    self.arm_adr = rw.joint_qpos_adr(m, joints)
    self.hand_adr = rw.joint_qpos_adr(m, self.robot_spec.hand_joints if self.rb else rw.HAND_JOINTS)
    self.arm_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in joints])
    self.torso = np.array([n.startswith("torso_") for n in joints])
    self.posture = np.array([self.p.torso_posture_weight if t and n != "torso_5" else 1.
                             for n, t in zip(joints, self.torso, strict=True)])
    self.site = m.site(rw.PALM_SITE).id
    self.palm_body = int(m.site_bodyid[self.site])
    rng = np.array([m.joint(n).range for n in joints])
    self.q_min, self.q_max = rng[:, 0] + self.p.limit_margin, rng[:, 1] - self.p.limit_margin
    self.robot_points = list(reach.hand_points) + list(reach.arm_points)
    if self.rb:
      self.robot_points.extend(reach.upper_arm_points)
    else:
      self.robot_points.extend(reach._geom_points(m.geom(f"link{i}_collision").id) for i in (3, 2))
    self.tip_bodies = {m.body(f"right_finger{f}_link{k}").id for f in rw.GRASP_FINGERS for k in (3, 4)}
    idx = np.random.default_rng(0).choice(len(reach.object_points), min(self.p.object_points, len(reach.object_points)), replace=False)
    self.object_local = reach.object_points[idx]  # object frame
    self.T_attach = None  # controlled frame in the palm-site frame
    self.carrying = False
    self.lead_ratio = None
    self.tracking_bounds = None
    self._qdot_prev = np.zeros(len(self.arm_dof))
    self.sweep = None
    self._box_cache = {}
    self._arm_bounds = _ArmBounds(reach.arm_pairs) if self.rb and os.getenv("TPG_FAST_SELF") == "1" else None
    self._native_self = self._arm_bounds is not None and os.getenv("TPG_CARRY_NATIVE_SELF") == "1"
    self.self_queries = dict(native=0, fallback=0)
    self._link_spheres = {}
    self._qp = None  # WarmQP, made at the first solve
    self._held = None  # [ticks held, qdot, status] of the last solve (qp_rate)
    self.qp_backend = qp_backend()  # TPG_QP_BACKEND / TPG_QP_REDUCE, read once (the attributes may be changed)
    self.qp_reduce = qp_reduce()
    self._rqp = None  # ReducedQP
    self.last_solve = (False, "not solved", 0)  # (ok, OSQP status, number of distance rows) of the last solve
    # Opt-in experiment hook (scripts/jl_control.py); None = the controller above, unchanged. An object with
    # ``offset`` (controlled point in the frame, or None), ``rotation(R, R_goal, rot) -> (rot, W)`` (W: 3x3 weight
    # on the rotation term, or None) and ``joint(q_arm) -> (dH, dg)`` (or None).
    self.cost_hook = None
    self.motion_hook = None  # Optional (distance, linear cap, turn cap, period) -> desired caps before QP constraints.

  def qp_stats(self) -> dict:
    """Counters of the reduced QP (``TPG_QP_REDUCE``); empty on the legacy path."""
    return dict(self._rqp.stats) if self._rqp is not None else {}

  # -- setup ---------------------------------------------------------------------------------------
  def _set(self, q_arm, q_hand) -> None:
    self.d.qpos[self.arm_adr], self.d.qpos[self.hand_adr] = q_arm, q_hand
    mujoco.mj_kinematics(self.m, self.d)
    mujoco.mj_comPos(self.m, self.d)

  def palm_pose(self, q_arm, q_hand) -> np.ndarray:
    self._set(q_arm, q_hand)
    T = np.eye(4)
    T[:3, :3] = self.d.site_xmat[self.site].reshape(3, 3)
    T[:3, 3] = self.d.site_xpos[self.site]
    return T

  def attach(self, q_arm, q_hand, T_object: np.ndarray | None) -> None:
    """Control ``T_object`` (base frame, now) rigidly attached to the palm; None: control the palm itself."""
    T_palm = self.palm_pose(q_arm, q_hand)
    self.carrying = T_object is not None
    self.T_attach = np.linalg.inv(T_palm) @ T_object if self.carrying else np.eye(4)
    self.lead_ratio = None
    self.tracking_bounds = None
    self._qdot_prev = np.zeros(len(self.arm_dof))
    self._held = None
    if self._rqp is not None:
      self._rqp.reset()

  def frame(self, q_arm, q_hand) -> np.ndarray:
    return self.palm_pose(q_arm, q_hand) @ self.T_attach

  def needs_solve(self):
    """Whether the next step will solve rather than repeat the held command."""
    return self._held is None or self._held[0] >= _hold_ticks(self.p) - 1

  def prepare_collisions(self, q_arm, q_hand):
    """CPU-only geometry for the next tick of a frozen-hand Isaac carry. No QP or hook state advances."""
    return q_arm.copy(), q_hand.copy(), self._collision_rows(self.frame(q_arm, q_hand))

  def robot_clearance(self, q_arm, q_hand):
    """Same raw gap and pair as a fresh empty-hand solve, without Jacobians or a QP.

    Sets the kinematics scratch data. Only for static posture checks without a payload or servo sweep.
    """
    if self.carrying or self.sweep is not None:
      raise ValueError("robot_clearance requires no payload and no servo sweep")
    self._set(q_arm, q_hand)
    return self._collision_rows(None, distances_only=True)[-1]

  def _collision_rows(self, T, *, distances_only=False):
    p, m, d = self.p, self.m, self.d
    rows, lo_rows, closest = [], [], (np.inf, "")
    # Per row, for the reduced QP: group of a box row (robot body, or -2 for the carried object), its identity
    # across ticks, and its slack; -1 / None for the arm self-collision rows (always kept).
    groups, keys, slacks = [], [], []
    raw = (np.inf, "")

    def jac(point, body):
      jp = np.zeros((3, m.nv))
      mujoco.mj_jac(m, d, jp, None, point, body)
      return jp[:, self.arm_dof]

    def add(point, body, normal, dist, margin, name, group=-1, key=None):
      nonlocal closest, raw
      if dist < raw[0]:
        raw = (dist, name)
      if dist - margin < closest[0]:
        closest = (dist - margin, name)
      if distances_only or dist >= p.dist_max:
        return
      rows.append(normal @ jac(point, body) * p.horizon)
      lo_rows.append(min(margin - dist, 0.0) + max(margin - dist, 0.0) * 0.5)
      groups.append(group)
      keys.append(key)
      slacks.append(dist - margin)

    legacy = self.qp_backend == "legacy"
    world_points = self.r._world_points
    nearest = None
    if self._native_self and self._arm_bounds.groups and not legacy:
      from tpg.reach.geometry import robot_geometry

      robot = robot_geometry(self.r, carry=True)
      if robot is not None:
        world = robot.update(d)
        if robot.count >= 0:
          nearest = (hit for hit, _, _ in robot.nearest())
          def world_points(entry):
            w = world.get(id(entry))
            return self.r._world_points(entry) if w is None else w[:3]
      self.self_queries["fallback" if nearest is None else "native"] += 1
    pairs = ((obs, mov, None) for obs, mov, spec in self.r.arm_pairs if spec is None)
    if nearest is None and self._arm_bounds is not None and self._arm_bounds.groups:
      cache = {}

      def cached(entry):
        key = id(entry)
        if key not in cache:
          cache[key] = self.r._world_points(entry)
        return cache[key]

      world_points = cached
      pairs = self._arm_bounds.candidates(d, self.r.p.arm_dist_max)
    sets = [(world_points(entry), entry) for entry in self.robot_points] if self.boxes else []
    if self.carrying:
      T_obj = T
      sets.append(((self.palm_body, self.object_local @ T_obj[:3, :3].T + T_obj[:3, 3], 0.0), None))
    if legacy:
      boxes = _box_array(self._box_cache, self.boxes)
    elif self.boxes:
      scene_boxes = _box_scene(self._box_cache, self.boxes, self.qp_backend)
    for (body, pts, radius), entry in sets if self.boxes else ():
      is_object = entry is None
      if not is_object and not legacy and self._arm_bounds is not None:
        # Rigid samples are immutable, like the local AABBs in _ArmBounds. Recompute
        # for replaced entries, including multiple sample sets on the same body.
        key = id(entry)
        if key not in self._link_spheres:
          self._link_spheres[key] = (entry, *_bounding_sphere(entry[1]))
        _, centre, bound = self._link_spheres[key]
        sphere = d.xmat[body].reshape(3, 3) @ centre + d.xpos[body], bound + 1e-9
      else:
        sphere = _bounding_sphere(pts)
      if legacy:
        hits = ((b, dist, normal, i) for b in boxes.near(sphere[0], sphere[1], p.dist_max + radius)
                for dist, normal, i in _oriented_box_rows(pts, (self.boxes[b].centre, self.boxes[b].half, self.boxes[b].rot),
                                                          p.dist_max + radius, sphere=sphere))
      else:
        hits = scene_boxes.query(pts, radius, p.dist_max, sphere=sphere)
      group = -2 if is_object else int(body)
      for b, dist, normal, i in hits:
        box = self.boxes[b]
        margin = box.object_margin if is_object else box.margin
        if not is_object and p.tip_margin is not None and body in self.tip_bodies:
          margin = min(margin, p.tip_margin)
        add(pts[i], body, np.asarray(normal, float), dist - radius, margin, ("object vs " if is_object else "robot vs ") + box.name,
            group=group, key=(group, int(b)))
    if getattr(self.r, "_torso_pairs", None):
      from tpg.robot.rby1_collision import torso_rows

      def add_seam(body, point, normal, gap, margin, other, dist_max, horizon, what):
        nonlocal raw, closest
        name = f"{m.body(body).name} vs {m.body(other[0]).name}"
        if gap < raw[0]:
          raw = (gap, name)
        if gap - margin < closest[0]:
          closest = (gap - margin, name)
        if distances_only:
          return
        rows.append(normal @ (jac(point, body) - jac(other[1], other[0])) * horizon)
        lo_rows.append(min(margin - gap, 0.) + max(margin - gap, 0.) * 0.5)
        groups.append(-1)
        keys.append(None)
        slacks.append(gap - margin)

      torso_rows(m, d, self.r._torso_pairs, add_seam)

    # Arm self-collision (the reach's pairs without the fingers).
    if nearest is None:
      nearest = (hit for obstacles, movers, original in pairs
                 for hit in _arm_nearest(obstacles, movers, original, world_points, self.r.p.arm_dist_max, legacy))
    for b1, point, b2, other, normal, dd in nearest:
      if dd < self.r.p.arm_dist_max:
        if self.rb:
          name = f"{m.body(b1).name} vs {m.body(b2).name}"
          if dd < raw[0]:
            raw = (dd, name)
          if dd - self.r.p.margin_arm < closest[0]:
            closest = (dd - self.r.p.margin_arm, name)
        if distances_only:
          continue
        a = normal @ (jac(point, b1) - jac(other, b2)) * self.r.p.arm_horizon
        rows.append(a)
        lo_rows.append(min(self.r.p.margin_arm - dd, 0.0) + max(self.r.p.margin_arm - dd, 0.0) * 0.5)
        groups.append(-1)
        keys.append(None)
        slacks.append(dd - self.r.p.margin_arm)

    return rows, lo_rows, closest, groups, keys, slacks, raw

  # -- one tick ------------------------------------------------------------------------------------
  def step(self, q_arm: np.ndarray, q_hand: np.ndarray, T_goal: np.ndarray,
           slack: np.ndarray | None = None, through: bool = False, q_ref: np.ndarray | None = None,
           w_joint: float | None = None, prepared=None) -> tuple[np.ndarray, CarryStatus]:
    """``slack`` (3,): per-axis dead band [m] on the position error (base frame), e.g. the free play along a
    shelf facing, so that the constraints can settle the object off the goal's centre. The QP is solved at
    ``qp_rate``; the ticks in between return the last command and status (zero-order hold)."""
    hold = _hold_ticks(self.p)
    if self._held is not None and self._held[0] < hold - 1:
      self._held[0] += 1
      return self._held[1].copy(), self._held[2]
    qdot, status = self._solve(q_arm, q_hand, T_goal, slack, through, q_ref, w_joint, hold * self.p.dt, prepared)
    self._held = [0, qdot.copy(), status]
    return qdot, status

  def _solve(self, q_arm, q_hand, T_goal, slack, through, q_ref, w_joint, period: float, prepared=None) -> tuple[np.ndarray, CarryStatus]:
    p, m, d = self.p, self.m, self.d
    T = self.frame(q_arm, q_hand)
    pos, R = T[:3, 3], T[:3, :3]
    hook = self.cost_hook
    if hook is not None and hook.offset is not None:  # control a point of the frame (both poses carry it)
      off = np.asarray(hook.offset, float)
      pos = pos + R @ off
      err = T_goal[:3, 3] + T_goal[:3, :3] @ off - pos
    else:
      err = T_goal[:3, 3] - pos
    if slack is not None:
      err = np.sign(err) * np.maximum(np.abs(err) - np.asarray(slack, float), 0.0)
    e = float(np.linalg.norm(err))
    # A pass-through waypoint keeps full speed (no slow-down over the last ``delta_x``); the caller moves on
    # to the next goal when it is close.
    v_max, w_max = p.v_const, p.w_max
    if self.motion_hook is not None:
      v_max, w_max = self.motion_hook(e, v_max, w_max, period)
    speed = v_max if through else _speed(np.array([e]), v_max, p.delta_x)[0]
    v_des = speed * err / max(e, 1e-9)
    q_err = np.zeros(4)
    mujoco.mju_mat2Quat(q_err, (T_goal[:3, :3] @ R.T).ravel())
    rot = np.zeros(3)
    mujoco.mju_quat2Vel(rot, q_err, 1.0)
    W = None
    if hook is not None:
      rot, W = hook.rotation(R, T_goal[:3, :3], rot)
    w_des = p.rot_gain * rot
    w_des *= min(1.0, w_max / max(float(np.linalg.norm(w_des)), 1e-9))

    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, jacr, pos, self.palm_body)
    Jp, Jr = jacp[:, self.arm_dof].copy(), jacr[:, self.arm_dof].copy()
    n = len(self.arm_dof)  # appended virtual joint in scripts/jl_seven.py
    if W is None:
      H = Jp.T @ Jp + p.w_rot * Jr.T @ Jr + p.w_damp * np.eye(n)
      g = -(Jp.T @ v_des + p.w_rot * Jr.T @ w_des)
    else:
      WJr = W @ Jr
      H = Jp.T @ Jp + p.w_rot * WJr.T @ WJr + p.w_damp * np.eye(n)
      g = -(Jp.T @ v_des + p.w_rot * WJr.T @ (W @ w_des))
    if self.rb:
      # Prefer redundant motions away from the last 15% of each joint range.
      x = (q_arm - self.q_min) / (self.q_max - self.q_min)
      escape = (np.maximum(0., 0.15 - x) - np.maximum(0., x - 0.85)) / 0.15
      H += p.w_damp * np.diag(self.posture - 1)
      g -= p.w_damp * self.posture * 0.35 * escape
    else:
      for j in (3, 5):  # wrist winding, as in the reach
        excess = q_arm[j] - float(np.clip(q_arm[j], -p.wrap_free, p.wrap_free))
        if excess != 0.0:
          H[j, j] += p.w_wrap
          g[j] -= p.w_wrap * float(np.clip(-excess, -1.0, 1.0))
      H[4, 4] += p.w_j5
      g[4] -= p.w_j5 * float(np.clip(p.j5_pref - q_arm[4], -1.0, 1.0))
    if q_ref is not None:
      wj = p.w_joint if w_joint is None else w_joint
      qd_ref = np.clip(p.joint_gain * (np.asarray(q_ref, float) - q_arm), -p.joint_vel_ref_max, p.joint_vel_ref_max)
      weight = wj * self.posture if self.rb else wj
      H += weight * np.eye(n)
      g -= weight * qd_ref
    if hook is not None:
      extra = hook.joint(q_arm)
      if extra is not None:
        H = H + extra[0]
        g = g + extra[1]

    if p.lead_damping and self.lead_ratio is not None:
      H += np.diag(lead_penalty(self.lead_ratio))

    if prepared is not None:
      arm, hand, rows_data = prepared
      # The arm command is exact. Only the hand pose used by collision geometry may be one tick old.
      # Recompute on hand motion or tight clearances, including after an operator pause.
      if not np.array_equal(arm, q_arm) or not np.all(np.abs(q_hand - hand) <= 0.010) or rows_data[2][0] < 0.004:
        prepared = None
    rows, lo_rows, closest, groups, keys, slacks, raw = self._collision_rows(T) if prepared is None else rows_data

    if self.sweep is not None:
      # Always evaluate measured servo motion at solve time, even if the
      # commanded configuration's collision rows were prepared ahead of time.
      for gradient, gap, margin, name in self.sweep(q_arm):
        raw = min(raw, (gap, name))
        closest = min(closest, (gap - margin, name))
        rows.append(gradient * p.horizon)
        lo_rows.append(min(margin - gap, 0.) + .5 * max(margin - gap, 0.))
        groups.append(-1)
        keys.append(None)
        slacks.append(gap - margin)
    lower = np.maximum(-p.arm_vel_max, (self.q_min - q_arm) / p.horizon)
    upper = np.minimum(p.arm_vel_max, (self.q_max - q_arm) / p.horizon)
    if self.rb:
      lower[self.torso] = np.maximum(lower[self.torso], -p.torso_vel_max)
      upper[self.torso] = np.minimum(upper[self.torso], p.torso_vel_max)
    lower, upper = np.minimum(lower, 0.0), np.maximum(upper, 0.0)
    limit_lower, limit_upper = lower.copy(), upper.copy()
    step = p.arm_acc_max * period
    lower = np.minimum(np.maximum(lower, self._qdot_prev - step), upper)
    upper = np.maximum(np.minimum(upper, self._qdot_prev + step), lower)
    if self.tracking_bounds is not None:
      # Try measured tracking limits inside the existing slew interval. If a
      # collision row needs a faster correction, restore the original slew box
      # before considering the existing emergency acceleration fallback.
      slew = lower, upper
      lower, upper = (np.clip(v, *slew) for v in self.tracking_bounds)
    A, lo, hi = [np.eye(n)], [lower], [upper]
    if rows:
      A.append(np.array(rows))
      lo.append(np.array(lo_rows))
      hi.append(np.full(len(rows), np.inf))
    A, lo, hi = np.vstack(A), np.concatenate(lo), np.concatenate(hi)
    if self.qp_reduce:
      if self._rqp is None:
        from tpg.reach.qp_reduce import ReducedQP

        self._rqp = ReducedQP(n, rows=32, full_rows=64)
      fallback = slew if self.tracking_bounds is not None else (limit_lower, limit_upper)
      qdot, ok, status_str, _ = self._rqp.solve(H, g, A[n:], lo[n:], (lower, upper), fallback,
                                                groups, keys, np.array(slacks, float))
      if not ok and self.tracking_bounds is not None:
        qdot, ok, status_str, _ = self._rqp.solve(H, g, A[n:], lo[n:], slew, (limit_lower, limit_upper),
                                                  groups, keys, np.array(slacks, float))
      self.last_solve = (bool(ok), status_str, len(rows))
    else:
      if self._qp is None:
        self._qp = WarmQP(n, rows=64)
      res, resolve = self._qp.solve(H, g, A[n:], lo, hi)
      ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
      if not ok and self.tracking_bounds is not None:
        lower, upper = slew
        lo[:n], hi[:n] = slew
        res = resolve(lo, hi)
        ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
      if not ok:
        lo[:n], hi[:n] = limit_lower, limit_upper
        res = resolve(lo, hi)
        ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
        lower, upper = limit_lower, limit_upper
      qdot = np.clip(res.x, lower, upper) if ok else np.zeros(n)
      self.last_solve = (bool(ok), str(res.info.status), len(rows))
    self._qdot_prev = qdot.copy()
    status = CarryStatus(pos_error=e, rot_error=float(np.linalg.norm(rot)), speed=float(np.linalg.norm(Jp @ qdot)),
                         min_distance=float(closest[0]), closest=closest[1], raw_distance=float(raw[0]), raw_pair=raw[1])
    return qdot, status
