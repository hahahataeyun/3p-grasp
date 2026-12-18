"""Carry a held object into a shelf facing, set it down and let go, with the reactive carry QP.

Runs after ``Pipeline`` has grasped and lifted (``place=False``), on the same backend calls (``read``,
``tracked_pose``) and a ``send(q_arm, q_hand)`` callable for one 10 ms tick. The arm is driven by
``tpg.reach.carry.CarryController`` (the reach controller's QP for the held object: goal field on the object's
pose, distance constraints of the hand, wrist and carried object against the scene's boxes, joint limits),
through a few object waypoints; the fingers keep their grip with ``GraspCore.grip_hold`` plus a small extra
closing. The object's pose in the palm is measured again at the start of every segment.

Shelf placement (``place_in_slot``):
  rise       straight up to a travel height
  carry      to a point above the approach point, turning to the placing orientation (upright, the object's x
             axis along the facing, of the two signs the one whose release pose the arm reaches with the
             smaller joint change)
  descend    to the approach point, just in front of the facing and a little above the shelf
  insert     into the facing a little above the shelf
  lower      onto the shelf
  open       fingers to the posture they had before closing
  retreat    palm up (fingertips clear of the object's top), then straight out of the facing
Each segment ends when the controlled frame is within its tolerance and has slowed down; one that stops well
short of its goal (blocked by a constraint or a joint limit) raises.

Earlier versions scripted the path instead (a Cartesian line, then joint space, then an arc about the base,
checked by chained IK): each failed somewhere on the turned-carton seed 302 (wrist wound through its limits
and the carton flung; neighbours knocked over; palm turned over and the carton dropped), because nothing in
them knew the scene.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from tpg.reach.carry import Box, CarryController, CarryParams  # noqa: F401  (Box: obstacles, also for callers)


@dataclass(frozen=True)
class PlaceParams:
  travel_clear: float = 0.06  # [m] object above the higher of its start and the approach point while carrying
  approach_dist: float = 0.12  # [m] in front of the slot, along the outward direction
  approach_lift: float = 0.025  # [m] object bottom above the shelf at the approach point
  insert_lift: float = 0.010  # [m] ... while sliding in
  release_lift: float = 0.003  # [m] ... when the fingers open
  open_time: float = 0.6  # [s]
  open_fraction: float = 1.0  # how far the fingers open towards their pre-grasp posture before the palm rises
  retreat_up: float = 0.09  # [m] palm rise after opening (0.05 left the fingertips beside the carton's top: it was dragged out)
  retreat_out: float = 0.15  # [m]
  slow_speed: float = 0.06  # [m/s] insert, lower and retreat
  arm_lead: float = 0.10  # [rad] commanded arm joints may lead the measured ones by this much
  # [rad] extra closing of the grasp fingers' targets while carrying, along each joint's closing direction
  # (grip minus open posture): after the policy's hold the middle finger often lost contact and the carton
  # hung from thumb and index alone, and slipped out when the wrist turned. The force limits cap it.
  squeeze: float = 0.12
  segment_timeout: float = 12.0  # [s]
  through_descend: bool = False  # pass the approach point at speed instead of stopping there
  fast_retreat: bool = False  # back out of the facing at the carry speed, passing through (the rise after opening stays slow)
  rolls: tuple = (0.0,)  # [rad] turns about the object's long axis allowed when placing (box: (0, pi/2, pi, 3 pi/2))
  object_centre_z: float = 0.025  # [m] the object's centre above its frame origin (the R3-T2 carton: half its height)
  object_half: tuple | None = (0.07, 0.025, 0.025)  # [m] the object's box, an obstacle once released (None: not)
  released_margin: float = 0.004  # [m] hand clearance from the released object
  final_tol: float = 0.003  # [m] lowering ends within this of the release pose ...
  final_rot_tol: float = 0.03  # [rad] ... and this
  along_play: float = 0.015  # [m] free play along the facing when inserting and lowering


def _rotvec(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, R.ravel())
  v = np.zeros(3)
  mujoco.mju_quat2Vel(v, q, 1.0)
  return v


def _yaw(R: np.ndarray, yaw: float) -> np.ndarray:
  c, s = np.cos(yaw), np.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


def _pose(R, pos) -> np.ndarray:
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = R, pos
  return T


class Placer:
  def __init__(self, backend, core, reach, boxes: list[Box], send, open_hand: np.ndarray,
               params: PlaceParams | None = None, carry: CarryParams | None = None, log=print):
    """``core``: the pipeline's ``GraspCore`` after the lift (``grip_hold``); ``reach``: its ``ReachController``
    (model and point sets); ``boxes``: the scene's obstacles in the base frame; ``open_hand`` (20,)."""
    self.b, self.core, self.send, self.log = backend, core, send, log
    self.p = params or PlaceParams()
    self.ctrl = CarryController(reach, boxes, carry)
    self.open_hand = np.asarray(open_hand, float)
    self.dt = self.ctrl.p.dt
    self._squeeze = np.zeros(12)
    self.rows: list[dict] = []

  # -- primitives --------------------------------------------------------------------------------
  def _tick(self, phase: str, holding: bool) -> None:
    _, q_hand, _ = self.b.read()
    if holding:
      self.qh[:12] = self.core.grip_hold(q_hand[:12]) + self._squeeze
    self.send(self.qa.copy(), self.qh.copy())
    T_obj, _ = self.b.tracked_pose()
    self.rows.append(dict(phase=phase, q_arm_cmd=self.qa.copy(), q_hand_cmd=self.qh.copy(), T_object=T_obj))

  def drive(self, T_goal: np.ndarray, phase: str, tol: float, rot_tol: float, carrying: bool = True,
            slack: np.ndarray | None = None, through: bool = False, must_reach: bool = True) -> None:
    """``through``: a waypoint passed at speed, left once within ``tol`` (no stop); otherwise the segment ends
    when the frame is within ``tol`` / ``rot_tol`` and has slowed down."""
    """Controlled frame (the object, re-attached now from its tracked pose, or the palm) to ``T_goal``."""
    T_obj, _ = self.b.tracked_pose()
    self.ctrl.attach(self.qa, self.qh, T_obj if carrying else None)
    for k in range(int(self.p.segment_timeout / self.dt)):  # noqa: B007  (k is reported below)
      q_arm, q_hand, _ = self.b.read()
      qdot, st = self.ctrl.step(self.qa, q_hand, T_goal, slack, through)
      self.qa = np.clip(self.qa + qdot * self.dt, q_arm - self.p.arm_lead, q_arm + self.p.arm_lead)
      self._tick(phase, holding=carrying)
      if st.pos_error < tol and st.rot_error < rot_tol and (through or st.speed < 0.01):
        break
    T_now, _ = self.b.tracked_pose()
    moved = float(np.linalg.norm(T_now[:3, 3] - T_goal[:3, 3])) if carrying else float("nan")
    self.log(f"[place] {phase}: {k * self.dt:.1f} s, controlled frame {1e3 * st.pos_error:.0f} mm / "
             f"{np.degrees(st.rot_error):.0f} deg from its goal, object {1e3 * moved:.0f} mm; "
             f"closest {1e3 * st.min_distance:.0f} mm beyond margin ({st.closest}); q {np.round(self.qa, 2).tolist()}"
             + (f", at limit: joints {lim}" if (lim := [j + 1 for j in range(6) if min(self.qa[j] - self.ctrl.q_min[j], self.ctrl.q_max[j] - self.qa[j]) < 0.02]) else ""))
    if must_reach and st.pos_error > max(3.0 * tol, 0.01):
      raise RuntimeError(f"{phase}: stopped {1e3 * st.pos_error:.0f} mm short of its goal ({st.closest})")

  def _ik(self, T_goal: np.ndarray, q0: np.ndarray, iters: int = 300):
    ctrl = self.ctrl
    m = ctrl.m
    q = np.clip(np.asarray(q0, float).copy(), ctrl.q_min, ctrl.q_max)
    for _ in range(iters):
      T = ctrl.palm_pose(q, self.qh)
      err = np.concatenate([T_goal[:3, 3] - T[:3, 3], _rotvec(T_goal[:3, :3] @ T[:3, :3].T)])
      if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 2e-3:
        break
      jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
      mujoco.mj_jacSite(m, ctrl.d, jp, jr, ctrl.site)
      J = np.vstack([jp[:, ctrl.arm_dof], jr[:, ctrl.arm_dof]])
      q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(6), err), -0.2, 0.2), ctrl.q_min, ctrl.q_max)
    T = ctrl.palm_pose(q, self.qh)
    return q, float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])), float(np.linalg.norm(_rotvec(T_goal[:3, :3] @ T[:3, :3].T)))

  def _unwrap(self, q: np.ndarray) -> np.ndarray:
    """Joints 1, 4 and 6 (continuous, +-2 pi range) shifted by whole turns towards the current joints."""
    q = q.copy()
    for j in (0, 3, 5):
      vals = [q[j] + 2.0 * np.pi * k for k in (-2, -1, 0, 1, 2)]
      vals = [v for v in vals if self.ctrl.q_min[j] <= v <= self.ctrl.q_max[j]] or [q[j]]
      q[j] = min(vals, key=lambda v: abs(v - self.qa[j]))
    return q

  def _choose_yaw(self, options: list[np.ndarray], releases: list[np.ndarray]) -> int:
    """Index of the placing orientation (with its release position) the arm reaches with the smallest joint change."""
    ctrl = self.ctrl
    T_obj, _ = self.b.tracked_pose()
    T_attach = np.linalg.inv(ctrl.palm_pose(self.qa, self.qh)) @ T_obj
    rng = np.random.default_rng(0)
    seeds = [self.qa.copy()] + [rng.uniform(ctrl.q_min, ctrl.q_max) for _ in range(max(12, 120 // len(options)))]
    weights = np.array([1.0, 1.5, 1.5, 0.7, 0.7, 0.3])
    costs = []
    for R, release in zip(options, releases, strict=True):
      goal = _pose(R, release) @ np.linalg.inv(T_attach)
      best = np.inf
      for seed in seeds:
        q, e_pos, e_rot = self._ik(goal, seed)
        if e_pos < 0.003 and e_rot < 0.02:
          best = min(best, float(np.abs(self._unwrap(q) - self.qa) @ weights))
      costs.append(best)
    self.log(f"[place] placing orientations: joint change {np.round(costs, 2).tolist()}")
    if not np.isfinite(min(costs)):
      raise RuntimeError("the release pose is out of reach in every placing orientation")
    return int(np.argmin(costs))

  # -- shelf placement ---------------------------------------------------------------------------
  def place_in_slot(self, q_arm, q_hand, slot_bottom: np.ndarray, along: np.ndarray, outward: np.ndarray) -> dict:
    """``slot_bottom``: where the object's frame origin goes when placed (base frame; for a frame at the centre
    of its bottom face, the slot centre at shelf height); ``along``: horizontal unit vector the object's x
    axis is to lie along (either sign); ``outward``: horizontal unit vector out of the facing."""
    p = self.p
    self.qa, self.qh = np.asarray(q_arm, float).copy(), np.asarray(q_hand, float).copy()
    closing = self.qh[:12] - self.open_hand[:12]
    self._squeeze = p.squeeze * np.sign(closing) * (np.abs(closing) > 0.1)
    along = np.asarray(along, float) / np.linalg.norm(along)
    outward = np.asarray(outward, float) / np.linalg.norm(outward)
    up = np.array([0.0, 0.0, 1.0])
    base = np.column_stack([along, np.cross(up, along), up])
    T_obj, _ = self.b.tracked_pose()
    approach = slot_bottom + p.approach_dist * outward + p.approach_lift * up
    insert = slot_bottom + p.insert_lift * up
    release = slot_bottom + p.release_lift * up
    # Placing orientations: the object's x axis along the facing (either way), turned about it by ``rolls`` (a box
    # with a square cross-section fits the same way on any of its long faces). The frame origin moves with the
    # roll so that the object's centre stays ``object_centre_z`` above the shelf.
    options, shifts = [], []
    for yaw in (0.0, np.pi):
      for roll in p.rolls:
        c, s_ = np.cos(roll), np.sin(roll)
        R = _yaw(base, yaw) @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
        options.append(R)
        shifts.append(p.object_centre_z * up - R @ np.array([0.0, 0.0, p.object_centre_z]))
    k = self._choose_yaw(options, [release + d for d in shifts])
    R_place, shift = options[k], shifts[k]
    approach, insert, release = approach + shift, insert + shift, release + shift
    travel_z = max(T_obj[2, 3], approach[2]) + p.travel_clear
    above = np.array([approach[0], approach[1], travel_z])

    fast = self.ctrl.p
    self.drive(_pose(T_obj[:3, :3], np.array([T_obj[0, 3], T_obj[1, 3], travel_z])), "rise", 0.03, 0.3, through=True)
    self.drive(_pose(R_place, above), "carry", 0.03, 0.10, through=True)
    self.drive(_pose(R_place, approach), "descend", 0.01, 0.05, through=p.through_descend)
    self.ctrl.p = replace(fast, v_const=p.slow_speed)
    try:
      # Along the facing the object may settle off its centre (the hand can stick out past an end of the object
      # when the grasp is off-centre, and the tall neighbour then blocks it): DB-R3 accepts 9 cm.
      play = p.along_play * np.abs(along)
      self.drive(_pose(R_place, insert), "insert", 0.004, 0.03, slack=play)
      self.drive(_pose(R_place, release), "lower", p.final_tol, p.final_rot_tol, slack=play)
      T_before, _ = self.b.tracked_pose()
      off = float(np.linalg.norm(T_before[:3, 3] - release))
      start = self.qh.copy()
      n = int(p.open_time / self.dt)
      for i in range(n):
        s = 0.5 * (1.0 - np.cos(np.pi * (i + 1) / n))
        self.qh = start + s * p.open_fraction * (self.open_hand - start)
        self._tick("open", holding=False)
      # From here the object is an obstacle like any other: the box it occupies now, so that the palm and fingers
      # rise and back out without dragging it (the obstacle list was made while it was in the hand).
      released = None
      if p.object_half is not None:
        T_rel, _ = self.b.tracked_pose()
        centre = T_rel[:3, 3] + T_rel[:3, :3] @ np.array([0.0, 0.0, p.object_centre_z])
        released = Box(tuple(centre), tuple(p.object_half), p.released_margin, p.released_margin, "released_object",
                       tuple(T_rel[:3, :3].ravel()))
        self.ctrl.boxes.append(released)
      # Straight up, slowly, before anything else: the fingers are still beside the object's faces.
      T_palm = self.ctrl.palm_pose(self.qa, self.qh)
      # The object is down: a retreat that the shelf above (or anything else) stops short is not a failure.
      self.drive(_pose(T_palm[:3, :3], T_palm[:3, 3] + p.retreat_up * up), "retreat_up", 0.006, 0.1, carrying=False,
                 must_reach=False)
      T_after, _ = self.b.tracked_pose()
      shift = float(np.linalg.norm(T_after[:3, 3] - T_before[:3, 3]))
      turn = float(np.degrees(np.linalg.norm(_rotvec(T_after[:3, :3] @ T_before[:3, :3].T))))
      self.log(f"[place] release: object moved {1e3 * shift:.1f} mm / {turn:.1f} deg while the hand opened and rose")
      if p.fast_retreat:
        self.ctrl.p = fast
      T_palm = self.ctrl.palm_pose(self.qa, self.qh)
      self.drive(_pose(T_palm[:3, :3], T_palm[:3, 3] + p.retreat_out * outward), "retreat_out", 0.015, 0.1,
                 carrying=False, through=p.fast_retreat, must_reach=False)
    finally:
      self.ctrl.p = fast
      self.ctrl.boxes = [b for b in self.ctrl.boxes if b.name != "released_object"]
    T_obj, _ = self.b.tracked_pose()
    return dict(release_offset=off, T_object=T_obj)
