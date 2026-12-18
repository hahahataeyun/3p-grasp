"""Goal-driven arm motion through the carry QP: the one motion primitive between grasping and releasing.

An agent gives goals (the held object's pose, or the palm's when nothing is held); ``Mover.move`` drives the arm to
each through ``tpg.reach.carry.CarryController`` (attraction to the goal, distance constraints of the hand, wrist
and held object against the scene's boxes, joint limits), and reports whether the goal was reached or where the
motion stalled and against what, so that the agent can add an intermediate goal. ``release`` opens the hand and
turns the released object into an obstacle; nothing else is scripted.

Goals are given for the object's centre (``centre_offset`` above its frame origin in its own frame), which is what
an agent reasons about; ``orientation_for`` picks, for a wanted yaw of the object's long axis, which of the
object's long faces goes down (boxes with a square cross-section) so that the arm can reach the final pose.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from tpg.deploy.supervisor import for_backend
from tpg.reach.carry import Box, CarryController, CarryParams
from tpg.reach.controller import _oriented_box_distance


def _rotvec(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, R.ravel())
  v = np.zeros(3)
  mujoco.mju_quat2Vel(v, q, 1.0)
  return v


def pose(R, p) -> np.ndarray:
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = R, p
  return T


def yaw_matrix(yaw: float) -> np.ndarray:
  c, s = np.cos(yaw), np.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class MoveResult:
  reached: bool
  pos_error: float  # [m] of the controlled frame
  rot_error: float  # [rad]
  object_error: float  # [m] of the tracked object against its goal (nan when nothing is held)
  closest: str  # the constraint pair nearest its margin at the end
  closest_mm: float  # its clearance beyond the margin [mm]
  seconds: float  # simulated time spent
  stalled: bool  # stopped short and not moving any more
  q_arm: tuple = ()  # commanded arm joints at the end [rad]
  at_limit: tuple = ()  # active joints (1-based) within 0.03 rad of a limit at the end
  lost: bool = False  # the held object left the grip during the move (it stopped there)

  cancelled: bool = False
  tracking: dict | None = None

  def summary(self) -> dict:
    return dict(reached=self.reached, error_mm=round(1e3 * self.pos_error, 1), error_deg=round(float(np.degrees(self.rot_error)), 1),
                object_error_mm=None if np.isnan(self.object_error) else round(1e3 * self.object_error, 1),
                stalled=self.stalled, closest=self.closest, closest_mm=round(self.closest_mm, 1), seconds=round(self.seconds, 2),
                q_arm=[round(float(v), 2) for v in self.q_arm], at_limit=list(self.at_limit), lost=self.lost,
                **({'tracking': self.tracking} if self.tracking else {}), **({"cancelled": True} if self.cancelled else {}))


class Mover:
  # During a held pass-through move, request a multiplier of the nominal speed each tick.
  speed_request: Callable[[float, float], float] | None = None
  _carry_scale: float | None = None
  _preload = None
  effort_hold = None  # class default too: code that builds a Mover without __init__ keeps the frozen-hand behaviour
  def __init__(self, backend, reach, boxes: list[Box], params: CarryParams | None = None, log=print, arm_lead: float = 0.10):
    """``backend``: read / tracked_pose / command; ``reach``: a ReachController for the object (model, sphere sets)."""
    self.b, self.log, self.arm_lead = backend, log, arm_lead
    self.params = params or CarryParams()
    self.ctrl = CarryController(reach, list(boxes), self.params)
    self.last_prediction = None
    if self.ctrl.rb:
      self.arm_lead = np.where(self.ctrl.torso, min(arm_lead, 0.05), arm_lead)
    self.dt = self.params.dt
    q_arm, q_hand, _ = backend.read()
    self.qa, self.qh = q_arm.copy(), q_hand.copy()
    self.core, self.squeeze, self.holding = None, np.zeros(12), False
    self.effort_hold = None  # optional tpg.deploy.effort_hold.EffortHold driving the hand while holding (see hold)
    self.grip_ref = None  # the object's pose in the palm frame when the grip was confirmed (see mark_grip)

  # -- state -------------------------------------------------------------------------------------
  def set_boxes(self, boxes: list[Box]) -> None:
    self.ctrl.boxes = list(boxes)

  def hold(self, core, q_arm_cmd, q_hand_cmd, open_hand, squeeze: float = 0.2, *, effort_hold=None,
           fingers=(1, 2, 3), grip: float = 0.7) -> None:
    """Take over after a grasp: the commanded joints, the grasp's ``GraspCore`` (grip hold) and an extra closing of
    the grasp fingers' targets (``squeeze`` rad along grip minus ``open_hand``).

    ``effort_hold`` (opt-in, default off): a ``tpg.deploy.effort_hold.EffortHold`` (or a theta vector / ``.npz`` path)
    that drives the hand targets from the measured joints and motor effort on every tick from now until ``release``
    / ``open_fully``, starting from ``q_hand_cmd`` (``fingers``, ``grip`` as in the grasp). It replaces both the
    core's grip hold and ``squeeze``, so it needs ``core=None``."""
    self._carry_scale = None
    self._preload = None
    self.qa, self.qh = np.asarray(q_arm_cmd, float).copy(), np.asarray(q_hand_cmd, float).copy()
    closing = self.qh[:12] - np.asarray(open_hand, float)[:12]
    self.core, self.squeeze, self.holding = core, squeeze * np.sign(closing) * (np.abs(closing) > 0.1), True
    self.effort_hold = None
    if effort_hold is not None:
      from tpg.deploy import effort_hold as eh

      if core is not None:
        raise ValueError("effort_hold replaces the grasp core's grip hold: pass core=None")
      if not isinstance(effort_hold, eh.EffortHold):
        theta = eh.load(effort_hold) if isinstance(effort_hold, (str, Path)) else effort_hold
        effort_hold = eh.EffortHold(theta, dt=self.dt)
      _, q_hand, effort = self.b.read()
      effort_hold.reset(self.qh, q_hand, effort, fingers, grip)
      self.squeeze = np.zeros(12)
      self.effort_hold = effort_hold

  def normal_preload(self, asset) -> dict:
    """Schedule one bounded preload on a fresh RB13 hold, returning live diagnostics."""
    from tpg.deploy.normal_hold import NormalHold

    if self._preload is not None:
      raise ValueError("normal preload already scheduled")
    preload = NormalHold(self, asset)
    if preload.info["applied"]:
      self._preload = preload
    return preload.info

  def palm_pose(self) -> np.ndarray:
    return self.ctrl.palm_pose(self.qa, self.qh)

  def _object_in_palm(self) -> np.ndarray:
    q_arm, q_hand, _ = self.b.read()
    T_obj, _ = self.b.tracked_pose()
    return np.linalg.inv(self.ctrl.palm_pose(q_arm, q_hand)) @ T_obj

  def mark_grip(self) -> None:
    """Remember where the object sits in the palm now; moves then watch it (``grip_drift``)."""
    self.grip_ref = self._object_in_palm()

  def grip_drift(self) -> tuple[float, float]:
    """How far the object has moved in the palm since ``mark_grip``: (metres, radians)."""
    if self.grip_ref is None:
      return 0.0, 0.0
    T = self._object_in_palm()
    dR = self.grip_ref[:3, :3].T @ T[:3, :3]
    return float(np.linalg.norm(T[:3, 3] - self.grip_ref[:3, 3])), float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))

  def confirm_grip(self, seconds: float = 1.2, *, window: float = 0.25, settle_tol: float = 0.003,
                   settle_rot: float = 0.035, drift_tol: float = 0.030, drift_rot: float = 0.60) -> tuple[bool, float, float]:
    """Hold still for up to ``seconds``: the grip is confirmed once the object stops moving in the palm (at most
    ``settle_tol`` / ``settle_rot`` over a ``window``) while still near where it was gripped (``drift_tol`` /
    ``drift_rot`` since ``mark_grip``; a carton may turn into a hanging pose in the pinch and stay there). On
    success the settled pose becomes the reference that moves watch. Returns (ok, drift, turn) since the grip."""
    n = max(int(window / self.dt), 1)
    d = r = 0.0
    for _ in range(max(int(round(seconds / window)), 1)):
      T0 = self._object_in_palm()
      for _ in range(n):
        self._tick()
      T1 = self._object_in_palm()
      dR = T0[:3, :3].T @ T1[:3, :3]
      settled = (float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])) < settle_tol
                 and float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))) < settle_rot)
      d, r = self.grip_drift()
      if d > drift_tol or r > drift_rot:
        return False, d, r
      if settled:
        self.mark_grip()
        return True, d, r
    return False, d, r

  def _tick(self) -> None:
    _, q_hand, effort = self.b.read()
    if self._preload is not None:
      self._preload.advance(self)
    elif self.holding and self.effort_hold is not None:
      self.qh = self.effort_hold.step(q_hand, effort)
    elif self.holding and self.core is not None:
      self.qh[:12] = self.core.grip_hold(q_hand[:12]) + self.squeeze
    self.b.command(self.qa.copy(), self.qh.copy())

  # -- the primitive -----------------------------------------------------------------------------
  def move(self, T_goal: np.ndarray, *, speed: float = 0.3, fine: bool = False, tol: float | None = None,
           rot_tol: float | None = None, timeout: float = 10.0, stall_time: float = 1.0,
           slip_tol: float = 0.030, slip_rot: float = 0.80, q_ref: np.ndarray | None = None,
           w_joint: float | None = None, isaac_command=None, tracking="off") -> MoveResult:
    """Controlled frame (the held object, attached now from its tracked pose; else the palm) to ``T_goal`` (base
    frame, the frame origin's pose). ``fine``: end when within ``tol`` / ``rot_tol`` and at rest (default 2 mm / 1
    deg), with the speed ramped down near the goal; otherwise pass through at speed once within ``tol`` (default
    30 mm / 29 deg: the turn may finish on the way to a later goal). Stops early when it has made no progress for
    ``stall_time``. While holding with a marked grip, it also stops (``lost``) as soon as the object moves more than
    ``slip_tol`` / ``slip_rot`` in the palm: the arm never carries on without the object. (A carton pinched off its
    centre pivots slowly in the hand, ~1 deg/s; at 20 degrees the watch opened the hand on a box that was still held,
    which then fell. Each move re-attaches the object where it is, so the turn is not the danger: falling is.)"""
    tol = tol if tol is not None else (0.002 if fine else 0.03)
    rot_tol = rot_tol if rot_tol is not None else (0.017 if fine else 0.5)  # passing through, the turn may finish later
    self.ctrl.p = replace(self.params, v_const=speed)
    T_obj, _ = self.b.tracked_pose()
    request = self.speed_request if self.holding and not fine and q_ref is None else None
    # attach clears acceleration history. Keep it only across consecutive live pass-through goals,
    # while still dropping the held QP solution so the new goal and constraints are solved immediately.
    continuing = request is not None and self._carry_scale is not None
    scale = self._carry_scale if continuing else 1.0
    previous = self.ctrl._qdot_prev.copy() if continuing else None
    self._carry_scale = None
    self.ctrl.attach(self.qa, self.qh, T_obj if self.holding else None)
    if previous is not None:
      self.ctrl._qdot_prev = previous
    if q_ref is not None and getattr(self.ctrl, "rb", False):
      self.last_prediction = self._predict_retry(T_goal, speed, fine, tol, rot_tol, timeout, stall_time, q_ref, w_joint)
      if not self.last_prediction["approved"]:
        self.log(f"[carry] skipped joint retry {self.last_prediction}")
        T = self.ctrl.frame(self.qa, self.qh)
        e = float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3]))
        r = float(np.linalg.norm(_rotvec(T_goal[:3, :3] @ T[:3, :3].T)))
        return MoveResult(False, e, r, e if self.holding else float("nan"), "retry skipped", 0., 0., True,
                          tuple(self.qa), self._at_limit())
    best, since_best, st = np.inf, 0.0, None
    best_joint = np.inf
    k, lost, cancelled = 0, False, False
    supervisor = for_backend(self.b)
    if supervisor:
      supervisor.begin("carry")
    budget = int(timeout / self.dt)
    steps = budget if request is None else 2 * budget
    # The R3 Isaac caller alone supplies this callback. Do not precompute for alternate waypoints,
    # joint retries, hand feedback or a backend without the explicit post-launch extension.
    overlap = (isaac_command is not None and not supervisor and self.holding and self.core is None
               and self.effort_hold is None and q_ref is None)
    telemetry = None
    if tracking in ("1", "monitor") and self.ctrl.rb and self.holding and not fine and q_ref is None:
      telemetry = dict(mode=tracking, clipped_ticks=0, near_ticks=0)
      measured_prev = None
      velocity = np.zeros_like(self.qa)
      peak = np.zeros_like(self.qa)
      lost_motion = np.zeros_like(self.qa)
    prepared = None
    for k in range(steps):
      if request is not None:
        target = float(request(scale, speed))
        if not np.isfinite(target):
          target = 1.0
        target = min(2.0, max(0.5, target))
        # Slew by one multiplier per simulated second. Scale only the Cartesian objectives.
        scale = min(scale + self.dt, max(scale - self.dt, target))
        self.ctrl.p = replace(self.params, v_const=speed * scale, w_max=self.params.w_max * scale)
        budget -= min(scale, 1.0)  # allow extra time at low speed, never cut short a constrained move
      q_arm, q_hand, _ = self.b.read()
      if self.ctrl.sweep is not None:
        self.ctrl.sweep.measured = q_arm
      # The rigid prediction has no servo lag. Use live measurements only on held
      # pass-through moves, outside the joint-reference retry and fine placement.
      if self.params.lead_damping and self.ctrl.rb and self.holding and not fine and q_ref is None:
        self.ctrl.lead_ratio = (self.qa - q_arm) / np.maximum(self.arm_lead, 1e-9)
      if telemetry is not None:
        if measured_prev is not None:
          velocity += (self.dt / (.04 + self.dt)) * ((q_arm - measured_prev) / self.dt - velocity)
        measured_prev = q_arm.copy()
        error = self.qa - q_arm
        peak = np.maximum(peak, abs(error))
        if tracking == "1":
          # Project measured velocity over 80 ms. Only restrict motion towards
          # a lead boundary, never require a moving joint to keep moving.
          self.ctrl.tracking_bounds = (np.minimum(0., velocity - (self.arm_lead + error) / .08),
                                       np.maximum(0., velocity + (self.arm_lead - error) / .08))
      if supervisor and supervisor.active:
        waypoint = T_goal.copy()
        waypoint[:3, 3] = supervisor.active["xyz"]
        qdot, st = self.ctrl.step(self.qa, q_hand, waypoint, through=True, q_ref=q_ref, w_joint=w_joint)
        # Success, fallback and telemetry must always refer to the original goal.
        frame = self.ctrl.frame(self.qa, q_hand)
        st = replace(st, pos_error=float(np.linalg.norm(frame[:3, 3] - T_goal[:3, 3])))
      elif prepared is not None:
        qdot, st = self.ctrl.step(self.qa, q_hand, T_goal, through=not fine, prepared=prepared)
        prepared = None
      else:
        qdot, st = self.ctrl.step(self.qa, q_hand, T_goal, through=not fine, q_ref=q_ref, w_joint=w_joint)
      desired = self.qa + qdot * self.dt
      self.qa = np.clip(desired, q_arm - self.arm_lead, q_arm + self.arm_lead)
      if telemetry is not None:
        lost_motion += abs(desired - self.qa)
        for label, mask in (("near", abs(error) >= .95 * self.arm_lead), ("clipped", abs(desired - self.qa) > 1e-9)):
          if mask.any():
            telemetry[label + "_ticks"] += 1
            if telemetry[label + "_ticks"] == 1:
              j = int(np.flatnonzero(mask)[0])
              telemetry["first_" + label] = dict(seconds=k * self.dt, joint=j + 1, v=float(qdot[j]),
                                                  measured_v=float(velocity[j]), remaining_mm=1000 * st.pos_error)
      check_slip = self.holding and self.grip_ref is not None and k % 5 == 0
      converged = st.pos_error < tol and st.rot_error < rot_tol and (not fine or st.speed < 0.005)
      if (overlap and not converged and not check_slip and k + 1 < steps and budget > 1e-9
          and since_best + self.dt <= stall_time and self.ctrl.needs_solve()):
        def prepare(hand=q_hand):
          nonlocal prepared
          prepared = self.ctrl.prepare_collisions(self.qa, hand)

        if self._preload is not None:
          self._preload.advance(self)
        isaac_command(self.qa.copy(), self.qh.copy(), during_physics=prepare)
      else:
        self._tick()
      if check_slip:
        d, r = self.grip_drift()
        if d > slip_tol or r > slip_rot:
          lost = True
          self.qa = self.b.read()[0].copy()  # stop where the arm is
          break
      if converged:
        break
      score = st.pos_error + 0.05 * st.rot_error
      # Following a joint reference the path is curved in Cartesian space and the error may grow for a while:
      # getting closer to the reference configuration is progress too.
      jd = float(np.abs(np.asarray(q_ref) - self.qa).sum()) if q_ref is not None else np.inf
      if score < best - 1e-3 or jd < best_joint - 0.01:
        best, since_best = min(best, score), 0.0
        best_joint = min(best_joint, jd)
      else:
        since_best += self.dt
      if supervisor:
        changed = supervisor.carry_tick(k * self.dt, self.ctrl, self.qa, q_hand, T_goal, not fine,
                                        q_ref, w_joint, score, st.closest)
        if supervisor.cancelled:
          cancelled = True
          self.qa = self.b.read()[0].copy()
          break
        if changed or supervisor.active:
          since_best = 0.0  # bounded detour, still subject to the original move timeout
      if since_best > stall_time or (request is not None and budget <= 1e-9):
        break
    reached = not cancelled and not lost and st.pos_error < max(tol, 0.004) * 1.5 and st.rot_error < rot_tol * 1.5
    if request is not None and reached:
      self._carry_scale = scale
    if supervisor:
      supervisor.now = k * self.dt
      supervisor.end("cancelled" if cancelled else "lost" if lost else "reached" if reached else "invalidated")
    obj_err = float("nan")
    if self.holding:
      T_now, _ = self.b.tracked_pose()
      obj_err = float(np.linalg.norm(T_now[:3, 3] - T_goal[:3, 3]))
    if telemetry is not None:
      telemetry.update(peak_mrad=np.round(1000 * peak, 2).tolist(),
                       clipped_mrad=np.round(1000 * lost_motion, 2).tolist(), last_progress_s=(k + 1) * self.dt - since_best)
    return MoveResult(reached=bool(reached), pos_error=st.pos_error, rot_error=st.rot_error, object_error=obj_err,
                      closest=st.closest, closest_mm=1e3 * st.min_distance, seconds=(k + 1) * self.dt,
                      stalled=bool(not reached and since_best > stall_time), q_arm=tuple(self.qa),
                      at_limit=self._at_limit(),
                      lost=lost, cancelled=cancelled, tracking=telemetry)

  def _at_limit(self):
    return tuple(j + 1 for j in range(len(self.qa))
                 if min(self.qa[j] - self.ctrl.q_min[j], self.ctrl.q_max[j] - self.qa[j]) < 0.03)

  def _trial_controller(self):
    reach = copy(self.ctrl.r)
    reach.data = copy(reach.data)
    trial = CarryController(reach, self.ctrl.boxes, self.params)
    trial.robot_points = self.ctrl.robot_points
    # Predict under the live controller's own cost: its posture damping and an opt-in cost hook that can be cloned
    # (tpg.reach.posture_pref.PostureHook). Without a hook, unchanged.
    hook = getattr(self.ctrl, "cost_hook", None)
    if hook is not None and hasattr(hook, "clone"):
      trial.posture = self.ctrl.posture.copy()
      trial.cost_hook = hook.clone(trial)
    return trial

  def _predict_retry(self, goal, speed, fine, tol, rot_tol, timeout, stall_time, q_ref, w_joint):
    """Roll out the retry on a separate rigid grip. Never send speculative commands to the backend."""
    if not self.params.rb_retry:
      return dict(approved=False, reason="disabled")
    qa, qh, _ = self.b.read()
    trial = self._trial_controller()
    trial.p = replace(self.params, v_const=speed)
    trial.attach(qa, qh, self.b.tracked_pose()[0] if self.holding else None)
    q = self.qa.copy()
    minimum, pair = np.inf, ""
    best = joint_best = np.inf
    stalled = 0.
    reason = "timeout"
    for _ in range(int(timeout / self.dt)):
      dq, status = trial.step(q, qh, goal, through=not fine, q_ref=q_ref, w_joint=w_joint)
      if status.raw_distance < minimum:
        minimum, pair = status.raw_distance, status.raw_pair
      if minimum < 0 or not trial.last_solve[0]:
        reason = "penetration" if minimum < 0 else "infeasible"
        break
      q += dq * self.dt
      if np.any(q < trial.q_min - 1e-6) or np.any(q > trial.q_max + 1e-6):
        reason = "joint limit"
        break
      if status.pos_error < tol and status.rot_error < rot_tol and (not fine or status.speed < 0.005):
        reason = "reached"
        break
      score = status.pos_error + 0.05 * status.rot_error
      jd = float(np.abs(q_ref - q).sum())
      if score < best - 1e-3 or jd < joint_best - 0.01:
        best, joint_best, stalled = min(best, score), min(joint_best, jd), 0.
      else:
        stalled += self.dt
      if stalled > stall_time:
        reason = "stall"
        break
    return dict(approved=reason == "reached", reason=reason, pair=pair,
                min_raw_mm=float(1e3 * minimum) if np.isfinite(minimum) else None)

  def release(self, open_hand, *, fraction: float = 0.6, seconds: float = 1.0, object_half=(0.07, 0.025, 0.025),
              centre_offset=(0.0, 0.0, 0.025), margin: float = 0.004, measured_unload_s: float = 0.0) -> np.ndarray:
    """Open partway towards ``open_hand`` and register the released pose as an obstacle. Optionally spend the
    first ``measured_unload_s`` of the same release moving to the measured hand posture to unload the grasp.
    The split rounds to the nearest tick, reserving at least one tick for each segment."""
    start = self.qh.copy()
    base = self._preload.base if self._preload is not None else start
    if not np.isfinite(measured_unload_s) or measured_unload_s < 0:
      raise ValueError("measured_unload_s must be finite and nonnegative")
    if measured_unload_s and (not np.isfinite(seconds) or measured_unload_s >= seconds):
      raise ValueError("measured_unload_s must be shorter than the finite release duration")
    n = max(int(seconds / self.dt), 1)
    if measured_unload_s:
      if n < 2:
        raise ValueError("measured unloading requires at least two release ticks")
      opened = np.asarray(open_hand, float)
      measured = np.array(self.b.read()[1], dtype=float, copy=True)
      if start.ndim != 1 or not start.size or opened.shape != start.shape or measured.shape != start.shape:
        raise ValueError("release hand vectors must have the same nonempty 1D shape")
      if not np.isfinite([start, opened, measured]).all() or not np.isscalar(fraction) or not np.isfinite(fraction):
        raise ValueError("release hand vectors and fraction must be finite")
      target = base + fraction * (opened - base)
      if not np.isfinite(target).all():
        raise ValueError("release target must be finite")
      split = min(n - 1, max(1, round(measured_unload_s / self.dt)))
      segments = ((start, measured, split), (measured, target, n - split))
    elif self._preload is not None:
      segments = ((start, base + fraction * (np.asarray(open_hand, float) - base), n),)
    self.holding, self.effort_hold = False, None
    if measured_unload_s or self._preload is not None:
      self._preload = None
      for initial, final, steps in segments:
        for i in range(1, steps + 1):
          s = 0.5 * (1.0 - np.cos(np.pi * i / steps))
          self.qh = (1.0 - s) * initial + s * final
          self.b.command(self.qa.copy(), self.qh.copy())
    else:
      for i in range(n):
        s = 0.5 * (1.0 - np.cos(np.pi * (i + 1) / n))
        self.qh = start + s * fraction * (np.asarray(open_hand, float) - start)
        self.b.command(self.qa.copy(), self.qh.copy())
    T_rel, _ = self.b.tracked_pose()
    centre = T_rel[:3, 3] + T_rel[:3, :3] @ np.asarray(centre_offset, float)
    box = (tuple(centre), tuple(object_half), tuple(T_rel[:3, :3].ravel()))
    # The fingertips may still touch it: a margin they are already inside would make the QP push the hand sideways
    # (which the arm alone cannot) and freeze it. Allow where they are now, never closer.
    self.ctrl._set(self.qa, self.qh)
    r = self.ctrl.r
    gap = min(_oriented_box_distance(r._world_points(e)[1], box)[0] - r._world_points(e)[2] for e in r.hand_points)
    m = min(margin, gap - 0.002)
    self.ctrl.boxes.append(Box(box[0], box[1], m, m, "released_object", box[2]))
    return T_rel

  def open_fully(self, open_hand, seconds: float = 0.6) -> None:
    self._preload = None
    self.effort_hold = None  # the hand is opening: no more grip feedback
    start = self.qh.copy()
    n = max(int(seconds / self.dt), 1)
    for i in range(n):
      self.qh = start + (i + 1) / n * (np.asarray(open_hand, float) - start)
      self.b.command(self.qa.copy(), self.qh.copy())

  # -- orientation -------------------------------------------------------------------------------
  def _ik(self, T_goal: np.ndarray, q0: np.ndarray, iters: int = 300):
    ctrl, m = self.ctrl, self.ctrl.m
    q = np.clip(np.asarray(q0, float).copy(), ctrl.q_min, ctrl.q_max)
    if ctrl.rb:
      iters = min(iters, 100)
      inv = 1 / ctrl.posture
    for _ in range(iters):
      T = ctrl.palm_pose(q, self.qh)
      err = np.concatenate([T_goal[:3, 3] - T[:3, 3], _rotvec(T_goal[:3, :3] @ T[:3, :3].T)])
      if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 2e-3:
        break
      jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
      mujoco.mj_jacSite(m, ctrl.d, jp, jr, ctrl.site)
      J = np.vstack([jp[:, ctrl.arm_dof], jr[:, ctrl.arm_dof]])
      if ctrl.rb:
        # Damped minimum weighted norm, re-solve without joints pushing into a stop.
        w = inv.copy()
        for _active in range(len(q)):
          JT = J.T * w[:, None]
          dq = JT @ np.linalg.solve(J @ JT + 0.025**2 * np.eye(6), err)
          blocked = ((q <= ctrl.q_min) & (dq < 0)) | ((q >= ctrl.q_max) & (dq > 0))
          if not blocked.any():
            break
          w[blocked] = 0.
        if np.max(np.abs(dq)) < 1e-7:
          break
        q = np.clip(q + dq / max(1., np.max(np.abs(dq)) / 0.3), ctrl.q_min, ctrl.q_max)
        continue
      q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(6), err), -0.2, 0.2), ctrl.q_min, ctrl.q_max)
    T = ctrl.palm_pose(q, self.qh)
    return q, float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])), float(np.linalg.norm(_rotvec(T_goal[:3, :3] @ T[:3, :3].T)))

  def _rb_starts(self, seeds):
    rng = np.random.default_rng(0)
    ready = self.ctrl.robot_spec.ready_arm
    yield self.qa.copy()
    yield ready.copy()
    for i in range(seeds):
      q = rng.uniform(self.ctrl.q_min, self.ctrl.q_max)
      if i % 2:
        q = 0.5 * (ready + q)
      yield q

  def _rb_cost(self, q, reference, room_weight=10.):
    ctrl = self.ctrl
    span = ctrl.q_max - ctrl.q_min
    room = np.minimum(q - ctrl.q_min, ctrl.q_max - q) / span
    return float(np.sum(ctrl.posture * ((q - reference) / span)**2) +
                 room_weight * np.sum(np.maximum(0., 0.12 - room)**2))

  def orientation_for(self, yaw: float, centre_goal: np.ndarray, centre_offset=(0.0, 0.0, 0.025),
                      rolls=(0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi), seeds: int = 15,
                      below_weight: float = 200.0, wrist_room: float = 1.2, room_weight: float = 10.0):
    """Of the held object's orientations with its x axis at ``yaw`` (either way) and one of its long faces down
    (``rolls`` about x), the one whose pose at ``centre_goal`` the arm reaches with the smallest joint change plus
    ``below_weight`` [1/m] times how far the hand then reaches below the object's bottom (1 cm costs as much as
    2 rad of joint change), plus ``room_weight`` per radian that wrist joints 4 and 6 come closer than ``wrist_room``
    to a limit there. Returns (R, q): the orientation and the arm configuration found for it (None, None if none)."""
    # For TPG_RB_CLEARANCE=1, pass the actual corrected centre as centre_goal.
    # Keep trial FK, acceleration history and solver caches off the live controller.
    clearance = self.ctrl.rb and os.getenv("TPG_RB_CLEARANCE") == "1"
    planner = self
    if clearance:
      planner = copy(self)
      planner.ctrl = self._trial_controller()
    T_obj, _ = self.b.tracked_pose()
    T_attach = np.linalg.inv(planner.palm_pose()) @ T_obj
    if self.ctrl.rb:
      starts = list(self._rb_starts(seeds))
    else:
      rng = np.random.default_rng(0)
      starts = [self.qa.copy()] + [rng.uniform(self.ctrl.q_min, self.ctrl.q_max) for _ in range(seeds)]
      weights = np.array([1.0, 1.5, 1.5, 0.7, 0.7, 0.3])
    best = (np.inf, None, None)
    for flip in (0.0, np.pi):
      for roll in rolls:
        c, s = np.cos(roll), np.sin(roll)
        R = yaw_matrix(yaw + flip) @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        goal = pose(R, centre_goal - R @ np.asarray(centre_offset, float)) @ np.linalg.inv(T_attach)
        for q0 in starts:
          q, e_pos, e_rot = planner._ik(goal, q0)
          if e_pos < 0.003 and e_rot < 0.02:
            # How far the hand reaches below the object's bottom there: a hand that grips the object tilted hangs
            # below it on one side, and then cannot set it down on a board (it stalls at the board's margin).
            below = max(0.0, (centre_goal[2] - centre_offset[2]) - planner._hand_lowest(q))
            if self.ctrl.rb:
              cost = self._rb_cost(q, self.qa, room_weight) + below_weight * below
              if clearance and cost < best[0]:
                # The carton is meant to touch the shelf. Rank by robot and
                # self-collision slack only, at 0.5 cost per missing millimetre.
                planner.ctrl.attach(q, self.qh, None)
                _, status = planner.ctrl.step(q, self.qh, goal)
                cost += 500 * max(0., -status.min_distance)
            else:
              room = sum(max(0.0, wrist_room - min(q[j] - self.ctrl.q_min[j], self.ctrl.q_max[j] - q[j])) for j in (3, 5))
              cost = float(np.abs(q - self.qa) @ weights) + below_weight * below + room_weight * room
            if cost < best[0]:
              best = (cost, R, q)
    return best[1], best[2]

  def ik_for(self, T_object_goal: np.ndarray, q_seed: np.ndarray) -> np.ndarray | None:
    """Arm configuration putting the held object at ``T_object_goal``, found from ``q_seed`` (and from the seed with
    a wrist joint turned a full turn either way); None if the IK does not converge."""
    T_obj, _ = self.b.tracked_pose()
    T_attach = np.linalg.inv(self.palm_pose()) @ T_obj
    goal = T_object_goal @ np.linalg.inv(T_attach)
    best = None
    if self.ctrl.rb:
      if not self.params.rb_retry:
        return None
      for seed in (q_seed, *self._rb_starts(10)):
        q, e_pos, e_rot = self._ik(goal, seed)
        if e_pos < 0.005 and e_rot < 0.03:
          cost = self._rb_cost(q, q_seed)
          if best is None or cost < best[0]:
            best = (cost, q)
      return None if best is None else best[1]
    for dj in ((0, 0.0), (3, 2 * np.pi), (3, -2 * np.pi), (5, 2 * np.pi), (5, -2 * np.pi)):
      q0 = np.asarray(q_seed, float).copy()
      q0[dj[0]] += dj[1]
      if not (self.ctrl.q_min[dj[0]] <= q0[dj[0]] <= self.ctrl.q_max[dj[0]]):
        continue
      q, e_pos, e_rot = self._ik(goal, q0)
      if e_pos < 0.005 and e_rot < 0.03:
        d = float(np.abs(q - q_seed).sum())
        if best is None or d < best[0]:
          best = (d, q)
    return None if best is None else best[1]

  def _hand_lowest(self, q_arm) -> float:
    """Lowest point of the hand's collision spheres (base frame z) with the arm at ``q_arm``."""
    self.ctrl._set(q_arm, self.qh)
    r = self.ctrl.r
    return min(float((r._world_points(e)[1][:, 2] - r._world_points(e)[2]).min()) for e in r.hand_points)
