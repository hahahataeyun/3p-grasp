"""Safety filter between the pipeline and the robot, modelled on the existing deployment on this
arm (its safety filter and rig thresholds).

The lesson recorded there (2026-10-13): the commanded fingertips stayed 6 mm above the table
while the measured ones pressed 4 mm into it (finger tracking error, table height off by 6 mm,
hand-eye error of about 9 mm), no guard fired and a person hit the E-stop. Hence guards on the
COMMANDED target and, separately, on the MEASURED state, and a hold that takes the arm's servo
lag back instead of executing it.

Every tick, on the target about to be sent (all heights are above the table top):
  * fingertip floor: a finger whose tip would be below ``fingertip_min_z`` and lower than in the
    last sent target keeps its last sent joints ("finger_floor_hold"); if the arm is what lowers
    it, the arm target is frozen ("arm_freeze");
  * rigid floor: palm, wrist and finger-base points must stay ``palm_min_z`` above the table (the
    arm is stiff, the fingers are current-limited): otherwise "arm_freeze";
  * workspace box (keeps the robot away from the cameras and the cage): otherwise "arm_freeze";
  * slow descent: within ``slow_zone_z`` of the table the arm may lower the fingertips at most at
    ``slow_descent``, so that the guards below can react before the hand has travelled far.
  A target that is already too low may still move, as long as it does not go lower.
On the measured state:
  * measured fingertip below ``measured_fingertip_min_z`` or rigid point below
    ``measured_palm_min_z``: ARM HOLD ("measured_contact_hold");
  * near the table (lowest measured fingertip below ``press_zone_z``): arm joint effort on joints
    2 and 3 more than ``press_effort_delta_nm`` away from its value on entering the zone: ARM HOLD
    ("press_hold");
  * arm joint effort more than ``effort_delta_max_nm`` from its value at the start: hold, then stop;
  * finger joint effort above ``hand_contact_fraction`` of its limit in a phase where the fingers
    should touch nothing (reach, lower, retreat): ARM HOLD ("hand_contact_hold"), then stop;
  * arm tracking error above ``max_arm_tracking_err_rad``: stop.
  ARM HOLD: the new arm target is used only if it lowers neither the lowest fingertip nor the
  lowest rigid point; otherwise the target steps back towards the measured arm position.
Holds that persist (``*_stop_ticks``) raise ``SafetyStop``; the caller keeps the last targets.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from tpg.robot import xarm6_wuji as rw


class SafetyStop(RuntimeError):
  pass


@dataclass(frozen=True)
class SafetyConfig:
  # "essential" (default, by the operator's decision: a person holds the E-stop throughout):
  # only the checks on the COMMANDED target that keep the arm from driving the hand into the
  # table or out of the workspace, the slow descent, the step limits and the tracking-error
  # stop. "full" adds the guards that read currents and torques (unexpected finger contact,
  # arm press and effort, measured contact) and the stop after a long hold; on the robot these
  # stopped runs that were touching nothing.
  level: str = "essential"
  table_z: float = 0.0  # table top in the arm base frame [m]
  fingertip_min_z: float = 0.005  # commanded fingertip ends [m above the table]
  palm_min_z: float = 0.030  # commanded palm / wrist / finger-base points
  measured_fingertip_min_z: float = 0.0
  measured_palm_min_z: float = 0.030
  measured_contact_stop_ticks: int = 30
  freeze_stop_ticks: int = 150
  press_zone_z: float = 0.060  # the existing deployment uses 0.02; wider here so that a table 2-4 cm higher than believed is still inside it
  # The existing deployment uses 6 N m over 6 ticks at a quarter of our reaching speed. Here the
  # torque beyond the model's gravity torque moves by -14..+5 N m in free air (first runs on
  # the robot: the real arm reads about 1.5 x the model's gravity torque when stretched out),
  # and 6 N m stopped a reach with the fingertips 41 mm above the table and no finger loaded.
  press_effort_delta_nm: tuple = (20.0, 20.0)  # joints 2 and 3
  press_effort_avg_ticks: int = 15
  press_stop_ticks: int = 12
  effort_delta_max_nm: tuple = (30.0, 35.0, 30.0, 15.0, 15.0, 15.0)
  effort_stop_ticks: int = 12
  # Unexpected finger contact: while the fingers are not supposed to touch anything (reaching,
  # lowering, retreating) a finger joint effort above this fraction of its limit means the hand
  # is against something (the table, or the object being pushed). This does not depend on where
  # the table is believed to be.
  hand_contact_fraction: float = 0.6
  hand_contact_stop_ticks: int = 15
  hand_stop_margin: float = 0.08  # [rad] joints commanded this close to a soft limit are not judged
  max_arm_tracking_err_rad: float = 0.25
  tracking_stop_ticks: int = 30
  max_arm_step_rad: float = 0.03  # per tick
  # Slow descent near the table: below ``slow_zone_z`` the lowest fingertip may come down at most
  # ``slow_descent`` (arm motion only). The guards above need about 0.1 s to react; at reaching
  # speed the hand would be 2-3 cm further down by then, at 3 cm/s it is 3 mm.
  slow_zone_z: float = 0.060
  slow_descent: float = 0.03  # [m/s]
  dt: float = 0.01
  # Box for every robot point, arm base frame (the existing deployment's camera keep-out box).
  workspace_min: tuple = (-0.25, -0.65, -0.05)
  workspace_max: tuple = (0.85, 0.65, 0.635)


class SafetyFilter:
  def __init__(self, cfg: SafetyConfig, log=print):
    self.cfg, self.log = cfg, log
    self.model = rw.compile_model()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.arm_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS)
    self.arm_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in rw.ARM_JOINTS])
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.tips = [m.site(f"right_finger{f}_tip").id for f in range(1, 6)]
    self.rigid_sites = [m.site(rw.PALM_SITE).id]
    self.rigid_bodies = [m.body(n).id for n in ("link5", "link6", rw.PALM_BODY)]
    self.rigid_bodies += [m.body(f"right_finger{f}_link1").id for f in range(1, 6)]
    self.box_bodies = [m.body(f"link{i}").id for i in range(2, 7)]
    lo, hi = rw.hand_soft_limits()
    self.hand_lower, self.hand_upper = np.asarray(lo, float), np.asarray(hi, float)
    self.hand_effort_seen = np.zeros(20)
    self.events: dict[str, int] = {}
    self.reset()

  def reset(self) -> None:
    self.last_arm = self.last_hand = self.prev_cmd = None
    self.freeze_streak = self.measured_streak = self.press_streak = 0
    self.effort_streak = self.tracking_streak = self.hand_streak = 0
    self.effort0 = None
    self.press_base = None
    self.press_window: deque = deque(maxlen=self.cfg.press_effort_avg_ticks)
    self._warned_effort = False

  # -- kinematics --------------------------------------------------------------------------------
  def _points(self, q_arm, q_hand):
    """(fingertip heights (5,), lowest rigid point height, box points (n,3)), heights above the table."""
    d = self.data
    d.qpos[self.arm_adr], d.qpos[self.hand_adr] = q_arm, q_hand
    mujoco.mj_kinematics(self.model, d)
    tips = np.array([d.site_xpos[s][2] for s in self.tips]) - self.cfg.table_z
    rigid = min([d.site_xpos[s][2] for s in self.rigid_sites] + [d.xpos[b][2] for b in self.rigid_bodies])
    box = np.array([d.xpos[b] for b in self.box_bodies + self.rigid_bodies] + [d.site_xpos[s] for s in self.tips])
    return tips, float(rigid - self.cfg.table_z), box

  def _gravity(self, q_arm, q_hand) -> np.ndarray:
    """Arm joint torques that hold the robot still at this posture, from the model [N m]."""
    d = self.data
    d.qpos[self.arm_adr], d.qpos[self.hand_adr] = q_arm, q_hand
    d.qvel[:] = 0.0
    mujoco.mj_fwdPosition(self.model, d)
    mujoco.mj_fwdVelocity(self.model, d)
    return d.qfrc_bias[self.arm_dof].copy()

  def _outside(self, box: np.ndarray) -> float:
    lo, hi = np.asarray(self.cfg.workspace_min), np.asarray(self.cfg.workspace_max)
    return float(np.maximum(np.maximum(lo - box, box - hi), 0.0).max())

  def _event(self, name: str) -> None:
    self.events[name] = self.events.get(name, 0) + 1

  # -- one tick ----------------------------------------------------------------------------------
  def filter(self, q_arm_cmd, q_hand_cmd, q_arm_meas, q_hand_meas, arm_effort=None, hand_effort=None,
             expect_contact: bool = True):
    """Returns the (arm, hand) targets to send. Raises ``SafetyStop``."""
    c = self.cfg
    qa, qh = np.asarray(q_arm_cmd, float).copy(), np.asarray(q_hand_cmd, float).copy()
    if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(qh))):
      raise SafetyStop("non-finite joint target")
    if self.last_arm is None:
      self.last_arm, self.last_hand = np.asarray(q_arm_meas, float).copy(), qh.copy()
      self.prev_cmd = qa.copy()
    # A discontinuity in the incoming command is a fault upstream; the target that is sent
    # additionally never moves faster than the step limit (also when a hold is released).
    step = float(np.abs(qa - self.prev_cmd).max())
    self.prev_cmd = qa.copy()
    if step > c.max_arm_step_rad:
      raise SafetyStop(f"arm target jumped by {step:.3f} rad in one tick")
    qa = self.last_arm + np.clip(qa - self.last_arm, -c.max_arm_step_rad, c.max_arm_step_rad)

    tips_last, rigid_last, box_last = self._points(self.last_arm, self.last_hand)
    frozen = False

    # Measured state: contact and press guards decide whether the arm may go on.
    tips_m, rigid_m, _ = self._points(q_arm_meas, q_hand_meas)
    hold = None
    full = c.level == "full"
    if not full:
      arm_effort = hand_effort = None
      self._warned_effort = True
    if full and (tips_m.min() < c.measured_fingertip_min_z or rigid_m < c.measured_palm_min_z):
      hold = "measured_contact_hold"

    if hand_effort is not None and not expect_contact:
      # Flexion joints only (joint 2 of a finger is abduction), and not a joint that is being
      # held near its own end stop: there the motor saturates against the stop, not against
      # anything outside. (First run on the robot: the index abduction was commanded 0.04 rad
      # beyond what the joint reaches and read 1.00 of its limit in free air.)
      eff = np.abs(np.asarray(hand_effort, float))
      near_stop = (self.last_hand < self.hand_lower + c.hand_stop_margin) | (self.last_hand > self.hand_upper - c.hand_stop_margin)
      eff = np.where(near_stop | (np.arange(20) % 4 == 1), 0.0, eff)
      self.hand_effort_seen = eff
      worst = float(eff.max())
      if worst > c.hand_contact_fraction:
        hold = hold or "hand_contact_hold"
        self.hand_streak += 1
        if self.hand_streak > c.hand_contact_stop_ticks:
          raise SafetyStop(f"a finger is pressing on something while reaching ({rw.HAND_JOINTS[int(eff.argmax())]} "
                           f"effort {worst:.2f} of its limit)")
      else:
        self.hand_streak = 0
    else:
      self.hand_streak = 0

    if arm_effort is not None:
      # Gravity changes the joint torques by tens of N m over a reach; what is compared is the
      # torque beyond the model's gravity torque at the measured posture.
      effort = np.asarray(arm_effort, float) - self._gravity(q_arm_meas, q_hand_meas)
      if self.effort0 is None:
        self.effort0 = effort.copy()
      if np.any(np.abs(effort - self.effort0) > np.asarray(c.effort_delta_max_nm)):
        hold = hold or "effort_hold"
        self.effort_streak += 1
        if self.effort_streak > c.effort_stop_ticks:
          raise SafetyStop(f"arm joint effort changed by {np.round(effort - self.effort0, 1).tolist()} Nm since the start")
      else:
        self.effort_streak = 0
      if tips_m.min() < c.press_zone_z:
        self.press_window.append(effort[1:3])
        mean = np.mean(self.press_window, axis=0)
        if self.press_base is None:
          self.press_base = mean.copy()
        if np.any(np.abs(mean - self.press_base) > np.asarray(c.press_effort_delta_nm)):
          hold = hold or "press_hold"
          self.press_streak += 1
          if self.press_streak > c.press_stop_ticks:
            raise SafetyStop(f"arm is pressing near the table: joint 2/3 effort changed by "
                             f"{np.round(mean - self.press_base, 1).tolist()} Nm")
        else:
          self.press_streak = 0
      elif tips_m.min() > c.press_zone_z + 0.002:
        self.press_base, self.press_streak = None, 0
        self.press_window.clear()
    elif not self._warned_effort:
      self._warned_effort = True
      self.log("[safety] no arm joint effort available: the press and effort guards are inactive")

    err = float(np.abs(np.asarray(q_arm_meas, float) - self.last_arm).max())
    self.tracking_streak = self.tracking_streak + 1 if err > c.max_arm_tracking_err_rad else 0
    if self.tracking_streak > c.tracking_stop_ticks:
      raise SafetyStop(f"arm tracking error {err:.2f} rad")

    if hold is not None:
      self._event(hold)
      tips_new, rigid_new, _ = self._points(qa, q_hand_meas)
      tips_ref, rigid_ref, _ = self._points(self.last_arm, q_hand_meas)
      if tips_new.min() < tips_ref.min() - 1e-5 or rigid_new < rigid_ref - 1e-5:
        back = self.last_arm + np.clip(np.asarray(q_arm_meas, float) - self.last_arm, -0.004, 0.004)
        tips_b, rigid_b, _ = self._points(back, q_hand_meas)
        qa = back if (tips_b.min() >= tips_ref.min() - 1e-5 and rigid_b >= rigid_ref - 1e-5) else self.last_arm.copy()
        frozen = True
        if hold == "measured_contact_hold":
          # Counted only while the arm keeps asking to go lower: fingertips resting on the table
          # while the fingers close around a low object are not a fault.
          self.measured_streak += 1
          if self.measured_streak > c.measured_contact_stop_ticks:
            raise SafetyStop(f"arm pushing down with the measured hand too low for {self.measured_streak} ticks "
                             f"(lowest fingertip {1e3 * tips_m.min():.1f} mm, lowest palm/wrist point "
                             f"{1e3 * rigid_m:.1f} mm above the table)")
    if hold != "measured_contact_hold" or not frozen:
      self.measured_streak = 0 if hold != "measured_contact_hold" else self.measured_streak

    # Slow descent near the table (scales the arm step; the fingers are not slowed).
    tips_arm, _, _ = self._points(qa, self.last_hand)
    drop = float(tips_last.min() - tips_arm.min())
    limit = c.slow_descent * c.dt
    if tips_arm.min() < c.slow_zone_z and drop > limit:
      qa = self.last_arm + (limit / drop) * (qa - self.last_arm)
      self._event("slow_descent")

    # Commanded target: rigid floor and workspace box.
    tips_new, rigid_new, box_new = self._points(qa, qh)
    if (rigid_new < c.palm_min_z and rigid_new < rigid_last - 1e-5) or (
      self._outside(box_new) > max(self._outside(box_last), 0.0) + 1e-5
    ):
      qa = self.last_arm.copy()
      frozen = True
      self._event("arm_freeze")
      tips_new, rigid_new, box_new = self._points(qa, qh)
    # Fingertip floor, finger by finger.
    low = (tips_new < c.fingertip_min_z) & (tips_new < tips_last - 1e-5)
    if low.any():
      for f in np.flatnonzero(low):
        qh[4 * f : 4 * f + 4] = self.last_hand[4 * f : 4 * f + 4]
      self._event("finger_floor_hold")
      tips_new, _, _ = self._points(qa, qh)
      if ((tips_new < c.fingertip_min_z) & (tips_new < tips_last - 1e-5)).any():
        qa = self.last_arm.copy()
        frozen = True
        self._event("arm_freeze")

    self.freeze_streak = self.freeze_streak + 1 if frozen else 0
    if full and self.freeze_streak > c.freeze_stop_ticks:
      raise SafetyStop(f"arm target held by the safety guards for {self.freeze_streak} ticks ({self.events})")
    self.last_arm, self.last_hand = qa.copy(), qh.copy()
    return qa, qh
