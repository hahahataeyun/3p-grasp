"""The last-centimetre controller as it runs on the robot: a numpy port of the RL task's action
term and stage machine (``tpg.rl.task``), driven by measured joint positions and per-finger
contact flags.

Per control tick (100 Hz), in the order the training environment uses:
  1. stage machine and finite-difference finger velocity from the new measurement,
  2. observation -> policy -> residual action,
  3. model-based closing command (fingers) and scripted lift (arm) plus the residuals,
     integrated into position targets with the same lead clamps as in training.

The hand target returned here is not low-passed: in simulation the backend applies the 10 Hz
filter that the hand firmware applies on the robot.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from tpg.deploy.policy import N_ARM, N_FINGER, NumpyPolicy, ObsHistory
from tpg.robot import xarm6_wuji as rw


@dataclass(frozen=True)
class GraspParams:
  dt: float = 0.01
  finger_scale: float = 1.0  # [rad/s] per unit action
  arm_scale: float = 0.15
  press_speed: float = 0.01  # [m/s]
  closing_w_rot: float = 0.01
  ik_damping: float = 0.01
  finger_lead: float = 0.30  # [rad]
  finger_lead_fraction: float = 0.8
  arm_lead: float = 0.05
  vendor_hand: bool = False
  two_contact_timeout: float = 1.6
  lift_delay: float = 0.4
  lift_speed: float = 0.15
  lift_height: float = 0.20
  lift_w_rot: float = 0.15  # [m/rad] weight of holding the palm orientation during the lift
  lift_damping: float = 0.05
  gvf_speed: float = 0.05
  gvf_decay_dist: float = 0.015
  gvf_rot_gain: float = 2.0
  # Support fingers: the ring and little fingers close together with the middle finger (same
  # joint targets, same lead clamp) instead of staying curled away. On a long part such as a
  # handle they land beside the middle finger and widen the support against the object turning
  # in the pinch. 0: off (as trained); 1: ring only; 2: ring and little.
  support_fingers: int = 0
  # Seconds of lifting after which the finger targets are frozen and the arm follows the scripted
  # lift alone (None: the policy acts for as long as the grasp stage runs). Training episodes
  # last 4 s; a lift that takes longer runs the policy outside what it has seen.
  freeze_after: float | None = None
  # From the lift on, the contact targets and normals ride in the palm frame (a policy trained with TPG_CARRY=1
  # TPG_CARRY_HAND=policy, which keeps driving the fingers while the arm carries: call ``step`` through the carry and
  # use its finger targets). Set from the npz meta.
  targets_follow_palm: bool = False
  sync_arrival: bool = False
  grip_hold: bool = False  # worse on the frying pan (45 of 100 against 50 frozen): the advancing fingers squeeze the handle out
  grip_hold_travel: float = 0.35  # [rad]
  # Tilt-then-lift for an object held far from its centre of mass (``GraspCore.set_pivot``): the
  # palm first turns by ``pivot_angle`` about the object's far edge on the table, carrying the
  # grasp up on an arc so that the object stands up without turning in the fingers, then rises
  # ``pivot_extra`` vertically.
  pivot_angle: float = 1.2  # [rad]
  pivot_extra: float = 0.10  # [m]
  pivot_ease: float = 0.4  # [rad]
  pivot_w_rot: float = 0.5  # [m/rad] orientation weight while tilting (the palm must turn with the object; 0.15 held 70 of 140, 0.5 held 75)
  pivot_rise_speed: float = 0.08  # [m/s]

  @staticmethod
  def from_policy(policy: NumpyPolicy | None, **overrides) -> GraspParams:
    meta = dict(policy.meta) if policy is not None else {}
    keys = ("finger_scale", "arm_scale", "press_speed", "lift_delay", "finger_lead", "finger_lead_fraction", "vendor_hand",
            "targets_follow_palm")
    return GraspParams(**{**{k: meta[k] for k in keys if k in meta}, **overrides})


def _dls(J: np.ndarray, v: np.ndarray, damping: float) -> np.ndarray:
  return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(J.shape[0]), v)


def lift_velocity(Jp: np.ndarray, Jr: np.ndarray, speed: float, p: GraspParams) -> np.ndarray:
  """Arm joint velocity for a vertical palm motion: the palm's linear velocity comes first, its
  orientation is held with a lower weight, and the solution is well damped.

  The training environment solves the 6D twist with a damping of 0.01. That is fine there, where
  the lift starts from well-conditioned postures, but on the robot the reach ended with joint 5
  six degrees from zero (wrist singularity): the same formula then asked for 0.5-0.7 rad/s on
  joints 4 and 6, the per-joint lead clamp broke the coordination, and the hand moved 20 cm
  sideways with the object instead of going up.
  """
  A = np.vstack([Jp, p.lift_w_rot * Jr, p.lift_damping * np.eye(Jp.shape[1])])
  b = np.concatenate([[0.0, 0.0, speed], np.zeros(3 + Jp.shape[1])])
  return np.linalg.lstsq(A, b, rcond=None)[0]


def lift_twist(Jp: np.ndarray, Jr: np.ndarray, v: np.ndarray, omega: np.ndarray, p: GraspParams) -> np.ndarray:
  """Arm joint velocity for a palm twist, with the weights and damping of ``lift_velocity``."""
  A = np.vstack([Jp, p.lift_w_rot * Jr, p.lift_damping * np.eye(Jp.shape[1])])
  b = np.concatenate([v, p.lift_w_rot * omega, np.zeros(Jp.shape[1])])
  return np.linalg.lstsq(A, b, rcond=None)[0]


class GraspCore:
  def __init__(self, params: GraspParams, policy: NumpyPolicy | None, tip_sites=rw.GRASP_TIP_SITES):
    self.p = params
    self.policy = policy
    self.model = rw.compile_model()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.arm_adr = rw.joint_qpos_adr(m, rw.ARM_JOINTS)
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    dof = lambda names: np.array([m.jnt_dofadr[m.joint(n).id] for n in names])  # noqa: E731
    self.arm_dofs, self.finger_dofs = dof(rw.ARM_JOINTS), dof(rw.GRASP_JOINTS)
    self.tips = [m.site(s).id for s in tip_sites]
    self.tip_bodies = [m.body(f"right_finger{f}_link4").id for f in rw.GRASP_FINGERS]
    self.palm = m.site(rw.PALM_SITE).id
    self.support_tips = [m.site(f"right_finger{f}_tip").id for f in (4, 5)]
    self.support_bodies = [m.body(f"right_finger{f}_link4").id for f in (4, 5)]
    self.support_dofs = [dof([f"right_finger{f}_joint{j}" for j in range(1, 5)]) for f in (4, 5)]
    self.palm_body = m.body(rw.PALM_BODY).id

    lo, hi = rw.hand_soft_limits()
    self.hand_lower, self.hand_upper = lo, hi
    arm_range = np.array([m.joint(j).range for j in rw.ARM_JOINTS])
    self.arm_lower, self.arm_upper = arm_range[:, 0], arm_range[:, 1]
    act = rw.hand_actuator_params()
    kp = act["kp_nominal" if params.vendor_hand else "kp"][:N_FINGER]
    self.finger_lead = np.minimum(params.finger_lead_fraction * act["forcerange"][:N_FINGER] / kp, params.finger_lead)
    self.obs = ObsHistory()
    self.active = False

  # -- kinematics --------------------------------------------------------------------------------
  def _forward(self, q_arm: np.ndarray, q_hand: np.ndarray) -> None:
    self.data.qpos[self.arm_adr] = q_arm
    self.data.qpos[self.hand_adr] = q_hand
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

  def palm_pos(self) -> np.ndarray:
    return self.data.site_xpos[self.palm].copy()

  def tip_pos(self) -> np.ndarray:
    return np.stack([self.data.site_xpos[s] for s in self.tips])

  # -- episode -----------------------------------------------------------------------------------
  def reset(self, q_arm, q_hand, targets_w, normals_w) -> None:
    """Start closing from the measured joint state towards contacts fixed in the world."""
    self.q_arm_target = np.asarray(q_arm, float).copy()
    self.q_hand_target = np.asarray(q_hand, float).copy()
    self.targets, self.normals = np.asarray(targets_w, float), np.asarray(normals_w, float)
    self.stage, self.stage_time, self.lift_time = 0, 0.0, 0.0
    self.contact = np.zeros(3, dtype=bool)
    self.n_seen = N_FINGER + (self.policy.n_support if self.policy is not None else 0)  # joints the policy sees
    self.q_prev = self.q_hand_target[: self.n_seen].copy()
    self.finger_vel = np.zeros(self.n_seen)
    self.raw = np.zeros(self.n_seen + N_ARM)
    self.lift_palm_z0 = 0.0
    self.pivot, self.pivot_axis, self.pivot_theta, self.pivot_z = None, None, 0.0, None
    self._hold_lead, self._hold_q0 = None, None
    self.support_points, self.support_normal = None, None
    self.obs.reset(self.q_prev, self.n_seen + N_ARM)
    self._first = True
    self.active = True
    self.conv_v, self.conv_t, self._targets0 = None, 0.0, self.targets.copy()

  def set_conveyor(self, v_est_w: np.ndarray) -> None:
    """Object on a conveyor (a policy trained with TPG_CONVEYOR; call after ``reset``): from here on the arm adds a
    palm translation at ``v_est_w`` (the belt velocity as estimated at the hand-off, world frame) and the contact
    targets move with it, as in training. For continuous tracking pass ``conveyor_v`` / ``target_shift`` to ``step``
    instead."""
    self.conv_v = np.asarray(v_est_w, float).copy()

  def set_pivot(self, point_w: np.ndarray, axis_w: np.ndarray) -> None:
    """Lift by tilting about the line through ``point_w`` along ``axis_w`` (call after reset)."""
    self.pivot, self.pivot_axis = np.asarray(point_w, float), np.asarray(axis_w, float) / np.linalg.norm(axis_w)

  def grip_hold(self, q_fingers: np.ndarray) -> np.ndarray:
    """Finger targets that keep the grip force once the policy has stopped acting: each target
    stays ahead of the measured joint by the lead it had at that moment, so the joint torque
    (stiffness x lead) does not fall as the object settles in the fingers. With the targets
    simply frozen the fingertip force on the frying pan's handle decayed from 7 N to 1.6 N while
    the handle crept 10 mm, and the pan fell 0.9 s into the hold. The targets move at most
    ``grip_hold_travel`` from where they were frozen."""
    q = np.asarray(q_fingers, float)[:N_FINGER]
    if self._hold_lead is None:
      self._hold_lead = self.q_hand_target[:N_FINGER] - q
      self._hold_q0 = self.q_hand_target[:N_FINGER].copy()
    if not self.p.grip_hold:
      return self._hold_q0.copy()
    target = np.clip(q + self._hold_lead, self._hold_q0 - self.p.grip_hold_travel, self._hold_q0 + self.p.grip_hold_travel)
    return np.clip(target, self.hand_lower[:N_FINGER], self.hand_upper[:N_FINGER])

  def set_support(self, points_w: np.ndarray, normal_w: np.ndarray) -> None:
    """Contacts for the ring and little fingers (call after reset): they are driven to these
    points like the grasp fingers are to theirs, without a policy residual, and then press. Used
    by the lever grasp to put more fingers under the part and lengthen the lever."""
    self.support_points = np.asarray(points_w, float).reshape(-1, 3)
    self.support_normal = np.asarray(normal_w, float) / np.linalg.norm(normal_w)

  def support_from_com(self, com_w: np.ndarray, spacing: float = 0.021, n: int = 2) -> np.ndarray:
    """Support contacts placed as the training task places them (TPG_SUPPORT): beyond the index or middle
    target, whichever is nearer the centre of mass ``com_w``, ``spacing`` apart in the horizontal direction
    from those two targets towards it. Call after ``reset``."""
    wrap = self.targets[1:]
    toward = (np.asarray(com_w, float) - wrap.mean(axis=0)) * np.array([1.0, 1.0, 0.0])
    toward /= max(float(np.linalg.norm(toward)), 1e-6)
    near = wrap[0] if (wrap[0] - wrap[1]) @ toward > 0 else wrap[1]
    return np.stack([near + (k + 1) * spacing * toward for k in range(n)])

  def lifting(self) -> bool:
    return self.stage == 1 and self.lift_time >= self.p.lift_delay

  def lift_done(self) -> bool:
    if self.pivot is not None:
      return self.stage == 1 and self.pivot_z is not None and self.palm_pos()[2] - self.pivot_z >= self.p.pivot_extra
    return self.stage == 1 and self.palm_pos()[2] - self.lift_palm_z0 >= self.p.lift_height

  def step(self, q_arm, q_hand, contact, *, allow_lift: bool = True, conveyor_v=None, target_shift=None):
    """One control tick. Returns (arm position target (6,), hand position target (20,)).

    ``conveyor_v`` / ``target_shift`` (TPG_CONVEYOR_TRACK, continuous tracking): this tick's palm feed-forward
    velocity and the contact targets' shift from where ``reset`` put them, both from the object tracker."""
    p = self.p
    if conveyor_v is not None:
      self.conv_v = np.asarray(conveyor_v, float)
    q_arm, q_hand = np.asarray(q_arm, float), np.asarray(q_hand, float)
    q_fing = q_hand[:N_FINGER]
    self._forward(q_arm, q_hand)

    if self._first:  # the reset observation: no step has been taken yet
      self._first = False
      obs = self.obs.vector()
    else:
      self.contact = np.asarray(contact, dtype=bool)
      self.finger_vel = (q_hand[: self.n_seen] - self.q_prev) / p.dt
      self.q_prev = q_hand[: self.n_seen].copy()
      self.stage_time += p.dt
      n = int(self.contact.sum())
      if self.stage == 0 and allow_lift and (n == 3 or (self.stage_time >= p.two_contact_timeout and n >= 2)):
        self.stage, self.stage_time = 1, 0.0
        self.lift_palm_z0 = float(self.palm_pos()[2])
        if p.targets_follow_palm:
          R = self.data.site_xmat[self.palm].reshape(3, 3)
          self._targets_palm = (self.targets - self.palm_pos()) @ R
          self._normals_palm = self.normals @ R
      self.lift_time = self.lift_time + p.dt if self.stage == 1 else 0.0
      self.conv_t += p.dt
      obs = self.obs.push(q_hand[: self.n_seen], self.finger_vel, self.raw)

    action = self.policy(obs) if self.policy is not None else np.zeros(self.n_seen + N_ARM)
    self.raw = np.clip(action, -1.0, 1.0)

    if target_shift is not None:
      self.targets = self._targets0 + np.asarray(target_shift, float)
    elif self.conv_v is not None:
      self.targets = self._targets0 + self.conv_v * self.conv_t
    if p.targets_follow_palm and self.stage == 1:
      R = self.data.site_xmat[self.palm].reshape(3, 3)
      self.targets = self.palm_pos() + self._targets_palm @ R.T
      self.normals = self._normals_palm @ R.T

    # Fingers: guidance field to the contacts, a gentle press once in contact, plus residuals.
    tips = self.tip_pos()
    delta = self.targets - tips
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    lin = p.gvf_speed * np.minimum(dist / p.gvf_decay_dist, 1.0) * delta / np.maximum(dist, 1e-6)
    if p.sync_arrival and not self.contact.any():
      # Before the first contact the fingers move at speeds in proportion to their distances, so
      # that they arrive together: a thumb that lands first turns a light object away.
      lin = lin * (dist / max(float(dist.max()), 1e-6))
    pads = np.stack([self.data.site_xmat[s].reshape(3, 3)[:, 0] for s in self.tips])
    ang = p.gvf_rot_gain * np.cross(pads, -self.normals)
    v_des = np.where(self.contact[:, None], -p.press_speed * self.normals, lin)
    jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
    v_fing = np.zeros(N_FINGER)
    for f in range(3):
      mujoco.mj_jac(self.model, self.data, jacp, jacr, tips[f], self.tip_bodies[f])
      dofs = self.finger_dofs[4 * f : 4 * f + 4]
      J, des = jacp[:, dofs], v_des[f]
      if p.closing_w_rot > 0.0:
        J = np.vstack([J, p.closing_w_rot * jacr[:, dofs]])
        des = np.concatenate([des, p.closing_w_rot * ang[f]])
      v_fing[4 * f : 4 * f + 4] = _dls(J, des, p.ik_damping)
    v_fing += p.finger_scale * self.raw[:N_FINGER]
    target = self.q_hand_target[:N_FINGER] + v_fing * p.dt
    target = np.clip(target, q_fing - self.finger_lead, q_fing + self.finger_lead)
    frozen = p.freeze_after is not None and self.stage == 1 and self.lift_time - p.lift_delay >= p.freeze_after
    if not frozen:
      self.q_hand_target[:N_FINGER] = np.clip(target, self.hand_lower[:N_FINGER], self.hand_upper[:N_FINGER])
    else:
      self.q_hand_target[:N_FINGER] = self.grip_hold(q_fing)
    if self.support_points is not None and not frozen:
      for k in range(min(len(self.support_points), 2)):
        sl = slice(12 + 4 * k, 16 + 4 * k)
        tip = self.data.site_xpos[self.support_tips[k]].copy()
        delta = self.support_points[k] - tip
        dist = float(np.linalg.norm(delta))
        v = -p.press_speed * self.support_normal if dist < 0.004 else p.gvf_speed * min(dist / p.gvf_decay_dist, 1.0) * delta / max(dist, 1e-6)
        mujoco.mj_jac(self.model, self.data, jacp, jacr, tip, self.support_bodies[k])
        qd = _dls(jacp[:, self.support_dofs[k]], v, p.ik_damping)
        if self.n_seen > N_FINGER:  # the policy's residual on the support fingers
          qd = qd + p.finger_scale * self.raw[N_FINGER + N_ARM + 4 * k : N_FINGER + N_ARM + 4 * k + 4]
        step = np.clip(self.q_hand_target[sl] + qd * p.dt, q_hand[sl] - self.finger_lead[8:12], q_hand[sl] + self.finger_lead[8:12])
        self.q_hand_target[sl] = np.clip(step, self.hand_lower[sl], self.hand_upper[sl])
    for k in range(p.support_fingers if self.support_points is None else 0):
      sl = slice(12 + 4 * k, 16 + 4 * k)
      follow = np.clip(self.q_hand_target[8:12], q_hand[sl] - self.finger_lead[8:12], q_hand[sl] + self.finger_lead[8:12])
      self.q_hand_target[sl] = np.clip(follow, self.hand_lower[sl], self.hand_upper[sl])

    # Arm: scripted vertical lift with fixed palm orientation, plus residuals.
    rising = self.lifting() and self.palm_pos()[2] - self.lift_palm_z0 < p.lift_height
    mujoco.mj_jac(self.model, self.data, jacp, jacr, self.palm_pos(), self.palm_body)
    if self.pivot is None:
      v_arm = lift_velocity(jacp[:, self.arm_dofs], jacr[:, self.arm_dofs], p.lift_speed if rising else 0.0, p)
    else:
      v, omega = np.zeros(3), np.zeros(3)
      if self.lifting() and self.pivot_theta < p.pivot_angle:
        arm = self.palm_pos() - self.pivot
        arm = arm - (arm @ self.pivot_axis) * self.pivot_axis
        # The turn slows over its last ``pivot_ease`` radians: stopping it at full speed swung the object out of the fingers.
        ease = float(np.clip((p.pivot_angle - self.pivot_theta) / p.pivot_ease, 0.15, 1.0))
        rate = ease * p.lift_speed / max(float(np.linalg.norm(arm)), 0.05)
        omega = rate * self.pivot_axis
        v = np.cross(omega, arm)
        self.pivot_theta += rate * p.dt
      elif self.lifting():
        if self.pivot_z is None:
          self.pivot_z, self.pivot_time = float(self.palm_pos()[2]), 0.0
        self.pivot_time += p.dt
        if self.palm_pos()[2] - self.pivot_z < p.pivot_extra:
          v[2] = p.pivot_rise_speed * min(self.pivot_time / 0.5, 1.0)
      v_arm = lift_twist(jacp[:, self.arm_dofs], jacr[:, self.arm_dofs], v, omega, replace(p, lift_w_rot=p.pivot_w_rot))
    if not frozen:
      v_arm = v_arm + p.arm_scale * self.raw[N_FINGER : N_FINGER + N_ARM]
    if self.conv_v is not None:  # follow the belt (training: ``GraspAction.process_actions``, TPG_CONVEYOR)
      J = np.vstack([jacp[:, self.arm_dofs], jacr[:, self.arm_dofs]])
      twist = np.concatenate([self.conv_v, np.zeros(3)])
      dq = _dls(J, twist, p.lift_damping)
      for _ in range(2):  # refinement: plain damped least squares falls about 12% short of the twist
        dq = dq + _dls(J, twist - J @ dq, p.lift_damping)
      v_arm = v_arm + dq
    target = np.clip(self.q_arm_target + v_arm * p.dt, q_arm - p.arm_lead, q_arm + p.arm_lead)
    self.q_arm_target = np.clip(target, self.arm_lower, self.arm_upper)
    return self.q_arm_target.copy(), self.q_hand_target.copy()
