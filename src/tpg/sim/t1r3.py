"""Wuji Hand 1 T1 r3 drive and virtual SDK current sensor, in HAND_JOINTS order.

Ported from simmpc/wuji/deploy/assets/handmodels/t1r3_20261129/model.py with its
unchanged parameters.csv. Keep the scene's contacts (t1r3_contact=False) and
the configured current cap (cap_scale=1). Each instance needs a private MjModel
because the friction loss depends on velocity and thumb history.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from tpg.robot.xarm6_wuji import HAND_JOINTS

TABLE = np.genfromtxt(Path(__file__).with_name("t1r3_parameters.csv"), delimiter=",", names=True)
if not np.array_equal(TABLE["joint"], np.arange(len(HAND_JOINTS))):
  raise ValueError("Expected T1 r3 parameters in SDK joint order")
KP, KI, KD = TABLE["kp"], TABLE["ki"], TABLE["kd"]
TORQUE_PER_UNIT = TABLE["torque_per_unit"]
RUNNING_FRICTION = TABLE["coulomb"]
EXTRA_STATIC = TABLE["moving_to_static_increment"]
PRELOAD = TABLE["preload_current"]
POLARITY = np.ones(20)
POLARITY[4::4] = -1

DT = 0.005
CURRENT_RESPONSE_S = 0.004
FRICTION_SPEED = 0.045
PARK_TIME_S = 0.30
THUMB_UNPARK_SPEED = 0.035
THUMB_STILL_SPEED = 0.018


@dataclass
class DriveState:
  filtered: np.ndarray
  previous_command: np.ndarray
  integral: np.ndarray
  drive_current: np.ndarray
  thumb_parked: bool = True
  thumb_still_time: float = PARK_TIME_S


class Servo:
  def __init__(
    self,
    m: mujoco.MjModel,
    current_limit_a: float,
    lowpass_hz: float,
    *,
    joint_names=HAND_JOINTS,
    actuator_names=HAND_JOINTS,
  ):
    if not np.isfinite(current_limit_a) or current_limit_a <= 0:
      raise ValueError("T1 current_limit_a must be positive and finite")
    if not np.isfinite(lowpass_hz) or lowpass_hz <= 0:
      raise ValueError("T1 hand_lowpass_hz must be positive and finite")
    if m.opt.timestep != DT:
      raise ValueError("T1 r3 requires 5 ms substeps")
    self.limit = float(current_limit_a)
    self.integral_limit = np.full(20, 2.0 * self.limit)
    self.integral_limit[0] = 20.0 * self.limit
    self.target_alpha = -np.expm1(-2 * np.pi * lowpass_hz * DT)
    self.current_alpha = -np.expm1(-DT / CURRENT_RESPONSE_S)

    joints = np.array([m.joint(n).id for n in joint_names])
    self.qpos = m.jnt_qposadr[joints]
    self.dof = m.jnt_dofadr[joints]
    self.act = np.array([m.actuator(n).id for n in actuator_names])
    m.actuator_gainprm[self.act, 0] = 1
    m.actuator_biasprm[self.act] = 0
    bounds = np.column_stack((-TORQUE_PER_UNIT, TORQUE_PER_UNIT)) * self.limit
    m.actuator_ctrlrange[self.act] = bounds
    m.actuator_forcerange[self.act] = bounds
    m.jnt_actfrcrange[joints] = bounds
    m.dof_armature[self.dof] = TABLE["armature"]
    m.dof_damping[self.dof] = TORQUE_PER_UNIT * TABLE["viscous_current_per_rad_s"]
    m.dof_frictionloss[self.dof] = TORQUE_PER_UNIT * (RUNNING_FRICTION + EXTRA_STATIC)
    m.dof_solimp[self.dof[0], :2] = 0.9999
    m.dof_solref[self.dof[0]] = [0.006, 1.0]

  def reset(self, m, d):
    q = d.qpos[self.qpos]
    self.state = DriveState(q, q.copy(), np.zeros(20), np.zeros(20))
    m.dof_frictionloss[self.dof] = TORQUE_PER_UNIT * (RUNNING_FRICTION + EXTRA_STATIC)
    d.qfrc_applied[self.dof] = -TORQUE_PER_UNIT * PRELOAD
    d.ctrl[self.act] = 0

  def step(self, m, d, target):
    """One firmware update immediately before mj_step, with one substep of input delay."""
    s = self.state
    s.filtered += self.target_alpha * (s.previous_command - s.filtered)
    s.previous_command[:] = target
    error = s.filtered - d.qpos[self.qpos]
    velocity = d.qvel[self.dof]
    requested = KP * error + s.integral - KD * velocity + PRELOAD
    s.integral = np.clip(s.integral + DT * KI * error, -self.integral_limit, self.integral_limit)
    limited = np.clip(requested, -self.limit, self.limit)
    s.drive_current += self.current_alpha * (limited - s.drive_current)
    d.ctrl[self.act] = TORQUE_PER_UNIT * s.drive_current
    d.qfrc_applied[self.dof] = -TORQUE_PER_UNIT * PRELOAD

    friction = RUNNING_FRICTION + EXTRA_STATIC * np.exp(-np.square(velocity / FRICTION_SPEED))
    speed = abs(velocity[0])
    if speed > THUMB_UNPARK_SPEED:
      s.thumb_parked = False
    s.thumb_still_time = s.thumb_still_time + DT if speed < THUMB_STILL_SPEED else 0.0
    if s.thumb_still_time >= PARK_TIME_S:
      s.thumb_parked = True
    friction[0] = RUNNING_FRICTION[0] + EXTRA_STATIC[0] * s.thumb_parked
    m.dof_frictionloss[self.dof] = TORQUE_PER_UNIT * friction

  @property
  def current_a(self):
    return POLARITY * self.state.drive_current
