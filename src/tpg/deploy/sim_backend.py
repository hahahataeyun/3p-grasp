"""MuJoCo (CPU) stand-in for the robot, the hand and the tracker.

Stepped twice per 10 ms control tick. The default hand uses position actuators with
filtered targets. The optional T1 r3 hand converts targets to motor torques and reports
raw SDK-polarity current. The CPU backend serves two purposes:
checking that the numpy controller reproduces the training environment, and dry-running the
whole reach -> close -> lift pipeline before anything moves on the robot.
"""

from __future__ import annotations

import copy
import os

import mujoco
import numpy as np

from tpg.deploy import arm_kin
from tpg.objects.ycb import ObjectAsset
from tpg.robot import xarm6_wuji as rw
from tpg.sim import scene

_INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


class SimWorld:
  dt = 0.01
  substeps = 2

  def __init__(self, asset: ObjectAsset, *, vendor_hand: bool = False, hand_lowpass_hz: float = 10.0, seed: int = 0,
               boxes: tuple = (), conveyor: bool = False, hand_model: str = "legacy", current_limit_a: float = 1.0):
    """``boxes``: static obstacles ((centre), (half extents)), axis-aligned in the base frame (a bin's floor and walls)."""
    if hand_model not in ("legacy", "t1r3"):
      raise ValueError(f"Unknown hand model {hand_model!r}")
    if vendor_hand and hand_model == "t1r3":
      raise ValueError("vendor_hand and t1r3 are mutually exclusive")
    self.hand_model = hand_model
    self.current_limit_a = float(current_limit_a)
    self.asset = asset
    spec = scene.build_scene(asset, calibrated_gains=not vendor_hand)
    for k, (centre, half) in enumerate(boxes):
      spec.worldbody.add_geom(name=f"obstacle_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=half,
                              contype=3, conaffinity=3, friction=scene.OBJECT_FRICTION, rgba=(0.3, 0.4, 0.6, 1.0))
    if conveyor:
      # TPG_CONVEYOR's belt plate (the object must be built with the belt's collision bit). Its surface is put where
      # the ground was, z = 0, and the ground goes 2 cm down, out of reach (training raises the robot instead).
      spec.attach(scene.belt_spec(), frame=spec.worldbody.add_frame(pos=(0.0, 0.0, -scene.BELT_TOP)), prefix="")
      spec.geom(scene.GROUND_GEOM).pos = (0.0, 0.0, -0.02)
    m = spec.compile()
    m.opt.timestep = self.dt / self.substeps
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations, m.opt.ls_iterations = 10, 20
    m.opt.impratio = 10
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # MuJoCo's friction constraints are soft: an object held by friction alone creeps through the
    # fingers under a load far below what the grip can carry. The frying pan (1 N, fingertips
    # pressing with 4 N or more) slid 10 mm in a few seconds, the fingers' position targets
    # then pressed less and less, and it fell during the hold: 17 of 40 held without the
    # no-slip pass, 29 of 40 with it. TPG_NOSLIP=0 gives the old behaviour. The training
    # environment (mjlab) has no such pass.
    m.opt.noslip_iterations = int(os.environ.get("TPG_NOSLIP", "5"))
    self.servo = None
    if hand_model == "t1r3":
      from tpg.sim.t1r3 import Servo

      self.servo = Servo(m, self.current_limit_a, hand_lowpass_hz)
    self.model, self.data = m, mujoco.MjData(m)
    self._observation_state = np.empty(mujoco.mj_stateSize(m, _INTEGRATION))
    self.robot = arm_kin.robot_name()
    self._config = (self.robot, asset.name, vendor_hand, hand_model,
                    self.current_limit_a, hand_lowpass_hz, conveyor, m.ngeom, m.opt.noslip_iterations)
    # Arm joints of the robot ``scene.build_scene`` built (``TPG_ROBOT``: xArm6 by default, or the RB-Y1M's active
    # right arm and torso joints).
    rs = scene.selected_robot()
    arm_joints = rw.ARM_JOINTS if rs is None else tuple(rs.arm_joints)
    self.arm_adr = rw.joint_qpos_adr(m, arm_joints)
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.arm_act = np.array([m.actuator(n).id for n in arm_joints])
    self.arm_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in arm_joints])
    self.hand_act = np.array([m.actuator(n).id for n in rw.HAND_JOINTS])
    self.object_body = m.body(scene.OBJECT_BODY).id
    self.palm = m.site(rw.PALM_SITE).id
    # Geoms of each grasp finger's two distal links (the training contact sensor's subtree).
    self.finger_of_geom = np.full(m.ngeom, -1)
    for f, finger in enumerate(rw.GRASP_FINGERS):
      for link in (3, 4):
        body = m.body(f"right_finger{finger}_link{link}").id
        self.finger_of_geom[m.geom_bodyid == body] = f
    self.finger5_of_geom = np.full(m.ngeom, -1)
    for finger in rw.FINGERS:
      for link in (3, 4):
        self.finger5_of_geom[m.geom_bodyid == m.body(f"right_finger{finger}_link{link}").id] = finger - 1
    self._alpha = 1.0 - float(np.exp(-2.0 * np.pi * hand_lowpass_hz * self.dt))
    self.rng = np.random.default_rng(seed)
    self.pose_noise_pos, self.pose_noise_rot = 0.0, 0.0
    self.t = 0.0
    self.belt_v = None
    if conveyor:
      self.belt_adr = rw.joint_qpos_adr(m, ("belt_x", "belt_y"))
      self.belt_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in ("belt_x", "belt_y")])

  def set_belt(self, xy, v_xy) -> None:
    """Belt plate centred at ``xy`` moving at ``v_xy`` (call after ``set_state``); the object starts at its speed."""
    d, m = self.data, self.model
    d.qpos[self.belt_adr], d.qvel[self.belt_dof] = xy, v_xy
    self.belt_v = np.asarray(v_xy, float)
    adr = m.jnt_dofadr[m.joint(scene.OBJECT_JOINT).id]
    d.qvel[adr : adr + 2] = v_xy
    self._forward()

  # -- state -------------------------------------------------------------------------------------
  def set_state(self, q_arm, q_hand, T_object) -> None:
    d = self.data
    mujoco.mj_resetData(self.model, d)
    d.qpos[self.arm_adr], d.qpos[self.hand_adr] = q_arm, q_hand
    scene.set_object_pose(self.model, d, T_object)
    d.ctrl[self.arm_act] = q_arm
    self._hand_target = np.asarray(q_hand, float).copy()
    if self.servo is None:
      d.ctrl[self.hand_act] = q_hand
      self._hand_filtered = self._hand_target.copy()
    else:
      self.belt_v = None
      self.servo.reset(self.model, d)
    self._forward()
    self.t = 0.0

  def _forward(self):
    mujoco.mj_getState(self.model, self.data, self._observation_state, _INTEGRATION)
    mujoco.mj_forward(self.model, self.data)

  def snapshot(self) -> dict:
    """Detached, picklable checkpoint for a world with the same scene and settings.

    MuJoCo leaves contacts, poses and actuator forces at the *start* of the last
    substep. Save that input too so a restored controller sees the same observations.
    """
    state = np.empty_like(self._observation_state)
    mujoco.mj_getState(self.model, self.data, state, _INTEGRATION)
    return dict(
      config=self._config, integration=state, observation=self._observation_state.copy(),
      t=self.t, belt_v=copy.deepcopy(self.belt_v), target=self._hand_target.copy(),
      filtered=self._hand_filtered.copy() if self.servo is None else None,
      drive=copy.deepcopy(self.servo.state) if self.servo is not None else None,
      friction=self.model.dof_frictionloss.copy(), rng=self.rng.bit_generator.state,
      noise=(self.pose_noise_pos, self.pose_noise_rot),
    )

  def restore(self, state: dict) -> None:
    """Resume a snapshot without consuming a command or advancing either clock."""
    if state["config"] != self._config:
      raise ValueError("Simulation configuration differs from snapshot")
    self.t, self.belt_v = state["t"], copy.deepcopy(state["belt_v"])
    self._hand_target = state["target"].copy()
    if self.servo is None:
      self._hand_filtered = state["filtered"].copy()
    else:
      self.servo.state = copy.deepcopy(state["drive"])
    self.pose_noise_pos, self.pose_noise_rot = state["noise"]
    self.rng.bit_generator.state = state["rng"]
    m, d = self.model, self.data
    m.dof_frictionloss[:] = state["friction"]
    self._observation_state[:] = state["observation"]
    mujoco.mj_setState(m, d, self._observation_state, _INTEGRATION)
    mujoco.mj_forward(m, d)
    mujoco.mj_setState(m, d, state["integration"], _INTEGRATION)

  def settle(self, max_seconds: float = 5.0) -> None:
    """Let the object come to rest. The scanned lab meshes do not stand in their own frame, and
    round ones keep rolling for seconds (no rolling friction), which a reach would chase; a
    real object on the table is at rest. Whatever motion is left after the limit is zeroed."""
    m, d = self.model, self.data
    adr = m.jnt_dofadr[m.joint(scene.OBJECT_JOINT).id]
    still = 0
    for _ in range(int(max_seconds / m.opt.timestep)):
      if self.servo is not None:
        self.servo.step(m, d, self._hand_target)
      mujoco.mj_step(m, d)
      still = still + 1 if np.abs(d.qvel[adr : adr + 6]).max() < 5e-3 else 0
      if still * m.opt.timestep > 0.2:
        break
    d.qvel[adr : adr + 6] = 0.0
    self._forward()

  @property
  def current_a(self) -> np.ndarray:
    """T1 virtual motor current in amperes, raw SDK polarity and joint order."""
    if self.servo is None:
      raise RuntimeError("Virtual current requires hand_model='t1r3'")
    return self.servo.current_a

  def read(self):
    """(arm joints (n_arm,), hand joints (20,), signed effort (20,) as a fraction of current (T1) or torque limit)."""
    d, m = self.data, self.model
    if self.servo is None:
      effort = d.actuator_force[self.hand_act] / m.actuator_forcerange[self.hand_act, 1]
    else:
      effort = self.current_a / self.current_limit_a
    return d.qpos[self.arm_adr].copy(), d.qpos[self.hand_adr].copy(), effort

  def arm_effort(self) -> np.ndarray:
    """Stand-in for the driver's joint torque estimate [N m]: gravity plus the torques from
    contacts. The simulated arm is a stiff position servo whose actuator force is dominated by
    its damping (tens of N m in free motion), so that is not used; the guards' thresholds
    therefore have to be confirmed on the real arm."""
    return (self.data.qfrc_bias[self.arm_dof] - self.data.qfrc_constraint[self.arm_dof]).copy()

  def object_pose(self) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = self.data.xmat[self.object_body].reshape(3, 3)
    T[:3, 3] = self.data.xpos[self.object_body]
    return T

  def tracked_pose(self):
    """(object pose as a tracker would report it, with optional noise; its age in seconds)."""
    T = self.object_pose()
    if self.pose_noise_pos > 0.0 or self.pose_noise_rot > 0.0:
      T[:3, 3] += self.rng.normal(0.0, self.pose_noise_pos, 3)
      rot = np.zeros(9)
      quat = np.zeros(4)
      mujoco.mju_axisAngle2Quat(quat, self.rng.normal(size=3), self.rng.normal(0.0, self.pose_noise_rot))
      mujoco.mju_quat2Mat(rot, quat / np.linalg.norm(quat))
      T[:3, :3] = rot.reshape(3, 3) @ T[:3, :3]
    return T, 0.0

  def wait_tick(self) -> None:
    pass  # ``command`` advances simulated time

  def fault(self):
    return None

  def close(self) -> None:
    pass

  def palm_pose(self):
    return self.data.site_xpos[self.palm].copy(), self.data.site_xmat[self.palm].reshape(3, 3).copy()

  def contacts(self) -> np.ndarray:
    """True contact of thumb / index / middle (distal two links) with the object."""
    d, m = self.data, self.model
    out = np.zeros(3, dtype=bool)
    for c in d.contact[: d.ncon]:
      b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
      for geom, other in ((c.geom1, b2), (c.geom2, b1)):
        f = self.finger_of_geom[geom]
        if f >= 0 and other == self.object_body:
          out[f] = True
    return out

  def contacts5(self) -> np.ndarray:
    """True contact of each of the five fingers (thumb..little; distal two links) with the object."""
    d, m = self.data, self.model
    out = np.zeros(5, dtype=bool)
    for c in d.contact[: d.ncon]:
      b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
      for geom, other in ((c.geom1, b2), (c.geom2, b1)):
        f = self.finger5_of_geom[geom]
        if f >= 0 and other == self.object_body:
          out[f] = True
    return out

  def contact_loads5(self) -> tuple[np.ndarray, np.ndarray]:
    """Normal force [N] on each finger's two distal links (thumb..little), split into (target, foreign): target = the
    object, foreign = anything outside the robot (table, obstacles, neighbours). Evaluation only: an effort-based
    detector cannot tell the two apart, and the training stage machine sees the target alone."""
    d, m = self.data, self.model
    target, foreign = np.zeros(5), np.zeros(5)
    f6 = np.zeros(6)
    for i, c in enumerate(d.contact[: d.ncon]):
      for geom, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
        f = self.finger5_of_geom[geom]
        if f < 0:
          continue
        b_other = m.geom_bodyid[other]
        if b_other == self.object_body:
          mujoco.mj_contactForce(m, d, i, f6)
          target[f] += abs(f6[0])
        elif m.body_rootid[b_other] != m.body_rootid[m.geom_bodyid[geom]]:
          mujoco.mj_contactForce(m, d, i, f6)
          foreign[f] += abs(f6[0])
    return target, foreign

  # -- control -----------------------------------------------------------------------------------
  def command(self, q_arm_target, q_hand_target) -> None:
    """Apply position targets for one control tick and advance the simulation by it."""
    self.data.ctrl[self.arm_act] = q_arm_target
    target = np.asarray(q_hand_target, float)
    if self.servo is None:
      self._hand_filtered += self._alpha * (target - self._hand_filtered)
      self.data.ctrl[self.hand_act] = self._hand_filtered
    for i in range(1, self.substeps + 1):
      if self.servo is not None:
        # StepSimHand's default stream interpolation. The drive owns delay and filtering.
        cmd = self._hand_target + (i / self.substeps) * (target - self._hand_target)
        self.servo.step(self.model, self.data, cmd)
      if self.belt_v is not None:
        self.data.qvel[self.belt_dof] = self.belt_v
      if i == self.substeps:
        mujoco.mj_getState(self.model, self.data, self._observation_state, _INTEGRATION)
      mujoco.mj_step(self.model, self.data)
    self._hand_target = target.copy()
    self.t += self.dt


def upright_rotation(asset: ObjectAsset, min_probability: float = 0.02, axes: np.ndarray | None = None) -> np.ndarray:
  """Rotation (object -> world) of the tallest resting pose that has a real support face.

  The scanned lab meshes have arbitrary axes, so "standing" is found from the stable poses of
  the convex hull: among those with at least ``min_probability`` (a flat base rather than an
  edge), the one in which the object is tallest. For a bottle or a can this is standing up.
  ``axes``: optional (3,3) box axes of the object in its mesh frame, see below.
  """
  import trimesh

  mesh = asset.mesh()
  poses, probs = trimesh.poses.compute_stable_poses(mesh.convex_hull, center_mass=asset.com, n_samples=1, threshold=0.0)
  keep = [i for i, p in enumerate(probs) if p >= min_probability] or [int(np.argmax(probs))]
  if axes is not None:
    # Prefer poses that stand on a face of the object's box (rows of ``axes``, mesh frame): a
    # tall object with an uneven base otherwise "stands" leaning on an edge of its hull.
    square = [i for i in keep if np.abs(axes @ poses[i][:3, :3].T[:, 2]).max() > np.cos(np.radians(15.0))]
    keep = square or keep
  height = [float(np.ptp(mesh.vertices @ poses[i][:3, :3].T, axis=0)[2]) for i in keep]
  return np.asarray(poses[keep[int(np.argmax(height))]][:3, :3], dtype=float)


def placed_pose(asset: ObjectAsset, R: np.ndarray, xy, yaw: float, lift: float = 0.001) -> np.ndarray:
  """World pose with orientation ``R`` turned by ``yaw`` about the vertical, its bounding box
  centred on ``xy`` and its lowest point just above the table."""
  c, s = np.cos(yaw), np.sin(yaw)
  T = np.eye(4)
  T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
  verts = np.asarray(asset.mesh().vertices) @ T[:3, :3].T
  T[:2, 3] = np.asarray(xy) - 0.5 * (verts[:, :2].min(axis=0) + verts[:, :2].max(axis=0))
  T[2, 3] = lift - verts[:, 2].min()
  return T
