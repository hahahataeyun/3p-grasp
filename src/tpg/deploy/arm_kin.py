"""Kinematic model of the arm + Wuji Hand 1 that the grasp controller and the pipeline compute with.

``load(robot)`` with ``robot`` one of ``xarm6`` (default, ``tpg.robot.xarm6_wuji``) or ``rb7`` / ``rb8`` / ``rb13``
(RB-Y1M right arm, plus torso_5 or torso_0..5, ``tpg.robot.rby1_wuji``, see ``outputs/rby1/CONTRACT.md``). ``None``
reads ``TPG_ROBOT`` and falls back to ``xarm6``.

Everything the controller computes is in the frame of the compiled model (``frame``): for the xArm that is the arm base
frame the pipeline already works in; for the RB it is whatever frame ``build_spec()`` puts the robot in, and
``model_from_world`` converts world poses into it. ``up`` is the world's vertical in that frame (the direction of the
scripted lift and of "rise").
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

from tpg.robot import xarm6_wuji as rw

ROBOTS = ("xarm6", "rb7", "rb8", "rb13")


@dataclass
class ArmKin:
  robot: str
  model: mujoco.MjModel
  arm_joints: tuple
  hand_joints: tuple
  model_from_world: np.ndarray  # 4x4: model frame <- world
  ready_arm: np.ndarray | None = None

  def __post_init__(self):
    m = self.model
    self.n_arm = len(self.arm_joints)
    self.arm_adr = rw.joint_qpos_adr(m, self.arm_joints)
    self.hand_adr = rw.joint_qpos_adr(m, self.hand_joints)
    self.arm_dofs = np.array([m.jnt_dofadr[m.joint(n).id] for n in self.arm_joints])
    rng = np.array([m.joint(j).range for j in self.arm_joints])
    self.arm_lower, self.arm_upper = rng[:, 0].copy(), rng[:, 1].copy()
    self.up = self.model_from_world[:3, :3] @ np.array([0.0, 0.0, 1.0])

  @property
  def is_xarm(self) -> bool:
    return self.robot == "xarm6"

  def to_model(self, T_world: np.ndarray) -> np.ndarray:
    return self.model_from_world @ np.asarray(T_world, float)

  def points_to_model(self, p_world: np.ndarray) -> np.ndarray:
    M = self.model_from_world
    return np.asarray(p_world, float) @ M[:3, :3].T + M[:3, 3]

  def vectors_to_model(self, v_world: np.ndarray) -> np.ndarray:
    return np.asarray(v_world, float) @ self.model_from_world[:3, :3].T


def robot_name(robot: str | None = None) -> str:
  name = (robot or os.environ.get("TPG_ROBOT") or "xarm6").lower()
  if name not in ROBOTS:
    raise ValueError(f"unknown robot {name!r}; one of {ROBOTS}")
  return name


def _root_pose(model: mujoco.MjModel, data: mujoco.MjData, body: str) -> np.ndarray:
  T = np.eye(4)
  b = model.body(body).id
  T[:3, :3] = data.xmat[b].reshape(3, 3)
  T[:3, 3] = data.xpos[b]
  return T


def load(robot: str | None = None) -> ArmKin:
  name = robot_name(robot)
  if name == "xarm6":
    return ArmKin("xarm6", rw.compile_model(), rw.ARM_JOINTS, rw.HAND_JOINTS, np.eye(4))
  from tpg.robot import rby1_wuji as rb  # owned by the RB model team (Astra Reach)

  spec = rb.spec(mode=name)
  model = spec.build_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  # The model is either placed in the world (its root body at ``base_world``) or in the RB base frame (root at the
  # origin); in the second case world poses have to be moved into the base frame.
  base_world = np.asarray(spec.base_world, float)
  root = model.body(1).name  # first body under the world: the fixed RB base
  T_root = _root_pose(model, data, root)
  if np.allclose(T_root, base_world, atol=1e-6):
    model_from_world = np.eye(4)
  else:
    model_from_world = T_root @ np.linalg.inv(base_world)
  return ArmKin(name, model, tuple(spec.arm_joints), tuple(spec.hand_joints), model_from_world,
                np.asarray(spec.ready_arm, float))
