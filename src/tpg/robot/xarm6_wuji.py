"""xArm6 + Wuji Hand 1 (right) model.

The combined model is assembled at load time from three sources (see CLAUDE.md):

* ``assets/xarm6.xml``: the arm.
* ``assets/wuji/mjcf/right_simplified.xml``: hand geometry, inertias and collision geoms
  (the model the hand sysid was fitted on).
* ``assets/wuji/urdf/right_ppo_screw_mount.urdf``: calibrated kinematics. Its
  ``xarm_flange -> right_palm_link`` mount and its per-joint origins/limits (which contain the
  encoder zero offsets) overwrite the MJCF values, so a simulated joint angle equals the encoder
  reading of the real hand.

Hand actuator gains come from ``assets/hand_calib_20261129.json`` (fitted at 10 ms,
``implicitfast``). The absolute torque constant is not identified, so force ranges stay nominal.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).parent / "assets"
ARM_XML = ASSETS / "xarm6.xml"
HAND_XML = ASSETS / "wuji" / "mjcf" / "right_simplified.xml"
HAND_URDF = ASSETS / "wuji" / "urdf" / "right_ppo_screw_mount.urdf"
HAND_CALIB = ASSETS / "hand_calib_20261129.json"
HAND_CONSTS = ASSETS / "hand1_consts.json"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
HAND_JOINTS = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
# Thumb, index, middle: the three grasping fingers of the three-point interface.
GRASP_FINGERS = (1, 2, 3)
GRASP_JOINTS = tuple(f"right_finger{f}_joint{j}" for f in GRASP_FINGERS for j in range(1, 5))
IDLE_JOINTS = tuple(j for j in HAND_JOINTS if j not in GRASP_JOINTS)
TIP_SITES = tuple(f"right_finger{f}_tip" for f in range(1, 6))
GRASP_TIP_SITES = tuple(f"right_finger{f}_tip" for f in GRASP_FINGERS)
# The tip frames sit at the very end of the distal links. Contacts are made with the pads, whose
# centres (measured on the distal collision meshes) lie behind the end and off the link axis.
# Pad sites share the tip frame orientation: +x is the outward pad normal, +z points distally.
# Fingers 2-5 share one geometry (same distal link and tip frame), so ring and little use the index's offset.
PAD_OFFSET = {1: (0.0105, 0.0, -0.015), 2: (0.009, 0.0, -0.012), 3: (0.009, 0.0, -0.012),
              4: (0.009, 0.0, -0.012), 5: (0.009, 0.0, -0.012)}
GRASP_PAD_SITES = tuple(f"right_finger{f}_pad" for f in GRASP_FINGERS)
FINGERS = (1, 2, 3, 4, 5)
# Steerable grasp (policy v2): the thumb plus any two of the other four fingers, as (thumb, a, b) with a < b.
FINGER_SETS = tuple((1, a, b) for a in range(2, 6) for b in range(a + 1, 6))


def joints_of(fingers) -> tuple[str, ...]:
  """Joint names of ``fingers`` (1 = thumb ... 5 = little), four each, in finger order."""
  return tuple(f"right_finger{f}_joint{j}" for f in fingers for j in range(1, 5))


def tips_of(fingers) -> tuple[str, ...]:
  return tuple(f"right_finger{f}_tip" for f in fingers)


def pads_of(fingers) -> tuple[str, ...]:
  return tuple(f"right_finger{f}_pad" for f in fingers)
PALM_BODY = "right_palm_link"
FLANGE_BODY = "link6"
PALM_SITE = "palm_site"

# Position servo that reproduces the real xArm's tracking with payload gravity rejected
# (values validated against recorded xArm motion in mjlab_manipulation's IL_ARTICULATION).
HAND_FRICTION = (1.0, 0.005, 0.0001)
ARM_KP = 9000.0
ARM_KV = 125.0

_PALM_EXCLUDES = (
  "right_finger1_link1",
  "right_finger1_link2",
  "right_finger2_link2",
  "right_finger3_link2",
  "right_finger4_link2",
  "right_finger5_link2",
)


def _rpy_to_quat(rpy) -> np.ndarray:
  """URDF fixed-axis roll-pitch-yaw to a (w, x, y, z) quaternion."""
  r, p, y = (float(v) for v in rpy)
  cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
  return np.array(
    [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
    ]
  )


def _vec(text: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
  return np.array([float(v) for v in text.split()]) if text else np.array(default)


@dataclass(frozen=True)
class HandCalibration:
  """Calibrated hand kinematics read from the screw-mount URDF."""

  mount_pos: np.ndarray  # xarm flange (link6) -> palm
  mount_quat: np.ndarray
  body_pos: dict[str, np.ndarray]  # child link name -> pose in parent link
  body_quat: dict[str, np.ndarray]
  joint_range: dict[str, tuple[float, float]]
  tip_pos: dict[str, np.ndarray]  # "right_fingerN_link4" -> fingertip frame in that link
  tip_quat: dict[str, np.ndarray]


@lru_cache(maxsize=1)
def hand_calibration() -> HandCalibration:
  root = ET.parse(HAND_URDF).getroot()
  mount_pos = mount_quat = None
  body_pos, body_quat, joint_range, tip_pos, tip_quat = {}, {}, {}, {}, {}
  for joint in root.iter("joint"):
    if joint.find("parent") is None:
      continue
    origin = joint.find("origin")
    xyz = _vec(origin.get("xyz") if origin is not None else None)
    quat = _rpy_to_quat(_vec(origin.get("rpy") if origin is not None else None))
    parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
    name, kind = joint.get("name"), joint.get("type")
    if name == "wuji_mount":
      mount_pos, mount_quat = xyz, quat
    elif kind == "revolute":
      axis = _vec(joint.find("axis").get("xyz"))
      if not np.allclose(axis, (0, 1, 0)):
        raise ValueError(f"{name}: unexpected joint axis {axis}")
      body_pos[child], body_quat[child] = xyz, quat
      limit = joint.find("limit")
      joint_range[name] = (float(limit.get("lower")), float(limit.get("upper")))
    elif kind == "fixed" and child.endswith("_tip_link"):
      tip_pos[parent], tip_quat[parent] = xyz, quat
  if mount_pos is None or len(joint_range) != 20 or len(tip_pos) != 5:
    raise ValueError(f"unexpected structure in {HAND_URDF}")
  return HandCalibration(mount_pos, mount_quat, body_pos, body_quat, joint_range, tip_pos, tip_quat)


@lru_cache(maxsize=1)
def hand_actuator_params() -> dict[str, np.ndarray]:
  """Per-joint actuator parameters in ``HAND_JOINTS`` order."""
  calib = json.loads(HAND_CALIB.read_text())
  consts = json.loads(HAND_CONSTS.read_text())
  if tuple(consts["joint_names"]) != HAND_JOINTS:
    raise ValueError("hand1_consts joint order differs from HAND_JOINTS")
  p = calib["params"]
  return {
    "kp": np.array(p["kp"]),
    "kv": np.array(p["kv"]),
    "kp_nominal": np.array(p["kp_nominal"]),
    "kv_nominal": np.array(p["kv_nominal"]),
    "armature": np.array(p["armature"]),
    "forcerange": np.array(p["forcerange_nominal"]),
    "delay_s": np.array(calib["servo"]["delay_s"]),
    "effort_sign": np.array(calib["servo"]["effort_sign"]),
  }


def _mesh_assets(xml_path: Path, spec: mujoco.MjSpec, prefix: str = "") -> dict[str, bytes]:
  mesh_dir = xml_path.parent / spec.meshdir
  return {f"{prefix}{mesh.file}": (mesh_dir / mesh.file).read_bytes() for mesh in spec.meshes}


def _hand_spec(calibrated_gains: bool) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(HAND_XML))
  assets = _mesh_assets(HAND_XML, spec)
  cal = hand_calibration()
  act = hand_actuator_params()

  for child, pos in cal.body_pos.items():
    body = spec.body(child)
    body.pos, body.quat = pos, cal.body_quat[child]
  for i, name in enumerate(HAND_JOINTS):
    joint = spec.joint(name)
    joint.range = cal.joint_range[name]
    if calibrated_gains:  # otherwise keep the vendor file's armature
      joint.armature = float(act["armature"][i])

  # Name collision geoms; the upstream file leaves them anonymous.
  for geom in spec.geoms:
    if not (geom.contype or geom.conaffinity):
      continue
    body = geom.parent.name
    if body == PALM_BODY:
      geom.name = "right_palm_col"
    elif geom.meshname.endswith("_softbody_simplified"):
      geom.name = f"{body}_softbody_col"
    else:
      geom.name = f"{body}_col"
  # TPG_GHOST_FINGERS=2,5 (evaluation only): these fingers collide with nothing, to measure whether a policy leans on
  # fingers it was told not to use.
  ghost = [int(f) for f in os.environ.get("TPG_GHOST_FINGERS", "").split(",") if f]
  for geom in spec.geoms:
    if geom.name.endswith("_col") and any(geom.name.startswith(f"right_finger{f}_") for f in ghost):
      geom.contype = geom.conaffinity = 0
  for geom in spec.geoms:
    if geom.name.endswith("_col"):
      geom.friction = HAND_FRICTION
      geom.priority = 1  # the hand's friction wins over the object's
  for body, pos in cal.tip_pos.items():
    spec.body(body).add_site(
      name=body.replace("_link4", "_tip"), pos=pos, quat=cal.tip_quat[body], size=(0.003,), group=4
    )
    finger = int(body.removeprefix("right_finger").removesuffix("_link4"))
    if finger in PAD_OFFSET:
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, np.asarray(cal.tip_quat[body], dtype=float))
      spec.body(body).add_site(
        name=body.replace("_link4", "_pad"),
        pos=np.asarray(pos) + rot.reshape(3, 3) @ np.asarray(PAD_OFFSET[finger]),
        quat=cal.tip_quat[body],
        size=(0.003,),
        group=4,
      )
  spec.body(PALM_BODY).add_site(name=PALM_SITE, pos=(0, 0, 0), size=(0.004,), group=4)
  for link in _PALM_EXCLUDES:
    spec.add_exclude(bodyname1=PALM_BODY, bodyname2=link)

  kp = act["kp"] if calibrated_gains else act["kp_nominal"]
  kv = act["kv"] if calibrated_gains else act["kv_nominal"]
  for i, name in enumerate(HAND_JOINTS):
    actuator = spec.actuator(f"{name}_actuator")
    actuator.name = name
    actuator.set_to_position(kp=float(kp[i]), kv=float(kv[i]))
    actuator.ctrlrange = cal.joint_range[name]
    actuator.ctrllimited = True
    actuator.forcerange = (-float(act["forcerange"][i]), float(act["forcerange"][i]))
    actuator.forcelimited = True
  # Solver options are set on the combined model; reset them here so attaching is silent.
  defaults = mujoco.MjSpec().option
  for field in ("tolerance", "iterations", "integrator", "jacobian", "timestep", "solver"):
    setattr(spec.option, field, getattr(defaults, field))
  spec.assets = assets
  return spec


def build_spec(*, calibrated_gains: bool = True) -> mujoco.MjSpec:
  """Return the combined xArm6 + Wuji Hand 1 ``MjSpec`` (robot only, no scene)."""
  arm = mujoco.MjSpec.from_file(str(ARM_XML))
  arm.modelname = "xarm6_wuji"
  arm_assets = _mesh_assets(ARM_XML, arm)
  for geom in list(arm.geoms):
    if geom.name == "hand_mount_visual":  # placeholder for the older mount estimate
      arm.delete(geom)
  for body in arm.bodies:
    kinds = {"visual": 0, "collision": 0}
    for geom in body.geoms:
      kind = "visual" if geom.group == 1 else "collision"
      geom.name = f"{body.name}_{kind}" + (f"_{kinds[kind]}" if kinds[kind] else "")
      kinds[kind] += 1
  for name in ARM_JOINTS:
    joint = arm.joint(name)
    actuator = arm.add_actuator(name=name, target=name)
    actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
    actuator.set_to_position(kp=ARM_KP, kv=ARM_KV)
    actuator.ctrlrange = joint.range
    actuator.ctrllimited = True
    actuator.forcerange = joint.actfrcrange
    actuator.forcelimited = True

  hand = _hand_spec(calibrated_gains)
  cal = hand_calibration()
  flange = arm.body(FLANGE_BODY)
  flange.add_site(name="flange_site", pos=(0, 0, 0), size=(0.004,), group=4)
  frame = flange.add_frame(pos=cal.mount_pos, quat=cal.mount_quat)
  arm.attach(hand, frame=frame, prefix="")

  arm.assets = {**arm_assets, **hand.assets}
  arm.meshdir = ""
  arm.option.timestep = 0.01
  arm.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  return arm


def compile_model(**kwargs) -> mujoco.MjModel:
  return build_spec(**kwargs).compile()


def joint_qpos_adr(model: mujoco.MjModel, names) -> np.ndarray:
  return np.array([model.jnt_qposadr[model.joint(n).id] for n in names])


@lru_cache(maxsize=1)
def hand_soft_limits() -> tuple[np.ndarray, np.ndarray]:
  """Soft joint limits (encoder convention) in ``HAND_JOINTS`` order.

  The deploy constants give soft limits for the uncalibrated MJCF zero; shift them by the
  per-joint offset between the calibrated URDF limits and the MJCF hard limits.
  """
  consts = json.loads(HAND_CONSTS.read_text())
  cal = hand_calibration()
  lower_cal = np.array([cal.joint_range[n][0] for n in HAND_JOINTS])
  offset = lower_cal - np.array(consts["hard_lower"])
  return np.array(consts["soft_lower"]) + offset, np.array(consts["soft_upper"]) + offset
