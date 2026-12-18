"""MuJoCo scene pieces shared by the CPU tools and the mjlab task: object bodies and a
single-object scene (robot + support plane + one free object)."""

from __future__ import annotations

import os

import mujoco
import numpy as np

from tpg.objects.ycb import ObjectAsset
from tpg.robot import xarm6_wuji as rw

OBJECT_BODY = "object"
OBJECT_JOINT = "object_joint"
GROUND_GEOM = "ground"
OBJECT_FRICTION = (0.8, 0.005, 0.0001)

# Ring and little fingers are not part of the three-point interface. They are held in a tight
# curl that was checked to be free of self-contact (finger -> joints 1..4 [rad]).
IDLE_POSE = {
  4: (1.45, 0.0, 1.45, 0.6),
  5: (1.45, -0.15, 1.45, 0.6),
}
# Open pre-grasp posture of the grasp fingers (thumb, index, middle), joint 1..4 each.
OPEN_POSE = {
  1: (0.9, 0.5, 0.2, 0.3),
  2: (0.5, 0.0, 0.4, 0.3),
  3: (0.5, 0.0, 0.4, 0.3),
}
# Steerable grasp (policy v2): any of fingers 2-5 may grasp or stay curled, with the same poses for all four.
CURL_POSE = (1.45, 0.0, 1.45, 0.6)
OPEN_FINGER_POSE = (0.5, 0.0, 0.4, 0.3)


def curl_pose(f: int, fingers) -> tuple[float, ...]:
  """Curled pose of an unused finger ``f`` (2-5). Two curled neighbours touch unless spread (searched for every finger
  set): the one nearer the thumb flexes less at its base, the other turns 0.2 rad away from it."""
  nxt = f < 5 and (f + 1) not in fingers
  prev = f > 2 and (f - 1) not in fingers
  return (1.3 if nxt else CURL_POSE[0], -0.2 if prev else CURL_POSE[1], CURL_POSE[2], CURL_POSE[3])


def hand_pose_for(fingers) -> np.ndarray:
  """Open grasp ``fingers``, the others curled (``HAND_JOINTS`` order, within soft limits). With (1, 2, 3) this is
  ``nominal_hand_pose`` except for the little finger's abduction."""
  q = np.zeros(20)
  for f in range(1, 6):
    pose = OPEN_POSE[1] if f == 1 else (OPEN_FINGER_POSE if f in fingers else curl_pose(f, fingers))
    q[(f - 1) * 4 : f * 4] = pose
  lo, hi = rw.hand_soft_limits()
  return np.clip(q, lo, hi)


# Fingers pointing straight down, palm facing +y (to the robot's left).
ARM_HOME = np.array([0.0, -0.5, -1.0, 0.0, 1.5, 0.0])
# Start posture of the existing deployment on this arm (``init_joint_pos``;
# same as AutoDex ``XARM_INIT``). With the Wuji mount the palm faces down and the fingers point
# forward (+x), palm at about (0.46, -0.12, 0.49) m. A first palm-down posture solved here folded
# the forearm down beside the upper arm (wrist 18 cm from the base column) and is not used.
ARM_HOME_PALM_DOWN = np.array([-0.21991149, -0.20245819, -1.13620934, 2.33175988, 0.31939525, 2.36492114])
ARM_STARTS = {"palm down": ARM_HOME_PALM_DOWN, "fingers down": ARM_HOME}


def nominal_hand_pose() -> np.ndarray:
  """Open grasp fingers, curled idle fingers; ``HAND_JOINTS`` order, within soft limits."""
  q = np.zeros(20)
  for f in range(1, 6):
    for j in range(1, 5):
      q[(f - 1) * 4 + j - 1] = (OPEN_POSE[f] if f in OPEN_POSE else IDLE_POSE[f])[j - 1]
  lo, hi = rw.hand_soft_limits()
  return np.clip(q, lo, hi)


def object_spec(asset: ObjectAsset, *, rgba=(0.8, 0.5, 0.2, 1.0)) -> mujoco.MjSpec:
  """Free body ``object`` with a visual mesh and CoACD collision hulls.

  Body and joint names are the same for every object so the specs can be used as variants of
  one entity. Mass is distributed over the hulls by volume and sums to the asset's mass.
  """
  spec = mujoco.MjSpec()
  spec.modelname = f"object_{asset.name}"
  body = spec.worldbody.add_body(name=OBJECT_BODY)
  body.add_freejoint(name=OBJECT_JOINT)
  spec.add_mesh(name="object_visual", file=str(asset.mesh_path))
  body.add_geom(
    name="object_visual",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname="object_visual",
    contype=0,
    conaffinity=0,
    group=2,
    mass=0.0,
    rgba=rgba,
  )
  import trimesh

  hulls = [trimesh.load(p, process=False, force="mesh") for p in asset.collision_paths]
  volumes = np.array([abs(h.convex_hull.volume) for h in hulls])
  masses = asset.mass * volumes / volumes.sum()
  for i, path in enumerate(asset.collision_paths):
    spec.add_mesh(name=f"object_col_{i:02d}", file=str(path))
    body.add_geom(
      name=f"object_col_{i:02d}",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"object_col_{i:02d}",
      group=3,
      # Bits 1 and 2: the hand's proximal geoms use collision bit 2, the rest bit 1. Bit 3 (value 4) is the conveyor
      # belt's (TPG_CONVEYOR): it touches the object alone.
      contype=7 if os.environ.get("TPG_CONVEYOR") else 3,
      conaffinity=7 if os.environ.get("TPG_CONVEYOR") else 3,
      mass=float(masses[i]),
      friction=OBJECT_FRICTION,
      # TPG_OBJ_CONDIM=4 or 6 (contact-model checks): torsional (and rolling) friction from OBJECT_FRICTION.
      condim=int(os.environ.get("TPG_OBJ_CONDIM", "3")),
      # TPG_OBJ_SOLREF=timeconst,dampratio (contact-model checks); MuJoCo default 0.02,1.
      solref=tuple(float(v) for v in os.environ.get("TPG_OBJ_SOLREF", "0.02,1").split(",")),
      rgba=(0.3, 0.6, 0.9, 0.4),
    )
  if asset.physical_com is not None:
    # Hidden mass distribution: the body's inertia is given explicitly (a uniform box of the
    # object's size about the shifted centre of mass) instead of following the geoms.
    ext = asset.bbox_max - asset.bbox_min
    body.explicitinertial = True
    body.mass = asset.mass
    body.ipos = asset.physical_com
    body.inertia = asset.mass / 12.0 * np.array([ext[1] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[1] ** 2])
  return spec


BELT_BODY = "belt"
BELT_TOP = 0.006  # [m] belt surface above the ground plane (the 5 mm plate clears the ground by 1 mm)
BELT_HALF = 0.35  # [m] half side of the square belt plate around the object


def belt_spec() -> mujoco.MjSpec:
  """Conveyor belt (TPG_CONVEYOR): a heavy square plate on two horizontal slide joints, whose velocity the task writes
  every step. It collides with the target object (collision bit 3, the object's alone) and with the hand (bits 1 and
  2): fingers that reach the surface ride with the belt, as on a real conveyor, instead of scraping the static ground
  under it. It clears the ground by 1 mm, so the two never touch."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=BELT_BODY)
  for axis, name in (((1, 0, 0), "belt_x"), ((0, 1, 0), "belt_y")):
    body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
  # TPG_BELT_HAND=0: the belt touches the object alone. TPG_BELT_HALF_THICK [m]: half thickness of the plate; with
  # the hand on it (bit 8 of the hand's collision geoms, ``hand_touches_belt``) it reaches into the ground freely.
  touches_hand = os.environ.get("TPG_BELT_HAND", "1") != "0"
  half = float(os.environ.get("TPG_BELT_HALF_THICK", "0.02"))
  body.add_geom(name="belt_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=(BELT_HALF, BELT_HALF, half),
                pos=(0.0, 0.0, BELT_TOP - half), contype=8 if touches_hand else 4, conaffinity=4, mass=50.0,
                friction=OBJECT_FRICTION,
                rgba=(0.2, 0.2, 0.22, 1.0))
  if os.environ.get("TPG_BELT_STRIPES"):  # renders only: massless visual grid lines so the belt's motion shows
    for i in range(-6, 7):
      for size, pos in (((0.004, BELT_HALF, 0.0005), (0.05 * i, 0.0, BELT_TOP)),
                        ((BELT_HALF, 0.004, 0.0005), (0.0, 0.05 * i, BELT_TOP))):
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, contype=0, conaffinity=0, density=0.0,
                      group=2, rgba=(0.85, 0.85, 0.8, 1.0) if i % 2 == 0 else (0.45, 0.45, 0.47, 1.0))
  return spec


def hand_touches_belt(spec: mujoco.MjSpec) -> None:
  """Conveyor (TPG_CONVEYOR): the hand's collision geoms also answer collision bit 8, which only the belt plate uses
  (their own bits stay as they are, so nothing else changes)."""
  if not os.environ.get("TPG_CONVEYOR") or os.environ.get("TPG_BELT_HAND", "1") == "0":
    return
  for geom in spec.geoms:
    if geom.contype or geom.conaffinity:
      geom.conaffinity = int(geom.conaffinity) | 8


def selected_robot():
  """Opt in to a fixed-base RB-Y1M. Default to the original xArm scene."""
  if os.environ.get("TPG_ROBOT", "xarm6") == "xarm6":
    return None
  from tpg.robot import rby1_wuji

  return rby1_wuji.spec()


def build_scene(asset: ObjectAsset | None = None, *, calibrated_gains: bool = True) -> mujoco.MjSpec:
  """Robot at the world origin on a support plane at z = 0, optionally with one object."""
  spec = (selected_robot() or rw).build_spec(calibrated_gains=calibrated_gains)
  hand_touches_belt(spec)
  spec.worldbody.add_geom(
    name=GROUND_GEOM,
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=(2.0, 2.0, 0.05),
    contype=3,
    conaffinity=3,
    friction=OBJECT_FRICTION,
    rgba=(0.85, 0.75, 0.6, 1.0),
  )
  spec.worldbody.add_light(pos=(0.3, 0.0, 1.5), dir=(0, 0, -1))
  if asset is not None:
    frame = spec.worldbody.add_frame()
    spec.attach(object_spec(asset), frame=frame, prefix="")
  return spec


def resting_pose(asset: ObjectAsset, xy=(0.40, 0.0), yaw: float = 0.0, lift: float = 0.001) -> np.ndarray:
  """4x4 world pose of the object standing in its mesh frame (z up) on the support plane."""
  c, s = np.cos(yaw), np.sin(yaw)
  T = np.eye(4)
  T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
  centre = 0.5 * (asset.bbox_min[:2] + asset.bbox_max[:2])
  T[:2, 3] = np.asarray(xy) - T[:2, :2] @ centre
  T[2, 3] = -asset.bbox_min[2] + lift
  return T


def set_object_pose(model: mujoco.MjModel, data: mujoco.MjData, T: np.ndarray) -> None:
  adr = model.jnt_qposadr[model.joint(OBJECT_JOINT).id]
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3]).ravel())
  data.qpos[adr : adr + 3] = T[:3, 3]
  data.qpos[adr + 3 : adr + 7] = quat
