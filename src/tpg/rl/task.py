"""Last-centimetre grasp task (Sec. II-D): close, stabilise and lift from a handoff state.

Pieces:
* ``GraspTask`` (a command term): owns the episode state. On reset it loads a handoff state for
  the environment's object, and every step it updates contacts, the stage (0 = contact
  acquisition, 1 = lift) and the success metric.
* ``GraspAction``: 12 finger velocity residuals added to a model-based closing command, and
  6 arm joint velocities added to the scripted lift. Velocities are integrated into joint
  position targets because both real robots are position-commanded (see CLAUDE.md).
* Reward terms: reach (eq. 5-6), contact, lift (eq. 7), action-rate penalties.

The policy observes only finger joint positions, finger joint velocities and its previous
action, stacked over two steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_matrix, quat_inv, quat_mul

from tpg.robot import xarm6_wuji as rw
from tpg.sim import scene as scene_lib

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

TASK_NAME = "grasp"
ACTION_NAME = "grasp"
N_FINGER = len(rw.GRASP_JOINTS)  # 12
# TPG_SUPPORT_ACT=1 (with TPG_SUPPORT=2): the policy also sees the ring and little finger joints and
# adds a residual to their scripted support motion: 8 more actions after the 12 finger and 6 arm ones.
import os as _os_early  # noqa: E402

SUPPORT_ACT = _os_early.environ.get("TPG_SUPPORT_ACT", "0") not in ("", "0")
N_SUPPORT_ACT = 8 if SUPPORT_ACT else 0
N_ARM = len(rw.ARM_JOINTS)  # 6
FINGER_CONTACT_SENSOR = "finger_object_contact"


def _env_float(name: str, default: float) -> float:
  """Experiment override from the environment (set identically for training and evaluation)."""
  import os

  return float(os.environ.get(name, default))


def _dls(J: torch.Tensor, v: torch.Tensor, damping: float) -> torch.Tensor:
  """Damped least squares: J^T (J J^T + damping^2 I)^-1 v, batched."""
  JJt = J @ J.transpose(1, 2)
  eye = torch.eye(JJt.shape[-1], device=J.device).expand_as(JJt)
  return (J.transpose(1, 2) @ torch.linalg.solve(JJt + damping**2 * eye, v.unsqueeze(-1))).squeeze(
    -1
  )


class _Jacobians:
  """World-batched point Jacobians through mujoco_warp."""

  def __init__(self, env: ManagerBasedRlEnv):
    self._env = env
    n, nv = env.num_envs, env.sim.mj_model.nv
    with wp.ScopedDevice(env.sim.wp_device):
      self._jacp = wp.zeros((n, 3, nv), dtype=float)
      self._jacr = wp.zeros((n, 3, nv), dtype=float)
      self._point = wp.zeros(n, dtype=wp.vec3)
      self._body = wp.zeros(n, dtype=wp.int32)
    self._jacp_t = wp.to_torch(self._jacp)
    self._jacr_t = wp.to_torch(self._jacr)
    self._point_t = wp.to_torch(self._point).view(n, 3)

  def compute(self, point_w: torch.Tensor, body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns views (N,3,nv) valid until the next call."""
    self._point_t[:] = point_w
    self._body.fill_(body_id)
    with wp.ScopedDevice(self._env.sim.wp_device):
      mjwarp.jac(
        self._env.sim.wp_model,
        self._env.sim.wp_data,
        self._jacp,
        self._jacr,
        self._point,
        self._body,
      )
    return self._jacp_t, self._jacr_t


# ------------------------------------------------------------------------------------------
# Task state
# ------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------
# Clutter (TPG_CLUTTER=<handoff_clutter .npz>): a share TPG_CLUTTER_FRAC of the environments each simulate one
# fixed pile from ``tpg.rl.handoff_clutter`` (target + up to N_NEIGHBOURS neighbour entities), the others the
# single-object pre-grasps as before (neighbours parked out of the way).
# ------------------------------------------------------------------------------------------
N_NEIGHBOURS = 6


@dataclass
class ClutterLayout:
  is_clutter: np.ndarray  # (n,) bool
  scene: np.ndarray  # (n,) clutter row of each clutter environment (-1 for the others)
  target_variant: np.ndarray  # (n,) index into the target names
  nb_variant: np.ndarray  # (N_NEIGHBOURS, n) index into the neighbour names


_LAYOUTS: dict = {}


def _name_set(var: str) -> set[str]:
  return {x for x in _os.environ.get(var, "").split(",") if x}


def object_allowed(name: str) -> bool:
  """TPG_HOLDOUT=a,b: objects kept out of training (single pre-grasps and piles, as target or neighbour);
  TPG_ONLY=a,b: only these objects as targets (evaluation on a held-out set). Both empty: everything."""
  only = _name_set("TPG_ONLY")
  return name not in _name_set("TPG_HOLDOUT") and (not only or name in only)


def clutter_rows_allowed(data) -> list[int]:
  """Pile rows whose target passes ``object_allowed`` and, with TPG_HOLDOUT, none of whose neighbours is held out."""
  names = [str(x) for x in data["object_names"]]
  hold = _name_set("TPG_HOLDOUT")
  keep = []
  for r, t in enumerate(data["object_id"]):
    nbs = {names[int(j)] for j in data["neighbour_ids"][r] if j >= 0}
    if object_allowed(names[int(t)]) and not (nbs & hold):
      keep.append(r)
  return keep


def clutter_layout(n: int, clutter_path: str, frac: float, target_names, slots) -> ClutterLayout:
  """Which environment simulates what (fixed for the run: mjlab assigns mesh variants once)."""
  key = (n, clutter_path, frac, tuple(target_names), tuple(slots), _os.environ.get("TPG_CLUTTER_ROWS", ""),
         _os.environ.get("TPG_HOLDOUT", ""), _os.environ.get("TPG_ONLY", ""))
  if key in _LAYOUTS:
    return _LAYOUTS[key]
  data = np.load(clutter_path)
  c_names = [str(x) for x in data["object_names"]]
  nb_names = neighbour_names(clutter_path)
  rows = len(data["object_id"])
  n_c = int(round(frac * n))
  is_c = np.arange(n) < n_c
  # TPG_CLUTTER_ROWS=3,17,...: only these piles (renders of chosen scenes); default all, in order.
  pick = [int(r) for r in _os.environ.get("TPG_CLUTTER_ROWS", "").split(",") if r] or list(range(max(rows, 1)))
  if _os.environ.get("TPG_HOLDOUT") or _os.environ.get("TPG_ONLY"):
    allowed = set(clutter_rows_allowed(data))
    pick = [r for r in pick if r in allowed]
    if not pick:
      raise ValueError("TPG_HOLDOUT/TPG_ONLY leave no pile rows")
  scene = np.where(is_c, np.array(pick)[np.arange(n) % len(pick)], -1)
  target = np.empty(n, dtype=int)
  nb = np.zeros((N_NEIGHBOURS, n), dtype=int)
  for i in range(n):
    if is_c[i]:
      r = scene[i]
      target[i] = list(target_names).index(c_names[int(data["object_id"][r])])
      for k, j in enumerate(data["neighbour_ids"][r][:N_NEIGHBOURS]):
        nb[k, i] = nb_names.index(c_names[int(j)]) if j >= 0 else 0
    else:
      target[i] = slots[(i - n_c) % len(slots)]
  _LAYOUTS[key] = ClutterLayout(is_c, scene, target, nb)
  return _LAYOUTS[key]


def neighbour_names(clutter_path: str) -> list[str]:
  data = np.load(clutter_path)
  c_names = [str(x) for x in data["object_names"]]
  used = sorted({c_names[int(j)] for j in np.asarray(data["neighbour_ids"]).ravel() if j >= 0})
  return used or c_names[:1]


@dataclass(kw_only=True)
class GraspTaskCfg(CommandTermCfg):
  handoff_path: str
  object_names: tuple[str, ...]
  robot_name: str = "robot"
  object_name: str = "object"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only on reset

  # Stage transition (Sec. II-D3).
  two_contact_timeout: float = 1.6
  # Scripted lift.
  lift_speed: float = 0.15
  lift_height: float = 0.20
  # Seconds between the stage transition and the start of the scripted lift, so the fingers can
  # build grip force first (the paper ramps a grip force; 0 lifts at first contact).
  lift_delay: float = 0.0
  # Success criterion (Sec. III-C).
  success_rise: float = 0.10
  success_hold: float = 0.5
  success_slip: float = 0.03
  # Guidance vector field (eq. 5-6).
  gvf_speed: float = 0.05  # reference fingertip speed far from the target [m/s]
  gvf_decay_dist: float = 0.015  # speed ramps to zero inside this distance [m]
  gvf_rot_gain: float = 2.0  # [1/s]
  # Handoff perturbation applied at reset (object pose error seen by the policy).
  perturb_xy: float = 0.008
  perturb_yaw: float = 0.08
  # Pose / anchor error (TPG_PERTURB_XY, TPG_PERTURB_YAW scale the two above; TPG_PERTURB_PILE=1 also slides a whole
  # pile by an xy error of the same size, which a pile otherwise never gets).
  perturb_pile: bool = False
  # Conveyor (TPG_CONVEYOR=vmax): the object rides on a belt moving at a speed drawn from U(0, vmax) [m/s] in a random
  # horizontal direction (``conveyor_still`` of the episodes stand still). The arm follows an estimate of the belt
  # velocity (speed off by up to ``conveyor_speed_err``, direction by up to ``conveyor_dir_err`` rad) and the grasp
  # targets move with the same estimate, as the tracker's prediction would once the hand hides the object.
  conveyor: float = 0.0
  conveyor_still: float = 0.2
  conveyor_speed_err: float = 0.10
  conveyor_dir_err: float = 0.087
  # TPG_CONVEYOR_TRACK=1: no hand-off of the motion: the arm keeps following the tracked object the whole time (object
  # position and velocity measured ``track_delay`` s late, with noise; latency compensated with the measured
  # velocity). Before the lift the palm is also pulled back to its hand-off offset from the object (``track_gain``
  # 1/s); the grasp targets move with the tracked object. From the lift on only the velocity is followed.
  conveyor_track: bool = False
  track_delay: float = 0.05
  track_gain: float = 3.0
  track_pos_noise: float = 0.001
  track_vel_noise: float = 0.003
  # Ablations (TPG_TRACK_TARGETS=0: the targets move with the integrated feed-forward instead of the tracked shift;
  # TPG_TRACK_FREEZE=1: the track is frozen at the first finger contact, i.e. a hand-off at contact).
  track_targets: bool = True
  # TPG_CONVEYOR_STOP=1: once the lift has reached its height the feed-forward slows to a stop at ``conveyor_decel``
  # m/s^2 (the QP's carry takes over), instead of following the belt to the end of the episode.
  conveyor_stop: bool = False
  conveyor_decel: float = 0.5
  track_freeze: bool = False

  # Carry shake (TPG_SHAKE=1): once the lift has reached its height, random palm motion for ``shake_time`` seconds
  # (per-environment sinusoids of random frequency and phase: ``shake_lin`` m/s and ``shake_ang`` rad/s amplitude,
  # about 2.5 m/s^2 at 1.5 Hz), as the carry to a shelf shakes a held object.
  shake: bool = False
  shake_time: float = 1.5
  shake_lin: float = 0.27
  shake_ang: float = 0.8
  shake_freq: tuple[float, float] = (0.8, 1.8)
  shake_ramp: float = 0.3
  # Carry (TPG_CARRY=1): once the lift has reached its height and the hand has been still for ``carry_pause`` s,
  # the palm follows a random demo-like path until the episode ends: piecewise targets of translation (up to
  # ``carry_lin`` m/s) and turns about the vertical or the forearm axis (up to ``carry_ang`` rad/s, about 90 deg in
  # total each way), approached under acceleration limits. ``carry_hand``: "policy" (the policy keeps driving the
  # fingers; contact targets and normals ride in the palm frame from the lift on) or "hold" (as the demo's
  # ``Mover.hold``: finger targets frozen when the carry starts plus ``carry_squeeze`` rad along the closing).
  carry: bool = False
  carry_hand: str = "policy"
  carry_pause: float = 1.0
  carry_lin: float = 0.20
  carry_ang: float = 0.30
  carry_acc_lin: float = 1.5
  carry_acc_ang: float = 3.0
  carry_seg: tuple[float, float] = (1.0, 4.0)
  carry_turn_max: float = 1.75  # [rad] accumulated turn about each axis before turning back
  carry_reach: float = 0.25  # [m] horizontal distance from the carry start before heading back
  carry_squeeze: float = 0.3
  carry_rise: float = 0.15  # [m] the carry first rises this much (out of a tote) before the random path
  carry_rise_speed: float = 0.15
  carry_drift: float = 0.030  # demo's grip check: failed once the object moved this far or turned
  carry_drift_rot: float = 0.60  # this much in the palm since the carry started
  carry_done: float = 8.0  # [s] of carry that count as a completed carry
  # Thumb offset (TPG_THUMB_OFFSET=d, clutter rows): the pile is slid along the target's long (x) axis so that the
  # thumb's planned contact lands U(-d, d) from the target's centre along it (slide at most 35 mm). The planned
  # contacts stay where they were in the world (as a pose error along the carton would leave them).
  thumb_offset: float = 0.0  # [s] amplitude fades in and out (a sudden start read as 20-30 m/s^2 at the palm)
  # Clutter (see ``clutter_layout``); ``slots`` is the clean environments' object slot list.
  clutter_path: str | None = None
  clutter_frac: float = 0.7
  slots: tuple[int, ...] = ()

  def build(self, env: ManagerBasedRlEnv) -> GraspTask:
    return GraspTask(self, env)


class GraspTask(CommandTerm):
  cfg: GraspTaskCfg

  def __init__(self, cfg: GraspTaskCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.robot_name]
    self.object: Entity = env.scene[cfg.object_name]
    dev, n = self.device, self.num_envs

    # Indices.
    self.arm_ids = torch.tensor(
      self.robot.find_joints(rw.ARM_JOINTS, preserve_order=True)[0], device=dev
    )
    self.hand_ids = torch.tensor(
      self.robot.find_joints(rw.HAND_JOINTS, preserve_order=True)[0], device=dev
    )
    self.finger_ids = torch.tensor(
      self.robot.find_joints(rw.GRASP_JOINTS, preserve_order=True)[0], device=dev
    )
    self.palm_id = self.robot.find_sites((rw.PALM_SITE,))[0][0]
    self.finger_force_limit = torch.tensor(rw.hand_actuator_params()["forcerange"][:N_FINGER], dtype=torch.float, device=dev)

    # Handoff dataset, grouped by object. Environment i simulates object i % K.
    data = np.load(cfg.handoff_path)
    # Pre-grasps solved for the pad centres carry ``pad_misalignment``; the original set was
    # solved for the tip ends, and each must be driven with the control points it was made for.
    sites = rw.GRASP_PAD_SITES if "pad_misalignment" in data.files else rw.GRASP_TIP_SITES
    self.tip_ids = torch.tensor(self.robot.find_sites(sites, preserve_order=True)[0], device=dev)
    names = [str(x) for x in data["object_names"]]
    obj_id = data["object_id"]
    slot_list = list(cfg.slots) or object_slots(cfg.object_names)
    slots = torch.tensor(slot_list, device=dev)
    self.variant = slots[torch.arange(n, device=dev) % len(slots)]
    rows, start, count = [], [], []
    for name in cfg.object_names:
      idx = np.flatnonzero(obj_id == names.index(name)) if name in names else np.array([], dtype=int)
      if len(idx) == 0 and (cfg.clutter_path is None or name in names):
        raise ValueError(f"no handoff states for object {name!r} in {cfg.handoff_path}")
      start.append(len(rows))
      count.append(len(idx))
      rows.extend(idx.tolist())
    rows = np.array(rows, dtype=int)
    as_t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float, device=dev)  # noqa: E731
    self._row_start = torch.tensor(start, device=dev)
    self._row_count = torch.tensor(count, device=dev)
    q_arm, q_hand = data["q_arm"][rows], data["q_hand"][rows]
    pose = data["object_pose"][rows]
    targets, normals = data["targets_object"][rows], data["normals_object"][rows]
    # Finger set of each row (thumb plus two; policy v2 datasets carry it, the others are thumb, index, middle).
    fingers = data["fingers"][rows] if "fingers" in data.files else np.tile(rw.GRASP_FINGERS, (len(rows), 1))
    # Clutter: its rows follow the single-object ones; each clutter environment always resets to its own pile.
    self.is_clutter = torch.zeros(n, dtype=torch.bool, device=dev)
    self._env_row_start = self._row_start[self.variant].clone()
    self._env_row_count = self._row_count[self.variant].clone()
    self.n_nb = 0
    if cfg.clutter_path:
      lay = clutter_layout(n, cfg.clutter_path, cfg.clutter_frac, cfg.object_names, slot_list)
      c = np.load(cfg.clutter_path)
      offset = len(rows)
      q_arm = np.concatenate([q_arm, c["q_arm"]])
      q_hand = np.concatenate([q_hand, c["q_hand"]])
      pose = np.concatenate([pose, c["object_pose"]])
      targets = np.concatenate([targets, c["targets_object"]])
      normals = np.concatenate([normals, c["normals_object"]])
      c_fingers = c["fingers"] if "fingers" in c.files else np.tile(rw.GRASP_FINGERS, (len(c["q_arm"]), 1))
      fingers = np.concatenate([fingers, c_fingers])
      self.is_clutter = torch.tensor(lay.is_clutter, device=dev)
      self.variant = torch.tensor(lay.target_variant, device=dev)
      clean = ~self.is_clutter
      self._env_row_start = torch.where(clean, self._row_start[self.variant], torch.tensor(offset + np.maximum(lay.scene, 0), device=dev))
      self._env_row_count = torch.where(clean, self._row_count[self.variant], torch.ones_like(self.variant))
      self.n_nb = N_NEIGHBOURS
      self.nbs = [env.scene[f"nb{k}"] for k in range(N_NEIGHBOURS)]
      nb_pose = c["neighbour_poses"][:, :N_NEIGHBOURS]  # (S, K, 4, 4)
      self._nb_valid_rows = torch.tensor(c["neighbour_ids"][:, :N_NEIGHBOURS] >= 0, device=dev)
      self._nb_pos_rows = as_t(nb_pose[..., :3, 3])
      self._nb_quat_rows = quat_from_matrix(as_t(nb_pose[..., :3, :3]).reshape(-1, 3, 3)).reshape(len(nb_pose), N_NEIGHBOURS, 4)
      self._scene = torch.tensor(np.maximum(lay.scene, 0), device=dev)
      self.tote = env.scene["tote"] if "tote" in env.scene.entities else None
      if self.tote is not None:
        self._tote_rows = as_t(c["tote_pose"])  # (S, 3): x, y, yaw
        self._has_tote_rows = torch.tensor(c["has_tote"] > 0, device=dev)
      # TPG_CLUTTER_NO_NB=1: the same start states with every neighbour parked (a control for evaluations).
      self._no_neighbours = _env_float("TPG_CLUTTER_NO_NB", 0.0) > 0
      self.nb_pos0 = torch.zeros(n, N_NEIGHBOURS, 3, device=dev)
      self.nb_valid = torch.zeros(n, N_NEIGHBOURS, dtype=torch.bool, device=dev)
      if (self._env_row_count[clean] == 0).any():
        raise ValueError("a single-object environment has an object without handoff states")
    self._h_q_arm = as_t(q_arm)
    self._h_q_hand = as_t(q_hand)
    self._h_obj_pos = as_t(pose[:, :3, 3])
    self._h_obj_quat = quat_from_matrix(as_t(pose[:, :3, :3]))
    self._h_targets = as_t(targets)  # (M,3,3) object frame
    self._h_fingers = torch.tensor(np.asarray(fingers), dtype=torch.long, device=dev)  # (M,3) 1 = thumb .. 5 = little
    self.last_rows = torch.zeros(n, dtype=torch.long, device=dev)  # dataset row of each environment's episode
    self._h_normals = as_t(normals)
    # Reference point of the object for rise, slip and loss. The body origin by default. With
    # TPG_GRASP_REF=1 the centre of the three target contacts: a scanned mesh's origin can lie
    # far from the body, and an object held by a handle may turn about the grasp without
    # slipping out of it.
    self._h_ref = self._h_targets.mean(dim=1) if _env_float("TPG_GRASP_REF", 0.0) > 0 else torch.zeros_like(self._h_obj_pos)
    self.ref_obj = torch.zeros(n, 3, device=dev)
    # Support contacts for the ring and little fingers (TPG_SUPPORT=1 or 2, lever grasps): beyond
    # the grasp finger nearest the centre of mass, 21 mm apart, as ``Pipeline`` places them.
    from tpg.objects import ycb as _ycb

    self._com_obj = as_t(np.stack([_ycb.load(name).com for name in cfg.object_names]))
    self.support_w0 = torch.zeros(n, 2, 3, device=dev)
    self.support_tip_ids = torch.tensor(
      self.robot.find_sites(("right_finger4_tip", "right_finger5_tip"), preserve_order=True)[0], device=dev)

    # Episode state.
    self.targets_w0 = torch.zeros(n, 3, 3, device=dev)
    self.normals_w0 = torch.zeros(n, 3, 3, device=dev)
    self.q_reset = torch.zeros(n, N_ARM + 20, device=dev)
    self.action_init_pending = torch.ones(n, dtype=torch.bool, device=dev)
    self.stage = torch.zeros(n, dtype=torch.long, device=dev)
    self.stage_time = torch.zeros(n, device=dev)
    self.contact = torch.zeros(n, 3, dtype=torch.bool, device=dev)
    self.reset_obj_z = torch.zeros(n, device=dev)
    self.lift_palm_z0 = torch.zeros(n, device=dev)
    self.lift_obj_in_palm0 = torch.zeros(n, 3, device=dev)
    self.hold_time = torch.zeros(n, device=dev)
    self.lift_time = torch.zeros(n, device=dev)  # time spent in the lift stage
    self.offset0 = torch.zeros(n, 3, device=dev)  # object - palm at the start of the episode
    self.offset0_pending = torch.ones(n, dtype=torch.bool, device=dev)
    self.quat_in_palm0 = torch.zeros(n, 4, device=dev)  # object orientation in the palm at the start
    self.quat_in_palm0[:, 0] = 1.0
    self.success = torch.zeros(n, dtype=torch.bool, device=dev)
    self.shake_t = torch.zeros(n, device=dev)
    self.carry_t = torch.zeros(n, device=dev)  # time since the lift reached its height (0 before)
    self.carry_twist = torch.zeros(n, 6, device=dev)
    self.carry_goal = torch.zeros(n, 6, device=dev)
    self.carry_seg_left = torch.zeros(n, device=dev)
    self.carry_turn = torch.zeros(n, 2, device=dev)  # accumulated turn about the vertical, the forearm axis
    self.carry_p0 = torch.zeros(n, 3, device=dev)  # palm position when the carry started
    self.carry_risen = torch.zeros(n, dtype=torch.bool, device=dev)
    self.carry_ref_pos = torch.zeros(n, 3, device=dev)  # object in the palm when the carry motion started
    self.carry_ref_quat = torch.zeros(n, 4, device=dev)
    self.carry_fail = torch.zeros(n, dtype=torch.bool, device=dev)
    self.conv_v = torch.zeros(n, 3, device=dev)  # belt velocity (world)
    self.conv_v_est = torch.zeros(n, 3, device=dev)  # the estimate the arm and the targets follow
    self.conv_t = torch.zeros(n, device=dev)
    self.belt_p0 = torch.zeros(n, 2, device=dev)
    self.conv_err = torch.zeros(n, device=dev)  # |belt velocity - its estimate| at the reset [m/s]
    self.conv_radial = torch.zeros(n, device=dev)  # belt velocity along the base -> object direction [m/s]
    self.conv_up_t = torch.zeros(n, device=dev)  # time since the lift reached its height
    n_delay = max(1, round(cfg.track_delay / env.step_dt))
    self.track_buf = torch.zeros(n, n_delay, 6, device=dev)  # object reference point position, velocity (oldest first)
    self.track_p0 = torch.zeros(n, 3, device=dev)
    self.track_shift = torch.zeros(n, 3, device=dev)
    self.track_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self.track_frozen = torch.zeros(n, dtype=torch.bool, device=dev)
    if cfg.conveyor > 0:
      self.belt: Entity = env.scene["belt"]
      self.belt_joint_ids = torch.tensor(self.belt.find_joints(("belt_x", "belt_y"), preserve_order=True)[0], device=dev)
    # Diagnostics (eval only): [fail time after the pause (s), fail drift (m), fail turn (rad), risen at the fail,
    # shift (m) and turn (rad) in the palm from the lift start to the carry reference, max drift (m), max turn (rad)]
    self.carry_diag = torch.full((n, 8), float("nan"), device=dev)
    self.lift_quat_in_palm0 = torch.zeros(n, 4, device=dev)
    self.lift_quat_in_palm0[:, 0] = 1.0
    self.carry_hold_q = torch.zeros(n, N_FINGER, device=dev)
    self.targets_palm = torch.zeros(n, 3, 3, device=dev)
    self.normals_palm = torch.zeros(n, 3, 3, device=dev)
    self.in_palm0 = torch.zeros(n, 3, device=dev)
    self.thumb_x = torch.full((n,), float("nan"), device=dev)  # thumb tip along the object's x at the lift start
    self.shake_phase = torch.zeros(n, 6, device=dev)
    self.shake_freq = torch.ones(n, 6, device=dev)
    self.finger_q_prev = torch.zeros(n, N_FINGER, device=dev)
    self.finger_vel = torch.zeros(n, N_FINGER, device=dev)
    self.idle_ids = torch.tensor(self.robot.find_joints(rw.IDLE_JOINTS, preserve_order=True)[0], device=dev)
    self.support_q_prev = torch.zeros(n, 8, device=dev)
    self.support_vel = torch.zeros(n, 8, device=dev)
    for key in ("stage", "contacts", "rise", "slip", "success", "lifted"):
      self.metrics[key] = torch.zeros(n, device=dev)

  # -- quantities read by the action, reward and observation terms ---------------------------
  @property
  def command(self) -> torch.Tensor:
    return self.stage.float().unsqueeze(-1)

  @property
  def object_pos_w(self) -> torch.Tensor:
    return self.object.data.root_link_pos_w

  @property
  def ref_pos_w(self) -> torch.Tensor:
    return self.object_pos_w + quat_apply(self.object_quat_w, self.ref_obj)

  @property
  def object_quat_w(self) -> torch.Tensor:
    return self.object.data.root_link_quat_w

  def targets_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Target contacts and outward normals in the world frame, (N,3,3) each.

    They are fixed at the handoff from the *estimated* object pose and do not follow the
    object afterwards: on hardware the tracker is occluded by the hand during closing. The
    true object starts with a pose error relative to this estimate (``perturb_*``).
    """
    if self.cfg.conveyor > 0 and self.cfg.conveyor_track:  # with the tracked object
      return self.targets_w0 + self.track_shift.unsqueeze(1), self.normals_w0
    if self.cfg.conveyor > 0:  # predicted with the estimated belt velocity
      return self.targets_w0 + (self.conv_v_est * self.conv_t[:, None]).unsqueeze(1), self.normals_w0
    return self.targets_w0, self.normals_w0

  def tip_pos_w(self) -> torch.Tensor:
    return self.robot.data.site_pos_w[:, self.tip_ids]

  def tip_pad_w(self) -> torch.Tensor:
    """Fingertip pad direction (tip +x axis) in the world frame, (N,3,3)."""
    quat = self.robot.data.site_quat_w[:, self.tip_ids]
    x = torch.zeros_like(quat[..., :3])
    x[..., 0] = 1.0
    return quat_apply(quat, x)

  def palm_pos_w(self) -> torch.Tensor:
    return self.robot.data.site_pos_w[:, self.palm_id]

  def gvf(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Desired fingertip twists (linear, angular), (N,3,3) each."""
    targets, normals = self.targets_w()
    delta = targets - self.tip_pos_w()
    dist = delta.norm(dim=-1, keepdim=True)
    speed = self.cfg.gvf_speed * torch.clamp(dist / self.cfg.gvf_decay_dist, max=1.0)
    lin = speed * delta / dist.clamp(min=1e-6)
    ang = self.cfg.gvf_rot_gain * torch.cross(self.tip_pad_w(), -normals, dim=-1)
    return lin, ang

  def lift_speed(self) -> torch.Tensor:
    """Scripted upward palm speed: constant during the lift, zero once the height is reached."""
    rising = (
      (self.stage == 1)
      & (self.lift_time >= self.cfg.lift_delay)
      & (self.palm_pos_w()[:, 2] - self.lift_palm_z0 < self.cfg.lift_height)
    )
    return rising.float() * self.cfg.lift_speed

  def object_in_palm(self) -> torch.Tensor:
    palm_quat = self.robot.data.site_quat_w[:, self.palm_id]
    return quat_apply(quat_inv(palm_quat), self.ref_pos_w - self.palm_pos_w())

  # -- command-term hooks ---------------------------------------------------------------------
  def quat_in_palm(self) -> torch.Tensor:
    return quat_mul(quat_inv(self.robot.data.site_quat_w[:, self.palm_id]), self.object_quat_w)

  def turn_in_palm(self) -> torch.Tensor:
    """Angle the object has turned relative to the palm since the handoff [rad]."""
    rel = quat_mul(quat_inv(self.quat_in_palm0), self.quat_in_palm())
    return 2.0 * torch.acos(rel[:, 0].abs().clamp(max=1.0))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    k = len(env_ids)
    v = self.variant[env_ids]
    row = self._env_row_start[env_ids] + (torch.rand(k, device=self.device) * self._env_row_count[env_ids]).long()
    origin = self._env.scene.env_origins[env_ids]

    self.last_rows[env_ids] = row
    q = torch.cat([self._h_q_arm[row], self._h_q_hand[row]], dim=1)
    joint_ids = torch.cat([self.arm_ids, self.hand_ids])
    self.robot.write_joint_state_to_sim(
      q, torch.zeros_like(q), joint_ids=joint_ids, env_ids=env_ids
    )
    self.q_reset[env_ids] = q
    self.action_init_pending[env_ids] = True
    self.offset0_pending[env_ids] = True

    # Object pose with a small perturbation: the policy starts from an imperfect handoff.
    pos = self._h_obj_pos[row].clone()
    perturb = (~self.is_clutter[env_ids]).float()  # a pile stays as it settled
    pos[:, :2] += (torch.rand(k, 2, device=self.device) * 2 - 1) * self.cfg.perturb_xy * perturb[:, None]
    yaw = (torch.rand(k, device=self.device) * 2 - 1) * self.cfg.perturb_yaw * perturb
    dq = torch.zeros(k, 4, device=self.device)
    dq[:, 0], dq[:, 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
    from mjlab.utils.lab_api.math import quat_mul

    quat = quat_mul(dq, self._h_obj_quat[row])
    # The yaw error turns the object about its reference point, not about the mesh origin.
    ref = self._h_ref[row]
    arm = quat_apply(self._h_obj_quat[row], ref)
    pos = pos + arm - quat_apply(dq, arm)
    self.ref_obj[env_ids] = ref
    slide = torch.zeros(k, 3, device=self.device)
    if self.cfg.thumb_offset > 0:
      ax = quat_apply(self._h_obj_quat[row], torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(k, 3)).clone()
      ax[:, 2] = 0.0
      ax = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      want = (torch.rand(k, device=self.device) * 2 - 1) * self.cfg.thumb_offset
      s_len = torch.clamp(self._h_targets[row][:, 0, 0] - want, -0.035, 0.035) * self.is_clutter[env_ids].float()
      slide = s_len[:, None] * ax
    if self.cfg.perturb_pile:  # the pile slides as one, so the estimate is off by the same xy error
      cl = self.is_clutter[env_ids].float()
      slide[:, :2] += (torch.rand(k, 2, device=self.device) * 2 - 1) * self.cfg.perturb_xy * cl[:, None]
    pos = pos + slide
    obj_vel = torch.zeros(k, 6, device=self.device)
    if self.cfg.conveyor > 0:
      self._reset_conveyor(env_ids, pos)
      pos = pos.clone()
      pos[:, 2] += scene_lib.BELT_TOP
      obj_vel[:, :3] = self.conv_v[env_ids]
    self.object.write_root_link_pose_to_sim(torch.cat([pos + origin, quat], dim=1), env_ids=env_ids)
    self.object.write_root_link_velocity_to_sim(obj_vel, env_ids=env_ids)
    if self.n_nb:
      sc = self._scene[env_ids]
      cl = self.is_clutter[env_ids]
      for j, ent in enumerate(self.nbs):
        valid = self._nb_valid_rows[sc, j] & cl & (not self._no_neighbours)
        park = origin + torch.tensor([1.0 + 0.3 * j, 1.0, 0.1], device=self.device)
        p = torch.where(valid[:, None], self._nb_pos_rows[sc, j] + origin + slide, park)
        q = torch.where(valid[:, None], self._nb_quat_rows[sc, j], torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device))
        ent.write_root_link_pose_to_sim(torch.cat([p, q], dim=1), env_ids=env_ids)
        ent.write_root_link_velocity_to_sim(torch.zeros(k, 6, device=self.device), env_ids=env_ids)
        self.nb_pos0[env_ids, j] = p
        self.nb_valid[env_ids, j] = valid
      if self.tote is not None:  # the tote of the pile, or out of the way
        has = self._has_tote_rows[sc] & cl
        tp = self._tote_rows[sc]
        pos = torch.where(has[:, None], torch.stack([tp[:, 0], tp[:, 1], torch.zeros_like(tp[:, 0])], dim=1),
                          torch.tensor([3.0, -3.0, 0.0], device=self.device)) + origin + slide * has[:, None]
        half = torch.where(has, tp[:, 2], torch.zeros_like(tp[:, 2])) / 2
        quat = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=1)
        self.tote.write_mocap_pose_to_sim(torch.cat([pos, quat], dim=1), env_ids=env_ids)

    # Targets from the unperturbed (estimated) pose, frozen in the world frame.
    q_est = self._h_obj_quat[row].unsqueeze(1).expand(-1, 3, -1)
    self.targets_w0[env_ids] = quat_apply(q_est, self._h_targets[row]) + (
      self._h_obj_pos[row] + origin
    ).unsqueeze(1)
    self.normals_w0[env_ids] = quat_apply(q_est, self._h_normals[row])
    if self.cfg.conveyor > 0:
      # The belt's surface is BELT_TOP above the ground: the robot, the object and the targets are all raised by
      # that much, so that relative to the hand the belt is where the pre-grasps had the ground.
      self.targets_w0[env_ids, :, 2] += scene_lib.BELT_TOP
      root = torch.zeros(k, 7, device=self.device)
      root[:, :3] = origin
      root[:, 2] += scene_lib.BELT_TOP
      root[:, 3] = 1.0
      self.robot.write_mocap_pose_to_sim(root, env_ids=env_ids)
    com_w = quat_apply(self._h_obj_quat[row], self._com_obj[v]) + self._h_obj_pos[row] + origin
    wrap = self.targets_w0[env_ids][:, 1:]  # index, middle
    toward = com_w - wrap.mean(dim=1)
    toward[:, 2] = 0.0
    toward = toward / toward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    along = ((wrap[:, 0] - wrap[:, 1]) * toward).sum(-1, keepdim=True)
    near = torch.where(along > 0, wrap[:, 0], wrap[:, 1])
    self.support_w0[env_ids] = near.unsqueeze(1) + 0.021 * torch.arange(1, 3, device=self.device).view(1, 2, 1) * toward.unsqueeze(1)
    self.stage[env_ids] = 0
    self.stage_time[env_ids] = 0.0
    self.contact[env_ids] = False
    self.reset_obj_z[env_ids] = (pos + quat_apply(quat, ref))[:, 2]
    self.hold_time[env_ids] = 0.0
    self.lift_time[env_ids] = 0.0
    self.success[env_ids] = False
    self.shake_t[env_ids] = 0.0
    self.carry_t[env_ids] = 0.0
    self.carry_twist[env_ids] = 0.0
    self.carry_goal[env_ids] = 0.0
    self.carry_seg_left[env_ids] = 0.0
    self.carry_turn[env_ids] = 0.0
    self.carry_risen[env_ids] = False
    self.carry_fail[env_ids] = False
    self.carry_diag[env_ids] = float("nan")
    self.thumb_x[env_ids] = float("nan")
    self.shake_phase[env_ids] = torch.rand(k, 6, device=self.device) * 2 * torch.pi
    lo, hi = self.cfg.shake_freq
    self.shake_freq[env_ids] = lo + (hi - lo) * torch.rand(k, 6, device=self.device)
    self.finger_q_prev[env_ids] = self._h_q_hand[row][:, :N_FINGER]
    self.support_q_prev[env_ids] = self._h_q_hand[row][:, N_FINGER:]
    self.support_vel[env_ids] = 0.0
    self.finger_vel[env_ids] = 0.0

  def _lift_contacts(self) -> torch.Tensor:
    """The (N,3) contact flags the stage machine starts the lift on: the true ones here (v2 may substitute measured
    ones, ``tpg.rl.contact_source``)."""
    return self.contact

  def _read_contacts(self) -> torch.Tensor:
    """Grasp finger - object contacts (N,3), thumb first."""
    sensor = self._env.scene[FINGER_CONTACT_SENSOR]
    return sensor.data.found.view(self.num_envs, 3, -1).sum(-1) > 0

  def _reset_conveyor(self, env_ids: torch.Tensor, pos: torch.Tensor) -> None:
    """Belt speed and direction, the arm's estimate of them, and the belt plate under the object (``pos``: object
    position relative to the environment origin)."""
    cfg, k, dev = self.cfg, len(env_ids), self.device
    speed = cfg.conveyor * torch.rand(k, device=dev) * (torch.rand(k, device=dev) >= cfg.conveyor_still).float()
    yaw = 2 * torch.pi * torch.rand(k, device=dev)
    v = torch.zeros(k, 3, device=dev)
    v[:, 0], v[:, 1] = speed * torch.cos(yaw), speed * torch.sin(yaw)
    s_est = speed * (1 + cfg.conveyor_speed_err * (2 * torch.rand(k, device=dev) - 1))
    y_est = yaw + cfg.conveyor_dir_err * (2 * torch.rand(k, device=dev) - 1)
    v_est = torch.zeros(k, 3, device=dev)
    v_est[:, 0], v_est[:, 1] = s_est * torch.cos(y_est), s_est * torch.sin(y_est)
    self.conv_v[env_ids], self.conv_v_est[env_ids] = v, v_est
    self.conv_err[env_ids] = (v - v_est).norm(dim=-1)
    out = pos[:, :2] / pos[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6)  # robot base at the env origin
    self.conv_radial[env_ids] = (v[:, :2] * out).sum(-1)
    self.conv_up_t[env_ids] = 0.0
    self.track_pending[env_ids] = True
    self.track_shift[env_ids] = 0.0
    self.track_frozen[env_ids] = False
    self.conv_t[env_ids] = 0.0
    self.belt_p0[env_ids] = pos[:, :2]
    root = torch.zeros(k, 7, device=dev)  # mjlab wraps the fixed belt in a mocap body: place it at the origin
    root[:, :3] = self._env.scene.env_origins[env_ids]
    root[:, 3] = 1.0
    self.belt.write_mocap_pose_to_sim(root, env_ids=env_ids)
    self.belt.write_joint_state_to_sim(pos[:, :2], v[:, :2], joint_ids=self.belt_joint_ids, env_ids=env_ids)

  def _update_track(self) -> None:
    """TPG_CONVEYOR_TRACK: the arm's velocity feed-forward (``conv_v_est``, horizontal) and the targets' shift from
    the delayed, noisy track of the object."""
    cfg, dev, n = self.cfg, self.device, self.num_envs
    now = torch.cat([self.ref_pos_w, self.object.data.root_link_lin_vel_w], dim=1)
    if self.track_pending.any():  # a fresh episode: the tracker has been following the object already
      ids = self.track_pending.nonzero().squeeze(-1)
      self.track_buf[ids] = now[ids].unsqueeze(1)
      self.track_p0[ids] = now[ids, :3]
      self.track_pending[ids] = False
    self.track_buf = torch.cat([self.track_buf[:, 1:], now.unsqueeze(1)], dim=1)
    old = self.track_buf[:, 0]
    v = old[:, 3:] + cfg.track_vel_noise * torch.randn(n, 3, device=dev)
    p = old[:, :3] + v * cfg.track_delay + cfg.track_pos_noise * torch.randn(n, 3, device=dev)
    v[:, 2] = 0.0
    shift = p - self.track_p0
    shift[:, 2] = 0.0
    dt = self._env.step_dt
    if cfg.track_freeze:
      self.track_frozen |= self.contact.any(dim=1) | (self.stage == 1)
    integrated = self.track_shift + self.conv_v_est * dt
    use_track = (~self.track_frozen if cfg.track_targets else torch.zeros_like(self.track_frozen))[:, None]
    self.track_shift = torch.where(use_track, shift, integrated)
    err = (p - self.palm_pos_w()) - self.offset0
    err[:, 2] = 0.0
    pull = cfg.track_gain * err * ((self.stage == 0) & ~self.offset0_pending).float()[:, None]
    # Limits as a QP would have them: the followed speed at most 1.3x the belt's top speed, the pull-back 5 cm/s.
    pull = pull * torch.clamp(0.05 / pull.norm(dim=-1, keepdim=True).clamp(min=1e-9), max=1.0)
    v = v * torch.clamp(1.3 * cfg.conveyor / v.norm(dim=-1, keepdim=True).clamp(min=1e-9), max=1.0)
    self.conv_v_est = torch.where(self.track_frozen[:, None], self.conv_v_est, v + pull)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    dt = self._env.step_dt
    if self.cfg.conveyor > 0:  # the belt keeps its speed whatever the object does on it
      self.conv_t += dt * (~self.action_init_pending).float()  # mjlab advances freshly reset envs with dt = 0
      p = self.belt_p0 + self.conv_v[:, :2] * self.conv_t[:, None]
      self.belt.write_joint_state_to_sim(p, self.conv_v[:, :2], joint_ids=self.belt_joint_ids)
      if self.cfg.conveyor_track:
        self._update_track()
      up = (self.stage == 1) & (self.palm_pos_w()[:, 2] - self.lift_palm_z0 >= self.cfg.lift_height - 0.002)
      self.conv_up_t = torch.where(up | (self.conv_up_t > 0), self.conv_up_t + dt, self.conv_up_t)
    self.contact = self._read_contacts()
    n_contact = self._lift_contacts().sum(dim=1)

    # Finite-difference joint velocity: the real hand reports positions only.
    q = self.robot.data.joint_pos[:, self.finger_ids]
    self.finger_vel = (q - self.finger_q_prev) / dt
    self.finger_q_prev = q.clone()
    q_idle = self.robot.data.joint_pos[:, self.idle_ids]
    self.support_vel = (q_idle - self.support_q_prev) / dt
    self.support_q_prev = q_idle.clone()

    if self.offset0_pending.any():
      ids = self.offset0_pending.nonzero().squeeze(-1)
      self.offset0[ids] = (self.ref_pos_w - self.palm_pos_w())[ids]
      self.quat_in_palm0[ids] = self.quat_in_palm()[ids]
      self.in_palm0[ids] = self.object_in_palm()[ids]
      self.offset0_pending[ids] = False

    self.stage_time += dt
    to_lift = (self.stage == 0) & (
      (n_contact == 3) | ((self.stage_time >= self.cfg.two_contact_timeout) & (n_contact >= 2))
    )
    if to_lift.any():
      ids = to_lift.nonzero().squeeze(-1)
      self.stage[ids] = 1
      self.stage_time[ids] = 0.0
      self.lift_palm_z0[ids] = self.palm_pos_w()[ids, 2]
      self.lift_obj_in_palm0[ids] = self.object_in_palm()[ids]
      self.lift_quat_in_palm0[ids] = self.quat_in_palm()[ids]
      tip = self.tip_pos_w()[ids, 0] - self.object_pos_w[ids]
      self.thumb_x[ids] = quat_apply(quat_inv(self.object_quat_w[ids]), tip)[:, 0]
      if self.cfg.carry and self.cfg.carry_hand == "policy":  # targets ride with the palm from here on
        pq_inv = quat_inv(self.robot.data.site_quat_w[ids, self.palm_id])
        rel = self.targets_w0[ids] - self.palm_pos_w()[ids].unsqueeze(1)
        self.targets_palm[ids] = quat_apply(pq_inv.unsqueeze(1).expand(-1, 3, -1), rel)
        self.normals_palm[ids] = quat_apply(pq_inv.unsqueeze(1).expand(-1, 3, -1), self.normals_w0[ids])

    if self.cfg.shake:  # time since the scripted lift reached its height
      up = (self.stage == 1) & (self.palm_pos_w()[:, 2] - self.lift_palm_z0 >= self.cfg.lift_height - 0.002)
      self.shake_t = torch.where(up, self.shake_t + dt, self.shake_t)
    if self.cfg.carry:
      self._update_carry(dt)
    rise = self.ref_pos_w[:, 2] - self._env.scene.env_origins[:, 2] - self.reset_obj_z
    self.lift_time = torch.where(
      self.stage == 1, self.lift_time + dt, torch.zeros_like(self.lift_time)
    )
    slip = (self.object_in_palm() - self.lift_obj_in_palm0).norm(dim=-1) * (self.stage == 1)
    lifted = rise >= self.cfg.success_rise
    self.hold_time = torch.where(lifted, self.hold_time + dt, torch.zeros_like(self.hold_time))
    self.success |= (self.hold_time >= self.cfg.success_hold) & (slip < self.cfg.success_slip)
    self._rise, self._slip = rise, slip

  def _update_carry(self, dt: float) -> None:
    cfg = self.cfg
    lifted = self.stage == 1
    if cfg.carry_hand == "policy" and lifted.any():
      pq = self.robot.data.site_quat_w[:, self.palm_id].unsqueeze(1).expand(-1, 3, -1)
      tw = self.palm_pos_w().unsqueeze(1) + quat_apply(pq, self.targets_palm)
      nw = quat_apply(pq, self.normals_palm)
      self.targets_w0 = torch.where(lifted[:, None, None], tw, self.targets_w0)
      self.normals_w0 = torch.where(lifted[:, None, None], nw, self.normals_w0)
    up = lifted & ((self.palm_pos_w()[:, 2] - self.lift_palm_z0 >= cfg.lift_height - 0.002) | (self.carry_t > 0))
    start = up & (self.carry_t == 0)
    if start.any():
      ids = start.nonzero().squeeze(-1)
      self.carry_p0[ids] = self.palm_pos_w()[ids]
      self.carry_hold_q[ids] = self._env.action_manager.get_term(ACTION_NAME).q_hand_target[ids, :N_FINGER]
    before = self.carry_t < cfg.carry_pause
    self.carry_t = torch.where(up, self.carry_t + dt, self.carry_t)
    ref = up & before & (self.carry_t >= cfg.carry_pause)  # the demo's grip reference: after the settle
    if ref.any():
      ids = ref.nonzero().squeeze(-1)
      self.carry_ref_pos[ids] = self.object_in_palm()[ids]
      self.carry_ref_quat[ids] = self.quat_in_palm()[ids]
      self.carry_diag[ids, 4] = (self.object_in_palm() - self.lift_obj_in_palm0)[ids].norm(dim=-1)
      rel = quat_mul(quat_inv(self.lift_quat_in_palm0[ids]), self.quat_in_palm()[ids])
      self.carry_diag[ids, 5] = 2.0 * torch.acos(rel[:, 0].abs().clamp(max=1.0))
      self.carry_diag[ids, 6:8] = 0.0
    d, a = self.carry_drift()
    moving = self.carry_t > cfg.carry_pause
    new_fail = moving & ((d > cfg.carry_drift) | (a > cfg.carry_drift_rot)) & ~self.carry_fail
    if new_fail.any():
      diag = torch.stack([self.carry_t - cfg.carry_pause, d, a, self.carry_risen.float()], dim=1)
      self.carry_diag[:, :4] = torch.where(new_fail[:, None], diag, self.carry_diag[:, :4])
    track = moving & ~self.carry_fail
    self.carry_diag[:, 6] = torch.where(track, torch.fmax(self.carry_diag[:, 6], d), self.carry_diag[:, 6])
    self.carry_diag[:, 7] = torch.where(track, torch.fmax(self.carry_diag[:, 7], a), self.carry_diag[:, 7])
    self.carry_fail |= new_fail

  def carry_drift(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Object motion in the palm since the carry reference (metres, radians); zero before it."""
    moving = self.carry_t > self.cfg.carry_pause
    d = (self.object_in_palm() - self.carry_ref_pos).norm(dim=-1)
    rel = quat_mul(quat_inv(self.carry_ref_quat), self.quat_in_palm())
    a = 2.0 * torch.acos(rel[:, 0].abs().clamp(max=1.0))
    return d * moving, a * moving

  def carry_ok(self) -> torch.Tensor:
    """Carried at least ``carry_done`` s without leaving the demo's grip tolerance."""
    return (self.carry_t >= self.cfg.carry_pause + self.cfg.carry_done) & ~self.carry_fail

  def _update_metrics(self) -> None:
    self.metrics["stage"] = self.stage.float()
    self.metrics["contacts"] = self.contact.sum(dim=1).float()
    self.metrics["rise"] = getattr(self, "_rise", torch.zeros(self.num_envs, device=self.device))
    self.metrics["slip"] = getattr(self, "_slip", torch.zeros(self.num_envs, device=self.device))
    self.metrics["lifted"] = (self.metrics["rise"] >= self.cfg.success_rise).float()
    self.metrics["success"] = self.success.float()
    if self.cfg.carry:
      self.metrics["carry_moving"] = (self.carry_t > self.cfg.carry_pause).float()
      self.metrics["carry_fail"] = self.carry_fail.float()

  def _debug_vis_impl(self, visualizer) -> None:
    targets, _ = self.targets_w()
    colors = ((1.0, 0.1, 0.1, 1.0), (0.1, 0.8, 0.1, 1.0), (0.1, 0.3, 1.0, 1.0))
    for batch in visualizer.get_env_indices(self.num_envs) or []:
      for f in range(3):
        visualizer.add_sphere(
          center=targets[batch, f].cpu().numpy(),
          radius=0.005,
          color=colors[f],
          label=f"target_{f}_{batch}",
        )


def _task(env: ManagerBasedRlEnv) -> GraspTask:
  return env.command_manager.get_term(TASK_NAME)


# ------------------------------------------------------------------------------------------
# Action
# ------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class GraspActionCfg(ActionTermCfg):
  entity_name: str = "robot"
  finger_scale: float = 5.0  # [rad/s] per unit action (paper: 5.0)
  arm_scale: float = 0.15  # [rad/s] per unit action (paper: 0.15)
  # Position targets may lead the measured joint by at most this much. On the hand the bound
  # is min(finger_lead, lead_fraction * force_limit / kp): a stalled joint then asks for at most
  # that fraction of its torque limit. (A fixed 0.12 N m cap was tried first; with it nothing
  # heavier than about 0.15 kg could be lifted.)
  finger_lead: float = 0.30  # [rad]
  finger_lead_fraction: float = 0.8
  arm_lead: float = 0.05  # [rad]
  press_speed: float = 0.01  # [m/s] closing speed along the inward normal once in contact
  # Weight [m/rad] of the pad-alignment (angular) part of the guidance field in the closing
  # command; 0 tracks fingertip position only.
  closing_w_rot: float = 0.01
  ik_damping: float = 0.01
  lift_w_rot: float = 0.15  # [m/rad]; 0 selects the first lift formulation
  lift_damping: float = 0.05
  hand_lowpass_hz: float = 10.0  # firmware low-pass on hand targets
  clip_action: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> GraspAction:
    return GraspAction(self, env)


ARM_SERVO_LAG = (125.0 + 1.0) / 9000.0  # [s] (kv + joint damping) / kp of the xArm6 position servos in the model


class GraspAction(ActionTerm):
  cfg: GraspActionCfg

  def __init__(self, cfg: GraspActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self.robot: Entity = self._entity
    dev, n = self.device, self.num_envs
    find = lambda names: torch.tensor(  # noqa: E731
      self.robot.find_joints(names, preserve_order=True)[0], device=dev
    )
    self.arm_ids, self.hand_ids, self.finger_ids = (
      find(rw.ARM_JOINTS),
      find(rw.HAND_JOINTS),
      find(rw.GRASP_JOINTS),
    )
    v_adr = self.robot.indexing.joint_v_adr
    self.arm_dofs, self.finger_dofs = v_adr[self.arm_ids], v_adr[self.finger_ids]
    body_ids = self.robot.indexing.body_ids
    self.tip_bodies = [
      int(body_ids[self.robot.find_bodies((f"right_finger{f}_link4",))[0][0]])
      for f in rw.GRASP_FINGERS
    ]
    self.palm_body = int(body_ids[self.robot.find_bodies((rw.PALM_BODY,))[0][0]])
    self.n_support = int(_env_float("TPG_SUPPORT", 0.0))
    self.support_bodies = [int(body_ids[self.robot.find_bodies((f"right_finger{f}_link4",))[0][0]]) for f in (4, 5)]
    self.support_dofs = [v_adr[find([f"right_finger{f}_joint{j}" for j in range(1, 5)])] for f in (4, 5)]
    self.jac = _Jacobians(env)

    lo, hi = rw.hand_soft_limits()
    self.hand_lower = torch.tensor(lo, dtype=torch.float, device=dev)
    self.hand_upper = torch.tensor(hi, dtype=torch.float, device=dev)
    limits = self.robot.data.soft_joint_pos_limits[0, self.arm_ids]
    self.arm_lower, self.arm_upper = limits[:, 0], limits[:, 1]
    act = rw.hand_actuator_params()
    kp_key = "kp_nominal" if _env_float("TPG_VENDOR_HAND", 0.0) > 0 else "kp"
    kp = torch.tensor(act[kp_key][:N_FINGER], dtype=torch.float, device=dev)
    limit = torch.tensor(act["forcerange"][:N_FINGER], dtype=torch.float, device=dev)
    self.finger_lead = torch.clamp(cfg.finger_lead_fraction * limit / kp, max=cfg.finger_lead)

    self._raw = torch.zeros(n, N_FINGER + N_ARM + N_SUPPORT_ACT, device=dev)
    self.q_arm_target = torch.zeros(n, N_ARM, device=dev)
    self.q_hand_target = torch.zeros(n, 20, device=dev)
    self.q_hand_filtered = torch.zeros(n, 20, device=dev)
    self._alpha = 1.0 - float(np.exp(-2.0 * np.pi * cfg.hand_lowpass_hz * env.step_dt))

  @property
  def action_dim(self) -> int:
    return N_FINGER + N_ARM + N_SUPPORT_ACT

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._raw[env_ids] = 0.0

  def closing_command(self, task: GraspTask) -> torch.Tensor:
    """Model-based finger joint velocities (N,12) that close the fingers on their targets."""
    lin, ang = task.gvf()
    _, normals = task.targets_w()
    w = self.cfg.closing_w_rot
    # In contact: keep pressing gently along the inward normal.
    v_des = torch.where(task.contact.unsqueeze(-1), -self.cfg.press_speed * normals, lin)
    tips = task.tip_pos_w()
    out = []
    for f in range(3):
      jacp, jacr = self.jac.compute(tips[:, f], self.tip_bodies[f])
      dofs = self.finger_dofs[4 * f : 4 * f + 4]
      J, des = jacp[:, :, dofs], v_des[:, f]
      if w > 0.0:
        # Weighted least squares over the 6D twist: position dominates, the pad turns towards
        # the inward normal with whatever freedom the four joints have left.
        J = torch.cat([J, w * jacr[:, :, dofs]], dim=1)
        des = torch.cat([des, w * ang[:, f]], dim=1)
      out.append(_dls(J, des, self.cfg.ik_damping))
    return torch.cat(out, dim=1)

  def shake_command(self, task: GraspTask) -> torch.Tensor:
    """Arm joint velocities (N,6) of the carry shake: palm twist from per-environment sinusoids while
    ``0 < shake_t < shake_time`` (zero otherwise)."""
    cfg = task.cfg
    active = (task.shake_t > 0) & (task.shake_t < cfg.shake_time)
    if not active.any():
      return torch.zeros(self.num_envs, N_ARM, device=self.device)
    wave = torch.sin(2 * torch.pi * task.shake_freq * task.shake_t[:, None] + task.shake_phase)
    ramp = torch.clamp(torch.minimum(task.shake_t, cfg.shake_time - task.shake_t) / cfg.shake_ramp, 0.0, 1.0)
    ramp = 0.5 - 0.5 * torch.cos(torch.pi * ramp)  # smooth
    twist = torch.cat([cfg.shake_lin * wave[:, :3], cfg.shake_ang * wave[:, 3:]], dim=1) * (ramp * active)[:, None]
    jacp, jacr = self.jac.compute(task.palm_pos_w(), self.palm_body)
    J = torch.cat([jacp[:, :, self.arm_dofs], jacr[:, :, self.arm_dofs]], dim=1)
    return _dls(J, twist, self.cfg.lift_damping)

  def carry_command(self, task: GraspTask) -> torch.Tensor:
    """Arm joint velocities (N,6) of the carry: the palm twist approaches a goal resampled every 1-4 s (translation
    towards a random direction, or a turn about the vertical or the forearm axis), under acceleration limits."""
    cfg, dt, dev = task.cfg, self._env.step_dt, self.device
    moving = task.carry_t > cfg.carry_pause
    jacp, jacr = self.jac.compute(task.palm_pos_w(), self.palm_body)
    Jp, Jr = jacp[:, :, self.arm_dofs], jacr[:, :, self.arm_dofs]
    forearm = Jr[:, :, 5] / Jr[:, :, 5].norm(dim=-1, keepdim=True).clamp(min=1e-6)
    rising = moving & ~task.carry_risen
    task.carry_risen |= moving & (task.palm_pos_w()[:, 2] - task.carry_p0[:, 2] >= cfg.carry_rise)
    task.carry_seg_left = torch.where(rising, torch.zeros_like(task.carry_seg_left), task.carry_seg_left - dt)
    new = moving & task.carry_risen & (task.carry_seg_left <= 0)
    if new.any():
      ids = new.nonzero().squeeze(-1)
      k = len(ids)
      lo, hi = cfg.carry_seg
      task.carry_seg_left[ids] = lo + (hi - lo) * torch.rand(k, device=dev)
      mode = torch.randint(0, 4, (k,), device=dev)  # 0 translate, 1 turn about the vertical, 2 about the forearm, 3 both
      d = torch.randn(k, 3, device=dev)
      d[:, 2] *= 0.5
      off = task.palm_pos_w()[ids] - task.carry_p0[ids]
      off[:, 2] -= cfg.carry_rise
      home = off[:, :2].norm(dim=-1) > cfg.carry_reach
      d[:, :2] = torch.where(home[:, None], -off[:, :2], d[:, :2])
      d[:, 2] = torch.where(off[:, 2] < 0.0, d[:, 2].abs(), torch.where(off[:, 2] > 0.15, -d[:, 2].abs(), d[:, 2]))
      d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      lin = d * cfg.carry_lin * (0.3 + 0.7 * torch.rand(k, 1, device=dev))
      sign = torch.where(torch.rand(k, 2, device=dev) < 0.5, -1.0, 1.0)
      sign = torch.where(task.carry_turn[ids].abs() > cfg.carry_turn_max - 0.3, -torch.sign(task.carry_turn[ids]), sign)
      rate = cfg.carry_ang * (0.3 + 0.7 * torch.rand(k, 2, device=dev)) * sign
      rate[:, 0] *= ((mode == 1) | (mode == 3)).float()
      rate[:, 1] *= ((mode == 2) | (mode == 3)).float()
      lin = lin * ((mode == 0) | (torch.rand(k, device=dev) < 0.5)).float()[:, None]
      task.carry_goal[ids, :3] = lin
      task.carry_goal[ids, 3:5] = rate  # stored as (vertical, forearm) rates; turned into a twist below
    goal_lin = task.carry_goal[:, :3]
    ez = torch.zeros_like(goal_lin)
    ez[:, 2] = 1.0
    goal_ang = task.carry_goal[:, 3:4] * ez + task.carry_goal[:, 4:5] * forearm
    goal = torch.cat([goal_lin, goal_ang], dim=1) * moving[:, None]
    goal = torch.where(rising[:, None], cfg.carry_rise_speed * torch.cat([ez, torch.zeros_like(ez)], dim=1), goal)
    step = goal - task.carry_twist
    for sl, acc in ((slice(0, 3), cfg.carry_acc_lin), (slice(3, 6), cfg.carry_acc_ang)):
      nrm = step[:, sl].norm(dim=-1, keepdim=True)
      step[:, sl] = step[:, sl] * torch.clamp(acc * dt / nrm.clamp(min=1e-9), max=1.0)
    task.carry_twist = task.carry_twist + step
    w = task.carry_twist[:, 3:]
    task.carry_turn[:, 0] += (w[:, 2]) * dt
    task.carry_turn[:, 1] += (w * forearm).sum(-1) * dt
    # Joints within 0.08 rad of a limit are left out of the solve (clamping them afterwards turned the palm by up to
    # 1 rad/s that nobody asked for).
    q = self.robot.data.joint_pos[:, self.arm_ids]
    free = ((q > self.arm_lower + 0.08) & (q < self.arm_upper - 0.08)).float()
    J = torch.cat([Jp, Jr], dim=1) * free[:, None, :]
    return _dls(J, task.carry_twist, self.cfg.lift_damping) * free

  def follow_velocity(self, task: GraspTask, v: torch.Tensor) -> torch.Tensor:
    """Arm joint velocities (N,6) that translate the palm at ``v`` without turning it (TPG_CONVEYOR)."""
    jacp, jacr = self.jac.compute(task.palm_pos_w(), self.palm_body)
    J = torch.cat([jacp[:, :, self.arm_dofs], jacr[:, :, self.arm_dofs]], dim=1)
    twist = torch.cat([v, torch.zeros_like(v)], dim=1)
    # Damped least squares falls short of the twist (the palm went at 0.88 of the belt speed with damping 0.05, a
    # 3 cm/s error at 0.25 m/s): two refinement passes on the residual bring it within about 1%.
    dq = _dls(J, twist, self.cfg.lift_damping)
    for _ in range(2):
      dq = dq + _dls(J, twist - (J @ dq.unsqueeze(-1)).squeeze(-1), self.cfg.lift_damping)
    return dq

  def lift_command(self, task: GraspTask) -> torch.Tensor:
    """Arm joint velocities (N,6) for the scripted vertical lift with fixed palm orientation."""
    speed = task.lift_speed()
    jacp, jacr = self.jac.compute(task.palm_pos_w(), self.palm_body)
    Jp, Jr = jacp[:, :, self.arm_dofs], jacr[:, :, self.arm_dofs]
    if self.cfg.lift_w_rot <= 0.0:  # the first formulation: 6D twist, lightly damped
      twist = torch.zeros(self.num_envs, 6, device=self.device)
      twist[:, 2] = speed
      return _dls(torch.cat([Jp, Jr], dim=1), twist, self.cfg.ik_damping)
    # As on the robot (``tpg.deploy.grasp_core.lift_velocity``): the palm's vertical motion first,
    # its orientation with a lower weight, well damped, so that a wrist near its singularity
    # does not ask for joint speeds the arm cannot follow.
    w, lam = self.cfg.lift_w_rot, self.cfg.lift_damping
    A = torch.cat([Jp, w * Jr], dim=1)  # (N,6,6)
    b = torch.zeros(self.num_envs, 6, device=self.device)
    b[:, 2] = speed
    eye = torch.eye(A.shape[-1], device=self.device).expand(self.num_envs, -1, -1)
    return torch.linalg.solve(A.transpose(1, 2) @ A + lam**2 * eye, (A.transpose(1, 2) @ b.unsqueeze(-1))).squeeze(-1)

  def process_actions(self, actions: torch.Tensor) -> None:
    task = _task(self._env)
    dt = self._env.step_dt
    self._raw[:] = torch.clamp(actions, -self.cfg.clip_action, self.cfg.clip_action)

    # Episodes that were just reset start from the handoff joint state.
    pending = task.action_init_pending
    if pending.any():
      ids = pending.nonzero().squeeze(-1)
      self.q_arm_target[ids] = task.q_reset[ids, :N_ARM]
      self.q_hand_target[ids] = task.q_reset[ids, N_ARM:]
      self.q_hand_filtered[ids] = task.q_reset[ids, N_ARM:]
      pending[ids] = False
      if task.cfg.conveyor > 0:
        # The arm arrives already moving with the belt (the QP has been tracking the object): joint velocities of
        # the feed-forward, and the position target ahead by the servo's steady lag, (kv + damping) / kp * qd.
        dq = self.follow_velocity(task, task.conv_v_est)[ids]
        self.robot.write_joint_state_to_sim(task.q_reset[ids, :N_ARM], dq, joint_ids=self.arm_ids, env_ids=ids)
        self.q_arm_target[ids] = task.q_reset[ids, :N_ARM] + ARM_SERVO_LAG * dq

    q_arm = self.robot.data.joint_pos[:, self.arm_ids]
    q_fing = self.robot.data.joint_pos[:, self.finger_ids]

    v_fing = self.closing_command(task) + self.cfg.finger_scale * self._raw[:, :N_FINGER]
    target = self.q_hand_target[:, :N_FINGER] + v_fing * dt
    target = torch.minimum(
      torch.maximum(target, q_fing - self.finger_lead), q_fing + self.finger_lead
    )
    self.q_hand_target[:, :N_FINGER] = torch.clamp(
      target, self.hand_lower[:N_FINGER], self.hand_upper[:N_FINGER]
    )
    if task.cfg.carry and task.cfg.carry_hand == "hold":
      # As the demo's Mover.hold: from the carry start the finger targets stay where they were, closed further by
      # ``carry_squeeze`` along the closing (target minus the handoff hand) of each joint that closed > 0.1 rad.
      holding = task.carry_t > 0
      closing = task.carry_hold_q - task.q_reset[:, N_ARM : N_ARM + N_FINGER]
      squeeze = task.cfg.carry_squeeze * torch.sign(closing) * (closing.abs() > 0.1)
      held = torch.clamp(task.carry_hold_q + squeeze, self.hand_lower[:N_FINGER], self.hand_upper[:N_FINGER])
      self.q_hand_target[:, :N_FINGER] = torch.where(holding[:, None], held, self.q_hand_target[:, :N_FINGER])

    if self.n_support > 0:
      # Ring and little finger: to their support contacts, then press (no residual), as
      # ``GraspCore`` does on the robot.
      q_hand = self.robot.data.joint_pos[:, self.hand_ids]
      tips = task.robot.data.site_pos_w[:, task.support_tip_ids]
      normal = task.normals_w0[:, 1]
      for k in range(min(self.n_support, 2)):
        delta = task.support_w0[:, k] - tips[:, k]
        dist = delta.norm(dim=-1, keepdim=True)
        approach = task.cfg.gvf_speed * torch.clamp(dist / task.cfg.gvf_decay_dist, max=1.0) * delta / dist.clamp(min=1e-6)
        v = torch.where(dist < 0.004, -self.cfg.press_speed * normal, approach)
        jacp, _ = self.jac.compute(tips[:, k], self.support_bodies[k])
        qd = _dls(jacp[:, :, self.support_dofs[k]], v, self.cfg.ik_damping)
        if SUPPORT_ACT:
          qd = qd + self.cfg.finger_scale * self._raw[:, N_FINGER + N_ARM + 4 * k : N_FINGER + N_ARM + 4 * k + 4]
        sl = slice(12 + 4 * k, 16 + 4 * k)
        step = self.q_hand_target[:, sl] + qd * dt
        step = torch.minimum(torch.maximum(step, q_hand[:, sl] - self.finger_lead[8:12]), q_hand[:, sl] + self.finger_lead[8:12])
        self.q_hand_target[:, sl] = torch.clamp(step, self.hand_lower[sl], self.hand_upper[sl])

    v_arm = self.lift_command(task) + self.cfg.arm_scale * self._raw[:, N_FINGER : N_FINGER + N_ARM]
    if task.cfg.conveyor > 0:  # follow the belt: palm translation at the estimated belt velocity
      v_ff = task.conv_v_est
      if task.cfg.conveyor_stop:
        left = 1.0 - task.conv_up_t * task.cfg.conveyor_decel / v_ff.norm(dim=-1).clamp(min=1e-3)
        v_ff = v_ff * left.clamp(min=0.0)[:, None]
      v_arm = v_arm + self.follow_velocity(task, v_ff)
    if task.cfg.shake:
      v_arm = v_arm + self.shake_command(task)
    if task.cfg.carry:  # the carry path alone moves the arm (the demo's QP does; no residual)
      carrying = (task.carry_t > 0)[:, None]
      v_arm = torch.where(carrying, self.carry_command(task), v_arm)
    target = self.q_arm_target + v_arm * dt
    target = torch.clamp(target, q_arm - self.cfg.arm_lead, q_arm + self.cfg.arm_lead)
    self.q_arm_target = torch.clamp(target, self.arm_lower, self.arm_upper)

    self.q_hand_filtered += self._alpha * (self.q_hand_target - self.q_hand_filtered)

  def apply_actions(self) -> None:
    self.robot.set_joint_position_target(self.q_arm_target, joint_ids=self.arm_ids)
    self.robot.set_joint_position_target(self.q_hand_filtered, joint_ids=self.hand_ids)


# ------------------------------------------------------------------------------------------
# Observations, rewards, terminations
# ------------------------------------------------------------------------------------------


def finger_joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  task = _task(env)
  q = task.robot.data.joint_pos[:, task.finger_ids]
  return torch.cat([q, task.robot.data.joint_pos[:, task.idle_ids]], dim=1) if SUPPORT_ACT else q


def finger_joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  task = _task(env)
  return torch.cat([task.finger_vel, task.support_vel], dim=1) if SUPPORT_ACT else task.finger_vel


def previous_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION_NAME).raw_action


def reach_reward(
  env: ManagerBasedRlEnv, scale: float = 0.5, eps: float = 0.02, w_rot: float = 0.05
) -> torch.Tensor:
  """Eq. 5-6: fingertip twists follow the guidance vector field. Active before the lift."""
  task = _task(env)
  lin_des, ang_des = task.gvf()
  lin = task.robot.data.site_lin_vel_w[:, task.tip_ids] - task.conv_v_est.unsqueeze(1)  # relative to the belt
  ang = task.robot.data.site_ang_vel_w[:, task.tip_ids]
  wnorm = lambda a, b: torch.sqrt(a.pow(2).sum(-1) + w_rot**2 * b.pow(2).sum(-1))  # noqa: E731
  err = wnorm(lin - lin_des, ang - ang_des)
  ref = wnorm(lin_des, ang_des)
  r = torch.exp(-err / (scale * (ref + eps))).mean(dim=1)
  return r * (task.stage == 0)


def contact_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _task(env).contact.sum(dim=1).float()


def lift_reward(
  env: ManagerBasedRlEnv, sigma_z: float = 0.1, sigma_xy: float = 0.1
) -> torch.Tensor:
  """Eq. 7 on the palm velocity. The desired speed follows the scripted lift profile."""
  task = _task(env)
  v = task.robot.data.site_lin_vel_w[:, task.palm_id]
  r = torch.exp(-(((v[:, 2] - task.lift_speed()) / sigma_z) ** 2)) * torch.exp(
    -((v[:, :2].norm(dim=-1) / sigma_xy) ** 2)
  )
  return r * (task.stage == 1)


def hold_reward(env: ManagerBasedRlEnv, sigma: float = 0.015) -> torch.Tensor:
  """Not in the paper: during the lift, reward the object staying where it was in the palm."""
  task = _task(env)
  slip = (task.object_in_palm() - task.lift_obj_in_palm0).norm(dim=-1)
  return torch.exp(-((slip / sigma) ** 2)) * (task.stage == 1)


def carry_reward(env: ManagerBasedRlEnv, sigma: float = 0.01, sigma_rot: float = 0.2) -> torch.Tensor:
  """Not in the paper (TPG_CARRY): while the palm carries the object, reward it staying where it was in the palm when
  the carry started (position and orientation); nothing once it has left the demo's grip tolerance."""
  task = _task(env)
  d, a = task.carry_drift()
  moving = task.carry_t > task.cfg.carry_pause
  return torch.exp(-((d / sigma) ** 2)) * torch.exp(-((a / sigma_rot) ** 2)) * moving * ~task.carry_fail


def still_reward(env: ManagerBasedRlEnv, sigma: float = 0.01, sigma_rot: float = 0.2) -> torch.Tensor:
  """Not in the paper (TPG_STILL_WEIGHT): from the lift start on (lift, settle and carry), reward the object staying
  where it was in the palm when the lift started, position and orientation. The demo's settle check and carry
  tolerance measure the same drift; most carry failures in mjlab are cartons that already moved during the lift."""
  task = _task(env)
  d = (task.object_in_palm() - task.lift_obj_in_palm0).norm(dim=-1)
  rel = quat_mul(quat_inv(task.lift_quat_in_palm0), task.quat_in_palm())
  a = 2.0 * torch.acos(rel[:, 0].abs().clamp(max=1.0))
  return torch.exp(-((d / sigma) ** 2)) * torch.exp(-((a / sigma_rot) ** 2)) * (task.stage == 1)


def level_reward(env: ManagerBasedRlEnv, sigma: float = 0.35) -> torch.Tensor:
  """Not in the paper: during the lift, reward the object keeping the orientation it had in the
  palm at the handoff (the fingers roll a pinched object by 15-60 degrees while closing)."""
  task = _task(env)
  return torch.exp(-((task.turn_in_palm() / sigma) ** 2)) * (task.stage == 1)


def grip_reward(env: ManagerBasedRlEnv, full: float = 0.7) -> torch.Tensor:
  """Not in the paper: during the lift, reward every grasp finger pressing on the object. The
  measure is the one the robot has (``tpg.deploy.contact``): the largest flexion-joint effort of
  a finger as a fraction of its limit; the reward is that of the weakest finger. In the
  deployment pipeline a lift with the weakest finger below 0.5 almost never held."""
  task = _task(env)
  effort = task.robot.data.qfrc_actuator[:, task.finger_ids].abs() / task.finger_force_limit
  per_finger = effort.view(-1, 3, 4)[:, :, [0, 2, 3]].max(dim=-1).values  # flexion joints; joint 2 is abduction
  return torch.clamp(per_finger.min(dim=-1).values / full, max=1.0) * (task.stage == 1)


def neighbour_disturbance(env: ManagerBasedRlEnv, cap: float = 0.10) -> torch.Tensor:
  """Not in the paper (clutter): how far the neighbours have been moved since the reset, summed over them
  (each capped at ``cap``); used with a negative weight."""
  task = _task(env)
  if not task.n_nb:
    return torch.zeros(task.num_envs, device=task.device)
  pos = torch.stack([e.data.root_link_pos_w for e in task.nbs], dim=1)
  moved = (pos - task.nb_pos0).norm(dim=-1).clamp(max=cap) * task.nb_valid
  return moved.sum(dim=1)


def action_rate(env: ManagerBasedRlEnv, part: str) -> torch.Tensor:
  a, prev = env.action_manager.action, env.action_manager.prev_action
  sl = slice(0, N_FINGER) if part == "finger" else slice(N_FINGER, N_FINGER + N_ARM)
  return (a[:, sl] - prev[:, sl]).pow(2).sum(dim=1)


def object_lost(env: ManagerBasedRlEnv, max_displacement: float = 0.15) -> torch.Tensor:
  """The object moved more than ``max_displacement`` relative to the palm since the handoff
  (knocked away, or left behind by the lift)."""
  task = _task(env)
  if task.cfg.carry:  # the palm turns while carrying: compare in the palm frame
    moved = (task.object_in_palm() - task.in_palm0).norm(dim=-1)
  else:
    moved = (task.ref_pos_w - task.palm_pos_w() - task.offset0).norm(dim=-1)
  return (moved > max_displacement) & ~task.offset0_pending


# ------------------------------------------------------------------------------------------
# Environment configuration
# ------------------------------------------------------------------------------------------

import os as _os  # noqa: E402

# TPG_HANDOFF selects another pre-grasp dataset (file name under assets/handoff, or a path); it
# must be the same for training and evaluation.
_HANDOFF_DIR = Path(__file__).resolve().parents[3] / "assets" / "handoff"
DEFAULT_HANDOFF = (
  (_HANDOFF_DIR / _os.environ["TPG_HANDOFF"] if "/" not in _os.environ["TPG_HANDOFF"] else Path(_os.environ["TPG_HANDOFF"]))
  if _os.environ.get("TPG_HANDOFF")
  else _HANDOFF_DIR / "ycb.npz"
)


@dataclass
class GraspEnvOptions:
  handoff_path: Path = DEFAULT_HANDOFF
  object_names: tuple[str, ...] | None = None  # default: every object in the handoff file
  num_envs: int = 1024
  episode_length_s: float = field(default_factory=lambda: _env_float("TPG_EPISODE_S", 4.0))
  # TPG_DT (contact-model checks): physics step; the decimation keeps the control at 100 Hz.
  timestep: float = field(default_factory=lambda: _env_float("TPG_DT", 0.005))
  decimation: int = field(default_factory=lambda: max(1, round(0.01 / _env_float("TPG_DT", 0.005))))
  # TPG_VENDOR_HAND=1 uses the vendor MJCF's actuators (kp, kv, armature) instead of the
  # system-identified ones; the calibrated kinematics are kept either way.
  calibrated_gains: bool = field(default_factory=lambda: _env_float("TPG_VENDOR_HAND", 0.0) <= 0)
  extra: dict = field(default_factory=dict)


def object_slots(names) -> list[int]:
  """Object index of each environment slot (environment i simulates ``slots[i % len(slots)]``).
  One slot per object, or more for those listed in TPG_BOOST ("name:count,name:count")."""
  boost = dict(kv.split(":") for kv in _os.environ.get("TPG_BOOST", "").split(",") if kv)
  return [i for i, name in enumerate(names) for _ in range(int(boost.get(name, 1)))]


def _tote_spec():
  """The DexBench tote's four walls (``tpg.rl.clutter.tote_boxes`` at the origin) as one fixed body; mjlab makes it a
  mocap body, placed per environment at reset."""
  import mujoco

  from tpg.rl.clutter import tote_boxes

  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="tote", pos=(5.0, -5.0, 0.0))
  for k, (centre, half, _rot) in enumerate(tote_boxes((0.0, 0.0), 0.0)):
    body.add_geom(name=f"tote_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=half, contype=3, conaffinity=3,
                  friction=scene_lib.OBJECT_FRICTION, rgba=(0.80, 0.30, 0.25, 1.0))
  return spec


def _robot_spec(calibrated_gains: bool):
  spec = rw.build_spec(calibrated_gains=calibrated_gains)
  scene_lib.hand_touches_belt(spec)  # TPG_CONVEYOR only
  return spec


def _object_variant(name: str, pos=None):
  """``pos``: the body's default position. Neighbour slots need distinct ones: mjlab sizes its contact buffers
  from the model's default state, where every free body otherwise sits at the origin, all overlapping."""

  def spec_fn():
    from tpg.objects import ycb

    spec = scene_lib.object_spec(ycb.load(name))
    if pos is not None:
      spec.body(scene_lib.OBJECT_BODY).pos = pos
    return spec

  return spec_fn


def _object_randomisation() -> dict:
  """TPG_OBJ_FRICTION=lo,hi: the target's sliding friction drawn per reset; TPG_OBJ_MASS=lo,hi: its mass scaled by a
  factor drawn per reset (inertia with it, via ``pseudo_inertia``)."""
  from mjlab.envs.mdp import dr
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  out = {}
  if _os.environ.get("TPG_OBJ_FRICTION"):
    lo, hi = (float(v) for v in _os.environ["TPG_OBJ_FRICTION"].split(","))
    out["object_friction"] = EventTermCfg(func=dr.geom_friction, mode="reset",
                                          params={"ranges": (lo, hi), "asset_cfg": SceneEntityCfg("object", geom_names=(".*",))})
  if _os.environ.get("TPG_OBJ_MASS"):
    lo, hi = (float(v) for v in _os.environ["TPG_OBJ_MASS"].split(","))
    out["object_mass"] = EventTermCfg(func=dr.pseudo_inertia, mode="reset",
                                      params={"alpha_range": (0.5 * float(np.log(lo)), 0.5 * float(np.log(hi))),
                                              "asset_cfg": SceneEntityCfg("object", body_names=(".*",))})
  return out


def make_grasp_env_cfg(options: GraspEnvOptions | None = None, play: bool = False):
  from functools import partial

  from mjlab.actuator import XmlActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg, VariantEntityCfg
  from mjlab.envs import ManagerBasedRlEnvCfg
  from mjlab.envs import mdp as base_mdp
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.scene import SceneCfg
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.sim import MujocoCfg, SimulationCfg
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.utils.noise import UniformNoiseCfg
  from mjlab.viewer import ViewerConfig

  opt = options or GraspEnvOptions()
  if opt.object_names is None:
    data = np.load(opt.handoff_path)
    present = set(np.unique(data["object_id"]).tolist())
    names = tuple(str(n) for i, n in enumerate(data["object_names"]) if i in present)
  else:
    names = tuple(opt.object_names)
  drop = set(_os.environ.get("TPG_DROP", "").split(","))
  names = tuple(n for n in names if n not in drop and object_allowed(n))
  slots = object_slots(names)
  clutter_path = _os.environ.get("TPG_CLUTTER") or None
  if clutter_path and "/" not in clutter_path:
    clutter_path = str(_HANDOFF_DIR / clutter_path)
  clutter_frac = _env_float("TPG_CLUTTER_FRAC", 0.7)
  target_names = names
  if clutter_path:
    c = np.load(clutter_path)
    c_names = [str(x) for x in c["object_names"]]
    extra = sorted({c_names[int(i)] for i in c["object_id"]} - set(names))
    target_names = names + tuple(extra)

  q_hand = scene_lib.nominal_hand_pose()
  joint_pos = {n: float(v) for n, v in zip(rw.ARM_JOINTS, scene_lib.ARM_HOME, strict=True)}
  joint_pos.update({n: float(v) for n, v in zip(rw.HAND_JOINTS, q_hand, strict=True)})
  robot = EntityCfg(
    spec_fn=partial(_robot_spec, calibrated_gains=opt.calibrated_gains),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0), joint_pos=joint_pos, joint_vel={".*": 0.0}
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=(".*",)),),
      soft_joint_pos_limit_factor=1.0,
    ),
  )
  if clutter_path:
    obj = VariantEntityCfg(
      variants={name: _object_variant(name) for name in target_names},
      assignment=lambda n: clutter_layout(n, clutter_path, clutter_frac, target_names, slots).target_variant.tolist(),
      init_state=EntityCfg.InitialStateCfg(pos=(0.4, 0.0, 0.2)),
    )
    nb_names = neighbour_names(clutter_path)
    neighbours = {
      f"nb{k}": VariantEntityCfg(
        variants={name: _object_variant(name, (3.0 + 0.8 * k, 3.0, 1.0)) for name in nb_names},
        assignment=(lambda n, k=k: clutter_layout(n, clutter_path, clutter_frac, target_names, slots).nb_variant[k].tolist()),
        init_state=EntityCfg.InitialStateCfg(pos=(3.0 + 0.8 * k, 3.0, 1.0)),  # apart and in the air until the first reset
      )
      for k in range(N_NEIGHBOURS)
    }
    if "has_tote" in c.files and float(np.asarray(c["has_tote"]).max()) > 0:
      neighbours["tote"] = EntityCfg(spec_fn=_tote_spec)
  else:
    obj = VariantEntityCfg(
      variants={name: _object_variant(name) for name in names},
      assignment=lambda n: [slots[i % len(slots)] for i in range(n)],
      init_state=EntityCfg.InitialStateCfg(pos=(0.4, 0.0, 0.2)),
    )
    neighbours = {}
  finger_contact = ContactSensorCfg(
    name=FINGER_CONTACT_SENSOR,
    primary=ContactMatch(
      mode="subtree",
      pattern=tuple(f"right_finger{f}_link3" for f in rw.GRASP_FINGERS),
      entity="robot",
    ),
    secondary=ContactMatch(mode="subtree", pattern=scene_lib.OBJECT_BODY, entity="object"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  terms = {
    "finger_pos": ObservationTermCfg(
      func=finger_joint_pos, noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005)
    ),
    "finger_vel": ObservationTermCfg(
      func=finger_joint_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2)
    ),
    "prev_action": ObservationTermCfg(func=previous_action),
  }
  observations = {
    "actor": ObservationGroupCfg(dict(terms), enable_corruption=not play, history_length=2),
    "critic": ObservationGroupCfg(dict(terms), enable_corruption=False, history_length=2),
  }
  rewards = {
    "reach": RewardTermCfg(func=reach_reward, weight=3.0),
    "contact": RewardTermCfg(func=contact_reward, weight=1.0),
    "lift": RewardTermCfg(func=lift_reward, weight=2.0),
    **(
      {"hold": RewardTermCfg(func=hold_reward, weight=_env_float("TPG_HOLD_WEIGHT", 0.0))}
      if _env_float("TPG_HOLD_WEIGHT", 0.0) > 0
      else {}
    ),
    **(
      {"grip": RewardTermCfg(func=grip_reward, weight=_env_float("TPG_GRIP_WEIGHT", 0.0))}
      if _env_float("TPG_GRIP_WEIGHT", 0.0) > 0
      else {}
    ),
    **(
      {"carry": RewardTermCfg(func=carry_reward, weight=_env_float("TPG_CARRY_WEIGHT", 0.0))}
      if _env_float("TPG_CARRY_WEIGHT", 0.0) > 0
      else {}
    ),
    **(
      {"still": RewardTermCfg(func=still_reward, weight=_env_float("TPG_STILL_WEIGHT", 0.0))}
      if _env_float("TPG_STILL_WEIGHT", 0.0) > 0
      else {}
    ),
    **(
      {"level": RewardTermCfg(func=level_reward, weight=_env_float("TPG_LEVEL_WEIGHT", 0.0))}
      if _env_float("TPG_LEVEL_WEIGHT", 0.0) > 0
      else {}
    ),
    **(
      {"neighbour": RewardTermCfg(func=neighbour_disturbance, weight=-_env_float("TPG_NB_PENALTY", 1.0))}
      if clutter_path
      else {}
    ),
    "finger_action_rate": RewardTermCfg(func=action_rate, weight=-0.01, params={"part": "finger"}),
    "arm_action_rate": RewardTermCfg(func=action_rate, weight=-0.005, params={"part": "arm"}),
  }
  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "object_lost": TerminationTermCfg(func=object_lost),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=opt.num_envs,
      env_spacing=1.5,
      entities={"robot": robot, "object": obj, **neighbours,
                **({"belt": EntityCfg(spec_fn=scene_lib.belt_spec)} if _env_float("TPG_CONVEYOR", 0.0) > 0 else {})},
      sensors=(finger_contact,),
    ),
    observations=observations,
    actions={
      ACTION_NAME: GraspActionCfg(
        finger_scale=_env_float("TPG_FINGER_SCALE", 5.0),
        finger_lead=_env_float("TPG_FINGER_LEAD", 0.30),
        finger_lead_fraction=_env_float("TPG_LEAD_FRACTION", 0.8),
        lift_w_rot=_env_float("TPG_LIFT_W_ROT", 0.15),
        arm_scale=_env_float("TPG_ARM_SCALE", 0.15),
        press_speed=_env_float("TPG_PRESS_SPEED", 0.01),
      )
    },
    commands={
      TASK_NAME: GraspTaskCfg(
        two_contact_timeout=_env_float("TPG_TWO_CONTACT_TIMEOUT", 1.6),
        shake=_env_float("TPG_SHAKE", 0.0) > 0,
        conveyor=_env_float("TPG_CONVEYOR", 0.0),
        conveyor_track=_env_float("TPG_CONVEYOR_TRACK", 0.0) > 0,
        track_gain=_env_float("TPG_TRACK_GAIN", 3.0),
        track_targets=_env_float("TPG_TRACK_TARGETS", 1.0) > 0,
        track_freeze=_env_float("TPG_TRACK_FREEZE", 0.0) > 0,
        conveyor_stop=_env_float("TPG_CONVEYOR_STOP", 0.0) > 0,
        **({"conveyor_speed_err": float(_os.environ["TPG_CONVEYOR_ERR"].split(",")[0]),
            "conveyor_dir_err": float(_os.environ["TPG_CONVEYOR_ERR"].split(",")[1])} if _os.environ.get("TPG_CONVEYOR_ERR") else {}),
        carry=_env_float("TPG_CARRY", 0.0) > 0,
        carry_hand=_os.environ.get("TPG_CARRY_HAND", "policy"),
        carry_squeeze=_env_float("TPG_CARRY_SQUEEZE", 0.3),
        carry_lin=_env_float("TPG_CARRY_LIN", 0.20),
        carry_ang=_env_float("TPG_CARRY_ANG", 0.30),
        thumb_offset=_env_float("TPG_THUMB_OFFSET", 0.0),
        perturb_xy=_env_float("TPG_PERTURB_XY", 0.008),
        perturb_yaw=_env_float("TPG_PERTURB_YAW", 0.08),
        perturb_pile=_env_float("TPG_PERTURB_PILE", 0.0) > 0,
        lift_height=_env_float("TPG_LIFT_HEIGHT", 0.20),
        handoff_path=str(opt.handoff_path),
        object_names=target_names,
        clutter_path=clutter_path,
        clutter_frac=clutter_frac,
        slots=tuple(slots),
        debug_vis=play,
        lift_delay=_env_float("TPG_LIFT_DELAY", 0.0),
      )
    },
    events={
      # Places the fixed robot base at its environment origin.
      "reset_base": EventTermCfg(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}},
      ),
      **_object_randomisation(),
    },
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=rw.PALM_BODY,
      distance=0.8,
      elevation=-20.0,
      azimuth=140.0,
    ),
    sim=SimulationCfg(
      nconmax=480 if clutter_path else 160,
      njmax=3000 if clutter_path else 900,
      mujoco=MujocoCfg(
        timestep=opt.timestep,
        integrator="implicitfast",
        iterations=int(_env_float("TPG_SOLVER_ITERS", 10)),
        ls_iterations=20,
        impratio=_env_float("TPG_IMPRATIO", 10.0),  # TPG_IMPRATIO / TPG_CONE: contact-model checks only
        cone=_os.environ.get("TPG_CONE", "elliptic"),
      ),
    ),
    decimation=opt.decimation,
    episode_length_s=opt.episode_length_s,
  )


def make_ppo_cfg(experiment_name: str = "tpg_grasp"):
  """PPO as in Sec. II-D4: 2x128 ELU, gamma 0.99, lambda 0.95, no entropy bonus, 64 steps."""
  from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

  model = dict(hidden_dims=(128, 128), activation="elu", obs_normalization=True)
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      **model,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": _env_float("TPG_INIT_STD", 0.3),
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(**model),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.0,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=_env_float("TPG_GAMMA", 0.99),  # TPG_GAMMA: longer horizon for the carry with frozen fingers
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    logger="tensorboard",  # local logs only; nothing is uploaded
    save_interval=int(_env_float("TPG_SAVE_INTERVAL", 50)),
    num_steps_per_env=64,
    max_iterations=int(_env_float("TPG_ITERS", 500)),
  )
