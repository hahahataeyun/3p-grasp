"""Steerable grasp policy v2: the same close-and-lift task with commanded fingers and grip strength.

What changes against ``tpg.rl.task`` (whose task, action and rewards this module extends):

* Finger set: each pre-grasp row names its three fingers (thumb plus two of index, middle, ring, little; the
  ``fingers`` field of ``tpg.rl.handoff_fingers`` datasets, thumb/index/middle otherwise). The closing field drives
  those three to the three targets; the other two hold their tuck pose from the row, with a small residual
  (``tuck_range``) and a penalty on touching the object.
* Grip command ``g`` in [0, 1] (TPG_GRIP_CMD=1: drawn from U(``grip_lo``, 1) at every reset, else ``grip_fixed``):
  with TPG_GRIP_TRACK_WEIGHT > 0 the lift rewards the weakest active finger's effort (share of its limit, the
  measure the robot has) being at ``g``.
* Actor inputs (all measurable on the robot), stacked over two steps: the 20 hand joints and their velocities, the
  previous action (20 hand + 6 arm), the finger mask (5), ``g``, per finger its target and normal in the palm frame
  and the control site's error to the target (5 x 9, zero for unused fingers), and five contact flags, delayed and
  with flips as an effort-based detector would give. The critic also gets the object pose and velocity in the palm
  frame and the true contacts.
* Action: 20 hand joint velocities (HAND_JOINTS order) and 6 arm joint velocities. With TPG_PALM_TWIST=1
  the last six instead specify local palm linear and angular velocities, and effort observations are enabled.

Opt-in experiments (defaults leave training as before):

* TPG_CONTACT_SRC=effort: the actor's contact flags, the closing field's press switch and the stage machine use the
  measurable contacts of ``tpg.rl.contact_source.EffortDetector`` (effort + stopped finger, latched; any load counts)
  instead of the true finger-target contacts (no extra delay or flips: the detector has its own). Rewards, success,
  metrics and the critic keep the true contacts. TPG_CONTACT_GATE=<m> (> 0, with the effort source) also requires the
  finger's distal links within that distance of the target surface at a tracked pose (per-episode translation error
  up to TPG_CONTACT_GATE_ERR, default 3 mm, in the object frame), and the thumb for the lift: as
  ``Pipeline(RunConfig(target_gate_m=..., target_feedback=True))`` does on the robot.
* TPG_LOAD_METRIC=1 (evaluation): finger-target and finger-foreign normal loads (anything but the target and the robot
  itself: neighbours, tote, ground) at each lift start, with the detector's flags (run in the shadow when the actor
  uses true contacts) and the gate distances if a gate is set; ``grasp_eval --episodes-out`` stores them.

Not supported here (they stay in ``tpg.rl.task``): conveyor, carry, shake, ring/little supports.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_inv

from tpg.rl import task as t1
from tpg.robot import xarm6_wuji as rw

N_HAND = 20
N_ARM = t1.N_ARM
CONTACT5_SENSOR = "finger5_object_contact"
LOAD_SENSORS = ("finger5_target_load", "finger5_any_load", "finger5_self_load")  # TPG_LOAD_METRIC=1
ROBOT_ROOT = "link_base"  # the robot's root body (its subtree is the whole robot)
SLIP_W_ROT = 0.05  # [m/rad] weight of the object's angular speed against the palm in the slip speed


def _env_float(name: str, default: float) -> float:
  return float(os.environ.get(name, default))


# ------------------------------------------------------------------------------------------
# Task
# ------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class GraspTaskV2Cfg(t1.GraspTaskCfg):
  grip_cmd: bool = False  # sample the grip command per episode
  grip_lo: float = 0.15
  grip_fixed: float = 0.7
  contact_delay: int = 3  # [steps] of the observed contact flags
  contact_flip: float = 0.02  # probability that an observed flag is wrong
  contact_source: str = "true"  # "true" | "effort" (actor flags, press switch and stage machine; see module doc)
  contact_gate: float = 0.0  # [m] target-proximity gate on the effort flags (0: off)
  contact_gate_err: float = 0.003  # [m] tracked-pose translation error of the gate, per episode
  load_metric: bool = False  # record target / foreign finger loads at the lift start

  def __post_init__(self):
    if self.contact_source not in ("true", "effort"):
      raise ValueError(f"contact_source must be 'true' or 'effort', not {self.contact_source!r}")
    if self.contact_gate < 0 or not math.isfinite(self.contact_gate):
      raise ValueError("contact_gate must be finite and >= 0")
    if self.contact_gate > 0 and self.contact_source != "effort":
      raise ValueError("contact_gate requires contact_source='effort'")

  def build(self, env):
    return GraspTaskV2(self, env)


class GraspTaskV2(t1.GraspTask):
  cfg: GraspTaskV2Cfg

  def __init__(self, cfg: GraspTaskV2Cfg, env):
    for name in ("conveyor", "carry", "shake"):
      if getattr(cfg, name):
        raise ValueError(f"policy v2 does not support {name}")
    super().__init__(cfg, env)
    dev, n = self.device, self.num_envs
    # Control sites of all five fingers, of the kind the dataset was made for (pads or tip ends).
    kind_pad = self.tip_ids[0].item() == self.robot.find_sites((rw.GRASP_PAD_SITES[0],))[0][0]
    names = rw.pads_of(rw.FINGERS) if kind_pad else rw.tips_of(rw.FINGERS)
    self.site5 = torch.tensor(self.robot.find_sites(names, preserve_order=True)[0], device=dev)
    self.fing = torch.tensor(rw.GRASP_FINGERS, device=dev).repeat(n, 1)  # (n,3) physical finger of each slot, 1..5
    self.mask = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    self.mask[:, :3] = True
    self.grip = torch.full((n,), cfg.grip_fixed, device=dev)
    self.contact5 = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    self.contact_hist = torch.zeros(n, max(cfg.contact_delay, 0) + 1, 5, device=dev)
    self.contact_obs = torch.zeros(n, 5, device=dev)
    self.hand_ids_all = self.hand_ids
    self.hand_q_prev = torch.zeros(n, N_HAND, device=dev)
    self.hand_vel = torch.zeros(n, N_HAND, device=dev)
    act = rw.hand_actuator_params()
    self.hand_force_limit = torch.tensor(act["forcerange"], dtype=torch.float, device=dev)
    # In-hand slip during the lift (TPG_SLIP_WEIGHT): speed of the object's reference point in the palm frame plus
    # ``slip_w_rot`` x its angular speed against the palm, zero outside the lift stage.
    self.slip_prev_p = torch.zeros(n, 3, device=dev)
    self.slip_prev_q = torch.zeros(n, 4, device=dev)
    self.slip_valid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.slip_speed = torch.zeros(n, device=dev)
    self._init_contact_source()

  # -- measurable contacts (TPG_CONTACT_SRC, TPG_CONTACT_GATE, TPG_LOAD_METRIC) -------------------------------------
  def _init_contact_source(self) -> None:
    from tpg.rl import contact_source as cs

    cfg, dev, n = self.cfg, self.device, self.num_envs
    self.effort_src = cfg.contact_source == "effort"
    self.contact_ctrl5 = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    self.detector = None
    if self.effort_src or cfg.load_metric:
      ticks = max(1, round(0.03 / self._env.step_dt))  # the robot's detector: 3 ticks of 10 ms
      self.detector = cs.EffortDetector(n, dev, ticks=ticks)
    self.gap5 = torch.full((n, 5), float("nan"), device=dev)
    self.grids = None
    if cfg.contact_gate > 0:
      from tpg.objects import ycb

      meshes = []
      for name in cfg.object_names:
        mesh = ycb.load(name).mesh()
        meshes.append((mesh.vertices, mesh.faces))
      self.grids = cs.DistanceGrids(meshes, dev, margin=max(0.02, 2 * cfg.contact_gate))
      pts = cs.finger_points()
      k = max(len(p) for _, p, _ in pts)
      pad = [torch.tensor(np.concatenate([p, np.repeat(p[:1], k - len(p), 0)]), dtype=torch.float) for _, p, _ in pts]
      self.gate_pts = torch.stack(pad).to(dev)  # (10, k, 3): link3, link4 of fingers 1..5
      self.gate_radius = torch.tensor([r for _, _, r in pts], dtype=torch.float, device=dev)
      self.gate_bodies = torch.tensor(self.robot.find_bodies(tuple(b for b, _, _ in pts), preserve_order=True)[0], device=dev)
      self.gate_err = torch.zeros(n, 3, device=dev)
    self.stage_prev = torch.zeros(n, dtype=torch.long, device=dev)
    if cfg.load_metric:
      nan5 = lambda: torch.full((n, 5), float("nan"), device=dev)  # noqa: E731
      self.lift_load_target, self.lift_load_foreign, self.lift_est5, self.lift_gap5 = nan5(), nan5(), nan5(), nan5()

  def _reset_contact_source(self, env_ids: torch.Tensor) -> None:
    if self.detector is not None:
      self.detector.reset(env_ids, self._h_q_hand[self.last_rows[env_ids]])
    self.contact_ctrl5[env_ids] = False
    self.gap5[env_ids] = float("nan")
    if self.grids is not None:
      k, r = len(env_ids), self.cfg.contact_gate_err
      d = torch.randn(k, 3, device=self.device)
      d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
      self.gate_err[env_ids] = d * r * torch.rand(k, 1, device=self.device).pow(1 / 3)
    self.stage_prev[env_ids] = 0
    if self.cfg.load_metric:
      for t in (self.lift_load_target, self.lift_load_foreign, self.lift_est5, self.lift_gap5):
        t[env_ids] = float("nan")

  def target_gap5(self) -> torch.Tensor:
    """(n,5) per finger: distance [m] from its distal links' covering spheres to the target surface at the tracked
    pose (``margin`` when farther than the distance grid reaches)."""
    data = self.robot.data
    pos = data.body_link_pos_w[:, self.gate_bodies]  # (n,10,3)
    quat = data.body_link_quat_w[:, self.gate_bodies]
    n, L, k = self.num_envs, self.gate_pts.shape[0], self.gate_pts.shape[1]
    pts = self.gate_pts.unsqueeze(0).expand(n, -1, -1, -1)
    world = pos.unsqueeze(2) + quat_apply(quat.unsqueeze(2).expand(-1, -1, k, -1), pts)
    oq = quat_inv(self.object_quat_w).view(n, 1, 1, 4).expand(-1, L, k, -1)
    local = quat_apply(oq, world - self.object_pos_w.view(n, 1, 1, 3)) - self.gate_err.view(n, 1, 1, 3)
    raw = self.grids.query(self.variant, local.reshape(n, L * k, 3)).view(n, L, k)
    d = torch.where(raw >= self.grids.margin, raw, raw - self.gate_radius.view(1, L, 1))  # beyond the grid: margin
    return d.amin(dim=-1).view(n, 5, 2).amin(dim=-1)

  def _update_measured(self) -> None:
    q = self.robot.data.joint_pos[:, self.hand_ids]
    est = self.detector.update(q, self.finger_effort(), self._env.step_dt)
    if self.grids is not None:
      self.gap5 = self.target_gap5()
      est = torch.where(self.mask, est & (self.gap5 <= self.cfg.contact_gate), est)
    self.contact_ctrl5 = est

  def _lift_contacts(self) -> torch.Tensor:
    if not self.effort_src:
      return self.contact
    c = torch.gather(self.contact_ctrl5, 1, self.fing - 1)
    if self.grids is not None:  # the robot's gate also needs the thumb on the target
      c = c & c[:, :1]
    return c

  @property
  def ctrl_contact(self) -> torch.Tensor:
    """(n,3) slot contacts that switch the closing field to pressing: measured with TPG_CONTACT_SRC=effort."""
    return torch.gather(self.contact_ctrl5, 1, self.fing - 1) if self.effort_src else self.contact

  def finger_loads(self) -> tuple[torch.Tensor, torch.Tensor]:
    """(n,5) each finger's (link3 subtree) normal load [N] on the target and on anything but the target and the robot
    (TPG_LOAD_METRIC=1; the strongest 4 contacts per finger and sensor)."""
    def normal(name):
      s = self._env.scene[name].data
      return s.force[..., 0].abs().view(self.num_envs, 5, -1).sum(-1)

    t, a, me = (normal(x) for x in LOAD_SENSORS)
    return t, (a - t - me).clamp(min=0.0)

  @property
  def slot_sites(self) -> torch.Tensor:
    return self.site5[self.fing - 1]  # (n,3)

  def _gather_sites(self, values: torch.Tensor) -> torch.Tensor:
    """(n, nsite, k) site data -> (n, 3, k) of the three slots."""
    idx = self.slot_sites.unsqueeze(-1).expand(-1, -1, values.shape[-1])
    return torch.gather(values, 1, idx)

  def tip_pos_w(self) -> torch.Tensor:
    return self._gather_sites(self.robot.data.site_pos_w)

  def tip_pad_w(self) -> torch.Tensor:
    quat = self._gather_sites(self.robot.data.site_quat_w)
    x = torch.zeros_like(quat[..., :3])
    x[..., 0] = 1.0
    return quat_apply(quat, x)

  def tip_lin_vel_w(self) -> torch.Tensor:
    return self._gather_sites(self.robot.data.site_lin_vel_w)

  def tip_ang_vel_w(self) -> torch.Tensor:
    return self._gather_sites(self.robot.data.site_ang_vel_w)

  def _read_contacts(self) -> torch.Tensor:
    sensor = self._env.scene[CONTACT5_SENSOR]
    self.contact5 = sensor.data.found.view(self.num_envs, 5, -1).sum(-1) > 0
    if self.detector is not None:  # before the stage machine reads ``_lift_contacts``
      self._update_measured()
    return torch.gather(self.contact5, 1, self.fing - 1)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    k = len(env_ids)
    fing = self._h_fingers[self.last_rows[env_ids]]
    self.fing[env_ids] = fing
    mask = torch.zeros(k, 5, dtype=torch.bool, device=self.device)
    mask.scatter_(1, fing - 1, True)
    self.mask[env_ids] = mask
    if self.cfg.grip_cmd:
      self.grip[env_ids] = self.cfg.grip_lo + (1.0 - self.cfg.grip_lo) * torch.rand(k, device=self.device)
    else:
      self.grip[env_ids] = self.cfg.grip_fixed
    self.contact_hist[env_ids] = 0.0
    self.contact_obs[env_ids] = 0.0
    self.hand_q_prev[env_ids] = self._h_q_hand[self.last_rows[env_ids]]
    self.hand_vel[env_ids] = 0.0
    self.slip_valid[env_ids] = False
    self.slip_speed[env_ids] = 0.0
    self._reset_contact_source(env_ids)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    super()._update_command(env_ids)
    dt = self._env.step_dt
    q = self.robot.data.joint_pos[:, self.hand_ids]
    self.hand_vel = (q - self.hand_q_prev) / dt
    self.hand_q_prev = q.clone()
    # Observed contact flags: ``contact_delay`` steps late, each wrong with probability ``contact_flip``.
    self.contact_hist = torch.roll(self.contact_hist, 1, dims=1)
    self.contact_hist[:, 0] = self.contact5.float()
    obs = self.contact_hist[:, -1]
    flip = torch.rand_like(obs) < self.cfg.contact_flip
    self.contact_obs = self.contact_ctrl5.float() if self.effort_src else torch.where(flip, 1.0 - obs, obs)
    if self.cfg.load_metric:  # loads, detector flags and gaps at the step the lift stage began
      starting = (self.stage == 1) & (self.stage_prev == 0)
      if starting.any():
        tgt, fgn = self.finger_loads()
        s = starting[:, None]
        self.lift_load_target = torch.where(s, tgt, self.lift_load_target)
        self.lift_load_foreign = torch.where(s, fgn, self.lift_load_foreign)
        self.lift_est5 = torch.where(s, self.contact_ctrl5.float() if self.effort_src else self.detector.contact.float(),
                                     self.lift_est5)
        self.lift_gap5 = torch.where(s, self.gap5, self.lift_gap5)
    self.stage_prev = self.stage.clone()
    p, q = self.object_in_palm(), self.quat_in_palm()
    lin = (p - self.slip_prev_p).norm(dim=-1) / dt
    ang = 2.0 * torch.acos(torch.clamp((q * self.slip_prev_q).sum(-1).abs(), max=1.0)) / dt
    speed = torch.clamp(lin + SLIP_W_ROT * ang, max=1.0)
    self.slip_speed = torch.where(self.slip_valid & (self.stage == 1), speed, torch.zeros_like(speed))
    self.slip_prev_p, self.slip_prev_q = p.clone(), q.clone()
    self.slip_valid[:] = True

  def finger_frames_palm(self) -> torch.Tensor:
    """(n, 5, 9): per physical finger, target and normal in the palm frame and the site's error to the target."""
    targets, normals = self.targets_w()
    tips = self.tip_pos_w()
    pq = quat_inv(self.robot.data.site_quat_w[:, self.palm_id]).unsqueeze(1).expand(-1, 3, -1)
    palm = self.palm_pos_w().unsqueeze(1)
    per_slot = torch.cat(
      [quat_apply(pq, targets - palm), quat_apply(pq, normals), quat_apply(pq, targets - tips)], dim=-1
    )  # (n,3,9)
    out = torch.zeros(self.num_envs, 5, 9, device=self.device)
    out.scatter_(1, (self.fing - 1).unsqueeze(-1).expand(-1, -1, 9), per_slot)
    return out

  def finger_effort(self) -> torch.Tensor:
    """(n,5): largest flexion-joint effort of each finger as a share of its limit (``t1.grip_reward``'s measure)."""
    effort = self.robot.data.qfrc_actuator[:, self.hand_ids].abs() / self.hand_force_limit
    return effort.view(-1, 5, 4)[:, :, [0, 2, 3]].max(dim=-1).values


# ------------------------------------------------------------------------------------------
# Action
# ------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class GraspActionV2Cfg(t1.GraspActionCfg):
  tuck_gain: float = 5.0  # [1/s] unused fingers are pulled back to their tuck pose
  tuck_range: float = 0.15  # [rad] the residual may move an unused finger this far from its tuck pose
  palm_twist: bool = False
  palm_linear_scale: float = 0.03  # [m/s] per component
  palm_angular_scale: float = 0.3  # [rad/s] per component

  def __post_init__(self):
    if self.palm_twist:
      for name in ("palm_linear_scale", "palm_angular_scale", "lift_w_rot"):
        value = getattr(self, name)
        if not math.isfinite(value) or value <= 0:
          raise ValueError(f"palm twist requires finite positive {name}")

  def build(self, env):
    return GraspActionV2(self, env)


class GraspActionV2(t1.GraspAction):
  cfg: GraspActionV2Cfg

  def __init__(self, cfg: GraspActionV2Cfg, env):
    super().__init__(cfg, env)
    dev, n = self.device, self.num_envs
    find = lambda names: torch.tensor(self.robot.find_joints(names, preserve_order=True)[0], device=dev)  # noqa: E731
    v_adr = self.robot.indexing.joint_v_adr
    body_ids = self.robot.indexing.body_ids
    self.dofs5 = [v_adr[find(rw.joints_of((f,)))] for f in rw.FINGERS]
    self.bodies5 = [int(body_ids[self.robot.find_bodies((f"right_finger{f}_link4",))[0][0]]) for f in rw.FINGERS]
    act = rw.hand_actuator_params()
    kp_key = "kp_nominal" if _env_float("TPG_VENDOR_HAND", 0.0) > 0 else "kp"
    kp = torch.tensor(act[kp_key], dtype=torch.float, device=dev)
    limit = torch.tensor(act["forcerange"], dtype=torch.float, device=dev)
    self.hand_lead = torch.clamp(cfg.finger_lead_fraction * limit / kp, max=cfg.finger_lead)
    self._raw = torch.zeros(n, N_HAND + N_ARM, device=dev)

  @property
  def action_dim(self) -> int:
    return N_HAND + N_ARM

  def closing_command(self, task: GraspTaskV2) -> torch.Tensor:
    """Hand joint velocities (n,20): the closing field for each finger in use, zero for the others."""
    lin, ang = task.gvf()
    _, normals = task.targets_w()
    v_slot = torch.where(task.ctrl_contact.unsqueeze(-1), -self.cfg.press_speed * normals, lin)  # (n,3,3)
    # Scatter the slots onto the physical fingers.
    idx = (task.fing - 1).unsqueeze(-1).expand(-1, -1, 3)
    v5 = torch.zeros(self.num_envs, 5, 3, device=self.device).scatter(1, idx, v_slot)
    a5 = torch.zeros_like(v5).scatter(1, idx, ang)
    sites = task.robot.data.site_pos_w[:, task.site5]  # (n,5,3)
    w = self.cfg.closing_w_rot
    out = []
    for f in range(5):
      jacp, jacr = self.jac.compute(sites[:, f], self.bodies5[f])
      J, des = jacp[:, :, self.dofs5[f]], v5[:, f]
      if w > 0.0:
        J = torch.cat([J, w * jacr[:, :, self.dofs5[f]]], dim=1)
        des = torch.cat([des, w * a5[:, f]], dim=1)
      out.append(t1._dls(J, des, self.cfg.ik_damping))
    qd = torch.cat(out, dim=1)
    return qd * task.mask.repeat_interleave(4, dim=1)

  def arm_command(self, task: GraspTaskV2) -> torch.Tensor:
    residual = self._raw[:, N_HAND:]
    if not self.cfg.palm_twist:
      return self.lift_command(task) + self.cfg.arm_scale * residual

    # palm_body is a global MuJoCo body id. Twist and Jacobian share the palm origin.
    data = self._env.sim.data
    R = data.xmat[:, self.palm_body].reshape(-1, 3, 3)
    linear, angular = (residual.reshape(-1, 2, 3) @ R.transpose(1, 2)).unbind(1)
    v = self.cfg.palm_linear_scale * linear
    v[:, 2] += task.lift_speed()
    omega = self.cfg.palm_angular_scale * angular
    jacp, jacr = self.jac.compute(data.xpos[:, self.palm_body], self.palm_body)
    w = self.cfg.lift_w_rot
    A = torch.cat([jacp[:, :, self.arm_dofs], w * jacr[:, :, self.arm_dofs]], dim=1)
    b = torch.cat([v, w * omega], dim=1)
    At = A.transpose(1, 2)
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
    return torch.linalg.solve(At @ A + self.cfg.lift_damping**2 * eye, At @ b.unsqueeze(-1)).squeeze(-1)

  def process_actions(self, actions: torch.Tensor) -> None:
    task: GraspTaskV2 = t1._task(self._env)
    dt = self._env.step_dt
    self._raw[:] = torch.clamp(actions, -self.cfg.clip_action, self.cfg.clip_action)
    pending = task.action_init_pending
    if pending.any():
      ids = pending.nonzero().squeeze(-1)
      self.q_arm_target[ids] = task.q_reset[ids, :N_ARM]
      self.q_hand_target[ids] = task.q_reset[ids, N_ARM:]
      self.q_hand_filtered[ids] = task.q_reset[ids, N_ARM:]
      pending[ids] = False

    q_arm = self.robot.data.joint_pos[:, self.arm_ids]
    q_hand = self.robot.data.joint_pos[:, self.hand_ids]
    used = task.mask.repeat_interleave(4, dim=1)
    tuck = task.q_reset[:, N_ARM:]
    residual = self.cfg.finger_scale * self._raw[:, :N_HAND]
    v_hand = torch.where(used, self.closing_command(task), self.cfg.tuck_gain * (tuck - self.q_hand_target)) + residual
    target = self.q_hand_target + v_hand * dt
    target = torch.minimum(torch.maximum(target, q_hand - self.hand_lead), q_hand + self.hand_lead)
    target = torch.where(used, target, torch.clamp(target, tuck - self.cfg.tuck_range, tuck + self.cfg.tuck_range))
    self.q_hand_target = torch.clamp(target, self.hand_lower, self.hand_upper)

    v_arm = self.arm_command(task)
    target = self.q_arm_target + v_arm * dt
    target = torch.clamp(target, q_arm - self.cfg.arm_lead, q_arm + self.cfg.arm_lead)
    self.q_arm_target = torch.clamp(target, self.arm_lower, self.arm_upper)
    self.q_hand_filtered += self._alpha * (self.q_hand_target - self.q_hand_filtered)


# ------------------------------------------------------------------------------------------
# Observations and rewards
# ------------------------------------------------------------------------------------------


def _t(env) -> GraspTaskV2:
  return t1._task(env)


def hand_pos(env):
  task = _t(env)
  return task.robot.data.joint_pos[:, task.hand_ids]


def hand_vel(env):
  return _t(env).hand_vel


def finger_mask(env):
  return _t(env).mask.float()


def grip_command(env):
  return _t(env).grip.unsqueeze(-1)


def finger_goals(env):
  return _t(env).finger_frames_palm().flatten(1)


def contact_flags(env):
  return _t(env).contact_obs


def finger_effort_obs(env):
  """(n,5) each finger's effort share (``GraspTaskV2.finger_effort``); on the robot from the motor currents."""
  return _t(env).finger_effort()


def palm_slip(env):
  """(n,) in-hand slip speed during the lift [m/s] (``GraspTaskV2.slip_speed``); used with a negative weight."""
  return _t(env).slip_speed


def contact_true(env):
  return _t(env).contact5.float()


def object_state_palm(env):
  """Privileged (critic): object reference point and velocity in the palm frame, and the lift stage."""
  task = _t(env)
  pq = quat_inv(task.robot.data.site_quat_w[:, task.palm_id])
  v = quat_apply(pq, task.object.data.root_link_lin_vel_w - task.robot.data.site_lin_vel_w[:, task.palm_id])
  w = quat_apply(pq, task.object.data.root_link_ang_vel_w)
  return torch.cat([task.object_in_palm(), v, w, task.stage.float().unsqueeze(-1)], dim=1)


def reach_reward(env, scale: float = 0.5, eps: float = 0.02, w_rot: float = 0.05):
  """``t1.reach_reward`` on the slots' control sites."""
  task = _t(env)
  lin_des, ang_des = task.gvf()
  lin, ang = task.tip_lin_vel_w(), task.tip_ang_vel_w()
  wnorm = lambda a, b: torch.sqrt(a.pow(2).sum(-1) + w_rot**2 * b.pow(2).sum(-1))  # noqa: E731
  err = wnorm(lin - lin_des, ang - ang_des)
  ref = wnorm(lin_des, ang_des)
  return torch.exp(-err / (scale * (ref + eps))).mean(dim=1) * (task.stage == 0)


def grip_track_reward(env, sigma: float = 0.1, gmax: float = 1.0):
  """During the lift: the weakest finger in use presses with ``gmax`` x the command as share of its effort limit."""
  task = _t(env)
  e = task.finger_effort().masked_fill(~task.mask, float("inf")).min(dim=1).values
  return torch.exp(-(((e - gmax * task.grip) / sigma) ** 2)) * (task.stage == 1)


def unused_contact(env):
  """Unused fingers touching the object (count; used with a negative weight)."""
  task = _t(env)
  return (task.contact5 & ~task.mask).sum(dim=1).float()


def action_rate(env, part: str):
  a, prev = env.action_manager.action, env.action_manager.prev_action
  sl = slice(0, N_HAND) if part == "finger" else slice(N_HAND, N_HAND + N_ARM)
  return (a[:, sl] - prev[:, sl]).pow(2).sum(dim=1)


# ------------------------------------------------------------------------------------------
# Environment configuration
# ------------------------------------------------------------------------------------------


def make_env_cfg(options: t1.GraspEnvOptions | None = None, play: bool = False):
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.utils.noise import UniformNoiseCfg

  from tpg.sim import scene as scene_lib

  cfg = t1.make_grasp_env_cfg(options, play)
  old_task = cfg.commands[t1.TASK_NAME]
  cfg.commands[t1.TASK_NAME] = GraspTaskV2Cfg(
    **{f.name: getattr(old_task, f.name) for f in fields(old_task)},
    grip_cmd=_env_float("TPG_GRIP_CMD", 0.0) > 0,
    contact_source=os.environ.get("TPG_CONTACT_SRC", "true") or "true",
    contact_gate=_env_float("TPG_CONTACT_GATE", 0.0),
    contact_gate_err=_env_float("TPG_CONTACT_GATE_ERR", 0.003),
    load_metric=_env_float("TPG_LOAD_METRIC", 0.0) > 0,
  )
  old_act = cfg.actions[t1.ACTION_NAME]
  palm_twist = _env_float("TPG_PALM_TWIST", 0.0) > 0
  cfg.actions[t1.ACTION_NAME] = GraspActionV2Cfg(
    **{f.name: getattr(old_act, f.name) for f in fields(old_act)},
    tuck_range=_env_float("TPG_TUCK_RANGE", 0.15),
    palm_twist=palm_twist,
    palm_linear_scale=_env_float("TPG_PALM_LINEAR_SCALE", 0.03),
    palm_angular_scale=_env_float("TPG_PALM_ANGULAR_SCALE", 0.3),
  )
  cfg.scene.sensors = (
    ContactSensorCfg(
      name=CONTACT5_SENSOR,
      primary=ContactMatch(mode="subtree", pattern=tuple(f"right_finger{f}_link3" for f in rw.FINGERS), entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=scene_lib.OBJECT_BODY, entity="object"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    ),
  )
  if _env_float("TPG_LOAD_METRIC", 0.0) > 0:
    fingers5 = ContactMatch(mode="subtree", pattern=tuple(f"right_finger{f}_link3" for f in rw.FINGERS), entity="robot")
    secondaries = (ContactMatch(mode="subtree", pattern=scene_lib.OBJECT_BODY, entity="object"), None,
                   ContactMatch(mode="subtree", pattern=ROBOT_ROOT, entity="robot"))
    cfg.scene.sensors = cfg.scene.sensors + tuple(
      ContactSensorCfg(name=name, primary=fingers5, secondary=sec, fields=("found", "force"), reduce="maxforce", num_slots=4)
      for name, sec in zip(LOAD_SENSORS, secondaries, strict=True)
    )
  actor = {
    "hand_pos": ObservationTermCfg(func=hand_pos, noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005)),
    "hand_vel": ObservationTermCfg(func=hand_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2)),
    "prev_action": ObservationTermCfg(func=t1.previous_action),
    "finger_mask": ObservationTermCfg(func=finger_mask),
    "grip": ObservationTermCfg(func=grip_command),
    "finger_goals": ObservationTermCfg(func=finger_goals, noise=UniformNoiseCfg(n_min=-0.003, n_max=0.003)),
    "contacts": ObservationTermCfg(func=contact_flags),
  }
  if _env_float("TPG_EFFORT_OBS", float(palm_twist)) > 0:  # finger effort (motor current on the robot), noisy
    actor["effort"] = ObservationTermCfg(func=finger_effort_obs, noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03))
  elif palm_twist:
    raise ValueError("TPG_PALM_TWIST=1 requires TPG_EFFORT_OBS=1 for 254 actor observations")
  critic = {**actor, "contacts_true": ObservationTermCfg(func=contact_true),
            "object": ObservationTermCfg(func=object_state_palm)}
  cfg.observations = {
    "actor": ObservationGroupCfg(dict(actor), enable_corruption=not play, history_length=2),
    "critic": ObservationGroupCfg(dict(critic), enable_corruption=False, history_length=2),
  }
  r = cfg.rewards
  r["reach"] = RewardTermCfg(func=reach_reward, weight=3.0)
  r["finger_action_rate"] = RewardTermCfg(func=action_rate, weight=-0.01, params={"part": "finger"})
  r["arm_action_rate"] = RewardTermCfg(func=action_rate, weight=-0.005, params={"part": "arm"})
  r["unused_contact"] = RewardTermCfg(func=unused_contact, weight=-_env_float("TPG_UNUSED_PENALTY", 1.0))
  if _env_float("TPG_GRIP_TRACK_WEIGHT", 0.0) > 0:
    r["grip_track"] = RewardTermCfg(func=grip_track_reward, weight=_env_float("TPG_GRIP_TRACK_WEIGHT", 0.0),
                                   params={"sigma": _env_float("TPG_GRIP_SIGMA", 0.1),
                                           "gmax": _env_float("TPG_GRIP_MAX", 1.0)})
  if _env_float("TPG_SLIP_WEIGHT", 0.0) > 0:  # penalise the object moving in the hand while it is lifted and held
    r["palm_slip"] = RewardTermCfg(func=palm_slip, weight=-_env_float("TPG_SLIP_WEIGHT", 0.0))
  return cfg


def make_ppo_cfg(experiment_name: str = "tpg_grasp2"):
  cfg = t1.make_ppo_cfg(experiment_name)
  dims = tuple(int(x) for x in os.environ.get("TPG_HIDDEN", "256,256,128").split(","))
  cfg.actor.hidden_dims = dims
  cfg.critic.hidden_dims = dims
  return cfg
