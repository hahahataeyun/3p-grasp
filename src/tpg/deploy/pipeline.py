"""Reach -> close -> lift -> place, on the simulated or the real robot.

The pipeline talks to a backend with five calls: ``read()`` (arm joints, hand joints, hand
effort fraction), ``tracked_pose()`` (object pose in the robot base frame and its age),
``command(arm targets, hand targets)``, ``wait_tick()`` and ``fault()``. All targets are joint
positions, streamed at 100 Hz.

Phases:
  reach   reactive QP reaching (``tpg.reach``) on the live object pose, until the handoff rule
  close   learned last-centimetre policy on top of the model-based closing command
  lift    scripted vertical lift (inside the policy's 4 s horizon), then a hold
  place   lower the object back, open the fingers, retreat upwards
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path

import mujoco
import numpy as np

from tpg.deploy import arm_kin
from tpg.deploy.contact import EffortContactDetector
from tpg.deploy.grasp_core import GraspCore, GraspParams, _dls
from tpg.deploy.grasp_core_v2 import GraspCoreV2, PolicyV2, support_target_m
from tpg.deploy.lift_check import LiftCheck, LiftMeasure
from tpg.deploy.policy import NumpyPolicy
from tpg.deploy.safety import SafetyConfig, SafetyFilter, SafetyStop
from tpg.deploy.supervisor import for_backend
from tpg.heatmap.runtime import MeshTarget, for_asset
from tpg.objects.ycb import ObjectAsset
from tpg.reach.approach import ApproachParams, choose_reach_direction
from tpg.reach.controller import ReachController, ReachParams
from tpg.robot import xarm6_wuji as rw
from tpg.sim import scene

STAGES = ("reach", "close", "lift")


@dataclass(frozen=True)
class RunConfig:
  stop_after: str = "lift"  # last phase to execute: reach | close | lift
  speed_scale: float = 1.0  # scales the arm's reaching speed (not the trained closing)
  hand_speed_scale: float | None = None  # finger speed while reaching (None: same as speed_scale)
  lift_speed: float | None = None  # [m/s] scripted lift speed (None: as trained, 0.15)
  table_z: float = 0.0  # support surface height in the robot base frame [m]
  reach_timeout: float = 25.0  # [s]
  # Reselect (ruling the target out) when the largest fingertip error has not improved by 5 mm for this long while
  # still more than 5 cm away; 0 = off (then only the fine-adjustment timeout near the targets reselects).
  reach_stuck_time: float = 0.0  # [s]
  max_pose_age: float = 0.5  # [s] older tracker poses pause the reach
  arm_reach_lead: float = 0.10  # [rad] commanded joints may lead the measured ones by this much
  torso_reach_lead: float = 0.05  # [rad] the same for the RB-Y1M's torso joints while reaching (no torso on the xArm)
  hand_reach_lead: float = 0.40
  grasp_time: float = 4.0  # [s] the policy's training horizon
  close_time: float = 3.0  # [s] closing time when stopping after "close"
  hold_time: float = 3.0  # [s] hold after the lift before placing
  place: bool = True
  lift_height: float | None = None  # [m] override of the scripted lift height (None: as trained, 0.20)
  place_speed: float = 0.05  # [m/s]
  retreat: float = 0.10  # [m] upward retreat after releasing
  contact: str = "effort"  # effort | true (simulation only)
  # No handoff onto an object that is still being moved: over the last ``still_time`` seconds of
  # tracker poses the object must have stayed within ``still_tol`` of where it is now. (A speed
  # from consecutive poses does not work: the tracker's frame-to-frame jitter of 0.3-0.7 mm at
  # 23 Hz reads as 25-70 mm/s, and a first version with a 10 mm/s threshold blocked the handoff
  # of a cube that was not moving.)
  still_tol: float = 0.004  # [m]
  still_time: float = 0.4  # [s]
  handoff_pad_max_deg: float = 70.0  # no handoff while a pad is further than this off its contact normal
  support_fingers: int | None = None  # GraspParams.support_fingers override
  hang_offset: float = 0.06  # [m] grasps further than this from the centre of mass get a longer lift
  hang_clearance: float = 0.02  # [m] added to the farthest-point distance (0.06: 10-18 cm of air and more drops on the way up; -0.03: the pan's rim stayed on the table)
  lift_palm_z_max: float = 0.50  # [m] above the table
  freeze_after: float | None = 0.5  # GraspParams.freeze_after [s]; None: the policy acts throughout
  grasp_overrides: tuple = ()  # ((GraspParams field, value), ...) for experiments
  retry_exclude: float = 0.015  # [m] grasps this close to a failed one are not tried again
  grasp_attempts: int = 2  # reach-and-close attempts; the last one lifts on the trained conditions (the jug handle rarely gets three contacts)
  # Failure recovery (off by default): with ``recover`` an attempt also counts as failed, and the next one starts,
  # when the reach does not converge (the candidate is ruled out) or when, after the hold, the tracked object is not
  # up: its bounding-box centre or its lowest point has risen less than ``drop_rise`` since the handoff
  # (``lift_check.LiftMeasure.held``; a rise of the origin or the grasp point is not used, because an object that
  # turns in the hand raises those without leaving the support). Then: open, retreat, rule the grasp out, reselect
  # on the object's new pose. Every lift is measured either way (``result["lift"]``, ``result["held"]``).
  recover: bool = False
  drop_rise: float = 0.05  # [m]
  off_centre_three_contacts: bool = True
  lift_gate_effort: float = 0.5  # fraction of the effort limit, each grasp finger, for off-centre grasps
  pivot_flatness: float = 0.5
  pivot_flat_only: bool = False  # the standing jug is also tipped and lifted hanging: 14 of 40 against 8 with a straight lift
  pivot_at_support: bool = False  # no difference on the frying pan (29-32 of 80 either way)
  pivot_support_band: float = 0.004  # [m]
  # Lever grasp for a flat object taken by a part far from its centre of mass (a pan by its
  # handle): thumb on top and moved ``lever_thumb`` towards the free end, index and middle
  # underneath, as near the centre of mass as the anchor allows, then a straight lift that keeps
  # the object level. Needs a closing policy trained on such pre-grasps (round 6); with it the
  # frying pan was held within 20 degrees of level in 17 of 40 tries, against 0 hanging from the
  # pinch. When the hand cannot get under the part, or the grip does not form, the next attempt
  # uses the tilt-and-hang lift.
  lever_grasp: bool = False
  lever_thumb: float = 0.045  # [m]
  # [deg] turn of the object during the lever lift that ends the attempt and falls back (None: never). Off: on
  # 60 pans it changed nothing (38 held with 30 deg, 36 with 20, 40 without; 26 level each time), because the
  # retry after putting a tilted pan down rarely succeeds.
  lever_tilt_abort: float | None = None
  lever_support: int = 0  # ring (1) and little (2) fingers also placed under the part
  lever_support_spacing: float = 0.021  # [m]
  lever_w_com: float = 16.0  # [1/m] selection cost on the distance to the centre of mass
  pivot_lift: bool = True  # off-centre grasps: tilt the object up about its far edge, then lift
  lift_extra_time: float = 6.0  # [s] beyond ``grasp_time`` for a lift that is still under way
  end_at_lift: bool = False  # leave the grasp loop as soon as the scripted lift is done (instead of at the policy's horizon)
  approach: str = "auto"  # reach direction: auto | top | side (tpg.reach.approach)
  approach_overrides: tuple = ()  # ((ApproachParams field, value), ...)
  reach_overrides: tuple = ()  # ((ReachParams field, value), ...) for experiments
  select_overrides: tuple = ()  # ((SelectParams field, value), ...)
  safety: SafetyConfig = SafetyConfig()  # thresholds of the safety filter (its table_z is set from ``table_z``)
  # Steerable policy v2 (``Pipeline(..., policy_v2=PolicyV2(path))``): the three fingers, in the order of the
  # interface's points (thumb, then two of 2..5), and the grip command in [0.15, 1].
  fingers: tuple = (1, 2, 3)
  grip: float = 0.7
  # None enables v2 palm twists on all arms and legacy joint residuals on xArm only.
  # False disables either kind of residual while retaining the scripted lift.
  arm_residual: bool | None = None
  rb13_fallback: bool = False  # one extra direction search if the tracked grasp becomes inadmissible
  compact_heatmap: str | Path | None = None  # optional offline 11 mm map for otherwise ineligible small objects
  rb13_coherent_lead: bool = False  # preserve arm/torso error direction when limiting the reach reference
  target_gate_m: float = 0.0  # V2 only: require effort and nearby target geometry before lifting (0 disables)
  target_feedback: bool = False  # also filter V2 slot contacts for actor observations and finger guidance
  wrong_contact_s: float = 0.0  # V2: release after sustained effort by two fingers clearly away from the target
  v2_lift_hand: str = "policy"  # hold: freeze at first rise, palm: move contact goals with the measured palm
  v2_support_mm: float | None = None  # support mode only, default lead 2 mm along the upward contact tangent

  def __post_init__(self):
    if self.v2_support_mm is not None:
      support_target_m(self.v2_lift_hand, self.v2_support_mm)



def _clip_reach_lead(q_cmd, q_meas, lead, *, coherent=False):
  """Clip the pre-QP reference. Optionally scale all RB13 arm and torso errors together."""
  if coherent:
    delta = q_cmd[:13] - q_meas[:13]
    excess = np.abs(delta) > lead[:13]
    if excess.any():
      scale = np.min(lead[:13][excess] / np.abs(delta[excess]))
      q_cmd = q_cmd.copy()
      q_cmd[:13] = q_meas[:13] + scale * delta
  # Keep the original hand clip and guard against roundoff on a limiting joint.
  return np.clip(q_cmd, q_meas - lead, q_meas + lead)


class _PassSafety:
  """Stand-in for ``SafetyFilter`` on robots it has no model of (RB-Y1M, simulation only): finite targets, no
  other guard."""

  def __init__(self, log=print):
    self.last_arm = self.last_hand = None
    self.events: dict[str, int] = {}
    log("[safety] no safety model for this robot: targets are only checked for being finite (simulation only)")

  def filter(self, q_arm_cmd, q_hand_cmd, *_args, **_kw):
    qa, qh = np.asarray(q_arm_cmd, float).copy(), np.asarray(q_hand_cmd, float).copy()
    if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(qh))):
      raise SafetyStop("non-finite joint target")
    self.last_arm, self.last_hand = qa, qh
    return qa.copy(), qh.copy()


class Abort(RuntimeError):
  pass


class ReachMiss(Abort):
  """A normal reach failure eligible for another grasp. Faults and stops must bypass both retry paths."""


def _target_surface(mesh):
  """Cover large faces by bisecting their longest edge. No random sampling or convex-hull filling.

  For any point in a triangle of diameter d, a vertex lies within d/sqrt(3) (bound the
  barycentric weighted mean squared distance). Thus a 3 mm cap leaves <1.74 mm sampling error.
  """
  vertices = np.asarray(mesh.vertices, float)
  if not vertices.size or not np.isfinite(vertices).all():
    raise ValueError("target_gate_m requires a nonempty finite target mesh")
  triangles = vertices[np.asarray(mesh.faces, int)]
  added = []
  while len(triangles):
    edges = triangles - triangles[:, [1, 2, 0]]
    squared = np.einsum("ijk,ijk->ij", edges, edges)
    rows = np.flatnonzero(squared.max(axis=1) > .003**2)
    if not len(rows):
      break
    longest = squared[rows].argmax(axis=1)
    a = triangles[rows, longest]
    b = triangles[rows, (longest + 1) % 3]
    c = triangles[rows, (longest + 2) % 3]
    mid = (a + b) * .5
    added.append(mid)
    triangles = np.concatenate((np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)))
  if not added:
    return vertices
  return np.concatenate((vertices, np.unique(np.concatenate(added), axis=0)))


def _wrong_contact_ticks(previous, gaps, gate_m, estimated, effort, threshold):
  """Count sustained off-target load separately per finger. Unknown poses never count."""
  near = gaps <= gate_m
  if not np.isfinite(gaps).all() or (near[0] and near[1:].any()):
    return np.zeros_like(previous)
  # Allow 3 mm beyond the gate for surface discretisation and tracking noise.
  wrong = estimated & np.isfinite(effort) & (effort > threshold) & (gaps > gate_m + .003)
  return np.where(wrong, previous + 1, 0)


class _TargetGap:
  """Distance from measured distal collision samples to the tracked target surface, in finger-slot order."""

  def __init__(self, reach, kin, fingers, mesh):
    from scipy.spatial import cKDTree

    # Reach can add hull bridges across cavities. For this gate only actual mesh samples count.
    surface = _target_surface(mesh)
    self.tree = reach.object_tree if np.array_equal(reach.object_tree.data, surface) else cKDTree(surface)
    self.groups = []
    for finger in fingers:
      group = []
      for link in (3, 4):
        name = f"right_finger{finger}_link{link}"
        body = reach.model.body(name).id
        entries = [(kin.model.body(name).id, pts, radius) for b, pts, radius in reach.hand_points if b == body]
        if not entries:
          raise ValueError(f"target_gate_m requires collision samples for {name}")
        group.extend(entries)
      self.groups.append(group)
    self.kin = kin
    self.data = mujoco.MjData(kin.model)

  def measure(self, qa, qh, pose, age, max_age):
    if (pose is None or age is None or not np.isfinite(age) or not 0 <= age <= max_age
        or np.shape(pose) != (4, 4) or not np.isfinite(pose).all()):
      return np.full(3, np.nan)
    d = self.data
    d.qpos[self.kin.arm_adr] = qa
    d.qpos[self.kin.hand_adr] = qh
    mujoco.mj_kinematics(self.kin.model, d)
    R, t = pose[:3, :3], pose[:3, 3]
    gaps = np.full(3, np.inf)
    for i, group in enumerate(self.groups):
      for body, points, radius in group:
        world = points @ d.xmat[body].reshape(3, 3).T + d.xpos[body]
        # Reach collision samples are inset by their covering sphere radius.
        distance = self.tree.query((world - t) @ R)[0].min() - radius
        gaps[i] = min(gaps[i], distance)
    return gaps


class Pipeline:
  @classmethod
  def from_mesh(cls, backend, mesh, policy_v2: PolicyV2, *, point_base=None, sigma=.05, com=None, anchor_refine=0.,
                cfg: RunConfig | None = None, robot=None, log=print):
    """Build an RB reach and grasp from a mesh, tracked pose and optional point, without sending commands.

    Mesh and optional centre of mass are in the object frame. point_base is
    an absolute point in the robot base frame, in metres, at the current
    backend pose. The anchor then moves with the object. For a rough point,
    anchor_refine in [0, 1] permits geometry_plan to move it by up to
    anchor_refine * sigma / 2. Zero preserves the point. The backend owns
    object dynamics. Supply obstacles via cfg.reach_overrides or set_neighbours.
    """
    from tpg.deploy.geometry_plan import geometry_plan

    cfg = cfg or RunConfig(place=False)
    if arm_kin.robot_name(robot) == "xarm6" or policy_v2 is None:
      raise ValueError("from_mesh requires an RB arm and a V2 policy")
    if cfg.compact_heatmap is not None:
      raise ValueError("from_mesh generates its own contacts")
    if not np.isscalar(sigma) or isinstance(sigma, (bool, str)) or not np.isfinite(sigma) or sigma <= 0:
      raise ValueError("sigma must be a positive distance in metres")
    pose, age = backend.tracked_pose()
    if pose is None or not 0 <= age <= cfg.max_pose_age:
      raise ValueError("a fresh tracked object pose is required")
    pose = np.asarray(pose, float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0., 0., 0., 1.])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(pose[:3, :3]) <= 0):
      raise ValueError("expected a rigid object-to-base transform")
    if isinstance(anchor_refine, bool) or not isinstance(anchor_refine, Real) or not 0 <= anchor_refine <= 1:
      raise ValueError("anchor_refine must be a number between 0 and 1")
    opts = dict(sigma=float(sigma), anchor_refine=float(anchor_refine), approach=cfg.approach,
                reach_overrides=dict(cfg.reach_overrides),
                approach_overrides=dict(cfg.approach_overrides), select_overrides=dict(cfg.select_overrides))
    if point_base is not None:
      point = np.asarray(point_base, float)
      if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("point_base must contain three finite coordinates")
      opts["anchor"] = pose[:3, :3].T @ (point - pose[:3, 3])
    asset = MeshTarget(mesh, com=com)
    plan = geometry_plan(asset, pose, opts)
    cfg = replace(cfg, **{k: tuple(plan[k].items()) for k in
                          ("approach_overrides", "reach_overrides", "select_overrides")})
    pipe = cls(backend, asset, None, cfg, robot=robot, policy_v2=policy_v2, log=log)
    pipe.reach.set_anchor(np.asarray(plan["anchor"]), float(sigma))
    return pipe

  def __init__(self, backend, asset: ObjectAsset | MeshTarget, policy: NumpyPolicy | None, cfg: RunConfig, log=print,
               effort_threshold: float = 0.35, confirm=None, lever_policy: NumpyPolicy | None = None,
               handle_policy: NumpyPolicy | None = None, policy_v2: PolicyV2 | None = None,
               robot: str | None = None, reach=None):
    """``robot``: xarm6 (default, or ``TPG_ROBOT``) | rb7 | rb8 | rb13. The arm vectors the backend reads and
    receives then have that robot's active joints (right arm first, then torso). On the RB only policy v2 is
    supported. ``reach``: a reaching controller with ``ReachController``'s interface for this robot (its ``step``
    returns velocities for the arm's active joints and hand joints 1-12); default ``ReachController``, which follows
    ``TPG_ROBOT`` (so ``robot`` must agree with it)."""
    if cfg.compact_heatmap is not None and reach is not None:
      raise ValueError("compact_heatmap cannot be combined with a supplied reach controller")
    if not np.isfinite(cfg.target_gate_m) or cfg.target_gate_m < 0:
      raise ValueError("target_gate_m must be finite and nonnegative")
    if cfg.target_feedback and (not cfg.target_gate_m or policy_v2 is None):
      raise ValueError("target_feedback requires V2 and positive target_gate_m")
    if not np.isfinite(cfg.wrong_contact_s) or cfg.wrong_contact_s < 0:
      raise ValueError("wrong_contact_s must be finite and nonnegative")
    if cfg.wrong_contact_s and (not cfg.target_gate_m or policy_v2 is None):
      raise ValueError("wrong_contact_s requires V2 and positive target_gate_m")
    self.b, self.cfg, self.log = backend, cfg, log
    self.kin = arm_kin.load(robot)
    self.n_arm = self.kin.n_arm
    if reach is None and self.kin.robot != arm_kin.robot_name():
      # The default ReachController builds its robot from TPG_ROBOT.
      raise ValueError(f"Pipeline(robot={self.kin.robot!r}) but TPG_ROBOT selects {arm_kin.robot_name()!r}; set TPG_ROBOT")
    if not self.kin.is_xarm and policy_v2 is None:
      raise ValueError(f"{self.kin.robot}: only policy v2 is supported (pass policy_v2=PolicyV2(path))")
    self.asset = asset
    self.confirm = confirm  # optional callable(question) -> bool, asked before closing
    s = cfg.speed_scale
    sh = cfg.hand_speed_scale if cfg.hand_speed_scale is not None else s
    base = ReachParams()
    self.reach_params = replace(
      base,
      ground_z=cfg.table_z,
      handoff_pad_max=float(np.radians(cfg.handoff_pad_max_deg)),
      v_const=base.v_const * s,
      arm_vel_max=base.arm_vel_max * s,
      hand_vel_max=base.hand_vel_max * sh,
      posture_speed=base.posture_speed * sh,
    )
    self.reach_params = replace(self.reach_params, **dict(cfg.reach_overrides))
    overrides = dict(cfg.select_overrides)
    if cfg.compact_heatmap is not None:
      from tpg.heatmap.compact import load_compact

      heatmap = load_compact(asset, Path(cfg.compact_heatmap), overrides)
      overrides["wrap_offset"] = heatmap.params.wrap_offset
      self.reach = ReachController(asset, heatmap, self.reach_params)
    else:
      self.reach = reach if reach is not None else ReachController(asset, for_asset(asset), self.reach_params)
    self.reach.select_params = replace(self.reach.select_params, **overrides)
    extra = {} if cfg.lift_height is None else {"lift_height": cfg.lift_height}
    if cfg.lift_speed is not None:
      extra["lift_speed"] = cfg.lift_speed
    extra.update(dict(cfg.grasp_overrides))
    if cfg.freeze_after is not None:
      extra["freeze_after"] = cfg.freeze_after
    if cfg.support_fingers is not None:
      extra["support_fingers"] = cfg.support_fingers
    # v1 core: the xArm's closing policy and the kinematics of its pipeline helpers (none on the RB).
    self.core = GraspCore(GraspParams.from_policy(policy, **extra), policy) if self.kin.is_xarm else None
    self.detector = EffortContactDetector(effort_threshold=effort_threshold)
    # Policy v2 closes and lifts instead of ``self.core`` (no lever, pivot, support or handle variants); the
    # GraspCore above stays for the pipeline's kinematics.
    self.core_v2 = None
    if policy_v2 is not None:
      extra_v2 = {k: v for k, v in extra.items() if k not in ("freeze_after", "support_fingers")}
      self.core_v2 = GraspCoreV2(GraspParams.from_policy(policy_v2, **extra_v2), policy_v2, robot=self.kin,
                                 arm_residual=cfg.arm_residual, v2_lift_hand=cfg.v2_lift_hand,
                                 v2_support_mm=cfg.v2_support_mm)
      self.detector5 = EffortContactDetector(effort_threshold=effort_threshold, n_fingers=5)
    self.q_idle = scene.nominal_hand_pose()[12:]
    self.rows: list[dict] = []
    self.target_points = None  # (3,3) current three-point interface in the base frame, for display
    # The lever grasp closes with its own policy (trained on such pre-grasps) when one is given:
    # that policy is weaker on everything else (pringles from the side 11 of 30 against 37 of 40).
    self._policy, self._lever_policy = policy, lever_policy
    self._handle_policy = handle_policy  # handles of standing objects (the jug), grasped off the centre of mass
    self._lever, self._lever_failed, self._select_default = False, False, None
    self.dt = self.reach_params.dt
    self.safety = (SafetyFilter(replace(cfg.safety, table_z=cfg.table_z), log=log) if self.kin.is_xarm
                   else _PassSafety(log=log))
    # Object-based lift check (centre, lowest point, slip in the palm): mesh in the object frame, palm from the
    # measured joints on this robot's kinematic model.
    self.lift_check = LiftCheck(np.asarray(asset.mesh().vertices), asset.com, up=self.kin.up)
    self._target_gap = None
    if cfg.target_gate_m and self.core_v2 is not None:
      self._target_gap = _TargetGap(self.reach, self.kin, cfg.fingers, asset.mesh())
      self.log(f"[close] V2 target gap gate {cfg.target_gate_m * 1000:g} mm, {self._target_gap.tree.n} surface samples")
    self._kin_data = mujoco.MjData(self.kin.model)
    self._palm_site = self.kin.model.site(rw.PALM_SITE).id
    self._lift_ref = None  # (object pose, palm position, palm rotation) when the current attempt's lift began

  # -- helpers -----------------------------------------------------------------------------------
  def _send(self, phase: str, q_arm_cmd, q_hand_cmd, **extra):
    """Pass the targets through the safety filter, send them and wait for the next tick.
    Returns the targets that were actually sent; callers continue from those."""
    fault = self.b.fault()
    if fault:
      raise Abort(f"backend fault: {fault}")
    q_arm, q_hand, hand_effort = self.b.read()
    effort = self.b.arm_effort() if hasattr(self.b, "arm_effort") else None
    try:
      q_arm_cmd, q_hand_cmd = self.safety.filter(
        q_arm_cmd, q_hand_cmd, q_arm, q_hand, effort, hand_effort,
        expect_contact=phase in ("close", "lift", "hold", "lower", "open"),
      )
    except SafetyStop as exc:
      raise Abort(f"safety stop: {exc}") from exc
    self.b.command(q_arm_cmd, q_hand_cmd)
    self.rows.append(dict(phase=phase, q_arm_cmd=q_arm_cmd.copy(), q_hand_cmd=q_hand_cmd.copy(), q_arm=q_arm,
                          q_hand=q_hand, hand_effort=np.asarray(hand_effort, float).copy(),
                          arm_effort=np.full(self.n_arm, np.nan) if effort is None else np.asarray(effort, float).copy(), **extra))
    self.b.wait_tick()
    return q_arm_cmd, q_hand_cmd

  def _tx(self, phase: str, q_arm_cmd, q_hand_cmd, **extra):
    """``_send`` and the targets that were actually sent (also when ``_send`` has been wrapped
    by a recorder that returns nothing)."""
    if phase == "lift" and self._lift_ref is None:  # the lift begins: reference for the slip in the palm
      T, _age = self.b.tracked_pose()
      if T is not None:
        q_arm, q_hand, _ = self.b.read()
        self._lift_ref = (T.copy(), *self._palm_pose(q_arm, q_hand))
    self._send(phase, q_arm_cmd, q_hand_cmd, **extra)
    return self.safety.last_arm.copy(), self.safety.last_hand.copy()

  def _palm_z_move(self, q_arm, q_hand, vz: float) -> np.ndarray:
    """Arm joint velocity (all active joints) for a vertical palm motion with fixed orientation."""
    c = self.core if self.core is not None else self.core_v2
    c._forward(q_arm, q_hand)
    jacp, jacr = np.zeros((3, c.model.nv)), np.zeros((3, c.model.nv))
    mujoco.mj_jac(c.model, c.data, jacp, jacr, c.palm_pos(), c.palm_body)
    J = np.vstack([jacp[:, c.arm_dofs], jacr[:, c.arm_dofs]])
    return _dls(J, np.concatenate([vz * self.kin.up, np.zeros(3)]), 0.01)

  def _contacts(self, q_hand, effort) -> np.ndarray:
    est = self.detector.update(q_hand[:12], effort[:12], self.dt)
    if self.cfg.contact == "true":
      return self.b.contacts()
    return est

  # -- phases ------------------------------------------------------------------------------------
  def run(self) -> dict:
    cfg = self.cfg
    result = dict(outcome="aborted", reason="")
    try:
      attempts = cfg.grasp_attempts if cfg.stop_after == "lift" else 1
      for attempt in range(attempts):
        try:
          target = self._reach()
        except ReachMiss as exc:
          if cfg.recover and attempt + 1 < attempts:
            self.log(f"[recover] attempt {attempt + 1}: {exc}; reaching again for another grasp")
            result["recoveries"] = result.get("recoveries", 0) + 1
            continue
          if not (self._lever and attempt + 1 < attempts):
            raise
          self.log(f"[reach] lever grasp not reached ({exc}); falling back to the hanging lift")
          self._lever_failed = True
          continue
        result.update(outcome="reached", target_width=target.width, target_score=target.score, attempts=attempt + 1)
        if cfg.stop_after != "reach" and self.confirm is not None and not self.confirm("close the fingers now?"):
          raise Abort("stopped by the operator before closing")
        if cfg.stop_after == "reach":
          break
        self._last_attempt = attempt + 1 == attempts  # nothing left to try: lift whatever the grip
        self._lift_ref = None
        self._close_reason = None
        lifted = self._grasp(target, allow_lift=cfg.stop_after == "lift")
        result["outcome"] = "lifted" if lifted else ("closed" if cfg.stop_after == "close" else "no_lift")
        if self._close_reason and self._last_attempt:
          result["reason"] = self._close_reason
        lift = self.lift_measure() if lifted else None
        if lift is not None:
          result["lift"], result["held"] = lift.as_dict(), lift.held(cfg.drop_rise)
          self.log(f"[lift] object rise: centre {1e3 * lift.centre:.0f} mm, lowest point {1e3 * lift.lowest:.0f} mm, "
                   f"origin {1e3 * lift.origin:.0f} mm; slip in the palm {1e3 * lift.slip:.0f} mm, "
                   f"turn in the palm {lift.palm_turn:.0f} deg" + ("  (origin overstates the lift: turned)" if lift.turn_inflated() else ""))
        if lift is not None and cfg.recover and attempt + 1 < attempts and cfg.stop_after == "lift":
          if not lift.held(cfg.drop_rise):
            self.log(f"[recover] attempt {attempt + 1}: object not up (centre {1e3 * lift.centre:.0f} mm, lowest point "
                     f"{1e3 * lift.lowest:.0f} mm); releasing and trying another grasp")
            result["recoveries"] = result.get("recoveries", 0) + 1
            result["outcome"] = "dropped"
            self._release(lower=False)
            self.reach.exclude(target.index, radius=cfg.retry_exclude)
            continue
        if cfg.stop_after == "close" or not lifted:
          self._release(lower=False)
          if cfg.stop_after == "lift" and attempt + 1 < attempts:
            # The fingers did not all find the object: open, and reach again for another grasp.
            self.log(f"[close] attempt {attempt + 1} did not reach the lift stage; trying again")
            self._lever_failed = self._lever_failed or self._lever
            self.reach.exclude(target.index, radius=cfg.retry_exclude)
            continue
        elif cfg.place:
          self._release(lower=True)
        break
    except Abort as exc:
      result["reason"] = str(exc)
      self.log(f"[abort] {exc}")
    except KeyboardInterrupt:
      result["reason"] = "interrupted"
      self.log("[abort] interrupted; holding the last targets")
    return result

  def _palm_pose(self, q_arm, q_hand) -> tuple[np.ndarray, np.ndarray]:
    """Palm site position and rotation from measured joints (this robot's model frame = the tracker's frame)."""
    d = self._kin_data
    d.qpos[self.kin.arm_adr] = q_arm
    d.qpos[self.kin.hand_adr] = q_hand
    mujoco.mj_kinematics(self.kin.model, d)
    return d.site_xpos[self._palm_site].copy(), d.site_xmat[self._palm_site].reshape(3, 3).copy()

  def lift_measure(self) -> LiftMeasure | None:
    """Object rise since the handoff (centre, lowest point, origin), slip and turn in the palm since the lift began."""
    T, _age = self.b.tracked_pose()
    T0 = getattr(self, "_T_handoff", None)
    if T is None or T0 is None:
      return None
    q_arm, q_hand, _ = self.b.read()
    return self.lift_check.measure(T0, T, self._lift_ref, self._palm_pose(q_arm, q_hand))

  def _target_rise(self, target) -> float | None:
    """Rise of the grasp point (the three targets' centroid, carried with the tracked object) since the handoff.
    Diagnostic only: an object turning in the hand raises it without leaving the support (use ``lift_measure``)."""
    T, _age = self.b.tracked_pose()
    T0 = getattr(self, "_T_handoff", None)
    if T is None or T0 is None:
      return None
    p_obj = T0[:3, :3].T @ (np.asarray(target.points, float).mean(axis=0) - T0[:3, 3])
    return float((T[:3, :3] @ p_obj + T[:3, 3])[2] - (T0[:3, :3] @ p_obj + T0[:3, 3])[2])

  def _reach(self):
    supervisor = for_backend(self.b)
    if supervisor is None:
      return self._reach_loop(None)
    supervisor.begin("reach")
    try:
      target = self._reach_loop(supervisor)
    except BaseException:
      supervisor.end("cancelled" if supervisor.cancelled else "invalidated")
      raise
    finally:
      if self.reach.via_offset is not None:
        self.reach.set_via_offset(None)
    supervisor.end("reached")
    return target

  def _retry_direction(self, T, q, approach):
    """Re-evaluate the same mesh candidates for the current pose. Keep all
    exclusions, access, score and support constraints, and any forced mode.
    """
    ctrl = self.reach
    for elevation in (approach.side_elevation, np.pi / 4):
      params = replace(approach, n_side=2 * approach.n_side, side_elevation=elevation)
      mode = choose_reach_direction(ctrl, self.asset, T, q, force=self.cfg.approach,
                                    base_select=self._select_default, params=params)
      if mode is not None:
        self.log(f"[reach] new approach after target loss: {mode}")
        return mode
    return None

  def _reach_loop(self, supervisor):
    cfg, ctrl, dt = self.cfg, self.reach, self.dt
    q_arm, q_hand, _ = self.b.read()
    q_cmd = np.concatenate([q_arm, q_hand[:12]])
    ctrl.reset()
    T_last, reselects, target = None, 0, None
    fallback = cfg.rb13_fallback and self.kin.robot == "rb13"
    lost_at = None
    history: list[tuple[float, np.ndarray]] = []  # (capture time, object position) per tracker message
    clock = 0.0
    na = self.n_arm
    arm_lead = np.array([cfg.torso_reach_lead if j.startswith("torso_") else cfg.arm_reach_lead for j in self.kin.arm_joints])
    lead = np.concatenate([arm_lead, np.full(12, cfg.hand_reach_lead)])
    coherent = cfg.rb13_coherent_lead and self.kin.robot == "rb13"
    if coherent:
      if na != 13 or not np.all(np.isfinite(arm_lead) & (arm_lead >= 0.)):
        raise ValueError("RB13 coherent lead requires 13 finite nonnegative arm and torso limits")
      self.log("[reach] RB13 coherent lead enabled for right arm and torso")
    best_err, since_best = np.inf, 0.0  # progress of the largest fingertip error (stuck-far detection)
    for k in range(int(cfg.reach_timeout / dt)):
      clock = k * dt
      q_arm, q_hand, effort = self.b.read()
      T, age = self.b.tracked_pose()
      if T is not None and age <= cfg.max_pose_age:
        stamp = clock - age
        if not history or stamp > history[-1][0] + 2e-3:  # a new tracker message
          history.append((stamp, T[:3, 3].copy()))
        history = [h for h in history if h[0] >= stamp - 2.0 * cfg.still_time]
        if T_last is None:
          # Reach direction, chosen once for this object pose and then fixed in the object frame:
          # from above, or from the side facing the robot for tall objects and handles.
          if self._select_default is None:
            self._select_default = getattr(ctrl, "_base_select", None) or ctrl.select_params
          approach = replace(ApproachParams(), **dict(cfg.approach_overrides))
          anchored = getattr(ctrl, "anchor_object", None) is not None
          self._lever, mode = False, None
          if cfg.lever_grasp and not self._lever_failed and anchored and self._lever_applies(T):
            ctrl.anchor_w_com = cfg.lever_w_com
            lever_select = replace(self._select_default, thumb_lever=cfg.lever_thumb, w_thumb_top=0.5, w_outward=-3.0,
                                   outward_flip_from=None)
            mode = choose_reach_direction(ctrl, self.asset, T, q_cmd, force="side", base_select=lever_select,
                                          params=replace(approach, w_vertical_flat=-1.0))
            self._lever = mode is not None
          if mode is None:
            ctrl.anchor_w_com = ctrl.p.anchor_w_com if anchored else 0.0
            mode = choose_reach_direction(ctrl, self.asset, T, q_cmd, force=cfg.approach, base_select=self._select_default,
                                          params=approach)
          if mode is None and fallback:
            mode = self._retry_direction(T, q_cmd, approach)
            fallback = False
          if mode is None:
            raise ReachMiss("no admissible grasp target for this object pose")
          if self._lever:
            self.log("[reach] lever grasp: thumb on top, fingers underneath")
          self.log(f"[reach] approach: {mode}")
        T_last = T
      if T_last is None:
        self._send("wait", q_cmd[:na], np.concatenate([q_cmd[na:], self.q_idle]), tip_error=np.full(3, np.nan))
        continue
      q_meas = np.concatenate([q_arm, q_hand[:12]])
      q_cmd = _clip_reach_lead(q_cmd, q_meas, lead, coherent=coherent)
      fresh = T is not None and age <= cfg.max_pose_age
      recent = [h for h in history if h[0] >= history[-1][0] - cfg.still_time] if history else []
      covered = bool(history) and history[-1][0] - history[0][0] >= 0.8 * cfg.still_time
      still = covered and all(np.linalg.norm(h[1] - history[-1][1]) < cfg.still_tol for h in recent)
      if lost_at is None:
        qdot, st = ctrl.step(q_cmd, T_last)
        if (fallback and fresh and not self._lever and not (supervisor and supervisor.active)
            and len(qdot) == na + 12 and st.target is None):
          lost_at = clock
          fallback = False
      if lost_at is not None:
        # Avoid chasing a moving or falling object. Hold within the same reach
        # budget and only try a new direction after a fresh, still interval.
        if clock - lost_at > max(1., 3 * cfg.still_time):
          raise ReachMiss("no admissible grasp target: object did not settle")
        if not fresh or not still:
          sent_arm, sent_hand = self._tx("wait", q_cmd[:na], np.concatenate([q_cmd[na:], self.q_idle]),
                                          tip_error=np.full(3, np.nan))
          q_cmd = np.concatenate([sent_arm, sent_hand[:12]])
          continue
        if self._retry_direction(T_last, q_cmd, approach) is None:
          raise ReachMiss("no admissible grasp target for this object pose")
        # Preserve the slew reference on an immediate replan. A held
        # command has zero velocity, matching the reset state.
        previous = ctrl._qdot_prev.copy() if clock == lost_at else None
        ctrl.reset()
        if previous is not None:
          ctrl._qdot_prev = previous
        if supervisor:
          supervisor.invalidate("reselect")
          supervisor.reference = None
        best_err, since_best, lost_at = np.inf, 0., None
        qdot, st = ctrl.step(q_cmd, T_last)
      if len(qdot) != na + 12:
        raise Abort(f"reach controller returned {len(qdot)} joint velocities; {self.kin.robot} needs {na} arm + 12 hand")
      if st.target is None:
        raise ReachMiss("no admissible grasp target for this object pose")
      target = st.target
      self.target_points = target.points.copy()
      # Converged and only waiting (for the object to be still): hold, rather than let the arm's
      # free directions keep drifting (the wrist wound to 320 degrees while waiting on the robot).
      if fresh and not st.converged:
        q_cmd = q_cmd + qdot * dt
      sent_arm, sent_hand = self._tx("reach", q_cmd[:na], np.concatenate([q_cmd[na:], self.q_idle]),
                                       tip_error=st.tip_error.copy(), T_object=T_last.copy(), pose_age=age)
      q_cmd = np.concatenate([sent_arm, sent_hand[:12]])
      # Last retry timed out within 2 cm (usually a fingertip pad turned too far from its contact
      # normal): close from here rather than give up.
      near_miss = st.reselect and reselects >= 2 and st.tip_error.max() < 0.02
      if (st.handoff or near_miss) and fresh and still and not (supervisor and supervisor.active):
        self.log(f"[reach] handoff after {k * dt:.2f} s, tip error {np.round(1e3 * st.tip_error, 1)} mm, "
                 f"grasp width {1e3 * target.width:.0f} mm, contacts (base) {np.round(target.points, 3).tolist()}")
        self._handoff_q = (q_cmd[:na].copy(), np.concatenate([q_cmd[na:], self.q_idle]))
        self._T_handoff = T_last.copy()
        return target
      # Stuck far from the targets (a local minimum against an obstacle, e.g. the hand on a bin's rim above a target
      # beside the wall): the fine-adjustment timeout never starts there, so treat no progress as a timeout.
      e_max = float(st.tip_error.max())
      if e_max < best_err - 0.005:
        best_err, since_best = e_max, 0.0
      else:
        since_best += dt
      stuck_far = cfg.reach_stuck_time > 0 and since_best > cfg.reach_stuck_time and e_max > 0.05
      if supervisor and not (stuck_far or st.reselect):
        supervisor.reach_tick(clock, ctrl, q_cmd, T_last, st, fresh)
        if supervisor.cancelled:
          raise Abort("reach cancelled by supervisor")
      if stuck_far:
        self.log(f"[reach] no progress for {cfg.reach_stuck_time:.1f} s, {1e3 * e_max:.0f} mm from the targets; "
                 f"tightest: {ctrl.tightest_rows() if hasattr(ctrl, 'tightest_rows') else ''}")
        best_err, since_best = np.inf, 0.0
        ctrl.exclude(target.index)  # this target is not reachable from here: never come back to it
        st = replace(st, reselect=True)
      if st.reselect:
        if supervisor:
          supervisor.invalidate("reselect")
          supervisor.reference = None
        reselects += 1
        if reselects > 2:
          raise ReachMiss(f"reach did not converge (tip error {np.round(1e3 * st.tip_error, 1)} mm)")
        # Second failure on the same target: rule it out, and stop insisting on the hand
        # orientation that keeps the ring and little fingers on the free side.
        self.log(f"[reach] fine adjustment timed out (tip error {np.round(1e3 * st.tip_error, 0)} mm); reselecting")
        if reselects == 2 and st.tip_error.max() > 0.03:  # the first retry keeps the target: often it was only slow
          ctrl.exclude(target.index)
          ctrl.select_params = replace(ctrl.select_params, w_outward=0.0)
        ctrl.reset()
    raise ReachMiss("reach timed out")

  def _hanging_lift_height(self, points: np.ndarray, q_arm, q_hand) -> float:
    """Lift height for this grasp. 0.20 m as trained, more when the grasp is far from the centre
    of mass (a handle): three fingertips cannot hold such an object level, it turns in the pinch
    and hangs below it, and the pan's far rim was still on the table after 0.20 m. The lift
    then clears the farthest point of the object, within the workspace."""
    base = GraspParams().lift_height
    T = getattr(self, "_T_handoff", None)
    if T is None:
      return base
    centre = points.mean(axis=0)
    com = T[:3, :3] @ self.asset.com + T[:3, 3]
    if np.linalg.norm((com - centre)[:2]) < self.cfg.hang_offset:
      return base
    verts = np.asarray(self.asset.mesh().vertices) @ T[:3, :3].T + T[:3, 3]
    far = float(np.linalg.norm(verts - centre, axis=1).max())
    self.core._forward(q_arm, q_hand)
    room = self.cfg.table_z + self.cfg.lift_palm_z_max - float(self.core.palm_pos()[2])
    height = float(np.clip(far + self.cfg.hang_clearance - (centre[2] - self.cfg.table_z), base, max(room, base)))
    self.log(f"[close] off-centre grasp: lift height {height:.2f} m")
    return height

  def _standing_handle(self, points: np.ndarray) -> bool:
    """A grasp off the centre of mass of an object that is not flat (the standing jug's handle)."""
    T = getattr(self, "_T_handoff", None)
    if T is None:
      return False
    com = T[:3, :3] @ self.asset.com + T[:3, 3]
    return bool(np.linalg.norm((com - points.mean(axis=0))[:2]) >= self.cfg.hang_offset and not self._flat(points))

  def _lever_applies(self, T: np.ndarray) -> bool:
    """A flat object anchored far from its centre of mass."""
    anchor = T[:3, :3] @ self.reach.anchor_object + T[:3, 3]
    com = T[:3, :3] @ self.asset.com + T[:3, 3]
    if np.linalg.norm((anchor - com)[:2]) < self.cfg.hang_offset:
      return False
    self._T_handoff = T
    return self._flat(anchor[None, :])

  def _flat(self, points: np.ndarray) -> bool:
    """Whether the object lies low enough to be tilted up about its far edge: its height is under
    half its extent beyond the grasp (a pan; not a standing jug, which the tilt pushes over)."""
    T = self._T_handoff
    verts = np.asarray(self.asset.mesh().vertices) @ T[:3, :3].T + T[:3, 3]
    centre = points.mean(axis=0)
    reach = float(np.linalg.norm((verts - centre)[:, :2], axis=1).max())
    return float(np.ptp(verts[:, 2])) < self.cfg.pivot_flatness * reach

  def _pivot(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pivot line for tilt-then-lift: on the table, at the far end of the object as seen from the
    grasp through the centre of mass, horizontal and perpendicular to that direction."""
    T = self._T_handoff
    centre = points.mean(axis=0)
    d = (T[:3, :3] @ self.asset.com + T[:3, 3] - centre) * np.array([1.0, 1.0, 0.0])
    d /= np.linalg.norm(d)
    verts = np.asarray(self.asset.mesh().vertices) @ T[:3, :3].T + T[:3, 3]
    if self.cfg.pivot_at_support:  # far end of what rests on the table, where the object starts to turn
      verts = verts[verts[:, 2] < verts[:, 2].min() + self.cfg.pivot_support_band]
    reach = float(((verts - centre) @ d).max())
    point = centre + reach * d
    point[2] = self.cfg.table_z
    return point, np.cross([0.0, 0.0, 1.0], d)

  def _grasp(self, target, allow_lift: bool) -> bool:
    if self.core_v2 is not None:
      return self._grasp_v2(target, allow_lift)
    cfg, core, dt = self.cfg, self.core, self.dt
    q_arm_cmd, q_hand_cmd = self._handoff_q
    core.policy = self._lever_policy if (self._lever and self._lever_policy is not None) else self._policy
    if not self._lever and self._handle_policy is not None and self._standing_handle(np.asarray(target.points, float)):
      core.policy = self._handle_policy
    core.reset(q_arm_cmd, q_hand_cmd, target.points, target.normals)
    strict, checked = False, False
    if self._lever and cfg.lever_support > 0:
      # Ring and little finger under the part as well, beyond the middle finger towards the centre of mass.
      T = self._T_handoff
      pts = np.asarray(target.points, float)
      toward = (T[:3, :3] @ self.asset.com + T[:3, 3] - pts[1:].mean(axis=0)) * np.array([1.0, 1.0, 0.0])
      toward /= np.linalg.norm(toward)
      near = pts[1] if (pts[1] - pts[2]) @ toward > 0 else pts[2]
      core.set_support([near + (k + 1) * cfg.lever_support_spacing * toward for k in range(int(cfg.lever_support))], target.normals[1])
    elif core.policy is not None and core.policy.n_support > 0:
      # A policy trained with TPG_SUPPORT_ACT drives the ring and little fingers to support contacts placed as in training.
      T = self._T_handoff
      core.set_support(core.support_from_com(T[:3, :3] @ self.asset.com + T[:3, 3]), target.normals[1])
    qa, qh = q_arm_cmd.copy(), q_hand_cmd.copy()
    if cfg.lift_height is None and not self._lever:
      core.p = replace(core.p, lift_height=self._hanging_lift_height(np.asarray(target.points, float), q_arm_cmd, q_hand_cmd))
      off_centre = core.p.lift_height > GraspParams().lift_height
      flat = off_centre and self._flat(np.asarray(target.points, float))
      # Three firm contacts are asked for on flat objects only (the pan); the jug's handle is
      # usually held by two fingers, and waiting for the third cost it most of its lifts.
      strict = flat and cfg.off_centre_three_contacts and not getattr(self, "_last_attempt", False)
      if strict:
        # Far from the centre of mass two fingers are not enough (frying pan handle: 0 of 16 lifts
        # that started on the two-contact timeout held, 32 of 47 with three contacts).
        core.p = replace(core.p, two_contact_timeout=float("inf"))
      if cfg.pivot_lift and off_centre and (flat or not cfg.pivot_flat_only):
        pivot = self._pivot(np.asarray(target.points, float))
        core.set_pivot(*pivot)
        self.log(f"[close] tilt-then-lift about {np.round(pivot[0], 3)}")
    self.target_points = np.asarray(target.points, float).copy()
    self.detector.reset()
    horizon = cfg.grasp_time if allow_lift else cfg.close_time
    k = -1
    while True:
      k += 1
      # The policy's horizon, extended while a longer lift (a hanging or tilted object) is under way.
      if k >= int(horizon / dt) and not (allow_lift and core.stage == 1 and not core.lift_done() and k < int((horizon + cfg.lift_extra_time) / dt)):
        break
      if cfg.end_at_lift and allow_lift and core.stage == 1 and core.lift_done():
        break
      q_arm, q_hand, effort = self.b.read()
      contact = self._contacts(q_hand, effort)
      stage_before = core.stage
      if strict and not checked and core.stage == 1 and core.lift_time + dt >= core.p.lift_delay:
        # Last look before the arm moves: every finger must still press on the object. On the
        # frying pan handle, lifts with the weakest finger's effort below 0.5 held 2 of 26 times,
        # the others 33 of 46.
        checked = True
        grip = np.asarray(self.detector.effort, float)
        if float(grip.min()) < cfg.lift_gate_effort:
          self.log(f"[close] weak grip before the lift (finger effort {np.round(grip, 2)}); not lifting")
          self._grasp_q = (qa, qh)
          return False
      qa, qh = core.step(q_arm, q_hand, contact, allow_lift=allow_lift)
      if stage_before == 0 and core.stage == 1:
        self.log(f"[close] lift stage after {k * dt:.2f} s, contacts thumb/index/middle = {contact.astype(int)}")
      qa, qh = self._tx("lift" if core.stage == 1 else "close", qa, qh, contact=contact.copy(),
                          effort=self.detector.effort.copy(), stage=core.stage)
      core.q_arm_target, core.q_hand_target = qa.copy(), qh.copy()
      if self._lever and core.lifting() and cfg.lever_tilt_abort is not None and not getattr(self, "_last_attempt", False):
        # The lever grasp is meant to keep the object level. Once it has clearly turned in the
        # hand it will hang or fall (16 of the 20 failures on 60 pans): put it back down and let
        # the next attempt use the tilt-and-hang lift instead.
        T_now, age = self.b.tracked_pose()
        if T_now is not None and age <= cfg.max_pose_age:
          turn = T_now[:3, :3] @ self._T_handoff[:3, :3].T
          tilt = float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))
          if tilt > cfg.lever_tilt_abort:
            self.log(f"[lift] the object has turned {tilt:.0f} deg in the lever grasp; putting it down to try the hanging lift")
            self._grasp_q = (qa, qh)
            self._rise = float(core.palm_pos()[2] - core.lift_palm_z0)
            self._release(lower=True)
            return False
    self._grasp_q = (qa, qh)
    if not allow_lift:
      self.log(f"[close] done, contacts thumb/index/middle = {core.contact.astype(int)}")
      return False
    if core.stage == 0:
      self.log(f"[close] never reached the lift stage (contacts {core.contact.astype(int)})")
      return False
    self._rise = float(core.palm_pos()[2] - core.lift_palm_z0)
    self.log(f"[lift] palm rose {1e3 * self._rise:.0f} mm; holding {cfg.hold_time:.1f} s")
    for _ in range(int(cfg.hold_time / dt)):
      _, q_hand, _ = self.b.read()
      qh = qh.copy()
      qh[:12] = core.grip_hold(q_hand[:12])  # keeps the grip force while holding
      _, qh = self._tx("hold", qa, qh)
    return True

  def _grasp_v2(self, target, allow_lift: bool) -> bool:
    """Close and lift with policy v2 (``cfg.fingers``, ``cfg.grip``); then hold with the finger targets frozen."""
    cfg, core, dt = self.cfg, self.core_v2, self.dt
    q_arm_cmd, q_hand_cmd = self._handoff_q
    core.reset(q_arm_cmd, q_hand_cmd, target.points, target.normals, fingers=cfg.fingers, grip=cfg.grip)
    slots = np.array(core.fingers) - 1
    qa, qh = q_arm_cmd.copy(), q_hand_cmd.copy()
    self.target_points = np.asarray(target.points, float).copy()
    self.detector5.reset()
    wrong_ticks = np.zeros(3, dtype=int) if allow_lift and cfg.wrong_contact_s else None
    horizon = cfg.grasp_time if allow_lift else cfg.close_time
    # Optional simulation gate. Keep the actor history and last commands intact
    # across decisions, including the instant at which contact enables lifting.
    lift_gate = getattr(self, "lift_gate", None)
    for _k in range(int(horizon / dt)):
      if cfg.end_at_lift and allow_lift and core.lift_done():
        if lift_gate is None or not lift_gate():
          break
      q_arm, q_hand, effort = self.b.read()
      est = self.detector5.update(q_hand, effort, dt)
      contact5 = self.b.contacts5() if cfg.contact == "true" else est
      stage_before = core.stage
      trace, gate = {}, {}
      feedback = contact5
      if self._target_gap is not None:
        T, age = self.b.tracked_pose()
        gaps = self._target_gap.measure(q_arm, q_hand, T, age, cfg.max_pose_age)
        qualified = est[slots] & (gaps <= cfg.target_gate_m)
        gate["lift_contact_slots"] = qualified
        if cfg.target_feedback:
          feedback = contact5.copy()
          feedback[slots] = qualified
        trace["target_gap_m"] = gaps
        trace["T_object"] = T.copy() if np.shape(T) == (4, 4) else np.full((4, 4), np.nan)
      qa, qh = core.step(q_arm, q_hand, feedback, effort, allow_lift=allow_lift, **gate)
      if cfg.target_feedback:
        # The reset observation and guidance use zero contacts on the first step.
        trace["target_contact"] = core.contact.copy()
      if stage_before == 0 and core.stage == 1:
        self.log(f"[close] lift stage after {_k * dt:.2f} s, contacts of fingers {cfg.fingers} = {contact5[slots].astype(int)}")
      qa, qh = self._tx("lift" if core.stage == 1 else "close", qa, qh, contact=contact5[slots].copy(),
                        effort=self.detector5.effort[slots].copy(), stage=core.stage, **trace)
      core.q_arm_target, core.q_hand_target = qa.copy(), qh.copy()
      if wrong_ticks is not None and core.stage == 0:
        wrong_ticks = _wrong_contact_ticks(wrong_ticks, gaps, cfg.target_gate_m, est[slots],
                                           self.detector5.effort[slots], self.detector5.effort_threshold)
        if np.count_nonzero(wrong_ticks * dt >= cfg.wrong_contact_s) >= 2:
          self._close_reason = "wrong_contact"
          self.rows[-1]["close_reason"] = self._close_reason
          self.log(f"[close] wrong_contact: sustained off-target load for {cfg.wrong_contact_s:g} s, "
                   f"gaps {np.round(gaps * 1000, 1)} mm; releasing")
          self._grasp_q = (qa, qh)
          return False
    else:
      if lift_gate is not None and allow_lift and core.stage == 1:
        lift_gate(exhausted=True)
    self._grasp_q = (qa, qh)
    if not allow_lift:
      self.log(f"[close] done, contacts of fingers {cfg.fingers} = {core.contact.astype(int)}")
      return False
    if core.stage == 0:
      self.log(f"[close] never reached the lift stage (contacts {core.contact.astype(int)})")
      return False
    self._rise = core.rise()
    self.log(f"[lift] palm rose {1e3 * self._rise:.0f} mm; holding {cfg.hold_time:.1f} s")
    for _ in range(int(cfg.hold_time / dt)):
      _, qh = self._tx("hold", qa, qh)
    return True

  def _release(self, lower: bool) -> None:
    """Optionally lower the object back, then open to the handoff posture and retreat upwards."""
    cfg, dt = self.cfg, self.dt
    qa, qh = (x.copy() for x in self._grasp_q)
    if lower:
      distance = max(self._rise - 0.003, 0.0)
      for _ in range(int(distance / cfg.place_speed / dt)):
        qa = qa + self._palm_z_move(qa, qh, -cfg.place_speed) * dt
        qa, _ = self._tx("lower", qa, qh)
    open_pose = self._handoff_q[1]
    start = qh.copy()
    for i in range(int(1.5 / dt)):
      s = 0.5 * (1.0 - np.cos(np.pi * (i + 1) / int(1.5 / dt)))
      self._send("open", qa, start + s * (open_pose - start))
    for _ in range(int(cfg.retreat / cfg.place_speed / dt)):
      qa = qa + self._palm_z_move(qa, open_pose, cfg.place_speed) * dt
      qa, _ = self._tx("retreat", qa, open_pose)

  # -- log ---------------------------------------------------------------------------------------
  def log_arrays(self) -> dict:
    out = {"phase": np.array([r["phase"] for r in self.rows])}
    n = len(self.rows)
    extra = ()
    if self._target_gap is not None:
      extra = (("target_gap_m", (3,)),)
      if self.cfg.target_feedback:
        extra += (("target_contact", (3,)),)
    for key, shape in (("q_arm_cmd", (self.n_arm,)), ("q_hand_cmd", (20,)), ("q_arm", (self.n_arm,)), ("q_hand", (20,)),
                       ("tip_error", (3,)), ("contact", (3,)), ("effort", (3,)), ("T_object", (4, 4)),
                       ("hand_effort", (20,)), ("arm_effort", (self.n_arm,)), *extra):
      arr = np.full((n, *shape), np.nan)
      for i, r in enumerate(self.rows):
        if key in r:
          arr[i] = r[key]
      out[key] = arr
    return out
