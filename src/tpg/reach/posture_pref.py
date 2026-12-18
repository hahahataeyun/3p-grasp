"""Interpretable posture preferences for the RB carry QP (opt-in; off: the controller is unchanged).

An agent chooses posture preferences as a JSON object (``TPG_POSTURE_JSON``: the object itself or a path to a
file holding it)::

    {"elbow_above_shoulder_cm": 18, "shoulder_drop_cm": 2, "scope": "transport_only"}

* ``elbow_above_shoulder_cm`` (0-40, or null = no preference): how far the right elbow may rise above the right
  shoulder (heights of the elbow and shoulder joint centres, world z). Above it, the QP is asked to bring the elbow
  down relative to the shoulder. Reference: the RB13 front-row demo (stack_t22) carried with the elbow up to ~24 cm
  above the shoulder.
* ``shoulder_drop_cm`` (0-12, or null): how far the right shoulder should come down, relative to its height when the
  hook is switched on (the carry leaving the tote), i.e. how much the robot leans in / bends its torso.
* ``wrist_flex_deg`` (0-110 degrees, or null): bias commanded right_arm_5 towards the symmetric
  comfort band. The projected correction request saturates at 0.08 rad/s by default,
  with weight rising to four times w_damp over 10 degrees outside the band.
  Wrist alone keeps the original torso damping. Incompatible with natural mode.
* ``wrist_return_deg_s`` (0.1-15, requires wrist_flex_deg): maximum requested redundant
  wrist correction, before joint and collision constraints.
* ``torso_roll_deg`` (0-30, or null): preferred absolute torso_4 angle. Uses a projected
  correction independently of shoulder drop. Incompatible with natural mode.
* ``natural`` (optional boolean): project preferences onto the palm twist Jacobian's null space.
  Also favour less wrist flexion, less lateral torso tilt, joint-limit clearance and continuous
  redundant velocity. The primary goal and all constraints stay in the original QP.
* ``torso_roll_weight`` (optional with natural mode): strength of the preference for keeping
  torso_4 within 10 degrees in units of the QP damping, 0 to 120. Default 15.
* ``scope`` (optional): ``"carry_and_place"`` (default) or ``"transport_only"``, see ``SCOPES``.

The height preferences are soft: they enter the QP as weighted velocity terms below the hand's goal and every constraint (collision
distances, joint limits and speeds stay hard), ramp in over ``RAMP_S`` and push at most ``V_MAX``. Internally, while a height
preference or natural mode is active, the torso's posture damping (``CarryParams.torso_posture_weight``, 16; not the torso yaw) is
lowered to 3 (8 for natural mode) so that the torso can take part. Example for free transport::

    {"natural": true, "elbow_above_shoulder_cm": 14, "shoulder_drop_cm": 2, "scope": "transport_only"}
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

KEYS = {"elbow_above_shoulder_cm": (0.0, 40.0), "shoulder_drop_cm": (0.0, 12.0)}
# Where the preferences apply ("scope"): "carry_and_place" (default): from the carry leaving the tote through setting
# down, letting go and pulling the hand out; "transport_only": only the free transport from above the tote to the
# shelf approach point (off again, the controller as before, before the hand nears the shelf).
SCOPES = ("carry_and_place", "transport_only")
SHOULDER_BODY, ELBOW_BODY = "link_right_arm_1", "link_right_arm_3"
W_ELBOW, W_SHOULDER = 0.5, 0.5  # relative to the hand's position term (weight 1 on m/s)
GAIN = 1.0  # [1/s] height error -> requested vertical speed
V_MAX = 0.05  # [m/s] largest requested vertical speed
RAMP_S = 2.0  # [s] the preferences fade in over this time after switch-on
TORSO_WEIGHT = 3.0  # torso posture damping while active (default 16)


def _correction_prefs(obj: dict) -> dict:
  """Validate projected joint preferences from JSON and direct hook construction."""
  out = {}
  wrist = obj.get("wrist_flex_deg")
  if wrist is not None:
    if obj.get("natural"):
      raise ValueError("wrist_flex_deg is incompatible with natural mode")
    if type(wrist) not in (float, int) or not 0 <= wrist <= 110:
      raise ValueError("wrist_flex_deg must be a number in [0, 110] degrees")
    out["wrist_flex_deg"] = float(wrist)
  rate = obj.get("wrist_return_deg_s")
  if rate is not None:
    if wrist is None or type(rate) not in (int, float) or not .1 <= rate <= 15:
      raise ValueError("wrist_return_deg_s requires wrist_flex_deg and a rate in [0.1, 15]")
    out["wrist_return_deg_s"] = float(rate)
  roll = obj.get("torso_roll_deg")
  if roll is not None:
    if obj.get("natural") or type(roll) not in (int, float) or not 0 <= roll <= 30:
      raise ValueError("torso_roll_deg must be in [0, 30] without natural mode")
    out["torso_roll_deg"] = float(roll)
  return out


def parse(text: str | None) -> dict | None:
  """The preferences from JSON text or a file path; None if empty/off. Raises ValueError on anything invalid
  (unknown key, non-number, out of range); null for a key means no preference for it."""
  if text is None or not str(text).strip():
    return None
  s = str(text).strip()
  if not s.startswith("{") and os.path.exists(s):
    s = open(s).read()
  try:
    obj = json.loads(s)
  except json.JSONDecodeError as error:
    raise ValueError(f"posture preferences: not JSON ({error})") from error
  if not isinstance(obj, dict):
    raise ValueError("posture preferences: a JSON object is required")
  unknown = sorted(set(obj) - set(KEYS) - {"note", "scope", "natural", "torso_roll_weight", "wrist_flex_deg",
                                         "torso_roll_deg", "wrist_return_deg_s"})
  if unknown:
    raise ValueError(f"posture preferences: unknown keys {unknown} (allowed: {sorted(KEYS)})")
  out = {}
  for key, (lo, hi) in KEYS.items():
    v = obj.get(key)
    if v is None:
      out[key] = None
      continue
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
      raise ValueError(f"posture preferences: {key} must be a number in cm (or null), not {v!r}")
    if not lo <= v <= hi:
      raise ValueError(f"posture preferences: {key}={v} cm outside {lo:g}-{hi:g} cm")
    out[key] = float(v)
  scope = obj.get("scope", SCOPES[0])  # checked even when nothing else is set (a typo must not pass silently)
  if scope not in SCOPES:
    raise ValueError(f"posture preferences: scope {scope!r} not one of {list(SCOPES)}")
  if not isinstance(obj.get("natural", False), bool):
    raise ValueError("posture preferences: natural must be a boolean")
  if obj.get("natural"):
    out["natural"] = True
  out.update(_correction_prefs(obj))
  if "torso_roll_weight" in obj:
    weight = obj["torso_roll_weight"]
    if not obj.get("natural") or type(weight) not in (float, int) or not 0 <= weight <= 120:
      raise ValueError("torso_roll_weight requires natural mode and a weight in [0, 120]")
    out["torso_roll_weight"] = float(weight)
  if all(v is None for v in out.values()):
    return None
  out["scope"] = scope
  if "note" in obj:
    out["note"] = str(obj["note"])[:200]
  return out


def heights(ctrl) -> tuple[float, float]:
  """(shoulder z, elbow z) [m] at the controller's present posture (base frame; the RB base is level)."""
  d, m = ctrl.d, ctrl.m
  return float(d.xpos[m.body(SHOULDER_BODY).id][2]), float(d.xpos[m.body(ELBOW_BODY).id][2])


@dataclass
class PostureHook:
  """``CarryController.cost_hook`` adding the preferences (see the module docstring). ``prefs`` from ``parse``."""

  ctrl: object
  prefs: dict
  period: float = 0.02  # [s] between QP solves (qp_rate 50 Hz)
  offset: None = None  # (cost-hook interface: the controlled point is unchanged)
  calls: int = 0
  shoulder0: float = float("nan")
  log: list = field(default_factory=list)  # (t, shoulder z, elbow z, elbow excess, shoulder error, phase) per solve
  phase: str = ""  # set by the caller (e.g. the carry goal's label); logged with every solve
  _saved: np.ndarray | None = None
  _clone_of: object = None

  def __post_init__(self):
    c = self.ctrl
    _correction_prefs(self.prefs)
    if self._clone_of is not None:  # see clone(): the trial controller's posture is copied by the caller
      src = self._clone_of
      self.sh_id, self.el_id = src.sh_id, src.el_id
      self.shoulder0, self.calls, self.phase = src.shoulder0, src.calls, src.phase
      self._saved = src._saved.copy()
      self._clone_of = None
      return
    self.sh_id, self.el_id = c.m.body(SHOULDER_BODY).id, c.m.body(ELBOW_BODY).id
    self.shoulder0 = heights(c)[0]
    self._saved = c.posture.copy()
    if not self.prefs.get("natural") and all(self.prefs.get(key) is None for key in KEYS):
      return
    names = c.robot_spec.arm_joints
    lowered = c.posture.copy()
    for j, n in enumerate(names):
      if n.startswith("torso_") and n != "torso_5":
        lowered[j] = 8.0 if self.prefs.get("natural") else TORSO_WEIGHT
    c.posture = lowered

  def clone(self, ctrl) -> PostureHook:
    """The same preferences for another controller over the same model (a rollout / prediction copy): same
    shoulder0 and elapsed time (ramp), its own log. It does not touch ``ctrl.posture``: copy that from the live
    controller (Mover._trial_controller does)."""
    return PostureHook(ctrl, dict(self.prefs), self.period, _clone_of=self)

  def remove(self) -> None:
    """Switch off: the controller's own posture damping back, the hook detached."""
    self.ctrl.posture = self._saved.copy()
    if self.ctrl.cost_hook is self:
      self.ctrl.cost_hook = None

  def rotation(self, R, R_goal, rot):
    return rot, None

  def _jz(self, body: int) -> np.ndarray:
    m, d = self.ctrl.m, self.ctrl.d
    jp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, None, d.xpos[body], body)
    return jp[2, self.ctrl.arm_dof]

  def _palm_projector(self):
    """Penalize only the component of velocity that leaves the palm twist unchanged.

    A rigidly attached object's twist has the same null space. The projection keeps these
    costs out of task directions even when the grasp changes. Joint and collision constraints
    on the complete velocity still take precedence.
    """
    c = self.ctrl
    jac = np.zeros((6, c.m.nv))
    mujoco.mj_jacBody(c.m, c.d, jac[:3], jac[3:], c.palm_body)
    _, _, vt = np.linalg.svd(jac[:, c.arm_dof], full_matrices=True)
    # Always reserve six task directions, conservatively dropping redundant directions at
    # singularities. Use the projector so SVD signs and basis changes do not matter.
    null = vt[6:]
    return null.T @ null

  def _natural(self, q_arm, ramp, dH, dg):
    c = self.ctrl
    project = self._palm_projector()
    weight = c.p.w_damp * ramp
    diagonal = np.full(len(q_arm), 4.0)
    linear = -4.0 * c._qdot_prev
    # Taper the push to zero over the final 10% of the range going away from a limit.
    span = c.q_max - c.q_min
    fraction = (q_arm - c.q_min) / span
    linear += 0.5 * np.clip((fraction - np.clip(fraction, 0.1, 0.9)) / 0.1, -1, 1)
    # Soft comfort bands in degrees. Cap correction at 0.10 rad/s and fade the weight
    # over 10 degrees to avoid a damping discontinuity at the edge of each band.
    for name, degrees, w in (("right_arm_5", 45, 4), ("right_arm_6", 50, 8),
                             ("torso_4", 10, self.prefs.get("torso_roll_weight", 15)), ("torso_0", 4, 70)):
      if name not in c.robot_spec.arm_joints:
        continue
      j = c.robot_spec.arm_joints.index(name)
      band = np.deg2rad(degrees)
      excess = q_arm[j] - np.clip(q_arm[j], -band, band)
      w *= min(abs(excess) / np.deg2rad(10), 1.0)
      diagonal[j] += w
      linear[j] += w * np.clip(0.5 * excess, -0.10, 0.10)
    return project @ (dH + np.diag(weight * diagonal)) @ project, project @ (dg + weight * linear)

  def joint(self, q_arm):
    """(dH, dg): w * |J_z qdot + v|^2 per preference, v = clip(GAIN * error, V_MAX), faded in over RAMP_S. The
    controller has just set its data to q_arm (CarryController._solve computes the frame first)."""
    t = self.calls * self.period
    self.calls += 1
    ramp = min(1.0, t / RAMP_S)
    n = len(self.ctrl.arm_dof)
    dH, dg = np.zeros((n, n)), np.zeros(n)
    z_sh, z_el = heights(self.ctrl)
    excess = err_sh = float("nan")
    lim = self.prefs.get("elbow_above_shoulder_cm")
    if lim is not None:
      excess = (z_el - z_sh) - 0.01 * lim
      if excess > 0.0:
        J = self._jz(self.el_id) - self._jz(self.sh_id)
        v = min(GAIN * excess, V_MAX)
        w = ramp * W_ELBOW
        if self.prefs.get("natural"):
          w *= min(excess / 0.03, 1.0)
        dH += w * np.outer(J, J)
        dg += w * v * J
    drop = self.prefs.get("shoulder_drop_cm")
    if drop is not None:
      target = self.shoulder0 - ramp * 0.01 * drop
      err_sh = z_sh - target  # > 0: still too high
      J = self._jz(self.sh_id)
      v = float(np.clip(GAIN * err_sh, -V_MAX, V_MAX))
      w = ramp * W_SHOULDER
      if self.prefs.get("natural"):
        # A stiff shoulder target forces the base roll to its limit on high-wrist grasps.
        w = ramp * 0.009
      dH += w * np.outer(J, J)
      dg += w * v * J
    self.log.append((round(t, 3), round(z_sh, 4), round(z_el, 4), round(excess, 4) if excess == excess else None,
                     round(err_sh, 4) if err_sh == err_sh else None, self.phase))
    if self.prefs.get("natural"):
      return self._natural(q_arm, ramp, dH, dg)
    rate_deg = self.prefs.get("wrist_return_deg_s")
    wrist_rate = math.radians(rate_deg) if rate_deg is not None else 0.08
    project = None
    for name, key, rate, weight in (("right_arm_5", "wrist_flex_deg", wrist_rate, 4.0),
                                    ("torso_4", "torso_roll_deg", 0.08, 12.0)):
      band = self.prefs.get(key)
      if band is None or ramp <= 0 or name not in self.ctrl.robot_spec.arm_joints:
        continue
      j = self.ctrl.robot_spec.arm_joints.index(name)
      excess = abs(q_arm[j]) - math.radians(band)
      if excess > 0.0:
        # Penalize (e_j^T P qdot + correction)^2. Leave both height costs unprojected.
        if project is None:
          project = self._palm_projector()
        row = project[j]
        u = min(1.0, excess / math.radians(10))
        w = weight * self.ctrl.p.w_damp * ramp * u * u * (3.0 - 2.0 * u)
        correction = math.copysign(min(rate, 0.5 * excess), q_arm[j])
        dH += w * np.outer(row, row)
        dg += w * correction * row
    return dH, dg

  def summary(self) -> dict:
    """Over the hook's lifetime, per QP solve: elbow height above the shoulder and shoulder drop [cm], on the
    COMMANDED arm posture the QP solved at (the controller's data, i.e. the integrated command, not the simulator's
    measured joints; measured values are recorded separately by the caller), overall and per phase (the stretch of
    the motion the preferences were applied to)."""
    if not self.log:
      return {}

    def stats(rows):
      a = np.array([(r[1], r[2]) for r in rows])
      rel = 100.0 * (a[:, 1] - a[:, 0])
      drop = 100.0 * (self.shoulder0 - a[:, 0])
      return dict(solves=len(rows), seconds=round(len(rows) * self.period, 2),
                  elbow_above_shoulder_cm=dict(max=round(float(rel.max()), 1), mean=round(float(rel.mean()), 1), end=round(float(rel[-1]), 1)),
                  shoulder_drop_cm=dict(max=round(float(drop.max()), 1), mean=round(float(drop.mean()), 1), end=round(float(drop[-1]), 1)))

    phases = list(dict.fromkeys(r[5] for r in self.log))
    return dict(basis="QP command (posture the QP solved at), not measured", prefs=self.prefs, shoulder0_m=round(self.shoulder0, 4),
                applied_phases=phases, overall=stats(self.log),
                by_phase={ph: stats([r for r in self.log if r[5] == ph]) for ph in phases})
