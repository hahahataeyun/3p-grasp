"""Effort-feedback grip holding: a small, bounded, learned controller that keeps a grasp during carrying.

Task-independent: it sees only the hand (measured joints, motor current), the frozen close command and the commanded
grip, never the object, the arm or the goal. It is shared by the three grasp fingers (one parameter vector, applied to
each finger on its own features) and changes only their flexion joints (1, 3, 4 of each finger); abduction joints and
the two unused fingers keep their frozen targets.

Per active finger f, each tick (``dt``):

  e      = max |effort| over the flexion joints            (normalised motor current, ``finger_effort`` of v2)
  s      = s + a (e - s),  a = sigmoid-mapped ``theta[6]``  (smoothed effort; s starts at e)
  peak   = max(peak * PEAK_DECAY, s)                        (slowly forgetting running peak)
  err    = grip - s                                         (> 0: holding less firmly than commanded)
  drop   = (peak - s) / max(peak, E_FLOOR)                  (relative loss of grip, e.g. object slipping)
  lag    = mean(target - q) over the flexion joints         (> 0: the finger presses against something)
  vel    = mean(dq / dt) over the flexion joints            (< 0: the finger is being pushed open)
  z      = max(theta0, 0) err/ERR_S + max(theta1, 0) drop/DROP_S + theta2 lag/LAG_S + theta3 vel/VEL_S + theta4
           (k_err and k_drop floored at 0: a weak grip or a loss of grip never opens the hand)
  u      = tanh(z) * rate,  rate = RATE_MAX sigmoid(theta5 + 1)      [rad/s]
  u      = min(u, 0) if lag > LAG_MAX                       (anti wind-up: no further closing against a stuck finger)
  o'     = clip(o (1 - leak dt) + u dt, -O_OPEN, O_CLOSE),  leak = LEAK_MAX sigmoid(theta7)
  o      = o + clip(o' - o, -RATE_MAX dt, RATE_MAX dt)    (leak included: the offset never moves faster than RATE_MAX)

  flexion targets of f = clip(q_target + o, joint limits)

theta = 0 gives u = 0 and o = 0 for ever: the targets are exactly ``q_target`` (no clipping is applied either).
Scales are chosen so that a CEM perturbation of sigma ~0.5 per component, unconstrained, changes behaviour noticeably
but stays bounded (|o| <= O_CLOSE, rate <= RATE_MAX). Details: ``outputs/effort/controller.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_HAND = 20
FLEXION = np.array([0, 2, 3])  # joints 1, 3, 4 of a finger (joint 2 is abduction)
N_PARAMS = 8
NAMES = ("k_err", "k_drop", "k_lag", "k_vel", "bias", "rate", "smooth", "leak")
# Mild grip tracking, a little closing, back off when pressing hard, resist being pushed open.
INIT = np.array([0.6, 0.3, -0.3, -0.2, 0.1, 0.0, 0.0, -1.0])

ERR_S, DROP_S, LAG_S, VEL_S = 0.1, 0.3, 0.1, 0.5  # feature scales (effort share, -, rad, rad/s)
RATE_MAX = 0.6  # rad/s, flexion offset rate bound
O_CLOSE, O_OPEN = 0.30, 0.15  # rad, offset bounds (closing, opening)
LAG_MAX = 0.35  # rad, anti wind-up
LEAK_MAX = 2.0  # 1/s
PEAK_DECAY = 0.999  # per tick
E_FLOOR = 0.05
TAU_MIN, TAU_MAX = 0.01, 0.3  # s, effort smoothing time constant


def _sigmoid(x: float) -> float:
  return float(1.0 / (1.0 + np.exp(-x)))


def save(path: Path | str, theta, meta: dict | None = None) -> None:
  theta = np.asarray(theta, float).reshape(-1)
  if theta.shape != (N_PARAMS,) or not np.all(np.isfinite(theta)):
    raise ValueError(f"theta must be {N_PARAMS} finite numbers, got {theta}")
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  m = {"kind": "effort_hold_v1", "n_params": N_PARAMS, "names": list(NAMES), **(meta or {})}
  np.savez(path, theta=theta, meta=np.array(json.dumps(m)))


def load(path: Path | str) -> np.ndarray:
  with np.load(path) as data:
    theta = np.asarray(data["theta"], float).reshape(-1)
    if "meta" not in data.files:
      raise ValueError(f"{path}: no meta (not written by effort_hold.save)")
    meta = json.loads(str(data["meta"]))
    kind = meta.get("kind") if isinstance(meta, dict) else None
    if kind != "effort_hold_v1" or meta.get("n_params") != N_PARAMS:
      raise ValueError(f"{path}: not an effort_hold_v1 file with {N_PARAMS} parameters (kind {kind!r})")
  if theta.shape != (N_PARAMS,) or not np.all(np.isfinite(theta)):
    raise ValueError(f"{path}: theta must be {N_PARAMS} finite numbers")
  return theta


class EffortHold:
  def __init__(self, theta, dt: float = 0.01, *, lower=None, upper=None):
    self.theta = np.asarray(theta, float).reshape(-1)
    if self.theta.shape != (N_PARAMS,) or not np.all(np.isfinite(self.theta)):
      raise ValueError(f"theta must be {N_PARAMS} finite numbers")
    self.dt = float(dt)
    if lower is None or upper is None:
      from tpg.robot import xarm6_wuji as rw

      lo, hi = rw.hand_soft_limits()
      lower = lo if lower is None else lower
      upper = hi if upper is None else upper
    self.lower = np.asarray(lower, float)[:N_HAND]
    self.upper = np.asarray(upper, float)[:N_HAND]
    t = self.theta
    self.frozen = not np.any(t)
    self.rate = RATE_MAX * _sigmoid(t[5] + 1.0)
    tau = TAU_MIN + (TAU_MAX - TAU_MIN) * _sigmoid(t[6])
    self.alpha = 1.0 - np.exp(-self.dt / tau)
    self.leak = LEAK_MAX * _sigmoid(t[7])
    self.active = False

  def reset(self, q_target, q_hand, effort, fingers, grip) -> None:
    fingers = tuple(int(f) for f in fingers)
    if len(fingers) != 3 or len(set(fingers)) != 3 or not set(fingers) <= {1, 2, 3, 4, 5}:
      raise ValueError(f"fingers must be three distinct ids in 1..5, got {fingers}")
    self.fingers = fingers
    self.q_target = np.asarray(q_target, float).reshape(N_HAND).copy()
    self.grip = float(np.clip(grip, 0.0, 1.0))
    self.idx = np.array([[4 * (f - 1) + j for j in FLEXION] for f in fingers])  # (3, 3)
    e = self._effort(effort)
    self.s = e.copy()
    self.peak = e.copy()
    self.q_prev = np.asarray(q_hand, float).reshape(N_HAND).copy()
    self.offset = np.zeros(3)
    self.target = self.q_target.copy()
    self.active = True
    return None

  def _effort(self, effort) -> np.ndarray:
    eff = np.abs(np.asarray(effort, float).reshape(N_HAND))
    return eff[self.idx].max(axis=1)

  def features(self, q_hand, effort) -> np.ndarray:
    """(3, 4) err, drop, lag, vel of each active finger at the current state (updates the filters)."""
    q = np.asarray(q_hand, float).reshape(N_HAND)
    e = self._effort(effort)
    self.s = self.s + self.alpha * (e - self.s)
    self.peak = np.maximum(self.peak * PEAK_DECAY, self.s)
    err = self.grip - self.s
    drop = (self.peak - self.s) / np.maximum(self.peak, E_FLOOR)
    lag = (self.target[self.idx] - q[self.idx]).mean(axis=1)
    vel = ((q - self.q_prev)[self.idx] / self.dt).mean(axis=1)
    self.q_prev = q.copy()
    return np.stack([err, drop, lag, vel], axis=1)

  def step(self, q_hand, effort) -> np.ndarray:
    if not self.active:
      raise RuntimeError("EffortHold.step before reset")
    f = self.features(q_hand, effort)
    if self.frozen:
      return self.q_target.copy()
    t = self.theta
    z = max(t[0], 0.0) * f[:, 0] / ERR_S + max(t[1], 0.0) * f[:, 1] / DROP_S + t[2] * f[:, 2] / LAG_S + t[3] * f[:, 3] / VEL_S + t[4]
    u = np.tanh(z) * self.rate
    u = np.where(f[:, 2] > LAG_MAX, np.minimum(u, 0.0), u)
    new = np.clip(self.offset * (1.0 - self.leak * self.dt) + u * self.dt, -O_OPEN, O_CLOSE)
    self.offset = self.offset + np.clip(new - self.offset, -RATE_MAX * self.dt, RATE_MAX * self.dt)
    target = self.q_target.copy()
    for k in range(3):
      j = self.idx[k]
      if self.offset[k] != 0.0:
        target[j] = np.clip(self.q_target[j] + self.offset[k], self.lower[j], self.upper[j])
    self.target = target
    return target.copy()
