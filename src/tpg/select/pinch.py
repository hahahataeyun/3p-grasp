"""Hand-side pinch templates: how the Wuji hand can hold a three-point pinch of a given width.

A contact triple from the heatmap fixes three points on the object but not how the hand meets
them. Solving inverse kinematics for the points alone leaves the thumb touching with the edge
of its tip (about 50 degrees off the contact normal). A template answers the inverse question
once, for the hand alone: for a pinch of width ``w`` (thumb pad to the midpoint of the index
and middle pads), which finger posture puts the thumb pad square on the pinch axis, with the
index and middle pads facing back as far as the kinematics allow? The posture also fixes where
the palm sits relative to the triple, which is the seed the handoff solver needs.

All template quantities are expressed in the palm site frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from tpg.robot import xarm6_wuji as rw

CACHE = Path(__file__).resolve().parents[3] / "assets" / "pinch_templates.npz"


@dataclass(frozen=True)
class PinchParams:
  w_min: float = 0.015
  w_max: float = 0.090
  w_step: float = 0.0025
  separation: float = 0.030  # index-middle pad distance [m]
  # Pad alignment weights [m]. The hand cannot put all three pads square on the axis: the summed
  # misalignment is roughly conserved, so equal weights spread it (about 20 degrees each up to
  # 45 mm) where a dominant thumb weight left the index and middle pads 35-60 degrees off.
  w_thumb: float = 0.02
  w_wrap: float = 0.02
  w_posture: float = 0.0005  # [m/rad]
  w_penetration: float = 3.0  # weight of self-penetration depth (thumb vs palm, finger vs finger)
  tol: float = 1.0e-3  # [m] accepted width / separation error
  starts: int = 24


@dataclass(frozen=True, eq=False)
class PinchLibrary:
  widths: np.ndarray  # (K,)
  q: np.ndarray  # (K,12) grasp finger joints at contact
  q_open: np.ndarray  # (K,12) pre-grasp joints: same palm, pads retreated along the axis
  scale: np.ndarray  # (K,3) pad retreat along the pinch axis at the pre-grasp [m]
  thumb: np.ndarray  # (K,3) thumb pad centre, palm frame
  axis: np.ndarray  # (K,3) unit pinch axis, thumb pad -> wrap midpoint
  sep: np.ndarray  # (K,3) unit index-minus-middle direction, orthogonal to the axis
  misalign: np.ndarray  # (K,3) pad angle to the pinch axis [rad], thumb / index / middle

  def lookup(self, width: float, slack: float = 0.004) -> int | None:
    """Index of the template closest to ``width``; None outside the solved range."""
    if len(self.widths) == 0:
      return None
    k = int(np.abs(self.widths - width).argmin())
    return k if abs(self.widths[k] - width) <= slack else None

  def palm_pose(self, k: int, thumb_w: np.ndarray, axis_w: np.ndarray, sep_w: np.ndarray) -> np.ndarray:
    """World pose of the palm site that maps template ``k`` onto a contact triple.

    ``thumb_w``: thumb contact; ``axis_w``: unit direction from it to the wrap midpoint;
    ``sep_w``: direction from the middle contact to the index contact.
    """
    Tw, Tp = np.eye(4), np.eye(4)
    Tw[:3, :3], Tw[:3, 3] = _frame(axis_w, sep_w), thumb_w
    Tp[:3, :3], Tp[:3, 3] = _frame(self.axis[k], self.sep[k]), self.thumb[k]
    return Tw @ np.linalg.inv(Tp)


def _frame(axis: np.ndarray, sep: np.ndarray) -> np.ndarray:
  x = axis / np.linalg.norm(axis)
  y = sep - (sep @ x) * x
  y /= np.linalg.norm(y)
  return np.stack([x, y, np.cross(x, y)], axis=1)


class _Hand:
  """Pad kinematics of the hand alone, in the palm frame."""

  def __init__(self):
    from tpg.sim import scene

    self.model = rw.compile_model()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.hand_adr = rw.joint_qpos_adr(m, rw.HAND_JOINTS)
    self.grasp_adr = rw.joint_qpos_adr(m, rw.GRASP_JOINTS)
    self.pads = [m.site(s).id for s in rw.GRASP_PAD_SITES]
    self.palm = m.site(rw.PALM_SITE).id
    lo, hi = rw.hand_soft_limits()
    self.lower, self.upper = lo[:12], hi[:12]
    self.q_hand_nominal = scene.nominal_hand_pose()
    self.q_nominal = self.q_hand_nominal[:12].copy()

  def pads_palm(self, q: np.ndarray):
    d = self.data
    d.qpos[self.hand_adr] = self.q_hand_nominal
    d.qpos[self.grasp_adr] = q
    mujoco.mj_kinematics(self.model, d)
    R = d.site_xmat[self.palm].reshape(3, 3)
    o = d.site_xpos[self.palm]
    P = np.stack([(d.site_xpos[s] - o) @ R for s in self.pads])
    N = np.stack([d.site_xmat[s].reshape(3, 3)[:, 0] @ R for s in self.pads])
    return P, N

  def penetration(self, q: np.ndarray, margin: float = 0.002) -> float:
    """Summed depth by which hand geoms come closer than ``margin`` to each other."""
    d = self.data
    d.qpos[self.hand_adr] = self.q_hand_nominal
    d.qpos[self.grasp_adr] = q
    mujoco.mj_forward(self.model, d)
    return float(sum(max(margin - c.dist, 0.0) for c in d.contact[: d.ncon]))

  def self_collides(self, q: np.ndarray) -> bool:
    return self.penetration(q) > 0.0015

  def geometry(self, q: np.ndarray):
    P, N = self.pads_palm(q)
    v = (P[1] + P[2]) / 2 - P[0]
    width = float(np.linalg.norm(v))
    u = v / width
    d = P[1] - P[2]
    ang = np.arccos(np.clip([N[0] @ u, -N[1] @ u, -N[2] @ u], -1.0, 1.0))
    return P, N, u, d, width, ang

  def residual(self, q, width, q_ref, p: PinchParams, w_ref: float):
    _, N, u, d, w, _ = self.geometry(q)
    return np.concatenate(
      [
        [w - width, np.linalg.norm(d) - p.separation, d @ u],
        p.w_thumb * (N[0] - u),
        p.w_wrap * (N[1] + u),
        p.w_wrap * (N[2] + u),
        w_ref * (q - q_ref),
        [p.w_penetration * self.penetration(q)],
      ]
    )

  def solve(self, width, q0, q_ref, p: PinchParams, w_ref: float):
    sol = least_squares(
      self.residual,
      np.clip(q0, self.lower + 1e-6, self.upper - 1e-6),
      bounds=(self.lower, self.upper),
      args=(width, q_ref, p, w_ref),
      max_nfev=250,
      diff_step=1e-3,
    )
    _, _, _, d, w, ang = self.geometry(sol.x)
    ok = abs(w - width) < 1.5 * p.tol and abs(np.linalg.norm(d) - p.separation) < 4 * p.tol
    return sol.x, ang, ok and not self.self_collides(sol.x)


WEIGHTS = ((0.03, 0.01), (0.02, 0.02), (0.012, 0.02))  # (thumb, wrap) alignment weights tried
CLEARANCE = np.array([0.008, 0.008, 0.010])  # pre-grasp pad retreat along the pinch axis [m]


def _cost(ang: np.ndarray) -> float:
  return float(ang.max() + 0.3 * ang.mean())  # worst pad first


def _solve_width(args):
  """Contact posture for one width (best of several weightings and starts) and its opening."""
  width, p, seed = args
  from dataclasses import replace

  hand = _Hand()
  rng = np.random.default_rng(seed)
  best = None
  for wt, ww in WEIGHTS:
    pw = replace(p, w_thumb=wt, w_wrap=ww)
    for k in range(p.starts):
      q0 = hand.q_nominal if k == 0 else rng.uniform(hand.lower, hand.upper)
      q, ang, ok = hand.solve(width, q0, hand.q_nominal, pw, p.w_posture)
      if ok and (best is None or _cost(ang) < _cost(best[1])):
        best = (q, ang)
  if best is None:
    return None
  q, ang = best
  # Open the fingers with the palm fixed by extending the flexion joints (1, 3, 4 of each
  # finger) until every pad has backed off the pinch axis by its clearance. Retreating the pads
  # straight along the axis is not possible (the contact postures sit near joint limits), and
  # blending towards the neutral pose moves the index and middle pads the wrong way.
  P, _, u, _, _, _ = hand.geometry(q)
  d = P[1] - P[2]
  s = d - (d @ u) * u
  flex = np.arange(12) % 4 != 1
  best_open = None
  for delta in np.arange(0.1, 1.01, 0.1):
    q_open = np.where(flex, np.maximum(q - delta, hand.lower), q)
    if hand.self_collides(q_open):
      break
    Po, _ = hand.pads_palm(q_open)
    retreat = np.array([-(Po[0] - P[0]) @ u, (Po[1] - P[1]) @ u, (Po[2] - P[2]) @ u])
    ratio = float((retreat / CLEARANCE).min())
    if best_open is None or ratio > best_open[0]:
      best_open = (ratio, q_open, retreat)
    if ratio >= 1.0:
      break
  if best_open is None or best_open[0] < 0.6:
    return None
  return width, q, best_open[1], best_open[2], P[0], u, s / np.linalg.norm(s), ang


def build(params: PinchParams | None = None, seed: int = 0, jobs: int = 14) -> PinchLibrary:
  """Solve the templates, one width per worker."""
  import multiprocessing as mp

  p = params or PinchParams()
  widths = np.arange(p.w_min, p.w_max + 1e-9, p.w_step)
  with mp.get_context("spawn").Pool(jobs) as pool:
    rows = [r for r in pool.map(_solve_width, [(w, p, seed + i) for i, w in enumerate(widths)]) if r]
  if not rows:
    raise RuntimeError("no pinch template could be solved")
  return PinchLibrary(*(np.asarray(col) for col in zip(*rows, strict=True)))


@lru_cache(maxsize=1)
def library() -> PinchLibrary:
  """Cached templates (``assets/pinch_templates.npz``); solved on first use."""
  keys = ("widths", "q", "q_open", "scale", "thumb", "axis", "sep", "misalign")
  if CACHE.exists():
    data = np.load(CACHE)
    return PinchLibrary(*(data[k] for k in keys))
  lib = build()
  CACHE.parent.mkdir(parents=True, exist_ok=True)
  np.savez(CACHE, **{k: getattr(lib, k) for k in keys})
  return lib


if __name__ == "__main__":
  CACHE.unlink(missing_ok=True)
  lib = library()
  print("width[mm]  pad angle to pinch axis [deg]: thumb index middle   pad retreat [mm]")
  for w, a, sc in zip(lib.widths[::3], np.degrees(lib.misalign[::3]), lib.scale[::3], strict=True):
    print(f"{1e3 * w:8.1f}   {a[0]:6.1f} {a[1]:6.1f} {a[2]:6.1f}   {(1e3 * sc).round(0)}")
  print(f"{len(lib.widths)} templates, {1e3 * lib.widths.min():.1f}-{1e3 * lib.widths.max():.1f} mm -> {CACHE}")
