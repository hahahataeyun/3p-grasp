"""Object-based lift measures that a turn of the object in the hand cannot fake.

A rise of the mesh origin, of the grasp point or of the palm says little when the object turns in the fingers:
on RB-Y1M (Isaac R1, 2026-12-17) an apple's origin rose 33-50 mm while its centre rose 5-13 mm and its lowest point
stayed on the pile. ``LiftCheck`` measures, between a start pose (the handoff) and now:

  origin   rise of the mesh origin (what the older checks used; reported for comparison only)
  centre   rise of the mesh's bounding-box centre
  com      rise of the centre of mass
  lowest   rise of the lowest mesh point (all vertices, or an even subsample)
  slip     displacement of the bounding-box centre in the palm frame since the lift started [m]
  palm_turn  rotation of the object relative to the palm since the lift started [deg]
  tilt     rotation of the object against its start pose [deg]

Rises are along ``up`` (the world vertical in the frame the poses are given in). ``LiftMeasure.held(min_rise)``:
centre and lowest point both risen by ``min_rise``. numpy only (Python 3.10 compatible), as the rest of the robot code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def _angle_deg(R: np.ndarray) -> float:
  return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


@dataclass(frozen=True)
class LiftMeasure:
  origin: float
  centre: float
  com: float
  lowest: float
  slip: float = float("nan")
  palm_turn: float = float("nan")
  tilt: float = float("nan")

  def held(self, min_rise: float) -> bool:
    """The object itself is up: centre and lowest point have both risen by ``min_rise``."""
    return bool(self.centre >= min_rise and self.lowest >= min_rise)

  def turn_inflated(self, margin: float = 0.01) -> bool:
    """The origin rose more than the centre by ``margin``: an origin-based check would overstate the lift."""
    return bool(self.origin - self.centre > margin)

  def as_dict(self) -> dict:
    return {k: float(v) for k, v in asdict(self).items()}


class LiftCheck:
  def __init__(self, vertices: np.ndarray, com: np.ndarray, up=(0.0, 0.0, 1.0), max_vertices: int = 4000):
    v = np.asarray(vertices, float)
    if len(v) > max_vertices:  # an even subsample: the lowest point moves by well under a millimetre
      v = v[np.linspace(0, len(v) - 1, max_vertices).astype(int)]
    self.vertices = v
    self.centre = 0.5 * (v.min(axis=0) + v.max(axis=0))  # bounding-box centre in the object frame
    self.com = np.asarray(com, float)
    up = np.asarray(up, float)
    self.up = up / np.linalg.norm(up)

  def _height(self, T: np.ndarray, p: np.ndarray) -> float:
    return float((T[:3, :3] @ p + T[:3, 3]) @ self.up)

  def lowest(self, T: np.ndarray) -> float:
    return float(((self.vertices @ T[:3, :3].T + T[:3, 3]) @ self.up).min())

  def centre_in_palm(self, T: np.ndarray, palm_pos: np.ndarray, palm_R: np.ndarray) -> np.ndarray:
    return palm_R.T @ (T[:3, :3] @ self.centre + T[:3, 3] - palm_pos)

  def measure(self, T0: np.ndarray, T: np.ndarray, lift_start=None, palm_now=None) -> LiftMeasure:
    """``T0``: object pose at the start (handoff), ``T``: now. ``lift_start``: (object pose, palm position, palm
    rotation) when the lift began and ``palm_now``: (palm position, palm rotation) now, for slip and palm_turn."""
    slip = palm_turn = float("nan")
    if lift_start is not None and palm_now is not None:
      T1, p1, R1 = lift_start
      p2, R2 = palm_now
      slip = float(np.linalg.norm(self.centre_in_palm(T, p2, R2) - self.centre_in_palm(T1, p1, R1)))
      palm_turn = _angle_deg((R2.T @ T[:3, :3]) @ (R1.T @ T1[:3, :3]).T)
    zero = np.zeros(3)
    return LiftMeasure(
      origin=self._height(T, zero) - self._height(T0, zero),
      centre=self._height(T, self.centre) - self._height(T0, self.centre),
      com=self._height(T, self.com) - self._height(T0, self.com),
      lowest=self.lowest(T) - self.lowest(T0),
      slip=slip, palm_turn=palm_turn, tilt=_angle_deg(T[:3, :3] @ T0[:3, :3].T),
    )
