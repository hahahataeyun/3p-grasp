"""Fingertip contact without tactile sensing: joint effort while the finger is not moving.

The hand reports joint position and motor current only. A finger counts as touching when the
largest effort among its three flexion joints, as a fraction of the effort limit, stays above
a threshold while those joints are (almost) stopped, for a few consecutive ticks. Contact is
latched: once detected it stays on, as the closing controller keeps pressing afterwards.

On the robot the effort fraction is |current| / effort limit; in simulation it is
|actuator torque| / torque limit. The thresholds have to be tuned on the real hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLEXION = np.array([0, 2, 3])  # joints 1, 3, 4 of a finger (joint 2 is abduction)


@dataclass
class EffortContactDetector:
  effort_threshold: float = 0.35  # fraction of the effort limit
  speed_threshold: float = 0.6  # [rad/s]
  ticks: int = 3
  n_fingers: int = 3  # 3: thumb/index/middle (12 joints in); 5: all fingers (20 joints in, policy v2)

  def __post_init__(self):
    self.reset()

  def reset(self) -> None:
    n = self.n_fingers
    self._count = np.zeros(n, dtype=int)
    self._q_prev = None
    self.contact = np.zeros(n, dtype=bool)
    self.effort = np.zeros(n)

  def update(self, q_fingers: np.ndarray, effort_fraction: np.ndarray, dt: float) -> np.ndarray:
    n = self.n_fingers
    q = np.asarray(q_fingers, float).reshape(n, 4)[:, FLEXION]
    speed = np.zeros(n) if self._q_prev is None else np.abs(q - self._q_prev).max(axis=1) / dt
    self._q_prev = q
    self.effort = np.abs(np.asarray(effort_fraction, float).reshape(n, 4)[:, FLEXION]).max(axis=1)
    hit = (self.effort > self.effort_threshold) & (speed < self.speed_threshold)
    self._count = np.where(hit, self._count + 1, 0)
    self.contact |= self._count >= self.ticks
    return self.contact.copy()
