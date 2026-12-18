"""Online hand-pose-adaptive three-point target selection (Sec. II-C, eq. 4).

Each control tick the cached candidates are moved into the world frame with the tracked object
pose, reduced to (thumb contact, wrap centroid), and ranked against the current fingertips.
TPG_FAST_SELECT=1 filters low-score candidates before moving them, retaining the full depth reference.
The chosen wrap centroid is split into index and middle targets at +-``wrap_offset`` along
``u x g``; these are not re-projected onto the mesh.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from tpg.heatmap.affordance import Heatmap, axis_distance


@dataclass(frozen=True)
class SelectParams:
  w_dist: float = 1.0  # [1/m] thumb and wrap-centroid distance to the current fingertips
  w_score: float = 0.25  # reward for cached affordance (score in [0, 1])
  w_palm: float = 0.05  # grasp axis should not point along the fingers' length
  w_width: float = 1.0  # [1/m] candidate width vs current finger span
  min_score: float = 0.2  # candidates below this affordance are never selected
  ground_clearance: float = 0.012  # [m] contacts must stay this far above the support
  wrap_offset: float = 0.015  # [m] half the index-middle spacing
  hysteresis: float = 0.01  # cost bonus for keeping the previous candidate
  # Contacts deeper than ``depth_free`` below the object's extent along the reach direction
  # force the fingers to straddle the object; penalise the excess depth.
  depth_free: float = 0.045  # [m]
  w_depth: float = 3.0  # [1/m]
  # The hand pinches well only up to about 55 mm (pad misalignment grows from ~20 to 35-50
  # degrees beyond, see ``tpg.select.pinch``). Without this term the width-mismatch term above
  # favours the widest candidates, because the open hand's span is about 100 mm.
  width_comfort: float = 0.055  # [m]
  w_wide: float = 3.0  # [1/m] penalty on width beyond ``width_comfort``
  # A grasp axis tilted out of the plane normal to the reach direction puts one contact low and
  # the other high; on a round object lying in an arbitrary pose the low finger then has to
  # pass under it. Prefer axes square to the reach direction.
  w_tilt: float = 0.2  # cost per unit |axis . u|
  # Cost per unit |axis_z| in the world. Used for a side approach to a tall object, where a
  # vertical grasp axis means pinching it between its cap and shoulder; negative values prefer
  # vertical axes (thumb on top of a handle, fingers under it).
  w_vertical: float = 0.0
  # Cost per metre between the grasp axis and the centre of mass. Used when an anchor steers
  # the grasp away from the centre of mass (a handle): among the candidates the anchor admits,
  # those nearer the centre of mass carry less gravity torque. On the frying pan the pinch held
  # at 132-143 mm from the centre of mass and never beyond 146 mm.
  w_com: float = 0.0
  # Cost per metre the centre of mass lies towards the ring / little-finger side of the hand.
  # Those fingers stay curled next to the middle finger; on a handle they must end up on the
  # free end, not over the pan (they pushed it 20-47 mm away while the fingers closed). For a
  # right hand with the fingers along -u and the thumb at the thumb contact, that side is
  # -(u x g).
  w_outward: float = 3.0
  # Lever grasp, for holding a long part level by one end (a pan by its handle): the thumb on
  # top, the index and middle fingers underneath, and the thumb contact moved ``thumb_lever``
  # along the part away from the centre of mass. The finger nearest the centre of mass then
  # pushes up and the thumb presses down further out, a lever of wrap_offset + thumb_lever
  # (15 + 25 mm) instead of 15 mm: about 3 N per finger for the 100 g pan instead of 6.5-8.7 N.
  # ``w_thumb_top`` is the cost per unit of the grasp axis pointing up (thumb below).
  thumb_lever: float = 0.0  # [m]
  w_thumb_top: float = 0.0
  outward_flip_from: float | None = 0.8  # [rad]
  outward_free: float = 0.04  # [m] no preference for grasps this close to the centre of mass (it cost 5 of 24 side reaches on the pringles can)


@dataclass
class ThreePointTarget:
  """World-frame interface I = (p1, p2, p3): thumb, index, middle."""

  index: int  # candidate (vertex) index in the heatmap
  points: np.ndarray  # (3,3)
  normals: np.ndarray  # (3,3) outward surface normals at the contacts
  axis: np.ndarray  # (3,) grasp axis g, thumb -> wrap centroid
  width: float
  score: float
  cost: float


def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
  return p @ T[:3, :3].T + T[:3, 3]


def _sum3(x: np.ndarray) -> np.ndarray:
  """Left-to-right sum of XYZ, avoiding a separate reduction per three-value row."""
  return x[:, 0] + x[:, 1] + x[:, 2]


def _norm3(x: np.ndarray) -> np.ndarray:
  return np.sqrt(_sum3(x * x))


def select_target(
  heatmap: Heatmap,
  scores: np.ndarray,
  T_world_object: np.ndarray,
  tips_world: np.ndarray,
  palm_finger_axis_world: np.ndarray,
  reach_dir_object: np.ndarray,
  ground_z: float,
  params: SelectParams | None = None,
  prev_index: int | None = None,
) -> ThreePointTarget | None:
  """Pick the three-point target for the current object and hand poses.

  Args:
    scores: per-candidate affordance (``heatmap.score`` or ``heatmap.steered(anchor)``).
    tips_world: (3,3) current thumb, index, middle fingertip positions.
    palm_finger_axis_world: unit vector along the extended fingers (palm z axis).
    reach_dir_object: unit reach direction u, fixed in the object frame.
    ground_z: height of the support surface in the world frame.
  Returns None when no candidate is admissible.
  """
  p = params or SelectParams()
  R = T_world_object[:3, :3]
  local_thumb, local_centroid, local_axis = heatmap.thumb, heatmap.centroid, heatmap.axis
  width = heatmap.width
  indices = None
  fast = os.getenv("TPG_FAST_SELECT") == "1"
  if fast:
    eligible = np.flatnonzero(scores >= p.min_score)
    if not eligible.size:
      return None
    # Preserve heatmap order for argmin ties. Avoid gathering nearly dense arrays.
    if eligible.size < .8 * len(scores):
      # Keep matrix products on the multi-row path even for one admissible point.
      indices = eligible if eligible.size > 1 else np.repeat(eligible, 2)
      local_thumb = local_thumb.take(indices, axis=0)
      local_centroid = local_centroid.take(indices, axis=0)
      local_axis = local_axis.take(indices, axis=0)
      width = width[indices]
      scores = scores[indices]
  thumb = _apply(T_world_object, local_thumb)
  centroid = _apply(T_world_object, local_centroid)
  axis = local_axis @ R.T
  u = R @ (reach_dir_object / np.linalg.norm(reach_dir_object))

  split = np.cross(u, axis)
  norm = _norm3(split)[:, None] if fast else np.linalg.norm(split, axis=1, keepdims=True)
  ok = norm[:, 0] > 0.2  # reach direction (almost) parallel to the grasp axis: cannot split
  split = split / np.maximum(norm, 1e-9)
  wrap_a = centroid + p.wrap_offset * split
  wrap_b = centroid - p.wrap_offset * split

  low = ground_z + p.ground_clearance
  ok &= (thumb[:, 2] > low) & (wrap_a[:, 2] > low) & (wrap_b[:, 2] > low)
  ok &= scores >= p.min_score
  if not ok.any():
    return None

  tip_thumb, tip_wrap = tips_world[0], tips_world[1:].mean(axis=0)
  span = np.linalg.norm(tip_wrap - tip_thumb)
  if fast:
    distance = _norm3(thumb - tip_thumb) + _norm3(centroid - tip_wrap)
  else:
    distance = np.linalg.norm(thumb - tip_thumb, axis=1) + np.linalg.norm(centroid - tip_wrap, axis=1)
  cost = (
    p.w_dist * distance
    - p.w_score * scores
    + p.w_palm * np.abs(axis @ palm_finger_axis_world)
    + p.w_width * np.abs(width - span)
  )
  # Even excluded contacts contribute to the object's extent along the approach.
  along = heatmap.thumb @ (R.T @ u)
  top = along.max()
  if indices is not None:
    along = along[indices]
  depth = top - np.minimum(along, local_centroid @ (R.T @ u))
  cost = cost + p.w_depth * np.clip(depth - p.depth_free, 0.0, None)
  cost = cost + p.w_wide * np.clip(width - p.width_comfort, 0.0, None)
  cost = cost + p.w_tilt * np.abs(axis @ u)
  if p.w_com != 0.0:
    cost = cost + p.w_com * axis_distance(heatmap.com, local_thumb, local_axis)
  if p.w_outward != 0.0:
    com_w = R @ heatmap.com + T_world_object[:3, 3]
    projection = -split * (com_w - centroid)
    toward = _sum3(projection) if fast else np.sum(projection, axis=1)
    if p.outward_flip_from is not None:
      # Where the grasp lies as seen from the centre of mass, measured from the outward radial
      # direction of the robot base (at the origin): beyond ``outward_flip_from`` on the
      # positive side the arm reaches that hand orientation only by winding round, and the
      # opposite one works better (frying pan handle, 140 episodes: 3 of 38 against 14 of 47).
      out = centroid - com_w
      angle = np.arctan2(com_w[0] * out[:, 1] - com_w[1] * out[:, 0], out[:, :2] @ com_w[:2])
      toward = np.where(angle > p.outward_flip_from, -toward, toward)
    cost = cost + p.w_outward * np.sign(toward) * np.clip(np.abs(toward) - p.outward_free, 0.0, None)
  if p.w_thumb_top != 0.0:
    cost = cost + p.w_thumb_top * axis[:, 2]
  if p.w_vertical != 0.0:
    cost = cost + p.w_vertical * np.abs(axis[:, 2])
  if prev_index is not None:
    if indices is None:
      cost[prev_index] -= p.hysteresis
    else:
      n = len(heatmap.thumb)
      if not -n <= prev_index < n:
        raise IndexError(f"previous candidate {prev_index} out of range for {n} candidates")
      cost[indices == prev_index % n] -= p.hysteresis
  cost = np.where(ok, cost, np.inf)
  i = int(np.argmin(cost))

  # Assign the two split targets to index/middle without crossing the fingers.
  straight = np.linalg.norm(wrap_a[i] - tips_world[1]) + np.linalg.norm(wrap_b[i] - tips_world[2])
  crossed = np.linalg.norm(wrap_b[i] - tips_world[1]) + np.linalg.norm(wrap_a[i] - tips_world[2])
  p_index, p_middle = (wrap_a[i], wrap_b[i]) if straight <= crossed else (wrap_b[i], wrap_a[i])

  index = i if indices is None else int(indices[i])
  n_thumb = R @ heatmap.thumb_normal[index]
  p_thumb = thumb[i]
  if p.thumb_lever > 0.0 and abs(axis[i, 2]) > 0.7:
    out = (centroid[i] - (R @ heatmap.com + T_world_object[:3, 3])) * np.array([1.0, 1.0, 0.0])
    if np.linalg.norm(out) > p.outward_free:
      p_thumb = thumb[i] + p.thumb_lever * out / np.linalg.norm(out)
  n_wrap = R @ heatmap.wrap_normal[index].mean(axis=0)
  n_wrap /= np.linalg.norm(n_wrap)
  return ThreePointTarget(
    index=index,
    points=np.stack([p_thumb, p_index, p_middle]),
    normals=np.stack([n_thumb, n_wrap, n_wrap]),
    axis=axis[i],
    width=float(width[i]),
    score=float(scores[i]),
    cost=float(cost[i]),
  )
