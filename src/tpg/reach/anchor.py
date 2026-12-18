"""Optional correction of a rough point in the object's local frame, in metres."""

import numpy as np


def inward_anchor(mesh, point, center, *, max_shift=0.030, center_tol=0.015, surface_tol=0.020):
  """Move towards the estimated mass centre, staying within the nearest solid chord.

  Use before ReachController.set_anchor. Preserve central clicks, ambiguous ray
  crossings, and clicks far outside the mesh. A hollow wall or a handle stops
  the correction at the middle of its own thickness, even if the centre is
  farther down the ray. The cap includes any distance from the click to the mesh.
  """
  p = np.asarray(point, float).copy()
  c = np.asarray(center, float)
  if p.shape != (3,) or c.shape != (3,) or not np.isfinite([p, c]).all():
    raise ValueError("Expected finite 3D object-frame coordinates")
  limits = np.array([max_shift, center_tol, surface_tol])
  if not np.isfinite(limits).all() or np.any(limits < 0):
    raise ValueError("Expected non-negative finite distances")
  delta = c - p
  distance = np.linalg.norm(delta)
  if distance <= center_tol or max_shift == 0:
    return p
  u = delta / distance
  # Start outside the bounding sphere so entry and exit can be paired even
  # for a point inside the mesh. Reject unpaired or tangent intersections.
  start = c - u * (np.linalg.norm(mesh.bounds - c, axis=1).max() + 0.001)
  hits, _, faces = mesh.ray.intersects_location(start[None], u[None], multiple_hits=True)
  if len(hits) == 0 or len(hits) % 2:
    return p
  depths = (hits - p) @ u
  order = np.argsort(depths)
  normals = mesh.face_normals[faces[order]] @ u
  if np.any(normals[::2] >= -1e-5) or np.any(normals[1::2] <= 1e-5):
    return p
  intervals = depths[order].reshape(-1, 2)
  outside = np.maximum(intervals[:, 0], -intervals[:, 1])
  i = int(np.argmin(outside))
  entry, exit_ = intervals[i]
  if outside[i] > surface_tol or exit_ <= 0:
    return p
  shift = min(max_shift, distance, (entry + exit_) / 2)
  if shift <= max(0.0, entry):
    return p
  return p + shift * u
