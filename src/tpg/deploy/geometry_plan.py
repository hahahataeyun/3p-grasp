"""Common grasp defaults from a measured mesh pose. Coordinates are in metres."""

from itertools import product

import numpy as np

from tpg.reach.approach import ApproachParams
from tpg.rl.handoff import WRAP_STANDOFF


def _fixture_top(box, centre, relative_xy, ground):
  """Top of a nearby side fixture in the transverse plane through centre."""
  R = np.asarray(box.get("rot", np.eye(3)), float).reshape(3, 3)
  half = np.asarray(box["half"], float)
  delta = np.asarray(box["centre"], float) - centre
  bounds = np.abs(R) @ half
  if np.any(abs(delta[:2]) > bounds[:2] + np.max(abs(relative_xy), axis=0) + WRAP_STANDOFF):
    return None
  if delta[2] > bounds[2] or centre[2] + delta[2] + bounds[2] <= ground:
    return None
  # The longest horizontal projection defines the run of the fixture.
  run = R[:2, np.argmax(half * np.linalg.norm(R[:2], axis=0))]
  run = run / np.linalg.norm(run)
  across = np.array([-run[1], run[0]])
  # Intersect the 12 OBB edges with the plane. In particular, don't use
  # the high end of a ramp when the target is standing at its low end.
  corners = np.array(list(product((-1, 1), repeat=3))) * half @ R.T + delta
  a = np.array([i for j in (1, 2, 4) for i in range(8) if not i & j])
  b = a + np.repeat([1, 2, 4], 4)
  d = corners[:, :2] @ run
  cross = (d[a] * d[b] <= 0) & (d[a] != d[b])
  if not cross.any():
    return None
  a, b = a[cross], b[cross]
  section = corners[a] + (d[a] / (d[a] - d[b]))[:, None] * (corners[b] - corners[a])
  span = section[:, :2] @ across
  if span.min() <= 0 <= span.max():  # support underneath the target
    return None
  side = np.sign(span[0])
  gap = np.min(side * span) - np.max(relative_xy @ (side * across))
  if gap > WRAP_STANDOFF or section[:, 2].min() > 0:
    return None
  return float(centre[2] + section[:, 2].max())


def geometry_plan(asset, pose, plan=None, *, fixtures=(), ground_z=None):
  """Build a grasp plan without task labels. Explicit plan fields take precedence.

  An anchor is an object-frame point. An anchor_world is a world-axis offset
  from the object origin, and takes priority at execution in retail_pick.
  Optional fixtures are world-space OBBs. Use the same support ground_z
  as the reach controller when the simulator provides it.
  With anchor_refine in (0, 1], treat the point as approximate. A local
  correction of at most half a sigma decays for distant parts like handles.
  """
  result = dict(plan or {})
  rotation = np.asarray(pose, float)[:3, :3]
  vertices = np.asarray(asset.mesh().vertices, float)
  world = vertices @ rotation.T  # translation cancels in spans
  # Match the six horizontal directions used to classify tall objects in
  # choose_reach_direction. Measure the mesh rather than rotating a box.
  azimuth = np.arange(6) * np.pi / 6
  axes = np.stack((np.cos(azimuth), np.sin(azimuth)))
  width = float(np.ptp(world[:, :2] @ axes, axis=0).min())
  height = float(np.ptp(world[:, 2]))

  def merge(key, **defaults):
    explicit = result.get(key) or {}
    result[key] = defaults | {k: v for k, v in explicit.items() if v is not None}

  merge("approach_overrides", w_facing=1.0, max_facing_angle=0.6, n_side=24, side_elevation=0.12)
  merge("select_overrides", width_comfort=float(np.clip(width, 0.05, 0.085)))
  merge("reach_overrides", anchor_w_com=5.0)
  approach = ApproachParams(**result["approach_overrides"])
  tall = height > approach.tall and height > approach.tall_ratio * width
  for key, default in (("approach", "auto"), ("lift", 0.03 if tall else 0.06), ("sigma", 0.03)):
    if result.get(key) in (None, ""):
      result[key] = default

  for key in ("anchor", "anchor_world"):
    value = result.get(key)
    if value is None or np.size(value) == 0 or (isinstance(value, str) and not value):
      result.pop(key, None)
      continue
    point = np.asarray(value, float)
    if point.shape != (3,) or not np.isfinite(point).all():
      raise ValueError(f"{key} must contain three finite coordinates")
    result[key] = point.tolist()
  centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
  default_anchor = "anchor" not in result and "anchor_world" not in result
  if default_anchor:
    result["anchor"] = centre.tolist()
  refine = float(result.get("anchor_refine", 0.))
  if not 0. <= refine <= 1.:
    raise ValueError("anchor_refine must be between 0 and 1")
  if refine:
    from tpg.select.three_point import SelectParams

    sigma = float(result["sigma"])
    if not np.isfinite(sigma) or sigma <= 0:
      raise ValueError("anchor_refine requires a finite positive sigma")
    world_offset = "anchor_world" in result
    raw = rotation.T @ result["anchor_world"] if world_offset else np.asarray(result["anchor"])
    aim = centre.copy()
    if tall and result["approach"] in ("auto", "side"):
      # Favour the upper half of the side while keeping the lower of the
      # two split contacts below the mid-plane on a vertical object.
      gap = result["select_overrides"].get("wrap_offset", SelectParams.wrap_offset)
      aim += rotation[2] * min(.5 * gap, .25 * height)
    delta = aim - raw
    distance = float(np.linalg.norm(delta))
    blend = min(np.exp(-.5 * (distance / sigma) ** 2), .5 * sigma / max(distance, 1e-12))
    adjusted = raw + refine * blend * delta
    if world_offset:
      result["anchor_world"] = (rotation @ adjusted).tolist()
    else:
      result["anchor"] = adjusted.tolist()
  if fixtures and tall and result["approach"] in ("auto", "side"):
    from tpg.select.three_point import SelectParams

    origin = np.asarray(pose, float)[:3, 3]
    centre_w = rotation @ centre + origin
    relative = world - rotation @ centre
    ground = float(ground_z) if ground_z is not None else origin[2] + world[:, 2].min()
    tops = (_fixture_top(b, centre_w, relative[:, :2], ground) for b in fixtures)
    rail = max((z for z in tops if z is not None), default=ground)
    # Follow the most upright local axis of a tilted standing object.
    axis = int(np.argmax(abs(rotation[2])))
    up = rotation[2, axis]
    top = centre_w[2] + abs(up) * np.ptp(vertices[:, axis]) / 2
    split = result["select_overrides"].get("wrap_offset", SelectParams.wrap_offset)
    pad = .0105  # largest Wuji fingertip pad offset
    clearance = rail - ground + .003
    exposed = top - rail
    if clearance > ApproachParams.side_ground_clearance and exposed >= 2 * (split + pad):
      if default_anchor:
        # Lowest centre accommodating both pads keeps the grasp near COM.
        point = np.asarray(result["anchor"])
        point[axis] += max(0., rail + split + pad - (rotation @ point + origin)[2]) / up
        result["anchor"] = point.tolist()
      if (plan or {}).get("sigma") in (None, ""):
        result["sigma"] = float(min(.03, (exposed - pad) / 2))
      result["approach_overrides"].setdefault("side_ground_clearance", clearance)
      result["reach_overrides"].setdefault("neighbour_standoff", True)
  return result
