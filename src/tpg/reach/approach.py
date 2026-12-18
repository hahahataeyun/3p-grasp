"""Choice of the reach direction: from above, or from the side.

The reach direction u is fixed in the object frame (it follows the tracked pose) and shapes the
whole grasp: candidates whose grasp axis runs along u are excluded, the index / middle contacts
are split along u x g, the fingers come in along -u. Always using "up" means a standing can is
pinched over its top and a handle can only be pinched across its width. Here u is chosen per
object pose among "up" and a ring of horizontal directions, by the selection cost of the best
candidate each direction admits plus a prior for the direction facing the robot and for the
object's height.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from tpg.select.three_point import select_target


@dataclass(frozen=True)
class ApproachParams:
  n_side: int = 12  # horizontal directions tried
  side_elevation: float = 0.35  # the side directions point 20 degrees upwards [rad]
  side_ground_clearance: float = 0.045  # [m] contacts this far above the table for a side approach
  w_vertical_tall: float = 0.5  # tall object from the side: no cap-to-shoulder pinches
  w_vertical_flat: float = -0.15  # low object from the side (a handle): thumb on top, fingers under
  tall: float = 0.09  # [m] objects at least this tall ...
  tall_ratio: float = 1.2  # ... and this many times taller than their narrowest horizontal extent prefer the side
  w_mode: float = 0.12  # cost added to the non-preferred mode
  w_facing: float = 0.10  # cost per unit (1 - cos) between a side direction and the direction to the robot
  max_facing_angle: float = 1.75  # [rad] side directions further than this from the robot are not used


def object_height(asset, T: np.ndarray) -> float:
  verts = np.asarray(asset.mesh().vertices) @ T[:3, :3].T
  return float(np.ptp(verts[:, 2]))


def choose_reach_direction(ctrl, asset, T: np.ndarray, q: np.ndarray, *, force: str = "auto", rng=None,
                           params: ApproachParams | None = None, base_select=None) -> str | None:
  """Sets ``ctrl.reach_dir_object`` and ``ctrl.select_params`` for the object pose ``T`` and the
  robot configuration ``q``; returns "top", "side" or None when nothing is graspable.

  ``force``: "top" / "side" restrict the choice. With ``rng`` (dataset generation) the mode is
  drawn at random among the feasible ones instead of taking the cheaper.
  """
  p = params or ApproachParams()
  base = base_select if base_select is not None else getattr(ctrl, "_base_select", None) or ctrl.select_params
  ctrl._base_select = base
  base = replace(base, w_com=getattr(ctrl, "anchor_w_com", 0.0))
  ctrl._set_state(q, T)
  tips = ctrl.tip_positions()
  palm_axis = ctrl.data.site_xmat[ctrl.palm].reshape(3, 3)[:, 2]
  R = T[:3, :3]
  centre = R @ (0.5 * (asset.bbox_min + asset.bbox_max)) + T[:3, 3]
  to_robot = -centre[:2] / max(float(np.linalg.norm(centre[:2])), 1e-9)
  verts = np.asarray(asset.mesh().vertices) @ R.T
  height = float(np.ptp(verts[:, 2]))
  # "Tall": standing higher than it is wide (a can, a bottle), not merely thick (a pan).
  across = min(float(np.ptp(verts[:, :2] @ d)) for d in (np.array([np.cos(a), np.sin(a)]) for a in np.arange(6) * np.pi / 6))
  prefer_side = height > p.tall and height > p.tall_ratio * across

  options = []
  if force in ("auto", "top"):
    options.append(("top", np.array([0.0, 0.0, 1.0]), base, 0.0 if not prefer_side else p.w_mode))
  if force in ("auto", "side"):
    side_select = replace(base, ground_clearance=p.side_ground_clearance if prefer_side else 0.03,
                          w_vertical=p.w_vertical_tall if prefer_side else p.w_vertical_flat)
    for az in np.arange(p.n_side) * 2 * np.pi / p.n_side:
      d = np.array([np.cos(az), np.sin(az)])
      angle = float(np.arccos(np.clip(d @ to_robot, -1.0, 1.0)))
      if angle > p.max_facing_angle:
        continue
      u = np.array([d[0] * np.cos(p.side_elevation), d[1] * np.cos(p.side_elevation), np.sin(p.side_elevation)])
      prior = p.w_facing * (1.0 - np.cos(angle)) + (0.0 if prefer_side else p.w_mode)
      options.append(("side", u, side_select, prior))

  best: dict[str, tuple] = {}
  for mode, u, sel, prior in options:
    target = select_target(ctrl.heatmap, ctrl._scores, T, tips, palm_axis, R.T @ u, ground_z=ctrl.p.ground_z, params=sel)
    if target is None:
      continue
    cost = target.cost + prior
    if mode not in best or cost < best[mode][0]:
      best[mode] = (cost, u, sel)
  if not best:
    return None
  if rng is not None and len(best) > 1 and force == "auto":
    mode = "side" if rng.random() < (0.6 if prefer_side else 0.2) else "top"
  else:
    mode = min(best, key=lambda m: best[m][0])
  _, u, sel = best[mode]
  ctrl.reach_dir_object = R.T @ u
  ctrl.select_params = sel
  ctrl._prev_index = None
  return mode
