import numpy as np
import pytest

from tpg.objects import ycb

pytestmark = pytest.mark.skipif(
  not (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists(),
  reason="YCB assets not built (run tpg.objects.ycb and scripts/build_heatmaps.py)",
)


def test_reach_converges_without_collision():
  from tpg.heatmap.affordance import Heatmap
  from tpg.reach.controller import ReachController
  from tpg.sim import scene

  asset = ycb.load("tomato_soup_can")
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
  min_dist, status = np.inf, None
  for _ in range(600):
    qdot, status = ctrl.step(q, T)
    assert np.all(np.abs(qdot) <= ctrl.v_max + 1e-6)
    q = q + qdot * ctrl.p.dt
    min_dist = min(min_dist, status.min_distance)
    if status.handoff:
      break
  assert status.handoff and status.converged
  assert status.tip_error.max() < ctrl.p.handoff_tol
  assert min_dist > 0.003  # stays clear of the object and the support
  assert np.all(q >= ctrl.q_min - 1e-6) and np.all(q <= ctrl.q_max + 1e-6)


def test_reach_follows_a_moved_object():
  from tpg.heatmap.affordance import Heatmap
  from tpg.reach.controller import ReachController
  from tpg.sim import scene

  asset = ycb.load("tomato_soup_can")
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"))
  q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
  status = None
  for k in range(900):
    xy = [0.42, 0.03] if k < 150 else [0.38, -0.06]  # the object jumps mid-reach
    qdot, status = ctrl.step(q, scene.resting_pose(asset, xy, yaw=0.5))
    q = q + qdot * ctrl.p.dt
    if k > 150 and status.handoff:
      break
  assert status.converged
