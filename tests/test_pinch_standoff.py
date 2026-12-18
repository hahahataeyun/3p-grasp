from types import SimpleNamespace as NS

import numpy as np
import pytest

from tpg.reach.controller import ReachController, ReachParams
from tpg.select import pinch


def offsets(blend, width=.065, cap=(.025, .04, .04)):
  # The separation of the two wrap points should not inflate grip width.
  points = np.array([[0., 0, 0], [width, -.015, 0], [width, .015, 0]])
  c = ReachController.__new__(ReachController)
  c.p = ReachParams(pinch_standoff=blend, neighbour_standoff=True)
  if blend:
    c._pinch = NS(widths=np.array([.065]), scale=np.array([[.012, .009, .022]]))
    c._pinch.lookup = lambda w: pinch.PinchLibrary.lookup(c._pinch, w)
  ceiling = np.array(cap)
  c._standoffs = {1: ceiling}
  c.neighbours = [object()]
  c.reach_dir_object = np.array([0., 0., -1.])
  result = c._standoff(NS(index=1, points=points, axis=np.array([1., 0., 0.])), np.eye(3))
  np.testing.assert_array_equal(ceiling, cap)
  return result


@pytest.mark.parametrize("invalid", [-1e-3, 1.01, np.inf, np.nan, True, "0.5", None])
def test_pinch_fraction(invalid):
  with pytest.raises(ValueError, match="pinch_standoff"):
    ReachParams(pinch_standoff=invalid)


def test_width_uses_midpoint_and_does_not_extrapolate():
  np.testing.assert_allclose(offsets(1), [.012, .009, .022])
  np.testing.assert_allclose(offsets(.5), [.0185, .0245, .031])
  np.testing.assert_array_equal(offsets(1, width=.08), offsets(0))
  np.testing.assert_array_equal(offsets(1, width=.04), offsets(0))


def test_obstacle_wins_and_defaults_need_no_library():
  np.testing.assert_allclose(offsets(1, cap=(.005, .04, .017)), [.005, .009, .017])
  np.testing.assert_allclose(offsets(.5, cap=(.005, .04, .017)), [.005, .0245, .017])
  np.testing.assert_array_equal(offsets(0), [.025, .04, .04])


def test_no_silent_offline_optimization_when_cache_missing(monkeypatch, tmp_path):
  monkeypatch.setattr(pinch, "CACHE", tmp_path / "absent")
  with pytest.raises(FileNotFoundError, match="precomputed"):
    ReachController(None, None, ReachParams(pinch_standoff=.5))


@pytest.mark.parametrize("invalid", [-.01, 2.01, np.inf, np.nan, True, "1", None])
def test_thumb_weight(invalid):
  with pytest.raises(ValueError, match="thumb_pad_weight"):
    ReachParams(thumb_pad_weight=invalid)


def test_thumb_cost_cannot_reward_normal_motion():
  from tpg.reach.controller import _thumb_pad_cost

  normal = np.array([1., -2., 2.]) / 3.
  side = np.array([0., 1., 1.]) / np.sqrt(2)
  for length in (.005, .08):
    weights = []
    for retreat in (-.03, .09):
      H = np.zeros((3, 3))
      g = np.zeros(3)
      _thumb_pad_cost(H, g, np.eye(3), side * length + normal * retreat, normal, .75)
      np.testing.assert_allclose(H @ normal, 0., atol=1e-14)
      np.testing.assert_allclose(g, -.75 * min(.06, 3 * length) * side, atol=1e-14)
      assert np.linalg.eigvalsh(H).min() >= -1e-14
      weights.append((H, g))
    np.testing.assert_array_equal(weights[0][0], weights[1][0])
    np.testing.assert_allclose(weights[0][1], weights[1][1], atol=1e-14)
