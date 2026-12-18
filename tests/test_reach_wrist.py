"""Soft approach posture preference for RB-Y1, independent of carry and grasp."""
import numpy as np
import pytest

from tpg.reach.controller import ReachParams, _reach_wrist_cost


@pytest.mark.parametrize('value', [False, True, '55', float('nan'), float('inf'), -1., 111.])
def test_invalid_wrist(value):
  with pytest.raises(ValueError, match='wrist_flex_deg'):
    ReachParams(wrist_flex_deg=value)


@pytest.mark.parametrize('index', [5, 6, 11])
@pytest.mark.parametrize('angle,weight,return_speed', [
    (40., 0., 0.), (49., 3., 0.), (55., 6., 0.), (60., 6., np.deg2rad(5.)), (100., 6., .25)])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_only_named_wrist_is_affected(index, angle, weight, return_speed, sign):
  p = ReachParams(wrist_flex_deg=55)
  names = ('other',)*index + ('right_arm_5', 'right_arm_6')
  n = len(names) + 12
  H, g = np.zeros((n, n)), np.zeros(n)
  q = np.full(n, sign * np.deg2rad(angle))
  _reach_wrist_cost(H, g, q, names, p)
  w = p.w_damp * weight
  e = np.eye(n)[index]
  np.testing.assert_allclose(H, w * np.outer(e, e), atol=1e-14)
  np.testing.assert_allclose(g, sign * w * return_speed * e, atol=1e-14)


def test_optional_and_model_specific():
  _reach_wrist_cost(None, None, None, (), ReachParams())
  with pytest.raises(ValueError, match='right_arm_5'):
    _reach_wrist_cost(None, None, None, (), ReachParams(wrist_flex_deg=40))
