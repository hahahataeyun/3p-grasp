"""Fingertip speed modulation before the reach QP, without a simulator or robot."""

from types import SimpleNamespace

import numpy as np
import pytest

from tpg.reach import controller as reach


@pytest.mark.parametrize("settings", [
  dict(far_speed_scale=.99), dict(far_speed_scale=1.51), dict(far_speed_scale=np.nan),
  dict(far_speed_scale=np.inf), dict(far_speed_near=-.001), dict(far_speed_near=np.nan),
  dict(far_speed_full=np.inf), dict(far_speed_full=np.nan), dict(far_speed_full=.10),
  dict(far_speed_near=.25, far_speed_full=.2),
])
def test_invalid_params(settings):
  with pytest.raises(ValueError, match="far_speed"):
    reach.ReachParams(**settings)


@pytest.mark.parametrize(("distance", "weight"), [
  (0., 0.), (.1, 0.), (.13, .15625), (.16, .5), (.19, .84375), (.22, 1.), (.35, 1.),
])
def test_smoothstep_and_nearest_tip(distance, weight):
  p = reach.ReachParams(far_speed_scale=1.5)
  far = np.full(3, .5)
  for tip in range(3):
    errors = far.copy()
    errors[tip] = distance
    expected = 1. + .5 * weight
    assert reach.far_speed_factor(p, errors) == pytest.approx(expected)
    assert reach.far_speed_factor(p, errors, far) == pytest.approx(expected)
    assert reach.far_speed_factor(p, far, errors) == pytest.approx(expected)
    assert reach.far_speed_factor(reach.ReachParams(), errors) == 1.


def test_solve_uses_final_standoff_and_explicit_via_only(monkeypatch):
  # Stop at the desired speed calculation. No MuJoCo model or QP allocation required.
  class Captured(Exception):
    pass

  calls = []
  speed = reach._speed

  def capture(err, v_const, delta):
    calls.append((err.copy(), v_const, delta))
    raise Captured

  monkeypatch.setattr(reach, "_speed", capture)
  target = SimpleNamespace(index=0, points=np.zeros((3, 3)), normals=np.tile([1., 0., 0.], (3, 1)))
  monkeypatch.setattr(reach, "select_target", lambda *a, **kw: target)
  ctrl = SimpleNamespace(p=reach.ReachParams(), _set_state=lambda *args: None,
                         tip_positions=lambda: np.zeros((3, 3)), data=SimpleNamespace(site_xmat=[np.eye(3)]),
                         palm=0, heatmap=None, _scores=None, reach_dir_object=np.array([0., 0., 1.]),
                         select_params=None, _prev_index=None, _via_index=None, via_offset=None)
  ctrl._standoff = reach.ReachController._standoff.__get__(ctrl)
  target.points[:, 0] = .35
  offset = np.array([reach.THUMB_STANDOFF, reach.WRAP_STANDOFF, reach.WRAP_STANDOFF])

  def solve():
    with pytest.raises(Captured):
      reach.ReachController._solve(ctrl, np.empty(0), np.eye(4), .02)
    return calls[-1]

  err, v, delta = solve()
  expected_err = np.linalg.norm(target.points + offset[:, None]*target.normals + [0., 0., ctrl.p.via_dist], axis=1)
  np.testing.assert_array_equal(speed(err, v, delta), speed(expected_err, ctrl.p.v_const, ctrl.p.delta_x))
  ctrl.p = reach.ReachParams(far_speed_scale=1.4)
  assert solve()[1] == pytest.approx(1.4 * ctrl.p.v_const)
  ctrl.via_offset = np.array([-.32, 0., 0.])
  assert solve()[1] == ctrl.p.v_const
  # Reselect to a closer final target while the explicit waypoint is still far away.
  target.index += 1
  target.points[0, 0] = .09 - offset[0]
  ctrl.via_offset = np.array([.4, 0., 0.])
  assert solve()[1] == ctrl.p.v_const
  target.points[0, 0] = .16 - offset[0]
  assert solve()[1] == pytest.approx(1.2 * ctrl.p.v_const)
