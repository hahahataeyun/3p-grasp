from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tpg.reach import controller as rc


def target():
  return SimpleNamespace(index=2, points=np.array([[0., 0., 0.], [0., .04, 0.], [0., -.04, 0.]]),
                         normals=np.tile([1., 0., 0.], (3, 1)), axis=np.array([1., 0., 0.]))


def obstacle(points, R=None, t=None, hulls=()):
  R = np.eye(3) if R is None else R
  t = np.zeros(3) if t is None else t
  p = (np.asarray(points) - t) @ R
  return dict(points=p, tree=cKDTree(p), R=R, t=t, hulls=hulls)


def test_swept_offsets():
  # A thin obstacle is crossed before the nominal final pose. The other
  # obstacle sits just off the sweep and must leave the middle finger free.
  nb = obstacle([[.019, 0, 0], [.021, .04, 0], [.02, -.04, .012]],
                R=np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), t=np.array([.3, .4, .2]))
  np.testing.assert_allclose(rc._neighbour_standoff(target(), [nb]), [.008, .010, .040])
  closer = obstacle([[.013, 0, 0], [.024, -.04, .006]])
  for items in ([nb, closer], [closer, nb]):
    np.testing.assert_allclose(rc._neighbour_standoff(target(), items),
                               [.006, .010, .024 - np.sqrt(.011**2 - .006**2)])


def test_inside_and_unbounded_legacy_planes():
  nb = obstacle([[-.06, -.02, -.06], [.06, .02, .06]], hulls=[(np.eye(3), np.full(3, .06))])
  np.testing.assert_allclose(rc._neighbour_standoff(target(), [nb]), [.006, .04, .04])


def test_candidate_cache_and_opt_in():
  with pytest.raises(ValueError, match="neighbour_standoff"):
    rc.ReachParams(neighbour_standoff="false")
  c = rc.ReachController.__new__(rc.ReachController)
  c.n, c.p = 25, rc.ReachParams()
  c.reset()
  c.reach_dir_object = np.array([0., 0., 1.])
  c.neighbours = [obstacle([[.019, .04, 0]])]
  g, R = target(), np.eye(3)
  np.testing.assert_allclose(c._standoff(g, R), [.025, .04, .04])
  c.p = rc.ReachParams(neighbour_standoff=True)
  np.testing.assert_allclose(c._standoff(g, R), [.025, .008, .04])
  g.points = g.points[[0, 2, 1]] + [.001, 0, 0]
  np.testing.assert_allclose(c._standoff(g, R), [.025, .04, .008])
  g.index += 1
  np.testing.assert_allclose(c._standoff(g, R), [.025, .04, .007])
  c.reset()
  assert not c._standoffs
  c._standoff(g, R)
  c.heatmap = SimpleNamespace(thumb=[0], score=np.ones(1))
  c.anchor_object, c._open = None, np.ones(1)
  c.set_neighbours([])
  assert not c._standoffs
  np.testing.assert_allclose(c._standoff(g, R), [.025, .04, .04])
