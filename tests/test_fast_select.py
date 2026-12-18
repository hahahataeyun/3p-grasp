"""Selection must retain the original indices, contact geometry, depth and hysteresis."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tpg.heatmap.affordance import Heatmap
from tpg.objects import ycb
from tpg.select.three_point import SelectParams, select_target


def compare(monkeypatch, *args):
  monkeypatch.delenv("TPG_FAST_SELECT", raising=False)
  original = select_target(*args)
  monkeypatch.setenv("TPG_FAST_SELECT", "1")
  fast = select_target(*args)
  if original is None:
    assert fast is None
  else:
    assert fast.index == original.index
    for attr in ("points", "normals", "axis", "width", "score", "cost"):
      np.testing.assert_array_equal(getattr(fast, attr), getattr(original, attr))
  return fast


def fixture_map():
  thumb = np.zeros((8, 3))
  thumb[:, 2] = .05
  axis = np.tile([1., 0., 0.], (8, 1))
  return SimpleNamespace(thumb=thumb, centroid=thumb + .04 * axis, axis=axis, width=np.full(8, .04),
                         com=np.zeros(3), thumb_normal=-axis, wrap_normal=np.repeat(axis[:, None], 2, axis=1))


def run(monkeypatch, h, s, prev=None):
  p = SelectParams(w_outward=0., w_width=0., w_dist=0.)
  up = np.array([0., 0., 1.])
  return compare(monkeypatch, h, s, np.eye(4), np.zeros((3, 3)), -up, up, 0., p, prev)


def test_depth_uses_full_extent(monkeypatch):
  h = fixture_map()
  h.thumb[0, 2] = h.centroid[0, 2] = .19  # excluded but sets the depth reference
  h.thumb[5, 2] = h.centroid[5, 2] = .08
  scores = np.zeros(8)
  scores[[2, 5]] = [.9, .8]
  assert run(monkeypatch, h, scores).index == 5
  h.thumb[0, 2] = h.centroid[0, 2] = .08
  assert run(monkeypatch, h, scores).index == 2


@pytest.mark.parametrize(("prev", "expected"), [(None, 2), (1, 2), (5, 5), (-3, 5), (7, 2)])
def test_original_index_hysteresis_and_ties(monkeypatch, prev, expected):
  h = fixture_map()
  scores = np.zeros(8)
  scores[[2, 5]] = .2  # exactly the threshold
  assert run(monkeypatch, h, scores, prev).index == expected
  scores[2] = 0.
  assert run(monkeypatch, h, scores, prev).index == 5
  scores[5] = 0.
  assert run(monkeypatch, h, scores, prev) is None


def test_ground_and_parallel_rejection(monkeypatch):
  h = fixture_map()
  h.thumb[4, 2] = .012
  h.axis[6] = [0., 0., -1.]
  scores = np.zeros(8)
  scores[[4, 6]] = .99
  assert run(monkeypatch, h, scores, 4) is None


def test_real_heatmap_randomized_queries(monkeypatch):
  try:
    h = Heatmap.load(ycb.load("sugar_box").dir / "heatmap.npz")
  except FileNotFoundError:
    pytest.skip("needs the YCB assets and heatmaps (see README)")
  rng = np.random.default_rng(1652)
  for j in range(32):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    T[:3, 3] = [.4, 0., rng.uniform(.03, .16)]
    tips = T[:3, 3] + rng.normal(size=(3, 3)) * .045
    scores = h.steered(h.thumb[int(h.score.argmax())], .02) if j % 2 else rng.uniform(.1, 1., len(h.thumb))
    p = SelectParams(w_com=4., w_vertical=-.3, w_thumb_top=.1, thumb_lever=.02,
                     outward_flip_from=.8 if j % 3 else None)
    compare(monkeypatch, h, scores, T, tips, T[:3, 2], rng.normal(size=3), 0., p, int(scores.argmax()))
