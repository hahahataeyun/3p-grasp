import numpy as np
import pytest
import trimesh

from tpg.heatmap.affordance import axis_distance, compute_heatmap, long_axis_field


def _dense(mesh: trimesh.Trimesh, edge: float = 0.004) -> trimesh.Trimesh:
  v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=edge)
  return trimesh.Trimesh(v, f, process=True)


@pytest.fixture(scope="module")
def cylinder():
  return _dense(trimesh.creation.cylinder(radius=0.033, height=0.10, sections=64))


@pytest.fixture(scope="module")
def box():
  return _dense(trimesh.creation.box(extents=(0.04, 0.09, 0.17)))


def test_long_axis_follows_cylinder_axis(cylinder):
  v, n = cylinder.vertices, cylinder.vertex_normals
  side = (np.abs(v[:, 2]) < 0.03) & (np.abs(n[:, 2]) < 0.1)
  t = long_axis_field(v, n)
  assert np.median(np.abs(t[side, 2])) > 0.95


def test_cylinder_side_scores_high_and_caps_low(cylinder):
  hm = compute_heatmap(cylinder, np.zeros(3))
  v, n = cylinder.vertices, cylinder.vertex_normals
  side_mid = (np.abs(v[:, 2]) < 0.015) & (np.abs(n[:, 2]) < 0.1)
  cap = np.abs(n[:, 2]) > 0.9
  assert np.median(hm.score[side_mid]) > 0.8
  # Cap-to-cap is 100 mm, beyond the hand's aperture.
  assert np.median(hm.score[cap]) < 0.5
  # Wrap contacts spread lengthwise and stay antipodal to the thumb.
  best = np.argmax(hm.score)
  assert abs(hm.wrap[best, 0, 2] - hm.wrap[best, 1, 2]) > 0.02
  assert np.dot(hm.axis[best], -hm.thumb_normal[best]) > 0.95


def test_box_grasps_across_a_feasible_dimension(box):
  hm = compute_heatmap(box, np.zeros(3))
  best = np.argmax(hm.score)
  # The 170 mm dimension exceeds the aperture; 40 mm and 90 mm are both feasible.
  assert abs(hm.thumb_normal[best, 2]) < 0.1
  assert min(abs(hm.width[best] - 0.04), abs(hm.width[best] - 0.09)) < 0.005
  assert abs(hm.thumb[best, 2]) < 0.03  # grasp axis passes near the centre of mass
  top = np.abs(box.vertex_normals[:, 2]) > 0.9
  assert hm.score[top].max() < 0.05


def test_steering_moves_the_peak(box):
  hm = compute_heatmap(box, np.zeros(3))
  anchor = np.array([0.0, 0.0, 0.06])
  steered = hm.steered(anchor)
  default_best, steered_best = np.argmax(hm.score), np.argmax(steered)
  assert hm.thumb[steered_best, 2] > hm.thumb[default_best, 2] + 0.03
  assert axis_distance(anchor, hm.thumb[steered_best], hm.axis[steered_best]) < 0.015
  # Anchor at the centre of mass recovers the default heatmap.
  np.testing.assert_allclose(hm.steered(hm.com), hm.score)
