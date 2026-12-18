"""Geometry-only rough-click steering, with no simulator state or object identity."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tpg.reach.anchor import inward_anchor


def test_center_click_is_preserved_without_query():
  p = np.array([0.01, 0, 0])
  got = inward_anchor(None, p, np.zeros(3))
  np.testing.assert_array_equal(got, p)
  assert not np.shares_memory(got, p)


def test_long_object_limits_total_shift_including_click_noise():
  mesh = trimesh.creation.box([0.4, 0.04, 0.04])
  point = np.array([0.208, 0.003, 0.0])
  got = inward_anchor(mesh, point, np.zeros(3))
  assert np.linalg.norm(point - got) == pytest.approx(0.030)
  assert mesh.contains([got])[0]
  np.testing.assert_allclose(inward_anchor(mesh, point, np.zeros(3), max_shift=0.004), point)
  np.testing.assert_allclose(inward_anchor(mesh, [0.25, 0, 0], np.zeros(3)), [0.25, 0, 0])


def test_nearest_handle_wall_stops_at_its_own_midpoint():
  handle = trimesh.creation.box([0.006, 0.04, 0.10]).apply_translation([0.060, 0.0, 0.0])
  body = trimesh.creation.box([0.060, 0.080, 0.10])
  mesh = trimesh.util.concatenate([handle, body])
  np.testing.assert_allclose(
    inward_anchor(mesh, [0.070, 0, 0], np.zeros(3)), [0.060, 0, 0], atol=1e-6
  )
  # A click inside the opening, immediately behind the handle, stays put.
  np.testing.assert_allclose(inward_anchor(mesh, [0.056, 0, 0], np.zeros(3)), [0.056, 0, 0])


def test_hollow_center_and_rotated_frame():
  mesh = trimesh.creation.annulus(r_min=0.04, r_max=0.05, height=0.05, sections=64)
  transform = trimesh.transformations.rotation_matrix(0.75, [1.0, 2.0, 3.0])
  transform[:3, 3] = [0.25, -0.8, 0.75]
  mesh.apply_transform(transform)
  center = transform[:3, 3]
  u = transform[:3, 0]
  got = inward_anchor(mesh, center + 0.051 * u, center)
  assert 0.044 < np.linalg.norm(got - center) < 0.046
  assert mesh.contains([got])[0]


def test_unpaired_surface_is_ignored():
  ray = SimpleNamespace(intersects_location=lambda *a, **kw: (np.zeros((1, 3)), [0], [0]))
  mesh = SimpleNamespace(bounds=np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]), ray=ray)
  np.testing.assert_allclose(inward_anchor(mesh, [0.03, 0, 0], np.zeros(3)), [0.03, 0, 0])


@pytest.mark.parametrize("point", [[1.0, 2.0], [np.nan, 0, 0], [np.inf, 0, 0]])
def test_invalid_input_rejected(point):
  with pytest.raises(ValueError):
    inward_anchor(None, point, np.zeros(3))
  with pytest.raises(ValueError):
    inward_anchor(None, [0.02, 0, 0], np.zeros(3), max_shift=-0.1)
