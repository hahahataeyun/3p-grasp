"""A partly triangulated solid must retain its isolated faces for probe and collision tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tpg.reach import controller as rc


@pytest.fixture
def pyramid(tmp_path):
  # Only the square base has a coplanar neighbour. Its halfspace alone
  # would make anything above z=0 appear to lie inside this part.
  vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1]]) * 0.1
  path = tmp_path / "pyramid.obj"
  trimesh.convex.convex_hull(vertices).export(path)
  asset = SimpleNamespace(name="synthetic_pyramid", collision_paths=[path], dir=tmp_path)
  hm = SimpleNamespace(thumb=vertices, thumb_normal=np.tile([0.0, 0.0, -1.0], (len(vertices), 1)))
  return asset, hm


def test_sides_and_collision_sign(pyramid, monkeypatch):
  monkeypatch.delenv("TPG_FULL_HULL_PLANES", raising=False)
  legacy = rc._object_collision_cloud(*pyramid)
  monkeypatch.setenv("TPG_FULL_HULL_PLANES", "1")
  full = rc._object_collision_cloud(*pyramid)
  np.testing.assert_array_equal(full[0], legacy[0])
  np.testing.assert_array_equal(full[1], legacy[1])
  probes = np.array(
    [
      [0.0, 0.0, 0.05],
      [0.08, 0.0, 0.05],
      [0.0, 0.08, 0.05],
      [-0.08, 0.0, 0.05],
      [0.0, -0.08, 0.05],
      [0.0, 0.0, -0.05],
    ]
  )
  assert len(legacy[2][0][0]) == 1
  np.testing.assert_array_equal(rc._inside_planes(probes, *legacy[2][0]), [1, 1, 1, 1, 1, 0])
  assert len(full[2][0][0]) == 5
  np.testing.assert_array_equal(rc._inside_planes(probes, *full[2][0]), [1, 0, 0, 0, 0, 0])
  # Closest scan normal alone points the wrong way on an open mesh.
  for i, sign in ((0, -1), (1, 1)):
    _, distance, _ = rc._cloud_contact(
      probes, np.zeros((1, 3)), np.array([[0.0, 0.0, -1.0]]), full[2], i, 0, 0.05
    )
    assert distance == sign * 0.05


def test_neighbour_cache_and_probe_coverage(pyramid, monkeypatch):
  asset, hm = pyramid
  monkeypatch.setattr(rc, "_NEIGHBOUR_CLOUDS", {})
  monkeypatch.setattr(rc.Heatmap, "load", lambda _: hm)
  monkeypatch.setenv("TPG_FULL_HULL_PLANES", "0")
  legacy = rc._neighbour_cloud(asset)
  monkeypatch.setenv("TPG_FULL_HULL_PLANES", "1")
  full = rc._neighbour_cloud(asset)
  assert full is not legacy and full is rc._neighbour_cloud(asset)
  assert len(full[2][0][0]) == 5
  # Force the scan-normal gate to pass both points. Only the first lies in the hull.
  from scipy.spatial import cKDTree

  points = np.zeros((1, 3))
  cloud = points, np.array([[0.0, 0.0, -1.0]]), full[2], cKDTree(points)
  monkeypatch.setattr(rc, "_neighbour_cloud", lambda _: cloud)
  probes = np.array([[0.0, 0.0, 0.05], [0.08, 0.0, 0.05]])
  h = SimpleNamespace(
    thumb=probes,
    thumb_normal=np.zeros_like(probes),
    score=np.ones(2),
    wrap=np.repeat(probes[:, None], 2, axis=1),
    wrap_normal=np.zeros((2, 2, 3)),
  )
  c = SimpleNamespace(p=rc.ReachParams(), heatmap=h, anchor_object=None, _open=np.ones(2))
  rc.ReachController.set_neighbours(c, [(asset, np.eye(4))], np.eye(4))
  np.testing.assert_array_equal(c.covered, [True, False])
  np.testing.assert_allclose(c._scores, [c.p.neighbour_block_score, 1.0])


@pytest.mark.parametrize("mode", ["0", "1"])
@pytest.mark.parametrize("planes", [0, 4, 75, 533])
def test_probe_coverage_preserves_normals_hulls_and_proximity(monkeypatch, mode, planes):
  from scipy.spatial import cKDTree

  monkeypatch.setenv("TPG_FULL_HULL_PLANES", mode)
  rng = np.random.default_rng(350)
  pts = rng.uniform(-.04, .04, size=(170, 3))
  normals = rng.normal(size=pts.shape)
  # An open polyhedron contains distant probes outside the point cloud.
  A = rng.normal(size=(planes, 3))
  A[:, 0] = -np.abs(A[:, 0])
  hulls = [(A, np.full(planes, .03))] if planes else []
  nb = dict(points=pts, normals=normals, tree=cKDTree(pts), hulls=hulls)
  probes = np.vstack((rng.uniform(-.15, .15, size=(900, 3)), pts[:4], [[.5, 0., 0.]]))
  d, i = nb["tree"].query(probes)
  behind = np.einsum("ij,ij->i", probes - pts[i], normals[i]) < 0
  if hulls:
    behind &= rc._inside_planes(probes, *hulls[0])
  expected = behind | (d < .005)
  np.testing.assert_array_equal(rc._probe_coverage(probes, nb, .005), expected)
  np.testing.assert_array_equal(rc._probe_coverage(probes[-1:], nb, .005), expected[-1:])


def test_chunking_exactly_matches_all_planes(monkeypatch):
  monkeypatch.setenv("TPG_FULL_HULL_PLANES", "1")
  rng = np.random.default_rng(30)
  xyz = rng.uniform(-1.0, 1.0, size=(1803, 3))
  A = rng.normal(size=(631, 3))
  A /= np.linalg.norm(A, axis=1)[:, None]
  b = np.ones(len(A))
  b[-1] = 0.01
  expected = np.all(xyz @ A.T <= b, axis=1)
  assert 0 < expected.sum() < len(xyz)
  np.testing.assert_array_equal(rc._inside_planes(xyz, A, b), expected)
