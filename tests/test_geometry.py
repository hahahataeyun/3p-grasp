"""Geometry contract tests covering signed distance, point selection and fallbacks."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tpg.reach import geometry
from tpg.reach.carry import Box
from tpg.reach.controller import BoxArray, _bounding_sphere, _cloud_distance, _oriented_box_rows


@pytest.mark.parametrize("mode", ["fast", "bvh", "esdf"])
def test_signed(mode):
  # 90 degrees about z. A closed-form oracle for an interior and a corner normal.
  rot = np.array([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
  box = Box((0.0, 0.0, 0.0), (0.25, 0.125, 0.5), rot=tuple(rot.ravel()))
  scene = geometry.Scene([box], mode)
  for p, expected, normal in [
    ([0, 0.24, 0], -0.01, [0, 1, 0]),
    ([-0.125, 0.18, 0], 0, [-1, 0, 0]),
    ([0.155, 0.29, 0], 0.05, [0.6, 0.8, 0]),
    ([0, 0, 0], -0.125, [-1, 0, 0]),
  ]:
    ((k, d, n, i),) = scene.query([p], 0.01, 0.05)
    assert k == i == 0
    assert d == pytest.approx(expected)
    np.testing.assert_allclose(n, normal, atol=1e-12)
  assert not scene.query([[0, 0.375, 0]], 0.025, 0.1)
  assert scene.query([[0, np.nextafter(0.375, 0), 0]], 0.025, 0.1)
  assert not geometry.Scene([], mode).query([[0, 0, 0]], 0, 0.1)


@pytest.mark.parametrize("mode", ["fast", "bvh", "esdf"])
def test_rows(mode):
  rng = np.random.default_rng(8)
  boxes = [
    (
      rng.uniform(-0.2, 0.2, 3),
      rng.uniform(0.001, 0.08, 3),
      Rotation.random(random_state=rng).as_matrix() if i % 2 else None,
      0.005,
    )
    for i in range(40)
  ]
  boxes.extend([([0] * 3, [0.2, 0.2, 0.1])] * 2)
  scene = geometry.Scene(boxes, mode)
  a = BoxArray(boxes)
  # Includes ties and spacing at exactly 4 cm, and outside the ESDF volume.
  for pts in [np.array([[x, 0, 0.1] for x in np.arange(21) * 0.01]), rng.normal(size=(2, 3))] + [
    rng.uniform(-0.15, 0.15, (100, 3)) for _ in range(6)
  ]:
    sphere = _bounding_sphere(pts)
    ref = [
      (k, d, n, j)
      for k in a.near(*sphere, 0.08)
      for d, n, j in _oriented_box_rows(pts, boxes[k], 0.08, sphere=sphere)
    ]
    actual = scene.query(pts, 0.01, 0.07, sphere)
    assert [(k, j) for k, _, _, j in actual] == [(k, j) for k, _, _, j in ref]
    for (_, d, n, _), (_, d0, n0, _) in zip(actual, ref, strict=True):
      assert abs(d - d0) < 1e-12
      np.testing.assert_allclose(n, n0, atol=1e-12)


def test_cloud():
  rng = np.random.default_rng(1)
  points = rng.normal(size=(1000, 3))
  normals = points / np.linalg.norm(points, axis=1, keepdims=True)
  cloud = geometry.Cloud(points)
  tree = cKDTree(points)
  for bound in (0.01, 0.08, np.inf):
    for size in (1, 5, 128, 400):
      local = rng.normal(size=(size, 3))
      for hulls in ([], [(np.eye(3), np.full(3, -10))]):
        args = local, points, normals, tree, hulls, bound
        i, d, n = cloud.distance(*args)
        j, d0, n0 = _cloud_distance(*args)
        assert i == j and d == d0
        if i is not None:
          np.testing.assert_array_equal(n, n0)


def test_ties_and_fallback(monkeypatch):
  pts = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
  args = np.zeros((2, 3)), pts, pts, cKDTree(pts), []
  for disabled in (False, True):
    if disabled:
      monkeypatch.setattr(geometry, "_library", lambda: None)
    cloud = geometry.Cloud(pts)
    i, d, n = cloud.distance(*args)
    j, d0, n0 = _cloud_distance(*args)
    assert i == j and d == d0 == -1.0
    np.testing.assert_array_equal(n, n0)
    assert cloud.distance(*args, 1.0) == (None, np.inf, None)
    scene = geometry.Scene([([0] * 3, [0.99] * 3)], "esdf")
    assert len(scene.query(pts, 0, 0.1)) == 2


def test_robot_query():
  # Deliberately unequal obstacle radii. Choose the nearest *centre* first,
  # then compare adjusted clearance across moving points.
  from types import SimpleNamespace

  lib = geometry._library()
  if not hasattr(lib, "tpg_robot"):
    pytest.skip("optional robot kernel not compiled")
  rng = np.random.default_rng(72)

  def entry(i, n, r):
    return i, rng.normal(size=(n, 3)) * 0.05, r

  obs = [entry(0, 28, 0.004), entry(1, 52, 0.021)]
  movers = [entry(2, 23, 0.007), entry(3, 13, 0.005)]
  p = SimpleNamespace(
    margin_arm=0.01,
    arm_dist_max=0.017,
    arm_horizon=0.04,
    margin_self=0.01,
    dist_max=0.04,
    horizon=0.06,
  )
  ctrl = SimpleNamespace(
    hand_points=movers,
    arm_points=[],
    upper_arm_points=[],
    arm_pairs=[(obs, movers, None)],
    self_pairs=[],
    p=p,
    _cloud_cache={},
  )
  robot = geometry.robot_geometry(ctrl)
  assert geometry.robot_geometry(ctrl) is robot
  for _ in range(100):
    data = SimpleNamespace(
      xmat=Rotation.random(4, random_state=rng).as_matrix().reshape(4, 9),
      xpos=rng.normal(size=(4, 3)) * 0.08,
    )
    world = robot.update(data)
    assert robot.count >= 0
    xyz = [local @ data.xmat[i].reshape(3, 3).T + data.xpos[i] for i, local, _ in obs + movers]
    for e, pts in zip(obs + movers, xyz, strict=True):
      np.testing.assert_array_equal(world[id(e)][1], pts)
      np.testing.assert_array_equal(world[id(e)][3][0], _bounding_sphere(pts)[0])
    reference = []
    cloud = np.vstack(xyz[:2])
    r = np.concatenate([np.full(len(pts), radius) for _, pts, radius in obs])
    for b, _, radius in movers:
      d, j = cKDTree(cloud).query(xyz[b])
      i = np.argmin(d - r[j])
      if d[i] - radius - r[j[i]] < p.arm_dist_max:
        reference.append((b, xyz[b][i], cloud[j[i]], d[i] - radius - r[j[i]]))
    actual = []

    def add(body, point, normal, d, margin, other, actual=actual, **kw):
      actual.append((body, point, other[1], d))

    robot.append_rows(add)
    for a, b in zip(actual, reference, strict=True):
      for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
