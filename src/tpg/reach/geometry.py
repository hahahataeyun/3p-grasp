"""Static box scenes for reach and carry. All backends retain individual box constraints.

fast scans native bounds, bvh traverses a binary AABB tree, and esdf adds a sparse,
bounded grid of signed distance samples before exact BVH refinement. To deploy on
a read-only mount without g++, precompile geometry.cpp with the flags below and
point TPG_GEOMETRY_LIB at the resulting shared library.
"""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
import tempfile
import warnings
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _library():
  path = os.getenv("TPG_GEOMETRY_LIB")
  if path:
    lib = ct.CDLL(path)
  else:
    try:
      with tempfile.TemporaryDirectory(prefix="tpg-geometry-") as tmp:
        target = Path(tmp) / "geometry.so"
        subprocess.run(
          [
            os.getenv("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(target),
          ],
          check=True,
        )
        lib = ct.CDLL(str(target))
    except (OSError, subprocess.CalledProcessError) as exc:
      warnings.warn(
        f"Using reference box queries, native geometry unavailable: {exc}", stacklevel=2
      )
      return None
  ptr = ct.c_void_p
  lib.tpg_create.argtypes = [ct.c_int, ptr, ct.c_int, ct.c_double]
  lib.tpg_create.restype = ptr
  lib.tpg_destroy.argtypes = [ptr]
  lib.tpg_destroy.restype = None
  lib.tpg_query.argtypes = [ptr, ct.c_int, ptr, ptr, ct.c_double, ptr]
  lib.tpg_query.restype = ct.c_int
  if hasattr(lib, "tpg_cloud_create"):
    lib.tpg_cloud_create.argtypes = [ct.c_int, ptr]
    lib.tpg_cloud_create.restype = ptr
    lib.tpg_cloud_destroy.argtypes = [ptr]
    lib.tpg_cloud_destroy.restype = None
    lib.tpg_cloud_query.argtypes = [ptr, ct.c_int, ptr, ct.c_double, ptr]
    lib.tpg_cloud_query.restype = ct.c_int
  if hasattr(lib, "tpg_robot"):
    lib.tpg_robot.argtypes = [ct.c_int, ptr, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr]
    lib.tpg_robot.restype = ct.c_int
  return lib


class Scene:
  """Snapshot of reach tuples or carry boxes. Rebuild after changing the box list."""

  supports_packed = True

  def __init__(self, boxes, backend="fast", resolution=0.005):
    from .controller import BoxArray

    mode = ("fast", "bvh", "esdf").index(backend)
    if not np.isfinite(resolution) or resolution <= 0:
      raise ValueError("resolution must be positive and finite")
    self.backend = backend
    specs = [(b.centre, b.half, b.rot) if hasattr(b, "centre") else b[:3] for b in boxes]
    a = self._boxes = BoxArray(specs)
    self._lib = _library()
    self.native = self._lib is not None
    if self.native:
      packed = np.empty((a.n, 16))
      packed[:, :3], packed[:, 3:6] = a.centre, a.half
      packed[:, 6:15] = a.R.reshape(-1, 9)
      packed[:, 15] = [len(b) > 2 and b[2] is not None for b in specs]
      self._handle = self._lib.tpg_create(a.n, packed.ctypes.data, mode, resolution)
      if not self._handle:
        raise MemoryError("Unable to allocate native scene")
      weakref.finalize(self, self._lib.tpg_destroy, self._handle)

  def _reference(self, pts, limit, sphere, indices):
    from .controller import _oriented_box_rows

    a = self._boxes
    for k in indices:
      box = a.centre[k], a.half[k], a.R[k]
      for d, normal, i in _oriented_box_rows(pts, box, limit, sphere=sphere):
        yield int(k), d, normal, i

  def query(self, points, radius, dist_max, sphere=None, *, packed=False):
    """Return (box index, signed distance before radius, world normal, point index).

    The packed fast path returns numeric columns (box, point, d, nx, ny, nz)
    without allocating per-hit tuples. Ties or compiler fallback return the
    standard list so NumPy can determine the reference point order.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
      raise ValueError("expected N x 3 points")
    if not len(pts) or not self._boxes.n:
      return []
    if sphere is None:
      from .controller import _bounding_sphere

      sphere = _bounding_sphere(pts)
    limit = dist_max + radius
    if not self.native or limit < 0:
      return list(self._reference(pts, limit, sphere, self._boxes.near(*sphere, limit)))
    bound = np.empty(4)
    bound[:3], bound[3] = sphere
    buf = np.empty((self._boxes.n * 3, 6))
    n = self._lib.tpg_query(
      self._handle, len(pts), pts.ctypes.data, bound.ctypes.data, limit, buf.ctypes.data
    )
    if n < 0:
      raise MemoryError("Unable to allocate native query buffers")
    if packed and n and not (buf[:n, 1] < 0).any():
      return buf[:n]
    rows = []
    # Copy only active rows so retained normals don't pin a full-scene allocation.
    for row in buf[:n].copy():
      k, i = int(row[0]), int(row[1])
      if i < 0:
        rows.extend(self._reference(pts, limit, sphere, [k]))
      else:
        rows.append((k, float(row[2]), row[3:], i))
    return rows


class Cloud:
  """Closest pair over a whole link, with scipy fallback for ties and old libraries."""

  def __init__(self, points):
    lib = _library()
    self.native = hasattr(lib, "tpg_cloud_create")
    if self.native:
      xyz = np.ascontiguousarray(points, dtype=np.float64)
      if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected N x 3 points")
      self._handle = lib.tpg_cloud_create(len(xyz), xyz.ctypes.data)
      if not self._handle:
        raise MemoryError("Unable to allocate native point cloud")
      self._query = lib.tpg_cloud_query
      weakref.finalize(self, lib.tpg_cloud_destroy, self._handle)

  def distance(self, local, points, normals, tree, hulls, bound=np.inf):
    from .controller import _cloud_contact, _cloud_distance

    if self.native:
      xyz = np.ascontiguousarray(local, dtype=np.float64)
      if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected N x 3 points")
      out = np.empty(2)
      i = self._query(self._handle, len(xyz), xyz.ctypes.data, bound, out.ctypes.data)
      if i == -1:
        return None, np.inf, None
      if i >= 0:
        return _cloud_contact(local, points, normals, hulls, i, int(out[0]), out[1])
    return _cloud_distance(local, points, normals, tree, hulls, bound)


def cloud_distance(cache, local, points, normals, tree, hulls, bound):
  cloud = cache.get(tree)
  if cloud is None:
    cloud = cache[tree] = Cloud(points)
  return cloud.distance(local, points, normals, tree, hulls, bound)


class RobotGeometry:
  """Scratch buffers for the fixed robot sample sets, private to a controller/rollout worker."""

  def __init__(self, ctrl, fn, *, carry=False):
    self.fn = fn
    self.config = (
      ctrl.hand_points,
      ctrl.arm_points,
      ctrl.upper_arm_points,
      ctrl.arm_pairs,
      ctrl.self_pairs,
      ctrl.p,
    )
    self.entries = []
    # The same geometry is sampled separately in the finger, arm and scene
    # lists. Coalesce identical samples only, never just matching body IDs.
    keys = {}
    self.ids = {}

    def index(e):
      body, points, r = e
      key = (body, points.tobytes(), r)
      if key not in keys:
        keys[key] = len(self.entries)
        self.entries.append(e)
      self.ids[id(e)] = keys[key]
      return keys[key]

    for e in ctrl.hand_points + ctrl.arm_points + ctrl.upper_arm_points:
      index(e)
    pairs = []
    obstacles = []
    self.params = []
    p = ctrl.p

    def group(obs, movers, spec, what):
      start = len(obstacles)
      obstacles.extend(index(e) for e in obs)
      for e in movers:
        pairs.append((index(e), start, len(obstacles)))
        self.params.append((e, spec, what))

    for obs, movers, spec in ctrl.arm_pairs:
      if not carry or spec is None:
        group(obs, movers, spec or (p.margin_arm, p.arm_dist_max, p.arm_horizon), "arm")
    if not carry:
      for e1, e2 in ctrl.self_pairs:
        group([e2], [e1], (p.margin_self, p.dist_max, p.horizon), "finger")
    self.offset = np.cumsum([0] + [len(e[1]) for e in self.entries], dtype=np.int32)
    self.points = np.empty((self.offset[-1], 3))
    self.spheres = np.empty((len(self.entries), 4))
    self.radius = np.array([e[2] for e in self.entries], float)
    self.pairs = np.array(pairs, np.int32)
    self.obstacles = np.array(obstacles, np.int32)
    self.limits = np.array([spec[1] for _, spec, _ in self.params], float)
    self.hits = np.empty((len(pairs), 5))
    self.args = (
      len(self.entries),
      self.offset.ctypes.data,
      self.radius.ctypes.data,
      self.points.ctypes.data,
      self.spheres.ctypes.data,
      len(pairs),
      self.pairs.ctypes.data,
      self.obstacles.ctypes.data,
      self.limits.ctypes.data,
      self.hits.ctypes.data,
    )
    self.parts = [self.points[a:b] for a, b in zip(self.offset[:-1], self.offset[1:], strict=True)]
    self.centres = self.spheres[:, :3]
    self.indices = {}

  def matches(self, c):
    hand, arm, upper, arms, tips, p = self.config
    return (
      hand is c.hand_points
      and arm is c.arm_points
      and upper is c.upper_arm_points
      and arms is c.arm_pairs
      and tips is c.self_pairs
      and p is c.p
    )

  def update(self, data):
    rotations = data.xmat.reshape(-1, 3, 3)
    translation = data.xpos
    for (body, local, _), world in zip(self.entries, self.parts, strict=True):
      np.matmul(local, rotations[body].T, out=world)
      world += translation[body]
    self.count = self.fn(*self.args)
    world = [
      (body, self.parts[i], r, (self.centres[i], float(self.spheres[i, 3])))
      for i, (body, _, r) in enumerate(self.entries)
    ]
    return {k: world[i] for k, i in self.ids.items()}

  def nearby(self, entries, others, limit):
    # Same bounding-sphere inequality for all neighbours and links together.
    if not others:
      return []
    key = tuple(map(id, entries))
    ids = self.indices.get(key)
    if ids is None:
      ids = self.indices[key] = np.array([self.ids[k] for k in key], int)
    c = np.asarray([nb["sphere"][0] for nb in others])
    r = np.asarray([nb["sphere"][1] for nb in others])
    gap = (
      np.linalg.norm(self.centres[ids] - c[:, None, :], axis=2) - self.spheres[ids, 3] - r[:, None]
    )
    return [np.flatnonzero(row) for row in gap <= limit + self.radius[ids] + 1e-12]

  def nearest(self):
    """Matches the nearest-centre search used by both reach and carry."""
    if self.count < 0:
      raise RuntimeError("ambiguous nearest point requires a reference query")
    for k, i, j, b, d in self.hits[: self.count]:
      (b1, _, r1), spec, what = self.params[int(k)]
      b2, _, r2 = self.entries[int(b)]
      p1, p2 = self.points[int(i)], self.points[int(j)]
      normal = (p1 - p2) / max(d, 1e-9)
      yield (b1, p1, b2, p2, normal, d - r1 - r2), spec, what

  def append_rows(self, add):
    for (b1, p1, b2, p2, normal, gap), (margin, limit, horizon), what in self.nearest():
      add(
        b1,
        p1,
        normal,
        gap,
        margin,
        other=(b2, p2),
        dist_max=limit,
        horizon=horizon,
        what=what,
      )


def robot_geometry(c, *, carry=False):
  cache = c._cloud_cache
  key = "carry_robot" if carry else "robot"
  robot = cache.get(key)
  if robot is None or not robot.matches(c):
    lib = _library()
    if not hasattr(lib, "tpg_robot"):
      return None
    robot = cache[key] = RobotGeometry(c, lib.tpg_robot, carry=carry)
  return robot
