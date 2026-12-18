"""Create grasp candidates on first use for rigid triangle meshes in metres.

The simulation or tracker supplies an object pose separately. Keep geometry in
its original frame so anchors and pose updates never require resampling.
"""
from __future__ import annotations

from collections import OrderedDict
from hashlib import blake2b
from threading import Lock

import numpy as np
import trimesh

from tpg.heatmap.affordance import Heatmap, compute_heatmap


class MeshTarget:
  """Owned snapshot of an external target. The backend already owns its physics."""

  def __init__(self, mesh: trimesh.Trimesh, *, name: str = "mesh", com=None):
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not np.isfinite(mesh.vertices).all():
      raise ValueError("expected a nonempty finite triangle mesh in metres")
    self.name = name
    self._mesh = mesh.copy()
    self._mesh.remove_unreferenced_vertices()
    if not self._mesh.area > 0 or np.any(self._mesh.extents <= 0):
      raise ValueError("expected a 3D object with nonzero surface area")
    if self._mesh.is_watertight and not self._mesh.is_volume:
      self._mesh.fix_normals()
      if not self._mesh.is_volume:
        raise ValueError("closed mesh must enclose a positive volume")
    self.bbox_min, self.bbox_max = self._mesh.bounds.copy()
    if com is None:
      if self._mesh.is_volume:
        com = self._mesh.center_mass
      else:
        com = self._mesh.convex_hull.center_mass
    self.com = np.array(com, dtype=float)
    if self.com.shape != (3,) or not np.isfinite(self.com).all():
      raise ValueError("com must contain three finite object-frame coordinates")

  def mesh(self):
    return self._mesh


_cache: OrderedDict[bytes, Heatmap] = OrderedDict()
_lock = Lock()


def _surface(mesh):
  """Keep prepared scan vertices. Bound the curvature fit on sparse CAD and high-resolution scans."""
  if 2000 <= len(mesh.vertices) <= 16000:
    return None
  n = int(np.clip(mesh.area / .002**2, 2500, 10000))
  points, faces = trimesh.sample.sample_surface(mesh, n, seed=0)
  return points, mesh.face_normals[faces]


def runtime_key(asset):
  mesh = asset.mesh()
  h = blake2b(digest_size=20)
  for x in (mesh.vertices, mesh.faces, mesh.vertex_normals, asset.com):
    a = np.ascontiguousarray(x)
    h.update(f"{a.shape}/{a.dtype}".encode())
    h.update(a.view(np.uint8))
  return h.digest()


def for_asset(asset) -> Heatmap:
  """Prefer the offline file. Missing maps are computed once per geometry and mass centre."""
  if hasattr(asset, "dir"):
    try:
      return Heatmap.load(asset.dir / "heatmap.npz")
    except FileNotFoundError:
      pass
  key = runtime_key(asset)
  with _lock:
    if key in _cache:
      _cache.move_to_end(key)
      return _cache[key]
    mesh = asset.mesh()
    hm = compute_heatmap(mesh, asset.com, samples=_surface(mesh))
    if not np.any(hm.base > 0):
      raise ValueError(f"{asset.name}: no valid opposing contacts on mesh")
    _cache[key] = hm
    if len(_cache) > 16:
      _cache.popitem(last=False)
    return hm
